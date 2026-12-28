//! GPU vs CPU accuracy tests for Muse-Glimmer and companion DFlash2 kernels (`gpu/muse_glimmer.cu`).

use crate::gpu::Backend;
use crate::ops::Buffer;

fn det_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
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

fn upload_u64(gpu: &mut Backend, data: &[u64]) -> Buffer {
    let buf = gpu.buffer((data.len() * 8) as u64).unwrap();
    gpu.write_buffer(&buf, 0, data).unwrap();
    buf
}

fn read_f32(gpu: &mut Backend, buf: &Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    gpu.read_buffer(buf, 0, &mut out).unwrap();
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn muse_gqa_full_and_swa_ring_with_gate_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let heads = 32usize;
    let kv_heads = 2usize;
    let q_per_kv = heads / kv_heads;
    let dim = 128usize;
    let scale = 1.0f32 / (dim as f32).sqrt();

    // 1. Full causal attention with split-K decode (rows=1) and multi-row prefill (rows=4)
    let seq = 140usize;
    let all_k = det_vec(10, seq * kv_heads * dim, 0.5);
    let all_v = det_vec(11, seq * kv_heads * dim, 0.5);
    let all_pos: Vec<i32> = (0..seq as i32).collect();
    let d_k_full = gpu.buffer((seq * kv_heads * dim * 2) as u64).unwrap();
    let d_v_full = gpu.buffer((seq * kv_heads * dim * 2) as u64).unwrap();
    let d_ak = upload_f32(&mut gpu, &all_k);
    let d_av = upload_f32(&mut gpu, &all_v);
    let d_ap = upload_i32(&mut gpu, &all_pos);
    gpu.muse_kv_append(
        d_ak.base(),
        d_av.base(),
        d_ap.base(),
        seq as u64,
        kv_heads as u64,
        dim as u64,
        d_k_full.base(),
        d_v_full.base(),
        seq as u64,
        false,
    )
    .unwrap();

    let q1 = det_vec(12, heads * dim, 0.5);
    let g1 = det_vec(13, heads * dim, 1.0);
    let d_q1 = upload_f32(&mut gpu, &q1);
    let d_g1 = upload_f32(&mut gpu, &g1);
    let d_p1 = upload_i32(&mut gpu, &[(seq - 1) as i32]);
    let d_scratch = gpu.buffer((16 * heads * 16 * (dim + 2) * 4) as u64).unwrap();
    let d_o1 = gpu.buffer((heads * dim * 4) as u64).unwrap();
    gpu.muse_gqa_attention(
        d_q1.base(),
        d_k_full.base(),
        d_v_full.base(),
        seq as u64,
        d_p1.base(),
        0,
        Some(d_g1.base()),
        1,
        heads as u64,
        kv_heads as u64,
        dim as u64,
        scale,
        false,
        Some(&d_scratch),
        d_o1.base(),
    )
    .unwrap();
    let got_o1 = read_f32(&mut gpu, &d_o1, heads * dim);

    let mut ref_o1 = vec![0.0f32; heads * dim];
    for h in 0..heads {
        let kvh = h / q_per_kv;
        let mut scores = vec![0.0f32; seq];
        let mut m = f32::NEG_INFINITY;
        for t in 0..seq {
            let mut dot = 0.0f32;
            for c in 0..dim {
                dot += q1[h * dim + c] * all_k[(t * kv_heads + kvh) * dim + c];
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
            for t in 0..seq {
                acc += scores[t] * all_v[(t * kv_heads + kvh) * dim + c];
            }
            ref_o1[h * dim + c] = (acc / denom) * sigmoid(g1[h * dim + c]);
        }
    }
    assert!(max_abs_diff(&got_o1, &ref_o1) < 3e-3, "full GQA err={}", max_abs_diff(&got_o1, &ref_o1));

    // 2. SWA ring buffer (window = 64, ring capacity = 96, seq = 140 appended in non-colliding batches!)
    let window = 64usize;
    let ring_cap = 96usize;
    let d_k_ring = gpu.buffer((ring_cap * kv_heads * dim * 2) as u64).unwrap();
    let d_v_ring = gpu.buffer((ring_cap * kv_heads * dim * 2) as u64).unwrap();
    for (r0, rc) in [(0usize, 80usize), (80usize, seq - 80)] {
        gpu.muse_kv_append(
            d_ak.at(r0 * kv_heads * dim),
            d_av.at(r0 * kv_heads * dim),
            d_ap.at(r0),
            rc as u64,
            kv_heads as u64,
            dim as u64,
            d_k_ring.base(),
            d_v_ring.base(),
            ring_cap as u64,
            true,
        )
        .unwrap();
    }

    let d_o2 = gpu.buffer((heads * dim * 4) as u64).unwrap();
    gpu.muse_gqa_attention(
        d_q1.base(),
        d_k_ring.base(),
        d_v_ring.base(),
        ring_cap as u64,
        d_p1.base(),
        window as u64,
        Some(d_g1.base()),
        1,
        heads as u64,
        kv_heads as u64,
        dim as u64,
        scale,
        false,
        Some(&d_scratch),
        d_o2.base(),
    )
    .unwrap();
    let got_o2 = read_f32(&mut gpu, &d_o2, heads * dim);

    let mut ref_o2 = vec![0.0f32; heads * dim];
    let t0 = seq - window;
    for h in 0..heads {
        let kvh = h / q_per_kv;
        let mut scores = vec![0.0f32; window];
        let mut m = f32::NEG_INFINITY;
        for (i, t) in (t0..seq).enumerate() {
            let mut dot = 0.0f32;
            for c in 0..dim {
                dot += q1[h * dim + c] * all_k[(t * kv_heads + kvh) * dim + c];
            }
            scores[i] = dot * scale;
            m = m.max(scores[i]);
        }
        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - m).exp();
            denom += *s;
        }
        for c in 0..dim {
            let mut acc = 0.0f32;
            for (i, t) in (t0..seq).enumerate() {
                acc += scores[i] * all_v[(t * kv_heads + kvh) * dim + c];
            }
            ref_o2[h * dim + c] = (acc / denom) * sigmoid(g1[h * dim + c]);
        }
    }
    assert!(max_abs_diff(&got_o2, &ref_o2) < 3e-3, "SWA ring GQA err={}", max_abs_diff(&got_o2, &ref_o2));
}

#[test]
fn muse_logit_softcap_and_dflash_conv_and_attn_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");

    // 1. Logit scale + softcap
    let logits = det_vec(20, 4096, 120.0);
    let logit_scale = 0.19611613f32;
    let softcap = 20.0f32;
    let d_logits = upload_f32(&mut gpu, &logits);
    gpu.muse_logit_softcap(d_logits.base(), logits.len() as u64, logit_scale, softcap).unwrap();
    let got_logits = read_f32(&mut gpu, &d_logits, logits.len());
    let ref_logits: Vec<f32> = logits.iter().map(|&x| softcap * ((x * logit_scale) / softcap).tanh()).collect();
    assert!(max_abs_diff(&got_logits, &ref_logits) < 1e-5);

    // 2. DFlash2 2-tap grouped dynamic causal conv (stage 0 overwrite + stage 1 accumulate)
    let rows = 16usize;
    let width = 512usize;
    let group_size = 16usize;
    let groups = width / group_size;
    let x = det_vec(21, rows * width, 1.0);
    let dyn_w = det_vec(22, rows * 4 * groups, 0.3);
    let base_k = det_vec(23, 4 * width, 0.5);
    let init_h = det_vec(24, rows * width, 0.7);
    let d_x = upload_f32(&mut gpu, &x);
    let d_dyn = upload_f32(&mut gpu, &dyn_w);
    let d_bk = upload_f32(&mut gpu, &base_k);
    let d_out0 = gpu.buffer((rows * width * 4) as u64).unwrap();
    let d_h = upload_f32(&mut gpu, &init_h);
    gpu.muse_dflash_conv(d_x.base(), d_dyn.base(), d_bk.base(), rows as u64, width as u64, group_size as u64, 0, false, d_out0.base())
        .unwrap();
    gpu.muse_dflash_conv(d_x.base(), d_dyn.base(), d_bk.base(), rows as u64, width as u64, group_size as u64, 1, true, d_h.base())
        .unwrap();
    let got_c0 = read_f32(&mut gpu, &d_out0, rows * width);
    let got_c1 = read_f32(&mut gpu, &d_h, rows * width);
    let mut ref_c0 = vec![0.0f32; rows * width];
    let mut ref_c1 = init_h.clone();
    for t in 0..rows {
        for c in 0..width {
            let g = c / group_size;
            for stage in 0..2usize {
                let bs = stage * 2 * width;
                let ds = (t * 2 + stage) * 2 * groups;
                let w0 = base_k[bs + c] + dyn_w[ds + g];
                let mut v = w0 * x[t * width + c];
                if t > 0 {
                    let w1 = base_k[bs + width + c] + dyn_w[ds + groups + g];
                    v += w1 * x[(t - 1) * width + c];
                }
                if stage == 0 {
                    ref_c0[t * width + c] = v;
                } else {
                    ref_c1[t * width + c] += v;
                }
            }
        }
    }
    assert!(max_abs_diff(&got_c0, &ref_c0) < 1e-5);
    assert!(max_abs_diff(&got_c1, &ref_c1) < 1e-5);

    // 3. DFlash2 non-causal sliding-window GQA over FP16 target ring + 16-row ephemeral noise block
    let heads = 16usize;
    let kv_heads = 4usize;
    let q_per_kv = heads / kv_heads;
    let dim = 128usize;
    let window = 64usize;
    let ctx_len = 80usize; // wraps around window=64
    let scale = 1.0f32 / (dim as f32).sqrt();

    let ctx_k = det_vec(25, ctx_len * kv_heads * dim, 0.4);
    let ctx_v = det_vec(26, ctx_len * kv_heads * dim, 0.4);
    let ctx_pos: Vec<i32> = (0..ctx_len as i32).collect();
    let d_ck = upload_f32(&mut gpu, &ctx_k);
    let d_cv = upload_f32(&mut gpu, &ctx_v);
    let d_cp = upload_i32(&mut gpu, &ctx_pos);
    let d_k_ring = gpu.buffer((window * kv_heads * dim * 2) as u64).unwrap();
    let d_v_ring = gpu.buffer((window * kv_heads * dim * 2) as u64).unwrap();
    for (r0, rc) in [(0usize, window), (window, ctx_len - window)] {
        gpu.muse_kv_append(
            d_ck.at(r0 * kv_heads * dim),
            d_cv.at(r0 * kv_heads * dim),
            d_cp.at(r0),
            rc as u64,
            kv_heads as u64,
            dim as u64,
            d_k_ring.base(),
            d_v_ring.base(),
            window as u64,
            true,
        )
        .unwrap();
    }

    let q_blk = det_vec(27, rows * heads * dim, 0.4);
    let k_blk = det_vec(28, rows * kv_heads * dim, 0.4);
    let v_blk = det_vec(29, rows * kv_heads * dim, 0.4);
    let d_qb = upload_f32(&mut gpu, &q_blk);
    let d_kb = upload_f32(&mut gpu, &k_blk);
    let d_vb = upload_f32(&mut gpu, &v_blk);
    let ring_begin = (ctx_len - window) as u64;
    let ring_end = ctx_len as u64;
    let start_pos = ctx_len as u64;
    let d_params = upload_u64(&mut gpu, &[start_pos, ring_begin, ring_end]);
    let d_da_out = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
    let d_da_scratch = gpu.buffer((heads * 4 * rows * (dim + 2) * 4) as u64).unwrap();
    gpu.muse_dflash_attn(
        d_qb.base(),
        d_kb.base(),
        d_vb.base(),
        d_k_ring.base(),
        d_v_ring.base(),
        d_params.base(),
        window as u64,
        rows as u64,
        heads as u64,
        kv_heads as u64,
        dim as u64,
        scale,
        false,
        None,
        d_da_out.base(),
    )
    .unwrap();
    let got_da = read_f32(&mut gpu, &d_da_out, rows * heads * dim);

    gpu.muse_dflash_attn(
        d_qb.base(),
        d_kb.base(),
        d_vb.base(),
        d_k_ring.base(),
        d_v_ring.base(),
        d_params.base(),
        window as u64,
        rows as u64,
        heads as u64,
        kv_heads as u64,
        dim as u64,
        scale,
        false,
        Some(&d_da_scratch),
        d_da_out.base(),
    )
    .unwrap();
    let got_da_split = read_f32(&mut gpu, &d_da_out, rows * heads * dim);

    let mut ref_da = vec![0.0f32; rows * heads * dim];
    for r in 0..rows {
        let q_pos = ctx_len + r;
        let min_k = q_pos.saturating_sub(window - 1);
        let vb = (ring_begin as usize).max(min_k);
        let ve = ring_end as usize;
        for h in 0..heads {
            let kvh = h / q_per_kv;
            let mut scores = Vec::with_capacity((ve - vb) + rows);
            let mut m = f32::NEG_INFINITY;
            for t in vb..ve {
                let mut dot = 0.0f32;
                for c in 0..dim {
                    dot += q_blk[(r * heads + h) * dim + c] * ctx_k[(t * kv_heads + kvh) * dim + c];
                }
                let s = dot * scale;
                m = m.max(s);
                scores.push(s);
            }
            for nr in 0..rows {
                let mut dot = 0.0f32;
                for c in 0..dim {
                    dot += q_blk[(r * heads + h) * dim + c] * k_blk[(nr * kv_heads + kvh) * dim + c];
                }
                let s = dot * scale;
                m = m.max(s);
                scores.push(s);
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                denom += *s;
            }
            for c in 0..dim {
                let mut acc = 0.0f32;
                for (i, t) in (vb..ve).enumerate() {
                    acc += scores[i] * ctx_v[(t * kv_heads + kvh) * dim + c];
                }
                let base_i = ve - vb;
                for nr in 0..rows {
                    acc += scores[base_i + nr] * v_blk[(nr * kv_heads + kvh) * dim + c];
                }
                ref_da[(r * heads + h) * dim + c] = acc / denom;
            }
        }
    }
    assert!(max_abs_diff(&got_da, &ref_da) < 3e-3, "dflash attn err={}", max_abs_diff(&got_da, &ref_da));
    assert!(
        max_abs_diff(&got_da_split, &ref_da) < 3e-3,
        "dflash attn split-K err={}",
        max_abs_diff(&got_da_split, &ref_da)
    );

    // Also verify Split-K edge case when total_keys < 32 (only split 0 active; splits 1..3 idle).
    let d_params_short = upload_u64(&mut gpu, &[0u64, 0u64, 0u64]);
    gpu.muse_dflash_attn(
        d_qb.base(),
        d_kb.base(),
        d_vb.base(),
        d_k_ring.base(),
        d_v_ring.base(),
        d_params_short.base(),
        window as u64,
        rows as u64,
        heads as u64,
        kv_heads as u64,
        dim as u64,
        scale,
        false,
        None,
        d_da_out.base(),
    )
    .unwrap();
    let got_short = read_f32(&mut gpu, &d_da_out, rows * heads * dim);
    gpu.muse_dflash_attn(
        d_qb.base(),
        d_kb.base(),
        d_vb.base(),
        d_k_ring.base(),
        d_v_ring.base(),
        d_params_short.base(),
        window as u64,
        rows as u64,
        heads as u64,
        kv_heads as u64,
        dim as u64,
        scale,
        false,
        Some(&d_da_scratch),
        d_da_out.base(),
    )
    .unwrap();
    let got_short_split = read_f32(&mut gpu, &d_da_out, rows * heads * dim);
    assert!(
        max_abs_diff(&got_short_split, &got_short) < 1e-5,
        "dflash attn short split-K mismatch={}",
        max_abs_diff(&got_short_split, &got_short)
    );
}

#[test]
fn muse_fused_qk_rope_kv_post_norm_tap_and_topk_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");

    // 1. Fused QK-RMSNorm + interleaved RoPE + FP16 KV append vs separate ops.
    let rows = 6usize;
    let q_heads = 16usize;
    let kv_heads = 1usize;
    let dim = 128usize;
    let cache_rows = 32usize;
    let eps = 1e-5f32;
    let q_init = det_vec(40, rows * q_heads * dim, 1.0);
    let k_init = det_vec(41, rows * kv_heads * dim, 1.0);
    let v_init = det_vec(42, rows * kv_heads * dim, 1.0);
    let qw = det_vec(43, dim, 1.5);
    let kw = det_vec(44, dim, 1.5);
    let pos: Vec<i32> = (10..10 + rows as i32).collect();
    let freqs: Vec<f32> = (0..dim / 2).map(|i| 1.0f32 / 500_000.0f32.powf((2 * i) as f32 / dim as f32)).collect();

    let d_q_fused = upload_f32(&mut gpu, &q_init);
    let d_k_in = upload_f32(&mut gpu, &k_init);
    let d_v_in = upload_f32(&mut gpu, &v_init);
    let d_qw = upload_f32(&mut gpu, &qw);
    let d_kw = upload_f32(&mut gpu, &kw);
    let d_pos = upload_i32(&mut gpu, &pos);
    let d_freqs = upload_f32(&mut gpu, &freqs);
    let d_kc_fused = gpu.buffer((cache_rows * kv_heads * dim * 2) as u64).unwrap();
    let d_vc_fused = gpu.buffer((cache_rows * kv_heads * dim * 2) as u64).unwrap();
    gpu.zero(&d_kc_fused).unwrap();
    gpu.zero(&d_vc_fused).unwrap();

    gpu.muse_qk_norm_rope_kv(
        d_q_fused.base(),
        d_k_in.base(),
        d_v_in.base(),
        &d_qw,
        &d_kw,
        d_pos.base(),
        Some(&d_freqs),
        rows as u64,
        q_heads as u64,
        kv_heads as u64,
        dim as u64,
        eps,
        d_kc_fused.base(),
        d_vc_fused.base(),
        cache_rows as u64,
        true,
        false,
    )
    .unwrap();

    // Reference using separate rms_norm + rope + muse_kv_append.
    let d_q_ref = upload_f32(&mut gpu, &q_init);
    let d_k_ref = upload_f32(&mut gpu, &k_init);
    let d_kc_ref = gpu.buffer((cache_rows * kv_heads * dim * 2) as u64).unwrap();
    let d_vc_ref = gpu.buffer((cache_rows * kv_heads * dim * 2) as u64).unwrap();
    gpu.zero(&d_kc_ref).unwrap();
    gpu.zero(&d_vc_ref).unwrap();
    gpu.rms_norm(d_q_ref.base(), &d_qw, (rows * q_heads) as u64, dim as u64, eps, d_q_ref.base()).unwrap();
    gpu.rms_norm(d_k_ref.base(), &d_kw, (rows * kv_heads) as u64, dim as u64, eps, d_k_ref.base()).unwrap();
    gpu.rope(d_q_ref.base(), rows as u64, q_heads as u64, dim as u64, dim as u64, &d_pos, &d_freqs, false).unwrap();
    gpu.rope(d_k_ref.base(), rows as u64, kv_heads as u64, dim as u64, dim as u64, &d_pos, &d_freqs, false).unwrap();
    gpu.muse_kv_append(
        d_k_ref.base(),
        d_v_in.base(),
        d_pos.base(),
        rows as u64,
        kv_heads as u64,
        dim as u64,
        d_kc_ref.base(),
        d_vc_ref.base(),
        cache_rows as u64,
        true,
    )
    .unwrap();

    let got_q = read_f32(&mut gpu, &d_q_fused, q_init.len());
    let ref_q = read_f32(&mut gpu, &d_q_ref, q_init.len());
    assert!(max_abs_diff(&got_q, &ref_q) < 1e-5, "fused Q err={}", max_abs_diff(&got_q, &ref_q));
    let mut got_kc = vec![0u8; cache_rows * kv_heads * dim * 2];
    let mut ref_kc = vec![0u8; cache_rows * kv_heads * dim * 2];
    gpu.read_buffer(&d_kc_fused, 0, &mut got_kc).unwrap();
    gpu.read_buffer(&d_kc_ref, 0, &mut ref_kc).unwrap();
    assert_eq!(got_kc, ref_kc, "fused K cache mismatch");

    // 2. Fused post_norm(1e-8) + residual add + pre_norm(1e-5)
    let p_rows = 4usize;
    let width = 6656usize;
    let sub = det_vec(50, p_rows * width, 1.0);
    let x0 = det_vec(51, p_rows * width, 1.0);
    let pw = det_vec(52, width, 1.2);
    let prew = det_vec(53, width, 0.9);
    let d_sub = upload_f32(&mut gpu, &sub);
    let d_x = upload_f32(&mut gpu, &x0);
    let d_pw = upload_f32(&mut gpu, &pw);
    let d_prew = upload_f32(&mut gpu, &prew);
    let d_normed = gpu.buffer((p_rows * width * 4) as u64).unwrap();
    gpu.muse_post_add_pre_norm(
        d_sub.base(),
        &d_pw,
        1e-8,
        d_x.base(),
        Some((&d_prew, 1e-5, d_normed.base())),
        p_rows as u64,
        width as u64,
    )
    .unwrap();
    let got_x = read_f32(&mut gpu, &d_x, p_rows * width);
    let got_n = read_f32(&mut gpu, &d_normed, p_rows * width);
    let mut ref_x = vec![0.0f32; p_rows * width];
    let mut ref_n = vec![0.0f32; p_rows * width];
    for r in 0..p_rows {
        let ss: f32 = sub[r * width..(r + 1) * width].iter().map(|v| v * v).sum();
        let inv_p = 1.0f32 / (ss / width as f32 + 1e-8).sqrt();
        let mut ss_x = 0.0f32;
        for c in 0..width {
            let nx = x0[r * width + c] + sub[r * width + c] * inv_p * pw[c];
            ref_x[r * width + c] = nx;
            ss_x += nx * nx;
        }
        let inv_pre = 1.0f32 / (ss_x / width as f32 + 1e-5).sqrt();
        for c in 0..width {
            ref_n[r * width + c] = ref_x[r * width + c] * inv_pre * prew[c];
        }
    }
    assert!(max_abs_diff(&got_x, &ref_x) < 2e-5, "fused x err={}", max_abs_diff(&got_x, &ref_x));
    assert!(max_abs_diff(&got_n, &ref_n) < 2e-5, "fused normed err={}", max_abs_diff(&got_n, &ref_n));

    // 3. Fused tap copy
    let t_cnt = 5usize;
    let slot = 3usize;
    let d_tap = gpu.buffer((p_rows * t_cnt * width * 4) as u64).unwrap();
    gpu.zero(&d_tap).unwrap();
    gpu.muse_tap_copy(d_x.base(), d_tap.base(), p_rows as u64, width as u64, t_cnt as u64, slot as u64).unwrap();
    let got_tap = read_f32(&mut gpu, &d_tap, p_rows * t_cnt * width);
    for r in 0..p_rows {
        let slice = &got_tap[(r * t_cnt + slot) * width..(r * t_cnt + slot + 1) * width];
        assert_eq!(slice, &got_x[r * width..(r + 1) * width]);
    }

    // 4. GPU Top-K rows (k = 64 over cols = 101_024 with col_offset = 101_024)
    let tk_rows = 4usize;
    let tk_cols = 101_024usize;
    let k = 64usize;
    let offset = 101_024u32;
    let logits = det_vec(60, tk_rows * tk_cols, 50.0);
    let d_logits = upload_f32(&mut gpu, &logits);
    let d_tk_scratch = gpu.buffer((tk_rows * 16 * k * 8) as u64).unwrap();
    let d_tk_vals = gpu.buffer((tk_rows * k * 4) as u64).unwrap();
    let d_tk_ids = gpu.buffer((tk_rows * k * 4) as u64).unwrap();
    gpu.muse_topk_rows(
        d_logits.base(),
        tk_rows as u64,
        tk_cols as u64,
        k as u64,
        offset,
        &d_tk_scratch,
        d_tk_vals.base(),
        d_tk_ids.base(),
    )
    .unwrap();
    let got_vals = read_f32(&mut gpu, &d_tk_vals, tk_rows * k);
    let mut got_ids = vec![0u32; tk_rows * k];
    gpu.read_buffer(&d_tk_ids, 0, &mut got_ids).unwrap();
    for r in 0..tk_rows {
        let mut expected: Vec<(f32, u32)> = logits[r * tk_cols..(r + 1) * tk_cols]
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, offset + i as u32))
            .collect();
        expected.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        expected.truncate(k);
        for j in 0..k {
            assert_eq!(got_ids[r * k + j], expected[j].1, "row {r} rank {j} id mismatch");
            assert_eq!(got_vals[r * k + j], expected[j].0, "row {r} rank {j} val mismatch");
        }
    }
}

#[test]
fn muse_dma_staging_roundtrip_matches_resident() {
    let mut gpu = Backend::new(0, 512 << 20).expect("open GPU 0 for Muse-Glimmer DMA staging test");
    let rows = 64usize;
    let cols = 128usize;
    let bytes = (rows * cols * 4) as u64;
    let w0 = det_vec(71, rows * cols, 0.5);
    let w1 = det_vec(72, rows * cols, 0.5);
    let x = det_vec(73, 4 * cols, 0.5);

    let d_x = upload_f32(&mut gpu, &x);
    let d_scratch = gpu.buffer(1 << 20).unwrap();
    let d_res0 = upload_f32(&mut gpu, &w0);
    let d_res1 = upload_f32(&mut gpu, &w1);
    let h_pack0 = gpu.host_buffer(bytes).unwrap();
    let h_pack1 = gpu.host_buffer(bytes).unwrap();
    gpu.write_buffer(&h_pack0, 0, &w0).unwrap();
    gpu.write_buffer(&h_pack1, 0, &w1).unwrap();
    let stage = [gpu.buffer(bytes).unwrap(), gpu.buffer(bytes).unwrap()];
    let d_ref = gpu.buffer((4 * rows * 4) as u64).unwrap();
    let d_got = gpu.buffer((4 * rows * 4) as u64).unwrap();

    // Ping-pong across both slots twice to verify cross-stream wait & release ordering.
    gpu.muse_dma_prefetch(&stage[0], &h_pack0, bytes, 0).unwrap();
    for iter in 0..4usize {
        let slot = (iter & 1) as u32;
        let next_slot = slot ^ 1;
        let (res_w, next_pack) = if slot == 0 { (&d_res0, &h_pack1) } else { (&d_res1, &h_pack0) };
        gpu.muse_dma_wait(slot).unwrap();
        if iter + 1 < 4 {
            gpu.muse_dma_prefetch(&stage[next_slot as usize], next_pack, bytes, next_slot).unwrap();
        }
        gpu.linear_gemm(res_w, 0, rows as u64, cols as u64, 0, d_x.base(), cols as u64, 4, d_ref.base(), rows as u64, &d_scratch, false).unwrap();
        gpu.linear_gemm(&stage[slot as usize], 0, rows as u64, cols as u64, 0, d_x.base(), cols as u64, 4, d_got.base(), rows as u64, &d_scratch, false).unwrap();
        gpu.muse_dma_release(slot).unwrap();
        let r_out = read_f32(&mut gpu, &d_ref, 4 * rows);
        let g_out = read_f32(&mut gpu, &d_got, 4 * rows);
        assert_eq!(r_out, g_out, "DMA staged linear differed from resident at iter {iter}");
    }
}

#[test]
fn muse_gqa_blas_prefill_and_verify_parity_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("open GPU 0 for Muse-Glimmer BLAS-Flash-GQA test");
    gpu.configure_gemm(2, true).unwrap();
    let heads = 16usize;
    let kv_heads = 2usize;
    let q_per_kv = heads / kv_heads;
    let dim = 128usize;
    let scale = 1.0f32 / (dim as f32).sqrt();

    // 1. BLAS-Flash-GQA prefill (rows = 32 >= 16, Full causal + SWA ring wrap-around with gate)
    let ctx_len = 72usize;
    let window = 32usize;
    let ring_rows = window + 32; // 64 < 72 -> wraps around!
    let k_all = det_vec(81, ctx_len * kv_heads * dim, 0.35);
    let v_all = det_vec(82, ctx_len * kv_heads * dim, 0.35);
    let pos_all: Vec<i32> = (0..ctx_len as i32).collect();
    let d_ka = upload_f32(&mut gpu, &k_all);
    let d_va = upload_f32(&mut gpu, &v_all);
    let d_pa = upload_i32(&mut gpu, &pos_all);

    let d_k_full = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_v_full = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_k_swa = gpu.buffer((ring_rows * kv_heads * dim * 2) as u64).unwrap();
    let d_v_swa = gpu.buffer((ring_rows * kv_heads * dim * 2) as u64).unwrap();
    gpu.muse_kv_append(d_ka.base(), d_va.base(), d_pa.base(), ctx_len as u64, kv_heads as u64, dim as u64, d_k_full.base(), d_v_full.base(), ctx_len as u64, false).unwrap();
    // Append SWA ring in two chunks (<= ring_rows each) so wrapped slots 0..8 do not race in one launch.
    for (r0, rc) in [(0usize, 40usize), (40usize, ctx_len - 40)] {
        gpu.muse_kv_append(
            d_ka.at(r0 * kv_heads * dim),
            d_va.at(r0 * kv_heads * dim),
            d_pa.at(r0),
            rc as u64,
            kv_heads as u64,
            dim as u64,
            d_k_swa.base(),
            d_v_swa.base(),
            ring_rows as u64,
            true,
        )
        .unwrap();
    }

    let rows = 32usize;
    let row0 = ctx_len - rows; // 40..72
    let q_host = det_vec(83, rows * heads * dim, 0.4);
    let g_host = det_vec(84, rows * heads * dim, 1.0);
    let q_pos: Vec<i32> = (row0 as i32..(row0 + rows) as i32).collect();
    let d_q = upload_f32(&mut gpu, &q_host);
    let d_g = upload_f32(&mut gpu, &g_host);
    let d_qp = upload_i32(&mut gpu, &q_pos);
    let d_scratch = gpu.buffer(32 << 20).unwrap();
    let d_out_full = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
    let d_out_swa = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();

    gpu.muse_gqa_attention(d_q.base(), d_k_full.base(), d_v_full.base(), ctx_len as u64, d_qp.base(), 0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_full.base()).unwrap();
    gpu.muse_gqa_attention(d_q.base(), d_k_swa.base(), d_v_swa.base(), ring_rows as u64, d_qp.base(), window as u64, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_swa.base()).unwrap();

    let got_full = read_f32(&mut gpu, &d_out_full, rows * heads * dim);
    let got_swa = read_f32(&mut gpu, &d_out_swa, rows * heads * dim);

    let cpu_ref = |win: usize| {
        let mut out = vec![0.0f32; rows * heads * dim];
        for r in 0..rows {
            let nk = row0 + r + 1;
            let sp = if win > 0 && nk > win { nk - win } else { 0 };
            for h in 0..heads {
                let kvh = h / q_per_kv;
                let mut scores = Vec::with_capacity(nk - sp);
                let mut m = f32::NEG_INFINITY;
                for t in sp..nk {
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        dot += q_host[(r * heads + h) * dim + d] * k_all[(t * kv_heads + kvh) * dim + d];
                    }
                    let s = dot * scale;
                    m = m.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    denom += *s;
                }
                for d in 0..dim {
                    let mut acc = 0.0f32;
                    for (j, &p) in scores.iter().enumerate() {
                        acc += p * v_all[((sp + j) * kv_heads + kvh) * dim + d];
                    }
                    let g = g_host[(r * heads + h) * dim + d];
                    out[(r * heads + h) * dim + d] = (acc / denom) * (1.0f32 / (1.0f32 + (-g).exp()));
                }
            }
        }
        out
    };
    let ref_full = cpu_ref(0);
    let ref_swa = cpu_ref(window);
    assert!(max_abs_diff(&got_full, &ref_full) < 2e-3, "BLAS-Flash-GQA full diff {}", max_abs_diff(&got_full, &ref_full));
    assert!(max_abs_diff(&got_swa, &ref_swa) < 2e-3, "BLAS-Flash-GQA SWA diff {}", max_abs_diff(&got_swa, &ref_swa));

    // 1b. Zero-sync contiguous prefill entry (pos0) must match muse_gqa_attention bitwise.
    let d_out_full_p = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
    let d_out_swa_p = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
    gpu.muse_gqa_attention_prefill(d_q.base(), d_k_full.base(), d_v_full.base(), ctx_len as u64, d_qp.base(), row0 as u64, 0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_full_p.base()).unwrap();
    gpu.muse_gqa_attention_prefill(d_q.base(), d_k_swa.base(), d_v_swa.base(), ring_rows as u64, d_qp.base(), row0 as u64, window as u64, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_swa_p.base()).unwrap();
    assert_eq!(read_f32(&mut gpu, &d_out_full_p, rows * heads * dim), got_full, "prefill pos0 full differed");
    assert_eq!(read_f32(&mut gpu, &d_out_swa_p, rows * heads * dim), got_swa, "prefill pos0 SWA differed");

    // 2. Bitwise parity between rows=6 and rows=16 (d15) split-K verify vs rows=1 split-K decode
    let d_v16 = gpu.buffer((16 * heads * dim * 4) as u64).unwrap();
    let d_v1 = gpu.buffer((heads * dim * 4) as u64).unwrap();
    for verify_n in [6usize, 16usize] {
        gpu.muse_gqa_attention(d_q.base(), d_k_full.base(), d_v_full.base(), ctx_len as u64, d_qp.base(), 0, Some(d_g.base()), verify_n as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_v16.base()).unwrap();
        let got_vn = read_f32(&mut gpu, &d_v16, verify_n * heads * dim);
        for r in 0..verify_n {
            gpu.muse_gqa_attention(d_q.at(r * heads * dim), d_k_full.base(), d_v_full.base(), ctx_len as u64, d_qp.at(r), 0, Some(d_g.at(r * heads * dim)), 1, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_v1.base()).unwrap();
            let got_v1 = read_f32(&mut gpu, &d_v1, heads * dim);
            assert_eq!(&got_vn[r * heads * dim..(r + 1) * heads * dim], &got_v1[..], "verify_n={verify_n} row {r} differed from decode n=1");
        }
    }
}

#[test]
fn muse_gqa_fp32_prefill_matches_f64_cpu_exact() {
    let mut gpu = Backend::new(0, 512 << 20).expect("open GPU 0 for Muse-Glimmer FP32 BLAS-Flash-GQA test");
    // Exact Muse-Glimmer head ratio (q_per_kv = 16) so half_gemm=true hits use_prefill_fa2 and
    // half_gemm=false must stay on true FP32 BLAS-Flash-GQA (never leaking FP16 Q/P).
    let heads = 32usize;
    let kv_heads = 2usize;
    let q_per_kv = heads / kv_heads;
    let dim = 128usize;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let ctx_len = 96usize;
    let rows = 48usize;
    let row0 = ctx_len - rows;
    let window = 32usize;
    let ring_rows = window + rows; // 80 < 96 -> ring wrap-around without clobbering live window

    let k_all = det_vec(91, ctx_len * kv_heads * dim, 0.35);
    let v_all = det_vec(92, ctx_len * kv_heads * dim, 0.35);
    let q_host = det_vec(93, rows * heads * dim, 0.4);
    let g_host = det_vec(94, rows * heads * dim, 1.0);
    let pos_all: Vec<i32> = (0..ctx_len as i32).collect();
    let q_pos: Vec<i32> = (row0 as i32..(row0 + rows) as i32).collect();

    let d_ka = upload_f32(&mut gpu, &k_all);
    let d_va = upload_f32(&mut gpu, &v_all);
    let d_pa = upload_i32(&mut gpu, &pos_all);
    let d_q = upload_f32(&mut gpu, &q_host);
    let d_g = upload_f32(&mut gpu, &g_host);
    let d_qp = upload_i32(&mut gpu, &q_pos);
    let d_scratch = gpu.buffer(64 << 20).unwrap();

    // Populate FP16 Full, FP16 SWA ring, and Q8_0 Full KV caches.
    let d_k_full = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_v_full = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_k_swa = gpu.buffer((ring_rows * kv_heads * dim * 2) as u64).unwrap();
    let d_v_swa = gpu.buffer((ring_rows * kv_heads * dim * 2) as u64).unwrap();
    let d_k_q8 = gpu.buffer((ctx_len * kv_heads * super::engine::KV_Q8_HEAD_BYTES) as u64).unwrap();
    let d_v_q8 = gpu.buffer((ctx_len * kv_heads * super::engine::KV_Q8_HEAD_BYTES) as u64).unwrap();
    gpu.muse_kv_append(d_ka.base(), d_va.base(), d_pa.base(), ctx_len as u64, kv_heads as u64, dim as u64, d_k_full.base(), d_v_full.base(), ctx_len as u64, false).unwrap();
    for (r0, rc) in [(0usize, 48usize), (48usize, ctx_len - 48)] {
        gpu.muse_kv_append(
            d_ka.at(r0 * kv_heads * dim), d_va.at(r0 * kv_heads * dim), d_pa.at(r0),
            rc as u64, kv_heads as u64, dim as u64, d_k_swa.base(), d_v_swa.base(), ring_rows as u64, true,
        ).unwrap();
    }
    let dummy_q = upload_f32(&mut gpu, &vec![0.0f32; ctx_len * heads * dim]);
    let ones = upload_f32(&mut gpu, &vec![1.0f32; dim]);
    gpu.muse_qk_norm_rope_kv(
        dummy_q.base(), d_ka.base(), d_va.base(), &ones, &ones, d_pa.base(), None,
        ctx_len as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
        d_k_q8.base(), d_v_q8.base(), ctx_len as u64, false, true,
    ).unwrap();

    // Exact f64 CPU reference against the FP16-rounded K/V values stored in the cache.
    let k_f16: Vec<f64> = k_all.iter().map(|&x| f64::from(crate::formats::f16_to_f32(crate::formats::f32_to_f16(x)))).collect();
    let v_f16: Vec<f64> = v_all.iter().map(|&x| f64::from(crate::formats::f16_to_f32(crate::formats::f32_to_f16(x)))).collect();
    let cpu_f64 = |win: usize| {
        let mut out = vec![0.0f32; rows * heads * dim];
        for r in 0..rows {
            let nk = row0 + r + 1;
            let sp = if win > 0 && nk > win { nk - win } else { 0 };
            for h in 0..heads {
                let kvh = h / q_per_kv;
                let mut scores = Vec::with_capacity(nk - sp);
                let mut m = f64::NEG_INFINITY;
                for t in sp..nk {
                    let mut dot = 0.0f64;
                    for d in 0..dim {
                        dot += (f64::from(q_host[(r * heads + h) * dim + d]) * f64::from(scale))
                            * k_f16[(t * kv_heads + kvh) * dim + d];
                    }
                    m = m.max(dot);
                    scores.push(dot);
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    denom += *s;
                }
                for d in 0..dim {
                    let mut acc = 0.0f64;
                    for (j, &p) in scores.iter().enumerate() {
                        acc += p * v_f16[((sp + j) * kv_heads + kvh) * dim + d];
                    }
                    let g = f64::from(g_host[(r * heads + h) * dim + d]);
                    out[(r * heads + h) * dim + d] = ((acc / denom) * (1.0 / (1.0 + (-g).exp()))) as f32;
                }
            }
        }
        out
    };
    let ref_full = cpu_f64(0);
    let ref_swa = cpu_f64(window);

    let d_out_full = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
    let d_out_swa = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
    let d_out_q8 = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();

    // 1. --gemm fp32 (half_gemm = false): true FP32 BLAS-Flash-GQA must match f64 CPU to < 1e-6.
    gpu.configure_gemm(2, false).unwrap();
    gpu.muse_gqa_attention_prefill(d_q.base(), d_k_full.base(), d_v_full.base(), ctx_len as u64, d_qp.base(), row0 as u64, 0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_full.base()).unwrap();
    gpu.muse_gqa_attention_prefill(d_q.base(), d_k_swa.base(), d_v_swa.base(), ring_rows as u64, d_qp.base(), row0 as u64, window as u64, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_swa.base()).unwrap();
    gpu.muse_gqa_attention_prefill(d_q.base(), d_k_q8.base(), d_v_q8.base(), ctx_len as u64, d_qp.base(), row0 as u64, 0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, true, Some(&d_scratch), d_out_q8.base()).unwrap();
    let fp32_full = read_f32(&mut gpu, &d_out_full, rows * heads * dim);
    let fp32_swa = read_f32(&mut gpu, &d_out_swa, rows * heads * dim);
    let fp32_q8 = read_f32(&mut gpu, &d_out_q8, rows * heads * dim);
    let d_full = max_abs_diff(&fp32_full, &ref_full);
    let d_swa = max_abs_diff(&fp32_swa, &ref_swa);
    assert!(d_full < 1e-6, "FP32 BLAS-Flash-GQA full diff {d_full} exceeded 1e-6 (FP16 leakage?)");
    assert!(d_swa < 1e-6, "FP32 BLAS-Flash-GQA SWA diff {d_swa} exceeded 1e-6 (FP16 leakage?)");

    // 2. Q8_0 KV FP32 BLAS-Flash-GQA must match exact f64 CPU reference of the stored Q8_0 bytes to < 1e-6.
    let q8_head = super::engine::KV_Q8_HEAD_BYTES;
    let q8_bytes = ctx_len * kv_heads * q8_head;
    let mut k_q8_raw = vec![0u8; q8_bytes];
    let mut v_q8_raw = vec![0u8; q8_bytes];
    gpu.read_buffer(&d_k_q8, 0, &mut k_q8_raw).unwrap();
    gpu.read_buffer(&d_v_q8, 0, &mut v_q8_raw).unwrap();
    let decode_q8_f64 = |raw: &[u8]| -> Vec<f64> {
        let mut out = vec![0.0f64; ctx_len * kv_heads * dim];
        for h_idx in 0..(ctx_len * kv_heads) {
            let head = &raw[h_idx * q8_head..(h_idx + 1) * q8_head];
            for g in 0..4 {
                let sc_bits = u16::from_le_bytes([head[128 + g * 2], head[128 + g * 2 + 1]]);
                let sc = f64::from(crate::formats::f16_to_f32(sc_bits));
                for i in 0..32 {
                    let qv = head[g * 32 + i] as i8;
                    out[h_idx * dim + g * 32 + i] = f64::from(qv) * sc;
                }
            }
        }
        out
    };
    let k_q8_f64 = decode_q8_f64(&k_q8_raw);
    let v_q8_f64 = decode_q8_f64(&v_q8_raw);
    for r in [0usize, 17, rows - 1] {
        let nk = row0 + r + 1;
        for h in 0..heads {
            let kvh = h / q_per_kv;
            let mut scores = Vec::with_capacity(nk);
            let mut m = f64::NEG_INFINITY;
            for t in 0..nk {
                let mut dot = 0.0f64;
                for d in 0..dim {
                    dot += (f64::from(q_host[(r * heads + h) * dim + d]) * f64::from(scale))
                        * k_q8_f64[(t * kv_heads + kvh) * dim + d];
                }
                m = m.max(dot);
                scores.push(dot);
            }
            let mut denom = 0.0f64;
            for s in &mut scores {
                *s = (*s - m).exp();
                denom += *s;
            }
            for d in 0..dim {
                let mut acc = 0.0f64;
                for (t, &p) in scores.iter().enumerate() {
                    acc += p * v_q8_f64[(t * kv_heads + kvh) * dim + d];
                }
                let g = f64::from(g_host[(r * heads + h) * dim + d]);
                let expected = ((acc / denom) * (1.0 / (1.0 + (-g).exp()))) as f32;
                let got = fp32_q8[(r * heads + h) * dim + d];
                let err = (got - expected).abs();
                assert!(err < 1e-6, "FP32 Q8_0 KV BLAS-Flash-GQA row {r} head {h} dim {d} err {err}");
            }
        }
    }

    // 3. Contrast check: enabling half_gemm=true routes q_per_kv=16 to FP16 FA2 WMMA, whose FP16
    //    rounding error is well above 1e-6 (proving assertion #1 catches any FP16 leakage).
    gpu.configure_gemm(2, true).unwrap();
    gpu.muse_gqa_attention_prefill(d_q.base(), d_k_full.base(), d_v_full.base(), ctx_len as u64, d_qp.base(), row0 as u64, 0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_full.base()).unwrap();
    let fp16_full = read_f32(&mut gpu, &d_out_full, rows * heads * dim);
    let d_fp16 = max_abs_diff(&fp16_full, &ref_full);
    assert!(d_fp16 > 2e-6 && d_fp16 < 2e-3, "unexpected FP16 FA2 diff {d_fp16}");
}

#[test]
fn muse_wide_q8_global_stage_matches_single_vector_bitwise() {
    let mut gpu = Backend::new(0, 512 << 20).expect("open GPU 0 for wide Q8 global stage test");
    gpu.wide_q8_wmma_decode().unwrap();
    let make_weights = |kind: u32, rows: usize, cols: usize| -> Vec<u8> {
        let rb = crate::formats::matrix_bytes(kind, 1, cols).unwrap();
        let mut bytes = vec![0u8; rows * rb];
        let mut state: u64 = 0x517cc1b727220a95 ^ u64::from(kind).wrapping_mul(0x9e3779b97f4a7c15) ^ cols as u64;
        let mut next_byte = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let scale_f16: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2a00];
        for r in 0..rows {
            let row = &mut bytes[r * rb..(r + 1) * rb];
            for b in row.iter_mut() {
                *b = next_byte();
            }
            match kind {
                8 => {
                    for blk in 0..(cols / 32) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        row[blk * 34..blk * 34 + 2].copy_from_slice(&d);
                    }
                }
                12 | 13 => {
                    let stride = if kind == 12 { 144 } else { 176 };
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let dm = scale_f16[(r + blk + 1) & 3].to_le_bytes();
                        let off = blk * stride;
                        row[off..off + 2].copy_from_slice(&d);
                        row[off + 2..off + 4].copy_from_slice(&dm);
                    }
                }
                14 => {
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 210 + 208;
                        row[off..off + 2].copy_from_slice(&d);
                    }
                }
                23 => {
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 136;
                        row[off..off + 2].copy_from_slice(&d);
                    }
                }
                _ => unreachable!(),
            }
        }
        bytes
    };

    // Test ALL 5 Q8-dot quant formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) across small/medium/wide
    // cols (256, 4096, 6656, 19968), non-multiple-of-16 tail rows (19), and V = 5, 6, 8, 9, 11, 16
    // (plus fused mixed-lanes [q, k] with output_stride == 0) to prove 100% bitwise parity with V = 1.
    let rows = 64usize;
    let d_scratch = gpu.buffer(16 << 20).unwrap();
    let d_out_v = gpu.buffer((16 * rows * 4) as u64).unwrap();
    let d_out1 = gpu.buffer((rows * 4) as u64).unwrap();

    for (cols, test_rows) in [(256usize, 19usize), (4096usize, 19usize), (6656usize, 64usize), (19968usize, 64usize)] {
        let x = det_vec(91 + cols as u64 + test_rows as u64, 16 * cols, 0.7);
        let d_x = upload_f32(&mut gpu, &x);

        for &kind in &[8u32, 12, 13, 14, 23] {
            let w = make_weights(kind, test_rows, cols);
            let d_w = gpu.upload_bytes(&w).unwrap();
            let mut ref_rows = Vec::with_capacity(16 * test_rows);
            for v in 0..16usize {
                gpu.linear(&d_w, kind, test_rows as u64, cols as u64, 0, d_x.at(v * cols), cols as u64, 1, d_out1.base(), test_rows as u64, &d_scratch).unwrap();
                ref_rows.extend_from_slice(&read_f32(&mut gpu, &d_out1, test_rows));
            }
            for vecs in [5usize, 6, 8, 9, 11, 16] {
                gpu.linear(&d_w, kind, test_rows as u64, cols as u64, 0, d_x.base(), cols as u64, vecs as u64, d_out_v.base(), test_rows as u64, &d_scratch).unwrap();
                let got = read_f32(&mut gpu, &d_out_v, vecs * test_rows);
                assert_eq!(&got[..], &ref_rows[..vecs * test_rows], "kind={kind} rows={test_rows} cols={cols} V={vecs} differed from n=1");
            }

            if cols == 6656 {
                // Mixed-row multi-matrix fusion with output_stride = 0 (like [q, k, v, gate]).
                let rows_b = 19usize;
                let rb = crate::formats::matrix_bytes(kind, 1, cols).unwrap();
                let d_wb = gpu.upload_bytes(&w[..rows_b * rb]).unwrap();
                let d_oa = gpu.buffer((16 * test_rows * 4) as u64).unwrap();
                let d_ob = gpu.buffer((16 * rows_b * 4) as u64).unwrap();
                for vecs in [5usize, 6, 11, 16] {
                    let items = [
                        crate::ops::Linear { weights: d_w, kind, rows: test_rows as u64, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_oa.base() },
                        crate::ops::Linear { weights: d_wb, kind, rows: rows_b as u64, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_ob.base() },
                    ];
                    gpu.linears(&items, vecs as u64, cols as u64, 0, &d_scratch).unwrap();
                    let got_a = read_f32(&mut gpu, &d_oa, vecs * test_rows);
                    let got_b = read_f32(&mut gpu, &d_ob, vecs * rows_b);
                    assert_eq!(&got_a[..], &ref_rows[..vecs * test_rows], "fused A kind={kind} V={vecs} differed");
                    for v in 0..vecs {
                        assert_eq!(&got_b[v * rows_b..(v + 1) * rows_b], &ref_rows[v * test_rows..v * test_rows + rows_b], "fused B kind={kind} V={vecs} v={v} differed");
                    }
                }
            }
        }
    }
}

#[test]
fn muse_vision_kernels_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("open GPU 0 for Muse-Glimmer vision op test");
    let rows = 8usize;
    let heads = 4usize;
    let head_dim = 16usize;
    let width = heads * head_dim; // 64
    let eps = 1e-5f32;

    // 1. LayerNorm
    let x = det_vec(201, rows * width, 1.0);
    let w = det_vec(202, width, 1.2);
    let b = det_vec(203, width, 0.5);
    let d_x = upload_f32(&mut gpu, &x);
    let d_w = upload_f32(&mut gpu, &w);
    let d_b = upload_f32(&mut gpu, &b);
    let d_ln = gpu.buffer((rows * width * 4) as u64).unwrap();
    gpu.muse_vision_layer_norm(d_x.base(), d_w.base(), d_b.base(), rows as u64, width as u64, eps, d_ln.base()).unwrap();
    let got_ln = read_f32(&mut gpu, &d_ln, rows * width);
    let mut ref_ln = vec![0.0f32; rows * width];
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let mean: f32 = row.iter().sum::<f32>() / width as f32;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..width {
            ref_ln[r * width + c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
    assert!(max_abs_diff(&got_ln, &ref_ln) < 1e-5, "vision ln err={}", max_abs_diff(&got_ln, &ref_ln));

    // 2. Bias + 2D RoPE + 2-window sparse attention
    let q = det_vec(204, rows * width, 0.5);
    let k = det_vec(205, rows * width, 0.5);
    let v = det_vec(206, rows * width, 0.5);
    let bq = det_vec(207, width, 0.2);
    let bk = det_vec(208, width, 0.2);
    let bv = det_vec(209, width, 0.2);
    let pos_w: Vec<i32> = (1..=rows as i32).collect();
    let pos_h: Vec<i32> = (0..rows as i32).map(|i| (i / 4) + 1).collect();
    let d_q = upload_f32(&mut gpu, &q);
    let d_k = upload_f32(&mut gpu, &k);
    let d_v = upload_f32(&mut gpu, &v);
    let d_bq = upload_f32(&mut gpu, &bq);
    let d_bk = upload_f32(&mut gpu, &bk);
    let d_bv = upload_f32(&mut gpu, &bv);
    let d_pw = upload_i32(&mut gpu, &pos_w);
    let d_ph = upload_i32(&mut gpu, &pos_h);
    let d_qh = gpu.buffer((rows * width * 2) as u64).unwrap();
    let d_kh = gpu.buffer((rows * width * 2) as u64).unwrap();
    let d_vh = gpu.buffer((rows * width * 2) as u64).unwrap();
    let d_scratch = gpu.buffer(4 << 20).unwrap();
    let d_out = gpu.buffer((rows * width * 4) as u64).unwrap();

    gpu.muse_vision_bias_rope_qkv(
        d_q.base(), d_k.base(), d_v.base(),
        d_bq.base(), d_bk.base(), d_bv.base(),
        d_pw.base(), d_ph.base(),
        rows as u64, heads as u64, head_dim as u64, 10_000.0,
        d_qh.base(), d_kh.base(), d_vh.base(),
    ).unwrap();
    gpu.muse_vision_attn(
        d_qh.base(), d_kh.base(), d_vh.base(),
        &[0, 4], &[4, 4],
        rows as u64, heads as u64, head_dim as u64,
        &d_scratch, d_out.base(),
    ).unwrap();
    let got_attn = read_f32(&mut gpu, &d_out, rows * width);

    // CPU reference for 2D RoPE + 2-window attention
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut qr = vec![0.0f32; rows * width];
    let mut kr = vec![0.0f32; rows * width];
    let mut vr = vec![0.0f32; rows * width];
    let pairs = head_dim / 2;
    let half_pairs = pairs / 2;
    for r in 0..rows {
        for h in 0..heads {
            for p in 0..pairs {
                let is_h = p >= half_pairs;
                let pidx = if is_h { p - half_pairs } else { p };
                let freq = 1.0f64 / 10_000.0f64.powf((2 * pidx) as f64 / (head_dim / 2) as f64);
                let ang = (if is_h { pos_h[r] } else { pos_w[r] }) as f64 * freq;
                let (s, c) = (ang.sin() as f32, ang.cos() as f32);
                let col = h * head_dim + 2 * p;
                let at = r * width + col;
                let (qa, qb) = (q[at] + bq[col], q[at + 1] + bq[col + 1]);
                qr[at] = (qa * c - qb * s) * scale;
                qr[at + 1] = (qb * c + qa * s) * scale;
                let (ka, kb) = (k[at] + bk[col], k[at + 1] + bk[col + 1]);
                kr[at] = ka * c - kb * s;
                kr[at + 1] = kb * c + ka * s;
                vr[at] = v[at] + bv[col];
                vr[at + 1] = v[at + 1] + bv[col + 1];
            }
        }
    }
    let mut ref_attn = vec![0.0f32; rows * width];
    for &(off, len) in &[(0usize, 4usize), (4, 4)] {
        for r in off..off + len {
            for h in 0..heads {
                let mut scores = vec![0.0f32; len];
                let mut m = f32::NEG_INFINITY;
                for j in 0..len {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qr[r * width + h * head_dim + d] * kr[(off + j) * width + h * head_dim + d];
                    }
                    m = m.max(dot);
                    scores[j] = dot;
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    denom += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for j in 0..len {
                        acc += scores[j] * vr[(off + j) * width + h * head_dim + d];
                    }
                    ref_attn[r * width + h * head_dim + d] = acc / denom;
                }
            }
        }
    }
    assert!(max_abs_diff(&got_attn, &ref_attn) < 2e-3, "vision attn err={}", max_abs_diff(&got_attn, &ref_attn));

    // 3. Channel-outer 2x2 pixel shuffle
    let gather: Vec<i32> = vec![3, 1, 2, 0, 7, 5, 6, 4];
    let d_g = upload_i32(&mut gpu, &gather);
    let d_ps = gpu.buffer((2 * width * 4 * 4) as u64).unwrap();
    gpu.muse_vision_pixel_shuffle(d_x.base(), d_g.base(), 2, width as u64, d_ps.base()).unwrap();
    let got_ps = read_f32(&mut gpu, &d_ps, 2 * width * 4);
    for o in 0..2usize {
        for c in 0..width {
            for s in 0..4usize {
                let src = gather[o * 4 + s] as usize;
                assert_eq!(got_ps[o * (4 * width) + c * 4 + s], x[src * width + c]);
            }
        }
    }
}

#[test]
fn muse_dense_q_wmma_all_formats_match_f32() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let rows = 96usize;
    let cols = 512usize;
    let scratch = gpu.buffer(16 << 20).unwrap();

    // Deterministic weights with small finite FP16 scales for F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS.
    let make_weights = |kind: u32, nrows: usize| -> Vec<u8> {
        let rb = crate::formats::matrix_bytes(kind, 1, cols).unwrap();
        let mut bytes = vec![0u8; nrows * rb];
        let mut state: u64 = 0x517cc1b727220a95 ^ u64::from(kind).wrapping_mul(0x9e3779b97f4a7c15);
        let mut next_byte = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let scale_f16: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2a00]; // 0.015625 .. 0.0390625
        for r in 0..nrows {
            let row = &mut bytes[r * rb..(r + 1) * rb];
            if kind == 1 {
                for c in 0..cols {
                    let v = (((r * 17 + c * 13) % 251) as f32 - 125.0) * 0.005;
                    let bits = crate::formats::f32_to_f16(v).to_le_bytes();
                    row[2 * c] = bits[0];
                    row[2 * c + 1] = bits[1];
                }
                continue;
            }
            for b in row.iter_mut() {
                *b = next_byte();
            }
            match kind {
                8 => {
                    for blk in 0..(cols / 32) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        row[blk * 34] = d[0];
                        row[blk * 34 + 1] = d[1];
                    }
                }
                12 | 13 => {
                    let stride = if kind == 12 { 144 } else { 176 };
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let dm = scale_f16[(r + blk + 1) & 3].to_le_bytes();
                        let off = blk * stride;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                        row[off + 2] = dm[0];
                        row[off + 3] = dm[1];
                    }
                }
                14 => {
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 210 + 208;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                    }
                }
                23 => {
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 136;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                    }
                }
                _ => unreachable!(),
            }
        }
        bytes
    };

    for &kind in &[1u32, 8, 12, 13, 14, 23] {
        let w_bytes = make_weights(kind, rows);
        let d_w = gpu.upload_bytes(&w_bytes).unwrap();
        for &steps in &[5usize, 12, 16] {
            let x = det_vec(100 + u64::from(kind) * 31 + steps as u64, steps * cols, 0.5);
            let d_x = upload_f32(&mut gpu, &x);
            let d_x_h = gpu.buffer((steps * cols * 2) as u64).unwrap();
            let d_out_wmma = gpu.buffer((steps * rows * 4) as u64).unwrap();
            let d_out_f16 = gpu.buffer((steps * rows * 4) as u64).unwrap();
            let d_out_f32 = gpu.buffer((steps * rows * 4) as u64).unwrap();

            gpu.half_rows(d_x.base(), cols as u64, cols as u64, steps as u64, d_x_h.base()).unwrap();
            let item = [crate::ops::Linear {
                weights: d_w,
                kind,
                rows: rows as u64,
                cols: cols as u64,
                first_row: 0,
                input: d_x.base(),
                output: d_out_wmma.base(),
            }];
            gpu.muse_wmma_linears(&item, steps as u64, cols as u64, rows as u64, &scratch).unwrap();
            gpu.linear_gemm_half(&d_w, kind, rows as u64, cols as u64, 0, d_x_h.base(), steps as u64, d_out_f16.base(), rows as u64, &scratch).unwrap();
            gpu.linear_gemm(&d_w, kind, rows as u64, cols as u64, 0, d_x.base(), cols as u64, steps as u64, d_out_f32.base(), rows as u64, &scratch, false).unwrap();

            let got = read_f32(&mut gpu, &d_out_wmma, steps * rows);
            let exp_f16 = read_f32(&mut gpu, &d_out_f16, steps * rows);
            let exp_f32 = read_f32(&mut gpu, &d_out_f32, steps * rows);
            let rms_f32 = (exp_f32.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / exp_f32.len() as f64).sqrt() as f32;
            let mut max_vs_f16 = 0.0f32;
            let mut max_vs_f32 = 0.0f32;
            for ((&a, &b16), &b32) in got.iter().zip(&exp_f16).zip(&exp_f32) {
                assert!(a.is_finite(), "kind={kind} steps={steps} non-finite {a}");
                max_vs_f16 = max_vs_f16.max((a - b16).abs());
                max_vs_f32 = max_vs_f32.max((a - b32).abs());
            }
            let rel_f16 = max_vs_f16 / rms_f32.max(1.0);
            let rel_f32 = max_vs_f32 / rms_f32.max(1.0);
            let f16_tol = if kind == 12 || kind == 13 { 1e-3 } else { 1e-4 };
            assert!(
                rel_f16 < f16_tol && rel_f32 < 2e-3,
                "muse_wmma_linears mismatch kind={kind} steps={steps}: max_vs_f16={max_vs_f16} (rel={rel_f16}), max_vs_f32={max_vs_f32} (rel={rel_f32}), rms={rms_f32}"
            );
        }
    }

    // Multi-matrix [q, k, v] fusion with output_stride = 0 (mixed row counts & mixed kinds).
    let steps = 16usize;
    let x = det_vec(777, steps * cols, 0.5);
    let d_x = upload_f32(&mut gpu, &x);
    let d_wq = gpu.upload_bytes(&make_weights(12, 1088)).unwrap();
    let d_wk = gpu.upload_bytes(&make_weights(12, 128)).unwrap();
    let d_wv = gpu.upload_bytes(&make_weights(14, 128)).unwrap();
    let d_oq = gpu.buffer((steps * 1088 * 4) as u64).unwrap();
    let d_ok = gpu.buffer((steps * 128 * 4) as u64).unwrap();
    let d_ov = gpu.buffer((steps * 128 * 4) as u64).unwrap();
    let items = [
        crate::ops::Linear { weights: d_wq, kind: 12, rows: 1088, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_oq.base() },
        crate::ops::Linear { weights: d_wk, kind: 12, rows: 128, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_ok.base() },
        crate::ops::Linear { weights: d_wv, kind: 14, rows: 128, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_ov.base() },
    ];
    gpu.muse_wmma_linears(&items, steps as u64, cols as u64, 0, &scratch).unwrap();
    for (w, kind, r, o) in [(&d_wq, 12u32, 1088usize, &d_oq), (&d_wk, 12, 128, &d_ok), (&d_wv, 14, 128, &d_ov)] {
        let d_ref = gpu.buffer((steps * r * 4) as u64).unwrap();
        gpu.linear_gemm(w, kind, r as u64, cols as u64, 0, d_x.base(), cols as u64, steps as u64, d_ref.base(), r as u64, &scratch, false).unwrap();
        let got = read_f32(&mut gpu, o, steps * r);
        let exp = read_f32(&mut gpu, &d_ref, steps * r);
        let rms = (exp.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / exp.len() as f64).sqrt() as f32;
        let diff = max_abs_diff(&got, &exp);
        assert!(diff / rms.max(1.0) < 2e-3, "fused kind={kind} rows={r} diff={diff} rms={rms}");
    }
}

#[test]
fn muse_argmax_and_topk_fast_paths_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let rows = 6usize;
    let cols = 10_003usize;
    let offset = 50_000u32;
    let mut logits = det_vec(901, rows * cols, 8.0);
    // Inject exact tie in row 0 to verify lowest-token-id tie-breaking.
    logits[1234] = 99.5;
    logits[5678] = 99.5;
    let d_logits = upload_f32(&mut gpu, &logits);
    let d_scratch = gpu.buffer((rows * (1024 + 64) * 8) as u64).unwrap();

    for &k in &[1usize, 16, 20, 64] {
        let d_vals = gpu.buffer((rows * k * 4) as u64).unwrap();
        let d_ids = gpu.buffer((rows * k * 4) as u64).unwrap();
        gpu.muse_topk_rows(
            d_logits.base(),
            rows as u64,
            cols as u64,
            k as u64,
            offset,
            &d_scratch,
            d_vals.base(),
            d_ids.base(),
        )
        .unwrap();
        let got_vals = read_f32(&mut gpu, &d_vals, rows * k);
        let mut got_ids = vec![0u32; rows * k];
        gpu.read_buffer(&d_ids, 0, &mut got_ids).unwrap();
        for r in 0..rows {
            let mut pairs: Vec<(f32, u32)> = logits[r * cols..(r + 1) * cols]
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, offset + i as u32))
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            pairs.truncate(k);
            for j in 0..k {
                assert_eq!(got_ids[r * k + j], pairs[j].1, "k={k} row={r} rank={j} id mismatch");
                assert_eq!(got_vals[r * k + j], pairs[j].0, "k={k} row={r} rank={j} val mismatch");
            }
        }
    }

    // Verify muse_topk_rows_z exact softmax partition sum Z across temperatures.
    let k = 64usize;
    let d_vals = gpu.buffer((rows * k * 4) as u64).unwrap();
    let d_ids = gpu.buffer((rows * k * 4) as u64).unwrap();
    let d_z = gpu.buffer((rows * 4) as u64).unwrap();
    for temp in [0.7f64, 1.0, 1.3] {
        let inv_t = (1.0 / temp) as f32;
        gpu.muse_topk_rows_z(
            d_logits.base(),
            rows as u64,
            cols as u64,
            k as u64,
            offset,
            inv_t,
            &d_scratch,
            d_vals.base(),
            d_ids.base(),
            d_z.base(),
        )
        .unwrap();
        let got_vals = read_f32(&mut gpu, &d_vals, rows * k);
        let got_z = read_f32(&mut gpu, &d_z, rows);
        for r in 0..rows {
            let row = &logits[r * cols..(r + 1) * cols];
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(got_vals[r * k], peak);
            let ref_z: f64 = row.iter().map(|&v| ((f64::from(v) - f64::from(peak)) * f64::from(inv_t)).exp()).sum();
            let rel = (f64::from(got_z[r]) - ref_z).abs() / ref_z;
            assert!(rel < 1e-5, "temp={temp} row={r} got_z={} ref_z={ref_z} rel={rel}", got_z[r]);
        }
    }

    // Stress-test radix-threshold + bitonic-sort top-K on real 65,536-col vocab shape with heavy ties,
    // all-equal row, cutoff tie across 500 elements, -INFINITY, and NaN entries.
    let stress_rows = 6usize;
    let stress_cols = 65_536usize;
    let mut stress = det_vec(909, stress_rows * stress_cols, 6.0);
    // Row 0: all elements identical 0.0f (forces all 4 radix passes + lockstep ascending sweep).
    for v in &mut stress[0..stress_cols] {
        *v = 0.0f32;
    }
    // Row 1: 20 elements strictly above 7.25, 500 elements tied at 7.25 (exact cutoff tie).
    for i in 0..20usize {
        stress[stress_cols + 5000 + i * 17] = 10.0 + i as f32 * 0.25;
    }
    for i in 0..500usize {
        stress[stress_cols + 100 + i * 97] = 7.25;
    }
    // Row 2: NaNs interspersed with finite values and -INFINITY.
    for i in (0..stress_cols).step_by(7) {
        stress[2 * stress_cols + i] = f32::NAN;
    }
    for i in (1..stress_cols).step_by(11) {
        stress[2 * stress_cols + i] = f32::NEG_INFINITY;
    }
    // Row 3: all NaNs (must output -INFINITY / u32::MAX cleanly).
    for v in &mut stress[3 * stress_cols..4 * stress_cols] {
        *v = f32::NAN;
    }
    // Row 4: 4,000 distinct values tightly clustered in [4.0, 4.1) sharing the exact same top-10-bit
    // radix bin (forces pass 0 -> pass 1 -> pass 2 refinement across every tile).
    for i in 0..stress_cols {
        stress[4 * stress_cols + i] = if i % 16 == 0 {
            4.0 + ((i / 16) as f32) * 2.0e-5
        } else {
            -2.0 - (i as f32) * 1.0e-5
        };
    }
    let d_stress = upload_f32(&mut gpu, &stress);
    let d_s_scratch = gpu.buffer((stress_rows * (1024 + 64) * 8) as u64).unwrap();
    for &sk in &[32usize, 64] {
        let d_sv = gpu.buffer((stress_rows * sk * 4) as u64).unwrap();
        let d_si = gpu.buffer((stress_rows * sk * 4) as u64).unwrap();
        let d_sz = gpu.buffer((stress_rows * 4) as u64).unwrap();
        gpu.muse_topk_rows_z(
            d_stress.base(),
            stress_rows as u64,
            stress_cols as u64,
            sk as u64,
            offset,
            1.0,
            &d_s_scratch,
            d_sv.base(),
            d_si.base(),
            d_sz.base(),
        )
        .unwrap();
        let got_v = read_f32(&mut gpu, &d_sv, stress_rows * sk);
        let mut got_i = vec![0u32; stress_rows * sk];
        gpu.read_buffer(&d_si, 0, &mut got_i).unwrap();
        let got_z = read_f32(&mut gpu, &d_sz, stress_rows);
        for r in 0..stress_rows {
            let row = &stress[r * stress_cols..(r + 1) * stress_cols];
            let mut pairs: Vec<(f32, u32)> = row
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_nan())
                .map(|(i, &v)| (if v == 0.0 { 0.0 } else { v }, offset + i as u32))
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            pairs.truncate(sk);
            for j in 0..sk {
                let (exp_v, exp_id) = pairs.get(j).copied().unwrap_or((f32::NEG_INFINITY, u32::MAX));
                assert_eq!(got_i[r * sk + j], exp_id, "stress k={sk} row={r} rank={j} id mismatch");
                assert_eq!(got_v[r * sk + j], exp_v, "stress k={sk} row={r} rank={j} val mismatch");
            }
            if r != 3 {
                let peak = pairs[0].0;
                let ref_z: f64 = row
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|&v| (f64::from(v) - f64::from(peak)).exp())
                    .sum();
                let rel = (f64::from(got_z[r]) - ref_z).abs() / ref_z.max(1.0);
                assert!(rel < 1e-5, "stress k={sk} row={r} got_z={} ref_z={ref_z} rel={rel}", got_z[r]);
            } else {
                assert_eq!(got_z[r], 0.0);
            }
        }
    }
}

#[test]
fn muse_gemv_q8_wmma_bitwise_parity_all_formats() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.wide_q8_wmma_decode().unwrap();
    let scratch = gpu.buffer(16 << 20).unwrap();

    let make_weights = |kind: u32, nrows: usize, ncols: usize| -> Vec<u8> {
        let rb = crate::formats::matrix_bytes(kind, 1, ncols).unwrap();
        let mut bytes = vec![0u8; nrows * rb];
        let mut state: u64 = 0x3141592653589793 ^ u64::from(kind).wrapping_mul(0x9e3779b97f4a7c15) ^ (ncols as u64);
        let mut next_byte = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let scale_f16: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2a00];
        for r in 0..nrows {
            let row = &mut bytes[r * rb..(r + 1) * rb];
            for b in row.iter_mut() {
                *b = next_byte();
            }
            match kind {
                8 => {
                    for blk in 0..(ncols / 32) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        row[blk * 34] = d[0];
                        row[blk * 34 + 1] = d[1];
                    }
                }
                12 | 13 => {
                    let stride = if kind == 12 { 144 } else { 176 };
                    for blk in 0..(ncols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let dm = scale_f16[(r + blk + 1) & 3].to_le_bytes();
                        let off = blk * stride;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                        row[off + 2] = dm[0];
                        row[off + 3] = dm[1];
                    }
                }
                14 => {
                    for blk in 0..(ncols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 210 + 208;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                    }
                }
                23 => {
                    for blk in 0..(ncols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 136;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                    }
                }
                _ => unreachable!(),
            }
        }
        bytes
    };

    let rows = 80usize;
    for &cols in &[4096usize, 8192usize] {
        for &kind in &[8u32, 12, 13, 14, 23] {
            let w_bytes = make_weights(kind, rows, cols);
            let d_w = gpu.upload_bytes(&w_bytes).unwrap();
            let x = det_vec(5100 + u64::from(kind) * 43 + cols as u64, 16 * cols, 0.5);
            let d_x = upload_f32(&mut gpu, &x);
            let d_out1 = gpu.buffer((rows * 4) as u64).unwrap();
            let d_outv = gpu.buffer((16 * rows * 4) as u64).unwrap();

            let mut ref_1 = Vec::with_capacity(16 * rows);
            for t in 0..16usize {
                gpu.linear_gemm(&d_w, kind, rows as u64, cols as u64, 0, d_x.at(t * cols), cols as u64, 1, d_out1.base(), rows as u64, &scratch, true).unwrap();
                ref_1.extend_from_slice(&read_f32(&mut gpu, &d_out1, rows));
            }
            for &steps in &[5usize, 6, 8, 12, 16] {
                gpu.linear_gemm(&d_w, kind, rows as u64, cols as u64, 0, d_x.base(), cols as u64, steps as u64, d_outv.base(), rows as u64, &scratch, true).unwrap();
                let got = read_f32(&mut gpu, &d_outv, steps * rows);
                assert_eq!(
                    &got[..],
                    &ref_1[..steps * rows],
                    "gemv_q8_wmma kind={kind} cols={cols} steps={steps} differed bitwise from steps=1"
                );
            }
        }
    }
}

#[test]
fn muse_gqa_long_context_dynamic_splitk_matches_cpu_and_parity() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let heads = 16usize;
    let kv_heads = 1usize; // q_per_kv = 16 (G_PER_WARP = 2, matching real Muse-Glimmer 32Q/2KV and 16Q/1KV!)
    let q_per_kv = heads / kv_heads;
    let dim = 128usize;
    let ctx_len = 8208usize; // exercises dynamic split-K across active=1 (pos 120), active=8 (SWA 2048), active=33 (pos 8192)
    let window = 2048usize;
    let ring_rows = window + 32;
    let scale = 1.0f32 / (dim as f32).sqrt();

    let k_f32 = det_vec(1201, ctx_len * kv_heads * dim, 0.35);
    let v_f32 = det_vec(1202, ctx_len * kv_heads * dim, 0.35);
    let d_k_full = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_v_full = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_k_swa = gpu.buffer((ring_rows * kv_heads * dim * 2) as u64).unwrap();
    let d_v_swa = gpu.buffer((ring_rows * kv_heads * dim * 2) as u64).unwrap();
    let d_kf = upload_f32(&mut gpu, &k_f32);
    let d_vf = upload_f32(&mut gpu, &v_f32);
    let all_pos: Vec<i32> = (0..ctx_len as i32).collect();
    let d_all_pos = upload_i32(&mut gpu, &all_pos);
    gpu.muse_kv_append(d_kf.base(), d_vf.base(), d_all_pos.base(), ctx_len as u64, kv_heads as u64, dim as u64, d_k_full.base(), d_v_full.base(), ctx_len as u64, false).unwrap();
    gpu.muse_kv_append(d_kf.base(), d_vf.base(), d_all_pos.base(), ctx_len as u64, kv_heads as u64, dim as u64, d_k_swa.base(), d_v_swa.base(), ring_rows as u64, true).unwrap();

    // 64-split scratch sized for 16 verify rows (matches engine.rs::Work::attn_scratch).
    let d_scratch = gpu.buffer((16 * heads * 64 * (dim + 2) * 4) as u64).unwrap();
    let d_out_v = gpu.buffer((16 * heads * dim * 4) as u64).unwrap();
    let d_out_1 = gpu.buffer((heads * dim * 4) as u64).unwrap();

    for (tag, base_pos, win, k_buf, v_buf, cache_rows) in [
        ("short_full", 120usize, 0usize, &d_k_full, &d_v_full, ctx_len),
        ("long_full", 8192usize, 0usize, &d_k_full, &d_v_full, ctx_len),
        ("long_swa", 8192usize, window, &d_k_swa, &d_v_swa, ring_rows),
    ] {
        let q = det_vec(1300 + base_pos as u64 + win as u64, 16 * heads * dim, 0.5);
        let gate = det_vec(1400 + base_pos as u64 + win as u64, 16 * heads * dim, 0.7);
        let qpos: Vec<i32> = (0..16).map(|r| (base_pos + r) as i32).collect();
        let d_q = upload_f32(&mut gpu, &q);
        let d_g = upload_f32(&mut gpu, &gate);
        let d_qp = upload_i32(&mut gpu, &qpos);

        // Bitwise parity: rows=6 and rows=16 must match rows=1 bit-for-bit!
        let mut ref_1 = Vec::with_capacity(16 * heads * dim);
        for r in 0..16usize {
            gpu.muse_gqa_attention(d_q.at(r * heads * dim), k_buf.base(), v_buf.base(), cache_rows as u64, d_qp.at(r), win as u64, Some(d_g.at(r * heads * dim)), 1, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_1.base()).unwrap();
            ref_1.extend_from_slice(&read_f32(&mut gpu, &d_out_1, heads * dim));
        }
        for verify_n in [2usize, 3, 5, 6, 8, 11, 16] {
            gpu.muse_gqa_attention(d_q.base(), k_buf.base(), v_buf.base(), cache_rows as u64, d_qp.base(), win as u64, Some(d_g.base()), verify_n as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_v.base()).unwrap();
            let got = read_f32(&mut gpu, &d_out_v, verify_n * heads * dim);
            assert_eq!(&got[..], &ref_1[..verify_n * heads * dim], "{tag} verify_n={verify_n} differed bitwise from n=1");
        }

        // Spot-check row 0 head 0 against exact CPU f64 softmax reference.
        let nk = base_pos + 1;
        let sp = if win > 0 && nk > win { nk - win } else { 0 };
        let mut scores = Vec::with_capacity(nk - sp);
        let mut max_s = f64::NEG_INFINITY;
        for t in sp..nk {
            let mut dot = 0.0f64;
            for d in 0..dim {
                let qv = f64::from(q[d]) * f64::from(scale);
                let kv = f64::from(crate::formats::f16_to_f32(crate::formats::f32_to_f16(k_f32[(t * kv_heads) * dim + d])));
                dot += qv * kv;
            }
            max_s = max_s.max(dot);
            scores.push(dot);
        }
        let mut denom = 0.0f64;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            denom += *s;
        }
        let mut max_err = 0.0f32;
        for d in 0..dim {
            let mut acc = 0.0f64;
            for (idx, &w) in scores.iter().enumerate() {
                let t = sp + idx;
                let vv = f64::from(crate::formats::f16_to_f32(crate::formats::f32_to_f16(v_f32[(t * kv_heads) * dim + d])));
                acc += w * vv;
            }
            let sig = 1.0f64 / (1.0 + (-f64::from(gate[d])).exp());
            let exp_v = (acc / denom * sig) as f32;
            max_err = max_err.max((ref_1[d] - exp_v).abs());
        }
        assert!(max_err < 2e-3, "{tag} long-context GQA CPU err={max_err}");
        let _ = q_per_kv;
    }
}

#[test]
fn muse_swiglu_half_matches_cpu_f16() {
    let mut gpu = Backend::new(0, 64 << 20).expect("GPU device 0 required");
    for (rows, width) in [(17usize, 259usize), (64usize, 1024usize)] {
        let count = rows * width;
        let gate = det_vec(1501 + rows as u64, count, 1.2);
        let up = det_vec(1601 + width as u64, count, 1.1);
        let d_g = upload_f32(&mut gpu, &gate);
        let d_u = upload_f32(&mut gpu, &up);
        let d_out = gpu.buffer((count * 2) as u64).unwrap();
        gpu.muse_swiglu_half(d_g.base(), d_u.base(), rows as u64, width as u64, d_out.base()).unwrap();
        let mut got_h = vec![0u16; count];
        gpu.read_buffer(&d_out, 0, &mut got_h).unwrap();
        let mut max_err = 0.0f32;
        for i in 0..count {
            let g = gate[i];
            let expected = crate::formats::f16_to_f32(crate::formats::f32_to_f16((g / (1.0 + (-g).exp())) * up[i]));
            let got = crate::formats::f16_to_f32(got_h[i]);
            max_err = max_err.max((got - expected).abs());
        }
        assert!(max_err <= 2e-3, "rows={rows} width={width} max_err={max_err}");
    }

    // Regression: shared FP16 activation casts (`half_rows` scalar + vec4 and `muse_swiglu_half`)
    // saturate out-of-range finite values to +/-65,504 instead of +/-Inf while preserving NaN.
    for (rows, cols) in [(2usize, 6usize), (4usize, 16usize)] {
        let mut x = vec![1.5f32; rows * cols];
        x[0] = 100_000.0;
        x[1] = -90_000.0;
        x[2] = f32::NAN;
        x[3] = 65_504.0;
        let d_x = upload_f32(&mut gpu, &x);
        let d_h = gpu.buffer((x.len() * 2) as u64).unwrap();
        gpu.half_rows(d_x.base(), cols as u64, cols as u64, rows as u64, d_h.base()).unwrap();
        let mut got_h = vec![0u16; x.len()];
        gpu.read_buffer(&d_h, 0, &mut got_h).unwrap();
        assert_eq!(crate::formats::f16_to_f32(got_h[0]), 65_504.0, "half_rows +overflow");
        assert_eq!(crate::formats::f16_to_f32(got_h[1]), -65_504.0, "half_rows -overflow");
        assert!(crate::formats::f16_to_f32(got_h[2]).is_nan(), "half_rows must preserve NaN");
        assert_eq!(crate::formats::f16_to_f32(got_h[3]), 65_504.0, "half_rows exact max");
        assert_eq!(crate::formats::f16_to_f32(got_h[4]), 1.5, "half_rows in-range");
    }
    {
        let gate = vec![400.0f32, 400.0, f32::NAN, 1.0, 400.0];
        let up = vec![250.0f32, -250.0, 1.0, 2.0, 250.0];
        let d_g = upload_f32(&mut gpu, &gate);
        let d_u = upload_f32(&mut gpu, &up);
        let d_h = gpu.buffer((gate.len() * 2) as u64).unwrap();
        gpu.muse_swiglu_half(d_g.base(), d_u.base(), 1, gate.len() as u64, d_h.base()).unwrap();
        let mut got_h = vec![0u16; gate.len()];
        gpu.read_buffer(&d_h, 0, &mut got_h).unwrap();
        assert_eq!(crate::formats::f16_to_f32(got_h[0]), 65_504.0, "muse_swiglu_half +overflow");
        assert_eq!(crate::formats::f16_to_f32(got_h[1]), -65_504.0, "muse_swiglu_half -overflow");
        assert!(crate::formats::f16_to_f32(got_h[2]).is_nan(), "muse_swiglu_half must preserve NaN");
        assert!(crate::formats::f16_to_f32(got_h[3]).is_finite());
        assert_eq!(crate::formats::f16_to_f32(got_h[4]), 65_504.0, "muse_swiglu_half tail +overflow");
    }
}

/// LoRA adapter kernels (`muse_lora_add`, `muse_swiglu_lora_a`, and fused `muse_wmma_linear_lora`) against F64 host references:
/// F32 and FP16 inputs, ranks 1, 3, and 16, one row and prefill rows, unaligned dimensions, and additive semantics on `out`.
#[test]
fn muse_lora_add_matches_cpu() {
    let mut gpu = Backend::new(0, 64 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    for (rows, cols, rank, width, half) in [
        (1usize, 2048usize, 1usize, 6656usize, false),
        (16, 9984, 1, 6656, false),
        (5, 4097, 3, 777, false),
        (6, 2048, 16, 6656, false),
        (300, 9984, 1, 6656, true),
        (33, 1000, 3, 513, true),
    ] {
        let x = det_vec(1701 + rows as u64, rows * cols, 1.0);
        let a = det_vec(1801 + cols as u64, rank * cols, 0.05);
        let b_raw = det_vec(1901 + width as u64, width * rank, 0.5);
        let before = det_vec(2001 + rank as u64, rows * width, 2.0);
        let scale = 1.1f32;
        // Transposed and pre-scaled B: [rank, width]
        let mut b_t = vec![0.0f32; rank * width];
        for e in 0..width {
            for k in 0..rank {
                b_t[k * width + e] = b_raw[e * rank + k] * scale;
            }
        }
        let xs: Vec<f32> = if half {
            x.iter().map(|&v| crate::formats::f16_to_f32(crate::formats::f32_to_f16(v))).collect()
        } else {
            x.clone()
        };
        let d_x = if half {
            let bits: Vec<u16> = x.iter().map(|&v| crate::formats::f32_to_f16(v)).collect();
            let buffer = gpu.buffer((bits.len() * 2) as u64).unwrap();
            gpu.write_buffer(&buffer, 0, &bits).unwrap();
            buffer
        } else {
            upload_f32(&mut gpu, &x)
        };
        let d_a = upload_f32(&mut gpu, &a);
        let d_b = upload_f32(&mut gpu, &b_t);
        let d_out = upload_f32(&mut gpu, &before);
        let d_t = gpu.buffer((rows * rank * 4) as u64).unwrap();
        gpu.muse_lora_add(
            d_x.base(),
            half,
            rows as u64,
            cols as u64,
            d_a.base(),
            d_b.base(),
            rank as u64,
            width as u64,
            d_out.base(),
            d_t.base(),
        )
        .unwrap();
        let got = read_f32(&mut gpu, &d_out, rows * width);
        let mut max_rel = 0.0f64;
        for t in 0..rows {
            let ax: Vec<f64> = (0..rank)
                .map(|k| (0..cols).map(|c| f64::from(a[k * cols + c]) * f64::from(xs[t * cols + c])).sum())
                .collect();
            for e in 0..width {
                let term: f64 = (0..rank).map(|k| f64::from(b_raw[e * rank + k]) * ax[k]).sum::<f64>() * f64::from(scale);
                let expected = f64::from(before[t * width + e]) + term;
                let error = (f64::from(got[t * width + e]) - expected).abs() / (1.0 + term.abs());
                max_rel = max_rel.max(error);
            }
        }
        assert!(max_rel <= 1e-4, "rows={rows} cols={cols} rank={rank} width={width} half={half}: {max_rel}");
    }

    // Fused SwiGLU + LoRA A projection (both fused rank <= 8 and fallback rank > 8)
    for (rows, cols, rank) in [(1usize, 9984usize, 1usize), (6, 9984, 4), (4, 1024, 12)] {
        let gate = det_vec(2101 + rows as u64, rows * cols, 2.0);
        let up = det_vec(2201 + rank as u64, rows * cols, 1.5);
        let a = det_vec(2301 + cols as u64, rank * cols, 0.05);
        let d_gate = upload_f32(&mut gpu, &gate);
        let d_up = upload_f32(&mut gpu, &up);
        let d_a = upload_f32(&mut gpu, &a);
        let d_hidden = gpu.buffer((rows * cols * 4) as u64).unwrap();
        let d_t = gpu.buffer((rows * rank * 4) as u64).unwrap();
        gpu.muse_swiglu_lora_a(
            d_gate.base(),
            d_up.base(),
            rows as u64,
            cols as u64,
            d_a.base(),
            rank as u64,
            d_hidden.base(),
            d_t.base(),
        )
        .unwrap();
        let got_h = read_f32(&mut gpu, &d_hidden, rows * cols);
        let got_t = read_f32(&mut gpu, &d_t, rows * rank);
        let mut max_h = 0.0f64;
        let mut max_t = 0.0f64;
        for r in 0..rows {
            let mut h_ref = vec![0.0f64; cols];
            for c in 0..cols {
                let g = f64::from(gate[r * cols + c]);
                let u = f64::from(up[r * cols + c]);
                let hv = (g / (1.0 + (-g).exp())) * u;
                h_ref[c] = hv;
                let err = (f64::from(got_h[r * cols + c]) - hv).abs() / (1.0 + hv.abs());
                max_h = max_h.max(err);
            }
            for k in 0..rank {
                let tv: f64 = (0..cols).map(|c| f64::from(a[k * cols + c]) * h_ref[c]).sum();
                let err = (f64::from(got_t[r * rank + k]) - tv).abs() / (1.0 + tv.abs());
                max_t = max_t.max(err);
            }
        }
        assert!(max_h <= 1e-5, "swiglu_lora_a hidden rows={rows} cols={cols} rank={rank}: {max_h}");
        assert!(max_t <= 1e-4, "swiglu_lora_a t rows={rows} cols={cols} rank={rank}: {max_t}");
    }

    // Fused WMMA linear + LoRA epilogue matches separate linear + muse_lora_add
    let scratch = gpu.buffer(16 << 20).unwrap();
    for (rows, cols, width, rank) in [(1usize, 256usize, 128usize, 1usize), (6, 512, 256, 3)] {
        let x = det_vec(2401 + rows as u64, rows * cols, 0.5);
        let w_f32 = det_vec(2501 + width as u64, width * cols, 0.25);
        let w_f16: Vec<u16> = w_f32.iter().map(|&v| crate::formats::f32_to_f16(v)).collect();
        let a = det_vec(2601 + rank as u64, rank * cols, 0.1);
        let b_t = det_vec(2701 + width as u64, rank * width, 0.3);
        let d_w = gpu.buffer((w_f16.len() * 2) as u64).unwrap();
        gpu.write_buffer(&d_w, 0, &w_f16).unwrap();
        let d_x = upload_f32(&mut gpu, &x);
        let d_a = upload_f32(&mut gpu, &a);
        let d_b = upload_f32(&mut gpu, &b_t);
        let d_t = gpu.buffer((rows * rank * 4) as u64).unwrap();
        let d_ref = gpu.buffer((rows * width * 4) as u64).unwrap();
        let d_fused = gpu.buffer((rows * width * 4) as u64).unwrap();
        let item = [crate::ops::Linear {
            weights: d_w.slice(0, d_w.bytes),
            kind: 1,
            rows: width as u64,
            cols: cols as u64,
            first_row: 0,
            input: d_x.base(),
            output: d_ref.base(),
        }];
        gpu.muse_wmma_linears(&item, rows as u64, cols as u64, width as u64, &scratch).unwrap();
        gpu.muse_lora_add(d_x.base(), false, rows as u64, cols as u64, d_a.base(), d_b.base(), rank as u64, width as u64, d_ref.base(), d_t.base()).unwrap();
        gpu.muse_lora_proj_a(d_x.base(), false, rows as u64, cols as u64, d_a.base(), rank as u64, d_t.base()).unwrap();
        gpu.muse_wmma_linear_lora(&d_w, 1, width as u64, cols as u64, d_x.base(), rows as u64, d_fused.base(), d_b.base(), d_t.base(), rank as u64, &scratch).unwrap();
        let ref_out = read_f32(&mut gpu, &d_ref, rows * width);
        let fused_out = read_f32(&mut gpu, &d_fused, rows * width);
        let max_diff = ref_out
            .iter()
            .zip(&fused_out)
            .map(|(&r, &f)| (f64::from(r) - f64::from(f)).abs() / (1.0 + f64::from(r).abs()))
            .fold(0.0f64, f64::max);
        assert!(max_diff <= 1e-4, "wmma_linear_lora rows={rows} cols={cols} width={width} rank={rank}: {max_diff}");
    }
}

#[test]
fn muse_prefill_q8_wmma_all_formats_match_f32() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let rows = 131usize; // non-multiple of 64 to exercise N-tail masking
    let cols = 512usize;
    let steps = 73usize; // non-multiple of 64 to exercise M-tail masking (> 16 -> prefill path)
    let scratch = gpu.buffer(16 << 20).unwrap();

    let make_weights = |kind: u32, nrows: usize, ncols: usize| -> Vec<u8> {
        let rb = crate::formats::matrix_bytes(kind, 1, ncols).unwrap();
        let mut bytes = vec![0u8; nrows * rb];
        let mut state: u64 = 0x517cc1b727220a95 ^ u64::from(kind).wrapping_mul(0x9e3779b97f4a7c15) ^ (ncols as u64);
        let mut next_byte = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let scale_f16: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2a00];
        for r in 0..nrows {
            let row = &mut bytes[r * rb..(r + 1) * rb];
            for b in row.iter_mut() {
                *b = next_byte();
            }
            match kind {
                8 => {
                    for blk in 0..(ncols / 32) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        row[blk * 34] = d[0];
                        row[blk * 34 + 1] = d[1];
                    }
                }
                12 | 13 => {
                    let stride = if kind == 12 { 144 } else { 176 };
                    for blk in 0..(ncols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let dm = scale_f16[(r + blk + 1) & 3].to_le_bytes();
                        let off = blk * stride;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                        row[off + 2] = dm[0];
                        row[off + 3] = dm[1];
                    }
                }
                14 => {
                    for blk in 0..(ncols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 210 + 208;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                    }
                }
                23 => {
                    for blk in 0..(ncols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 136;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                    }
                }
                _ => unreachable!(),
            }
        }
        bytes
    };

    for &kind in &[8u32, 12, 13, 14, 23] {
        let w_bytes = make_weights(kind, rows, cols);
        let d_w = gpu.upload_bytes(&w_bytes).unwrap();
        let x = det_vec(2100 + u64::from(kind) * 37, steps * cols, 0.5);
        let d_x = upload_f32(&mut gpu, &x);
        let d_out = gpu.buffer((steps * rows * 4) as u64).unwrap();
        let d_ref = gpu.buffer((steps * rows * 4) as u64).unwrap();
        let item = [crate::ops::Linear {
            weights: d_w,
            kind,
            rows: rows as u64,
            cols: cols as u64,
            first_row: 0,
            input: d_x.base(),
            output: d_out.base(),
        }];
        gpu.muse_wmma_linears(&item, steps as u64, cols as u64, rows as u64, &scratch).unwrap();
        gpu.linear_gemm(&d_w, kind, rows as u64, cols as u64, 0, d_x.base(), cols as u64, steps as u64, d_ref.base(), rows as u64, &scratch, false).unwrap();

        let got = read_f32(&mut gpu, &d_out, steps * rows);
        let exp = read_f32(&mut gpu, &d_ref, steps * rows);
        let rms = (exp.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / exp.len() as f64).sqrt() as f32;
        let diff = max_abs_diff(&got, &exp);
        // Q8_1 activation quantization has ~1/127 per-32-group rounding, so relative max error stays well under 2.5%.
        assert!(
            diff / rms.max(1.0) < 3e-2,
            "muse_prefill_q8_wmma kind={kind} mismatch: diff={diff} rms={rms} rel={}",
            diff / rms.max(1.0)
        );

        // Batch-size invariance: 256 steps in one call must match 128 + 128 steps bit-for-bit!
        let x256 = det_vec(2200 + u64::from(kind) * 41, 256 * cols, 0.5);
        let d_x256 = upload_f32(&mut gpu, &x256);
        let d_o256 = gpu.buffer((256 * rows * 4) as u64).unwrap();
        let d_osplit = gpu.buffer((256 * rows * 4) as u64).unwrap();
        let item256 = [crate::ops::Linear {
            weights: d_w, kind, rows: rows as u64, cols: cols as u64, first_row: 0,
            input: d_x256.base(), output: d_o256.base(),
        }];
        gpu.muse_wmma_linears(&item256, 256, cols as u64, rows as u64, &scratch).unwrap();
        let item_a = [crate::ops::Linear {
            weights: d_w, kind, rows: rows as u64, cols: cols as u64, first_row: 0,
            input: d_x256.base(), output: d_osplit.base(),
        }];
        let item_b = [crate::ops::Linear {
            weights: d_w, kind, rows: rows as u64, cols: cols as u64, first_row: 0,
            input: d_x256.at(128 * cols), output: d_osplit.at(128 * rows),
        }];
        gpu.muse_wmma_linears(&item_a, 128, cols as u64, rows as u64, &scratch).unwrap();
        gpu.muse_wmma_linears(&item_b, 128, cols as u64, rows as u64, &scratch).unwrap();
        assert_eq!(
            read_f32(&mut gpu, &d_o256, 256 * rows),
            read_f32(&mut gpu, &d_osplit, 256 * rows),
            "muse_prefill_q8_wmma kind={kind} was not bitwise invariant to batch splitting"
        );
    }

    // Multi-matrix [q, k, v, gate] shared-input fusion with output_stride = 0 and mixed kinds.
    let d_x = upload_f32(&mut gpu, &det_vec(2300, steps * cols, 0.5));
    let d_wq = gpu.upload_bytes(&make_weights(12, 131, cols)).unwrap();
    let d_wk = gpu.upload_bytes(&make_weights(13, 64, cols)).unwrap();
    let d_wv = gpu.upload_bytes(&make_weights(14, 67, cols)).unwrap();
    let d_wg = gpu.upload_bytes(&make_weights(23, 131, cols)).unwrap();
    let d_oq = gpu.buffer((steps * 131 * 4) as u64).unwrap();
    let d_ok = gpu.buffer((steps * 64 * 4) as u64).unwrap();
    let d_ov = gpu.buffer((steps * 67 * 4) as u64).unwrap();
    let d_og = gpu.buffer((steps * 131 * 4) as u64).unwrap();
    let items = [
        crate::ops::Linear { weights: d_wq, kind: 12, rows: 131, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_oq.base() },
        crate::ops::Linear { weights: d_wk, kind: 13, rows: 64, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_ok.base() },
        crate::ops::Linear { weights: d_wv, kind: 14, rows: 67, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_ov.base() },
        crate::ops::Linear { weights: d_wg, kind: 23, rows: 131, cols: cols as u64, first_row: 0, input: d_x.base(), output: d_og.base() },
    ];
    gpu.muse_wmma_linears(&items, steps as u64, cols as u64, 0, &scratch).unwrap();
    for (w, kind, r, o) in [(&d_wq, 12u32, 131usize, &d_oq), (&d_wk, 13, 64, &d_ok), (&d_wv, 14, 67, &d_ov), (&d_wg, 23, 131, &d_og)] {
        let d_ref = gpu.buffer((steps * r * 4) as u64).unwrap();
        gpu.linear_gemm(w, kind, r as u64, cols as u64, 0, d_x.base(), cols as u64, steps as u64, d_ref.base(), r as u64, &scratch, false).unwrap();
        let got = read_f32(&mut gpu, o, steps * r);
        let exp = read_f32(&mut gpu, &d_ref, steps * r);
        let rms = (exp.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / exp.len() as f64).sqrt() as f32;
        let diff = max_abs_diff(&got, &exp);
        assert!(diff / rms.max(1.0) < 3e-2, "fused prefill kind={kind} rows={r} diff={diff} rms={rms}");
    }
}

#[test]
fn muse_gqa_prefill_wmma_matches_cpu_and_batch_invariant() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let heads = 16usize;
    let kv_heads = 1usize; // q_per_kv = 16 -> exercises muse_gqa_prefill_wmma_kernel
    let dim = 128usize;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let ctx_len = 137usize;
    let q_rows = 73usize; // non-multiple of 4 & 32
    let base_pos = ctx_len - q_rows; // 64
    let window = 48usize;
    let ring_rows = window + q_rows; // 121 < 137 -> ring wrap-around without overwriting active batch window

    let k_all = det_vec(2401, ctx_len * kv_heads * dim, 0.35);
    let v_all = det_vec(2402, ctx_len * kv_heads * dim, 0.35);
    let q_all = det_vec(2403, q_rows * heads * dim, 0.45);
    let gate_all = det_vec(2404, q_rows * heads * dim, 0.65);
    let all_pos: Vec<i32> = (0..ctx_len as i32).collect();
    let q_pos: Vec<i32> = (base_pos..ctx_len).map(|p| p as i32).collect();

    let d_ka = upload_f32(&mut gpu, &k_all);
    let d_va = upload_f32(&mut gpu, &v_all);
    let d_pa = upload_i32(&mut gpu, &all_pos);
    let d_q = upload_f32(&mut gpu, &q_all);
    let d_g = upload_f32(&mut gpu, &gate_all);
    let d_qp = upload_i32(&mut gpu, &q_pos);

    let d_k_full = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_v_full = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_k_swa = gpu.buffer((ring_rows * kv_heads * dim * 2) as u64).unwrap();
    let d_v_swa = gpu.buffer((ring_rows * kv_heads * dim * 2) as u64).unwrap();
    gpu.muse_kv_append(d_ka.base(), d_va.base(), d_pa.base(), ctx_len as u64, kv_heads as u64, dim as u64, d_k_full.base(), d_v_full.base(), ctx_len as u64, false).unwrap();
    for (r0, rc) in [(0usize, ring_rows), (ring_rows, ctx_len - ring_rows)] {
        gpu.muse_kv_append(
            d_ka.at(r0 * kv_heads * dim), d_va.at(r0 * kv_heads * dim), d_pa.at(r0),
            rc as u64, kv_heads as u64, dim as u64, d_k_swa.base(), d_v_swa.base(), ring_rows as u64, true,
        ).unwrap();
    }

    let d_out = gpu.buffer((q_rows * heads * dim * 4) as u64).unwrap();
    let d_out_split = gpu.buffer((q_rows * heads * dim * 4) as u64).unwrap();

    for (tag, win, k_buf, v_buf, cache_rows) in [
        ("full", 0usize, &d_k_full, &d_v_full, ctx_len),
        ("swa", window, &d_k_swa, &d_v_swa, ring_rows),
    ] {
        gpu.muse_gqa_attention_prefill(
            d_q.base(), k_buf.base(), v_buf.base(), cache_rows as u64,
            d_qp.base(), base_pos as u64, win as u64, Some(d_g.base()),
            q_rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, None, d_out.base(),
        ).unwrap();
        let got = read_f32(&mut gpu, &d_out, q_rows * heads * dim);

        // Batch-split invariance: 73 rows == 32 rows + 41 rows bit-for-bit!
        gpu.muse_gqa_attention_prefill(
            d_q.base(), k_buf.base(), v_buf.base(), cache_rows as u64,
            d_qp.base(), base_pos as u64, win as u64, Some(d_g.base()),
            32, heads as u64, kv_heads as u64, dim as u64, scale, false, None, d_out_split.base(),
        ).unwrap();
        gpu.muse_gqa_attention_prefill(
            d_q.at(32 * heads * dim), k_buf.base(), v_buf.base(), cache_rows as u64,
            d_qp.at(32), (base_pos + 32) as u64, win as u64, Some(d_g.at(32 * heads * dim)),
            (q_rows - 32) as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, None, d_out_split.at(32 * heads * dim),
        ).unwrap();
        assert_eq!(got, read_f32(&mut gpu, &d_out_split, q_rows * heads * dim), "{tag} prefill FA2 batch-split mismatch");

        // Exact CPU f64 reference across multiple rows and heads.
        let mut max_err = 0.0f32;
        for &r in &[0usize, 1, 3, 31, 32, 71, 72] {
            let pos = base_pos + r;
            let nk = pos + 1;
            let sp = if win > 0 && nk > win { nk - win } else { 0 };
            for h in 0..heads {
                let mut scores = Vec::with_capacity(nk - sp);
                let mut max_s = f64::NEG_INFINITY;
                for t in sp..nk {
                    let mut dot = 0.0f64;
                    for d in 0..dim {
                        let qv = f64::from(q_all[(r * heads + h) * dim + d]) * f64::from(scale);
                        let kv = f64::from(crate::formats::f16_to_f32(crate::formats::f32_to_f16(k_all[t * dim + d])));
                        dot += qv * kv;
                    }
                    max_s = max_s.max(dot);
                    scores.push(dot);
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                for d in 0..dim {
                    let mut acc = 0.0f64;
                    for (idx, &w) in scores.iter().enumerate() {
                        let t = sp + idx;
                        let vv = f64::from(crate::formats::f16_to_f32(crate::formats::f32_to_f16(v_all[t * dim + d])));
                        acc += w * vv;
                    }
                    let g_idx = (r * heads + h) * dim + d;
                    let sig = 1.0f64 / (1.0 + (-f64::from(gate_all[g_idx])).exp());
                    let exp_v = (acc / denom * sig) as f32;
                    max_err = max_err.max((got[g_idx] - exp_v).abs());
                }
            }
        }
        assert!(max_err < 2e-3, "{tag} prefill FA2 CPU err={max_err}");
    }
}

#[test]
fn muse_gqa_q8_kv_accuracy_and_tile16_parity() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let heads = 16usize;
    let kv_heads = 1usize;
    let dim = 128usize;
    let eps = 1e-5f32;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let ctx_len = 200usize;
    let q_rows = 48usize;
    let base_pos = ctx_len - q_rows;

    let q_all = det_vec(3101, ctx_len * heads * dim, 0.5);
    let k_all = det_vec(3102, ctx_len * kv_heads * dim, 0.5);
    let v_all = det_vec(3103, ctx_len * kv_heads * dim, 0.5);
    let qw = det_vec(3104, dim, 1.0);
    let kw = det_vec(3105, dim, 1.0);
    let gate_all = det_vec(3106, q_rows * heads * dim, 0.6);
    let all_pos: Vec<i32> = (0..ctx_len as i32).collect();
    let q_pos: Vec<i32> = (base_pos..ctx_len).map(|p| p as i32).collect();

    let d_q_fp16 = upload_f32(&mut gpu, &q_all);
    let d_q_q8 = upload_f32(&mut gpu, &q_all);
    let d_k_in = upload_f32(&mut gpu, &k_all);
    let d_v_in = upload_f32(&mut gpu, &v_all);
    let d_qw = upload_f32(&mut gpu, &qw);
    let d_kw = upload_f32(&mut gpu, &kw);
    let d_pa = upload_i32(&mut gpu, &all_pos);
    let d_qp = upload_i32(&mut gpu, &q_pos);
    let d_g = upload_f32(&mut gpu, &gate_all);

    let d_k_fp16 = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_v_fp16 = gpu.buffer((ctx_len * kv_heads * dim * 2) as u64).unwrap();
    let d_k_q8 = gpu.buffer((ctx_len * kv_heads * super::engine::KV_Q8_HEAD_BYTES) as u64).unwrap();
    let d_v_q8 = gpu.buffer((ctx_len * kv_heads * super::engine::KV_Q8_HEAD_BYTES) as u64).unwrap();

    gpu.muse_qk_norm_rope_kv(
        d_q_fp16.base(), d_k_in.base(), d_v_in.base(), &d_qw, &d_kw, d_pa.base(), None,
        ctx_len as u64, heads as u64, kv_heads as u64, dim as u64, eps,
        d_k_fp16.base(), d_v_fp16.base(), ctx_len as u64, false, false,
    ).unwrap();
    gpu.muse_qk_norm_rope_kv(
        d_q_q8.base(), d_k_in.base(), d_v_in.base(), &d_qw, &d_kw, d_pa.base(), None,
        ctx_len as u64, heads as u64, kv_heads as u64, dim as u64, eps,
        d_k_q8.base(), d_v_q8.base(), ctx_len as u64, false, true,
    ).unwrap();
    assert_eq!(
        read_f32(&mut gpu, &d_q_fp16, q_all.len()),
        read_f32(&mut gpu, &d_q_q8, q_all.len()),
        "Q output must be identical between FP16 and Q8_0 KV append"
    );

    let d_scratch = gpu.buffer(32 << 20).unwrap();
    let d_out_fp16 = gpu.buffer((q_rows * heads * dim * 4) as u64).unwrap();
    let d_out_q8 = gpu.buffer((q_rows * heads * dim * 4) as u64).unwrap();
    let d_out_v = gpu.buffer((16 * heads * dim * 4) as u64).unwrap();
    let d_out_1 = gpu.buffer((heads * dim * 4) as u64).unwrap();

    // 1. Prefill FA2 accuracy vs FP16 reference (per-group-32 INT8 should be < 5e-3 max diff).
    gpu.muse_gqa_attention_prefill(
        d_q_fp16.at(base_pos * heads * dim), d_k_fp16.base(), d_v_fp16.base(), ctx_len as u64,
        d_qp.base(), base_pos as u64, 0, Some(d_g.base()),
        q_rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_fp16.base(),
    ).unwrap();
    gpu.muse_gqa_attention_prefill(
        d_q_q8.at(base_pos * heads * dim), d_k_q8.base(), d_v_q8.base(), ctx_len as u64,
        d_qp.base(), base_pos as u64, 0, Some(d_g.base()),
        q_rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, true, Some(&d_scratch), d_out_q8.base(),
    ).unwrap();
    let fp16_prefill = read_f32(&mut gpu, &d_out_fp16, q_rows * heads * dim);
    let q8_prefill = read_f32(&mut gpu, &d_out_q8, q_rows * heads * dim);
    let diff = max_abs_diff(&fp16_prefill, &q8_prefill);
    assert!(diff < 8e-3, "Q8_0 KV prefill diff vs FP16 too large: {diff}");

    // 2. Strict bitwise parity across decode n=1 and verify n=2, 6, 8, 11, 16 (single-pass TILE_Q=16!) on Q8_0 KV.
    let mut ref_1 = Vec::with_capacity(16 * heads * dim);
    for r in 0..16usize {
        gpu.muse_gqa_attention(
            d_q_q8.at((base_pos + r) * heads * dim), d_k_q8.base(), d_v_q8.base(), ctx_len as u64,
            d_qp.at(r), 0, Some(d_g.at(r * heads * dim)),
            1, heads as u64, kv_heads as u64, dim as u64, scale, true, Some(&d_scratch), d_out_1.base(),
        ).unwrap();
        ref_1.extend_from_slice(&read_f32(&mut gpu, &d_out_1, heads * dim));
    }
    for verify_n in [2usize, 6, 8, 11, 16] {
        gpu.muse_gqa_attention(
            d_q_q8.at(base_pos * heads * dim), d_k_q8.base(), d_v_q8.base(), ctx_len as u64,
            d_qp.base(), 0, Some(d_g.base()),
            verify_n as u64, heads as u64, kv_heads as u64, dim as u64, scale, true, Some(&d_scratch), d_out_v.base(),
        ).unwrap();
        let got = read_f32(&mut gpu, &d_out_v, verify_n * heads * dim);
        assert_eq!(&got[..], &ref_1[..verify_n * heads * dim], "Q8_0 KV verify_n={verify_n} differed bitwise from n=1");
    }
    let dec_diff = max_abs_diff(&ref_1, &fp16_prefill[..16 * heads * dim]);
    assert!(dec_diff < 8e-3, "Q8_0 KV decode diff vs FP16 too large: {dec_diff}");
}

#[test]
fn muse_gqa_tree_attention_and_kv_compact_match_sequential() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let heads = 16usize;
    let kv_heads = 1usize;
    let dim = 128usize;
    let eps = 1e-5f32;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let base_pos = 125usize; // 125 % 32 = 29 -> tree crosses 32-key tile boundary [96..127] -> [128..159]!
    let window = 64usize;
    let ring_cap = 96usize;
    let full_cap = 200usize;
    let n_tree = 16usize;

    // Non-linear 16-node tree (3 branches at depth 1, depths up to 4):
    // 0 -> {1, 2, 3}; 1 -> {4, 5}; 2 -> {6, 7}; 3 -> {8}; 4 -> {9, 10}; 6 -> {11}; 7 -> {12}; 9 -> {13}; 11 -> {14}; 12 -> {15}
    let parents: [i32; 16] = [-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 6, 7, 9, 11, 12];
    let mut depths = [0usize; 16];
    let mut ancestors = vec![0u8; n_tree * 16];
    ancestors[0] = 0;
    for i in 1..n_tree {
        let p = parents[i] as usize;
        depths[i] = depths[p] + 1;
        for d in 0..depths[i] {
            ancestors[i * 16 + d] = ancestors[p * 16 + d];
        }
        ancestors[i * 16 + depths[i]] = i as u8;
    }

    let hist_q = det_vec(4101, base_pos * heads * dim, 0.5);
    let hist_k = det_vec(4102, base_pos * kv_heads * dim, 0.5);
    let hist_v = det_vec(4103, base_pos * kv_heads * dim, 0.5);
    let tree_q = det_vec(4104, n_tree * heads * dim, 0.5);
    let tree_k = det_vec(4105, n_tree * kv_heads * dim, 0.5);
    let tree_v = det_vec(4106, n_tree * kv_heads * dim, 0.5);
    let tree_g = det_vec(4107, n_tree * heads * dim, 0.6);
    let next_q = det_vec(4108, heads * dim, 0.5);
    let next_k = det_vec(4109, kv_heads * dim, 0.5);
    let next_v = det_vec(4110, kv_heads * dim, 0.5);
    let next_g = det_vec(4111, heads * dim, 0.6);
    let qw = det_vec(4112, dim, 1.0);
    let kw = det_vec(4113, dim, 1.0);
    let freqs: Vec<f32> = (0..dim / 2).map(|i| 1.0f32 / 10_000.0f32.powf((2 * i) as f32 / dim as f32)).collect();

    let d_qw = upload_f32(&mut gpu, &qw);
    let d_kw = upload_f32(&mut gpu, &kw);
    let d_freqs = upload_f32(&mut gpu, &freqs);
    let d_scratch = gpu.buffer(32 << 20).unwrap();

    // Populate history into Layer 0 (FP16 SWA ring + RoPE) and Layer 1 (Q8_0 Full NoPE).
    let d_k_swa = gpu.buffer((ring_cap * kv_heads * dim * 2) as u64).unwrap();
    let d_v_swa = gpu.buffer((ring_cap * kv_heads * dim * 2) as u64).unwrap();
    let d_k_full = gpu.buffer((full_cap * kv_heads * super::engine::KV_Q8_HEAD_BYTES) as u64).unwrap();
    let d_v_full = gpu.buffer((full_cap * kv_heads * super::engine::KV_Q8_HEAD_BYTES) as u64).unwrap();

    let d_hq_swa = upload_f32(&mut gpu, &hist_q);
    let d_hq_full = upload_f32(&mut gpu, &hist_q);
    let d_hk = upload_f32(&mut gpu, &hist_k);
    let d_hv = upload_f32(&mut gpu, &hist_v);
    let hist_pos: Vec<i32> = (0..base_pos as i32).collect();
    let d_hpos = upload_i32(&mut gpu, &hist_pos);
    for (r0, rc) in [(0usize, 80usize), (80usize, base_pos - 80)] {
        gpu.muse_qk_norm_rope_kv(
            d_hq_swa.at(r0 * heads * dim), d_hk.at(r0 * kv_heads * dim), d_hv.at(r0 * kv_heads * dim),
            &d_qw, &d_kw, d_hpos.at(r0), Some(&d_freqs), rc as u64, heads as u64, kv_heads as u64, dim as u64, eps,
            d_k_swa.base(), d_v_swa.base(), ring_cap as u64, true, false,
        ).unwrap();
    }
    gpu.muse_qk_norm_rope_kv(
        d_hq_full.base(), d_hk.base(), d_hv.base(), &d_qw, &d_kw, d_hpos.base(), None,
        base_pos as u64, heads as u64, kv_heads as u64, dim as u64, eps,
        d_k_full.base(), d_v_full.base(), full_cap as u64, false, true,
    ).unwrap();

    // Run 16-node tree pass on both layers.
    let slot_pos: Vec<i32> = (0..n_tree).map(|i| (base_pos + i) as i32).collect();
    let rope_pos: Vec<i32> = (0..n_tree).map(|i| (base_pos + depths[i]) as i32).collect();
    let d_spos = upload_i32(&mut gpu, &slot_pos);
    let d_rpos = upload_i32(&mut gpu, &rope_pos);
    let d_anc = gpu.buffer((n_tree * 16) as u64).unwrap();
    gpu.write_buffer(&d_anc, 0, &ancestors).unwrap();
    let d_tg = upload_f32(&mut gpu, &tree_g);

    let d_tq_swa = upload_f32(&mut gpu, &tree_q);
    let d_tq_full = upload_f32(&mut gpu, &tree_q);
    let d_tk = upload_f32(&mut gpu, &tree_k);
    let d_tv = upload_f32(&mut gpu, &tree_v);
    let d_out_swa = gpu.buffer((n_tree * heads * dim * 4) as u64).unwrap();
    let d_out_full = gpu.buffer((n_tree * heads * dim * 4) as u64).unwrap();

    gpu.muse_qk_norm_rope_kv_tree(
        d_tq_swa.base(), d_tk.base(), d_tv.base(), &d_qw, &d_kw, d_spos.base(), d_rpos.base(), Some(&d_freqs),
        n_tree as u64, heads as u64, kv_heads as u64, dim as u64, eps,
        d_k_swa.base(), d_v_swa.base(), ring_cap as u64, true, false,
    ).unwrap();
    gpu.muse_gqa_attention_tree(
        d_tq_swa.base(), d_k_swa.base(), d_v_swa.base(), ring_cap as u64,
        d_spos.base(), d_rpos.base(), d_anc.base(), window as u64, Some(d_tg.base()),
        n_tree as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&d_scratch), d_out_swa.base(),
    ).unwrap();

    gpu.muse_qk_norm_rope_kv_tree(
        d_tq_full.base(), d_tk.base(), d_tv.base(), &d_qw, &d_kw, d_spos.base(), d_rpos.base(), None,
        n_tree as u64, heads as u64, kv_heads as u64, dim as u64, eps,
        d_k_full.base(), d_v_full.base(), full_cap as u64, false, true,
    ).unwrap();
    gpu.muse_gqa_attention_tree(
        d_tq_full.base(), d_k_full.base(), d_v_full.base(), full_cap as u64,
        d_spos.base(), d_rpos.base(), d_anc.base(), 0, Some(d_tg.base()),
        n_tree as u64, heads as u64, kv_heads as u64, dim as u64, scale, true, Some(&d_scratch), d_out_full.base(),
    ).unwrap();

    let got_swa = read_f32(&mut gpu, &d_out_swa, n_tree * heads * dim);
    let got_full = read_f32(&mut gpu, &d_out_full, n_tree * heads * dim);

    // Compare multiple non-linear branches against fresh sequential single-token reference!
    let win_path: [usize; 5] = [0, 2, 7, 12, 15];
    let mut ref_next_swa = Vec::new();
    let mut ref_next_full = Vec::new();
    for branch in [
        vec![0usize, 1, 4, 9, 13],
        win_path.to_vec(),
        vec![0usize, 2, 6, 11, 14],
        vec![0usize, 3, 8],
    ] {
        let rk_swa = gpu.buffer((ring_cap * kv_heads * dim * 2) as u64).unwrap();
        let rv_swa = gpu.buffer((ring_cap * kv_heads * dim * 2) as u64).unwrap();
        let rk_full = gpu.buffer((full_cap * kv_heads * super::engine::KV_Q8_HEAD_BYTES) as u64).unwrap();
        let rv_full = gpu.buffer((full_cap * kv_heads * super::engine::KV_Q8_HEAD_BYTES) as u64).unwrap();
        let rhq_swa = upload_f32(&mut gpu, &hist_q);
        let rhq_full = upload_f32(&mut gpu, &hist_q);
        for (r0, rc) in [(0usize, 80usize), (80usize, base_pos - 80)] {
            gpu.muse_qk_norm_rope_kv(
                rhq_swa.at(r0 * heads * dim), d_hk.at(r0 * kv_heads * dim), d_hv.at(r0 * kv_heads * dim),
                &d_qw, &d_kw, d_hpos.at(r0), Some(&d_freqs), rc as u64, heads as u64, kv_heads as u64, dim as u64, eps,
                rk_swa.base(), rv_swa.base(), ring_cap as u64, true, false,
            ).unwrap();
        }
        gpu.muse_qk_norm_rope_kv(
            rhq_full.base(), d_hk.base(), d_hv.base(), &d_qw, &d_kw, d_hpos.base(), None,
            base_pos as u64, heads as u64, kv_heads as u64, dim as u64, eps,
            rk_full.base(), rv_full.base(), full_cap as u64, false, true,
        ).unwrap();

        let d_o1 = gpu.buffer((heads * dim * 4) as u64).unwrap();
        for (step, &node) in branch.iter().enumerate() {
            let pos = (base_pos + step) as i32;
            let dp = upload_i32(&mut gpu, &[pos]);
            let dq_s = upload_f32(&mut gpu, &tree_q[node * heads * dim..(node + 1) * heads * dim]);
            let dq_f = upload_f32(&mut gpu, &tree_q[node * heads * dim..(node + 1) * heads * dim]);
            let dk_1 = upload_f32(&mut gpu, &tree_k[node * kv_heads * dim..(node + 1) * kv_heads * dim]);
            let dv_1 = upload_f32(&mut gpu, &tree_v[node * kv_heads * dim..(node + 1) * kv_heads * dim]);
            let dg_1 = upload_f32(&mut gpu, &tree_g[node * heads * dim..(node + 1) * heads * dim]);
            gpu.muse_qk_norm_rope_kv(
                dq_s.base(), dk_1.base(), dv_1.base(), &d_qw, &d_kw, dp.base(), Some(&d_freqs),
                1, heads as u64, kv_heads as u64, dim as u64, eps, rk_swa.base(), rv_swa.base(), ring_cap as u64, true, false,
            ).unwrap();
            gpu.muse_gqa_attention(
                dq_s.base(), rk_swa.base(), rv_swa.base(), ring_cap as u64,
                dp.base(), window as u64, Some(dg_1.base()), 1, heads as u64, kv_heads as u64, dim as u64, scale, false,
                Some(&d_scratch), d_o1.base(),
            ).unwrap();
            let ref_s = read_f32(&mut gpu, &d_o1, heads * dim);
            assert_eq!(
                &got_swa[node * heads * dim..(node + 1) * heads * dim],
                &ref_s[..],
                "SWA tree node {node} (depth {step}) differed bitwise from sequential d0"
            );

            gpu.muse_qk_norm_rope_kv(
                dq_f.base(), dk_1.base(), dv_1.base(), &d_qw, &d_kw, dp.base(), None,
                1, heads as u64, kv_heads as u64, dim as u64, eps, rk_full.base(), rv_full.base(), full_cap as u64, false, true,
            ).unwrap();
            gpu.muse_gqa_attention(
                dq_f.base(), rk_full.base(), rv_full.base(), full_cap as u64,
                dp.base(), 0, Some(dg_1.base()), 1, heads as u64, kv_heads as u64, dim as u64, scale, true,
                Some(&d_scratch), d_o1.base(),
            ).unwrap();
            let ref_f = read_f32(&mut gpu, &d_o1, heads * dim);
            assert_eq!(
                &got_full[node * heads * dim..(node + 1) * heads * dim],
                &ref_f[..],
                "Q8_0 Full tree node {node} (depth {step}) differed bitwise from sequential d0"
            );
        }

        if branch == win_path {
            let dp = upload_i32(&mut gpu, &[(base_pos + win_path.len()) as i32]);
            let dq_s = upload_f32(&mut gpu, &next_q);
            let dq_f = upload_f32(&mut gpu, &next_q);
            let dk_n = upload_f32(&mut gpu, &next_k);
            let dv_n = upload_f32(&mut gpu, &next_v);
            let dg_n = upload_f32(&mut gpu, &next_g);
            gpu.muse_qk_norm_rope_kv(
                dq_s.base(), dk_n.base(), dv_n.base(), &d_qw, &d_kw, dp.base(), Some(&d_freqs),
                1, heads as u64, kv_heads as u64, dim as u64, eps, rk_swa.base(), rv_swa.base(), ring_cap as u64, true, false,
            ).unwrap();
            gpu.muse_gqa_attention(
                dq_s.base(), rk_swa.base(), rv_swa.base(), ring_cap as u64,
                dp.base(), window as u64, Some(dg_n.base()), 1, heads as u64, kv_heads as u64, dim as u64, scale, false,
                Some(&d_scratch), d_o1.base(),
            ).unwrap();
            ref_next_swa = read_f32(&mut gpu, &d_o1, heads * dim);

            gpu.muse_qk_norm_rope_kv(
                dq_f.base(), dk_n.base(), dv_n.base(), &d_qw, &d_kw, dp.base(), None,
                1, heads as u64, kv_heads as u64, dim as u64, eps, rk_full.base(), rv_full.base(), full_cap as u64, false, true,
            ).unwrap();
            gpu.muse_gqa_attention(
                dq_f.base(), rk_full.base(), rv_full.base(), full_cap as u64,
                dp.base(), 0, Some(dg_n.base()), 1, heads as u64, kv_heads as u64, dim as u64, scale, true,
                Some(&d_scratch), d_o1.base(),
            ).unwrap();
            ref_next_full = read_f32(&mut gpu, &d_o1, heads * dim);
        }
    }

    // Compact winning non-contiguous path [0, 2, 7, 12, 15] across BOTH layers in ONE launch!
    let table = gpu.buffer(2 * Backend::MUSE_KV_LAYER_DESC_BYTES).unwrap();
    let k_ptrs = [d_k_swa.base() as *const std::ffi::c_void, d_k_full.base() as *const std::ffi::c_void];
    let v_ptrs = [d_v_swa.base() as *const std::ffi::c_void, d_v_full.base() as *const std::ffi::c_void];
    gpu.muse_kv_table_init(
        &table,
        &k_ptrs,
        &v_ptrs,
        &[ring_cap as u64, full_cap as u64],
        &[1, 0],
        &[0, 1],
        kv_heads as u64,
    ).unwrap();
    let path_u32: Vec<u32> = win_path.iter().map(|&p| p as u32).collect();
    gpu.muse_kv_compact_batch(&table, 2, kv_heads as u64, base_pos as u64, &path_u32).unwrap();

    // Next token at base_pos + 5 MUST match sequential decode 100% bitwise identically!
    let dp = upload_i32(&mut gpu, &[(base_pos + win_path.len()) as i32]);
    let dq_s = upload_f32(&mut gpu, &next_q);
    let dq_f = upload_f32(&mut gpu, &next_q);
    let dk_n = upload_f32(&mut gpu, &next_k);
    let dv_n = upload_f32(&mut gpu, &next_v);
    let dg_n = upload_f32(&mut gpu, &next_g);
    let d_o1 = gpu.buffer((heads * dim * 4) as u64).unwrap();

    gpu.muse_qk_norm_rope_kv(
        dq_s.base(), dk_n.base(), dv_n.base(), &d_qw, &d_kw, dp.base(), Some(&d_freqs),
        1, heads as u64, kv_heads as u64, dim as u64, eps, d_k_swa.base(), d_v_swa.base(), ring_cap as u64, true, false,
    ).unwrap();
    gpu.muse_gqa_attention(
        dq_s.base(), d_k_swa.base(), d_v_swa.base(), ring_cap as u64,
        dp.base(), window as u64, Some(dg_n.base()), 1, heads as u64, kv_heads as u64, dim as u64, scale, false,
        Some(&d_scratch), d_o1.base(),
    ).unwrap();
    assert_eq!(read_f32(&mut gpu, &d_o1, heads * dim), ref_next_swa, "compacted SWA KV must match sequential bitwise");

    gpu.muse_qk_norm_rope_kv(
        dq_f.base(), dk_n.base(), dv_n.base(), &d_qw, &d_kw, dp.base(), None,
        1, heads as u64, kv_heads as u64, dim as u64, eps, d_k_full.base(), d_v_full.base(), full_cap as u64, false, true,
    ).unwrap();
    gpu.muse_gqa_attention(
        dq_f.base(), d_k_full.base(), d_v_full.base(), full_cap as u64,
        dp.base(), 0, Some(dg_n.base()), 1, heads as u64, kv_heads as u64, dim as u64, scale, true,
        Some(&d_scratch), d_o1.base(),
    ).unwrap();
    assert_eq!(read_f32(&mut gpu, &d_o1, heads * dim), ref_next_full, "compacted Q8_0 Full KV must match sequential bitwise");

    // Also verify muse_tap_compact compacts non-contiguous rows bitwise!
    let feat_dim = 512usize;
    let tap_host = det_vec(4199, n_tree * feat_dim, 1.0);
    let d_tap = upload_f32(&mut gpu, &tap_host);
    gpu.muse_tap_compact(d_tap.base(), n_tree as u64, feat_dim as u64, &path_u32).unwrap();
    let got_tap = read_f32(&mut gpu, &d_tap, win_path.len() * feat_dim);
    for (m, &src) in win_path.iter().enumerate() {
        assert_eq!(
            &got_tap[m * feat_dim..(m + 1) * feat_dim],
            &tap_host[src * feat_dim..(src + 1) * feat_dim],
            "tap compact row {m} <- {src} mismatch"
        );
    }
}

#[test]
fn muse_dflash_qk_norm_rope_kv_matches_separate_ops() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let rows = 16usize;
    let q_heads = 16usize;
    let kv_heads = 4usize;
    let dim = 128usize;
    let window = 64usize;
    let eps = 1e-5f32;

    let q_init = det_vec(7101, rows * q_heads * dim, 1.0);
    let k_init = det_vec(7102, rows * kv_heads * dim, 1.0);
    let v_init = det_vec(7103, rows * kv_heads * dim, 1.0);
    let qw = det_vec(7104, dim, 1.0);
    let kw = det_vec(7105, dim, 1.0);
    let freqs: Vec<f32> = (0..dim / 2).map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / dim as f32)).collect();
    let positions: Vec<i32> = (0..rows).map(|r| 89_995 + r as i32).collect();

    let d_qw = upload_f32(&mut gpu, &qw);
    let d_kw = upload_f32(&mut gpu, &kw);
    let d_freqs = upload_f32(&mut gpu, &freqs);
    let d_pos = upload_i32(&mut gpu, &positions);

    // 1. Draft mode: fused Q+K RMSNorm + split-half RoPE vs separate rms_norm + rope_halves.
    let d_q_ref = upload_f32(&mut gpu, &q_init);
    let d_k_ref = upload_f32(&mut gpu, &k_init);
    gpu.rms_norm(d_q_ref.base(), &d_qw, (rows * q_heads) as u64, dim as u64, eps, d_q_ref.base()).unwrap();
    gpu.rms_norm(d_k_ref.base(), &d_kw, (rows * kv_heads) as u64, dim as u64, eps, d_k_ref.base()).unwrap();
    gpu.rope_halves(d_q_ref.base(), rows as u64, q_heads as u64, dim as u64, dim as u64, &d_pos, &d_freqs).unwrap();
    gpu.rope_halves(d_k_ref.base(), rows as u64, kv_heads as u64, dim as u64, dim as u64, &d_pos, &d_freqs).unwrap();
    let ref_q = read_f32(&mut gpu, &d_q_ref, q_init.len());
    let ref_k = read_f32(&mut gpu, &d_k_ref, k_init.len());

    let d_q_got = upload_f32(&mut gpu, &q_init);
    let d_k_got = upload_f32(&mut gpu, &k_init);
    gpu.muse_dflash_qk_norm_rope_kv(
        Some((d_q_got.base(), &d_qw, q_heads as u64)),
        d_k_got.base(),
        &d_kw,
        d_pos.base(),
        &d_freqs,
        rows as u64,
        kv_heads as u64,
        dim as u64,
        eps,
        None,
    ).unwrap();
    let got_q = read_f32(&mut gpu, &d_q_got, q_init.len());
    let got_k = read_f32(&mut gpu, &d_k_got, k_init.len());
    assert!(max_abs_diff(&got_q, &ref_q) < 1e-5, "draft Q max diff {}", max_abs_diff(&got_q, &ref_q));
    assert!(max_abs_diff(&got_k, &ref_k) < 1e-5, "draft K max diff {}", max_abs_diff(&got_k, &ref_k));

    // 2. Ingest mode: fused K RMSNorm + split-half RoPE + FP16 ring KV append vs separate ops.
    let ring_bytes = (window * kv_heads * dim * 2) as u64;
    let d_kr_ref = gpu.buffer(ring_bytes).unwrap();
    let d_vr_ref = gpu.buffer(ring_bytes).unwrap();
    let d_kr_got = gpu.buffer(ring_bytes).unwrap();
    let d_vr_got = gpu.buffer(ring_bytes).unwrap();
    gpu.zero(&d_kr_ref).unwrap();
    gpu.zero(&d_vr_ref).unwrap();
    gpu.zero(&d_kr_got).unwrap();
    gpu.zero(&d_vr_got).unwrap();

    let d_v = upload_f32(&mut gpu, &v_init);
    gpu.muse_kv_append(
        d_k_ref.base(), d_v.base(), d_pos.base(), rows as u64, kv_heads as u64, dim as u64,
        d_kr_ref.base(), d_vr_ref.base(), window as u64, true,
    ).unwrap();

    let d_k_ing = upload_f32(&mut gpu, &k_init);
    gpu.muse_dflash_qk_norm_rope_kv(
        None,
        d_k_ing.base(),
        &d_kw,
        d_pos.base(),
        &d_freqs,
        rows as u64,
        kv_heads as u64,
        dim as u64,
        eps,
        Some((d_v.base() as *const std::ffi::c_void, d_kr_got.base(), d_vr_got.base(), window as u64)),
    ).unwrap();

    let mut kr_ref_u16 = vec![0u16; window * kv_heads * dim];
    let mut vr_ref_u16 = vec![0u16; window * kv_heads * dim];
    let mut kr_got_u16 = vec![0u16; window * kv_heads * dim];
    let mut vr_got_u16 = vec![0u16; window * kv_heads * dim];
    gpu.read_buffer(&d_kr_ref, 0, &mut kr_ref_u16).unwrap();
    gpu.read_buffer(&d_vr_ref, 0, &mut vr_ref_u16).unwrap();
    gpu.read_buffer(&d_kr_got, 0, &mut kr_got_u16).unwrap();
    gpu.read_buffer(&d_vr_got, 0, &mut vr_got_u16).unwrap();
    assert_eq!(vr_got_u16, vr_ref_u16, "ingest V ring must match bitwise");
    let k_diffs = kr_got_u16.iter().zip(&kr_ref_u16).filter(|(a, b)| a != b).count();
    let k_max_ulp = kr_got_u16
        .iter()
        .zip(&kr_ref_u16)
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(k_max_ulp <= 1, "ingest K ring FP16 max ULP {k_max_ulp} (diffs {k_diffs})");
}

/// The single-row kernel (steps == 1) gives the multi-row kernel's row 0 bit for bit, for every format and for the narrow, medium and
/// wide launches (1, 2 and 4 waves a block): the no-draft pass and a drafted pass must emit the same tokens.
#[test]
fn muse_dense_q_wmma_single_row_matches_multi_row_bitwise() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let cols = 512usize;
    let scratch = gpu.buffer(16 << 20).unwrap();
    let make_weights = |kind: u32, nrows: usize| -> Vec<u8> {
        let rb = crate::formats::matrix_bytes(kind, 1, cols).unwrap();
        let mut bytes = vec![0u8; nrows * rb];
        let mut state: u64 = 0x2545f4914f6cdd1d ^ u64::from(kind).wrapping_mul(0x9e3779b97f4a7c15);
        for b in bytes.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (state >> 33) as u8;
        }
        let scale_f16: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2a00];
        for r in 0..nrows {
            let row = &mut bytes[r * rb..(r + 1) * rb];
            match kind {
                1 => {
                    for c in 0..cols {
                        let v = (((r * 17 + c * 13) % 251) as f32 - 125.0) * 0.005;
                        let bits = crate::formats::f32_to_f16(v).to_le_bytes();
                        row[2 * c] = bits[0];
                        row[2 * c + 1] = bits[1];
                    }
                }
                8 => {
                    for blk in 0..(cols / 32) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        row[blk * 34] = d[0];
                        row[blk * 34 + 1] = d[1];
                    }
                }
                12 | 13 => {
                    let stride = if kind == 12 { 144 } else { 176 };
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let dm = scale_f16[(r + blk + 1) & 3].to_le_bytes();
                        row[blk * stride..blk * stride + 4].copy_from_slice(&[d[0], d[1], dm[0], dm[1]]);
                    }
                }
                14 => {
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        row[blk * 210 + 208..blk * 210 + 210].copy_from_slice(&d);
                    }
                }
                23 => {
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        row[blk * 136..blk * 136 + 2].copy_from_slice(&d);
                    }
                }
                _ => unreachable!(),
            }
        }
        bytes
    };
    for &kind in &[1u32, 8, 12, 13, 14, 23] {
        for &rows in &[96usize, 2048, 12352] {
            let d_w = gpu.upload_bytes(&make_weights(kind, rows)).unwrap();
            let steps = 6usize;
            let x = det_vec(4242 + u64::from(kind) * 7 + rows as u64, steps * cols, 0.5);
            let d_x = upload_f32(&mut gpu, &x);
            let d_x1 = upload_f32(&mut gpu, &x[..cols]);
            let d_multi = gpu.buffer((steps * rows * 4) as u64).unwrap();
            let d_one = gpu.buffer((rows * 4) as u64).unwrap();
            let linear = |input, output| crate::ops::Linear { weights: d_w, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input, output };
            gpu.muse_wmma_linears(&[linear(d_x.base(), d_multi.base())], steps as u64, cols as u64, rows as u64, &scratch).unwrap();
            gpu.muse_wmma_linears(&[linear(d_x1.base(), d_one.base())], 1, cols as u64, rows as u64, &scratch).unwrap();
            let multi = read_f32(&mut gpu, &d_multi, steps * rows);
            let one = read_f32(&mut gpu, &d_one, rows);
            let mismatches = (0..rows).filter(|&r| one[r].to_bits() != multi[r].to_bits()).count();
            assert_eq!(mismatches, 0, "kind={kind} rows={rows}: {mismatches} of {rows} single-row outputs differ from the 6-row row 0");
        }
    }
}

#[test]
fn muse_topk_rows_z_softcap_matches_unfused() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let rows = 6usize;
    let cols = 100_000usize;
    let col_offset = 100_000u32;
    let logit_scale = 0.19611613f32;
    let softcap = 20.0f32;
    let raw = det_vec(777, rows * cols, 80.0);

    let d_raw = upload_f32(&mut gpu, &raw);
    let d_capped = upload_f32(&mut gpu, &raw);
    gpu.muse_logit_softcap(d_capped.base(), (rows * cols) as u64, logit_scale, softcap).unwrap();

    let scratch = gpu.buffer((rows * (1024 + 64) * 8) as u64).unwrap();
    let vals_a = gpu.buffer((rows * 64 * 4) as u64).unwrap();
    let ids_a = gpu.buffer((rows * 64 * 4) as u64).unwrap();
    let z_a = gpu.buffer((rows * 4) as u64).unwrap();
    let vals_b = gpu.buffer((rows * 64 * 4) as u64).unwrap();
    let ids_b = gpu.buffer((rows * 64 * 4) as u64).unwrap();
    let z_b = gpu.buffer((rows * 4) as u64).unwrap();

    for &(top_k, temp) in &[(1usize, 0.0f32), (16, 0.0), (64, 0.0), (16, 0.7), (64, 1.0)] {
        let inv_temp = if temp > 0.0 { 1.0f32 / temp } else { 0.0f32 };
        let z_ptr_a = if temp > 0.0 { z_a.base() } else { std::ptr::null_mut() };
        let z_ptr_b = if temp > 0.0 { z_b.base() } else { std::ptr::null_mut() };
        gpu.muse_topk_rows_z(
            d_capped.base(),
            rows as u64,
            cols as u64,
            top_k as u64,
            col_offset,
            inv_temp,
            &scratch,
            vals_a.base(),
            ids_a.base(),
            z_ptr_a,
        )
        .unwrap();
        gpu.muse_topk_rows_z_softcap(
            d_raw.base(),
            rows as u64,
            cols as u64,
            top_k as u64,
            col_offset,
            inv_temp,
            logit_scale,
            softcap,
            &scratch,
            vals_b.base(),
            ids_b.base(),
            z_ptr_b,
        )
        .unwrap();

        let va_all = read_f32(&mut gpu, &vals_a, rows * top_k);
        let vb_all = read_f32(&mut gpu, &vals_b, rows * top_k);
        let mut ia_all = vec![0u32; rows * top_k];
        let mut ib_all = vec![0u32; rows * top_k];
        gpu.read_buffer(&ids_a, 0, &mut ia_all).unwrap();
        gpu.read_buffer(&ids_b, 0, &mut ib_all).unwrap();
        for r in 0..rows {
            for i in 0..top_k {
                let idx = r * top_k + i;
                assert_eq!(ia_all[idx], ib_all[idx], "top_k={top_k} temp={temp} row={r} rank={i}: id mismatch");
                assert!(
                    (va_all[idx] - vb_all[idx]).abs() <= 1e-5,
                    "top_k={top_k} temp={temp} row={r} rank={i}: val mismatch {} vs {}",
                    va_all[idx],
                    vb_all[idx]
                );
            }
        }
        if temp > 0.0 {
            let za = read_f32(&mut gpu, &z_a, rows);
            let zb = read_f32(&mut gpu, &z_b, rows);
            for r in 0..rows {
                assert!(
                    (za[r] - zb[r]).abs() <= 1e-4 * za[r].abs().max(1.0),
                    "top_k={top_k} temp={temp} row={r}: Z mismatch {} vs {}",
                    za[r],
                    zb[r]
                );
            }
        }
    }
}

#[test]
fn muse_dflash_conv_norm_matches_separate_ops() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let rows = 16usize;
    let width = 6656usize; // exact Muse-Glimmer width (tests register-cached 7x float4 path)
    let group_size = 128usize;
    let groups = width / group_size;
    let eps = 1e-5f32;

    let x = det_vec(901, rows * width, 0.8);
    let dyn_w = det_vec(902, rows * 4 * groups, 0.25);
    let base_k = det_vec(903, 4 * width, 0.4);
    let init_h = det_vec(904, rows * width, 0.6);
    let norm_w = det_vec(905, width, 1.2);

    let d_x = upload_f32(&mut gpu, &x);
    let d_dyn = upload_f32(&mut gpu, &dyn_w);
    let d_bk = upload_f32(&mut gpu, &base_k);
    let d_nw = upload_f32(&mut gpu, &norm_w);

    let d_h_ref = upload_f32(&mut gpu, &init_h);
    let d_norm_ref = gpu.buffer((rows * width * 4) as u64).unwrap();
    gpu.muse_dflash_conv(
        d_x.base(),
        d_dyn.base(),
        d_bk.base(),
        rows as u64,
        width as u64,
        group_size as u64,
        1,
        true,
        d_h_ref.base(),
    )
    .unwrap();
    gpu.rms_norm(d_h_ref.base(), &d_nw, rows as u64, width as u64, eps, d_norm_ref.base())
        .unwrap();

    let d_h_fused = upload_f32(&mut gpu, &init_h);
    let d_norm_fused = gpu.buffer((rows * width * 4) as u64).unwrap();
    gpu.muse_dflash_conv_norm(
        d_x.base(),
        d_dyn.base(),
        d_bk.base(),
        rows as u64,
        width as u64,
        group_size as u64,
        1,
        true,
        d_h_fused.base(),
        &d_nw,
        eps,
        d_norm_fused.base(),
    )
    .unwrap();

    let h_ref = read_f32(&mut gpu, &d_h_ref, rows * width);
    let h_fused = read_f32(&mut gpu, &d_h_fused, rows * width);
    let n_ref = read_f32(&mut gpu, &d_norm_ref, rows * width);
    let n_fused = read_f32(&mut gpu, &d_norm_fused, rows * width);

    assert!(max_abs_diff(&h_ref, &h_fused) <= 1e-6, "h diff={}", max_abs_diff(&h_ref, &h_fused));
    assert!(max_abs_diff(&n_ref, &n_fused) <= 1e-5, "norm diff={}", max_abs_diff(&n_ref, &n_fused));
}

#[test]
fn muse_swiglu_q8_linear_matches_separate_ops() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let rows = 48usize;
    let cols = 512usize;
    let out_rows = 96usize;
    let scratch = gpu.buffer(16 << 20).unwrap();

    let gate = det_vec(951, rows * cols, 1.2);
    let up = det_vec(952, rows * cols, 0.9);
    let d_gate = upload_f32(&mut gpu, &gate);
    let d_up = upload_f32(&mut gpu, &up);
    let d_act = gpu.buffer((rows * cols * 4) as u64).unwrap();
    let d_out_ref = gpu.buffer((rows * out_rows * 4) as u64).unwrap();
    let d_out_fused = gpu.buffer((rows * out_rows * 4) as u64).unwrap();

    gpu.swiglu(d_gate.base(), d_up.base(), rows as u64, cols as u64, 0.0, None, d_act.base()).unwrap();

    let scale_f16: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2a00];
    for &kind in &[8u32, 12, 13, 14, 23] {
        let rb = crate::formats::matrix_bytes(kind, 1, cols).unwrap();
        let mut w_bytes = vec![0u8; out_rows * rb];
        let mut state: u64 = 0x123456789abcdef0 ^ u64::from(kind).wrapping_mul(0x9e3779b97f4a7c15);
        for r in 0..out_rows {
            let row = &mut w_bytes[r * rb..(r + 1) * rb];
            for b in row.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (state >> 33) as u8;
            }
            match kind {
                8 => {
                    for blk in 0..(cols / 32) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        row[blk * 34] = d[0];
                        row[blk * 34 + 1] = d[1];
                    }
                }
                12 | 13 => {
                    let stride = if kind == 12 { 144 } else { 176 };
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let dm = scale_f16[(r + blk + 1) & 3].to_le_bytes();
                        let off = blk * stride;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                        row[off + 2] = dm[0];
                        row[off + 3] = dm[1];
                    }
                }
                14 => {
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 210 + 208;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                    }
                }
                23 => {
                    for blk in 0..(cols / 256) {
                        let d = scale_f16[(r + blk) & 3].to_le_bytes();
                        let off = blk * 136;
                        row[off] = d[0];
                        row[off + 1] = d[1];
                    }
                }
                _ => unreachable!(),
            }
        }
        let d_w = gpu.upload_bytes(&w_bytes).unwrap();
        let item = [crate::ops::Linear {
            weights: d_w,
            kind,
            rows: out_rows as u64,
            cols: cols as u64,
            first_row: 0,
            input: d_act.base(),
            output: d_out_ref.base(),
        }];
        gpu.muse_wmma_linears(&item, rows as u64, cols as u64, out_rows as u64, &scratch).unwrap();
        let ran = gpu
            .muse_swiglu_q8_linear(
                d_gate.base(),
                d_up.base(),
                &d_w,
                kind,
                out_rows as u64,
                cols as u64,
                rows as u64,
                d_out_fused.base(),
                out_rows as u64,
                &scratch,
            )
            .unwrap();
        if ran {
            let ref_out = read_f32(&mut gpu, &d_out_ref, rows * out_rows);
            let fused_out = read_f32(&mut gpu, &d_out_fused, rows * out_rows);
            let rms = (ref_out.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / ref_out.len() as f64).sqrt() as f32;
            let diff = max_abs_diff(&ref_out, &fused_out);
            assert!(
                diff / rms.max(1.0) < 1e-4,
                "muse_swiglu_q8_linear kind={kind} mismatch: diff={diff} rms={rms}"
            );
        }
    }
}

#[test]
fn muse_gqa_long_context_incremental_prefill_splitk_matches_no_split() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let pos0 = 2048usize;
    let rows = 48usize;
    let total_kv = pos0 + rows;
    let heads = 32usize;
    let kv_heads = 2usize;
    let dim = 128usize;
    let scale = 1.0f32 / (dim as f32).sqrt();

    let q = det_vec(961, rows * heads * dim, 0.5);
    let gate = det_vec(962, rows * heads * dim, 1.0);
    let k_all = det_vec(963, total_kv * kv_heads * dim, 0.4);
    let v_all = det_vec(964, total_kv * kv_heads * dim, 0.4);
    let all_pos: Vec<i32> = (0..total_kv as i32).collect();
    let q_pos: Vec<i32> = (pos0 as i32..(pos0 + rows) as i32).collect();

    let d_q = upload_f32(&mut gpu, &q);
    let d_gate = upload_f32(&mut gpu, &gate);
    let d_k_in = upload_f32(&mut gpu, &k_all);
    let d_v_in = upload_f32(&mut gpu, &v_all);
    let d_all_pos = upload_i32(&mut gpu, &all_pos);
    let d_q_pos = upload_i32(&mut gpu, &q_pos);
    let d_scratch = gpu.buffer(64 << 20).unwrap();
    let d_out_split = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
    let d_out_nosplit = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();

    let d_ones = upload_f32(&mut gpu, &vec![1.0f32; dim]);
    let d_q_dummy = gpu.buffer((total_kv * kv_heads * dim * 4) as u64).unwrap();
    gpu.zero(&d_q_dummy).unwrap();

    for &kv_q8 in &[false, true] {
        for &window in &[0u64, 2048u64] {
            let cache_rows = if window > 0 { 2048usize } else { total_kv };
            let kv_bytes = if kv_q8 {
                cache_rows * kv_heads * 144
            } else {
                cache_rows * kv_heads * dim * 2
            };
            let d_kc = gpu.buffer(kv_bytes as u64).unwrap();
            let d_vc = gpu.buffer(kv_bytes as u64).unwrap();
            gpu.muse_qk_norm_rope_kv(
                d_q_dummy.base(),
                d_k_in.base(),
                d_v_in.base(),
                &d_ones,
                &d_ones,
                d_all_pos.base(),
                None,
                total_kv as u64,
                kv_heads as u64,
                kv_heads as u64,
                dim as u64,
                1e-5,
                d_kc.base(),
                d_vc.base(),
                cache_rows as u64,
                window > 0,
                kv_q8,
            )
            .unwrap();

            // Split-K incremental prefill path (with scratch & pos0 >= 1024).
            gpu.muse_gqa_attention_prefill(
                d_q.base(),
                d_kc.base(),
                d_vc.base(),
                cache_rows as u64,
                d_q_pos.base(),
                pos0 as u64,
                window,
                Some(d_gate.base()),
                rows as u64,
                heads as u64,
                kv_heads as u64,
                dim as u64,
                scale,
                kv_q8,
                Some(&d_scratch),
                d_out_split.base(),
            )
            .unwrap();
            // Non-split FA2 prefill path (scratch = None -> muse_gqa_prefill_wmma_kernel).
            gpu.muse_gqa_attention_prefill(
                d_q.base(),
                d_kc.base(),
                d_vc.base(),
                cache_rows as u64,
                d_q_pos.base(),
                pos0 as u64,
                window,
                Some(d_gate.base()),
                rows as u64,
                heads as u64,
                kv_heads as u64,
                dim as u64,
                scale,
                kv_q8,
                None,
                d_out_nosplit.base(),
            )
            .unwrap();

            let got_split = read_f32(&mut gpu, &d_out_split, rows * heads * dim);
            let got_nosplit = read_f32(&mut gpu, &d_out_nosplit, rows * heads * dim);
            let diff = max_abs_diff(&got_split, &got_nosplit);
            assert!(
                diff < 5e-4,
                "incremental prefill split-k mismatch kv_q8={kv_q8} window={window}: diff={diff}"
            );
        }
    }
}

#[test]
fn muse_q4k_soa_vec1_and_fused_swiglu_match_reference() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    gpu.muse_fast_vec1(true).unwrap();
    let scratch = gpu.buffer(64 << 20).unwrap();

    let make_q4k = |seed: u64, rows: usize, cols: usize| -> Vec<u8> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut next_byte = || -> u8 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 56) as u8
        };
        let scale_f16: [u16; 4] = [0x211F, 0x2200, 0x2080, 0x2180];
        let rb = (cols / 256) * 144;
        let mut bytes = vec![0u8; rows * rb];
        for r in 0..rows {
            let row = &mut bytes[r * rb..(r + 1) * rb];
            for b in row.iter_mut() {
                *b = next_byte();
            }
            for blk in 0..(cols / 256) {
                let d = scale_f16[(r + blk) & 3].to_le_bytes();
                let dm = scale_f16[(r + blk + 1) & 3].to_le_bytes();
                let off = blk * 144;
                row[off] = d[0];
                row[off + 1] = d[1];
                row[off + 2] = dm[0];
                row[off + 3] = dm[1];
            }
        }
        bytes
    };

    // 1. Single-row vec1 across SPLIT=1 (cols=512), SPLIT=2 (cols=2048), SPLIT=4 (cols=4096)
    //    followed by FP32/FP16 reference GEMM (exercises expand_q4k_soa after in-place repack).
    for &(rows, cols) in &[(256usize, 512usize), (256, 2048), (256, 4096)] {
        let w_bytes = make_q4k(700 + cols as u64, rows, cols);
        let d_w = gpu.upload_bytes(&w_bytes).unwrap();
        let x = det_vec(710 + cols as u64, cols, 0.4);
        let d_x = upload_f32(&mut gpu, &x);
        let d_out_wmma = gpu.buffer((rows * 4) as u64).unwrap();
        let d_out_f32 = gpu.buffer((rows * 4) as u64).unwrap();

        let item = [crate::ops::Linear {
            weights: d_w,
            kind: 12,
            rows: rows as u64,
            cols: cols as u64,
            first_row: 0,
            input: d_x.base(),
            output: d_out_wmma.base(),
        }];
        gpu.muse_wmma_linears(&item, 1, cols as u64, rows as u64, &scratch).unwrap();
        gpu.linear_gemm(&d_w, 12, rows as u64, cols as u64, 0, d_x.base(), cols as u64, 1, d_out_f32.base(), rows as u64, &scratch, false).unwrap();

        let got = read_f32(&mut gpu, &d_out_wmma, rows);
        let exp = read_f32(&mut gpu, &d_out_f32, rows);
        let rms = (exp.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / exp.len() as f64).sqrt() as f32;
        let diff = max_abs_diff(&got, &exp);
        assert!(
            diff <= (rms * 3e-3).max(2e-3),
            "q4k vec1 mismatch rows={rows} cols={cols}: diff={diff} rms={rms}"
        );
    }

    // 2. Fused Gate + Up + SwiGLU (with and without LoRA) + pre-packed ffn_down handoff.
    let ffn_rows = 512usize;
    let cols = 4096usize;
    let out_rows = 512usize;
    let rank = 8usize;
    let d_gate = gpu.upload_bytes(&make_q4k(801, ffn_rows, cols)).unwrap();
    let d_up = gpu.upload_bytes(&make_q4k(802, ffn_rows, cols)).unwrap();
    let d_down = gpu.upload_bytes(&make_q4k(803, out_rows, ffn_rows)).unwrap();
    let x = det_vec(804, cols, 0.35);
    let lora_a = det_vec(805, rank * ffn_rows, 0.05);
    let lora_b = det_vec(806, rank * out_rows, 0.05);
    let d_x = upload_f32(&mut gpu, &x);
    let d_lora_a = upload_f32(&mut gpu, &lora_a);
    let d_lora_b = upload_f32(&mut gpu, &lora_b);

    let d_hidden = gpu.buffer((ffn_rows * 4) as u64).unwrap();
    let d_lora_t = gpu.buffer((rank * 4) as u64).unwrap();
    let d_down_out = gpu.buffer((out_rows * 4) as u64).unwrap();
    let d_ref_gate = gpu.buffer((ffn_rows * 4) as u64).unwrap();
    let d_ref_up = gpu.buffer((ffn_rows * 4) as u64).unwrap();
    let d_ref_down = gpu.buffer((out_rows * 4) as u64).unwrap();

    // Reference gate & up via F32 GEMM (works both before and after SoA repack).
    gpu.linear_gemm(&d_gate, 12, ffn_rows as u64, cols as u64, 0, d_x.base(), cols as u64, 1, d_ref_gate.base(), ffn_rows as u64, &scratch, false).unwrap();
    gpu.linear_gemm(&d_up, 12, ffn_rows as u64, cols as u64, 0, d_x.base(), cols as u64, 1, d_ref_up.base(), ffn_rows as u64, &scratch, false).unwrap();
    let ref_g = read_f32(&mut gpu, &d_ref_gate, ffn_rows);
    let ref_u = read_f32(&mut gpu, &d_ref_up, ffn_rows);
    let ref_hidden: Vec<f32> = ref_g.iter().zip(&ref_u).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
    let d_ref_hidden = upload_f32(&mut gpu, &ref_hidden);
    gpu.linear_gemm(&d_down, 12, out_rows as u64, ffn_rows as u64, 0, d_ref_hidden.base(), ffn_rows as u64, 1, d_ref_down.base(), out_rows as u64, &scratch, false).unwrap();
    let ref_down = read_f32(&mut gpu, &d_ref_down, out_rows);

    let mut ref_t = vec![0.0f32; rank];
    for k in 0..rank {
        ref_t[k] = (0..ffn_rows).map(|c| lora_a[k * ffn_rows + c] * ref_hidden[c]).sum();
    }
    let mut ref_down_lora = ref_down.clone();
    for r in 0..out_rows {
        for k in 0..rank {
            ref_down_lora[r] += lora_b[k * out_rows + r] * ref_t[k];
        }
    }

    // 2a. Without LoRA
    let handled_no_lora = gpu
        .muse_fused_gate_up_swiglu(
            &d_gate,
            12,
            &d_up,
            12,
            ffn_rows as u64,
            cols as u64,
            d_x.base() as *const std::ffi::c_void,
            d_hidden.base(),
            None,
        )
        .unwrap();
    if handled_no_lora {
        let down_item = [crate::ops::Linear {
            weights: d_down,
            kind: 12,
            rows: out_rows as u64,
            cols: ffn_rows as u64,
            first_row: 0,
            input: d_hidden.base(),
            output: d_down_out.base(),
        }];
        gpu.muse_wmma_linears(&down_item, 1, ffn_rows as u64, out_rows as u64, &scratch).unwrap();
        let got_h = read_f32(&mut gpu, &d_hidden, ffn_rows);
        let got_d = read_f32(&mut gpu, &d_down_out, out_rows);
        let rms_h = (ref_hidden.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / ffn_rows as f64).sqrt() as f32;
        let rms_d = (ref_down.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / out_rows as f64).sqrt() as f32;
        let diff_h = max_abs_diff(&got_h, &ref_hidden);
        let diff_d = max_abs_diff(&got_d, &ref_down);
        assert!(diff_h <= (rms_h * 5e-3).max(3e-3), "fused gate+up+swiglu hidden mismatch: diff={diff_h} rms={rms_h}");
        assert!(diff_d <= (rms_d * 5e-3).max(3e-3), "fused gate+up+swiglu -> down mismatch: diff={diff_d} rms={rms_d}");
    }

    // 2b. With LoRA
    let handled_lora = gpu
        .muse_fused_gate_up_swiglu(
            &d_gate,
            12,
            &d_up,
            12,
            ffn_rows as u64,
            cols as u64,
            d_x.base() as *const std::ffi::c_void,
            d_hidden.base(),
            Some((d_lora_a.base() as *const std::ffi::c_void, rank as u64, d_lora_t.base())),
        )
        .unwrap();
    if handled_lora {
        gpu.muse_wmma_linear_lora(
            &d_down,
            12,
            out_rows as u64,
            ffn_rows as u64,
            d_hidden.base(),
            1,
            d_down_out.base(),
            d_lora_b.base() as *const std::ffi::c_void,
            d_lora_t.base() as *const std::ffi::c_void,
            rank as u64,
            &scratch,
        )
        .unwrap();
        let got_t = read_f32(&mut gpu, &d_lora_t, rank);
        let got_dl = read_f32(&mut gpu, &d_down_out, out_rows);
        let rms_t = (ref_t.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / rank as f64).sqrt() as f32;
        let rms_dl = (ref_down_lora.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / out_rows as f64).sqrt() as f32;
        let diff_t = max_abs_diff(&got_t, &ref_t);
        let diff_dl = max_abs_diff(&got_dl, &ref_down_lora);
        assert!(diff_t <= (rms_t * 5e-3).max(3e-3), "fused gate+up+swiglu lora_t mismatch: diff={diff_t} rms={rms_t}");
        assert!(diff_dl <= (rms_dl * 5e-3).max(3e-3), "fused gate+up+swiglu -> down+lora mismatch: diff={diff_dl} rms={rms_dl}");
    }
}

#[test]
fn q8_0_soa_gemv_and_muse_fusion_match_reference() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    gpu.wide_q8_wmma_decode().unwrap();
    gpu.muse_fast_vec1(true).unwrap();
    let scratch = gpu.buffer(64 << 20).unwrap();

    let make_q8 = |seed: u64, rows: usize, cols: usize| -> Vec<u8> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut next_byte = || -> u8 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 56) as u8
        };
        let scale_f16: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2a00];
        let rb = (cols / 32) * 34;
        let mut bytes = vec![0u8; rows * rb];
        for r in 0..rows {
            let row = &mut bytes[r * rb..(r + 1) * rb];
            for b in row.iter_mut() {
                *b = next_byte();
            }
            for blk in 0..(cols / 32) {
                let d = scale_f16[(r + blk) & 3].to_le_bytes();
                row[blk * 34] = d[0];
                row[blk * 34 + 1] = d[1];
            }
        }
        bytes
    };

    // 1. Universal Q8_0 SoA gemv(): trigger SoA repack via muse_wmma_linears, then verify
    //    V = 1 vs V = 2, 4, 6, 8, 12, 16 bitwise parity across both KW=8 and MT=4
    //    (including LDS -> global stage transition) + F32 GEMM accuracy (exercises expand_q8_soa).
    for &(rows, cols) in &[(512usize, 1024usize), (2560usize, 1024usize)] {
        let d_w = gpu.upload_bytes(&make_q8(910 + rows as u64, rows, cols)).unwrap();
        let x16 = det_vec(911 + rows as u64, 16 * cols, 0.5);
        let d_x16 = upload_f32(&mut gpu, &x16);

        // Trigger in-place 16-row SoA repack on d_w via muse_wmma_linears so subsequent
        // gemv() and linear_gemm() calls exercise the SoA Q8_0 paths directly.
        let d_warm = gpu.buffer((rows * 4) as u64).unwrap();
        let warm_item = [crate::ops::Linear {
            weights: d_w,
            kind: 8,
            rows: rows as u64,
            cols: cols as u64,
            first_row: 0,
            input: d_x16.base(),
            output: d_warm.base(),
        }];
        gpu.muse_wmma_linears(&warm_item, 1, cols as u64, rows as u64, &scratch).unwrap();

        // Compute single-vector outputs for all 16 rows individually.
        let mut singles = vec![0.0f32; 16 * rows];
        let d_out1 = gpu.buffer((rows * 4) as u64).unwrap();
        for v in 0..16usize {
            let d_xv = upload_f32(&mut gpu, &x16[v * cols..(v + 1) * cols]);
            gpu.linear(&d_w, 8, rows as u64, cols as u64, 0, d_xv.base(), cols as u64, 1, d_out1.base(), rows as u64, &scratch).unwrap();
            let got = read_f32(&mut gpu, &d_out1, rows);
            singles[v * rows..(v + 1) * rows].copy_from_slice(&got);
        }

        // Reference via F32 GEMM (exercises expand_q8_soa after in-place repack).
        let d_ref = gpu.buffer((16 * rows * 4) as u64).unwrap();
        gpu.linear_gemm(&d_w, 8, rows as u64, cols as u64, 0, d_x16.base(), cols as u64, 16, d_ref.base(), rows as u64, &scratch, false).unwrap();
        let ref16 = read_f32(&mut gpu, &d_ref, 16 * rows);
        let rms = (ref16.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / ref16.len() as f64).sqrt() as f32;
        let diff_vs_f32 = max_abs_diff(&singles, &ref16);
        assert!(
            diff_vs_f32 <= (rms * 5e-3).max(5e-3),
            "q8_0 soa gemv vs f32 gemm mismatch: diff={diff_vs_f32} rms={rms}"
        );

        // Bitwise parity check across multi-vector decode & verify widths (2..=16).
        for &steps in &[2usize, 4, 6, 8, 12, 16] {
            let d_out_v = gpu.buffer((steps * rows * 4) as u64).unwrap();
            gpu.linear(&d_w, 8, rows as u64, cols as u64, 0, d_x16.base(), cols as u64, steps as u64, d_out_v.base(), rows as u64, &scratch).unwrap();
            let got_v = read_f32(&mut gpu, &d_out_v, steps * rows);
            let mut diff_bits = 0usize;
            for i in 0..(steps * rows) {
                if got_v[i].to_bits() != singles[i].to_bits() {
                    diff_bits += 1;
                }
            }
            assert_eq!(
                diff_bits, 0,
                "q8_0 soa gemv V={steps} vs V=1 bitwise mismatch: {diff_bits} elements differ"
            );
        }
    }

    // 2. Muse Q8_0 SoA vec1 (SPLIT=1/2/4) + fused Gate+Up+SwiGLU (with & without LoRA) + Q8_1 handoff.
    for &(rows, cols) in &[(512usize, 512usize), (512, 2048), (512, 4096)] {
        let d_w = gpu.upload_bytes(&make_q8(920 + cols as u64, rows, cols)).unwrap();
        let x = det_vec(930 + cols as u64, cols, 0.4);
        let d_x = upload_f32(&mut gpu, &x);
        let d_out_wmma = gpu.buffer((rows * 4) as u64).unwrap();
        let d_out_f32 = gpu.buffer((rows * 4) as u64).unwrap();
        let item = [crate::ops::Linear {
            weights: d_w,
            kind: 8,
            rows: rows as u64,
            cols: cols as u64,
            first_row: 0,
            input: d_x.base(),
            output: d_out_wmma.base(),
        }];
        gpu.muse_wmma_linears(&item, 1, cols as u64, rows as u64, &scratch).unwrap();
        gpu.linear_gemm(&d_w, 8, rows as u64, cols as u64, 0, d_x.base(), cols as u64, 1, d_out_f32.base(), rows as u64, &scratch, false).unwrap();
        let got = read_f32(&mut gpu, &d_out_wmma, rows);
        let exp = read_f32(&mut gpu, &d_out_f32, rows);
        let rms = (exp.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / exp.len() as f64).sqrt() as f32;
        let diff = max_abs_diff(&got, &exp);
        assert!(
            diff <= (rms * 1.5e-2).max(5e-3),
            "q8_0 muse vec1 mismatch rows={rows} cols={cols}: diff={diff} rms={rms}"
        );
    }

    let ffn_rows = 512usize;
    let cols = 4096usize;
    let out_rows = 512usize;
    let rank = 8usize;
    let d_gate = gpu.upload_bytes(&make_q8(951, ffn_rows, cols)).unwrap();
    let d_up = gpu.upload_bytes(&make_q8(952, ffn_rows, cols)).unwrap();
    let d_down = gpu.upload_bytes(&make_q8(953, out_rows, ffn_rows)).unwrap();
    let x = det_vec(954, cols, 0.35);
    let lora_a = det_vec(955, rank * ffn_rows, 0.05);
    let lora_b = det_vec(956, rank * out_rows, 0.05);
    let d_x = upload_f32(&mut gpu, &x);
    let d_lora_a = upload_f32(&mut gpu, &lora_a);
    let d_lora_b = upload_f32(&mut gpu, &lora_b);

    let d_hidden = gpu.buffer((ffn_rows * 4) as u64).unwrap();
    let d_lora_t = gpu.buffer((rank * 4) as u64).unwrap();
    let d_down_out = gpu.buffer((out_rows * 4) as u64).unwrap();
    let d_ref_gate = gpu.buffer((ffn_rows * 4) as u64).unwrap();
    let d_ref_up = gpu.buffer((ffn_rows * 4) as u64).unwrap();
    let d_ref_down = gpu.buffer((out_rows * 4) as u64).unwrap();

    gpu.linear_gemm(&d_gate, 8, ffn_rows as u64, cols as u64, 0, d_x.base(), cols as u64, 1, d_ref_gate.base(), ffn_rows as u64, &scratch, false).unwrap();
    gpu.linear_gemm(&d_up, 8, ffn_rows as u64, cols as u64, 0, d_x.base(), cols as u64, 1, d_ref_up.base(), ffn_rows as u64, &scratch, false).unwrap();
    let ref_g = read_f32(&mut gpu, &d_ref_gate, ffn_rows);
    let ref_u = read_f32(&mut gpu, &d_ref_up, ffn_rows);
    let ref_hidden: Vec<f32> = ref_g.iter().zip(&ref_u).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
    let d_ref_hidden = upload_f32(&mut gpu, &ref_hidden);
    gpu.linear_gemm(&d_down, 8, out_rows as u64, ffn_rows as u64, 0, d_ref_hidden.base(), ffn_rows as u64, 1, d_ref_down.base(), out_rows as u64, &scratch, false).unwrap();
    let ref_down = read_f32(&mut gpu, &d_ref_down, out_rows);

    let mut ref_t = vec![0.0f32; rank];
    for k in 0..rank {
        ref_t[k] = (0..ffn_rows).map(|c| lora_a[k * ffn_rows + c] * ref_hidden[c]).sum();
    }
    let mut ref_down_lora = ref_down.clone();
    for r in 0..out_rows {
        for k in 0..rank {
            ref_down_lora[r] += lora_b[k * out_rows + r] * ref_t[k];
        }
    }

    let handled = gpu
        .muse_fused_gate_up_swiglu(
            &d_gate, 8, &d_up, 8, ffn_rows as u64, cols as u64,
            d_x.base() as *const std::ffi::c_void, d_hidden.base(),
            Some((d_lora_a.base() as *const std::ffi::c_void, rank as u64, d_lora_t.base())),
        )
        .unwrap();
    if handled {
        gpu.muse_wmma_linear_lora(
            &d_down, 8, out_rows as u64, ffn_rows as u64, d_hidden.base(), 1, d_down_out.base(),
            d_lora_b.base() as *const std::ffi::c_void, d_lora_t.base() as *const std::ffi::c_void,
            rank as u64, &scratch,
        )
        .unwrap();
        let got_h = read_f32(&mut gpu, &d_hidden, ffn_rows);
        let got_t = read_f32(&mut gpu, &d_lora_t, rank);
        let got_dl = read_f32(&mut gpu, &d_down_out, out_rows);
        let rms_h = (ref_hidden.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / ffn_rows as f64).sqrt() as f32;
        let rms_t = (ref_t.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / rank as f64).sqrt() as f32;
        let rms_dl = (ref_down_lora.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / out_rows as f64).sqrt() as f32;
        let diff_h = max_abs_diff(&got_h, &ref_hidden);
        let diff_t = max_abs_diff(&got_t, &ref_t);
        let diff_dl = max_abs_diff(&got_dl, &ref_down_lora);
        assert!(diff_h <= (rms_h * 8e-3).max(5e-3), "q8_0 fused hidden mismatch: diff={diff_h} rms={rms_h}");
        assert!(diff_t <= (rms_t * 8e-3).max(5e-3), "q8_0 fused lora_t mismatch: diff={diff_t} rms={rms_t}");
        assert!(diff_dl <= (rms_dl * 8e-3).max(5e-3), "q8_0 fused down+lora mismatch: diff={diff_dl} rms={rms_dl}");
    }
}

#[test]
fn muse_multirow_fused_gate_up_swiglu_and_gqa_lora_match_reference() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    gpu.muse_fast_vec1(false).unwrap(); // sets muse_q8_soa = true, keeps WMMA parity
    let scratch = gpu.buffer(32 << 20).unwrap();

    // Helper: pack Q4_K / Q8_0 matrices for multi-row fused Gate+Up+SwiGLU tests.
    let make_q4k = |seed: u64, rows: usize, cols: usize| -> Vec<u8> {
        let units = cols / 256;
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut out = vec![0u8; rows * units * 144];
        for r in 0..rows {
            for u in 0..units {
                let off = (r * units + u) * 144;
                // d = 0.015625 (0x2400), dmin = 0.0078125 (0x2000)
                out[off] = 0x00;
                out[off + 1] = 0x24;
                out[off + 2] = 0x00;
                out[off + 3] = 0x20;
                for b in 4..144 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    out[off + b] = (s >> 56) as u8;
                }
            }
        }
        out
    };
    let make_q8 = |seed: u64, rows: usize, cols: usize| -> Vec<u8> {
        let blocks = cols / 32;
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut out = vec![0u8; rows * blocks * 34];
        for r in 0..rows {
            for b in 0..blocks {
                let off = (r * blocks + b) * 34;
                out[off] = 0x00;
                out[off + 1] = 0x24;
                for i in 2..34 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    out[off + i] = ((s >> 56) as i8).clamp(-60, 60) as u8;
                }
            }
        }
        out
    };

    // 1. Multi-row (steps = 2, 6, 8, 12) fused Gate+Up+SwiGLU (+ LoRA rank=1 and rank=4)
    //    must match unfused muse_wmma_linears + swiglu 0-ULP bitwise on hidden_out.
    for &(kind, ffn_rows, cols) in &[(12u32, 256usize, 512usize), (12, 1280, 512), (8, 1280, 512)] {
        let g_bytes = if kind == 12 { make_q4k(701 + ffn_rows as u64, ffn_rows, cols) } else { make_q8(702, ffn_rows, cols) };
        let u_bytes = if kind == 12 { make_q4k(703 + ffn_rows as u64, ffn_rows, cols) } else { make_q8(704, ffn_rows, cols) };
        let d_gate = gpu.upload_bytes(&g_bytes).unwrap();
        let d_up = gpu.upload_bytes(&u_bytes).unwrap();

        for &(steps, rank) in &[(2usize, 0usize), (6, 1), (8, 4), (12, 1)] {
            let x = det_vec(710 + steps as u64, steps * cols, 0.4);
            let d_x = upload_f32(&mut gpu, &x);
            let d_ref_g = gpu.buffer((steps * ffn_rows * 4) as u64).unwrap();
            let d_ref_u = gpu.buffer((steps * ffn_rows * 4) as u64).unwrap();
            let d_ref_h = gpu.buffer((steps * ffn_rows * 4) as u64).unwrap();
            let items = [
                crate::ops::Linear {
                    weights: d_gate,
                    kind,
                    rows: ffn_rows as u64,
                    cols: cols as u64,
                    first_row: 0,
                    input: d_x.base(),
                    output: d_ref_g.base(),
                },
                crate::ops::Linear {
                    weights: d_up,
                    kind,
                    rows: ffn_rows as u64,
                    cols: cols as u64,
                    first_row: 0,
                    input: d_x.base(),
                    output: d_ref_u.base(),
                },
            ];
            gpu.muse_wmma_linears(&items, steps as u64, cols as u64, ffn_rows as u64, &scratch).unwrap();
            gpu.swiglu(d_ref_g.base(), d_ref_u.base(), steps as u64, ffn_rows as u64, 0.0, None, d_ref_h.base()).unwrap();
            let ref_h = read_f32(&mut gpu, &d_ref_h, steps * ffn_rows);

            let d_got_h = gpu.buffer((steps * ffn_rows * 4) as u64).unwrap();
            let lora_a = if rank > 0 { det_vec(720 + rank as u64, rank * ffn_rows, 0.1) } else { Vec::new() };
            let d_lora_a = if rank > 0 { Some(upload_f32(&mut gpu, &lora_a)) } else { None };
            let d_lora_t = if rank > 0 { Some(gpu.buffer((steps * rank * 4) as u64).unwrap()) } else { None };
            let lora_arg = match (&d_lora_a, &d_lora_t) {
                (Some(a), Some(t)) => Some((a.base() as *const std::ffi::c_void, rank as u64, t.base())),
                _ => None,
            };
            let handled = gpu
                .muse_fused_gate_up_swiglu_steps(
                    &d_gate, kind, &d_up, kind, ffn_rows as u64, cols as u64, steps as u64,
                    d_x.base() as *const std::ffi::c_void, d_got_h.base(), lora_arg,
                )
                .unwrap();
            if handled {
                let got_h = read_f32(&mut gpu, &d_got_h, steps * ffn_rows);
                let mut diff_bits = 0usize;
                for i in 0..ref_h.len() {
                    if got_h[i].to_bits() != ref_h[i].to_bits() {
                        diff_bits += 1;
                    }
                }
                assert_eq!(
                    diff_bits, 0,
                    "kind={kind} rows={ffn_rows} steps={steps} rank={rank} fused hidden 0-ULP mismatch: {diff_bits} elems"
                );
                if let Some(t_buf) = &d_lora_t {
                    let got_t = read_f32(&mut gpu, t_buf, steps * rank);
                    let mut ref_t = vec![0.0f32; steps * rank];
                    for m in 0..steps {
                        for k in 0..rank {
                            ref_t[m * rank + k] = (0..ffn_rows)
                                .map(|c| lora_a[k * ffn_rows + c] * ref_h[m * ffn_rows + c])
                                .sum();
                        }
                    }
                    let err_t = max_abs_diff(&got_t, &ref_t);
                    let max_t = ref_t.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                    assert!(
                        err_t <= (max_t * 1e-5).max(1e-4),
                        "kind={kind} rows={ffn_rows} steps={steps} rank={rank} fused lora_t mismatch: err={err_t} max={max_t}"
                    );
                }
            }
        }
    }

    // 2. Fused GQA attention + attn_output LoRA A (rows=1 and rows=6, both splits > 1 and tree).
    let heads = 16usize;
    let kv_heads = 1usize;
    let dim = 128usize;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let seq = 140usize;
    let all_k = det_vec(740, seq * kv_heads * dim, 0.5);
    let all_v = det_vec(741, seq * kv_heads * dim, 0.5);
    let all_pos: Vec<i32> = (0..seq as i32).collect();
    let d_k = gpu.buffer((seq * kv_heads * dim * 2) as u64).unwrap();
    let d_v = gpu.buffer((seq * kv_heads * dim * 2) as u64).unwrap();
    let d_ak = upload_f32(&mut gpu, &all_k);
    let d_av = upload_f32(&mut gpu, &all_v);
    let d_ap = upload_i32(&mut gpu, &all_pos);
    gpu.muse_kv_append(d_ak.base(), d_av.base(), d_ap.base(), seq as u64, kv_heads as u64, dim as u64, d_k.base(), d_v.base(), seq as u64, false).unwrap();

    let attn_scratch = gpu.buffer((16 * heads * 64 * (dim + 2) * 4) as u64).unwrap();
    for &(rows, rank) in &[(1usize, 1usize), (6, 4)] {
        let q = det_vec(750 + rows as u64, rows * heads * dim, 0.5);
        let g = det_vec(760 + rows as u64, rows * heads * dim, 0.8);
        let pos: Vec<i32> = (0..rows).map(|i| (seq - rows + i) as i32).collect();
        let lora_a = det_vec(770 + rows as u64, rank * heads * dim, 0.1);
        let d_q = upload_f32(&mut gpu, &q);
        let d_g = upload_f32(&mut gpu, &g);
        let d_p = upload_i32(&mut gpu, &pos);
        let d_la = upload_f32(&mut gpu, &lora_a);

        let d_out_ref = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
        let d_t_ref = gpu.buffer((rows * rank * 4) as u64).unwrap();
        gpu.muse_gqa_attention(
            d_q.base(), d_k.base(), d_v.base(), seq as u64, d_p.base(), 0, Some(d_g.base()),
            rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&attn_scratch), d_out_ref.base(),
        ).unwrap();
        gpu.muse_lora_proj_a(
            d_out_ref.base() as *const std::ffi::c_void, false, rows as u64, (heads * dim) as u64,
            d_la.base() as *const std::ffi::c_void, rank as u64, d_t_ref.base(),
        ).unwrap();

        let d_out_got = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
        let d_t_got = gpu.buffer((rows * rank * 4) as u64).unwrap();
        gpu.muse_gqa_attention_lora(
            d_q.base(), d_k.base(), d_v.base(), seq as u64, d_p.base(), 0, Some(d_g.base()),
            rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, false, Some(&attn_scratch), d_out_got.base(),
            d_la.base() as *const std::ffi::c_void, rank as u64, d_t_got.base(),
        ).unwrap();

        let out_ref = read_f32(&mut gpu, &d_out_ref, rows * heads * dim);
        let out_got = read_f32(&mut gpu, &d_out_got, rows * heads * dim);
        let t_ref = read_f32(&mut gpu, &d_t_ref, rows * rank);
        let t_got = read_f32(&mut gpu, &d_t_got, rows * rank);
        assert_eq!(out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let err_t = max_abs_diff(&t_got, &t_ref);
        assert!(err_t < 1e-4, "muse_gqa_attention_lora rows={rows} rank={rank} err={err_t}");
    }

    // 3. F16 16-row SoA (promoted BF16 -> F16) must match row-major F16 0-ULP bitwise at steps=16.
    let f_rows = 256usize;
    let f_cols = 512usize;
    let bf16_f32 = det_vec(780, f_rows * f_cols, 0.5);
    let mut bf16_bytes = Vec::with_capacity(f_rows * f_cols * 2);
    for &v in &bf16_f32 {
        let bits = (v.to_bits() >> 16) as u16;
        bf16_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let d_bf16 = gpu.upload_bytes(&bf16_bytes).unwrap();
    let d_f16_ref = gpu.buffer((f_rows * f_cols * 2) as u64).unwrap();
    let d_f16_soa = gpu.buffer((f_rows * f_cols * 2) as u64).unwrap();
    gpu.test_expand(&d_bf16, 30, f_rows as u64, f_cols as u64, &d_f16_ref, true).unwrap();  // generic=1 -> NOT tagged f16_promoted
    gpu.test_expand(&d_bf16, 30, f_rows as u64, f_cols as u64, &d_f16_soa, false).unwrap(); // generic=0 -> tagged f16_promoted -> SoA!
    let x16 = det_vec(781, 16 * f_cols, 0.4);
    let d_x16 = upload_f32(&mut gpu, &x16);
    let d_y_ref = gpu.buffer((16 * f_rows * 4) as u64).unwrap();
    let d_y_soa = gpu.buffer((16 * f_rows * 4) as u64).unwrap();
    let item_ref = [crate::ops::Linear { weights: d_f16_ref, kind: 1, rows: f_rows as u64, cols: f_cols as u64, first_row: 0, input: d_x16.base(), output: d_y_ref.base() }];
    let item_soa = [crate::ops::Linear { weights: d_f16_soa, kind: 1, rows: f_rows as u64, cols: f_cols as u64, first_row: 0, input: d_x16.base(), output: d_y_soa.base() }];
    gpu.muse_wmma_linears(&item_ref, 16, f_cols as u64, f_rows as u64, &scratch).unwrap();
    gpu.muse_wmma_linears(&item_soa, 16, f_cols as u64, f_rows as u64, &scratch).unwrap();
    let y_ref = read_f32(&mut gpu, &d_y_ref, 16 * f_rows);
    let y_soa = read_f32(&mut gpu, &d_y_soa, 16 * f_rows);
    let mut diff_bits = 0usize;
    for i in 0..y_ref.len() {
        if y_ref[i].to_bits() != y_soa[i].to_bits() {
            diff_bits += 1;
        }
    }
    assert_eq!(diff_bits, 0, "F16 16-row SoA vs row-major 0-ULP mismatch: {diff_bits} elems");
}

#[test]
fn non_muse_q4k_wmma_preserves_row_major_and_captured_graph() {
    // Without calling `muse_fast_vec1` (i.e. NemoChonk and other non-Muse architectures),
    // calling `muse_wmma_linears` on an uploaded Q4_K weight matrix must NOT repack the buffer
    // into 16-row SoA, so row-major GEMV and any captured decode graph remain bitwise intact.
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let rows = 128usize;
    let cols = 512usize;
    let units = cols / 256;
    let mut s = 901u64.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut w_bytes = vec![0u8; rows * units * 144];
    for r in 0..rows {
        for u in 0..units {
            let off = (r * units + u) * 144;
            w_bytes[off] = 0x00;
            w_bytes[off + 1] = 0x24;
            w_bytes[off + 2] = 0x00;
            w_bytes[off + 3] = 0x20;
            for b in 4..144 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                w_bytes[off + b] = (s >> 56) as u8;
            }
        }
    }
    let d_w = gpu.upload_bytes(&w_bytes).unwrap();
    let x1 = det_vec(902, cols, 0.5);
    let x4 = det_vec(903, 4 * cols, 0.5);
    let d_x1 = upload_f32(&mut gpu, &x1);
    let d_x4 = upload_f32(&mut gpu, &x4);
    let d_y1_ref = gpu.buffer((rows * 4) as u64).unwrap();
    let d_y1_after = gpu.buffer((rows * 4) as u64).unwrap();
    let d_y4 = gpu.buffer((4 * rows * 4) as u64).unwrap();
    let scratch = gpu.buffer(16 << 20).unwrap();

    // 1. Capture & run a row-major decode graph on `d_w`.
    gpu.graph_begin().unwrap();
    gpu.linear(&d_w, 12, rows as u64, cols as u64, 0, d_x1.base(), cols as u64, 1, d_y1_ref.base(), rows as u64, &scratch).unwrap();
    gpu.graph_end(77, true).unwrap();
    assert!(Backend::graph_run_all(&mut [&mut gpu], 77).unwrap());
    let y_before = read_f32(&mut gpu, &d_y1_ref, rows);

    // 2. Run a 4-row `muse_wmma_linears` pass (the exact path NemoChonk uses on HIP).
    let item = [crate::ops::Linear {
        weights: d_w,
        kind: 12,
        rows: rows as u64,
        cols: cols as u64,
        first_row: 0,
        input: d_x4.base(),
        output: d_y4.base(),
    }];
    gpu.muse_wmma_linears(&item, 4, cols as u64, rows as u64, &scratch).unwrap();

    // 3. Replaying the captured decode graph and running a fresh row-major `linear` must match 0-ULP,
    //    and the raw weight bytes on GPU must remain unmodified row-major Q4_K.
    gpu.zero(&d_y1_ref).unwrap();
    assert!(Backend::graph_run_all(&mut [&mut gpu], 77).unwrap(), "captured graph should stay valid when no repack occurs");
    let y_replayed = read_f32(&mut gpu, &d_y1_ref, rows);
    assert_eq!(
        y_before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        y_replayed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "replayed decode graph diverged after non-Muse muse_wmma_linears"
    );
    gpu.linear(&d_w, 12, rows as u64, cols as u64, 0, d_x1.base(), cols as u64, 1, d_y1_after.base(), rows as u64, &scratch).unwrap();
    let y_after = read_f32(&mut gpu, &d_y1_after, rows);
    assert_eq!(
        y_before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        y_after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "fresh row-major linear diverged after non-Muse muse_wmma_linears"
    );
    let mut got_bytes = vec![0u8; w_bytes.len()];
    gpu.read_buffer(&d_w, 0, &mut got_bytes).unwrap();
    assert_eq!(got_bytes, w_bytes, "Q4_K weights were mutated without muse_q8_soa enabled");
}

#[test]
fn muse_wmma_multi_tile_and_linear_send_over16_match_reference() {
    let mut g0 = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    g0.configure_gemm(2, true).unwrap();
    let rows = 64usize;
    let cols = 512usize;
    let scratch0 = g0.buffer(16 << 20).unwrap();

    // Build deterministic weights for Q4_K (12), F16 (1), and BF16 (30 — unsupported by WMMA,
    // forcing the >16-row fallback path).
    let make_w = |kind: u32, salt: u64| -> Vec<u8> {
        let rb = crate::formats::matrix_bytes(kind, 1, cols).unwrap();
        let mut bytes = vec![0u8; rows * rb];
        let mut st = 0x9e3779b97f4a7c15u64 ^ salt ^ (u64::from(kind) << 16);
        let mut next = || -> u8 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u8
        };
        for r in 0..rows {
            let row = &mut bytes[r * rb..(r + 1) * rb];
            if kind == 1 {
                for c in 0..cols {
                    let v = (((r * 19 + c * 7 + salt as usize) % 251) as f32 - 125.0) * 0.004;
                    row[2 * c..2 * c + 2].copy_from_slice(&crate::formats::f32_to_f16(v).to_le_bytes());
                }
            } else if kind == 30 {
                for c in 0..cols {
                    let v = (((r * 23 + c * 11 + salt as usize) % 251) as f32 - 125.0) * 0.004;
                    let bf = (v.to_bits() >> 16) as u16;
                    row[2 * c..2 * c + 2].copy_from_slice(&bf.to_le_bytes());
                }
            } else {
                for b in row.iter_mut() {
                    *b = next();
                }
                for blk in 0..(cols / 256) {
                    let d = (0x2600u16 + (((r + blk) & 3) as u16) * 0x100).to_le_bytes();
                    let dmin = 0x2200u16.to_le_bytes();
                    row[blk * 144..blk * 144 + 2].copy_from_slice(&d);
                    row[blk * 144 + 2..blk * 144 + 4].copy_from_slice(&dmin);
                }
            }
        }
        bytes
    };

    let steps = 20usize;
    let x: Vec<f32> = (0..steps * cols)
        .map(|i| (((i * 37 + 13) % 257) as f32 - 128.0) * 0.01)
        .collect();
    let d_x0 = upload_f32(&mut g0, &x);
    let d_out0 = g0.buffer((steps * rows * 4) as u64).unwrap();
    let d_ref0 = g0.buffer((steps * rows * 4) as u64).unwrap();

    for &kind in &[12u32, 1u32, 30u32] {
        let w = make_w(kind, 1);
        let d_w = g0.buffer(w.len() as u64).unwrap();
        g0.write_buffer(&d_w, 0, &w).unwrap();
        // Reference via row-major `linear` with scratch.
        g0.linear(&d_w, kind, rows as u64, cols as u64, 0, d_x0.base(), cols as u64, steps as u64, d_ref0.base(), rows as u64, &scratch0).unwrap();
        let ref_y = read_f32(&mut g0, &d_ref0, steps * rows);
        let item = [crate::ops::Linear {
            weights: d_w,
            kind,
            rows: rows as u64,
            cols: cols as u64,
            first_row: 0,
            input: d_x0.base(),
            output: d_out0.base(),
        }];
        g0.muse_wmma_linears(&item, steps as u64, cols as u64, rows as u64, &scratch0).unwrap();
        let got_y = read_f32(&mut g0, &d_out0, steps * rows);
        let max_err = got_y.iter().zip(&ref_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_ref = ref_y.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
        assert!(max_err / max_ref < 2e-2, "muse_wmma_linears >16 mismatch kind={kind}: max_err={max_err} max_ref={max_ref}");
    }

    // On 2+ GPU hosts (e.g. doggybox 2xR9700), directly test `muse_wmma_linear_send` with steps=20
    // on both Q4_K (multi-tile WMMA linked send) and BF16 (>16 zero-scratch 6-row fallback).
    if let Ok(mut g1) = Backend::new(1, 512 << 20) {
        g1.configure_gemm(2, true).unwrap();
        if Backend::link_parts(&mut g0, &mut g1, (64 * rows) as u64).is_ok() {
            let d_x1 = upload_f32(&mut g1, &x);
            let d_part0 = g0.buffer((steps * rows * 4) as u64).unwrap();
            let d_part1 = g1.buffer((steps * rows * 4) as u64).unwrap();
            let d_sum0 = g0.buffer((steps * rows * 4) as u64).unwrap();
            let d_sum1 = g1.buffer((steps * rows * 4) as u64).unwrap();
            let d_ref1 = g1.buffer((steps * rows * 4) as u64).unwrap();
            let scratch1 = g1.buffer(16 << 20).unwrap();
            for &kind in &[12u32, 30u32] {
                let w0 = make_w(kind, 10);
                let w1 = make_w(kind, 20);
                let d_w0 = g0.buffer(w0.len() as u64).unwrap();
                let d_w1 = g1.buffer(w1.len() as u64).unwrap();
                g0.write_buffer(&d_w0, 0, &w0).unwrap();
                g1.write_buffer(&d_w1, 0, &w1).unwrap();
                g0.linear(&d_w0, kind, rows as u64, cols as u64, 0, d_x0.base(), cols as u64, steps as u64, d_ref0.base(), rows as u64, &scratch0).unwrap();
                g1.linear(&d_w1, kind, rows as u64, cols as u64, 0, d_x1.base(), cols as u64, steps as u64, d_ref1.base(), rows as u64, &scratch1).unwrap();
                let ref0 = read_f32(&mut g0, &d_ref0, steps * rows);
                let ref1 = read_f32(&mut g1, &d_ref1, steps * rows);
                let expected: Vec<f32> = ref0.iter().zip(&ref1).map(|(a, b)| a + b).collect();

                g0.muse_wmma_linear_send(0, &d_w0, kind, rows as u64, cols as u64, d_x0.base(), steps as u64, d_part0.base()).unwrap();
                g1.muse_wmma_linear_send(0, &d_w1, kind, rows as u64, cols as u64, d_x1.base(), steps as u64, d_part1.base()).unwrap();
                g0.part_receive(0, d_part0.base(), (steps * rows) as u64, d_sum0.base()).unwrap();
                g1.part_receive(0, d_part1.base(), (steps * rows) as u64, d_sum1.base()).unwrap();
                let got0 = read_f32(&mut g0, &d_sum0, steps * rows);
                let got1 = read_f32(&mut g1, &d_sum1, steps * rows);
                for (dev, got) in [(0, &got0), (1, &got1)] {
                    let max_err = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let max_ref = expected.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                    assert!(
                        max_err / max_ref < 2e-2,
                        "muse_wmma_linear_send >16 mismatch dev={dev} kind={kind}: max_err={max_err} max_ref={max_ref}"
                    );
                }
            }
        }
    }
}

#[test]
fn muse_gqa_shared_paged_prefill_decode_tree_compact_cow_match_contiguous() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let heads = 16usize;
    let kv_heads = 1usize;
    let dim = 128usize;
    let page_size = 256usize;
    let total_pages = 4usize;
    let pool_rows = total_pages * page_size;
    let prefill_n = 300usize; // Crosses 256-token page boundary!
    let scale = 1.0f32 / (dim as f32).sqrt();

    let norm_w = vec![1.0f32; dim];
    let d_qw = upload_f32(&mut gpu, &norm_w);
    let d_kw = upload_f32(&mut gpu, &norm_w);
    let scratch = gpu.buffer(32 << 20).unwrap();
    let attn_scratch = gpu.buffer((16 * heads * 64 * (dim + 2) * 4) as u64).unwrap();

    // Scrambled logical->physical page table for slot 0: logical 0 -> phys 3, logical 1 -> phys 1.
    let pt_slot0: [i32; 4] = [3, 1, -1, -1];
    let pt_slot1: [i32; 4] = [2, 0, -1, -1];
    let d_pt0 = gpu.buffer((pt_slot0.len() * 4) as u64).unwrap();
    let d_pt1 = gpu.buffer((pt_slot1.len() * 4) as u64).unwrap();
    gpu.write_buffer(&d_pt0, 0, &pt_slot0).unwrap();
    gpu.write_buffer(&d_pt1, 0, &pt_slot1).unwrap();

    for &kv_q8 in &[true, false] {
        let head_b = if kv_q8 { 144usize } else { dim * 2 };
        let kv_bytes = (pool_rows * kv_heads * head_b) as u64;
        let d_kc_contig = gpu.buffer(kv_bytes).unwrap();
        let d_vc_contig = gpu.buffer(kv_bytes).unwrap();
        let d_kc_paged = gpu.buffer(kv_bytes).unwrap();
        let d_vc_paged = gpu.buffer(kv_bytes).unwrap();
        gpu.zero(&d_kc_contig).unwrap();
        gpu.zero(&d_vc_contig).unwrap();
        gpu.zero(&d_kc_paged).unwrap();
        gpu.zero(&d_vc_paged).unwrap();

        // 1. Prefill 300 rows (crossing page 0 -> page 1): contiguous vs scrambled SharedPaged.
        let q_pre: Vec<f32> = (0..prefill_n * heads * dim).map(|i| (((i * 29 + 7) % 251) as f32 - 125.0) * 0.01).collect();
        let k_pre: Vec<f32> = (0..prefill_n * kv_heads * dim).map(|i| (((i * 17 + 13) % 241) as f32 - 120.0) * 0.01).collect();
        let v_pre: Vec<f32> = (0..prefill_n * kv_heads * dim).map(|i| (((i * 19 + 3) % 239) as f32 - 119.0) * 0.01).collect();
        let g_pre: Vec<f32> = (0..prefill_n * heads * dim).map(|i| (((i * 11 + 5) % 199) as f32 - 99.0) * 0.01).collect();
        let pos_pre: Vec<i32> = (0..prefill_n as i32).collect();

        let d_q_c = upload_f32(&mut gpu, &q_pre);
        let d_q_p = upload_f32(&mut gpu, &q_pre);
        let d_k = upload_f32(&mut gpu, &k_pre);
        let d_v = upload_f32(&mut gpu, &v_pre);
        let d_g = upload_f32(&mut gpu, &g_pre);
        let d_pos = gpu.buffer((prefill_n * 4) as u64).unwrap();
        gpu.write_buffer(&d_pos, 0, &pos_pre).unwrap();
        let d_out_c = gpu.buffer((prefill_n * heads * dim * 4) as u64).unwrap();
        let d_out_p = gpu.buffer((prefill_n * heads * dim * 4) as u64).unwrap();

        gpu.muse_qk_norm_rope_kv(
            d_q_c.base(), d_k.base(), d_v.base(), &d_qw, &d_kw, d_pos.base(), None,
            prefill_n as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, false, kv_q8,
        ).unwrap();
        gpu.muse_gqa_attention_prefill(
            d_q_c.base(), d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, d_pos.base(),
            0, 0, Some(d_g.base()), prefill_n as u64, heads as u64, kv_heads as u64, dim as u64,
            scale, kv_q8, Some(&scratch), d_out_c.base(),
        ).unwrap();

        gpu.muse_qk_norm_rope_kv_paged(
            d_q_p.base(), d_k.base(), d_v.base(), &d_qw, &d_kw, d_pos.base(), None, None,
            prefill_n as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, false, kv_q8,
            Some(d_pt0.base()), pt_slot0.len() as u64, page_size as u64,
        ).unwrap();
        gpu.muse_gqa_attention_paged(
            d_q_p.base(), d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, d_pos.base(),
            None, None, 0, 0, Some(d_g.base()), prefill_n as u64, heads as u64, kv_heads as u64, dim as u64,
            scale, kv_q8, Some(&scratch), d_out_p.base(),
            Some(d_pt0.base()), pt_slot0.len() as u64, page_size as u64, None, 0, None,
        ).unwrap();

        let out_c = read_f32(&mut gpu, &d_out_c, prefill_n * heads * dim);
        let out_p = read_f32(&mut gpu, &d_out_p, prefill_n * heads * dim);
        assert_eq!(
            out_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "SharedPaged prefill diverged from contiguous (kv_q8={kv_q8})"
        );

        // 2. Single-row decode at pos=300: contiguous vs SharedPaged (0-ULP bitwise match).
        let q1: Vec<f32> = (0..heads * dim).map(|i| (((i * 31 + 11) % 233) as f32 - 116.0) * 0.01).collect();
        let k1: Vec<f32> = (0..kv_heads * dim).map(|i| (((i * 13 + 5) % 229) as f32 - 114.0) * 0.01).collect();
        let v1: Vec<f32> = (0..kv_heads * dim).map(|i| (((i * 23 + 9) % 227) as f32 - 113.0) * 0.01).collect();
        let g1: Vec<f32> = (0..heads * dim).map(|i| (((i * 7 + 3) % 197) as f32 - 98.0) * 0.01).collect();
        let pos1 = [prefill_n as i32];
        let d_q1c = upload_f32(&mut gpu, &q1);
        let d_q1p = upload_f32(&mut gpu, &q1);
        let d_k1 = upload_f32(&mut gpu, &k1);
        let d_v1 = upload_f32(&mut gpu, &v1);
        let d_g1 = upload_f32(&mut gpu, &g1);
        let d_pos1 = gpu.buffer(4).unwrap();
        gpu.write_buffer(&d_pos1, 0, &pos1[0].to_le_bytes()).unwrap();
        let d_o1c = gpu.buffer((heads * dim * 4) as u64).unwrap();
        let d_o1p = gpu.buffer((heads * dim * 4) as u64).unwrap();

        gpu.muse_qk_norm_rope_kv(
            d_q1c.base(), d_k1.base(), d_v1.base(), &d_qw, &d_kw, d_pos1.base(), None,
            1, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, false, kv_q8,
        ).unwrap();
        gpu.muse_gqa_attention(
            d_q1c.base(), d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, d_pos1.base(),
            0, Some(d_g1.base()), 1, heads as u64, kv_heads as u64, dim as u64,
            scale, kv_q8, Some(&attn_scratch), d_o1c.base(),
        ).unwrap();

        gpu.muse_qk_norm_rope_kv_paged(
            d_q1p.base(), d_k1.base(), d_v1.base(), &d_qw, &d_kw, d_pos1.base(), None, None,
            1, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, false, kv_q8,
            Some(d_pt0.base()), pt_slot0.len() as u64, page_size as u64,
        ).unwrap();
        gpu.muse_gqa_attention_paged(
            d_q1p.base(), d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, d_pos1.base(),
            None, None, -1, 0, Some(d_g1.base()), 1, heads as u64, kv_heads as u64, dim as u64,
            scale, kv_q8, Some(&attn_scratch), d_o1p.base(),
            Some(d_pt0.base()), pt_slot0.len() as u64, page_size as u64, None, 0, None,
        ).unwrap();

        let o1c = read_f32(&mut gpu, &d_o1c, heads * dim);
        let o1p = read_f32(&mut gpu, &d_o1p, heads * dim);
        assert_eq!(
            o1c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            o1p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "SharedPaged decode diverged from contiguous (kv_q8={kv_q8})"
        );

        // 3. CoW page copy (`muse_kv_copy_page`: phys 3 -> phys 2, phys 1 -> phys 0) + paged compact!
        let tbl = gpu.buffer(Backend::MUSE_KV_LAYER_DESC_BYTES).unwrap();
        gpu.muse_kv_table_init_paged(
            &tbl,
            &[d_kc_paged.base() as *const std::ffi::c_void],
            &[d_vc_paged.base() as *const std::ffi::c_void],
            &[pool_rows as u64],
            &[0],
            &[std::ffi::c_int::from(kv_q8)],
            kv_heads as u64,
            Some(d_pt1.base()),
            pt_slot1.len() as u64,
            page_size as u64,
        ).unwrap();
        gpu.muse_kv_copy_page(&tbl, 1, kv_heads as u64, 3, 2, page_size as u64).unwrap();
        gpu.muse_kv_copy_page(&tbl, 1, kv_heads as u64, 1, 0, page_size as u64).unwrap();

        // Decode on slot 1 using its CoW-copied pages [2, 0] must match slot 0 / contiguous 0-ULP!
        let d_o1_cow = gpu.buffer((heads * dim * 4) as u64).unwrap();
        gpu.muse_gqa_attention_paged(
            d_q1p.base(), d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, d_pos1.base(),
            None, None, -1, 0, Some(d_g1.base()), 1, heads as u64, kv_heads as u64, dim as u64,
            scale, kv_q8, Some(&attn_scratch), d_o1_cow.base(),
            Some(d_pt1.base()), pt_slot1.len() as u64, page_size as u64, None, 0, None,
        ).unwrap();
        let o1_cow = read_f32(&mut gpu, &d_o1_cow, heads * dim);
        assert_eq!(
            o1c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            o1_cow.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "SharedPaged CoW-copied pages diverged from contiguous (kv_q8={kv_q8})"
        );

        // 4. Batched 2-slot `sd_muse_slot_attn_desc` with DIFFERENT page tables (`pt_slot0` vs `pt_slot1`)!
        if gpu.muse_supports_batched_attn() {
            let mut q2 = q1.clone();
            q2.extend_from_slice(&q1);
            let mut k2 = k1.clone();
            k2.extend_from_slice(&k1);
            let mut v2 = v1.clone();
            v2.extend_from_slice(&v1);
            let mut g2 = g1.clone();
            g2.extend_from_slice(&g1);
            let d_q2 = upload_f32(&mut gpu, &q2);
            let d_k2 = upload_f32(&mut gpu, &k2);
            let d_v2 = upload_f32(&mut gpu, &v2);
            let d_g2 = upload_f32(&mut gpu, &g2);
            let pos2 = [(prefill_n + 1) as i32, (prefill_n + 1) as i32];
            let d_pos2 = gpu.buffer(8).unwrap();
            gpu.write_buffer(&d_pos2, 0, &pos2).unwrap();
            let hb = head_b as u32;
            let flags = u32::from(kv_q8) << 2;
            let descs = [
                straydog_gpu::ffi::sd_muse_slot_attn_desc {
                    k_cache: d_kc_paged.base(),
                    v_cache: d_vc_paged.base(),
                    page_table: d_pt0.base() as *const i32,
                    cache_rows: pool_rows as u64,
                    k_head_bytes: hb,
                    v_head_bytes: hb,
                    row_off: 0,
                    rows: 1,
                    flags,
                    page_size: page_size as u32,
                    page_table_len: pt_slot0.len() as u32,
                    reserved: 0,
                },
                straydog_gpu::ffi::sd_muse_slot_attn_desc {
                    k_cache: d_kc_paged.base(),
                    v_cache: d_vc_paged.base(),
                    page_table: d_pt1.base() as *const i32,
                    cache_rows: pool_rows as u64,
                    k_head_bytes: hb,
                    v_head_bytes: hb,
                    row_off: 1,
                    rows: 1,
                    flags,
                    page_size: page_size as u32,
                    page_table_len: pt_slot1.len() as u32,
                    reserved: 0,
                },
            ];
            let d_descs = gpu.buffer((2 * std::mem::size_of::<straydog_gpu::ffi::sd_muse_slot_attn_desc>()) as u64).unwrap();
            gpu.write_buffer(&d_descs, 0, unsafe {
                std::slice::from_raw_parts(
                    descs.as_ptr().cast::<u8>(),
                    2 * std::mem::size_of::<straydog_gpu::ffi::sd_muse_slot_attn_desc>(),
                )
            }).unwrap();
            let d_o2 = gpu.buffer((2 * heads * dim * 4) as u64).unwrap();
            gpu.muse_qk_norm_rope_kv_batched(
                d_q2.base(), d_k2.base(), d_v2.base(), &d_qw, &d_kw, d_pos2.base(), d_pos2.base(), None,
                d_descs.base(), 2, 2, heads as u64, kv_heads as u64, dim as u64, 1e-5, kv_q8,
            ).unwrap();
            gpu.muse_gqa_attention_batched(
                d_q2.base(), d_descs.base(), 2, d_pos2.base(), d_pos2.base(), None, 0, Some(d_g2.base()),
                2, 1, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, false,
                Some(&attn_scratch), d_o2.base(),
            ).unwrap();
            let o2 = read_f32(&mut gpu, &d_o2, 2 * heads * dim);
            // Also compute single-slot contiguous reference at pos = prefill_n + 1 and assert
            // BOTH batched SharedPaged slots match contiguous 0-ULP!
            let d_q1_next = upload_f32(&mut gpu, &q1);
            let d_pos_next = gpu.buffer(4).unwrap();
            gpu.write_buffer(&d_pos_next, 0, &[(prefill_n + 1) as i32]).unwrap();
            let d_o1_next = gpu.buffer((heads * dim * 4) as u64).unwrap();
            gpu.muse_qk_norm_rope_kv(
                d_q1_next.base(), d_k1.base(), d_v1.base(), &d_qw, &d_kw, d_pos_next.base(), None,
                1, heads as u64, kv_heads as u64, dim as u64, 1e-5,
                d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, false, kv_q8,
            ).unwrap();
            gpu.muse_gqa_attention(
                d_q1_next.base(), d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, d_pos_next.base(),
                0, Some(d_g1.base()), 1, heads as u64, kv_heads as u64, dim as u64,
                scale, kv_q8, Some(&attn_scratch), d_o1_next.base(),
            ).unwrap();
            let o1_next_contig = read_f32(&mut gpu, &d_o1_next, heads * dim);
            let contig_bits: Vec<u32> = o1_next_contig.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                o2[..heads * dim].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                contig_bits,
                "Batched SharedPaged slot 0 diverged from contiguous reference (kv_q8={kv_q8})"
            );
            assert_eq!(
                o2[heads * dim..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                contig_bits,
                "Batched SharedPaged slot 1 diverged from contiguous reference (kv_q8={kv_q8})"
            );
        }

        // 5. Paged tree attention + cross-256-page-boundary non-contiguous KV compaction `[0, 2, 5]`:
        //    base = 254 spans logical page 0 (rows 254, 255 -> phys 3) and logical page 1 (256..259 -> phys 1).
        let tree_base = 254i32;
        let tree_n = 6usize;
        let tree_pos: Vec<i32> = (0..tree_n as i32).map(|i| tree_base + i).collect();
        // Tree topology: 0(d0) -> {1(d1), 2(d1)}; 1 -> {3(d2)}; 2 -> {4(d2), 5(d2)}.
        let tree_rope_pos: [i32; 6] = [
            tree_base,
            tree_base + 1,
            tree_base + 1,
            tree_base + 2,
            tree_base + 2,
            tree_base + 2,
        ];
        let mut anc = vec![0u8; tree_n * 16];
        let paths: [&[u8]; 6] = [&[0], &[0, 1], &[0, 2], &[0, 1, 3], &[0, 2, 4], &[0, 2, 5]];
        for (r, p) in paths.iter().enumerate() {
            for (d, &node) in p.iter().enumerate() {
                anc[r * 16 + d] = node;
            }
        }
        let qt: Vec<f32> = (0..tree_n * heads * dim).map(|i| (((i * 37 + 17) % 239) as f32 - 119.0) * 0.01).collect();
        let kt: Vec<f32> = (0..tree_n * kv_heads * dim).map(|i| (((i * 41 + 19) % 233) as f32 - 116.0) * 0.01).collect();
        let vt: Vec<f32> = (0..tree_n * kv_heads * dim).map(|i| (((i * 43 + 23) % 229) as f32 - 114.0) * 0.01).collect();
        let gt: Vec<f32> = (0..tree_n * heads * dim).map(|i| (((i * 13 + 7) % 193) as f32 - 96.0) * 0.01).collect();
        let d_qtc = upload_f32(&mut gpu, &qt);
        let d_qtp = upload_f32(&mut gpu, &qt);
        let d_kt = upload_f32(&mut gpu, &kt);
        let d_vt = upload_f32(&mut gpu, &vt);
        let d_gt = upload_f32(&mut gpu, &gt);
        let d_tpos = gpu.buffer((tree_n * 4) as u64).unwrap();
        let d_trpos = gpu.buffer((tree_n * 4) as u64).unwrap();
        let d_anc = gpu.buffer(anc.len() as u64).unwrap();
        gpu.write_buffer(&d_tpos, 0, &tree_pos).unwrap();
        gpu.write_buffer(&d_trpos, 0, &tree_rope_pos).unwrap();
        gpu.write_buffer(&d_anc, 0, &anc).unwrap();
        let d_otc = gpu.buffer((tree_n * heads * dim * 4) as u64).unwrap();
        let d_otp = gpu.buffer((tree_n * heads * dim * 4) as u64).unwrap();

        gpu.muse_qk_norm_rope_kv(
            d_qtc.base(), d_kt.base(), d_vt.base(), &d_qw, &d_kw, d_tpos.base(), None,
            tree_n as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, false, kv_q8,
        ).unwrap();
        gpu.muse_gqa_attention_tree(
            d_qtc.base(), d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, d_tpos.base(),
            d_trpos.base(), d_anc.base(), 0, Some(d_gt.base()), tree_n as u64, heads as u64,
            kv_heads as u64, dim as u64, scale, kv_q8, Some(&attn_scratch), d_otc.base(),
        ).unwrap();

        gpu.muse_qk_norm_rope_kv_paged(
            d_qtp.base(), d_kt.base(), d_vt.base(), &d_qw, &d_kw, d_tpos.base(), Some(d_trpos.base()), None,
            tree_n as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, false, kv_q8,
            Some(d_pt0.base()), pt_slot0.len() as u64, page_size as u64,
        ).unwrap();
        gpu.muse_gqa_attention_paged(
            d_qtp.base(), d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, d_tpos.base(),
            Some(d_trpos.base()), Some(d_anc.base()), -1, 0, Some(d_gt.base()), tree_n as u64,
            heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, Some(&attn_scratch), d_otp.base(),
            Some(d_pt0.base()), pt_slot0.len() as u64, page_size as u64, None, 0, None,
        ).unwrap();

        let otc = read_f32(&mut gpu, &d_otc, tree_n * heads * dim);
        let otp = read_f32(&mut gpu, &d_otp, tree_n * heads * dim);
        assert_eq!(
            otc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            otp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "SharedPaged tree attention across 256-tok boundary diverged from contiguous (kv_q8={kv_q8})"
        );

        // Compact non-contiguous winning path `[0, 2, 5]` starting at base=254:
        // node 2 (pos 256, phys page 1 row 0) -> pos 255 (phys page 0 row 255),
        // node 5 (pos 259, phys page 1 row 3) -> pos 256 (phys page 1 row 0).
        let tbl_contig = gpu.buffer(Backend::MUSE_KV_LAYER_DESC_BYTES).unwrap();
        gpu.muse_kv_table_init_paged(
            &tbl_contig,
            &[d_kc_contig.base() as *const std::ffi::c_void],
            &[d_vc_contig.base() as *const std::ffi::c_void],
            &[pool_rows as u64],
            &[0],
            &[std::ffi::c_int::from(kv_q8)],
            kv_heads as u64,
            None,
            0,
            0,
        ).unwrap();
        let tbl_slot0 = gpu.buffer(Backend::MUSE_KV_LAYER_DESC_BYTES).unwrap();
        gpu.muse_kv_table_init_paged(
            &tbl_slot0,
            &[d_kc_paged.base() as *const std::ffi::c_void],
            &[d_vc_paged.base() as *const std::ffi::c_void],
            &[pool_rows as u64],
            &[0],
            &[std::ffi::c_int::from(kv_q8)],
            kv_heads as u64,
            Some(d_pt0.base()),
            pt_slot0.len() as u64,
            page_size as u64,
        ).unwrap();
        let win_path: [u32; 3] = [0, 2, 5];
        gpu.muse_kv_compact_batch(&tbl_contig, 1, kv_heads as u64, tree_base as u64, &win_path).unwrap();
        gpu.muse_kv_compact_batch(&tbl_slot0, 1, kv_heads as u64, tree_base as u64, &win_path).unwrap();

        // Follow-up decode at pos = 257 after cross-page compaction must match contiguous 0-ULP!
        let pos_after = [tree_base + win_path.len() as i32];
        let d_pos_after = gpu.buffer(4).unwrap();
        gpu.write_buffer(&d_pos_after, 0, &pos_after).unwrap();
        let d_qac = upload_f32(&mut gpu, &q1);
        let d_qap = upload_f32(&mut gpu, &q1);
        let d_oac = gpu.buffer((heads * dim * 4) as u64).unwrap();
        let d_oap = gpu.buffer((heads * dim * 4) as u64).unwrap();
        gpu.muse_qk_norm_rope_kv(
            d_qac.base(), d_k1.base(), d_v1.base(), &d_qw, &d_kw, d_pos_after.base(), None,
            1, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, false, kv_q8,
        ).unwrap();
        gpu.muse_gqa_attention(
            d_qac.base(), d_kc_contig.base(), d_vc_contig.base(), pool_rows as u64, d_pos_after.base(),
            0, Some(d_g1.base()), 1, heads as u64, kv_heads as u64, dim as u64,
            scale, kv_q8, Some(&attn_scratch), d_oac.base(),
        ).unwrap();
        gpu.muse_qk_norm_rope_kv_paged(
            d_qap.base(), d_k1.base(), d_v1.base(), &d_qw, &d_kw, d_pos_after.base(), None, None,
            1, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, false, kv_q8,
            Some(d_pt0.base()), pt_slot0.len() as u64, page_size as u64,
        ).unwrap();
        gpu.muse_gqa_attention_paged(
            d_qap.base(), d_kc_paged.base(), d_vc_paged.base(), pool_rows as u64, d_pos_after.base(),
            None, None, -1, 0, Some(d_g1.base()), 1, heads as u64, kv_heads as u64, dim as u64,
            scale, kv_q8, Some(&attn_scratch), d_oap.base(),
            Some(d_pt0.base()), pt_slot0.len() as u64, page_size as u64, None, 0, None,
        ).unwrap();
        let oac = read_f32(&mut gpu, &d_oac, heads * dim);
        let oap = read_f32(&mut gpu, &d_oap, heads * dim);
        assert_eq!(
            oac.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            oap.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "SharedPaged post-compact decode across 256-tok boundary diverged from contiguous (kv_q8={kv_q8})"
        );
    }
}

#[test]
fn muse_p1_q4k_soa_pipelined_wmma_matches_row_major_to_bits() {
    // Use two completely independent Backend instances: `ref_gpu` NEVER calls `muse_fast_vec1`
    // (so `d.muse_q8_soa == false` and weights stay native row-major), while `soa_gpu` enables
    // `muse_fast_vec1(true)` (repacking Q4_K/Q8_0 to SoA and dispatching WAVES=4 / SPAN=256 pipelined).
    let mut ref_gpu = Backend::new(0, 1 << 30).expect("GPU device 0 (ref)");
    ref_gpu.configure_gemm(2, true).expect("configure_gemm ref");
    let ref_scratch = ref_gpu.buffer(16 << 20).unwrap();

    let mut soa_gpu = Backend::new(0, 1 << 30).expect("GPU device 0 (soa)");
    soa_gpu.configure_gemm(2, true).expect("configure_gemm soa");
    soa_gpu.muse_fast_vec1(true).unwrap();
    let soa_scratch = soa_gpu.buffer(16 << 20).unwrap();

    let make_q4k = |seed: u64, rows: usize, cols: usize| -> Vec<u8> {
        let mut s = seed;
        let units = cols / 256;
        let mut out = vec![0u8; rows * units * 144];
        for r in 0..rows {
            for u in 0..units {
                let off = (r * units + u) * 144;
                out[off..off + 2].copy_from_slice(&0x2c00u16.to_le_bytes()); // d = 1/16
                out[off + 2..off + 4].copy_from_slice(&0x2800u16.to_le_bytes()); // dmin = 1/32
                for i in 4..144 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    out[off + i] = (s >> 56) as u8;
                }
            }
        }
        out
    };
    let make_q8 = |seed: u64, rows: usize, cols: usize| -> Vec<u8> {
        let mut s = seed;
        let blocks = cols / 32;
        let mut out = vec![0u8; rows * blocks * 34];
        for r in 0..rows {
            for b in 0..blocks {
                let off = (r * blocks + b) * 34;
                out[off..off + 2].copy_from_slice(&0x2c00u16.to_le_bytes());
                for i in 2..34 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    out[off + i] = ((s >> 56) as i8).clamp(-60, 60) as u8;
                }
            }
        }
        out
    };

    // 1. Cover double-buffer wraparound (cols=768 = 3 units, cols=6656 = 26 units real Muse width),
    //    partial tail block (rows=4112 not divisible by 64), and Q8_0 at rows=4096 (WAVES=4 threshold).
    for &(kind, rows, cols, steps_list) in &[
        (12u32, 4112usize, 768usize, &[2usize, 4, 8, 12, 16][..]),
        (12u32, 4352usize, 6656usize, &[4usize, 8, 12][..]),
        (8u32, 4096usize, 768usize, &[4usize, 12][..]),
    ] {
        let w_bytes = if kind == 12 { make_q4k(9101 + rows as u64, rows, cols) } else { make_q8(9151, rows, cols) };
        let d_ref_w = ref_gpu.upload_bytes(&w_bytes).unwrap();
        let d_soa_w = soa_gpu.upload_bytes(&w_bytes).unwrap();

        for &steps in steps_list {
            let x = det_vec(9110 + steps as u64, steps * cols, 0.4);
            let d_x_ref = upload_f32(&mut ref_gpu, &x);
            let d_x_soa = upload_f32(&mut soa_gpu, &x);
            let d_out_ref = ref_gpu.buffer((steps * rows * 4) as u64).unwrap();
            let d_out_soa = soa_gpu.buffer((steps * rows * 4) as u64).unwrap();

            let ref_item = [crate::ops::Linear {
                weights: d_ref_w,
                kind,
                rows: rows as u64,
                cols: cols as u64,
                first_row: 0,
                input: d_x_ref.base(),
                output: d_out_ref.base(),
            }];
            ref_gpu.muse_wmma_linears(&ref_item, steps as u64, cols as u64, rows as u64, &ref_scratch).unwrap();

            let soa_item = [crate::ops::Linear {
                weights: d_soa_w,
                kind,
                rows: rows as u64,
                cols: cols as u64,
                first_row: 0,
                input: d_x_soa.base(),
                output: d_out_soa.base(),
            }];
            soa_gpu.muse_wmma_linears(&soa_item, steps as u64, cols as u64, rows as u64, &soa_scratch).unwrap();

            let out_ref = read_f32(&mut ref_gpu, &d_out_ref, steps * rows);
            let out_soa = read_f32(&mut soa_gpu, &d_out_soa, steps * rows);
            assert_eq!(
                out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_soa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Stage P1 kind={kind} rows={rows} cols={cols} steps={steps} diverged from row-major reference"
            );
        }

        // Verify reference stayed untouched row-major, while candidate repacked in-place to SoA on HIP RDNA4.
        let mut ref_check = vec![0u8; w_bytes.len()];
        let mut soa_check = vec![0u8; w_bytes.len()];
        ref_gpu.read_buffer(&d_ref_w, 0, &mut ref_check).unwrap();
        soa_gpu.read_buffer(&d_soa_w, 0, &mut soa_check).unwrap();
        assert_eq!(ref_check, w_bytes, "ref_gpu unexpectedly repacked weights (kind={kind})");
        #[cfg(feature = "hip")]
        if soa_gpu.muse_supports_batched_attn() {
            assert_ne!(soa_check, w_bytes, "soa_gpu did not repack weights to SoA on HIP RDNA4 (kind={kind})");
        }

        // Exercise LoRA epilogue (rank=1 and rank=4): steps=4,8 hit pipelined SPAN=256; steps=12 hits WAVES=4 SoA.
        if kind == 12 && rows == 4112 {
            for &(steps, rank) in &[(4usize, 1usize), (8, 4), (12, 1)] {
                let x = det_vec(9180 + steps as u64, steps * cols, 0.35);
                let lora_b = det_vec(9190 + rank as u64, rank * rows, 0.15);
                let lora_t = det_vec(9195 + steps as u64, steps * rank, 0.25);
                let d_xr = upload_f32(&mut ref_gpu, &x);
                let d_xs = upload_f32(&mut soa_gpu, &x);
                let d_br = upload_f32(&mut ref_gpu, &lora_b);
                let d_bs = upload_f32(&mut soa_gpu, &lora_b);
                let d_tr = upload_f32(&mut ref_gpu, &lora_t);
                let d_ts = upload_f32(&mut soa_gpu, &lora_t);
                let d_or = ref_gpu.buffer((steps * rows * 4) as u64).unwrap();
                let d_os = soa_gpu.buffer((steps * rows * 4) as u64).unwrap();
                ref_gpu.muse_wmma_linear_lora(&d_ref_w, 12, rows as u64, cols as u64, d_xr.base(), steps as u64, d_or.base(), d_br.base(), d_tr.base(), rank as u64, &ref_scratch).unwrap();
                soa_gpu.muse_wmma_linear_lora(&d_soa_w, 12, rows as u64, cols as u64, d_xs.base(), steps as u64, d_os.base(), d_bs.base(), d_ts.base(), rank as u64, &soa_scratch).unwrap();
                let or = read_f32(&mut ref_gpu, &d_or, steps * rows);
                let os = read_f32(&mut soa_gpu, &d_os, steps * rows);
                assert_eq!(
                    or.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    os.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "Stage P1 LoRA epilogue mismatch at steps={steps} rank={rank}"
                );
            }
        }
    }

    // 1b. Exercise F16 SoA at rows=4096 (WAVES=4 threshold) against native row-major F16.
    {
        let f_rows = 4096usize;
        let f_cols = 256usize;
        let bf16_f32 = det_vec(9170, f_rows * f_cols, 0.45);
        let mut bf16_bytes = Vec::with_capacity(f_rows * f_cols * 2);
        for &v in &bf16_f32 {
            let bits = (v.to_bits() >> 16) as u16;
            bf16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let d_bf16_r = ref_gpu.upload_bytes(&bf16_bytes).unwrap();
        let d_bf16_s = soa_gpu.upload_bytes(&bf16_bytes).unwrap();
        let d_f16_r = ref_gpu.buffer((f_rows * f_cols * 2) as u64).unwrap();
        let d_f16_s = soa_gpu.buffer((f_rows * f_cols * 2) as u64).unwrap();
        ref_gpu.test_expand(&d_bf16_r, 30, f_rows as u64, f_cols as u64, &d_f16_r, true).unwrap();
        soa_gpu.test_expand(&d_bf16_s, 30, f_rows as u64, f_cols as u64, &d_f16_s, false).unwrap();
        for &steps in &[4usize, 12] {
            let x = det_vec(9175 + steps as u64, steps * f_cols, 0.35);
            let d_xr = upload_f32(&mut ref_gpu, &x);
            let d_xs = upload_f32(&mut soa_gpu, &x);
            let d_or = ref_gpu.buffer((steps * f_rows * 4) as u64).unwrap();
            let d_os = soa_gpu.buffer((steps * f_rows * 4) as u64).unwrap();
            let ir = [crate::ops::Linear { weights: d_f16_r, kind: 1, rows: f_rows as u64, cols: f_cols as u64, first_row: 0, input: d_xr.base(), output: d_or.base() }];
            let is = [crate::ops::Linear { weights: d_f16_s, kind: 1, rows: f_rows as u64, cols: f_cols as u64, first_row: 0, input: d_xs.base(), output: d_os.base() }];
            ref_gpu.muse_wmma_linears(&ir, steps as u64, f_cols as u64, f_rows as u64, &ref_scratch).unwrap();
            soa_gpu.muse_wmma_linears(&is, steps as u64, f_cols as u64, f_rows as u64, &soa_scratch).unwrap();
            let or = read_f32(&mut ref_gpu, &d_or, steps * f_rows);
            let os = read_f32(&mut soa_gpu, &d_os, steps * f_rows);
            assert_eq!(
                or.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                os.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Stage P1 F16 SoA WAVES=4 mismatch at steps={steps}"
            );
        }
    }

    // 2. Test PartLink fused send (`link_send128` + pipelined `!STEPS_LE8` + `vec1` + LoRA send) on 2-GPU hosts.
    if let (Ok(mut gpu0), Ok(mut gpu1)) = (Backend::new(0, 1 << 30), Backend::new(1, 1 << 30)) {
        gpu0.configure_gemm(2, true).unwrap();
        gpu1.configure_gemm(2, true).unwrap();
        let rows_p = 6656usize;
        let cols_p = 768usize; // 3 superblocks -> exercises double-buffer wraparound
        if Backend::link_parts(&mut gpu0, &mut gpu1, (16 * rows_p) as u64).is_ok() {
            let w0_bytes = make_q4k(9201, rows_p, cols_p);
            let w1_bytes = make_q4k(9202, rows_p, cols_p);
            let d_w0 = gpu0.upload_bytes(&w0_bytes).unwrap();
            let d_w1 = gpu1.upload_bytes(&w1_bytes).unwrap();
            let d_w0_ref = ref_gpu.upload_bytes(&w0_bytes).unwrap();
            let d_w1_ref = ref_gpu.upload_bytes(&w1_bytes).unwrap();
            let scr0 = gpu0.buffer(16 << 20).unwrap();
            let scr1 = gpu1.buffer(16 << 20).unwrap();

            for &steps in &[1usize, 4, 8, 12, 16] {
                gpu0.muse_fast_vec1(steps > 1).unwrap();
                gpu1.muse_fast_vec1(steps > 1).unwrap();
                let x = det_vec(9210 + steps as u64, steps * cols_p, 0.35);
                let d_x0 = upload_f32(&mut gpu0, &x);
                let d_x1 = upload_f32(&mut gpu1, &x);
                let d_xr = upload_f32(&mut ref_gpu, &x);
                let d_p0 = gpu0.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_p1 = gpu1.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_o0 = gpu0.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_o1 = gpu1.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_ref0 = ref_gpu.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_ref1 = ref_gpu.buffer((steps * rows_p * 4) as u64).unwrap();

                let i0 = [crate::ops::Linear { weights: d_w0_ref, kind: 12, rows: rows_p as u64, cols: cols_p as u64, first_row: 0, input: d_xr.base(), output: d_ref0.base() }];
                let i1 = [crate::ops::Linear { weights: d_w1_ref, kind: 12, rows: rows_p as u64, cols: cols_p as u64, first_row: 0, input: d_xr.base(), output: d_ref1.base() }];
                ref_gpu.muse_wmma_linears(&i0, steps as u64, cols_p as u64, rows_p as u64, &ref_scratch).unwrap();
                ref_gpu.muse_wmma_linears(&i1, steps as u64, cols_p as u64, rows_p as u64, &ref_scratch).unwrap();
                let r0 = read_f32(&mut ref_gpu, &d_ref0, steps * rows_p);
                let r1 = read_f32(&mut ref_gpu, &d_ref1, steps * rows_p);

                gpu0.muse_wmma_linear_send(0, &d_w0, 12, rows_p as u64, cols_p as u64, d_x0.base(), steps as u64, d_p0.base()).unwrap();
                gpu1.muse_wmma_linear_send(0, &d_w1, 12, rows_p as u64, cols_p as u64, d_x1.base(), steps as u64, d_p1.base()).unwrap();
                gpu0.part_receive(0, d_p0.base() as *const std::ffi::c_void, (steps * rows_p) as u64, d_o0.base()).unwrap();
                gpu1.part_receive(0, d_p1.base() as *const std::ffi::c_void, (steps * rows_p) as u64, d_o1.base()).unwrap();
                let g0 = read_f32(&mut gpu0, &d_o0, steps * rows_p);
                let g1 = read_f32(&mut gpu1, &d_o1, steps * rows_p);
                let expected: Vec<u32> = r0.iter().zip(&r1).map(|(&a, &b)| (a + b).to_bits()).collect();
                assert_eq!(g0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected, "PartLink GPU0 mismatch at steps={steps}");
                assert_eq!(g1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected, "PartLink GPU1 mismatch at steps={steps}");
            }

            // Exercise `muse_wmma_linear_send_lora` (LINKED=true + LoRA epilogue on both STEPS_LE8 and !STEPS_LE8 pipelined kernels).
            gpu0.muse_fast_vec1(true).unwrap();
            gpu1.muse_fast_vec1(true).unwrap();
            for &(steps, rank) in &[(4usize, 1usize), (8, 4), (12, 1), (16, 4)] {
                let x = det_vec(9250 + steps as u64, steps * cols_p, 0.35);
                let b0 = det_vec(9260 + rank as u64, rank * rows_p, 0.12);
                let b1 = det_vec(9265 + rank as u64, rank * rows_p, 0.12);
                let t0 = det_vec(9270 + steps as u64, steps * rank, 0.2);
                let t1 = det_vec(9275 + steps as u64, steps * rank, 0.2);
                let d_x0 = upload_f32(&mut gpu0, &x);
                let d_x1 = upload_f32(&mut gpu1, &x);
                let d_xr = upload_f32(&mut ref_gpu, &x);
                let d_b0 = upload_f32(&mut gpu0, &b0);
                let d_b1 = upload_f32(&mut gpu1, &b1);
                let d_b0r = upload_f32(&mut ref_gpu, &b0);
                let d_b1r = upload_f32(&mut ref_gpu, &b1);
                let d_t0 = upload_f32(&mut gpu0, &t0);
                let d_t1 = upload_f32(&mut gpu1, &t1);
                let d_t0r = upload_f32(&mut ref_gpu, &t0);
                let d_t1r = upload_f32(&mut ref_gpu, &t1);
                let d_p0 = gpu0.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_p1 = gpu1.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_o0 = gpu0.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_o1 = gpu1.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_ref0 = ref_gpu.buffer((steps * rows_p * 4) as u64).unwrap();
                let d_ref1 = ref_gpu.buffer((steps * rows_p * 4) as u64).unwrap();

                ref_gpu.muse_wmma_linear_lora(&d_w0_ref, 12, rows_p as u64, cols_p as u64, d_xr.base(), steps as u64, d_ref0.base(), d_b0r.base(), d_t0r.base(), rank as u64, &ref_scratch).unwrap();
                ref_gpu.muse_wmma_linear_lora(&d_w1_ref, 12, rows_p as u64, cols_p as u64, d_xr.base(), steps as u64, d_ref1.base(), d_b1r.base(), d_t1r.base(), rank as u64, &ref_scratch).unwrap();
                let r0 = read_f32(&mut ref_gpu, &d_ref0, steps * rows_p);
                let r1 = read_f32(&mut ref_gpu, &d_ref1, steps * rows_p);

                gpu0.muse_wmma_linear_send_lora(0, &d_w0, 12, rows_p as u64, cols_p as u64, d_x0.base(), steps as u64, d_p0.base(), d_b0.base(), d_t0.base(), rank as u64, &scr0).unwrap();
                gpu1.muse_wmma_linear_send_lora(0, &d_w1, 12, rows_p as u64, cols_p as u64, d_x1.base(), steps as u64, d_p1.base(), d_b1.base(), d_t1.base(), rank as u64, &scr1).unwrap();
                gpu0.part_receive(0, d_p0.base() as *const std::ffi::c_void, (steps * rows_p) as u64, d_o0.base()).unwrap();
                gpu1.part_receive(0, d_p1.base() as *const std::ffi::c_void, (steps * rows_p) as u64, d_o1.base()).unwrap();
                let g0 = read_f32(&mut gpu0, &d_o0, steps * rows_p);
                let g1 = read_f32(&mut gpu1, &d_o1, steps * rows_p);
                let expected: Vec<u32> = r0.iter().zip(&r1).map(|(&a, &b)| (a + b).to_bits()).collect();
                assert_eq!(g0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected, "PartLink LoRA GPU0 mismatch at steps={steps} rank={rank}");
                assert_eq!(g1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected, "PartLink LoRA GPU1 mismatch at steps={steps} rank={rank}");
            }
        } else {
            eprintln!("SKIP: PartLink 2-GPU sub-test (link_parts unavailable on this host)");
        }
    } else {
        eprintln!("SKIP: PartLink 2-GPU sub-test (< 2 GPUs on this host)");
    }
}

#[test]
fn muse_p3_gqa_tree_smem_vt_and_reduce_prefetch_match_reference_to_bits() {
    let mut gpu = Backend::new(0, 1 << 30).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    gpu.muse_fast_vec1(true).unwrap();

    let dim = 128usize;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let attn_scratch = gpu.buffer((16 * 32 * 64 * (dim + 2) * 4) as u64).unwrap();

    // Helper: host-side exact reproduction of the original 4-head/block fused LoRA A reduction order.
    let old_4w_lora_ref = |out: &[f32], lora_a: &[f32], rows: usize, heads: usize, rank: usize| -> Vec<f32> {
        let cols = heads * 128;
        let n_blks = (heads + 3) / 4;
        let mut res = vec![0.0f32; rows * rank];
        for r in 0..rows {
            for k in 0..rank {
                let mut blk_sums = [0.0f32; 32];
                for b in 0..n_blks {
                    let mut h_sums = [0.0f32; 4];
                    for w in 0..4 {
                        let h = b * 4 + w;
                        if h < heads {
                            let mut lanes = [0.0f32; 32];
                            for lane in 0..32 {
                                let d0 = lane * 4;
                                let o_off = (r * heads + h) * 128 + d0;
                                let a_off = k * cols + h * 128 + d0;
                                let lp = lora_a[a_off + 3] * out[o_off + 3];
                                let lp = lora_a[a_off + 2].mul_add(out[o_off + 2], lp);
                                let lp = lora_a[a_off + 1].mul_add(out[o_off + 1], lp);
                                let lp = lora_a[a_off + 0].mul_add(out[o_off + 0], lp);
                                lanes[lane] = lp;
                            }
                            for off in [16usize, 8, 4, 2, 1] {
                                let prev = lanes;
                                for lane in 0..32 {
                                    lanes[lane] = prev[lane] + prev[lane ^ off];
                                }
                            }
                            h_sums[w] = lanes[0];
                        }
                    }
                    blk_sums[b] = (h_sums[0] + h_sums[1]) + (h_sums[2] + h_sums[3]);
                }
                let mut lanes = blk_sums;
                for off in [16usize, 8, 4, 2, 1] {
                    let prev = lanes;
                    for lane in 0..32 {
                        lanes[lane] = prev[lane] + prev[lane ^ off];
                    }
                }
                res[r * rank + k] = lanes[0];
            }
        }
        res
    };

    // 1. GQA Tree Verify `smem_v_t` + `ALIAS_P` parity:
    //    - 32-key straddling boundary (`base_pos = 125`) with splits==1 AND splits>1
    //    - Multi-tile per split (`base_pos = 4125`) with splits>1 (catches stale smem_v_t / missing end-of-tile barrier)
    //    - rows = 4, 8, 12; both kv_q8 = false (FP16) and kv_q8 = true (Q8)
    let heads = 16usize;
    let kv_heads = 1usize;
    let q_norm_w = vec![1.0f32; dim];
    let k_norm_w = vec![1.0f32; dim];
    let d_qw = upload_f32(&mut gpu, &q_norm_w);
    let d_kw = upload_f32(&mut gpu, &k_norm_w);

    for &kv_q8 in &[false, true] {
        let kv_row_bytes = if kv_q8 { super::engine::KV_Q8_HEAD_BYTES } else { dim * 2 };
        for &base_pos in &[125usize, 4125usize] {
            let max_rows = 12usize;
            let cache_rows = base_pos + max_rows + 4;
            let d_kc = gpu.buffer((cache_rows * kv_heads * kv_row_bytes) as u64).unwrap();
            let d_vc = gpu.buffer((cache_rows * kv_heads * kv_row_bytes) as u64).unwrap();

            // Fill history [0..base_pos) into KV cache in chunks of 1024.
            let hist_k = det_vec(9300 + base_pos as u64 + u64::from(kv_q8), base_pos * kv_heads * dim, 0.4);
            let hist_v = det_vec(9310 + base_pos as u64 + u64::from(kv_q8), base_pos * kv_heads * dim, 0.4);
            let mut off = 0usize;
            while off < base_pos {
                let chunk = (base_pos - off).min(1024);
                let q_dummy = vec![0.0f32; chunk * heads * dim];
                let pos: Vec<i32> = (off..off + chunk).map(|p| p as i32).collect();
                let d_q0 = upload_f32(&mut gpu, &q_dummy);
                let d_k0 = upload_f32(&mut gpu, &hist_k[off * kv_heads * dim..(off + chunk) * kv_heads * dim]);
                let d_v0 = upload_f32(&mut gpu, &hist_v[off * kv_heads * dim..(off + chunk) * kv_heads * dim]);
                let d_p0 = upload_i32(&mut gpu, &pos);
                gpu.muse_qk_norm_rope_kv(
                    d_q0.base(), d_k0.base(), d_v0.base(), &d_qw, &d_kw, d_p0.base(), None,
                    chunk as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
                    d_kc.base(), d_vc.base(), cache_rows as u64, false, kv_q8,
                ).unwrap();
                off += chunk;
            }

            // Build branching tree paths up to 12 nodes with varying depths (0..3) and non-contiguous ancestors.
            let all_paths: [&[u8]; 12] = [
                &[0],
                &[0, 1],
                &[0, 2],
                &[0, 1, 3],
                &[0, 1, 4],
                &[0, 2, 5],
                &[0, 2, 6],
                &[0, 1, 3, 7],
                &[0, 1, 4, 8],
                &[0, 2, 5, 9],
                &[0, 2, 5, 10],
                &[0, 2, 6, 11],
            ];

            for &rows in &[4usize, 8, 12] {
                let q_in = det_vec(9330 + rows as u64 + base_pos as u64, rows * heads * dim, 0.35);
                let k_in = det_vec(9340 + rows as u64 + base_pos as u64, rows * kv_heads * dim, 0.35);
                let v_in = det_vec(9350 + rows as u64 + base_pos as u64, rows * kv_heads * dim, 0.35);
                let g_in = det_vec(9360 + rows as u64 + base_pos as u64, rows * heads * dim, 0.5);

                let tree_pos: Vec<i32> = (0..rows).map(|r| (base_pos + r) as i32).collect();
                let tree_rope_pos: Vec<i32> = (0..rows).map(|r| (base_pos + all_paths[r].len() - 1) as i32).collect();
                let mut anc = vec![0u8; rows * 16];
                for r in 0..rows {
                    for (d, &node) in all_paths[r].iter().enumerate() {
                        anc[r * 16 + d] = node;
                    }
                }
                let d_q = upload_f32(&mut gpu, &q_in);
                let d_k = upload_f32(&mut gpu, &k_in);
                let d_v = upload_f32(&mut gpu, &v_in);
                let d_g = upload_f32(&mut gpu, &g_in);
                let d_tpos = upload_i32(&mut gpu, &tree_pos);
                let d_trpos = upload_i32(&mut gpu, &tree_rope_pos);
                let d_anc = gpu.buffer(anc.len() as u64).unwrap();
                gpu.write_buffer(&d_anc, 0, &anc).unwrap();

                // Append tree K/V at slots base_pos..base_pos+rows (without RoPE so Q/K match linear check cleanly).
                gpu.muse_qk_norm_rope_kv(
                    d_q.base(), d_k.base(), d_v.base(), &d_qw, &d_kw, d_tpos.base(), None,
                    rows as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
                    d_kc.base(), d_vc.base(), cache_rows as u64, false, kv_q8,
                ).unwrap();
                let q_normed = read_f32(&mut gpu, &d_q, rows * heads * dim);

                // (1a) Tree verify with splits == 1 (scratch = None) vs per-node 1-row linear ground truth (splits == 1): 0-ULP!
                let d_out_tree_s1 = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
                gpu.muse_gqa_attention_tree(
                    d_q.base(), d_kc.base(), d_vc.base(), cache_rows as u64, d_tpos.base(), d_trpos.base(), d_anc.base(),
                    0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, None, d_out_tree_s1.base(),
                ).unwrap();
                let out_tree_s1 = read_f32(&mut gpu, &d_out_tree_s1, rows * heads * dim);

                // (1b) Tree verify with splits > 1 (Some(&attn_scratch))
                let d_out_tree_sp = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
                gpu.muse_gqa_attention_tree(
                    d_q.base(), d_kc.base(), d_vc.base(), cache_rows as u64, d_tpos.base(), d_trpos.base(), d_anc.base(),
                    0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, Some(&attn_scratch), d_out_tree_sp.base(),
                ).unwrap();
                let out_tree_sp = read_f32(&mut gpu, &d_out_tree_sp, rows * heads * dim);

                // Verify against independent per-node 1-row linear verify on a compacted KV cache for representative nodes
                // (root 0, first branch 1, second branch 2, and deepest leaf rows-1).
                let d_kc_ref = gpu.buffer((cache_rows * kv_heads * kv_row_bytes) as u64).unwrap();
                let d_vc_ref = gpu.buffer((cache_rows * kv_heads * kv_row_bytes) as u64).unwrap();
                let mut kc_hist_bytes = vec![0u8; base_pos * kv_heads * kv_row_bytes];
                let mut vc_hist_bytes = vec![0u8; base_pos * kv_heads * kv_row_bytes];
                gpu.read_buffer(&d_kc, 0, &mut kc_hist_bytes).unwrap();
                gpu.read_buffer(&d_vc, 0, &mut vc_hist_bytes).unwrap();
                gpu.write_buffer(&d_kc_ref, 0, &kc_hist_bytes).unwrap();
                gpu.write_buffer(&d_vc_ref, 0, &vc_hist_bytes).unwrap();
                let mut kc_tree_bytes = vec![0u8; rows * kv_heads * kv_row_bytes];
                let mut vc_tree_bytes = vec![0u8; rows * kv_heads * kv_row_bytes];
                gpu.read_buffer(&d_kc, base_pos * kv_heads * kv_row_bytes, &mut kc_tree_bytes).unwrap();
                gpu.read_buffer(&d_vc, base_pos * kv_heads * kv_row_bytes, &mut vc_tree_bytes).unwrap();

                let check_nodes: Vec<usize> = vec![0, 1, 2, rows - 1];
                let row_stride_b = kv_heads * kv_row_bytes;
                for &node in &check_nodes {
                    let path = all_paths[node];
                    for (d, &anc_id) in path.iter().enumerate() {
                        let src_off = anc_id as usize * row_stride_b;
                        let dst_off = ((base_pos + d) * row_stride_b) as u64;
                        gpu.write_buffer(&d_kc_ref, dst_off, &kc_tree_bytes[src_off..src_off + row_stride_b]).unwrap();
                        gpu.write_buffer(&d_vc_ref, dst_off, &vc_tree_bytes[src_off..src_off + row_stride_b]).unwrap();
                    }
                    let d_qn = upload_f32(&mut gpu, &q_normed[node * heads * dim..(node + 1) * heads * dim]);
                    let d_gn = upload_f32(&mut gpu, &g_in[node * heads * dim..(node + 1) * heads * dim]);
                    let d_pn = upload_i32(&mut gpu, &[(base_pos + path.len() - 1) as i32]);
                    let d_on = gpu.buffer((heads * dim * 4) as u64).unwrap();
                    let d_on_sp = gpu.buffer((heads * dim * 4) as u64).unwrap();
                    gpu.muse_gqa_attention(
                        d_qn.base(), d_kc_ref.base(), d_vc_ref.base(), cache_rows as u64, d_pn.base(),
                        0, Some(d_gn.base()), 1, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, None, d_on.base(),
                    ).unwrap();
                    gpu.muse_gqa_attention(
                        d_qn.base(), d_kc_ref.base(), d_vc_ref.base(), cache_rows as u64, d_pn.base(),
                        0, Some(d_gn.base()), 1, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, Some(&attn_scratch), d_on_sp.base(),
                    ).unwrap();
                    let ref_node = read_f32(&mut gpu, &d_on, heads * dim);
                    let ref_node_sp = read_f32(&mut gpu, &d_on_sp, heads * dim);
                    let got_s1 = &out_tree_s1[node * heads * dim..(node + 1) * heads * dim];
                    let got_sp = &out_tree_sp[node * heads * dim..(node + 1) * heads * dim];
                    assert_eq!(
                        got_s1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref_node.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "P3 Tree Verify splits=1 0-ULP mismatch (kv_q8={kv_q8} base={base_pos} rows={rows} node={node})"
                    );
                    assert_eq!(
                        got_sp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref_node_sp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "P3 Tree Verify splits>1 0-ULP mismatch (kv_q8={kv_q8} base={base_pos} rows={rows} node={node})"
                    );
                }

                // (1c) Linear chain represented as tree vs linear muse_gqa_attention with identical splits > 1: 0-ULP!
                let mut lin_anc = vec![0u8; rows * 16];
                for r in 0..rows {
                    for d in 0..=r {
                        lin_anc[r * 16 + d] = d as u8;
                    }
                }
                let d_lin_anc = gpu.buffer(lin_anc.len() as u64).unwrap();
                gpu.write_buffer(&d_lin_anc, 0, &lin_anc).unwrap();
                let d_out_lin_ref = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
                let d_out_lin_tree = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
                gpu.muse_gqa_attention(
                    d_q.base(), d_kc.base(), d_vc.base(), cache_rows as u64, d_tpos.base(),
                    0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, Some(&attn_scratch), d_out_lin_ref.base(),
                ).unwrap();
                gpu.muse_gqa_attention_tree(
                    d_q.base(), d_kc.base(), d_vc.base(), cache_rows as u64, d_tpos.base(), d_tpos.base(), d_lin_anc.base(),
                    0, Some(d_g.base()), rows as u64, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, Some(&attn_scratch), d_out_lin_tree.base(),
                ).unwrap();
                let lin_ref = read_f32(&mut gpu, &d_out_lin_ref, rows * heads * dim);
                let lin_tree = read_f32(&mut gpu, &d_out_lin_tree, rows * heads * dim);
                assert_eq!(
                    lin_tree.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    lin_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "P3 linear-chain tree vs linear splits>1 0-ULP mismatch (kv_q8={kv_q8} base={base_pos} rows={rows})"
                );
            }
        }
    }

    // 2. `muse_gqa_reduce_kernel` (4-head/blk, zero-LDS __shfl weights, 4-way split prefetch):
    //    Verify output AND exact `lora_t` `to_bits()` parity against host-reproduced 4-head/blk reduction order!
    let seq_r = 2100usize; // > 64 tiles so splits = 64 / 32 runs full multi-split 4-way prefetch!
    for &(r_heads, r_kvh) in &[(16usize, 1usize), (32, 2), (24, 3)] {
        let all_k = det_vec(9400 + r_heads as u64, seq_r * r_kvh * dim, 0.45);
        let all_v = det_vec(9410 + r_heads as u64, seq_r * r_kvh * dim, 0.45);
        let all_pos: Vec<i32> = (0..seq_r as i32).collect();
        let d_k = gpu.buffer((seq_r * r_kvh * dim * 2) as u64).unwrap();
        let d_v = gpu.buffer((seq_r * r_kvh * dim * 2) as u64).unwrap();
        let d_ak = upload_f32(&mut gpu, &all_k);
        let d_av = upload_f32(&mut gpu, &all_v);
        let d_ap = upload_i32(&mut gpu, &all_pos);
        gpu.muse_kv_append(d_ak.base(), d_av.base(), d_ap.base(), seq_r as u64, r_kvh as u64, dim as u64, d_k.base(), d_v.base(), seq_r as u64, false).unwrap();

        for &(rows, rank) in &[(1usize, 1usize), (4, 4), (12, 2)] {
            let q = det_vec(9420 + r_heads as u64 + rows as u64, rows * r_heads * dim, 0.4);
            let g = det_vec(9430 + r_heads as u64 + rows as u64, rows * r_heads * dim, 0.7);
            let pos: Vec<i32> = (0..rows).map(|i| (seq_r - rows + i) as i32).collect();
            let lora_a = det_vec(9440 + r_heads as u64 + rank as u64, rank * r_heads * dim, 0.15);
            let d_q = upload_f32(&mut gpu, &q);
            let d_g = upload_f32(&mut gpu, &g);
            let d_p = upload_i32(&mut gpu, &pos);
            let d_la = upload_f32(&mut gpu, &lora_a);

            let d_out_no_lora = gpu.buffer((rows * r_heads * dim * 4) as u64).unwrap();
            let d_out_lora = gpu.buffer((rows * r_heads * dim * 4) as u64).unwrap();
            let d_t_got = gpu.buffer((rows * rank * 4) as u64).unwrap();

            gpu.muse_gqa_attention(
                d_q.base(), d_k.base(), d_v.base(), seq_r as u64, d_p.base(), 0, Some(d_g.base()),
                rows as u64, r_heads as u64, r_kvh as u64, dim as u64, scale, false, Some(&attn_scratch), d_out_no_lora.base(),
            ).unwrap();
            gpu.muse_gqa_attention_lora(
                d_q.base(), d_k.base(), d_v.base(), seq_r as u64, d_p.base(), 0, Some(d_g.base()),
                rows as u64, r_heads as u64, r_kvh as u64, dim as u64, scale, false, Some(&attn_scratch), d_out_lora.base(),
                d_la.base() as *const std::ffi::c_void, rank as u64, d_t_got.base(),
            ).unwrap();

            let out_nl = read_f32(&mut gpu, &d_out_no_lora, rows * r_heads * dim);
            let out_l = read_f32(&mut gpu, &d_out_lora, rows * r_heads * dim);
            let t_got = read_f32(&mut gpu, &d_t_got, rows * rank);
            assert_eq!(
                out_nl.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "P3 reduce output mismatch between non-LoRA and LoRA (heads={r_heads} rows={rows})"
            );

            let t_ref = old_4w_lora_ref(&out_l, &lora_a, rows, r_heads, rank);
            #[cfg(feature = "hip")]
            if gpu.muse_supports_batched_attn() {
                assert_eq!(
                    t_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    t_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "P3 reduce_1w lora_t 0-ULP bit mismatch vs old 4-head/blk (heads={r_heads} rows={rows} rank={rank})"
                );
            }
            let err_t = max_abs_diff(&t_got, &t_ref);
            assert!(err_t < 1e-4, "P3 reduce lora_t err={err_t} (heads={r_heads} rows={rows} rank={rank})");
        }
    }

    // 3. Mixed batched tree + linear slots (`muse_gqa_attention_batched` with `has_tree = true`,
    //    slot 0 = branching tree `flags = 2` straddling 32-key boundary, slot 1 = linear `flags = 0`).
    //    Verifies `USE_VT` + `ALIAS_P` handles `runtime_tree = true` and `runtime_tree = false` in the same launch 0-ULP!
    for &kv_q8 in &[false, true] {
        let kv_row_bytes = if kv_q8 { super::engine::KV_Q8_HEAD_BYTES } else { dim * 2 };
        let base0 = 125usize; // straddles 32-key boundary
        let rows0 = 4usize;
        let base1 = 132usize;
        let rows1 = 3usize;
        let cap = 200usize;
        let d_k0 = gpu.buffer((cap * kv_heads * kv_row_bytes) as u64).unwrap();
        let d_v0 = gpu.buffer((cap * kv_heads * kv_row_bytes) as u64).unwrap();
        let d_k1 = gpu.buffer((cap * kv_heads * kv_row_bytes) as u64).unwrap();
        let d_v1 = gpu.buffer((cap * kv_heads * kv_row_bytes) as u64).unwrap();

        for (base, dk, dv, seed) in [(base0, &d_k0, &d_v0, 9500u64), (base1, &d_k1, &d_v1, 9520u64)] {
            let qz = vec![0.0f32; base * heads * dim];
            let hk = det_vec(seed, base * kv_heads * dim, 0.4);
            let hv = det_vec(seed + 1, base * kv_heads * dim, 0.4);
            let hp: Vec<i32> = (0..base as i32).collect();
            let d_qz = upload_f32(&mut gpu, &qz);
            let d_hk = upload_f32(&mut gpu, &hk);
            let d_hv = upload_f32(&mut gpu, &hv);
            let d_hp = upload_i32(&mut gpu, &hp);
            gpu.muse_qk_norm_rope_kv(
                d_qz.base(), d_hk.base(), d_hv.base(), &d_qw, &d_kw, d_hp.base(), None,
                base as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
                dk.base(), dv.base(), cap as u64, false, kv_q8,
            ).unwrap();
        }

        let total_rows = rows0 + rows1;
        let q_all = det_vec(9540 + u64::from(kv_q8), total_rows * heads * dim, 0.35);
        let k_all = det_vec(9550 + u64::from(kv_q8), total_rows * kv_heads * dim, 0.35);
        let v_all = det_vec(9560 + u64::from(kv_q8), total_rows * kv_heads * dim, 0.35);
        let g_all = det_vec(9570 + u64::from(kv_q8), total_rows * heads * dim, 0.5);

        let paths0: [&[u8]; 4] = [&[0], &[0, 1], &[0, 2], &[0, 2, 3]];
        let mut pos_all = Vec::with_capacity(total_rows);
        let mut rpos_all = Vec::with_capacity(total_rows);
        let mut anc_all = vec![0u8; total_rows * 16];
        for r in 0..rows0 {
            pos_all.push((base0 + r) as i32);
            rpos_all.push((base0 + paths0[r].len() - 1) as i32);
            for (d, &node) in paths0[r].iter().enumerate() {
                anc_all[r * 16 + d] = node;
            }
        }
        for r in 0..rows1 {
            pos_all.push((base1 + r) as i32);
            rpos_all.push((base1 + r) as i32);
        }

        let d_q0 = upload_f32(&mut gpu, &q_all[..rows0 * heads * dim]);
        let d_k0_new = upload_f32(&mut gpu, &k_all[..rows0 * kv_heads * dim]);
        let d_v0_new = upload_f32(&mut gpu, &v_all[..rows0 * kv_heads * dim]);
        let d_g0 = upload_f32(&mut gpu, &g_all[..rows0 * heads * dim]);
        let d_p0 = upload_i32(&mut gpu, &pos_all[..rows0]);
        let d_rp0 = upload_i32(&mut gpu, &rpos_all[..rows0]);
        let d_anc0 = gpu.buffer((rows0 * 16) as u64).unwrap();
        gpu.write_buffer(&d_anc0, 0, &anc_all[..rows0 * 16]).unwrap();
        gpu.muse_qk_norm_rope_kv(
            d_q0.base(), d_k0_new.base(), d_v0_new.base(), &d_qw, &d_kw, d_p0.base(), None,
            rows0 as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_k0.base(), d_v0.base(), cap as u64, false, kv_q8,
        ).unwrap();

        let d_q1 = upload_f32(&mut gpu, &q_all[rows0 * heads * dim..]);
        let d_k1_new = upload_f32(&mut gpu, &k_all[rows0 * kv_heads * dim..]);
        let d_v1_new = upload_f32(&mut gpu, &v_all[rows0 * kv_heads * dim..]);
        let d_g1 = upload_f32(&mut gpu, &g_all[rows0 * heads * dim..]);
        let d_p1 = upload_i32(&mut gpu, &pos_all[rows0..]);
        gpu.muse_qk_norm_rope_kv(
            d_q1.base(), d_k1_new.base(), d_v1_new.base(), &d_qw, &d_kw, d_p1.base(), None,
            rows1 as u64, heads as u64, kv_heads as u64, dim as u64, 1e-5,
            d_k1.base(), d_v1.base(), cap as u64, false, kv_q8,
        ).unwrap();

        let d_o0_ref = gpu.buffer((rows0 * heads * dim * 4) as u64).unwrap();
        let d_o1_ref = gpu.buffer((rows1 * heads * dim * 4) as u64).unwrap();
        gpu.muse_gqa_attention_tree(
            d_q0.base(), d_k0.base(), d_v0.base(), cap as u64, d_p0.base(), d_rp0.base(), d_anc0.base(),
            0, Some(d_g0.base()), rows0 as u64, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, Some(&attn_scratch), d_o0_ref.base(),
        ).unwrap();
        gpu.muse_gqa_attention(
            d_q1.base(), d_k1.base(), d_v1.base(), cap as u64, d_p1.base(),
            0, Some(d_g1.base()), rows1 as u64, heads as u64, kv_heads as u64, dim as u64, scale, kv_q8, Some(&attn_scratch), d_o1_ref.base(),
        ).unwrap();
        let o0_ref = read_f32(&mut gpu, &d_o0_ref, rows0 * heads * dim);
        let o1_ref = read_f32(&mut gpu, &d_o1_ref, rows1 * heads * dim);

        // Concatenate normed Q from d_q0 and d_q1 for batched launch.
        let mut q_normed_all = read_f32(&mut gpu, &d_q0, rows0 * heads * dim);
        q_normed_all.extend_from_slice(&read_f32(&mut gpu, &d_q1, rows1 * heads * dim));
        let d_q_bat = upload_f32(&mut gpu, &q_normed_all);
        let d_g_bat = upload_f32(&mut gpu, &g_all);
        let d_p_bat = upload_i32(&mut gpu, &pos_all);
        let d_rp_bat = upload_i32(&mut gpu, &rpos_all);
        let d_anc_bat = gpu.buffer(anc_all.len() as u64).unwrap();
        gpu.write_buffer(&d_anc_bat, 0, &anc_all).unwrap();
        let hb = kv_row_bytes as u32;
        let descs = [
            straydog_gpu::ffi::sd_muse_slot_attn_desc {
                k_cache: d_k0.base(),
                v_cache: d_v0.base(),
                page_table: std::ptr::null(),
                cache_rows: cap as u64,
                k_head_bytes: hb,
                v_head_bytes: hb,
                row_off: 0,
                rows: rows0 as u32,
                flags: 2, // tree slot
                page_size: 0,
                page_table_len: 0,
                reserved: 0,
            },
            straydog_gpu::ffi::sd_muse_slot_attn_desc {
                k_cache: d_k1.base(),
                v_cache: d_v1.base(),
                page_table: std::ptr::null(),
                cache_rows: cap as u64,
                k_head_bytes: hb,
                v_head_bytes: hb,
                row_off: rows0 as u32,
                rows: rows1 as u32,
                flags: 0, // linear slot
                page_size: 0,
                page_table_len: 0,
                reserved: 0,
            },
        ];
        let d_descs = gpu.buffer((2 * std::mem::size_of::<straydog_gpu::ffi::sd_muse_slot_attn_desc>()) as u64).unwrap();
        gpu.write_buffer(&d_descs, 0, unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr().cast::<u8>(),
                2 * std::mem::size_of::<straydog_gpu::ffi::sd_muse_slot_attn_desc>(),
            )
        }).unwrap();
        let d_o_bat = gpu.buffer((total_rows * heads * dim * 4) as u64).unwrap();
        gpu.muse_gqa_attention_batched(
            d_q_bat.base(), d_descs.base(), 2, d_p_bat.base(), d_rp_bat.base(), Some(d_anc_bat.base()),
            0, Some(d_g_bat.base()), total_rows as u64, rows0.max(rows1) as u64, heads as u64, kv_heads as u64,
            dim as u64, scale, kv_q8, true, Some(&attn_scratch), d_o_bat.base(),
        ).unwrap();
        let o_bat = read_f32(&mut gpu, &d_o_bat, total_rows * heads * dim);
        assert_eq!(
            o_bat[..rows0 * heads * dim].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            o0_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "P3 batched mixed tree slot 0 0-ULP mismatch (kv_q8={kv_q8})"
        );
        assert_eq!(
            o_bat[rows0 * heads * dim..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            o1_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "P3 batched mixed linear slot 1 0-ULP mismatch (kv_q8={kv_q8})"
        );
    }
}
