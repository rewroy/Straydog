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
        d_da_out.base(),
    )
    .unwrap();
    let got_da = read_f32(&mut gpu, &d_da_out, rows * heads * dim);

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
}
