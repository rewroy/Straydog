// Inkling-2-Mini DSpark speculative drafter (GGUF architecture `dflash` with recurrent Markov head):
// 3 non-causal block-attention layers (block_size = 8: 1 anchor + 7 mask slots, SWA pattern [1, 0, 1] with
// sliding window 1025, 24 query / 8 KV heads of dim 128, half-RoPE theta=1e6, SwiGLU FFN 9216) plus a
// 7-step GRU/Markov logit head (rank 256, joint_proj [768, 5120], markov_w1/w2 [200058, 256] BF16,
// markov_w2.bias [200058] F32) sharing target `token_embd.weight` and `output.weight`.
//
// Runs on GPU 0 alongside a single-GPU or 2x tensor-parallel Inkling-2-Mini target engine (on 2x TP, the
// base logits of the 7 draft slots are split across both GPUs' halves of `output.weight` in parallel).
#pragma once

namespace sdgpu {

constexpr size_t ink_dspark_max_layers = 3;
constexpr size_t ink_dspark_swa_ring = 2048;       // power of 2 > 1024 + 8 so verify/rewind never evicts live SWA keys
constexpr size_t ink_dspark_frnn_ring = 32;        // power of 2 > 8 for Markov context lookup at anchor_pos - 1
constexpr size_t ink_dspark_inject_chunk = 256;    // max tokens injected per chunk (keeps inject scratch < 6 MB)
constexpr size_t ink_dspark_pending_cap = 256;     // deferred tap staging capacity for paused/1-token decode
constexpr size_t ink_dspark_max_splits = 64;       // split-K partitions for full-attention layer 1

struct InkDsparkLayer {
    const float *ctx_mix = nullptr, *ctx_norm = nullptr;
    InkMatrix k_ctx{}, v_ctx{};
    const float *k_ctx_norm = nullptr;
    const float *attn_norm = nullptr;
    InkMatrix q{}, k{}, v{}, out{};
    const float *q_norm = nullptr, *k_norm = nullptr;
    const float *ffn_norm = nullptr;
    InkMatrix gate{}, up{}, down{};
    bool swa = false;
    ink_half *k_cache = nullptr, *v_cache = nullptr;
    size_t cache_cap = 0;
};

struct InkDspark {
    size_t layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0;
    size_t block_size = 8, markov_rank = 256, vocab_unpadded = 0, swa_window = 1025;
    size_t target_layers[4] = {5, 23, 41, 48};
    float eps = 1e-6f, rope_theta = 1000000.0f, softcap = 30.0f;
    const float *token_embd_norm = nullptr, *mask_embd = nullptr, *output_norm = nullptr;
    const float *markov_ctx_mix = nullptr, *markov_ctx_norm = nullptr;
    InkMatrix joint_proj{}, markov_w1{}, markov_w2{};
    const float *joint_proj_bias = nullptr, *markov_w2_bias = nullptr;
    InkDsparkLayer layer[ink_dspark_max_layers];

    // Context state
    ink_half* frnn = nullptr;   // [ink_dspark_frnn_ring, hidden]
    uint16_t* pending_taps[4] = {nullptr, nullptr, nullptr, nullptr}; // deferred [ink_dspark_pending_cap, hidden] BF16 taps
    size_t pending_start = 0;
    size_t pending_rows = 0;
    size_t context = 0;
    size_t ctx_len = 0;

    // Precomputed RoPE inverse frequencies [head_dim / 2] (computed on host in double -> float)
    float* rope_inv_freq = nullptr;

    // Inject scratch [ink_dspark_inject_chunk, ...]
    float *inj_ctx = nullptr, *inj_k = nullptr, *inj_v = nullptr;
    ink_half* inj_half = nullptr;

    // Draft block scratch [block_size = 8, ...]
    float *cur = nullptr, *h = nullptr, *q = nullptr, *kd = nullptr, *vd = nullptr;
    float *attn_out = nullptr, *o_out = nullptr, *ffn_gate = nullptr, *ffn_up = nullptr;
    float *part_ml = nullptr, *part_o = nullptr;
    uint32_t* q8_rows = nullptr;
    uint32_t* anchor_tok_dev = nullptr;

    // Head & Markov scratch
    float *body_logits = nullptr;   // [block_size - 1, vocab_unpadded]
    float *draft_logits = nullptr;  // [block_size - 1, vocab_unpadded] (written when stochastic draw is active)
    float *markov_state = nullptr, *markov_joint = nullptr, *markov_proj = nullptr, *markov_latent = nullptr;
    int32_t* draft_tokens = nullptr;
    float* draft_probs = nullptr;
    uint32_t* sample_params = nullptr;
    float* argmax_scratch = nullptr;
    size_t last_drawn_slots = 0;
    bool last_was_drawn = false;
};

// Copy `rows` BF16 rows of all 4 target tap buffers into pending_taps[0..3] starting at `dst_row`.
// Grid: 4 * rows, Block: 256. For rows=1: copies 18 KiB in 1 launch (~5 us), avoiding 13 inject launches while paused.
__global__ void __launch_bounds__(256) ink_dspark_stash_taps(
    const uint16_t* t0, const uint16_t* t1, const uint16_t* t2, const uint16_t* t3,
    uint16_t* p0, uint16_t* p1, uint16_t* p2, uint16_t* p3,
    size_t dst_row, size_t rows, size_t hidden) {
    const size_t tap = blockIdx.x / rows;
    const size_t r = blockIdx.x % rows;
    const uint16_t* src = tap == 0 ? t0 : tap == 1 ? t1 : tap == 2 ? t2 : t3;
    uint16_t* dst = tap == 0 ? p0 : tap == 1 ? p1 : tap == 2 ? p2 : p3;
    const size_t h4 = hidden >> 2;
    const uint2* s = reinterpret_cast<const uint2*>(src + r * hidden);
    uint2* d = reinterpret_cast<uint2*>(dst + (dst_row + r) * hidden);
    for (size_t i = threadIdx.x; i < h4; i += blockDim.x) d[i] = s[i];
}

// Mix 4 BF16 target tap vectors [rows, D] with pre-softmaxed weights mix[4] and RMSNorm with norm_w[D].
// Writes F32 to `out_f32` (if non-null) and/or FP16 to `out_ring[((pos_base + row) & ring_mask) * D]` (if non-null).
__global__ void __launch_bounds__(256) ink_dspark_ctx_mix_norm(
    const uint16_t* t0, const uint16_t* t1, const uint16_t* t2, const uint16_t* t3,
    size_t row_offset, size_t rows, size_t hidden,
    const float* mix, const float* norm_w, float eps,
    float* out_f32, ink_half* out_ring, size_t pos_base, size_t ring_mask) {
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const size_t src_row = (row_offset + r) * hidden;
    const float w0 = mix[0], w1 = mix[1], w2 = mix[2], w3 = mix[3];
    float ss = 0.0f;
    for (size_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float x0 = __uint_as_float(uint32_t(t0[src_row + d]) << 16);
        const float x1 = __uint_as_float(uint32_t(t1[src_row + d]) << 16);
        const float x2 = __uint_as_float(uint32_t(t2[src_row + d]) << 16);
        const float x3 = __uint_as_float(uint32_t(t3[src_row + d]) << 16);
        const float v = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(smem[0] / float(hidden) + eps);
    const size_t ring_row = out_ring ? (((pos_base + r) & ring_mask) * hidden) : 0;
    for (size_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float x0 = __uint_as_float(uint32_t(t0[src_row + d]) << 16);
        const float x1 = __uint_as_float(uint32_t(t1[src_row + d]) << 16);
        const float x2 = __uint_as_float(uint32_t(t2[src_row + d]) << 16);
        const float x3 = __uint_as_float(uint32_t(t3[src_row + d]) << 16);
        const float v = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        const float y = v * inv * norm_w[d];
        if (out_f32) out_f32[r * hidden + d] = y;
        if (out_ring) out_ring[ring_row + d] = ink_to_half(y);
    }
}

// Per-head RMSNorm on K + half-RoPE + FP16 store of (K, V) into drafter KV cache.
// Grid: rows * kv_heads, Block: 128 (head_dim = 128).
__global__ void __launch_bounds__(128) ink_dspark_k_norm_rope_store(
    const float* k_in, const float* v_in, const float* k_norm, const float* inv_freq,
    size_t rows, size_t kv_heads, size_t pos_base, size_t cache_cap, bool swa, float eps,
    ink_half* k_cache, ink_half* v_cache) {
    constexpr size_t HD = 128;
    const size_t r = blockIdx.x / kv_heads;
    const size_t kvh = blockIdx.x % kv_heads;
    if (r >= rows) return;
    const size_t t = threadIdx.x;
    const size_t base = (r * kv_heads + kvh) * HD;
    const float kv = k_in[base + t];
    const float vv = v_in[base + t];
    __shared__ float ks[HD];
    __shared__ float ss_buf[128];
    ss_buf[t] = kv * kv;
    __syncthreads();
    for (unsigned s = 64; s; s >>= 1) {
        if (t < s) ss_buf[t] += ss_buf[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(ss_buf[0] / float(HD) + eps);
    ks[t] = kv * inv * k_norm[t];
    __syncthreads();
    const size_t pos = pos_base + r;
    const size_t dst_slot = swa ? (pos & (ink_dspark_swa_ring - 1)) : pos;
    const size_t dst = (dst_slot * kv_heads + kvh) * HD;
    const size_t pair = t & 63u;
    const float ang = float(pos) * inv_freq[pair];
#if defined(__HIPCC__)
    float s, c;
    sincosf(ang, &s, &c);
#else
    const float s = __sinf(ang), c = __cosf(ang);
#endif
    const float a = ks[pair], b = ks[pair + 64];
    const float k_rot = (t < 64) ? (a * c - b * s) : (a * s + b * c);
    k_cache[dst + t] = ink_to_half(k_rot);
    v_cache[dst + t] = ink_to_half(vv);
}

// Per-head RMSNorm + half-RoPE in-place for draft block Q [B, H, 128] and Kd [B, KV, 128].
// Grid: B * (H + KV), Block: 128.
__global__ void __launch_bounds__(128) ink_dspark_qk_norm_rope(
    float* q, float* k, const float* q_norm, const float* k_norm, const float* inv_freq,
    size_t block_size, size_t heads, size_t kv_heads, size_t anchor_pos, float eps) {
    constexpr size_t HD = 128;
    const size_t total_heads = heads + kv_heads;
    const size_t r = blockIdx.x / total_heads;
    const size_t hi = blockIdx.x % total_heads;
    if (r >= block_size) return;
    const bool is_q = hi < heads;
    const size_t h = is_q ? hi : (hi - heads);
    float* ptr = is_q ? (q + (r * heads + h) * HD) : (k + (r * kv_heads + h) * HD);
    const float* nw = is_q ? q_norm : k_norm;
    const size_t t = threadIdx.x;
    const float val = ptr[t];
    __shared__ float sh[HD];
    __shared__ float ss_buf[128];
    ss_buf[t] = val * val;
    __syncthreads();
    for (unsigned s = 64; s; s >>= 1) {
        if (t < s) ss_buf[t] += ss_buf[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(ss_buf[0] / float(HD) + eps);
    sh[t] = val * inv * nw[t];
    __syncthreads();
    const size_t pair = t & 63u;
    const float ang = float(anchor_pos + r) * inv_freq[pair];
#if defined(__HIPCC__)
    float s, c;
    sincosf(ang, &s, &c);
#else
    const float s = __sinf(ang), c = __cosf(ang);
#endif
    const float a = sh[pair], b = sh[pair + 64];
    ptr[t] = (t < 64) ? (a * c - b * s) : (a * s + b * c);
}

// Copy mask_embd [B-1, D] into cur[1..B-1, D].
__global__ void ink_dspark_fill_masks(const float* mask_embd, size_t masks, size_t hidden, float* cur) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < masks * hidden) cur[hidden + i] = mask_embd[i];
}

// Non-causal GQA split-K block attention: every query row qi in [0, B) attends to context keys [c0, anchor_pos)
// plus all B block keys Kd[0..B-1].
// Grid: (splits, B * H), Block: 128 (one thread per head dim, 16 key-groups x 8 lanes for coalesced K loads).
__global__ void __launch_bounds__(128) ink_dspark_attn_split(
    const float* q, const ink_half* cache_k, const ink_half* cache_v,
    const float* kd, const float* vd,
    size_t block_size, size_t heads, size_t kv_heads, size_t anchor_pos, size_t swa_window, bool swa,
    size_t splits, float* part_ml, float* part_o, float* out_direct) {
    constexpr uint32_t HD = 128;
    constexpr uint32_t CHUNK = 32;
    const uint32_t split = blockIdx.x;
    const uint32_t rh = blockIdx.y;
    const uint32_t qi = rh / uint32_t(heads);
    const uint32_t hh = rh % uint32_t(heads);
    const uint32_t kvh = hh / uint32_t(heads / kv_heads);
    const uint32_t t = threadIdx.x;

    const size_t c0 = (swa && anchor_pos + 1 > swa_window) ? (anchor_pos + 1 - swa_window) : 0;
    const size_t c_len = anchor_pos > c0 ? (anchor_pos - c0) : 0;
    const size_t kv_stride = kv_heads * HD;
    const float scale = rsqrtf(float(HD));

    __shared__ float qs[HD];
    __shared__ float scores[CHUNK];
    qs[t] = q[(size_t(qi) * heads + hh) * HD + t];
    __syncthreads();

    float run_max = -INFINITY;
    float run_sum = 0.0f;
    float acc = 0.0f;

    const uint32_t key_group = t >> 3;   // 0..15
    const uint32_t sub = t & 7u;         // 0..7 (each lane handles 16 dims of HD=128)

    // 1. Context keys [c0, anchor_pos), partitioned across `splits` in chunks of 32
    const size_t n_chunks = (c_len + CHUNK - 1) / CHUNK;
    for (size_t ch = split; ch < n_chunks; ch += splits) {
        const size_t base_k = ch * CHUNK;
        const uint32_t cnt = uint32_t(min(size_t(CHUNK), c_len - base_k));
        // Compute scores for up to 32 keys (2 steps of 16 keys)
        for (uint32_t step = 0; step < cnt; step += 16) {
            const uint32_t lk = step + key_group;
            float dot = 0.0f;
            if (lk < cnt) {
                const size_t abs_pos = c0 + base_k + lk;
                const size_t slot = swa ? (abs_pos & (ink_dspark_swa_ring - 1)) : abs_pos;
                const ink_half* kp = cache_k + slot * kv_stride + kvh * HD + sub * 16;
#if defined(__HIPCC__)
                float kv0[8], kv1[8];
                ink_load8(kp, kv0);
                ink_load8(kp + 8, kv1);
                #pragma unroll
                for (int e = 0; e < 8; ++e) dot = fmaf(qs[sub * 16 + e], kv0[e], dot);
                #pragma unroll
                for (int e = 0; e < 8; ++e) dot = fmaf(qs[sub * 16 + 8 + e], kv1[e], dot);
#else
                const __half2* hp = reinterpret_cast<const __half2*>(kp);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float2 f = __half22float2(hp[e]);
                    dot = fmaf(qs[sub * 16 + 2 * e], f.x, dot);
                    dot = fmaf(qs[sub * 16 + 2 * e + 1], f.y, dot);
                }
#endif
            }
            // Reduce 8 lanes (sub = 0..7) within each key_group
            dot += __shfl_xor(dot, 4, 32);
            dot += __shfl_xor(dot, 2, 32);
            dot += __shfl_xor(dot, 1, 32);
            if (sub == 0 && lk < cnt) scores[lk] = dot * scale;
        }
        __syncthreads();
        // Online softmax across this chunk (all threads read the <=32 scores from shared memory)
        float chunk_max = run_max;
        for (uint32_t k = 0; k < cnt; ++k) chunk_max = fmaxf(chunk_max, scores[k]);
        const float rescale = (run_sum > 0.0f) ? expf(run_max - chunk_max) : 0.0f;
        run_sum *= rescale;
        acc *= rescale;
        run_max = chunk_max;
        for (uint32_t k = 0; k < cnt; ++k) {
            const float w = expf(scores[k] - run_max);
            run_sum += w;
            const size_t abs_pos = c0 + base_k + k;
            const size_t slot = swa ? (abs_pos & (ink_dspark_swa_ring - 1)) : abs_pos;
            const float v = ink_from_half(cache_v[slot * kv_stride + kvh * HD + t]);
            acc = fmaf(w, v, acc);
        }
        __syncthreads();
    }

    // 2. Non-causal block keys [0, B) handled on split 0
    if (split == 0) {
        const uint32_t cnt = uint32_t(block_size);
        float dot = 0.0f;
        if (key_group < cnt) {
            const float* kp = kd + (size_t(key_group) * kv_heads + kvh) * HD + sub * 16;
            #pragma unroll
            for (int e = 0; e < 16; ++e) dot = fmaf(qs[sub * 16 + e], kp[e], dot);
        }
        dot += __shfl_xor(dot, 4, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 1, 32);
        if (sub == 0 && key_group < cnt) scores[key_group] = dot * scale;
        __syncthreads();
        float chunk_max = run_max;
        for (uint32_t k = 0; k < cnt; ++k) chunk_max = fmaxf(chunk_max, scores[k]);
        const float rescale = (run_sum > 0.0f) ? expf(run_max - chunk_max) : 0.0f;
        run_sum *= rescale;
        acc *= rescale;
        run_max = chunk_max;
        for (uint32_t k = 0; k < cnt; ++k) {
            const float w = expf(scores[k] - run_max);
            run_sum += w;
            const float v = vd[(size_t(k) * kv_heads + kvh) * HD + t];
            acc = fmaf(w, v, acc);
        }
    }

    if (splits == 1 && out_direct) {
        out_direct[(size_t(qi) * heads + hh) * HD + t] = acc / run_sum;
    } else {
        if (t == 0) {
            part_ml[(size_t(rh) * splits + split) * 2 + 0] = run_max;
            part_ml[(size_t(rh) * splits + split) * 2 + 1] = run_sum;
        }
        part_o[(size_t(rh) * splits + split) * HD + t] = acc;
    }
}

// Block-shared GQA split-K attention for block_size == 8: one block per (split, head) processes all 8 query rows
// together, loading each K and V context row from HBM once instead of 8 times (8x lower KV bandwidth at long context).
// Grid: (splits, H), Block: 128.
__global__ void __launch_bounds__(128) ink_dspark_attn_split_b8(
    const float* q, const ink_half* cache_k, const ink_half* cache_v,
    const float* kd, const float* vd,
    size_t heads, size_t kv_heads, size_t anchor_pos, size_t swa_window, bool swa,
    size_t splits, float* part_ml, float* part_o, float* out_direct) {
    constexpr uint32_t B = 8;
    constexpr uint32_t HD = 128;
    constexpr uint32_t CHUNK = 32;
    const uint32_t split = blockIdx.x;
    const uint32_t hh = blockIdx.y;
    const uint32_t kvh = hh / uint32_t(heads / kv_heads);
    const uint32_t t = threadIdx.x;

    const size_t c0 = (swa && anchor_pos + 1 > swa_window) ? (anchor_pos + 1 - swa_window) : 0;
    const size_t c_len = anchor_pos > c0 ? (anchor_pos - c0) : 0;
    const size_t kv_stride = kv_heads * HD;
    const float scale = rsqrtf(float(HD));

    __shared__ float qs[B][HD];
    __shared__ float scores[B][CHUNK];
    #pragma unroll
    for (uint32_t qi = 0; qi < B; ++qi)
        qs[qi][t] = q[(size_t(qi) * heads + hh) * HD + t];
    __syncthreads();

    float run_max[B], run_sum[B], acc[B];
    #pragma unroll
    for (uint32_t qi = 0; qi < B; ++qi) {
        run_max[qi] = -INFINITY;
        run_sum[qi] = 0.0f;
        acc[qi] = 0.0f;
    }

    const uint32_t key_group = t >> 3;   // 0..15
    const uint32_t sub = t & 7u;         // 0..7 (each lane handles 16 dims of HD=128)
    const uint32_t base_d = sub * 16;

    // 1. Context keys [c0, anchor_pos), partitioned across `splits` in chunks of 32
    const size_t n_chunks = (c_len + CHUNK - 1) / CHUNK;
    for (size_t ch = split; ch < n_chunks; ch += splits) {
        const size_t base_k = ch * CHUNK;
        const uint32_t cnt = uint32_t(min(size_t(CHUNK), c_len - base_k));
        for (uint32_t step = 0; step < cnt; step += 16) {
            const uint32_t lk = step + key_group;
            float dot[B];
            #pragma unroll
            for (uint32_t qi = 0; qi < B; ++qi) dot[qi] = 0.0f;
            if (lk < cnt) {
                const size_t abs_pos = c0 + base_k + lk;
                const size_t slot = swa ? (abs_pos & (ink_dspark_swa_ring - 1)) : abs_pos;
                const ink_half* kp = cache_k + slot * kv_stride + kvh * HD + base_d;
#if defined(__HIPCC__)
                float kv0[8], kv1[8];
                ink_load8(kp, kv0);
                ink_load8(kp + 8, kv1);
                #pragma unroll
                for (uint32_t qi = 0; qi < B; ++qi) {
                    const float* qr = qs[qi] + base_d;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) dot[qi] = fmaf(qr[e], kv0[e], dot[qi]);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) dot[qi] = fmaf(qr[8 + e], kv1[e], dot[qi]);
                }
#else
                float kv[16];
                const __half2* hp = reinterpret_cast<const __half2*>(kp);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float2 f = __half22float2(hp[e]);
                    kv[2 * e] = f.x;
                    kv[2 * e + 1] = f.y;
                }
                #pragma unroll
                for (uint32_t qi = 0; qi < B; ++qi) {
                    const float* qr = qs[qi] + base_d;
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) dot[qi] = fmaf(qr[e], kv[e], dot[qi]);
                }
#endif
            }
            #pragma unroll
            for (uint32_t qi = 0; qi < B; ++qi) {
                dot[qi] += __shfl_xor(dot[qi], 4, 32);
                dot[qi] += __shfl_xor(dot[qi], 2, 32);
                dot[qi] += __shfl_xor(dot[qi], 1, 32);
                if (sub == 0 && lk < cnt) scores[qi][lk] = dot[qi] * scale;
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t qi = 0; qi < B; ++qi) {
            float chunk_max = run_max[qi];
            for (uint32_t k = 0; k < cnt; ++k) chunk_max = fmaxf(chunk_max, scores[qi][k]);
            const float rescale = (run_sum[qi] > 0.0f) ? expf(run_max[qi] - chunk_max) : 0.0f;
            run_sum[qi] *= rescale;
            acc[qi] *= rescale;
            run_max[qi] = chunk_max;
        }
        for (uint32_t k = 0; k < cnt; ++k) {
            const size_t abs_pos = c0 + base_k + k;
            const size_t slot = swa ? (abs_pos & (ink_dspark_swa_ring - 1)) : abs_pos;
            const float v = ink_from_half(cache_v[slot * kv_stride + kvh * HD + t]);
            #pragma unroll
            for (uint32_t qi = 0; qi < B; ++qi) {
                const float w = expf(scores[qi][k] - run_max[qi]);
                run_sum[qi] += w;
                acc[qi] = fmaf(w, v, acc[qi]);
            }
        }
        __syncthreads();
    }

    // 2. Non-causal block keys [0, B) handled on split 0
    if (split == 0) {
        float dot[B];
        #pragma unroll
        for (uint32_t qi = 0; qi < B; ++qi) dot[qi] = 0.0f;
        if (key_group < B) {
            const float* kp = kd + (size_t(key_group) * kv_heads + kvh) * HD + base_d;
            float kv[16];
            #pragma unroll
            for (int e = 0; e < 16; ++e) kv[e] = kp[e];
            #pragma unroll
            for (uint32_t qi = 0; qi < B; ++qi) {
                const float* qr = qs[qi] + base_d;
                #pragma unroll
                for (int e = 0; e < 16; ++e) dot[qi] = fmaf(qr[e], kv[e], dot[qi]);
            }
        }
        #pragma unroll
        for (uint32_t qi = 0; qi < B; ++qi) {
            dot[qi] += __shfl_xor(dot[qi], 4, 32);
            dot[qi] += __shfl_xor(dot[qi], 2, 32);
            dot[qi] += __shfl_xor(dot[qi], 1, 32);
            if (sub == 0 && key_group < B) scores[qi][key_group] = dot[qi] * scale;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t qi = 0; qi < B; ++qi) {
            float chunk_max = run_max[qi];
            #pragma unroll
            for (uint32_t k = 0; k < B; ++k) chunk_max = fmaxf(chunk_max, scores[qi][k]);
            const float rescale = (run_sum[qi] > 0.0f) ? expf(run_max[qi] - chunk_max) : 0.0f;
            run_sum[qi] *= rescale;
            acc[qi] *= rescale;
            run_max[qi] = chunk_max;
        }
        #pragma unroll
        for (uint32_t k = 0; k < B; ++k) {
            const float v = vd[(size_t(k) * kv_heads + kvh) * HD + t];
            #pragma unroll
            for (uint32_t qi = 0; qi < B; ++qi) {
                const float w = expf(scores[qi][k] - run_max[qi]);
                run_sum[qi] += w;
                acc[qi] = fmaf(w, v, acc[qi]);
            }
        }
    }

    if (splits == 1 && out_direct) {
        #pragma unroll
        for (uint32_t qi = 0; qi < B; ++qi)
            out_direct[(size_t(qi) * heads + hh) * HD + t] = acc[qi] / run_sum[qi];
    } else {
        #pragma unroll
        for (uint32_t qi = 0; qi < B; ++qi) {
            const size_t rh = size_t(qi) * heads + hh;
            if (t == 0) {
                part_ml[(rh * splits + split) * 2 + 0] = run_max[qi];
                part_ml[(rh * splits + split) * 2 + 1] = run_sum[qi];
            }
            part_o[(rh * splits + split) * HD + t] = acc[qi];
        }
    }
}

__global__ void __launch_bounds__(128) ink_dspark_attn_merge(
    const float* part_ml, const float* part_o, size_t splits, float* out) {
    constexpr size_t HD = 128;
    const size_t rh = blockIdx.x;
    const size_t t = threadIdx.x;
    float top = -INFINITY;
    for (size_t s = 0; s < splits; ++s) top = fmaxf(top, part_ml[(rh * splits + s) * 2]);
    float total = 0.0f, acc = 0.0f;
    for (size_t s = 0; s < splits; ++s) {
        const float mx = part_ml[(rh * splits + s) * 2];
        const float sm = part_ml[(rh * splits + s) * 2 + 1];
        if (sm <= 0.0f || mx == -INFINITY) continue;
        const float w = expf(mx - top);
        total += sm * w;
        acc = fmaf(w, part_o[(rh * splits + s) * HD + t], acc);
    }
    out[rh * HD + t] = total > 0.0f ? (acc / total) : 0.0f;
}

__global__ void ink_dspark_silu_mul(float* gate, const float* up, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void ink_dspark_add(float* dst, const float* src, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

// Build Markov joint input [5120] = [state(256), markov_w1[prev_tok](256), cur[step](2304), frnn[(anchor_pos-1)&31](2304)].
__global__ void ink_dspark_markov_build_joint(
    const float* state, const uint16_t* markov_w1, const int32_t* draft_tokens, uint32_t anchor_tok,
    size_t step_idx, size_t vocab, size_t rank, size_t hidden,
    const float* cur_slot, const ink_half* frnn_row, float* joint) {
    const size_t total = 2 * rank + 2 * hidden;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (i < rank) {
        joint[i] = state[i];
    } else if (i < 2 * rank) {
        const int32_t prev = step_idx == 0 ? int32_t(anchor_tok) : draft_tokens[step_idx - 1];
        const size_t r = i - rank;
        if (prev < 0 || size_t(prev) >= vocab) joint[i] = 0.0f;
        else joint[i] = __uint_as_float(uint32_t(markov_w1[size_t(prev) * rank + r]) << 16);
    } else if (i < 2 * rank + hidden) {
        joint[i] = cur_slot[i - 2 * rank];
    } else {
        joint[i] = ink_from_half(frnn_row[i - (2 * rank + hidden)]);
    }
}

// Update GRU state and produce latent[rank] from joint_proj output + bias.
__global__ void ink_dspark_markov_gru(const float* proj, const float* bias, size_t rank, float* state, float* latent) {
    const size_t r = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rank) return;
    const float p0 = proj[r] + bias[r];
    const float p1 = proj[rank + r] + bias[rank + r];
    const float p2 = proj[2 * rank + r] + bias[2 * rank + r];
    const float g = 1.0f / (1.0f + expf(-p0));
    const float cand = tanhf(p1);
    const float st = state[r];
    state[r] = cand + g * (st - cand);
    latent[r] = tanhf(p2);
}

// Fused Markov logit head for rank=256 BF16 markov_w2 [V, 256]:
// z[v] = softcap * tanh((body[v] + bias[v] + dot(w2[v], latent)) / softcap).
// Stochastic mode (`out_logits != nullptr`): writes z[v] to `out_logits[v]`.
// Greedy mode (`out_logits == nullptr`): sweeps V across `argmax_chunks` blocks and writes block argmax directly!
__global__ void __launch_bounds__(256) ink_dspark_markov_logits_write(
    const uint8_t* w2_bf16, const float* bias, const float* body, const float* latent,
    size_t vocab, float softcap, float* out_logits) {
    __shared__ float lat[256];
    lat[threadIdx.x] = latent[threadIdx.x];
    __syncthreads();
    const size_t warp = threadIdx.x >> 5;
    const uint32_t lane = uint32_t(threadIdx.x & 31);
    const size_t v = size_t(blockIdx.x) * 8 + warp;
    if (v >= vocab) return;
    const uint4* wrow = reinterpret_cast<const uint4*>(w2_bf16 + v * 512);
    const uint4 raw = wrow[lane];
    const float* lx = lat + lane * 8;
    float dot = 0.0f;
    dot = fmaf(__uint_as_float((raw.x & 0xFFFFu) << 16), lx[0], dot);
    dot = fmaf(__uint_as_float(raw.x & 0xFFFF0000u), lx[1], dot);
    dot = fmaf(__uint_as_float((raw.y & 0xFFFFu) << 16), lx[2], dot);
    dot = fmaf(__uint_as_float(raw.y & 0xFFFF0000u), lx[3], dot);
    dot = fmaf(__uint_as_float((raw.z & 0xFFFFu) << 16), lx[4], dot);
    dot = fmaf(__uint_as_float(raw.z & 0xFFFF0000u), lx[5], dot);
    dot = fmaf(__uint_as_float((raw.w & 0xFFFFu) << 16), lx[6], dot);
    dot = fmaf(__uint_as_float(raw.w & 0xFFFF0000u), lx[7], dot);
    for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
    if (lane == 0) {
        const float z = body[v] + bias[v] + dot;
        out_logits[v] = softcap > 0.0f ? (softcap * tanhf(z / softcap)) : z;
    }
}

__global__ void __launch_bounds__(256) ink_dspark_markov_logits_argmax(
    const uint8_t* w2_bf16, const float* bias, const float* body, const float* latent,
    size_t vocab, float* best_values, uint32_t* best_indices) {
    __shared__ float lat[256];
    lat[threadIdx.x] = latent[threadIdx.x];
    __syncthreads();
    const size_t warp = threadIdx.x >> 5;
    const uint32_t lane = uint32_t(threadIdx.x & 31);
    const size_t per = (vocab + argmax_chunks - 1) / argmax_chunks;
    const size_t first = size_t(blockIdx.x) * per;
    const size_t last = min(vocab, first + per);
    const float* lx = lat + lane * 8;
    float best = -INFINITY;
    uint32_t best_id = UINT32_MAX;
    for (size_t v = first + warp; v < last; v += 8) {
        const uint4* wrow = reinterpret_cast<const uint4*>(w2_bf16 + v * 512);
        const uint4 raw = wrow[lane];
        float dot = 0.0f;
        dot = fmaf(__uint_as_float((raw.x & 0xFFFFu) << 16), lx[0], dot);
        dot = fmaf(__uint_as_float(raw.x & 0xFFFF0000u), lx[1], dot);
        dot = fmaf(__uint_as_float((raw.y & 0xFFFFu) << 16), lx[2], dot);
        dot = fmaf(__uint_as_float(raw.y & 0xFFFF0000u), lx[3], dot);
        dot = fmaf(__uint_as_float((raw.z & 0xFFFFu) << 16), lx[4], dot);
        dot = fmaf(__uint_as_float(raw.z & 0xFFFF0000u), lx[5], dot);
        dot = fmaf(__uint_as_float((raw.w & 0xFFFFu) << 16), lx[6], dot);
        dot = fmaf(__uint_as_float(raw.w & 0xFFFF0000u), lx[7], dot);
        for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (lane == 0) {
            // Softcap is strictly monotone increasing, so raw linear logit argmax is identical!
            const float z = body[v] + bias[v] + dot;
            if (z > best || (z == best && uint32_t(v) < best_id)) { best = z; best_id = uint32_t(v); }
        }
    }
    __shared__ float w_val[8];
    __shared__ uint32_t w_idx[8];
    if (lane == 0) { w_val[warp] = best; w_idx[warp] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = -INFINITY;
        uint32_t bi = UINT32_MAX;
        for (int w = 0; w < 8; ++w) {
            if (w_val[w] > b || (w_val[w] == b && w_idx[w] < bi)) { b = w_val[w]; bi = w_idx[w]; }
        }
        best_values[blockIdx.x] = b;
        best_indices[blockIdx.x] = bi;
    }
}

// Single-GPU or 2x TP base logits for `n_draft` (1..7) rows: body_logits [n_draft, vocab_unpadded] = target.head @ cur[1..n_draft].
inline void ink_dspark_compute_base_logits(Device& da, InkDspark& ds, InkEngine& ta,
                                           Device* db, InkEngine* tb, size_t n_draft) {
    const size_t H = ds.hidden, V = ds.vocab_unpadded;
    const float* src = ds.cur + H;  // slots 1..n_draft
    if (!db || !tb || ta.tps == 1) {
        // Single GPU: project into ta.logits [n_draft, ta.vocab] (or directly into ds.body_logits if ta.vocab == V)
        if (ta.vocab == V) {
            ink_head_linear(da, ta.head, src, H, ds.body_logits, V, n_draft, ds.q8_rows);
        } else {
            ink_head_linear(da, ta.head, src, H, ta.logits, ta.vocab, n_draft, ds.q8_rows);
            check(hipMemcpy2DAsync(ds.body_logits, V * 4, ta.logits, ta.vocab * 4, V * 4, n_draft, hipMemcpyDeviceToDevice, da.stream));
        }
        return;
    }
    // 2x TP: run GPU 0's vocab slice [0, ta.vocab_unpadded) and GPU 1's [tb.vocab_first, tb.vocab_first + tb.vocab_unpadded) in parallel!
    // Copy n_draft * H floats (~64 KB) from GPU 0 to GPU 1's tb.moe scratch, run head on GPU 1 into tb.logits, copy tail back to GPU 0.
    check(hipEventRecord(ta.sent, da.stream));
    std::string peer_err;
    std::thread peer_thread([&]() {
        try {
            check(hipSetDevice(db->ordinal));
            check(hipStreamWaitEvent(db->stream, ta.sent, 0));
            check(hipMemcpyPeerAsync(tb->moe, db->ordinal, src, da.ordinal, n_draft * H * 4, db->stream));
            ink_head_linear(*db, tb->head, tb->moe, H, tb->logits, tb->vocab, n_draft, tb->q8_rows);
            check(hipEventRecord(tb->set_free[0], db->stream));
        } catch (const std::exception& e) { peer_err = e.what(); }
    });
    try {
        check(hipSetDevice(da.ordinal));
        ink_head_linear(da, ta.head, src, H, ta.logits, ta.vocab, n_draft, ds.q8_rows);
        check(hipMemcpy2DAsync(ds.body_logits + ta.vocab_first, V * 4, ta.logits, ta.vocab * 4, ta.vocab_unpadded * 4, n_draft,
                               hipMemcpyDeviceToDevice, da.stream));
    } catch (...) { peer_thread.join(); throw; }
    peer_thread.join();
    if (!peer_err.empty()) throw std::runtime_error(peer_err);
    check(hipSetDevice(da.ordinal));
    if (tb->vocab_unpadded) {
        check(hipStreamWaitEvent(da.stream, tb->set_free[0], 0));
        // Copy each row's tail slice from GPU 1's tb->logits into ds.body_logits + tb->vocab_first
        for (size_t r = 0; r < n_draft; ++r) {
            check(hipMemcpyPeerAsync(ds.body_logits + r * V + tb->vocab_first, da.ordinal,
                                     tb->logits + r * tb->vocab, db->ordinal, tb->vocab_unpadded * 4, da.stream));
        }
    }
}

} // namespace sdgpu

extern "C" {

int sd_ink_dspark_create(void* handle, void* target_engine, const sd_ink_dspark_model* model, uint64_t context, void** drafter) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!target_engine || !model || !drafter) throw std::runtime_error("invalid Inkling DSpark create arguments");
        if (model->layers == 0 || model->layers > ink_dspark_max_layers || model->head_dim != 128 || model->block_size < 2 ||
            model->block_size > 8 || model->markov_rank != 256 || !model->layer)
            throw std::runtime_error("unsupported Inkling DSpark shape");
        auto& te = *static_cast<InkEngine*>(target_engine);
        if (te.hidden != model->hidden) throw std::runtime_error("Inkling DSpark hidden mismatch with target");

        auto ds = std::make_unique<InkDspark>();
        auto mat = [](const sd_ink_matrix& x) { return InkMatrix{static_cast<const uint8_t*>(x.data), size_t(x.rows), size_t(x.cols), int(x.kind)}; };
        ds->layers = size_t(model->layers);
        ds->hidden = size_t(model->hidden);
        ds->heads = size_t(model->heads);
        ds->kv_heads = size_t(model->kv_heads);
        ds->head_dim = size_t(model->head_dim);
        ds->ffn = size_t(model->ffn);
        ds->block_size = size_t(model->block_size);
        ds->markov_rank = size_t(model->markov_rank);
        ds->vocab_unpadded = size_t(model->vocab_unpadded);
        ds->swa_window = size_t(model->swa_window);
        for (int i = 0; i < 4; ++i) ds->target_layers[i] = size_t(model->target_layers[i]);
        ds->eps = model->eps;
        ds->rope_theta = model->rope_theta;
        ds->softcap = model->softcap;
        ds->token_embd_norm = model->token_embd_norm;
        ds->mask_embd = model->mask_embd;
        ds->output_norm = model->output_norm;
        ds->markov_ctx_mix = model->markov_ctx_mix;
        ds->markov_ctx_norm = model->markov_ctx_norm;
        ds->joint_proj = mat(model->joint_proj);
        ds->joint_proj_bias = model->joint_proj_bias;
        ds->markov_w1 = mat(model->markov_w1);
        ds->markov_w2 = mat(model->markov_w2);
        ds->markov_w2_bias = model->markov_w2_bias;
        ds->context = size_t(context);

        const size_t D = ds->hidden, H = ds->heads, KV = ds->kv_heads, HD = ds->head_dim, I = ds->ffn;
        const size_t B = ds->block_size, V = ds->vocab_unpadded, R = ds->markov_rank;
        const size_t Q_DIM = H * HD, KV_DIM = KV * HD;
        auto buf_f32 = [&](size_t count) {
            float* p = static_cast<float*>(allocate(d, count * sizeof(float)));
            check(hipMemsetAsync(p, 0, count * sizeof(float), d.stream));
            return p;
        };
        auto buf_f16 = [&](size_t count) {
            ink_half* p = static_cast<ink_half*>(allocate(d, count * sizeof(ink_half)));
            check(hipMemsetAsync(p, 0, count * sizeof(ink_half), d.stream));
            return p;
        };

        for (size_t il = 0; il < ds->layers; ++il) {
            const sd_ink_dspark_layer& s = model->layer[il];
            InkDsparkLayer& L = ds->layer[il];
            L.ctx_mix = s.ctx_mix; L.ctx_norm = s.ctx_norm;
            L.k_ctx = mat(s.k_ctx); L.v_ctx = mat(s.v_ctx); L.k_ctx_norm = s.k_ctx_norm;
            L.attn_norm = s.attn_norm;
            L.q = mat(s.q); L.k = mat(s.k); L.v = mat(s.v); L.out = mat(s.out);
            L.q_norm = s.q_norm; L.k_norm = s.k_norm;
            L.ffn_norm = s.ffn_norm;
            L.gate = mat(s.gate); L.up = mat(s.up); L.down = mat(s.down);
            L.swa = s.swa != 0;
            L.cache_cap = L.swa ? ink_dspark_swa_ring : ds->context;
            if (L.cache_cap) {
                L.k_cache = buf_f16(L.cache_cap * KV_DIM);
                L.v_cache = buf_f16(L.cache_cap * KV_DIM);
            }
        }

        ds->frnn = buf_f16(ink_dspark_frnn_ring * D);
        for (int i = 0; i < 4; ++i)
            ds->pending_taps[i] = reinterpret_cast<uint16_t*>(buf_f16(ink_dspark_pending_cap * D));
        ds->pending_start = 0;
        ds->pending_rows = 0;
        std::vector<float> inv_freq(HD / 2);
        for (size_t j = 0; j < HD / 2; ++j)
            inv_freq[j] = float(1.0 / std::pow(double(ds->rope_theta), double(2 * j) / double(HD)));
        ds->rope_inv_freq = buf_f32(HD / 2);
        upload(d, ds->rope_inv_freq, inv_freq.data(), inv_freq.size() * sizeof(float));

        ds->inj_ctx = buf_f32(ink_dspark_inject_chunk * D);
        ds->inj_k = buf_f32(ink_dspark_inject_chunk * KV_DIM);
        ds->inj_v = buf_f32(ink_dspark_inject_chunk * KV_DIM);
        ds->inj_half = buf_f16(ink_dspark_inject_chunk * D);

        ds->cur = buf_f32(B * D);
        ds->h = buf_f32(B * D);
        ds->q = buf_f32(B * Q_DIM);
        ds->kd = buf_f32(B * KV_DIM);
        ds->vd = buf_f32(B * KV_DIM);
        ds->attn_out = buf_f32(B * Q_DIM);
        ds->o_out = buf_f32(B * D);
        ds->ffn_gate = buf_f32(B * I);
        ds->ffn_up = buf_f32(B * I);
        ds->part_ml = buf_f32(B * H * ink_dspark_max_splits * 2);
        ds->part_o = buf_f32(B * H * ink_dspark_max_splits * HD);
        const size_t max_cols = std::max({D, Q_DIM, I});
        ds->q8_rows = reinterpret_cast<uint32_t*>(buf_f32(B * (max_cols / 32) * 9));
        ds->anchor_tok_dev = reinterpret_cast<uint32_t*>(buf_f32(1));

        ds->body_logits = buf_f32((B - 1) * V);
        ds->draft_logits = buf_f32((B - 1) * V);
        ds->markov_state = buf_f32(R);
        ds->markov_joint = buf_f32(2 * R + 2 * D);
        ds->markov_proj = buf_f32(3 * R);
        ds->markov_latent = buf_f32(R);
        ds->draft_tokens = reinterpret_cast<int32_t*>(buf_f32(B));
        ds->draft_probs = buf_f32(B);
        ds->sample_params = reinterpret_cast<uint32_t*>(buf_f32(4));
        ds->argmax_scratch = buf_f32(2 * argmax_chunks);

        // Enable target taps for target_layers[0..3]
        uint64_t steps_u64[4];
        for (int i = 0; i < 4; ++i) steps_u64[i] = uint64_t(ds->target_layers[i]);
        if (sd_ink_enable_taps(handle, target_engine, steps_u64, 4) != 0) return -1;

        check(hipStreamSynchronize(d.stream));
        *drafter = ds.release();
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_dspark_set_context(void* handle, void* drafter, uint64_t context) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!drafter || !context) throw std::runtime_error("invalid Inkling DSpark set_context");
        auto& ds = *static_cast<InkDspark*>(drafter);
        if (ds.context) throw std::runtime_error("Inkling DSpark context is set once");
        const size_t KV_DIM = ds.kv_heads * ds.head_dim;
        for (size_t il = 0; il < ds.layers; ++il) {
            InkDsparkLayer& L = ds.layer[il];
            if (L.swa) continue;
            L.cache_cap = size_t(context);
            L.k_cache = static_cast<ink_half*>(allocate(d, L.cache_cap * KV_DIM * sizeof(ink_half)));
            L.v_cache = static_cast<ink_half*>(allocate(d, L.cache_cap * KV_DIM * sizeof(ink_half)));
            check(hipMemsetAsync(L.k_cache, 0, L.cache_cap * KV_DIM * sizeof(ink_half), d.stream));
            check(hipMemsetAsync(L.v_cache, 0, L.cache_cap * KV_DIM * sizeof(ink_half), d.stream));
        }
        ds.context = size_t(context);
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_dspark_reset(void* handle, void* drafter) {
    using namespace sdgpu;
    try {
        (void)handle;
        if (!drafter) throw std::runtime_error("invalid Inkling DSpark reset");
        auto& ds = *static_cast<InkDspark*>(drafter);
        ds.pending_start = 0;
        ds.pending_rows = 0;
        ds.ctx_len = 0;
        ds.last_drawn_slots = 0;
        ds.last_was_drawn = false;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

namespace sdgpu {

static void ink_dspark_inject_from_taps(
    Device& d, InkDspark& ds,
    const uint16_t* t0, const uint16_t* t1, const uint16_t* t2, const uint16_t* t3,
    size_t position, size_t rows) {
    if (!rows) return;
    const size_t D = ds.hidden, KV = ds.kv_heads, KV_DIM = KV * ds.head_dim;
    for (size_t off = 0; off < rows; off += ink_dspark_inject_chunk) {
        const size_t chunk = std::min<size_t>(ink_dspark_inject_chunk, rows - off);
        const size_t pos = position + off;
        for (size_t il = 0; il < ds.layers; ++il) {
            InkDsparkLayer& L = ds.layer[il];
            // Skip SWA rows that will be strictly outside the sliding window at the end of this inject call.
            if (L.swa && pos + chunk + ds.swa_window <= position + rows) continue;
            ink_dspark_ctx_mix_norm<<<unsigned(chunk), 256, 0, d.stream>>>(
                t0, t1, t2, t3, off, chunk, D,
                L.ctx_mix, L.ctx_norm, ds.eps, ds.inj_ctx, nullptr, 0, 0);
            if (chunk <= 8 && L.k_ctx.kind == 8 && (D % 32) == 0) {
                ink_q8_gemv_rows(d, L.k_ctx, ds.inj_ctx, D, ds.inj_k, KV_DIM, chunk, ds.q8_rows, false);
                ink_q8_gemv_rows(d, L.v_ctx, ds.inj_ctx, D, ds.inj_v, KV_DIM, chunk, ds.q8_rows, true);
            } else {
                const bool can_half = chunk >= 16 && d.blas && ds.inj_half != nullptr;
                if (can_half) batch_cast(d, ds.inj_ctx, reinterpret_cast<__half*>(ds.inj_half), chunk * D);
                ink_linear(d, L.k_ctx, ds.inj_ctx, D, ds.inj_k, KV_DIM, chunk, ds.inj_half, chunk * D, can_half);
                ink_linear(d, L.v_ctx, ds.inj_ctx, D, ds.inj_v, KV_DIM, chunk, ds.inj_half, chunk * D, can_half);
            }
            ink_dspark_k_norm_rope_store<<<unsigned(chunk * KV), 128, 0, d.stream>>>(
                ds.inj_k, ds.inj_v, L.k_ctx_norm, ds.rope_inv_freq, chunk, KV, pos, L.cache_cap, L.swa, ds.eps,
                L.k_cache, L.v_cache);
            check(hipGetLastError());
        }
        // Only compute Markov context `frnn` for rows within the last 16 tokens of this inject call.
        const size_t tail_start = rows > 16 ? (rows - 16) : 0;
        if (off + chunk > tail_start) {
            const size_t m_off = std::max(off, tail_start);
            const size_t m_cnt = (off + chunk) - m_off;
            ink_dspark_ctx_mix_norm<<<unsigned(m_cnt), 256, 0, d.stream>>>(
                t0, t1, t2, t3, m_off, m_cnt, D,
                ds.markov_ctx_mix, ds.markov_ctx_norm, ds.eps,
                nullptr, ds.frnn, position + m_off, ink_dspark_frnn_ring - 1);
            check(hipGetLastError());
        }
    }
}

static void ink_dspark_flush_pending(Device& d, InkDspark& ds) {
    if (!ds.pending_rows) return;
    ink_dspark_inject_from_taps(
        d, ds, ds.pending_taps[0], ds.pending_taps[1], ds.pending_taps[2], ds.pending_taps[3],
        ds.pending_start, ds.pending_rows);
    ds.pending_start = 0;
    ds.pending_rows = 0;
}

} // namespace sdgpu

// Ingest `rows` committed tokens starting at `position` from target_engine->taps[0..3] (rows 0..rows-1 of last pass).
// Small decode/rewind updates (<= 8 rows) are staged into pending_taps in 1 launch (~5 us) and flushed in batch on demand.
int sd_ink_dspark_inject(void* handle, void* drafter, void* target_engine, uint64_t position, uint64_t rows) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!drafter || !target_engine) throw std::runtime_error("invalid Inkling DSpark inject");
        if (!rows) return 0;
        auto& ds = *static_cast<InkDspark*>(drafter);
        auto& te = *static_cast<InkEngine*>(target_engine);
        if (!te.tap_enabled || te.tap_count < 4 || rows > te.last_tap_rows || position + rows > ds.context)
            throw std::runtime_error("Inkling DSpark inject out of range or taps disabled");

        if (rows <= 8 && (ds.hidden % 4) == 0) {
            if (ds.pending_rows > 0 &&
                (ds.pending_start + ds.pending_rows != size_t(position) || ds.pending_rows + size_t(rows) > ink_dspark_pending_cap)) {
                ink_dspark_flush_pending(d, ds);
            }
            if (ds.pending_rows == 0) ds.pending_start = size_t(position);
            ink_dspark_stash_taps<<<unsigned(4 * size_t(rows)), 256, 0, d.stream>>>(
                te.taps[0], te.taps[1], te.taps[2], te.taps[3],
                ds.pending_taps[0], ds.pending_taps[1], ds.pending_taps[2], ds.pending_taps[3],
                ds.pending_rows, size_t(rows), ds.hidden);
            check(hipGetLastError());
            ds.pending_rows += size_t(rows);
            ds.ctx_len = size_t(position) + size_t(rows);
            return 0;
        }

        ink_dspark_flush_pending(d, ds);
        ink_dspark_inject_from_taps(d, ds, te.taps[0], te.taps[1], te.taps[2], te.taps[3], size_t(position), size_t(rows));
        ds.ctx_len = size_t(position) + size_t(rows);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_dspark_draft(void* handle, void* drafter, void* target_engine,
                        void* peer_handle, void* peer_target_engine,
                        uint32_t anchor_token, uint64_t anchor_pos, uint64_t max_draft,
                        float inverse_temperature, uint64_t seed,
                        int32_t* out_tokens, float* out_probs, uint64_t* out_count) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!drafter || !target_engine || !out_tokens || !out_count) throw std::runtime_error("invalid Inkling DSpark draft arguments");
        auto& ds = *static_cast<InkDspark*>(drafter);
        auto& te = *static_cast<InkEngine*>(target_engine);
        if (anchor_pos < 1 || ds.ctx_len < size_t(anchor_pos) || max_draft == 0) {
            *out_count = 0;
            return 0;
        }
        ink_dspark_flush_pending(d, ds);
        const size_t B = ds.block_size;
        const size_t n_draft = std::min<size_t>(size_t(max_draft), B - 1);
        const size_t D = ds.hidden, H = ds.heads, KV = ds.kv_heads, HD = ds.head_dim, I = ds.ffn;
        const size_t Q_DIM = H * HD, KV_DIM = KV * HD, V = ds.vocab_unpadded, R = ds.markov_rank;

        // 1. Build draft block cur[0..B-1]: slot 0 = rms(embed(anchor_token), token_embd_norm), slots 1..B-1 = mask_embd[0..B-2]
        // Clamp any synthetic image-position token id (>= vocab_unpadded) to <|unused_200054|> so embedding lookup stays in bounds.
        const uint32_t safe_anchor = anchor_token < te.vocab_unpadded ? anchor_token : 200054u;
        upload(d, ds.anchor_tok_dev, &safe_anchor, sizeof(uint32_t));
        const size_t embed_row = ink_row_bytes(te.embed.kind, te.embed.cols);
        ink_by_kind(te.embed.kind, [&](auto kind) {
            ink_embed<decltype(kind)::value><<<1, 256, 0, d.stream>>>(te.embed.data, embed_row, ds.anchor_tok_dev, D, ds.cur);
        });
        ink_norm(d, ds.cur, D, ds.token_embd_norm, ds.eps, ds.cur, D, 1, D);
        ink_dspark_fill_masks<<<ink_blocks((B - 1) * D), 256, 0, d.stream>>>(ds.mask_embd, B - 1, D, ds.cur);
        check(hipGetLastError());

        // 2. Three non-causal block-attention DFlash layers
        for (size_t il = 0; il < ds.layers; ++il) {
            const InkDsparkLayer& L = ds.layer[il];
            ink_norm(d, ds.cur, D, L.attn_norm, ds.eps, ds.h, D, B, D);
            // Q, K, V projections (all Q8_0, share pre-quantized Q8 inputs!)
            ink_q8_gemv_rows(d, L.q, ds.h, D, ds.q, Q_DIM, B, ds.q8_rows, false);
            ink_q8_gemv_rows(d, L.k, ds.h, D, ds.kd, KV_DIM, B, ds.q8_rows, true);
            ink_q8_gemv_rows(d, L.v, ds.h, D, ds.vd, KV_DIM, B, ds.q8_rows, true);

            ink_dspark_qk_norm_rope<<<unsigned(B * (H + KV)), 128, 0, d.stream>>>(
                ds.q, ds.kd, L.q_norm, L.k_norm, ds.rope_inv_freq, B, H, KV, size_t(anchor_pos), ds.eps);
            check(hipGetLastError());

            const size_t c0 = (L.swa && size_t(anchor_pos) + 1 > ds.swa_window) ? (size_t(anchor_pos) + 1 - ds.swa_window) : 0;
            const size_t c_len = size_t(anchor_pos) > c0 ? (size_t(anchor_pos) - c0) : 0;
            size_t splits = 1;
            if (c_len > 512) splits = std::min<size_t>(ink_dspark_max_splits, (c_len + 255) / 256);
            if (B == 8) {
                ink_dspark_attn_split_b8<<<dim3(unsigned(splits), unsigned(H)), 128, 0, d.stream>>>(
                    ds.q, L.k_cache, L.v_cache, ds.kd, ds.vd, H, KV, size_t(anchor_pos), ds.swa_window, L.swa,
                    splits, ds.part_ml, ds.part_o, splits == 1 ? ds.attn_out : nullptr);
            } else {
                ink_dspark_attn_split<<<dim3(unsigned(splits), unsigned(B * H)), 128, 0, d.stream>>>(
                    ds.q, L.k_cache, L.v_cache, ds.kd, ds.vd, B, H, KV, size_t(anchor_pos), ds.swa_window, L.swa,
                    splits, ds.part_ml, ds.part_o, splits == 1 ? ds.attn_out : nullptr);
            }
            if (splits > 1) {
                ink_dspark_attn_merge<<<unsigned(B * H), 128, 0, d.stream>>>(ds.part_ml, ds.part_o, splits, ds.attn_out);
            }
            check(hipGetLastError());

            ink_q8_gemv_rows(d, L.out, ds.attn_out, Q_DIM, ds.o_out, D, B, ds.q8_rows, false);
            ink_dspark_add<<<ink_blocks(B * D), 256, 0, d.stream>>>(ds.cur, ds.o_out, B * D);

            ink_norm(d, ds.cur, D, L.ffn_norm, ds.eps, ds.h, D, B, D);
            ink_q8_gemv_rows(d, L.gate, ds.h, D, ds.ffn_gate, I, B, ds.q8_rows, false);
            ink_q8_gemv_rows(d, L.up, ds.h, D, ds.ffn_up, I, B, ds.q8_rows, true);
            ink_dspark_silu_mul<<<ink_blocks(B * I), 256, 0, d.stream>>>(ds.ffn_gate, ds.ffn_up, B * I);
            ink_q8_gemv_rows(d, L.down, ds.ffn_gate, I, ds.o_out, D, B, ds.q8_rows, false);
            ink_dspark_add<<<ink_blocks(B * D), 256, 0, d.stream>>>(ds.cur, ds.o_out, B * D);
            check(hipGetLastError());
        }

        // 3. Final output_norm on draft slots 1..n_draft + shared target lm_head base logits
        ink_norm(d, ds.cur + D, D, ds.output_norm, ds.eps, ds.cur + D, D, n_draft, D);
        Device* db = peer_handle ? &device(peer_handle) : nullptr;
        InkEngine* tb = peer_target_engine ? static_cast<InkEngine*>(peer_target_engine) : nullptr;
        ink_dspark_compute_base_logits(d, ds, te, db, tb, n_draft);

        // 4. Sequential Recurrent Markov Head rollout for `n_draft` steps
        const bool draw = inverse_temperature > 0.0f;
        if (draw) {
            uint32_t params[4] = {0, uint32_t(seed), uint32_t(seed >> 32), 0};
            memcpy(&params[0], &inverse_temperature, 4);
            upload(d, ds.sample_params, params, sizeof(params));
        }
        check(hipMemsetAsync(ds.markov_state, 0, R * sizeof(float), d.stream));
        const ink_half* frnn_row = ds.frnn + ((size_t(anchor_pos - 1) & (ink_dspark_frnn_ring - 1)) * D);
        const size_t joint_dim = 2 * R + 2 * D;
        for (size_t step = 0; step < n_draft; ++step) {
            ink_dspark_markov_build_joint<<<ink_blocks(joint_dim), 256, 0, d.stream>>>(
                ds.markov_state, reinterpret_cast<const uint16_t*>(ds.markov_w1.data), ds.draft_tokens, safe_anchor,
                step, V, R, D, ds.cur + (step + 1) * D, frnn_row, ds.markov_joint);
            ink_bf16_gemv_rows(d, ds.joint_proj, ds.markov_joint, joint_dim, ds.markov_proj, 3 * R, 1);
            ink_dspark_markov_gru<<<1, 256, 0, d.stream>>>(ds.markov_proj, ds.joint_proj_bias, R, ds.markov_state, ds.markov_latent);
            const float* body = ds.body_logits + step * V;
            if (draw) {
                float* row_out = ds.draft_logits + step * V;
                ink_dspark_markov_logits_write<<<unsigned((V + 7) / 8), 256, 0, d.stream>>>(
                    ds.markov_w2.data, ds.markov_w2_bias, body, ds.markov_latent, V, ds.softcap, row_out);
                row_sample(d, row_out, 1, V, 0, ds.sample_params, uint32_t(step), ds.argmax_scratch, ds.draft_tokens + step);
                row_draw_probability(d, row_out, V, ds.draft_tokens + step, ds.sample_params, ds.argmax_scratch, ds.draft_probs + step);
            } else {
                auto* best_indices = reinterpret_cast<uint32_t*>(ds.argmax_scratch + argmax_chunks);
                ink_dspark_markov_logits_argmax<<<argmax_chunks, 256, 0, d.stream>>>(
                    ds.markov_w2.data, ds.markov_w2_bias, body, ds.markov_latent, V, ds.argmax_scratch, best_indices);
                row_argmax_finish<<<1, 256, 0, d.stream>>>(ds.argmax_scratch, best_indices, ds.draft_tokens + step);
            }
            check(hipGetLastError());
        }

        download(d, out_tokens, ds.draft_tokens, n_draft * sizeof(int32_t));
        if (draw && out_probs) download(d, out_probs, ds.draft_probs, n_draft * sizeof(float));
        ds.last_drawn_slots = n_draft;
        ds.last_was_drawn = draw;
        *out_count = uint64_t(n_draft);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_dspark_drawn_row(void* handle, void* drafter, uint64_t slot, float* out_logits) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!drafter || !out_logits) throw std::runtime_error("invalid Inkling DSpark drawn_row");
        auto& ds = *static_cast<InkDspark*>(drafter);
        if (!ds.last_was_drawn || slot >= ds.last_drawn_slots) throw std::runtime_error("Inkling DSpark drawn_row out of range");
        download(d, out_logits, ds.draft_logits + size_t(slot) * ds.vocab_unpadded, ds.vocab_unpadded * sizeof(float));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

namespace sdgpu {

constexpr uint64_t ink_dspark_snapshot_magic = 0x50414E5353444B49ULL; // "IKDSSNAP"
constexpr uint32_t ink_dspark_snapshot_version = 1;

struct InkDsparkSnapshotHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t layers;
    uint32_t hidden;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t swa_window;
    uint32_t frnn_ring;
    uint32_t swa_mask;
    uint32_t reserved;
    uint64_t position;
};

static uint32_t ink_dspark_swa_mask(const InkDspark& ds) {
    uint32_t mask = 0;
    for (size_t il = 0; il < ds.layers; ++il)
        if (ds.layer[il].swa) mask |= (1u << il);
    return mask;
}

static uint64_t ink_dspark_snapshot_size_bytes(const InkDspark& ds, uint64_t position) {
    uint64_t total = sizeof(InkDsparkSnapshotHeader) + uint64_t(ink_dspark_frnn_ring) * uint64_t(ds.hidden) * sizeof(ink_half);
    const uint64_t kv_bytes = uint64_t(ds.kv_heads) * uint64_t(ds.head_dim) * sizeof(ink_half);
    for (size_t il = 0; il < ds.layers; ++il) {
        const uint64_t keep = ds.layer[il].swa ? std::min<uint64_t>(position, uint64_t(ds.swa_window)) : position;
        total += 2ULL * keep * kv_bytes;
    }
    return total;
}

static uint64_t ink_dspark_snapshot_validate(const InkDspark& ds, const uint8_t* src, uint64_t bytes) {
    if (!src || bytes < sizeof(InkDsparkSnapshotHeader)) throw std::runtime_error("Inkling DSpark snapshot cut short");
    InkDsparkSnapshotHeader h{};
    memcpy(&h, src, sizeof(h));
    if (h.magic != ink_dspark_snapshot_magic || h.version != ink_dspark_snapshot_version)
        throw std::runtime_error("not an Inkling DSpark snapshot");
    if (h.layers != ds.layers || h.hidden != ds.hidden || h.kv_heads != ds.kv_heads || h.head_dim != ds.head_dim ||
        h.swa_window != ds.swa_window || h.frnn_ring != ink_dspark_frnn_ring || h.swa_mask != ink_dspark_swa_mask(ds) || h.reserved != 0)
        throw std::runtime_error("Inkling DSpark snapshot geometry does not match this drafter");
    if (h.position > ds.context)
        throw std::runtime_error("Inkling DSpark snapshot position exceeds context");
    if (bytes != ink_dspark_snapshot_size_bytes(ds, h.position))
        throw std::runtime_error("Inkling DSpark snapshot byte length mismatch");
    return h.position;
}

} // namespace sdgpu

int sd_ink_dspark_snapshot_bytes(void* drafter, uint64_t position, uint64_t* bytes) {
    using namespace sdgpu;
    try {
        if (!drafter || !bytes) throw std::runtime_error("invalid Inkling DSpark snapshot_bytes arguments");
        const auto& ds = *static_cast<const InkDspark*>(drafter);
        *bytes = ink_dspark_snapshot_size_bytes(ds, position);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_dspark_snapshot_check(void* drafter, const void* data, uint64_t bytes, uint64_t* out_position) {
    using namespace sdgpu;
    try {
        if (!drafter || !data || !out_position) throw std::runtime_error("invalid Inkling DSpark snapshot_check arguments");
        const auto& ds = *static_cast<const InkDspark*>(drafter);
        *out_position = ink_dspark_snapshot_validate(ds, static_cast<const uint8_t*>(data), bytes);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_dspark_snapshot_save(void* handle, void* drafter, uint64_t position, void* out, uint64_t capacity) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!drafter || !out) throw std::runtime_error("invalid Inkling DSpark snapshot_save arguments");
        const auto& ds = *static_cast<const InkDspark*>(drafter);
        if (position > ds.context || position > ds.ctx_len)
            throw std::runtime_error("Inkling DSpark snapshot_save position out of range");
        const uint64_t need = ink_dspark_snapshot_size_bytes(ds, position);
        if (capacity < need) throw std::runtime_error("Inkling DSpark snapshot_save buffer too small");
        auto* dst = static_cast<uint8_t*>(out);
        InkDsparkSnapshotHeader h{};
        h.magic = ink_dspark_snapshot_magic;
        h.version = ink_dspark_snapshot_version;
        h.layers = uint32_t(ds.layers);
        h.hidden = uint32_t(ds.hidden);
        h.kv_heads = uint32_t(ds.kv_heads);
        h.head_dim = uint32_t(ds.head_dim);
        h.swa_window = uint32_t(ds.swa_window);
        h.frnn_ring = uint32_t(ink_dspark_frnn_ring);
        h.swa_mask = ink_dspark_swa_mask(ds);
        h.reserved = 0;
        h.position = position;
        memcpy(dst, &h, sizeof(h));
        dst += sizeof(h);
        const size_t frnn_bytes = ink_dspark_frnn_ring * ds.hidden * sizeof(ink_half);
        check(hipMemcpyAsync(dst, ds.frnn, frnn_bytes, hipMemcpyDeviceToHost, d.stream));
        dst += frnn_bytes;
        const size_t kv_dim = ds.kv_heads * ds.head_dim;
        const size_t kv_bytes = kv_dim * sizeof(ink_half);
        for (size_t il = 0; il < ds.layers; ++il) {
            const InkDsparkLayer& L = ds.layer[il];
            const size_t keep = L.swa ? std::min<size_t>(size_t(position), ds.swa_window) : size_t(position);
            if (keep > 0) {
                if (keep > L.cache_cap || (!L.swa && size_t(position) > L.cache_cap))
                    throw std::runtime_error("Inkling DSpark cache capacity too small for snapshot_save");
                const size_t start = L.swa ? (size_t(position) - keep) : 0;
                const size_t first = start % L.cache_cap;
                const size_t n1 = std::min<size_t>(keep, L.cache_cap - first);
                const size_t n2 = keep - n1;
                check(hipMemcpyAsync(dst, L.k_cache + first * kv_dim, n1 * kv_bytes, hipMemcpyDeviceToHost, d.stream));
                dst += n1 * kv_bytes;
                if (n2 > 0) {
                    check(hipMemcpyAsync(dst, L.k_cache, n2 * kv_bytes, hipMemcpyDeviceToHost, d.stream));
                    dst += n2 * kv_bytes;
                }
                check(hipMemcpyAsync(dst, L.v_cache + first * kv_dim, n1 * kv_bytes, hipMemcpyDeviceToHost, d.stream));
                dst += n1 * kv_bytes;
                if (n2 > 0) {
                    check(hipMemcpyAsync(dst, L.v_cache, n2 * kv_bytes, hipMemcpyDeviceToHost, d.stream));
                    dst += n2 * kv_bytes;
                }
            }
        }
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_dspark_snapshot_restore(void* handle, void* drafter, uint64_t position, const void* data, uint64_t bytes) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!drafter || !data) throw std::runtime_error("invalid Inkling DSpark snapshot_restore arguments");
        auto& ds = *static_cast<InkDspark*>(drafter);
        const auto* src = static_cast<const uint8_t*>(data);
        const uint64_t snap_pos = ink_dspark_snapshot_validate(ds, src, bytes);
        if (snap_pos != position) throw std::runtime_error("Inkling DSpark snapshot_restore position mismatch");
        src += sizeof(InkDsparkSnapshotHeader);
        const size_t frnn_bytes = ink_dspark_frnn_ring * ds.hidden * sizeof(ink_half);
        check(hipMemcpyAsync(ds.frnn, src, frnn_bytes, hipMemcpyHostToDevice, d.stream));
        src += frnn_bytes;
        const size_t kv_dim = ds.kv_heads * ds.head_dim;
        const size_t kv_bytes = kv_dim * sizeof(ink_half);
        for (size_t il = 0; il < ds.layers; ++il) {
            InkDsparkLayer& L = ds.layer[il];
            const size_t keep = L.swa ? std::min<size_t>(size_t(position), ds.swa_window) : size_t(position);
            if (keep > 0) {
                if (keep > L.cache_cap || (!L.swa && size_t(position) > L.cache_cap))
                    throw std::runtime_error("Inkling DSpark cache capacity too small for snapshot_restore");
                const size_t start = L.swa ? (size_t(position) - keep) : 0;
                const size_t first = start % L.cache_cap;
                const size_t n1 = std::min<size_t>(keep, L.cache_cap - first);
                const size_t n2 = keep - n1;
                check(hipMemcpyAsync(L.k_cache + first * kv_dim, src, n1 * kv_bytes, hipMemcpyHostToDevice, d.stream));
                src += n1 * kv_bytes;
                if (n2 > 0) {
                    check(hipMemcpyAsync(L.k_cache, src, n2 * kv_bytes, hipMemcpyHostToDevice, d.stream));
                    src += n2 * kv_bytes;
                }
                check(hipMemcpyAsync(L.v_cache + first * kv_dim, src, n1 * kv_bytes, hipMemcpyHostToDevice, d.stream));
                src += n1 * kv_bytes;
                if (n2 > 0) {
                    check(hipMemcpyAsync(L.v_cache, src, n2 * kv_bytes, hipMemcpyHostToDevice, d.stream));
                    src += n2 * kv_bytes;
                }
            }
        }
        ds.pending_start = 0;
        ds.pending_rows = 0;
        ds.ctx_len = size_t(position);
        ds.last_drawn_slots = 0;
        ds.last_was_drawn = false;
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_dspark_destroy(void* handle, void* drafter) {
    using namespace sdgpu;
    try {
        (void)handle;
        delete static_cast<InkDspark*>(drafter);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"
