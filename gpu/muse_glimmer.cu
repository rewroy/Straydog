// Muse-Glimmer-1.5-30B and companion DFlash2 kernels (HIP / CUDA).
//
// Self-contained translation unit compiled alongside kernels.cpp so edits recompile fast.
// Uses Straydog's shared device tracking and portable HIP/CUDA macros from core.hpp.

#include "core.hpp"
#include "straydog_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sdgpu {
void op_span(Device& d, const void* pointer, size_t bytes, const char* what);
namespace {

// -----------------------------------------------------------------------------
// 1. FP16 KV cache append (linear for Full layers, ring modulo cache_rows for SWA)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) muse_kv_append_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int32_t* __restrict__ positions,
    size_t rows,
    size_t kv_dim,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    size_t cache_rows,
    int is_ring) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.y;
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || col >= kv_dim) return;
    const int32_t pos = positions[row];
    if (pos < 0) return;
    const size_t slot = is_ring ? (size_t(pos) % cache_rows) : size_t(pos);
    if (slot >= cache_rows) return;
    const size_t src = row * kv_dim + col;
    const size_t dst = slot * kv_dim + col;
    k_cache[dst] = __float2half_rn(k[src]);
    v_cache[dst] = __float2half_rn(v[src]);
}

// -----------------------------------------------------------------------------
// 1b. Fused QK-RMSNorm + optional interleaved RoPE (LLAMA_ROPE_TYPE_NORM) + FP16 KV append
//     head_dim == 128, blockDim.x == 128 (4 warps of 32 lanes).
//     Grid: (q_heads + kv_heads, rows). Eliminates 4 kernels + 3x Q/K VRAM roundtrips/layer!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) muse_qk_norm_rope_kv_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const float* __restrict__ rope_freqs,
    size_t rows,
    size_t q_heads,
    size_t kv_heads,
    float eps,
    int apply_rope,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    size_t cache_rows,
    int is_ring) {
    SD_KERNEL_ACQUIRE;
    const size_t blk = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    if (row >= rows || blk >= q_heads + kv_heads) return;

    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const bool is_q = blk < q_heads;

    float val = 0.0f;
    size_t q_off = 0;
    size_t kv_off = 0;
    if (is_q) {
        q_off = (row * q_heads + blk) * 128 + tid;
        val = q[q_off];
    } else {
        const size_t kvh = blk - q_heads;
        kv_off = (row * kv_heads + kvh) * 128 + tid;
        val = k[kv_off];
    }

    // RMSNorm across 128 dims (4 warps -> 1 small shared sum).
    float ss = val * val;
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 32);
    }
    __shared__ float warp_ss[4];
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float total_ss = warp_ss[0] + warp_ss[1] + warp_ss[2] + warp_ss[3];
    const float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + eps);
    val *= inv_rms * (is_q ? q_norm_w[tid] : k_norm_w[tid]);

    // Optional interleaved RoPE (LLAMA_ROPE_TYPE_NORM): pairs (2i, 2i+1) exchange via lane^1!
    if (apply_rope) {
        const int32_t pos = positions[row];
        const float angle = float(pos) * rope_freqs[tid >> 1];
        float s, c;
        sincosf(angle, &s, &c);
        const float mate = __shfl_xor(val, 1, 32);
        const bool odd = (tid & 1u) != 0;
        val = odd ? fmaf(mate, s, val * c) : fmaf(-mate, s, val * c);
    }

    if (is_q) {
        q[q_off] = val;
    } else {
        const int32_t pos = positions[row];
        if (pos >= 0) {
            const size_t slot = is_ring ? (size_t(pos) % cache_rows) : size_t(pos);
            if (slot < cache_rows) {
                const size_t kvh = blk - q_heads;
                const size_t dst = (slot * kv_heads + kvh) * 128 + tid;
                k_cache[dst] = __float2half_rn(val);
                v_cache[dst] = __float2half_rn(v[kv_off]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1c. Fused Post-RMSNorm (eps=1e-8) + Residual Add (in-place x) + optional Pre-RMSNorm (eps=1e-5)
//     Grid: (rows), Block: 256. Keeps updated x in registers when width <= 8192 (Muse: 6656!).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) muse_post_add_pre_norm_kernel(
    const float* __restrict__ sub_out,
    const float* __restrict__ post_w,
    float post_eps,
    float* __restrict__ x,
    const float* __restrict__ pre_w,
    float pre_eps,
    float* __restrict__ out_normed,
    size_t rows,
    size_t width) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= rows) return;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const float* sub_r = sub_out + row * width;
    float* x_r = x + row * width;

    __shared__ float warp_ss[8];

    // Vectorized float4 fast path (width % 4 == 0 && width <= 8192, e.g. Muse-Glimmer width=6656):
    // 4x fewer load/store instructions and 128-bit coalesced accesses; keeps updated x in registers.
    if ((width & 3u) == 0 && width <= 8192) {
        const size_t w4 = width >> 2;
        const float4* sub4 = reinterpret_cast<const float4*>(sub_r);
        const float4* post4 = reinterpret_cast<const float4*>(post_w);
        float4* x4 = reinterpret_cast<float4*>(x_r);

        float ss = 0.0f;
        for (size_t c = tid; c < w4; c += 256) {
            const float4 v = sub4[c];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
        if (lane == 0) warp_ss[warp] = ss;
        __syncthreads();
        float total_ss = (tid < 8) ? warp_ss[tid] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total_ss += __shfl_xor(total_ss, off, 32);
        if (tid == 0) warp_ss[0] = rsqrtf(total_ss / float(width) + post_eps);
        __syncthreads();
        const float inv_post = warp_ss[0];

        float4 reg_x[8];
        float ss_x = 0.0f;
        int k = 0;
        for (size_t c = tid; c < w4; c += 256, ++k) {
            const float4 sv = sub4[c];
            const float4 pw = post4[c];
            const float4 xv = x4[c];
            const float4 nx = make_float4(
                fmaf(sv.x * inv_post, pw.x, xv.x),
                fmaf(sv.y * inv_post, pw.y, xv.y),
                fmaf(sv.z * inv_post, pw.z, xv.z),
                fmaf(sv.w * inv_post, pw.w, xv.w));
            x4[c] = nx;
            reg_x[k] = nx;
            ss_x = fmaf(nx.x, nx.x, fmaf(nx.y, nx.y, fmaf(nx.z, nx.z, fmaf(nx.w, nx.w, ss_x))));
        }
        if (!pre_w || !out_normed) return;

        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) ss_x += __shfl_xor(ss_x, off, 32);
        if (lane == 0) warp_ss[warp] = ss_x;
        __syncthreads();
        float total_x = (tid < 8) ? warp_ss[tid] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total_x += __shfl_xor(total_x, off, 32);
        if (tid == 0) warp_ss[0] = rsqrtf(total_x / float(width) + pre_eps);
        __syncthreads();
        const float inv_pre = warp_ss[0];

        const float4* pre4 = reinterpret_cast<const float4*>(pre_w);
        float4* out4 = reinterpret_cast<float4*>(out_normed + row * width);
        k = 0;
        for (size_t c = tid; c < w4; c += 256, ++k) {
            const float4 pw = pre4[c];
            const float4 nx = reg_x[k];
            out4[c] = make_float4(
                nx.x * inv_pre * pw.x,
                nx.y * inv_pre * pw.y,
                nx.z * inv_pre * pw.z,
                nx.w * inv_pre * pw.w);
        }
        return;
    }

    // Pass 1: sum of squares of sub_out[row]
    float ss = 0.0f;
    for (size_t c = tid; c < width; c += 256) {
        const float v = sub_r[c];
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    float total_ss = 0.0f;
    if (tid < 8) total_ss = warp_ss[tid];
    #pragma unroll
    for (unsigned off = 4; off > 0; off >>= 1) total_ss += __shfl_xor(total_ss, off, 32);
    if (tid == 0) warp_ss[0] = rsqrtf(total_ss / float(width) + post_eps);
    __syncthreads();
    const float inv_post = warp_ss[0];

    // Pass 2: x += sub_out * inv_post * post_w, keep in registers when width <= 8192
    float reg_x[32];
    float ss_x = 0.0f;
    if (width <= 8192) {
        int k = 0;
        for (size_t c = tid; c < width; c += 256, ++k) {
            const float nx = fmaf(sub_r[c] * inv_post, post_w[c], x_r[c]);
            x_r[c] = nx;
            reg_x[k] = nx;
            ss_x = fmaf(nx, nx, ss_x);
        }
    } else {
        for (size_t c = tid; c < width; c += 256) {
            const float nx = fmaf(sub_r[c] * inv_post, post_w[c], x_r[c]);
            x_r[c] = nx;
            ss_x = fmaf(nx, nx, ss_x);
        }
    }

    if (!pre_w || !out_normed) return;

    // Pass 3: out_normed = rms_norm(new_x, pre_w, pre_eps)
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) ss_x += __shfl_xor(ss_x, off, 32);
    if (lane == 0) warp_ss[warp] = ss_x;
    __syncthreads();
    float total_x = 0.0f;
    if (tid < 8) total_x = warp_ss[tid];
    #pragma unroll
    for (unsigned off = 4; off > 0; off >>= 1) total_x += __shfl_xor(total_x, off, 32);
    if (tid == 0) warp_ss[0] = rsqrtf(total_x / float(width) + pre_eps);
    __syncthreads();
    const float inv_pre = warp_ss[0];

    float* out_r = out_normed + row * width;
    if (width <= 8192) {
        int k = 0;
        for (size_t c = tid; c < width; c += 256, ++k) {
            out_r[c] = reg_x[k] * inv_pre * pre_w[c];
        }
    } else {
        for (size_t c = tid; c < width; c += 256) {
            out_r[c] = x_r[c] * inv_pre * pre_w[c];
        }
    }
}

// -----------------------------------------------------------------------------
// 1d. Fused DFlash2 target-layer tap copy: tap[(r * t_cnt + slot) * width + c] = x[r * width + c]
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) muse_tap_copy_kernel(
    const float* __restrict__ x,
    float* __restrict__ tap,
    size_t rows,
    size_t width,
    size_t t_cnt,
    size_t slot) {
    SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t r = blockIdx.y;
    if (r >= rows || c >= width) return;
    tap[(r * t_cnt + slot) * width + c] = x[r * width + c];
}

// -----------------------------------------------------------------------------
// 2. Warp-parallel Tiled Flash-GQA FP16 Attention (SWA ring or Full causal) + fused sigmoid gate
//    head_dim == 128, blockDim.x == 128 (4 warps of 32 lanes, 4 dims per lane).
//    Stages TILE_K=32 K/V rows once in shared memory (16 KB) -> ZERO inner-loop __syncthreads(),
//    16x-32x KV reuse across Q heads & TILE_Q query rows, and 16-way split-K on decode/verify!
// -----------------------------------------------------------------------------
template <int TILE_Q, int G_PER_WARP>
__global__ void __launch_bounds__(128) muse_gqa_flash_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    size_t cache_rows,
    const int32_t* __restrict__ positions,
    size_t window,
    const float* __restrict__ gate,
    size_t rows,
    size_t heads,
    size_t kv_heads,
    size_t q_per_kv,
    float scale,
    size_t splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    constexpr int TILE_K = 32;
    const size_t split = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const size_t row_base = size_t(blockIdx.z) * TILE_Q;
    if (row_base >= rows || kvh >= kv_heads || split >= splits) return;

    const unsigned tid = threadIdx.x; // 0..127
    const unsigned warp = tid >> 5;   // 0..3
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned d0 = lane * 4;     // 4 consecutive head_dim lanes

    size_t row_start[TILE_Q];
    size_t row_n_kv[TILE_Q];
    size_t min_start = SIZE_MAX;
    size_t max_n_kv = 0;

    #pragma unroll
    for (int qi = 0; qi < TILE_Q; ++qi) {
        const size_t r = row_base + qi;
        if (r < rows) {
            const int32_t pos_i = positions[r];
            const size_t nk = pos_i >= 0 ? size_t(pos_i) + 1 : 0;
            const size_t sp = (window > 0 && nk > window) ? (nk - window) : 0;
            row_start[qi] = sp;
            row_n_kv[qi] = nk;
            if (sp < min_start) min_start = sp;
            if (nk > max_n_kv) max_n_kv = nk;
        } else {
            row_start[qi] = 0;
            row_n_kv[qi] = 0;
        }
    }
    if (min_start == SIZE_MAX) min_start = 0;

    const size_t span = max_n_kv > min_start ? (max_n_kv - min_start) : 0;
    const size_t per_split = (span + splits - 1) / splits;
    const size_t t_beg = min_start + split * per_split;
    const size_t t_end = min(max_n_kv, t_beg + per_split);

    const size_t h0 = kvh * q_per_kv;

    // Each warp owns G_PER_WARP Q heads (warp + w_idx*4) across all TILE_Q query rows.
    float qv[TILE_Q][G_PER_WARP][4];
    float acc[TILE_Q][G_PER_WARP][4];
    float m[TILE_Q][G_PER_WARP];
    float l[TILE_Q][G_PER_WARP];

    #pragma unroll
    for (int qi = 0; qi < TILE_Q; ++qi) {
        const size_t r = row_base + qi;
        #pragma unroll
        for (int gi = 0; gi < G_PER_WARP; ++gi) {
            const size_t g = warp + size_t(gi) * 4;
            if (r < rows && g < q_per_kv) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + (r * heads + h0 + g) * 128 + d0);
                qv[qi][gi][0] = q4.x * scale;
                qv[qi][gi][1] = q4.y * scale;
                qv[qi][gi][2] = q4.z * scale;
                qv[qi][gi][3] = q4.w * scale;
            } else {
                qv[qi][gi][0] = qv[qi][gi][1] = qv[qi][gi][2] = qv[qi][gi][3] = 0.0f;
            }
            acc[qi][gi][0] = acc[qi][gi][1] = acc[qi][gi][2] = acc[qi][gi][3] = 0.0f;
            m[qi][gi] = -INFINITY;
            l[qi][gi] = 0.0f;
        }
    }

    __shared__ __half smem_k[TILE_K][128];
    __shared__ __half smem_v[TILE_K][128];

    // Cooperative tiled loop: 128 threads load 32x128 halfs (32 halfs/thread) per tile!
    for (size_t k_base = t_beg; k_base < t_end; k_base += TILE_K) {
        const size_t tile_len = min(size_t(TILE_K), t_end - k_base);
        // 128 threads -> 4 threads per KV row? Better: 128 threads = 1 dim/thread, loop over tile_len?
        // Actually 32 threads load 1 KV row via float2 (4 halfs/thread): 4 rows per iteration x 8 iters = 32 rows!
        for (size_t row_off = warp; row_off < tile_len; row_off += 4) {
            const size_t t = k_base + row_off;
            const size_t slot = (window > 0) ? (t % cache_rows) : t;
            const size_t kv_off = (slot * kv_heads + kvh) * 128 + d0;
            *reinterpret_cast<uint2*>(&smem_k[row_off][d0]) = *reinterpret_cast<const uint2*>(k_cache + kv_off);
            *reinterpret_cast<uint2*>(&smem_v[row_off][d0]) = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        }
        __syncthreads();

        for (size_t j = 0; j < tile_len; ++j) {
            const size_t t = k_base + j;
            const __half2 kh0 = *reinterpret_cast<const __half2*>(&smem_k[j][d0]);
            const __half2 kh1 = *reinterpret_cast<const __half2*>(&smem_k[j][d0 + 2]);
            const float2 kf0 = __half22float2(kh0);
            const float2 kf1 = __half22float2(kh1);

            const __half2 vh0 = *reinterpret_cast<const __half2*>(&smem_v[j][d0]);
            const __half2 vh1 = *reinterpret_cast<const __half2*>(&smem_v[j][d0 + 2]);
            const float2 vf0 = __half22float2(vh0);
            const float2 vf1 = __half22float2(vh1);

            #pragma unroll
            for (int qi = 0; qi < TILE_Q; ++qi) {
                if (t < row_start[qi] || t >= row_n_kv[qi]) continue;
                #pragma unroll
                for (int gi = 0; gi < G_PER_WARP; ++gi) {
                    const size_t g = warp + size_t(gi) * 4;
                    if (g >= q_per_kv) continue;
                    float dot = fmaf(qv[qi][gi][0], kf0.x,
                                fmaf(qv[qi][gi][1], kf0.y,
                                fmaf(qv[qi][gi][2], kf1.x,
                                     qv[qi][gi][3] * kf1.y)));
                    #pragma unroll
                    for (unsigned off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor(dot, off, 32);
                    }
                    const float mn = fmaxf(m[qi][gi], dot);
                    const float alpha = (m[qi][gi] == -INFINITY) ? 0.0f : expf(m[qi][gi] - mn);
                    const float beta = expf(dot - mn);
                    acc[qi][gi][0] = fmaf(acc[qi][gi][0], alpha, vf0.x * beta);
                    acc[qi][gi][1] = fmaf(acc[qi][gi][1], alpha, vf0.y * beta);
                    acc[qi][gi][2] = fmaf(acc[qi][gi][2], alpha, vf1.x * beta);
                    acc[qi][gi][3] = fmaf(acc[qi][gi][3], alpha, vf1.y * beta);
                    l[qi][gi] = fmaf(l[qi][gi], alpha, beta);
                    m[qi][gi] = mn;
                }
            }
        }
        __syncthreads();
    }

    if (splits == 1) {
        #pragma unroll
        for (int qi = 0; qi < TILE_Q; ++qi) {
            const size_t r = row_base + qi;
            if (r >= rows) continue;
            #pragma unroll
            for (int gi = 0; gi < G_PER_WARP; ++gi) {
                const size_t g = warp + size_t(gi) * 4;
                if (g >= q_per_kv) continue;
                const size_t out_idx = (r * heads + h0 + g) * 128 + d0;
                const float inv_l = (l[qi][gi] > 0.0f) ? (1.0f / l[qi][gi]) : 0.0f;
                float4 ov = make_float4(
                    acc[qi][gi][0] * inv_l,
                    acc[qi][gi][1] * inv_l,
                    acc[qi][gi][2] * inv_l,
                    acc[qi][gi][3] * inv_l);
                if (gate) {
                    const float4 gv = *reinterpret_cast<const float4*>(gate + out_idx);
                    ov.x *= 1.0f / (1.0f + expf(-gv.x));
                    ov.y *= 1.0f / (1.0f + expf(-gv.y));
                    ov.z *= 1.0f / (1.0f + expf(-gv.z));
                    ov.w *= 1.0f / (1.0f + expf(-gv.w));
                }
                *reinterpret_cast<float4*>(out + out_idx) = ov;
            }
        }
    } else {
        #pragma unroll
        for (int qi = 0; qi < TILE_Q; ++qi) {
            const size_t r = row_base + qi;
            if (r >= rows) continue;
            #pragma unroll
            for (int gi = 0; gi < G_PER_WARP; ++gi) {
                const size_t g = warp + size_t(gi) * 4;
                if (g >= q_per_kv) continue;
                const size_t h = h0 + g;
                const size_t p_idx = ((r * heads + h) * splits + split);
                const float4 av = make_float4(acc[qi][gi][0], acc[qi][gi][1], acc[qi][gi][2], acc[qi][gi][3]);
                *reinterpret_cast<float4*>(partial_out + p_idx * 128 + d0) = av;
                if (lane == 0) {
                    partial_ml[p_idx * 2 + 0] = m[qi][gi];
                    partial_ml[p_idx * 2 + 1] = l[qi][gi];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) muse_gqa_reduce_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    const float* __restrict__ gate,
    size_t rows,
    size_t heads,
    size_t splits,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t h = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    if (row >= rows || h >= heads) return;

    const size_t base = (row * heads + h) * splits;
    float m = -INFINITY;
    for (size_t s = 0; s < splits; ++s) {
        m = fmaxf(m, partial_ml[(base + s) * 2 + 0]);
    }
    float acc = 0.0f;
    float l = 0.0f;
    for (size_t s = 0; s < splits; ++s) {
        const float ms = partial_ml[(base + s) * 2 + 0];
        const float ls = partial_ml[(base + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = expf(ms - m);
            acc = fmaf(partial_out[(base + s) * 128 + tid], w, acc);
            l += ls * w;
        }
    }
    const size_t out_idx = (row * heads + h) * 128 + tid;
    float val = (l > 0.0f) ? (acc / l) : 0.0f;
    if (gate) {
        const float gv = gate[out_idx];
        val *= 1.0f / (1.0f + expf(-gv));
    }
    out[out_idx] = val;
}

// -----------------------------------------------------------------------------
// 2b. Tiled BLAS-Flash-GQA helper kernels for prefill (head_dim == 128)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) muse_flash_pack_q_init_kernel(
    const float* __restrict__ q,
    size_t row_base,
    size_t cur_bq,
    size_t heads,
    size_t kv_heads,
    size_t q_per_kv,
    float scale,
    __half* __restrict__ q_h,
    float* __restrict__ o_acc,
    float* __restrict__ ml_buf) {
    SD_KERNEL_ACQUIRE;
    const size_t m = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    const size_t mq = cur_bq * q_per_kv;
    if (m >= mq || kvh >= kv_heads) return;
    const size_t qi = m / q_per_kv;
    const size_t g = m % q_per_kv;
    const size_t src = ((row_base + qi) * heads + kvh * q_per_kv + g) * 128 + tid;
    const size_t dst = (kvh * mq + m) * 128 + tid;
    q_h[dst] = __float2half_rn(q[src] * scale);
    o_acc[dst] = 0.0f;
    if (tid == 0) {
        const size_t idx = (kvh * mq + m) * 2;
        ml_buf[idx + 0] = -INFINITY;
        ml_buf[idx + 1] = 0.0f;
    }
}

__global__ void __launch_bounds__(32) muse_flash_gather_kv_kernel(
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    size_t cache_rows,
    size_t kv_heads,
    size_t window,
    size_t k_base,
    size_t tile_len,
    __half* __restrict__ k_t,
    __half* __restrict__ v_t) {
    SD_KERNEL_ACQUIRE;
    const size_t j = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const unsigned d0 = threadIdx.x * 4; // 32 lanes * 4 halfs = 128
    if (j >= tile_len || kvh >= kv_heads) return;
    const size_t t = k_base + j;
    const size_t slot = (window > 0) ? (t % cache_rows) : t;
    const size_t src = (slot * kv_heads + kvh) * 128 + d0;
    const size_t dst = (kvh * tile_len + j) * 128 + d0;
    *reinterpret_cast<uint2*>(k_t + dst) = *reinterpret_cast<const uint2*>(k_cache + src);
    *reinterpret_cast<uint2*>(v_t + dst) = *reinterpret_cast<const uint2*>(v_cache + src);
}

__global__ void __launch_bounds__(128) muse_flash_softmax_rescale_kernel(
    const float* __restrict__ s_buf,
    const int32_t* __restrict__ positions,
    size_t row_base,
    size_t q_per_kv,
    size_t window,
    size_t k_base,
    size_t tile_len,
    size_t ld_tile,
    size_t mq,
    float* __restrict__ ml_buf,
    __half* __restrict__ p_buf,
    float* __restrict__ o_acc) {
    SD_KERNEL_ACQUIRE;
    const size_t m = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    if (m >= mq) return;

    const size_t qi = m / q_per_kv;
    const int32_t pos_i = positions[row_base + qi];
    const size_t n_kv = pos_i >= 0 ? size_t(pos_i) + 1 : 0;
    const size_t start_pos = (window > 0 && n_kv > window) ? (n_kv - window) : 0;

    const size_t row_idx = kvh * mq + m;
    const float* s_row = s_buf + row_idx * ld_tile;
    __half* p_row = p_buf + row_idx * ld_tile;
    float* o_row = o_acc + row_idx * 128;

    float local_max = -INFINITY;
    for (size_t j = tid; j < tile_len; j += 128) {
        const size_t t = k_base + j;
        if (t >= start_pos && t < n_kv) {
            local_max = fmaxf(local_max, s_row[j]);
        }
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    }
    __shared__ float warp_red[4];
    if (lane == 0) warp_red[warp] = local_max;
    __syncthreads();
    const float tile_max = fmaxf(fmaxf(warp_red[0], warp_red[1]), fmaxf(warp_red[2], warp_red[3]));

    if (tile_max == -INFINITY) {
        for (size_t j = tid; j < ld_tile; j += 128) {
            p_row[j] = __float2half_rn(0.0f);
        }
        return;
    }

    const float m_old = ml_buf[row_idx * 2 + 0];
    const float l_old = ml_buf[row_idx * 2 + 1];
    const float m_new = fmaxf(m_old, tile_max);
    const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);

    float local_sum = 0.0f;
    for (size_t j = tid; j < ld_tile; j += 128) {
        float p = 0.0f;
        if (j < tile_len) {
            const size_t t = k_base + j;
            if (t >= start_pos && t < n_kv) {
                p = expf(s_row[j] - m_new);
            }
        }
        p_row[j] = __float2half_rn(p);
        local_sum += p;
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor(local_sum, off, 32);
    }
    __syncthreads();
    if (lane == 0) warp_red[warp] = local_sum;
    __syncthreads();
    if (tid == 0) {
        const float sum_p = warp_red[0] + warp_red[1] + warp_red[2] + warp_red[3];
        ml_buf[row_idx * 2 + 0] = m_new;
        ml_buf[row_idx * 2 + 1] = fmaf(l_old, alpha, sum_p);
    }
    o_row[tid] = (m_old == -INFINITY) ? 0.0f : (o_row[tid] * alpha);
}

__global__ void __launch_bounds__(128) muse_flash_finalize_kernel(
    const float* __restrict__ o_acc,
    const float* __restrict__ ml_buf,
    const float* __restrict__ gate,
    size_t row_base,
    size_t heads,
    size_t q_per_kv,
    size_t mq,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t m = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    if (m >= mq) return;
    const size_t row_idx = kvh * mq + m;
    const float l = ml_buf[row_idx * 2 + 1];
    float v = (l > 0.0f) ? (o_acc[row_idx * 128 + tid] / l) : 0.0f;
    const size_t qi = m / q_per_kv;
    const size_t g = m % q_per_kv;
    const size_t out_idx = ((row_base + qi) * heads + kvh * q_per_kv + g) * 128 + tid;
    if (gate) {
        v *= 1.0f / (1.0f + expf(-gate[out_idx]));
    }
    out[out_idx] = v;
}

// -----------------------------------------------------------------------------
// 3. Logit scale + tanh softcap: x = softcap * tanh((x * scale) / softcap)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) muse_logit_softcap_kernel(
    float* __restrict__ logits,
    size_t count,
    float scale,
    float softcap) {
    SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = logits[i] * scale;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    logits[i] = v;
}

// -----------------------------------------------------------------------------
// 4. DFlash2 2-tap grouped dynamic causal convolution (stage 0 overwrite / stage 1 add)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) muse_dflash_conv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base_kernel,
    size_t rows,
    size_t width,
    size_t group_size,
    int stage,
    int accumulate,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (t >= rows || c >= width) return;
    const size_t groups = width / group_size;
    const size_t g = c / group_size;
    const size_t base_stage = size_t(stage) * 2 * width;
    const size_t dyn_stage = (t * 2 + size_t(stage)) * 2 * groups;
    const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
    float val = w0 * x[t * width + c];
    if (t > 0) {
        const float w1 = base_kernel[base_stage + width + c] + dyn[dyn_stage + groups + g];
        val = fmaf(w1, x[(t - 1) * width + c], val);
    }
    if (accumulate) {
        out[t * width + c] += val;
    } else {
        out[t * width + c] = val;
    }
}

// -----------------------------------------------------------------------------
// 5. DFlash2 sliding-window GQA over FP16 target ring + ephemeral noise block
//    head_dim == 128, blockDim.x == 128 (4 warps x 32 lanes x 4 dims), Q_PER_KV <= 8.
//    ZERO inner-loop __syncthreads() (warp-only reductions + 128-bit tiled shared loads)!
// -----------------------------------------------------------------------------
template <int G_PER_WARP>
__global__ void __launch_bounds__(128) muse_dflash_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_block,
    const float* __restrict__ v_block,
    const __half* __restrict__ k_ring,
    const __half* __restrict__ v_ring,
    const uint64_t* __restrict__ params,
    size_t window,
    size_t rows,
    size_t heads,
    size_t kv_heads,
    size_t q_per_kv,
    float scale,
    int causal,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    constexpr int TILE_K = 32;
    const size_t kvh = blockIdx.x;
    const size_t row = blockIdx.y;
    if (row >= rows || kvh >= kv_heads) return;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned d0 = lane * 4;

    const size_t start_pos = size_t(params[0]);
    const size_t ring_begin = size_t(params[1]);
    const size_t ring_end = size_t(params[2]);
    const size_t q_pos = start_pos + row;

    const size_t min_k = q_pos >= window ? (q_pos - window + 1) : 0;
    const size_t max_k = causal ? (q_pos + 1) : (q_pos + window);
    const size_t valid_begin = ring_begin > min_k ? ring_begin : min_k;
    const size_t valid_end = ring_end < max_k ? ring_end : max_k;

    const size_t h0 = kvh * q_per_kv;
    float qv[G_PER_WARP][4];
    float acc[G_PER_WARP][4];
    float m[G_PER_WARP];
    float l[G_PER_WARP];
    #pragma unroll
    for (int gi = 0; gi < G_PER_WARP; ++gi) {
        const size_t g = warp + size_t(gi) * 4;
        if (g < q_per_kv) {
            const float4 q4 = *reinterpret_cast<const float4*>(q + (row * heads + h0 + g) * 128 + d0);
            qv[gi][0] = q4.x * scale;
            qv[gi][1] = q4.y * scale;
            qv[gi][2] = q4.z * scale;
            qv[gi][3] = q4.w * scale;
        } else {
            qv[gi][0] = qv[gi][1] = qv[gi][2] = qv[gi][3] = 0.0f;
        }
        acc[gi][0] = acc[gi][1] = acc[gi][2] = acc[gi][3] = 0.0f;
        m[gi] = -INFINITY;
        l[gi] = 0.0f;
    }

    __shared__ __half smem_k[TILE_K][128];
    __shared__ __half smem_v[TILE_K][128];

    // 1. Committed target FP16 KV ring (tiled)
    for (size_t k_base = valid_begin; k_base < valid_end; k_base += TILE_K) {
        const size_t tile_len = min(size_t(TILE_K), valid_end - k_base);
        for (size_t row_off = warp; row_off < tile_len; row_off += 4) {
            const size_t slot = (k_base + row_off) % window;
            const size_t off = (slot * kv_heads + kvh) * 128 + d0;
            *reinterpret_cast<uint2*>(&smem_k[row_off][d0]) = *reinterpret_cast<const uint2*>(k_ring + off);
            *reinterpret_cast<uint2*>(&smem_v[row_off][d0]) = *reinterpret_cast<const uint2*>(v_ring + off);
        }
        __syncthreads();

        for (size_t j = 0; j < tile_len; ++j) {
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&smem_k[j][d0]));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&smem_k[j][d0 + 2]));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&smem_v[j][d0]));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&smem_v[j][d0 + 2]));

            #pragma unroll
            for (int gi = 0; gi < G_PER_WARP; ++gi) {
                const size_t g = warp + size_t(gi) * 4;
                if (g >= q_per_kv) continue;
                float dot = fmaf(qv[gi][0], kf0.x, fmaf(qv[gi][1], kf0.y, fmaf(qv[gi][2], kf1.x, qv[gi][3] * kf1.y)));
                #pragma unroll
                for (unsigned off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
                const float mn = fmaxf(m[gi], dot);
                const float alpha = (m[gi] == -INFINITY) ? 0.0f : expf(m[gi] - mn);
                const float beta = expf(dot - mn);
                acc[gi][0] = fmaf(acc[gi][0], alpha, vf0.x * beta);
                acc[gi][1] = fmaf(acc[gi][1], alpha, vf0.y * beta);
                acc[gi][2] = fmaf(acc[gi][2], alpha, vf1.x * beta);
                acc[gi][3] = fmaf(acc[gi][3], alpha, vf1.y * beta);
                l[gi] = fmaf(l[gi], alpha, beta);
                m[gi] = mn;
            }
        }
        __syncthreads();
    }

    // 2. Ephemeral noise-block K/V (rows <= 16)
    const size_t noise_end = causal ? (row + 1) : rows;
    for (size_t nr = 0; nr < noise_end; ++nr) {
        const size_t off = (nr * kv_heads + kvh) * 128 + d0;
        const float4 kf = *reinterpret_cast<const float4*>(k_block + off);
        const float4 vf = *reinterpret_cast<const float4*>(v_block + off);

        #pragma unroll
        for (int gi = 0; gi < G_PER_WARP; ++gi) {
            const size_t g = warp + size_t(gi) * 4;
            if (g >= q_per_kv) continue;
            float dot = fmaf(qv[gi][0], kf.x, fmaf(qv[gi][1], kf.y, fmaf(qv[gi][2], kf.z, qv[gi][3] * kf.w)));
            #pragma unroll
            for (unsigned sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor(dot, sh, 32);
            const float mn = fmaxf(m[gi], dot);
            const float alpha = (m[gi] == -INFINITY) ? 0.0f : expf(m[gi] - mn);
            const float beta = expf(dot - mn);
            acc[gi][0] = fmaf(acc[gi][0], alpha, vf.x * beta);
            acc[gi][1] = fmaf(acc[gi][1], alpha, vf.y * beta);
            acc[gi][2] = fmaf(acc[gi][2], alpha, vf.z * beta);
            acc[gi][3] = fmaf(acc[gi][3], alpha, vf.w * beta);
            l[gi] = fmaf(l[gi], alpha, beta);
            m[gi] = mn;
        }
    }

    #pragma unroll
    for (int gi = 0; gi < G_PER_WARP; ++gi) {
        const size_t g = warp + size_t(gi) * 4;
        if (g >= q_per_kv) continue;
        const float inv_l = (l[gi] > 0.0f) ? (1.0f / l[gi]) : 0.0f;
        const float4 ov = make_float4(acc[gi][0] * inv_l, acc[gi][1] * inv_l, acc[gi][2] * inv_l, acc[gi][3] * inv_l);
        *reinterpret_cast<float4*>(out + (row * heads + h0 + g) * 128 + d0) = ov;
    }
}

// -----------------------------------------------------------------------------
// 6. Fast GPU Top-K per row (k <= 64) for DFlash2 candidate extraction (12.1 MB -> 7.6 KB readback!)
//    Stage 1: `tiles` blocks per row (256 threads/block), each selects exact top-k of its chunk
//             using repeated block-argmax (k <= 64 over local thread maxima — exact, zero collisions).
//    Stage 2: 1 block per row merges `tiles * k` candidates into final sorted top-k.
// -----------------------------------------------------------------------------
constexpr int MUSE_TOPK_TILES = 16;

__global__ void __launch_bounds__(256) muse_topk_stage1_kernel(
    const float* __restrict__ logits,
    size_t rows,
    size_t cols,
    size_t k,
    uint32_t col_offset,
    float* __restrict__ tmp_vals,
    uint32_t* __restrict__ tmp_ids) {
    SD_KERNEL_ACQUIRE;
    const size_t tile = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned tid = threadIdx.x;
    if (row >= rows || tile >= MUSE_TOPK_TILES) return;

    const size_t per_tile = (cols + MUSE_TOPK_TILES - 1) / MUSE_TOPK_TILES;
    const size_t c_beg = tile * per_tile;
    const size_t c_end = min(cols, c_beg + per_tile);
    const float* src = logits + row * cols;

    // Each thread tracks its own local best candidate; after extracting the global winner,
    // only the single winning thread rescans its stride (~25 elements) to find its next best!
    float best_v = -INFINITY;
    uint32_t best_c = UINT32_MAX;
    for (size_t c = c_beg + tid; c < c_end; c += 256) {
        const float v = src[c];
        if (v > best_v) {
            best_v = v;
            best_c = uint32_t(c);
        }
    }

    __shared__ float s_val[256];
    __shared__ uint32_t s_col[256];
    __shared__ uint32_t s_win_tid;
    __shared__ uint32_t s_picked[64];

    const size_t out_base = (row * MUSE_TOPK_TILES + tile) * k;

    for (size_t iter = 0; iter < k; ++iter) {
        s_val[tid] = best_v;
        s_col[tid] = best_c;
        __syncthreads();

        for (unsigned stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ov = s_val[tid + stride];
                const uint32_t oc = s_col[tid + stride];
                if (ov > s_val[tid] || (ov == s_val[tid] && oc < s_col[tid])) {
                    s_val[tid] = ov;
                    s_col[tid] = oc;
                }
            }
            __syncthreads();
        }

        const float win_v = s_val[0];
        const uint32_t win_c = s_col[0];
        if (tid == 0) {
            tmp_vals[out_base + iter] = win_v;
            tmp_ids[out_base + iter] = (win_c == UINT32_MAX) ? UINT32_MAX : (col_offset + win_c);
            s_picked[iter] = win_c;
            s_win_tid = (win_c == UINT32_MAX) ? 256u : ((win_c - uint32_t(c_beg)) & 255u);
        }
        __syncthreads();

        if (tid == s_win_tid) {
            float nv = -INFINITY;
            uint32_t nc = UINT32_MAX;
            for (size_t c = c_beg + tid; c < c_end; c += 256) {
                const float v = src[c];
                if (v < nv) continue;
                bool used = false;
                for (size_t p = 0; p <= iter; ++p) {
                    if (s_picked[p] == uint32_t(c)) { used = true; break; }
                }
                if (!used && (v > nv || (v == nv && uint32_t(c) < nc))) {
                    nv = v;
                    nc = uint32_t(c);
                }
            }
            best_v = nv;
            best_c = nc;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) muse_topk_stage2_kernel(
    const float* __restrict__ tmp_vals,
    const uint32_t* __restrict__ tmp_ids,
    size_t rows,
    size_t k,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_ids) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    if (row >= rows) return;

    const size_t n_cand = MUSE_TOPK_TILES * k; // <= 1024
    const float* cv = tmp_vals + row * n_cand;
    const uint32_t* ci = tmp_ids + row * n_cand;

    __shared__ float vals[1024];
    __shared__ uint32_t ids[1024];
    for (size_t i = tid; i < n_cand; i += 256) {
        vals[i] = cv[i];
        ids[i] = ci[i];
    }
    __syncthreads();

    __shared__ float r_val[256];
    __shared__ uint32_t r_pos[256];

    const size_t out_base = row * k;
    for (size_t iter = 0; iter < k; ++iter) {
        float bv = -INFINITY;
        uint32_t bp = UINT32_MAX;
        for (size_t i = tid; i < n_cand; i += 256) {
            const float v = vals[i];
            const uint32_t id = ids[i];
            if (id != UINT32_MAX && (v > bv || (v == bv && (bp == UINT32_MAX || id < ids[bp])))) {
                bv = v;
                bp = uint32_t(i);
            }
        }
        r_val[tid] = bv;
        r_pos[tid] = bp;
        __syncthreads();

        for (unsigned stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ov = r_val[tid + stride];
                const uint32_t op = r_pos[tid + stride];
                const uint32_t ap = r_pos[tid];
                if (op != UINT32_MAX && (ap == UINT32_MAX || ov > r_val[tid] || (ov == r_val[tid] && ids[op] < ids[ap]))) {
                    r_val[tid] = ov;
                    r_pos[tid] = op;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            const uint32_t wp = r_pos[0];
            if (wp != UINT32_MAX) {
                out_vals[out_base + iter] = vals[wp];
                out_ids[out_base + iter] = ids[wp];
                vals[wp] = -INFINITY;
                ids[wp] = UINT32_MAX;
            } else {
                out_vals[out_base + iter] = -INFINITY;
                out_ids[out_base + iter] = UINT32_MAX;
            }
        }
        __syncthreads();
    }
}

} // namespace
} // namespace sdgpu

using namespace sdgpu;

extern "C" {

int sd_op_muse_kv_append(void* handle, const float* k, const float* v, const int32_t* positions,
                         uint64_t rows, uint64_t kv_heads, uint64_t head_dim,
                         void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring) {
    try {
        auto& d = device(handle);
        if (!rows || !kv_heads || !head_dim) return 0;
        const uint64_t kv_dim = kv_heads * head_dim;
        op_span(d, k, checked_floats({rows, kv_dim}), "muse_kv_append k");
        op_span(d, v, checked_floats({rows, kv_dim}), "muse_kv_append v");
        op_span(d, positions, checked_floats({rows}), "muse_kv_append positions");
        op_span(d, k_cache, checked_product({cache_rows, kv_dim, uint64_t(2)}), "muse_kv_append k_cache");
        op_span(d, v_cache, checked_product({cache_rows, kv_dim, uint64_t(2)}), "muse_kv_append v_cache");
        const dim3 grid(checked_blocks(size_t(kv_dim)), checked_dim(rows));
        muse_kv_append_kernel<<<grid, 256, 0, d.stream>>>(
            k, v, positions, size_t(rows), size_t(kv_dim),
            static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
            size_t(cache_rows), is_ring);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_qk_norm_rope_kv(void* handle, float* q, const float* k, const float* v,
                               const float* q_norm_w, const float* k_norm_w,
                               const int32_t* positions, const float* rope_freqs,
                               uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                               float eps, int apply_rope,
                               void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring) {
    try {
        auto& d = device(handle);
        if (!rows || !q_heads || !kv_heads) return 0;
        if (head_dim != 128) throw std::runtime_error("muse_qk_norm_rope_kv requires head_dim == 128");
        const uint64_t kv_dim = kv_heads * head_dim;
        op_span(d, q, checked_floats({rows, q_heads, head_dim}), "muse_qk_norm_rope_kv q");
        op_span(d, k, checked_floats({rows, kv_dim}), "muse_qk_norm_rope_kv k");
        op_span(d, v, checked_floats({rows, kv_dim}), "muse_qk_norm_rope_kv v");
        op_span(d, q_norm_w, checked_floats({head_dim}), "muse_qk_norm_rope_kv q_norm_w");
        op_span(d, k_norm_w, checked_floats({head_dim}), "muse_qk_norm_rope_kv k_norm_w");
        op_span(d, positions, checked_floats({rows}), "muse_qk_norm_rope_kv positions");
        if (apply_rope) op_span(d, rope_freqs, checked_floats({head_dim / 2}), "muse_qk_norm_rope_kv rope_freqs");
        op_span(d, k_cache, checked_product({cache_rows, kv_dim, uint64_t(2)}), "muse_qk_norm_rope_kv k_cache");
        op_span(d, v_cache, checked_product({cache_rows, kv_dim, uint64_t(2)}), "muse_qk_norm_rope_kv v_cache");
        const dim3 grid(checked_dim(q_heads + kv_heads), checked_dim(rows));
        muse_qk_norm_rope_kv_kernel<<<grid, 128, 0, d.stream>>>(
            q, k, v, q_norm_w, k_norm_w, positions, rope_freqs,
            size_t(rows), size_t(q_heads), size_t(kv_heads), eps, apply_rope,
            static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
            size_t(cache_rows), is_ring);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_post_add_pre_norm(void* handle, const float* sub_out, const float* post_w, float post_eps,
                                 float* x, const float* pre_w, float pre_eps, float* out_normed,
                                 uint64_t rows, uint64_t width) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        op_span(d, sub_out, checked_floats({rows, width}), "muse_post_add_pre_norm sub_out");
        op_span(d, post_w, checked_floats({width}), "muse_post_add_pre_norm post_w");
        op_span(d, x, checked_floats({rows, width}), "muse_post_add_pre_norm x");
        if (pre_w && out_normed) {
            op_span(d, pre_w, checked_floats({width}), "muse_post_add_pre_norm pre_w");
            op_span(d, out_normed, checked_floats({rows, width}), "muse_post_add_pre_norm out_normed");
        }
        muse_post_add_pre_norm_kernel<<<checked_dim(rows), 256, 0, d.stream>>>(
            sub_out, post_w, post_eps, x, pre_w, pre_eps, out_normed, size_t(rows), size_t(width));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_tap_copy(void* handle, const float* x, float* tap,
                        uint64_t rows, uint64_t width, uint64_t t_cnt, uint64_t slot) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        if (!t_cnt || slot >= t_cnt) throw std::runtime_error("muse_tap_copy: invalid slot");
        op_span(d, x, checked_floats({rows, width}), "muse_tap_copy x");
        op_span(d, tap, checked_floats({rows, t_cnt, width}), "muse_tap_copy tap");
        const dim3 grid(checked_blocks(size_t(width)), checked_dim(rows));
        muse_tap_copy_kernel<<<grid, 256, 0, d.stream>>>(
            x, tap, size_t(rows), size_t(width), size_t(t_cnt), size_t(slot));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

static int muse_gqa_attention_impl(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                   uint64_t cache_rows, const int32_t* positions, int64_t pos0_hint, uint64_t window,
                                   const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                   uint64_t head_dim, float scale, float* scratch, uint64_t scratch_bytes,
                                   float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !heads || !kv_heads) return 0;
        if (head_dim != 128) throw std::runtime_error("muse_gqa_attention requires head_dim == 128");
        if (heads % kv_heads != 0) throw std::runtime_error("muse_gqa_attention heads must divide kv_heads");
        const uint64_t q_per_kv = heads / kv_heads;
        if (q_per_kv > 16) throw std::runtime_error("muse_gqa_attention supports q_per_kv <= 16");
        const uint64_t kv_dim = kv_heads * head_dim;
        op_span(d, q, checked_floats({rows, heads, head_dim}), "muse_gqa_attention q");
        op_span(d, k_cache, checked_product({cache_rows, kv_dim, uint64_t(2)}), "muse_gqa_attention k_cache");
        op_span(d, v_cache, checked_product({cache_rows, kv_dim, uint64_t(2)}), "muse_gqa_attention v_cache");
        op_span(d, positions, checked_floats({rows}), "muse_gqa_attention positions");
        if (gate) op_span(d, gate, checked_floats({rows, heads, head_dim}), "muse_gqa_attention gate");
        op_span(d, out, checked_floats({rows, heads, head_dim}), "muse_gqa_attention out");

        size_t splits = 1;
        if (rows <= 16 && scratch) {
            const size_t cand = 16;
            const size_t need = checked_floats({rows, heads, uint64_t(cand), head_dim + 2});
            if (scratch_bytes >= need) splits = cand;
        }
        float* partial_out = splits > 1 ? scratch : nullptr;
        float* partial_ml = splits > 1 ? (scratch + rows * heads * splits * head_dim) : nullptr;
        if (splits > 1) {
            op_span(d, scratch, checked_floats({rows, heads, uint64_t(splits), head_dim + 2}), "muse_gqa_attention scratch");
        }

        // Prefill fast path (rows >= 16, outside graph capture): tiled online-softmax Flash-GQA
        // using FP16xFP16->FP32 hipblasGemmStridedBatchedEx (RDNA4 WMMA / CUDA Tensor Cores).
        // Pick the largest (B_q, TILE_K) that fits inside scratch_bytes to maximize WMMA saturation
        // and cut host launch overhead by up to 4x on 16K-71K contexts!
        if (!d.op_recording && d.blas && rows >= 16 && scratch) {
            auto a256 = [](size_t v) { return (v + 255) & ~size_t(255); };
            size_t bq_chosen = 0, tk_chosen = 0;
            size_t off_kt = 0, off_vt = 0, off_s = 0, off_p = 0, off_o = 0, off_ml = 0, total_need = 0;
            const std::pair<size_t, size_t> configs[] = {
                {512, 1024},
                {256, 1024},
                {256, 512},
                {128, 512},
                {64, 512},
            };
            for (const auto& cfg : configs) {
                const size_t bq = std::min<size_t>(cfg.first, size_t(rows));
                const size_t tk = cfg.second;
                const size_t mq = bq * size_t(q_per_kv);
                const size_t sz_qh = a256(size_t(kv_heads) * mq * 128 * sizeof(__half));
                const size_t sz_kt = a256(size_t(kv_heads) * tk * 128 * sizeof(__half));
                const size_t sz_vt = a256(size_t(kv_heads) * tk * 128 * sizeof(__half));
                const size_t sz_s = a256(size_t(kv_heads) * mq * tk * sizeof(float));
                const size_t sz_p = a256(size_t(kv_heads) * mq * tk * sizeof(__half));
                const size_t sz_o = a256(size_t(kv_heads) * mq * 128 * sizeof(float));
                const size_t sz_ml = a256(size_t(kv_heads) * mq * 2 * sizeof(float));
                const size_t need = sz_qh + sz_kt + sz_vt + sz_s + sz_p + sz_o + sz_ml;
                if (need <= size_t(scratch_bytes)) {
                    bq_chosen = bq;
                    tk_chosen = tk;
                    off_kt = sz_qh;
                    off_vt = off_kt + sz_kt;
                    off_s = off_vt + sz_vt;
                    off_p = off_s + sz_s;
                    off_o = off_p + sz_p;
                    off_ml = off_o + sz_o;
                    total_need = need;
                    break;
                }
            }
            if (bq_chosen > 0) {
                op_span(d, scratch, total_need, "muse_gqa_attention blas scratch");
                const size_t n_rows = size_t(rows);
                std::vector<int32_t> h_pos(n_rows);
                if (pos0_hint >= 0) {
                    // Sequential host-known positions [pos0, pos0 + rows): ZERO hipMemcpyAsync / hipStreamSynchronize,
                    // keeping multi-GPU prefill 100% asynchronous across all layers!
                    for (size_t i = 0; i < n_rows; ++i) {
                        h_pos[i] = int32_t(pos0_hint + int64_t(i));
                    }
                } else {
                    check(hipMemcpyAsync(h_pos.data(), positions, n_rows * sizeof(int32_t), hipMemcpyDeviceToHost, d.stream));
                    check(hipStreamSynchronize(d.stream));
                }

                uint8_t* base = reinterpret_cast<uint8_t*>(scratch);
                __half* q_h = reinterpret_cast<__half*>(base);
                __half* k_t = reinterpret_cast<__half*>(base + off_kt);
                __half* v_t = reinterpret_cast<__half*>(base + off_vt);
                float* s_buf = reinterpret_cast<float*>(base + off_s);
                __half* p_buf = reinterpret_cast<__half*>(base + off_p);
                float* o_acc = reinterpret_cast<float*>(base + off_o);
                float* ml_buf = reinterpret_cast<float*>(base + off_ml);
                const float alpha_one = 1.0f, beta_zero = 0.0f, beta_one = 1.0f;

                for (size_t row_base = 0; row_base < size_t(rows); row_base += bq_chosen) {
                    const size_t cur_bq = std::min<size_t>(bq_chosen, size_t(rows) - row_base);
                    const size_t mq = cur_bq * size_t(q_per_kv);
                    size_t min_start = SIZE_MAX;
                    size_t max_n_kv = 0;
                    for (size_t qi = 0; qi < cur_bq; ++qi) {
                        const int32_t pi = h_pos[row_base + qi];
                        const size_t nk = pi >= 0 ? size_t(pi) + 1 : 0;
                        const size_t sp = (window > 0 && nk > size_t(window)) ? (nk - size_t(window)) : 0;
                        if (sp < min_start) min_start = sp;
                        if (nk > max_n_kv) max_n_kv = nk;
                    }
                    if (min_start == SIZE_MAX) min_start = 0;

                    // Pack scaled FP16 Q chunk [kv_heads, mq, 128] and init ml = (-INF, 0).
                    const dim3 g_q(checked_dim(mq), checked_dim(kv_heads));
                    muse_flash_pack_q_init_kernel<<<g_q, 128, 0, d.stream>>>(
                        q, row_base, cur_bq, size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                        scale, q_h, o_acc, ml_buf);
                    check(hipGetLastError());

                    for (size_t k_base = min_start; k_base < max_n_kv; k_base += tk_chosen) {
                        const size_t tile_len = std::min<size_t>(tk_chosen, max_n_kv - k_base);
                        // 8-element (16-byte) aligned leading dimension for Tensor Core / WMMA GEMMs.
                        const size_t ld_tile = (tile_len + 7) & ~size_t(7);
                        // Gather contiguous FP16 K/V tile [kv_heads, tile_len, 128] (handling SWA ring wrap).
                        const dim3 g_kv(checked_dim(tile_len), checked_dim(kv_heads));
                        muse_flash_gather_kv_kernel<<<g_kv, 32, 0, d.stream>>>(
                            static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                            size_t(cache_rows), size_t(kv_heads), size_t(window), k_base, tile_len,
                            k_t, v_t);
                        check(hipGetLastError());

                        // S[kvh, mq, ld_tile] = q_h[kvh, mq, 128] * k_t[kvh, tile_len, 128]^T
                        blas_check(hipblasGemmStridedBatchedEx(
                            d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                            int(tile_len), int(mq), 128, &alpha_one,
                            k_t, HIP_R_16F, 128, (long long)(tile_len * 128),
                            q_h, HIP_R_16F, 128, (long long)(mq * 128),
                            &beta_zero,
                            s_buf, HIP_R_32F, int(ld_tile), (long long)(mq * ld_tile),
                            int(kv_heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                        // Causal + SWA mask, online softmax -> FP16 P, and rescale O_acc *= alpha.
                        muse_flash_softmax_rescale_kernel<<<g_q, 128, 0, d.stream>>>(
                            s_buf, positions, row_base, size_t(q_per_kv), size_t(window),
                            k_base, tile_len, ld_tile, mq, ml_buf, p_buf, o_acc);
                        check(hipGetLastError());

                        // O_acc[kvh, mq, 128] += P[kvh, mq, tile_len] * v_t[kvh, tile_len, 128]
                        blas_check(hipblasGemmStridedBatchedEx(
                            d.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                            128, int(mq), int(tile_len), &alpha_one,
                            v_t, HIP_R_16F, 128, (long long)(tile_len * 128),
                            p_buf, HIP_R_16F, int(ld_tile), (long long)(mq * ld_tile),
                            &beta_one,
                            o_acc, HIP_R_32F, 128, (long long)(mq * 128),
                            int(kv_heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                    }

                    // Normalize O_acc / l, apply optional sigmoid(gate), and scatter to out[row, head, 128].
                    muse_flash_finalize_kernel<<<g_q, 128, 0, d.stream>>>(
                        o_acc, ml_buf, gate, row_base, size_t(heads), size_t(q_per_kv), mq, out);
                    check(hipGetLastError());
                }
                return 0;
            }
        }

        // Always use TILE_Q = 1 for decode / verify (rows <= 16 or splits > 1) so every row uses
        // the exact same split-K boundaries and reduction order as single-row decode (greedy parity!).
        if (rows <= 16 || splits > 1) {
            const dim3 grid(checked_dim(splits), checked_dim(kv_heads), checked_dim(rows));
            if (q_per_kv <= 8) {
                muse_gqa_flash_kernel<1, 2><<<grid, 128, 0, d.stream>>>(
                    q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                    size_t(cache_rows), positions, size_t(window), gate,
                    size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                    scale, splits, partial_out, partial_ml, out);
            } else {
                muse_gqa_flash_kernel<1, 4><<<grid, 128, 0, d.stream>>>(
                    q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                    size_t(cache_rows), positions, size_t(window), gate,
                    size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                    scale, splits, partial_out, partial_ml, out);
            }
        } else {
            const dim3 grid(checked_dim(splits), checked_dim(kv_heads), checked_dim((rows + 1) / 2));
            if (q_per_kv <= 8) {
                muse_gqa_flash_kernel<2, 2><<<grid, 128, 0, d.stream>>>(
                    q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                    size_t(cache_rows), positions, size_t(window), gate,
                    size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                    scale, splits, partial_out, partial_ml, out);
            } else {
                muse_gqa_flash_kernel<2, 4><<<grid, 128, 0, d.stream>>>(
                    q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                    size_t(cache_rows), positions, size_t(window), gate,
                    size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                    scale, splits, partial_out, partial_ml, out);
            }
        }
        check(hipGetLastError());
        if (splits > 1) {
            const dim3 rgrid(checked_dim(heads), checked_dim(rows));
            muse_gqa_reduce_kernel<<<rgrid, 128, 0, d.stream>>>(
                partial_out, partial_ml, gate, size_t(rows), size_t(heads), splits, out);
            check(hipGetLastError());
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_gqa_attention(void* handle, const float* q, const void* k_cache, const void* v_cache,
                             uint64_t cache_rows, const int32_t* positions, uint64_t window,
                             const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                             uint64_t head_dim, float scale, float* scratch, uint64_t scratch_bytes,
                             float* out) {
    return muse_gqa_attention_impl(handle, q, k_cache, v_cache, cache_rows, positions, -1, window, gate,
                                   rows, heads, kv_heads, head_dim, scale, scratch, scratch_bytes, out);
}

int sd_op_muse_gqa_attention_prefill(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                     uint64_t cache_rows, const int32_t* positions, uint64_t pos0, uint64_t window,
                                     const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                     uint64_t head_dim, float scale, float* scratch, uint64_t scratch_bytes,
                                     float* out) {
    return muse_gqa_attention_impl(handle, q, k_cache, v_cache, cache_rows, positions, int64_t(pos0), window, gate,
                                   rows, heads, kv_heads, head_dim, scale, scratch, scratch_bytes, out);
}

int sd_op_muse_logit_softcap(void* handle, float* logits, uint64_t count, float scale, float softcap) {
    try {
        auto& d = device(handle);
        if (!count) return 0;
        op_span(d, logits, checked_floats({count}), "muse_logit_softcap logits");
        muse_logit_softcap_kernel<<<checked_blocks(size_t(count)), 256, 0, d.stream>>>(
            logits, size_t(count), scale, softcap);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dflash_conv(void* handle, const float* x, const float* dyn, const float* base_kernel,
                           uint64_t rows, uint64_t width, uint64_t group_size,
                           int stage, int accumulate, float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        if (!group_size || width % group_size != 0 || (stage != 0 && stage != 1))
            throw std::runtime_error("muse_dflash_conv: invalid shape or stage");
        const uint64_t groups = width / group_size;
        op_span(d, x, checked_floats({rows, width}), "muse_dflash_conv x");
        op_span(d, dyn, checked_floats({rows, uint64_t(4), groups}), "muse_dflash_conv dyn");
        op_span(d, base_kernel, checked_floats({uint64_t(4), width}), "muse_dflash_conv base_kernel");
        op_span(d, out, checked_floats({rows, width}), "muse_dflash_conv out");
        const dim3 grid(checked_blocks(size_t(width)), checked_dim(rows));
        muse_dflash_conv_kernel<<<grid, 256, 0, d.stream>>>(
            x, dyn, base_kernel, size_t(rows), size_t(width), size_t(group_size),
            stage, accumulate, out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dflash_attn(void* handle, const float* q, const float* k_block, const float* v_block,
                           const void* k_ring, const void* v_ring, const uint64_t* params,
                           uint64_t window, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                           uint64_t head_dim, float scale, int causal, float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !heads || !kv_heads) return 0;
        if (head_dim != 128 || !window || heads % kv_heads != 0)
            throw std::runtime_error("muse_dflash_attn: invalid attention shape");
        const uint64_t q_per_kv = heads / kv_heads;
        if (q_per_kv > 8) throw std::runtime_error("muse_dflash_attn: q_per_kv > 8");
        const uint64_t kv_dim = kv_heads * head_dim;
        op_span(d, q, checked_floats({rows, heads, head_dim}), "muse_dflash_attn q");
        op_span(d, k_block, checked_floats({rows, kv_dim}), "muse_dflash_attn k_block");
        op_span(d, v_block, checked_floats({rows, kv_dim}), "muse_dflash_attn v_block");
        op_span(d, k_ring, checked_product({window, kv_dim, uint64_t(2)}), "muse_dflash_attn k_ring");
        op_span(d, v_ring, checked_product({window, kv_dim, uint64_t(2)}), "muse_dflash_attn v_ring");
        op_span(d, params, 3 * sizeof(uint64_t), "muse_dflash_attn params");
        op_span(d, out, checked_floats({rows, heads, head_dim}), "muse_dflash_attn out");
        const dim3 grid(checked_dim(kv_heads), checked_dim(rows));
        if (q_per_kv <= 4) {
            muse_dflash_attn_kernel<1><<<grid, 128, 0, d.stream>>>(
                q, k_block, v_block,
                static_cast<const __half*>(k_ring), static_cast<const __half*>(v_ring),
                params, size_t(window), size_t(rows), size_t(heads), size_t(kv_heads),
                size_t(q_per_kv), scale, causal, out);
        } else {
            muse_dflash_attn_kernel<2><<<grid, 128, 0, d.stream>>>(
                q, k_block, v_block,
                static_cast<const __half*>(k_ring), static_cast<const __half*>(v_ring),
                params, size_t(window), size_t(rows), size_t(heads), size_t(kv_heads),
                size_t(q_per_kv), scale, causal, out);
        }
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_topk_rows(void* handle, const float* logits, uint64_t rows, uint64_t cols,
                         uint64_t k, uint32_t col_offset, float* scratch, uint64_t scratch_bytes,
                         float* out_vals, uint32_t* out_ids) {
    try {
        auto& d = device(handle);
        if (!rows || !cols || !k) return 0;
        if (k > 64) throw std::runtime_error("muse_topk_rows supports k <= 64");
        const uint64_t n_tmp = rows * uint64_t(MUSE_TOPK_TILES) * k;
        const uint64_t need_bytes = n_tmp * 8; // float vals + uint32 ids
        if (scratch_bytes < need_bytes) throw std::runtime_error("muse_topk_rows scratch too small");
        op_span(d, logits, checked_floats({rows, cols}), "muse_topk_rows logits");
        op_span(d, scratch, size_t(need_bytes), "muse_topk_rows scratch");
        op_span(d, out_vals, checked_floats({rows, k}), "muse_topk_rows out_vals");
        op_span(d, out_ids, checked_floats({rows, k}), "muse_topk_rows out_ids");
        float* tmp_vals = scratch;
        uint32_t* tmp_ids = reinterpret_cast<uint32_t*>(scratch + n_tmp);
        const dim3 g1(MUSE_TOPK_TILES, checked_dim(rows));
        muse_topk_stage1_kernel<<<g1, 256, 0, d.stream>>>(
            logits, size_t(rows), size_t(cols), size_t(k), col_offset, tmp_vals, tmp_ids);
        check(hipGetLastError());
        muse_topk_stage2_kernel<<<checked_dim(rows), 256, 0, d.stream>>>(
            tmp_vals, tmp_ids, size_t(rows), size_t(k), out_vals, out_ids);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dma_prefetch(void* handle, void* dst_vram, const void* src_host_state,
                            uint64_t bytes, uint32_t slot) {
    try {
        auto& d = device(handle);
        if (slot >= 2) throw std::runtime_error("muse_dma_prefetch slot must be 0 or 1");
        if (!bytes) return 0;
        op_span(d, dst_vram, size_t(bytes), "muse_dma_prefetch dst_vram");
        op_span(d, src_host_state, size_t(bytes), "muse_dma_prefetch src_host_state");
        if (!d.muse_dma_ready[slot]) check(hipEventCreateWithFlags(&d.muse_dma_ready[slot], hipEventDisableTiming));
        if (!d.muse_dma_free[slot]) check(hipEventCreateWithFlags(&d.muse_dma_free[slot], hipEventDisableTiming));
        if (d.muse_dma_free_recorded[slot]) {
            check(hipStreamWaitEvent(d.helper_stream, d.muse_dma_free[slot], 0));
        }
        const auto host_it = d.host_states.find(const_cast<void*>(src_host_state));
        if (host_it != d.host_states.end()) {
            check(hipMemcpyAsync(dst_vram, host_it->second, size_t(bytes), hipMemcpyHostToDevice, d.helper_stream));
        } else {
            check(hipMemcpyAsync(dst_vram, src_host_state, size_t(bytes), hipMemcpyDeviceToDevice, d.helper_stream));
        }
        check(hipEventRecord(d.muse_dma_ready[slot], d.helper_stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dma_wait(void* handle, uint32_t slot) {
    try {
        auto& d = device(handle);
        if (slot >= 2) throw std::runtime_error("muse_dma_wait slot must be 0 or 1");
        if (!d.muse_dma_ready[slot]) throw std::runtime_error("muse_dma_wait called before prefetch");
        check(hipStreamWaitEvent(d.stream, d.muse_dma_ready[slot], 0));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dma_release(void* handle, uint32_t slot) {
    try {
        auto& d = device(handle);
        if (slot >= 2) throw std::runtime_error("muse_dma_release slot must be 0 or 1");
        if (!d.muse_dma_free[slot]) check(hipEventCreateWithFlags(&d.muse_dma_free[slot], hipEventDisableTiming));
        check(hipEventRecord(d.muse_dma_free[slot], d.stream));
        d.muse_dma_free_recorded[slot] = true;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"

namespace sdgpu {

// -----------------------------------------------------------------------------
// 8. Muse-Glimmer 1.5 Vision Encoder (50-layer ViT, 2D RoPE, window/global attn)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) muse_vision_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    size_t width,
    float eps,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const float* xr = x + row * width;
    float* yr = out + row * width;
    __shared__ float smem[256];
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < width; c += 256) sum += xr[c];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const float mean = smem[0] / float(width);
    __syncthreads();
    float var = 0.0f;
    for (size_t c = threadIdx.x; c < width; c += 256) {
        const float d = xr[c] - mean;
        var += d * d;
    }
    smem[threadIdx.x] = var;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(smem[0] / float(width) + eps);
    for (size_t c = threadIdx.x; c < width; c += 256) {
        yr[c] = (xr[c] - mean) * inv * weight[c] + bias[c];
    }
}

__global__ void __launch_bounds__(256) muse_vision_bias_rope_qkv_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ pos_h,
    size_t rows,
    size_t heads,
    size_t head_dim,
    float theta,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out) {
    SD_KERNEL_ACQUIRE;
    const size_t pairs = head_dim / 2;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * heads * pairs) return;
    const size_t pair = idx % pairs;
    const size_t head = (idx / pairs) % heads;
    const size_t row = idx / (pairs * heads);
    const size_t width = heads * head_dim;
    const size_t in_col = head * head_dim + 2 * pair;
    const size_t in_at = row * width + in_col;
    const size_t out_at = (head * rows + row) * head_dim + 2 * pair;

    const size_t half_pairs = pairs / 2;
    const bool is_h = pair >= half_pairs;
    const size_t p_idx = is_h ? (pair - half_pairs) : pair;
    const double inv_freq = 1.0 / pow(double(theta), double(2 * p_idx) / double(head_dim / 2));
    const double angle = double(is_h ? pos_h[row] : pos_w[row]) * inv_freq;
    double ds, dc;
    sincos(angle, &ds, &dc);
    const float s = float(ds), c = float(dc);
    const float q_scale = rsqrtf(float(head_dim));

    const float qa = q[in_at] + bq[in_col];
    const float qb = q[in_at + 1] + bq[in_col + 1];
    q_out[out_at]     = __float2half((qa * c - qb * s) * q_scale);
    q_out[out_at + 1] = __float2half((qb * c + qa * s) * q_scale);

    const float ka = k[in_at] + bk[in_col];
    const float kb = k[in_at + 1] + bk[in_col + 1];
    k_out[out_at]     = __float2half(ka * c - kb * s);
    k_out[out_at + 1] = __float2half(kb * c + ka * s);

    v_out[out_at]     = __float2half(v[in_at] + bv[in_col]);
    v_out[out_at + 1] = __float2half(v[in_at + 1] + bv[in_col + 1]);
}

__global__ void __launch_bounds__(256) muse_vision_softmax_half_kernel(
    const float* __restrict__ scores,
    size_t total_rows,
    size_t cols,
    __half* __restrict__ probs) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= total_rows) return;
    const float* sr = scores + row * cols;
    __half* pr = probs + row * cols;
    __shared__ float smem[256];
    float m = -INFINITY;
    for (size_t c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, sr[c]);
    smem[threadIdx.x] = m;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    const float row_max = smem[0];
    __syncthreads();
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += 256) sum += expf(sr[c] - row_max);
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.0f / smem[0];
    for (size_t c = threadIdx.x; c < cols; c += 256) {
        pr[c] = __float2half(expf(sr[c] - row_max) * inv);
    }
}

__global__ void __launch_bounds__(256) muse_vision_transpose_out_kernel(
    const float* __restrict__ head_out,
    size_t heads,
    size_t m,
    size_t head_dim,
    size_t row_offset,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = heads * m * head_dim;
    if (idx >= total) return;
    const size_t d = idx % head_dim;
    const size_t r = (idx / head_dim) % m;
    const size_t h = idx / (m * head_dim);
    out[((row_offset + r) * heads + h) * head_dim + d] = head_out[idx];
}

__global__ void __launch_bounds__(256) muse_vision_bias_gelu_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    size_t rows,
    size_t width,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const float v = x[i] + (bias ? bias[i % width] : 0.0f);
    out[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
}

__global__ void __launch_bounds__(256) muse_vision_res_add_bias_kernel(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ bias,
    size_t rows,
    size_t width) {
    SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    x[i] += y[i] + (bias ? bias[i % width] : 0.0f);
}

__global__ void __launch_bounds__(256) muse_vision_pixel_shuffle_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ gather,
    size_t n_out,
    size_t width,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t out_width = width * 4;
    if (idx >= n_out * out_width) return;
    const size_t o = idx / out_width;
    const size_t rem = idx % out_width;
    const size_t c = rem >> 2;
    const size_t s = rem & 3u;
    const size_t src_row = size_t(gather[o * 4 + s]);
    out[idx] = x[src_row * width + c];
}

} // namespace sdgpu

extern "C" {

int sd_op_muse_vision_layer_norm(void* handle, const float* x, const float* weight, const float* bias,
                                 uint64_t rows, uint64_t width, float eps, float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        op_span(d, x, checked_floats({rows, width}), "muse_vision_ln x");
        op_span(d, weight, checked_floats({width}), "muse_vision_ln weight");
        op_span(d, bias, checked_floats({width}), "muse_vision_ln bias");
        op_span(d, out, checked_floats({rows, width}), "muse_vision_ln out");
        muse_vision_layer_norm_kernel<<<checked_dim(rows), 256, 0, d.stream>>>(
            x, weight, bias, size_t(width), eps, out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_vision_bias_rope_qkv(void* handle, const float* q, const float* k, const float* v,
                                    const float* bq, const float* bk, const float* bv,
                                    const int32_t* pos_w, const int32_t* pos_h,
                                    uint64_t rows, uint64_t heads, uint64_t head_dim, float theta,
                                    void* q_out, void* k_out, void* v_out) {
    try {
        auto& d = device(handle);
        if (!rows || !heads || !head_dim) return 0;
        if (head_dim % 4 != 0) throw std::runtime_error("muse_vision_bias_rope_qkv head_dim must be a multiple of 4");
        const size_t width = size_t(heads * head_dim);
        op_span(d, q, checked_floats({rows, uint64_t(width)}), "muse_vision q");
        op_span(d, k, checked_floats({rows, uint64_t(width)}), "muse_vision k");
        op_span(d, v, checked_floats({rows, uint64_t(width)}), "muse_vision v");
        op_span(d, bq, checked_floats({uint64_t(width)}), "muse_vision bq");
        op_span(d, bk, checked_floats({uint64_t(width)}), "muse_vision bk");
        op_span(d, bv, checked_floats({uint64_t(width)}), "muse_vision bv");
        op_span(d, pos_w, checked_floats({rows}), "muse_vision pos_w");
        op_span(d, pos_h, checked_floats({rows}), "muse_vision pos_h");
        const size_t half_bytes = checked_product({rows, heads, head_dim, 2});
        op_span(d, q_out, half_bytes, "muse_vision q_out");
        op_span(d, k_out, half_bytes, "muse_vision k_out");
        op_span(d, v_out, half_bytes, "muse_vision v_out");
        const size_t total = size_t(rows) * size_t(heads) * size_t(head_dim / 2);
        const unsigned grid = unsigned((total + 255) / 256);
        muse_vision_bias_rope_qkv_kernel<<<grid, 256, 0, d.stream>>>(
            q, k, v, bq, bk, bv, pos_w, pos_h, size_t(rows), size_t(heads), size_t(head_dim), theta,
            reinterpret_cast<__half*>(q_out), reinterpret_cast<__half*>(k_out), reinterpret_cast<__half*>(v_out));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_vision_attn(void* handle, const void* q, const void* k, const void* v,
                           const uint64_t* win_offsets, const uint64_t* win_lens, uint64_t n_windows,
                           uint64_t rows, uint64_t heads, uint64_t head_dim,
                           void* scratch, uint64_t scratch_bytes, float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !heads || !head_dim || !n_windows) return 0;
        if (!d.blas) throw std::runtime_error("muse_vision_attn requires BLAS handle");
        const size_t half_bytes = checked_product({rows, heads, head_dim, 2});
        op_span(d, q, half_bytes, "muse_vision_attn q");
        op_span(d, k, half_bytes, "muse_vision_attn k");
        op_span(d, v, half_bytes, "muse_vision_attn v");
        op_span(d, scratch, size_t(scratch_bytes), "muse_vision_attn scratch");
        op_span(d, out, checked_floats({rows, heads, head_dim}), "muse_vision_attn out");

        const auto* qh = reinterpret_cast<const __half*>(q);
        const auto* kh = reinterpret_cast<const __half*>(k);
        const auto* vh = reinterpret_cast<const __half*>(v);
        const size_t head_stride = size_t(rows) * size_t(head_dim);
        const float alpha = 1.0f, beta = 0.0f;

        for (uint64_t w = 0; w < n_windows; ++w) {
            const size_t off = size_t(win_offsets[w]);
            const size_t len = size_t(win_lens[w]);
            if (len == 0 || off + len > size_t(rows)) throw std::runtime_error("muse_vision_attn invalid window");
            const size_t per_q_scores = size_t(heads) * std::max(len, size_t(head_dim)) * 4;
            const size_t per_q_probs = size_t(heads) * len * 2;
            const size_t q_chunk = std::min(len, (size_t(scratch_bytes) - 256) / (per_q_scores + per_q_probs));
            if (q_chunk == 0) throw std::runtime_error("muse_vision_attn scratch too small");
            const size_t scores_bytes = ((size_t(heads) * q_chunk * std::max(len, size_t(head_dim)) * 4 + 255) / 256) * 256;
            float* scores = reinterpret_cast<float*>(scratch);
            __half* probs = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(scratch) + scores_bytes);

            for (size_t q0 = 0; q0 < len; q0 += q_chunk) {
                const size_t m = std::min(q_chunk, len - q0);
                // S[h, m, len] = Q[h, off+q0..+m, d] @ K[h, off..+len, d]^T
                blas_check(hipblasGemmStridedBatchedEx(
                    d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    int(len), int(m), int(head_dim), &alpha,
                    kh + off * size_t(head_dim), HIP_R_16F, int(head_dim), (long long)head_stride,
                    qh + (off + q0) * size_t(head_dim), HIP_R_16F, int(head_dim), (long long)head_stride,
                    &beta, scores, HIP_R_32F, int(len), (long long)(m * len),
                    int(heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                muse_vision_softmax_half_kernel<<<checked_dim(size_t(heads) * m), 256, 0, d.stream>>>(
                    scores, size_t(heads) * m, len, probs);
                check(hipGetLastError());

                // O_tmp[h, m, d] = P[h, m, len] @ V[h, off..+len, d] (reuse `scores` buffer!)
                blas_check(hipblasGemmStridedBatchedEx(
                    d.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                    int(head_dim), int(m), int(len), &alpha,
                    vh + off * size_t(head_dim), HIP_R_16F, int(head_dim), (long long)head_stride,
                    probs, HIP_R_16F, int(len), (long long)(m * len),
                    &beta, scores, HIP_R_32F, int(head_dim), (long long)(m * size_t(head_dim)),
                    int(heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                const size_t total = size_t(heads) * m * size_t(head_dim);
                muse_vision_transpose_out_kernel<<<unsigned((total + 255) / 256), 256, 0, d.stream>>>(
                    scores, size_t(heads), m, size_t(head_dim), off + q0, out);
                check(hipGetLastError());
            }
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_vision_bias_gelu(void* handle, const float* x, const float* bias,
                                uint64_t rows, uint64_t width, float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        const size_t bytes = checked_floats({rows, width});
        op_span(d, x, bytes, "muse_vision_bias_gelu x");
        if (bias) op_span(d, bias, checked_floats({width}), "muse_vision_bias_gelu bias");
        op_span(d, out, bytes, "muse_vision_bias_gelu out");
        const size_t total = size_t(rows) * size_t(width);
        muse_vision_bias_gelu_kernel<<<unsigned((total + 255) / 256), 256, 0, d.stream>>>(
            x, bias, size_t(rows), size_t(width), out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_vision_res_add_bias(void* handle, float* x, const float* y, const float* bias,
                                   uint64_t rows, uint64_t width) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        const size_t bytes = checked_floats({rows, width});
        op_span(d, x, bytes, "muse_vision_res_add_bias x");
        op_span(d, y, bytes, "muse_vision_res_add_bias y");
        if (bias) op_span(d, bias, checked_floats({width}), "muse_vision_res_add_bias bias");
        const size_t total = size_t(rows) * size_t(width);
        muse_vision_res_add_bias_kernel<<<unsigned((total + 255) / 256), 256, 0, d.stream>>>(
            x, y, bias, size_t(rows), size_t(width));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_vision_pixel_shuffle(void* handle, const float* x, const int32_t* gather,
                                    uint64_t n_out, uint64_t width, float* out) {
    try {
        auto& d = device(handle);
        if (!n_out || !width) return 0;
        op_span(d, x, checked_floats({n_out * 4, width}), "muse_vision_pixel_shuffle x");
        op_span(d, gather, checked_floats({n_out * 4}), "muse_vision_pixel_shuffle gather");
        op_span(d, out, checked_floats({n_out, width * 4}), "muse_vision_pixel_shuffle out");
        const size_t total = size_t(n_out) * size_t(width) * 4;
        muse_vision_pixel_shuffle_kernel<<<unsigned((total + 255) / 256), 256, 0, d.stream>>>(
            x, gather, size_t(n_out), size_t(width), out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"
