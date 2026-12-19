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
// 2. Shared-KV FP16 GQA attention (SWA ring or Full causal) with fused sigmoid gate
//    head_dim == 128, blockDim.x == 128 (4 warps of 32 lanes), Q_PER_KV <= 16.
//    Each block serves one (split, kv_head, row), reading K/V ONCE across all
//    q_per_kv query heads sharing that KV head (16x KV bandwidth reduction!).
// -----------------------------------------------------------------------------
template <int MAX_G>
__global__ void __launch_bounds__(128) muse_gqa_shared_kv_kernel(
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
    const size_t split = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const size_t row = blockIdx.z;
    if (row >= rows || kvh >= kv_heads || split >= splits) return;

    const unsigned tid = threadIdx.x; // 0..127 (head_dim == 128)
    const unsigned warp = tid >> 5;   // 0..3
    const unsigned lane = tid & 31u;  // 0..31

    const int32_t pos_i = positions[row];
    const size_t n_kv = pos_i >= 0 ? size_t(pos_i) + 1 : 0;
    const size_t start_pos = (window > 0 && n_kv > window) ? (n_kv - window) : 0;
    const size_t visible = n_kv > start_pos ? (n_kv - start_pos) : 0;
    const size_t per_split = (visible + splits - 1) / splits;
    const size_t t_beg = start_pos + split * per_split;
    const size_t t_end = min(n_kv, t_beg + per_split);

    const size_t h0 = kvh * q_per_kv;

    float qv[MAX_G];
    float acc[MAX_G];
    float m[MAX_G];
    float l[MAX_G];
    #pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
        if (size_t(g) < q_per_kv) {
            qv[g] = q[(row * heads + h0 + g) * 128 + tid];
        } else {
            qv[g] = 0.0f;
        }
        acc[g] = 0.0f;
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }

    __shared__ float warp_dots[4][MAX_G];
    __shared__ float shared_scores[MAX_G];

    for (size_t t = t_beg; t < t_end; ++t) {
        const size_t slot = (window > 0) ? (t % cache_rows) : t;
        const size_t kv_off = (slot * kv_heads + kvh) * 128 + tid;
        const float kv = __half2float(k_cache[kv_off]);
        const float vv = __half2float(v_cache[kv_off]);

        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            float dot = (size_t(g) < q_per_kv) ? (qv[g] * kv) : 0.0f;
            #pragma unroll
            for (unsigned off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor(dot, off, 32);
            }
            if (lane == 0) warp_dots[warp][g] = dot;
        }
        __syncthreads();
        if (tid < q_per_kv) {
            const float total = warp_dots[0][tid] + warp_dots[1][tid] + warp_dots[2][tid] + warp_dots[3][tid];
            shared_scores[tid] = total * scale;
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            if (size_t(g) < q_per_kv) {
                const float s = shared_scores[g];
                const float mn = fmaxf(m[g], s);
                const float alpha = (m[g] == -INFINITY) ? 0.0f : expf(m[g] - mn);
                const float beta = expf(s - mn);
                acc[g] = acc[g] * alpha + vv * beta;
                l[g] = l[g] * alpha + beta;
                m[g] = mn;
            }
        }
    }

    if (splits == 1) {
        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            if (size_t(g) < q_per_kv) {
                const size_t out_idx = (row * heads + h0 + g) * 128 + tid;
                float val = (l[g] > 0.0f) ? (acc[g] / l[g]) : 0.0f;
                if (gate) {
                    const float gv = gate[out_idx];
                    val *= 1.0f / (1.0f + expf(-gv));
                }
                out[out_idx] = val;
            }
        }
    } else {
        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            if (size_t(g) < q_per_kv) {
                const size_t h = h0 + g;
                const size_t p_idx = ((row * heads + h) * splits + split);
                partial_out[p_idx * 128 + tid] = acc[g];
                if (tid == 0) {
                    partial_ml[p_idx * 2 + 0] = m[g];
                    partial_ml[p_idx * 2 + 1] = l[g];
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
            acc += partial_out[(base + s) * 128 + tid] * w;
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
//    head_dim == 128, blockDim.x == 128, Q_PER_KV <= 8 (Muse-Glimmer DFlash2: 4).
//    Reads {start_pos, ring_begin, ring_end} from device params[0..3] for graph capture.
// -----------------------------------------------------------------------------
template <int MAX_G>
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
    const size_t kvh = blockIdx.x;
    const size_t row = blockIdx.y;
    if (row >= rows || kvh >= kv_heads) return;

    const unsigned tid = threadIdx.x; // 0..127
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;

    const size_t start_pos = size_t(params[0]);
    const size_t ring_begin = size_t(params[1]);
    const size_t ring_end = size_t(params[2]);
    const size_t q_pos = start_pos + row;

    const size_t min_k = q_pos >= window ? (q_pos - window + 1) : 0;
    const size_t max_k = causal ? (q_pos + 1) : (q_pos + window);
    const size_t valid_begin = ring_begin > min_k ? ring_begin : min_k;
    const size_t valid_end = ring_end < max_k ? ring_end : max_k;

    const size_t h0 = kvh * q_per_kv;
    float qv[MAX_G];
    float acc[MAX_G];
    float m[MAX_G];
    float l[MAX_G];
    #pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
        qv[g] = (size_t(g) < q_per_kv) ? q[(row * heads + h0 + g) * 128 + tid] : 0.0f;
        acc[g] = 0.0f;
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }

    __shared__ float warp_dots[4][MAX_G];
    __shared__ float shared_scores[MAX_G];

    // 1. Committed target FP16 KV ring
    for (size_t k_pos = valid_begin; k_pos < valid_end; ++k_pos) {
        const size_t slot = k_pos % window;
        const size_t off = (slot * kv_heads + kvh) * 128 + tid;
        const float kv = __half2float(k_ring[off]);
        const float vv = __half2float(v_ring[off]);

        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            float dot = (size_t(g) < q_per_kv) ? (qv[g] * kv) : 0.0f;
            #pragma unroll
            for (unsigned off_s = 16; off_s > 0; off_s >>= 1) {
                dot += __shfl_xor(dot, off_s, 32);
            }
            if (lane == 0) warp_dots[warp][g] = dot;
        }
        __syncthreads();
        if (tid < q_per_kv) {
            shared_scores[tid] = (warp_dots[0][tid] + warp_dots[1][tid] + warp_dots[2][tid] + warp_dots[3][tid]) * scale;
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            if (size_t(g) < q_per_kv) {
                const float s = shared_scores[g];
                const float mn = fmaxf(m[g], s);
                const float alpha = (m[g] == -INFINITY) ? 0.0f : expf(m[g] - mn);
                const float beta = expf(s - mn);
                acc[g] = acc[g] * alpha + vv * beta;
                l[g] = l[g] * alpha + beta;
                m[g] = mn;
            }
        }
    }

    // 2. Ephemeral noise-block K/V (rows <= 16)
    const size_t noise_end = causal ? (row + 1) : rows;
    for (size_t nr = 0; nr < noise_end; ++nr) {
        const size_t off = (nr * kv_heads + kvh) * 128 + tid;
        const float kv = k_block[off];
        const float vv = v_block[off];

        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            float dot = (size_t(g) < q_per_kv) ? (qv[g] * kv) : 0.0f;
            #pragma unroll
            for (unsigned off_s = 16; off_s > 0; off_s >>= 1) {
                dot += __shfl_xor(dot, off_s, 32);
            }
            if (lane == 0) warp_dots[warp][g] = dot;
        }
        __syncthreads();
        if (tid < q_per_kv) {
            shared_scores[tid] = (warp_dots[0][tid] + warp_dots[1][tid] + warp_dots[2][tid] + warp_dots[3][tid]) * scale;
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            if (size_t(g) < q_per_kv) {
                const float s = shared_scores[g];
                const float mn = fmaxf(m[g], s);
                const float alpha = (m[g] == -INFINITY) ? 0.0f : expf(m[g] - mn);
                const float beta = expf(s - mn);
                acc[g] = acc[g] * alpha + vv * beta;
                l[g] = l[g] * alpha + beta;
                m[g] = mn;
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
        if (size_t(g) < q_per_kv) {
            out[(row * heads + h0 + g) * 128 + tid] = (l[g] > 0.0f) ? (acc[g] / l[g]) : 0.0f;
        }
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

int sd_op_muse_gqa_attention(void* handle, const float* q, const void* k_cache, const void* v_cache,
                             uint64_t cache_rows, const int32_t* positions, uint64_t window,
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

        const dim3 grid(checked_dim(splits), checked_dim(kv_heads), checked_dim(rows));
        if (q_per_kv <= 8) {
            muse_gqa_shared_kv_kernel<8><<<grid, 128, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                size_t(cache_rows), positions, size_t(window), gate,
                size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                scale, splits, partial_out, partial_ml, out);
        } else {
            muse_gqa_shared_kv_kernel<16><<<grid, 128, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                size_t(cache_rows), positions, size_t(window), gate,
                size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                scale, splits, partial_out, partial_ml, out);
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
        muse_dflash_attn_kernel<8><<<grid, 128, 0, d.stream>>>(
            q, k_block, v_block,
            static_cast<const __half*>(k_ring), static_cast<const __half*>(v_ring),
            params, size_t(window), size_t(rows), size_t(heads), size_t(kv_heads),
            size_t(q_per_kv), scale, causal, out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"
