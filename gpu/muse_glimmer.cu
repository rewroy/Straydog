// Muse-Glimmer-1.5-30B and companion DFlash2 kernels (HIP / CUDA).
//
// Self-contained translation unit compiled alongside kernels.cpp so edits recompile fast.
// Uses Straydog's shared device tracking and portable HIP/CUDA macros from core.hpp.

#include "core.hpp"
#include "q4k_soa_common.hpp"
#include "straydog_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace sdgpu {
#include "link_tail_common.hpp"
#include "dense_wmma.hpp"
void op_span(Device& d, const void* pointer, size_t bytes, const char* what);
#include "muse_prefill_q8_wmma.hpp"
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
    k_cache[dst] = float_to_half_rn_sat(k[src]);
    v_cache[dst] = float_to_half_rn_sat(v[src]);
}

// -----------------------------------------------------------------------------
// 1b. Fused QK-RMSNorm + optional interleaved RoPE (adjacent pairs) + FP16 / Q8_0 KV append
//     head_dim == 128, blockDim.x == 128 (4 warps of 32 lanes = 4 Q8_0 groups of 32).
//     Grid: (q_heads + kv_heads, rows). Eliminates 4 kernels + 3x Q/K VRAM roundtrips/layer!
// -----------------------------------------------------------------------------
constexpr size_t MUSE_KV_Q8_HEAD_BYTES = 144; // 128 int8 + 4 __half group-32 scales + 8B pad (16B aligned)

__device__ __forceinline__ uint2 muse_q8_unpack4_bits(uint32_t w, float sc) {
    const float f0 = float(int8_t(w & 0xFFu)) * sc;
    const float f1 = float(int8_t((w >> 8) & 0xFFu)) * sc;
    const float f2 = float(int8_t((w >> 16) & 0xFFu)) * sc;
    const float f3 = float(int8_t(w >> 24)) * sc;
    const __half2 h01 = floats_to_half2_rn_sat(f0, f1);
    const __half2 h23 = floats_to_half2_rn_sat(f2, f3);
    uint2 out;
    std::memcpy(&out.x, &h01, 4);
    std::memcpy(&out.y, &h23, 4);
    return out;
}

__device__ __forceinline__ void muse_q8_unpack16_to_half(const uint8_t* head_ptr, unsigned c8, __half* dst) {
    const uint4 q16 = *reinterpret_cast<const uint4*>(head_ptr + c8 * 16u);
    const float sc = __half2float(reinterpret_cast<const __half*>(head_ptr + 128)[c8 >> 1]);
    uint2* dst2 = reinterpret_cast<uint2*>(dst);
    dst2[0] = muse_q8_unpack4_bits(q16.x, sc);
    dst2[1] = muse_q8_unpack4_bits(q16.y, sc);
    dst2[2] = muse_q8_unpack4_bits(q16.z, sc);
    dst2[3] = muse_q8_unpack4_bits(q16.w, sc);
}

constexpr unsigned GQA_WMMA_LD_VT = 40u; // 128 x 40 halfs = 10 KiB; 16-byte aligned, optimal 32-bank LDS stride.

__device__ __forceinline__ void muse_store_u4_to_vt(uint4 vv, unsigned d8, unsigned j, __half (&smem_v_t)[128][GQA_WMMA_LD_VT]) {
    __half vh[8];
    std::memcpy(vh, &vv, 16);
    #pragma unroll
    for (unsigned m = 0; m < 8u; ++m) {
        smem_v_t[d8 + m][j] = vh[m];
    }
}

__device__ __forceinline__ void muse_store_u4_to_vt_swz(uint4 vv, unsigned d8, unsigned j, __half (&smem_v_t)[128][32]) {
    __half vh[8];
    std::memcpy(vh, &vv, 16);
    #pragma unroll
    for (unsigned m = 0; m < 8u; ++m) {
        const unsigned d = d8 + m;
        smem_v_t[d][j ^ ((d & 3u) << 3)] = vh[m];
    }
}

__device__ __forceinline__ void muse_q8_unpack16_to_vt(const uint8_t* head_ptr, unsigned c8, unsigned j, __half (&smem_v_t)[128][GQA_WMMA_LD_VT]) {
    const uint4 q16 = *reinterpret_cast<const uint4*>(head_ptr + c8 * 16u);
    const float sc = __half2float(reinterpret_cast<const __half*>(head_ptr + 128)[c8 >> 1]);
    const uint2 u0 = muse_q8_unpack4_bits(q16.x, sc);
    const uint2 u1 = muse_q8_unpack4_bits(q16.y, sc);
    const uint2 u2 = muse_q8_unpack4_bits(q16.z, sc);
    const uint2 u3 = muse_q8_unpack4_bits(q16.w, sc);
    __half vh[16];
    std::memcpy(&vh[0],  &u0, 8);
    std::memcpy(&vh[4],  &u1, 8);
    std::memcpy(&vh[8],  &u2, 8);
    std::memcpy(&vh[12], &u3, 8);
    const unsigned d0 = c8 * 16u;
    #pragma unroll
    for (unsigned m = 0; m < 16u; ++m) {
        smem_v_t[d0 + m][j] = vh[m];
    }
}

__device__ __forceinline__ size_t muse_kv_phys_row(
    size_t pos, size_t cache_rows, bool is_ring,
    const int32_t* page_table, size_t page_table_len, uint32_t page_size) {
    if (is_ring) {
        return pos % cache_rows;
    }
    if (!page_table || page_size == 0u) {
        return pos;
    }
    const size_t lp = (page_size == 256u) ? (pos >> 8) : (pos / size_t(page_size));
    const size_t off = (page_size == 256u) ? (pos & 255u) : (pos % size_t(page_size));
    if (lp >= page_table_len) return cache_rows;
    const int32_t pp = page_table[lp];
    if (pp < 0) return cache_rows;
    const size_t phys = size_t(pp) * size_t(page_size) + off;
    return (phys < cache_rows) ? phys : cache_rows;
}

template <bool KV_Q8>
__global__ void __launch_bounds__(128) muse_qk_norm_rope_kv_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ rope_positions,
    const float* __restrict__ rope_freqs,
    size_t rows,
    size_t q_heads,
    size_t kv_heads,
    float eps,
    int apply_rope,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    size_t cache_rows,
    int is_ring,
    const int32_t* __restrict__ page_table,
    size_t page_table_len,
    uint32_t page_size) {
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

    // Optional interleaved RoPE: adjacent pairs (2i, 2i+1) exchange via lane^1!
    if (apply_rope) {
        const int32_t pos = rope_positions ? rope_positions[row] : positions[row];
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
            const size_t slot = muse_kv_phys_row(
                size_t(pos), cache_rows, is_ring != 0, page_table, page_table_len, page_size);
            if (slot < cache_rows) {
                const size_t kvh = blk - q_heads;
                if constexpr (KV_Q8) {
                    const float vv = v[kv_off];
                    float k_top = fabsf(val);
                    float v_top = fabsf(vv);
                    #pragma unroll
                    for (unsigned off = 16; off > 0; off >>= 1) {
                        k_top = fmaxf(k_top, __shfl_xor(k_top, off, 32));
                        v_top = fmaxf(v_top, __shfl_xor(v_top, off, 32));
                    }
                    const __half k_h = float_to_half_rn_sat(k_top * (1.0f / 127.0f));
                    const __half v_h = float_to_half_rn_sat(v_top * (1.0f / 127.0f));
                    const float k_sc = __half2float(k_h);
                    const float v_sc = __half2float(v_h);
                    const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
                    const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;
                    const int kq_i = max(-127, min(127, int(rintf(val * k_inv))));
                    const int vq_i = max(-127, min(127, int(rintf(vv * v_inv))));
                    uint8_t* k_dst = static_cast<uint8_t*>(k_cache) + (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                    uint8_t* v_dst = static_cast<uint8_t*>(v_cache) + (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                    reinterpret_cast<int8_t*>(k_dst)[tid] = int8_t(kq_i);
                    reinterpret_cast<int8_t*>(v_dst)[tid] = int8_t(vq_i);
                    if (lane == 0u) {
                        reinterpret_cast<__half*>(k_dst + 128)[warp] = k_h;
                        reinterpret_cast<__half*>(v_dst + 128)[warp] = v_h;
                    }
                    if (tid == 0u) {
                        *reinterpret_cast<uint64_t*>(k_dst + 136) = 0ull;
                        *reinterpret_cast<uint64_t*>(v_dst + 136) = 0ull;
                    }
                } else {
                    const size_t dst = (slot * kv_heads + kvh) * 128 + tid;
                    static_cast<__half*>(k_cache)[dst] = float_to_half_rn_sat(val);
                    static_cast<__half*>(v_cache)[dst] = float_to_half_rn_sat(v[kv_off]);
                }
            }
        }
    }
}

static_assert(sizeof(sd_muse_slot_attn_desc) == 64, "sd_muse_slot_attn_desc must be 64 bytes");

template <bool KV_Q8>
__global__ void __launch_bounds__(128) muse_qk_norm_rope_kv_batched_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ rope_positions,
    const float* __restrict__ rope_freqs,
    const sd_muse_slot_attn_desc* __restrict__ descs,
    size_t num_slots,
    size_t total_rows,
    size_t q_heads,
    size_t kv_heads,
    float eps,
    int apply_rope) {
    SD_KERNEL_ACQUIRE;
    const size_t blk = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    if (row >= total_rows || blk >= q_heads + kv_heads) return;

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

    if (apply_rope) {
        const int32_t pos = rope_positions ? rope_positions[row] : positions[row];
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
            size_t slot_idx = num_slots;
            for (size_t s = 0; s < num_slots; ++s) {
                const uint32_t r0 = descs[s].row_off;
                if (row >= size_t(r0) && row < size_t(r0) + size_t(descs[s].rows)) {
                    slot_idx = s;
                    break;
                }
            }
            if (slot_idx < num_slots) {
                const sd_muse_slot_attn_desc desc = descs[slot_idx];
                const size_t cache_rows = size_t(desc.cache_rows);
                const bool is_ring = (desc.flags & 1u) != 0u;
                const size_t slot = muse_kv_phys_row(
                    size_t(pos), cache_rows, is_ring,
                    desc.page_table, size_t(desc.page_table_len), desc.page_size);
                if (slot < cache_rows) {
                    const size_t kvh = blk - q_heads;
                    if constexpr (KV_Q8) {
                        const float vv = v[kv_off];
                        float k_top = fabsf(val);
                        float v_top = fabsf(vv);
                        #pragma unroll
                        for (unsigned off = 16; off > 0; off >>= 1) {
                            k_top = fmaxf(k_top, __shfl_xor(k_top, off, 32));
                            v_top = fmaxf(v_top, __shfl_xor(v_top, off, 32));
                        }
                        const __half k_h = float_to_half_rn_sat(k_top * (1.0f / 127.0f));
                        const __half v_h = float_to_half_rn_sat(v_top * (1.0f / 127.0f));
                        const float k_sc = __half2float(k_h);
                        const float v_sc = __half2float(v_h);
                        const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
                        const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;
                        const int kq_i = max(-127, min(127, int(rintf(val * k_inv))));
                        const int vq_i = max(-127, min(127, int(rintf(vv * v_inv))));
                        uint8_t* k_dst = static_cast<uint8_t*>(desc.k_cache) + (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                        uint8_t* v_dst = static_cast<uint8_t*>(desc.v_cache) + (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                        reinterpret_cast<int8_t*>(k_dst)[tid] = int8_t(kq_i);
                        reinterpret_cast<int8_t*>(v_dst)[tid] = int8_t(vq_i);
                        if (lane == 0u) {
                            reinterpret_cast<__half*>(k_dst + 128)[warp] = k_h;
                            reinterpret_cast<__half*>(v_dst + 128)[warp] = v_h;
                        }
                        if (tid == 0u) {
                            *reinterpret_cast<uint64_t*>(k_dst + 136) = 0ull;
                            *reinterpret_cast<uint64_t*>(v_dst + 136) = 0ull;
                        }
                    } else {
                        const size_t dst = (slot * kv_heads + kvh) * 128 + tid;
                        static_cast<__half*>(desc.k_cache)[dst] = float_to_half_rn_sat(val);
                        static_cast<__half*>(desc.v_cache)[dst] = float_to_half_rn_sat(v[kv_off]);
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1b-dflash. Fused DFlash2 QK-RMSNorm + Split-Half RoPE (+ optional FP16 ring KV append)
//            Grid: (q_heads + kv_heads, rows), Block: 128 (head_dim == 128).
//            - Draft mode (`k_ring == nullptr`): q_heads > 0, rotates Q and K in-place (4 -> 1 launch/layer).
//            - Ingest mode (`k_ring != nullptr`, `q == nullptr`, `q_heads == 0`): norms+RoPEs K and writes
//              FP16 (K, V) directly into (k_ring, v_ring) at `pos % window` (3 -> 1 launch/layer).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) muse_dflash_qk_norm_rope_kv_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const float* __restrict__ rope_freqs,
    size_t rows,
    size_t q_heads,
    size_t kv_heads,
    float eps,
    __half* __restrict__ k_ring,
    __half* __restrict__ v_ring,
    size_t window) {
    SD_KERNEL_ACQUIRE;
    const size_t blk = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    if (row >= rows || blk >= q_heads + kv_heads) return;

    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const bool is_q = (blk < q_heads);
    size_t q_off = 0;
    size_t kv_off = 0;
    float val = 0.0f;
    if (is_q) {
        q_off = (row * q_heads + blk) * 128 + tid;
        val = q[q_off];
    } else {
        const size_t kvh = blk - q_heads;
        kv_off = (row * kv_heads + kvh) * 128 + tid;
        val = k[kv_off];
    }

    float ss = val * val;
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 32);
    }
    __shared__ float warp_ss[4];
    __shared__ float sh_v[128];
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float total_ss = warp_ss[0] + warp_ss[1] + warp_ss[2] + warp_ss[3];
    const float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + eps);
    val *= inv_rms * (is_q ? q_norm_w[tid] : k_norm_w[tid]);

    sh_v[tid] = val;
    __syncthreads();
    const unsigned pair = tid & 63u;
    const double angle = double(positions[row]) * double(rope_freqs[pair]);
    double ds, dc;
    sincos(angle, &ds, &dc);
    const double a = double(sh_v[pair]);
    const double b = double(sh_v[pair + 64u]);
    const float rot = (tid < 64u) ? float(a * dc - b * ds) : float(a * ds + b * dc);

    if (is_q) {
        q[q_off] = rot;
    } else if (k_ring) {
        const int32_t pos = positions[row];
        if (pos >= 0 && window > 0) {
            const size_t slot = size_t(pos) % window;
            const size_t kvh = blk - q_heads;
            const size_t dst = (slot * kv_heads + kvh) * 128 + tid;
            k_ring[dst] = float_to_half_rn_sat(rot);
            v_ring[dst] = float_to_half_rn_sat(v[kv_off]);
        }
    } else {
        k[kv_off] = rot;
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
    size_t width,
    uint32_t* __restrict__ xh_out = nullptr,
    float* __restrict__ xsum_out = nullptr) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= rows) return;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const float* sub_r = sub_out + row * width;
    float* x_r = x + row * width;

    __shared__ float warp_ss_post[8];
    __shared__ float s_inv_post;
    __shared__ float warp_ss_pre[8];
    __shared__ float s_inv_pre;

    // Vectorized float4 fast path (width % 4 == 0 && width <= 8192, e.g. Muse-Glimmer width=6656):
    // Compile-time unrolled 8-slot register cache keeps sub_out and updated x 100% in registers
    // (0 stack/scratch spills, single read of sub_out, zero re-read of x for pre-norm).
    if ((width & 3u) == 0 && width <= 8192
        && (uintptr_t(sub_r) & 15u) == 0 && (uintptr_t(post_w) & 15u) == 0 && (uintptr_t(x_r) & 15u) == 0
        && (!pre_w || (uintptr_t(pre_w) & 15u) == 0) && (!out_normed || (uintptr_t(out_normed) & 15u) == 0)) {
        const size_t w4 = width >> 2;
        const float4* sub4 = reinterpret_cast<const float4*>(sub_r);
        const float4* post4 = reinterpret_cast<const float4*>(post_w);
        float4* x4 = reinterpret_cast<float4*>(x_r);

        float4 reg_s[8];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const size_t c = size_t(k) * 256u + tid;
            if (c < w4) {
                const float4 v = sub4[c];
                reg_s[k] = v;
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
        if (lane == 0) warp_ss_post[warp] = ss;
        __syncthreads();
        float total_ss = (tid < 8) ? warp_ss_post[tid] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total_ss += __shfl_xor(total_ss, off, 32);
        if (tid == 0) s_inv_post = rsqrtf(total_ss / float(width) + post_eps);
        __syncthreads();
        const float inv_post = s_inv_post;

        float ss_x = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const size_t c = size_t(k) * 256u + tid;
            if (c < w4) {
                const float4 sv = reg_s[k];
                const float4 pw = post4[c];
                const float4 xv = x4[c];
                const float4 nx = make_float4(
                    fmaf(sv.x * inv_post, pw.x, xv.x),
                    fmaf(sv.y * inv_post, pw.y, xv.y),
                    fmaf(sv.z * inv_post, pw.z, xv.z),
                    fmaf(sv.w * inv_post, pw.w, xv.w));
                x4[c] = nx;
                reg_s[k] = nx;
                ss_x = fmaf(nx.x, nx.x, fmaf(nx.y, nx.y, fmaf(nx.z, nx.z, fmaf(nx.w, nx.w, ss_x))));
            }
        }
        if (!pre_w || !out_normed) return;

        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) ss_x += __shfl_xor(ss_x, off, 32);
        if (lane == 0) warp_ss_pre[warp] = ss_x;
        __syncthreads();
        float total_x = (tid < 8) ? warp_ss_pre[tid] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total_x += __shfl_xor(total_x, off, 32);
        if (tid == 0) s_inv_pre = rsqrtf(total_x / float(width) + pre_eps);
        __syncthreads();
        const float inv_pre = s_inv_pre;

        const float4* pre4 = reinterpret_cast<const float4*>(pre_w);
        float4* out4 = reinterpret_cast<float4*>(out_normed + row * width);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const size_t c = size_t(k) * 256u + tid;
            if (c < w4) {
                const float4 pw = pre4[c];
                const float4 nx = reg_s[k];
                const float4 ov = make_float4(
                    nx.x * inv_pre * pw.x,
                    nx.y * inv_pre * pw.y,
                    nx.z * inv_pre * pw.z,
                    nx.w * inv_pre * pw.w);
                out4[c] = ov;
                if (xh_out) {
                    const __half h0 = float_to_half_sat(ov.x), h1 = float_to_half_sat(ov.y);
                    const __half h2 = float_to_half_sat(ov.z), h3 = float_to_half_sat(ov.w);
                    const uint32_t p0 = uint32_t(__half_as_ushort(h0)) | (uint32_t(__half_as_ushort(h1)) << 16);
                    const uint32_t p1 = uint32_t(__half_as_ushort(h2)) | (uint32_t(__half_as_ushort(h3)) << 16);
                    reinterpret_cast<uint2*>(xh_out)[c] = make_uint2(p0, p1);
                    float s = (__half2float(h0) + __half2float(h1)) + (__half2float(h2) + __half2float(h3));
                    #pragma unroll
                    for (unsigned off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
                    if ((tid & 7u) == 0u) xsum_out[c >> 3] = s;
                }
            }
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
    if (lane == 0) warp_ss_post[warp] = ss;
    __syncthreads();
    float total_ss = 0.0f;
    if (tid < 8) total_ss = warp_ss_post[tid];
    #pragma unroll
    for (unsigned off = 4; off > 0; off >>= 1) total_ss += __shfl_xor(total_ss, off, 32);
    if (tid == 0) s_inv_post = rsqrtf(total_ss / float(width) + post_eps);
    __syncthreads();
    const float inv_post = s_inv_post;

    // Pass 2: x += sub_out * inv_post * post_w (no stack array so fast path has zero local memory!)
    float ss_x = 0.0f;
    for (size_t c = tid; c < width; c += 256) {
        const float nx = fmaf(sub_r[c] * inv_post, post_w[c], x_r[c]);
        x_r[c] = nx;
        ss_x = fmaf(nx, nx, ss_x);
    }

    if (!pre_w || !out_normed) return;

    // Pass 3: out_normed = rms_norm(new_x, pre_w, pre_eps)
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) ss_x += __shfl_xor(ss_x, off, 32);
    if (lane == 0) warp_ss_pre[warp] = ss_x;
    __syncthreads();
    float total_x = 0.0f;
    if (tid < 8) total_x = warp_ss_pre[tid];
    #pragma unroll
    for (unsigned off = 4; off > 0; off >>= 1) total_x += __shfl_xor(total_x, off, 32);
    if (tid == 0) s_inv_pre = rsqrtf(total_x / float(width) + pre_eps);
    __syncthreads();
    const float inv_pre = s_inv_pre;

    float* out_r = out_normed + row * width;
    for (size_t c = tid; c < width; c += 256) {
        out_r[c] = x_r[c] * inv_pre * pre_w[c];
    }
}

// -----------------------------------------------------------------------------
// 1c-part. PartLink consumer variant of muse_post_add_pre_norm: waits on peer's
//          PartLink inbox, adds sub_part + peer_inbox ONCE directly in registers
//          (zero sub_out roundtrip, zero link_sum_grid_kernel launch!), releases
//          peer slot immediately after the single read pass, then updates x & norms.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) muse_post_add_pre_norm_part_kernel(
    const float* __restrict__ sub_part,
    PartRead link,
    const float* __restrict__ post_w,
    float post_eps,
    float* __restrict__ x,
    const float* __restrict__ pre_w,
    float pre_eps,
    float* __restrict__ out_normed,
    size_t rows,
    size_t width,
    uint32_t* __restrict__ xh_out = nullptr,
    float* __restrict__ xsum_out = nullptr) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= rows) return;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;

    __shared__ uint32_t s_sum_n;
    __shared__ float warp_ss_post[8];
    __shared__ float s_inv_post;
    __shared__ float warp_ss_pre[8];
    __shared__ float s_inv_pre;
    if (tid == 0) s_sum_n = part_wait(link);
    __syncthreads();
    const uint32_t sum_n = s_sum_n;
    const float* peer_r = link.inbox + size_t(sum_n & 1) * link.capacity + row * width;
    const float* sub_r = sub_part + row * width;
    float* x_r = x + row * width;

    if ((width & 3u) == 0 && width <= 8192
        && (uintptr_t(sub_r) & 15u) == 0 && (uintptr_t(post_w) & 15u) == 0 && (uintptr_t(x_r) & 15u) == 0
        && (!pre_w || (uintptr_t(pre_w) & 15u) == 0) && (!out_normed || (uintptr_t(out_normed) & 15u) == 0)) {
        const size_t w4 = width >> 2;
        const float4* sub4 = reinterpret_cast<const float4*>(sub_r);
        const float4* post4 = reinterpret_cast<const float4*>(post_w);
        float4* x4 = reinterpret_cast<float4*>(x_r);
        const bool peer_aligned8 = (uintptr_t(peer_r) & 7u) == 0;

        float4 reg_s[8];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const size_t c = size_t(k) * 256u + tid;
            if (c < w4) {
                const float4 m = sub4[c];
                float4 t;
                if (peer_aligned8) {
                    const uint64_t r0 = link_load64(peer_r + 4 * c);
                    const uint64_t r1 = link_load64(peer_r + 4 * c + 2);
                    float2 p0, p1;
                    std::memcpy(&p0, &r0, 8);
                    std::memcpy(&p1, &r1, 8);
                    t = make_float4(p0.x, p0.y, p1.x, p1.y);
                } else {
                    t = make_float4(link_load(peer_r + 4 * c), link_load(peer_r + 4 * c + 1),
                                    link_load(peer_r + 4 * c + 2), link_load(peer_r + 4 * c + 3));
                }
                const float4 sv = make_float4(m.x + t.x, m.y + t.y, m.z + t.z, m.w + t.w);
                reg_s[k] = sv;
                ss = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, ss))));
            }
        }
        // All reads from peer_r are complete: release peer's inbox slot immediately!
        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
        if (lane == 0) warp_ss_post[warp] = ss;
        __syncthreads();
        if (tid == 0) part_read_done(link, sum_n);

        float total_ss = (tid < 8) ? warp_ss_post[tid] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total_ss += __shfl_xor(total_ss, off, 32);
        if (tid == 0) s_inv_post = rsqrtf(total_ss / float(width) + post_eps);
        __syncthreads();
        const float inv_post = s_inv_post;

        float ss_x = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const size_t c = size_t(k) * 256u + tid;
            if (c < w4) {
                const float4 sv = reg_s[k];
                const float4 pw = post4[c];
                const float4 xv = x4[c];
                const float4 nx = make_float4(
                    fmaf(sv.x * inv_post, pw.x, xv.x),
                    fmaf(sv.y * inv_post, pw.y, xv.y),
                    fmaf(sv.z * inv_post, pw.z, xv.z),
                    fmaf(sv.w * inv_post, pw.w, xv.w));
                x4[c] = nx;
                reg_s[k] = nx;
                ss_x = fmaf(nx.x, nx.x, fmaf(nx.y, nx.y, fmaf(nx.z, nx.z, fmaf(nx.w, nx.w, ss_x))));
            }
        }
        if (!pre_w || !out_normed) return;

        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) ss_x += __shfl_xor(ss_x, off, 32);
        if (lane == 0) warp_ss_pre[warp] = ss_x;
        __syncthreads();
        float total_x = (tid < 8) ? warp_ss_pre[tid] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total_x += __shfl_xor(total_x, off, 32);
        if (tid == 0) s_inv_pre = rsqrtf(total_x / float(width) + pre_eps);
        __syncthreads();
        const float inv_pre = s_inv_pre;

        const float4* pre4 = reinterpret_cast<const float4*>(pre_w);
        float4* out4 = reinterpret_cast<float4*>(out_normed + row * width);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const size_t c = size_t(k) * 256u + tid;
            if (c < w4) {
                const float4 pw = pre4[c];
                const float4 nx = reg_s[k];
                const float4 ov = make_float4(
                    nx.x * inv_pre * pw.x,
                    nx.y * inv_pre * pw.y,
                    nx.z * inv_pre * pw.z,
                    nx.w * inv_pre * pw.w);
                out4[c] = ov;
                if (xh_out) {
                    const __half h0 = float_to_half_sat(ov.x), h1 = float_to_half_sat(ov.y);
                    const __half h2 = float_to_half_sat(ov.z), h3 = float_to_half_sat(ov.w);
                    const uint32_t p0 = uint32_t(__half_as_ushort(h0)) | (uint32_t(__half_as_ushort(h1)) << 16);
                    const uint32_t p1 = uint32_t(__half_as_ushort(h2)) | (uint32_t(__half_as_ushort(h3)) << 16);
                    reinterpret_cast<uint2*>(xh_out)[c] = make_uint2(p0, p1);
                    float s = (__half2float(h0) + __half2float(h1)) + (__half2float(h2) + __half2float(h3));
                    #pragma unroll
                    for (unsigned off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
                    if ((tid & 7u) == 0u) xsum_out[c >> 3] = s;
                }
            }
        }
        return;
    }

    // Generic fallback for width > 8192 or unaligned width
    float ss = 0.0f;
    for (size_t c = tid; c < width; c += 256) {
        const float v = sub_r[c] + link_load(peer_r + c);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) warp_ss_post[warp] = ss;
    __syncthreads();
    float total_ss = (tid < 8) ? warp_ss_post[tid] : 0.0f;
    #pragma unroll
    for (unsigned off = 4; off > 0; off >>= 1) total_ss += __shfl_xor(total_ss, off, 32);
    if (tid == 0) s_inv_post = rsqrtf(total_ss / float(width) + post_eps);
    __syncthreads();
    const float inv_post = s_inv_post;

    float ss_x = 0.0f;
    for (size_t c = tid; c < width; c += 256) {
        const float sv = sub_r[c] + link_load(peer_r + c);
        const float nx = fmaf(sv * inv_post, post_w[c], x_r[c]);
        x_r[c] = nx;
        ss_x = fmaf(nx, nx, ss_x);
    }
    __syncthreads();
    if (tid == 0) part_read_done(link, sum_n);
    if (!pre_w || !out_normed) return;

    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) ss_x += __shfl_xor(ss_x, off, 32);
    if (lane == 0) warp_ss_pre[warp] = ss_x;
    __syncthreads();
    float total_x = (tid < 8) ? warp_ss_pre[tid] : 0.0f;
    #pragma unroll
    for (unsigned off = 4; off > 0; off >>= 1) total_x += __shfl_xor(total_x, off, 32);
    if (tid == 0) s_inv_pre = rsqrtf(total_x / float(width) + pre_eps);
    __syncthreads();
    const float inv_pre = s_inv_pre;

    float* out_r = out_normed + row * width;
    for (size_t c = tid; c < width; c += 256) {
        out_r[c] = x_r[c] * inv_pre * pre_w[c];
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

struct MuseKvLayerDesc {
    uint64_t k_ptr;
    uint64_t v_ptr;
    uint64_t cache_rows;
    uint32_t is_ring;
    uint32_t kv_q8;
    uint64_t page_table;
    uint32_t page_table_len;
    uint32_t page_size;
};
static_assert(sizeof(MuseKvLayerDesc) == 48, "MuseKvLayerDesc must be 48 bytes");

__global__ void __launch_bounds__(256) muse_tap_compact_kernel(
    float* __restrict__ tap,
    size_t feat_dim,
    uint64_t packed_path,
    size_t keep) {
    SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= feat_dim) return;
    for (size_t m = 0; m < keep; ++m) {
        const size_t src = size_t((packed_path >> (4u * unsigned(m))) & 0xFu);
        if (src != m) {
            tap[m * feat_dim + c] = tap[src * feat_dim + c];
        }
    }
}

__global__ void __launch_bounds__(128) muse_kv_compact_batch_kernel(
    const MuseKvLayerDesc* __restrict__ layers_desc,
    size_t layers,
    size_t kv_heads,
    size_t pos0,
    uint64_t packed_path,
    size_t keep) {
    SD_KERNEL_ACQUIRE;
    const size_t l = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    if (l >= layers || kvh >= kv_heads) return;
    const MuseKvLayerDesc desc = layers_desc[l];
    const size_t cache_rows = size_t(desc.cache_rows);
    const bool is_ring = desc.is_ring != 0u;
    const int32_t* pt = reinterpret_cast<const int32_t*>(uintptr_t(desc.page_table));
    const size_t pt_len = size_t(desc.page_table_len);
    const uint32_t psize = desc.page_size;
    if (desc.kv_q8 != 0u) {
        if (tid >= 36u) return; // 144 bytes = 36 uint32_t
        uint8_t* kc = reinterpret_cast<uint8_t*>(uintptr_t(desc.k_ptr));
        uint8_t* vc = reinterpret_cast<uint8_t*>(uintptr_t(desc.v_ptr));
        for (size_t m = 1; m < keep; ++m) {
            const size_t src_node = size_t((packed_path >> (4u * unsigned(m))) & 0xFu);
            if (src_node == m) continue;
            const size_t src_pos = pos0 + src_node;
            const size_t dst_pos = pos0 + m;
            const size_t src_slot = muse_kv_phys_row(src_pos, cache_rows, is_ring, pt, pt_len, psize);
            const size_t dst_slot = muse_kv_phys_row(dst_pos, cache_rows, is_ring, pt, pt_len, psize);
            if (src_slot >= cache_rows || dst_slot >= cache_rows) continue;
            const size_t src_off = (src_slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
            const size_t dst_off = (dst_slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
            reinterpret_cast<uint32_t*>(kc + dst_off)[tid] = reinterpret_cast<const uint32_t*>(kc + src_off)[tid];
            reinterpret_cast<uint32_t*>(vc + dst_off)[tid] = reinterpret_cast<const uint32_t*>(vc + src_off)[tid];
        }
    } else {
        __half* kc = reinterpret_cast<__half*>(uintptr_t(desc.k_ptr));
        __half* vc = reinterpret_cast<__half*>(uintptr_t(desc.v_ptr));
        for (size_t m = 1; m < keep; ++m) {
            const size_t src_node = size_t((packed_path >> (4u * unsigned(m))) & 0xFu);
            if (src_node == m) continue;
            const size_t src_pos = pos0 + src_node;
            const size_t dst_pos = pos0 + m;
            const size_t src_slot = muse_kv_phys_row(src_pos, cache_rows, is_ring, pt, pt_len, psize);
            const size_t dst_slot = muse_kv_phys_row(dst_pos, cache_rows, is_ring, pt, pt_len, psize);
            if (src_slot >= cache_rows || dst_slot >= cache_rows) continue;
            const size_t src_off = (src_slot * kv_heads + kvh) * 128 + tid;
            const size_t dst_off = (dst_slot * kv_heads + kvh) * 128 + tid;
            kc[dst_off] = kc[src_off];
            vc[dst_off] = vc[src_off];
        }
    }
}

__global__ void __launch_bounds__(128) muse_kv_copy_page_kernel(
    const MuseKvLayerDesc* __restrict__ layers_desc,
    size_t layers,
    size_t kv_heads,
    size_t src_page,
    size_t dst_page,
    size_t page_size) {
    SD_KERNEL_ACQUIRE;
    const size_t l = blockIdx.x;
    const size_t row_in_page = blockIdx.y;
    const unsigned tid = threadIdx.x; // 0..127
    if (l >= layers || row_in_page >= page_size) return;
    const MuseKvLayerDesc desc = layers_desc[l];
    if (desc.is_ring != 0u) return; // SWA rings are per-slot, never in SharedPaged pool
    const size_t src_slot = src_page * page_size + row_in_page;
    const size_t dst_slot = dst_page * page_size + row_in_page;
    if (src_slot >= size_t(desc.cache_rows) || dst_slot >= size_t(desc.cache_rows)) return;
    if (desc.kv_q8 != 0u) {
        if (tid >= 36u) return;
        uint8_t* kc = reinterpret_cast<uint8_t*>(uintptr_t(desc.k_ptr));
        uint8_t* vc = reinterpret_cast<uint8_t*>(uintptr_t(desc.v_ptr));
        for (size_t kvh = 0; kvh < kv_heads; ++kvh) {
            const size_t src_off = (src_slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
            const size_t dst_off = (dst_slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
            reinterpret_cast<uint32_t*>(kc + dst_off)[tid] = reinterpret_cast<const uint32_t*>(kc + src_off)[tid];
            reinterpret_cast<uint32_t*>(vc + dst_off)[tid] = reinterpret_cast<const uint32_t*>(vc + src_off)[tid];
        }
    } else {
        __half* kc = reinterpret_cast<__half*>(uintptr_t(desc.k_ptr));
        __half* vc = reinterpret_cast<__half*>(uintptr_t(desc.v_ptr));
        for (size_t kvh = 0; kvh < kv_heads; ++kvh) {
            const size_t src_off = (src_slot * kv_heads + kvh) * 128 + tid;
            const size_t dst_off = (dst_slot * kv_heads + kvh) * 128 + tid;
            kc[dst_off] = kc[src_off];
            vc[dst_off] = vc[src_off];
        }
    }
}

// -----------------------------------------------------------------------------
// 2. 8-Warp (256-thread) Striped-Tile Flash-GQA FP16 Attention (SWA ring or Full causal)
//    head_dim == 128, blockDim.x == 256 (8 warps of 32 lanes, 4 dims per lane, G_PER_WARP <= 2).
//    Assigns global 32-key tiles by `tile_idx % splits == split` so rows=1 decode and multi-row
//    TILE_Q=2..6 verify execute the EXACT same tile sequence & reduction order per row (100% bitwise
//    greedy parity across all draft widths!) while sharing one K/V VRAM load across TILE_Q rows,
//    keeping all 64 CUs busy from SWA 2048 through 262K, and exiting idle splits with 0 global writes.
// -----------------------------------------------------------------------------
template <int TILE_Q, int G_PER_WARP, bool KV_Q8, bool IS_TREE = false>
__global__ void __launch_bounds__(256) muse_gqa_flash_kernel(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t cache_rows,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ rope_positions,
    const uint8_t* __restrict__ tree_ancestors,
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
    float* __restrict__ out,
    const int32_t* __restrict__ page_table,
    size_t page_table_len,
    uint32_t page_size) {
    SD_KERNEL_ACQUIRE;
    constexpr int TILE_K = 32;
    const size_t split = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const size_t row_base = size_t(blockIdx.z) * TILE_Q;
    if (row_base >= rows || kvh >= kv_heads || split >= splits) return;

    const unsigned tid = threadIdx.x; // 0..255
    const unsigned warp = tid >> 5;   // 0..7
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned d0 = lane * 4;     // 4 consecutive head_dim lanes

    const size_t tree_base = (IS_TREE && rows > 0 && positions[0] >= 0) ? size_t(positions[0]) : SIZE_MAX;
    size_t row_start[TILE_Q];
    size_t row_n_kv[TILE_Q];
    size_t min_start = SIZE_MAX;
    size_t max_start = 0;
    size_t min_n_kv = SIZE_MAX;
    size_t max_n_kv = 0;
    bool all_active = true;

    #pragma unroll
    for (int qi = 0; qi < TILE_Q; ++qi) {
        const size_t r = row_base + qi;
        if (r < rows) {
            const int32_t pos_i = positions[r];
            const int32_t rope_i = (IS_TREE && rope_positions) ? rope_positions[r] : pos_i;
            const size_t nk = rope_i >= 0 ? size_t(rope_i) + 1 : 0;
            const size_t sp = (window > 0 && nk > window) ? (nk - window) : 0;
            row_start[qi] = sp;
            row_n_kv[qi] = nk;
            if (nk > sp) {
                if (sp < min_start) min_start = sp;
                if (sp > max_start) max_start = sp;
                if (nk < min_n_kv) min_n_kv = nk;
                if (nk > max_n_kv) max_n_kv = nk;
            } else {
                all_active = false;
            }
        } else {
            row_start[qi] = 0;
            row_n_kv[qi] = 0;
            all_active = false;
        }
    }
    const size_t h0 = kvh * q_per_kv;
    if (max_n_kv == 0) {
        if (splits == 1) {
            #pragma unroll
            for (int qi = 0; qi < TILE_Q; ++qi) {
                const size_t r = row_base + qi;
                if (r >= rows) continue;
                #pragma unroll
                for (int gi = 0; gi < G_PER_WARP; ++gi) {
                    const size_t g = warp + size_t(gi) * 8;
                    if (g >= q_per_kv) continue;
                    *reinterpret_cast<float4*>(out + (r * heads + h0 + g) * 128 + d0) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        return;
    }

    const size_t min_tile = min_start >> 5;
    const size_t max_tile = (max_n_kv - 1) >> 5;
    const size_t split_mask = splits - 1;
    const size_t first_tile = min_tile + ((split - (min_tile & split_mask)) & split_mask);
    if (first_tile > max_tile) {
        // Idle split: muse_gqa_reduce_kernel skips inactive splits via the same tile bitmask (0 writes!).
        return;
    }

    // Each warp owns G_PER_WARP Q heads (warp + gi*8) across all TILE_Q query rows.
    float qv[TILE_Q][G_PER_WARP][4];
    float acc[TILE_Q][G_PER_WARP][4];
    float m[TILE_Q][G_PER_WARP];
    float l[TILE_Q][G_PER_WARP];

    #pragma unroll
    for (int qi = 0; qi < TILE_Q; ++qi) {
        const size_t r = row_base + qi;
        #pragma unroll
        for (int gi = 0; gi < G_PER_WARP; ++gi) {
            const size_t g = warp + size_t(gi) * 8;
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
    __shared__ __half smem_tree_k[IS_TREE ? 16 : 1][IS_TREE ? 128 : 1];
    __shared__ __half smem_tree_v[IS_TREE ? 16 : 1][IS_TREE ? 128 : 1];

    // Cooperative striped 32-key tile loop: 8 warps load 32x128 halfs (4 halfs/thread x 4 iters).
    for (size_t tile = first_tile; tile <= max_tile; tile += splits) {
        const size_t k_base = tile << 5;
        const size_t tile_len = min(size_t(TILE_K), max_n_kv - k_base);
        const bool is_tree_tile = IS_TREE && (k_base + TILE_K > tree_base);
        const size_t hist_len = is_tree_tile ? ((tree_base > k_base) ? min(tile_len, tree_base - k_base) : 0) : tile_len;
        for (size_t row_off = warp; row_off < hist_len; row_off += 8) {
            const size_t t = k_base + row_off;
            if (t >= min_start) {
                const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                if (slot < cache_rows) {
                    if constexpr (KV_Q8) {
                        const size_t head_off = (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                        const uint8_t* kp = static_cast<const uint8_t*>(k_cache) + head_off;
                        const uint8_t* vp = static_cast<const uint8_t*>(v_cache) + head_off;
                        const uint32_t kw = *reinterpret_cast<const uint32_t*>(kp + d0);
                        const uint32_t vw = *reinterpret_cast<const uint32_t*>(vp + d0);
                        const float ks = __half2float(reinterpret_cast<const __half*>(kp + 128)[lane >> 3]);
                        const float vs = __half2float(reinterpret_cast<const __half*>(vp + 128)[lane >> 3]);
                        *reinterpret_cast<uint2*>(&smem_k[row_off][d0]) = muse_q8_unpack4_bits(kw, ks);
                        *reinterpret_cast<uint2*>(&smem_v[row_off][d0]) = muse_q8_unpack4_bits(vw, vs);
                    } else {
                        const size_t kv_off = (slot * kv_heads + kvh) * 128 + d0;
                        *reinterpret_cast<uint2*>(&smem_k[row_off][d0]) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(k_cache) + kv_off);
                        *reinterpret_cast<uint2*>(&smem_v[row_off][d0]) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(v_cache) + kv_off);
                    }
                } else {
                    *reinterpret_cast<uint2*>(&smem_k[row_off][d0]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&smem_v[row_off][d0]) = make_uint2(0u, 0u);
                }
            }
        }
        if constexpr (IS_TREE) {
            if (is_tree_tile) {
                for (size_t m = warp; m < rows; m += 8) {
                    const size_t t = tree_base + m;
                    const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                    if (slot < cache_rows) {
                        if constexpr (KV_Q8) {
                            const size_t head_off = (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                            const uint8_t* kp = static_cast<const uint8_t*>(k_cache) + head_off;
                            const uint8_t* vp = static_cast<const uint8_t*>(v_cache) + head_off;
                            const uint32_t kw = *reinterpret_cast<const uint32_t*>(kp + d0);
                            const uint32_t vw = *reinterpret_cast<const uint32_t*>(vp + d0);
                            const float ks = __half2float(reinterpret_cast<const __half*>(kp + 128)[lane >> 3]);
                            const float vs = __half2float(reinterpret_cast<const __half*>(vp + 128)[lane >> 3]);
                            *reinterpret_cast<uint2*>(&smem_tree_k[m][d0]) = muse_q8_unpack4_bits(kw, ks);
                            *reinterpret_cast<uint2*>(&smem_tree_v[m][d0]) = muse_q8_unpack4_bits(vw, vs);
                        } else {
                            const size_t kv_off = (slot * kv_heads + kvh) * 128 + d0;
                            *reinterpret_cast<uint2*>(&smem_tree_k[m][d0]) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(k_cache) + kv_off);
                            *reinterpret_cast<uint2*>(&smem_tree_v[m][d0]) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(v_cache) + kv_off);
                        }
                    } else {
                        *reinterpret_cast<uint2*>(&smem_tree_k[m][d0]) = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&smem_tree_v[m][d0]) = make_uint2(0u, 0u);
                    }
                }
            }
        }
        __syncthreads();

        const bool full_tile = all_active && (k_base >= max_start) && (k_base + TILE_K <= min_n_kv) && !is_tree_tile;

        // Phase 1: Q.K scores across all TILE_Q rows (full_tile uses wave_scatter_sums<32> to cut
        // 160 shuffles to 31 DPP/permlanex16 exchanges per (qi, gi) while reading smem_k from LDS).
        float s_lane[TILE_Q][G_PER_WARP];
        #pragma unroll
        for (int qi = 0; qi < TILE_Q; ++qi) {
            #pragma unroll
            for (int gi = 0; gi < G_PER_WARP; ++gi) s_lane[qi][gi] = -INFINITY;
        }

        if (full_tile) {
            // Reduce all 32 K-rows of each (qi, gi) with wave_scatter_sums<32>: 31 DPP/permlanex16
            // exchanges instead of 160 ds_bpermute_b32 shuffles, 0-ULP bitwise identical.
            #pragma unroll
            for (int qi = 0; qi < TILE_Q; ++qi) {
                #pragma unroll
                for (int gi = 0; gi < G_PER_WARP; ++gi) {
                    const size_t g = warp + size_t(gi) * 8;
                    if (g >= q_per_kv) continue;
                    float dots[TILE_K];
                    #pragma unroll 4
                    for (int j = 0; j < TILE_K; ++j) {
                        const uint2 kh = *reinterpret_cast<const uint2*>(&smem_k[j][d0]);
                        __half2 kh0, kh1;
                        std::memcpy(&kh0, &kh.x, 4);
                        std::memcpy(&kh1, &kh.y, 4);
                        const float2 kf0 = __half22float2(kh0);
                        const float2 kf1 = __half22float2(kh1);
                        dots[j] = fmaf(qv[qi][gi][0], kf0.x,
                                  fmaf(qv[qi][gi][1], kf0.y,
                                  fmaf(qv[qi][gi][2], kf1.x,
                                       qv[qi][gi][3] * kf1.y)));
                    }
                    s_lane[qi][gi] = wave_scatter_sums<TILE_K>(dots);
                }
            }
        } else {
            for (size_t j = 0; j < tile_len; ++j) {
                const size_t t = k_base + j;
                const bool tree_slot = is_tree_tile && t >= tree_base;
                float2 kf0 = make_float2(0.0f, 0.0f), kf1 = make_float2(0.0f, 0.0f);
                if (!tree_slot) {
                    const uint2 kh = *reinterpret_cast<const uint2*>(&smem_k[j][d0]);
                    __half2 kh0, kh1;
                    std::memcpy(&kh0, &kh.x, 4);
                    std::memcpy(&kh1, &kh.y, 4);
                    kf0 = __half22float2(kh0);
                    kf1 = __half22float2(kh1);
                }
                #pragma unroll
                for (int qi = 0; qi < TILE_Q; ++qi) {
                    if (t < row_start[qi] || t >= row_n_kv[qi]) continue;
                    if constexpr (IS_TREE) {
                        if (tree_slot) {
                            const unsigned anc = unsigned(tree_ancestors[(row_base + size_t(qi)) * 16u + unsigned(t - tree_base)]);
                            const uint2 kh = *reinterpret_cast<const uint2*>(&smem_tree_k[anc][d0]);
                            __half2 kh0, kh1;
                            std::memcpy(&kh0, &kh.x, 4);
                            std::memcpy(&kh1, &kh.y, 4);
                            kf0 = __half22float2(kh0);
                            kf1 = __half22float2(kh1);
                        }
                    }
                    #pragma unroll
                    for (int gi = 0; gi < G_PER_WARP; ++gi) {
                        const size_t g = warp + size_t(gi) * 8;
                        if (g >= q_per_kv) continue;
                        float dot = fmaf(qv[qi][gi][0], kf0.x,
                                    fmaf(qv[qi][gi][1], kf0.y,
                                    fmaf(qv[qi][gi][2], kf1.x,
                                         qv[qi][gi][3] * kf1.y)));
                        dot = wave_reduce_add<32>(dot);
                        if (lane == j) s_lane[qi][gi] = dot;
                    }
                }
            }
        }

        // Phase 2: 32-lane parallel online softmax across all TILE_Q rows (reuses s_lane as p_lane).
        bool any_valid = false;
        #pragma unroll
        for (int qi = 0; qi < TILE_Q; ++qi) {
            if (!full_tile && (k_base + tile_len <= row_start[qi] || k_base >= row_n_kv[qi])) {
                #pragma unroll
                for (int gi = 0; gi < G_PER_WARP; ++gi) s_lane[qi][gi] = 0.0f;
                continue;
            }
            #pragma unroll
            for (int gi = 0; gi < G_PER_WARP; ++gi) {
                const size_t g = warp + size_t(gi) * 8;
                if (g >= q_per_kv) {
                    s_lane[qi][gi] = 0.0f;
                    continue;
                }
                const float tmax = wave_reduce_max<32>(s_lane[qi][gi]);
                if (tmax == -INFINITY) {
                    s_lane[qi][gi] = 0.0f;
                    continue;
                }
                any_valid = true;
                const float m_old = m[qi][gi];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                const float p = (s_lane[qi][gi] == -INFINITY) ? 0.0f : expf(s_lane[qi][gi] - m_new);
                s_lane[qi][gi] = p;
                const float tile_l = wave_reduce_add<32>(p);
                acc[qi][gi][0] *= alpha;
                acc[qi][gi][1] *= alpha;
                acc[qi][gi][2] *= alpha;
                acc[qi][gi][3] *= alpha;
                l[qi][gi] = fmaf(l[qi][gi], alpha, tile_l);
                m[qi][gi] = m_new;
            }
        }

        // Phase 3: V accumulation loading each smem_v[j] once for all TILE_Q x G_PER_WARP queries.
        if (any_valid) {
            for (size_t j = 0; j < (full_tile ? size_t(TILE_K) : tile_len); ++j) {
                const size_t t = k_base + j;
                const bool tree_slot = is_tree_tile && t >= tree_base;
                float2 vf0 = make_float2(0.0f, 0.0f), vf1 = make_float2(0.0f, 0.0f);
                if (!tree_slot) {
                    const uint2 vh = *reinterpret_cast<const uint2*>(&smem_v[j][d0]);
                    __half2 vh0, vh1;
                    std::memcpy(&vh0, &vh.x, 4);
                    std::memcpy(&vh1, &vh.y, 4);
                    vf0 = __half22float2(vh0);
                    vf1 = __half22float2(vh1);
                }
                #pragma unroll
                for (int qi = 0; qi < TILE_Q; ++qi) {
                    if constexpr (IS_TREE) {
                        if (tree_slot) {
                            if (t < row_start[qi] || t >= row_n_kv[qi]) continue;
                            const unsigned anc = unsigned(tree_ancestors[(row_base + size_t(qi)) * 16u + unsigned(t - tree_base)]);
                            const uint2 vh = *reinterpret_cast<const uint2*>(&smem_tree_v[anc][d0]);
                            __half2 vh0, vh1;
                            std::memcpy(&vh0, &vh.x, 4);
                            std::memcpy(&vh1, &vh.y, 4);
                            vf0 = __half22float2(vh0);
                            vf1 = __half22float2(vh1);
                        }
                    }
                    #pragma unroll
                    for (int gi = 0; gi < G_PER_WARP; ++gi) {
                        const size_t g = warp + size_t(gi) * 8;
                        if (g >= q_per_kv) continue;
                        const float pj = __shfl(s_lane[qi][gi], int(j), 32);
                        if (pj != 0.0f) {
                            acc[qi][gi][0] = fmaf(vf0.x, pj, acc[qi][gi][0]);
                            acc[qi][gi][1] = fmaf(vf0.y, pj, acc[qi][gi][1]);
                            acc[qi][gi][2] = fmaf(vf1.x, pj, acc[qi][gi][2]);
                            acc[qi][gi][3] = fmaf(vf1.y, pj, acc[qi][gi][3]);
                        }
                    }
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
                const size_t g = warp + size_t(gi) * 8;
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
                const size_t g = warp + size_t(gi) * 8;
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

// Packed-GQA-16 FP16 WMMA / Tensor-Core decode & verify Flash-GQA (q_per_kv == 16, head_dim == 128).
// Packs all 16 Q heads of each query row into M = 16 so even single-token decode (rows = 1) runs
// at full matrix-core utilization (RDNA4 gfx1200/1201 FP16 WMMA / CUDA sm_80+ mma.m16n8k16) while
// sharing cooperative 32-key K/V LDS loads across TILE_Q query rows. Global striped 32-key tiles
// (`tile % splits == split`) match muse_gqa_reduce_kernel and guarantee 100% bitwise parity between
// rows = 1 (d0) and rows = 2..=16 (d5 / d10 / d15).
constexpr unsigned GQA_WMMA_LD_D = 136;
constexpr unsigned GQA_WMMA_LD_K = 40;

#if defined(__HIPCC__)
typedef _Float16 gqa_wmma_half4 __attribute__((ext_vector_type(4)));
typedef _Float16 gqa_wmma_half8 __attribute__((ext_vector_type(8)));
typedef float gqa_wmma_float8 __attribute__((ext_vector_type(8)));
#else
__device__ __forceinline__ uint32_t gqa_pack_f16(float a, float b) {
    const __half2 h = floats_to_half2_rn_sat(a, b);
    uint32_t bits;
    std::memcpy(&bits, &h, 4);
    return bits;
}

__device__ __forceinline__ void gqa_wmma_mma16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; __trap();
#endif
}
#endif

template<int TILE_Q, bool KV_Q8>
__global__ void __launch_bounds__(128) muse_gqa_wmma_kernel(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t cache_rows,
    const int32_t* __restrict__ positions,
    size_t window,
    const float* __restrict__ gate,
    size_t rows,
    size_t heads,
    size_t kv_heads,
    float scale,
    size_t splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    float* __restrict__ out,
    const int32_t* __restrict__ page_table,
    size_t page_table_len,
    uint32_t page_size) {
    SD_KERNEL_ACQUIRE;
    constexpr int TILE_K = 32;
    const size_t split = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const size_t row_base = size_t(blockIdx.z) * TILE_Q;
    const unsigned tid = threadIdx.x; // 0..127
    const unsigned warp = tid >> 5;   // 0..3
    const unsigned lane = tid & 31u;  // 0..31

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
            if (nk > sp) {
                if (sp < min_start) min_start = sp;
                if (nk > max_n_kv) max_n_kv = nk;
            }
        } else {
            row_start[qi] = 0;
            row_n_kv[qi] = 0;
        }
    }
    const size_t h0 = kvh * 16;
    if (max_n_kv == 0) {
        if (splits == 1) {
            for (int qi = 0; qi < TILE_Q; ++qi) {
                const size_t r = row_base + qi;
                if (r >= rows) continue;
                for (unsigned idx = tid; idx < 16u * 32u; idx += 128u) {
                    const unsigned qh = idx >> 5;
                    const unsigned d4 = (idx & 31u) << 2;
                    *reinterpret_cast<float4*>(out + (r * heads + h0 + qh) * 128 + d4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        return;
    }

    const size_t min_tile = min_start >> 5;
    const size_t max_tile = (max_n_kv - 1) >> 5;
    const size_t split_mask = splits - 1;
    const size_t first_tile = min_tile + ((split - (min_tile & split_mask)) & split_mask);
    if (first_tile > max_tile) {
        return;
    }

    __shared__ __align__(16) __half smem_q[TILE_Q][16][GQA_WMMA_LD_D];
    __shared__ __align__(16) __half smem_kv[TILE_K][GQA_WMMA_LD_D];
    __shared__ __align__(16) __half smem_v_t[128][GQA_WMMA_LD_VT];
    __shared__ __align__(16) __half smem_p[TILE_Q][16][GQA_WMMA_LD_K];
    __shared__ __align__(16) float smem_s[2][16][TILE_K];
    __shared__ float smem_alpha[TILE_Q][16];
    __shared__ float smem_ml[TILE_Q][16][2];

    float m_run[TILE_Q][4];
    float l_run[TILE_Q][4];
    #pragma unroll
    for (int qi = 0; qi < TILE_Q; ++qi) {
        #pragma unroll
        for (unsigned hi = 0; hi < 4u; ++hi) {
            m_run[qi][hi] = -INFINITY;
            l_run[qi][hi] = 0.0f;
        }
    }

    // Stage Q * scale as FP16 into smem_q (coalesced float4 loads).
    for (int qi = 0; qi < TILE_Q; ++qi) {
        const size_t r = row_base + qi;
        for (unsigned idx = tid; idx < 16u * 32u; idx += 128u) {
            const unsigned qh = idx >> 5;
            const unsigned d4 = (idx & 31u) << 2;
            uint2 packed = make_uint2(0u, 0u);
            if (r < rows) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + (r * heads + h0 + qh) * 128 + d4);
                const __half2 h01 = floats_to_half2_rn_sat(q4.x * scale, q4.y * scale);
                const __half2 h23 = floats_to_half2_rn_sat(q4.z * scale, q4.w * scale);
                std::memcpy(&packed.x, &h01, 4);
                std::memcpy(&packed.y, &h23, 4);
            }
            *reinterpret_cast<uint2*>(&smem_q[qi][qh][d4]) = packed;
        }
    }
    __syncthreads();

#if defined(__HIPCC__)
    gqa_wmma_float8 o_acc[TILE_Q][2] = {};
    const unsigned hg = lane >> 4;   // 0..1
    const unsigned c = lane & 15u;   // 0..15
#else
    float o_acc[TILE_Q][4][4] = {};
    const unsigned g = lane >> 2;    // 0..7
    const unsigned t4 = lane & 3u;   // 0..3
#endif
    const unsigned wg = warp >> 1;   // 0..1 (d_dim half in Phase 1)
    const unsigned wk = warp & 1u;   // 0..1 (key half in Phase 1)

    for (size_t tile = first_tile; tile <= max_tile; tile += splits) {
        const size_t k_base = tile << 5;
        const size_t tile_len = min(size_t(TILE_K), max_n_kv - k_base);

        // Cooperative K load into smem_kv and transposed V load into smem_v_t before one barrier
        // (2x HBM/PCIe MLP, fewer barriers/tile, and 128-bit RDNA4 / 32-bit CUDA PV LDS loads).
        if constexpr (KV_Q8) {
            for (unsigned idx = tid; idx < 32u * 8u; idx += 128u) {
                const unsigned j = idx >> 3;
                const unsigned c8 = idx & 7u;
                __half* dst = &smem_kv[j][c8 * 16u];
                const size_t t = k_base + j;
                const size_t slot = (j < tile_len && t >= min_start)
                    ? muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size)
                    : cache_rows;
                if (slot < cache_rows) {
                    const size_t off = (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                    muse_q8_unpack16_to_half(static_cast<const uint8_t*>(k_cache) + off, c8, dst);
                    muse_q8_unpack16_to_vt(static_cast<const uint8_t*>(v_cache) + off, c8, j, smem_v_t);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
                    const unsigned d0 = c8 * 16u;
                    const __half zero_h = __float2half_rn(0.0f);
                    #pragma unroll
                    for (unsigned m = 0; m < 16u; ++m) smem_v_t[d0 + m][j] = zero_h;
                }
            }
        } else {
            for (unsigned idx = tid; idx < 32u * 16u; idx += 128u) {
                const unsigned j = idx >> 4;
                const unsigned d8 = (idx & 15u) << 3;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (j < tile_len) {
                    const size_t t = k_base + j;
                    if (t >= min_start) {
                        const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                        if (slot < cache_rows) {
                            const size_t off = (slot * kv_heads + kvh) * 128 + d8;
                            kv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache) + off);
                            vv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache) + off);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&smem_kv[j][d8]) = kv;
                muse_store_u4_to_vt(vv, d8, j, smem_v_t);
            }
        }
        __syncthreads();

        bool row_active[TILE_Q];
        bool any_active = false;
        #pragma unroll
        for (int qi = 0; qi < TILE_Q; ++qi) {
            const bool act = (row_base + qi < rows) && (k_base + tile_len > row_start[qi]) && (k_base < row_n_kv[qi]);
            row_active[qi] = act;
            if (!act) continue;

            // Phase 1: S[16 x 32] = Q[qi][16 x 128] * K[32 x 128]^T across 4 warps (2 d-halves x 2 k-halves).
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
            gqa_wmma_float8 s_acc = {};
            const _Float16* q_f16 = reinterpret_cast<const _Float16*>(&smem_q[qi][c][wg * 64 + hg * 8]);
            const _Float16* k_f16 = reinterpret_cast<const _Float16*>(&smem_kv[wk * 16 + c][wg * 64 + hg * 8]);
            #pragma unroll
            for (unsigned step = 0; step < 4u; ++step) {
                const gqa_wmma_half8 a = *reinterpret_cast<const gqa_wmma_half8*>(q_f16 + step * 16);
                const gqa_wmma_half8 b = *reinterpret_cast<const gqa_wmma_half8*>(k_f16 + step * 16);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, s_acc);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem_s[wg][hg * 8 + i][wk * 16 + c] = s_acc[i];
            }
#endif
#else
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (unsigned step = 0; step < 4u; ++step) {
                const unsigned d0 = wg * 64u + step * 16u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_q[qi][g][d0 + 2 * t4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_q[qi][g + 8][d0 + 2 * t4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_q[qi][g][d0 + 8 + 2 * t4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_q[qi][g + 8][d0 + 8 + 2 * t4]);
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&smem_kv[wk * 16 + g][d0 + 2 * t4]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&smem_kv[wk * 16 + g][d0 + 8 + 2 * t4]);
                gqa_wmma_mma16(s0, a0, a1, a2, a3, b0_0, b1_0);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&smem_kv[wk * 16 + 8 + g][d0 + 2 * t4]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&smem_kv[wk * 16 + 8 + g][d0 + 8 + 2 * t4]);
                gqa_wmma_mma16(s1, a0, a1, a2, a3, b0_1, b1_1);
            }
            smem_s[wg][g][wk * 16 + 2 * t4] = s0[0];
            smem_s[wg][g][wk * 16 + 2 * t4 + 1] = s0[1];
            smem_s[wg][g + 8][wk * 16 + 2 * t4] = s0[2];
            smem_s[wg][g + 8][wk * 16 + 2 * t4 + 1] = s0[3];
            smem_s[wg][g][wk * 16 + 8 + 2 * t4] = s1[0];
            smem_s[wg][g][wk * 16 + 8 + 2 * t4 + 1] = s1[1];
            smem_s[wg][g + 8][wk * 16 + 8 + 2 * t4] = s1[2];
            smem_s[wg][g + 8][wk * 16 + 8 + 2 * t4 + 1] = s1[3];
#endif
            __syncthreads();

            // Phase 2: 32-lane online softmax per Q head (each of 4 warps handles 4 Q heads).
            const size_t t_key = k_base + lane;
            const bool valid_k = (lane < tile_len) && (t_key >= row_start[qi]) && (t_key < row_n_kv[qi]);
            #pragma unroll
            for (unsigned hi = 0; hi < 4u; ++hi) {
                const unsigned qh = warp * 4u + hi;
                const float sv = valid_k ? (smem_s[0][qh][lane] + smem_s[1][qh][lane]) : -INFINITY;
                float tmax = sv;
                #pragma unroll
                for (unsigned off = 16; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor(tmax, off, 32));
                }
                if (tmax == -INFINITY) {
                    smem_p[qi][qh][lane] = __float2half_rn(0.0f);
                    if (lane == 0) smem_alpha[qi][qh] = 1.0f;
                } else {
                    const float m_old = m_run[qi][hi];
                    const float m_new = fmaxf(m_old, tmax);
                    const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                    const float pv = valid_k ? expf(sv - m_new) : 0.0f;
                    float tile_l = pv;
                    #pragma unroll
                    for (unsigned off = 16; off > 0; off >>= 1) {
                        tile_l += __shfl_xor(tile_l, off, 32);
                    }
                    smem_p[qi][qh][lane] = __float2half_rn(pv);
                    m_run[qi][hi] = m_new;
                    l_run[qi][hi] = fmaf(l_run[qi][hi], alpha, tile_l);
                    if (lane == 0) {
                        smem_alpha[qi][qh] = alpha;
                    }
                }
            }
            any_active = true;
            __syncthreads();
        }

        if (any_active) {
            // Phase 3: O[qi][16 x 128] = alpha * O[qi] + P[qi][16 x 32] * V[32 x 128] (warp w owns cols w*32..w*32+31).
            #pragma unroll
            for (int qi = 0; qi < TILE_Q; ++qi) {
                if (!row_active[qi]) continue;
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float a = smem_alpha[qi][hg * 8 + i];
                    o_acc[qi][0][i] *= a;
                    o_acc[qi][1][i] *= a;
                }
                const _Float16* p_f16 = reinterpret_cast<const _Float16*>(&smem_p[qi][c][hg * 8]);
                #pragma unroll
                for (unsigned ks = 0; ks < 2u; ++ks) {
                    const gqa_wmma_half8 a = *reinterpret_cast<const gqa_wmma_half8*>(p_f16 + ks * 16);
                    const unsigned k_lo = ks * 16u + hg * 8u;
                    #pragma unroll
                    for (unsigned dt = 0; dt < 2u; ++dt) {
                        const unsigned d_col = warp * 32u + dt * 16u + c;
                        const gqa_wmma_half8 b = *reinterpret_cast<const gqa_wmma_half8*>(&smem_v_t[d_col][k_lo]);
                        o_acc[qi][dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, o_acc[qi][dt]);
                    }
                }
#endif
#else
                const float a_lo = smem_alpha[qi][g];
                const float a_hi = smem_alpha[qi][g + 8];
                #pragma unroll
                for (unsigned dt = 0; dt < 4u; ++dt) {
                    o_acc[qi][dt][0] *= a_lo;
                    o_acc[qi][dt][1] *= a_lo;
                    o_acc[qi][dt][2] *= a_hi;
                    o_acc[qi][dt][3] *= a_hi;
                }
                #pragma unroll
                for (unsigned ks = 0; ks < 2u; ++ks) {
                    const unsigned k0 = ks * 16u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_p[qi][g][k0 + 2 * t4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_p[qi][g + 8][k0 + 2 * t4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_p[qi][g][k0 + 8 + 2 * t4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_p[qi][g + 8][k0 + 8 + 2 * t4]);
                    const unsigned ko0 = k0 + 2u * t4;
                    const unsigned ko1 = k0 + 8u + 2u * t4;
                    #pragma unroll
                    for (unsigned dt = 0; dt < 4u; ++dt) {
                        const unsigned d_col = warp * 32u + dt * 8u + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_v_t[d_col][ko0]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_v_t[d_col][ko1]);
                        gqa_wmma_mma16(o_acc[qi][dt], a0, a1, a2, a3, b0, b1);
                    }
                }
#endif
            }
            __syncthreads();
        }
    }

    // Flush register-resident (m, l) to smem_ml once after the tile loop (zero LDS traffic & zero intra-warp WAR).
    if (lane == 0) {
        #pragma unroll
        for (int qi = 0; qi < TILE_Q; ++qi) {
            #pragma unroll
            for (unsigned hi = 0; hi < 4u; ++hi) {
                const unsigned qh = warp * 4u + hi;
                smem_ml[qi][qh][0] = m_run[qi][hi];
                smem_ml[qi][qh][1] = l_run[qi][hi];
            }
        }
    }
    __syncthreads();

    // Store normalized output (splits == 1) or split partials (splits > 1, matching muse_gqa_reduce_kernel).
    auto store_elem = [&](size_t r, unsigned qh, unsigned d_col, float val) {
        if (splits == 1) {
            const float lv = smem_ml[r - row_base][qh][1];
            float ov = (lv > 0.0f) ? (val / lv) : 0.0f;
            const size_t out_idx = (r * heads + h0 + qh) * 128 + d_col;
            if (gate) {
                const float gv = gate[out_idx];
                ov *= 1.0f / (1.0f + expf(-gv));
            }
            out[out_idx] = ov;
        } else {
            const size_t p_idx = ((r * heads + h0 + qh) * splits + split);
            partial_out[p_idx * 128 + d_col] = val;
        }
    };

    #pragma unroll
    for (int qi = 0; qi < TILE_Q; ++qi) {
        const size_t r = row_base + qi;
        if (r >= rows) continue;
#if defined(__HIPCC__)
        #pragma unroll
        for (unsigned dt = 0; dt < 2u; ++dt) {
            const unsigned d_col = warp * 32u + dt * 16u + c;
            #pragma unroll
            for (unsigned i = 0; i < 8u; ++i) {
                store_elem(r, hg * 8u + i, d_col, o_acc[qi][dt][i]);
            }
        }
#else
        #pragma unroll
        for (unsigned dt = 0; dt < 4u; ++dt) {
            const unsigned d_base = warp * 32u + dt * 8u;
            store_elem(r, g, d_base + 2 * t4, o_acc[qi][dt][0]);
            store_elem(r, g, d_base + 2 * t4 + 1, o_acc[qi][dt][1]);
            store_elem(r, g + 8, d_base + 2 * t4, o_acc[qi][dt][2]);
            store_elem(r, g + 8, d_base + 2 * t4 + 1, o_acc[qi][dt][3]);
        }
#endif
        if (splits > 1 && tid < 16u) {
            const size_t p_idx = ((r * heads + h0 + tid) * splits + split);
            partial_ml[p_idx * 2 + 0] = smem_ml[qi][tid][0];
            partial_ml[p_idx * 2 + 1] = smem_ml[qi][tid][1];
        }
    }
}

// Low-LDS register-Q/S packed-GQA-16 FP16 WMMA verify kernel (`TILE_Q = 2..16`, 1 warp per query row).
// Keeps Q*scale, S (exact two-half sum s_lo + s_hi), softmax state, and O_acc in registers:
// LDS stays at 8.5 KiB CUDA / 11..28.5 KiB RDNA4, barriers drop to 4/tile, and TILE_Q=16 reads the
// entire KV cache in ONE single pass for d15 while remaining 100% bitwise identical to TILE_Q=1.
template<int TILE_Q, bool KV_Q8, bool IS_TREE>
__device__ __forceinline__ void muse_gqa_wmma_verify_body(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t cache_rows,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ rope_positions,
    const uint8_t* __restrict__ tree_ancestors,
    size_t window,
    const float* __restrict__ gate,
    size_t rows,
    size_t heads,
    size_t kv_heads,
    float scale,
    size_t splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    float* __restrict__ out,
    size_t split,
    size_t kvh,
    size_t row_base,
    bool runtime_tree,
    const int32_t* __restrict__ page_table,
    size_t page_table_len,
    uint32_t page_size) {
    constexpr unsigned THREADS = 32u * unsigned(TILE_Q);
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;   // 0..TILE_Q-1
    const unsigned lane = tid & 31u;  // 0..31
    const size_t r = row_base + warp;
    const size_t h0 = kvh * 16;

    const bool use_tree = IS_TREE && runtime_tree;
    const size_t tree_base = (use_tree && rows > 0 && positions[0] >= 0) ? size_t(positions[0]) : SIZE_MAX;
    size_t min_start = SIZE_MAX;
    size_t max_n_kv = 0;
    size_t my_start = 0;
    size_t my_n_kv = 0;
    #pragma unroll
    for (int qi = 0; qi < TILE_Q; ++qi) {
        const size_t ri = row_base + size_t(qi);
        if (ri < rows) {
            const int32_t pos_i = positions[ri];
            const int32_t rope_i = use_tree ? rope_positions[ri] : pos_i;
            const size_t nk = rope_i >= 0 ? size_t(rope_i) + 1 : 0;
            const size_t sp = (window > 0 && nk > window) ? (nk - window) : 0;
            if (unsigned(qi) == warp) {
                my_start = sp;
                my_n_kv = nk;
            }
            if (nk > sp) {
                if (sp < min_start) min_start = sp;
                if (nk > max_n_kv) max_n_kv = nk;
            }
        }
    }
    if (max_n_kv == 0) {
        if (splits == 1 && r < rows) {
            for (unsigned idx = lane; idx < 16u * 32u; idx += 32u) {
                const unsigned qh = idx >> 5;
                const unsigned d4 = (idx & 31u) << 2;
                *reinterpret_cast<float4*>(out + (r * heads + h0 + qh) * 128 + d4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const size_t min_tile = min_start >> 5;
    const size_t max_tile = (max_n_kv - 1) >> 5;
    const size_t split_mask = splits - 1;
    const size_t first_tile = min_tile + ((split - (min_tile & split_mask)) & split_mask);
    if (first_tile > max_tile) {
        return;
    }

#if defined(__HIPCC__)
    // Alias smem_p (<= 8 KiB, XOR-swizzled) into smem_kv (8.7 KiB) for both linear and tree verify (TILE_Q <= 8),
    // keeping total LDS at 18.9 KiB (linear) / 22.75 KiB (tree) so RDNA4 runs 2+ workgroups/CU without spilling.
    constexpr bool ALIAS_P = (TILE_Q <= 8);
    constexpr bool USE_VT = true;
    union SmemVerifyKvp {
        __half kv[32][GQA_WMMA_LD_D];
        __half p_alias[ALIAS_P ? TILE_Q : 1][ALIAS_P ? 16 : 1][ALIAS_P ? 32 : 1];
    };
    __shared__ __align__(16) SmemVerifyKvp smem_kvp;
    auto& smem_kv = smem_kvp.kv;
    __shared__ __align__(16) __half smem_p_sep[ALIAS_P ? 1 : TILE_Q][ALIAS_P ? 1 : 16][ALIAS_P ? 1 : GQA_WMMA_LD_K];
#else
    constexpr bool USE_VT = !IS_TREE;
    __shared__ __align__(16) __half smem_kv[32][GQA_WMMA_LD_D];
#endif
    __shared__ __align__(16) __half smem_v_t[USE_VT ? 128 : 1][USE_VT ? GQA_WMMA_LD_VT : 1];
    __shared__ __align__(16) __half smem_tree_kv[IS_TREE ? 16 : 1][IS_TREE ? GQA_WMMA_LD_D : 1];
#if defined(__HIPCC__)
    const unsigned hg = lane >> 4;
    const unsigned c = lane & 15u;
    gqa_wmma_half8 q_reg[8];
    gqa_wmma_float8 o_acc[8] = {};
    float m_run[8];
    float l_run[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_run[i] = -INFINITY;
        l_run[i] = 0.0f;
    }
    if (r < rows) {
        const float* q_ptr = q + (r * heads + h0 + c) * 128 + hg * 8;
        #pragma unroll
        for (unsigned step = 0; step < 8u; ++step) {
            const float4 f0 = *reinterpret_cast<const float4*>(q_ptr + step * 16);
            const float4 f1 = *reinterpret_cast<const float4*>(q_ptr + step * 16 + 4);
            const __half2 h01 = floats_to_half2_rn_sat(f0.x * scale, f0.y * scale);
            const __half2 h23 = floats_to_half2_rn_sat(f0.z * scale, f0.w * scale);
            const __half2 h45 = floats_to_half2_rn_sat(f1.x * scale, f1.y * scale);
            const __half2 h67 = floats_to_half2_rn_sat(f1.z * scale, f1.w * scale);
            __half raw[8];
            std::memcpy(&raw[0], &h01, 4);
            std::memcpy(&raw[2], &h23, 4);
            std::memcpy(&raw[4], &h45, 4);
            std::memcpy(&raw[6], &h67, 4);
            q_reg[step] = *reinterpret_cast<const gqa_wmma_half8*>(raw);
        }
    }
#else
    const unsigned g = lane >> 2;
    const unsigned t4 = lane & 3u;
    uint32_t q_reg[8][4];
    float o_acc[16][4] = {};
    float m_lo = -INFINITY, l_lo = 0.0f;
    float m_hi = -INFINITY, l_hi = 0.0f;
    if (r < rows) {
        const float* q0 = q + (r * heads + h0 + g) * 128 + 2u * t4;
        const float* q1 = q + (r * heads + h0 + g + 8) * 128 + 2u * t4;
        #pragma unroll
        for (unsigned step = 0; step < 8u; ++step) {
            const unsigned d0 = step * 16u;
            const float2 a0 = *reinterpret_cast<const float2*>(q0 + d0);
            const float2 a1 = *reinterpret_cast<const float2*>(q1 + d0);
            const float2 a2 = *reinterpret_cast<const float2*>(q0 + d0 + 8u);
            const float2 a3 = *reinterpret_cast<const float2*>(q1 + d0 + 8u);
            q_reg[step][0] = gqa_pack_f16(a0.x * scale, a0.y * scale);
            q_reg[step][1] = gqa_pack_f16(a1.x * scale, a1.y * scale);
            q_reg[step][2] = gqa_pack_f16(a2.x * scale, a2.y * scale);
            q_reg[step][3] = gqa_pack_f16(a3.x * scale, a3.y * scale);
        }
    }
#endif

    for (size_t tile = first_tile; tile <= max_tile; tile += splits) {
        const size_t k_base = tile << 5;
        const size_t tile_len = min(size_t(32), max_n_kv - k_base);
        const bool is_tree_tile = use_tree && (k_base + 32 > tree_base);
        const size_t hist_len = is_tree_tile ? ((tree_base > k_base) ? min(tile_len, tree_base - k_base) : 0) : tile_len;

        // Cooperative K load into smem_kv; when USE_VT is enabled (linear verify everywhere, and tree verify on
        // HIP RDNA4), load transposed history V into smem_v_t in the same phase before a single barrier
        // (2x HBM/GDDR6 MLP, fewer barriers/tile, and vectorized 128-bit RDNA4 / 32-bit CUDA PV LDS loads).
        if constexpr (KV_Q8) {
            for (unsigned idx = tid; idx < 32u * 8u; idx += THREADS) {
                const unsigned j = idx >> 3;
                const unsigned c8 = idx & 7u;
                __half* dst = &smem_kv[j][c8 * 16u];
                const size_t t = k_base + j;
                const size_t slot = (j < hist_len && t >= min_start)
                    ? muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size)
                    : cache_rows;
                if (slot < cache_rows) {
                    const size_t off = (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                    muse_q8_unpack16_to_half(static_cast<const uint8_t*>(k_cache) + off, c8, dst);
                    if constexpr (USE_VT) {
                        muse_q8_unpack16_to_vt(static_cast<const uint8_t*>(v_cache) + off, c8, j, smem_v_t);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (USE_VT) {
                        const unsigned d0 = c8 * 16u;
                        const __half zero_h = __float2half_rn(0.0f);
                        #pragma unroll
                        for (unsigned m = 0; m < 16u; ++m) smem_v_t[d0 + m][j] = zero_h;
                    }
                }
            }
            if constexpr (IS_TREE) {
                if (is_tree_tile) {
                    for (unsigned idx = tid; idx < unsigned(rows) * 8u; idx += THREADS) {
                        const unsigned m = idx >> 3;
                        const unsigned c8 = idx & 7u;
                        const size_t t = tree_base + m;
                        const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                        __half* dst = &smem_tree_kv[m][c8 * 16u];
                        if (slot < cache_rows) {
                            const uint8_t* kp = static_cast<const uint8_t*>(k_cache) + (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                            muse_q8_unpack16_to_half(kp, c8, dst);
                        } else {
                            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            }
        } else {
            for (unsigned idx = tid; idx < 32u * 16u; idx += THREADS) {
                const unsigned j = idx >> 4;
                const unsigned d8 = (idx & 15u) << 3;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (j < hist_len) {
                    const size_t t = k_base + j;
                    if (t >= min_start) {
                        const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                        if (slot < cache_rows) {
                            const size_t off = (slot * kv_heads + kvh) * 128 + d8;
                            kv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache) + off);
                            if constexpr (USE_VT) {
                                vv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache) + off);
                            }
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&smem_kv[j][d8]) = kv;
                if constexpr (USE_VT) {
                    muse_store_u4_to_vt(vv, d8, j, smem_v_t);
                }
            }
            if constexpr (IS_TREE) {
                if (is_tree_tile) {
                    for (unsigned idx = tid; idx < unsigned(rows) * 16u; idx += THREADS) {
                        const unsigned m = idx >> 4;
                        const unsigned d8 = (idx & 15u) << 3;
                        const size_t t = tree_base + m;
                        const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                        *reinterpret_cast<uint4*>(&smem_tree_kv[m][d8]) = (slot < cache_rows)
                            ? *reinterpret_cast<const uint4*>(
                                static_cast<const __half*>(k_cache) + (slot * kv_heads + kvh) * 128 + d8)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        __syncthreads();

        auto kv_row = [&](unsigned j) -> const __half* {
            if constexpr (IS_TREE) {
                if (is_tree_tile) {
                    const size_t tk = k_base + j;
                    if (tk >= tree_base && tk < my_n_kv) {
                        const unsigned anc = unsigned(tree_ancestors[r * 16u + unsigned(tk - tree_base)]);
                        return smem_tree_kv[anc];
                    }
                }
            }
            return smem_kv[j];
        };

        const bool active = (r < rows) && (k_base + tile_len > my_start) && (k_base < my_n_kv);
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
        gqa_wmma_float8 s0 = {}, s1 = {};
        if (active) {
            // Two-half d=0..63 and d=64..127 accumulation matches TILE_Q=1 bit-for-bit,
            // accumulating half-0 then half-1 sequentially per key-tile to cut peak VGPRs by 16.
            const _Float16* k0 = reinterpret_cast<const _Float16*>(kv_row(c) + hg * 8u);
            const _Float16* k1 = reinterpret_cast<const _Float16*>(kv_row(16u + c) + hg * 8u);
            {
                gqa_wmma_float8 lo = {}, hi = {};
                #pragma unroll
                for (unsigned step = 0; step < 4u; ++step) {
                    const gqa_wmma_half8 b0 = *reinterpret_cast<const gqa_wmma_half8*>(k0 + step * 16);
                    lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[step], b0, lo);
                }
                #pragma unroll
                for (unsigned step = 4u; step < 8u; ++step) {
                    const gqa_wmma_half8 b0 = *reinterpret_cast<const gqa_wmma_half8*>(k0 + step * 16);
                    hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[step], b0, hi);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) s0[i] = lo[i] + hi[i];
            }
            {
                gqa_wmma_float8 lo = {}, hi = {};
                #pragma unroll
                for (unsigned step = 0; step < 4u; ++step) {
                    const gqa_wmma_half8 b1 = *reinterpret_cast<const gqa_wmma_half8*>(k1 + step * 16);
                    lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[step], b1, lo);
                }
                #pragma unroll
                for (unsigned step = 4u; step < 8u; ++step) {
                    const gqa_wmma_half8 b1 = *reinterpret_cast<const gqa_wmma_half8*>(k1 + step * 16);
                    hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[step], b1, hi);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) s1[i] = lo[i] + hi[i];
            }
        }
        if constexpr (ALIAS_P) {
            __syncthreads();
        }
        if (active) {
            const size_t tk0 = k_base + c;
            const size_t tk1 = k_base + 16u + c;
            const bool vk0 = (c < tile_len) && (tk0 >= my_start) && (tk0 < my_n_kv);
            const bool vk1 = (16u + c < tile_len) && (tk1 >= my_start) && (tk1 < my_n_kv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sv0 = vk0 ? s0[i] : -INFINITY;
                const float sv1 = vk1 ? s1[i] : -INFINITY;
                float tmax = fmaxf(sv0, sv1);
                #pragma unroll
                for (unsigned off = 8; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor(tmax, off, 32));
                }
                float p0 = 0.0f, p1 = 0.0f;
                if (tmax != -INFINITY) {
                    const float m_old = m_run[i];
                    const float m_new = fmaxf(m_old, tmax);
                    const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                    p0 = vk0 ? expf(sv0 - m_new) : 0.0f;
                    p1 = vk1 ? expf(sv1 - m_new) : 0.0f;
                    // Exact off=16 (p0+p1), 8, 4, 2, 1 reduction tree matching TILE_Q=1 bit-for-bit!
                    float tile_l = p0 + p1;
                    #pragma unroll
                    for (unsigned off = 8; off > 0; off >>= 1) {
                        tile_l += __shfl_xor(tile_l, off, 32);
                    }
                    #pragma unroll
                    for (unsigned dt = 0; dt < 8u; ++dt) {
                        o_acc[dt][i] *= alpha;
                    }
                    m_run[i] = m_new;
                    l_run[i] = fmaf(l_run[i], alpha, tile_l);
                }
                if constexpr (ALIAS_P) {
                    const unsigned row = hg * 8u + unsigned(i);
                    const unsigned swz = (row & 3u) << 3;
                    smem_kvp.p_alias[warp][row][c ^ swz] = __float2half_rn(p0);
                    smem_kvp.p_alias[warp][row][(16u + c) ^ swz] = __float2half_rn(p1);
                } else {
                    smem_p_sep[warp][hg * 8u + i][c] = __float2half_rn(p0);
                    smem_p_sep[warp][hg * 8u + i][16u + c] = __float2half_rn(p1);
                }
            }
        }
#else
        (void)smem_p_sep; (void)q_reg; (void)kv_row;
#endif
        if constexpr (IS_TREE) {
            if (is_tree_tile) {
                __syncthreads();
            } else {
                __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
            }
        } else {
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        }
#else
        uint32_t p_reg[2][4] = {};
        if (active) {
            // Exact two-half d=0..63 + d=64..127 sum matching TILE_Q=1 bit-for-bit.
            // Accumulate s_hi one kn-tile at a time and fold in-place into s_tot to cut 28 live regs.
            float s_tot[4][4] = {};
            const __half* k_ptr[4];
            #pragma unroll
            for (unsigned kn = 0; kn < 4u; ++kn) {
                k_ptr[kn] = kv_row(kn * 8u + g);
            }
            #pragma unroll
            for (unsigned step = 0; step < 4u; ++step) {
                const unsigned d0 = step * 16u;
                #pragma unroll
                for (unsigned kn = 0; kn < 4u; ++kn) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_ptr[kn] + d0 + 2u * t4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_ptr[kn] + d0 + 8u + 2u * t4);
                    gqa_wmma_mma16(s_tot[kn], q_reg[step][0], q_reg[step][1], q_reg[step][2], q_reg[step][3], b0, b1);
                }
            }
            float tmax_lo = -INFINITY;
            float tmax_hi = -INFINITY;
            bool valid_pair[4][2];
            #pragma unroll
            for (unsigned kn = 0; kn < 4u; ++kn) {
                float s_hi[4] = {};
                #pragma unroll
                for (unsigned step = 4u; step < 8u; ++step) {
                    const unsigned d0 = step * 16u;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_ptr[kn] + d0 + 2u * t4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_ptr[kn] + d0 + 8u + 2u * t4);
                    gqa_wmma_mma16(s_hi, q_reg[step][0], q_reg[step][1], q_reg[step][2], q_reg[step][3], b0, b1);
                }
                const unsigned j0 = kn * 8u + 2u * t4;
                const unsigned j1 = j0 + 1u;
                const size_t tk0 = k_base + j0;
                const size_t tk1 = k_base + j1;
                const bool v0 = (j0 < tile_len) && (tk0 >= my_start) && (tk0 < my_n_kv);
                const bool v1 = (j1 < tile_len) && (tk1 >= my_start) && (tk1 < my_n_kv);
                valid_pair[kn][0] = v0;
                valid_pair[kn][1] = v1;
                s_tot[kn][0] = v0 ? (s_tot[kn][0] + s_hi[0]) : -INFINITY;
                s_tot[kn][1] = v1 ? (s_tot[kn][1] + s_hi[1]) : -INFINITY;
                s_tot[kn][2] = v0 ? (s_tot[kn][2] + s_hi[2]) : -INFINITY;
                s_tot[kn][3] = v1 ? (s_tot[kn][3] + s_hi[3]) : -INFINITY;
                tmax_lo = fmaxf(tmax_lo, fmaxf(s_tot[kn][0], s_tot[kn][1]));
                tmax_hi = fmaxf(tmax_hi, fmaxf(s_tot[kn][2], s_tot[kn][3]));
            }
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffu, tmax_lo, 2));
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffu, tmax_lo, 1));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffu, tmax_hi, 2));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffu, tmax_hi, 1));

            float p_lo[4][2] = {};
            float p_hi[4][2] = {};
            if (tmax_lo != -INFINITY) {
                const float m_new = fmaxf(m_lo, tmax_lo);
                const float alpha = (m_lo == -INFINITY) ? 0.0f : expf(m_lo - m_new);
                #pragma unroll
                for (unsigned kn = 0; kn < 4u; ++kn) {
                    p_lo[kn][0] = valid_pair[kn][0] ? expf(s_tot[kn][0] - m_new) : 0.0f;
                    p_lo[kn][1] = valid_pair[kn][1] ? expf(s_tot[kn][1] - m_new) : 0.0f;
                }
                // Exact off=16, 8, 4, 2, 1 binary reduction tree matching TILE_Q=1 bit-for-bit!
                float e0 = (p_lo[0][0] + p_lo[2][0]) + (p_lo[1][0] + p_lo[3][0]);
                float e1 = (p_lo[0][1] + p_lo[2][1]) + (p_lo[1][1] + p_lo[3][1]);
                e0 += __shfl_xor_sync(0xffffffffu, e0, 2);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 2);
                e0 += __shfl_xor_sync(0xffffffffu, e0, 1);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 1);
                const float tl = e0 + e1;
                #pragma unroll
                for (unsigned dt = 0; dt < 16u; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
                m_lo = m_new;
                l_lo = fmaf(l_lo, alpha, tl);
            }
            if (tmax_hi != -INFINITY) {
                const float m_new = fmaxf(m_hi, tmax_hi);
                const float alpha = (m_hi == -INFINITY) ? 0.0f : expf(m_hi - m_new);
                #pragma unroll
                for (unsigned kn = 0; kn < 4u; ++kn) {
                    p_hi[kn][0] = valid_pair[kn][0] ? expf(s_tot[kn][2] - m_new) : 0.0f;
                    p_hi[kn][1] = valid_pair[kn][1] ? expf(s_tot[kn][3] - m_new) : 0.0f;
                }
                float e0 = (p_hi[0][0] + p_hi[2][0]) + (p_hi[1][0] + p_hi[3][0]);
                float e1 = (p_hi[0][1] + p_hi[2][1]) + (p_hi[1][1] + p_hi[3][1]);
                e0 += __shfl_xor_sync(0xffffffffu, e0, 2);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 2);
                e0 += __shfl_xor_sync(0xffffffffu, e0, 1);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 1);
                const float tl = e0 + e1;
                #pragma unroll
                for (unsigned dt = 0; dt < 16u; ++dt) {
                    o_acc[dt][2] *= alpha;
                    o_acc[dt][3] *= alpha;
                }
                m_hi = m_new;
                l_hi = fmaf(l_hi, alpha, tl);
            }
            #pragma unroll
            for (unsigned ks = 0; ks < 2u; ++ks) {
                const unsigned kn0 = ks * 2u;
                p_reg[ks][0] = gqa_pack_f16(p_lo[kn0][0], p_lo[kn0][1]);
                p_reg[ks][1] = gqa_pack_f16(p_hi[kn0][0], p_hi[kn0][1]);
                p_reg[ks][2] = gqa_pack_f16(p_lo[kn0 + 1u][0], p_lo[kn0 + 1u][1]);
                p_reg[ks][3] = gqa_pack_f16(p_hi[kn0 + 1u][0], p_hi[kn0 + 1u][1]);
            }
        }
        if constexpr (IS_TREE) {
            __syncthreads();
        }
#endif

        // When USE_VT is true (linear verify everywhere + tree verify on HIP RDNA4), history V is already
        // in smem_v_t; on tree boundary tiles only smem_tree_kv[0..rows) needs tree V (smem_kvp holds p_alias).
        // When !USE_VT (CUDA tree verify), reload both history V (smem_kv) and tree V (smem_tree_kv).
        if constexpr (IS_TREE) {
            if constexpr (USE_VT) {
                if (is_tree_tile) {
                    if constexpr (KV_Q8) {
                        for (unsigned idx = tid; idx < unsigned(rows) * 8u; idx += THREADS) {
                            const unsigned m = idx >> 3;
                            const unsigned c8 = idx & 7u;
                            const size_t t = tree_base + m;
                            const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                            __half* dst = &smem_tree_kv[m][c8 * 16u];
                            if (slot < cache_rows) {
                                const uint8_t* vp = static_cast<const uint8_t*>(v_cache) + (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                                muse_q8_unpack16_to_half(vp, c8, dst);
                            } else {
                                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    } else {
                        for (unsigned idx = tid; idx < unsigned(rows) * 16u; idx += THREADS) {
                            const unsigned m = idx >> 4;
                            const unsigned d8 = (idx & 15u) << 3;
                            const size_t t = tree_base + m;
                            const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                            *reinterpret_cast<uint4*>(&smem_tree_kv[m][d8]) = (slot < cache_rows)
                                ? *reinterpret_cast<const uint4*>(
                                    static_cast<const __half*>(v_cache) + (slot * kv_heads + kvh) * 128 + d8)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    __syncthreads();
                }
            } else {
                if constexpr (KV_Q8) {
                    for (unsigned idx = tid; idx < 32u * 8u; idx += THREADS) {
                        const unsigned j = idx >> 3;
                        const unsigned c8 = idx & 7u;
                        __half* dst = &smem_kv[j][c8 * 16u];
                        const size_t t = k_base + j;
                        const size_t slot = (j < hist_len && t >= min_start)
                            ? muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size)
                            : cache_rows;
                        if (slot < cache_rows) {
                            const uint8_t* vp = static_cast<const uint8_t*>(v_cache) + (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                            muse_q8_unpack16_to_half(vp, c8, dst);
                        } else {
                            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    if (is_tree_tile) {
                        for (unsigned idx = tid; idx < unsigned(rows) * 8u; idx += THREADS) {
                            const unsigned m = idx >> 3;
                            const unsigned c8 = idx & 7u;
                            const size_t t = tree_base + m;
                            const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                            __half* dst = &smem_tree_kv[m][c8 * 16u];
                            if (slot < cache_rows) {
                                const uint8_t* vp = static_cast<const uint8_t*>(v_cache) + (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                                muse_q8_unpack16_to_half(vp, c8, dst);
                            } else {
                                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                } else {
                    for (unsigned idx = tid; idx < 32u * 16u; idx += THREADS) {
                        const unsigned j = idx >> 4;
                        const unsigned d8 = (idx & 15u) << 3;
                        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                        if (j < hist_len) {
                            const size_t t = k_base + j;
                            if (t >= min_start) {
                                const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                                if (slot < cache_rows) {
                                    vv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache) + (slot * kv_heads + kvh) * 128 + d8);
                                }
                            }
                        }
                        *reinterpret_cast<uint4*>(&smem_kv[j][d8]) = vv;
                    }
                    if (is_tree_tile) {
                        for (unsigned idx = tid; idx < unsigned(rows) * 16u; idx += THREADS) {
                            const unsigned m = idx >> 4;
                            const unsigned d8 = (idx & 15u) << 3;
                            const size_t t = tree_base + m;
                            const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                            *reinterpret_cast<uint4*>(&smem_tree_kv[m][d8]) = (slot < cache_rows)
                                ? *reinterpret_cast<const uint4*>(
                                    static_cast<const __half*>(v_cache) + (slot * kv_heads + kvh) * 128 + d8)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (active) {
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
            const unsigned swz_c = (c & 3u) << 3;
            #pragma unroll
            for (unsigned ks = 0; ks < 2u; ++ks) {
                const gqa_wmma_half8 a = ALIAS_P
                    ? *reinterpret_cast<const gqa_wmma_half8*>(&smem_kvp.p_alias[warp][c][(ks * 16u + hg * 8u) ^ swz_c])
                    : *reinterpret_cast<const gqa_wmma_half8*>(&smem_p_sep[warp][c][ks * 16u + hg * 8u]);
                const unsigned k_lo = ks * 16u + hg * 8u;
                if constexpr (!IS_TREE) {
                    #pragma unroll
                    for (unsigned dt = 0; dt < 8u; ++dt) {
                        const unsigned d_col = dt * 16u + c;
                        const gqa_wmma_half8 b = *reinterpret_cast<const gqa_wmma_half8*>(&smem_v_t[d_col][k_lo]);
                        o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, o_acc[dt]);
                    }
                } else if (!is_tree_tile) {
                    // History-only tile: identical vectorized 128-bit LDS read from smem_v_t.
                    #pragma unroll
                    for (unsigned dt = 0; dt < 8u; ++dt) {
                        const unsigned d_col = dt * 16u + c;
                        const gqa_wmma_half8 b = *reinterpret_cast<const gqa_wmma_half8*>(&smem_v_t[d_col][k_lo]);
                        o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, o_acc[dt]);
                    }
                } else {
                    // Boundary tile straddling tree_base: tree positions (`tree_base <= tk < my_n_kv`) read
                    // smem_tree_kv[anc]; history and OOB (`tk >= my_n_kv`) read smem_v_t (zero-initialized OOB).
                    const _Float16* tr[8];
                    #pragma unroll
                    for (unsigned vi = 0; vi < 8u; ++vi) {
                        const size_t tk = k_base + k_lo + vi;
                        const bool in_tree = (tk >= tree_base) && (tk < my_n_kv);
                        tr[vi] = in_tree
                            ? reinterpret_cast<const _Float16*>(
                                smem_tree_kv[unsigned(tree_ancestors[r * 16u + unsigned(tk - tree_base)])])
                            : nullptr;
                    }
                    #pragma unroll
                    for (unsigned dt = 0; dt < 8u; ++dt) {
                        const unsigned d_col = dt * 16u + c;
                        const _Float16* vt_row = reinterpret_cast<const _Float16*>(&smem_v_t[d_col][k_lo]);
                        const gqa_wmma_half8 b = {
                            tr[0] ? tr[0][d_col] : vt_row[0],
                            tr[1] ? tr[1][d_col] : vt_row[1],
                            tr[2] ? tr[2][d_col] : vt_row[2],
                            tr[3] ? tr[3][d_col] : vt_row[3],
                            tr[4] ? tr[4][d_col] : vt_row[4],
                            tr[5] ? tr[5][d_col] : vt_row[5],
                            tr[6] ? tr[6][d_col] : vt_row[6],
                            tr[7] ? tr[7][d_col] : vt_row[7],
                        };
                        o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, o_acc[dt]);
                    }
                }
            }
#endif
#else
            #pragma unroll
            for (unsigned ks = 0; ks < 2u; ++ks) {
                const unsigned k0 = ks * 16u;
                if constexpr (!IS_TREE) {
                    const unsigned ko0 = k0 + 2u * t4;
                    const unsigned ko1 = k0 + 8u + 2u * t4;
                    #pragma unroll
                    for (unsigned dt = 0; dt < 16u; ++dt) {
                        const unsigned d_col = dt * 8u + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_v_t[d_col][ko0]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_v_t[d_col][ko1]);
                        gqa_wmma_mma16(o_acc[dt], p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1);
                    }
                } else {
                    const __half* vr0 = kv_row(k0 + 2u * t4);
                    const __half* vr1 = kv_row(k0 + 2u * t4 + 1u);
                    const __half* vr2 = kv_row(k0 + 8u + 2u * t4);
                    const __half* vr3 = kv_row(k0 + 9u + 2u * t4);
                    #pragma unroll
                    for (unsigned dt = 0; dt < 16u; ++dt) {
                        const unsigned d_col = dt * 8u + g;
                        const __half2 vh0 = __halves2half2(vr0[d_col], vr1[d_col]);
                        const __half2 vh1 = __halves2half2(vr2[d_col], vr3[d_col]);
                        uint32_t b0, b1;
                        std::memcpy(&b0, &vh0, 4);
                        std::memcpy(&b1, &vh1, 4);
                        gqa_wmma_mma16(o_acc[dt], p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1);
                    }
                }
            }
#endif
        }
        __syncthreads();
    }

    if (r < rows) {
        auto store_elem = [&](unsigned qh, unsigned d_col, float val, float lv) {
            if (splits == 1) {
                float ov = (lv > 0.0f) ? (val / lv) : 0.0f;
                const size_t out_idx = (r * heads + h0 + qh) * 128 + d_col;
                if (gate) {
                    const float gv = gate[out_idx];
                    ov *= 1.0f / (1.0f + expf(-gv));
                }
                out[out_idx] = ov;
            } else {
                const size_t p_idx = ((r * heads + h0 + qh) * splits + split);
                partial_out[p_idx * 128 + d_col] = val;
            }
        };
#if defined(__HIPCC__)
        #pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            #pragma unroll
            for (unsigned dt = 0; dt < 8u; ++dt) {
                store_elem(hg * 8u + i, dt * 16u + c, o_acc[dt][i], l_run[i]);
            }
            if (splits > 1 && c == 0u) {
                const size_t p_idx = ((r * heads + h0 + hg * 8u + i) * splits + split);
                partial_ml[p_idx * 2 + 0] = m_run[i];
                partial_ml[p_idx * 2 + 1] = l_run[i];
            }
        }
#else
        #pragma unroll
        for (unsigned dt = 0; dt < 16u; ++dt) {
            const unsigned d_base = dt * 8u;
            store_elem(g,     d_base + 2u * t4,      o_acc[dt][0], l_lo);
            store_elem(g,     d_base + 2u * t4 + 1u, o_acc[dt][1], l_lo);
            store_elem(g + 8, d_base + 2u * t4,      o_acc[dt][2], l_hi);
            store_elem(g + 8, d_base + 2u * t4 + 1u, o_acc[dt][3], l_hi);
        }
        if (splits > 1 && t4 == 0u) {
            const size_t p0 = ((r * heads + h0 + g) * splits + split);
            const size_t p1 = ((r * heads + h0 + g + 8u) * splits + split);
            partial_ml[p0 * 2 + 0] = m_lo;
            partial_ml[p0 * 2 + 1] = l_lo;
            partial_ml[p1 * 2 + 0] = m_hi;
            partial_ml[p1 * 2 + 1] = l_hi;
        }
#endif
    }
}

template<int TILE_Q, bool KV_Q8, bool IS_TREE>
__global__ void __launch_bounds__(32 * TILE_Q) muse_gqa_wmma_verify_kernel(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t cache_rows,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ rope_positions,
    const uint8_t* __restrict__ tree_ancestors,
    size_t window,
    const float* __restrict__ gate,
    size_t rows,
    size_t heads,
    size_t kv_heads,
    float scale,
    size_t splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    float* __restrict__ out,
    const int32_t* __restrict__ page_table,
    size_t page_table_len,
    uint32_t page_size) {
    SD_KERNEL_ACQUIRE;
    muse_gqa_wmma_verify_body<TILE_Q, KV_Q8, IS_TREE>(
        q, k_cache, v_cache, cache_rows, positions, rope_positions, tree_ancestors, window, gate,
        rows, heads, kv_heads, scale, splits, partial_out, partial_ml, out,
        blockIdx.x, blockIdx.y, size_t(blockIdx.z) * TILE_Q, IS_TREE,
        page_table, page_table_len, page_size);
}

template<int TILE_Q, bool KV_Q8, bool HAS_TREE>
__global__ void __launch_bounds__(32 * TILE_Q) muse_gqa_wmma_verify_batched_kernel(
    const float* __restrict__ q,
    const sd_muse_slot_attn_desc* __restrict__ descs,
    size_t q_tiles_per_slot,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ rope_positions,
    const uint8_t* __restrict__ tree_ancestors,
    size_t window,
    const float* __restrict__ gate,
    size_t heads,
    size_t kv_heads,
    float scale,
    size_t splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t slot_idx = size_t(blockIdx.z) / q_tiles_per_slot;
    const size_t q_tile = size_t(blockIdx.z) % q_tiles_per_slot;
    const sd_muse_slot_attn_desc desc = descs[slot_idx];
    const size_t rows = size_t(desc.rows);
    const size_t row_base = q_tile * TILE_Q;
    if (row_base >= rows) return;
    const size_t row_off = size_t(desc.row_off);
    const bool slot_is_tree = HAS_TREE && ((desc.flags & 2u) != 0u) && (rows > 1);
    muse_gqa_wmma_verify_body<TILE_Q, KV_Q8, HAS_TREE>(
        q + row_off * heads * 128,
        desc.k_cache,
        desc.v_cache,
        size_t(desc.cache_rows),
        positions + row_off,
        slot_is_tree ? (rope_positions + row_off) : nullptr,
        slot_is_tree ? (tree_ancestors + row_off * 16) : nullptr,
        window,
        gate ? (gate + row_off * heads * 128) : nullptr,
        rows,
        heads,
        kv_heads,
        scale,
        splits,
        partial_out ? (partial_out + row_off * heads * splits * 128) : nullptr,
        partial_ml ? (partial_ml + row_off * heads * splits * 2) : nullptr,
        out + row_off * heads * 128,
        blockIdx.x,
        blockIdx.y,
        row_base,
        slot_is_tree,
        desc.page_table,
        size_t(desc.page_table_len),
        desc.page_size);
}

// Fused FlashAttention-2 WMMA / Tensor-Core prefill kernel (q_per_kv == 16, head_dim == 128).
// 256 threads = 8 warps = 8 query rows per CTA (1 warp owns all 16 Q heads of one query row,
// sharing 32-key K/V LDS loads across 128 query vectors). Scaled Q (FP16) and O_acc (FP32) stay
// in registers (17 KiB CUDA / 27 KiB RDNA4), with zero scratch traffic and batch-invariant tiles.
template<bool KV_Q8>
__global__ void __launch_bounds__(256) muse_gqa_prefill_wmma_kernel(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t cache_rows,
    const int32_t* __restrict__ positions,
    size_t window,
    const float* __restrict__ gate,
    size_t rows,
    size_t heads,
    size_t kv_heads,
    float scale,
    float* __restrict__ out,
    const int32_t* __restrict__ page_table,
    size_t page_table_len,
    uint32_t page_size) {
    SD_KERNEL_ACQUIRE;
    // Reverse causal row-tile launch order so the heaviest trailing query tiles start first and
    // light leading tiles backfill the tail across CUs/SMs.
    const size_t row_base = size_t(gridDim.x - 1u - blockIdx.x) * 8;
    const size_t kvh = blockIdx.y;
    const size_t h0 = kvh * 16;
    const unsigned tid = threadIdx.x; // 0..255
    const unsigned warp = tid >> 5;   // 0..7
    const unsigned lane = tid & 31u;  // 0..31
    const size_t r = row_base + warp;

    size_t min_start = SIZE_MAX;
    size_t max_n_kv = 0;
    size_t my_start = 0;
    size_t my_n_kv = 0;
    #pragma unroll
    for (unsigned qi = 0; qi < 8u; ++qi) {
        const size_t ri = row_base + qi;
        if (ri < rows) {
            const int32_t pos_i = positions[ri];
            const size_t nk = pos_i >= 0 ? size_t(pos_i) + 1 : 0;
            const size_t sp = (window > 0 && nk > window) ? (nk - window) : 0;
            if (qi == warp) {
                my_start = sp;
                my_n_kv = nk;
            }
            if (nk > sp) {
                if (sp < min_start) min_start = sp;
                if (nk > max_n_kv) max_n_kv = nk;
            }
        }
    }
    if (max_n_kv == 0) {
        if (r < rows) {
            for (unsigned idx = lane; idx < 16u * 32u; idx += 32u) {
                const unsigned qh = idx >> 5;
                const unsigned d4 = (idx & 31u) << 2;
                *reinterpret_cast<float4*>(out + (r * heads + h0 + qh) * 128 + d4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

#if defined(__HIPCC__)
    // Alias smem_p (8 KiB, XOR-swizzled) into smem_k (8.7 KiB), cutting total LDS from
    // 29.2 KiB down to 18.9 KiB so RDNA4 fits 3 workgroups/CU (24 waves/CU, +50% occupancy).
    union SmemPrefillKp {
        __half k[32][GQA_WMMA_LD_D];
        __half p[8][16][32];
    };
    __shared__ __align__(16) SmemPrefillKp smem_kp;
    auto& smem_k = smem_kp.k;
    auto& smem_p = smem_kp.p;
#else
    __shared__ __align__(16) __half smem_k[32][GQA_WMMA_LD_D];
#endif
    __shared__ __align__(16) __half smem_v_t[128][GQA_WMMA_LD_VT];
#if defined(__HIPCC__)
    const unsigned hg = lane >> 4; // 0..1
    const unsigned c = lane & 15u; // 0..15
    gqa_wmma_half8 q_reg[8];
    gqa_wmma_float8 o_acc[8] = {};
    float m_run[8];
    float l_run[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_run[i] = -INFINITY;
        l_run[i] = 0.0f;
    }
    if (r < rows) {
        const float* q_ptr = q + (r * heads + h0 + c) * 128 + hg * 8;
        #pragma unroll
        for (unsigned step = 0; step < 8u; ++step) {
            const float4 f0 = *reinterpret_cast<const float4*>(q_ptr + step * 16);
            const float4 f1 = *reinterpret_cast<const float4*>(q_ptr + step * 16 + 4);
            q_reg[step] = {
                _Float16(f0.x * scale), _Float16(f0.y * scale),
                _Float16(f0.z * scale), _Float16(f0.w * scale),
                _Float16(f1.x * scale), _Float16(f1.y * scale),
                _Float16(f1.z * scale), _Float16(f1.w * scale),
            };
        }
    }
#else
    const unsigned g = lane >> 2;  // 0..7
    const unsigned t4 = lane & 3u; // 0..3
    uint32_t q_reg[8][4];
    float o_acc[16][4] = {};
    float m_lo = -INFINITY, l_lo = 0.0f;
    float m_hi = -INFINITY, l_hi = 0.0f;
    if (r < rows) {
        const float* q0 = q + (r * heads + h0 + g) * 128 + 2u * t4;
        const float* q1 = q + (r * heads + h0 + g + 8) * 128 + 2u * t4;
        #pragma unroll
        for (unsigned step = 0; step < 8u; ++step) {
            const unsigned d0 = step * 16u;
            const float2 a0 = *reinterpret_cast<const float2*>(q0 + d0);
            const float2 a1 = *reinterpret_cast<const float2*>(q1 + d0);
            const float2 a2 = *reinterpret_cast<const float2*>(q0 + d0 + 8u);
            const float2 a3 = *reinterpret_cast<const float2*>(q1 + d0 + 8u);
            q_reg[step][0] = gqa_pack_f16(a0.x * scale, a0.y * scale);
            q_reg[step][1] = gqa_pack_f16(a1.x * scale, a1.y * scale);
            q_reg[step][2] = gqa_pack_f16(a2.x * scale, a2.y * scale);
            q_reg[step][3] = gqa_pack_f16(a3.x * scale, a3.y * scale);
        }
    }
#endif

    const size_t min_tile = min_start >> 5;
    const size_t max_tile = (max_n_kv - 1) >> 5;
    for (size_t tile = min_tile; tile <= max_tile; ++tile) {
        const size_t k_base = tile << 5;
        const size_t tile_len = min(size_t(32), max_n_kv - k_base);

        // Cooperative K & transposed V load into smem_k / smem_v_t (Q8_0: 1 K + 1 V uint4/thread; FP16: 2 K + 2 V).
        if constexpr (KV_Q8) {
            const unsigned j = tid >> 3;
            const unsigned c8 = tid & 7u;
            __half* dst_k = &smem_k[j][c8 * 16u];
            const size_t t = k_base + j;
            const size_t slot = (j < tile_len && t >= min_start)
                ? muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size)
                : cache_rows;
            if (slot < cache_rows) {
                const size_t off = (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
                muse_q8_unpack16_to_half(static_cast<const uint8_t*>(k_cache) + off, c8, dst_k);
                muse_q8_unpack16_to_vt(static_cast<const uint8_t*>(v_cache) + off, c8, j, smem_v_t);
            } else {
                *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_k + 8) = make_uint4(0u, 0u, 0u, 0u);
                const unsigned d0 = c8 * 16u;
                const __half zero_h = __float2half_rn(0.0f);
                #pragma unroll
                for (unsigned m = 0; m < 16u; ++m) smem_v_t[d0 + m][j] = zero_h;
            }
        } else {
            for (unsigned idx = tid; idx < 32u * 16u; idx += 256u) {
                const unsigned j = idx >> 4;
                const unsigned d8 = (idx & 15u) << 3;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (j < tile_len) {
                    const size_t t = k_base + j;
                    if (t >= min_start) {
                        const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
                        if (slot < cache_rows) {
                            const size_t base = (slot * kv_heads + kvh) * 128 + d8;
                            kv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache) + base);
                            vv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache) + base);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&smem_k[j][d8]) = kv;
                muse_store_u4_to_vt(vv, d8, j, smem_v_t);
            }
        }
        __syncthreads();

        const bool active = (r < rows) && (k_base + tile_len > my_start) && (k_base < my_n_kv);
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
        gqa_wmma_float8 s0 = {}, s1 = {};
        if (active) {
            const _Float16* k0 = reinterpret_cast<const _Float16*>(&smem_k[c][hg * 8]);
            const _Float16* k1 = reinterpret_cast<const _Float16*>(&smem_k[16u + c][hg * 8]);
            #pragma unroll
            for (unsigned step = 0; step < 8u; ++step) {
                const gqa_wmma_half8 b0 = *reinterpret_cast<const gqa_wmma_half8*>(k0 + step * 16);
                const gqa_wmma_half8 b1 = *reinterpret_cast<const gqa_wmma_half8*>(k1 + step * 16);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[step], b0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[step], b1, s1);
            }
        }
        __syncthreads();
        if (active) {
            const size_t tk0 = k_base + c;
            const size_t tk1 = k_base + 16u + c;
            const bool vk0 = (c < tile_len) && (tk0 >= my_start) && (tk0 < my_n_kv);
            const bool vk1 = (16u + c < tile_len) && (tk1 >= my_start) && (tk1 < my_n_kv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sv0 = vk0 ? s0[i] : -INFINITY;
                const float sv1 = vk1 ? s1[i] : -INFINITY;
                float tmax = fmaxf(sv0, sv1);
                #pragma unroll
                for (unsigned off = 8; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor(tmax, off, 32));
                }
                float p0 = 0.0f, p1 = 0.0f;
                if (tmax != -INFINITY) {
                    const float m_old = m_run[i];
                    const float m_new = fmaxf(m_old, tmax);
                    const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                    p0 = vk0 ? expf(sv0 - m_new) : 0.0f;
                    p1 = vk1 ? expf(sv1 - m_new) : 0.0f;
                    float tile_l = p0 + p1;
                    #pragma unroll
                    for (unsigned off = 8; off > 0; off >>= 1) {
                        tile_l += __shfl_xor(tile_l, off, 32);
                    }
                    #pragma unroll
                    for (unsigned dt = 0; dt < 8u; ++dt) {
                        o_acc[dt][i] *= alpha;
                    }
                    m_run[i] = m_new;
                    l_run[i] = fmaf(l_run[i], alpha, tile_l);
                }
                const unsigned row = hg * 8u + unsigned(i);
                const unsigned swz = (row & 3u) << 3;
                smem_p[warp][row][c ^ swz] = __float2half_rn(p0);
                smem_p[warp][row][(16u + c) ^ swz] = __float2half_rn(p1);
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        if (active) {
            const unsigned swz_c = (c & 3u) << 3;
            #pragma unroll
            for (unsigned ks = 0; ks < 2u; ++ks) {
                const gqa_wmma_half8 a = *reinterpret_cast<const gqa_wmma_half8*>(&smem_p[warp][c][(ks * 16u + hg * 8u) ^ swz_c]);
                const unsigned k_lo = ks * 16u + hg * 8u;
                #pragma unroll
                for (unsigned dt = 0; dt < 8u; ++dt) {
                    const unsigned d_col = dt * 16u + c;
                    const gqa_wmma_half8 b = *reinterpret_cast<const gqa_wmma_half8*>(&smem_v_t[d_col][k_lo]);
                    o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, o_acc[dt]);
                }
            }
        }
#else
        (void)active; (void)smem_p; (void)q_reg;
#endif
#else
        if (active) {
            float s_acc[4][4] = {};
            #pragma unroll
            for (unsigned step = 0; step < 8u; ++step) {
                const unsigned d0 = step * 16u;
                #pragma unroll
                for (unsigned kn = 0; kn < 4u; ++kn) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_k[kn * 8u + g][d0 + 2u * t4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_k[kn * 8u + g][d0 + 8u + 2u * t4]);
                    gqa_wmma_mma16(s_acc[kn], q_reg[step][0], q_reg[step][1], q_reg[step][2], q_reg[step][3], b0, b1);
                }
            }
            float tmax_lo = -INFINITY;
            float tmax_hi = -INFINITY;
            bool valid_pair[4][2];
            #pragma unroll
            for (unsigned kn = 0; kn < 4u; ++kn) {
                const unsigned j0 = kn * 8u + 2u * t4;
                const unsigned j1 = j0 + 1u;
                const size_t tk0 = k_base + j0;
                const size_t tk1 = k_base + j1;
                const bool v0 = (j0 < tile_len) && (tk0 >= my_start) && (tk0 < my_n_kv);
                const bool v1 = (j1 < tile_len) && (tk1 >= my_start) && (tk1 < my_n_kv);
                valid_pair[kn][0] = v0;
                valid_pair[kn][1] = v1;
                if (!v0) { s_acc[kn][0] = -INFINITY; s_acc[kn][2] = -INFINITY; }
                if (!v1) { s_acc[kn][1] = -INFINITY; s_acc[kn][3] = -INFINITY; }
                tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[kn][0], s_acc[kn][1]));
                tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[kn][2], s_acc[kn][3]));
            }
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffu, tmax_lo, 2));
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffu, tmax_lo, 1));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffu, tmax_hi, 2));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffu, tmax_hi, 1));

            float p_lo[4][2] = {};
            float p_hi[4][2] = {};
            if (tmax_lo != -INFINITY) {
                const float m_new = fmaxf(m_lo, tmax_lo);
                const float alpha = (m_lo == -INFINITY) ? 0.0f : expf(m_lo - m_new);
                float tl = 0.0f;
                #pragma unroll
                for (unsigned kn = 0; kn < 4u; ++kn) {
                    p_lo[kn][0] = valid_pair[kn][0] ? expf(s_acc[kn][0] - m_new) : 0.0f;
                    p_lo[kn][1] = valid_pair[kn][1] ? expf(s_acc[kn][1] - m_new) : 0.0f;
                    tl += p_lo[kn][0] + p_lo[kn][1];
                }
                tl += __shfl_xor_sync(0xffffffffu, tl, 2);
                tl += __shfl_xor_sync(0xffffffffu, tl, 1);
                #pragma unroll
                for (unsigned dt = 0; dt < 16u; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
                m_lo = m_new;
                l_lo = fmaf(l_lo, alpha, tl);
            }
            if (tmax_hi != -INFINITY) {
                const float m_new = fmaxf(m_hi, tmax_hi);
                const float alpha = (m_hi == -INFINITY) ? 0.0f : expf(m_hi - m_new);
                float tl = 0.0f;
                #pragma unroll
                for (unsigned kn = 0; kn < 4u; ++kn) {
                    p_hi[kn][0] = valid_pair[kn][0] ? expf(s_acc[kn][2] - m_new) : 0.0f;
                    p_hi[kn][1] = valid_pair[kn][1] ? expf(s_acc[kn][3] - m_new) : 0.0f;
                    tl += p_hi[kn][0] + p_hi[kn][1];
                }
                tl += __shfl_xor_sync(0xffffffffu, tl, 2);
                tl += __shfl_xor_sync(0xffffffffu, tl, 1);
                #pragma unroll
                for (unsigned dt = 0; dt < 16u; ++dt) {
                    o_acc[dt][2] *= alpha;
                    o_acc[dt][3] *= alpha;
                }
                m_hi = m_new;
                l_hi = fmaf(l_hi, alpha, tl);
            }
            #pragma unroll
            for (unsigned ks = 0; ks < 2u; ++ks) {
                const unsigned k0 = ks * 16u;
                const unsigned kn0 = ks * 2u;
                const uint32_t a0 = gqa_pack_f16(p_lo[kn0][0], p_lo[kn0][1]);
                const uint32_t a1 = gqa_pack_f16(p_hi[kn0][0], p_hi[kn0][1]);
                const uint32_t a2 = gqa_pack_f16(p_lo[kn0 + 1u][0], p_lo[kn0 + 1u][1]);
                const uint32_t a3 = gqa_pack_f16(p_hi[kn0 + 1u][0], p_hi[kn0 + 1u][1]);
                const unsigned ko0 = k0 + 2u * t4;
                const unsigned ko1 = k0 + 8u + 2u * t4;
                #pragma unroll
                for (unsigned dt = 0; dt < 16u; ++dt) {
                    const unsigned d_col = dt * 8u + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_v_t[d_col][ko0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_v_t[d_col][ko1]);
                    gqa_wmma_mma16(o_acc[dt], a0, a1, a2, a3, b0, b1);
                }
            }
        }
#endif
        __syncthreads();
    }

    if (r < rows) {
        auto store_elem = [&](unsigned qh, unsigned d_col, float val, float inv_l) {
            float ov = val * inv_l;
            const size_t out_idx = (r * heads + h0 + qh) * 128 + d_col;
            if (gate) {
                const float gv = gate[out_idx];
                ov *= 1.0f / (1.0f + expf(-gv));
            }
            out[out_idx] = ov;
        };
#if defined(__HIPCC__)
        #pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
            #pragma unroll
            for (unsigned dt = 0; dt < 8u; ++dt) {
                store_elem(hg * 8u + i, dt * 16u + c, o_acc[dt][i], inv_l);
            }
        }
#else
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        #pragma unroll
        for (unsigned dt = 0; dt < 16u; ++dt) {
            const unsigned d_base = dt * 8u;
            store_elem(g,     d_base + 2u * t4,      o_acc[dt][0], inv_lo);
            store_elem(g,     d_base + 2u * t4 + 1u, o_acc[dt][1], inv_lo);
            store_elem(g + 8, d_base + 2u * t4,      o_acc[dt][2], inv_hi);
            store_elem(g + 8, d_base + 2u * t4 + 1u, o_acc[dt][3], inv_hi);
        }
#endif
    }
}

// Vectorized warp-per-head split-K GQA reducer: 4 heads per 128-thread block (32 lanes x float4 = 128 dims).
// Computes per-split expf(ms - m) once across the warp's 32 lanes (64x fewer expf calls) and loads
// partial_out with coalesced 128-bit float4 bursts while keeping exact split accumulation order.
__device__ __forceinline__ void q4k_store_prepack_f4(
    float4 ov, size_t c4, unsigned lane, uint32_t* __restrict__ xh_out, float* __restrict__ xsum_out) {
    const __half h0 = float_to_half_sat(ov.x), h1 = float_to_half_sat(ov.y);
    const __half h2 = float_to_half_sat(ov.z), h3 = float_to_half_sat(ov.w);
    const uint32_t p0 = uint32_t(__half_as_ushort(h0)) | (uint32_t(__half_as_ushort(h1)) << 16);
    const uint32_t p1 = uint32_t(__half_as_ushort(h2)) | (uint32_t(__half_as_ushort(h3)) << 16);
    reinterpret_cast<uint2*>(xh_out)[c4] = make_uint2(p0, p1);
    float s = (__half2float(h0) + __half2float(h1)) + (__half2float(h2) + __half2float(h3));
    #pragma unroll
    for (unsigned off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    if ((lane & 7u) == 0u) xsum_out[c4 >> 3] = s;
}

__global__ void __launch_bounds__(128) muse_gqa_reduce_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ rope_positions,
    size_t window,
    const float* __restrict__ gate,
    size_t rows,
    size_t heads,
    size_t splits,
    float* __restrict__ out,
    uint32_t* __restrict__ xh_out = nullptr,
    float* __restrict__ xsum_out = nullptr,
    const float* __restrict__ lora_a = nullptr,
    uint32_t lora_rank = 0u,
    float* __restrict__ tile_lora = nullptr,
    uint32_t* __restrict__ lora_done = nullptr,
    float* __restrict__ lora_t_out = nullptr) {
    SD_KERNEL_ACQUIRE;
    const unsigned tid = threadIdx.x; // 0..127
    const unsigned warp = tid >> 5;   // 0..3
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned d0 = lane * 4u;    // 0, 4, ..., 124
    const size_t h = size_t(blockIdx.x) * 4u + warp;
    const size_t row = blockIdx.y;

    const bool valid_h = (row < rows) && (h < heads);
    bool active_reduce = false;
    bool partial = false;
    size_t count = 0;
    size_t t0_mod = 0;
    size_t mask = splits - 1;
    size_t base = 0;
    size_t out_off = 0;
    float w0 = 0.0f;
    float w1 = 0.0f;
    float l_val = 0.0f;
    float4 ov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (valid_h) {
        const int32_t pos_i = positions[row];
        const int32_t rope_i = rope_positions ? rope_positions[row] : pos_i;
        const size_t nk = rope_i >= 0 ? size_t(rope_i) + 1 : 0;
        const size_t sp = (window > 0 && nk > window) ? (nk - window) : 0;
        out_off = (row * heads + h) * 128 + d0;
        if (nk <= sp) {
            *reinterpret_cast<float4*>(out + out_off) = ov;
            if (xh_out) q4k_store_prepack_f4(ov, out_off >> 2, lane, xh_out, xsum_out);
        } else {
            const size_t t0 = sp >> 5;
            const size_t t1 = (nk - 1) >> 5;
            const size_t num_tiles = t1 - t0 + 1;
            t0_mod = t0 & mask;
            base = (row * heads + h) * splits;
            if (num_tiles == 1) {
                const float l = partial_ml[(base + t0_mod) * 2 + 1];
                if (l > 0.0f) {
                    const float4 po = *reinterpret_cast<const float4*>(partial_out + (base + t0_mod) * 128 + d0);
                    const float inv_l = 1.0f / l;
                    ov = make_float4(po.x * inv_l, po.y * inv_l, po.z * inv_l, po.w * inv_l);
                }
                if (gate) {
                    const float4 gv = *reinterpret_cast<const float4*>(gate + out_off);
                    ov.x *= 1.0f / (1.0f + expf(-gv.x));
                    ov.y *= 1.0f / (1.0f + expf(-gv.y));
                    ov.z *= 1.0f / (1.0f + expf(-gv.z));
                    ov.w *= 1.0f / (1.0f + expf(-gv.w));
                }
                *reinterpret_cast<float4*>(out + out_off) = ov;
                if (xh_out) q4k_store_prepack_f4(ov, out_off >> 2, lane, xh_out, xsum_out);
            } else {
                active_reduce = true;
                partial = (num_tiles < splits);
                count = partial ? num_tiles : splits;
                float lm = -INFINITY;
                float ms0 = -INFINITY, ls0 = 0.0f;
                float ms1 = -INFINITY, ls1 = 0.0f;
                if (lane < count) {
                    const size_t s0 = partial ? ((t0_mod + lane) & mask) : lane;
                    const float2 ml0 = *reinterpret_cast<const float2*>(&partial_ml[(base + s0) * 2]);
                    ms0 = ml0.x;
                    ls0 = ml0.y;
                    lm = fmaxf(lm, ms0);
                }
                if (lane + 32u < count) {
                    const size_t s1 = partial ? ((t0_mod + lane + 32u) & mask) : (lane + 32u);
                    const float2 ml1 = *reinterpret_cast<const float2*>(&partial_ml[(base + s1) * 2]);
                    ms1 = ml1.x;
                    ls1 = ml1.y;
                    lm = fmaxf(lm, ms1);
                }
                #pragma unroll
                for (unsigned off = 16; off > 0; off >>= 1) {
                    lm = fmaxf(lm, __shfl_xor(lm, off, 32));
                }
                w0 = (lane < count && ls0 > 0.0f) ? expf(ms0 - lm) : 0.0f;
                w1 = (lane + 32u < count && ls1 > 0.0f) ? expf(ms1 - lm) : 0.0f;
                float l_part = (lane < count ? ls0 * w0 : 0.0f) + (lane + 32u < count ? ls1 * w1 : 0.0f);
                #pragma unroll
                for (unsigned off = 16; off > 0; off >>= 1) {
                    l_part += __shfl_xor(l_part, off, 32);
                }
                l_val = l_part;
            }
        }
    }

    if (active_reduce) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        // 4-way split prefetch for 4x memory-level parallelism; weights broadcast via warp shuffle (zero LDS).
        // Both load and sequential fmaf are strictly guarded by (i + k < count && w_k != 0.0f) for 0-ULP parity.
        for (size_t i = 0; i < count; i += 4) {
            const float w_0 = (i + 0 < count)
                ? ((i + 0 < 32) ? __shfl(w0, int(i + 0), 32) : __shfl(w1, int(i + 0 - 32), 32)) : 0.0f;
            const float w_1 = (i + 1 < count)
                ? ((i + 1 < 32) ? __shfl(w0, int(i + 1), 32) : __shfl(w1, int(i + 1 - 32), 32)) : 0.0f;
            const float w_2 = (i + 2 < count)
                ? ((i + 2 < 32) ? __shfl(w0, int(i + 2), 32) : __shfl(w1, int(i + 2 - 32), 32)) : 0.0f;
            const float w_3 = (i + 3 < count)
                ? ((i + 3 < 32) ? __shfl(w0, int(i + 3), 32) : __shfl(w1, int(i + 3 - 32), 32)) : 0.0f;
            float4 po0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 po1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 po2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 po3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i + 0 < count && w_0 != 0.0f) {
                const size_t s0 = partial ? ((t0_mod + i + 0) & mask) : (i + 0);
                po0 = *reinterpret_cast<const float4*>(partial_out + (base + s0) * 128 + d0);
            }
            if (i + 1 < count && w_1 != 0.0f) {
                const size_t s1 = partial ? ((t0_mod + i + 1) & mask) : (i + 1);
                po1 = *reinterpret_cast<const float4*>(partial_out + (base + s1) * 128 + d0);
            }
            if (i + 2 < count && w_2 != 0.0f) {
                const size_t s2 = partial ? ((t0_mod + i + 2) & mask) : (i + 2);
                po2 = *reinterpret_cast<const float4*>(partial_out + (base + s2) * 128 + d0);
            }
            if (i + 3 < count && w_3 != 0.0f) {
                const size_t s3 = partial ? ((t0_mod + i + 3) & mask) : (i + 3);
                po3 = *reinterpret_cast<const float4*>(partial_out + (base + s3) * 128 + d0);
            }
            if (i + 0 < count && w_0 != 0.0f) {
                acc.x = fmaf(po0.x, w_0, acc.x);
                acc.y = fmaf(po0.y, w_0, acc.y);
                acc.z = fmaf(po0.z, w_0, acc.z);
                acc.w = fmaf(po0.w, w_0, acc.w);
            }
            if (i + 1 < count && w_1 != 0.0f) {
                acc.x = fmaf(po1.x, w_1, acc.x);
                acc.y = fmaf(po1.y, w_1, acc.y);
                acc.z = fmaf(po1.z, w_1, acc.z);
                acc.w = fmaf(po1.w, w_1, acc.w);
            }
            if (i + 2 < count && w_2 != 0.0f) {
                acc.x = fmaf(po2.x, w_2, acc.x);
                acc.y = fmaf(po2.y, w_2, acc.y);
                acc.z = fmaf(po2.z, w_2, acc.z);
                acc.w = fmaf(po2.w, w_2, acc.w);
            }
            if (i + 3 < count && w_3 != 0.0f) {
                acc.x = fmaf(po3.x, w_3, acc.x);
                acc.y = fmaf(po3.y, w_3, acc.y);
                acc.z = fmaf(po3.z, w_3, acc.z);
                acc.w = fmaf(po3.w, w_3, acc.w);
            }
        }
        const float l = l_val;
        ov = (l > 0.0f)
            ? make_float4(acc.x / l, acc.y / l, acc.z / l, acc.w / l)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gate) {
            const float4 gv = *reinterpret_cast<const float4*>(gate + out_off);
            ov.x *= 1.0f / (1.0f + expf(-gv.x));
            ov.y *= 1.0f / (1.0f + expf(-gv.y));
            ov.z *= 1.0f / (1.0f + expf(-gv.z));
            ov.w *= 1.0f / (1.0f + expf(-gv.w));
        }
        *reinterpret_cast<float4*>(out + out_off) = ov;
        if (xh_out) q4k_store_prepack_f4(ov, out_off >> 2, lane, xh_out, xsum_out);
    }

#if defined(__HIPCC__)
    if (lora_a && row < rows) {
        const size_t cols = heads * 128;
        const size_t col_off = h * 128 + d0;
        const unsigned n_blks = gridDim.x;
        __shared__ float s_lora[4];
        for (uint32_t k = 0; k < lora_rank; ++k) {
            float lp = 0.0f;
            if (valid_h) {
                const float4 av = *reinterpret_cast<const float4*>(lora_a + size_t(k) * cols + col_off);
                lp = fmaf(av.x, ov.x, fmaf(av.y, ov.y, fmaf(av.z, ov.z, av.w * ov.w)));
            }
            #pragma unroll
            for (unsigned off = 16; off > 0; off >>= 1) lp += __shfl_xor(lp, off, 32);
            if (lane == 0u) s_lora[warp] = lp;
            __syncthreads();
            if (tid == 0u) {
                tile_lora[(row * size_t(lora_rank) + size_t(k)) * size_t(n_blks) + size_t(blockIdx.x)] =
                    (s_lora[0] + s_lora[1]) + (s_lora[2] + s_lora[3]);
            }
            __syncthreads();
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __shared__ uint32_t s_last;
        if (tid == 0u) {
            s_last = (__hip_atomic_fetch_add(lora_done + row, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                      == n_blks - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (s_last) {
            if (tid == 0u) lora_done[row] = 0u;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            if (warp == 0u) {
                for (uint32_t k = 0; k < lora_rank; ++k) {
                    const float* src = tile_lora + (row * size_t(lora_rank) + size_t(k)) * size_t(n_blks);
                    float s = (lane < n_blks) ? src[lane] : 0.0f;
                    #pragma unroll
                    for (unsigned off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
                    if (lane == 0u) lora_t_out[row * size_t(lora_rank) + size_t(k)] = s;
                }
            }
        }
    }
#else
    (void)lora_a; (void)lora_rank; (void)tile_lora; (void)lora_done; (void)lora_t_out;
#endif
}

// -----------------------------------------------------------------------------
// 2b. Tiled BLAS-Flash-GQA helper kernels for prefill (head_dim == 128)
// -----------------------------------------------------------------------------
template<typename T>
__global__ void __launch_bounds__(128) muse_flash_pack_q_init_kernel(
    const float* __restrict__ q,
    size_t row_base,
    size_t cur_bq,
    size_t heads,
    size_t kv_heads,
    size_t q_per_kv,
    float scale,
    T* __restrict__ q_out,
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
    if constexpr (std::is_same_v<T, __half>) {
        q_out[dst] = float_to_half_rn_sat(q[src] * scale);
    } else {
        q_out[dst] = q[src] * scale;
    }
    o_acc[dst] = 0.0f;
    if (tid == 0) {
        const size_t idx = (kvh * mq + m) * 2;
        ml_buf[idx + 0] = -INFINITY;
        ml_buf[idx + 1] = 0.0f;
    }
}

template<bool KV_Q8, typename T>
__global__ void __launch_bounds__(32) muse_flash_gather_kv_kernel(
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t cache_rows,
    size_t kv_heads,
    size_t window,
    size_t k_base,
    size_t tile_len,
    T* __restrict__ k_t,
    T* __restrict__ v_t,
    const int32_t* __restrict__ page_table,
    size_t page_table_len,
    uint32_t page_size) {
    SD_KERNEL_ACQUIRE;
    const size_t j = blockIdx.x;
    const size_t kvh = blockIdx.y;
    const unsigned lane = threadIdx.x; // 0..31
    const unsigned d0 = lane * 4;      // 32 lanes * 4 = 128
    if (j >= tile_len || kvh >= kv_heads) return;
    const size_t t = k_base + j;
    const size_t slot = muse_kv_phys_row(t, cache_rows, window > 0, page_table, page_table_len, page_size);
    const size_t dst = (kvh * tile_len + j) * 128 + d0;
    if (slot >= cache_rows) {
        if constexpr (std::is_same_v<T, __half>) {
            *reinterpret_cast<uint2*>(k_t + dst) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(v_t + dst) = make_uint2(0u, 0u);
        } else {
            *reinterpret_cast<float4*>(k_t + dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(v_t + dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
    if constexpr (KV_Q8) {
        const size_t head_off = (slot * kv_heads + kvh) * MUSE_KV_Q8_HEAD_BYTES;
        const uint8_t* kp = static_cast<const uint8_t*>(k_cache) + head_off;
        const uint8_t* vp = static_cast<const uint8_t*>(v_cache) + head_off;
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(kp + d0);
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(vp + d0);
        const float ks = __half2float(reinterpret_cast<const __half*>(kp + 128)[lane >> 3]);
        const float vs = __half2float(reinterpret_cast<const __half*>(vp + 128)[lane >> 3]);
        if constexpr (std::is_same_v<T, __half>) {
            *reinterpret_cast<uint2*>(k_t + dst) = muse_q8_unpack4_bits(kw, ks);
            *reinterpret_cast<uint2*>(v_t + dst) = muse_q8_unpack4_bits(vw, vs);
        } else {
            *reinterpret_cast<float4*>(k_t + dst) = make_float4(
                float(int8_t(kw & 0xFFu)) * ks,
                float(int8_t((kw >> 8) & 0xFFu)) * ks,
                float(int8_t((kw >> 16) & 0xFFu)) * ks,
                float(int8_t((kw >> 24) & 0xFFu)) * ks);
            *reinterpret_cast<float4*>(v_t + dst) = make_float4(
                float(int8_t(vw & 0xFFu)) * vs,
                float(int8_t((vw >> 8) & 0xFFu)) * vs,
                float(int8_t((vw >> 16) & 0xFFu)) * vs,
                float(int8_t((vw >> 24) & 0xFFu)) * vs);
        }
    } else {
        const size_t src = (slot * kv_heads + kvh) * 128 + d0;
        if constexpr (std::is_same_v<T, __half>) {
            *reinterpret_cast<uint2*>(k_t + dst) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(k_cache) + src);
            *reinterpret_cast<uint2*>(v_t + dst) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(v_cache) + src);
        } else {
            const __half2* kh2 = reinterpret_cast<const __half2*>(static_cast<const __half*>(k_cache) + src);
            const __half2* vh2 = reinterpret_cast<const __half2*>(static_cast<const __half*>(v_cache) + src);
            const float2 k01 = __half22float2(kh2[0]);
            const float2 k23 = __half22float2(kh2[1]);
            const float2 v01 = __half22float2(vh2[0]);
            const float2 v23 = __half22float2(vh2[1]);
            *reinterpret_cast<float4*>(k_t + dst) = make_float4(k01.x, k01.y, k23.x, k23.y);
            *reinterpret_cast<float4*>(v_t + dst) = make_float4(v01.x, v01.y, v23.x, v23.y);
        }
    }
}

template<typename T>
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
    T* __restrict__ p_buf,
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
    T* p_row = p_buf + row_idx * ld_tile;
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
            if constexpr (std::is_same_v<T, __half>) {
                p_row[j] = __float2half_rn(0.0f);
            } else {
                p_row[j] = 0.0f;
            }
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
        if constexpr (std::is_same_v<T, __half>) {
            p_row[j] = __float2half_rn(p);
        } else {
            p_row[j] = p;
        }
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
    auto apply = [&](float x) -> float {
        float v = x * scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        return v;
    };
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t vec_count = count >> 2;
    if ((uintptr_t(logits) & 15u) == 0) {
        if (tid < vec_count) {
            float4* dst4 = reinterpret_cast<float4*>(logits);
            float4 v = dst4[tid];
            v.x = apply(v.x);
            v.y = apply(v.y);
            v.z = apply(v.z);
            v.w = apply(v.w);
            dst4[tid] = v;
        }
        if (tid == 0) {
            for (size_t rem = vec_count << 2; rem < count; ++rem) {
                logits[rem] = apply(logits[rem]);
            }
        }
    } else {
        const size_t base = tid << 2;
        for (size_t k = 0; k < 4u && base + k < count; ++k) {
            logits[base + k] = apply(logits[base + k]);
        }
    }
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
    const size_t t = blockIdx.y;
    if (t >= rows) return;
    const size_t groups = width / group_size;
    const size_t base_stage = size_t(stage) * 2 * width;
    const size_t dyn_stage = (t * 2 + size_t(stage)) * 2 * groups;

    if ((width & 3u) == 0 && (group_size & 3u) == 0 &&
        (uintptr_t(x) & 15u) == 0 && (uintptr_t(base_kernel) & 15u) == 0 &&
        (uintptr_t(out) & 15u) == 0) {
        const size_t c4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t w4 = width >> 2;
        if (c4 >= w4) return;
        const size_t g = c4 / (group_size >> 2);
        const float4 cur = reinterpret_cast<const float4*>(x + t * width)[c4];
        const float4 bk0 = reinterpret_cast<const float4*>(base_kernel + base_stage)[c4];
        const float d0 = dyn[dyn_stage + g];
        float4 val = make_float4(
            (bk0.x + d0) * cur.x,
            (bk0.y + d0) * cur.y,
            (bk0.z + d0) * cur.z,
            (bk0.w + d0) * cur.w);
        if (t > 0) {
            const float4 prv = reinterpret_cast<const float4*>(x + (t - 1) * width)[c4];
            const float4 bk1 = reinterpret_cast<const float4*>(base_kernel + base_stage + width)[c4];
            const float d1 = dyn[dyn_stage + groups + g];
            val = make_float4(
                fmaf(bk1.x + d1, prv.x, val.x),
                fmaf(bk1.y + d1, prv.y, val.y),
                fmaf(bk1.z + d1, prv.z, val.z),
                fmaf(bk1.w + d1, prv.w, val.w));
        }
        float4* out4 = reinterpret_cast<float4*>(out + t * width);
        if (accumulate) {
            const float4 prev = out4[c4];
            out4[c4] = make_float4(prev.x + val.x, prev.y + val.y, prev.z + val.z, prev.w + val.w);
        } else {
            out4[c4] = val;
        }
        return;
    }

    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const size_t g = c / group_size;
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

// PartLink consumer variant of muse_dflash_conv: gridDim.x = rows (<= 16), 256 threads/block.
// Waits on peer's PartLink inbox and sums x_part + peer_inbox directly in registers.
__global__ void __launch_bounds__(256) muse_dflash_conv_part_kernel(
    const float* __restrict__ x_part,
    PartRead link,
    const float* __restrict__ dyn,
    const float* __restrict__ base_kernel,
    size_t rows,
    size_t width,
    size_t group_size,
    int stage,
    int accumulate,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    if (t >= rows) return;

    __shared__ uint32_t s_sum_n;
    if (tid == 0) s_sum_n = part_wait(link);
    __syncthreads();
    const uint32_t sum_n = s_sum_n;
    const float* peer = link.inbox + size_t(sum_n & 1) * link.capacity;

    const size_t groups = width / group_size;
    const size_t base_stage = size_t(stage) * 2 * width;
    const size_t dyn_stage = (t * 2 + size_t(stage)) * 2 * groups;

    if ((width & 3u) == 0 && (group_size & 3u) == 0 &&
        (uintptr_t(peer) & 7u) == 0 && (uintptr_t(x_part) & 15u) == 0 &&
        (uintptr_t(base_kernel) & 15u) == 0 && (uintptr_t(out) & 15u) == 0) {
        const size_t w4 = width >> 2;
        const size_t g4 = group_size >> 2;
        const float4* x4_cur = reinterpret_cast<const float4*>(x_part + t * width);
        const float* peer_cur = peer + t * width;
        const float4* b0_4 = reinterpret_cast<const float4*>(base_kernel + base_stage);
        float4* out4 = reinterpret_cast<float4*>(out + t * width);
        const float4* x4_prv = (t > 0) ? reinterpret_cast<const float4*>(x_part + (t - 1) * width) : nullptr;
        const float* peer_prv = (t > 0) ? (peer + (t - 1) * width) : nullptr;
        const float4* b1_4 = (t > 0) ? reinterpret_cast<const float4*>(base_kernel + base_stage + width) : nullptr;

        for (size_t c4 = tid; c4 < w4; c4 += 256) {
            const size_t g = c4 / g4;
            const float4 xc = x4_cur[c4];
            const uint64_t r0 = link_load64(peer_cur + 4 * c4);
            const uint64_t r1 = link_load64(peer_cur + 4 * c4 + 2);
            float2 p0, p1;
            std::memcpy(&p0, &r0, 8);
            std::memcpy(&p1, &r1, 8);
            const float4 cur = make_float4(xc.x + p0.x, xc.y + p0.y, xc.z + p1.x, xc.w + p1.y);
            const float4 bk0 = b0_4[c4];
            const float d0 = dyn[dyn_stage + g];
            float4 val = make_float4(
                (bk0.x + d0) * cur.x,
                (bk0.y + d0) * cur.y,
                (bk0.z + d0) * cur.z,
                (bk0.w + d0) * cur.w);
            if (t > 0) {
                const float4 xp = x4_prv[c4];
                const uint64_t q0 = link_load64(peer_prv + 4 * c4);
                const uint64_t q1 = link_load64(peer_prv + 4 * c4 + 2);
                float2 pp0, pp1;
                std::memcpy(&pp0, &q0, 8);
                std::memcpy(&pp1, &q1, 8);
                const float4 prv = make_float4(xp.x + pp0.x, xp.y + pp0.y, xp.z + pp1.x, xp.w + pp1.y);
                const float4 bk1 = b1_4[c4];
                const float d1 = dyn[dyn_stage + groups + g];
                val = make_float4(
                    fmaf(bk1.x + d1, prv.x, val.x),
                    fmaf(bk1.y + d1, prv.y, val.y),
                    fmaf(bk1.z + d1, prv.z, val.z),
                    fmaf(bk1.w + d1, prv.w, val.w));
            }
            if (accumulate) {
                const float4 prev = out4[c4];
                out4[c4] = make_float4(prev.x + val.x, prev.y + val.y, prev.z + val.z, prev.w + val.w);
            } else {
                out4[c4] = val;
            }
        }
        __syncthreads();
        if (tid == 0) part_read_done(link, sum_n);
        return;
    }

    for (size_t c = tid; c < width; c += 256) {
        const size_t g = c / group_size;
        const size_t idx = t * width + c;
        const float cur = x_part[idx] + link_load(peer + idx);
        const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
        float val = w0 * cur;
        if (t > 0) {
            const size_t pidx = (t - 1) * width + c;
            const float prv = x_part[pidx] + link_load(peer + pidx);
            const float w1 = base_kernel[base_stage + width + c] + dyn[dyn_stage + groups + g];
            val = fmaf(w1, prv, val);
        }
        if (accumulate) {
            out[idx] += val;
        } else {
            out[idx] = val;
        }
    }
    __syncthreads();
    if (tid == 0) part_read_done(link, sum_n);
}

// Fused DFlash2 2-tap grouped dynamic causal conv + next RMSNorm in one block-per-row pass.
// Keeps updated `out` values in registers (up to width == 8192 = 8 * 256 * 4) so the following
// RMSNorm performs ZERO extra VRAM reads of `out`, eliminating 10 launches & 4.26 MB traffic per draft.
template <bool USE_PART>
__global__ void __launch_bounds__(256) muse_dflash_conv_norm_kernel(
    const float* __restrict__ x,
    PartRead link,
    const float* __restrict__ dyn,
    const float* __restrict__ base_kernel,
    size_t rows,
    size_t width,
    size_t group_size,
    int stage,
    int accumulate,
    float* __restrict__ out,
    const float* __restrict__ norm_weight,
    float eps,
    float* __restrict__ normed) {
    SD_KERNEL_ACQUIRE;
    const size_t t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    if (t >= rows) return;

    __shared__ uint32_t s_sum_n;
    __shared__ float s_warp_sq[8];
    __shared__ float s_inv_rms;
    const float* peer = nullptr;
    uint32_t sum_n = 0;
    if constexpr (USE_PART) {
        if (tid == 0) s_sum_n = part_wait(link);
        __syncthreads();
        sum_n = s_sum_n;
        peer = link.inbox + size_t(sum_n & 1) * link.capacity;
    }

    const size_t groups = width / group_size;
    const size_t base_stage = size_t(stage) * 2 * width;
    const size_t dyn_stage = (t * 2 + size_t(stage)) * 2 * groups;

    const bool peer_ok = !USE_PART || ((uintptr_t(peer) & 7u) == 0);
    if ((width & 3u) == 0 && (group_size & 3u) == 0 && peer_ok &&
        (uintptr_t(x) & 15u) == 0 && (uintptr_t(base_kernel) & 15u) == 0 &&
        (uintptr_t(out) & 15u) == 0 && (uintptr_t(norm_weight) & 15u) == 0 &&
        (uintptr_t(normed) & 15u) == 0) {
        const size_t w4 = width >> 2;
        const size_t g4 = group_size >> 2;
        const float4* x4_cur = reinterpret_cast<const float4*>(x + t * width);
        const float* peer_cur = USE_PART ? (peer + t * width) : nullptr;
        const float4* b0_4 = reinterpret_cast<const float4*>(base_kernel + base_stage);
        float4* out4 = reinterpret_cast<float4*>(out + t * width);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_weight);
        float4* normed4 = reinterpret_cast<float4*>(normed + t * width);
        const float4* x4_prv = (t > 0) ? reinterpret_cast<const float4*>(x + (t - 1) * width) : nullptr;
        const float* peer_prv = (USE_PART && t > 0) ? (peer + (t - 1) * width) : nullptr;
        const float4* b1_4 = (t > 0) ? reinterpret_cast<const float4*>(base_kernel + base_stage + width) : nullptr;

        auto conv_step = [&](size_t c4) -> float4 {
            const size_t g = c4 / g4;
            float4 cur = x4_cur[c4];
            if constexpr (USE_PART) {
                const uint64_t r0 = link_load64(peer_cur + 4 * c4);
                const uint64_t r1 = link_load64(peer_cur + 4 * c4 + 2);
                float2 p0, p1;
                std::memcpy(&p0, &r0, 8);
                std::memcpy(&p1, &r1, 8);
                cur = make_float4(cur.x + p0.x, cur.y + p0.y, cur.z + p1.x, cur.w + p1.y);
            }
            const float4 bk0 = b0_4[c4];
            const float d0 = dyn[dyn_stage + g];
            float4 val = make_float4(
                (bk0.x + d0) * cur.x,
                (bk0.y + d0) * cur.y,
                (bk0.z + d0) * cur.z,
                (bk0.w + d0) * cur.w);
            if (t > 0) {
                float4 prv = x4_prv[c4];
                if constexpr (USE_PART) {
                    const uint64_t q0 = link_load64(peer_prv + 4 * c4);
                    const uint64_t q1 = link_load64(peer_prv + 4 * c4 + 2);
                    float2 pp0, pp1;
                    std::memcpy(&pp0, &q0, 8);
                    std::memcpy(&pp1, &q1, 8);
                    prv = make_float4(prv.x + pp0.x, prv.y + pp0.y, prv.z + pp1.x, prv.w + pp1.y);
                }
                const float4 bk1 = b1_4[c4];
                const float d1 = dyn[dyn_stage + groups + g];
                val = make_float4(
                    fmaf(bk1.x + d1, prv.x, val.x),
                    fmaf(bk1.y + d1, prv.y, val.y),
                    fmaf(bk1.z + d1, prv.z, val.z),
                    fmaf(bk1.w + d1, prv.w, val.w));
            }
            if (accumulate) {
                const float4 prev = out4[c4];
                val = make_float4(prev.x + val.x, prev.y + val.y, prev.z + val.z, prev.w + val.w);
            }
            out4[c4] = val;
            return val;
        };

        if (w4 <= 2048u) {
            float4 h_reg[8];
            float sq = 0.0f;
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const size_t c4 = size_t(iter) * 256u + tid;
                if (c4 < w4) {
                    const float4 h_new = conv_step(c4);
                    h_reg[iter] = h_new;
                    sq = fmaf(h_new.x, h_new.x, fmaf(h_new.y, h_new.y, fmaf(h_new.z, h_new.z, fmaf(h_new.w, h_new.w, sq))));
                }
            }
            #pragma unroll
            for (unsigned off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
            if (lane == 0) s_warp_sq[warp] = sq;
            __syncthreads();
            if constexpr (USE_PART) {
                if (tid == 0) part_read_done(link, sum_n);
            }
            float total_sq = (tid < 8u) ? s_warp_sq[tid] : 0.0f;
            #pragma unroll
            for (unsigned off = 4; off > 0; off >>= 1) total_sq += __shfl_xor(total_sq, off, 32);
            if (tid == 0) s_inv_rms = rsqrtf(total_sq / float(width) + eps);
            __syncthreads();
            const float inv = s_inv_rms;

            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const size_t c4 = size_t(iter) * 256u + tid;
                if (c4 < w4) {
                    const float4 h_new = h_reg[iter];
                    const float4 nw = nw4[c4];
                    normed4[c4] = make_float4(
                        h_new.x * inv * nw.x,
                        h_new.y * inv * nw.y,
                        h_new.z * inv * nw.z,
                        h_new.w * inv * nw.w);
                }
            }
            return;
        }

        float sq = 0.0f;
        for (size_t c4 = tid; c4 < w4; c4 += 256) {
            const float4 h_new = conv_step(c4);
            sq = fmaf(h_new.x, h_new.x, fmaf(h_new.y, h_new.y, fmaf(h_new.z, h_new.z, fmaf(h_new.w, h_new.w, sq))));
        }
        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        if (lane == 0) s_warp_sq[warp] = sq;
        __syncthreads();
        if constexpr (USE_PART) {
            if (tid == 0) part_read_done(link, sum_n);
        }
        float total_sq = (tid < 8u) ? s_warp_sq[tid] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total_sq += __shfl_xor(total_sq, off, 32);
        if (tid == 0) s_inv_rms = rsqrtf(total_sq / float(width) + eps);
        __syncthreads();
        const float inv = s_inv_rms;
        for (size_t c4 = tid; c4 < w4; c4 += 256) {
            const float4 h_new = out4[c4];
            const float4 nw = nw4[c4];
            normed4[c4] = make_float4(
                h_new.x * inv * nw.x,
                h_new.y * inv * nw.y,
                h_new.z * inv * nw.z,
                h_new.w * inv * nw.w);
        }
        return;
    }

    float sq = 0.0f;
    for (size_t c = tid; c < width; c += 256) {
        const size_t g = c / group_size;
        const size_t idx = t * width + c;
        const float cur = USE_PART ? (x[idx] + link_load(peer + idx)) : x[idx];
        const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
        float val = w0 * cur;
        if (t > 0) {
            const size_t pidx = (t - 1) * width + c;
            const float prv = USE_PART ? (x[pidx] + link_load(peer + pidx)) : x[pidx];
            const float w1 = base_kernel[base_stage + width + c] + dyn[dyn_stage + groups + g];
            val = fmaf(w1, prv, val);
        }
        const float h_new = accumulate ? (out[idx] + val) : val;
        out[idx] = h_new;
        sq = fmaf(h_new, h_new, sq);
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    if (lane == 0) s_warp_sq[warp] = sq;
    __syncthreads();
    if constexpr (USE_PART) {
        if (tid == 0) part_read_done(link, sum_n);
    }
    float total_sq = (tid < 8u) ? s_warp_sq[tid] : 0.0f;
    #pragma unroll
    for (unsigned off = 4; off > 0; off >>= 1) total_sq += __shfl_xor(total_sq, off, 32);
    if (tid == 0) s_inv_rms = rsqrtf(total_sq / float(width) + eps);
    __syncthreads();
    const float inv = s_inv_rms;
    for (size_t c = tid; c < width; c += 256) {
        normed[t * width + c] = out[t * width + c] * inv * norm_weight[c];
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

    // 1. Committed target FP16 KV ring (32-key tile-wise softmax: 2 expf/tile vs 64!)
    for (size_t k_base = valid_begin; k_base < valid_end; k_base += TILE_K) {
        const size_t tile_len = min(size_t(TILE_K), valid_end - k_base);
        for (size_t row_off = warp; row_off < tile_len; row_off += 4) {
            const size_t slot = (k_base + row_off) % window;
            const size_t off = (slot * kv_heads + kvh) * 128 + d0;
            *reinterpret_cast<uint2*>(&smem_k[row_off][d0]) = *reinterpret_cast<const uint2*>(k_ring + off);
            *reinterpret_cast<uint2*>(&smem_v[row_off][d0]) = *reinterpret_cast<const uint2*>(v_ring + off);
        }
        __syncthreads();

        float s_lane[G_PER_WARP];
        #pragma unroll
        for (int gi = 0; gi < G_PER_WARP; ++gi) s_lane[gi] = -INFINITY;

        for (size_t j = 0; j < tile_len; ++j) {
            const uint2 kh = *reinterpret_cast<const uint2*>(&smem_k[j][d0]);
            __half2 kh0, kh1;
            std::memcpy(&kh0, &kh.x, 4);
            std::memcpy(&kh1, &kh.y, 4);
            const float2 kf0 = __half22float2(kh0);
            const float2 kf1 = __half22float2(kh1);

            #pragma unroll
            for (int gi = 0; gi < G_PER_WARP; ++gi) {
                const size_t g = warp + size_t(gi) * 4;
                if (g >= q_per_kv) continue;
                float dot = fmaf(qv[gi][0], kf0.x, fmaf(qv[gi][1], kf0.y, fmaf(qv[gi][2], kf1.x, qv[gi][3] * kf1.y)));
                #pragma unroll
                for (unsigned off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
                if (lane == j) s_lane[gi] = dot;
            }
        }

        float p_lane[G_PER_WARP];
        #pragma unroll
        for (int gi = 0; gi < G_PER_WARP; ++gi) {
            const size_t g = warp + size_t(gi) * 4;
            if (g >= q_per_kv) {
                p_lane[gi] = 0.0f;
                continue;
            }
            float tmax = s_lane[gi];
            #pragma unroll
            for (unsigned off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off, 32));
            const float m_old = m[gi];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float p = (s_lane[gi] == -INFINITY) ? 0.0f : expf(s_lane[gi] - m_new);
            p_lane[gi] = p;
            float tile_l = p;
            #pragma unroll
            for (unsigned off = 16; off > 0; off >>= 1) tile_l += __shfl_xor(tile_l, off, 32);
            acc[gi][0] *= alpha;
            acc[gi][1] *= alpha;
            acc[gi][2] *= alpha;
            acc[gi][3] *= alpha;
            l[gi] = fmaf(l[gi], alpha, tile_l);
            m[gi] = m_new;
        }

        for (size_t j = 0; j < tile_len; ++j) {
            const uint2 vh = *reinterpret_cast<const uint2*>(&smem_v[j][d0]);
            __half2 vh0, vh1;
            std::memcpy(&vh0, &vh.x, 4);
            std::memcpy(&vh1, &vh.y, 4);
            const float2 vf0 = __half22float2(vh0);
            const float2 vf1 = __half22float2(vh1);

            #pragma unroll
            for (int gi = 0; gi < G_PER_WARP; ++gi) {
                const size_t g = warp + size_t(gi) * 4;
                if (g >= q_per_kv) continue;
                const float pj = __shfl(p_lane[gi], int(j), 32);
                if (pj != 0.0f) {
                    acc[gi][0] = fmaf(vf0.x, pj, acc[gi][0]);
                    acc[gi][1] = fmaf(vf0.y, pj, acc[gi][1]);
                    acc[gi][2] = fmaf(vf1.x, pj, acc[gi][2]);
                    acc[gi][3] = fmaf(vf1.y, pj, acc[gi][3]);
                }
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

// Packed-16-row FP16 WMMA / Tensor-Core bidirectional DFlash2 attention (rows <= 16, !causal).
// Supports Split-K (`splits = 1` or `4`, grid = `(splits, heads)`) to fill all 64 CUs / 70 SMs,
// with TILE_K = 32, parallel K + transposed smem_v_t loads, and 128-bit RDNA4 / 32-bit CUDA PV loads.
__global__ void __launch_bounds__(128) muse_dflash_attn_wmma_kernel(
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
    size_t splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t split = blockIdx.x;
    const size_t h = blockIdx.y;
    if (h >= heads || split >= splits) return;
    const size_t kvh = h / q_per_kv;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;   // 0..3
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned wg = warp >> 1;    // 0..1 (d-half in QK)
    const unsigned wk = warp & 1u;    // 0..1 (k-half in QK)

    const size_t start_pos = size_t(params[0]);
    const size_t ring_begin = size_t(params[1]);
    const size_t ring_end = size_t(params[2]);
    const size_t min_k0 = (start_pos >= window) ? (start_pos - window + 1) : 0;
    const size_t global_begin = (ring_begin > min_k0) ? ring_begin : min_k0;
    const size_t n_ring = (ring_end > global_begin) ? (ring_end - global_begin) : 0;
    const size_t total_keys = n_ring + rows;
    const size_t n_tiles = (total_keys + 31) >> 5;

    if (total_keys == 0 || split >= n_tiles) {
        if (splits == 1) {
            for (unsigned idx = tid; idx < unsigned(rows) * 32u; idx += 128u) {
                const unsigned r = idx >> 5;
                const unsigned d4 = (idx & 31u) << 2;
                *reinterpret_cast<float4*>(out + (size_t(r) * heads + h) * 128 + d4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else if (tid < rows) {
            const size_t p_idx = (h * splits + split) * rows + tid;
            partial_ml[p_idx * 2 + 0] = -INFINITY;
            partial_ml[p_idx * 2 + 1] = 0.0f;
        }
        return;
    }

#if !defined(__HIPCC__)
    __shared__ __align__(16) __half smem_q[16][GQA_WMMA_LD_D];
#endif
    // Alias smem_p (1.3 KiB) into smem_kv (8.7 KiB) and XOR-swizzle smem_v_t[128][32] (8 KiB).
    // Combined with register-resident q_reg[4] on RDNA4, cuts LDS from 29.0 KiB -> 21.3 KiB
    // so RDNA4 fits 3 workgroups/CU (12 waves/CU, +50% occupancy) with zero extra barriers.
    union SmemDflashKvp {
        __half kv[32][GQA_WMMA_LD_D];
        __half p[16][GQA_WMMA_LD_K];
    };
    __shared__ __align__(16) SmemDflashKvp smem_kvp;
    auto& smem_kv = smem_kvp.kv;
    auto& smem_p = smem_kvp.p;
    __shared__ __align__(16) __half smem_v_t[128][32];
    __shared__ __align__(16) float smem_s[2][16][32];
    __shared__ float smem_alpha[16];
    __shared__ float smem_m[16];
    __shared__ float smem_l[16];
    __shared__ size_t smem_rbegin[16];

    float m_run[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (tid < 16u) {
        const size_t q_pos = start_pos + tid;
        const size_t mk = (q_pos >= window) ? (q_pos - window + 1) : 0;
        smem_rbegin[tid] = (ring_begin > mk) ? ring_begin : mk;
        smem_alpha[tid] = 1.0f;
    }
#if defined(__HIPCC__)
    gqa_wmma_float8 o_acc[2] = {};
    const unsigned hg = lane >> 4;
    const unsigned c = lane & 15u;
    gqa_wmma_half8 q_reg[4] = {};
    if (c < rows) {
        const float* q_ptr = q + (size_t(c) * heads + h) * 128 + wg * 64u + hg * 8u;
        #pragma unroll
        for (unsigned step = 0; step < 4u; ++step) {
            const float4 f0 = *reinterpret_cast<const float4*>(q_ptr + step * 16u);
            const float4 f1 = *reinterpret_cast<const float4*>(q_ptr + step * 16u + 4u);
            const __half2 h01 = floats_to_half2_rn_sat(f0.x * scale, f0.y * scale);
            const __half2 h23 = floats_to_half2_rn_sat(f0.z * scale, f0.w * scale);
            const __half2 h45 = floats_to_half2_rn_sat(f1.x * scale, f1.y * scale);
            const __half2 h67 = floats_to_half2_rn_sat(f1.z * scale, f1.w * scale);
            __half raw[8];
            std::memcpy(&raw[0], &h01, 4);
            std::memcpy(&raw[2], &h23, 4);
            std::memcpy(&raw[4], &h45, 4);
            std::memcpy(&raw[6], &h67, 4);
            q_reg[step] = *reinterpret_cast<const gqa_wmma_half8*>(raw);
        }
    }
    __syncthreads();
#else
    for (unsigned idx = tid; idx < 16u * 32u; idx += 128u) {
        const unsigned r = idx >> 5;
        const unsigned d4 = (idx & 31u) << 2;
        uint2 packed = make_uint2(0u, 0u);
        if (r < rows) {
            const float4 q4 = *reinterpret_cast<const float4*>(q + (size_t(r) * heads + h) * 128 + d4);
            const __half2 h01 = floats_to_half2_rn_sat(q4.x * scale, q4.y * scale);
            const __half2 h23 = floats_to_half2_rn_sat(q4.z * scale, q4.w * scale);
            std::memcpy(&packed.x, &h01, 4);
            std::memcpy(&packed.y, &h23, 4);
        }
        *reinterpret_cast<uint2*>(&smem_q[r][d4]) = packed;
    }
    __syncthreads();

    float o_acc[4][4] = {};
    const unsigned g = lane >> 2;
    const unsigned t4 = lane & 3u;
#endif

    auto pack_f32_8 = [](const float* src) -> uint4 {
        const float4 f0 = *reinterpret_cast<const float4*>(src);
        const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
        const __half2 h0 = floats_to_half2_rn_sat(f0.x, f0.y);
        const __half2 h1 = floats_to_half2_rn_sat(f0.z, f0.w);
        const __half2 h2 = floats_to_half2_rn_sat(f1.x, f1.y);
        const __half2 h3 = floats_to_half2_rn_sat(f1.z, f1.w);
        uint4 out4;
        std::memcpy(&out4.x, &h0, 4);
        std::memcpy(&out4.y, &h1, 4);
        std::memcpy(&out4.z, &h2, 4);
        std::memcpy(&out4.w, &h3, 4);
        return out4;
    };

    for (size_t tile = split; tile < n_tiles; tile += splits) {
        const size_t k0 = tile << 5;
        const size_t tile_len = min(size_t(32), total_keys - k0);

        // Cooperative 128-bit K + transposed V load (ring FP16 + ephemeral block F32->FP16).
        for (unsigned idx = tid; idx < 32u * 16u; idx += 128u) {
            const unsigned j = idx >> 4;
            const unsigned d8 = (idx & 15u) << 3;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (j < tile_len) {
                const size_t ki = k0 + j;
                if (ki < n_ring) {
                    const size_t slot = (global_begin + ki) % window;
                    const size_t off = (slot * kv_heads + kvh) * 128 + d8;
                    kv = *reinterpret_cast<const uint4*>(k_ring + off);
                    vv = *reinterpret_cast<const uint4*>(v_ring + off);
                } else {
                    const size_t br = ki - n_ring;
                    const size_t off = (br * kv_heads + kvh) * 128 + d8;
                    kv = pack_f32_8(k_block + off);
                    vv = pack_f32_8(v_block + off);
                }
            }
            *reinterpret_cast<uint4*>(&smem_kv[j][d8]) = kv;
            muse_store_u4_to_vt_swz(vv, d8, j, smem_v_t);
        }
        __syncthreads();

        // Phase 1: 4-way parallel QK WMMA (2 d-halves x 2 k-halves).
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
        gqa_wmma_float8 s_acc = {};
        const _Float16* k_f16 = reinterpret_cast<const _Float16*>(&smem_kv[wk * 16u + c][wg * 64u + hg * 8u]);
        #pragma unroll
        for (unsigned step = 0; step < 4u; ++step) {
            const gqa_wmma_half8 b = *reinterpret_cast<const gqa_wmma_half8*>(k_f16 + step * 16);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[step], b, s_acc);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_s[wg][hg * 8u + i][wk * 16u + c] = s_acc[i];
        }
#else
        (void)q_reg; (void)smem_s;
#endif
#else
        float s0[4] = {}, s1[4] = {};
        #pragma unroll
        for (unsigned step = 0; step < 4u; ++step) {
            const unsigned d0 = wg * 64u + step * 16u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_q[g][d0 + 2u * t4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_q[g + 8u][d0 + 2u * t4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_q[g][d0 + 8u + 2u * t4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_q[g + 8u][d0 + 8u + 2u * t4]);
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&smem_kv[wk * 16u + g][d0 + 2u * t4]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&smem_kv[wk * 16u + g][d0 + 8u + 2u * t4]);
            gqa_wmma_mma16(s0, a0, a1, a2, a3, b0_0, b1_0);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&smem_kv[wk * 16u + 8u + g][d0 + 2u * t4]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&smem_kv[wk * 16u + 8u + g][d0 + 8u + 2u * t4]);
            gqa_wmma_mma16(s1, a0, a1, a2, a3, b0_1, b1_1);
        }
        smem_s[wg][g][wk * 16u + 2u * t4] = s0[0];
        smem_s[wg][g][wk * 16u + 2u * t4 + 1u] = s0[1];
        smem_s[wg][g + 8u][wk * 16u + 2u * t4] = s0[2];
        smem_s[wg][g + 8u][wk * 16u + 2u * t4 + 1u] = s0[3];
        smem_s[wg][g][wk * 16u + 8u + 2u * t4] = s1[0];
        smem_s[wg][g][wk * 16u + 8u + 2u * t4 + 1u] = s1[1];
        smem_s[wg][g + 8u][wk * 16u + 8u + 2u * t4] = s1[2];
        smem_s[wg][g + 8u][wk * 16u + 8u + 2u * t4 + 1u] = s1[3];
#endif
        __syncthreads();

        // Phase 2: 32-lane online softmax over 32 keys (each of 4 warps handles 4 rows).
        const size_t ki = k0 + lane;
        #pragma unroll
        for (unsigned hi = 0; hi < 4u; ++hi) {
            const unsigned r = warp * 4u + hi;
            if (r >= rows) {
                smem_p[r][lane] = __float2half_rn(0.0f);
                continue;
            }
            const size_t rb = smem_rbegin[r];
            const bool v0 = (lane < tile_len) && ((ki >= n_ring) || (global_begin + ki >= rb));
            const float sv = v0 ? (smem_s[0][r][lane] + smem_s[1][r][lane]) : -INFINITY;
            float tmax = sv;
            #pragma unroll
            for (unsigned off = 16; off > 0; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor(tmax, off, 32));
            }
            if (tmax == -INFINITY) {
                smem_p[r][lane] = __float2half_rn(0.0f);
                if (lane == 0) smem_alpha[r] = 1.0f;
            } else {
                const float m_old = m_run[hi];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                const float pv = v0 ? expf(sv - m_new) : 0.0f;
                float tile_l = pv;
                #pragma unroll
                for (unsigned off = 16; off > 0; off >>= 1) {
                    tile_l += __shfl_xor(tile_l, off, 32);
                }
                smem_p[r][lane] = __float2half_rn(pv);
                m_run[hi] = m_new;
                l_run[hi] = fmaf(l_run[hi], alpha, tile_l);
                if (lane == 0) {
                    smem_alpha[r] = alpha;
                }
            }
        }
        __syncthreads();

        // Phase 3: 4-way parallel PV WMMA from transposed smem_v_t (warp w owns output cols w*32..w*32+31).
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = smem_alpha[hg * 8u + i];
            o_acc[0][i] *= a;
            o_acc[1][i] *= a;
        }
        const _Float16* p_f16 = reinterpret_cast<const _Float16*>(&smem_p[c][hg * 8]);
        #pragma unroll
        for (unsigned ks = 0; ks < 2u; ++ks) {
            const gqa_wmma_half8 a = *reinterpret_cast<const gqa_wmma_half8*>(p_f16 + ks * 16);
            const unsigned k_lo = ks * 16u + hg * 8u;
            #pragma unroll
            for (unsigned dt = 0; dt < 2u; ++dt) {
                const unsigned d_col = warp * 32u + dt * 16u + c;
                const gqa_wmma_half8 b = *reinterpret_cast<const gqa_wmma_half8*>(&smem_v_t[d_col][k_lo ^ ((d_col & 3u) << 3)]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, o_acc[dt]);
            }
        }
#endif
#else
        const float a_lo = smem_alpha[g];
        const float a_hi = smem_alpha[g + 8u];
        #pragma unroll
        for (unsigned dt = 0; dt < 4u; ++dt) {
            o_acc[dt][0] *= a_lo;
            o_acc[dt][1] *= a_lo;
            o_acc[dt][2] *= a_hi;
            o_acc[dt][3] *= a_hi;
        }
        #pragma unroll
        for (unsigned ks = 0; ks < 2u; ++ks) {
            const unsigned kk = ks * 16u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_p[g][kk + 2u * t4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_p[g + 8u][kk + 2u * t4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_p[g][kk + 8u + 2u * t4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_p[g + 8u][kk + 8u + 2u * t4]);
            const unsigned ko0 = kk + 2u * t4;
            const unsigned ko1 = kk + 8u + 2u * t4;
            #pragma unroll
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const unsigned d_col = warp * 32u + dt * 8u + g;
                const unsigned swz = (d_col & 3u) << 3;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_v_t[d_col][ko0 ^ swz]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_v_t[d_col][ko1 ^ swz]);
                gqa_wmma_mma16(o_acc[dt], a0, a1, a2, a3, b0, b1);
            }
        }
#endif
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (unsigned hi = 0; hi < 4u; ++hi) {
            smem_m[warp * 4u + hi] = m_run[hi];
            smem_l[warp * 4u + hi] = l_run[hi];
        }
    }
    __syncthreads();

    auto store_elem = [&](unsigned r, unsigned d_col, float val) {
        if (r < rows) {
            if (splits == 1) {
                const float lv = smem_l[r];
                out[(size_t(r) * heads + h) * 128 + d_col] = (lv > 0.0f) ? (val / lv) : 0.0f;
            } else {
                const size_t p_idx = (h * splits + split) * rows + r;
                partial_out[p_idx * 128 + d_col] = val;
            }
        }
    };
#if defined(__HIPCC__)
    #pragma unroll
    for (unsigned dt = 0; dt < 2u; ++dt) {
        const unsigned d_col = warp * 32u + dt * 16u + c;
        #pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            store_elem(hg * 8u + i, d_col, o_acc[dt][i]);
        }
    }
#else
    #pragma unroll
    for (unsigned dt = 0; dt < 4u; ++dt) {
        const unsigned d_base = warp * 32u + dt * 8u;
        store_elem(g,      d_base + 2u * t4,      o_acc[dt][0]);
        store_elem(g,      d_base + 2u * t4 + 1u, o_acc[dt][1]);
        store_elem(g + 8u, d_base + 2u * t4,      o_acc[dt][2]);
        store_elem(g + 8u, d_base + 2u * t4 + 1u, o_acc[dt][3]);
    }
#endif
    if (splits > 1 && tid < rows) {
        const size_t p_idx = (h * splits + split) * rows + tid;
        partial_ml[p_idx * 2 + 0] = smem_m[tid];
        partial_ml[p_idx * 2 + 1] = smem_l[tid];
    }
}

// Fast 128-thread Split-K combine for muse_dflash_attn_wmma_kernel (1 CTA per (head, row), zero barriers).
__global__ void __launch_bounds__(128) muse_dflash_attn_reduce_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    size_t rows,
    size_t heads,
    size_t splits,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t h = blockIdx.x;
    const size_t r = blockIdx.y;
    const unsigned d_col = threadIdx.x; // 0..127
    if (h >= heads || r >= rows) return;

    float m_max = -INFINITY;
    for (size_t s = 0; s < splits; ++s) {
        const size_t p_idx = (h * splits + s) * rows + r;
        const float ls = partial_ml[p_idx * 2 + 1];
        if (ls > 0.0f) {
            m_max = fmaxf(m_max, partial_ml[p_idx * 2 + 0]);
        }
    }
    if (m_max == -INFINITY) {
        out[(r * heads + h) * 128 + d_col] = 0.0f;
        return;
    }
    float acc = 0.0f;
    float l_tot = 0.0f;
    for (size_t s = 0; s < splits; ++s) {
        const size_t p_idx = (h * splits + s) * rows + r;
        const float ls = partial_ml[p_idx * 2 + 1];
        if (ls > 0.0f) {
            const float w = expf(partial_ml[p_idx * 2 + 0] - m_max);
            l_tot = fmaf(w, ls, l_tot);
            acc = fmaf(w, partial_out[p_idx * 128 + d_col], acc);
        }
    }
    out[(r * heads + h) * 128 + d_col] = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
}

// -----------------------------------------------------------------------------
// 6. Fast GPU Argmax (k == 1) & Top-K (k <= 64) per row
//    k == 1: single-pass float4 vectorized warp-shuffle argmax (64 tiles -> ~8 us!).
//    k = 2..64: float4 initial scan + warp-shuffle reduction (2 barriers vs 9/iter).
// -----------------------------------------------------------------------------
constexpr int MUSE_TOPK_TILES = 16;

__global__ void __launch_bounds__(256) muse_argmax_stage1_kernel(
    const float* __restrict__ logits,
    size_t rows,
    size_t cols,
    size_t tiles,
    uint32_t col_offset,
    float* __restrict__ tmp_vals,
    uint32_t* __restrict__ tmp_ids) {
    SD_KERNEL_ACQUIRE;
    const size_t tile = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned tid = threadIdx.x;
    if (row >= rows || tile >= tiles) return;

    const size_t per_tile = (cols + tiles - 1) / tiles;
    const size_t c_beg = tile * per_tile;
    const size_t c_end = min(cols, c_beg + per_tile);
    const float* src = logits + row * cols;

    float best_v = -INFINITY;
    uint32_t best_c = UINT32_MAX;
    const auto update = [&](float v, uint32_t idx) {
        if (v > best_v || (v == best_v && idx < best_c)) {
            best_v = v;
            best_c = idx;
        }
    };
    size_t c = c_beg + tid;
    if ((uintptr_t(src) & 15u) == 0 && (c_beg & 3u) == 0) {
        const size_t c_end4 = c_end & ~size_t(3);
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (size_t i = (c_beg >> 2) + tid; i < (c_end4 >> 2); i += 256) {
            const float4 v = src4[i];
            const uint32_t base = uint32_t(i << 2);
            update(v.x, base);
            update(v.y, base + 1);
            update(v.z, base + 2);
            update(v.w, base + 3);
        }
        for (size_t rem = c_end4 + tid; rem < c_end; rem += 256) {
            update(src[rem], uint32_t(rem));
        }
    } else {
        for (; c < c_end; c += 256) {
            update(src[c], uint32_t(c));
        }
    }

    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const uint32_t oc = __shfl_xor(best_c, off, 32);
        if (ov > best_v || (ov == best_v && oc < best_c)) {
            best_v = ov;
            best_c = oc;
        }
    }
    __shared__ float w_val[8];
    __shared__ uint32_t w_col[8];
    if (lane == 0) {
        w_val[warp] = best_v;
        w_col[warp] = best_c;
    }
    __syncthreads();
    if (tid < 32) {
        float bv = (tid < 8) ? w_val[tid] : -INFINITY;
        uint32_t bc = (tid < 8) ? w_col[tid] : UINT32_MAX;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const uint32_t oc = __shfl_xor(bc, off, 32);
            if (ov > bv || (ov == bv && oc < bc)) {
                bv = ov;
                bc = oc;
            }
        }
        if (tid == 0) {
            const size_t out_idx = row * tiles + tile;
            tmp_vals[out_idx] = bv;
            tmp_ids[out_idx] = (bc == UINT32_MAX) ? UINT32_MAX : (col_offset + bc);
        }
    }
}

__device__ __forceinline__ float muse_apply_softcap(float x, float scale, float softcap) {
    float v = x * scale;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    return v;
}

__global__ void __launch_bounds__(64) muse_argmax_stage2_kernel(
    const float* __restrict__ tmp_vals,
    const uint32_t* __restrict__ tmp_ids,
    size_t rows,
    size_t tiles,
    float logit_scale,
    float softcap,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_ids) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    if (row >= rows) return;

    float bv = -INFINITY;
    uint32_t bid = UINT32_MAX;
    const float* tv = tmp_vals + row * tiles;
    const uint32_t* ti = tmp_ids + row * tiles;
    for (size_t i = tid; i < tiles; i += 64) {
        const float v = tv[i];
        const uint32_t id = ti[i];
        if (id != UINT32_MAX && (bid == UINT32_MAX || v > bv || (v == bv && id < bid))) {
            bv = v;
            bid = id;
        }
    }
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const uint32_t oid = __shfl_xor(bid, off, 32);
        if (oid != UINT32_MAX && (bid == UINT32_MAX || ov > bv || (ov == bv && oid < bid))) {
            bv = ov;
            bid = oid;
        }
    }
    __shared__ float w_val[2];
    __shared__ uint32_t w_id[2];
    if (lane == 0) {
        w_val[warp] = bv;
        w_id[warp] = bid;
    }
    __syncthreads();
    if (tid == 0) {
        float v0 = w_val[0], v1 = w_val[1];
        uint32_t i0 = w_id[0], i1 = w_id[1];
        if (i1 != UINT32_MAX && (i0 == UINT32_MAX || v1 > v0 || (v1 == v0 && i1 < i0))) {
            v0 = v1;
            i0 = i1;
        }
        if (i0 != UINT32_MAX && (logit_scale != 1.0f || softcap > 0.0f)) {
            v0 = muse_apply_softcap(v0, logit_scale, softcap);
        }
        out_vals[row] = v0;
        out_ids[row] = i0;
    }
}

__device__ __forceinline__ uint32_t muse_topk_ord(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u; // canonicalize -0.0f -> +0.0f so ties match IEEE-754 ==
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ bool muse_topk_better(uint32_t oa, uint32_t ia, uint32_t ob, uint32_t ib) {
    return (oa > ob) || (oa == ob && ia < ib);
}

// Fast 1024-bin LDS radix-threshold + parallel bitonic-sort top-K (k <= 64) with exact
// lowest-id tie-breaking, NaN immunity, optional inline logit_scale + tanh softcap,
// and optional FP64-accumulated softmax partition sum Z.
template <bool SOFTCAP>
__global__ void __launch_bounds__(256) muse_topk_stage1_kernel(
    const float* __restrict__ logits,
    size_t rows,
    size_t cols,
    size_t tiles,
    size_t k,
    uint32_t col_offset,
    float inv_temp,
    float logit_scale,
    float softcap,
    float* __restrict__ tmp_vals,
    uint32_t* __restrict__ tmp_ids,
    float* __restrict__ tmp_m,
    float* __restrict__ tmp_s) {
    SD_KERNEL_ACQUIRE;
    const size_t tile = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned tid = threadIdx.x;
    if (row >= rows || tile >= tiles) return;

    const size_t per_tile = (cols + tiles - 1) / tiles;
    const size_t c_beg = tile * per_tile;
    const size_t c_end = min(cols, c_beg + per_tile);
    const float* src = logits + row * cols;

    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const bool want_z = tmp_m && tmp_s && inv_temp > 0.0f;
    auto xform = [&](float raw) -> float {
        if constexpr (SOFTCAP) {
            return muse_apply_softcap(raw, logit_scale, softcap);
        } else {
            return raw;
        }
    };

    __shared__ uint32_t s_hist[1024];
    __shared__ uint32_t s_warp_sum[8];
    __shared__ uint32_t s_cand_ord[256];
    __shared__ float s_cand_val[256];
    __shared__ uint32_t s_cand_col[256];
    __shared__ float w_val[8];
    __shared__ float w_sum[8];
    __shared__ uint32_t s_cut_bin;
    __shared__ uint32_t s_strict_cnt;
    __shared__ uint32_t s_cut_cnt;
    __shared__ uint32_t s_total_valid;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_eq_taken;

    // 1. Pass 0: top-10-bit radix histogram + optional online softmax (m, s) in one coalesced read.
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) s_hist[tid + i * 256u] = 0u;
    __syncthreads();

    float local_m = -INFINITY;
    float local_s = 0.0f;
    auto push_val = [&](float raw) {
        const float v = xform(raw);
        if (!isnan(v)) {
            const uint32_t ord = muse_topk_ord(v);
            atomicAdd(&s_hist[ord >> 22], 1u);
            if (want_z) {
                const float sv = v * inv_temp;
                if (isfinite(sv)) {
                    if (sv > local_m) {
                        local_s = (local_m == -INFINITY) ? 1.0f : fmaf(local_s, expf(local_m - sv), 1.0f);
                        local_m = sv;
                    } else {
                        local_s += expf(sv - local_m);
                    }
                }
            }
        }
    };
    if ((uintptr_t(src) & 15u) == 0 && (c_beg & 3u) == 0) {
        const size_t c_end4 = c_end & ~size_t(3);
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (size_t i = (c_beg >> 2) + tid; i < (c_end4 >> 2); i += 256) {
            const float4 v = src4[i];
            push_val(v.x);
            push_val(v.y);
            push_val(v.z);
            push_val(v.w);
        }
        for (size_t rem = c_end4 + tid; rem < c_end; rem += 256) {
            push_val(src[rem]);
        }
    } else {
        for (size_t c = c_beg + tid; c < c_end; c += 256) {
            push_val(src[c]);
        }
    }
    __syncthreads();

    if (want_z) {
        float wm = local_m;
        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        float ws = (local_m == -INFINITY) ? 0.0f : (local_s * expf(local_m - wm));
        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            w_val[warp] = wm;
            w_sum[warp] = ws;
        }
        __syncthreads();
        if (tid == 0) {
            float bm = -INFINITY;
            for (int w = 0; w < 8; ++w) bm = fmaxf(bm, w_val[w]);
            double bs = 0.0;
            for (int w = 0; w < 8; ++w) {
                if (w_sum[w] > 0.0f) {
                    bs += double(w_sum[w]) * exp(double(w_val[w]) - double(bm));
                }
            }
            tmp_m[row * tiles + tile] = bm;
            tmp_s[row * tiles + tile] = float(bs);
        }
        __syncthreads();
    }

    // Parallel descending prefix scan over 1024 bins to locate the unique cutoff bin for `target_need`.
    auto find_cut_bin = [&](uint32_t target_need) {
        const unsigned j0 = tid * 4u;
        const unsigned b0 = 1023u - j0;
        const unsigned b1 = 1022u - j0;
        const unsigned b2 = 1021u - j0;
        const unsigned b3 = 1020u - j0;
        const uint32_t h0 = s_hist[b0];
        const uint32_t h1 = s_hist[b1];
        const uint32_t h2 = s_hist[b2];
        const uint32_t h3 = s_hist[b3];
        const uint32_t s4 = h0 + h1 + h2 + h3;
        uint32_t w_inc = s4;
        #pragma unroll
        for (unsigned off = 1u; off < 32u; off <<= 1) {
            const uint32_t up = __shfl_up(w_inc, off, 32);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31u) s_warp_sum[warp] = w_inc;
        __syncthreads();
        uint32_t w_off = 0u;
        #pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) {
            if (w < warp) w_off += s_warp_sum[w];
        }
        const uint32_t base_excl = w_off + (w_inc - s4);
        const uint32_t p0 = base_excl + h0;
        const uint32_t p1 = p0 + h1;
        const uint32_t p2 = p1 + h2;
        const uint32_t p3 = p2 + h3;
        if (tid == 0u) {
            s_cut_bin = 0u;
            s_strict_cnt = 0u;
            s_cut_cnt = 0u;
        }
        if (tid == 255u) s_total_valid = p3;
        __syncthreads();
        if (base_excl < target_need && p0 >= target_need)      { s_cut_bin = b0; s_strict_cnt = base_excl; s_cut_cnt = h0; }
        else if (p0 < target_need && p1 >= target_need)        { s_cut_bin = b1; s_strict_cnt = p0;        s_cut_cnt = h1; }
        else if (p1 < target_need && p2 >= target_need)        { s_cut_bin = b2; s_strict_cnt = p1;        s_cut_cnt = h2; }
        else if (p2 < target_need && p3 >= target_need)        { s_cut_bin = b3; s_strict_cnt = p2;        s_cut_cnt = h3; }
        __syncthreads();
    };

    // 2. Find radix threshold narrowing candidates to <= 256 (1 pass on normal logits; up to 4 on heavy ties).
    constexpr unsigned SHIFTS[4] = {22u, 12u, 2u, 0u};
    constexpr uint32_t BMASKS[4] = {1023u, 1023u, 1023u, 3u};
    uint32_t prefix_val = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t need = uint32_t(k);
    uint32_t strict_total = 0u;
    uint32_t thresh_ord = 1u;
    bool exact_thresh = false;

    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) {
            __syncthreads();
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) s_hist[tid + i * 256u] = 0u;
            __syncthreads();
            const unsigned sh = SHIFTS[pass];
            const uint32_t bm = BMASKS[pass];
            for (size_t c = c_beg + tid; c < c_end; c += 256) {
                const float v = xform(src[c]);
                if (!isnan(v)) {
                    const uint32_t ord = muse_topk_ord(v);
                    if ((ord & prefix_mask) == prefix_val) {
                        atomicAdd(&s_hist[(ord >> sh) & bm], 1u);
                    }
                }
            }
            __syncthreads();
        }
        find_cut_bin(need);
        if (pass == 0 && s_total_valid <= 256u) {
            thresh_ord = 1u;
            exact_thresh = false;
            break;
        }
        const uint32_t b_cut = s_cut_bin;
        const uint32_t above_in_pass = s_strict_cnt;
        const uint32_t bin_cnt = s_cut_cnt;
        if (strict_total + above_in_pass + bin_cnt <= 256u) {
            thresh_ord = prefix_val | (b_cut << SHIFTS[pass]);
            exact_thresh = false;
            break;
        }
        strict_total += above_in_pass;
        need -= above_in_pass;
        prefix_val |= (b_cut << SHIFTS[pass]);
        prefix_mask |= (BMASKS[pass] << SHIFTS[pass]);
        if (pass == 3) {
            thresh_ord = prefix_val;
            exact_thresh = true;
        }
    }

    // 3. Gather <= 256 candidates into LDS (L1-hot re-read of tile).
    s_cand_ord[tid] = 0u;
    s_cand_val[tid] = -INFINITY;
    s_cand_col[tid] = UINT32_MAX;
    if (tid == 0u) {
        s_cand_cnt = 0u;
        s_eq_taken = 0u;
    }
    __syncthreads();

    if (!exact_thresh) {
        for (size_t c = c_beg + tid; c < c_end; c += 256) {
            const float v = xform(src[c]);
            if (!isnan(v)) {
                const uint32_t ord = muse_topk_ord(v);
                if (ord >= thresh_ord) {
                    const uint32_t slot = atomicAdd(&s_cand_cnt, 1u);
                    if (slot < 256u) {
                        s_cand_ord[slot] = ord;
                        s_cand_val[slot] = v;
                        s_cand_col[slot] = uint32_t(c);
                    }
                }
            }
        }
    } else {
        if (strict_total > 0u) {
            for (size_t c = c_beg + tid; c < c_end; c += 256) {
                const float v = xform(src[c]);
                if (!isnan(v)) {
                    const uint32_t ord = muse_topk_ord(v);
                    if (ord > thresh_ord) {
                        const uint32_t slot = atomicAdd(&s_cand_cnt, 1u);
                        if (slot < 256u) {
                            s_cand_ord[slot] = ord;
                            s_cand_val[slot] = v;
                            s_cand_col[slot] = uint32_t(c);
                        }
                    }
                }
            }
            __syncthreads();
        }
        // Heavy exact-value tie at cutoff: collect the `need` lowest-index columns in lockstep.
        const uint32_t base_cnt = s_cand_cnt;
        for (size_t base = c_beg; base < c_end; base += 256) {
            if (s_eq_taken >= need) break;
            const size_t c = base + tid;
            float v = 0.0f;
            bool eq = false;
            if (c < c_end) {
                v = xform(src[c]);
                eq = !isnan(v) && (muse_topk_ord(v) == thresh_ord);
            }
            const uint32_t bit = eq ? 1u : 0u;
            uint32_t w_inc = bit;
            #pragma unroll
            for (unsigned off = 1u; off < 32u; off <<= 1) {
                const uint32_t up = __shfl_up(w_inc, off, 32);
                if (lane >= off) w_inc += up;
            }
            if (lane == 31u) s_warp_sum[warp] = w_inc;
            __syncthreads();
            uint32_t w_off = 0u;
            uint32_t chunk_tot = 0u;
            #pragma unroll
            for (unsigned w = 0u; w < 8u; ++w) {
                if (w < warp) w_off += s_warp_sum[w];
                chunk_tot += s_warp_sum[w];
            }
            const uint32_t rank = w_off + (w_inc - bit);
            const uint32_t taken = s_eq_taken;
            if (eq && taken + rank < need) {
                const uint32_t slot = base_cnt + taken + rank;
                if (slot < 256u) {
                    s_cand_ord[slot] = thresh_ord;
                    s_cand_val[slot] = v;
                    s_cand_col[slot] = uint32_t(c);
                }
            }
            __syncthreads();
            if (tid == 0u) s_eq_taken = taken + chunk_tot;
            __syncthreads();
        }
        if (tid == 0u) {
            const uint32_t added = (s_eq_taken < need) ? s_eq_taken : need;
            s_cand_cnt = base_cnt + added;
        }
    }
    __syncthreads();

    if (tid >= s_cand_cnt) {
        s_cand_ord[tid] = 0u;
        s_cand_val[tid] = -INFINITY;
        s_cand_col[tid] = UINT32_MAX;
    }
    __syncthreads();

    // 4. Parallel 256-element bitonic sort in LDS (128 disjoint pairs/step -> descending ord, ascending col).
    for (unsigned size = 2u; size <= 256u; size <<= 1) {
        for (unsigned stride = size >> 1; stride > 0u; stride >>= 1) {
            if (tid < 128u) {
                const unsigned low = tid & (stride - 1u);
                const unsigned i = ((tid - low) << 1) | low;
                const unsigned ixj = i | stride;
                const bool desc = ((i & size) == 0u);
                const uint32_t oa = s_cand_ord[i], ia = s_cand_col[i];
                const uint32_t ob = s_cand_ord[ixj], ib = s_cand_col[ixj];
                const bool a_better = muse_topk_better(oa, ia, ob, ib);
                if (desc ? (!a_better && !(oa == ob && ia == ib)) : a_better) {
                    const float va = s_cand_val[i], vb = s_cand_val[ixj];
                    s_cand_ord[i] = ob; s_cand_val[i] = vb; s_cand_col[i] = ib;
                    s_cand_ord[ixj] = oa; s_cand_val[ixj] = va; s_cand_col[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    const size_t out_base = (row * tiles + tile) * k;
    if (tid < k) {
        const uint32_t col = s_cand_col[tid];
        tmp_vals[out_base + tid] = (col == UINT32_MAX) ? -INFINITY : s_cand_val[tid];
        tmp_ids[out_base + tid] = (col == UINT32_MAX) ? UINT32_MAX : (col_offset + col);
    }
}

__global__ void __launch_bounds__(256) muse_topk_stage2_kernel(
    const float* __restrict__ tmp_vals,
    const uint32_t* __restrict__ tmp_ids,
    const float* __restrict__ tmp_m,
    const float* __restrict__ tmp_s,
    size_t rows,
    size_t tiles,
    size_t k,
    float inv_temp,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_z) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    if (row >= rows) return;

    const unsigned n_cand = unsigned(tiles * k); // <= 1024
    unsigned sort_n = 2u;
    while (sort_n < n_cand) sort_n <<= 1;

    const float* cv = tmp_vals + row * size_t(n_cand);
    const uint32_t* ci = tmp_ids + row * size_t(n_cand);

    __shared__ uint32_t s_ord[1024];
    __shared__ float s_val[1024];
    __shared__ uint32_t s_id[1024];
    for (unsigned i = tid; i < sort_n; i += 256u) {
        if (i < n_cand) {
            const uint32_t id = ci[i];
            const float v = cv[i];
            if (id != UINT32_MAX && !isnan(v)) {
                s_ord[i] = muse_topk_ord(v);
                s_val[i] = v;
                s_id[i] = id;
            } else {
                s_ord[i] = 0u;
                s_val[i] = -INFINITY;
                s_id[i] = UINT32_MAX;
            }
        } else {
            s_ord[i] = 0u;
            s_val[i] = -INFINITY;
            s_id[i] = UINT32_MAX;
        }
    }
    __syncthreads();

    const unsigned half_n = sort_n >> 1;
    for (unsigned size = 2u; size <= sort_n; size <<= 1) {
        for (unsigned stride = size >> 1; stride > 0u; stride >>= 1) {
            for (unsigned p = tid; p < half_n; p += 256u) {
                const unsigned low = p & (stride - 1u);
                const unsigned i = ((p - low) << 1) | low;
                const unsigned ixj = i | stride;
                const bool desc = ((i & size) == 0u);
                const uint32_t oa = s_ord[i], ia = s_id[i];
                const uint32_t ob = s_ord[ixj], ib = s_id[ixj];
                const bool a_better = muse_topk_better(oa, ia, ob, ib);
                if (desc ? (!a_better && !(oa == ob && ia == ib)) : a_better) {
                    const float va = s_val[i], vb = s_val[ixj];
                    s_ord[i] = ob; s_val[i] = vb; s_id[i] = ib;
                    s_ord[ixj] = oa; s_val[ixj] = va; s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    const size_t out_base = row * k;
    if (tid < k) {
        out_vals[out_base + tid] = s_val[tid];
        out_ids[out_base + tid] = s_id[tid];
    }
    if (tid == 0u && out_z && tmp_m && tmp_s && inv_temp > 0.0f) {
        const float row_max = s_val[0];
        if (isfinite(row_max)) {
            const double m_ref = double(row_max) * double(inv_temp);
            double z_sum = 0.0;
            const float* rm = tmp_m + row * tiles;
            const float* rs = tmp_s + row * tiles;
            for (size_t t = 0; t < tiles; ++t) {
                if (rs[t] > 0.0f) {
                    z_sum += double(rs[t]) * exp(double(rm[t]) - m_ref);
                }
            }
            out_z[row] = float(z_sum);
        } else {
            out_z[row] = 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Direct FP16 / Quantized FP16 WMMA / Tensor-Core Dense Linear (1 <= M <= 16)
//    Supports F16 (1), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23),
//    multi-matrix fusion (up to 4 matrices sharing input), and optional fused
//    PartLink send (LinkTail with out == nullptr).
// -----------------------------------------------------------------------------
struct DenseWmmaItem {
    const uint8_t* data;
    size_t row_bytes;
    size_t rows;
    float* output;
    size_t output_stride;
    unsigned block_start;
    unsigned block_end;
};

struct DenseWmmaList {
    DenseWmmaItem items[4];
    int count;
};

// Optional LoRA epilogue fused into WMMA output write/send:
// b is [rank, width] transposed and pre-scaled; t is [steps, rank] computed by muse_lora_proj_a / muse_swiglu_lora_a.
struct LoraEpilogue {
    const float* b;
    const float* t;
    uint32_t rank;
    uint32_t width;
};

#if defined(__HIPCC__)
constexpr int DW_BLOCK_K = 64;
constexpr int DW_LDS_K = DW_BLOCK_K + 8;

__device__ __forceinline__ uint32_t dw_pack(float a, float b) {
    const moe_half2 v = {_Float16(a), _Float16(b)};
    return __builtin_bit_cast(uint32_t, v);
}
__device__ __forceinline__ float dw_half_f32(uint32_t bits) {
    return __half2float(__ushort_as_half(uint16_t(bits)));
}
__device__ __forceinline__ uint32_t dw_u16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ uint32_t dw_u32(const uint8_t* p) { return *reinterpret_cast<const moe_word_u*>(p); }
__device__ __forceinline__ uint2 dw_u64(const uint8_t* p) { return *reinterpret_cast<const moe_word2_u*>(p); }
__device__ __forceinline__ moe_word4 dw_u128(const uint8_t* p) { return *reinterpret_cast<const moe_word4_u*>(p); }
__device__ __forceinline__ uint32_t dw_hmul(uint32_t a, uint32_t b) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(moe_half2, a) * __builtin_bit_cast(moe_half2, b));
}
__device__ __forceinline__ uint32_t dw_hadd(uint32_t a, uint32_t b) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(moe_half2, a) + __builtin_bit_cast(moe_half2, b));
}
__device__ __forceinline__ uint32_t dw_hfma(uint32_t a, uint32_t b, uint32_t c) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(moe_half2, a) * __builtin_bit_cast(moe_half2, b) + __builtin_bit_cast(moe_half2, c));
}
__device__ __forceinline__ uint32_t dw_byte_pair(uint32_t bytes, int high) {
    return __builtin_amdgcn_perm(0x64646464u, bytes, high ? 0x04030402u : 0x04010400u);
}
__device__ __forceinline__ uint32_t dw_byte_pair_4c(uint32_t bytes, int high) {
    return __builtin_amdgcn_perm(0x4C4C4C4Cu, bytes, high ? 0x04030402u : 0x04010400u);
}
__device__ __forceinline__ uint32_t dw_iq4_bytes(uint32_t nibbles) {
    const uint32_t select = nibbles & 0x07070707u;
    const uint32_t low = __builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, select);
    const uint32_t high = __builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, select);
    const uint32_t mask = ((nibbles >> 3) & 0x01010101u) * 0xFFu;
    return (low & ~mask) | (high & mask);
}

template <int span>
__device__ __forceinline__ size_t dw_step_column(size_t step, int c) {
    constexpr size_t per_unit = span / DW_BLOCK_K;
    return (step / per_unit) * span + (c & 1) * (span / 2) + ((step % per_unit) * (DW_BLOCK_K / 16) + (c >> 1)) * 8;
}

template <int kind> struct DenseUnit;

template <> struct DenseUnit<1> { // F16
    static constexpr int span = 64;
    uint32_t h[16];
    __device__ void load(const uint8_t* row, size_t unit, unsigned half) {
        const uint8_t* b = row + (2 * unit + half) * 64;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const moe_word4 v = dw_u128(b + 16 * i);
            #pragma unroll
            for (int j = 0; j < 4; ++j) h[4 * i + j] = v[j];
        }
    }
    __device__ void load_soa(const uint8_t* data, size_t tile, size_t unit, size_t units, unsigned lane) {
        const uint8_t* tb = data + (tile * units + unit) * F16_SOA_UNIT_BYTES;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const moe_word4 v = dw_u128(tb + size_t(i) * 512 + size_t(lane) * 16);
            #pragma unroll
            for (int j = 0; j < 4; ++j) h[4 * i + j] = v[j];
        }
    }
    __device__ void decode(int p, uint32_t (&out)[4]) const {
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = h[4 * p + i];
    }
};

template <> struct DenseUnit<8> { // Q8_0
    static constexpr int span = 64;
    uint32_t qs[8], d;
    __device__ void load(const uint8_t* row, size_t unit, unsigned half) {
        const uint8_t* b = row + (2 * unit + half) * 34;
        const moe_word4 q0 = dw_u128(b + 2), q1 = dw_u128(b + 18);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { qs[i] = q0[i]; qs[4 + i] = q1[i]; }
        d = dw_u16(b);
    }
    __device__ void load_soa(const uint8_t* data, size_t tile, size_t unit, size_t units, unsigned lane) {
        const uint8_t* tb = data + (tile * units + unit) * Q8_SOA_UNIT_BYTES;
        const unsigned r = lane & 15u;
        const unsigned half = lane >> 4;
        const uint32_t d_pair = *reinterpret_cast<const uint32_t*>(tb + size_t(r) * 4);
        d = half ? (d_pair >> 16) : (d_pair & 0xffffu);
        const moe_word4 q0 = dw_u128(tb + 64 + size_t(lane) * 16);
        const moe_word4 q1 = dw_u128(tb + 576 + size_t(lane) * 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { qs[i] = q0[i]; qs[4 + i] = q1[i]; }
    }
    __device__ void decode(int p, uint32_t (&out)[4]) const {
        const uint32_t scale = d | (d << 16), bias = 0xE480E480u;
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t bytes = qs[2 * p + w] ^ 0x80808080u;
            out[2 * w] = dw_hmul(dw_hadd(dw_byte_pair(bytes, 0), bias), scale);
            out[2 * w + 1] = dw_hmul(dw_hadd(dw_byte_pair(bytes, 1), bias), scale);
        }
    }
};

template <> struct DenseUnit<12> { // Q4_K (packed FP16 decode)
    static constexpr int span = 256;
    uint32_t qs[16], d, scales, minimums;
    __device__ void load(const uint8_t* row, size_t unit, unsigned h) {
        const uint8_t* b = row + unit * 144;
        const moe_word4 head = dw_u128(b);
        d = head[0];
        scales = h ? (head[3] & 0x0f0f0f0fu) | ((head[1] >> 2) & 0x30303030u) : head[1] & 0x3f3f3f3fu;
        minimums = h ? ((head[3] >> 4) & 0x0f0f0f0fu) | ((head[2] >> 2) & 0x30303030u) : head[2] & 0x3f3f3f3fu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const moe_word4 q = dw_u128(b + 16 + 64 * h + 16 * i);
            for (int j = 0; j < 4; ++j) qs[4 * i + j] = q[j];
        }
    }
    __device__ void load_soa(const uint8_t* data, size_t tile, size_t unit, size_t units, unsigned lane) {
        const uint8_t* tb = data + (tile * units + unit) * Q4K_SOA_UNIT_BYTES;
        const unsigned r = lane & 15u;
        const unsigned h = lane >> 4;
        const moe_word4 head = dw_u128(tb + size_t(r) * 16);
        d = head[0];
        scales = h ? (head[3] & 0x0f0f0f0fu) | ((head[1] >> 2) & 0x30303030u) : head[1] & 0x3f3f3f3fu;
        minimums = h ? ((head[3] >> 4) & 0x0f0f0f0fu) | ((head[2] >> 2) & 0x30303030u) : head[2] & 0x3f3f3f3fu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const moe_word4 q = dw_u128(tb + 256 + size_t(i) * 512 + size_t(lane) * 16);
            for (int j = 0; j < 4; ++j) qs[4 * i + j] = q[j];
        }
    }
    __device__ void decode(int p, uint32_t (&out)[4]) const {
        const int w = 8 * (p / 8) + 2 * (p % 4);
        const unsigned shift = 4 * ((p / 4) % 2);
        const float ds = dw_half_f32(d) * float((scales >> (8 * (p / 4))) & 255u);
        const float dm = dw_half_f32(d >> 16) * float((minimums >> (8 * (p / 4))) & 255u);
        const uint32_t ds2 = dw_pack(ds, ds);
        const uint32_t ndm2 = dw_pack(-dm, -dm);
        const uint32_t bias = 0xE400E400u; // {-1024.0h, -1024.0h}
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t q = (qs[w + k] >> shift) & 0x0f0f0f0fu;
            out[2 * k] = dw_hfma(dw_hadd(dw_byte_pair(q, 0), bias), ds2, ndm2);
            out[2 * k + 1] = dw_hfma(dw_hadd(dw_byte_pair(q, 1), bias), ds2, ndm2);
        }
    }
};

template <> struct DenseUnit<13> { // Q5_K
    static constexpr int span = 256;
    uint32_t qs[16], high[4], d, scales, minimums;
    __device__ void load(const uint8_t* row, size_t unit, unsigned h) {
        const uint8_t* b = row + unit * 176;
        const moe_word4 head = dw_u128(b);
        d = head[0];
        scales = h ? (head[3] & 0x0f0f0f0fu) | ((head[1] >> 2) & 0x30303030u) : head[1] & 0x3f3f3f3fu;
        minimums = h ? ((head[3] >> 4) & 0x0f0f0f0fu) | ((head[2] >> 2) & 0x30303030u) : head[2] & 0x3f3f3f3fu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const moe_word4 q = dw_u128(b + 48 + 64 * h + 16 * i);
            for (int j = 0; j < 4; ++j) qs[4 * i + j] = q[j];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const moe_word4 q = dw_u128(b + 16 + 16 * i);
            high[2 * i] = ((q[0] >> (4 * h)) & 0x0f0f0f0fu) | (((q[1] >> (4 * h)) & 0x0f0f0f0fu) << 4);
            high[2 * i + 1] = ((q[2] >> (4 * h)) & 0x0f0f0f0fu) | (((q[3] >> (4 * h)) & 0x0f0f0f0fu) << 4);
        }
    }
    __device__ void decode(int p, uint32_t (&out)[4]) const {
        const int w = 8 * (p / 8) + 2 * (p % 4);
        const unsigned shift = 4 * ((p / 4) % 2);
        const unsigned grp = unsigned(p / 4);
        const float ds = dw_half_f32(d) * float((scales >> (8 * grp)) & 255u);
        const float dm = dw_half_f32(d >> 16) * float((minimums >> (8 * grp)) & 255u);
        const uint32_t ds2 = dw_pack(ds, ds);
        const uint32_t ndm2 = dw_pack(-dm, -dm);
        const uint32_t bias = 0xE400E400u; // {-1024.0h, -1024.0h}
        const uint32_t hword = high[p % 4];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t hi_bits = ((hword >> (grp + 4u * unsigned(k))) & 0x01010101u) << 4;
            const uint32_t q = ((qs[w + k] >> shift) & 0x0f0f0f0fu) | hi_bits;
            out[2 * k] = dw_hfma(dw_hadd(dw_byte_pair(q, 0), bias), ds2, ndm2);
            out[2 * k + 1] = dw_hfma(dw_hadd(dw_byte_pair(q, 1), bias), ds2, ndm2);
        }
    }
};

template <> struct DenseUnit<14> { // Q6_K
    static constexpr int span = 256;
    uint32_t low[16], high[8], scales[2], d;
    __device__ void load(const uint8_t* row, size_t unit, unsigned h) {
        const uint8_t* b = row + unit * 210;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const moe_word4 q = dw_u128(b + 64 * h + 16 * i);
            for (int j = 0; j < 4; ++j) low[4 * i + j] = q[j];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const moe_word4 q = dw_u128(b + 128 + 32 * h + 16 * i);
            for (int j = 0; j < 4; ++j) high[4 * i + j] = q[j];
        }
        const uint2 s = dw_u64(b + 192 + 8 * h);
        scales[0] = s.x; scales[1] = s.y; d = dw_u16(b + 208);
    }
    __device__ void decode(int p, uint32_t (&out)[4]) const {
        const int sc = int8_t((scales[p < 8 ? 0 : 1] >> (8 * ((p / 2) % 4))) & 255u);
        const float ds64 = dw_half_f32(d) * float(sc) * 64.0f;
        const uint32_t ds64_2 = dw_pack(ds64, ds64);
        const uint32_t bias = 0xCC20CC20u; // {-16.5h, -16.5h} -> exact (q - 32) / 64.0h
        const unsigned lsh = 4 * (p / 8);
        const unsigned hsh = 2 * ((p / 4) % 4);
        const int lo_idx = 2 * (p % 8);
        const int hi_idx = 2 * (p % 4);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t lo4 = (low[lo_idx + k] >> lsh) & 0x0f0f0f0fu;
            const uint32_t hi4 = ((high[hi_idx + k] >> hsh) & 0x03030303u) << 4;
            const uint32_t q4 = lo4 | hi4;
            out[2 * k] = dw_hmul(dw_hadd(dw_byte_pair_4c(q4, 0), bias), ds64_2);
            out[2 * k + 1] = dw_hmul(dw_hadd(dw_byte_pair_4c(q4, 1), bias), ds64_2);
        }
    }
};

template <> struct DenseUnit<23> { // IQ4_XS
    static constexpr int span = 256;
    uint32_t qs[16], d, scales;
    __device__ void load(const uint8_t* row, size_t unit, unsigned h) {
        const uint8_t* b = row + unit * 136;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const moe_word4 q = dw_u128(b + 8 + 64 * h + 16 * i);
            for (int j = 0; j < 4; ++j) qs[4 * i + j] = q[j];
        }
        const uint32_t head = dw_u32(b);
        d = head & 0xffffu;
        scales = ((dw_u32(b + 4) >> (16 * h)) & 0xffffu) | (((head >> (16 + 8 * h)) & 255u) << 16);
    }
    __device__ void decode(int p, uint32_t (&out)[4]) const {
        const int i = p / 4, c = p % 4;
        const int sc = int(((scales >> (4 * i)) & 15u) | (((scales >> (16 + 2 * i)) & 3u) << 4)) - 32;
        const float ds64 = dw_half_f32(d) * float(sc) * 64.0f;
        const uint32_t ds64_2 = dw_pack(ds64, ds64);
        const uint32_t bias = 0xCC80CC80u; // {-18.0h, -18.0h} -> exact (byte - 128) / 64.0h
        const unsigned shift = 4 * (c / 2);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t bytes = dw_iq4_bytes((qs[4 * i + 2 * (c % 2) + k] >> shift) & 0x0F0F0F0Fu);
            out[2 * k] = dw_hmul(dw_hadd(dw_byte_pair_4c(bytes, 0), bias), ds64_2);
            out[2 * k + 1] = dw_hmul(dw_hadd(dw_byte_pair_4c(bytes, 1), bias), ds64_2);
        }
    }
};

// WAVES == 1 (32 threads = 16 rows/block) for narrow matrices (<= 1024 rows),
// WAVES == 2 (64 threads = 32 rows/block) for medium matrices (1025..12287 rows; or 1025..4095 for Muse SoA 2..=16),
// WAVES == 4 (128 threads = 64 rows/block, A_ITERS = 1, 2x less L2 input traffic) for wide matrices (>= 12288 rows, or >= 4096 for Muse SoA 2..=16).
// STEPS_LE8 specializes 2 <= steps <= 8 (including default d5 = 6 rows): halves LDS to 2.3 KiB,
// halves cooperative A-load iterations for WAVES=1,2, skips inactive (lane&15)>=8 LDS reads and half==1 epilogue.
template <int kind, bool LINKED, int WAVES, bool STEPS_LE8, bool SOA = false>
__global__ void __launch_bounds__(32 * WAVES) dense_q_wmma_rdna4_kernel(
    DenseWmmaList list,
    size_t cols,
    const float* __restrict__ input,
    size_t input_stride,
    size_t steps,
    LinkTail tail,
    LoraEpilogue lora) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Unit = DenseUnit<kind>;
    constexpr int P = DW_BLOCK_K / 16; // 4
    constexpr int per_unit = Unit::span / DW_BLOCK_K; // 1 for F16/Q8_0, 4 for K-quants/IQ4_XS
    constexpr int ROWS_PER_BLOCK = 16 * WAVES;
    constexpr int A_ROWS = STEPS_LE8 ? 8 : 16;
    constexpr int A_CHUNKS = STEPS_LE8 ? (WAVES == 1 ? 4 : 8) : (2 * WAVES);
    constexpr int A_ITERS = 8 / A_CHUNKS;

    const unsigned blk = blockIdx.x;
    int mi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < list.count && blk >= list.items[i].block_start && blk < list.items[i].block_end) {
            mi = i;
        }
    }
    const DenseWmmaItem it = list.items[mi];
    const unsigned local_blk = blk - it.block_start;

    const int t = threadIdx.x;
    const int wave = t >> 5;
    const int lane = t & 31;
    const unsigned half = unsigned(lane >> 4);
    const size_t n_row = size_t(local_blk) * ROWS_PER_BLOCK + size_t(wave) * 16 + size_t(lane & 15);
    const size_t safe_row = (n_row < it.rows) ? n_row : (it.rows - 1);
    const uint8_t* w_row = it.data + safe_row * it.row_bytes;
    const size_t raw_tile = size_t(local_blk) * WAVES + size_t(wave);
    const size_t num_tiles = (it.rows + 15) / 16;
    const size_t safe_tile = (raw_tile < num_tiles) ? raw_tile : (num_tiles - 1);

    __shared__ __attribute__((aligned(16))) _Float16 lds_a[2][A_ROWS * DW_LDS_K];
    const int arow = t / A_CHUNKS;   // 0..A_ROWS-1 (or 0..15 for WAVES==4 && STEPS_LE8, masked by arow < A_ROWS)
    const int chunk = t % A_CHUNKS;  // 0..A_CHUNKS-1
    const int aoff = arow * DW_LDS_K + 8 * chunk;
    const float* x_src = (arow < A_ROWS && size_t(arow) < steps) ? (input + size_t(arow) * input_stride) : nullptr;

    uint4 a_buf[A_ITERS];
    auto load_a = [&](size_t step) {
        #pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            const size_t col = dw_step_column<Unit::span>(step, chunk + A_CHUNKS * j);
            const float4 f0 = *reinterpret_cast<const float4*>(x_src + col);
            const float4 f1 = *reinterpret_cast<const float4*>(x_src + col + 4);
            a_buf[j] = make_uint4(dw_pack(f0.x, f0.y), dw_pack(f0.z, f0.w),
                                  dw_pack(f1.x, f1.y), dw_pack(f1.z, f1.w));
        }
    };
    auto store_a = [&](int buf) {
        #pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            *reinterpret_cast<uint4*>(&lds_a[buf][aoff + 8 * A_CHUNKS * j]) = a_buf[j];
        }
    };
    auto sync_a = [&]() {
        if constexpr (WAVES == 1) {
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        } else {
            __syncthreads();
        }
    };

    const int total_steps = int(cols / DW_BLOCK_K);
    const int total_units = total_steps / per_unit;
    Unit next_u, cur_u;
    if constexpr (SOA && (kind == 12 || kind == 8 || kind == 1)) {
        next_u.load_soa(it.data, safe_tile, 0, size_t(total_units), unsigned(lane));
    } else {
        next_u.load(w_row, 0, half);
    }
    if (x_src) {
        load_a(0);
        store_a(0);
    } else if (arow < A_ROWS) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            *reinterpret_cast<uint4*>(&lds_a[0][aoff + 8 * A_CHUNKS * j]) = z4;
            *reinterpret_cast<uint4*>(&lds_a[1][aoff + 8 * A_CHUNKS * j]) = z4;
        }
    }
    sync_a();

    moe_float8 sum = {};
    for (int u = 0; u < total_units; ++u) {
        cur_u = next_u;
        if (u + 1 < total_units) {
            if constexpr (SOA && (kind == 12 || kind == 8 || kind == 1)) {
                next_u.load_soa(it.data, safe_tile, size_t(u + 1), size_t(total_units), unsigned(lane));
            } else {
                next_u.load(w_row, size_t(u + 1), half);
            }
        }
        #pragma unroll
        for (int s = 0; s < per_unit; ++s) {
            const int step = u * per_unit + s;
            const int buf = step & 1;
            if (step + 1 < total_steps && x_src) load_a(size_t(step + 1));
            #pragma unroll
            for (int q = 0; q < P; ++q) {
                uint32_t w4[4];
                cur_u.decode(P * s + q, w4);
                const moe_half8 b = __builtin_bit_cast(moe_half8, moe_word4{w4[0], w4[1], w4[2], w4[3]});
                const moe_half8 x = (!STEPS_LE8 || (lane & 15) < 8)
                    ? *reinterpret_cast<const moe_half8*>(&lds_a[buf][(lane & 15) * DW_LDS_K + 16 * q + 8 * half])
                    : moe_half8{};
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, b, sum);
            }
            if (step + 1 < total_steps && x_src) store_a(buf ^ 1);
            sync_a();
        }
    }

    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    const bool row_ok = (n_row < it.rows) && (!STEPS_LE8 || half == 0u);
    const float b0 = (row_ok && lora.b && lora.rank == 1u) ? lora.b[n_row] : 0.0f;
    const bool can_send128 = LINKED && ((it.rows & 3u) == 0u) && ((it.output_stride & 3u) == 0u) &&
                             ((uintptr_t(peer_slot) & 15u) == 0u);
    const bool can_send64 = LINKED && ((it.rows & 1u) == 0u) && ((it.output_stride & 1u) == 0u) &&
                            ((uintptr_t(peer_slot) & 7u) == 0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const size_t m_idx = STEPS_LE8 ? size_t(i) : (size_t(half) * 8 + size_t(i));
        const bool active = row_ok && (m_idx < steps);
        float val = 0.0f;
        if (active) {
            val = sum[i];
            if (lora.b) {
                if (lora.rank == 1u) {
                    val = fmaf(b0, lora.t[m_idx], val);
                } else {
                    const float* tm = lora.t + m_idx * lora.rank;
                    for (uint32_t k = 0; k < lora.rank; ++k) {
                        val = fmaf(lora.b[size_t(k) * lora.width + n_row], tm[k], val);
                    }
                }
            }
            it.output[m_idx * it.output_stride + n_row] = val;
        }
        if constexpr (LINKED) {
            const float v1 = __shfl_xor(val, 1, 32);
            const float v2 = __shfl_xor(val, 2, 32);
            const float v3 = __shfl_xor(val, 3, 32);
            if (active) {
                const size_t out_idx = m_idx * it.output_stride + n_row;
                if (can_send128) {
                    if ((lane & 3) == 0) {
                        link_send128(peer_slot + out_idx, __float_as_uint(val), __float_as_uint(v1),
                                     __float_as_uint(v2), __float_as_uint(v3));
                    }
                } else if (can_send64) {
                    if ((lane & 1) == 0) {
                        const uint64_t packed = uint64_t(__float_as_uint(val)) |
                                                (uint64_t(__float_as_uint(v1)) << 32);
                        link_send64(peer_slot + out_idx, packed);
                    }
                } else {
                    link_send(peer_slot + out_idx, val);
                }
            }
        }
    }
    if constexpr (LINKED) link_tail(tail);
#else
    (void)list; (void)cols; (void)input; (void)input_stride; (void)steps; (void)tail; (void)lora;
#endif
}

// Multi-tile RDNA4 direct quantized WMMA kernel (`M_TILES = 2, 3, 4` for `steps = 17..64`):
// decodes each weight tile ONCE and reuses it across all `M_TILES` 16-row tiles (2-4x less HBM
// weight traffic for batched DFlash2 drafting and small incremental prefills, 0 ULP identical to
// single-tile `dense_q_wmma_rdna4_kernel`).
template <int kind, bool LINKED, int WAVES, int M_TILES, bool SOA = false>
__global__ void __launch_bounds__(32 * WAVES) dense_q_wmma_rdna4_multi_kernel(
    DenseWmmaList list,
    size_t cols,
    const float* __restrict__ input,
    size_t input_stride,
    size_t steps,
    LinkTail tail,
    LoraEpilogue lora) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Unit = DenseUnit<kind>;
    constexpr int P = DW_BLOCK_K / 16; // 4
    constexpr int per_unit = Unit::span / DW_BLOCK_K; // 1 for F16/Q8_0, 4 for K-quants/IQ4_XS
    constexpr int ROWS_PER_BLOCK = 16 * WAVES;
    constexpr int A_ROWS = 16 * M_TILES;
    constexpr int THREADS = 32 * WAVES;
    constexpr int TOTAL_CHUNKS = A_ROWS * 8;
    constexpr int A_ITERS = TOTAL_CHUNKS / THREADS;

    const unsigned blk = blockIdx.x;
    int mi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < list.count && blk >= list.items[i].block_start && blk < list.items[i].block_end) {
            mi = i;
        }
    }
    const DenseWmmaItem it = list.items[mi];
    const unsigned local_blk = blk - it.block_start;

    const int t = threadIdx.x;
    const int wave = t >> 5;
    const int lane = t & 31;
    const unsigned half = unsigned(lane >> 4);
    const size_t n_row = size_t(local_blk) * ROWS_PER_BLOCK + size_t(wave) * 16 + size_t(lane & 15);
    const size_t safe_row = (n_row < it.rows) ? n_row : (it.rows - 1);
    const uint8_t* w_row = it.data + safe_row * it.row_bytes;
    const size_t raw_tile = size_t(local_blk) * WAVES + size_t(wave);
    const size_t num_tiles = (it.rows + 15) / 16;
    const size_t safe_tile = (raw_tile < num_tiles) ? raw_tile : (num_tiles - 1);

    __shared__ __attribute__((aligned(16))) _Float16 lds_a[2][A_ROWS * DW_LDS_K];
    auto load_store_a = [&](size_t step, int dst_buf) {
        #pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            const int idx = t + j * THREADS;
            const int arow = idx >> 3;
            const int chunk = idx & 7;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (size_t(arow) < steps) {
                const size_t col = dw_step_column<Unit::span>(step, chunk);
                const float* xp = input + size_t(arow) * input_stride + col;
                const float4 f0 = *reinterpret_cast<const float4*>(xp);
                const float4 f1 = *reinterpret_cast<const float4*>(xp + 4);
                v = make_uint4(dw_pack(f0.x, f0.y), dw_pack(f0.z, f0.w),
                               dw_pack(f1.x, f1.y), dw_pack(f1.z, f1.w));
            }
            *reinterpret_cast<uint4*>(&lds_a[dst_buf][arow * DW_LDS_K + 8 * chunk]) = v;
        }
    };
    auto sync_a = [&]() {
        if constexpr (WAVES == 1) {
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        } else {
            __syncthreads();
        }
    };

    const int total_steps = int(cols / DW_BLOCK_K);
    const int total_units = total_steps / per_unit;
    Unit next_u, cur_u;
    if constexpr (SOA && (kind == 12 || kind == 8 || kind == 1)) {
        next_u.load_soa(it.data, safe_tile, 0, size_t(total_units), unsigned(lane));
    } else {
        next_u.load(w_row, 0, half);
    }
    load_store_a(0, 0);
    sync_a();

    moe_float8 sum[M_TILES] = {};
    for (int u = 0; u < total_units; ++u) {
        cur_u = next_u;
        if (u + 1 < total_units) {
            if constexpr (SOA && (kind == 12 || kind == 8 || kind == 1)) {
                next_u.load_soa(it.data, safe_tile, size_t(u + 1), size_t(total_units), unsigned(lane));
            } else {
                next_u.load(w_row, size_t(u + 1), half);
            }
        }
        #pragma unroll
        for (int s = 0; s < per_unit; ++s) {
            const int step = u * per_unit + s;
            const int buf = step & 1;
            if (step + 1 < total_steps) load_store_a(size_t(step + 1), buf ^ 1);
            #pragma unroll
            for (int q = 0; q < P; ++q) {
                uint32_t w4[4];
                cur_u.decode(P * s + q, w4);
                const moe_half8 b = __builtin_bit_cast(moe_half8, moe_word4{w4[0], w4[1], w4[2], w4[3]});
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const moe_half8 x = *reinterpret_cast<const moe_half8*>(
                        &lds_a[buf][(mt * 16 + (lane & 15)) * DW_LDS_K + 16 * q + 8 * half]);
                    sum[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, b, sum[mt]);
                }
            }
            sync_a();
        }
    }

    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    const bool row_ok = (n_row < it.rows);
    const float b0 = (row_ok && lora.b && lora.rank == 1u) ? lora.b[n_row] : 0.0f;
    const bool can_send128 = LINKED && ((it.rows & 3u) == 0u) && ((it.output_stride & 3u) == 0u) &&
                             ((uintptr_t(peer_slot) & 15u) == 0u);
    const bool can_send64 = LINKED && ((it.rows & 1u) == 0u) && ((it.output_stride & 1u) == 0u) &&
                            ((uintptr_t(peer_slot) & 7u) == 0u);
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t m_idx = size_t(mt) * 16 + size_t(half) * 8 + size_t(i);
            const bool active = row_ok && (m_idx < steps);
            float val = 0.0f;
            if (active) {
                val = sum[mt][i];
                if (lora.b) {
                    if (lora.rank == 1u) {
                        val = fmaf(b0, lora.t[m_idx], val);
                    } else {
                        const float* tm = lora.t + m_idx * lora.rank;
                        for (uint32_t k = 0; k < lora.rank; ++k) {
                            val = fmaf(lora.b[size_t(k) * lora.width + n_row], tm[k], val);
                        }
                    }
                }
                it.output[m_idx * it.output_stride + n_row] = val;
            }
            if constexpr (LINKED) {
                const float v1 = __shfl_xor(val, 1, 32);
                const float v2 = __shfl_xor(val, 2, 32);
                const float v3 = __shfl_xor(val, 3, 32);
                if (active) {
                    const size_t out_idx = m_idx * it.output_stride + n_row;
                    if (can_send128) {
                        if ((lane & 3) == 0) {
                            link_send128(peer_slot + out_idx, __float_as_uint(val), __float_as_uint(v1),
                                         __float_as_uint(v2), __float_as_uint(v3));
                        }
                    } else if (can_send64) {
                        if ((lane & 1) == 0) {
                            const uint64_t packed = uint64_t(__float_as_uint(val)) |
                                                    (uint64_t(__float_as_uint(v1)) << 32);
                            link_send64(peer_slot + out_idx, packed);
                        }
                    } else {
                        link_send(peer_slot + out_idx, val);
                    }
                }
            }
        }
    }
    if constexpr (LINKED) link_tail(tail);
#else
    (void)list; (void)cols; (void)input; (void)input_stride; (void)steps; (void)tail; (void)lora;
#endif
}

// Single-row (steps == 1) zero-LDS, zero-barrier RDNA4 WMMA specialization:
// executes the exact same wmma_f32_16x16x16_f16_w32_gfx12 sequence on row 0 (0 ULP identical
// to multi-row dense_q_wmma_rdna4_kernel) while eliminating all 4.6 KiB LDS traffic and barriers.
template <int kind, bool LINKED, int WAVES, bool SOA = false>
__global__ void __launch_bounds__(32 * WAVES) dense_q_wmma_rdna4_vec1_kernel(
    DenseWmmaList list,
    size_t cols,
    const float* __restrict__ input,
    LinkTail tail,
    LoraEpilogue lora) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Unit = DenseUnit<kind>;
    constexpr int N_P = Unit::span / 16; // 4 for F16/Q8_0, 16 for K-quants/IQ4_XS
    constexpr int ROWS_PER_BLOCK = 16 * WAVES;

    const unsigned blk = blockIdx.x;
    int mi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < list.count && blk >= list.items[i].block_start && blk < list.items[i].block_end) {
            mi = i;
        }
    }
    const DenseWmmaItem it = list.items[mi];
    const unsigned local_blk = blk - it.block_start;

    const int t = threadIdx.x;
    const int wave = t >> 5;
    const int lane = t & 31;
    const unsigned half = unsigned(lane >> 4);
    const bool active_x = (lane & 15) == 0;
    const size_t n_row = size_t(local_blk) * ROWS_PER_BLOCK + size_t(wave) * 16 + size_t(lane & 15);
    const size_t safe_row = (n_row < it.rows) ? n_row : (it.rows - 1);
    const uint8_t* w_row = it.data + safe_row * it.row_bytes;
    const size_t raw_tile = size_t(local_blk) * WAVES + size_t(wave);
    const size_t num_tiles = (it.rows + 15) / 16;
    const size_t safe_tile = (raw_tile < num_tiles) ? raw_tile : (num_tiles - 1);
    constexpr int SPAN = Unit::span;
    constexpr int PER = SPAN / 32; // activation values each lane stages per unit: 8 (K-quants, IQ4_XS), 2 (F16, Q8_0)
    // Each wave stages its unit's activations in its own LDS slice with coalesced loads (all 32 lanes), double-buffered, so the
    // two lanes that feed row 0 read them from LDS instead of issuing 2 x N_P scattered global loads. The FP16 values and the WMMA
    // sequence are the ones the per-p loads produced: only where the activations come from changes.
    __shared__ __attribute__((aligned(16))) _Float16 xs[WAVES][2][SPAN];
    float xv[PER];
    auto load_x = [&](size_t unit) {
        const float* src = input + unit * SPAN + size_t(lane) * PER;
        if constexpr (PER == 8) {
            const float4 a = *reinterpret_cast<const float4*>(src);
            const float4 b = *reinterpret_cast<const float4*>(src + 4);
            xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w; xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
        } else {
            const float2 a = *reinterpret_cast<const float2*>(src);
            xv[0] = a.x; xv[1] = a.y;
        }
    };
    auto store_x = [&](int buf) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(&xs[wave][buf][lane * PER]);
        #pragma unroll
        for (int i = 0; i < PER / 2; ++i) dst[i] = dw_pack(xv[2 * i], xv[2 * i + 1]);
    };

    const int total_units = int(cols / SPAN);
    Unit next_u, cur_u;
    if constexpr (SOA && (kind == 12 || kind == 8 || kind == 1)) {
        next_u.load_soa(it.data, safe_tile, 0, size_t(total_units), unsigned(lane));
    } else {
        next_u.load(w_row, 0, half);
    }
    load_x(0);
    store_x(0);
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

    moe_float8 sum = {};
    for (int u = 0; u < total_units; ++u) {
        cur_u = next_u;
        const int buf = u & 1;
        if (u + 1 < total_units) {
            if constexpr (SOA && (kind == 12 || kind == 8 || kind == 1)) {
                next_u.load_soa(it.data, safe_tile, size_t(u + 1), size_t(total_units), unsigned(lane));
            } else {
                next_u.load(w_row, size_t(u + 1), half);
            }
            load_x(size_t(u + 1));
        }
        const _Float16* xrow = &xs[wave][buf][half * (SPAN / 2)];
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            uint32_t w4[4];
            cur_u.decode(p, w4);
            const moe_half8 b = __builtin_bit_cast(moe_half8, moe_word4{w4[0], w4[1], w4[2], w4[3]});
            const moe_half8 x = active_x ? *reinterpret_cast<const moe_half8*>(xrow + p * 8) : moe_half8{};
            sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, b, sum);
        }
        if (u + 1 < total_units) store_x(buf ^ 1);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
    }

    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    const bool active = (n_row < it.rows) && (half == 0u);
    float val = 0.0f;
    if (active) {
        val = sum[0];
        if (lora.b) {
            if (lora.rank == 1u) {
                val = fmaf(lora.b[n_row], lora.t[0], val);
            } else {
                for (uint32_t k = 0; k < lora.rank; ++k) {
                    val = fmaf(lora.b[size_t(k) * lora.width + n_row], lora.t[k], val);
                }
            }
        }
        it.output[n_row] = val;
    }
    if constexpr (LINKED) {
        const float v1 = __shfl_xor(val, 1, 32);
        const float v2 = __shfl_xor(val, 2, 32);
        const float v3 = __shfl_xor(val, 3, 32);
        const bool can_send128 = ((it.rows & 3u) == 0u) && ((uintptr_t(peer_slot) & 15u) == 0u);
        const bool can_send64 = ((it.rows & 1u) == 0u) && ((uintptr_t(peer_slot) & 7u) == 0u);
        if (active) {
            if (can_send128) {
                if ((lane & 3) == 0) {
                    link_send128(peer_slot + n_row, __float_as_uint(val), __float_as_uint(v1),
                                 __float_as_uint(v2), __float_as_uint(v3));
                }
            } else if (can_send64) {
                if ((lane & 1) == 0) {
                    const uint64_t packed = uint64_t(__float_as_uint(val)) |
                                            (uint64_t(__float_as_uint(v1)) << 32);
                    link_send64(peer_slot + n_row, packed);
                }
            } else {
                link_send(peer_slot + n_row, val);
            }
        }
        link_tail(tail);
    }
#else
    (void)list; (void)cols; (void)input; (void)tail; (void)lora;
#endif
}

// 256-col full-superblock software-pipelined Q4_K SoA WMMA kernel (RDNA4, WAVES == 4, 2 <= steps <= 16).
// Stages 256 contiguous FP16 input cols per barrier (4x fewer __syncthreads() than DW_BLOCK_K=64) while
// preserving the exact p=0..15 WMMA order and FP16 conversion (0-ULP bitwise identical to dense_q_wmma_rdna4_kernel).
// - STEPS_LE8 == true (2..=8): double-buffered 8.25 KiB LDS + register-staged a_reg[2] (measured VGPR=88..96, SCR=0 on gfx1201).
// - STEPS_LE8 == false (9..=16, LINKED == true): double-buffered 16.5 KiB LDS + mid-loop stage_u (measured SCR=0 on gfx1201).
template <bool LINKED, bool STEPS_LE8>
__global__ void __launch_bounds__(128, STEPS_LE8 ? 4 : 2) dense_q4k_soa_pipelined_wmma_rdna4_kernel(
    DenseWmmaList list,
    size_t cols,
    const float* __restrict__ input,
    size_t input_stride,
    size_t steps,
    LinkTail tail,
    LoraEpilogue lora) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Unit = DenseUnit<12>;
    constexpr int SPAN = 256;
    constexpr int LDS_STRIDE = 264;
    constexpr int A_ROWS = STEPS_LE8 ? 8 : 16;
    constexpr int ITERS = (A_ROWS * 32) / 128; // 2 (STEPS_LE8) or 4 (!STEPS_LE8)

    const unsigned blk = blockIdx.x;
    int mi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < list.count && blk >= list.items[i].block_start && blk < list.items[i].block_end) {
            mi = i;
        }
    }
    const DenseWmmaItem it = list.items[mi];
    const unsigned local_blk = blk - it.block_start;

    const int t = threadIdx.x;
    const int wave = t >> 5;
    const int lane = t & 31;
    const unsigned half = unsigned(lane >> 4);
    const size_t n_row = size_t(local_blk) * 64 + size_t(wave) * 16 + size_t(lane & 15);
    const size_t raw_tile = size_t(local_blk) * 4 + size_t(wave);
    const size_t num_tiles = (it.rows + 15) / 16;
    const size_t safe_tile = (raw_tile < num_tiles) ? raw_tile : (num_tiles - 1);

    __shared__ __attribute__((aligned(16))) _Float16 lds_a[2][A_ROWS * LDS_STRIDE];
    auto stage_u = [&](int u, int dst_buf) {
        const size_t u_col = size_t(u) * SPAN;
        #pragma unroll
        for (int k = 0; k < ITERS; ++k) {
            const int idx = k * 128 + t;
            const int r = idx >> 5;
            const int c8 = idx & 31;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (size_t(r) < steps) {
                const float* src = input + size_t(r) * input_stride + u_col + size_t(c8) * 8;
                const float4 f0 = *reinterpret_cast<const float4*>(src);
                const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                v = make_uint4(dw_pack(f0.x, f0.y), dw_pack(f0.z, f0.w),
                               dw_pack(f1.x, f1.y), dw_pack(f1.z, f1.w));
            }
            *reinterpret_cast<uint4*>(&lds_a[dst_buf][r * LDS_STRIDE + c8 * 8]) = v;
        }
    };

    const int total_units = int(cols / SPAN);
    Unit cur_u, next_u;
    cur_u.load_soa(it.data, safe_tile, 0, size_t(total_units), unsigned(lane));
    stage_u(0, 0);
    __syncthreads();

    moe_float8 sum = {};
    if constexpr (STEPS_LE8) {
        uint4 a_reg[ITERS];
        auto load_a_reg = [&](int u) {
            const size_t u_col = size_t(u) * SPAN;
            #pragma unroll
            for (int k = 0; k < ITERS; ++k) {
                const int idx = k * 128 + t;
                const int r = idx >> 5;
                const int c8 = idx & 31;
                if (size_t(r) < steps) {
                    const float* src = input + size_t(r) * input_stride + u_col + size_t(c8) * 8;
                    const float4 f0 = *reinterpret_cast<const float4*>(src);
                    const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                    a_reg[k] = make_uint4(dw_pack(f0.x, f0.y), dw_pack(f0.z, f0.w),
                                          dw_pack(f1.x, f1.y), dw_pack(f1.z, f1.w));
                } else {
                    a_reg[k] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store_a_reg = [&](int dst_buf) {
            #pragma unroll
            for (int k = 0; k < ITERS; ++k) {
                const int idx = k * 128 + t;
                const int r = idx >> 5;
                const int c8 = idx & 31;
                *reinterpret_cast<uint4*>(&lds_a[dst_buf][r * LDS_STRIDE + c8 * 8]) = a_reg[k];
            }
        };
        for (int u = 0; u < total_units; ++u) {
            const int buf = u & 1;
            if (u + 1 < total_units) {
                load_a_reg(u + 1);
                next_u.load_soa(it.data, safe_tile, size_t(u + 1), size_t(total_units), unsigned(lane));
            }
            const _Float16* xbase = &lds_a[buf][(lane & 15) * LDS_STRIDE + half * 128];
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                uint32_t w4[4];
                cur_u.decode(p, w4);
                const moe_half8 b = __builtin_bit_cast(moe_half8, moe_word4{w4[0], w4[1], w4[2], w4[3]});
                const moe_half8 x = ((lane & 15) < 8)
                    ? *reinterpret_cast<const moe_half8*>(xbase + p * 8)
                    : moe_half8{};
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, b, sum);
            }
            if (u + 1 < total_units) {
                store_a_reg(buf ^ 1);
                __syncthreads();
                cur_u = next_u;
            }
        }
    } else {
        for (int u = 0; u < total_units; ++u) {
            const int buf = u & 1;
            if (u + 1 < total_units) {
                next_u.load_soa(it.data, safe_tile, size_t(u + 1), size_t(total_units), unsigned(lane));
            }
            const _Float16* xbase = &lds_a[buf][(lane & 15) * LDS_STRIDE + half * 128];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t w4[4];
                cur_u.decode(p, w4);
                const moe_half8 b = __builtin_bit_cast(moe_half8, moe_word4{w4[0], w4[1], w4[2], w4[3]});
                const moe_half8 x = *reinterpret_cast<const moe_half8*>(xbase + p * 8);
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, b, sum);
            }
            if (u + 1 < total_units) {
                __builtin_amdgcn_sched_barrier(0);
                stage_u(u + 1, buf ^ 1);
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int p = 8; p < 16; ++p) {
                uint32_t w4[4];
                cur_u.decode(p, w4);
                const moe_half8 b = __builtin_bit_cast(moe_half8, moe_word4{w4[0], w4[1], w4[2], w4[3]});
                const moe_half8 x = *reinterpret_cast<const moe_half8*>(xbase + p * 8);
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, b, sum);
            }
            if (u + 1 < total_units) {
                __syncthreads();
                cur_u = next_u;
            }
        }
    }

    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    const bool row_ok = (n_row < it.rows) && (!STEPS_LE8 || half == 0u);
    const float b0 = (row_ok && lora.b && lora.rank == 1u) ? lora.b[n_row] : 0.0f;
    const bool can_send128 = LINKED && ((it.rows & 3u) == 0u) && ((it.output_stride & 3u) == 0u) &&
                             ((uintptr_t(peer_slot) & 15u) == 0u);
    const bool can_send64 = LINKED && ((it.rows & 1u) == 0u) && ((it.output_stride & 1u) == 0u) &&
                            ((uintptr_t(peer_slot) & 7u) == 0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const size_t m_idx = STEPS_LE8 ? size_t(i) : (size_t(half) * 8 + size_t(i));
        const bool active = row_ok && (m_idx < steps);
        float val = 0.0f;
        if (active) {
            val = sum[i];
            if (lora.b) {
                if (lora.rank == 1u) {
                    val = fmaf(b0, lora.t[m_idx], val);
                } else {
                    const float* tm = lora.t + m_idx * lora.rank;
                    for (uint32_t k = 0; k < lora.rank; ++k) {
                        val = fmaf(lora.b[size_t(k) * lora.width + n_row], tm[k], val);
                    }
                }
            }
            it.output[m_idx * it.output_stride + n_row] = val;
        }
        if constexpr (LINKED) {
            const float v1 = __shfl_xor(val, 1, 32);
            const float v2 = __shfl_xor(val, 2, 32);
            const float v3 = __shfl_xor(val, 3, 32);
            if (active) {
                const size_t out_idx = m_idx * it.output_stride + n_row;
                if (can_send128) {
                    if ((lane & 3) == 0) {
                        link_send128(peer_slot + out_idx, __float_as_uint(val), __float_as_uint(v1),
                                     __float_as_uint(v2), __float_as_uint(v3));
                    }
                } else if (can_send64) {
                    if ((lane & 1) == 0) {
                        const uint64_t packed = uint64_t(__float_as_uint(val)) |
                                                (uint64_t(__float_as_uint(v1)) << 32);
                        link_send64(peer_slot + out_idx, packed);
                    }
                } else {
                    link_send(peer_slot + out_idx, val);
                }
            }
        }
    }
    if constexpr (LINKED) link_tail(tail);
#else
    (void)list; (void)cols; (void)input; (void)input_stride; (void)steps; (void)tail; (void)lora;
#endif
}
#include "q4k_soa.hpp"
#else
// CUDA sm_80+ Tensor Core FP16 mma.sync.aligned.m16n8k16 dense quantized linear (1 <= M <= 16).
// 128 threads = 4 warps -> 64 output rows/block, 4.6 KiB double-buffered FP16 shared memory.
constexpr int DW_CUDA_K = 64;
constexpr int DW_CUDA_LDS_K = DW_CUDA_K + 8;

__device__ __forceinline__ uint32_t dw_cuda_pack(float a, float b) {
    const __half2 h = floats_to_half2_rn_sat(a, b);
    uint32_t bits;
    std::memcpy(&bits, &h, 4);
    return bits;
}

template <int kind>
struct CudaDenseUnit;

template <>
struct CudaDenseUnit<1> {
    const uint8_t* ptr;
    __device__ __forceinline__ void begin_step(const uint8_t* row, size_t k_base, unsigned /*tig*/) {
        ptr = row + k_base * 2;
    }
    __device__ __forceinline__ void decode(int q, unsigned tig, uint32_t& lo_pair, uint32_t& hi_pair) const {
        const uint8_t* p = ptr + size_t(q) * 32 + size_t(tig) * 4;
        std::memcpy(&lo_pair, p, 4);
        std::memcpy(&hi_pair, p + 16, 4);
    }
};

template <>
struct CudaDenseUnit<8> {
    float d0, d1;
    const int8_t* q0;
    const int8_t* q1;
    __device__ __forceinline__ void begin_step(const uint8_t* row, size_t k_base, unsigned /*tig*/) {
        const uint8_t* b0 = row + (k_base / 32) * 34;
        const uint8_t* b1 = b0 + 34;
        d0 = half_at(b0);
        d1 = half_at(b1);
        q0 = reinterpret_cast<const int8_t*>(b0 + 2);
        q1 = reinterpret_cast<const int8_t*>(b1 + 2);
    }
    __device__ __forceinline__ void decode(int q, unsigned tig, uint32_t& lo_pair, uint32_t& hi_pair) const {
        const float d = (q < 2) ? d0 : d1;
        const int8_t* qp = ((q < 2) ? q0 : q1) + ((q & 1) ? 16 : 0) + 2 * tig;
        uint16_t u_lo, u_hi;
        std::memcpy(&u_lo, qp, 2);
        std::memcpy(&u_hi, qp + 8, 2);
        const int8_t a0 = int8_t(u_lo & 0xffu);
        const int8_t a1 = int8_t(u_lo >> 8);
        const int8_t b0 = int8_t(u_hi & 0xffu);
        const int8_t b1 = int8_t(u_hi >> 8);
        lo_pair = dw_cuda_pack(d * float(a0), d * float(a1));
        hi_pair = dw_cuda_pack(d * float(b0), d * float(b1));
    }
};

template <int kind>
struct CudaDenseUnitK45 {
    float d, dmin;
    uint8_t sc[12];
    float ds0, dm0, ds1, dm1;
    uint16_t qs0a, qs0b, qs1a, qs1b;
    uint16_t qh0a, qh0b, qh1a, qh1b;
    unsigned g0;
    __device__ __forceinline__ void begin_step(const uint8_t* row, size_t k_base, unsigned tig) {
        const uint8_t* b = row + (k_base / 256) * (kind == 13 ? 176 : 144);
        const unsigned chunk = unsigned((k_base & 255u) >> 6); // 0..3
        if (chunk == 0u) {
            d = half_at(b);
            dmin = half_at(b + 2);
            #pragma unroll
            for (int i = 0; i < 12; ++i) sc[i] = b[4 + i];
        }
        g0 = chunk * 2u;
        auto load_sc = [&](unsigned grp, float& ds, float& dm) {
            const unsigned scale = grp < 4u ? (sc[grp] & 63u) : ((sc[8 + grp - 4] & 15u) | ((sc[grp - 4] >> 2) & 48u));
            const unsigned minv = grp < 4u ? (sc[4 + grp] & 63u) : ((sc[8 + grp - 4] >> 4) | ((sc[grp] >> 2) & 48u));
            ds = d * float(scale);
            dm = dmin * float(minv);
        };
        load_sc(g0, ds0, dm0);
        load_sc(g0 + 1u, ds1, dm1);
        const uint8_t* qs = b + (kind == 13 ? 48 : 16) + size_t(chunk) * 32;
        const unsigned p = 2u * tig;
        std::memcpy(&qs0a, qs + p, 2);
        std::memcpy(&qs0b, qs + p + 8, 2);
        std::memcpy(&qs1a, qs + p + 16, 2);
        std::memcpy(&qs1b, qs + p + 24, 2);
        if constexpr (kind == 13) {
            const uint8_t* qh = b + 16;
            std::memcpy(&qh0a, qh + p, 2);
            std::memcpy(&qh0b, qh + p + 8, 2);
            std::memcpy(&qh1a, qh + p + 16, 2);
            std::memcpy(&qh1b, qh + p + 24, 2);
        }
    }
    __device__ __forceinline__ void decode(int q, unsigned /*tig*/, uint32_t& lo_pair, uint32_t& hi_pair) const {
        const float ds = (q < 2) ? ds0 : ds1;
        const float dm = (q < 2) ? dm0 : dm1;
        const unsigned nsh = (q < 2) ? 0u : 4u;
        const uint16_t qa = (q & 1) ? qs1a : qs0a;
        const uint16_t qb = (q & 1) ? qs1b : qs0b;
        unsigned c0 = (qa >> nsh) & 15u;
        unsigned c1 = ((qa >> 8) >> nsh) & 15u;
        unsigned c2 = (qb >> nsh) & 15u;
        unsigned c3 = ((qb >> 8) >> nsh) & 15u;
        if constexpr (kind == 13) {
            const unsigned grp = g0 + ((q < 2) ? 0u : 1u);
            const uint16_t ha = (q & 1) ? qh1a : qh0a;
            const uint16_t hb = (q & 1) ? qh1b : qh0b;
            c0 |= ((ha >> grp) & 1u) << 4;
            c1 |= (((ha >> 8) >> grp) & 1u) << 4;
            c2 |= ((hb >> grp) & 1u) << 4;
            c3 |= (((hb >> 8) >> grp) & 1u) << 4;
        }
        lo_pair = dw_cuda_pack(fmaf(ds, float(c0), -dm), fmaf(ds, float(c1), -dm));
        hi_pair = dw_cuda_pack(fmaf(ds, float(c2), -dm), fmaf(ds, float(c3), -dm));
    }
};

template <>
struct CudaDenseUnit<12> : CudaDenseUnitK45<12> {};

template <>
struct CudaDenseUnit<13> : CudaDenseUnitK45<13> {};

template <>
struct CudaDenseUnit<14> {
    float d;
    const uint8_t* b;
    unsigned k_in_sb;
    __device__ __forceinline__ void begin_step(const uint8_t* row, size_t k_base, unsigned /*tig*/) {
        b = row + (k_base / 256) * 210;
        k_in_sb = unsigned(k_base & 255u);
        if (k_in_sb == 0u) d = half_at(b + 208);
    }
    __device__ __forceinline__ void decode(int q, unsigned tig, uint32_t& lo_pair, uint32_t& hi_pair) const {
        const unsigned i0 = k_in_sb + unsigned(q) * 16u + 2u * tig;
        const float dd = d * float(reinterpret_cast<const int8_t*>(b + 192)[i0 >> 4]);
        const unsigned half = i0 >> 7;
        const uint8_t* ql = b + half * 64;
        const uint8_t* qh = b + 128 + half * 32;
        const unsigned lsh = ((i0 & 127u) >> 6) * 4u;
        const unsigned hsh = ((i0 >> 5) & 3u) * 2u;
        uint16_t la, lb, ha, hb;
        std::memcpy(&la, ql + (i0 & 63u), 2);
        std::memcpy(&lb, ql + ((i0 + 8u) & 63u), 2);
        std::memcpy(&ha, qh + (i0 & 31u), 2);
        std::memcpy(&hb, qh + ((i0 + 8u) & 31u), 2);
        auto dec = [&](unsigned lv, unsigned hv) -> float {
            const unsigned l = (lv >> lsh) & 15u;
            const unsigned h = (hv >> hsh) & 3u;
            return dd * float(int(l | (h << 4)) - 32);
        };
        lo_pair = dw_cuda_pack(dec(la & 0xffu, ha & 0xffu), dec(la >> 8, ha >> 8));
        hi_pair = dw_cuda_pack(dec(lb & 0xffu, hb & 0xffu), dec(lb >> 8, hb >> 8));
    }
};

template <>
struct CudaDenseUnit<23> {
    float d;
    unsigned hi_sc;
    float dd0, dd1;
    uint16_t qs0a, qs0b, qs1a, qs1b;
    __device__ __forceinline__ void begin_step(const uint8_t* row, size_t k_base, unsigned tig) {
        const uint8_t* b = row + (k_base / 256) * 136;
        const unsigned chunk = unsigned((k_base & 255u) >> 6);
        if (chunk == 0u) {
            d = half_at(b);
            hi_sc = unsigned(b[2]) | (unsigned(b[3]) << 8);
        }
        const unsigned g0 = chunk * 2u;
        const uint8_t sb = b[4 + chunk];
        const int sc0 = int((sb & 15u) | (((hi_sc >> (2u * g0)) & 3u) << 4)) - 32;
        const int sc1 = int((sb >> 4) | (((hi_sc >> (2u * (g0 + 1u))) & 3u) << 4)) - 32;
        dd0 = d * float(sc0);
        dd1 = d * float(sc1);
        const uint8_t* q0 = b + 8 + size_t(g0) * 16;
        const uint8_t* q1 = q0 + 16;
        const unsigned p = 2u * tig;
        std::memcpy(&qs0a, q0 + p, 2);
        std::memcpy(&qs0b, q0 + p + 8, 2);
        std::memcpy(&qs1a, q1 + p, 2);
        std::memcpy(&qs1b, q1 + p + 8, 2);
    }
    __device__ __forceinline__ void decode(int q, unsigned /*tig*/, uint32_t& lo_pair, uint32_t& hi_pair) const {
        const float dd = (q < 2) ? dd0 : dd1;
        const unsigned nsh = (q & 1) ? 4u : 0u;
        const uint16_t qa = (q < 2) ? qs0a : qs1a;
        const uint16_t qb = (q < 2) ? qs0b : qs1b;
        lo_pair = dw_cuda_pack(
            dd * float(nonlinear((qa >> nsh) & 15u)),
            dd * float(nonlinear(((qa >> 8) >> nsh) & 15u)));
        hi_pair = dw_cuda_pack(
            dd * float(nonlinear((qb >> nsh) & 15u)),
            dd * float(nonlinear(((qb >> 8) >> nsh) & 15u)));
    }
};

template <int kind, bool LINKED, bool TWO_M>
__global__ void __launch_bounds__(128) dense_q_wmma_cuda_kernel(
    DenseWmmaList list,
    size_t cols,
    const float* __restrict__ input,
    size_t input_stride,
    size_t steps,
    LinkTail tail,
    LoraEpilogue lora) {
#if __CUDA_ARCH__ >= 800
    const unsigned blk = blockIdx.x;
    int mi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < list.count && blk >= list.items[i].block_start && blk < list.items[i].block_end) {
            mi = i;
        }
    }
    const DenseWmmaItem it = list.items[mi];
    const unsigned local_blk = blk - it.block_start;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned grp = lane >> 2; // 0..7
    const unsigned tig = lane & 3u; // 0..3

    const size_t n0 = size_t(local_blk) * 64 + size_t(warp) * 16;
    const size_t r0 = n0 + grp;
    const size_t r1 = n0 + grp + 8;
    const uint8_t* w0 = it.data + (r0 < it.rows ? r0 : it.rows - 1) * it.row_bytes;
    const uint8_t* w1 = it.data + (r1 < it.rows ? r1 : it.rows - 1) * it.row_bytes;

    __shared__ __align__(16) __half lds_x[2][(TWO_M ? 16 : 8) * DW_CUDA_LDS_K];
    const unsigned x_row = tid >> 3;      // 0..15
    const unsigned x_c4 = (tid & 7u) * 8; // 0, 8, ..., 56
    const bool x_active = TWO_M ? true : (x_row < 8u);
    const float* x_src = (x_active && size_t(x_row) < steps) ? (input + size_t(x_row) * input_stride) : nullptr;

    uint4 x_reg;
    auto load_x = [&](size_t k0) {
        if (x_src) {
            const float4 f0 = *reinterpret_cast<const float4*>(x_src + k0 + x_c4);
            const float4 f1 = *reinterpret_cast<const float4*>(x_src + k0 + x_c4 + 4);
            x_reg = make_uint4(dw_cuda_pack(f0.x, f0.y), dw_cuda_pack(f0.z, f0.w),
                               dw_cuda_pack(f1.x, f1.y), dw_cuda_pack(f1.z, f1.w));
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&](int buf) {
        if (x_active) {
            *reinterpret_cast<uint4*>(&lds_x[buf][x_row * DW_CUDA_LDS_K + x_c4]) = x_reg;
        }
    };

    float c0[4] = {0, 0, 0, 0};
    float c1[4] = {0, 0, 0, 0};

    load_x(0);
    store_x(0);
    __syncthreads();

    CudaDenseUnit<kind> u0, u1;
    const size_t total_steps = cols / DW_CUDA_K;
    for (size_t s = 0; s < total_steps; ++s) {
        const int buf = int(s & 1);
        const size_t k_base = s * DW_CUDA_K;
        if (s + 1 < total_steps) load_x(k_base + DW_CUDA_K);

        u0.begin_step(w0, k_base, tig);
        u1.begin_step(w1, k_base, tig);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t a0, a1, a2, a3;
            u0.decode(q, tig, a0, a2);
            u1.decode(q, tig, a1, a3);

            const __half* xp0 = &lds_x[buf][grp * DW_CUDA_LDS_K + q * 16 + 2 * tig];
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xp0);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xp0 + 8);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

            if constexpr (TWO_M) {
                const __half* xp1 = &lds_x[buf][(8 + grp) * DW_CUDA_LDS_K + q * 16 + 2 * tig];
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(xp1);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(xp1 + 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }
        }
        if (s + 1 < total_steps) store_x(buf ^ 1);
        __syncthreads();
    }

    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    auto emit = [&](size_t m_idx, size_t n_idx, float v) {
        if (m_idx < steps && n_idx < it.rows) {
            if (lora.b) {
                if (lora.rank == 1u) {
                    v = fmaf(lora.b[n_idx], lora.t[m_idx], v);
                } else {
                    const float* tm = lora.t + m_idx * lora.rank;
                    for (uint32_t k = 0; k < lora.rank; ++k) {
                        v = fmaf(lora.b[size_t(k) * lora.width + n_idx], tm[k], v);
                    }
                }
            }
            const size_t idx = m_idx * it.output_stride + n_idx;
            it.output[idx] = v;
            if constexpr (LINKED) link_send(peer_slot + idx, v);
        }
    };
    const size_t m0 = 2 * size_t(tig);
    emit(m0,     r0, c0[0]);
    emit(m0 + 1, r0, c0[1]);
    emit(m0,     r1, c0[2]);
    emit(m0 + 1, r1, c0[3]);
    if constexpr (TWO_M) {
        emit(8 + m0,     r0, c1[0]);
        emit(8 + m0 + 1, r0, c1[1]);
        emit(8 + m0,     r1, c1[2]);
        emit(8 + m0 + 1, r1, c1[3]);
    }
    if constexpr (LINKED) link_tail(tail);
#else
    (void)list; (void)cols; (void)input; (void)input_stride; (void)steps; (void)tail; (void)lora;
#endif
}
#endif

bool launch_dense_q_wmma_group(Device& d, int kind, const DenseWmmaList& list_in, size_t cols,
                               const float* input, size_t input_stride, size_t steps,
                               const LinkTail* tail, LoraEpilogue lora = LoraEpilogue{}) {
    if (!d.half_gemm) return false;
#if defined(__HIPCC__)
    if (!d.rdna4) return false;
    constexpr size_t MAX_WMMA_STEPS = 64;
#else
    if (!d.mma_f16) return false;
    constexpr size_t MAX_WMMA_STEPS = 16;
#endif
    if (!dense_q_wmma_supported_kind(kind) || !list_in.count || list_in.count > 4 ||
        !steps || steps > MAX_WMMA_STEPS || !cols || (cols % dense_q_wmma_col_align(kind)) != 0 ||
        (steps > 1 && (!input_stride || (input_stride % 4) != 0)) ||
        (reinterpret_cast<uintptr_t>(input) % 16) != 0) {
        return false;
    }
    DenseWmmaList list = list_in;
    for (int i = 0; i < list.count; ++i) {
        const uint8_t* ptr = list.items[i].data;
        if (dense_ptr_in_any_k16_soa(d, ptr)) {
            throw std::runtime_error("Marlin-K16 SoA matrix is not supported in launch_dense_q_wmma_group");
        }
#if !defined(__HIPCC__)
        if ((!d.q8_soa.empty() && q8_ptr_in_soa(d, ptr)) || (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, ptr))) {
            throw std::runtime_error("SoA matrix is not supported in CUDA launch_dense_q_wmma_group");
        }
#else
        if (kind != 12 && !d.q4k_soa.empty() && q4k_ptr_in_soa(d, ptr)) {
            throw std::runtime_error("Q4_K SoA matrix kind mismatch in launch_dense_q_wmma_group");
        }
        if (kind != 8 && !d.q8_soa.empty() && q8_ptr_in_soa(d, ptr)) {
            throw std::runtime_error("Q8_0 SoA matrix kind mismatch in launch_dense_q_wmma_group");
        }
#endif
    }
    const LinkTail lt = tail ? *tail : LinkTail{};
#if defined(__HIPCC__)
    bool all_q4k_soa = (kind == 12 && d.muse_q8_soa);
    bool all_q8_soa = (kind == 8);
    bool all_f16_soa = (kind == 1 && d.muse_q8_soa);
    if (kind == 12 && d.muse_q8_soa) {
        bool can_all = true;
        bool any_existing_soa = false;
        for (int i = 0; i < list.count; ++i) {
            const bool already = q4k_is_soa_exact(d, list.items[i].data, list.items[i].rows, cols);
            any_existing_soa |= already;
            can_all &= already || q4k_can_repack_soa(d, list.items[i].data, list.items[i].rows, cols);
        }
        if (can_all) {
            for (int i = 0; i < list.count; ++i) {
                all_q4k_soa &= q4k_maybe_repack_soa(d, list.items[i].data, list.items[i].rows, cols);
            }
        } else {
            all_q4k_soa = false;
            if (any_existing_soa && list.count > 1 && !tail) {
                for (int i = 0; i < list.count; ++i) {
                    DenseWmmaList single{};
                    single.count = 1;
                    single.items[0] = list.items[i];
                    if (!launch_dense_q_wmma_group(d, kind, single, cols, input, input_stride, steps, nullptr, lora)) {
                        return false;
                    }
                }
                return true;
            }
            if (any_existing_soa) return false;
        }
        if (all_q4k_soa && steps == 1 && d.q4k_fast_vec1 && launch_q4k_soa_fp16_vec1(d, list, cols, input, tail, lora)) {
            return true;
        }
    } else if (kind == 8) {
        bool can_all = true;
        bool any_existing_soa = false;
        for (int i = 0; i < list.count; ++i) {
            const bool already = q8_is_soa_range(d, list.items[i].data, list.items[i].rows, cols);
            any_existing_soa |= already;
            can_all &= already || (d.muse_q8_soa && q8_can_repack_soa(d, list.items[i].data, list.items[i].rows, cols));
        }
        if (can_all && (any_existing_soa || d.muse_q8_soa)) {
            for (int i = 0; i < list.count; ++i) {
                if (!q8_is_soa_range(d, list.items[i].data, list.items[i].rows, cols)) {
                    all_q8_soa &= q8_maybe_repack_soa(d, list.items[i].data, list.items[i].rows, cols);
                }
            }
        } else {
            all_q8_soa = false;
            if (any_existing_soa && list.count > 1 && !tail) {
                for (int i = 0; i < list.count; ++i) {
                    DenseWmmaList single{};
                    single.count = 1;
                    single.items[0] = list.items[i];
                    if (!launch_dense_q_wmma_group(d, kind, single, cols, input, input_stride, steps, nullptr, lora)) {
                        return false;
                    }
                }
                return true;
            }
            if (any_existing_soa) return false;
        }
        if (all_q8_soa && steps == 1 && d.q4k_fast_vec1 && launch_q8_soa_sdot4_vec1(d, list, cols, input, tail, lora)) {
            return true;
        }
    } else if (kind == 1 && d.muse_q8_soa) {
        bool can_all = true;
        bool any_existing_soa = false;
        for (int i = 0; i < list.count; ++i) {
            const bool already = f16_is_soa_exact(d, list.items[i].data, list.items[i].rows, cols);
            any_existing_soa |= already;
            can_all &= already || f16_can_repack_soa(d, list.items[i].data, list.items[i].rows, cols);
        }
        if (can_all) {
            for (int i = 0; i < list.count; ++i) {
                all_f16_soa &= f16_maybe_repack_soa(d, list.items[i].data, list.items[i].rows, cols);
            }
        } else {
            all_f16_soa = false;
            if (any_existing_soa && list.count > 1 && !tail) {
                for (int i = 0; i < list.count; ++i) {
                    DenseWmmaList single{};
                    single.count = 1;
                    single.items[0] = list.items[i];
                    if (!launch_dense_q_wmma_group(d, kind, single, cols, input, input_stride, steps, nullptr, lora)) {
                        return false;
                    }
                }
                return true;
            }
            if (any_existing_soa) return false;
        }
    }
    size_t total_rows = 0;
    for (int i = 0; i < list.count; ++i) total_rows += list.items[i].rows;
    if (!(kind == 12 && all_q4k_soa) && !(kind == 8 && all_q8_soa) && !(kind == 1 && all_f16_soa)) {
        for (int i = 0; i < list.count; ++i) {
            const uint8_t* ptr = list.items[i].data;
            if ((!d.q4k_soa.empty() && q4k_ptr_in_soa(d, ptr)) ||
                (!d.q8_soa.empty() && q8_ptr_in_soa(d, ptr)) ||
                (!d.f16_soa.empty() && f16_ptr_in_soa(d, ptr))) {
                throw std::runtime_error("SoA matrix cannot fall back to row-major launch_dense_q_wmma_group");
            }
        }
    }
    const bool muse_soa_multi = d.muse_q8_soa && steps >= 2 && steps <= 16 &&
                                (all_q4k_soa || all_q8_soa || all_f16_soa);
    const int waves = (steps > 16)
        ? ((total_rows <= 1024) ? 1 : 2)
        : (muse_soa_multi
            ? ((total_rows <= 1024) ? 1 : (total_rows >= 4096 ? 4 : 2))
            : ((total_rows <= 1024) ? 1 : (total_rows >= 12288 ? 4 : 2)));
    const size_t rpb = size_t(16 * waves);
    unsigned total_blocks = 0;
    for (int i = 0; i < list.count; ++i) {
        list.items[i].block_start = total_blocks;
        total_blocks += unsigned((list.items[i].rows + rpb - 1) / rpb);
        list.items[i].block_end = total_blocks;
    }
    if (steps > 16) {
        if (steps > 64) return false;
        const int mt = int((steps + 15) / 16); // 2, 3, 4
        #define SD_DW_HIP_M_SOA(fmt, w, thr, mt_val, soa_flag) \
            if (tail) dense_q_wmma_rdna4_multi_kernel<fmt, true, w, mt_val, soa_flag><<<total_blocks, thr, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
            else dense_q_wmma_rdna4_multi_kernel<fmt, false, w, mt_val, soa_flag><<<total_blocks, thr, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora);
        #define SD_DW_HIP_M_DISPATCH(fmt, soa_flag) \
            if (waves == 1) { \
                if (mt == 2) { SD_DW_HIP_M_SOA(fmt, 1, 32, 2, soa_flag) } \
                else if (mt == 3) { SD_DW_HIP_M_SOA(fmt, 1, 32, 3, soa_flag) } \
                else { SD_DW_HIP_M_SOA(fmt, 1, 32, 4, soa_flag) } \
            } else { \
                if (mt == 2) { SD_DW_HIP_M_SOA(fmt, 2, 64, 2, soa_flag) } \
                else if (mt == 3) { SD_DW_HIP_M_SOA(fmt, 2, 64, 3, soa_flag) } \
                else { SD_DW_HIP_M_SOA(fmt, 2, 64, 4, soa_flag) } \
            }
        if (kind == 12 && all_q4k_soa) {
            SD_DW_HIP_M_DISPATCH(12, true)
        } else if (kind == 8 && all_q8_soa) {
            SD_DW_HIP_M_DISPATCH(8, true)
        } else if (kind == 1 && all_f16_soa) {
            SD_DW_HIP_M_DISPATCH(1, true)
        } else switch (kind) {
            case 1:  SD_DW_HIP_M_DISPATCH(1, false)  break;
            case 8:  SD_DW_HIP_M_DISPATCH(8, false)  break;
            case 12: SD_DW_HIP_M_DISPATCH(12, false) break;
            case 13: SD_DW_HIP_M_DISPATCH(13, false) break;
            case 14: SD_DW_HIP_M_DISPATCH(14, false) break;
            case 23: SD_DW_HIP_M_DISPATCH(23, false) break;
            default: return false;
        }
        #undef SD_DW_HIP_M_DISPATCH
        #undef SD_DW_HIP_M_SOA
        check(hipGetLastError());
        return true;
    }
    #define SD_DW_HIP_W_SOA(fmt, w, thr, soa_flag) \
        if (steps <= 8) { \
            if (tail) dense_q_wmma_rdna4_kernel<fmt, true, w, true, soa_flag><<<total_blocks, thr, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
            else dense_q_wmma_rdna4_kernel<fmt, false, w, true, soa_flag><<<total_blocks, thr, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
        } else { \
            if (tail) dense_q_wmma_rdna4_kernel<fmt, true, w, false, soa_flag><<<total_blocks, thr, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
            else dense_q_wmma_rdna4_kernel<fmt, false, w, false, soa_flag><<<total_blocks, thr, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
        }
    #define SD_DW_HIP_W(fmt, w, thr) SD_DW_HIP_W_SOA(fmt, w, thr, false)
    #define SD_DW_HIP_VEC1(fmt, soa_flag) \
        if (waves == 1) { \
            if (tail) dense_q_wmma_rdna4_vec1_kernel<fmt, true, 1, soa_flag><<<total_blocks, 32, 0, d.stream>>>(list, cols, input, lt, lora); \
            else dense_q_wmma_rdna4_vec1_kernel<fmt, false, 1, soa_flag><<<total_blocks, 32, 0, d.stream>>>(list, cols, input, lt, lora); \
        } else if (waves == 2) { \
            if (tail) dense_q_wmma_rdna4_vec1_kernel<fmt, true, 2, soa_flag><<<total_blocks, 64, 0, d.stream>>>(list, cols, input, lt, lora); \
            else dense_q_wmma_rdna4_vec1_kernel<fmt, false, 2, soa_flag><<<total_blocks, 64, 0, d.stream>>>(list, cols, input, lt, lora); \
        } else { \
            if (tail) dense_q_wmma_rdna4_vec1_kernel<fmt, true, 4, soa_flag><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, lt, lora); \
            else dense_q_wmma_rdna4_vec1_kernel<fmt, false, 4, soa_flag><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, lt, lora); \
        }
    #define SD_DW_HIP(fmt) \
        if (steps == 1) { \
            SD_DW_HIP_VEC1(fmt, false) \
        } else if (waves == 1) { \
            SD_DW_HIP_W(fmt, 1, 32) \
        } else if (waves == 2) { \
            SD_DW_HIP_W(fmt, 2, 64) \
        } else { \
            SD_DW_HIP_W(fmt, 4, 128) \
        }
    if (kind == 12 && all_q4k_soa) {
        if (steps == 1) { SD_DW_HIP_VEC1(12, true) }
        else if (waves == 4 && muse_soa_multi && (cols % 256) == 0 && (steps <= 8 || tail != nullptr)) {
            if (steps <= 8) {
                if (tail) dense_q4k_soa_pipelined_wmma_rdna4_kernel<true, true><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora);
                else dense_q4k_soa_pipelined_wmma_rdna4_kernel<false, true><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora);
            } else {
                dense_q4k_soa_pipelined_wmma_rdna4_kernel<true, false><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora);
            }
        }
        else if (waves == 1) { SD_DW_HIP_W_SOA(12, 1, 32, true) }
        else if (waves == 2) { SD_DW_HIP_W_SOA(12, 2, 64, true) }
        else { SD_DW_HIP_W_SOA(12, 4, 128, true) }
    } else if (kind == 8 && all_q8_soa) {
        if (steps == 1) { SD_DW_HIP_VEC1(8, true) }
        else if (waves == 1) { SD_DW_HIP_W_SOA(8, 1, 32, true) }
        else if (waves == 2) { SD_DW_HIP_W_SOA(8, 2, 64, true) }
        else { SD_DW_HIP_W_SOA(8, 4, 128, true) }
    } else if (kind == 1 && all_f16_soa) {
        if (steps == 1) { SD_DW_HIP_VEC1(1, true) }
        else if (waves == 1) { SD_DW_HIP_W_SOA(1, 1, 32, true) }
        else if (waves == 2) { SD_DW_HIP_W_SOA(1, 2, 64, true) }
        else { SD_DW_HIP_W_SOA(1, 4, 128, true) }
    } else switch (kind) {
        case 1:  SD_DW_HIP(1)  break;
        case 8:  SD_DW_HIP(8)  break;
        case 12: SD_DW_HIP(12) break;
        case 13: SD_DW_HIP(13) break;
        case 14: SD_DW_HIP(14) break;
        case 23: SD_DW_HIP(23) break;
        default: return false;
    }
    #undef SD_DW_HIP
    #undef SD_DW_HIP_VEC1
    #undef SD_DW_HIP_W
    #undef SD_DW_HIP_W_SOA
#else
    unsigned total_blocks = 0;
    for (int i = 0; i < list.count; ++i) {
        list.items[i].block_start = total_blocks;
        total_blocks += unsigned((list.items[i].rows + 63) / 64);
        list.items[i].block_end = total_blocks;
    }
    const bool two_m = steps > 8;
    #define SD_DW_CUDA(fmt) \
        if (two_m) { \
            if (tail) dense_q_wmma_cuda_kernel<fmt, true, true><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
            else dense_q_wmma_cuda_kernel<fmt, false, true><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
        } else { \
            if (tail) dense_q_wmma_cuda_kernel<fmt, true, false><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
            else dense_q_wmma_cuda_kernel<fmt, false, false><<<total_blocks, 128, 0, d.stream>>>(list, cols, input, input_stride, steps, lt, lora); \
        }
    switch (kind) {
        case 1:  SD_DW_CUDA(1)  break;
        case 8:  SD_DW_CUDA(8)  break;
        case 12: SD_DW_CUDA(12) break;
        case 13: SD_DW_CUDA(13) break;
        case 14: SD_DW_CUDA(14) break;
        case 23: SD_DW_CUDA(23) break;
        default: return false;
    }
    #undef SD_DW_CUDA
#endif
    check(hipGetLastError());
    return true;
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

static int muse_qk_norm_rope_kv_impl(void* handle, float* q, const float* k, const float* v,
                                     const float* q_norm_w, const float* k_norm_w,
                                     const int32_t* positions, const int32_t* rope_positions, const float* rope_freqs,
                                     uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                     float eps, int apply_rope,
                                     void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring, int kv_q8,
                                     const int32_t* page_table = nullptr, uint64_t page_table_len = 0, uint64_t page_size = 0) {
    try {
        auto& d = device(handle);
        if (!rows || !q_heads || !kv_heads) return 0;
        if (head_dim != 128) throw std::runtime_error("muse_qk_norm_rope_kv requires head_dim == 128");
        const uint64_t kv_dim = kv_heads * head_dim;
        const uint64_t kv_bytes = kv_q8
            ? checked_product({cache_rows, kv_heads, uint64_t(MUSE_KV_Q8_HEAD_BYTES)})
            : checked_product({cache_rows, kv_dim, uint64_t(2)});
        op_span(d, q, checked_floats({rows, q_heads, head_dim}), "muse_qk_norm_rope_kv q");
        op_span(d, k, checked_floats({rows, kv_dim}), "muse_qk_norm_rope_kv k");
        op_span(d, v, checked_floats({rows, kv_dim}), "muse_qk_norm_rope_kv v");
        op_span(d, q_norm_w, checked_floats({head_dim}), "muse_qk_norm_rope_kv q_norm_w");
        op_span(d, k_norm_w, checked_floats({head_dim}), "muse_qk_norm_rope_kv k_norm_w");
        op_span(d, positions, checked_floats({rows}), "muse_qk_norm_rope_kv positions");
        if (rope_positions) op_span(d, rope_positions, checked_floats({rows}), "muse_qk_norm_rope_kv rope_positions");
        if (apply_rope) op_span(d, rope_freqs, checked_floats({head_dim / 2}), "muse_qk_norm_rope_kv rope_freqs");
        op_span(d, k_cache, kv_bytes, "muse_qk_norm_rope_kv k_cache");
        op_span(d, v_cache, kv_bytes, "muse_qk_norm_rope_kv v_cache");
        if (page_table && page_size > 0) {
            if (!page_table_len) throw std::runtime_error("muse_qk_norm_rope_kv page_table_len == 0");
            op_span(d, page_table, checked_product({page_table_len, uint64_t(4)}), "muse_qk_norm_rope_kv page_table");
        }
        const dim3 grid(checked_dim(q_heads + kv_heads), checked_dim(rows));
        if (kv_q8) {
            muse_qk_norm_rope_kv_kernel<true><<<grid, 128, 0, d.stream>>>(
                q, k, v, q_norm_w, k_norm_w, positions, rope_positions, rope_freqs,
                size_t(rows), size_t(q_heads), size_t(kv_heads), eps, apply_rope,
                k_cache, v_cache, size_t(cache_rows), is_ring,
                page_table, size_t(page_table_len), uint32_t(page_size));
        } else {
            muse_qk_norm_rope_kv_kernel<false><<<grid, 128, 0, d.stream>>>(
                q, k, v, q_norm_w, k_norm_w, positions, rope_positions, rope_freqs,
                size_t(rows), size_t(q_heads), size_t(kv_heads), eps, apply_rope,
                k_cache, v_cache, size_t(cache_rows), is_ring,
                page_table, size_t(page_table_len), uint32_t(page_size));
        }
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_qk_norm_rope_kv(void* handle, float* q, const float* k, const float* v,
                               const float* q_norm_w, const float* k_norm_w,
                               const int32_t* positions, const float* rope_freqs,
                               uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                               float eps, int apply_rope,
                               void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring, int kv_q8) {
    return muse_qk_norm_rope_kv_impl(handle, q, k, v, q_norm_w, k_norm_w, positions, nullptr, rope_freqs,
                                     rows, q_heads, kv_heads, head_dim, eps, apply_rope,
                                     k_cache, v_cache, cache_rows, is_ring, kv_q8);
}

int sd_op_muse_qk_norm_rope_kv_tree(void* handle, float* q, const float* k, const float* v,
                                    const float* q_norm_w, const float* k_norm_w,
                                    const int32_t* positions, const int32_t* rope_positions, const float* rope_freqs,
                                    uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                    float eps, int apply_rope,
                                    void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring, int kv_q8) {
    return muse_qk_norm_rope_kv_impl(handle, q, k, v, q_norm_w, k_norm_w, positions, rope_positions, rope_freqs,
                                     rows, q_heads, kv_heads, head_dim, eps, apply_rope,
                                     k_cache, v_cache, cache_rows, is_ring, kv_q8);
}

int sd_op_muse_qk_norm_rope_kv_paged(void* handle, float* q, const float* k, const float* v,
                                     const float* q_norm_w, const float* k_norm_w,
                                     const int32_t* positions, const int32_t* rope_positions, const float* rope_freqs,
                                     uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                     float eps, int apply_rope,
                                     void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring, int kv_q8,
                                     const int32_t* page_table, uint64_t page_table_len, uint64_t page_size) {
    return muse_qk_norm_rope_kv_impl(handle, q, k, v, q_norm_w, k_norm_w, positions, rope_positions, rope_freqs,
                                     rows, q_heads, kv_heads, head_dim, eps, apply_rope,
                                     k_cache, v_cache, cache_rows, is_ring, kv_q8,
                                     page_table, page_table_len, page_size);
}

int sd_muse_supports_batched_attn(void* handle) {
    try {
        auto& d = device(handle);
#if defined(__HIPCC__)
        return (d.half_gemm && d.rdna4) ? 1 : 0;
#else
        return (d.half_gemm && d.mma_f16) ? 1 : 0;
#endif
    } catch (...) {
        return 0;
    }
}

int sd_op_muse_qk_norm_rope_kv_batched(void* handle, float* q, const float* k, const float* v,
                                       const float* q_norm_w, const float* k_norm_w,
                                       const int32_t* positions, const int32_t* rope_positions,
                                       const float* rope_freqs,
                                       const sd_muse_slot_attn_desc* descs, uint64_t num_slots,
                                       uint64_t total_rows, uint64_t q_heads, uint64_t kv_heads,
                                       uint64_t head_dim, float eps, int apply_rope, int kv_q8) {
    try {
        auto& d = device(handle);
        if (!total_rows || !num_slots) return 0;
        if (head_dim != 128) throw std::runtime_error("muse_qk_norm_rope_kv_batched requires head_dim == 128");
        if (num_slots > 16 || total_rows > 16)
            throw std::runtime_error("muse_qk_norm_rope_kv_batched supports <= 16 slots and <= 16 total rows");
        const uint64_t kv_dim = kv_heads * head_dim;
        op_span(d, q, checked_floats({total_rows, q_heads, head_dim}), "muse_qk_norm_rope_kv_batched q");
        op_span(d, k, checked_floats({total_rows, kv_dim}), "muse_qk_norm_rope_kv_batched k");
        op_span(d, v, checked_floats({total_rows, kv_dim}), "muse_qk_norm_rope_kv_batched v");
        op_span(d, q_norm_w, checked_floats({head_dim}), "muse_qk_norm_rope_kv_batched q_norm_w");
        op_span(d, k_norm_w, checked_floats({head_dim}), "muse_qk_norm_rope_kv_batched k_norm_w");
        op_span(d, positions, checked_floats({total_rows}), "muse_qk_norm_rope_kv_batched positions");
        if (rope_positions) op_span(d, rope_positions, checked_floats({total_rows}), "muse_qk_norm_rope_kv_batched rope_positions");
        if (apply_rope) op_span(d, rope_freqs, checked_floats({head_dim / 2}), "muse_qk_norm_rope_kv_batched rope_freqs");
        op_span(d, descs, checked_product({num_slots, uint64_t(sizeof(sd_muse_slot_attn_desc))}), "muse_qk_norm_rope_kv_batched descs");
        const dim3 grid(checked_dim(q_heads + kv_heads), checked_dim(total_rows));
        if (kv_q8) {
            muse_qk_norm_rope_kv_batched_kernel<true><<<grid, 128, 0, d.stream>>>(
                q, k, v, q_norm_w, k_norm_w, positions, rope_positions, rope_freqs,
                descs, size_t(num_slots), size_t(total_rows), size_t(q_heads), size_t(kv_heads),
                eps, apply_rope);
        } else {
            muse_qk_norm_rope_kv_batched_kernel<false><<<grid, 128, 0, d.stream>>>(
                q, k, v, q_norm_w, k_norm_w, positions, rope_positions, rope_freqs,
                descs, size_t(num_slots), size_t(total_rows), size_t(q_heads), size_t(kv_heads),
                eps, apply_rope);
        }
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_gqa_attention_batched(void* handle, const float* q,
                                     const sd_muse_slot_attn_desc* descs, uint64_t num_slots,
                                     const int32_t* positions, const int32_t* rope_positions,
                                     const uint8_t* tree_ancestors, uint64_t window,
                                     const float* gate, uint64_t total_rows, uint64_t max_slot_rows,
                                     uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
                                     float scale, int kv_q8, int has_tree,
                                     float* scratch, uint64_t scratch_bytes, float* out) {
    try {
        auto& d = device(handle);
        if (!total_rows || !num_slots || !heads || !kv_heads) return 0;
        if (head_dim != 128) throw std::runtime_error("muse_gqa_attention_batched requires head_dim == 128");
        if (heads % kv_heads != 0 || heads / kv_heads != 16)
            throw std::runtime_error("muse_gqa_attention_batched requires q_per_kv == 16");
        if (total_rows > 16 || num_slots > 16 || max_slot_rows == 0 || max_slot_rows > 16)
            throw std::runtime_error("muse_gqa_attention_batched supports <= 16 slots and <= 16 total rows");
        if (has_tree && (!rope_positions || !tree_ancestors))
            throw std::runtime_error("muse_gqa_attention_batched with has_tree requires rope_positions and tree_ancestors");
#if defined(__HIPCC__)
        if (!d.half_gemm || !d.rdna4) throw std::runtime_error("muse_gqa_attention_batched requires RDNA4 half_gemm");
#else
        if (!d.half_gemm || !d.mma_f16) throw std::runtime_error("muse_gqa_attention_batched requires sm_80+ half_gemm");
#endif
        op_span(d, q, checked_floats({total_rows, heads, head_dim}), "muse_gqa_attention_batched q");
        op_span(d, descs, checked_product({num_slots, uint64_t(sizeof(sd_muse_slot_attn_desc))}), "muse_gqa_attention_batched descs");
        op_span(d, positions, checked_floats({total_rows}), "muse_gqa_attention_batched positions");
        if (rope_positions) op_span(d, rope_positions, checked_floats({total_rows}), "muse_gqa_attention_batched rope_positions");
        if (has_tree) op_span(d, tree_ancestors, checked_product({total_rows, uint64_t(16)}), "muse_gqa_attention_batched tree_ancestors");
        if (gate) op_span(d, gate, checked_floats({total_rows, heads, head_dim}), "muse_gqa_attention_batched gate");
        op_span(d, out, checked_floats({total_rows, heads, head_dim}), "muse_gqa_attention_batched out");

        size_t splits = 1;
        if (scratch) {
            const uint64_t cap_rows = 16;
            const size_t swa_cap = (window > 0 && window <= 2048) ? ((kv_heads >= 4) ? size_t(16) : size_t(32)) : size_t(64);
            for (size_t cand : {size_t(64), size_t(32), size_t(16)}) {
                if (cand > swa_cap) continue;
                const size_t need = checked_floats({cap_rows, heads, uint64_t(cand), head_dim + 2});
                if (scratch_bytes >= need) {
                    splits = cand;
                    break;
                }
            }
            if (splits == 1) {
                const size_t cand = 16;
                const size_t need = checked_floats({total_rows, heads, uint64_t(cand), head_dim + 2});
                if (scratch_bytes >= need) splits = cand;
            }
        }
        float* partial_out = splits > 1 ? scratch : nullptr;
        float* partial_ml = splits > 1 ? (scratch + total_rows * heads * splits * head_dim) : nullptr;
        if (splits > 1) {
            op_span(d, scratch, checked_floats({total_rows, heads, uint64_t(splits), head_dim + 2}), "muse_gqa_attention_batched scratch");
        }

        auto launch_batched = [&](auto tq_tag) {
            constexpr int TQ = decltype(tq_tag)::value;
            const size_t q_tiles = size_t((max_slot_rows + TQ - 1) / TQ);
            const dim3 grid(checked_dim(splits), checked_dim(kv_heads), checked_dim(num_slots * q_tiles));
            if (has_tree) {
                if (kv_q8) {
                    muse_gqa_wmma_verify_batched_kernel<TQ, true, true><<<grid, 32 * TQ, 0, d.stream>>>(
                        q, descs, q_tiles, positions, rope_positions, tree_ancestors, size_t(window), gate,
                        size_t(heads), size_t(kv_heads), scale, splits, partial_out, partial_ml, out);
                } else {
                    muse_gqa_wmma_verify_batched_kernel<TQ, false, true><<<grid, 32 * TQ, 0, d.stream>>>(
                        q, descs, q_tiles, positions, rope_positions, tree_ancestors, size_t(window), gate,
                        size_t(heads), size_t(kv_heads), scale, splits, partial_out, partial_ml, out);
                }
            } else if (kv_q8) {
                muse_gqa_wmma_verify_batched_kernel<TQ, true, false><<<grid, 32 * TQ, 0, d.stream>>>(
                    q, descs, q_tiles, positions, nullptr, nullptr, size_t(window), gate,
                    size_t(heads), size_t(kv_heads), scale, splits, partial_out, partial_ml, out);
            } else {
                muse_gqa_wmma_verify_batched_kernel<TQ, false, false><<<grid, 32 * TQ, 0, d.stream>>>(
                    q, descs, q_tiles, positions, nullptr, nullptr, size_t(window), gate,
                    size_t(heads), size_t(kv_heads), scale, splits, partial_out, partial_ml, out);
            }
        };
        if (max_slot_rows == 1) {
            launch_batched(std::integral_constant<int, 1>{});
        } else if (max_slot_rows == 2) {
            launch_batched(std::integral_constant<int, 2>{});
        } else if (max_slot_rows <= 4) {
            launch_batched(std::integral_constant<int, 4>{});
        } else {
            launch_batched(std::integral_constant<int, 8>{});
        }
        check(hipGetLastError());

        if (splits > 1) {
            const size_t n_blks = size_t((heads + 3) / 4);
            const dim3 rgrid(checked_dim(n_blks), checked_dim(total_rows));
            muse_gqa_reduce_kernel<<<rgrid, 128, 0, d.stream>>>(
                partial_out, partial_ml, positions, has_tree ? rope_positions : nullptr,
                size_t(window), gate, size_t(total_rows), size_t(heads), splits, out);
            check(hipGetLastError());
        }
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
        uint32_t* xh_out = nullptr;
        float* xsum_out = nullptr;
#if defined(__HIPCC__)
        if (rows == 1 && pre_w && out_normed && d.rdna4 && d.q4k_fast_vec1 && d.q8_stage &&
            d.q8_stage_bytes >= Q4K_STAGE_PARTS_OFF && (width & 31u) == 0 && width <= 8192) {
            uint8_t* stage_bytes = reinterpret_cast<uint8_t*>(d.q8_stage);
            xh_out = reinterpret_cast<uint32_t*>(stage_bytes);
            xsum_out = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_XSUM_OFF);
        }
#endif
        muse_post_add_pre_norm_kernel<<<checked_dim(rows), 256, 0, d.stream>>>(
            sub_out, post_w, post_eps, x, pre_w, pre_eps, out_normed, size_t(rows), size_t(width),
            xh_out, xsum_out);
        check(hipGetLastError());
        if (xh_out) {
            d.q4k_prepacked_input = out_normed;
            d.q4k_prepacked_cols = size_t(width);
            d.q4k_prepacked_slot = 0;
            d.q4k_prepacked_is_q8 = false;
        }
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

int sd_op_muse_tap_compact(void* handle, float* tap, uint64_t max_rows, uint64_t feat_dim,
                           const uint32_t* path, uint64_t keep) {
    try {
        auto& d = device(handle);
        if (keep == 0 || !feat_dim) return 0;
        if (keep > 16 || !path || keep > max_rows) throw std::runtime_error("muse_tap_compact: invalid path");
        op_span(d, tap, checked_floats({max_rows, feat_dim}), "muse_tap_compact tap");
        if (path[0] >= max_rows || path[0] >= 16)
            throw std::runtime_error("muse_tap_compact: path[0] out of range");
        uint64_t packed_path = uint64_t(path[0] & 0xFu);
        bool need_work = (path[0] != 0);
        for (uint64_t m = 1; m < keep; ++m) {
            if (path[m] <= path[m - 1] || path[m] >= max_rows || path[m] >= 16)
                throw std::runtime_error("muse_tap_compact: path must be strictly increasing within max_rows");
            packed_path |= uint64_t(path[m] & 0xFu) << (4u * unsigned(m));
            if (path[m] != m) need_work = true;
        }
        if (!need_work) return 0;
        muse_tap_compact_kernel<<<checked_blocks(size_t(feat_dim)), 256, 0, d.stream>>>(
            tap, size_t(feat_dim), packed_path, size_t(keep));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_muse_kv_table_init_paged(void* handle, void* table_buf, const void* const* k_caches, const void* const* v_caches,
                                const uint64_t* cache_rows, const int* is_ring, const int* kv_q8,
                                uint64_t layers, uint64_t kv_heads,
                                const int32_t* page_table, uint64_t page_table_len, uint64_t page_size) {
    try {
        auto& d = device(handle);
        if (!layers) return 0;
        if (!table_buf || !k_caches || !v_caches || !cache_rows || !is_ring || !kv_q8)
            throw std::runtime_error("muse_kv_table_init: null pointer");
        const size_t table_bytes = checked_product({layers, uint64_t(sizeof(MuseKvLayerDesc))});
        op_span(d, table_buf, table_bytes, "muse_kv_table_init table_buf");
        if (page_table && page_size > 0) {
            if (!page_table_len) throw std::runtime_error("muse_kv_table_init_paged: page_table_len == 0");
            op_span(d, page_table, checked_product({page_table_len, uint64_t(4)}), "muse_kv_table_init page_table");
        }
        std::vector<MuseKvLayerDesc> host(static_cast<size_t>(layers));
        for (uint64_t l = 0; l < layers; ++l) {
            const uint64_t kv_bytes = kv_q8[l]
                ? checked_product({cache_rows[l], kv_heads, uint64_t(MUSE_KV_Q8_HEAD_BYTES)})
                : checked_product({cache_rows[l], kv_heads, uint64_t(128), uint64_t(2)});
            op_span(d, k_caches[l], kv_bytes, "muse_kv_table_init k_cache");
            op_span(d, v_caches[l], kv_bytes, "muse_kv_table_init v_cache");
            const bool paged_layer = !is_ring[l] && page_table && page_size > 0;
            host[size_t(l)] = MuseKvLayerDesc{
                uint64_t(uintptr_t(k_caches[l])),
                uint64_t(uintptr_t(v_caches[l])),
                cache_rows[l],
                uint32_t(is_ring[l] ? 1u : 0u),
                uint32_t(kv_q8[l] ? 1u : 0u),
                paged_layer ? uint64_t(uintptr_t(page_table)) : 0ull,
                paged_layer ? uint32_t(page_table_len) : 0u,
                paged_layer ? uint32_t(page_size) : 0u,
            };
        }
        check(hipMemcpyAsync(table_buf, host.data(), table_bytes, hipMemcpyHostToDevice, d.stream));
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_muse_kv_table_init(void* handle, void* table_buf, const void* const* k_caches, const void* const* v_caches,
                          const uint64_t* cache_rows, const int* is_ring, const int* kv_q8,
                          uint64_t layers, uint64_t kv_heads) {
    return sd_muse_kv_table_init_paged(handle, table_buf, k_caches, v_caches, cache_rows, is_ring, kv_q8,
                                       layers, kv_heads, nullptr, 0, 0);
}

int sd_op_muse_kv_copy_page(void* handle, const void* table_buf, uint64_t layers, uint64_t kv_heads,
                            uint64_t src_page, uint64_t dst_page, uint64_t page_size) {
    try {
        auto& d = device(handle);
        if (!layers || !kv_heads || !page_size || src_page == dst_page) return 0;
        if (!table_buf) throw std::runtime_error("muse_kv_copy_page: null table_buf");
        op_span(d, table_buf, checked_product({layers, uint64_t(sizeof(MuseKvLayerDesc))}), "muse_kv_copy_page table");
        const dim3 grid(checked_dim(layers), checked_dim(page_size));
        muse_kv_copy_page_kernel<<<grid, 128, 0, d.stream>>>(
            static_cast<const MuseKvLayerDesc*>(table_buf), size_t(layers), size_t(kv_heads),
            size_t(src_page), size_t(dst_page), size_t(page_size));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_kv_compact_batch(void* handle, const void* table_buf, uint64_t layers, uint64_t kv_heads,
                                uint64_t pos0, const uint32_t* path, uint64_t keep) {
    try {
        auto& d = device(handle);
        if (keep <= 1 || !layers || !kv_heads) return 0;
        if (keep > 16 || !path || !table_buf) throw std::runtime_error("muse_kv_compact_batch: invalid args");
        op_span(d, table_buf, checked_product({layers, uint64_t(sizeof(MuseKvLayerDesc))}), "muse_kv_compact_batch table");
        if (path[0] != 0) throw std::runtime_error("muse_kv_compact_batch: path[0] must be 0");
        uint64_t packed_path = 0;
        bool need_work = false;
        for (uint64_t m = 1; m < keep; ++m) {
            if (path[m] <= path[m - 1] || path[m] >= 16)
                throw std::runtime_error("muse_kv_compact_batch: path must be strictly increasing < 16");
            packed_path |= uint64_t(path[m] & 0xFu) << (4u * unsigned(m));
            if (path[m] != m) need_work = true;
        }
        if (!need_work) return 0;
        const dim3 grid(checked_dim(layers), checked_dim(kv_heads));
        muse_kv_compact_batch_kernel<<<grid, 128, 0, d.stream>>>(
            static_cast<const MuseKvLayerDesc*>(table_buf), size_t(layers), size_t(kv_heads), size_t(pos0), packed_path, size_t(keep));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

static int muse_gqa_attention_impl(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                   uint64_t cache_rows, const int32_t* positions, const int32_t* rope_positions,
                                   const uint8_t* tree_ancestors, int64_t pos0_hint, uint64_t window,
                                   const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                   uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                   float* out,
                                   const float* lora_a = nullptr, uint64_t lora_rank = 0, float* lora_t_out = nullptr,
                                   const int32_t* page_table = nullptr, uint64_t page_table_len = 0, uint64_t page_size = 0) {
    try {
        auto& d = device(handle);
        if (!rows || !heads || !kv_heads) return 0;
        if (head_dim != 128) throw std::runtime_error("muse_gqa_attention requires head_dim == 128");
        if (heads % kv_heads != 0) throw std::runtime_error("muse_gqa_attention heads must divide kv_heads");
        if (tree_ancestors && rows > 16) throw std::runtime_error("muse_gqa_attention_tree supports rows <= 16");
        if (tree_ancestors && !rope_positions) throw std::runtime_error("muse_gqa_attention_tree requires rope_positions");
        if (rows == 1) {
            rope_positions = nullptr;
            tree_ancestors = nullptr;
        }
        const uint64_t q_per_kv = heads / kv_heads;
        if (q_per_kv > 16) throw std::runtime_error("muse_gqa_attention supports q_per_kv <= 16");
        const uint64_t kv_dim = kv_heads * head_dim;
        const uint64_t kv_bytes = kv_q8
            ? checked_product({cache_rows, kv_heads, uint64_t(MUSE_KV_Q8_HEAD_BYTES)})
            : checked_product({cache_rows, kv_dim, uint64_t(2)});
        op_span(d, q, checked_floats({rows, heads, head_dim}), "muse_gqa_attention q");
        op_span(d, k_cache, kv_bytes, "muse_gqa_attention k_cache");
        op_span(d, v_cache, kv_bytes, "muse_gqa_attention v_cache");
        op_span(d, positions, checked_floats({rows}), "muse_gqa_attention positions");
        if (rope_positions) op_span(d, rope_positions, checked_floats({rows}), "muse_gqa_attention rope_positions");
        if (tree_ancestors) op_span(d, tree_ancestors, checked_product({rows, uint64_t(16)}), "muse_gqa_attention tree_ancestors");
        if (gate) op_span(d, gate, checked_floats({rows, heads, head_dim}), "muse_gqa_attention gate");
        op_span(d, out, checked_floats({rows, heads, head_dim}), "muse_gqa_attention out");
        if (page_table && page_size > 0) {
            if (!page_table_len) throw std::runtime_error("muse_gqa_attention page_table_len == 0");
            op_span(d, page_table, checked_product({page_table_len, uint64_t(4)}), "muse_gqa_attention page_table");
        }

        size_t splits = 1;
        if (rows <= 16 && scratch) {
            // Size split cap against 16 rows so rows=1 decode and rows=2..=16 verify always choose
            // the exact same split-K ceiling for bitwise greedy parity across all draft widths.
            // Cap SWA layers (window <= 2048 -> <= 64 tiles total) so blocks process 2-4 tiles each
            // instead of 1 tile/block, cutting scratch traffic and reduce work 2-4x across 39/52 layers.
            const uint64_t cap_rows = 16;
            const size_t swa_cap = (window > 0 && window <= 2048) ? ((kv_heads >= 4) ? size_t(16) : size_t(32)) : size_t(64);
            for (size_t cand : {size_t(64), size_t(32), size_t(16)}) {
                if (cand > swa_cap) continue;
                const size_t need = checked_floats({cap_rows, heads, uint64_t(cand), head_dim + 2});
                if (scratch_bytes >= need) {
                    splits = cand;
                    break;
                }
            }
            if (splits == 1) {
                const size_t cand = 16;
                const size_t need = checked_floats({rows, heads, uint64_t(cand), head_dim + 2});
                if (scratch_bytes >= need) splits = cand;
            }
        }
        float* partial_out = splits > 1 ? scratch : nullptr;
        float* partial_ml = splits > 1 ? (scratch + rows * heads * splits * head_dim) : nullptr;
        if (splits > 1) {
            op_span(d, scratch, checked_floats({rows, heads, uint64_t(splits), head_dim + 2}), "muse_gqa_attention scratch");
        }

        // Fused FlashAttention-2 WMMA prefill fast path (rows > 16, q_per_kv == 16, VRAM-resident KV):
        // zero scratch traffic and batch-size-invariant 32-key tile order. When KV lives in host
        // memory (`host_kv`), BLAS-Flash-GQA's BQ=512 gathers KV once per 512 rows over PCIe.
        // Check allocation ranges (not only base-pointer equality) so sub-sliced FixedSplit KV
        // buffers are classified accurately as host or VRAM.
        auto is_host_kv_ptr = [&](const void* ptr) -> bool {
            if (d.host_states.empty() || !ptr) return false;
            if (d.host_states.find(const_cast<void*>(ptr)) != d.host_states.end()) return true;
            const uintptr_t addr = uintptr_t(ptr);
            for (const auto& entry : d.host_states) {
                const uintptr_t base = uintptr_t(entry.first);
                if (addr < base) continue;
                const auto alloc = d.allocations.find(entry.first);
                if (alloc != d.allocations.end() && addr - base < alloc->second) return true;
            }
            return false;
        };
        const bool kv_in_vram = !is_host_kv_ptr(k_cache) && !is_host_kv_ptr(v_cache);
        const bool use_prefill_fa2 = d.half_gemm && rows > 16 && q_per_kv == 16 && kv_in_vram &&
#if defined(__HIPCC__)
            d.rdna4;
#else
            d.mma_f16;
#endif
        // Split-K incremental prefill for long-context agent turns (17..512 appended tokens onto an
        // existing KV prefix): when ((rows + 7) / 8) * kv_heads under-fills the GPU, split KV tiles
        // across 2..32 blocks per query tile using the TILE_Q=8 WMMA verify kernel + vectorized reduce
        // so all CUs/SMs stay saturated (up to 4-10x faster incremental full-attention).
        if (use_prefill_fa2 && scratch && pos0_hint >= 1024 && rows <= 512) {
            const uint64_t q_blocks = ((rows + 7) / 8) * kv_heads;
            const uint64_t eff_ctx = (window > 0)
                ? std::min<uint64_t>(uint64_t(pos0_hint) + 1, window)
                : (uint64_t(pos0_hint) + 1);
            const uint64_t eff_tiles = eff_ctx >> 5;
            size_t pref_splits = 1;
            for (size_t cand : {size_t(32), size_t(16), size_t(8), size_t(4), size_t(2)}) {
                if (q_blocks * cand > 128) continue;
                if (eff_tiles < 16 * cand) continue;
                const size_t need = checked_floats({rows, heads, uint64_t(cand), head_dim + 2});
                if (scratch_bytes >= need) {
                    pref_splits = cand;
                    break;
                }
            }
            if (pref_splits > 1) {
                op_span(d, scratch, checked_floats({rows, heads, uint64_t(pref_splits), head_dim + 2}),
                        "muse_gqa_attention prefill split-k scratch");
                float* p_out = scratch;
                float* p_ml = scratch + rows * heads * pref_splits * head_dim;
                const dim3 grid(checked_dim(pref_splits), checked_dim(kv_heads), checked_dim((rows + 7) / 8));
                if (kv_q8) {
                    muse_gqa_wmma_verify_kernel<8, true, false><<<grid, 256, 0, d.stream>>>(
                        q, k_cache, v_cache,
                        size_t(cache_rows), positions, nullptr, nullptr, size_t(window), gate,
                        size_t(rows), size_t(heads), size_t(kv_heads),
                        scale, pref_splits, p_out, p_ml, out,
                        page_table, size_t(page_table_len), uint32_t(page_size));
                } else {
                    muse_gqa_wmma_verify_kernel<8, false, false><<<grid, 256, 0, d.stream>>>(
                        q, k_cache, v_cache,
                        size_t(cache_rows), positions, nullptr, nullptr, size_t(window), gate,
                        size_t(rows), size_t(heads), size_t(kv_heads),
                        scale, pref_splits, p_out, p_ml, out,
                        page_table, size_t(page_table_len), uint32_t(page_size));
                }
                check(hipGetLastError());
                const dim3 rgrid(checked_dim((heads + 3) / 4), checked_dim(rows));
                muse_gqa_reduce_kernel<<<rgrid, 128, 0, d.stream>>>(
                    p_out, p_ml, positions, nullptr, size_t(window), gate, size_t(rows), size_t(heads), pref_splits, out);
                check(hipGetLastError());
                return 0;
            }
        }
        if (use_prefill_fa2) {
            const dim3 grid(checked_dim((rows + 7) / 8), checked_dim(kv_heads));
            if (kv_q8) {
                muse_gqa_prefill_wmma_kernel<true><<<grid, 256, 0, d.stream>>>(
                    q, k_cache, v_cache,
                    size_t(cache_rows), positions, size_t(window), gate,
                    size_t(rows), size_t(heads), size_t(kv_heads), scale, out,
                    page_table, size_t(page_table_len), uint32_t(page_size));
            } else {
                muse_gqa_prefill_wmma_kernel<false><<<grid, 256, 0, d.stream>>>(
                    q, k_cache, v_cache,
                    size_t(cache_rows), positions, size_t(window), gate,
                    size_t(rows), size_t(heads), size_t(kv_heads), scale, out,
                    page_table, size_t(page_table_len), uint32_t(page_size));
            }
            check(hipGetLastError());
            return 0;
        }

        // Prefill BLAS-Flash-GQA path (rows > 16, outside graph capture): tiled online-softmax Flash-GQA
        // using FP16xFP16->FP32 (when d.half_gemm) or exact FP32xFP32->FP32 SGEMM (when --gemm fp32),
        // keeping host-KV PCIe reads tiled across BQ=32..512 query rows so long contexts stay fast and TDR-safe.
        // Keep rows <= 16 (decode & DFlash2 verify up to d15) on split-K TILE_Q=1 for exact greedy parity!
        if (!d.op_recording && d.blas && rows > 16 && scratch) {
            auto run_blas_flash = [&](auto type_tag) -> bool {
                using T = decltype(type_tag);
                constexpr auto blas_t = std::is_same_v<T, __half> ? HIP_R_16F : HIP_R_32F;
                auto a256 = [](size_t v) { return (v + 255) & ~size_t(255); };
                size_t bq_chosen = 0, tk_chosen = 0;
                size_t off_kt = 0, off_vt = 0, off_s = 0, off_p = 0, off_o = 0, off_ml = 0, total_need = 0;
                const std::pair<size_t, size_t> configs[] = {
                    {512, 1024},
                    {256, 1024},
                    {256, 512},
                    {128, 512},
                    {64, 512},
                    {32, 512},
                };
                for (const auto& cfg : configs) {
                    const size_t bq = std::min<size_t>(cfg.first, size_t(rows));
                    const size_t tk = cfg.second;
                    const size_t mq = bq * size_t(q_per_kv);
                    const size_t sz_qt = a256(size_t(kv_heads) * mq * 128 * sizeof(T));
                    const size_t sz_kt = a256(size_t(kv_heads) * tk * 128 * sizeof(T));
                    const size_t sz_vt = a256(size_t(kv_heads) * tk * 128 * sizeof(T));
                    const size_t sz_s = a256(size_t(kv_heads) * mq * tk * sizeof(float));
                    const size_t sz_p = a256(size_t(kv_heads) * mq * tk * sizeof(T));
                    const size_t sz_o = a256(size_t(kv_heads) * mq * 128 * sizeof(float));
                    const size_t sz_ml = a256(size_t(kv_heads) * mq * 2 * sizeof(float));
                    const size_t need = sz_qt + sz_kt + sz_vt + sz_s + sz_p + sz_o + sz_ml;
                    if (need <= size_t(scratch_bytes)) {
                        bq_chosen = bq;
                        tk_chosen = tk;
                        off_kt = sz_qt;
                        off_vt = off_kt + sz_kt;
                        off_s = off_vt + sz_vt;
                        off_p = off_s + sz_s;
                        off_o = off_p + sz_p;
                        off_ml = off_o + sz_o;
                        total_need = need;
                        break;
                    }
                }
                if (bq_chosen == 0) return false;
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
                T* q_t = reinterpret_cast<T*>(base);
                T* k_t = reinterpret_cast<T*>(base + off_kt);
                T* v_t = reinterpret_cast<T*>(base + off_vt);
                float* s_buf = reinterpret_cast<float*>(base + off_s);
                T* p_buf = reinterpret_cast<T*>(base + off_p);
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

                    // Pack scaled Q chunk [kv_heads, mq, 128] and init ml = (-INF, 0).
                    const dim3 g_q(checked_dim(mq), checked_dim(kv_heads));
                    muse_flash_pack_q_init_kernel<T><<<g_q, 128, 0, d.stream>>>(
                        q, row_base, cur_bq, size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                        scale, q_t, o_acc, ml_buf);
                    check(hipGetLastError());

                    for (size_t k_base = min_start; k_base < max_n_kv; k_base += tk_chosen) {
                        const size_t tile_len = std::min<size_t>(tk_chosen, max_n_kv - k_base);
                        // 8-element aligned leading dimension for Tensor Core / WMMA / SGEMM tiles.
                        const size_t ld_tile = (tile_len + 7) & ~size_t(7);
                        // Gather contiguous K/V tile [kv_heads, tile_len, 128] (handling SWA ring wrap & Q8_0 KV).
                        const dim3 g_kv(checked_dim(tile_len), checked_dim(kv_heads));
                        if (kv_q8) {
                            muse_flash_gather_kv_kernel<true, T><<<g_kv, 32, 0, d.stream>>>(
                                k_cache, v_cache,
                                size_t(cache_rows), size_t(kv_heads), size_t(window), k_base, tile_len,
                                k_t, v_t, page_table, size_t(page_table_len), uint32_t(page_size));
                        } else {
                            muse_flash_gather_kv_kernel<false, T><<<g_kv, 32, 0, d.stream>>>(
                                k_cache, v_cache,
                                size_t(cache_rows), size_t(kv_heads), size_t(window), k_base, tile_len,
                                k_t, v_t, page_table, size_t(page_table_len), uint32_t(page_size));
                        }
                        check(hipGetLastError());

                        // S[kvh, mq, ld_tile] = q_t[kvh, mq, 128] * k_t[kvh, tile_len, 128]^T
                        blas_check(hipblasGemmStridedBatchedEx(
                            d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                            int(tile_len), int(mq), 128, &alpha_one,
                            k_t, blas_t, 128, (long long)(tile_len * 128),
                            q_t, blas_t, 128, (long long)(mq * 128),
                            &beta_zero,
                            s_buf, HIP_R_32F, int(ld_tile), (long long)(mq * ld_tile),
                            int(kv_heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                        // Causal + SWA mask, online softmax -> P, and rescale O_acc *= alpha.
                        muse_flash_softmax_rescale_kernel<T><<<g_q, 128, 0, d.stream>>>(
                            s_buf, positions, row_base, size_t(q_per_kv), size_t(window),
                            k_base, tile_len, ld_tile, mq, ml_buf, p_buf, o_acc);
                        check(hipGetLastError());

                        // O_acc[kvh, mq, 128] += P[kvh, mq, tile_len] * v_t[kvh, tile_len, 128]
                        blas_check(hipblasGemmStridedBatchedEx(
                            d.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                            128, int(mq), int(tile_len), &alpha_one,
                            v_t, blas_t, 128, (long long)(tile_len * 128),
                            p_buf, blas_t, int(ld_tile), (long long)(mq * ld_tile),
                            &beta_one,
                            o_acc, HIP_R_32F, 128, (long long)(mq * 128),
                            int(kv_heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                    }

                    // Normalize O_acc / l, apply optional sigmoid(gate), and scatter to out[row, head, 128].
                    muse_flash_finalize_kernel<<<g_q, 128, 0, d.stream>>>(
                        o_acc, ml_buf, gate, row_base, size_t(heads), size_t(q_per_kv), mq, out);
                    check(hipGetLastError());
                }
                return true;
            };
            if (d.half_gemm ? run_blas_flash(__half{}) : run_blas_flash(float{})) {
                return 0;
            }
        }

        // Share K/V loads across TILE_Q query rows while maintaining 100% bitwise parity with rows=1
        // via fixed global 32-key striped tiles (`tile_idx % splits == split`).
        const bool use_gqa_wmma = d.half_gemm && q_per_kv == 16 &&
#if defined(__HIPCC__)
            d.rdna4;
#else
            d.mma_f16;
#endif
        auto launch_flash = [&](auto tq_tag) {
            constexpr int TQ = decltype(tq_tag)::value;
            const dim3 grid(checked_dim(splits), checked_dim(kv_heads), checked_dim((rows + TQ - 1) / TQ));
            if (use_gqa_wmma) {
                if constexpr (TQ == 1) {
                    if (kv_q8) {
                        muse_gqa_wmma_kernel<1, true><<<grid, 128, 0, d.stream>>>(
                            q, k_cache, v_cache,
                            size_t(cache_rows), positions, size_t(window), gate,
                            size_t(rows), size_t(heads), size_t(kv_heads),
                            scale, splits, partial_out, partial_ml, out,
                            page_table, size_t(page_table_len), uint32_t(page_size));
                    } else {
                        muse_gqa_wmma_kernel<1, false><<<grid, 128, 0, d.stream>>>(
                            q, k_cache, v_cache,
                            size_t(cache_rows), positions, size_t(window), gate,
                            size_t(rows), size_t(heads), size_t(kv_heads),
                            scale, splits, partial_out, partial_ml, out,
                            page_table, size_t(page_table_len), uint32_t(page_size));
                    }
                } else {
                    if (tree_ancestors) {
                        if (kv_q8) {
                            muse_gqa_wmma_verify_kernel<TQ, true, true><<<grid, 32 * TQ, 0, d.stream>>>(
                                q, k_cache, v_cache,
                                size_t(cache_rows), positions, rope_positions, tree_ancestors, size_t(window), gate,
                                size_t(rows), size_t(heads), size_t(kv_heads),
                                scale, splits, partial_out, partial_ml, out,
                                page_table, size_t(page_table_len), uint32_t(page_size));
                        } else {
                            muse_gqa_wmma_verify_kernel<TQ, false, true><<<grid, 32 * TQ, 0, d.stream>>>(
                                q, k_cache, v_cache,
                                size_t(cache_rows), positions, rope_positions, tree_ancestors, size_t(window), gate,
                                size_t(rows), size_t(heads), size_t(kv_heads),
                                scale, splits, partial_out, partial_ml, out,
                                page_table, size_t(page_table_len), uint32_t(page_size));
                        }
                    } else if (kv_q8) {
                        muse_gqa_wmma_verify_kernel<TQ, true, false><<<grid, 32 * TQ, 0, d.stream>>>(
                            q, k_cache, v_cache,
                            size_t(cache_rows), positions, nullptr, nullptr, size_t(window), gate,
                            size_t(rows), size_t(heads), size_t(kv_heads),
                            scale, splits, partial_out, partial_ml, out,
                            page_table, size_t(page_table_len), uint32_t(page_size));
                    } else {
                        muse_gqa_wmma_verify_kernel<TQ, false, false><<<grid, 32 * TQ, 0, d.stream>>>(
                            q, k_cache, v_cache,
                            size_t(cache_rows), positions, nullptr, nullptr, size_t(window), gate,
                            size_t(rows), size_t(heads), size_t(kv_heads),
                            scale, splits, partial_out, partial_ml, out,
                            page_table, size_t(page_table_len), uint32_t(page_size));
                    }
                }
            } else if constexpr (TQ <= 6) {
                auto launch_scalar = [&](auto tq_inner, auto gpw_tag) {
                    constexpr int TQI = decltype(tq_inner)::value;
                    constexpr int GPW = decltype(gpw_tag)::value;
                    if (tree_ancestors) {
                        if (kv_q8) {
                            muse_gqa_flash_kernel<TQI, GPW, true, true><<<grid, 256, 0, d.stream>>>(
                                q, k_cache, v_cache,
                                size_t(cache_rows), positions, rope_positions, tree_ancestors, size_t(window), gate,
                                size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                                scale, splits, partial_out, partial_ml, out,
                                page_table, size_t(page_table_len), uint32_t(page_size));
                        } else {
                            muse_gqa_flash_kernel<TQI, GPW, false, true><<<grid, 256, 0, d.stream>>>(
                                q, k_cache, v_cache,
                                size_t(cache_rows), positions, rope_positions, tree_ancestors, size_t(window), gate,
                                size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                                scale, splits, partial_out, partial_ml, out,
                                page_table, size_t(page_table_len), uint32_t(page_size));
                        }
                    } else if (kv_q8) {
                        muse_gqa_flash_kernel<TQI, GPW, true, false><<<grid, 256, 0, d.stream>>>(
                            q, k_cache, v_cache,
                            size_t(cache_rows), positions, nullptr, nullptr, size_t(window), gate,
                            size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                            scale, splits, partial_out, partial_ml, out,
                            page_table, size_t(page_table_len), uint32_t(page_size));
                    } else {
                        muse_gqa_flash_kernel<TQI, GPW, false, false><<<grid, 256, 0, d.stream>>>(
                            q, k_cache, v_cache,
                            size_t(cache_rows), positions, nullptr, nullptr, size_t(window), gate,
                            size_t(rows), size_t(heads), size_t(kv_heads), size_t(q_per_kv),
                            scale, splits, partial_out, partial_ml, out,
                            page_table, size_t(page_table_len), uint32_t(page_size));
                    }
                };
                if (q_per_kv <= 8) launch_scalar(tq_tag, std::integral_constant<int, 1>{});
                else launch_scalar(tq_tag, std::integral_constant<int, 2>{});
            }
        };
        if (rows == 1) {
            launch_flash(std::integral_constant<int, 1>{});
        } else if (rows == 2) {
            launch_flash(std::integral_constant<int, 2>{});
        } else if (rows == 3) {
            launch_flash(std::integral_constant<int, 3>{});
        } else if (rows == 4) {
            launch_flash(std::integral_constant<int, 4>{});
        } else if (rows <= 6) {
            launch_flash(std::integral_constant<int, 6>{});
        } else if (use_gqa_wmma && rows <= 8) {
            launch_flash(std::integral_constant<int, 8>{});
        } else if (use_gqa_wmma) {
#if defined(__HIPCC__)
            // RDNA4: 8 waves/CTA (256 threads) avoids the 16-wave VGPR spill cliff and halves smem_p LDS
            // while remaining 100% bitwise identical to TILE_Q=1.
            launch_flash(std::integral_constant<int, 8>{});
#else
            launch_flash(std::integral_constant<int, 16>{});
#endif
        } else {
            launch_flash(std::integral_constant<int, 6>{});
        }
        check(hipGetLastError());
        bool lora_fused = false;
        if (splits > 1) {
            uint32_t* xh_out = nullptr;
            float* xsum_out = nullptr;
            const float* red_lora_a = nullptr;
            uint32_t red_lora_rank = 0u;
            float* red_tile_lora = nullptr;
            uint32_t* red_lora_done = nullptr;
            float* red_lora_t = nullptr;
            const size_t n_blks = size_t((heads + 3) / 4);
#if defined(__HIPCC__)
            const size_t attn_cols = size_t(heads) * 128;
            if (rows == 1 && d.rdna4 && d.q4k_fast_vec1 && d.q8_stage &&
                d.q8_stage_bytes >= Q4K_STAGE_PARTS_OFF && attn_cols <= 32768) {
                uint8_t* stage_bytes = reinterpret_cast<uint8_t*>(d.q8_stage);
                xh_out = reinterpret_cast<uint32_t*>(stage_bytes);
                xsum_out = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_XSUM_OFF);
            }
            if (lora_a && lora_rank > 0 && lora_rank <= 8 && lora_t_out && rows <= 16 && n_blks <= 32 &&
                d.rdna4 && d.q8_stage && d.q8_stage_bytes >= Q4K_STAGE_PARTS_OFF &&
                d.q4k_tile_done && d.q4k_tile_done_count >= 16 &&
                (reinterpret_cast<uintptr_t>(lora_a) & 15u) == 0u) {
                const size_t need_floats = size_t(rows) * size_t(lora_rank) * n_blks;
                const size_t cap_floats = (d.q8_stage_bytes - Q4K_STAGE_PARTS_OFF) / sizeof(float);
                if (need_floats <= cap_floats) {
                    op_span(d, lora_a, size_t(checked_product({lora_rank, uint64_t(attn_cols)})) * 4, "muse_gqa_attention lora_a");
                    op_span(d, lora_t_out, size_t(checked_product({rows, lora_rank})) * 4, "muse_gqa_attention lora_t_out");
                    red_lora_a = lora_a;
                    red_lora_rank = uint32_t(lora_rank);
                    red_tile_lora = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d.q8_stage) + Q4K_STAGE_PARTS_OFF);
                    red_lora_done = d.q4k_tile_done + (d.q4k_tile_done_count - 16);
                    red_lora_t = lora_t_out;
                    lora_fused = true;
                }
            }
#endif
            const dim3 rgrid(checked_dim(n_blks), checked_dim(rows));
            muse_gqa_reduce_kernel<<<rgrid, 128, 0, d.stream>>>(
                partial_out, partial_ml, positions, rope_positions, size_t(window), gate, size_t(rows), size_t(heads), splits, out,
                xh_out, xsum_out, red_lora_a, red_lora_rank, red_tile_lora, red_lora_done, red_lora_t);
            check(hipGetLastError());
            if (xh_out) {
                d.q4k_prepacked_input = out;
                d.q4k_prepacked_cols = size_t(heads) * 128;
                d.q4k_prepacked_slot = 0;
                d.q4k_prepacked_is_q8 = false;
            }
        }
        if (lora_a && lora_rank > 0 && lora_t_out && !lora_fused) {
            return sd_op_muse_lora_proj_a(handle, out, 0, rows, heads * head_dim, lora_a, lora_rank, lora_t_out);
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_gqa_attention(void* handle, const float* q, const void* k_cache, const void* v_cache,
                             uint64_t cache_rows, const int32_t* positions, uint64_t window,
                             const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                             uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                             float* out) {
    return muse_gqa_attention_impl(handle, q, k_cache, v_cache, cache_rows, positions, nullptr, nullptr, -1, window, gate,
                                   rows, heads, kv_heads, head_dim, scale, kv_q8, scratch, scratch_bytes, out);
}

int sd_op_muse_gqa_attention_lora(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                  uint64_t cache_rows, const int32_t* positions, uint64_t window,
                                  const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                  uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                  float* out, const float* lora_a, uint64_t lora_rank, float* lora_t_out) {
    return muse_gqa_attention_impl(handle, q, k_cache, v_cache, cache_rows, positions, nullptr, nullptr, -1, window, gate,
                                   rows, heads, kv_heads, head_dim, scale, kv_q8, scratch, scratch_bytes, out,
                                   lora_a, lora_rank, lora_t_out);
}

int sd_op_muse_gqa_attention_tree(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                  uint64_t cache_rows, const int32_t* positions, const int32_t* rope_positions,
                                  const uint8_t* tree_ancestors, uint64_t window,
                                  const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                  uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                  float* out) {
    return muse_gqa_attention_impl(handle, q, k_cache, v_cache, cache_rows, positions, rope_positions, tree_ancestors, -1, window, gate,
                                   rows, heads, kv_heads, head_dim, scale, kv_q8, scratch, scratch_bytes, out);
}

int sd_op_muse_gqa_attention_tree_lora(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                       uint64_t cache_rows, const int32_t* positions, const int32_t* rope_positions,
                                       const uint8_t* tree_ancestors, uint64_t window,
                                       const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                       uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                       float* out, const float* lora_a, uint64_t lora_rank, float* lora_t_out) {
    return muse_gqa_attention_impl(handle, q, k_cache, v_cache, cache_rows, positions, rope_positions, tree_ancestors, -1, window, gate,
                                   rows, heads, kv_heads, head_dim, scale, kv_q8, scratch, scratch_bytes, out,
                                   lora_a, lora_rank, lora_t_out);
}

int sd_op_muse_gqa_attention_prefill(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                     uint64_t cache_rows, const int32_t* positions, uint64_t pos0, uint64_t window,
                                     const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                     uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                     float* out) {
    return muse_gqa_attention_impl(handle, q, k_cache, v_cache, cache_rows, positions, nullptr, nullptr, int64_t(pos0), window, gate,
                                   rows, heads, kv_heads, head_dim, scale, kv_q8, scratch, scratch_bytes, out);
}

int sd_op_muse_gqa_attention_paged(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                   uint64_t cache_rows, const int32_t* positions, const int32_t* rope_positions,
                                   const uint8_t* tree_ancestors, int64_t pos0_hint, uint64_t window,
                                   const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                   uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                   float* out, const int32_t* page_table, uint64_t page_table_len, uint64_t page_size,
                                   const float* lora_a, uint64_t lora_rank, float* lora_t_out) {
    return muse_gqa_attention_impl(handle, q, k_cache, v_cache, cache_rows, positions, rope_positions, tree_ancestors,
                                   pos0_hint, window, gate, rows, heads, kv_heads, head_dim, scale, kv_q8,
                                   scratch, scratch_bytes, out, lora_a, lora_rank, lora_t_out,
                                   page_table, page_table_len, page_size);
}

int sd_op_muse_logit_softcap(void* handle, float* logits, uint64_t count, float scale, float softcap) {
    try {
        auto& d = device(handle);
        if (!count) return 0;
        op_span(d, logits, checked_floats({count}), "muse_logit_softcap logits");
        muse_logit_softcap_kernel<<<checked_blocks((size_t(count) + 3) / 4), 256, 0, d.stream>>>(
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
        const bool vec4 = (width & 3u) == 0 && (group_size & 3u) == 0 &&
                          (uintptr_t(x) & 15u) == 0 && (uintptr_t(base_kernel) & 15u) == 0 &&
                          (uintptr_t(out) & 15u) == 0;
        const dim3 grid(checked_blocks(vec4 ? size_t(width >> 2) : size_t(width)), checked_dim(rows));
        muse_dflash_conv_kernel<<<grid, 256, 0, d.stream>>>(
            x, dyn, base_kernel, size_t(rows), size_t(width), size_t(group_size),
            stage, accumulate, out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dflash_conv_part(void* handle, int channel, const float* x_part, const float* dyn,
                                const float* base_kernel, uint64_t rows, uint64_t width,
                                uint64_t group_size, int stage, int accumulate, float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        if (!group_size || width % group_size != 0 || (stage != 0 && stage != 1))
            throw std::runtime_error("muse_dflash_conv_part: invalid shape or stage");
        const PartRead link = part_read(d, channel);
        if (rows * width > link.capacity) throw std::runtime_error("muse_dflash_conv_part: exceeds part link capacity");
        const uint64_t groups = width / group_size;
        op_span(d, x_part, checked_floats({rows, width}), "muse_dflash_conv_part x_part");
        op_span(d, dyn, checked_floats({rows, uint64_t(4), groups}), "muse_dflash_conv_part dyn");
        op_span(d, base_kernel, checked_floats({uint64_t(4), width}), "muse_dflash_conv_part base_kernel");
        op_span(d, out, checked_floats({rows, width}), "muse_dflash_conv_part out");
        muse_dflash_conv_part_kernel<<<checked_dim(rows), 256, 0, d.stream>>>(
            x_part, link, dyn, base_kernel, size_t(rows), size_t(width), size_t(group_size),
            stage, accumulate, out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dflash_conv_norm(void* handle, const float* x, const float* dyn, const float* base_kernel,
                                uint64_t rows, uint64_t width, uint64_t group_size,
                                int stage, int accumulate, float* out,
                                const float* norm_weight, float eps, float* normed) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        if (!group_size || width % group_size != 0 || (stage != 0 && stage != 1))
            throw std::runtime_error("muse_dflash_conv_norm: invalid shape or stage");
        const uint64_t groups = width / group_size;
        op_span(d, x, checked_floats({rows, width}), "muse_dflash_conv_norm x");
        op_span(d, dyn, checked_floats({rows, uint64_t(4), groups}), "muse_dflash_conv_norm dyn");
        op_span(d, base_kernel, checked_floats({uint64_t(4), width}), "muse_dflash_conv_norm base_kernel");
        op_span(d, out, checked_floats({rows, width}), "muse_dflash_conv_norm out");
        op_span(d, norm_weight, checked_floats({width}), "muse_dflash_conv_norm norm_weight");
        op_span(d, normed, checked_floats({rows, width}), "muse_dflash_conv_norm normed");
        const PartRead empty{};
        muse_dflash_conv_norm_kernel<false><<<checked_dim(rows), 256, 0, d.stream>>>(
            x, empty, dyn, base_kernel, size_t(rows), size_t(width), size_t(group_size),
            stage, accumulate, out, norm_weight, eps, normed);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dflash_conv_part_norm(void* handle, int channel, const float* x_part, const float* dyn,
                                     const float* base_kernel, uint64_t rows, uint64_t width,
                                     uint64_t group_size, int stage, int accumulate, float* out,
                                     const float* norm_weight, float eps, float* normed) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        if (!group_size || width % group_size != 0 || (stage != 0 && stage != 1))
            throw std::runtime_error("muse_dflash_conv_part_norm: invalid shape or stage");
        const PartRead link = part_read(d, channel);
        if (rows * width > link.capacity) throw std::runtime_error("muse_dflash_conv_part_norm: exceeds part link capacity");
        const uint64_t groups = width / group_size;
        op_span(d, x_part, checked_floats({rows, width}), "muse_dflash_conv_part_norm x_part");
        op_span(d, dyn, checked_floats({rows, uint64_t(4), groups}), "muse_dflash_conv_part_norm dyn");
        op_span(d, base_kernel, checked_floats({uint64_t(4), width}), "muse_dflash_conv_part_norm base_kernel");
        op_span(d, out, checked_floats({rows, width}), "muse_dflash_conv_part_norm out");
        op_span(d, norm_weight, checked_floats({width}), "muse_dflash_conv_part_norm norm_weight");
        op_span(d, normed, checked_floats({rows, width}), "muse_dflash_conv_part_norm normed");
        muse_dflash_conv_norm_kernel<true><<<checked_dim(rows), 256, 0, d.stream>>>(
            x_part, link, dyn, base_kernel, size_t(rows), size_t(width), size_t(group_size),
            stage, accumulate, out, norm_weight, eps, normed);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_post_add_pre_norm_part(void* handle, int channel, const float* sub_part,
                                      const float* post_w, float post_eps, float* x,
                                      const float* pre_w, float pre_eps, float* out_normed,
                                      uint64_t rows, uint64_t width) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        const PartRead link = part_read(d, channel);
        if (rows * width > link.capacity) throw std::runtime_error("muse_post_add_pre_norm_part: exceeds part link capacity");
        op_span(d, sub_part, checked_floats({rows, width}), "muse_post_add_pre_norm_part sub_part");
        op_span(d, post_w, checked_floats({width}), "muse_post_add_pre_norm_part post_w");
        op_span(d, x, checked_floats({rows, width}), "muse_post_add_pre_norm_part x");
        if (pre_w && out_normed) {
            op_span(d, pre_w, checked_floats({width}), "muse_post_add_pre_norm_part pre_w");
            op_span(d, out_normed, checked_floats({rows, width}), "muse_post_add_pre_norm_part out_normed");
        }
        uint32_t* xh_out = nullptr;
        float* xsum_out = nullptr;
#if defined(__HIPCC__)
        if (rows == 1 && pre_w && out_normed && d.rdna4 && d.q4k_fast_vec1 && d.q8_stage &&
            d.q8_stage_bytes >= Q4K_STAGE_PARTS_OFF && (width & 31u) == 0 && width <= 8192) {
            uint8_t* stage_bytes = reinterpret_cast<uint8_t*>(d.q8_stage);
            xh_out = reinterpret_cast<uint32_t*>(stage_bytes);
            xsum_out = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_XSUM_OFF);
        }
#endif
        muse_post_add_pre_norm_part_kernel<<<checked_dim(rows), 256, 0, d.stream>>>(
            sub_part, link, post_w, post_eps, x, pre_w, pre_eps, out_normed, size_t(rows), size_t(width),
            xh_out, xsum_out);
        check(hipGetLastError());
        if (xh_out) {
            d.q4k_prepacked_input = out_normed;
            d.q4k_prepacked_cols = size_t(width);
            d.q4k_prepacked_slot = 0;
            d.q4k_prepacked_is_q8 = false;
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dflash_qk_norm_rope_kv(void* handle, float* q, float* k, const float* v,
                                      const float* q_norm_w, const float* k_norm_w,
                                      const int32_t* positions, const float* rope_freqs,
                                      uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                      float eps, void* k_ring, void* v_ring, uint64_t window) {
    try {
        auto& d = device(handle);
        if (!rows || (!q_heads && !kv_heads)) return 0;
        if (head_dim != 128) throw std::runtime_error("muse_dflash_qk_norm_rope_kv requires head_dim == 128");
        if (q_heads > 0) {
            op_span(d, q, checked_floats({rows, q_heads, head_dim}), "muse_dflash_qk_norm_rope_kv q");
            op_span(d, q_norm_w, checked_floats({head_dim}), "muse_dflash_qk_norm_rope_kv q_norm_w");
        }
        if (kv_heads > 0) {
            op_span(d, k, checked_floats({rows, kv_heads, head_dim}), "muse_dflash_qk_norm_rope_kv k");
            op_span(d, k_norm_w, checked_floats({head_dim}), "muse_dflash_qk_norm_rope_kv k_norm_w");
        }
        op_span(d, positions, checked_floats({rows}), "muse_dflash_qk_norm_rope_kv positions");
        op_span(d, rope_freqs, checked_floats({head_dim / 2}), "muse_dflash_qk_norm_rope_kv rope_freqs");
        if (k_ring || v_ring) {
            if (!k_ring || !v_ring || !v || !window)
                throw std::runtime_error("muse_dflash_qk_norm_rope_kv: ring mode requires v, k_ring, v_ring, and window > 0");
            op_span(d, v, checked_floats({rows, kv_heads, head_dim}), "muse_dflash_qk_norm_rope_kv v");
            const uint64_t ring_bytes = checked_product({window, kv_heads, head_dim, uint64_t(2)});
            op_span(d, k_ring, ring_bytes, "muse_dflash_qk_norm_rope_kv k_ring");
            op_span(d, v_ring, ring_bytes, "muse_dflash_qk_norm_rope_kv v_ring");
        }
        const dim3 grid(checked_dim(q_heads + kv_heads), checked_dim(rows));
        muse_dflash_qk_norm_rope_kv_kernel<<<grid, 128, 0, d.stream>>>(
            q, k, v, q_norm_w, k_norm_w, positions, rope_freqs,
            size_t(rows), size_t(q_heads), size_t(kv_heads), eps,
            static_cast<__half*>(k_ring), static_cast<__half*>(v_ring), size_t(window));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_dflash_attn(void* handle, const float* q, const float* k_block, const float* v_block,
                           const void* k_ring, const void* v_ring, const uint64_t* params,
                           uint64_t window, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                           uint64_t head_dim, float scale, int causal,
                           float* scratch, uint64_t scratch_bytes, float* out) {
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
        const bool use_dflash_wmma = !causal && rows <= 16 &&
#if defined(__HIPCC__)
            d.rdna4;
#else
            d.mma_f16;
#endif
        if (use_dflash_wmma) {
            size_t splits = 1;
            const uint64_t split4_need = checked_product({heads, uint64_t(4), rows, uint64_t(130), uint64_t(4)});
            if (scratch && scratch_bytes >= split4_need) {
                splits = 4;
                op_span(d, scratch, size_t(split4_need), "muse_dflash_attn scratch");
            }
            float* partial_out = (splits > 1) ? scratch : nullptr;
            float* partial_ml = (splits > 1) ? (scratch + size_t(heads) * splits * size_t(rows) * 128) : nullptr;
            const dim3 wgrid(unsigned(splits), checked_dim(heads));
            muse_dflash_attn_wmma_kernel<<<wgrid, 128, 0, d.stream>>>(
                q, k_block, v_block,
                static_cast<const __half*>(k_ring), static_cast<const __half*>(v_ring),
                params, size_t(window), size_t(rows), size_t(heads), size_t(kv_heads),
                size_t(q_per_kv), scale, splits, partial_out, partial_ml, out);
            check(hipGetLastError());
            if (splits > 1) {
                const dim3 rgrid(checked_dim(heads), checked_dim(rows));
                muse_dflash_attn_reduce_kernel<<<rgrid, 128, 0, d.stream>>>(
                    partial_out, partial_ml, size_t(rows), size_t(heads), splits, out);
                check(hipGetLastError());
            }
            return 0;
        }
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

int sd_op_muse_topk_rows_z_softcap(void* handle, const float* logits, uint64_t rows, uint64_t cols,
                                   uint64_t k, uint32_t col_offset, float inv_temp,
                                   float logit_scale, float softcap,
                                   float* scratch, uint64_t scratch_bytes,
                                   float* out_vals, uint32_t* out_ids, float* out_z) {
    try {
        auto& d = device(handle);
        if (!rows || !cols || !k) return 0;
        if (k > 64) throw std::runtime_error("muse_topk_rows supports k <= 64");
        const bool want_z = out_z != nullptr && inv_temp > 0.0f;
        const bool has_softcap = (logit_scale != 1.0f) || (softcap > 0.0f);
        const uint64_t extra_per_tile = want_z ? 8 : 0;
        uint64_t tiles = uint64_t(MUSE_TOPK_TILES);
        if (k == 1 && !want_z && scratch_bytes >= rows * 64 * 8) {
            tiles = 64;
        } else if (k <= 32 && scratch_bytes >= rows * 32 * (k * 8 + extra_per_tile)) {
            tiles = 32;
        }
        const uint64_t n_tmp = rows * tiles * k;
        const uint64_t z_tmp = want_z ? (rows * tiles) : 0;
        const uint64_t need_bytes = n_tmp * 8 + z_tmp * 8;
        if (scratch_bytes < need_bytes) throw std::runtime_error("muse_topk_rows scratch too small");
        op_span(d, logits, checked_floats({rows, cols}), "muse_topk_rows logits");
        op_span(d, scratch, size_t(need_bytes), "muse_topk_rows scratch");
        op_span(d, out_vals, checked_floats({rows, k}), "muse_topk_rows out_vals");
        op_span(d, out_ids, checked_floats({rows, k}), "muse_topk_rows out_ids");
        if (want_z) op_span(d, out_z, checked_floats({rows}), "muse_topk_rows out_z");
        float* tmp_vals = scratch;
        uint32_t* tmp_ids = reinterpret_cast<uint32_t*>(scratch + n_tmp);
        float* tmp_m = want_z ? (scratch + 2 * n_tmp) : nullptr;
        float* tmp_s = want_z ? (tmp_m + z_tmp) : nullptr;
        if (k == 1 && !want_z && (!has_softcap || logit_scale > 0.0f)) {
            const dim3 g1(unsigned(tiles), checked_dim(rows));
            muse_argmax_stage1_kernel<<<g1, 256, 0, d.stream>>>(
                logits, size_t(rows), size_t(cols), size_t(tiles), col_offset, tmp_vals, tmp_ids);
            check(hipGetLastError());
            muse_argmax_stage2_kernel<<<checked_dim(rows), 64, 0, d.stream>>>(
                tmp_vals, tmp_ids, size_t(rows), size_t(tiles), logit_scale, softcap, out_vals, out_ids);
        } else {
            const dim3 g1(unsigned(tiles), checked_dim(rows));
            if (has_softcap) {
                muse_topk_stage1_kernel<true><<<g1, 256, 0, d.stream>>>(
                    logits, size_t(rows), size_t(cols), size_t(tiles), size_t(k), col_offset,
                    want_z ? inv_temp : 0.0f, logit_scale, softcap, tmp_vals, tmp_ids, tmp_m, tmp_s);
            } else {
                muse_topk_stage1_kernel<false><<<g1, 256, 0, d.stream>>>(
                    logits, size_t(rows), size_t(cols), size_t(tiles), size_t(k), col_offset,
                    want_z ? inv_temp : 0.0f, 1.0f, 0.0f, tmp_vals, tmp_ids, tmp_m, tmp_s);
            }
            check(hipGetLastError());
            muse_topk_stage2_kernel<<<checked_dim(rows), 256, 0, d.stream>>>(
                tmp_vals, tmp_ids, tmp_m, tmp_s, size_t(rows), size_t(tiles), size_t(k),
                want_z ? inv_temp : 0.0f, out_vals, out_ids, want_z ? out_z : nullptr);
        }
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_topk_rows_z(void* handle, const float* logits, uint64_t rows, uint64_t cols,
                           uint64_t k, uint32_t col_offset, float inv_temp,
                           float* scratch, uint64_t scratch_bytes,
                           float* out_vals, uint32_t* out_ids, float* out_z) {
    return sd_op_muse_topk_rows_z_softcap(handle, logits, rows, cols, k, col_offset, inv_temp,
                                          1.0f, 0.0f, scratch, scratch_bytes, out_vals, out_ids, out_z);
}

int sd_op_muse_topk_rows(void* handle, const float* logits, uint64_t rows, uint64_t cols,
                         uint64_t k, uint32_t col_offset, float* scratch, uint64_t scratch_bytes,
                         float* out_vals, uint32_t* out_ids) {
    return sd_op_muse_topk_rows_z(handle, logits, rows, cols, k, col_offset, 0.0f,
                                  scratch, scratch_bytes, out_vals, out_ids, nullptr);
}

#if defined(__HIPCC__)
static bool muse_is_expansion_cached(const Device& d, const void* weights, uint64_t rows, uint64_t cols, int kind) {
    if (!d.expansions || d.gemm_checks) return false;
    for (const auto& kept : d.expanded_weights) {
        if (kept.data == weights && kept.rows == rows && kept.cols == cols && kept.kind == kind) {
            return true;
        }
    }
    return false;
}
#endif

int sd_op_muse_wmma_linears(void* handle, const sd_linear* items, uint64_t count,
                            uint64_t steps, uint64_t input_stride, uint64_t output_stride,
                            float* scratch, uint64_t scratch_bytes) {
    try {
        auto& d = device(handle);
        if (!count || !steps) return 0;
        if (!items) throw std::runtime_error("muse_wmma_linears null items");
        if (d.half_gemm && steps > 16 &&
            muse_prefill_q8_wmma_try(d, items, count, steps, input_stride, output_stride, scratch, scratch_bytes)) {
            return 0;
        }
        // On RDNA4, small incremental prefill batches (17..64 tokens, e.g. agent tool outputs)
        // are 100% memory-bandwidth bound: chunking quantized weights in 16-row direct WMMA passes
        // reads 1.1..2.3 B/param instead of 4.6 B/param for FP16 expansion + BLAS (while keeping
        // already-cached FP16 expansions on BLAS for steps > 32).
#if defined(__HIPCC__)
        const bool chunked_small_prefill = d.rdna4 && d.half_gemm && steps > 16 && steps <= 64;
        bool can_wmma = d.half_gemm && (steps <= 16 || chunked_small_prefill) && count <= 4 &&
                        (steps == 1 || (input_stride && (input_stride % 4) == 0)) &&
                        (reinterpret_cast<uintptr_t>(items[0].input) % 16) == 0 && d.rdna4;
#else
        constexpr bool chunked_small_prefill = false;
        bool can_wmma = d.half_gemm && steps <= 16 && count <= 4 &&
                        (steps == 1 || (input_stride && (input_stride % 4) == 0)) &&
                        (reinterpret_cast<uintptr_t>(items[0].input) % 16) == 0 && d.mma_f16;
#endif
        const float* shared_in = items[0].input;
        const uint64_t shared_cols = items[0].cols;
        if (can_wmma) {
            for (uint64_t i = 0; i < count; ++i) {
                const sd_linear& it = items[i];
                if (!it.rows || !it.cols || it.first_row != 0 || it.input != shared_in ||
                    it.cols != shared_cols || !dense_q_wmma_supported_kind(it.kind) ||
                    (it.cols % dense_q_wmma_col_align(it.kind)) != 0) {
                    can_wmma = false;
                    break;
                }
#if defined(__HIPCC__)
                if (chunked_small_prefill && it.kind == 1 && !d.muse_q8_soa) {
                    can_wmma = false;
                    break;
                }
                if (chunked_small_prefill && steps > 32 && it.kind != 1 &&
                    muse_is_expansion_cached(d, it.weights, it.rows, it.cols, it.kind)) {
                    can_wmma = false;
                    break;
                }
#endif
            }
        }
        if (!can_wmma) {
            return sd_op_linears(handle, items, count, steps, input_stride, output_stride, scratch, scratch_bytes);
        }
        const size_t in_stride = steps > 1 ? size_t(input_stride) : size_t(shared_cols);
        op_span(d, shared_in,
                steps == 1 ? checked_floats({shared_cols})
                           : checked_sum({checked_floats({steps - 1, input_stride}), checked_floats({shared_cols})}),
                "muse_wmma_linears input");
        for (uint64_t i = 0; i < count; ++i) {
            const sd_linear& it = items[i];
            const size_t rb = matrix_row_bytes(it.kind, it.cols);
            const uint64_t out_s = output_stride ? output_stride : it.rows;
            op_span(d, it.weights, checked_product({it.rows, uint64_t(rb)}), "muse_wmma_linears weights");
            op_span(d, it.output,
                    steps == 1 ? checked_floats({it.rows})
                               : checked_sum({checked_floats({steps - 1, out_s}), checked_floats({it.rows})}),
                    "muse_wmma_linears output");
        }
        bool done[4] = {};
        for (uint64_t i = 0; i < count; ++i) {
            if (done[i]) continue;
            DenseWmmaList grp{};
            const int kind = items[i].kind;
            for (uint64_t j = i; j < count; ++j) {
                if (!done[j] && items[j].kind == kind) {
                    const sd_linear& it = items[j];
                    const size_t rb = matrix_row_bytes(it.kind, it.cols);
                    const size_t out_s = output_stride ? size_t(output_stride) : size_t(it.rows);
                    grp.items[grp.count++] = {
                        static_cast<const uint8_t*>(it.weights),
                        rb,
                        size_t(it.rows),
                        it.output,
                        out_s,
                        0,
                        0,
                    };
                    done[j] = true;
                }
            }
#if defined(__HIPCC__)
            if (steps <= 64) {
                if (!launch_dense_q_wmma_group(d, kind, grp, size_t(shared_cols),
                                               shared_in, in_stride, size_t(steps), nullptr)) {
                    return sd_op_linears(handle, items, count, steps, input_stride, output_stride, scratch, scratch_bytes);
                }
            } else
#endif
            for (size_t off = 0; off < size_t(steps); off += 16) {
                const size_t chunk = std::min<size_t>(16, size_t(steps) - off);
                DenseWmmaList sub = grp;
                if (off > 0) {
                    for (int k = 0; k < sub.count; ++k) {
                        sub.items[k].output += off * sub.items[k].output_stride;
                    }
                }
                if (!launch_dense_q_wmma_group(d, kind, sub, size_t(shared_cols),
                                               shared_in + off * in_stride, in_stride, chunk, nullptr)) {
                    return sd_op_linears(handle, items, count, steps, input_stride, output_stride, scratch, scratch_bytes);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_wmma_linear_send(void* handle, int channel, const void* weights, int kind,
                                uint64_t rows, uint64_t cols, const float* input,
                                uint64_t steps, float* output) {
    try {
        auto& d = device(handle);
        if (!rows || !cols || !steps) return 0;
        bool can_wmma = d.half_gemm && steps <= 64 && dense_q_wmma_supported_kind(kind) &&
                        (cols % dense_q_wmma_col_align(kind)) == 0 && (cols % 4) == 0 &&
                        (reinterpret_cast<uintptr_t>(input) % 16) == 0;
#if defined(__HIPCC__)
        can_wmma &= d.rdna4;
#else
        can_wmma &= d.mma_f16 && steps <= 16;
#endif
        auto fallback_send = [&]() -> int {
            if (steps <= 16) {
                return sd_op_linear_send(handle, channel, weights, kind, rows, cols, input, steps, output);
            }
            const LinkTail ft = part_send_tail(d, channel);
            if (rows > ft.capacity / steps) throw std::runtime_error("muse_wmma_linear_send exceeds part link capacity");
            // `gemv_verify_vectors = 6` is the universal zero-scratch GEMV row limit across all
            // non-RDNA4 GPUs and non-q8_wide kinds (F16/BF16, see ops_abi.hpp:146-169). Note that
            // kind 12 (Q4_K) SoA buffers require scratch on GEMV and are handled by the RDNA4 WMMA
            // path above or routed by the caller to scratch-backed `linear_opt` + `part_send`.
            for (uint64_t off = 0; off < steps; off += 6) {
                const uint64_t chunk = std::min<uint64_t>(6, steps - off);
                int rc = sd_op_linear(handle, weights, kind, rows, cols, 0,
                                      input + off * cols, cols, chunk,
                                      output + off * rows, rows, nullptr, 0);
                if (rc != 0) return rc;
            }
            return sd_op_part_send(handle, channel, output, steps, rows, 0, rows);
        };
        if (!can_wmma) {
            return fallback_send();
        }
        const LinkTail tail = part_send_tail(d, channel);
        if (rows > tail.capacity / steps) throw std::runtime_error("muse_wmma_linear_send exceeds part link capacity");
        const size_t rb = matrix_row_bytes(kind, cols);
        op_span(d, weights, checked_product({rows, uint64_t(rb)}), "muse_wmma_linear_send weights");
        op_span(d, input, checked_floats({steps, cols}), "muse_wmma_linear_send input");
        op_span(d, output, checked_floats({steps, rows}), "muse_wmma_linear_send output");
        DenseWmmaList grp{};
        grp.count = 1;
        grp.items[0] = {static_cast<const uint8_t*>(weights), rb, size_t(rows), output, size_t(rows), 0, 0};
        if (!launch_dense_q_wmma_group(d, kind, grp, size_t(cols), input, size_t(cols), size_t(steps), &tail)) {
            return fallback_send();
        }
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
    q_out[out_at]     = float_to_half_sat((qa * c - qb * s) * q_scale);
    q_out[out_at + 1] = float_to_half_sat((qb * c + qa * s) * q_scale);

    const float ka = k[in_at] + bk[in_col];
    const float kb = k[in_at + 1] + bk[in_col + 1];
    k_out[out_at]     = float_to_half_sat(ka * c - kb * s);
    k_out[out_at + 1] = float_to_half_sat(kb * c + ka * s);

    v_out[out_at]     = float_to_half_sat(v[in_at] + bv[in_col]);
    v_out[out_at + 1] = float_to_half_sat(v[in_at + 1] + bv[in_col + 1]);
}

namespace {
#include "vision_common.hpp"
} // namespace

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

        if (!win_offsets || !win_lens) throw std::runtime_error("muse_vision_attn null window arrays");
        for (uint64_t w = 0; w < n_windows; ++w) {
            const size_t off = size_t(win_offsets[w]);
            const size_t len = size_t(win_lens[w]);
            if (len == 0 || off > size_t(rows) || len > size_t(rows) - off) throw std::runtime_error("muse_vision_attn invalid window");
            sd_vision_attn_window(
                d, qh, kh, vh, head_stride, off, len, off, len, off,
                size_t(heads), size_t(head_dim), scratch, size_t(scratch_bytes), out, "muse_vision_attn");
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

int sd_op_muse_kv_transfer_batch(void* handle, const void* const* dev_ptrs, void* const* host_ptrs,
                                 const uint64_t* bytes, uint64_t count, int to_host, int sync) {
    try {
        auto& d = device(handle);
        if (count > 0 && !bytes) throw std::runtime_error("muse_kv_transfer_batch: null bytes");
        for (uint64_t i = 0; i < count; ++i) {
            const size_t nbytes = size_t(bytes[i]);
            if (nbytes == 0) continue;
            if (!dev_ptrs || !dev_ptrs[i] || !host_ptrs || !host_ptrs[i]) {
                throw std::runtime_error("muse_kv_transfer_batch: null pointer");
            }
            op_span(d, dev_ptrs[i], nbytes, to_host ? "muse_kv_snapshot" : "muse_kv_restore");
            if (to_host) {
                check(hipMemcpyAsync(host_ptrs[i], dev_ptrs[i], nbytes, hipMemcpyDeviceToHost, d.stream));
            } else {
                check(hipMemcpyAsync(const_cast<void*>(dev_ptrs[i]), host_ptrs[i], nbytes, hipMemcpyHostToDevice, d.stream));
            }
        }
        if (sync) {
            check(hipStreamSynchronize(d.stream));
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"

namespace sdgpu {
namespace {

// Stage 1: t_out[row, k] = dot(A[k, :], x[row, :]) with one 256-thread block per (k, row).
// Uses float4 / 4x-FP16 vectorized loads and warp/wave shuffle reduction (bit-exact across batch sizes).
template <typename In>
__global__ void __launch_bounds__(256) muse_lora_proj_a_kernel(
    const In* __restrict__ x,
    size_t cols,
    const float* __restrict__ a,
    uint32_t rank,
    float* __restrict__ t_out) {
    SD_KERNEL_ACQUIRE;
    const uint32_t k = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;

    const In* xr = x + row * cols;
    const float* ak = a + size_t(k) * cols;
    float sum = 0.0f;

    if constexpr (std::is_same_v<In, float>) {
        if ((cols & 3u) == 0 && (uintptr_t(xr) & 15u) == 0 && (uintptr_t(ak) & 15u) == 0) {
            const size_t c4 = cols >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            const float4* a4 = reinterpret_cast<const float4*>(ak);
            for (size_t c = tid; c < c4; c += 256) {
                const float4 xv = x4[c];
                const float4 av = a4[c];
                sum = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, sum))));
            }
        } else {
            for (size_t c = tid; c < cols; c += 256) {
                sum = fmaf(ak[c], xr[c], sum);
            }
        }
    } else {
        if ((cols & 3u) == 0 && (uintptr_t(xr) & 7u) == 0 && (uintptr_t(ak) & 15u) == 0) {
            const size_t c4 = cols >> 2;
            const uint2* x4 = reinterpret_cast<const uint2*>(xr);
            const float4* a4 = reinterpret_cast<const float4*>(ak);
            for (size_t c = tid; c < c4; c += 256) {
                const uint2 raw = x4[c];
                __half2 h0, h1;
                std::memcpy(&h0, &raw.x, 4);
                std::memcpy(&h1, &raw.y, 4);
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float4 av = a4[c];
                sum = fmaf(av.x, f0.x, fmaf(av.y, f0.y, fmaf(av.z, f1.x, fmaf(av.w, f1.y, sum))));
            }
        } else {
            for (size_t c = tid; c < cols; c += 256) {
                sum = fmaf(ak[c], __half2float(xr[c]), sum);
            }
        }
    }

    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? ws[lane] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total += __shfl_xor(total, off, 32);
        if (lane == 0) t_out[row * size_t(rank) + size_t(k)] = total;
    }
}

// Fused SwiGLU + LoRA A projection for ffn_down (rank <= 8, cols % 4 == 0):
// writes hidden = silu(gate) * up and simultaneously accumulates t_out[row, k] = dot(A[k, :], hidden[row, :]).
__global__ void __launch_bounds__(512) muse_swiglu_lora_a_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    size_t cols,
    const float* __restrict__ a,
    uint32_t rank,
    float* __restrict__ hidden_out,
    float* __restrict__ t_out) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;

    const size_t c4 = cols >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(gate + row * cols);
    const float4* u4 = reinterpret_cast<const float4*>(up + row * cols);
    float4* h4 = reinterpret_cast<float4*>(hidden_out + row * cols);
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const auto silu = [](float v) { return v / (1.0f + expf(-v)); };

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t c = tid; c < c4; c += 512) {
        const float4 gv = g4[c];
        const float4 uv = u4[c];
        const float4 hv = make_float4(
            silu(gv.x) * uv.x,
            silu(gv.y) * uv.y,
            silu(gv.z) * uv.z,
            silu(gv.w) * uv.w);
        h4[c] = hv;
        if (rank == 1u) {
            const float4 av = a4[c];
            acc[0] = fmaf(av.x, hv.x, fmaf(av.y, hv.y, fmaf(av.z, hv.z, fmaf(av.w, hv.w, acc[0]))));
        } else {
            for (uint32_t k = 0; k < rank; ++k) {
                const float4 av = a4[size_t(k) * c4 + c];
                acc[k] = fmaf(av.x, hv.x, fmaf(av.y, hv.y, fmaf(av.z, hv.z, fmaf(av.w, hv.w, acc[k]))));
            }
        }
    }

    __shared__ float ws[8][16];
    for (uint32_t k = 0; k < rank; ++k) {
        float s = acc[k];
        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) ws[k][warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        for (uint32_t k = 0; k < rank; ++k) {
            float total = (lane < 16) ? ws[k][lane] : 0.0f;
            #pragma unroll
            for (unsigned off = 8; off > 0; off >>= 1) total += __shfl_xor(total, off, 32);
            if (lane == 0) t_out[row * size_t(rank) + size_t(k)] = total;
        }
    }
}

// Stage 2: multi-block coalesced out[row, e] += sum_k B_t[k, e] * t[row, k], with optional fused PartLink send.
template <bool LINKED, bool VEC4>
__global__ void __launch_bounds__(128) muse_lora_add_b_kernel(
    const float* __restrict__ b,
    const float* __restrict__ t,
    uint32_t rank,
    size_t width,
    float* __restrict__ out,
    LinkTail tail) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.y;
    const float* tr = t + row * size_t(rank);
    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    if constexpr (VEC4) {
        const size_t w4 = width >> 2;
        const size_t e4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (e4 < w4) {
            float4* out4 = reinterpret_cast<float4*>(out + row * width);
            const float4* b4 = reinterpret_cast<const float4*>(b);
            float4 acc = out4[e4];
            if (rank == 1u) {
                const float t0 = tr[0];
                const float4 bv = b4[e4];
                acc.x = fmaf(bv.x, t0, acc.x);
                acc.y = fmaf(bv.y, t0, acc.y);
                acc.z = fmaf(bv.z, t0, acc.z);
                acc.w = fmaf(bv.w, t0, acc.w);
            } else {
                for (uint32_t k = 0; k < rank; ++k) {
                    const float tk = tr[k];
                    const float4 bv = b4[size_t(k) * w4 + e4];
                    acc.x = fmaf(bv.x, tk, acc.x);
                    acc.y = fmaf(bv.y, tk, acc.y);
                    acc.z = fmaf(bv.z, tk, acc.z);
                    acc.w = fmaf(bv.w, tk, acc.w);
                }
            }
            out4[e4] = acc;
            if constexpr (LINKED) {
                const size_t base = row * width + (e4 << 2);
                if ((uintptr_t(peer_slot + base) & 7u) == 0u) {
                    const uint64_t p0 = uint64_t(__float_as_uint(acc.x)) | (uint64_t(__float_as_uint(acc.y)) << 32);
                    const uint64_t p1 = uint64_t(__float_as_uint(acc.z)) | (uint64_t(__float_as_uint(acc.w)) << 32);
                    link_send64(peer_slot + base,     p0);
                    link_send64(peer_slot + base + 2, p1);
                } else {
                    link_send(peer_slot + base,     acc.x);
                    link_send(peer_slot + base + 1, acc.y);
                    link_send(peer_slot + base + 2, acc.z);
                    link_send(peer_slot + base + 3, acc.w);
                }
            }
        }
    } else {
        const size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (e < width) {
            float* outr = out + row * width;
            float acc = outr[e];
            for (uint32_t k = 0; k < rank; ++k) {
                acc = fmaf(b[size_t(k) * width + e], tr[k], acc);
            }
            outr[e] = acc;
            if constexpr (LINKED) link_send(peer_slot + row * width + e, acc);
        }
    }
    if constexpr (LINKED) link_tail(tail);
}

template <bool LINKED>
void launch_muse_lora_add_b(Device& d, const float* b, const float* t, uint64_t rows, uint64_t rank,
                            uint64_t width, float* out, const LinkTail* tail) {
    const LinkTail lt = tail ? *tail : LinkTail{};
    const bool vec4 = (width & 3u) == 0 && (uintptr_t(b) & 15u) == 0 && (uintptr_t(out) & 15u) == 0;
    if (vec4) {
        const uint64_t w4 = width >> 2;
        const dim3 grid(checked_dim((w4 + 63) / 64), checked_dim(rows));
        muse_lora_add_b_kernel<LINKED, true><<<grid, 64, 0, d.stream>>>(
            b, t, uint32_t(rank), size_t(width), out, lt);
    } else {
        const dim3 grid(checked_dim((width + 127) / 128), checked_dim(rows));
        muse_lora_add_b_kernel<LINKED, false><<<grid, 128, 0, d.stream>>>(
            b, t, uint32_t(rank), size_t(width), out, lt);
    }
}

__global__ void __launch_bounds__(256) muse_swiglu_half_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    size_t count,
    __half* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = i4 * 4;
    if (base >= count) return;
    const auto silu = [](float g) { return g / (1.0f + expf(-g)); };
    if (base + 4 <= count
        && (uintptr_t(gate + base) & 15u) == 0 && (uintptr_t(up + base) & 15u) == 0
        && (uintptr_t(out + base) & 7u) == 0) {
        const float4 gv = *reinterpret_cast<const float4*>(gate + base);
        const float4 uv = *reinterpret_cast<const float4*>(up + base);
        const __half2 h0 = floats_to_half2_rn_sat(silu(gv.x) * uv.x, silu(gv.y) * uv.y);
        const __half2 h1 = floats_to_half2_rn_sat(silu(gv.z) * uv.z, silu(gv.w) * uv.w);
        uint2 packed;
        std::memcpy(&packed.x, &h0, 4);
        std::memcpy(&packed.y, &h1, 4);
        *reinterpret_cast<uint2*>(out + base) = packed;
    } else {
        for (size_t j = base; j < count && j < base + 4; ++j) {
            out[j] = float_to_half_rn_sat(silu(gate[j]) * up[j]);
        }
    }
}

__global__ void __launch_bounds__(256) muse_f32_to_half_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count) {
    SD_KERNEL_ACQUIRE;
    const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = i4 * 4;
    if (base >= count) return;
    if (base + 4 <= count
        && (uintptr_t(src + base) & 15u) == 0 && (uintptr_t(dst + base) & 7u) == 0) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        const __half2 h0 = floats_to_half2_rn_sat(v.x, v.y);
        const __half2 h1 = floats_to_half2_rn_sat(v.z, v.w);
        uint2 packed;
        std::memcpy(&packed.x, &h0, 4);
        std::memcpy(&packed.y, &h1, 4);
        *reinterpret_cast<uint2*>(dst + base) = packed;
    } else {
        for (size_t j = base; j < count && j < base + 4; ++j) {
            dst[j] = float_to_half_rn_sat(src[j]);
        }
    }
}

__global__ void __launch_bounds__(256) muse_sum_two_halves_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    size_t count,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = i4 * 4;
    if (base >= count) return;
    if (base + 4 <= count
        && (uintptr_t(a + base) & 7u) == 0 && (uintptr_t(b + base) & 7u) == 0
        && (uintptr_t(out + base) & 15u) == 0) {
        const uint2 pa = *reinterpret_cast<const uint2*>(a + base);
        const uint2 pb = *reinterpret_cast<const uint2*>(b + base);
        __half2 ha0, ha1, hb0, hb1;
        std::memcpy(&ha0, &pa.x, 4);
        std::memcpy(&ha1, &pa.y, 4);
        std::memcpy(&hb0, &pb.x, 4);
        std::memcpy(&hb1, &pb.y, 4);
        const float2 fa0 = __half22float2(ha0), fa1 = __half22float2(ha1);
        const float2 fb0 = __half22float2(hb0), fb1 = __half22float2(hb1);
        *reinterpret_cast<float4*>(out + base) = make_float4(
            fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y);
    } else {
        for (size_t j = base; j < count && j < base + 4; ++j) {
            out[j] = __half2float(a[j]) + __half2float(b[j]);
        }
    }
}

void muse_enable_peer_pair(Device& a, Device& b) {
    (void)ensure_peer_pair(a.ordinal, b.ordinal, false);
}

} // namespace
} // namespace sdgpu

extern "C" {

int sd_op_muse_lora_proj_a(void* handle, const void* x, int x_half, uint64_t rows, uint64_t cols,
                           const float* a, uint64_t rank, float* t_out) {
    try {
        auto& d = device(handle);
        if (!rows || !rank) return 0;
        if (!cols || rank > 4096) throw std::runtime_error("invalid muse_lora_proj_a rank or columns");
        op_span(d, x, size_t(checked_product({rows, cols})) * (x_half ? 2 : 4), "muse_lora_proj_a x");
        op_span(d, a, size_t(checked_product({rank, cols})) * 4, "muse_lora_proj_a a");
        op_span(d, t_out, size_t(checked_product({rows, rank})) * 4, "muse_lora_proj_a t_out");
        const dim3 grid(checked_dim(rank), checked_dim(rows));
        if (x_half) {
            muse_lora_proj_a_kernel<__half><<<grid, 256, 0, d.stream>>>(
                static_cast<const __half*>(x), size_t(cols), a, uint32_t(rank), t_out);
        } else {
            muse_lora_proj_a_kernel<float><<<grid, 256, 0, d.stream>>>(
                static_cast<const float*>(x), size_t(cols), a, uint32_t(rank), t_out);
        }
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_swiglu_lora_a(void* handle, const float* gate, const float* up, uint64_t rows, uint64_t cols,
                             const float* a, uint64_t rank, float* hidden_out, float* t_out) {
    try {
        auto& d = device(handle);
        if (!rows || !cols) return 0;
        if (!rank || rank > 4096) throw std::runtime_error("invalid muse_swiglu_lora_a rank");
        const bool can_fuse = rank <= 8 && (cols & 3u) == 0 &&
                              (uintptr_t(gate) & 15u) == 0 && (uintptr_t(up) & 15u) == 0 &&
                              (uintptr_t(a) & 15u) == 0 && (uintptr_t(hidden_out) & 15u) == 0;
        if (!can_fuse) {
            int rc = sd_op_swiglu(handle, gate, up, rows, cols, 0.0f, nullptr, hidden_out);
            if (rc != 0) return rc;
            return sd_op_muse_lora_proj_a(handle, hidden_out, 0, rows, cols, a, rank, t_out);
        }
        op_span(d, gate, size_t(checked_product({rows, cols})) * 4, "muse_swiglu_lora_a gate");
        op_span(d, up, size_t(checked_product({rows, cols})) * 4, "muse_swiglu_lora_a up");
        op_span(d, a, size_t(checked_product({rank, cols})) * 4, "muse_swiglu_lora_a a");
        op_span(d, hidden_out, size_t(checked_product({rows, cols})) * 4, "muse_swiglu_lora_a hidden_out");
        op_span(d, t_out, size_t(checked_product({rows, rank})) * 4, "muse_swiglu_lora_a t_out");
        muse_swiglu_lora_a_kernel<<<checked_dim(rows), 512, 0, d.stream>>>(
            gate, up, size_t(cols), a, uint32_t(rank), hidden_out, t_out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_lora_add(void* handle, const void* x, int x_half, uint64_t rows, uint64_t cols,
                        const float* a, const float* b, uint64_t rank, uint64_t width, float* out,
                        float* t_scratch) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        if (!cols || !rank || rank > 4096) throw std::runtime_error("invalid muse_lora_add rank or columns");
        op_span(d, x, size_t(checked_product({rows, cols})) * (x_half ? 2 : 4), "muse_lora_add x");
        op_span(d, a, size_t(checked_product({rank, cols})) * 4, "muse_lora_add a");
        op_span(d, b, size_t(checked_product({rank, width})) * 4, "muse_lora_add b");
        op_span(d, out, size_t(checked_product({rows, width})) * 4, "muse_lora_add out");
        op_span(d, t_scratch, size_t(checked_product({rows, rank})) * 4, "muse_lora_add t_scratch");
        const dim3 grid_a(checked_dim(rank), checked_dim(rows));
        if (x_half) {
            muse_lora_proj_a_kernel<__half><<<grid_a, 256, 0, d.stream>>>(
                static_cast<const __half*>(x), size_t(cols), a, uint32_t(rank), t_scratch);
        } else {
            muse_lora_proj_a_kernel<float><<<grid_a, 256, 0, d.stream>>>(
                static_cast<const float*>(x), size_t(cols), a, uint32_t(rank), t_scratch);
        }
        launch_muse_lora_add_b<false>(d, b, t_scratch, rows, rank, width, out, nullptr);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_lora_add_send(void* handle, int channel, const void* x, int x_half, uint64_t rows, uint64_t cols,
                             const float* a, const float* b, uint64_t rank, uint64_t width, float* out,
                             float* t_scratch) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        if (!cols || !rank || rank > 4096) throw std::runtime_error("invalid muse_lora_add_send rank or columns");
        const LinkTail tail = part_send_tail(d, channel);
        if (width > tail.capacity / rows) throw std::runtime_error("muse_lora_add_send exceeds part link capacity");
        op_span(d, x, size_t(checked_product({rows, cols})) * (x_half ? 2 : 4), "muse_lora_add_send x");
        op_span(d, a, size_t(checked_product({rank, cols})) * 4, "muse_lora_add_send a");
        op_span(d, b, size_t(checked_product({rank, width})) * 4, "muse_lora_add_send b");
        op_span(d, out, size_t(checked_product({rows, width})) * 4, "muse_lora_add_send out");
        op_span(d, t_scratch, size_t(checked_product({rows, rank})) * 4, "muse_lora_add_send t_scratch");
        const dim3 grid_a(checked_dim(rank), checked_dim(rows));
        if (x_half) {
            muse_lora_proj_a_kernel<__half><<<grid_a, 256, 0, d.stream>>>(
                static_cast<const __half*>(x), size_t(cols), a, uint32_t(rank), t_scratch);
        } else {
            muse_lora_proj_a_kernel<float><<<grid_a, 256, 0, d.stream>>>(
                static_cast<const float*>(x), size_t(cols), a, uint32_t(rank), t_scratch);
        }
        launch_muse_lora_add_b<true>(d, b, t_scratch, rows, rank, width, out, &tail);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_wmma_linear_lora(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols,
                                const float* input, uint64_t steps, float* output,
                                const float* lora_b, const float* lora_t, uint64_t lora_rank,
                                void* scratch, uint64_t scratch_bytes) {
    try {
        auto& d = device(handle);
        if (!rows || !cols || !steps) return 0;
        if (!lora_rank || lora_rank > 4096) throw std::runtime_error("invalid muse_wmma_linear_lora rank");
        op_span(d, lora_b, size_t(checked_product({lora_rank, rows})) * 4, "muse_wmma_linear_lora lora_b");
        op_span(d, lora_t, size_t(checked_product({steps, lora_rank})) * 4, "muse_wmma_linear_lora lora_t");
        bool can_wmma = d.half_gemm && steps <= 64 && dense_q_wmma_supported_kind(kind) &&
                        (cols % dense_q_wmma_col_align(kind)) == 0 && (cols % 4) == 0 &&
                        (reinterpret_cast<uintptr_t>(input) % 16) == 0;
#if defined(__HIPCC__)
        can_wmma &= d.rdna4;
#else
        can_wmma &= d.mma_f16 && steps <= 16;
#endif
        if (can_wmma) {
            const size_t rb = matrix_row_bytes(kind, cols);
            op_span(d, weights, checked_product({rows, uint64_t(rb)}), "muse_wmma_linear_lora weights");
            op_span(d, input, checked_floats({steps, cols}), "muse_wmma_linear_lora input");
            op_span(d, output, checked_floats({steps, rows}), "muse_wmma_linear_lora output");
            DenseWmmaList grp{};
            grp.count = 1;
            grp.items[0] = {static_cast<const uint8_t*>(weights), rb, size_t(rows), output, size_t(rows), 0, 0};
            const LoraEpilogue ep{lora_b, lora_t, uint32_t(lora_rank), uint32_t(rows)};
            if (launch_dense_q_wmma_group(d, kind, grp, size_t(cols), input, size_t(cols), size_t(steps), nullptr, ep)) {
                return 0;
            }
        }
        int rc = sd_op_linear_gemm(handle, weights, kind, rows, cols, 0, input, cols, steps, output, rows,
                                   static_cast<float*>(scratch), scratch_bytes, 1);
        if (rc != 0) return rc;
        launch_muse_lora_add_b<false>(d, lora_b, lora_t, steps, lora_rank, rows, output, nullptr);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_wmma_linear_send_lora(void* handle, int channel, const void* weights, int kind, uint64_t rows,
                                     uint64_t cols, const float* input, uint64_t steps, float* output,
                                     const float* lora_b, const float* lora_t, uint64_t lora_rank,
                                     void* scratch, uint64_t scratch_bytes) {
    try {
        auto& d = device(handle);
        if (!rows || !cols || !steps) return 0;
        if (!lora_rank || lora_rank > 4096) throw std::runtime_error("invalid muse_wmma_linear_send_lora rank");
        const LinkTail tail = part_send_tail(d, channel);
        if (rows > tail.capacity / steps) throw std::runtime_error("muse_wmma_linear_send_lora exceeds part link capacity");
        op_span(d, lora_b, size_t(checked_product({lora_rank, rows})) * 4, "muse_wmma_linear_send_lora lora_b");
        op_span(d, lora_t, size_t(checked_product({steps, lora_rank})) * 4, "muse_wmma_linear_send_lora lora_t");
        bool can_wmma = d.half_gemm && steps <= 64 && dense_q_wmma_supported_kind(kind) &&
                        (cols % dense_q_wmma_col_align(kind)) == 0 && (cols % 4) == 0 &&
                        (reinterpret_cast<uintptr_t>(input) % 16) == 0;
#if defined(__HIPCC__)
        can_wmma &= d.rdna4;
#else
        can_wmma &= d.mma_f16 && steps <= 16;
#endif
        if (can_wmma) {
            const size_t rb = matrix_row_bytes(kind, cols);
            op_span(d, weights, checked_product({rows, uint64_t(rb)}), "muse_wmma_linear_send_lora weights");
            op_span(d, input, checked_floats({steps, cols}), "muse_wmma_linear_send_lora input");
            op_span(d, output, checked_floats({steps, rows}), "muse_wmma_linear_send_lora output");
            DenseWmmaList grp{};
            grp.count = 1;
            grp.items[0] = {static_cast<const uint8_t*>(weights), rb, size_t(rows), output, size_t(rows), 0, 0};
            const LoraEpilogue ep{lora_b, lora_t, uint32_t(lora_rank), uint32_t(rows)};
            if (launch_dense_q_wmma_group(d, kind, grp, size_t(cols), input, size_t(cols), size_t(steps), &tail, ep)) {
                return 0;
            }
        }
        int rc = sd_op_linear_gemm(handle, weights, kind, rows, cols, 0, input, cols, steps, output, rows,
                                   static_cast<float*>(scratch), scratch_bytes, 1);
        if (rc != 0) return rc;
        launch_muse_lora_add_b<true>(d, lora_b, lora_t, steps, lora_rank, rows, output, &tail);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_swiglu_half(void* handle, const float* gate, const float* up,
                           uint64_t rows, uint64_t width, void* out_half) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        const size_t count = size_t(checked_product({rows, width}));
        op_span(d, gate, count * 4, "muse_swiglu_half gate");
        op_span(d, up, count * 4, "muse_swiglu_half up");
        op_span(d, out_half, count * 2, "muse_swiglu_half out");
        const unsigned blocks = unsigned(((count + 3) / 4 + 255) / 256);
        muse_swiglu_half_kernel<<<blocks, 256, 0, d.stream>>>(
            gate, up, count, static_cast<__half*>(out_half));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_swiglu_q8_linear(void* handle, const float* gate, const float* up,
                                const void* weights, int kind, uint64_t rows, uint64_t cols,
                                uint64_t steps, float* output, uint64_t output_stride,
                                float* scratch, uint64_t scratch_bytes) {
    try {
        auto& d = device(handle);
        if (!rows || !cols || !steps) return 0;
        if (muse_prefill_swiglu_q8_wmma_try(
                d, gate, up, weights, kind, rows, cols, steps, output, output_stride, scratch, scratch_bytes)) {
            return 0;
        }
        return 1; // caller falls back to separate swiglu + linear
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_muse_fast_vec1(void* handle, int on) {
    try {
        auto& d = device(handle);
        d.muse_q8_soa = true;
        d.q4k_fast_vec1 = (on != 0);
        d.q4k_prepacked_input = nullptr;
        d.q4k_prepacked_cols = 0;
        d.q4k_prepacked_is_q8 = false;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_fused_gate_up_swiglu(void* handle,
                                    const void* gate_weights, int gate_kind,
                                    const void* up_weights, int up_kind,
                                    uint64_t rows, uint64_t cols,
                                    const float* input, float* hidden_out,
                                    const float* lora_a, uint64_t lora_rank, float* lora_t_out) {
    return sd_op_muse_fused_gate_up_swiglu_steps(
        handle, gate_weights, gate_kind, up_weights, up_kind,
        rows, cols, 1, input, hidden_out, lora_a, lora_rank, lora_t_out);
}

int sd_op_muse_fused_gate_up_swiglu_steps(void* handle,
                                          const void* gate_weights, int gate_kind,
                                          const void* up_weights, int up_kind,
                                          uint64_t rows, uint64_t cols, uint64_t steps,
                                          const float* input, float* hidden_out,
                                          const float* lora_a, uint64_t lora_rank, float* lora_t_out) {
    try {
        auto& d = device(handle);
        if (!rows || !cols || !steps) return 0;
#if defined(__HIPCC__)
        if (!((gate_kind == 12 && up_kind == 12) || (gate_kind == 8 && up_kind == 8)) ||
            !d.rdna4 || (cols % 256) != 0 || (reinterpret_cast<uintptr_t>(input) % 16) != 0 ||
            steps > 16) {
            return 1;
        }
        const size_t rb = matrix_row_bytes(gate_kind, cols);
        op_span(d, gate_weights, checked_product({rows, uint64_t(rb)}), "muse_fused_gate_up_swiglu gate");
        op_span(d, up_weights, checked_product({rows, uint64_t(rb)}), "muse_fused_gate_up_swiglu up");
        op_span(d, input, checked_floats({steps, cols}), "muse_fused_gate_up_swiglu input");
        op_span(d, hidden_out, checked_floats({steps, rows}), "muse_fused_gate_up_swiglu hidden_out");
        if (lora_a && lora_rank > 0) {
            if (!lora_t_out || lora_rank > 4096) throw std::runtime_error("invalid muse_fused_gate_up_swiglu lora");
            op_span(d, lora_a, size_t(checked_product({lora_rank, rows})) * 4, "muse_fused_gate_up_swiglu lora_a");
            op_span(d, lora_t_out, size_t(checked_product({steps, lora_rank})) * 4, "muse_fused_gate_up_swiglu lora_t_out");
        }
        if (steps == 1) {
            if ((rows % 32) != 0) return 1;
            const bool ok = (gate_kind == 12)
                ? launch_q4k_soa_fused_gate_up_swiglu(
                    d, static_cast<const uint8_t*>(gate_weights), static_cast<const uint8_t*>(up_weights),
                    size_t(rows), size_t(cols), input, hidden_out,
                    (lora_a && lora_rank > 0) ? lora_a : nullptr, uint32_t(lora_rank),
                    (lora_a && lora_rank > 0) ? lora_t_out : nullptr)
                : launch_q8_soa_fused_gate_up_swiglu(
                    d, static_cast<const uint8_t*>(gate_weights), static_cast<const uint8_t*>(up_weights),
                    size_t(rows), size_t(cols), input, hidden_out,
                    (lora_a && lora_rank > 0) ? lora_a : nullptr, uint32_t(lora_rank),
                    (lora_a && lora_rank > 0) ? lora_t_out : nullptr);
            return ok ? 0 : 1;
        }
        if ((rows % 16) != 0) return 1;
        const bool ok = launch_dense_soa_fused_gate_up_swiglu(
            d, gate_kind, static_cast<const uint8_t*>(gate_weights), static_cast<const uint8_t*>(up_weights),
            size_t(rows), size_t(cols), size_t(steps), input, hidden_out,
            (lora_a && lora_rank > 0) ? lora_a : nullptr, uint32_t(lora_rank),
            (lora_a && lora_rank > 0) ? lora_t_out : nullptr);
        if (ok) {
            return 0;
        }
#else
        (void)d; (void)gate_weights; (void)gate_kind; (void)up_weights; (void)up_kind;
        (void)input; (void)hidden_out; (void)lora_a; (void)lora_rank; (void)lora_t_out;
#endif
        return 1;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_sum_half_start(void* const* handles, const float* const* parts,
                              void* const* half_self, void* const* half_inbox,
                              uint64_t devices, uint64_t count) {
    try {
        if (!handles || !parts || !half_self || !half_inbox || devices != 2 || !count)
            throw std::runtime_error("invalid muse_sum_half_start");
        Device* list[2] = {&device(handles[0]), &device(handles[1])};
        if (list[0] == list[1]) throw std::runtime_error("duplicate device in muse_sum_half_start");
        for (size_t i = 0; i < 2; ++i) {
            op_span(*list[i], parts[i], size_t(count) * 4, "muse_sum_half part");
            op_span(*list[i], half_self[i], size_t(count) * 2, "muse_sum_half self");
            op_span(*list[i], half_inbox[i], size_t(count) * 2, "muse_sum_half inbox");
        }
        muse_enable_peer_pair(*list[0], *list[1]);
        const unsigned blocks = unsigned(((count + 3) / 4 + 255) / 256);
        for (size_t i = 0; i < 2; ++i) {
            on_device(list[i]->ordinal, [&]() {
                Device& d = *list[i];
                if (!d.sum_stream) {
                    check(hipStreamCreateWithFlags(&d.sum_stream, hipStreamNonBlocking));
                    check(hipEventCreateWithFlags(&d.sum_queued, hipEventDisableTiming));
                    check(hipEventCreateWithFlags(&d.sum_copied, hipEventDisableTiming));
                }
                muse_f32_to_half_kernel<<<blocks, 256, 0, d.stream>>>(
                    parts[i], static_cast<__half*>(half_self[i]), size_t(count));
                check(hipGetLastError());
                check(hipEventRecord(d.sum_queued, d.stream));
            });
        }
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        for (size_t i = 0; i < 2; ++i) {
            on_device(list[i]->ordinal, [&]() {
                Device& d = *list[i];
                const size_t j = 1 - i;
                check(hipStreamWaitEvent(d.sum_stream, d.sum_queued, 0));
                check(hipStreamWaitEvent(d.sum_stream, list[j]->sum_queued, 0));
                check(hipMemcpyPeerAsync(half_inbox[i], d.ordinal, half_self[j], list[j]->ordinal,
                                         size_t(count) * 2, d.sum_stream));
                check(hipEventRecord(d.sum_copied, d.sum_stream));
            });
        }
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(d->sum_stream, &capture) == cudaSuccess && capture == cudaStreamCaptureStatusNone) {
                (void)hipStreamQuery(d->sum_stream);
            }
        });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_muse_sum_half_finish(void* const* handles, float* const* outs,
                               const void* const* half_self, const void* const* half_inbox,
                               uint64_t devices, uint64_t count) {
    try {
        if (!handles || !outs || !half_self || !half_inbox || devices != 2 || !count)
            throw std::runtime_error("invalid muse_sum_half_finish");
        Device* list[2] = {&device(handles[0]), &device(handles[1])};
        if (list[0] == list[1] || !list[0]->sum_copied || !list[1]->sum_copied)
            throw std::runtime_error("muse_sum_half_finish called without start");
        for (size_t i = 0; i < 2; ++i) {
            op_span(*list[i], half_self[i], size_t(count) * 2, "muse_sum_half self");
            op_span(*list[i], half_inbox[i], size_t(count) * 2, "muse_sum_half inbox");
            op_span(*list[i], outs[i], size_t(count) * 4, "muse_sum_half out");
        }
        const unsigned blocks = unsigned(((count + 3) / 4 + 255) / 256);
        for (size_t i = 0; i < 2; ++i) {
            on_device(list[i]->ordinal, [&]() {
                Device& d = *list[i];
                check(hipStreamWaitEvent(d.stream, list[0]->sum_copied, 0));
                check(hipStreamWaitEvent(d.stream, list[1]->sum_copied, 0));
                const auto* a = static_cast<const __half*>(i == 0 ? half_self[0] : half_inbox[1]);
                const auto* b = static_cast<const __half*>(i == 0 ? half_inbox[0] : half_self[1]);
                muse_sum_two_halves_kernel<<<blocks, 256, 0, d.stream>>>(a, b, size_t(count), outs[i]);
                check(hipGetLastError());
            });
        }
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"
