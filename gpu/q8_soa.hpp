#pragma once
// Universal 16-row SoA Q8_0 repacking and coalesced INT8 sdot4 GEMV for RDNA4 (gfx1200/gfx1201).
// Compiled into gemv_a.cu so both the main backend and standalone GPU tests link cleanly.
//
// Properties:
// - 0 bytes extra VRAM (in-place chunked repack via d.q8_stage).
// - 100% 16-byte aligned, coalesced 512 B wave reads (`qs_lo`, `qs_hi`) + 64 B `d_pair` reads.
// - Single-launch in-kernel LDS quantization (<= 24 KiB) eliminates extra quantize kernel overhead;
//   automatically spills to L2-resident d.q8_stage when V * cols exceeds 24 KiB.
// - W = 8 wave K-split per 16-row tile for small/medium matrices (total_tiles <= 128, units >= 16)
//   saturates all 64 RDNA4 CUs with zero atomics and deterministic LDS reduction; MT = 4 tiles/block
//   for large matrices (total_tiles > 128).
// - 0-ULP bitwise parity across V = 1..16 vectors (identical quantization, W-split, u-stride, and reduction).

#if defined(__HIPCC__)

namespace {

constexpr size_t Q8_SOA_LDS_LIMIT = 24u * 1024u;

// Repack `batch_tiles` contiguous 16-row tiles of native row-major Q8_0 into 16-row SoA Q8_0.
// Grid: batch_tiles * units blocks of 32 threads (1 wave per tile-unit of 16 rows x 64 cols).
__global__ void __launch_bounds__(32) q8_repack_soa_strip_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t units) {
    const size_t blk = size_t(blockIdx.x);
    const size_t t_local = blk / units;
    const size_t u = blk % units;
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row_bytes = units * 68;

    const uint8_t* src_blk = src + (t_local * Q8_SOA_TILE_ROWS + size_t(r)) * row_bytes + (2 * u + size_t(half)) * 34;
    uint8_t* dst_tb = dst + (t_local * units + u) * Q8_SOA_UNIT_BYTES;

    const uint32_t d_this = uint32_t(*reinterpret_cast<const uint16_t*>(src_blk));
    const uint32_t d_other = __shfl_xor(d_this, 16, 32);
    if (half == 0u) {
        reinterpret_cast<uint32_t*>(dst_tb)[r] = d_this | (d_other << 16);
    }

    const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(src_blk + 2);
    const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(src_blk + 18);
    *reinterpret_cast<uint4*>(dst_tb + 64 + size_t(lane) * 16) = make_uint4(q0[0], q0[1], q0[2], q0[3]);
    *reinterpret_cast<uint4*>(dst_tb + 576 + size_t(lane) * 16) = make_uint4(q1[0], q1[1], q1[2], q1[3]);
}

// 1-thread-per-group Q8_1 quantization (bit-identical to gemv_q8_group).
__device__ __forceinline__ void q8_soa_quant_group_1t(
    const float* __restrict__ src,
    uint32_t* __restrict__ xq_dst,
    float* __restrict__ xd_dst) {
    float4 v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = *reinterpret_cast<const float4*>(src + 4 * i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t words[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto byte = [&](float f) { return uint32_t(int(rintf(f * inv)) & 255); };
        words[i] = byte(v[i].x) | (byte(v[i].y) << 8) | (byte(v[i].z) << 16) | (byte(v[i].w) << 24);
    }
    uint4* dst = reinterpret_cast<uint4*>(xq_dst);
    dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
    dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
    *xd_dst = amax / 127.0f;
}

// Global-stage quantizer (used only when V * lds_stride * 4 > Q8_SOA_LDS_LIMIT).
// Uses exact same 1-thread-per-group quantization so LDS and global paths are 0-ULP bit-identical.
__global__ void __launch_bounds__(256) q8_soa_quantize_kernel(
    const float* __restrict__ input,
    size_t input_offset,
    size_t input_stride,
    size_t groups,
    size_t vectors,
    size_t stride_words,
    uint32_t* __restrict__ stage) {
    SD_KERNEL_ACQUIRE;
    const size_t vg = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vg >= vectors * groups) return;
    const size_t v = vg / groups;
    const size_t g = vg % groups;
    uint32_t* xq_v = stage + v * stride_words;
    float* xd_v = reinterpret_cast<float*>(xq_v + groups * 8);
    q8_soa_quant_group_1t(input + input_offset + v * input_stride + g * 32, xq_v + g * 8, xd_v + g);
}

struct Q8SoaGemvItem {
    const uint8_t* data;
    uint32_t rows;
    uint32_t output_offset;
    uint32_t tile_start;
    uint32_t tile_end;
};

struct Q8SoaGemvList {
    Q8SoaGemvItem items[gemv_fixed_items];
    uint32_t count;
    uint32_t output_stride;
    GemvResidual residual;
    float relu_clamp;
};

__device__ __forceinline__ float q8_soa_half(uint32_t bits) {
    return __half2float(__ushort_as_half(uint16_t(bits)));
}

__device__ __forceinline__ unsigned q8_soa_find_item(const Q8SoaGemvList& list, uint32_t blk_tile) {
    unsigned low = 0u, high = list.count;
    while (low + 1u < high) {
        const unsigned mid = (low + high) >> 1;
        if (list.items[mid].tile_start <= blk_tile) low = mid;
        else high = mid;
    }
    return low;
}

__device__ __forceinline__ void q8_soa_store_vec(
    const Q8SoaGemvItem& it,
    size_t row,
    int v,
    float total,
    float* output,
    uint32_t output_stride,
    const GemvResidual& residual,
    float relu_clamp) {
    if (!residual.hidden) {
        float value = residual.gate ? total * (1.0f / (1.0f + expf(-residual.gate[v]))) : total;
        if (relu_clamp > 0.0f) {
            if (value <= 0.0f) {
                value = 0.0f;
            } else {
                const float c = relu_clamp * tanhf(value / relu_clamp);
                value = c * c;
            }
        }
        const size_t stride = output_stride ? size_t(output_stride) : size_t(it.rows);
        const size_t idx = size_t(it.output_offset) + row + size_t(v) * stride;
        output[idx] = value;
        if (residual.peer) link_send(residual.peer + idx, value);
        return;
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        residual.hidden[size_t(v) * residual.hidden_stride + size_t(s) * size_t(it.rows) + row] +=
            residual.mix[size_t(v) * residual.mix_stride + size_t(it.rows) + size_t(s)] * total;
    }
}

__device__ __forceinline__ int q8_soa_dot8(uint4 q0, uint4 q1, uint4 x0, uint4 x1) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    int dot = __builtin_amdgcn_sudot4(true, int(q0.x), true, int(x0.x), 0, false);
    dot = __builtin_amdgcn_sudot4(true, int(q0.y), true, int(x0.y), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(q0.z), true, int(x0.z), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(q0.w), true, int(x0.w), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(q1.x), true, int(x1.x), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(q1.y), true, int(x1.y), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(q1.z), true, int(x1.z), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(q1.w), true, int(x1.w), dot, false);
    return dot;
#else
    (void)q0; (void)q1; (void)x0; (void)x1;
    return 0;
#endif
}

template <int V>
__device__ __forceinline__ void q8_soa_stage_lds(
    const float* __restrict__ input,
    size_t input_offset,
    size_t input_stride,
    size_t groups,
    size_t stride_words,
    uint32_t* lds) {
    const size_t total = size_t(V) * groups;
    for (size_t at = threadIdx.x; at < total; at += blockDim.x) {
        const size_t v = at / groups;
        const size_t g = at % groups;
        uint32_t* xq_v = lds + v * stride_words;
        float* xd_v = reinterpret_cast<float*>(xq_v + groups * 8);
        q8_soa_quant_group_1t(input + input_offset + v * input_stride + g * 32, xq_v + g * 8, xd_v + g);
    }
    __syncthreads();
}

// ---- K-split W = 8 waves (256 threads) per 16-row tile (small/medium matrices: total_tiles <= 128) ----
// USE_LDS == true: single-launch in-kernel LDS quantization; USE_LDS == false: reads global stage.
// Identical u-stride (u = wave; u < units; u += 8) and deterministic s_red[0..7] order -> 0-ULP parity across V = 1..16.
template <int V, bool LINKED, bool USE_LDS>
__global__ void __launch_bounds__(256) q8_soa_sdot4_kwave8_kernel(
    Q8SoaGemvList list,
    size_t units,
    const float* __restrict__ input,
    size_t input_offset,
    size_t input_stride,
    const uint32_t* __restrict__ global_stage,
    size_t stride_words,
    float* __restrict__ output,
    LinkTail tail) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const size_t groups = units * 2;
    const uint32_t* stage = global_stage;
    if constexpr (USE_LDS) {
        extern __shared__ __align__(16) uint32_t lds[];
        q8_soa_stage_lds<V>(input, input_offset, input_stride, groups, stride_words, lds);
        stage = lds;
    }

    const uint32_t blk_tile = blockIdx.x;
    const Q8SoaGemvItem it = list.items[q8_soa_find_item(list, blk_tile)];
    const size_t local_tile = size_t(blk_tile - it.tile_start);
    const unsigned wave = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row = local_tile * Q8_SOA_TILE_ROWS + size_t(r);

    float acc[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) acc[v] = 0.0f;

    const uint8_t* tb = it.data + (local_tile * units) * Q8_SOA_UNIT_BYTES;
    for (size_t u = size_t(wave); u < units; u += 8) {
        const uint8_t* utb = tb + u * Q8_SOA_UNIT_BYTES;
        const uint32_t dp = *reinterpret_cast<const uint32_t*>(utb + size_t(r) * 4);
        const uint4 q0 = *reinterpret_cast<const uint4*>(utb + 64 + size_t(lane) * 16);
        const uint4 q1 = *reinterpret_cast<const uint4*>(utb + 576 + size_t(lane) * 16);
        const float dw = q8_soa_half(half ? (dp >> 16) : (dp & 0xffffu));
        const size_t g = 2 * u + size_t(half);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const uint32_t* xq_v = stage + size_t(v) * stride_words;
            const float* xd_v = reinterpret_cast<const float*>(xq_v + groups * 8);
            const uint4* xp = reinterpret_cast<const uint4*>(xq_v + g * 8);
            const int dot = q8_soa_dot8(q0, q1, xp[0], xp[1]);
            acc[v] = fmaf(dw * xd_v[g], float(dot), acc[v]);
        }
    }

    __shared__ float s_red[8][16];
    GemvResidual res = list.residual;
    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    if constexpr (LINKED) {
        const size_t stride = list.output_stride ? size_t(list.output_stride) : size_t(it.rows);
        if (!res.hidden && !res.gate && ((stride & 1u) == 0u) && ((it.output_offset & 1u) == 0u) &&
            ((uintptr_t(peer_slot) & 7u) == 0u)) {
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float partial = acc[v] + __shfl_xor(acc[v], 16, 32);
                if (half == 0u) s_red[wave][r] = partial;
                __syncthreads();
                if (wave == 0u) {
                    const size_t idx = size_t(it.output_offset) + row + size_t(v) * stride;
                    float val = 0.0f;
                    if (half == 0u) {
                        val = s_red[0][r];
                        #pragma unroll
                        for (int k = 1; k < 8; ++k) val += s_red[k][r];
                        output[idx] = val;
                    }
                    const float odd_val = __shfl_xor(val, 1, 32);
                    if (half == 0u && (r & 1u) == 0u) {
                        const uint64_t packed = uint64_t(__float_as_uint(val)) | (uint64_t(__float_as_uint(odd_val)) << 32);
                        link_send64(peer_slot + idx, packed);
                    }
                }
                if (v + 1 < V) __syncthreads();
            }
            link_tail(tail);
            return;
        }
    }
    if constexpr (LINKED) res.peer = peer_slot;

    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const float partial = acc[v] + __shfl_xor(acc[v], 16, 32);
        if (half == 0u) s_red[wave][r] = partial;
        __syncthreads();
        if (wave == 0u && half == 0u) {
            float total = s_red[0][r];
            #pragma unroll
            for (int k = 1; k < 8; ++k) total += s_red[k][r];
            q8_soa_store_vec(it, row, v, total, output, list.output_stride, res, list.relu_clamp);
        }
        if (v + 1 < V) __syncthreads();
    }
    if constexpr (LINKED) link_tail(tail);
#else
    (void)list; (void)units; (void)input; (void)input_offset; (void)input_stride;
    (void)global_stage; (void)stride_words; (void)output; (void)tail;
#endif
}

// Group-major WMMA Q8_1 quantizer for wide vectors (9 <= vectors <= 64, M_TILES = ceil(vectors / 16) in 1..4).
// Layout per M-tile mt: xq[groups][16][8] (uint32_t) followed by xd[groups][16] (float), total groups * 144 words.
// Uses identical q8_soa_quant_group_1t as V=1..8 -> 0-ULP bit-exact integer dots.
__global__ void __launch_bounds__(256) q8_soa_quantize_wmma_kernel(
    const float* __restrict__ input,
    size_t input_offset,
    size_t input_stride,
    size_t groups,
    size_t vectors,
    size_t m_tiles,
    uint32_t* __restrict__ stage) {
    SD_KERNEL_ACQUIRE;
    const size_t tile_items = size_t(16) * groups;
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= m_tiles * tile_items) return;
    const size_t mt = at / tile_items;
    const size_t rem = at - mt * tile_items;
    const size_t g = rem / 16;
    const size_t vl = rem % 16;
    const size_t v = mt * 16 + vl;
    uint32_t* stage_mt = stage + mt * (groups * 144u);
    uint32_t* xq = stage_mt + (g * 16 + vl) * 8;
    float* xd = reinterpret_cast<float*>(stage_mt + groups * 128u) + g * 16 + vl;
    if (v < vectors) {
        q8_soa_quant_group_1t(input + input_offset + v * input_stride + g * 32, xq, xd);
    } else {
        uint4* dst = reinterpret_cast<uint4*>(xq);
        dst[0] = make_uint4(0, 0, 0, 0);
        dst[1] = make_uint4(0, 0, 0, 0);
        *xd = 0.0f;
    }
}

typedef int q8_soa_i32x2 __attribute__((ext_vector_type(2)));
typedef int q8_soa_i32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ q8_soa_i32x8 q8_soa_wmma_iu8(uint2 a, uint2 b, q8_soa_i32x8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const q8_soa_i32x2 va = {int(a.x), int(a.y)};
    const q8_soa_i32x2 vb = {int(b.x), int(b.y)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, true, vb, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

// Runtime-V (9 <= vectors <= 64, M_TILES in {1, 2, 3, 4}) W = 8 wave K-split INT8 WMMA kernel.
// Reads each 16-row Q8_0 SoA unit once coalesced, runs gfx12 16x16x16 iu8 WMMA across M_TILES 16-vector tiles,
// and keeps even/odd group sums separate before final addition for 0-ULP bitwise parity with V = 1..8 sdot4.
// Only 8 KiB LDS (`s_red[8][8][32]`) -> 8-wave parallel reduction (1 barrier per M-tile), high occupancy, 0 B spill.
template <bool LINKED, int M_TILES>
__global__ void __launch_bounds__(256) q8_soa_wmma_kwave8_kernel(
    Q8SoaGemvList list,
    size_t units,
    int vectors,
    const uint32_t* __restrict__ stage,
    float* __restrict__ output,
    LinkTail tail) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const size_t groups = units * 2;
    const size_t tile_words = groups * 144u;
    const uint32_t blk_tile = blockIdx.x;
    const Q8SoaGemvItem it = list.items[q8_soa_find_item(list, blk_tile)];
    const size_t local_tile = size_t(blk_tile - it.tile_start);
    const unsigned wave = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u;
    const unsigned g = lane >> 4;
    const size_t row = local_tile * Q8_SOA_TILE_ROWS + size_t(r);
    const uint8_t* tb = it.data + (local_tile * units) * Q8_SOA_UNIT_BYTES;
    GemvResidual res = list.residual;
    if constexpr (LINKED) res.peer = link_tail_slot(tail);

    float even[M_TILES][8];
    float odd[M_TILES][8];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { even[mt][i] = 0.0f; odd[mt][i] = 0.0f; }
    }

    for (size_t u = size_t(wave); u < units; u += 8) {
        const uint8_t* utb = tb + u * Q8_SOA_UNIT_BYTES;
        const uint32_t dp = *reinterpret_cast<const uint32_t*>(utb + size_t(r) * 4);
        const float dw0 = q8_soa_half(dp & 0xffffu);
        const float dw1 = q8_soa_half(dp >> 16);
        const uint2 w0_lo = *reinterpret_cast<const uint2*>(utb + 64 + size_t(r) * 16 + size_t(g) * 8);
        const uint2 w0_hi = *reinterpret_cast<const uint2*>(utb + 576 + size_t(r) * 16 + size_t(g) * 8);
        const uint2 w1_lo = *reinterpret_cast<const uint2*>(utb + 64 + size_t(16 + r) * 16 + size_t(g) * 8);
        const uint2 w1_hi = *reinterpret_cast<const uint2*>(utb + 576 + size_t(16 + r) * 16 + size_t(g) * 8);
        const size_t g0 = 2 * u;
        const size_t g1 = g0 + 1;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t* stage_mt = stage + size_t(mt) * tile_words;
            const float* xd_mt = reinterpret_cast<const float*>(stage_mt + groups * 128u);
            const uint32_t* pa0 = stage_mt + (g0 * 16 + size_t(r)) * 8 + size_t(g) * 2;
            const uint2 a0_lo = *reinterpret_cast<const uint2*>(pa0);
            const uint2 a0_hi = *reinterpret_cast<const uint2*>(pa0 + 4);
            q8_soa_i32x8 dot0 = {};
            dot0 = q8_soa_wmma_iu8(a0_lo, w0_lo, dot0);
            dot0 = q8_soa_wmma_iu8(a0_hi, w0_hi, dot0);
            const float* pxd0 = xd_mt + g0 * 16 + size_t(g) * 8;
            const float4 d0a = *reinterpret_cast<const float4*>(pxd0);
            const float4 d0b = *reinterpret_cast<const float4*>(pxd0 + 4);
            even[mt][0] = fmaf(dw0 * d0a.x, float(dot0[0]), even[mt][0]);
            even[mt][1] = fmaf(dw0 * d0a.y, float(dot0[1]), even[mt][1]);
            even[mt][2] = fmaf(dw0 * d0a.z, float(dot0[2]), even[mt][2]);
            even[mt][3] = fmaf(dw0 * d0a.w, float(dot0[3]), even[mt][3]);
            even[mt][4] = fmaf(dw0 * d0b.x, float(dot0[4]), even[mt][4]);
            even[mt][5] = fmaf(dw0 * d0b.y, float(dot0[5]), even[mt][5]);
            even[mt][6] = fmaf(dw0 * d0b.z, float(dot0[6]), even[mt][6]);
            even[mt][7] = fmaf(dw0 * d0b.w, float(dot0[7]), even[mt][7]);

            const uint32_t* pa1 = stage_mt + (g1 * 16 + size_t(r)) * 8 + size_t(g) * 2;
            const uint2 a1_lo = *reinterpret_cast<const uint2*>(pa1);
            const uint2 a1_hi = *reinterpret_cast<const uint2*>(pa1 + 4);
            q8_soa_i32x8 dot1 = {};
            dot1 = q8_soa_wmma_iu8(a1_lo, w1_lo, dot1);
            dot1 = q8_soa_wmma_iu8(a1_hi, w1_hi, dot1);
            const float* pxd1 = xd_mt + g1 * 16 + size_t(g) * 8;
            const float4 d1a = *reinterpret_cast<const float4*>(pxd1);
            const float4 d1b = *reinterpret_cast<const float4*>(pxd1 + 4);
            odd[mt][0] = fmaf(dw1 * d1a.x, float(dot1[0]), odd[mt][0]);
            odd[mt][1] = fmaf(dw1 * d1a.y, float(dot1[1]), odd[mt][1]);
            odd[mt][2] = fmaf(dw1 * d1a.z, float(dot1[2]), odd[mt][2]);
            odd[mt][3] = fmaf(dw1 * d1a.w, float(dot1[3]), odd[mt][3]);
            odd[mt][4] = fmaf(dw1 * d1b.x, float(dot1[4]), odd[mt][4]);
            odd[mt][5] = fmaf(dw1 * d1b.y, float(dot1[5]), odd[mt][5]);
            odd[mt][6] = fmaf(dw1 * d1b.z, float(dot1[6]), odd[mt][6]);
            odd[mt][7] = fmaf(dw1 * d1b.w, float(dot1[7]), odd[mt][7]);
            if constexpr (M_TILES >= 2) __builtin_amdgcn_sched_barrier(0);
        }
    }

    float* peer_slot = LINKED ? res.peer : nullptr;
    const size_t stride = list.output_stride ? size_t(list.output_stride) : size_t(it.rows);
    const bool use_send64 = LINKED && !res.hidden && !res.gate && !(list.relu_clamp > 0.0f) &&
        ((stride & 1u) == 0u) && ((it.output_offset & 1u) == 0u) && ((uintptr_t(peer_slot) & 7u) == 0u);

    __shared__ float s_red[8][8][32];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[i][wave][lane] = even[mt][i] + odd[mt][i];
        }
        __syncthreads();
        const int v = mt * 16 + int(g) * 8 + int(wave);
        float total = s_red[wave][0][lane];
        #pragma unroll
        for (int k = 1; k < 8; ++k) total += s_red[wave][k][lane];
        if constexpr (LINKED) {
            if (use_send64) {
                const float odd_val = __shfl_xor(total, 1, 32);
                if (v < vectors) {
                    const size_t idx = size_t(it.output_offset) + row + size_t(v) * stride;
                    output[idx] = total;
                    if ((r & 1u) == 0u) {
                        const uint64_t packed =
                            uint64_t(__float_as_uint(total)) | (uint64_t(__float_as_uint(odd_val)) << 32);
                        link_send64(peer_slot + idx, packed);
                    }
                }
            } else if (v < vectors) {
                q8_soa_store_vec(it, row, v, total, output, list.output_stride, res, list.relu_clamp);
            }
        } else if (v < vectors) {
            q8_soa_store_vec(it, row, v, total, output, list.output_stride, res, list.relu_clamp);
        }
        if (mt + 1 < M_TILES) __syncthreads();
    }
    if constexpr (LINKED) link_tail(tail);
#else
    (void)list; (void)units; (void)vectors; (void)stage; (void)output; (void)tail;
#endif
}

// ---- Multi-tile T = 4 tiles (128 threads = 64 rows/block) for large matrices ----
// Both USE_LDS == true and USE_LDS == false use 128 threads (4 waves/WG) so RDNA4 reaches 64 waves/WGP
// (32-thread 1-wave WGs were previously hard-capped at 16 WGs/WGP = 25% wave occupancy!).
template <int V, bool LINKED, bool USE_LDS>
__global__ void __launch_bounds__(128) q8_soa_sdot4_mtile_kernel(
    Q8SoaGemvList list,
    uint32_t total_tiles,
    size_t units,
    const float* __restrict__ input,
    size_t input_offset,
    size_t input_stride,
    const uint32_t* __restrict__ global_stage,
    size_t stride_words,
    float* __restrict__ output,
    LinkTail tail) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const size_t groups = units * 2;
    const uint32_t* stage = global_stage;
    if constexpr (USE_LDS) {
        extern __shared__ __align__(16) uint32_t lds[];
        q8_soa_stage_lds<V>(input, input_offset, input_stride, groups, stride_words, lds);
        stage = lds;
    }

    const unsigned wave = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const uint32_t blk_tile = blockIdx.x * 4u + wave;
    if (blk_tile < total_tiles) {
        const Q8SoaGemvItem it = list.items[q8_soa_find_item(list, blk_tile)];
        const size_t local_tile = size_t(blk_tile - it.tile_start);
        const unsigned r = lane & 15u;
        const unsigned half = lane >> 4;
        const size_t row = local_tile * Q8_SOA_TILE_ROWS + size_t(r);

        float acc[V];
        #pragma unroll
        for (int v = 0; v < V; ++v) acc[v] = 0.0f;

        const uint8_t* tb = it.data + (local_tile * units) * Q8_SOA_UNIT_BYTES;
        for (size_t u = 0; u < units; ++u) {
            const uint8_t* utb = tb + u * Q8_SOA_UNIT_BYTES;
            const uint32_t dp = *reinterpret_cast<const uint32_t*>(utb + size_t(r) * 4);
            const uint4 q0 = *reinterpret_cast<const uint4*>(utb + 64 + size_t(lane) * 16);
            const uint4 q1 = *reinterpret_cast<const uint4*>(utb + 576 + size_t(lane) * 16);
            const float dw = q8_soa_half(half ? (dp >> 16) : (dp & 0xffffu));
            const size_t g = 2 * u + size_t(half);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const uint32_t* xq_v = stage + size_t(v) * stride_words;
                const float* xd_v = reinterpret_cast<const float*>(xq_v + groups * 8);
                const uint4* xp = reinterpret_cast<const uint4*>(xq_v + g * 8);
                const int dot = q8_soa_dot8(q0, q1, xp[0], xp[1]);
                acc[v] = fmaf(dw * xd_v[g], float(dot), acc[v]);
            }
        }

        GemvResidual res = list.residual;
        float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
        bool sent64 = false;
        if constexpr (LINKED) {
            const size_t stride = list.output_stride ? size_t(list.output_stride) : size_t(it.rows);
            if (!res.hidden && !res.gate && ((stride & 1u) == 0u) && ((it.output_offset & 1u) == 0u) &&
                ((uintptr_t(peer_slot) & 7u) == 0u)) {
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    const float val = acc[v] + __shfl_xor(acc[v], 16, 32);
                    const size_t idx = size_t(it.output_offset) + row + size_t(v) * stride;
                    if (half == 0u) output[idx] = val;
                    const float odd_val = __shfl_xor(val, 1, 32);
                    if (half == 0u && (r & 1u) == 0u) {
                        const uint64_t packed = uint64_t(__float_as_uint(val)) | (uint64_t(__float_as_uint(odd_val)) << 32);
                        link_send64(peer_slot + idx, packed);
                    }
                }
                sent64 = true;
            }
        }
        if (!sent64) {
            if constexpr (LINKED) res.peer = peer_slot;
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float total = acc[v] + __shfl_xor(acc[v], 16, 32);
                if (half == 0u) {
                    q8_soa_store_vec(it, row, v, total, output, list.output_stride, res, list.relu_clamp);
                }
            }
        }
    }
    if constexpr (LINKED) link_tail(tail);
#else
    (void)list; (void)total_tiles; (void)units; (void)input; (void)input_offset; (void)input_stride;
    (void)global_stage; (void)stride_words; (void)output; (void)tail;
#endif
}

// Runtime-V (9 <= vectors <= 64, M_TILES in {1, 2, 3, 4}) multi-tile INT8 WMMA kernel:
// 4 waves/WG (128 threads = 64 rows/WG), 0 B LDS, 1x coalesced Q8_0 SoA weight read, 0-ULP parity with sdot4.
template <bool LINKED, int M_TILES>
__global__ void __launch_bounds__(128) q8_soa_wmma_mtile_kernel(
    Q8SoaGemvList list,
    uint32_t total_tiles,
    size_t units,
    int vectors,
    const uint32_t* __restrict__ stage,
    float* __restrict__ output,
    LinkTail tail) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const size_t groups = units * 2;
    const size_t tile_words = groups * 144u;
    const unsigned wave = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const uint32_t blk_tile = blockIdx.x * 4u + wave;
    if (blk_tile < total_tiles) {
        const Q8SoaGemvItem it = list.items[q8_soa_find_item(list, blk_tile)];
        const size_t local_tile = size_t(blk_tile - it.tile_start);
        const unsigned r = lane & 15u;
        const unsigned g = lane >> 4;
        const size_t row = local_tile * Q8_SOA_TILE_ROWS + size_t(r);
        const uint8_t* tb = it.data + (local_tile * units) * Q8_SOA_UNIT_BYTES;
        GemvResidual res = list.residual;
        if constexpr (LINKED) res.peer = link_tail_slot(tail);

        float even[M_TILES][8];
        float odd[M_TILES][8];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { even[mt][i] = 0.0f; odd[mt][i] = 0.0f; }
        }

        for (size_t u = 0; u < units; ++u) {
            const uint8_t* utb = tb + u * Q8_SOA_UNIT_BYTES;
            const uint32_t dp = *reinterpret_cast<const uint32_t*>(utb + size_t(r) * 4);
            const float dw0 = q8_soa_half(dp & 0xffffu);
            const float dw1 = q8_soa_half(dp >> 16);
            const uint2 w0_lo = *reinterpret_cast<const uint2*>(utb + 64 + size_t(r) * 16 + size_t(g) * 8);
            const uint2 w0_hi = *reinterpret_cast<const uint2*>(utb + 576 + size_t(r) * 16 + size_t(g) * 8);
            const uint2 w1_lo = *reinterpret_cast<const uint2*>(utb + 64 + size_t(16 + r) * 16 + size_t(g) * 8);
            const uint2 w1_hi = *reinterpret_cast<const uint2*>(utb + 576 + size_t(16 + r) * 16 + size_t(g) * 8);
            const size_t g0 = 2 * u;
            const size_t g1 = g0 + 1;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t* stage_mt = stage + size_t(mt) * tile_words;
                const float* xd_mt = reinterpret_cast<const float*>(stage_mt + groups * 128u);
                const uint32_t* pa0 = stage_mt + (g0 * 16 + size_t(r)) * 8 + size_t(g) * 2;
                const uint2 a0_lo = *reinterpret_cast<const uint2*>(pa0);
                const uint2 a0_hi = *reinterpret_cast<const uint2*>(pa0 + 4);
                q8_soa_i32x8 dot0 = {};
                dot0 = q8_soa_wmma_iu8(a0_lo, w0_lo, dot0);
                dot0 = q8_soa_wmma_iu8(a0_hi, w0_hi, dot0);
                const float* pxd0 = xd_mt + g0 * 16 + size_t(g) * 8;
                const float4 d0a = *reinterpret_cast<const float4*>(pxd0);
                const float4 d0b = *reinterpret_cast<const float4*>(pxd0 + 4);
                even[mt][0] = fmaf(dw0 * d0a.x, float(dot0[0]), even[mt][0]);
                even[mt][1] = fmaf(dw0 * d0a.y, float(dot0[1]), even[mt][1]);
                even[mt][2] = fmaf(dw0 * d0a.z, float(dot0[2]), even[mt][2]);
                even[mt][3] = fmaf(dw0 * d0a.w, float(dot0[3]), even[mt][3]);
                even[mt][4] = fmaf(dw0 * d0b.x, float(dot0[4]), even[mt][4]);
                even[mt][5] = fmaf(dw0 * d0b.y, float(dot0[5]), even[mt][5]);
                even[mt][6] = fmaf(dw0 * d0b.z, float(dot0[6]), even[mt][6]);
                even[mt][7] = fmaf(dw0 * d0b.w, float(dot0[7]), even[mt][7]);

                const uint32_t* pa1 = stage_mt + (g1 * 16 + size_t(r)) * 8 + size_t(g) * 2;
                const uint2 a1_lo = *reinterpret_cast<const uint2*>(pa1);
                const uint2 a1_hi = *reinterpret_cast<const uint2*>(pa1 + 4);
                q8_soa_i32x8 dot1 = {};
                dot1 = q8_soa_wmma_iu8(a1_lo, w1_lo, dot1);
                dot1 = q8_soa_wmma_iu8(a1_hi, w1_hi, dot1);
                const float* pxd1 = xd_mt + g1 * 16 + size_t(g) * 8;
                const float4 d1a = *reinterpret_cast<const float4*>(pxd1);
                const float4 d1b = *reinterpret_cast<const float4*>(pxd1 + 4);
                odd[mt][0] = fmaf(dw1 * d1a.x, float(dot1[0]), odd[mt][0]);
                odd[mt][1] = fmaf(dw1 * d1a.y, float(dot1[1]), odd[mt][1]);
                odd[mt][2] = fmaf(dw1 * d1a.z, float(dot1[2]), odd[mt][2]);
                odd[mt][3] = fmaf(dw1 * d1a.w, float(dot1[3]), odd[mt][3]);
                odd[mt][4] = fmaf(dw1 * d1b.x, float(dot1[4]), odd[mt][4]);
                odd[mt][5] = fmaf(dw1 * d1b.y, float(dot1[5]), odd[mt][5]);
                odd[mt][6] = fmaf(dw1 * d1b.z, float(dot1[6]), odd[mt][6]);
                odd[mt][7] = fmaf(dw1 * d1b.w, float(dot1[7]), odd[mt][7]);
                if constexpr (M_TILES >= 2) __builtin_amdgcn_sched_barrier(0);
            }
        }

        float* peer_slot = LINKED ? res.peer : nullptr;
        const size_t stride = list.output_stride ? size_t(list.output_stride) : size_t(it.rows);
        const bool use_send64 = LINKED && !res.hidden && !res.gate && !(list.relu_clamp > 0.0f) &&
            ((stride & 1u) == 0u) && ((it.output_offset & 1u) == 0u) && ((uintptr_t(peer_slot) & 7u) == 0u);

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v = mt * 16 + int(g) * 8 + i;
                const float total = even[mt][i] + odd[mt][i];
                if constexpr (LINKED) {
                    if (use_send64) {
                        const float odd_val = __shfl_xor(total, 1, 32);
                        if (v < vectors) {
                            const size_t idx = size_t(it.output_offset) + row + size_t(v) * stride;
                            output[idx] = total;
                            if ((r & 1u) == 0u) {
                                const uint64_t packed =
                                    uint64_t(__float_as_uint(total)) | (uint64_t(__float_as_uint(odd_val)) << 32);
                                link_send64(peer_slot + idx, packed);
                            }
                        }
                    } else if (v < vectors) {
                        q8_soa_store_vec(it, row, v, total, output, list.output_stride, res, list.relu_clamp);
                    }
                } else if (v < vectors) {
                    q8_soa_store_vec(it, row, v, total, output, list.output_stride, res, list.relu_clamp);
                }
            }
        }
    }
    if constexpr (LINKED) link_tail(tail);
#else
    (void)list; (void)total_tiles; (void)units; (void)vectors; (void)stage; (void)output; (void)tail;
#endif
}

template <bool LINKED>
inline void launch_q8_soa_group(
    Device& d,
    const Q8SoaGemvList& glist,
    unsigned total_tiles,
    size_t cols,
    const float* input,
    size_t input_offset,
    size_t input_stride,
    size_t vectors,
    float* output,
    const LinkTail& lt) {
    const size_t groups = cols / 32;
    const size_t units = cols / 64;
    const size_t stride_words = (groups * 9 + 3) & ~size_t(3);
    const size_t stage_bytes = vectors * stride_words * sizeof(uint32_t);
    const bool use_kwave8 = (total_tiles <= 256u && units >= 16);
    const bool use_lds = (vectors <= 8 && stage_bytes <= Q8_SOA_LDS_LIMIT);
    const bool use_wmma = (vectors > 8);

    const uint32_t* stage = nullptr;
    if (use_wmma) {
        const size_t m_tiles = (vectors + 15) / 16;
        const size_t total_items = m_tiles * size_t(16) * groups;
        q8_soa_quantize_wmma_kernel<<<unsigned((total_items + 255) / 256), 256, 0, d.stream>>>(
            input, input_offset, input_stride, groups, vectors, m_tiles, d.q8_stage);
        check(hipGetLastError());
        stage = d.q8_stage;
        d.q4k_prepacked_input = nullptr;
        d.q4k_prepacked_cols = 0;
    } else if (!use_lds) {
        const size_t total_g = vectors * groups;
        q8_soa_quantize_kernel<<<unsigned((total_g + 255) / 256), 256, 0, d.stream>>>(
            input, input_offset, input_stride, groups, vectors, stride_words, d.q8_stage);
        check(hipGetLastError());
        stage = d.q8_stage;
        d.q4k_prepacked_input = nullptr;
        d.q4k_prepacked_cols = 0;
    }

    if (use_kwave8) {
        if (use_lds) {
            #define SD_Q8_KW_LDS(NV) q8_soa_sdot4_kwave8_kernel<NV, LINKED, true><<<total_tiles, 256, stage_bytes, d.stream>>>(glist, units, input, input_offset, input_stride, nullptr, stride_words, output, lt)
            switch (vectors) {
                case 1: SD_Q8_KW_LDS(1); break;
                case 2: SD_Q8_KW_LDS(2); break;
                case 3: SD_Q8_KW_LDS(3); break;
                case 4: SD_Q8_KW_LDS(4); break;
                case 5: SD_Q8_KW_LDS(5); break;
                case 6: SD_Q8_KW_LDS(6); break;
                case 7: SD_Q8_KW_LDS(7); break;
                default: SD_Q8_KW_LDS(8); break;
            }
            #undef SD_Q8_KW_LDS
        } else if (vectors <= 8) {
            #define SD_Q8_KW_GLB(NV) q8_soa_sdot4_kwave8_kernel<NV, LINKED, false><<<total_tiles, 256, 0, d.stream>>>(glist, units, nullptr, 0, 0, stage, stride_words, output, lt)
            switch (vectors) {
                case 1: SD_Q8_KW_GLB(1); break;
                case 2: SD_Q8_KW_GLB(2); break;
                case 3: SD_Q8_KW_GLB(3); break;
                case 4: SD_Q8_KW_GLB(4); break;
                case 5: SD_Q8_KW_GLB(5); break;
                case 6: SD_Q8_KW_GLB(6); break;
                case 7: SD_Q8_KW_GLB(7); break;
                default: SD_Q8_KW_GLB(8); break;
            }
            #undef SD_Q8_KW_GLB
        } else if (vectors <= 16) {
            q8_soa_wmma_kwave8_kernel<LINKED, 1><<<total_tiles, 256, 0, d.stream>>>(
                glist, units, int(vectors), stage, output, lt);
        } else if (vectors <= 32) {
            q8_soa_wmma_kwave8_kernel<LINKED, 2><<<total_tiles, 256, 0, d.stream>>>(
                glist, units, int(vectors), stage, output, lt);
        } else if (vectors <= 48) {
            q8_soa_wmma_kwave8_kernel<LINKED, 3><<<total_tiles, 256, 0, d.stream>>>(
                glist, units, int(vectors), stage, output, lt);
        } else {
            q8_soa_wmma_kwave8_kernel<LINKED, 4><<<total_tiles, 256, 0, d.stream>>>(
                glist, units, int(vectors), stage, output, lt);
        }
    } else {
        const unsigned blocks = (total_tiles + 3u) / 4u;
        if (use_lds) {
            #define SD_Q8_MT_LDS(NV) q8_soa_sdot4_mtile_kernel<NV, LINKED, true><<<blocks, 128, stage_bytes, d.stream>>>(glist, total_tiles, units, input, input_offset, input_stride, nullptr, stride_words, output, lt)
            switch (vectors) {
                case 1: SD_Q8_MT_LDS(1); break;
                case 2: SD_Q8_MT_LDS(2); break;
                case 3: SD_Q8_MT_LDS(3); break;
                case 4: SD_Q8_MT_LDS(4); break;
                case 5: SD_Q8_MT_LDS(5); break;
                case 6: SD_Q8_MT_LDS(6); break;
                case 7: SD_Q8_MT_LDS(7); break;
                default: SD_Q8_MT_LDS(8); break;
            }
            #undef SD_Q8_MT_LDS
        } else if (vectors <= 8) {
            #define SD_Q8_MT_GLB(NV) q8_soa_sdot4_mtile_kernel<NV, LINKED, false><<<blocks, 128, 0, d.stream>>>(glist, total_tiles, units, nullptr, 0, 0, stage, stride_words, output, lt)
            switch (vectors) {
                case 1: SD_Q8_MT_GLB(1); break;
                case 2: SD_Q8_MT_GLB(2); break;
                case 3: SD_Q8_MT_GLB(3); break;
                case 4: SD_Q8_MT_GLB(4); break;
                case 5: SD_Q8_MT_GLB(5); break;
                case 6: SD_Q8_MT_GLB(6); break;
                case 7: SD_Q8_MT_GLB(7); break;
                default: SD_Q8_MT_GLB(8); break;
            }
            #undef SD_Q8_MT_GLB
        } else if (vectors <= 16) {
            q8_soa_wmma_mtile_kernel<LINKED, 1><<<blocks, 128, 0, d.stream>>>(
                glist, total_tiles, units, int(vectors), stage, output, lt);
        } else if (vectors <= 32) {
            q8_soa_wmma_mtile_kernel<LINKED, 2><<<blocks, 128, 0, d.stream>>>(
                glist, total_tiles, units, int(vectors), stage, output, lt);
        } else if (vectors <= 48) {
            q8_soa_wmma_mtile_kernel<LINKED, 3><<<blocks, 128, 0, d.stream>>>(
                glist, total_tiles, units, int(vectors), stage, output, lt);
        } else {
            q8_soa_wmma_mtile_kernel<LINKED, 4><<<blocks, 128, 0, d.stream>>>(
                glist, total_tiles, units, int(vectors), stage, output, lt);
        }
    }
    check(hipGetLastError());
}

} // namespace

bool q8_can_repack_soa_min(const Device& d, const uint8_t* ptr, size_t rows, size_t cols, size_t min_rows) {
    if (!d.rdna4 || !ptr || rows < min_rows || (rows % Q8_SOA_TILE_ROWS) != 0 || !cols || (cols % 256) != 0) {
        return false;
    }
    if (q8_is_soa_exact(d, ptr, rows, cols)) {
        return true;
    }
    if (d.op_recording || !d.q8_stage || d.q8_stage_bytes < 256u * 1024u ||
        d.stream == d.side_stream || d.stream == d.helper_stream) {
        return false;
    }
    if (d.q8_no_repack.find(ptr) != d.q8_no_repack.end()) {
        return false;
    }
    const size_t units = cols / 64;
    const size_t num_tiles = rows / Q8_SOA_TILE_ROWS;
    const size_t tile_bytes = units * Q8_SOA_UNIT_BYTES;
    const size_t total_bytes = num_tiles * tile_bytes;
    if (soa_range_overlaps_any(d, ptr, total_bytes)) {
        return false;
    }
    if (tile_bytes > d.q8_stage_bytes) {
        return false;
    }
    if (d.host_states.find(const_cast<uint8_t*>(ptr)) != d.host_states.end()) {
        return false;
    }
    const auto alloc = d.allocations.find(const_cast<uint8_t*>(ptr));
    if (alloc == d.allocations.end() || alloc->second < total_bytes) {
        return false;
    }
    const auto up = d.uploaded.find(ptr);
    return up != d.uploaded.end() && up->second >= total_bytes;
}

bool q8_can_repack_soa(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    return q8_can_repack_soa_min(d, ptr, rows, cols, 512);
}

bool q8_maybe_repack_soa_min(Device& d, const uint8_t* ptr, size_t rows, size_t cols, size_t min_rows) {
    if (!q8_can_repack_soa_min(d, ptr, rows, cols, min_rows)) {
        return false;
    }
    if (q8_is_soa_exact(d, ptr, rows, cols)) {
        return true;
    }
    const size_t units = cols / 64;
    const size_t num_tiles = rows / Q8_SOA_TILE_ROWS;
    const size_t tile_bytes = units * Q8_SOA_UNIT_BYTES;
    uint8_t* dst_mut = const_cast<uint8_t*>(ptr);
    uint8_t* tmp = reinterpret_cast<uint8_t*>(d.q8_stage);
    const size_t batch_tiles = std::min(num_tiles, d.q8_stage_bytes / tile_bytes);
    for (size_t t0 = 0; t0 < num_tiles; t0 += batch_tiles) {
        const size_t cnt = std::min(batch_tiles, num_tiles - t0);
        const size_t off = t0 * tile_bytes;
        q8_repack_soa_strip_kernel<<<unsigned(cnt * units), 32, 0, d.stream>>>(
            dst_mut + off, tmp, units);
        check(hipGetLastError());
        check(hipMemcpyAsync(dst_mut + off, tmp, cnt * tile_bytes, hipMemcpyDeviceToDevice, d.stream));
    }
    d.q8_soa.emplace(ptr, Device::Q4kSoaMeta{rows, cols});
    soa_invalidate_graphs(d);
    d.q4k_prepacked_input = nullptr;
    d.q4k_prepacked_cols = 0;
    return true;
}

bool q8_maybe_repack_soa(Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    return q8_maybe_repack_soa_min(d, ptr, rows, cols, 512);
}

bool q8_gemv_soa_try(Device& d, const FixedGemv& list, const float* input, size_t vectors,
                     float* output, const LinkTail* tail, float relu_clamp) {
    if (!d.rdna4 || !d.q8_stage || d.q8_soa.empty() || !list.count || !vectors || vectors > 64 ||
        d.stream == d.side_stream || d.stream == d.helper_stream || (tail && list.count != 1)) {
        return false;
    }
    if (list.items[0].matrix.kind != 8) return false;
    if (vectors > 1 && (list.input_stride % 4) != 0) return false;

    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (m.kind != 8 || !m.rows || (m.rows % Q8_SOA_TILE_ROWS) != 0 || !m.cols || (m.cols % 256) != 0) {
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(input + m.input_offset) % 16) != 0) {
            return false;
        }
        const size_t groups = m.cols / 32;
        const size_t stride_words = (groups * 9 + 3) & ~size_t(3);
        const size_t stage_bytes = (vectors > 8)
            ? (((vectors + 15) / 16) * groups * 144u * sizeof(uint32_t))
            : (vectors * stride_words * sizeof(uint32_t));
        if (stage_bytes > d.q8_stage_bytes) return false;
        if (!q8_is_soa_range(d, m.data, m.rows, m.cols)) {
            return false;
        }
    }

    bool done[gemv_fixed_items]{};
    const LinkTail lt = tail ? *tail : LinkTail{};
    for (unsigned i = 0; i < list.count; ++i) {
        if (done[i]) continue;
        const size_t in_off = list.items[i].matrix.input_offset;
        const size_t cols = list.items[i].matrix.cols;
        Q8SoaGemvList glist{};
        glist.output_stride = list.output_stride;
        glist.residual = list.residual;
        glist.relu_clamp = relu_clamp;
        unsigned total_tiles = 0;
        for (unsigned j = i; j < list.count; ++j) {
            const Matrix& mj = list.items[j].matrix;
            if (!done[j] && mj.input_offset == in_off && mj.cols == cols) {
                const unsigned t_cnt = unsigned(mj.rows / Q8_SOA_TILE_ROWS);
                glist.items[glist.count++] = {
                    mj.data, uint32_t(mj.rows), uint32_t(mj.output_offset), total_tiles, total_tiles + t_cnt
                };
                total_tiles += t_cnt;
                done[j] = true;
            }
        }
        if (tail) {
            launch_q8_soa_group<true>(d, glist, total_tiles, cols, input, in_off, list.input_stride, vectors, output, lt);
        } else {
            launch_q8_soa_group<false>(d, glist, total_tiles, cols, input, in_off, list.input_stride, vectors, output, lt);
        }
    }
    return true;
}

bool q8_repack_soa_16row(Device& d, uint8_t* data, size_t rows, size_t cols, void* tmp_scratch, size_t tmp_bytes) {
    if (!d.rdna4 || !data || !tmp_scratch || !rows || (rows % Q8_SOA_TILE_ROWS) != 0 || !cols || (cols % 256) != 0) {
        return false;
    }
    const size_t units = cols / 64;
    const size_t num_tiles = rows / Q8_SOA_TILE_ROWS;
    const size_t tile_bytes = units * Q8_SOA_UNIT_BYTES;
    if (tmp_bytes < tile_bytes) {
        return false;
    }
    uint8_t* tmp = static_cast<uint8_t*>(tmp_scratch);
    const size_t batch_tiles = std::min(num_tiles, tmp_bytes / tile_bytes);
    for (size_t t0 = 0; t0 < num_tiles; t0 += batch_tiles) {
        const size_t cnt = std::min(batch_tiles, num_tiles - t0);
        const size_t off = t0 * tile_bytes;
        q8_repack_soa_strip_kernel<<<unsigned(cnt * units), 32, 0, d.stream>>>(data + off, tmp, units);
        check(hipGetLastError());
        check(hipMemcpyAsync(data + off, tmp, cnt * tile_bytes, hipMemcpyDeviceToDevice, d.stream));
    }
    return true;
}

void q8_soa_gemv_prestaged(Device& d, const FixedGemv& list, size_t vectors, const uint32_t* stage,
                           float* output, const LinkTail* tail, float relu_clamp) {
    if (!d.rdna4 || !list.count || !vectors || vectors > 64 || !stage) {
        throw std::runtime_error("invalid prestaged Q8_0 SoA GEMV arguments");
    }
    const size_t cols = list.items[0].matrix.cols;
    const size_t groups = cols / 32;
    const size_t units = cols / 64;
    const size_t stride_words = (groups * 9 + 3) & ~size_t(3);
    Q8SoaGemvList glist{};
    glist.output_stride = list.output_stride;
    glist.residual = list.residual;
    glist.relu_clamp = relu_clamp;
    unsigned total_tiles = 0;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (m.kind != 8 || m.cols != cols || !m.rows || (m.rows % Q8_SOA_TILE_ROWS) != 0 || (cols % 256) != 0) {
            throw std::runtime_error("invalid prestaged Q8_0 SoA matrix geometry");
        }
        const unsigned t_cnt = unsigned(m.rows / Q8_SOA_TILE_ROWS);
        glist.items[glist.count++] = {
            m.data, uint32_t(m.rows), uint32_t(m.output_offset), total_tiles, total_tiles + t_cnt
        };
        total_tiles += t_cnt;
    }
    const bool use_kwave8 = (total_tiles <= 256u && units >= 16);
    const LinkTail lt = tail ? *tail : LinkTail{};
    auto dispatch = [&](auto linked_tag) {
        constexpr bool LINKED = decltype(linked_tag)::value;
        if (use_kwave8) {
            if (vectors <= 8) {
                #define SD_Q8P_KW(NV) q8_soa_sdot4_kwave8_kernel<NV, LINKED, false><<<total_tiles, 256, 0, d.stream>>>(glist, units, nullptr, 0, 0, stage, stride_words, output, lt)
                switch (vectors) {
                    case 1: SD_Q8P_KW(1); break;
                    case 2: SD_Q8P_KW(2); break;
                    case 3: SD_Q8P_KW(3); break;
                    case 4: SD_Q8P_KW(4); break;
                    case 5: SD_Q8P_KW(5); break;
                    case 6: SD_Q8P_KW(6); break;
                    case 7: SD_Q8P_KW(7); break;
                    default: SD_Q8P_KW(8); break;
                }
                #undef SD_Q8P_KW
            } else if (vectors <= 16) {
                q8_soa_wmma_kwave8_kernel<LINKED, 1><<<total_tiles, 256, 0, d.stream>>>(glist, units, int(vectors), stage, output, lt);
            } else if (vectors <= 32) {
                q8_soa_wmma_kwave8_kernel<LINKED, 2><<<total_tiles, 256, 0, d.stream>>>(glist, units, int(vectors), stage, output, lt);
            } else if (vectors <= 48) {
                q8_soa_wmma_kwave8_kernel<LINKED, 3><<<total_tiles, 256, 0, d.stream>>>(glist, units, int(vectors), stage, output, lt);
            } else {
                q8_soa_wmma_kwave8_kernel<LINKED, 4><<<total_tiles, 256, 0, d.stream>>>(glist, units, int(vectors), stage, output, lt);
            }
        } else {
            const unsigned blocks = (total_tiles + 3u) / 4u;
            if (vectors <= 8) {
                #define SD_Q8P_MT(NV) q8_soa_sdot4_mtile_kernel<NV, LINKED, false><<<blocks, 128, 0, d.stream>>>(glist, total_tiles, units, nullptr, 0, 0, stage, stride_words, output, lt)
                switch (vectors) {
                    case 1: SD_Q8P_MT(1); break;
                    case 2: SD_Q8P_MT(2); break;
                    case 3: SD_Q8P_MT(3); break;
                    case 4: SD_Q8P_MT(4); break;
                    case 5: SD_Q8P_MT(5); break;
                    case 6: SD_Q8P_MT(6); break;
                    case 7: SD_Q8P_MT(7); break;
                    default: SD_Q8P_MT(8); break;
                }
                #undef SD_Q8P_MT
            } else if (vectors <= 16) {
                q8_soa_wmma_mtile_kernel<LINKED, 1><<<blocks, 128, 0, d.stream>>>(glist, total_tiles, units, int(vectors), stage, output, lt);
            } else if (vectors <= 32) {
                q8_soa_wmma_mtile_kernel<LINKED, 2><<<blocks, 128, 0, d.stream>>>(glist, total_tiles, units, int(vectors), stage, output, lt);
            } else if (vectors <= 48) {
                q8_soa_wmma_mtile_kernel<LINKED, 3><<<blocks, 128, 0, d.stream>>>(glist, total_tiles, units, int(vectors), stage, output, lt);
            } else {
                q8_soa_wmma_mtile_kernel<LINKED, 4><<<blocks, 128, 0, d.stream>>>(glist, total_tiles, units, int(vectors), stage, output, lt);
            }
        }
    };
    if (tail) dispatch(std::true_type{});
    else dispatch(std::false_type{});
    check(hipGetLastError());
}

#else

// ---- CUDA 16-row SoA Q8_0 repacking + Tier 0 0-ULP __dp4a (V=1..4) / zero-LDS MMA (V=5..64) ----
namespace {

constexpr size_t Q8_SOA_CUDA_LDS_LIMIT = 24u * 1024u;

__device__ __forceinline__ uint4 q8_cuda_load_u4_u2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return make_uint4(
        uint32_t(h[0]) | (uint32_t(h[1]) << 16),
        uint32_t(h[2]) | (uint32_t(h[3]) << 16),
        uint32_t(h[4]) | (uint32_t(h[5]) << 16),
        uint32_t(h[6]) | (uint32_t(h[7]) << 16));
}

__global__ void __launch_bounds__(32) q8_repack_soa_strip_kernel_cuda(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, size_t units) {
    const size_t blk = size_t(blockIdx.x);
    const size_t t_local = blk / units;
    const size_t u = blk % units;
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row_bytes = units * 68u;

    const uint8_t* src_blk = src + (t_local * Q8_SOA_TILE_ROWS + size_t(r)) * row_bytes + (2 * u + size_t(half)) * 34u;
    uint8_t* dst_tb = dst + (t_local * units + u) * Q8_SOA_UNIT_BYTES;

    const uint32_t d_this = uint32_t(*reinterpret_cast<const uint16_t*>(src_blk));
    const uint32_t d_other = __shfl_xor(d_this, 16, 32);
    if (half == 0u) {
        reinterpret_cast<uint32_t*>(dst_tb)[r] = d_this | (d_other << 16);
    }
    *reinterpret_cast<uint4*>(dst_tb + 64u + size_t(lane) * 16u) = q8_cuda_load_u4_u2(src_blk + 2u);
    *reinterpret_cast<uint4*>(dst_tb + 576u + size_t(lane) * 16u) = q8_cuda_load_u4_u2(src_blk + 18u);
}

__global__ void __launch_bounds__(256) q8_soa_cuda_quantize_kernel(
    const float* __restrict__ input, size_t input_offset, size_t input_stride,
    size_t groups, size_t vectors, size_t stride_words, uint32_t* __restrict__ stage) {
    SD_KERNEL_ACQUIRE;
    const size_t vg = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vg >= vectors * groups) return;
    const size_t v = vg / groups;
    const size_t g = vg % groups;
    uint32_t* xq_v = stage + v * stride_words;
    float* xd_v = reinterpret_cast<float*>(xq_v + groups * 8u);
    gemv_q8_group(input + input_offset + v * input_stride + g * 32u, xq_v + g * 8u, xd_v + g, nullptr);
}

struct Q8CudaGemvItem {
    Matrix matrix;
    uint32_t first_tile;
};

struct Q8CudaGemvList {
    Q8CudaGemvItem items[gemv_fixed_items];
    uint32_t count;
    uint32_t input_stride;
    uint32_t output_stride;
    GemvResidual residual;
    float relu_clamp;
};

__device__ __forceinline__ void q8_soa_cuda_store(
    const Matrix& m, size_t row, int v, float total, float* output,
    uint32_t output_stride, const GemvResidual& residual, float relu_clamp) {
    if (!residual.hidden) {
        float value = residual.gate ? total * (1.0f / (1.0f + expf(-residual.gate[v]))) : total;
        if (relu_clamp > 0.0f) {
            if (value <= 0.0f) {
                value = 0.0f;
            } else {
                const float c = relu_clamp * tanhf(value / relu_clamp);
                value = c * c;
            }
        }
        const size_t stride = output_stride ? size_t(output_stride) : m.rows;
        const size_t idx = m.output_offset + row + size_t(v) * stride;
        output[idx] = value;
        if (residual.peer) link_send(residual.peer + idx, value);
        return;
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        residual.hidden[size_t(v) * residual.hidden_stride + size_t(s) * m.rows + row] +=
            residual.mix[size_t(v) * residual.mix_stride + m.rows + size_t(s)] * total;
    }
}

template<int V>
__device__ __forceinline__ void q8_soa_cuda_unit_dot(
    const Matrix& m, size_t local_tile, size_t unit, size_t groups,
    const uint32_t* __restrict__ stage, size_t stride_words, float (&sum)[V]) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t n_sb = m.cols / 64u;
    const size_t sb = unit / 2u;
    const unsigned bh = unsigned(unit & 1u);
    const uint8_t* tb = m.data + (local_tile * n_sb + sb) * Q8_SOA_UNIT_BYTES;
    const uint4 qv = gemv_ldg(reinterpret_cast<const uint4*>(tb + (half ? 576u : 64u) + size_t(bh * 16u + r) * 16u));

    int dots[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const uint4 xv = *reinterpret_cast<const uint4*>(stage + size_t(v) * stride_words + unit * 8u + half * 4u);
        int d = __dp4a(int(qv.x), int(xv.x), 0);
        d = __dp4a(int(qv.y), int(xv.y), d);
        d = __dp4a(int(qv.z), int(xv.z), d);
        d = __dp4a(int(qv.w), int(xv.w), d);
        dots[v] = d + __shfl_xor(d, 16, 32);
    }
    if (half == 0u) {
        const uint32_t dp = __ldg(reinterpret_cast<const uint32_t*>(tb) + r);
        const float wd = gemv_half(bh ? (dp >> 16) : (dp & 0xffffu));
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float xd = reinterpret_cast<const float*>(stage + size_t(v) * stride_words + groups * 8u)[unit];
            sum[v] = __fadd_rn(sum[v], __fmul_rn(__fmul_rn(wd, xd), float(dots[v])));
        }
    }
}

template<unsigned LANES, int V, bool USE_GLOBAL, bool LINKED>
__global__ void __launch_bounds__((LANES == 32 ? 16 : LANES) * 32) q8_soa_cuda_gemv_kernel(
    Q8CudaGemvList list, const float* __restrict__ input, size_t input_offset,
    const uint32_t* __restrict__ global_stage, size_t stride_words, float* __restrict__ output, LinkTail tail) {
    SD_KERNEL_ACQUIRE;
    constexpr unsigned W = (LANES == 32u) ? 16u : LANES;
    extern __shared__ __align__(16) uint32_t lds_stage[];
    __shared__ float sh_red[W][16][V];

    const size_t tile = size_t(blockIdx.x);
    unsigned sel = 0u;
    for (unsigned i = 1u; i < list.count; ++i)
        if (list.items[i].first_tile <= tile) sel = i;
    const Q8CudaGemvItem& item = list.items[sel];
    const Matrix& m = item.matrix;
    const size_t local_tile = tile - size_t(item.first_tile);
    const size_t row0 = local_tile * Q8_SOA_TILE_ROWS;
    const size_t groups = m.cols / 32u;

    const uint32_t* stage = global_stage;
    if constexpr (!USE_GLOBAL) {
        for (size_t at = threadIdx.x; at < size_t(V) * groups; at += blockDim.x) {
            const size_t v = at / groups;
            const size_t g = at % groups;
            uint32_t* xq_v = lds_stage + v * stride_words;
            float* xd_v = reinterpret_cast<float*>(xq_v + groups * 8u);
            gemv_q8_group(input + input_offset + v * size_t(list.input_stride) + g * 32u,
                          xq_v + g * 8u, xd_v + g, nullptr);
        }
        __syncthreads();
        stage = lds_stage;
    }

    const unsigned wave = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;

    float sum_lo[V] = {};
    if constexpr (LANES == 32u) {
        float sum_hi[V] = {};
        for (size_t u_base = 0; u_base < groups; u_base += 32u) {
            if (u_base + wave < groups) q8_soa_cuda_unit_dot<V>(m, local_tile, u_base + wave, groups, stage, stride_words, sum_lo);
            if (u_base + 16u + wave < groups) q8_soa_cuda_unit_dot<V>(m, local_tile, u_base + 16u + wave, groups, stage, stride_words, sum_hi);
        }
        if (half == 0u) {
            #pragma unroll
            for (int v = 0; v < V; ++v) sum_lo[v] = __fadd_rn(sum_lo[v], sum_hi[v]);
        }
    } else {
        for (size_t u = wave; u < groups; u += LANES) {
            q8_soa_cuda_unit_dot<V>(m, local_tile, u, groups, stage, stride_words, sum_lo);
        }
    }

    if (half == 0u) {
        #pragma unroll
        for (int v = 0; v < V; ++v) sh_red[wave][r][v] = sum_lo[v];
    }
    __syncthreads();

    GemvResidual res = list.residual;
    if constexpr (LINKED) {
        if (tail.state) res.peer = link_tail_slot(tail);
    }
    constexpr unsigned total_out = 16u * unsigned(V);
    for (unsigned idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        const unsigned r_out = idx / unsigned(V);
        const unsigned v_out = idx % unsigned(V);
        const size_t row = row0 + size_t(r_out);
        if (row < m.rows) {
            float p[W];
            #pragma unroll
            for (unsigned s = 0; s < W; ++s) p[s] = sh_red[s][r_out][v_out];
            #pragma unroll
            for (unsigned step = W / 2u; step >= 1u; step >>= 1) {
                #pragma unroll
                for (unsigned s = 0; s < step; ++s) p[s] = __fadd_rn(p[s], p[s + step]);
            }
            q8_soa_cuda_store(m, row, int(v_out), p[0], output, list.output_stride, res, list.relu_clamp);
        }
    }
    if constexpr (LINKED) {
        if (tail.state) link_tail(tail);
    }
}

template<int V, bool USE_GLOBAL, bool LINKED>
void launch_q8_cuda_by_lanes(hipStream_t stream, unsigned lanes, unsigned tiles, size_t lds_bytes,
                             const Q8CudaGemvList& sub, const float* input, size_t input_offset,
                             const uint32_t* global_stage, size_t stride_words, float* output, const LinkTail& lt) {
    #define SD_Q8C_L(L) q8_soa_cuda_gemv_kernel<L, V, USE_GLOBAL, LINKED><<<tiles, (L == 32u ? 16u : L) * 32u, lds_bytes, stream>>>( \
        sub, input, input_offset, global_stage, stride_words, output, lt)
    switch (lanes) {
        case 2u: SD_Q8C_L(2u); break;
        case 4u: SD_Q8C_L(4u); break;
        case 8u: SD_Q8C_L(8u); break;
        case 16u: SD_Q8C_L(16u); break;
        default: SD_Q8C_L(32u); break;
    }
    #undef SD_Q8C_L
}

void launch_q8_cuda_group_v14(Device& d, const FixedGemv& grp, const float* input, size_t vectors,
                              const uint32_t* prestaged, float* output, const LinkTail* tail, float relu_clamp) {
    const size_t cols = grp.items[0].matrix.cols;
    const size_t input_offset = grp.items[0].matrix.input_offset;
    const size_t groups = cols / 32u;
    const size_t stride_words = (groups * 9u + 3u) & ~size_t(3u);
    const bool linked = (tail != nullptr);
    const LinkTail lt = tail ? *tail : LinkTail{};
    const size_t per_vec_bytes = stride_words * sizeof(uint32_t);
    const bool can_global = !prestaged && d.q8_stage && d.stream != d.side_stream && d.stream != d.helper_stream;
    const size_t max_chunk = (prestaged || can_global)
        ? 4u
        : std::max<size_t>(1u, std::min<size_t>(4u, Q8_SOA_CUDA_LDS_LIMIT / per_vec_bytes));

    for (size_t v0 = 0; v0 < vectors; v0 += max_chunk) {
        const size_t chunk = std::min<size_t>(max_chunk, vectors - v0);
        const float* in_ptr = input ? (input + v0 * size_t(grp.input_stride)) : nullptr;
        float* out_ptr = (output && grp.output_stride) ? (output + v0 * size_t(grp.output_stride)) : output;
        GemvResidual res = grp.residual;
        if (v0 > 0) {
            if (res.hidden) res.hidden += v0 * size_t(res.hidden_stride);
            if (res.mix) res.mix += v0 * size_t(res.mix_stride);
            if (res.gate) res.gate += v0;
        }
        const size_t lds_bytes = chunk * per_vec_bytes;
        const bool use_global = (prestaged != nullptr) || (lds_bytes > Q8_SOA_CUDA_LDS_LIMIT && can_global && lds_bytes <= d.q8_stage_bytes);
        if (!use_global && lds_bytes > Q8_SOA_CUDA_LDS_LIMIT) {
            throw std::runtime_error("CUDA Q8_0 SoA GEMV staging exceeds LDS and q8_stage capacity");
        }
        const uint32_t* glb = nullptr;
        if (prestaged) {
            glb = prestaged + v0 * stride_words;
        } else if (use_global) {
            const unsigned qblocks = unsigned((chunk * groups + 255u) / 256u);
            q8_soa_cuda_quantize_kernel<<<qblocks, 256, 0, d.stream>>>(
                in_ptr, input_offset, size_t(grp.input_stride), groups, chunk, stride_words, d.q8_stage);
            glb = d.q8_stage;
        }
        constexpr unsigned lane_set[5] = {2u, 4u, 8u, 16u, 32u};
        for (unsigned target_lanes : lane_set) {
            Q8CudaGemvList sub{};
            sub.input_stride = grp.input_stride;
            sub.output_stride = grp.output_stride;
            sub.residual = res;
            sub.relu_clamp = relu_clamp;
            uint32_t tiles = 0u;
            for (unsigned i = 0; i < grp.count; ++i) {
                if (grp.items[i].lanes == target_lanes) {
                    Matrix mi = grp.items[i].matrix;
                    if (!grp.output_stride && v0 > 0) mi.output_offset += v0 * mi.rows;
                    sub.items[sub.count++] = {mi, tiles};
                    tiles += uint32_t(mi.rows / Q8_SOA_TILE_ROWS);
                }
            }
            if (!sub.count) continue;
            const size_t dyn_lds = use_global ? 0u : lds_bytes;
            #define SD_Q8C_V(NV) \
                if (use_global) { \
                    if (linked) launch_q8_cuda_by_lanes<NV, true, true>(d.stream, target_lanes, tiles, 0u, sub, in_ptr, input_offset, glb, stride_words, out_ptr, lt); \
                    else launch_q8_cuda_by_lanes<NV, true, false>(d.stream, target_lanes, tiles, 0u, sub, in_ptr, input_offset, glb, stride_words, out_ptr, lt); \
                } else { \
                    if (linked) launch_q8_cuda_by_lanes<NV, false, true>(d.stream, target_lanes, tiles, dyn_lds, sub, in_ptr, input_offset, nullptr, stride_words, out_ptr, lt); \
                    else launch_q8_cuda_by_lanes<NV, false, false>(d.stream, target_lanes, tiles, dyn_lds, sub, in_ptr, input_offset, nullptr, stride_words, out_ptr, lt); \
                }
            switch (chunk) {
                case 1u: SD_Q8C_V(1) break;
                case 2u: SD_Q8C_V(2) break;
                case 3u: SD_Q8C_V(3) break;
                default: SD_Q8C_V(4) break;
            }
            #undef SD_Q8C_V
        }
    }
    check(hipGetLastError());
}

} // namespace

bool q8_can_repack_soa_min(const Device& d, const uint8_t* ptr, size_t rows, size_t cols, size_t min_rows) {
    if (!d.cuda_q8_soa_enabled || !(d.q8_decode || d.q8_wide)) return false;
    if (!ptr || rows < min_rows || (rows % Q8_SOA_TILE_ROWS) != 0 || !cols || (cols % 256u) != 0) return false;
    if (q8_is_soa_exact(d, ptr, rows, cols)) return true;
    if (d.op_recording || !d.q8_stage || d.q8_stage_bytes < 256u * 1024u ||
        d.stream == d.side_stream || d.stream == d.helper_stream) {
        return false;
    }
    if (d.q8_no_repack.find(ptr) != d.q8_no_repack.end()) return false;
    const size_t units = cols / 64u;
    const size_t num_tiles = rows / Q8_SOA_TILE_ROWS;
    const size_t tile_bytes = units * Q8_SOA_UNIT_BYTES;
    const size_t total_bytes = num_tiles * tile_bytes;
    if (soa_range_overlaps_any(d, ptr, total_bytes)) return false;
    if (tile_bytes > d.q8_stage_bytes) return false;
    if (d.host_states.find(const_cast<uint8_t*>(ptr)) != d.host_states.end()) return false;
    const auto alloc = d.allocations.find(const_cast<uint8_t*>(ptr));
    if (alloc == d.allocations.end() || alloc->second < total_bytes) return false;
    const auto up = d.uploaded.find(ptr);
    return up != d.uploaded.end() && up->second >= total_bytes;
}

bool q8_can_repack_soa(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    return q8_can_repack_soa_min(d, ptr, rows, cols, 512);
}

bool q8_maybe_repack_soa_min(Device& d, const uint8_t* ptr, size_t rows, size_t cols, size_t min_rows) {
    if (!q8_can_repack_soa_min(d, ptr, rows, cols, min_rows)) return false;
    if (q8_is_soa_exact(d, ptr, rows, cols)) return true;
    const size_t units = cols / 64u;
    const size_t num_tiles = rows / Q8_SOA_TILE_ROWS;
    const size_t tile_bytes = units * Q8_SOA_UNIT_BYTES;
    uint8_t* dst_mut = const_cast<uint8_t*>(ptr);
    uint8_t* tmp = reinterpret_cast<uint8_t*>(d.q8_stage);
    const size_t batch_tiles = std::min(num_tiles, d.q8_stage_bytes / tile_bytes);
    for (size_t t0 = 0; t0 < num_tiles; t0 += batch_tiles) {
        const size_t cnt = std::min(batch_tiles, num_tiles - t0);
        const size_t off = t0 * tile_bytes;
        q8_repack_soa_strip_kernel_cuda<<<unsigned(cnt * units), 32, 0, d.stream>>>(dst_mut + off, tmp, units);
        check(hipGetLastError());
        check(hipMemcpyAsync(dst_mut + off, tmp, cnt * tile_bytes, hipMemcpyDeviceToDevice, d.stream));
    }
    d.q8_soa.emplace(ptr, Device::Q4kSoaMeta{rows, cols});
    soa_invalidate_graphs(d);
    d.q4k_prepacked_input = nullptr;
    d.q4k_prepacked_cols = 0;
    return true;
}

bool q8_maybe_repack_soa(Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    return q8_maybe_repack_soa_min(d, ptr, rows, cols, 512);
}

bool q8_repack_soa_16row(Device& d, uint8_t* data, size_t rows, size_t cols, void* tmp_scratch, size_t tmp_bytes) {
    if (!d.cuda_q8_soa_enabled || !data || !tmp_scratch || !rows || (rows % Q8_SOA_TILE_ROWS) != 0 || !cols || (cols % 256u) != 0) {
        return false;
    }
    const size_t units = cols / 64u;
    const size_t num_tiles = rows / Q8_SOA_TILE_ROWS;
    const size_t tile_bytes = units * Q8_SOA_UNIT_BYTES;
    if (tmp_bytes < tile_bytes) return false;
    uint8_t* tmp = static_cast<uint8_t*>(tmp_scratch);
    const size_t batch_tiles = std::min(num_tiles, tmp_bytes / tile_bytes);
    for (size_t t0 = 0; t0 < num_tiles; t0 += batch_tiles) {
        const size_t cnt = std::min(batch_tiles, num_tiles - t0);
        const size_t off = t0 * tile_bytes;
        q8_repack_soa_strip_kernel_cuda<<<unsigned(cnt * units), 32, 0, d.stream>>>(data + off, tmp, units);
        check(hipGetLastError());
        check(hipMemcpyAsync(data + off, tmp, cnt * tile_bytes, hipMemcpyDeviceToDevice, d.stream));
    }
    return true;
}

bool q8_gemv_soa_try(Device& d, const FixedGemv& list_in, const float* input, size_t vectors,
                     float* output, const LinkTail* tail, float relu_clamp) {
    if (!d.cuda_q8_soa_enabled || !(d.q8_decode || d.q8_wide) || d.q8_soa.empty() || !list_in.count ||
        !vectors || vectors > 64u || (tail && list_in.count != 1u)) {
        return false;
    }
    if (list_in.items[0].matrix.kind != 8) return false;
    if (vectors > 1u && (list_in.input_stride % 4u) != 0u) return false;

    FixedGemv list = list_in;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (m.kind != 8 || !m.rows || (m.rows % Q8_SOA_TILE_ROWS) != 0 || !m.cols || (m.cols % 256u) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(input + m.input_offset) % 16u) != 0u) return false;
        if (!q8_is_soa_range(d, m.data, m.rows, m.cols)) return false;
        if (list.items[i].lanes == 0u) {
            unsigned l = gemv_lanes(m, input);
            if (l && d.q8_wide) l = std::min(32u, 2u * l);
            if (l && d.q8_decode && m.cols >= 1024u && m.cols < 2048u) l = 8u;
            list.items[i].lanes = l;
        }
        const unsigned l = list.items[i].lanes;
        if (l != 2u && l != 4u && l != 8u && l != 16u && l != 32u) return false;
    }

    bool done[gemv_fixed_items]{};
    for (unsigned i = 0; i < list.count; ++i) {
        if (done[i]) continue;
        const size_t in_off = list.items[i].matrix.input_offset;
        const size_t cols = list.items[i].matrix.cols;
        FixedGemv grp{};
        grp.input_stride = list.input_stride;
        grp.output_stride = list.output_stride;
        grp.residual = list.residual;
        for (unsigned j = i; j < list.count; ++j) {
            if (!done[j] && list.items[j].matrix.input_offset == in_off && list.items[j].matrix.cols == cols) {
                grp.items[grp.count++] = list.items[j];
                done[j] = true;
            }
        }
        const size_t wmma_stride = cols / 4u + cols / 32u;
        const size_t m_tiles = (vectors + 15u) / 16u;
        const bool use_wmma = vectors >= 5u && relu_clamp == 0.0f && d.q8_wmma && d.q8_stage &&
                              d.stream != d.side_stream && d.stream != d.helper_stream &&
                              (m_tiles * size_t(16u) * wmma_stride * 4u <= d.q8_stage_bytes);
        if (use_wmma) {
            launch_gemv_q8_wmma_soa<8, int(MATRIX_LAYOUT_Q8_SOA16)>(d.stream, grp, input, vectors, d.q8_stage, output, tail, false);
            check(hipGetLastError());
        } else {
            const size_t stride_words = ((cols / 32u) * 9u + 3u) & ~size_t(3u);
            const size_t per_vec_bytes = stride_words * sizeof(uint32_t);
            const bool can_glb = d.q8_stage && d.stream != d.side_stream && d.stream != d.helper_stream;
            const size_t max_chunk = can_glb
                ? 4u
                : std::max<size_t>(1u, std::min<size_t>(4u, Q8_SOA_CUDA_LDS_LIMIT / per_vec_bytes));
            if (tail && vectors > max_chunk) return false;
            launch_q8_cuda_group_v14(d, grp, input, vectors, nullptr, output, tail, relu_clamp);
        }
    }
    return true;
}

void q8_soa_gemv_prestaged(Device& d, const FixedGemv& list_in, size_t vectors, const uint32_t* stage,
                           float* output, const LinkTail* tail, float relu_clamp) {
    if (!d.cuda_q8_soa_enabled || !list_in.count || !vectors || vectors > 64u || !stage) {
        throw std::runtime_error("invalid prestaged CUDA Q8_0 SoA GEMV arguments");
    }
    FixedGemv list = list_in;
    const size_t cols = list.items[0].matrix.cols;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (m.kind != 8 || m.cols != cols || !m.rows || (m.rows % Q8_SOA_TILE_ROWS) != 0 || (cols % 256u) != 0) {
            throw std::runtime_error("invalid prestaged CUDA Q8_0 SoA matrix geometry");
        }
        if (list.items[i].lanes == 0u) list.items[i].lanes = 8u;
    }
    if (vectors > 8u && relu_clamp == 0.0f && d.q8_wmma) {
        launch_gemv_q8_wmma_soa<8, int(MATRIX_LAYOUT_Q8_SOA16)>(d.stream, list, nullptr, vectors, const_cast<uint32_t*>(stage), output, tail, true);
        check(hipGetLastError());
    } else {
        if (vectors > 8u) {
            throw std::runtime_error("prestaged CUDA Q8_0 SoA GEMV for >8 vectors requires INT8 MMA and relu_clamp==0");
        }
        if (tail && vectors > 4u) {
            throw std::runtime_error("prestaged CUDA Q8_0 SoA linked GEMV supports at most 4 vectors without INT8 MMA");
        }
        launch_q8_cuda_group_v14(d, list, nullptr, vectors, stage, output, tail, relu_clamp);
    }
}

#endif
