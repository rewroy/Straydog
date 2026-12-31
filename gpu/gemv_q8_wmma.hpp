#pragma once
// Bitwise-exact lanes-wave INT8 WMMA / Tensor-Core GEMV for wide speculative verification
// (5 <= vectors <= 16) across all five Q8 formats: Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14),
// and IQ4_XS (23).
//
// Each thread block computes one 16-row tile using W = (LANES == 32 ? 16 : LANES) waves:
// wave w processes the exact same unit sequence (u = w, w + LANES, ...) and scales/accumulates
// with the exact same FP32 rounding as gemv_q8_rows<kind, 1>, then reduces across waves in LDS
// using the exact same XOR-butterfly binary tree. Zero LDS and zero shuffles inside the K-loop;
// activations are read directly from L2-resident group-major d.q8_stage.
//
// Backends:
//   - RDNA4 (gfx1200 / gfx1201): __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12
//     (A = 16 activation vectors, B = 16 weight rows, D[lane%16, (lane/16)*8 + 0..7])
//   - CUDA (sm_80+): mma.sync.aligned.m16n8k32 (and m16n8k16 for Q6_K 16-element half-groups)
//     (A = 16 weight rows, B = 8 activation vectors x 1 or 2 halves, D[g / g+8, v0 + 2*t4 + 0..1])

struct WmmaGemvItem {
    Matrix matrix;
    uint32_t first_tile;
};

struct WmmaGemvList {
    WmmaGemvItem items[gemv_fixed_items];
    uint32_t count;
    uint32_t output_stride;
    GemvResidual residual;
};

// Group-major Q8 staging in d.q8_stage (cols % 256 == 0, groups = cols / 32), tiled by 16-vector M-tiles:
//   Each M-tile mt in [0, ceil(vectors/16)) lives at stage + mt * 16 * stride_per_vec:
//     xq: uint32_t[groups][16][8]   at stage_mt + 0
//     xd: float[groups][16]         at stage_mt + groups * 128
//     xs: float[groups][16]         at stage_mt + groups * 144 (when gemv_q8_needs_sum(kind))
template<int kind>
__global__ void __launch_bounds__(256) gemv_q8_quantize_wmma(
    const float* input, size_t input_offset, size_t input_stride, size_t cols, size_t vectors, size_t m_tiles, uint32_t* stage) {
    SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const size_t tile_items = size_t(16) * groups;
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= m_tiles * tile_items) return;
    const size_t mt = at / tile_items;
    const size_t rem = at - mt * tile_items;
    const size_t g = rem / 16;
    const size_t vl = rem % 16;
    const size_t v = mt * 16 + vl;
    const size_t tile_words = groups * (gemv_q8_needs_sum(kind) ? 160u : 144u);
    uint32_t* stage_mt = stage + mt * tile_words;
    uint32_t* xq = stage_mt + (g * 16 + vl) * 8;
    float* xd = reinterpret_cast<float*>(stage_mt + groups * 128) + g * 16 + vl;
    float* xs = gemv_q8_needs_sum(kind) ? (reinterpret_cast<float*>(stage_mt + groups * 144) + g * 16 + vl) : nullptr;
    if (v < vectors) {
        gemv_q8_group(input + input_offset + v * input_stride + g * 32, xq, xd, xs);
    } else {
        uint4* dst4 = reinterpret_cast<uint4*>(xq);
        dst4[0] = make_uint4(0, 0, 0, 0);
        dst4[1] = make_uint4(0, 0, 0, 0);
        *xd = 0.0f;
        if (xs) *xs = 0.0f;
    }
}

#if defined(__HIPCC__)

typedef int wmma_q8_i32x2 __attribute__((ext_vector_type(2)));
typedef int wmma_q8_i32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t wmma_q8_u32x2_u __attribute__((ext_vector_type(2), aligned(2)));

template<bool A_SIGN, bool B_SIGN>
__device__ __forceinline__ wmma_q8_i32x8 wmma_q8_iu8(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, wmma_q8_i32x8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const wmma_q8_i32x2 va = {int(a0), int(a1)};
    const wmma_q8_i32x2 vb = {int(b0), int(b1)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGN, va, B_SIGN, vb, c, false);
#else
    (void)a0; (void)a1; (void)b0; (void)b1;
    return c;
#endif
}

template<int kind, bool TWO_HALVES>
__device__ __forceinline__ void wmma_q8_unit_rdna4(
    const uint8_t* wrow, size_t w_unit, size_t unit, const uint32_t* xq, const float* xd, const float* xs,
    unsigned g, unsigned r, float (&sum)[8]) {
    auto load_a = [&](size_t grp, uint2& a_lo, uint2& a_hi) {
        const uint32_t* p = xq + (grp * 16 + r) * 8 + g * 2;
        a_lo = *reinterpret_cast<const uint2*>(p);
        a_hi = *reinterpret_cast<const uint2*>(p + 4);
    };
    auto load_f8 = [&](const float* base, size_t grp, float (&out)[8]) {
        const float* p = base + grp * 16 + g * 8;
        const float4 f0 = *reinterpret_cast<const float4*>(p);
        const float4 f1 = *reinterpret_cast<const float4*>(p + 4);
        out[0] = f0.x; out[1] = f0.y; out[2] = f0.z; out[3] = f0.w;
        out[4] = f1.x; out[5] = f1.y; out[6] = f1.z; out[7] = f1.w;
    };

    if constexpr (kind == 8) {
        const uint8_t* blk = wrow + w_unit * 34;
        const wmma_q8_u32x2_u q_lo = *reinterpret_cast<const wmma_q8_u32x2_u*>(blk + 2 + g * 8);
        const wmma_q8_u32x2_u q_hi = *reinterpret_cast<const wmma_q8_u32x2_u*>(blk + 18 + g * 8);
        uint2 a_lo, a_hi;
        load_a(unit, a_lo, a_hi);
        wmma_q8_i32x8 acc = {};
        acc = wmma_q8_iu8<true, true>(a_lo.x, a_lo.y, q_lo[0], q_lo[1], acc);
        acc = wmma_q8_iu8<true, true>(a_hi.x, a_hi.y, q_hi[0], q_hi[1], acc);
        if (TWO_HALVES || g == 0) {
            const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
            float xdv[8];
            load_f8(xd, unit, xdv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += d * xdv[i] * float(acc[i]);
        }
    } else if constexpr (kind == 12) {
        const uint8_t* blk = wrow + (w_unit / 4) * 144;
        const int pair = int(w_unit % 4);
        const uint4 header = *reinterpret_cast<const uint4*>(blk);
        const uint32_t* packed = reinterpret_cast<const uint32_t*>(blk + 16 + 32 * pair);
        const uint2 c_lo = *reinterpret_cast<const uint2*>(packed + g * 2);
        const uint2 c_hi = *reinterpret_cast<const uint2*>(packed + 4 + g * 2);
        uint2 a0_lo, a0_hi, a1_lo, a1_hi;
        load_a(2 * unit, a0_lo, a0_hi);
        load_a(2 * unit + 1, a1_lo, a1_hi);
        wmma_q8_i32x8 s0 = {};
        s0 = wmma_q8_iu8<true, false>(a0_lo.x, a0_lo.y, c_lo.x & 0x0F0F0F0Fu, c_lo.y & 0x0F0F0F0Fu, s0);
        s0 = wmma_q8_iu8<true, false>(a0_hi.x, a0_hi.y, c_hi.x & 0x0F0F0F0Fu, c_hi.y & 0x0F0F0F0Fu, s0);
        wmma_q8_i32x8 s1 = {};
        s1 = wmma_q8_iu8<true, false>(a1_lo.x, a1_lo.y, (c_lo.x >> 4) & 0x0F0F0F0Fu, (c_lo.y >> 4) & 0x0F0F0F0Fu, s1);
        s1 = wmma_q8_iu8<true, false>(a1_hi.x, a1_hi.y, (c_hi.x >> 4) & 0x0F0F0F0Fu, (c_hi.y >> 4) & 0x0F0F0F0Fu, s1);
        if (TWO_HALVES || g == 0) {
            uint32_t scales, mins;
            gemv_pair_scale_min(pair, header.y, header.z, header.w, scales, mins);
            const unsigned scale0 = scales & 255u, scale1 = scales >> 8, min0 = mins & 255u, min1 = mins >> 8;
            float xd0[8], xd1[8], xs0[8], xs1[8];
            load_f8(xd, 2 * unit, xd0);
            load_f8(xd, 2 * unit + 1, xd1);
            load_f8(xs, 2 * unit, xs0);
            load_f8(xs, 2 * unit + 1, xs1);
            const float d = gemv_half(header.x);
            const float dmin = gemv_half(header.x >> 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rv = d * (float(scale0) * xd0[i] * float(s0[i]) + float(scale1) * xd1[i] * float(s1[i]))
                               - dmin * (float(min0) * xs0[i] + float(min1) * xs1[i]);
                sum[i] += rv;
            }
        }
    } else if constexpr (kind == 13) {
        const uint8_t* blk = wrow + (w_unit / 4) * 176;
        const int pair = int(w_unit % 4);
        const uint4 header = *reinterpret_cast<const uint4*>(blk);
        const uint32_t* high = reinterpret_cast<const uint32_t*>(blk + 16);
        const uint32_t* packed = reinterpret_cast<const uint32_t*>(blk + 48 + 32 * pair);
        const uint2 c_lo = *reinterpret_cast<const uint2*>(packed + g * 2);
        const uint2 c_hi = *reinterpret_cast<const uint2*>(packed + 4 + g * 2);
        const uint2 h_lo = *reinterpret_cast<const uint2*>(high + g * 2);
        const uint2 h_hi = *reinterpret_cast<const uint2*>(high + 4 + g * 2);
        const unsigned sh0 = unsigned(2 * pair), sh1 = unsigned(2 * pair + 1);
        const uint32_t w0_l0 = (c_lo.x & 0x0F0F0F0Fu) | (((h_lo.x >> sh0) & 0x01010101u) << 4);
        const uint32_t w0_l1 = (c_lo.y & 0x0F0F0F0Fu) | (((h_lo.y >> sh0) & 0x01010101u) << 4);
        const uint32_t w0_h0 = (c_hi.x & 0x0F0F0F0Fu) | (((h_hi.x >> sh0) & 0x01010101u) << 4);
        const uint32_t w0_h1 = (c_hi.y & 0x0F0F0F0Fu) | (((h_hi.y >> sh0) & 0x01010101u) << 4);
        const uint32_t w1_l0 = ((c_lo.x >> 4) & 0x0F0F0F0Fu) | (((h_lo.x >> sh1) & 0x01010101u) << 4);
        const uint32_t w1_l1 = ((c_lo.y >> 4) & 0x0F0F0F0Fu) | (((h_lo.y >> sh1) & 0x01010101u) << 4);
        const uint32_t w1_h0 = ((c_hi.x >> 4) & 0x0F0F0F0Fu) | (((h_hi.x >> sh1) & 0x01010101u) << 4);
        const uint32_t w1_h1 = ((c_hi.y >> 4) & 0x0F0F0F0Fu) | (((h_hi.y >> sh1) & 0x01010101u) << 4);
        uint2 a0_lo, a0_hi, a1_lo, a1_hi;
        load_a(2 * unit, a0_lo, a0_hi);
        load_a(2 * unit + 1, a1_lo, a1_hi);
        wmma_q8_i32x8 s0 = {};
        s0 = wmma_q8_iu8<true, false>(a0_lo.x, a0_lo.y, w0_l0, w0_l1, s0);
        s0 = wmma_q8_iu8<true, false>(a0_hi.x, a0_hi.y, w0_h0, w0_h1, s0);
        wmma_q8_i32x8 s1 = {};
        s1 = wmma_q8_iu8<true, false>(a1_lo.x, a1_lo.y, w1_l0, w1_l1, s1);
        s1 = wmma_q8_iu8<true, false>(a1_hi.x, a1_hi.y, w1_h0, w1_h1, s1);
        if (TWO_HALVES || g == 0) {
            uint32_t scales, mins;
            gemv_pair_scale_min(pair, header.y, header.z, header.w, scales, mins);
            const unsigned scale0 = scales & 255u, scale1 = scales >> 8, min0 = mins & 255u, min1 = mins >> 8;
            float xd0[8], xd1[8], xs0[8], xs1[8];
            load_f8(xd, 2 * unit, xd0);
            load_f8(xd, 2 * unit + 1, xd1);
            load_f8(xs, 2 * unit, xs0);
            load_f8(xs, 2 * unit + 1, xs1);
            const float d = gemv_half(header.x);
            const float dmin = gemv_half(header.x >> 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rv = d * (float(scale0) * xd0[i] * float(s0[i]) + float(scale1) * xd1[i] * float(s1[i]))
                               - dmin * (float(min0) * xs0[i] + float(min1) * xs1[i]);
                sum[i] += rv;
            }
        }
    } else if constexpr (kind == 23) {
        const uint8_t* blk = wrow + (w_unit / 4) * 136;
        const int pair = int(w_unit % 4);
        const uint2 header = *reinterpret_cast<const uint2*>(blk);
        const uint32_t* packed = reinterpret_cast<const uint32_t*>(blk + 8 + 32 * pair);
        const uint2 f2 = *reinterpret_cast<const uint2*>(packed + g * 2);
        const uint2 s2 = *reinterpret_cast<const uint2*>(packed + 4 + g * 2);
        uint2 a0_lo, a0_hi, a1_lo, a1_hi;
        load_a(2 * unit, a0_lo, a0_hi);
        load_a(2 * unit + 1, a1_lo, a1_hi);
        wmma_q8_i32x8 s0 = {};
        s0 = wmma_q8_iu8<true, true>(a0_lo.x, a0_lo.y,
                                     gemv_iq4(f2.x & 0x0F0F0F0Fu) ^ 0x80808080u,
                                     gemv_iq4(f2.y & 0x0F0F0F0Fu) ^ 0x80808080u, s0);
        s0 = wmma_q8_iu8<true, true>(a0_hi.x, a0_hi.y,
                                     gemv_iq4((f2.x >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u,
                                     gemv_iq4((f2.y >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u, s0);
        wmma_q8_i32x8 s1 = {};
        s1 = wmma_q8_iu8<true, true>(a1_lo.x, a1_lo.y,
                                     gemv_iq4(s2.x & 0x0F0F0F0Fu) ^ 0x80808080u,
                                     gemv_iq4(s2.y & 0x0F0F0F0Fu) ^ 0x80808080u, s1);
        s1 = wmma_q8_iu8<true, true>(a1_hi.x, a1_hi.y,
                                     gemv_iq4((s2.x >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u,
                                     gemv_iq4((s2.y >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u, s1);
        if (TWO_HALVES || g == 0) {
            const uint32_t high = header.x >> 16, low = header.y;
            const int g0 = 2 * pair, g1 = 2 * pair + 1;
            const int scale0 = int(((low >> (4 * g0)) & 15) | (((high >> (2 * g0)) & 3) << 4)) - 32;
            const int scale1 = int(((low >> (4 * g1)) & 15) | (((high >> (2 * g1)) & 3) << 4)) - 32;
            float xd0[8], xd1[8];
            load_f8(xd, 2 * unit, xd0);
            load_f8(xd, 2 * unit + 1, xd1);
            const float d = gemv_half(header.x);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rv = d * (float(scale0) * xd0[i] * float(s0[i]) + float(scale1) * xd1[i] * float(s1[i]));
                sum[i] += rv;
            }
        }
    } else if constexpr (kind == 14) {
        const uint8_t* blk = wrow + (w_unit / 2) * 210;
        const int half = int(w_unit % 2);
        const uint8_t* ql_base = blk + 64 * half;
        const uint8_t* qh_base = blk + 128 + 32 * half;
        const wmma_q8_u32x2_u qh_lo = *reinterpret_cast<const wmma_q8_u32x2_u*>(qh_base + g * 8);
        const wmma_q8_u32x2_u qh_hi = *reinterpret_cast<const wmma_q8_u32x2_u*>(qh_base + 16 + g * 8);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * half);
        const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk + 208));
        float result[8] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t* ql_k = ql_base + 32 * (k & 1);
            const wmma_q8_u32x2_u ql_lo = *reinterpret_cast<const wmma_q8_u32x2_u*>(ql_k + g * 8);
            const wmma_q8_u32x2_u ql_hi = *reinterpret_cast<const wmma_q8_u32x2_u*>(ql_k + 16 + g * 8);
            const unsigned ql_shift = 4u * unsigned(k >> 1);
            const unsigned qh_shift = 2u * unsigned(k);
            const uint32_t wlo0 = gemv_q6_signed(((ql_lo[0] >> ql_shift) & 0x0F0F0F0Fu) | (((qh_lo[0] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t wlo1 = gemv_q6_signed(((ql_lo[1] >> ql_shift) & 0x0F0F0F0Fu) | (((qh_lo[1] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t whi0 = gemv_q6_signed(((ql_hi[0] >> ql_shift) & 0x0F0F0F0Fu) | (((qh_hi[0] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t whi1 = gemv_q6_signed(((ql_hi[1] >> ql_shift) & 0x0F0F0F0Fu) | (((qh_hi[1] >> qh_shift) & 0x03030303u) << 4));
            uint2 a_lo, a_hi;
            load_a(unit * 4 + size_t(k), a_lo, a_hi);
            const wmma_q8_i32x8 lo = wmma_q8_iu8<true, true>(a_lo.x, a_lo.y, wlo0, wlo1, wmma_q8_i32x8{});
            const wmma_q8_i32x8 hi = wmma_q8_iu8<true, true>(a_hi.x, a_hi.y, whi0, whi1, wmma_q8_i32x8{});
            if (TWO_HALVES || g == 0) {
                const int scale_lo = int(sc[2 * k]), scale_hi = int(sc[2 * k + 1]);
                float xdv[8];
                load_f8(xd, unit * 4 + size_t(k), xdv);
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    result[i] = fmaf(xdv[i], float(scale_lo * lo[i] + scale_hi * hi[i]), result[i]);
            }
        }
        if (TWO_HALVES || g == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += d * result[i];
        }
    }
}

// Zero-LDS Marlin-K16 (SOA_LAYOUT == 3) RDNA4 WMMA unit: 100% coalesced 16B uint4 loads,
// bit-identical 0-ULP to wmma_q8_unit_rdna4<kind> and GemvQ8<kind>.
template<int kind, bool TWO_HALVES>
__device__ __forceinline__ void wmma_q8_unit_rdna4_k16(
    const Matrix& m, size_t tile, size_t unit, const uint32_t* xq, const float* xd, const float* xs,
    unsigned g, unsigned r, float (&sum)[8]) {
    const unsigned lane = g * 16u + r;
    const size_t n_sb = m.cols / 256u;
    auto load_a = [&](size_t grp, uint2& a_lo, uint2& a_hi) {
        const uint32_t* p = xq + (grp * 16 + r) * 8 + g * 2;
        a_lo = *reinterpret_cast<const uint2*>(p);
        a_hi = *reinterpret_cast<const uint2*>(p + 4);
    };
    auto load_f8 = [&](const float* base, size_t grp, float (&out)[8]) {
        const float* p = base + grp * 16 + g * 8;
        const float4 f0 = *reinterpret_cast<const float4*>(p);
        const float4 f1 = *reinterpret_cast<const float4*>(p + 4);
        out[0] = f0.x; out[1] = f0.y; out[2] = f0.z; out[3] = f0.w;
        out[4] = f1.x; out[5] = f1.y; out[6] = f1.z; out[7] = f1.w;
    };

    if constexpr (kind == 12) {
        const size_t sb = unit / 4u;
        const int pair = int(unit % 4u);
        const uint8_t* tb = m.data + (tile * n_sb + sb) * Q4K_K16_UNIT_BYTES;
        const uint4 header = *reinterpret_cast<const uint4*>(tb + size_t(r) * 16u);
        const uint4 qv = *reinterpret_cast<const uint4*>(tb + 256u + size_t(pair) * 512u + size_t(lane) * 16u);
        uint2 a0_lo, a0_hi, a1_lo, a1_hi;
        load_a(2 * unit, a0_lo, a0_hi);
        load_a(2 * unit + 1, a1_lo, a1_hi);
        wmma_q8_i32x8 s0 = {};
        s0 = wmma_q8_iu8<true, false>(a0_lo.x, a0_lo.y, qv.x & 0x0F0F0F0Fu, qv.z & 0x0F0F0F0Fu, s0);
        s0 = wmma_q8_iu8<true, false>(a0_hi.x, a0_hi.y, qv.y & 0x0F0F0F0Fu, qv.w & 0x0F0F0F0Fu, s0);
        wmma_q8_i32x8 s1 = {};
        s1 = wmma_q8_iu8<true, false>(a1_lo.x, a1_lo.y, (qv.x >> 4) & 0x0F0F0F0Fu, (qv.z >> 4) & 0x0F0F0F0Fu, s1);
        s1 = wmma_q8_iu8<true, false>(a1_hi.x, a1_hi.y, (qv.y >> 4) & 0x0F0F0F0Fu, (qv.w >> 4) & 0x0F0F0F0Fu, s1);
        if (TWO_HALVES || g == 0) {
            uint32_t scales, mins;
            gemv_pair_scale_min(pair, header.y, header.z, header.w, scales, mins);
            const unsigned scale0 = scales & 255u, scale1 = scales >> 8, min0 = mins & 255u, min1 = mins >> 8;
            float xd0[8], xd1[8], xs0[8], xs1[8];
            load_f8(xd, 2 * unit, xd0);
            load_f8(xd, 2 * unit + 1, xd1);
            load_f8(xs, 2 * unit, xs0);
            load_f8(xs, 2 * unit + 1, xs1);
            const float d = gemv_half(header.x);
            const float dmin = gemv_half(header.x >> 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rv = d * (float(scale0) * xd0[i] * float(s0[i]) + float(scale1) * xd1[i] * float(s1[i]))
                               - dmin * (float(min0) * xs0[i] + float(min1) * xs1[i]);
                sum[i] += rv;
            }
        }
    } else if constexpr (kind == 13) {
        const size_t sb = unit / 4u;
        const int pair = int(unit % 4u);
        const uint8_t* tb = m.data + (tile * n_sb + sb) * Q5K_K16_UNIT_BYTES;
        const uint4 header = *reinterpret_cast<const uint4*>(tb + size_t(r) * 16u);
        const uint4 hv = *reinterpret_cast<const uint4*>(tb + 256u + size_t(lane) * 16u);
        const uint4 qv = *reinterpret_cast<const uint4*>(tb + 768u + size_t(pair) * 512u + size_t(lane) * 16u);
        const unsigned sh0 = unsigned(2 * pair), sh1 = unsigned(2 * pair + 1);
        const uint32_t w0_l0 = (qv.x & 0x0F0F0F0Fu) | (((hv.x >> sh0) & 0x01010101u) << 4);
        const uint32_t w0_l1 = (qv.z & 0x0F0F0F0Fu) | (((hv.z >> sh0) & 0x01010101u) << 4);
        const uint32_t w0_h0 = (qv.y & 0x0F0F0F0Fu) | (((hv.y >> sh0) & 0x01010101u) << 4);
        const uint32_t w0_h1 = (qv.w & 0x0F0F0F0Fu) | (((hv.w >> sh0) & 0x01010101u) << 4);
        const uint32_t w1_l0 = ((qv.x >> 4) & 0x0F0F0F0Fu) | (((hv.x >> sh1) & 0x01010101u) << 4);
        const uint32_t w1_l1 = ((qv.z >> 4) & 0x0F0F0F0Fu) | (((hv.z >> sh1) & 0x01010101u) << 4);
        const uint32_t w1_h0 = ((qv.y >> 4) & 0x0F0F0F0Fu) | (((hv.y >> sh1) & 0x01010101u) << 4);
        const uint32_t w1_h1 = ((qv.w >> 4) & 0x0F0F0F0Fu) | (((hv.w >> sh1) & 0x01010101u) << 4);
        uint2 a0_lo, a0_hi, a1_lo, a1_hi;
        load_a(2 * unit, a0_lo, a0_hi);
        load_a(2 * unit + 1, a1_lo, a1_hi);
        wmma_q8_i32x8 s0 = {};
        s0 = wmma_q8_iu8<true, false>(a0_lo.x, a0_lo.y, w0_l0, w0_l1, s0);
        s0 = wmma_q8_iu8<true, false>(a0_hi.x, a0_hi.y, w0_h0, w0_h1, s0);
        wmma_q8_i32x8 s1 = {};
        s1 = wmma_q8_iu8<true, false>(a1_lo.x, a1_lo.y, w1_l0, w1_l1, s1);
        s1 = wmma_q8_iu8<true, false>(a1_hi.x, a1_hi.y, w1_h0, w1_h1, s1);
        if (TWO_HALVES || g == 0) {
            uint32_t scales, mins;
            gemv_pair_scale_min(pair, header.y, header.z, header.w, scales, mins);
            const unsigned scale0 = scales & 255u, scale1 = scales >> 8, min0 = mins & 255u, min1 = mins >> 8;
            float xd0[8], xd1[8], xs0[8], xs1[8];
            load_f8(xd, 2 * unit, xd0);
            load_f8(xd, 2 * unit + 1, xd1);
            load_f8(xs, 2 * unit, xs0);
            load_f8(xs, 2 * unit + 1, xs1);
            const float d = gemv_half(header.x);
            const float dmin = gemv_half(header.x >> 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rv = d * (float(scale0) * xd0[i] * float(s0[i]) + float(scale1) * xd1[i] * float(s1[i]))
                               - dmin * (float(min0) * xs0[i] + float(min1) * xs1[i]);
                sum[i] += rv;
            }
        }
    } else if constexpr (kind == 14) {
        const size_t sb = unit / 2u;
        const int half = int(unit % 2u);
        const uint8_t* tb = m.data + (tile * n_sb + sb) * Q6K_K16_UNIT_BYTES;
        const uint4 qhv = *reinterpret_cast<const uint4*>(tb + 2048u + size_t(half) * 512u + size_t(lane) * 16u);
        const uint4 qlv0 = *reinterpret_cast<const uint4*>(tb + size_t(half * 2) * 512u + size_t(lane) * 16u);
        const uint4 qlv1 = *reinterpret_cast<const uint4*>(tb + size_t(half * 2 + 1) * 512u + size_t(lane) * 16u);
        const int8_t* sc = reinterpret_cast<const int8_t*>(tb + 3072u + size_t(half * 16 + int(r)) * 8u);
        const float d = gemv_half(*reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(r) * 2u));
        float result[8] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4& qlv = (k & 1) ? qlv1 : qlv0;
            const unsigned ql_shift = 4u * unsigned(k >> 1);
            const unsigned qh_shift = 2u * unsigned(k);
            const uint32_t wlo0 = gemv_q6_signed(((qlv.x >> ql_shift) & 0x0F0F0F0Fu) | (((qhv.x >> qh_shift) & 0x03030303u) << 4));
            const uint32_t wlo1 = gemv_q6_signed(((qlv.z >> ql_shift) & 0x0F0F0F0Fu) | (((qhv.z >> qh_shift) & 0x03030303u) << 4));
            const uint32_t whi0 = gemv_q6_signed(((qlv.y >> ql_shift) & 0x0F0F0F0Fu) | (((qhv.y >> qh_shift) & 0x03030303u) << 4));
            const uint32_t whi1 = gemv_q6_signed(((qlv.w >> ql_shift) & 0x0F0F0F0Fu) | (((qhv.w >> qh_shift) & 0x03030303u) << 4));
            uint2 a_lo, a_hi;
            load_a(unit * 4 + size_t(k), a_lo, a_hi);
            const wmma_q8_i32x8 lo = wmma_q8_iu8<true, true>(a_lo.x, a_lo.y, wlo0, wlo1, wmma_q8_i32x8{});
            const wmma_q8_i32x8 hi = wmma_q8_iu8<true, true>(a_hi.x, a_hi.y, whi0, whi1, wmma_q8_i32x8{});
            if (TWO_HALVES || g == 0) {
                const int scale_lo = int(sc[2 * k]), scale_hi = int(sc[2 * k + 1]);
                float xdv[8];
                load_f8(xd, unit * 4 + size_t(k), xdv);
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    result[i] = fmaf(xdv[i], float(scale_lo * lo[i] + scale_hi * hi[i]), result[i]);
            }
        }
        if (TWO_HALVES || g == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += d * result[i];
        }
    }
}

#else

__device__ __forceinline__ void wmma_q8_mma32_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void wmma_q8_mma16_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#else
    (void)c; (void)a0; (void)a1; (void)b0; __trap();
#endif
}

template<bool SHARED_W, typename T>
__device__ __forceinline__ T wmma_wload(const T* p) {
    if constexpr (SHARED_W) return *p;
    else return __ldg(p);
}

template<bool SHARED_W>
__device__ __forceinline__ uint4 wmma_wload_u4(const uint4* p) {
    if constexpr (SHARED_W) return *p;
    else return gemv_ldg(p);
}

// Bounds-safe 2-byte-aligned 32-bit load (never reads past end of a 34-byte Q8_0 block).
template<bool SHARED_W>
__device__ __forceinline__ uint32_t wmma_ldg_u32_h2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(wmma_wload<SHARED_W>(h)) | (uint32_t(wmma_wload<SHARED_W>(h + 1)) << 16);
}

// 2-byte-aligned 32-bit load when at least 2 bytes follow inside the block (Q6_K ql/qh).
template<bool SHARED_W>
__device__ __forceinline__ uint32_t wmma_ldg_u32_u2(const uint8_t* p) {
    if constexpr (SHARED_W) {
        return wmma_ldg_u32_h2<true>(p);
    } else {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
        return (a & 2u) ? __funnelshift_r(__ldg(w), __ldg(w + 1), 16) : __ldg(w);
    }
}

template<int kind, bool TWO_HALVES, bool SHARED_W>
__device__ __forceinline__ void wmma_q8_unit_cuda(
    const uint8_t* wrow0, const uint8_t* wrow1, size_t w_unit, size_t unit, const uint32_t* xq, const float* xd, const float* xs,
    unsigned g, unsigned t4, float (&sum)[2][TWO_HALVES ? 4 : 2]) {
    constexpr int HALVES = TWO_HALVES ? 2 : 1;

    if constexpr (kind == 8) {
        const uint8_t* b0 = wrow0 + w_unit * 34;
        const uint8_t* b1 = wrow1 + w_unit * 34;
        const float d0 = gemv_half(wmma_wload<SHARED_W>(reinterpret_cast<const uint16_t*>(b0)));
        const float d1 = gemv_half(wmma_wload<SHARED_W>(reinterpret_cast<const uint16_t*>(b1)));
        const uint32_t a0 = wmma_ldg_u32_h2<SHARED_W>(b0 + 2 + 4 * t4);
        const uint32_t a1 = wmma_ldg_u32_h2<SHARED_W>(b1 + 2 + 4 * t4);
        const uint32_t a2 = wmma_ldg_u32_h2<SHARED_W>(b0 + 18 + 4 * t4);
        const uint32_t a3 = wmma_ldg_u32_h2<SHARED_W>(b1 + 18 + 4 * t4);
        #pragma unroll
        for (int h = 0; h < HALVES; ++h) {
            const uint32_t* xp = xq + (unit * 16 + size_t(h * 8 + g)) * 8;
            const uint32_t xb0 = __ldg(xp + t4);
            const uint32_t xb1 = __ldg(xp + 4 + t4);
            int c[4] = {0, 0, 0, 0};
            wmma_q8_mma32_s8(c, a0, a1, a2, a3, xb0, xb1);
            const float2 sc = *reinterpret_cast<const float2*>(xd + unit * 16 + size_t(h * 8 + 2 * t4));
            sum[0][2 * h + 0] = __fadd_rn(sum[0][2 * h + 0], __fmul_rn(__fmul_rn(d0, sc.x), float(c[0])));
            sum[0][2 * h + 1] = __fadd_rn(sum[0][2 * h + 1], __fmul_rn(__fmul_rn(d0, sc.y), float(c[1])));
            sum[1][2 * h + 0] = __fadd_rn(sum[1][2 * h + 0], __fmul_rn(__fmul_rn(d1, sc.x), float(c[2])));
            sum[1][2 * h + 1] = __fadd_rn(sum[1][2 * h + 1], __fmul_rn(__fmul_rn(d1, sc.y), float(c[3])));
        }
    } else if constexpr (kind == 12 || kind == 13) {
        constexpr size_t block_bytes = kind == 13 ? 176 : 144;
        constexpr size_t pack_off = kind == 13 ? 48 : 16;
        const uint8_t* blk0 = wrow0 + (w_unit / 4) * block_bytes;
        const uint8_t* blk1 = wrow1 + (w_unit / 4) * block_bytes;
        const int pair = int(w_unit % 4);
        const uint4 hdr0 = wmma_wload_u4<SHARED_W>(reinterpret_cast<const uint4*>(blk0));
        const uint4 hdr1 = wmma_wload_u4<SHARED_W>(reinterpret_cast<const uint4*>(blk1));
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + pack_off + 32 * pair);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + pack_off + 32 * pair);
        const uint32_t c0_lo = wmma_wload<SHARED_W>(p0 + t4), c0_hi = wmma_wload<SHARED_W>(p0 + 4 + t4);
        const uint32_t c1_lo = wmma_wload<SHARED_W>(p1 + t4), c1_hi = wmma_wload<SHARED_W>(p1 + 4 + t4);
        uint32_t w0_a0 = c0_lo & 0x0F0F0F0Fu, w0_a1 = c1_lo & 0x0F0F0F0Fu;
        uint32_t w0_a2 = c0_hi & 0x0F0F0F0Fu, w0_a3 = c1_hi & 0x0F0F0F0Fu;
        uint32_t w1_a0 = (c0_lo >> 4) & 0x0F0F0F0Fu, w1_a1 = (c1_lo >> 4) & 0x0F0F0F0Fu;
        uint32_t w1_a2 = (c0_hi >> 4) & 0x0F0F0F0Fu, w1_a3 = (c1_hi >> 4) & 0x0F0F0F0Fu;
        if constexpr (kind == 13) {
            const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(blk0 + 16);
            const uint32_t* hp1 = reinterpret_cast<const uint32_t*>(blk1 + 16);
            const uint32_t h0_lo = wmma_wload<SHARED_W>(hp0 + t4), h0_hi = wmma_wload<SHARED_W>(hp0 + 4 + t4);
            const uint32_t h1_lo = wmma_wload<SHARED_W>(hp1 + t4), h1_hi = wmma_wload<SHARED_W>(hp1 + 4 + t4);
            const unsigned sh0 = unsigned(2 * pair), sh1 = unsigned(2 * pair + 1);
            w0_a0 |= ((h0_lo >> sh0) & 0x01010101u) << 4;
            w0_a1 |= ((h1_lo >> sh0) & 0x01010101u) << 4;
            w0_a2 |= ((h0_hi >> sh0) & 0x01010101u) << 4;
            w0_a3 |= ((h1_hi >> sh0) & 0x01010101u) << 4;
            w1_a0 |= ((h0_lo >> sh1) & 0x01010101u) << 4;
            w1_a1 |= ((h1_lo >> sh1) & 0x01010101u) << 4;
            w1_a2 |= ((h0_hi >> sh1) & 0x01010101u) << 4;
            w1_a3 |= ((h1_hi >> sh1) & 0x01010101u) << 4;
        }
        uint32_t sc0_w, mn0_w, sc1_w, mn1_w;
        gemv_pair_scale_min(pair, hdr0.y, hdr0.z, hdr0.w, sc0_w, mn0_w);
        gemv_pair_scale_min(pair, hdr1.y, hdr1.z, hdr1.w, sc1_w, mn1_w);
        const float d0 = gemv_half(hdr0.x), dm0 = gemv_half(hdr0.x >> 16);
        const float d1 = gemv_half(hdr1.x), dm1 = gemv_half(hdr1.x >> 16);
        const float s0_r0 = float(sc0_w & 255u), s1_r0 = float(sc0_w >> 8);
        const float m0_r0 = float(mn0_w & 255u), m1_r0 = float(mn0_w >> 8);
        const float s0_r1 = float(sc1_w & 255u), s1_r1 = float(sc1_w >> 8);
        const float m0_r1 = float(mn1_w & 255u), m1_r1 = float(mn1_w >> 8);
        #pragma unroll
        for (int h = 0; h < HALVES; ++h) {
            const uint32_t* xp0 = xq + ((2 * unit) * 16 + size_t(h * 8 + g)) * 8;
            const uint32_t* xp1 = xq + ((2 * unit + 1) * 16 + size_t(h * 8 + g)) * 8;
            int g0[4] = {0, 0, 0, 0}, g1[4] = {0, 0, 0, 0};
            wmma_q8_mma32_s8(g0, w0_a0, w0_a1, w0_a2, w0_a3, __ldg(xp0 + t4), __ldg(xp0 + 4 + t4));
            wmma_q8_mma32_s8(g1, w1_a0, w1_a1, w1_a2, w1_a3, __ldg(xp1 + t4), __ldg(xp1 + 4 + t4));
            const float2 xd0 = *reinterpret_cast<const float2*>(xd + (2 * unit) * 16 + size_t(h * 8 + 2 * t4));
            const float2 xd1 = *reinterpret_cast<const float2*>(xd + (2 * unit + 1) * 16 + size_t(h * 8 + 2 * t4));
            const float2 xs0 = *reinterpret_cast<const float2*>(xs + (2 * unit) * 16 + size_t(h * 8 + 2 * t4));
            const float2 xs1 = *reinterpret_cast<const float2*>(xs + (2 * unit + 1) * 16 + size_t(h * 8 + 2 * t4));
            auto finish = [](float d, float dm, float sc0, float sc1, float mn0, float mn1,
                             float xda, float xdb, float xsa, float xsb, int da, int db) {
                const float pa = __fmul_rn(__fmul_rn(sc0, xda), float(da));
                const float pb = __fmul_rn(__fmul_rn(sc1, xdb), float(db));
                const float ma = __fmul_rn(mn0, xsa);
                const float mb = __fmul_rn(mn1, xsb);
                return __fsub_rn(__fmul_rn(d, __fadd_rn(pa, pb)), __fmul_rn(dm, __fadd_rn(ma, mb)));
            };
            sum[0][2 * h + 0] = __fadd_rn(sum[0][2 * h + 0], finish(d0, dm0, s0_r0, s1_r0, m0_r0, m1_r0, xd0.x, xd1.x, xs0.x, xs1.x, g0[0], g1[0]));
            sum[0][2 * h + 1] = __fadd_rn(sum[0][2 * h + 1], finish(d0, dm0, s0_r0, s1_r0, m0_r0, m1_r0, xd0.y, xd1.y, xs0.y, xs1.y, g0[1], g1[1]));
            sum[1][2 * h + 0] = __fadd_rn(sum[1][2 * h + 0], finish(d1, dm1, s0_r1, s1_r1, m0_r1, m1_r1, xd0.x, xd1.x, xs0.x, xs1.x, g0[2], g1[2]));
            sum[1][2 * h + 1] = __fadd_rn(sum[1][2 * h + 1], finish(d1, dm1, s0_r1, s1_r1, m0_r1, m1_r1, xd0.y, xd1.y, xs0.y, xs1.y, g0[3], g1[3]));
        }
    } else if constexpr (kind == 23) {
        const uint8_t* blk0 = wrow0 + (w_unit / 4) * 136;
        const uint8_t* blk1 = wrow1 + (w_unit / 4) * 136;
        const int pair = int(w_unit % 4);
        const uint2 hdr0 = wmma_wload<SHARED_W>(reinterpret_cast<const uint2*>(blk0));
        const uint2 hdr1 = wmma_wload<SHARED_W>(reinterpret_cast<const uint2*>(blk1));
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + 8 + 32 * pair);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + 8 + 32 * pair);
        const uint32_t f0 = wmma_wload<SHARED_W>(p0 + t4), s0_w = wmma_wload<SHARED_W>(p0 + 4 + t4);
        const uint32_t f1 = wmma_wload<SHARED_W>(p1 + t4), s1_w = wmma_wload<SHARED_W>(p1 + 4 + t4);
        const uint32_t w0_a0 = gemv_iq4(f0 & 0x0F0F0F0Fu) ^ 0x80808080u;
        const uint32_t w0_a1 = gemv_iq4(f1 & 0x0F0F0F0Fu) ^ 0x80808080u;
        const uint32_t w0_a2 = gemv_iq4((f0 >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u;
        const uint32_t w0_a3 = gemv_iq4((f1 >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u;
        const uint32_t w1_a0 = gemv_iq4(s0_w & 0x0F0F0F0Fu) ^ 0x80808080u;
        const uint32_t w1_a1 = gemv_iq4(s1_w & 0x0F0F0F0Fu) ^ 0x80808080u;
        const uint32_t w1_a2 = gemv_iq4((s0_w >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u;
        const uint32_t w1_a3 = gemv_iq4((s1_w >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u;
        const int g0i = 2 * pair, g1i = 2 * pair + 1;
        const float s0_r0 = float(int(((hdr0.y >> (4 * g0i)) & 15) | ((((hdr0.x >> 16) >> (2 * g0i)) & 3) << 4)) - 32);
        const float s1_r0 = float(int(((hdr0.y >> (4 * g1i)) & 15) | ((((hdr0.x >> 16) >> (2 * g1i)) & 3) << 4)) - 32);
        const float s0_r1 = float(int(((hdr1.y >> (4 * g0i)) & 15) | ((((hdr1.x >> 16) >> (2 * g0i)) & 3) << 4)) - 32);
        const float s1_r1 = float(int(((hdr1.y >> (4 * g1i)) & 15) | ((((hdr1.x >> 16) >> (2 * g1i)) & 3) << 4)) - 32);
        const float d0 = gemv_half(hdr0.x), d1 = gemv_half(hdr1.x);
        #pragma unroll
        for (int h = 0; h < HALVES; ++h) {
            const uint32_t* xp0 = xq + ((2 * unit) * 16 + size_t(h * 8 + g)) * 8;
            const uint32_t* xp1 = xq + ((2 * unit + 1) * 16 + size_t(h * 8 + g)) * 8;
            int g0[4] = {0, 0, 0, 0}, g1[4] = {0, 0, 0, 0};
            wmma_q8_mma32_s8(g0, w0_a0, w0_a1, w0_a2, w0_a3, __ldg(xp0 + t4), __ldg(xp0 + 4 + t4));
            wmma_q8_mma32_s8(g1, w1_a0, w1_a1, w1_a2, w1_a3, __ldg(xp1 + t4), __ldg(xp1 + 4 + t4));
            const float2 xd0 = *reinterpret_cast<const float2*>(xd + (2 * unit) * 16 + size_t(h * 8 + 2 * t4));
            const float2 xd1 = *reinterpret_cast<const float2*>(xd + (2 * unit + 1) * 16 + size_t(h * 8 + 2 * t4));
            auto finish = [](float d, float sc0, float sc1, float xda, float xdb, int da, int db) {
                const float pa = __fmul_rn(__fmul_rn(sc0, xda), float(da));
                const float pb = __fmul_rn(__fmul_rn(sc1, xdb), float(db));
                return __fmul_rn(d, __fadd_rn(pa, pb));
            };
            sum[0][2 * h + 0] = __fadd_rn(sum[0][2 * h + 0], finish(d0, s0_r0, s1_r0, xd0.x, xd1.x, g0[0], g1[0]));
            sum[0][2 * h + 1] = __fadd_rn(sum[0][2 * h + 1], finish(d0, s0_r0, s1_r0, xd0.y, xd1.y, g0[1], g1[1]));
            sum[1][2 * h + 0] = __fadd_rn(sum[1][2 * h + 0], finish(d1, s0_r1, s1_r1, xd0.x, xd1.x, g0[2], g1[2]));
            sum[1][2 * h + 1] = __fadd_rn(sum[1][2 * h + 1], finish(d1, s0_r1, s1_r1, xd0.y, xd1.y, g0[3], g1[3]));
        }
    } else if constexpr (kind == 14) {
        // Exact CUDA GemvQ8<14> accumulation order: qtr = 0..1, pass = 0..1 -> k = 0, 2, 1, 3.
        const uint8_t* blk0 = wrow0 + (w_unit / 2) * 210;
        const uint8_t* blk1 = wrow1 + (w_unit / 2) * 210;
        const int half = int(w_unit % 2);
        const uint32_t qh0_lo = wmma_ldg_u32_u2<SHARED_W>(blk0 + 128 + 32 * half + 4 * t4);
        const uint32_t qh0_hi = wmma_ldg_u32_u2<SHARED_W>(blk0 + 128 + 32 * half + 16 + 4 * t4);
        const uint32_t qh1_lo = wmma_ldg_u32_u2<SHARED_W>(blk1 + 128 + 32 * half + 4 * t4);
        const uint32_t qh1_hi = wmma_ldg_u32_u2<SHARED_W>(blk1 + 128 + 32 * half + 16 + 4 * t4);
        const int8_t* sc0 = reinterpret_cast<const int8_t*>(blk0 + 192 + 8 * half);
        const int8_t* sc1 = reinterpret_cast<const int8_t*>(blk1 + 192 + 8 * half);
        const float d0 = gemv_half(wmma_wload<SHARED_W>(reinterpret_cast<const uint16_t*>(blk0 + 208)));
        const float d1 = gemv_half(wmma_wload<SHARED_W>(reinterpret_cast<const uint16_t*>(blk1 + 208)));
        float res[2][TWO_HALVES ? 4 : 2] = {};
        #pragma unroll
        for (int qtr = 0; qtr < 2; ++qtr) {
            const uint32_t ql0_lo = wmma_ldg_u32_u2<SHARED_W>(blk0 + 64 * half + 32 * qtr + 4 * t4);
            const uint32_t ql0_hi = wmma_ldg_u32_u2<SHARED_W>(blk0 + 64 * half + 32 * qtr + 16 + 4 * t4);
            const uint32_t ql1_lo = wmma_ldg_u32_u2<SHARED_W>(blk1 + 64 * half + 32 * qtr + 4 * t4);
            const uint32_t ql1_hi = wmma_ldg_u32_u2<SHARED_W>(blk1 + 64 * half + 32 * qtr + 16 + 4 * t4);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int k = pass * 2 + qtr;
                const unsigned lsh = 4u * unsigned(pass), hsh = 2u * unsigned(k);
                const uint32_t a_lo0 = gemv_q6_signed(((ql0_lo >> lsh) & 0x0F0F0F0Fu) | (((qh0_lo >> hsh) & 0x03030303u) << 4));
                const uint32_t a_lo1 = gemv_q6_signed(((ql1_lo >> lsh) & 0x0F0F0F0Fu) | (((qh1_lo >> hsh) & 0x03030303u) << 4));
                const uint32_t a_hi0 = gemv_q6_signed(((ql0_hi >> lsh) & 0x0F0F0F0Fu) | (((qh0_hi >> hsh) & 0x03030303u) << 4));
                const uint32_t a_hi1 = gemv_q6_signed(((ql1_hi >> lsh) & 0x0F0F0F0Fu) | (((qh1_hi >> hsh) & 0x03030303u) << 4));
                const int sl0 = int(wmma_wload<SHARED_W>(sc0 + 2 * k)), sh0 = int(wmma_wload<SHARED_W>(sc0 + 2 * k + 1));
                const int sl1 = int(wmma_wload<SHARED_W>(sc1 + 2 * k)), sh1 = int(wmma_wload<SHARED_W>(sc1 + 2 * k + 1));
                const size_t grp = unit * 4 + size_t(k);
                #pragma unroll
                for (int h = 0; h < HALVES; ++h) {
                    const uint32_t* xp = xq + (grp * 16 + size_t(h * 8 + g)) * 8;
                    int lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};
                    wmma_q8_mma16_s8(lo, a_lo0, a_lo1, __ldg(xp + t4));
                    wmma_q8_mma16_s8(hi, a_hi0, a_hi1, __ldg(xp + 4 + t4));
                    const float2 sc = *reinterpret_cast<const float2*>(xd + grp * 16 + size_t(h * 8 + 2 * t4));
                    res[0][2 * h + 0] = fmaf(sc.x, float(sl0 * lo[0] + sh0 * hi[0]), res[0][2 * h + 0]);
                    res[0][2 * h + 1] = fmaf(sc.y, float(sl0 * lo[1] + sh0 * hi[1]), res[0][2 * h + 1]);
                    res[1][2 * h + 0] = fmaf(sc.x, float(sl1 * lo[2] + sh1 * hi[2]), res[1][2 * h + 0]);
                    res[1][2 * h + 1] = fmaf(sc.y, float(sl1 * lo[3] + sh1 * hi[3]), res[1][2 * h + 1]);
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < (TWO_HALVES ? 4 : 2); ++v) {
            sum[0][v] = __fadd_rn(sum[0][v], __fmul_rn(d0, res[0][v]));
            sum[1][v] = __fadd_rn(sum[1][v], __fmul_rn(d1, res[1][v]));
        }
    }
}

// Zero-LDS SoA CUDA MMA unit:
//   - SOA_LAYOUT == 2 (MATRIX_LAYOUT_Q8_SOA16): Q8_0 (kind 8), 4B-aligned __ldg loads from qs_lo/qs_hi (no 16b splits/funnelshifts)
//   - SOA_LAYOUT == 3 (MATRIX_LAYOUT_KQUANT_K16): Q4_K/Q5_K/Q6_K (kinds 12/13/14), 8B coalesced uint2 __ldg loads
// Bit-identical 0-ULP to wmma_q8_unit_cuda<kind> and GemvQ8<kind> (preserving Q6_K k = 0,2,1,3 order & explicit __fadd_rn/__fmul_rn).
template<int kind, int SOA_LAYOUT, bool TWO_HALVES>
__device__ __forceinline__ void wmma_q8_unit_cuda_soa(
    const Matrix& m, size_t tile, size_t unit, const uint32_t* xq, const float* xd, const float* xs,
    unsigned g, unsigned t4, float (&sum)[2][TWO_HALVES ? 4 : 2]) {
    constexpr int HALVES = TWO_HALVES ? 2 : 1;
    const unsigned half = t4 >> 1;
    const unsigned sub = t4 & 1u;
    auto k16_u2 = [&](const uint8_t* slice512, unsigned row) -> uint2 {
        return __ldg(reinterpret_cast<const uint2*>(slice512 + size_t(half * 16u + row) * 16u + size_t(sub) * 8u));
    };

    if constexpr (kind == 8 && SOA_LAYOUT == int(MATRIX_LAYOUT_Q8_SOA16)) {
        const size_t n_sb = m.cols / 64u;
        const size_t sb = unit / 2u;
        const unsigned bh = unsigned(unit & 1u);
        const uint8_t* tb = m.data + (tile * n_sb + sb) * Q8_SOA_UNIT_BYTES;
        const uint32_t dp0 = __ldg(reinterpret_cast<const uint32_t*>(tb) + g);
        const uint32_t dp1 = __ldg(reinterpret_cast<const uint32_t*>(tb) + g + 8u);
        const float d0 = gemv_half(bh ? (dp0 >> 16) : (dp0 & 0xffffu));
        const float d1 = gemv_half(bh ? (dp1 >> 16) : (dp1 & 0xffffu));
        const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(tb + 64u + size_t(bh * 16u + g) * 16u + size_t(t4) * 4u));
        const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(tb + 64u + size_t(bh * 16u + g + 8u) * 16u + size_t(t4) * 4u));
        const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(tb + 576u + size_t(bh * 16u + g) * 16u + size_t(t4) * 4u));
        const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(tb + 576u + size_t(bh * 16u + g + 8u) * 16u + size_t(t4) * 4u));
        #pragma unroll
        for (int h = 0; h < HALVES; ++h) {
            const uint32_t* xp = xq + (unit * 16 + size_t(h * 8 + g)) * 8;
            const uint32_t xb0 = __ldg(xp + t4);
            const uint32_t xb1 = __ldg(xp + 4 + t4);
            int c[4] = {0, 0, 0, 0};
            wmma_q8_mma32_s8(c, a0, a1, a2, a3, xb0, xb1);
            const float2 sc = *reinterpret_cast<const float2*>(xd + unit * 16 + size_t(h * 8 + 2 * t4));
            sum[0][2 * h + 0] = __fadd_rn(sum[0][2 * h + 0], __fmul_rn(__fmul_rn(d0, sc.x), float(c[0])));
            sum[0][2 * h + 1] = __fadd_rn(sum[0][2 * h + 1], __fmul_rn(__fmul_rn(d0, sc.y), float(c[1])));
            sum[1][2 * h + 0] = __fadd_rn(sum[1][2 * h + 0], __fmul_rn(__fmul_rn(d1, sc.x), float(c[2])));
            sum[1][2 * h + 1] = __fadd_rn(sum[1][2 * h + 1], __fmul_rn(__fmul_rn(d1, sc.y), float(c[3])));
        }
    } else if constexpr ((kind == 12 || kind == 13) && SOA_LAYOUT == int(MATRIX_LAYOUT_KQUANT_K16)) {
        const size_t n_sb = m.cols / 256u;
        const size_t sb = unit / 4u;
        const int pair = int(unit % 4u);
        const uint8_t* tb = m.data + (tile * n_sb + sb) * kquant_k16_unit_bytes(kind);
        const uint4 hdr0 = gemv_ldg(reinterpret_cast<const uint4*>(tb + size_t(g) * 16u));
        const uint4 hdr1 = gemv_ldg(reinterpret_cast<const uint4*>(tb + size_t(g + 8u) * 16u));
        constexpr size_t qs_off = (kind == 13) ? 768u : 256u;
        const uint2 c0 = k16_u2(tb + qs_off + size_t(pair) * 512u, g);
        const uint2 c1 = k16_u2(tb + qs_off + size_t(pair) * 512u, g + 8u);
        uint32_t w0_a0 = c0.x & 0x0F0F0F0Fu, w0_a1 = c1.x & 0x0F0F0F0Fu;
        uint32_t w0_a2 = c0.y & 0x0F0F0F0Fu, w0_a3 = c1.y & 0x0F0F0F0Fu;
        uint32_t w1_a0 = (c0.x >> 4) & 0x0F0F0F0Fu, w1_a1 = (c1.x >> 4) & 0x0F0F0F0Fu;
        uint32_t w1_a2 = (c0.y >> 4) & 0x0F0F0F0Fu, w1_a3 = (c1.y >> 4) & 0x0F0F0F0Fu;
        if constexpr (kind == 13) {
            const uint2 h0 = k16_u2(tb + 256u, g);
            const uint2 h1 = k16_u2(tb + 256u, g + 8u);
            const unsigned sh0 = unsigned(2 * pair), sh1 = unsigned(2 * pair + 1);
            w0_a0 |= ((h0.x >> sh0) & 0x01010101u) << 4;
            w0_a1 |= ((h1.x >> sh0) & 0x01010101u) << 4;
            w0_a2 |= ((h0.y >> sh0) & 0x01010101u) << 4;
            w0_a3 |= ((h1.y >> sh0) & 0x01010101u) << 4;
            w1_a0 |= ((h0.x >> sh1) & 0x01010101u) << 4;
            w1_a1 |= ((h1.x >> sh1) & 0x01010101u) << 4;
            w1_a2 |= ((h0.y >> sh1) & 0x01010101u) << 4;
            w1_a3 |= ((h1.y >> sh1) & 0x01010101u) << 4;
        }
        uint32_t sc0_w, mn0_w, sc1_w, mn1_w;
        gemv_pair_scale_min(pair, hdr0.y, hdr0.z, hdr0.w, sc0_w, mn0_w);
        gemv_pair_scale_min(pair, hdr1.y, hdr1.z, hdr1.w, sc1_w, mn1_w);
        const float d0 = gemv_half(hdr0.x), dm0 = gemv_half(hdr0.x >> 16);
        const float d1 = gemv_half(hdr1.x), dm1 = gemv_half(hdr1.x >> 16);
        const float s0_r0 = float(sc0_w & 255u), s1_r0 = float(sc0_w >> 8);
        const float m0_r0 = float(mn0_w & 255u), m1_r0 = float(mn0_w >> 8);
        const float s0_r1 = float(sc1_w & 255u), s1_r1 = float(sc1_w >> 8);
        const float m0_r1 = float(mn1_w & 255u), m1_r1 = float(mn1_w >> 8);
        #pragma unroll
        for (int h = 0; h < HALVES; ++h) {
            const uint32_t* xp0 = xq + ((2 * unit) * 16 + size_t(h * 8 + g)) * 8;
            const uint32_t* xp1 = xq + ((2 * unit + 1) * 16 + size_t(h * 8 + g)) * 8;
            int g0[4] = {0, 0, 0, 0}, g1[4] = {0, 0, 0, 0};
            wmma_q8_mma32_s8(g0, w0_a0, w0_a1, w0_a2, w0_a3, __ldg(xp0 + t4), __ldg(xp0 + 4 + t4));
            wmma_q8_mma32_s8(g1, w1_a0, w1_a1, w1_a2, w1_a3, __ldg(xp1 + t4), __ldg(xp1 + 4 + t4));
            const float2 xd0 = *reinterpret_cast<const float2*>(xd + (2 * unit) * 16 + size_t(h * 8 + 2 * t4));
            const float2 xd1 = *reinterpret_cast<const float2*>(xd + (2 * unit + 1) * 16 + size_t(h * 8 + 2 * t4));
            const float2 xs0 = *reinterpret_cast<const float2*>(xs + (2 * unit) * 16 + size_t(h * 8 + 2 * t4));
            const float2 xs1 = *reinterpret_cast<const float2*>(xs + (2 * unit + 1) * 16 + size_t(h * 8 + 2 * t4));
            auto finish = [](float d, float dm, float sc0, float sc1, float mn0, float mn1,
                             float xda, float xdb, float xsa, float xsb, int da, int db) {
                const float pa = __fmul_rn(__fmul_rn(sc0, xda), float(da));
                const float pb = __fmul_rn(__fmul_rn(sc1, xdb), float(db));
                const float ma = __fmul_rn(mn0, xsa);
                const float mb = __fmul_rn(mn1, xsb);
                return __fsub_rn(__fmul_rn(d, __fadd_rn(pa, pb)), __fmul_rn(dm, __fadd_rn(ma, mb)));
            };
            sum[0][2 * h + 0] = __fadd_rn(sum[0][2 * h + 0], finish(d0, dm0, s0_r0, s1_r0, m0_r0, m1_r0, xd0.x, xd1.x, xs0.x, xs1.x, g0[0], g1[0]));
            sum[0][2 * h + 1] = __fadd_rn(sum[0][2 * h + 1], finish(d0, dm0, s0_r0, s1_r0, m0_r0, m1_r0, xd0.y, xd1.y, xs0.y, xs1.y, g0[1], g1[1]));
            sum[1][2 * h + 0] = __fadd_rn(sum[1][2 * h + 0], finish(d1, dm1, s0_r1, s1_r1, m0_r1, m1_r1, xd0.x, xd1.x, xs0.x, xs1.x, g0[2], g1[2]));
            sum[1][2 * h + 1] = __fadd_rn(sum[1][2 * h + 1], finish(d1, dm1, s0_r1, s1_r1, m0_r1, m1_r1, xd0.y, xd1.y, xs0.y, xs1.y, g0[3], g1[3]));
        }
    } else if constexpr (kind == 14 && SOA_LAYOUT == int(MATRIX_LAYOUT_KQUANT_K16)) {
        const size_t n_sb = m.cols / 256u;
        const size_t sb = unit / 2u;
        const int bh = int(unit % 2u);
        const uint8_t* tb = m.data + (tile * n_sb + sb) * Q6K_K16_UNIT_BYTES;
        const uint2 qh0 = k16_u2(tb + 2048u + size_t(bh) * 512u, g);
        const uint2 qh1 = k16_u2(tb + 2048u + size_t(bh) * 512u, g + 8u);
        const int8_t* sc0 = reinterpret_cast<const int8_t*>(tb + 3072u + size_t(bh * 16 + int(g)) * 8u);
        const int8_t* sc1 = reinterpret_cast<const int8_t*>(tb + 3072u + size_t(bh * 16 + int(g + 8u)) * 8u);
        const float d0 = gemv_half(__ldg(reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(g) * 2u)));
        const float d1 = gemv_half(__ldg(reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(g + 8u) * 2u)));
        float res[2][TWO_HALVES ? 4 : 2] = {};
        #pragma unroll
        for (int qtr = 0; qtr < 2; ++qtr) {
            const uint2 ql0 = k16_u2(tb + size_t(bh * 2 + qtr) * 512u, g);
            const uint2 ql1 = k16_u2(tb + size_t(bh * 2 + qtr) * 512u, g + 8u);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int k = pass * 2 + qtr;
                const unsigned lsh = 4u * unsigned(pass), hsh = 2u * unsigned(k);
                const uint32_t a_lo0 = gemv_q6_signed(((ql0.x >> lsh) & 0x0F0F0F0Fu) | (((qh0.x >> hsh) & 0x03030303u) << 4));
                const uint32_t a_lo1 = gemv_q6_signed(((ql1.x >> lsh) & 0x0F0F0F0Fu) | (((qh1.x >> hsh) & 0x03030303u) << 4));
                const uint32_t a_hi0 = gemv_q6_signed(((ql0.y >> lsh) & 0x0F0F0F0Fu) | (((qh0.y >> hsh) & 0x03030303u) << 4));
                const uint32_t a_hi1 = gemv_q6_signed(((ql1.y >> lsh) & 0x0F0F0F0Fu) | (((qh1.y >> hsh) & 0x03030303u) << 4));
                const int sl0 = int(__ldg(sc0 + 2 * k)), sh0 = int(__ldg(sc0 + 2 * k + 1));
                const int sl1 = int(__ldg(sc1 + 2 * k)), sh1 = int(__ldg(sc1 + 2 * k + 1));
                const size_t grp = unit * 4 + size_t(k);
                #pragma unroll
                for (int h = 0; h < HALVES; ++h) {
                    const uint32_t* xp = xq + (grp * 16 + size_t(h * 8 + g)) * 8;
                    int lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};
                    wmma_q8_mma16_s8(lo, a_lo0, a_lo1, __ldg(xp + t4));
                    wmma_q8_mma16_s8(hi, a_hi0, a_hi1, __ldg(xp + 4 + t4));
                    const float2 sc = *reinterpret_cast<const float2*>(xd + grp * 16 + size_t(h * 8 + 2 * t4));
                    res[0][2 * h + 0] = fmaf(sc.x, float(sl0 * lo[0] + sh0 * hi[0]), res[0][2 * h + 0]);
                    res[0][2 * h + 1] = fmaf(sc.y, float(sl0 * lo[1] + sh0 * hi[1]), res[0][2 * h + 1]);
                    res[1][2 * h + 0] = fmaf(sc.x, float(sl1 * lo[2] + sh1 * hi[2]), res[1][2 * h + 0]);
                    res[1][2 * h + 1] = fmaf(sc.y, float(sl1 * lo[3] + sh1 * hi[3]), res[1][2 * h + 1]);
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < (TWO_HALVES ? 4 : 2); ++v) {
            sum[0][v] = __fadd_rn(sum[0][v], __fmul_rn(d0, res[0][v]));
            sum[1][v] = __fadd_rn(sum[1][v], __fmul_rn(d1, res[1][v]));
        }
    }
}

#endif

template<int kind, unsigned W>
constexpr size_t wmma_stage_bytes() {
    if constexpr (kind == 12) return size_t(W) * 36;
    else if constexpr (kind == 13) return size_t(W) * 44;
    else if constexpr (kind == 23) return size_t(W) * 34;
    else if constexpr (kind == 8) return size_t(W) * 34;
    else return size_t(W) * 105; // kind == 14 (Q6_K)
}

template<int kind, unsigned W>
constexpr size_t wmma_stage_stride() {
    constexpr size_t raw = (wmma_stage_bytes<kind, W>() + 15) & ~size_t(15);
    return (raw % 32 == 0) ? (raw + 16) : raw;
}

template<int kind, unsigned LANES, bool TWO_HALVES, int M_TILES = 1, int SOA_LAYOUT = 0>
__global__ void __launch_bounds__((LANES == 32 ? 16 : LANES) * 32) gemv_q8_wmma_kernel(
    WmmaGemvList list, const uint32_t* stage, size_t vectors, float* output, LinkTail tail) {
    SD_KERNEL_ACQUIRE;
    static_assert(M_TILES >= 1 && M_TILES <= 4 && (M_TILES == 1 || TWO_HALVES), "WMMA M_TILES in 1..4");
    constexpr unsigned W = LANES == 32 ? 16u : LANES;
    constexpr unsigned V_SLOTS = TWO_HALVES ? 16u : 8u;
    constexpr bool USE_STAGE = (SOA_LAYOUT == 0) && (W >= 4u);
    constexpr size_t STAGE_STRIDE = USE_STAGE ? wmma_stage_stride<kind, W>() : 16;
    constexpr bool DOUBLE_BUF = USE_STAGE && (2 * 16 * STAGE_STRIDE <= 28672);
    union SharedBuf {
        float red[W][16][V_SLOTS];
        uint8_t w_stage[DOUBLE_BUF ? 2 : 1][16][STAGE_STRIDE];
    };
    __shared__ __align__(16) SharedBuf sh;

    const size_t tile = size_t(blockIdx.x);
    unsigned sel = 0;
    for (unsigned i = 1; i < list.count; ++i)
        if (list.items[i].first_tile <= tile) sel = i;
    const WmmaGemvItem& item = list.items[sel];
    const Matrix& m = item.matrix;
    const size_t row0 = (tile - item.first_tile) * 16;
    const size_t cols = m.cols;
    const size_t units = cols / GemvQ8<kind>::elements;
    const size_t groups = cols / 32;
    const size_t tile_words = groups * (gemv_q8_needs_sum(kind) ? 160u : 144u);

    const unsigned wave = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;

    // Coalesced per-row HBM staging helper: 2*W consecutive threads load 128B-coalesced weight bursts
    // for one of the 16 rows into sh.w_stage[buf][load_row], eliminating 16-row strided sector amplification.
    auto stage_weights = [&](size_t u_base, unsigned buf) {
        if constexpr (USE_STAGE) {
            constexpr unsigned TPR = 2u * W;
            const unsigned load_row = threadIdx.x / TPR;
            const unsigned load_tid = threadIdx.x % TPR;
            const size_t lr = (row0 + load_row < m.rows) ? (row0 + load_row) : row0;
            const size_t u_rem = min(size_t(W), units - u_base);
            if constexpr (kind == 12 || kind == 13) {
                constexpr size_t sb_bytes = (kind == 13) ? 176 : 144;
                const size_t src_off = (u_base / 4) * sb_bytes;
                const size_t copy_bytes = ((u_rem + 3) / 4) * sb_bytes;
                const uint4* src = reinterpret_cast<const uint4*>(m.data + lr * m.row_bytes + src_off);
                uint4* dst = reinterpret_cast<uint4*>(sh.w_stage[buf][load_row]);
                const unsigned n_vec = unsigned(copy_bytes >> 4);
                for (unsigned j = load_tid; j < n_vec; j += TPR) dst[j] = src[j];
            } else if constexpr (kind == 23 || kind == 8) {
                const size_t src_off = (kind == 23) ? ((u_base / 4) * 136) : (u_base * 34);
                const size_t copy_bytes = (kind == 23) ? (((u_rem + 3) / 4) * 136) : (u_rem * 34);
                const uint2* src = reinterpret_cast<const uint2*>(m.data + lr * m.row_bytes + src_off);
                uint2* dst = reinterpret_cast<uint2*>(sh.w_stage[buf][load_row]);
                const unsigned n_vec = unsigned(copy_bytes >> 3);
                for (unsigned j = load_tid; j < n_vec; j += TPR) dst[j] = src[j];
            } else { // kind == 14 (Q6_K)
                const size_t src_off = (u_base / 2) * 210;
                const size_t copy_bytes = ((u_rem + 1) / 2) * 210;
                if (((m.row_bytes | src_off | copy_bytes) & 3u) == 0) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(m.data + lr * m.row_bytes + src_off);
                    uint32_t* dst = reinterpret_cast<uint32_t*>(sh.w_stage[buf][load_row]);
                    const unsigned n_vec = unsigned(copy_bytes >> 2);
                    for (unsigned j = load_tid; j < n_vec; j += TPR) dst[j] = src[j];
                } else {
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(m.data + lr * m.row_bytes + src_off);
                    uint16_t* dst = reinterpret_cast<uint16_t*>(sh.w_stage[buf][load_row]);
                    const unsigned n_vec = unsigned(copy_bytes >> 1);
                    for (unsigned j = load_tid; j < n_vec; j += TPR) dst[j] = src[j];
                }
            }
        }
    };

#if defined(__HIPCC__)
    const unsigned g = lane / 16;
    const unsigned r = lane % 16;
    float sum_lo[M_TILES][8] = {};
    float sum_hi[(LANES == 32) ? M_TILES : 1][8] = {};
    auto eval_unit_rdna4 = [&](const uint8_t* wptr, size_t w_u, size_t u, auto hi_tag) {
        constexpr bool USE_HI = decltype(hi_tag)::value;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t* st_mt = stage + size_t(mt) * tile_words;
            const float* xd_mt = reinterpret_cast<const float*>(st_mt + groups * 128);
            const float* xs_mt = gemv_q8_needs_sum(kind) ? reinterpret_cast<const float*>(st_mt + groups * 144) : nullptr;
            if constexpr (LANES == 32 && USE_HI) {
                wmma_q8_unit_rdna4<kind, TWO_HALVES>(wptr, w_u, u, st_mt, xd_mt, xs_mt, g, r, sum_hi[mt]);
            } else {
                wmma_q8_unit_rdna4<kind, TWO_HALVES>(wptr, w_u, u, st_mt, xd_mt, xs_mt, g, r, sum_lo[mt]);
            }
            if constexpr (M_TILES > 1) __builtin_amdgcn_sched_barrier(0);
        }
    };
    if constexpr (DOUBLE_BUF) {
        if (units > 0) {
            stage_weights(0, 0u);
            __syncthreads();
            for (size_t u_base = 0; u_base < units; u_base += 2 * W) {
                if (u_base + W < units) stage_weights(u_base + W, 1u);
                const size_t u0 = u_base + wave;
                if (u0 < units) eval_unit_rdna4(sh.w_stage[0][r], wave, u0, std::false_type{});
                __syncthreads();
                if (u_base + W < units) {
                    if (u_base + 2 * W < units) stage_weights(u_base + 2 * W, 0u);
                    const size_t u1 = u_base + W + wave;
                    if (u1 < units) eval_unit_rdna4(sh.w_stage[1][r], wave, u1, std::true_type{});
                    __syncthreads();
                }
            }
        }
        if constexpr (LANES == 32) {
            if (TWO_HALVES || g == 0) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sum_lo[mt][i] = sum_lo[mt][i] + sum_hi[mt][i];
            }
        }
    } else if constexpr (USE_STAGE) {
        for (size_t u_base = 0; u_base < units; u_base += 2 * W) {
            stage_weights(u_base, 0u);
            __syncthreads();
            const size_t u0 = u_base + wave;
            if (u0 < units) eval_unit_rdna4(sh.w_stage[0][r], wave, u0, std::false_type{});
            __syncthreads();
            if (u_base + W < units) {
                stage_weights(u_base + W, 0u);
                __syncthreads();
                const size_t u1 = u_base + W + wave;
                if (u1 < units) eval_unit_rdna4(sh.w_stage[0][r], wave, u1, std::true_type{});
                __syncthreads();
            }
        }
        if constexpr (LANES == 32) {
            if (TWO_HALVES || g == 0) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sum_lo[mt][i] = sum_lo[mt][i] + sum_hi[mt][i];
            }
        }
    } else if constexpr (SOA_LAYOUT != 0) {
        const size_t local_tile = tile - item.first_tile;
        auto eval_soa = [&](size_t u, auto hi_tag) {
            constexpr bool USE_HI = decltype(hi_tag)::value;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t* st_mt = stage + size_t(mt) * tile_words;
                const float* xd_mt = reinterpret_cast<const float*>(st_mt + groups * 128);
                const float* xs_mt = gemv_q8_needs_sum(kind) ? reinterpret_cast<const float*>(st_mt + groups * 144) : nullptr;
                if constexpr (LANES == 32 && USE_HI) {
                    wmma_q8_unit_rdna4_k16<kind, TWO_HALVES>(m, local_tile, u, st_mt, xd_mt, xs_mt, g, r, sum_hi[mt]);
                } else {
                    wmma_q8_unit_rdna4_k16<kind, TWO_HALVES>(m, local_tile, u, st_mt, xd_mt, xs_mt, g, r, sum_lo[mt]);
                }
                if constexpr (M_TILES > 1) __builtin_amdgcn_sched_barrier(0);
            }
        };
        if constexpr (LANES == 32) {
            for (size_t u_base = 0; u_base < units; u_base += 32u) {
                if (u_base + wave < units) eval_soa(u_base + wave, std::false_type{});
                if (u_base + 16u + wave < units) eval_soa(u_base + 16u + wave, std::true_type{});
            }
            if (TWO_HALVES || g == 0) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sum_lo[mt][i] = sum_lo[mt][i] + sum_hi[mt][i];
            }
        } else {
            for (size_t u = wave; u < units; u += LANES) {
                eval_soa(u, std::false_type{});
            }
        }
    } else {
        const size_t my_row = row0 + r < m.rows ? row0 + r : row0;
        const uint8_t* wrow = m.data + my_row * m.row_bytes;
        for (size_t u = wave; u < units; u += LANES) {
            eval_unit_rdna4(wrow, u, u, std::false_type{});
        }
    }
#else
    const unsigned g = lane / 4;
    const unsigned t4 = lane % 4;
    constexpr int NV = TWO_HALVES ? 4 : 2;
    float sum_lo[M_TILES][2][NV] = {};
    float sum_hi[(LANES == 32) ? M_TILES : 1][2][NV] = {};
    auto eval_unit_cuda = [&](const uint8_t* w0, const uint8_t* w1, size_t w_u, size_t u, auto hi_tag, auto shared_tag) {
        constexpr bool USE_HI = decltype(hi_tag)::value;
        constexpr bool SW = decltype(shared_tag)::value;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t* st_mt = stage + size_t(mt) * tile_words;
            const float* xd_mt = reinterpret_cast<const float*>(st_mt + groups * 128);
            const float* xs_mt = gemv_q8_needs_sum(kind) ? reinterpret_cast<const float*>(st_mt + groups * 144) : nullptr;
            if constexpr (LANES == 32 && USE_HI) {
                wmma_q8_unit_cuda<kind, TWO_HALVES, SW>(w0, w1, w_u, u, st_mt, xd_mt, xs_mt, g, t4, sum_hi[mt]);
            } else {
                wmma_q8_unit_cuda<kind, TWO_HALVES, SW>(w0, w1, w_u, u, st_mt, xd_mt, xs_mt, g, t4, sum_lo[mt]);
            }
        }
    };
    if constexpr (DOUBLE_BUF) {
        if (units > 0) {
            stage_weights(0, 0u);
            __syncthreads();
            for (size_t u_base = 0; u_base < units; u_base += 2 * W) {
                if (u_base + W < units) stage_weights(u_base + W, 1u);
                const size_t u0 = u_base + wave;
                if (u0 < units) eval_unit_cuda(sh.w_stage[0][g], sh.w_stage[0][g + 8], wave, u0, std::false_type{}, std::true_type{});
                __syncthreads();
                if (u_base + W < units) {
                    if (u_base + 2 * W < units) stage_weights(u_base + 2 * W, 0u);
                    const size_t u1 = u_base + W + wave;
                    if (u1 < units) eval_unit_cuda(sh.w_stage[1][g], sh.w_stage[1][g + 8], wave, u1, std::true_type{}, std::true_type{});
                    __syncthreads();
                }
            }
        }
        if constexpr (LANES == 32) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr)
                    #pragma unroll
                    for (int v = 0; v < NV; ++v) sum_lo[mt][rr][v] = sum_lo[mt][rr][v] + sum_hi[mt][rr][v];
        }
    } else if constexpr (USE_STAGE) {
        for (size_t u_base = 0; u_base < units; u_base += 2 * W) {
            stage_weights(u_base, 0u);
            __syncthreads();
            const size_t u0 = u_base + wave;
            if (u0 < units) eval_unit_cuda(sh.w_stage[0][g], sh.w_stage[0][g + 8], wave, u0, std::false_type{}, std::true_type{});
            __syncthreads();
            if (u_base + W < units) {
                stage_weights(u_base + W, 0u);
                __syncthreads();
                const size_t u1 = u_base + W + wave;
                if (u1 < units) eval_unit_cuda(sh.w_stage[0][g], sh.w_stage[0][g + 8], wave, u1, std::true_type{}, std::true_type{});
                __syncthreads();
            }
        }
        if constexpr (LANES == 32) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr)
                    #pragma unroll
                    for (int v = 0; v < NV; ++v) sum_lo[mt][rr][v] = sum_lo[mt][rr][v] + sum_hi[mt][rr][v];
        }
    } else if constexpr (SOA_LAYOUT != 0) {
        const size_t local_tile = tile - item.first_tile;
        auto eval_soa = [&](size_t u, auto hi_tag) {
            constexpr bool USE_HI = decltype(hi_tag)::value;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t* st_mt = stage + size_t(mt) * tile_words;
                const float* xd_mt = reinterpret_cast<const float*>(st_mt + groups * 128);
                const float* xs_mt = gemv_q8_needs_sum(kind) ? reinterpret_cast<const float*>(st_mt + groups * 144) : nullptr;
                if constexpr (LANES == 32 && USE_HI) {
                    wmma_q8_unit_cuda_soa<kind, SOA_LAYOUT, TWO_HALVES>(m, local_tile, u, st_mt, xd_mt, xs_mt, g, t4, sum_hi[mt]);
                } else {
                    wmma_q8_unit_cuda_soa<kind, SOA_LAYOUT, TWO_HALVES>(m, local_tile, u, st_mt, xd_mt, xs_mt, g, t4, sum_lo[mt]);
                }
            }
        };
        if constexpr (LANES == 32) {
            for (size_t u_base = 0; u_base < units; u_base += 32u) {
                if (u_base + wave < units) eval_soa(u_base + wave, std::false_type{});
                if (u_base + 16u + wave < units) eval_soa(u_base + 16u + wave, std::true_type{});
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr)
                    #pragma unroll
                    for (int v = 0; v < NV; ++v) sum_lo[mt][rr][v] = __fadd_rn(sum_lo[mt][rr][v], sum_hi[mt][rr][v]);
        } else {
            for (size_t u = wave; u < units; u += LANES) {
                eval_soa(u, std::false_type{});
            }
        }
    } else {
        const size_t r_lo = row0 + g < m.rows ? row0 + g : row0;
        const size_t r_hi = row0 + g + 8 < m.rows ? row0 + g + 8 : row0;
        const uint8_t* wrow0 = m.data + r_lo * m.row_bytes;
        const uint8_t* wrow1 = m.data + r_hi * m.row_bytes;
        for (size_t u = wave; u < units; u += LANES) {
            eval_unit_cuda(wrow0, wrow1, u, u, std::false_type{}, std::false_type{});
        }
    }
#endif

    GemvResidual res = list.residual;
    if (tail.state) res.peer = link_tail_slot(tail);
    constexpr unsigned total_out = 16u * V_SLOTS;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        if constexpr (M_TILES > 1) {
            if (mt > 0) __syncthreads();
        }
#if defined(__HIPCC__)
        if constexpr (TWO_HALVES) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh.red[wave][r][g * 8 + i] = sum_lo[mt][i];
        } else if (g == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh.red[wave][r][i] = sum_lo[mt][i];
        }
#else
        sh.red[wave][g][2 * t4] = sum_lo[mt][0][0];
        sh.red[wave][g][2 * t4 + 1] = sum_lo[mt][0][1];
        sh.red[wave][g + 8][2 * t4] = sum_lo[mt][1][0];
        sh.red[wave][g + 8][2 * t4 + 1] = sum_lo[mt][1][1];
        if constexpr (TWO_HALVES) {
            sh.red[wave][g][8 + 2 * t4] = sum_lo[mt][0][2];
            sh.red[wave][g][8 + 2 * t4 + 1] = sum_lo[mt][0][3];
            sh.red[wave][g + 8][8 + 2 * t4] = sum_lo[mt][1][2];
            sh.red[wave][g + 8][8 + 2 * t4 + 1] = sum_lo[mt][1][3];
        }
#endif
        __syncthreads();
        for (unsigned idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
            const unsigned r_out = idx / V_SLOTS;
            const unsigned v_out = idx % V_SLOTS;
            const size_t v_global = size_t(mt) * 16 + size_t(v_out);
            const size_t row = row0 + r_out;
            if (row < m.rows && v_global < vectors) {
                float p[W];
                #pragma unroll
                for (unsigned s = 0; s < W; ++s) p[s] = sh.red[s][r_out][v_out];
                #pragma unroll
                for (unsigned step = W / 2; step >= 1; step >>= 1) {
                    #pragma unroll
                    for (unsigned s = 0; s < step; ++s) p[s] = p[s] + p[s + step];
                }
                gemv_store(m, row, int(v_global), p[0], output, list.output_stride, res);
            }
        }
    }
    if (tail.state) link_tail(tail);
}

template<int kind, int SOA_LAYOUT>
void launch_gemv_q8_wmma_soa(hipStream_t stream, const FixedGemv& list, const float* input, size_t vectors,
                             uint32_t* stage, float* output, const LinkTail* tail, bool prestaged) {
    const Matrix& first = list.items[0].matrix;
    const size_t m_tiles = (vectors + 15) / 16;
    if (!prestaged) {
        const size_t total = m_tiles * size_t(16) * (first.cols / 32);
        const unsigned qblocks = unsigned((total + 255) / 256);
        gemv_q8_quantize_wmma<kind><<<qblocks, 256, 0, stream>>>(
            input, first.input_offset, list.input_stride, first.cols, vectors, m_tiles, stage);
    }
    const LinkTail lt = tail ? *tail : LinkTail{};
    const bool two_halves = vectors > 8;
    constexpr unsigned lane_set[5] = {2u, 4u, 8u, 16u, 32u};
    for (unsigned target_lanes : lane_set) {
        WmmaGemvList sub{};
        sub.output_stride = list.output_stride;
        sub.residual = list.residual;
        uint32_t tiles = 0;
        for (unsigned i = 0; i < list.count; ++i) {
            if (list.items[i].lanes == target_lanes) {
                sub.items[sub.count++] = {list.items[i].matrix, tiles};
                tiles += uint32_t((list.items[i].matrix.rows + 15) / 16);
            }
        }
        if (!sub.count) continue;
        #define SD_Q8_WMMA_DISPATCH(L) \
            if (m_tiles == 1) { \
                if (two_halves) gemv_q8_wmma_kernel<kind, L, true, 1, SOA_LAYOUT><<<tiles, (L == 32 ? 16u : L) * 32u, 0, stream>>>(sub, stage, vectors, output, lt); \
                else gemv_q8_wmma_kernel<kind, L, false, 1, SOA_LAYOUT><<<tiles, (L == 32 ? 16u : L) * 32u, 0, stream>>>(sub, stage, vectors, output, lt); \
            } else if (m_tiles == 2) { \
                gemv_q8_wmma_kernel<kind, L, true, 2, SOA_LAYOUT><<<tiles, (L == 32 ? 16u : L) * 32u, 0, stream>>>(sub, stage, vectors, output, lt); \
            } else if (m_tiles == 3) { \
                gemv_q8_wmma_kernel<kind, L, true, 3, SOA_LAYOUT><<<tiles, (L == 32 ? 16u : L) * 32u, 0, stream>>>(sub, stage, vectors, output, lt); \
            } else { \
                gemv_q8_wmma_kernel<kind, L, true, 4, SOA_LAYOUT><<<tiles, (L == 32 ? 16u : L) * 32u, 0, stream>>>(sub, stage, vectors, output, lt); \
            }
        switch (target_lanes) {
            case 2u: SD_Q8_WMMA_DISPATCH(2u) break;
            case 4u: SD_Q8_WMMA_DISPATCH(4u) break;
            case 8u: SD_Q8_WMMA_DISPATCH(8u) break;
            case 16u: SD_Q8_WMMA_DISPATCH(16u) break;
            default: SD_Q8_WMMA_DISPATCH(32u) break;
        }
        #undef SD_Q8_WMMA_DISPATCH
    }
}

template<int kind>
void launch_gemv_q8_wmma(hipStream_t stream, const FixedGemv& list, const float* input, size_t vectors,
                         uint32_t* stage, float* output, const LinkTail* tail) {
    launch_gemv_q8_wmma_soa<kind, 0>(stream, list, input, vectors, stage, output, tail);
}
