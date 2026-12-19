#pragma once
// Direct W4A8/W6A8 INT8 WMMA / Tensor-Core prefill GEMM for Muse-Glimmer-1.5-30B (steps > 16)
// across all five Q8 formats: Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), and IQ4_XS (23).
//
// Eliminates FP16 weight expansion writes/reads (50+ GB/GPU/batch) and runs directly on
// RDNA4 (gfx1200/gfx1201) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12 (353 TOPS/GPU)
// and CUDA (sm_80+) mma.sync.aligned.m16n8k32 / m16n8k16 with fixed 128x64 tiles (256 threads,
// 4x2 warps), coalesced wave-per-row super-block weight staging in LDS, M-inner/N-outer grid
// scheduling for L2 weight reuse across token tiles, zero stack/scratch spills, and batch-size-
// invariant K reduction order.
// Included inside namespace sdgpu from muse_glimmer.cu.

constexpr unsigned MUSE_PQ8_LD = 10; // 8 data words + 2 pad words -> 8-byte aligned, low-conflict LDS

#if defined(__HIPCC__)
typedef int muse_pq8_i32x2 __attribute__((ext_vector_type(2)));
typedef int muse_pq8_i32x8 __attribute__((ext_vector_type(8)));
typedef float muse_pq8_f32x8 __attribute__((ext_vector_type(8)));

template<bool A_SIGN, bool B_SIGN>
__device__ __forceinline__ muse_pq8_i32x8 muse_pq8_iu8(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, muse_pq8_i32x8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const muse_pq8_i32x2 va = {int(a0), int(a1)};
    const muse_pq8_i32x2 vb = {int(b0), int(b1)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGN, va, B_SIGN, vb, c, false);
#else
    (void)a0; (void)a1; (void)b0; (void)b1;
    return c;
#endif
}
#else
__device__ __forceinline__ void muse_pq8_mma32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void muse_pq8_mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#else
    (void)c; (void)a0; (void)a1; (void)b0; __trap();
#endif
}
#endif

// Register-only IQ4_XS 16-entry signed LUT (zero stack / constant memory indexing).
__device__ __forceinline__ uint32_t muse_pq8_iq4_lut(uint32_t nibble4) {
    constexpr uint64_t LO = 0xF6EADDCFBFAD9881ull; // {-127,-104,-83,-65,-49,-35,-22,-10}
    constexpr uint64_t HI = 0x7159453526190D01ull; // {   1,  13, 25, 38, 53, 69, 89,113}
    auto map = [](uint32_t n) -> uint32_t {
        const uint64_t tbl = (n & 8u) ? HI : LO;
        return uint32_t((tbl >> ((n & 7u) * 8u)) & 0xFFu);
    };
    return map(nibble4 & 15u)
         | (map((nibble4 >> 8) & 15u) << 8)
         | (map((nibble4 >> 16) & 15u) << 16)
         | (map((nibble4 >> 24) & 15u) << 24);
}

__device__ __forceinline__ uint32_t muse_pq8_q6_signed(uint32_t codes) {
    return ((codes | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

// Pure bit-shift Q4_K/Q5_K scale/min unpack (zero stack array, zero scratch spills even un-unrolled).
__device__ __forceinline__ void muse_pq8_pair_scale_min(
    int pair, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t& sc0, uint32_t& sc1, uint32_t& m0, uint32_t& m1) {
    if (pair < 2) {
        const unsigned sh = unsigned(pair) * 16u;
        sc0 = (s0 >> sh) & 63u;
        sc1 = (s0 >> (sh + 8u)) & 63u;
        m0 = (s1 >> sh) & 63u;
        m1 = (s1 >> (sh + 8u)) & 63u;
    } else {
        const unsigned sh = unsigned(pair - 2) * 16u;
        sc0 = ((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4);
        m0 = ((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4);
        sc1 = ((s2 >> (sh + 8u)) & 15u) | (((s0 >> (sh + 14u)) & 3u) << 4);
        m1 = ((s2 >> (sh + 12u)) & 15u) | (((s1 >> (sh + 14u)) & 3u) << 4);
    }
}

__device__ __forceinline__ float muse_pq8_half(uint32_t bits) {
    __half h;
    const uint16_t raw = uint16_t(bits & 0xFFFFu);
    std::memcpy(&h, &raw, 2);
    return __half2float(h);
}

// Quantize all `steps` input vectors once into 128-token tile-major Q8_1 staging inside `scratch`:
//   xq: uint32_t[m_tiles][groups][128][8]
//   xd: float[m_tiles][groups][128]
//   xs: float[m_tiles][groups][128] (when NEEDS_SUM)
template<bool NEEDS_SUM>
__global__ void __launch_bounds__(256) muse_prefill_q8_quantize_kernel(
    const float* __restrict__ input,
    size_t input_stride,
    size_t cols,
    size_t steps,
    uint32_t* __restrict__ xq,
    float* __restrict__ xd,
    float* __restrict__ xs) {
    SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const size_t m_tiles = (steps + 127) / 128;
    const size_t total = m_tiles * groups * 128;
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= total) return;

    const size_t tm = at & 127u;
    const size_t mg = at >> 7;
    const size_t mt = mg / groups;
    const size_t g = mg % groups;
    const size_t m = mt * 128 + tm;

    uint32_t* dst_q = xq + at * 8;
    if (m < steps) {
        const float* from = input + m * input_stride + g * 32;
        float4 v[8];
        float top = 0.0f;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = *reinterpret_cast<const float4*>(from + 4 * i);
            top = fmaxf(top, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
            if constexpr (NEEDS_SUM) sum += (v[i].x + v[i].y) + (v[i].z + v[i].w);
        }
        const float inv = top > 0.0f ? (127.0f / top) : 0.0f;
        uint32_t w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto qbyte = [&](float x) -> uint32_t { return uint32_t(int(rintf(x * inv)) & 255); };
            w[i] = qbyte(v[i].x) | (qbyte(v[i].y) << 8) | (qbyte(v[i].z) << 16) | (qbyte(v[i].w) << 24);
        }
        uint4* dst4 = reinterpret_cast<uint4*>(dst_q);
        dst4[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst4[1] = make_uint4(w[4], w[5], w[6], w[7]);
        xd[at] = top / 127.0f;
        if constexpr (NEEDS_SUM) xs[at] = sum;
    } else {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_q);
        dst4[0] = make_uint4(0u, 0u, 0u, 0u);
        dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        xd[at] = 0.0f;
        if constexpr (NEEDS_SUM) xs[at] = 0.0f;
    }
}

// 128x128 tiled W4A8/W8A8 INT8 WMMA GEMM for Q8_0 (8), Q4_K (12), Q5_K (13), IQ4_XS (23):
// 256 threads = 8 warps (4 M-warps x 2 N-warps, each warp owns 32x64 = 2x4 tiles on RDNA4 / 4x4 on CUDA),
// coalesced wave-per-row super-block weight loads into LDS (`smem_w`), BK=32 single-group unpacked staging
// (<= 30.7 KiB LDS on Q4_K/IQ4_XS -> 2 WG/CU), hoisted float4 activation scales reused 4x across N,
// ping-pong dual INT32 WMMA accumulators overlapping matrix ops with FP32 scale VALU, and zero spills.
template<int kind>
__global__ void __launch_bounds__(256) muse_prefill_q8_wmma_kernel(
    const uint8_t* __restrict__ weights,
    size_t row_bytes,
    size_t rows,
    size_t cols,
    size_t steps,
    const uint32_t* __restrict__ xq,
    const float* __restrict__ xd,
    const float* __restrict__ xs,
    float* __restrict__ output,
    size_t output_stride) {
    SD_KERNEL_ACQUIRE;
    constexpr bool NEEDS_SUM = (kind == 12 || kind == 13);
    constexpr bool B_SIGN = (kind == 8 || kind == 23);
    constexpr unsigned W_WORDS = (kind == 13) ? 44u : (kind == 12) ? 36u : (kind == 23) ? 34u : 9u;

    // Grid is (m_tiles, n_tiles) so all M-tiles sharing the same 128 weight rows hit L2 simultaneously.
    const size_t mt = size_t(blockIdx.x);
    const size_t n_base = size_t(blockIdx.y) * 128;
    const size_t m_base = mt * 128;
    if (n_base >= rows || m_base >= steps) return;

    const unsigned tid = threadIdx.x; // 0..255
    const unsigned warp = tid >> 5;   // 0..7
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned wm = warp >> 1;    // 0..3 (32 M-rows each -> 128)
    const unsigned wn = warp & 1u;    // 0..1 (64 N-rows each -> 128)
    const size_t groups = cols / 32;
    const size_t super_blocks = cols / 256;

    __shared__ __align__(16) uint32_t smem_a[128][MUSE_PQ8_LD];
    __shared__ __align__(16) uint32_t smem_b[128][MUSE_PQ8_LD];
    __shared__ __align__(16) uint32_t smem_w[128][W_WORDS];
    __shared__ __align__(16) float smem_ad[128];
    __shared__ __align__(16) float smem_as[128];
    __shared__ __align__(16) float smem_wd[128];
    __shared__ __align__(16) float smem_wm[128];

#if defined(__HIPCC__)
    muse_pq8_f32x8 acc[2][4] = {};
    const unsigned r = lane & 15u;
    const unsigned hg = lane >> 4;
#else
    float acc[4][4][4] = {};
    const unsigned g_idx = lane >> 2;
    const unsigned t4 = lane & 3u;
#endif

    // A loader & B unpacker: 256 threads -> 128 rows x 2 halves (1 uint4 / 4 words each).
    const unsigned row128 = tid >> 1; // 0..127
    const unsigned half2 = tid & 1u;  // 0..1

    for (size_t sb = 0; sb < super_blocks; ++sb) {
        // Coalesced wave-per-row super-block weight load into smem_w (128B full-wave bursts).
        if constexpr (kind == 12 || kind == 13 || kind == 23) {
            constexpr size_t SB_BYTES = (kind == 13) ? 176 : (kind == 12) ? 144 : 136;
            for (unsigned rr = 0; rr < 16u; ++rr) {
                const unsigned row_loc = warp * 16u + rr;
                const size_t n_row = n_base + size_t(row_loc);
                if (n_row < rows) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(weights + n_row * row_bytes + sb * SB_BYTES);
                    smem_w[row_loc][lane] = src[lane];
                    if (lane < (W_WORDS - 32u)) {
                        smem_w[row_loc][32u + lane] = src[32u + lane];
                    }
                } else {
                    smem_w[row_loc][lane] = 0u;
                    if (lane < (W_WORDS - 32u)) {
                        smem_w[row_loc][32u + lane] = 0u;
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int pair = g >> 1;
            const unsigned grp = unsigned(g & 1);
            const size_t g_abs = sb * 8 + size_t(g);

            // 1. Cooperative load of 1 group (32 cols) x 128 tokens of quantized activations into smem_a.
            const size_t mg = mt * groups + g_abs;
            const size_t a_idx = mg * 128 + row128;
            const uint4 v4 = reinterpret_cast<const uint4*>(xq + a_idx * 8)[half2];
            uint2* dst_a = reinterpret_cast<uint2*>(&smem_a[row128][half2 * 4u]);
            dst_a[0] = make_uint2(v4.x, v4.y);
            dst_a[1] = make_uint2(v4.z, v4.w);
            if (tid < 128u) {
                smem_ad[tid] = xd[mg * 128 + tid];
                if constexpr (NEEDS_SUM) smem_as[tid] = xs[mg * 128 + tid];
            }

            // 2. Unpack 128 weight rows x 32 cols into smem_b from coalesced LDS smem_w.
            if constexpr (kind == 12) {
                const uint32_t* w = smem_w[row128];
                const uint4 qv = *reinterpret_cast<const uint4*>(&w[4u + 8u * unsigned(pair) + 4u * half2]);
                const unsigned sh = grp * 4u;
                uint32_t* dst = &smem_b[row128][half2 * 4u];
                dst[0] = (qv.x >> sh) & 0x0F0F0F0Fu;
                dst[1] = (qv.y >> sh) & 0x0F0F0F0Fu;
                dst[2] = (qv.z >> sh) & 0x0F0F0F0Fu;
                dst[3] = (qv.w >> sh) & 0x0F0F0F0Fu;
                if (half2 == 0u) {
                    uint32_t sc0, sc1, m0, m1;
                    muse_pq8_pair_scale_min(pair, w[1], w[2], w[3], sc0, sc1, m0, m1);
                    const uint32_t h0 = w[0];
                    smem_wd[row128] = muse_pq8_half(h0) * float(grp == 0u ? sc0 : sc1);
                    smem_wm[row128] = -muse_pq8_half(h0 >> 16) * float(grp == 0u ? m0 : m1);
                }
            } else if constexpr (kind == 13) {
                const uint32_t* w = smem_w[row128];
                const uint4 qv = *reinterpret_cast<const uint4*>(&w[12u + 8u * unsigned(pair) + 4u * half2]);
                const uint4 q5_hi = *reinterpret_cast<const uint4*>(&w[4u + 4u * half2]);
                const unsigned sh = grp * 4u;
                const unsigned hsh = unsigned(2 * pair) + grp;
                uint32_t* dst = &smem_b[row128][half2 * 4u];
                dst[0] = ((qv.x >> sh) & 0x0F0F0F0Fu) | (((q5_hi.x >> hsh) & 0x01010101u) << 4);
                dst[1] = ((qv.y >> sh) & 0x0F0F0F0Fu) | (((q5_hi.y >> hsh) & 0x01010101u) << 4);
                dst[2] = ((qv.z >> sh) & 0x0F0F0F0Fu) | (((q5_hi.z >> hsh) & 0x01010101u) << 4);
                dst[3] = ((qv.w >> sh) & 0x0F0F0F0Fu) | (((q5_hi.w >> hsh) & 0x01010101u) << 4);
                if (half2 == 0u) {
                    uint32_t sc0, sc1, m0, m1;
                    muse_pq8_pair_scale_min(pair, w[1], w[2], w[3], sc0, sc1, m0, m1);
                    const uint32_t h0 = w[0];
                    smem_wd[row128] = muse_pq8_half(h0) * float(grp == 0u ? sc0 : sc1);
                    smem_wm[row128] = -muse_pq8_half(h0 >> 16) * float(grp == 0u ? m0 : m1);
                }
            } else if constexpr (kind == 23) {
                const uint32_t* w = smem_w[row128];
                const uint32_t* pk = &w[2u + 8u * unsigned(pair) + 4u * grp];
                const unsigned sh = half2 * 4u;
                uint32_t* dst = &smem_b[row128][half2 * 4u];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    dst[m] = muse_pq8_iq4_lut((pk[m] >> sh) & 0x0F0F0F0Fu);
                }
                if (half2 == 0u) {
                    const uint32_t w0 = w[0], w1 = w[1];
                    const uint32_t high = w0 >> 16;
                    const int sc = int(((w1 >> (4 * g)) & 15u) | (((high >> (2 * g)) & 3u) << 4)) - 32;
                    smem_wd[row128] = muse_pq8_half(w0) * float(sc);
                }
            } else if constexpr (kind == 8) {
                // Coalesced wave-per-row load of 1 Q8_0 block (34 bytes = 17 uint16s) per row into smem_w.
                for (unsigned rr = 0; rr < 16u; ++rr) {
                    const unsigned row_loc = warp * 16u + rr;
                    const size_t n_row = n_base + size_t(row_loc);
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(smem_w[row_loc]);
                    if (lane < 17u) {
                        if (n_row < rows) {
                            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(weights + n_row * row_bytes + g_abs * 34);
                            dst16[lane] = src16[lane];
                        } else {
                            dst16[lane] = 0u;
                        }
                    }
                }
                __syncthreads();
                const uint16_t* blk16 = reinterpret_cast<const uint16_t*>(smem_w[row128]);
                if (half2 == 0u) smem_wd[row128] = muse_pq8_half(uint32_t(blk16[0]));
                uint32_t* dst = &smem_b[row128][half2 * 4u];
                const uint16_t* q16 = blk16 + 1u + half2 * 8u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst[i] = uint32_t(q16[2 * i]) | (uint32_t(q16[2 * i + 1]) << 16);
                }
            }
            __syncthreads();

            // 3. Matrix-core accumulate over the 32-element group.
#if defined(__HIPCC__)
            const unsigned n_base_w = wn * 64u;
            #pragma unroll
            for (unsigned mi = 0; mi < 2u; ++mi) {
                const unsigned m0 = wm * 32u + mi * 16u;
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&smem_a[m0 + r][hg * 2u]);
                const uint2 a_hi = *reinterpret_cast<const uint2*>(&smem_a[m0 + r][4u + hg * 2u]);
                const float4 ad0 = *reinterpret_cast<const float4*>(&smem_ad[m0 + hg * 8u]);
                const float4 ad1 = *reinterpret_cast<const float4*>(&smem_ad[m0 + hg * 8u + 4u]);
                const float ad[8] = {ad0.x, ad0.y, ad0.z, ad0.w, ad1.x, ad1.y, ad1.z, ad1.w};
                float as_v[8];
                if constexpr (NEEDS_SUM) {
                    const float4 as0 = *reinterpret_cast<const float4*>(&smem_as[m0 + hg * 8u]);
                    const float4 as1 = *reinterpret_cast<const float4*>(&smem_as[m0 + hg * 8u + 4u]);
                    as_v[0] = as0.x; as_v[1] = as0.y; as_v[2] = as0.z; as_v[3] = as0.w;
                    as_v[4] = as1.x; as_v[5] = as1.y; as_v[6] = as1.z; as_v[7] = as1.w;
                }
                auto run_wmma = [&](unsigned ni) -> muse_pq8_i32x8 {
                    const unsigned n0 = n_base_w + ni * 16u;
                    const uint2 b_lo = *reinterpret_cast<const uint2*>(&smem_b[n0 + r][hg * 2u]);
                    const uint2 b_hi = *reinterpret_cast<const uint2*>(&smem_b[n0 + r][4u + hg * 2u]);
                    muse_pq8_i32x8 s = {};
                    s = muse_pq8_iu8<true, B_SIGN>(a_lo.x, a_lo.y, b_lo.x, b_lo.y, s);
                    s = muse_pq8_iu8<true, B_SIGN>(a_hi.x, a_hi.y, b_hi.x, b_hi.y, s);
                    return s;
                };
                auto accum = [&](unsigned ni, const muse_pq8_i32x8& s) {
                    const unsigned n0 = n_base_w + ni * 16u;
                    const float wd = smem_wd[n0 + r];
                    const float wm_neg = NEEDS_SUM ? smem_wm[n0 + r] : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if constexpr (NEEDS_SUM) {
                            acc[mi][ni][i] = fmaf(wm_neg, as_v[i], fmaf(wd * ad[i], float(s[i]), acc[mi][ni][i]));
                        } else {
                            acc[mi][ni][i] = fmaf(wd * ad[i], float(s[i]), acc[mi][ni][i]);
                        }
                    }
                };
                // Ping-pong two INT32 accumulators across ni=0..3 so WMMA overlaps with FP32 scale VALU.
                muse_pq8_i32x8 s0 = run_wmma(0u);
                muse_pq8_i32x8 s1 = run_wmma(1u);
                accum(0u, s0);
                s0 = run_wmma(2u);
                accum(1u, s1);
                s1 = run_wmma(3u);
                accum(2u, s0);
                accum(3u, s1);
            }
#else
            #pragma unroll
            for (unsigned ni = 0; ni < 4u; ++ni) {
                const unsigned n0 = wn * 64u + ni * 16u;
                const uint32_t a0 = smem_b[n0 + g_idx][t4];
                const uint32_t a1 = smem_b[n0 + g_idx + 8u][t4];
                const uint32_t a2 = smem_b[n0 + g_idx][4u + t4];
                const uint32_t a3 = smem_b[n0 + g_idx + 8u][4u + t4];
                const float wd0 = smem_wd[n0 + g_idx];
                const float wd1 = smem_wd[n0 + g_idx + 8u];
                const float wm0 = NEEDS_SUM ? smem_wm[n0 + g_idx] : 0.0f;
                const float wm1 = NEEDS_SUM ? smem_wm[n0 + g_idx + 8u] : 0.0f;
                #pragma unroll
                for (unsigned mi = 0; mi < 4u; ++mi) {
                    const unsigned m0 = wm * 32u + mi * 8u;
                    const uint32_t b0 = smem_a[m0 + g_idx][t4];
                    const uint32_t b1 = smem_a[m0 + g_idx][4u + t4];
                    int s[4] = {0, 0, 0, 0};
                    muse_pq8_mma32(s, a0, a1, a2, a3, b0, b1);
                    const unsigned m_lo = m0 + 2u * t4;
                    const unsigned m_hi = m_lo + 1u;
                    const float ad_lo = smem_ad[m_lo];
                    const float ad_hi = smem_ad[m_hi];
                    if constexpr (NEEDS_SUM) {
                        const float as_lo = smem_as[m_lo];
                        const float as_hi = smem_as[m_hi];
                        acc[ni][mi][0] = fmaf(wm0, as_lo, fmaf(wd0 * ad_lo, float(s[0]), acc[ni][mi][0]));
                        acc[ni][mi][1] = fmaf(wm0, as_hi, fmaf(wd0 * ad_hi, float(s[1]), acc[ni][mi][1]));
                        acc[ni][mi][2] = fmaf(wm1, as_lo, fmaf(wd1 * ad_lo, float(s[2]), acc[ni][mi][2]));
                        acc[ni][mi][3] = fmaf(wm1, as_hi, fmaf(wd1 * ad_hi, float(s[3]), acc[ni][mi][3]));
                    } else {
                        acc[ni][mi][0] = fmaf(wd0 * ad_lo, float(s[0]), acc[ni][mi][0]);
                        acc[ni][mi][1] = fmaf(wd0 * ad_hi, float(s[1]), acc[ni][mi][1]);
                        acc[ni][mi][2] = fmaf(wd1 * ad_lo, float(s[2]), acc[ni][mi][2]);
                        acc[ni][mi][3] = fmaf(wd1 * ad_hi, float(s[3]), acc[ni][mi][3]);
                    }
                }
            }
#endif
            __syncthreads();
        }
    }

    // Store 128x128 tile to global output [steps, output_stride].
#if defined(__HIPCC__)
    #pragma unroll
    for (unsigned mi = 0; mi < 2u; ++mi) {
        const size_t m0 = m_base + wm * 32u + mi * 16u + hg * 8u;
        #pragma unroll
        for (unsigned ni = 0; ni < 4u; ++ni) {
            const size_t n_col = n_base + wn * 64u + ni * 16u + r;
            if (n_col < rows) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const size_t m_row = m0 + size_t(i);
                    if (m_row < steps) output[m_row * output_stride + n_col] = acc[mi][ni][i];
                }
            }
        }
    }
#else
    #pragma unroll
    for (unsigned ni = 0; ni < 4u; ++ni) {
        const size_t n_lo = n_base + wn * 64u + ni * 16u + g_idx;
        const size_t n_hi = n_lo + 8u;
        #pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const size_t m_lo = m_base + wm * 32u + mi * 8u + 2u * t4;
            const size_t m_hi = m_lo + 1u;
            if (n_lo < rows) {
                if (m_lo < steps) output[m_lo * output_stride + n_lo] = acc[ni][mi][0];
                if (m_hi < steps) output[m_hi * output_stride + n_lo] = acc[ni][mi][1];
            }
            if (n_hi < rows) {
                if (m_lo < steps) output[m_lo * output_stride + n_hi] = acc[ni][mi][2];
                if (m_hi < steps) output[m_hi * output_stride + n_hi] = acc[ni][mi][3];
            }
        }
    }
#endif
}

// 128x64 tiled W6A8 INT8 WMMA GEMM for Q6_K (kind == 14): coalesced wave-per-row 210B loads into LDS.
__global__ void __launch_bounds__(256) muse_prefill_q6k_wmma_kernel(
    const uint8_t* __restrict__ weights,
    size_t row_bytes,
    size_t rows,
    size_t cols,
    size_t steps,
    const uint32_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ output,
    size_t output_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t mt = size_t(blockIdx.x);
    const size_t n_base = size_t(blockIdx.y) * 64;
    const size_t m_base = mt * 128;
    if (n_base >= rows || m_base >= steps) return;

    const unsigned tid = threadIdx.x; // 0..255
    const unsigned warp = tid >> 5;   // 0..7
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned wm = warp >> 1;    // 0..3
    const unsigned wn = warp & 1u;    // 0..1
    const size_t groups = cols / 32;
    const size_t super_blocks = cols / 256;

    __shared__ __align__(16) uint32_t smem_a[128][MUSE_PQ8_LD];
    __shared__ __align__(16) uint32_t smem_b[64][MUSE_PQ8_LD];
    __shared__ __align__(16) uint16_t smem_w[64][106]; // 105 uint16s = 210B Q6_K block + 1 pad
    __shared__ __align__(16) float smem_ad[128];
    __shared__ __align__(16) float smem_wd[2][64];

#if defined(__HIPCC__)
    muse_pq8_f32x8 acc[2][2] = {};
    const unsigned r = lane & 15u;
    const unsigned hg = lane >> 4;
#else
    float acc[2][4][4] = {};
    const unsigned g_idx = lane >> 2;
    const unsigned t4 = lane & 3u;
#endif

    const unsigned am = tid >> 1;      // 0..127
    const unsigned ahalf = tid & 1u;   // 0..1
    const unsigned rn = tid >> 2;      // 0..63
    const unsigned sub = (tid >> 1) & 1u; // 0: lo 16, 1: hi 16
    const unsigned bh = tid & 1u;      // 0: words 0..1, 1: words 2..3

    for (size_t sb = 0; sb < super_blocks; ++sb) {
        // Coalesced wave-per-row load of 64 x 210B (105 uint16s) Q6_K super-blocks into smem_w.
        for (unsigned rr = 0; rr < 8u; ++rr) {
            const unsigned row_loc = warp * 8u + rr;
            const size_t n_row = n_base + size_t(row_loc);
            if (n_row < rows) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(weights + n_row * row_bytes + sb * 210);
                smem_w[row_loc][lane] = src[lane];
                smem_w[row_loc][32u + lane] = src[32u + lane];
                smem_w[row_loc][64u + lane] = src[64u + lane];
                if (lane < 9u) smem_w[row_loc][96u + lane] = src[96u + lane];
            } else {
                smem_w[row_loc][lane] = 0u;
                smem_w[row_loc][32u + lane] = 0u;
                smem_w[row_loc][64u + lane] = 0u;
                if (lane < 9u) smem_w[row_loc][96u + lane] = 0u;
            }
        }
        __syncthreads();

        const uint8_t* blk = reinterpret_cast<const uint8_t*>(smem_w[rn]);
        const float d_blk = muse_pq8_half(uint32_t(smem_w[rn][104]));

        #pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t u = sb * 2 + size_t(half);
#if defined(__HIPCC__)
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (int k = 0; k < 4; ++k) {
                // 1. Load 1 group (32 cols) x 128 tokens of quantized activations into smem_a.
                const size_t mg = mt * groups + (u * 4 + size_t(k));
                const uint4 v4 = reinterpret_cast<const uint4*>(xq + (mg * 128 + am) * 8)[ahalf];
                uint2* dst2 = reinterpret_cast<uint2*>(&smem_a[am][ahalf * 4u]);
                dst2[0] = make_uint2(v4.x, v4.y);
                dst2[1] = make_uint2(v4.z, v4.w);
                if (tid < 128u) smem_ad[tid] = xd[mg * 128 + tid];

                // 2. Unpack 16-lo (sub=0) and 16-hi (sub=1) Q6_K signed weights + scales from LDS smem_w.
                const uint32_t* ql_k = reinterpret_cast<const uint32_t*>(blk + 64 * half + 32 * (k & 1) + 16 * sub + 8 * bh);
                const uint32_t* qh_k = reinterpret_cast<const uint32_t*>(blk + 128 + 32 * half + 16 * sub + 8 * bh);
                const unsigned ql_sh = 4u * unsigned(k >> 1);
                const unsigned qh_sh = 2u * unsigned(k);
                if (bh == 0u) {
                    const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * half)[2 * k + int(sub)];
                    smem_wd[sub][rn] = d_blk * float(sc);
                }
                uint32_t* dst = &smem_b[rn][sub * 4u + bh * 2u];
                const uint32_t ql0 = ql_k[0], ql1 = ql_k[1];
                const uint32_t qh0 = qh_k[0], qh1 = qh_k[1];
                dst[0] = muse_pq8_q6_signed(((ql0 >> ql_sh) & 0x0F0F0F0Fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4));
                dst[1] = muse_pq8_q6_signed(((ql1 >> ql_sh) & 0x0F0F0F0Fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4));
                __syncthreads();

                // 3. Two 16-K INT8 WMMA/MMA steps (lo-16 and hi-16 with distinct per-16 scales).
#if defined(__HIPCC__)
                #pragma unroll
                for (unsigned mi = 0; mi < 2u; ++mi) {
                    const unsigned m0 = wm * 32u + mi * 16u;
                    const uint2 a_lo = *reinterpret_cast<const uint2*>(&smem_a[m0 + r][hg * 2u]);
                    const uint2 a_hi = *reinterpret_cast<const uint2*>(&smem_a[m0 + r][4u + hg * 2u]);
                    const float4 ad0 = *reinterpret_cast<const float4*>(&smem_ad[m0 + hg * 8u]);
                    const float4 ad1 = *reinterpret_cast<const float4*>(&smem_ad[m0 + hg * 8u + 4u]);
                    const float ad[8] = {ad0.x, ad0.y, ad0.z, ad0.w, ad1.x, ad1.y, ad1.z, ad1.w};
                    const unsigned n0_0 = wn * 32u;
                    const unsigned n0_1 = wn * 32u + 16u;
                    const uint2 b0_lo = *reinterpret_cast<const uint2*>(&smem_b[n0_0 + r][hg * 2u]);
                    const uint2 b0_hi = *reinterpret_cast<const uint2*>(&smem_b[n0_0 + r][4u + hg * 2u]);
                    const uint2 b1_lo = *reinterpret_cast<const uint2*>(&smem_b[n0_1 + r][hg * 2u]);
                    const uint2 b1_hi = *reinterpret_cast<const uint2*>(&smem_b[n0_1 + r][4u + hg * 2u]);
                    // Ping-pong two INT32 WMMA accumulators across (ni=0,1) x (lo,hi) with zero sched_barrier.
                    muse_pq8_i32x8 s0 = muse_pq8_iu8<true, true>(a_lo.x, a_lo.y, b0_lo.x, b0_lo.y, muse_pq8_i32x8{});
                    muse_pq8_i32x8 s1 = muse_pq8_iu8<true, true>(a_hi.x, a_hi.y, b0_hi.x, b0_hi.y, muse_pq8_i32x8{});
                    const float wd0_lo = smem_wd[0][n0_0 + r];
                    const float wd0_hi = smem_wd[1][n0_0 + r];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mi][0][i] = fmaf(ad[i] * wd0_lo, float(s0[i]), acc[mi][0][i]);
                    s0 = muse_pq8_iu8<true, true>(a_lo.x, a_lo.y, b1_lo.x, b1_lo.y, muse_pq8_i32x8{});
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mi][0][i] = fmaf(ad[i] * wd0_hi, float(s1[i]), acc[mi][0][i]);
                    s1 = muse_pq8_iu8<true, true>(a_hi.x, a_hi.y, b1_hi.x, b1_hi.y, muse_pq8_i32x8{});
                    const float wd1_lo = smem_wd[0][n0_1 + r];
                    const float wd1_hi = smem_wd[1][n0_1 + r];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mi][1][i] = fmaf(ad[i] * wd1_lo, float(s0[i]), acc[mi][1][i]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mi][1][i] = fmaf(ad[i] * wd1_hi, float(s1[i]), acc[mi][1][i]);
                }
#else
                #pragma unroll
                for (unsigned ni = 0; ni < 2u; ++ni) {
                    const unsigned n0 = wn * 32u + ni * 16u;
                    const uint32_t a0_lo = smem_b[n0 + g_idx][t4];
                    const uint32_t a1_lo = smem_b[n0 + g_idx + 8u][t4];
                    const uint32_t a0_hi = smem_b[n0 + g_idx][4u + t4];
                    const uint32_t a1_hi = smem_b[n0 + g_idx + 8u][4u + t4];
                    const float wd0_lo = smem_wd[0][n0 + g_idx], wd1_lo = smem_wd[0][n0 + g_idx + 8u];
                    const float wd0_hi = smem_wd[1][n0 + g_idx], wd1_hi = smem_wd[1][n0 + g_idx + 8u];
                    #pragma unroll
                    for (unsigned mi = 0; mi < 4u; ++mi) {
                        const unsigned m0 = wm * 32u + mi * 8u;
                        const uint32_t b_lo = smem_a[m0 + g_idx][t4];
                        const uint32_t b_hi = smem_a[m0 + g_idx][4u + t4];
                        int slo[4] = {0, 0, 0, 0};
                        int shi[4] = {0, 0, 0, 0};
                        muse_pq8_mma16(slo, a0_lo, a1_lo, b_lo);
                        muse_pq8_mma16(shi, a0_hi, a1_hi, b_hi);
                        const unsigned m_lo = m0 + 2u * t4;
                        const unsigned m_hi = m_lo + 1u;
                        const float ad_lo = smem_ad[m_lo];
                        const float ad_hi = smem_ad[m_hi];
                        acc[ni][mi][0] = fmaf(ad_lo, fmaf(wd0_lo, float(slo[0]), wd0_hi * float(shi[0])), acc[ni][mi][0]);
                        acc[ni][mi][1] = fmaf(ad_hi, fmaf(wd0_lo, float(slo[1]), wd0_hi * float(shi[1])), acc[ni][mi][1]);
                        acc[ni][mi][2] = fmaf(ad_lo, fmaf(wd1_lo, float(slo[2]), wd1_hi * float(shi[2])), acc[ni][mi][2]);
                        acc[ni][mi][3] = fmaf(ad_hi, fmaf(wd1_lo, float(slo[3]), wd1_hi * float(shi[3])), acc[ni][mi][3]);
                    }
                }
#endif
                __syncthreads();
            }
        }
    }

#if defined(__HIPCC__)
    #pragma unroll
    for (unsigned mi = 0; mi < 2u; ++mi) {
        const size_t m0 = m_base + wm * 32u + mi * 16u + hg * 8u;
        #pragma unroll
        for (unsigned ni = 0; ni < 2u; ++ni) {
            const size_t n_col = n_base + wn * 32u + ni * 16u + r;
            if (n_col < rows) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const size_t m_row = m0 + size_t(i);
                    if (m_row < steps) output[m_row * output_stride + n_col] = acc[mi][ni][i];
                }
            }
        }
    }
#else
    #pragma unroll
    for (unsigned ni = 0; ni < 2u; ++ni) {
        const size_t n_lo = n_base + wn * 32u + ni * 16u + g_idx;
        const size_t n_hi = n_lo + 8u;
        #pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const size_t m_lo = m_base + wm * 32u + mi * 8u + 2u * t4;
            const size_t m_hi = m_lo + 1u;
            if (n_lo < rows) {
                if (m_lo < steps) output[m_lo * output_stride + n_lo] = acc[ni][mi][0];
                if (m_hi < steps) output[m_hi * output_stride + n_lo] = acc[ni][mi][1];
            }
            if (n_hi < rows) {
                if (m_lo < steps) output[m_lo * output_stride + n_hi] = acc[ni][mi][2];
                if (m_hi < steps) output[m_hi * output_stride + n_hi] = acc[ni][mi][3];
            }
        }
    }
#endif
}

inline bool muse_prefill_q8_supported_kind(int kind) {
    return kind == 8 || kind == 12 || kind == 13 || kind == 14 || kind == 23;
}

inline uintptr_t muse_prefill_q8_weight_align(int kind) {
    return (kind == 8 || kind == 14) ? uintptr_t(2) : uintptr_t(4);
}

// Launch direct W4A8/W6A8 INT8 WMMA prefill for 1..4 shared-input projections (`steps > 16`).
// Returns true if handled, false to fall back to `sd_op_linears`.
inline bool muse_prefill_q8_wmma_try(
    Device& d, const sd_linear* items, uint64_t count, uint64_t steps,
    uint64_t input_stride, uint64_t output_stride, float* scratch, uint64_t scratch_bytes) {
    static int prefill_q8_env = -1;
    if (prefill_q8_env < 0) {
        const char* env = std::getenv("STRAYDOG_MUSE_PREFILL_Q8");
        prefill_q8_env = (env && env[0] == '0' && !env[1]) ? 0 : 1;
    }
    if (prefill_q8_env == 0 || steps <= 16 || !count || count > 4 || !scratch) return false;
#if defined(__HIPCC__)
    if (!d.rdna4) return false;
#else
    if (!d.mma_f16) return false;
#endif
    const float* shared_in = items[0].input;
    const uint64_t cols = items[0].cols;
    const uint64_t in_stride = input_stride ? input_stride : cols;
    if (!cols || (cols % 256) != 0 || (in_stride % 4) != 0 ||
        (reinterpret_cast<uintptr_t>(shared_in) % 16) != 0 ||
        (reinterpret_cast<uintptr_t>(scratch) % 16) != 0) {
        return false;
    }
    bool needs_sum = false;
    for (uint64_t i = 0; i < count; ++i) {
        const sd_linear& it = items[i];
        if (!it.rows || it.first_row != 0 || it.input != shared_in || it.cols != cols ||
            !muse_prefill_q8_supported_kind(it.kind) ||
            (reinterpret_cast<uintptr_t>(it.weights) % muse_prefill_q8_weight_align(it.kind)) != 0) {
            return false;
        }
        needs_sum |= (it.kind == 12 || it.kind == 13);
    }
    const size_t m_tiles = (size_t(steps) + 127) / 128;
    const size_t groups = size_t(cols) / 32;
    const size_t q_words = m_tiles * groups * 128 * 8;
    const size_t s_words = m_tiles * groups * 128;
    const size_t total_words = q_words + s_words * (needs_sum ? 2 : 1);
    const size_t need_bytes = total_words * 4;
    if (need_bytes > size_t(scratch_bytes)) return false;

    op_span(d, shared_in, ((steps - 1) * in_stride + cols) * 4, "muse_prefill_q8 input");
    op_span(d, scratch, need_bytes, "muse_prefill_q8 scratch");
    for (uint64_t i = 0; i < count; ++i) {
        const sd_linear& it = items[i];
        const size_t rb = matrix_row_bytes(it.kind, it.cols);
        const uint64_t out_s = output_stride ? output_stride : it.rows;
        op_span(d, it.weights, size_t(it.rows) * rb, "muse_prefill_q8 weights");
        op_span(d, it.output, ((steps - 1) * out_s + it.rows) * 4, "muse_prefill_q8 output");
    }

    uint32_t* xq = reinterpret_cast<uint32_t*>(scratch);
    float* xd = reinterpret_cast<float*>(xq + q_words);
    float* xs = needs_sum ? (xd + s_words) : nullptr;
    const unsigned qblocks = unsigned((s_words + 255) / 256);
    if (needs_sum) {
        muse_prefill_q8_quantize_kernel<true><<<qblocks, 256, 0, d.stream>>>(
            shared_in, size_t(in_stride), size_t(cols), size_t(steps), xq, xd, xs);
    } else {
        muse_prefill_q8_quantize_kernel<false><<<qblocks, 256, 0, d.stream>>>(
            shared_in, size_t(in_stride), size_t(cols), size_t(steps), xq, xd, nullptr);
    }
    check(hipGetLastError());

    for (uint64_t i = 0; i < count; ++i) {
        const sd_linear& it = items[i];
        const size_t rb = matrix_row_bytes(it.kind, it.cols);
        const size_t out_s = output_stride ? size_t(output_stride) : size_t(it.rows);
        // M-inner / N-outer grid: keeps each 128-row (64-row for Q6_K) weight tile hot in L2 across all M-tiles.
        const dim3 grid128(unsigned(m_tiles), unsigned((it.rows + 127) / 128));
        const dim3 grid64(unsigned(m_tiles), unsigned((it.rows + 63) / 64));
        const uint8_t* wptr = static_cast<const uint8_t*>(it.weights);
        switch (it.kind) {
            case 12:
                muse_prefill_q8_wmma_kernel<12><<<grid128, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, xs, it.output, out_s);
                break;
            case 13:
                muse_prefill_q8_wmma_kernel<13><<<grid128, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, xs, it.output, out_s);
                break;
            case 8:
                muse_prefill_q8_wmma_kernel<8><<<grid128, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, nullptr, it.output, out_s);
                break;
            case 23:
                muse_prefill_q8_wmma_kernel<23><<<grid128, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, nullptr, it.output, out_s);
                break;
            case 14:
                muse_prefill_q6k_wmma_kernel<<<grid64, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, it.output, out_s);
                break;
            default:
                return false;
        }
        check(hipGetLastError());
    }
    return true;
}
