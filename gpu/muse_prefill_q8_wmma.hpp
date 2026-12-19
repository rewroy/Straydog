#pragma once
// Direct W4A8/W6A8 INT8 WMMA / Tensor-Core prefill GEMM for Muse-Glimmer-1.5-30B (steps > 16)
// across all five Q8 formats: Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), and IQ4_XS (23).
//
// Eliminates FP16 weight expansion writes/reads (50+ GB/GPU/batch) and runs directly on
// RDNA4 (gfx1200/gfx1201) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12 (353 TOPS/GPU)
// and CUDA (sm_80+) mma.sync.aligned.m16n8k32 / m16n8k16 with fixed 128x64 tiles (256 threads,
// 4x2 warps, hoisted super-block headers, zero-conflict LDS) and batch-size-invariant K order.
// Included inside namespace sdgpu from muse_glimmer.cu.

constexpr unsigned MUSE_PQ8_LD = 10; // 8 data words + 2 pad words -> 8-byte aligned, 0-way uint2 LDS bank conflicts

#if defined(__HIPCC__)
typedef int muse_pq8_i32x2 __attribute__((ext_vector_type(2)));
typedef int muse_pq8_i32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t muse_pq8_u32x2_u __attribute__((ext_vector_type(2), aligned(2)));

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

__device__ __forceinline__ uint32_t muse_pq8_ldg_h2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(__ldg(h)) | (uint32_t(__ldg(h + 1)) << 16);
}

__device__ __forceinline__ uint32_t muse_pq8_ldg_u2(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    return (a & 2u) ? __funnelshift_r(__ldg(w), __ldg(w + 1), 16) : __ldg(w);
}
#endif

__device__ __forceinline__ uint32_t muse_pq8_iq4_lut(uint32_t nibble4) {
    constexpr int8_t lut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return (uint32_t(uint8_t(lut[nibble4 & 15u])))
         | (uint32_t(uint8_t(lut[(nibble4 >> 8) & 15u])) << 8)
         | (uint32_t(uint8_t(lut[(nibble4 >> 16) & 15u])) << 16)
         | (uint32_t(uint8_t(lut[(nibble4 >> 24) & 15u])) << 24);
}

__device__ __forceinline__ uint32_t muse_pq8_q6_signed(uint32_t codes) {
    return ((codes | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

__device__ __forceinline__ void muse_pq8_pair_scale_min(
    int pair, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t& sc0, uint32_t& sc1, uint32_t& m0, uint32_t& m1) {
    const int j0 = 2 * pair;
    const int j1 = j0 + 1;
    const uint8_t b[12] = {
        uint8_t(s0), uint8_t(s0 >> 8), uint8_t(s0 >> 16), uint8_t(s0 >> 24),
        uint8_t(s1), uint8_t(s1 >> 8), uint8_t(s1 >> 16), uint8_t(s1 >> 24),
        uint8_t(s2), uint8_t(s2 >> 8), uint8_t(s2 >> 16), uint8_t(s2 >> 24),
    };
    auto unpack = [&](int j, uint32_t& sc, uint32_t& mn) {
        if (j < 4) {
            sc = b[j] & 63u;
            mn = b[j + 4] & 63u;
        } else {
            sc = (b[j + 4] & 15u) | ((b[j - 4] >> 6) << 4);
            mn = (b[j + 4] >> 4) | ((b[j] >> 6) << 4);
        }
    };
    unpack(j0, sc0, m0);
    unpack(j1, sc1, m1);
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

// 128x64 tiled W4A8 INT8 WMMA GEMM for Q8_0 (8), Q4_K (12), Q5_K (13), IQ4_XS (23):
// 256 threads = 8 warps (4 M-warps x 2 N-warps), hoisted 256-col super-block headers, 18 KiB LDS.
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

    const size_t n_base = size_t(blockIdx.x) * 64;
    const size_t mt = size_t(blockIdx.y);
    const size_t m_base = mt * 128;
    if (n_base >= rows || m_base >= steps) return;

    const unsigned tid = threadIdx.x; // 0..255
    const unsigned warp = tid >> 5;   // 0..7
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned wm = warp >> 1;    // 0..3
    const unsigned wn = warp & 1u;    // 0..1
    const size_t groups = cols / 32;
    const size_t super_blocks = cols / 256;

    __shared__ __align__(16) uint32_t smem_a[2][128][MUSE_PQ8_LD];
    __shared__ __align__(16) uint32_t smem_b[2][64][MUSE_PQ8_LD];
    __shared__ float smem_ad[2][128];
    __shared__ float smem_as[2][128];
    __shared__ float smem_wd[2][64];
    __shared__ float smem_wm[2][64];

#if defined(__HIPCC__)
    float acc[2][2][8] = {};
    const unsigned r = lane & 15u;
    const unsigned hg = lane >> 4;
#else
    float acc[2][4][4] = {};
    const unsigned g_idx = lane >> 2;
    const unsigned t4 = lane & 3u;
#endif

    // A loader: 256 threads -> 128 token rows x 2 halves (1 uint4 each).
    const unsigned am = tid >> 1;      // 0..127
    const unsigned ahalf = tid & 1u;   // 0..1
    // B loader: 256 threads -> 64 weight rows x 4 threads/row (grp = 0..1, bh = 0..1).
    const unsigned rn = tid >> 2;      // 0..63
    const unsigned grp = (tid >> 1) & 1u;
    const unsigned bh = tid & 1u;      // 0: words 0..3, 1: words 4..7
    const size_t n_row = n_base + rn;
    const uint8_t* wrow = (n_row < rows) ? (weights + n_row * row_bytes) : nullptr;

    for (size_t sb = 0; sb < super_blocks; ++sb) {
        // Hoist per-256-col super-block headers (and Q5_K high bits) out of the 4-pair inner loop!
        uint4 hdr4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 q5_hi = make_uint4(0u, 0u, 0u, 0u);
        uint2 iq_hdr = make_uint2(0u, 0u);
        if (wrow) {
            if constexpr (kind == 12) {
                hdr4 = *reinterpret_cast<const uint4*>(wrow + sb * 144);
            } else if constexpr (kind == 13) {
                const uint8_t* blk = wrow + sb * 176;
                hdr4 = *reinterpret_cast<const uint4*>(blk);
                q5_hi = reinterpret_cast<const uint4*>(blk + 16)[bh];
            } else if constexpr (kind == 23) {
                iq_hdr = *reinterpret_cast<const uint2*>(wrow + sb * 136);
            }
        }

        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const size_t u = sb * 4 + size_t(pair);

            // 1. Cooperative load of 2 groups (64 cols) x 128 tokens of quantized activations into smem_a.
            #pragma unroll
            for (unsigned g2 = 0; g2 < 2u; ++g2) {
                const size_t mg = mt * groups + (2 * u + g2);
                const size_t a_idx = mg * 128 + am;
                const uint4 v4 = reinterpret_cast<const uint4*>(xq + a_idx * 8)[ahalf];
                uint2* dst2 = reinterpret_cast<uint2*>(&smem_a[g2][am][ahalf * 4u]);
                dst2[0] = make_uint2(v4.x, v4.y);
                dst2[1] = make_uint2(v4.z, v4.w);
                if (tid < 128u) {
                    smem_ad[g2][tid] = xd[mg * 128 + tid];
                    if constexpr (NEEDS_SUM) smem_as[g2][tid] = xs[mg * 128 + tid];
                }
            }

            // 2. Cooperative unpack of 64 weight rows x 64 cols (4 threads/row) into smem_b.
            if (wrow) {
                if constexpr (kind == 12) {
                    const uint4 qv = reinterpret_cast<const uint4*>(wrow + sb * 144 + 16 + 32 * pair)[bh];
                    const unsigned sh = grp * 4u;
                    uint32_t* dst = &smem_b[grp][rn][bh * 4u];
                    dst[0] = (qv.x >> sh) & 0x0F0F0F0Fu;
                    dst[1] = (qv.y >> sh) & 0x0F0F0F0Fu;
                    dst[2] = (qv.z >> sh) & 0x0F0F0F0Fu;
                    dst[3] = (qv.w >> sh) & 0x0F0F0F0Fu;
                    if (bh == 0u) {
                        uint32_t sc0, sc1, m0, m1;
                        muse_pq8_pair_scale_min(pair, hdr4.y, hdr4.z, hdr4.w, sc0, sc1, m0, m1);
                        smem_wd[grp][rn] = muse_pq8_half(hdr4.x) * float(grp == 0 ? sc0 : sc1);
                        smem_wm[grp][rn] = muse_pq8_half(hdr4.x >> 16) * float(grp == 0 ? m0 : m1);
                    }
                } else if constexpr (kind == 13) {
                    const uint4 qv = reinterpret_cast<const uint4*>(wrow + sb * 176 + 48 + 32 * pair)[bh];
                    const unsigned sh = grp * 4u;
                    const unsigned hsh = unsigned(2 * pair) + grp;
                    uint32_t* dst = &smem_b[grp][rn][bh * 4u];
                    dst[0] = ((qv.x >> sh) & 0x0F0F0F0Fu) | (((q5_hi.x >> hsh) & 0x01010101u) << 4);
                    dst[1] = ((qv.y >> sh) & 0x0F0F0F0Fu) | (((q5_hi.y >> hsh) & 0x01010101u) << 4);
                    dst[2] = ((qv.z >> sh) & 0x0F0F0F0Fu) | (((q5_hi.z >> hsh) & 0x01010101u) << 4);
                    dst[3] = ((qv.w >> sh) & 0x0F0F0F0Fu) | (((q5_hi.w >> hsh) & 0x01010101u) << 4);
                    if (bh == 0u) {
                        uint32_t sc0, sc1, m0, m1;
                        muse_pq8_pair_scale_min(pair, hdr4.y, hdr4.z, hdr4.w, sc0, sc1, m0, m1);
                        smem_wd[grp][rn] = muse_pq8_half(hdr4.x) * float(grp == 0 ? sc0 : sc1);
                        smem_wm[grp][rn] = muse_pq8_half(hdr4.x >> 16) * float(grp == 0 ? m0 : m1);
                    }
                } else if constexpr (kind == 23) {
                    const uint32_t* pk = reinterpret_cast<const uint32_t*>(wrow + sb * 136 + 8 + 32 * pair + 16 * grp);
                    const unsigned sh = bh * 4u;
                    uint32_t* dst = &smem_b[grp][rn][bh * 4u];
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        dst[m] = muse_pq8_iq4_lut((pk[m] >> sh) & 0x0F0F0F0Fu);
                    }
                    if (bh == 0u) {
                        const uint32_t high = iq_hdr.x >> 16, low = iq_hdr.y;
                        const int g_iq = 2 * pair + int(grp);
                        const int sc = int(((low >> (4 * g_iq)) & 15u) | (((high >> (2 * g_iq)) & 3u) << 4)) - 32;
                        smem_wd[grp][rn] = muse_pq8_half(iq_hdr.x) * float(sc);
                    }
                } else if constexpr (kind == 8) {
                    const uint8_t* blk = wrow + (2 * u + grp) * 34;
                    if (bh == 0u) smem_wd[grp][rn] = muse_pq8_half(*reinterpret_cast<const uint16_t*>(blk));
                    uint32_t* dst = &smem_b[grp][rn][bh * 4u];
#if defined(__HIPCC__)
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const muse_pq8_u32x2_u q2 = *reinterpret_cast<const muse_pq8_u32x2_u*>(blk + 2 + bh * 16 + i * 8);
                        dst[2 * i + 0] = q2[0];
                        dst[2 * i + 1] = q2[1];
                    }
#else
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst[i] = muse_pq8_ldg_h2(blk + 2 + bh * 16 + i * 4);
                    }
#endif
                }
            } else {
                uint32_t* dst = &smem_b[grp][rn][bh * 4u];
                dst[0] = dst[1] = dst[2] = dst[3] = 0u;
                if (bh == 0u) {
                    smem_wd[grp][rn] = 0.0f;
                    if constexpr (NEEDS_SUM) smem_wm[grp][rn] = 0.0f;
                }
            }
            __syncthreads();

            // 3. Matrix-core accumulate across both 32-element groups.
            #pragma unroll
            for (unsigned g2 = 0; g2 < 2u; ++g2) {
#if defined(__HIPCC__)
                #pragma unroll
                for (unsigned mi = 0; mi < 2u; ++mi) {
                    const unsigned m0 = wm * 32u + mi * 16u;
                    const uint2 a_lo = *reinterpret_cast<const uint2*>(&smem_a[g2][m0 + r][hg * 2u]);
                    const uint2 a_hi = *reinterpret_cast<const uint2*>(&smem_a[g2][m0 + r][4u + hg * 2u]);
                    float ad[8];
                    float as_v[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        ad[i] = smem_ad[g2][m0 + hg * 8u + i];
                        if constexpr (NEEDS_SUM) as_v[i] = smem_as[g2][m0 + hg * 8u + i];
                    }
                    #pragma unroll
                    for (unsigned ni = 0; ni < 2u; ++ni) {
                        const unsigned n0 = wn * 32u + ni * 16u;
                        const uint2 b_lo = *reinterpret_cast<const uint2*>(&smem_b[g2][n0 + r][hg * 2u]);
                        const uint2 b_hi = *reinterpret_cast<const uint2*>(&smem_b[g2][n0 + r][4u + hg * 2u]);
                        muse_pq8_i32x8 s = {};
                        s = muse_pq8_iu8<true, B_SIGN>(a_lo.x, a_lo.y, b_lo.x, b_lo.y, s);
                        s = muse_pq8_iu8<true, B_SIGN>(a_hi.x, a_hi.y, b_hi.x, b_hi.y, s);
                        const float wd = smem_wd[g2][n0 + r];
                        const float wm_v = NEEDS_SUM ? smem_wm[g2][n0 + r] : 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float scaled = wd * ad[i];
                            if constexpr (NEEDS_SUM) {
                                acc[mi][ni][i] = fmaf(-wm_v, as_v[i], fmaf(scaled, float(s[i]), acc[mi][ni][i]));
                            } else {
                                acc[mi][ni][i] = fmaf(scaled, float(s[i]), acc[mi][ni][i]);
                            }
                        }
                    }
                }
#else
                #pragma unroll
                for (unsigned ni = 0; ni < 2u; ++ni) {
                    const unsigned n0 = wn * 32u + ni * 16u;
                    const uint32_t a0 = smem_b[g2][n0 + g_idx][t4];
                    const uint32_t a1 = smem_b[g2][n0 + g_idx + 8u][t4];
                    const uint32_t a2 = smem_b[g2][n0 + g_idx][4u + t4];
                    const uint32_t a3 = smem_b[g2][n0 + g_idx + 8u][4u + t4];
                    const float wd0 = smem_wd[g2][n0 + g_idx];
                    const float wd1 = smem_wd[g2][n0 + g_idx + 8u];
                    const float wm0 = NEEDS_SUM ? smem_wm[g2][n0 + g_idx] : 0.0f;
                    const float wm1 = NEEDS_SUM ? smem_wm[g2][n0 + g_idx + 8u] : 0.0f;
                    #pragma unroll
                    for (unsigned mi = 0; mi < 4u; ++mi) {
                        const unsigned m0 = wm * 32u + mi * 8u;
                        const uint32_t b0 = smem_a[g2][m0 + g_idx][t4];
                        const uint32_t b1 = smem_a[g2][m0 + g_idx][4u + t4];
                        int s[4] = {0, 0, 0, 0};
                        muse_pq8_mma32(s, a0, a1, a2, a3, b0, b1);
                        const unsigned m_lo = m0 + 2u * t4;
                        const unsigned m_hi = m_lo + 1u;
                        const float ad_lo = smem_ad[g2][m_lo];
                        const float ad_hi = smem_ad[g2][m_hi];
                        if constexpr (NEEDS_SUM) {
                            const float as_lo = smem_as[g2][m_lo];
                            const float as_hi = smem_as[g2][m_hi];
                            acc[ni][mi][0] = fmaf(-wm0, as_lo, fmaf(wd0 * ad_lo, float(s[0]), acc[ni][mi][0]));
                            acc[ni][mi][1] = fmaf(-wm0, as_hi, fmaf(wd0 * ad_hi, float(s[1]), acc[ni][mi][1]));
                            acc[ni][mi][2] = fmaf(-wm1, as_lo, fmaf(wd1 * ad_lo, float(s[2]), acc[ni][mi][2]));
                            acc[ni][mi][3] = fmaf(-wm1, as_hi, fmaf(wd1 * ad_hi, float(s[3]), acc[ni][mi][3]));
                        } else {
                            acc[ni][mi][0] = fmaf(wd0 * ad_lo, float(s[0]), acc[ni][mi][0]);
                            acc[ni][mi][1] = fmaf(wd0 * ad_hi, float(s[1]), acc[ni][mi][1]);
                            acc[ni][mi][2] = fmaf(wd1 * ad_lo, float(s[2]), acc[ni][mi][2]);
                            acc[ni][mi][3] = fmaf(wd1 * ad_hi, float(s[3]), acc[ni][mi][3]);
                        }
                    }
                }
#endif
            }
            __syncthreads();
        }
    }

    // Store 128x64 tile to global output [steps, output_stride].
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

// 128x64 tiled W6A8 INT8 WMMA GEMM for Q6_K (kind == 14): 16-element half-group scales.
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
    const size_t n_base = size_t(blockIdx.x) * 64;
    const size_t mt = size_t(blockIdx.y);
    const size_t m_base = mt * 128;
    if (n_base >= rows || m_base >= steps) return;

    const unsigned tid = threadIdx.x; // 0..255
    const unsigned warp = tid >> 5;   // 0..7
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned wm = warp >> 1;    // 0..3
    const unsigned wn = warp & 1u;    // 0..1
    const size_t groups = cols / 32;
    const size_t units128 = cols / 128;

    __shared__ __align__(16) uint32_t smem_a[128][MUSE_PQ8_LD];
    __shared__ __align__(16) uint32_t smem_b[64][MUSE_PQ8_LD];
    __shared__ float smem_ad[128];
    __shared__ float smem_wd[2][64];

#if defined(__HIPCC__)
    float acc[2][2][8] = {};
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
    const size_t n_row = n_base + rn;
    const uint8_t* wrow = (n_row < rows) ? (weights + n_row * row_bytes) : nullptr;

    for (size_t u = 0; u < units128; ++u) {
        const uint8_t* blk = wrow ? (wrow + (u / 2) * 210) : nullptr;
        const int half = int(u % 2);
        const float d_blk = blk ? muse_pq8_half(*reinterpret_cast<const uint16_t*>(blk + 208)) : 0.0f;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            // 1. Load 1 group (32 cols) x 128 tokens of quantized activations into smem_a.
            const size_t mg = mt * groups + (u * 4 + size_t(k));
            const uint4 v4 = reinterpret_cast<const uint4*>(xq + (mg * 128 + am) * 8)[ahalf];
            uint2* dst2 = reinterpret_cast<uint2*>(&smem_a[am][ahalf * 4u]);
            dst2[0] = make_uint2(v4.x, v4.y);
            dst2[1] = make_uint2(v4.z, v4.w);
            if (tid < 128u) smem_ad[tid] = xd[mg * 128 + tid];

            // 2. Unpack 16-lo (sub=0) and 16-hi (sub=1) Q6_K signed weights + scales (4 threads/row).
            if (blk) {
                const uint8_t* ql_k = blk + 64 * half + 32 * (k & 1) + 16 * sub + 8 * bh;
                const uint8_t* qh_k = blk + 128 + 32 * half + 16 * sub + 8 * bh;
                const unsigned ql_sh = 4u * unsigned(k >> 1);
                const unsigned qh_sh = 2u * unsigned(k);
                if (bh == 0u) {
                    const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * half)[2 * k + int(sub)];
                    smem_wd[sub][rn] = d_blk * float(sc);
                }
                uint32_t* dst = &smem_b[rn][sub * 4u + bh * 2u];
#if defined(__HIPCC__)
                const muse_pq8_u32x2_u ql2 = *reinterpret_cast<const muse_pq8_u32x2_u*>(ql_k);
                const muse_pq8_u32x2_u qh2 = *reinterpret_cast<const muse_pq8_u32x2_u*>(qh_k);
                dst[0] = muse_pq8_q6_signed(((ql2[0] >> ql_sh) & 0x0F0F0F0Fu) | (((qh2[0] >> qh_sh) & 0x03030303u) << 4));
                dst[1] = muse_pq8_q6_signed(((ql2[1] >> ql_sh) & 0x0F0F0F0Fu) | (((qh2[1] >> qh_sh) & 0x03030303u) << 4));
#else
                const uint32_t ql0 = muse_pq8_ldg_u2(ql_k);
                const uint32_t ql1 = muse_pq8_ldg_u2(ql_k + 4);
                const uint32_t qh0 = muse_pq8_ldg_u2(qh_k);
                const uint32_t qh1 = muse_pq8_ldg_u2(qh_k + 4);
                dst[0] = muse_pq8_q6_signed(((ql0 >> ql_sh) & 0x0F0F0F0Fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4));
                dst[1] = muse_pq8_q6_signed(((ql1 >> ql_sh) & 0x0F0F0F0Fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4));
#endif
            } else {
                uint32_t* dst = &smem_b[rn][sub * 4u + bh * 2u];
                dst[0] = dst[1] = 0u;
                if (bh == 0u) smem_wd[sub][rn] = 0.0f;
            }
            __syncthreads();

            // 3. Two 16-K INT8 WMMA/MMA steps (lo-16 and hi-16 with distinct per-16 scales).
#if defined(__HIPCC__)
            #pragma unroll
            for (unsigned mi = 0; mi < 2u; ++mi) {
                const unsigned m0 = wm * 32u + mi * 16u;
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&smem_a[m0 + r][hg * 2u]);
                const uint2 a_hi = *reinterpret_cast<const uint2*>(&smem_a[m0 + r][4u + hg * 2u]);
                float ad[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) ad[i] = smem_ad[m0 + hg * 8u + i];
                #pragma unroll
                for (unsigned ni = 0; ni < 2u; ++ni) {
                    const unsigned n0 = wn * 32u + ni * 16u;
                    const uint2 b_lo = *reinterpret_cast<const uint2*>(&smem_b[n0 + r][hg * 2u]);
                    const uint2 b_hi = *reinterpret_cast<const uint2*>(&smem_b[n0 + r][4u + hg * 2u]);
                    const muse_pq8_i32x8 slo = muse_pq8_iu8<true, true>(a_lo.x, a_lo.y, b_lo.x, b_lo.y, muse_pq8_i32x8{});
                    const muse_pq8_i32x8 shi = muse_pq8_iu8<true, true>(a_hi.x, a_hi.y, b_hi.x, b_hi.y, muse_pq8_i32x8{});
                    const float wd_lo = smem_wd[0][n0 + r];
                    const float wd_hi = smem_wd[1][n0 + r];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[mi][ni][i] = fmaf(ad[i], fmaf(wd_lo, float(slo[i]), wd_hi * float(shi[i])), acc[mi][ni][i]);
                    }
                }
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
            (reinterpret_cast<uintptr_t>(it.weights) % 16) != 0 ||
            !muse_prefill_q8_supported_kind(it.kind)) {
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
        const dim3 grid(unsigned((it.rows + 63) / 64), unsigned(m_tiles));
        const uint8_t* wptr = static_cast<const uint8_t*>(it.weights);
        switch (it.kind) {
            case 12:
                muse_prefill_q8_wmma_kernel<12><<<grid, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, xs, it.output, out_s);
                break;
            case 13:
                muse_prefill_q8_wmma_kernel<13><<<grid, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, xs, it.output, out_s);
                break;
            case 8:
                muse_prefill_q8_wmma_kernel<8><<<grid, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, nullptr, it.output, out_s);
                break;
            case 23:
                muse_prefill_q8_wmma_kernel<23><<<grid, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, nullptr, it.output, out_s);
                break;
            case 14:
                muse_prefill_q6k_wmma_kernel<<<grid, 256, 0, d.stream>>>(
                    wptr, rb, size_t(it.rows), size_t(cols), size_t(steps), xq, xd, it.output, out_s);
                break;
            default:
                return false;
        }
        check(hipGetLastError());
    }
    return true;
}
