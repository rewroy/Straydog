#pragma once
// Marlin-K16 16-row SoA repacking and 0-ULP reference expansion kernels for Q4_K (12), Q5_K (13), Q6_K (14).
// Compiled into gemv_a.cu for both HIP (RDNA4) and CUDA (sm_75+/sm_120).

namespace {

// Alignment-safe 32-bit load for 2-byte-aligned native Q6_K blocks (16-bit pairs on CUDA; single unaligned load on HIP).
__device__ __forceinline__ uint32_t k16_load_u32_u2(const uint8_t* p) {
#if defined(__HIPCC__)
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
#else
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(h[0]) | (uint32_t(h[1]) << 16);
#endif
}

// Pack 32 source bytes into one 512-byte K16-interleaved slice for `lane = half * 16 + r`.
//   half = 0: { w[0], w[4], w[1], w[5] }
//   half = 1: { w[2], w[6], w[3], w[7] }
template<bool ALIGNED16>
__device__ __forceinline__ void k16_store_slice32(const uint8_t* src32, uint8_t* dst512, unsigned lane) {
    const unsigned half = lane >> 4;
    uint32_t w0, w1, w2, w3;
    if constexpr (ALIGNED16) {
        const uint4 a = *reinterpret_cast<const uint4*>(src32);
        const uint4 b = *reinterpret_cast<const uint4*>(src32 + 16);
        if (half == 0u) {
            w0 = a.x; w1 = b.x; w2 = a.y; w3 = b.y;
        } else {
            w0 = a.z; w1 = b.z; w2 = a.w; w3 = b.w;
        }
    } else {
        const size_t base = size_t(half) * 8u;
        w0 = k16_load_u32_u2(src32 + base);
        w1 = k16_load_u32_u2(src32 + 16u + base);
        w2 = k16_load_u32_u2(src32 + base + 4u);
        w3 = k16_load_u32_u2(src32 + 16u + base + 4u);
    }
    *reinterpret_cast<uint4*>(dst512 + size_t(lane) * 16u) = make_uint4(w0, w1, w2, w3);
}

// Repack `batch_tiles` contiguous 16-row tiles of native row-major Q4_K/Q5_K/Q6_K into Marlin-K16 16-row SoA.
// Grid: batch_tiles * units blocks of 32 threads (1 wave/warp per 16-row x 256-col tile-unit).
template<int kind>
__global__ void __launch_bounds__(32) kquant_repack_marlin_k16_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t units) {
    static_assert(kind == 12 || kind == 13 || kind == 14);
    const size_t blk = size_t(blockIdx.x);
    const size_t t_local = blk / units;
    const size_t u = blk % units;
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    constexpr size_t bb = kquant_k16_block_bytes(kind);
    constexpr size_t ub = kquant_k16_unit_bytes(kind);
    const size_t row_bytes = units * bb;

    const uint8_t* src_sb = src + (t_local * K16_TILE_ROWS + size_t(r)) * row_bytes + u * bb;
    uint8_t* dst_tb = dst + (t_local * units + u) * ub;

    if constexpr (kind == 12) {
        if (half == 0u) {
            *reinterpret_cast<uint4*>(dst_tb + size_t(r) * 16u) = *reinterpret_cast<const uint4*>(src_sb);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            k16_store_slice32<true>(src_sb + 16u + size_t(p) * 32u, dst_tb + 256u + size_t(p) * 512u, lane);
        }
    } else if constexpr (kind == 13) {
        if (half == 0u) {
            *reinterpret_cast<uint4*>(dst_tb + size_t(r) * 16u) = *reinterpret_cast<const uint4*>(src_sb);
        }
        k16_store_slice32<true>(src_sb + 16u, dst_tb + 256u, lane);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            k16_store_slice32<true>(src_sb + 48u + size_t(p) * 32u, dst_tb + 768u + size_t(p) * 512u, lane);
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            k16_store_slice32<false>(src_sb + size_t(s) * 32u, dst_tb + size_t(s) * 512u, lane);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            k16_store_slice32<false>(src_sb + 128u + size_t(h) * 32u, dst_tb + 2048u + size_t(h) * 512u, lane);
        }
        const uint8_t* sc_src = src_sb + 192u + size_t(half) * 8u;
        const uint2 sc_v = make_uint2(k16_load_u32_u2(sc_src), k16_load_u32_u2(sc_src + 4u));
        *reinterpret_cast<uint2*>(dst_tb + 3072u + size_t(lane) * 8u) = sc_v;
        if (half == 0u) {
            *reinterpret_cast<uint16_t*>(dst_tb + 3328u + size_t(r) * 2u) =
                *reinterpret_cast<const uint16_t*>(src_sb + 208u);
        }
    }
}

template<typename Output>
__device__ __forceinline__ Output k16_cast_out(float v) {
    if constexpr (std::is_same_v<Output, __half>) {
        return __float2half_rn(v);
    } else {
        return v;
    }
}

// Marlin-K16 16-row SoA -> row-major FP16/F32 expansion (0-ULP bit-identical to native weight<kind>).
// Grid: (units, tiles) of 32 threads; each lane expands its 16 elements of each 32-element group (0..7, 16..23 or 8..15, 24..31).
template<int kind, typename Output>
__global__ void __launch_bounds__(32) expand_kquant_k16_soa_kernel(
    const uint8_t* __restrict__ data,
    size_t units,
    size_t cols,
    Output* __restrict__ output) {
    static_assert(kind == 12 || kind == 13 || kind == 14);
    const size_t u = size_t(blockIdx.x);
    const size_t tile = size_t(blockIdx.y);
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row = tile * K16_TILE_ROWS + size_t(r);
    const uint8_t* tb = data + (tile * units + u) * kquant_k16_unit_bytes(kind);
    Output* out_blk = output + row * cols + u * 256u;

    if constexpr (kind == 12 || kind == 13) {
        const uint4 head = *reinterpret_cast<const uint4*>(tb + size_t(r) * 16u);
        const float d = gemv_half(head.x);
        const float dmin = gemv_half(head.x >> 16);
        uint4 qh_v = make_uint4(0, 0, 0, 0);
        if constexpr (kind == 13) {
            qh_v = *reinterpret_cast<const uint4*>(tb + 256u + size_t(lane) * 16u);
        }
        const uint32_t qh_w[4] = {qh_v.x, qh_v.z, qh_v.y, qh_v.w}; // {0..3, 4..7, 16..19, 20..23} (+ 8*half)
        const size_t qs_off = (kind == 13) ? 768u : 256u;

        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            uint32_t scales, mins;
            gemv_pair_scale_min(pair, head.y, head.z, head.w, scales, mins);
            const float ds0 = d * float(scales & 255u);
            const float dm0 = dmin * float(mins & 255u);
            const float ds1 = d * float(scales >> 8);
            const float dm1 = dmin * float(mins >> 8);

            const uint4 qv = *reinterpret_cast<const uint4*>(tb + qs_off + size_t(pair) * 512u + size_t(lane) * 16u);
            const uint32_t qw[4] = {qv.x, qv.z, qv.y, qv.w};
            const unsigned g0 = unsigned(2 * pair);
            const unsigned g1 = unsigned(2 * pair + 1);
            Output* dst0 = out_blk + size_t(pair) * 64u + size_t(half) * 8u;
            Output* dst1 = dst0 + 32u;

            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const size_t off = (w < 2) ? size_t(w * 4) : size_t(16 + (w - 2) * 4);
                const uint32_t cw = qw[w];
                const uint32_t hw = qh_w[w];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const unsigned byte_q = (cw >> (8 * b)) & 0xFFu;
                    unsigned c0 = byte_q & 15u;
                    unsigned c1 = (byte_q >> 4) & 15u;
                    if constexpr (kind == 13) {
                        const unsigned byte_h = (hw >> (8 * b)) & 0xFFu;
                        c0 |= ((byte_h >> g0) & 1u) << 4;
                        c1 |= ((byte_h >> g1) & 1u) << 4;
                    }
                    dst0[off + size_t(b)] = k16_cast_out<Output>(ds0 * float(c0) - dm0);
                    dst1[off + size_t(b)] = k16_cast_out<Output>(ds1 * float(c1) - dm1);
                }
            }
        }
    } else {
        const float d = gemv_half(*reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(r) * 2u));
        #pragma unroll
        for (int H = 0; H < 2; ++H) {
            const uint4 qhv = *reinterpret_cast<const uint4*>(tb + 2048u + size_t(H) * 512u + size_t(lane) * 16u);
            const uint32_t qhw[4] = {qhv.x, qhv.z, qhv.y, qhv.w};
            const int8_t* sc = reinterpret_cast<const int8_t*>(tb + 3072u + size_t(H * 16 + int(r)) * 8u);
            #pragma unroll
            for (int qtr = 0; qtr < 2; ++qtr) {
                const uint4 qlv = *reinterpret_cast<const uint4*>(tb + size_t(H * 2 + qtr) * 512u + size_t(lane) * 16u);
                const uint32_t qlw[4] = {qlv.x, qlv.z, qlv.y, qlv.w};
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int k = pass * 2 + qtr;
                    const unsigned lsh = 4u * unsigned(pass);
                    const unsigned hsh = 2u * unsigned(k);
                    const float ds_lo = d * float(int(sc[2 * k]));
                    const float ds_hi = d * float(int(sc[2 * k + 1]));
                    Output* dst = out_blk + size_t(H) * 128u + size_t(k) * 32u + size_t(half) * 8u;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const size_t off = (w < 2) ? size_t(w * 4) : size_t(16 + (w - 2) * 4);
                        const float ds = (w < 2) ? ds_lo : ds_hi;
                        const uint32_t lw = qlw[w];
                        const uint32_t hw = qhw[w];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const unsigned lo = ((lw >> (8 * b + int(lsh))) & 15u);
                            const unsigned hi = ((hw >> (8 * b + int(hsh))) & 3u);
                            dst[off + size_t(b)] = k16_cast_out<Output>(ds * float(int(lo | (hi << 4)) - 32));
                        }
                    }
                }
            }
        }
    }
}

} // namespace

void kquant_k16_pack_launch(const uint8_t* src, uint8_t* dst, int kind, size_t rows, size_t cols, hipStream_t stream) {
    if (!dense_kquant_k16_eligible(kind, rows, cols) || !src || !dst) {
        throw std::runtime_error("invalid Marlin-K16 repack parameters");
    }
    const size_t units = cols / 256;
    const size_t tiles = rows / K16_TILE_ROWS;
    const unsigned blocks = unsigned(tiles * units);
    if (kind == 12) {
        kquant_repack_marlin_k16_kernel<12><<<blocks, 32, 0, stream>>>(src, dst, units);
    } else if (kind == 13) {
        kquant_repack_marlin_k16_kernel<13><<<blocks, 32, 0, stream>>>(src, dst, units);
    } else {
        kquant_repack_marlin_k16_kernel<14><<<blocks, 32, 0, stream>>>(src, dst, units);
    }
    check(hipGetLastError());
}

void launch_expand_kquant_k16_soa(const Matrix& item, float* output, hipStream_t stream, bool half) {
    if (!dense_kquant_k16_eligible(item.kind, item.rows, item.cols) || !item.data || !output) {
        throw std::runtime_error("invalid Marlin-K16 expand parameters");
    }
    const size_t units = item.cols / 256;
    const size_t tiles = item.rows / K16_TILE_ROWS;
    const dim3 grid{unsigned(units), unsigned(tiles)};
    if (half) {
        if (item.kind == 12) expand_kquant_k16_soa_kernel<12, __half><<<grid, 32, 0, stream>>>(item.data, units, item.cols, reinterpret_cast<__half*>(output));
        else if (item.kind == 13) expand_kquant_k16_soa_kernel<13, __half><<<grid, 32, 0, stream>>>(item.data, units, item.cols, reinterpret_cast<__half*>(output));
        else expand_kquant_k16_soa_kernel<14, __half><<<grid, 32, 0, stream>>>(item.data, units, item.cols, reinterpret_cast<__half*>(output));
    } else {
        if (item.kind == 12) expand_kquant_k16_soa_kernel<12, float><<<grid, 32, 0, stream>>>(item.data, units, item.cols, output);
        else if (item.kind == 13) expand_kquant_k16_soa_kernel<13, float><<<grid, 32, 0, stream>>>(item.data, units, item.cols, output);
        else expand_kquant_k16_soa_kernel<14, float><<<grid, 32, 0, stream>>>(item.data, units, item.cols, output);
    }
    check(hipGetLastError());
}

bool kquant_k16_repack_dense(Device& d, const uint8_t* ptr, int kind, size_t rows, size_t cols) {
    if (!dense_kquant_k16_eligible(kind, rows, cols) || !ptr) return false;
    if (kquant_k16_is_soa_exact(d, kind, ptr, rows, cols)) return true;

    const size_t units = cols / 256;
    const size_t num_tiles = rows / K16_TILE_ROWS;
    const size_t tile_bytes = units * kquant_k16_unit_bytes(kind);
    const size_t total_bytes = num_tiles * tile_bytes;

    // Never double-repack an already SoA-repacked buffer with different shape or format.
    if (soa_range_overlaps_any(d, ptr, total_bytes)) {
        throw std::runtime_error("cannot double-repack an already SoA-repacked buffer with different shape or format");
    }
    if (d.op_recording || !d.q8_stage || d.q8_stage_bytes < 256u * 1024u ||
        d.stream == d.side_stream || d.stream == d.helper_stream) {
        return false;
    }
    if (d.q8_no_repack.find(ptr) != d.q8_no_repack.end()) return false;
    if (d.host_states.find(const_cast<uint8_t*>(ptr)) != d.host_states.end()) return false;
    if (tile_bytes > d.q8_stage_bytes) return false;

    const auto alloc = d.allocations.find(const_cast<uint8_t*>(ptr));
    if (alloc == d.allocations.end() || alloc->second < total_bytes) return false;
    const auto up = d.uploaded.find(ptr);
    if (up == d.uploaded.end() || up->second < total_bytes) return false;

    uint8_t* dst_mut = const_cast<uint8_t*>(ptr);
    uint8_t* tmp = reinterpret_cast<uint8_t*>(d.q8_stage);
    const size_t batch_tiles = std::min(num_tiles, d.q8_stage_bytes / tile_bytes);
    for (size_t t0 = 0; t0 < num_tiles; t0 += batch_tiles) {
        const size_t cnt = std::min(batch_tiles, num_tiles - t0);
        const size_t off = t0 * tile_bytes;
        kquant_k16_pack_launch(dst_mut + off, tmp, kind, cnt * K16_TILE_ROWS, cols, d.stream);
        check(hipMemcpyAsync(dst_mut + off, tmp, cnt * tile_bytes, hipMemcpyDeviceToDevice, d.stream));
    }
    auto* mp = kquant_k16_map_mut(d, kind);
    mp->emplace(ptr, Device::Q4kSoaMeta{rows, cols});
    soa_invalidate_graphs(d);
    d.q4k_prepacked_input = nullptr;
    d.q4k_prepacked_cols = 0;
    return true;
}

bool kquant_k16_can_repack(const Device& d, const uint8_t* ptr, int kind, size_t rows, size_t cols, size_t min_rows) {
    if (!dense_k16_enabled() || !(d.q8_decode || d.q8_wide)) return false;
#if defined(__HIPCC__)
    if (!d.rdna4) return false;
#endif
    if (!dense_kquant_k16_eligible(kind, rows, cols) || !ptr || rows < min_rows) return false;
    if (kquant_k16_is_soa_exact(d, kind, ptr, rows, cols)) return true;
    if (d.op_recording || !d.q8_stage || d.q8_stage_bytes < 256u * 1024u ||
        d.stream == d.side_stream || d.stream == d.helper_stream) {
        return false;
    }
    if (d.q8_no_repack.find(ptr) != d.q8_no_repack.end()) return false;
    if (d.host_states.find(const_cast<uint8_t*>(ptr)) != d.host_states.end()) return false;
    const size_t units = cols / 256u;
    const size_t num_tiles = rows / K16_TILE_ROWS;
    const size_t tile_bytes = units * kquant_k16_unit_bytes(kind);
    const size_t total_bytes = num_tiles * tile_bytes;
    if (tile_bytes > d.q8_stage_bytes) return false;
    if (soa_range_overlaps_any(d, ptr, total_bytes)) return false;
    const auto alloc = d.allocations.find(const_cast<uint8_t*>(ptr));
    if (alloc == d.allocations.end() || alloc->second < total_bytes) return false;
    const auto up = d.uploaded.find(ptr);
    return up != d.uploaded.end() && up->second >= total_bytes;
}

bool kquant_k16_maybe_repack(Device& d, const uint8_t* ptr, int kind, size_t rows, size_t cols, size_t min_rows) {
    if (!kquant_k16_can_repack(d, ptr, kind, rows, cols, min_rows)) return false;
    if (kquant_k16_is_soa_exact(d, kind, ptr, rows, cols)) return true;
    return kquant_k16_repack_dense(d, ptr, kind, rows, cols);
}

// ---- Dense Marlin-K16 (Q4_K / Q5_K / Q6_K) Tier 0 0-ULP GEMV (V = 1..4 + zero-LDS WMMA V = 5..64) ----
namespace {

constexpr size_t K16_GEMV_LDS_LIMIT = 24u * 1024u;

struct K16GemvItem {
    Matrix matrix;
    uint32_t first_tile;
};

struct K16GemvList {
    K16GemvItem items[gemv_fixed_items];
    uint32_t count;
    uint32_t input_stride;
    uint32_t output_stride;
    GemvResidual residual;
};

__host__ __device__ constexpr size_t k16_vec_stride_words(size_t cols, int kind) {
    const size_t groups = cols / 32u;
    const size_t raw = groups * (gemv_q8_needs_sum(kind) ? 10u : 9u);
    return (raw + 3u) & ~size_t(3u);
}

template<int kind>
__global__ void __launch_bounds__(256) kquant_k16_quantize_kernel(
    const float* __restrict__ input, size_t input_offset, size_t input_stride,
    size_t groups, size_t vectors, size_t stride_words, uint32_t* __restrict__ stage) {
    SD_KERNEL_ACQUIRE;
    const size_t vg = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vg >= vectors * groups) return;
    const size_t v = vg / groups;
    const size_t g = vg % groups;
    uint32_t* xq_v = stage + v * stride_words;
    float* xd_v = reinterpret_cast<float*>(xq_v + groups * 8u);
    float* xs_v = gemv_q8_needs_sum(kind) ? (xd_v + groups) : nullptr;
    gemv_q8_group(input + input_offset + v * input_stride + g * 32u, xq_v + g * 8u, xd_v + g, xs_v ? (xs_v + g) : nullptr);
}

// One 16-row tile-unit of Marlin-K16 against V in 1..4 Q8_1 input vectors.
// Matches GemvQ8<kind> and gemv_q8_wmma_kernel<kind> bit-for-bit (Tier 0 0-ULP):
//   - 100% coalesced 16B uint4 loads across 32 lanes (r = lane & 15, half = lane >> 4)
//   - Exact integer dot across halves via __shfl_xor(..., 16, 32)
//   - Identical F32 scaling/accumulation formula (incl. CUDA Q6_K k = 0,2,1,3 order and __fmul_rn/__fadd_rn)
template<int kind, int V>
__device__ __forceinline__ void kquant_k16_unit_dot(
    const Matrix& m, size_t local_tile, size_t unit, size_t groups,
    const uint32_t* __restrict__ stage, size_t stride_words, float (&sum)[V]) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t n_sb = m.cols / 256u;

    if constexpr (kind == 12 || kind == 13) {
        const size_t sb = unit / 4u;
        const int pair = int(unit % 4u);
        const uint8_t* tb = m.data + (local_tile * n_sb + sb) * kquant_k16_unit_bytes(kind);
        constexpr size_t qs_off = (kind == 13) ? 768u : 256u;
        const uint4 qv = gemv_ldg(reinterpret_cast<const uint4*>(tb + qs_off + size_t(pair) * 512u + size_t(lane) * 16u));
        uint32_t w0_0 = qv.x & 0x0F0F0F0Fu, w0_1 = qv.z & 0x0F0F0F0Fu;
        uint32_t w0_2 = qv.y & 0x0F0F0F0Fu, w0_3 = qv.w & 0x0F0F0F0Fu;
        uint32_t w1_0 = (qv.x >> 4) & 0x0F0F0F0Fu, w1_1 = (qv.z >> 4) & 0x0F0F0F0Fu;
        uint32_t w1_2 = (qv.y >> 4) & 0x0F0F0F0Fu, w1_3 = (qv.w >> 4) & 0x0F0F0F0Fu;
        if constexpr (kind == 13) {
            const uint4 hv = gemv_ldg(reinterpret_cast<const uint4*>(tb + 256u + size_t(lane) * 16u));
            const unsigned sh0 = unsigned(2 * pair), sh1 = unsigned(2 * pair + 1);
            w0_0 |= ((hv.x >> sh0) & 0x01010101u) << 4;
            w0_1 |= ((hv.z >> sh0) & 0x01010101u) << 4;
            w0_2 |= ((hv.y >> sh0) & 0x01010101u) << 4;
            w0_3 |= ((hv.w >> sh0) & 0x01010101u) << 4;
            w1_0 |= ((hv.x >> sh1) & 0x01010101u) << 4;
            w1_1 |= ((hv.z >> sh1) & 0x01010101u) << 4;
            w1_2 |= ((hv.y >> sh1) & 0x01010101u) << 4;
            w1_3 |= ((hv.w >> sh1) & 0x01010101u) << 4;
        }
        int s0[V], s1[V];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const uint32_t* x0 = stage + size_t(v) * stride_words + (2 * unit) * 8u;
            const uint32_t* x1 = x0 + 8u;
            const uint2 a0 = *reinterpret_cast<const uint2*>(x0 + half * 2u);
            const uint2 b0 = *reinterpret_cast<const uint2*>(x0 + 4u + half * 2u);
            const uint2 a1 = *reinterpret_cast<const uint2*>(x1 + half * 2u);
            const uint2 b1 = *reinterpret_cast<const uint2*>(x1 + 4u + half * 2u);
            int d0 = gemv_dot_u8s8(w0_0, a0.x, 0);
            d0 = gemv_dot_u8s8(w0_1, a0.y, d0);
            d0 = gemv_dot_u8s8(w0_2, b0.x, d0);
            d0 = gemv_dot_u8s8(w0_3, b0.y, d0);
            int d1 = gemv_dot_u8s8(w1_0, a1.x, 0);
            d1 = gemv_dot_u8s8(w1_1, a1.y, d1);
            d1 = gemv_dot_u8s8(w1_2, b1.x, d1);
            d1 = gemv_dot_u8s8(w1_3, b1.y, d1);
            s0[v] = d0 + __shfl_xor(d0, 16, 32);
            s1[v] = d1 + __shfl_xor(d1, 16, 32);
        }
        if (half == 0u) {
            const uint4 header = gemv_ldg(reinterpret_cast<const uint4*>(tb + size_t(r) * 16u));
            uint32_t scales, mins;
            gemv_pair_scale_min(pair, header.y, header.z, header.w, scales, mins);
            const unsigned scale0 = scales & 255u, scale1 = scales >> 8, min0 = mins & 255u, min1 = mins >> 8;
            const float d = gemv_half(header.x), dmin = gemv_half(header.x >> 16);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float* xd = reinterpret_cast<const float*>(stage + size_t(v) * stride_words + groups * 8u) + 2 * unit;
                const float* xs = xd + groups;
#if defined(__HIPCC__)
                const float rv = d * (float(scale0) * xd[0] * float(s0[v]) + float(scale1) * xd[1] * float(s1[v]))
                               - dmin * (float(min0) * xs[0] + float(min1) * xs[1]);
                sum[v] += rv;
#else
                const float p0 = __fmul_rn(__fmul_rn(float(scale0), xd[0]), float(s0[v]));
                const float p1 = __fmul_rn(__fmul_rn(float(scale1), xd[1]), float(s1[v]));
                const float m0 = __fmul_rn(float(min0), xs[0]);
                const float m1 = __fmul_rn(float(min1), xs[1]);
                const float rv = __fsub_rn(__fmul_rn(d, __fadd_rn(p0, p1)), __fmul_rn(dmin, __fadd_rn(m0, m1)));
                sum[v] = __fadd_rn(sum[v], rv);
#endif
            }
        }
    } else {
        const size_t sb = unit / 2u;
        const int bh = int(unit % 2u);
        const uint8_t* tb = m.data + (local_tile * n_sb + sb) * Q6K_K16_UNIT_BYTES;
        const uint4 qhv = gemv_ldg(reinterpret_cast<const uint4*>(tb + 2048u + size_t(bh) * 512u + size_t(lane) * 16u));
        const uint4 qlv0 = gemv_ldg(reinterpret_cast<const uint4*>(tb + size_t(bh * 2) * 512u + size_t(lane) * 16u));
        const uint4 qlv1 = gemv_ldg(reinterpret_cast<const uint4*>(tb + size_t(bh * 2 + 1) * 512u + size_t(lane) * 16u));
        const int8_t* sc = reinterpret_cast<const int8_t*>(tb + 3072u + size_t(bh * 16 + int(r)) * 8u);
        const float d = (half == 0u) ? gemv_half(gemv_ldg(reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(r) * 2u))) : 0.0f;
        float res[V] = {};
        auto run_k = [&](int k, const uint4& qlv) {
            const unsigned lsh = 4u * unsigned(k >> 1);
            const unsigned hsh = 2u * unsigned(k);
            const uint32_t wlo0 = gemv_q6_signed(((qlv.x >> lsh) & 0x0F0F0F0Fu) | (((qhv.x >> hsh) & 0x03030303u) << 4));
            const uint32_t wlo1 = gemv_q6_signed(((qlv.z >> lsh) & 0x0F0F0F0Fu) | (((qhv.z >> hsh) & 0x03030303u) << 4));
            const uint32_t whi0 = gemv_q6_signed(((qlv.y >> lsh) & 0x0F0F0F0Fu) | (((qhv.y >> hsh) & 0x03030303u) << 4));
            const uint32_t whi1 = gemv_q6_signed(((qlv.w >> lsh) & 0x0F0F0F0Fu) | (((qhv.w >> hsh) & 0x03030303u) << 4));
            int lv[V], hv[V];
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const uint32_t* xk = stage + size_t(v) * stride_words + (unit * 4u + size_t(k)) * 8u;
                const uint2 xa = *reinterpret_cast<const uint2*>(xk + half * 2u);
                const uint2 xb = *reinterpret_cast<const uint2*>(xk + 4u + half * 2u);
                int lo = gemv_dot_s8s8(wlo0, xa.x, 0);
                lo = gemv_dot_s8s8(wlo1, xa.y, lo);
                int hi = gemv_dot_s8s8(whi0, xb.x, 0);
                hi = gemv_dot_s8s8(whi1, xb.y, hi);
                lv[v] = lo + __shfl_xor(lo, 16, 32);
                hv[v] = hi + __shfl_xor(hi, 16, 32);
            }
            if (half == 0u) {
                const int scale_lo = int(gemv_ldg(sc + 2 * k));
                const int scale_hi = int(gemv_ldg(sc + 2 * k + 1));
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    const float xd = reinterpret_cast<const float*>(stage + size_t(v) * stride_words + groups * 8u)[unit * 4u + size_t(k)];
                    res[v] = fmaf(xd, float(scale_lo * lv[v] + scale_hi * hv[v]), res[v]);
                }
            }
        };
#if defined(__HIPCC__)
        run_k(0, qlv0);
        run_k(1, qlv1);
        run_k(2, qlv0);
        run_k(3, qlv1);
        if (half == 0u) {
            #pragma unroll
            for (int v = 0; v < V; ++v) sum[v] += d * res[v];
        }
#else
        // Match CUDA GemvQ8<14> & wmma_q8_unit_cuda<14> exact k = 0, 2, 1, 3 accumulation order.
        run_k(0, qlv0);
        run_k(2, qlv0);
        run_k(1, qlv1);
        run_k(3, qlv1);
        if (half == 0u) {
            #pragma unroll
            for (int v = 0; v < V; ++v) sum[v] = __fadd_rn(sum[v], __fmul_rn(d, res[v]));
        }
#endif
    }
}

template<int kind, unsigned LANES, int V, bool USE_GLOBAL, bool LINKED>
__global__ void __launch_bounds__((LANES == 32 ? 16 : LANES) * 32) kquant_k16_gemv_kernel(
    K16GemvList list, const float* __restrict__ input, size_t input_offset,
    const uint32_t* __restrict__ global_stage, size_t stride_words, float* __restrict__ output, LinkTail tail) {
    SD_KERNEL_ACQUIRE;
    constexpr unsigned W = (LANES == 32u) ? 16u : LANES;
    extern __shared__ __align__(16) uint32_t lds_stage[];
    __shared__ float sh_red[W][16][V];

    const size_t tile = size_t(blockIdx.x);
    unsigned sel = 0u;
    for (unsigned i = 1u; i < list.count; ++i)
        if (list.items[i].first_tile <= tile) sel = i;
    const K16GemvItem& item = list.items[sel];
    const Matrix& m = item.matrix;
    const size_t local_tile = tile - size_t(item.first_tile);
    const size_t row0 = local_tile * K16_TILE_ROWS;
    const size_t cols = m.cols;
    const size_t groups = cols / 32u;
    const size_t units = cols / GemvQ8<kind>::elements;

    const uint32_t* stage = global_stage;
    if constexpr (!USE_GLOBAL) {
        for (size_t at = threadIdx.x; at < size_t(V) * groups; at += blockDim.x) {
            const size_t v = at / groups;
            const size_t g = at % groups;
            uint32_t* xq_v = lds_stage + v * stride_words;
            float* xd_v = reinterpret_cast<float*>(xq_v + groups * 8u);
            float* xs_v = gemv_q8_needs_sum(kind) ? (xd_v + groups) : nullptr;
            gemv_q8_group(input + input_offset + v * size_t(list.input_stride) + g * 32u,
                          xq_v + g * 8u, xd_v + g, xs_v ? (xs_v + g) : nullptr);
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
        for (size_t u_base = 0; u_base < units; u_base += 32u) {
            if (u_base + wave < units) kquant_k16_unit_dot<kind, V>(m, local_tile, u_base + wave, groups, stage, stride_words, sum_lo);
            if (u_base + 16u + wave < units) kquant_k16_unit_dot<kind, V>(m, local_tile, u_base + 16u + wave, groups, stage, stride_words, sum_hi);
        }
        if (half == 0u) {
            #pragma unroll
            for (int v = 0; v < V; ++v) {
#if defined(__HIPCC__)
                sum_lo[v] = sum_lo[v] + sum_hi[v];
#else
                sum_lo[v] = __fadd_rn(sum_lo[v], sum_hi[v]);
#endif
            }
        }
    } else {
        for (size_t u = wave; u < units; u += LANES) {
            kquant_k16_unit_dot<kind, V>(m, local_tile, u, groups, stage, stride_words, sum_lo);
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
                for (unsigned s = 0; s < step; ++s) {
#if defined(__HIPCC__)
                    p[s] = p[s] + p[s + step];
#else
                    p[s] = __fadd_rn(p[s], p[s + step]);
#endif
                }
            }
            gemv_store(m, row, int(v_out), p[0], output, list.output_stride, res);
        }
    }
    if constexpr (LINKED) {
        if (tail.state) link_tail(tail);
    }
}

template<int kind, int V, bool USE_GLOBAL, bool LINKED>
void launch_k16_by_lanes(hipStream_t stream, unsigned lanes, unsigned tiles, size_t lds_bytes,
                         const K16GemvList& sub, const float* input, size_t input_offset,
                         const uint32_t* global_stage, size_t stride_words, float* output, const LinkTail& lt) {
    #define SD_K16_L(L) kquant_k16_gemv_kernel<kind, L, V, USE_GLOBAL, LINKED><<<tiles, (L == 32u ? 16u : L) * 32u, lds_bytes, stream>>>( \
        sub, input, input_offset, global_stage, stride_words, output, lt)
    switch (lanes) {
        case 2u: SD_K16_L(2u); break;
        case 4u: SD_K16_L(4u); break;
        case 8u: SD_K16_L(8u); break;
        case 16u: SD_K16_L(16u); break;
        default: SD_K16_L(32u); break;
    }
    #undef SD_K16_L
}

template<int kind>
void launch_k16_group_v14(Device& d, const FixedGemv& grp, const float* input, size_t vectors,
                          float* output, const LinkTail* tail) {
    const size_t cols = grp.items[0].matrix.cols;
    const size_t input_offset = grp.items[0].matrix.input_offset;
    const size_t groups = cols / 32u;
    const size_t stride_words = k16_vec_stride_words(cols, kind);
    const bool linked = (tail != nullptr);
    const LinkTail lt = tail ? *tail : LinkTail{};
    const size_t per_vec_bytes = stride_words * sizeof(uint32_t);
    const bool can_global = d.q8_stage && d.stream != d.side_stream && d.stream != d.helper_stream;
    const size_t max_chunk = can_global
        ? 4u
        : std::max<size_t>(1u, std::min<size_t>(4u, K16_GEMV_LDS_LIMIT / per_vec_bytes));

    for (size_t v0 = 0; v0 < vectors; v0 += max_chunk) {
        const size_t chunk = std::min<size_t>(max_chunk, vectors - v0);
        const float* in_ptr = input + v0 * size_t(grp.input_stride);
        float* out_ptr = (output && grp.output_stride) ? (output + v0 * size_t(grp.output_stride)) : output;
        GemvResidual res = grp.residual;
        if (v0 > 0) {
            if (res.hidden) res.hidden += v0 * size_t(res.hidden_stride);
            if (res.mix) res.mix += v0 * size_t(res.mix_stride);
            if (res.gate) res.gate += v0;
        }
        const size_t lds_bytes = chunk * per_vec_bytes;
        const bool use_global = (lds_bytes > K16_GEMV_LDS_LIMIT) && can_global && (lds_bytes <= d.q8_stage_bytes);
        if (lds_bytes > K16_GEMV_LDS_LIMIT && !use_global) {
            throw std::runtime_error("Marlin-K16 dense GEMV staging exceeds LDS and q8_stage capacity");
        }
        if (use_global) {
            const unsigned qblocks = unsigned((chunk * groups + 255u) / 256u);
            kquant_k16_quantize_kernel<kind><<<qblocks, 256, 0, d.stream>>>(
                in_ptr, input_offset, size_t(grp.input_stride), groups, chunk, stride_words, d.q8_stage);
        }
        constexpr unsigned lane_set[5] = {2u, 4u, 8u, 16u, 32u};
        for (unsigned target_lanes : lane_set) {
            K16GemvList sub{};
            sub.input_stride = grp.input_stride;
            sub.output_stride = grp.output_stride;
            sub.residual = res;
            uint32_t tiles = 0u;
            for (unsigned i = 0; i < grp.count; ++i) {
                if (grp.items[i].lanes == target_lanes) {
                    Matrix mi = grp.items[i].matrix;
                    if (!grp.output_stride && v0 > 0) mi.output_offset += v0 * mi.rows;
                    sub.items[sub.count++] = {mi, tiles};
                    tiles += uint32_t(mi.rows / K16_TILE_ROWS);
                }
            }
            if (!sub.count) continue;
            const size_t dyn_lds = use_global ? 0u : lds_bytes;
            const uint32_t* glb = use_global ? d.q8_stage : nullptr;
            #define SD_K16_V(NV) \
                if (use_global) { \
                    if (linked) launch_k16_by_lanes<kind, NV, true, true>(d.stream, target_lanes, tiles, 0u, sub, in_ptr, input_offset, glb, stride_words, out_ptr, lt); \
                    else launch_k16_by_lanes<kind, NV, true, false>(d.stream, target_lanes, tiles, 0u, sub, in_ptr, input_offset, glb, stride_words, out_ptr, lt); \
                } else { \
                    if (linked) launch_k16_by_lanes<kind, NV, false, true>(d.stream, target_lanes, tiles, dyn_lds, sub, in_ptr, input_offset, nullptr, stride_words, out_ptr, lt); \
                    else launch_k16_by_lanes<kind, NV, false, false>(d.stream, target_lanes, tiles, dyn_lds, sub, in_ptr, input_offset, nullptr, stride_words, out_ptr, lt); \
                }
            switch (chunk) {
                case 1u: SD_K16_V(1) break;
                case 2u: SD_K16_V(2) break;
                case 3u: SD_K16_V(3) break;
                default: SD_K16_V(4) break;
            }
            #undef SD_K16_V
        }
    }
    check(hipGetLastError());
}

} // namespace

bool kquant_k16_gemv_try(Device& d, const FixedGemv& list, const float* input, size_t vectors,
                         float* output, const LinkTail* tail) {
    if (!(d.q8_decode || d.q8_wide) || !list.count || !vectors || vectors > 64u || (tail && list.count != 1u)) {
        return false;
    }
#if defined(__HIPCC__)
    if (!d.rdna4) return false;
#endif
    const int kind = list.items[0].matrix.kind;
    if (!kquant_k16_kind(kind)) return false;
    if (vectors > 1u && (list.input_stride % 4u) != 0u) return false;

    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        const unsigned l = list.items[i].lanes;
        if (m.kind != kind || !kquant_k16_is_soa_range(d, kind, m.data, m.rows, m.cols)) return false;
        if (l != 2u && l != 4u && l != 8u && l != 16u && l != 32u) return false;
        if ((reinterpret_cast<uintptr_t>(input + m.input_offset) % 16u) != 0u) return false;
    }

    // Group items sharing (input_offset, cols) so multi-input lists (e.g. DeepSeek wo_a) work seamlessly.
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
        const size_t wmma_stride = cols / 4u + (cols / 32u) * (gemv_q8_needs_sum(kind) ? 2u : 1u);
        const size_t m_tiles = (vectors + 15u) / 16u;
        const bool use_wmma = vectors >= 5u && d.q8_wmma && d.q8_stage &&
                              d.stream != d.side_stream && d.stream != d.helper_stream &&
                              (m_tiles * size_t(16u) * wmma_stride * 4u <= d.q8_stage_bytes);
        if (use_wmma) {
            if (kind == 12) launch_gemv_q8_wmma_soa<12, int(MATRIX_LAYOUT_KQUANT_K16)>(d.stream, grp, input, vectors, d.q8_stage, output, tail);
            else if (kind == 13) launch_gemv_q8_wmma_soa<13, int(MATRIX_LAYOUT_KQUANT_K16)>(d.stream, grp, input, vectors, d.q8_stage, output, tail);
            else launch_gemv_q8_wmma_soa<14, int(MATRIX_LAYOUT_KQUANT_K16)>(d.stream, grp, input, vectors, d.q8_stage, output, tail);
            check(hipGetLastError());
        } else {
            const size_t per_vec_bytes = k16_vec_stride_words(cols, kind) * sizeof(uint32_t);
            const bool can_glb = d.q8_stage && d.stream != d.side_stream && d.stream != d.helper_stream;
            const size_t max_chunk = can_glb
                ? 4u
                : std::max<size_t>(1u, std::min<size_t>(4u, K16_GEMV_LDS_LIMIT / per_vec_bytes));
            if (tail && vectors > max_chunk) return false;
            if (kind == 12) launch_k16_group_v14<12>(d, grp, input, vectors, output, tail);
            else if (kind == 13) launch_k16_group_v14<13>(d, grp, input, vectors, output, tail);
            else launch_k16_group_v14<14>(d, grp, input, vectors, output, tail);
        }
    }
    return true;
}
