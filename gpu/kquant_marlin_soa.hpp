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
