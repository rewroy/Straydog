#pragma once
// 16-row SoA Q4_K repacking, zero-LDS FP16 fdot2 split-K GEMV (n == 1), and fused
// FFN Gate+Up+SwiGLU (+ direct next-stage FP16 packing + optional deterministic LoRA A)
// for RDNA4 (gfx1200 / gfx1201).
// Included inside `namespace sdgpu { namespace {` in gpu/muse_glimmer.cu.

#if defined(__HIPCC__)

constexpr size_t Q4K_STAGE_SLOT_BYTES = 128u * 1024u; // 64 KiB xh + 4 KiB xsum (up to cols = 32,768)
constexpr size_t Q4K_STAGE_XSUM_OFF   = 64u * 1024u;
constexpr size_t Q4K_STAGE_PARTS_OFF  = 256u * 1024u; // 3,840 KiB left in 4 MiB d.q8_stage for split-K partials

// Repack `batch_tiles` contiguous 16-row tiles of native row-major Q4_K into 16-row SoA Q4_K.
// Grid: batch_tiles * units blocks of 32 threads (1 wave per tile-superblock).
__global__ void __launch_bounds__(32) q4k_repack_soa_strip_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t units) {
    const size_t blk = size_t(blockIdx.x);
    const size_t t_local = blk / units;
    const size_t u = blk % units;
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row_bytes = units * 144;

    const uint8_t* src_sb = src + (t_local * Q4K_SOA_TILE_ROWS + size_t(r)) * row_bytes + u * 144;
    uint8_t* dst_tb = dst + (t_local * units + u) * Q4K_SOA_UNIT_BYTES;

    if (half == 0u) {
        *reinterpret_cast<uint4*>(dst_tb + size_t(r) * 16) = *reinterpret_cast<const uint4*>(src_sb);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<uint4*>(dst_tb + 256 + size_t(i) * 512 + size_t(lane) * 16) =
            *reinterpret_cast<const uint4*>(src_sb + 16 + size_t(half) * 64 + size_t(i) * 16);
    }
}

// Check whether a static VRAM-resident uploaded Q4_K weight matrix is already SoA or can be repacked.
inline bool q4k_can_repack_soa(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!d.rdna4 || !d.muse_q8_soa || !ptr || !rows || (rows % Q4K_SOA_TILE_ROWS) != 0 || !cols || (cols % 256) != 0) {
        return false;
    }
    if (q4k_is_soa_exact(d, ptr, rows, cols)) {
        return true;
    }
    if (d.op_recording || !d.q8_stage || d.q8_stage_bytes < 256u * 1024u) {
        return false;
    }
    const size_t units = cols / 256;
    const size_t num_tiles = rows / Q4K_SOA_TILE_ROWS;
    const size_t tile_bytes = units * Q4K_SOA_UNIT_BYTES;
    const size_t total_bytes = num_tiles * tile_bytes;
    if (soa_range_overlaps_any(d, ptr, total_bytes)) {
        return false;
    }
    if (d.q8_no_repack.find(ptr) != d.q8_no_repack.end()) {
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

// In-place repack of a static VRAM-resident uploaded Q4_K weight matrix into 16-row SoA on RDNA4.
// Never repacks during HIP graph capture, host-staged buffers, or sub-slices.
inline bool q4k_maybe_repack_soa(Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!q4k_can_repack_soa(d, ptr, rows, cols)) {
        return false;
    }
    if (q4k_is_soa_exact(d, ptr, rows, cols)) {
        return true;
    }
    const size_t units = cols / 256;
    const size_t num_tiles = rows / Q4K_SOA_TILE_ROWS;
    const size_t tile_bytes = units * Q4K_SOA_UNIT_BYTES;
    uint8_t* dst_mut = const_cast<uint8_t*>(ptr);
    uint8_t* tmp = reinterpret_cast<uint8_t*>(d.q8_stage);
    const size_t batch_tiles = std::min(num_tiles, d.q8_stage_bytes / tile_bytes);
    for (size_t t0 = 0; t0 < num_tiles; t0 += batch_tiles) {
        const size_t cnt = std::min(batch_tiles, num_tiles - t0);
        const size_t off = t0 * tile_bytes;
        q4k_repack_soa_strip_kernel<<<unsigned(cnt * units), 32, 0, d.stream>>>(
            dst_mut + off, tmp, units);
        check(hipGetLastError());
        check(hipMemcpyAsync(dst_mut + off, tmp, cnt * tile_bytes, hipMemcpyDeviceToDevice, d.stream));
    }
    d.q4k_soa.emplace(ptr, Device::Q4kSoaMeta{rows, cols});
    soa_invalidate_graphs(d);
    d.q4k_prepacked_input = nullptr;
    d.q4k_prepacked_cols = 0;
    return true;
}

// Pack F32 activation vector [cols] into FP16 halves [groups * 32] + exact FP16-rounded group sums [groups].
// 1 wave (32 lanes) per group of 32 floats; 4 waves (128 threads) per block.
__global__ void __launch_bounds__(128) q4k_pack_fp16_g32_kernel(
    const float* __restrict__ input,
    uint32_t* __restrict__ xh_out,
    float* __restrict__ xsum_out,
    size_t groups) {
    SD_KERNEL_ACQUIRE;
    const size_t g = size_t(blockIdx.x) * 4 + size_t(threadIdx.x >> 5);
    if (g >= groups) return;
    const unsigned lane = threadIdx.x & 31u;
    const __half hv = float_to_half_sat(input[g * 32 + size_t(lane)]);
    reinterpret_cast<__half*>(xh_out)[g * 32 + size_t(lane)] = hv;
    float s = __half2float(hv);
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    if (lane == 0u) xsum_out[g] = s;
}

struct Q4kSoaSb {
    uint4 head;
    uint4 q[4];
};

__device__ __forceinline__ void q4k_soa_load_sb(
    Q4kSoaSb& sb, const uint8_t* data, size_t tile, size_t u, size_t units, unsigned lane) {
    const uint8_t* tb = data + (tile * units + u) * Q4K_SOA_UNIT_BYTES;
    sb.head = *reinterpret_cast<const uint4*>(tb + size_t(lane & 15u) * 16);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sb.q[i] = *reinterpret_cast<const uint4*>(tb + 256 + size_t(i) * 512 + size_t(lane) * 16);
    }
}

__device__ __forceinline__ float q4k_soa_accum_sb(
    const Q4kSoaSb& sb,
    const uint32_t* __restrict__ xh,
    const float* __restrict__ xsum,
    size_t u,
    unsigned half,
    float acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const float d = dw_half_f32(sb.head.x);
    const float dmin = dw_half_f32(sb.head.x >> 16);
    const uint32_t sc_pack = half ? ((sb.head.w & 0x0f0f0f0fu) | ((sb.head.y >> 2) & 0x30303030u))
                                  : (sb.head.y & 0x3f3f3f3fu);
    const uint32_t mn_pack = half ? (((sb.head.w >> 4) & 0x0f0f0f0fu) | ((sb.head.z >> 2) & 0x30303030u))
                                  : (sb.head.z & 0x3f3f3f3fu);
    constexpr uint32_t BIAS = 0xE400E400u; // {-1024.0h, -1024.0h}
    const size_t g_base = u * 8 + size_t(half) * 4;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const size_t g0 = g_base + size_t(2 * p);
        const size_t g1 = g0 + 1;
        const uint4* x0 = reinterpret_cast<const uint4*>(xh + g0 * 16);
        const uint4* x1 = reinterpret_cast<const uint4*>(xh + g1 * 16);
        const float ds0 = d * float((sc_pack >> (16 * p)) & 255u);
        const float dm0 = dmin * float((mn_pack >> (16 * p)) & 255u);
        const float ds1 = d * float((sc_pack >> (16 * p + 8)) & 255u);
        const float dm1 = dmin * float((mn_pack >> (16 * p + 8)) & 255u);

        const uint4 qa = sb.q[2 * p];
        const uint4 qb = sb.q[2 * p + 1];
        const uint32_t ws[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 xv0 = x0[k];
            const uint4 xv1 = x1[k];
            const uint32_t w0 = ws[2 * k];
            const uint32_t w1 = ws[2 * k + 1];

            const uint32_t lo0 = w0 & 0x0f0f0f0fu;
            const uint32_t hi0 = (w0 >> 4) & 0x0f0f0f0fu;
            const uint32_t lo1 = w1 & 0x0f0f0f0fu;
            const uint32_t hi1 = (w1 >> 4) & 0x0f0f0f0fu;

            dot0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_half2, dw_hadd(dw_byte_pair(lo0, 0), BIAS)),
                                          __builtin_bit_cast(moe_half2, xv0.x), dot0, false);
            dot0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_half2, dw_hadd(dw_byte_pair(lo0, 1), BIAS)),
                                          __builtin_bit_cast(moe_half2, xv0.y), dot0, false);
            dot0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_half2, dw_hadd(dw_byte_pair(lo1, 0), BIAS)),
                                          __builtin_bit_cast(moe_half2, xv0.z), dot0, false);
            dot0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_half2, dw_hadd(dw_byte_pair(lo1, 1), BIAS)),
                                          __builtin_bit_cast(moe_half2, xv0.w), dot0, false);

            dot1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_half2, dw_hadd(dw_byte_pair(hi0, 0), BIAS)),
                                          __builtin_bit_cast(moe_half2, xv1.x), dot1, false);
            dot1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_half2, dw_hadd(dw_byte_pair(hi0, 1), BIAS)),
                                          __builtin_bit_cast(moe_half2, xv1.y), dot1, false);
            dot1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_half2, dw_hadd(dw_byte_pair(hi1, 0), BIAS)),
                                          __builtin_bit_cast(moe_half2, xv1.z), dot1, false);
            dot1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_half2, dw_hadd(dw_byte_pair(hi1, 1), BIAS)),
                                          __builtin_bit_cast(moe_half2, xv1.w), dot1, false);
        }
        acc = fmaf(ds0, dot0, fmaf(-dm0, xsum[g0], acc));
        acc = fmaf(ds1, dot1, fmaf(-dm1, xsum[g1], acc));
    }
    return acc;
#else
    (void)sb; (void)xh; (void)xsum; (void)u; (void)half;
    return acc;
#endif
}

// Single-token (steps == 1) zero-LDS 16-row SoA Q4_K FP16 fdot2 GEMV with deterministic split-K,
// multi-matrix DenseWmmaList support, fused LoraEpilogue, and fused LinkTail (part_send).
template <int SPLIT, bool LINKED>
__global__ void __launch_bounds__(32) q4k_soa_fp16_vec1_kernel(
    DenseWmmaList list,
    size_t units,
    const uint32_t* __restrict__ xh,
    const float* __restrict__ xsum,
    float* __restrict__ part_buf,
    uint32_t* __restrict__ tile_done,
    LinkTail tail,
    LoraEpilogue lora) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const unsigned blk_tile = blockIdx.x;
    const unsigned split = blockIdx.y;
    int mi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < list.count && blk_tile >= list.items[i].block_start && blk_tile < list.items[i].block_end) {
            mi = i;
        }
    }
    const DenseWmmaItem it = list.items[mi];
    const size_t local_tile = size_t(blk_tile - it.block_start);
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row = local_tile * Q4K_SOA_TILE_ROWS + size_t(r);

    const size_t u_start = (units * size_t(split)) / size_t(SPLIT);
    const size_t u_end = (units * size_t(split + 1u)) / size_t(SPLIT);

    Q4kSoaSb next_sb, cur_sb;
    q4k_soa_load_sb(next_sb, it.data, local_tile, u_start, units, lane);
    float acc = 0.0f;
    for (size_t u = u_start; u < u_end; ++u) {
        cur_sb = next_sb;
        if (u + 1 < u_end) {
            q4k_soa_load_sb(next_sb, it.data, local_tile, u + 1, units, lane);
        }
        acc = q4k_soa_accum_sb(cur_sb, xh, xsum, u, half, acc);
    }

    float val = acc + __shfl_xor(acc, 16, 32);
    bool emit = true;
    if constexpr (SPLIT > 1) {
        if (half == 0u) {
            part_buf[(size_t(blk_tile) * size_t(SPLIT) + size_t(split)) * 16 + size_t(r)] = val;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        uint32_t prev = 0u;
        if (lane == 0u) {
            prev = __hip_atomic_fetch_add(tile_done + blk_tile, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        prev = __shfl(prev, 0, 32);
        emit = (prev == uint32_t(SPLIT - 1));
        if (emit) {
            if (lane == 0u) {
                tile_done[blk_tile] = 0u;
            }
            if (half == 0u) {
                float sum = 0.0f;
                const float* pbase = part_buf + size_t(blk_tile) * size_t(SPLIT) * 16 + size_t(r);
                #pragma unroll
                for (int s = 0; s < SPLIT; ++s) {
                    sum += pbase[size_t(s) * 16];
                }
                val = sum;
            }
        }
    }

    if (!emit) return;

    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    if (half == 0u && row < it.rows) {
        if (lora.b) {
            if (lora.rank == 1u) {
                val = fmaf(lora.b[row], lora.t[0], val);
            } else {
                for (uint32_t k = 0; k < lora.rank; ++k) {
                    val = fmaf(lora.b[size_t(k) * lora.width + row], lora.t[k], val);
                }
            }
        }
        it.output[row] = val;
    }
    if constexpr (LINKED) {
        // Pack adjacent even/odd rows (row is 16-row aligned) into 8-byte PCIe writes (2x fewer TLPs).
        const float odd_val = __shfl_xor(val, 1, 32);
        if (half == 0u && (r & 1u) == 0u && row + 1 < it.rows) {
            const uint64_t packed = uint64_t(__float_as_uint(val)) | (uint64_t(__float_as_uint(odd_val)) << 32);
            link_send64(peer_slot + row, packed);
        }
        // Only the `gridDim.x` emitting blocks touch peer_slot, cutting tail.state[3] atomic traffic by SPLITx!
        link_tail_blocks(tail, gridDim.x);
    }
#else
    (void)list; (void)units; (void)xh; (void)xsum; (void)part_buf; (void)tile_done; (void)tail; (void)lora;
#endif
}

inline bool launch_q4k_soa_fp16_vec1(
    Device& d,
    const DenseWmmaList& list_in,
    size_t cols,
    const float* input,
    const LinkTail* tail,
    LoraEpilogue lora) {
    if (!d.rdna4 || !d.q8_stage || d.q8_stage_bytes < Q4K_STAGE_PARTS_OFF || !cols || (cols % 256) != 0 || cols > 32768) {
        return false;
    }
    const size_t units = cols / 256;
    const size_t groups = cols / 32;
    DenseWmmaList list = list_in;
    unsigned total_tiles = 0;
    for (int i = 0; i < list.count; ++i) {
        if (!list.items[i].rows || (list.items[i].rows % Q4K_SOA_TILE_ROWS) != 0) return false;
        list.items[i].block_start = total_tiles;
        total_tiles += unsigned(list.items[i].rows / Q4K_SOA_TILE_ROWS);
        list.items[i].block_end = total_tiles;
    }
    if (!total_tiles) return false;

    int slot = 0;
    uint8_t* stage_bytes = reinterpret_cast<uint8_t*>(d.q8_stage);
    if (d.q4k_prepacked_input == input && d.q4k_prepacked_cols == cols && !d.q4k_prepacked_is_q8) {
        slot = d.q4k_prepacked_slot;
        d.q4k_prepacked_input = nullptr;
        d.q4k_prepacked_cols = 0;
        d.q4k_prepacked_is_q8 = false;
    } else {
        slot = 0;
        d.q4k_prepacked_input = nullptr;
        d.q4k_prepacked_cols = 0;
        d.q4k_prepacked_is_q8 = false;
        uint32_t* xh = reinterpret_cast<uint32_t*>(stage_bytes);
        float* xsum = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_XSUM_OFF);
        q4k_pack_fp16_g32_kernel<<<unsigned((groups + 3) / 4), 128, 0, d.stream>>>(input, xh, xsum, groups);
        check(hipGetLastError());
    }
    const uint32_t* xh = reinterpret_cast<const uint32_t*>(stage_bytes + size_t(slot) * Q4K_STAGE_SLOT_BYTES);
    const float* xsum = reinterpret_cast<const float*>(stage_bytes + size_t(slot) * Q4K_STAGE_SLOT_BYTES + Q4K_STAGE_XSUM_OFF);
    float* part_buf = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_PARTS_OFF);
    const size_t part_cap_floats = (d.q8_stage_bytes - Q4K_STAGE_PARTS_OFF) / sizeof(float);

    int split = 1;
    if (d.q4k_tile_done && size_t(total_tiles) <= d.q4k_tile_done_count) {
        if (total_tiles <= 384 && units >= 24 && size_t(total_tiles) * 4 * 16 <= part_cap_floats) {
            split = 4;
        } else if (total_tiles <= 1024 && units >= 8 && size_t(total_tiles) * 2 * 16 <= part_cap_floats) {
            split = 2;
        }
    }

    const LinkTail lt = tail ? *tail : LinkTail{};
    const dim3 grid{total_tiles, unsigned(split)};
    if (split == 4) {
        if (tail) q4k_soa_fp16_vec1_kernel<4, true><<<grid, 32, 0, d.stream>>>(list, units, xh, xsum, part_buf, d.q4k_tile_done, lt, lora);
        else      q4k_soa_fp16_vec1_kernel<4, false><<<grid, 32, 0, d.stream>>>(list, units, xh, xsum, part_buf, d.q4k_tile_done, lt, lora);
    } else if (split == 2) {
        if (tail) q4k_soa_fp16_vec1_kernel<2, true><<<grid, 32, 0, d.stream>>>(list, units, xh, xsum, part_buf, d.q4k_tile_done, lt, lora);
        else      q4k_soa_fp16_vec1_kernel<2, false><<<grid, 32, 0, d.stream>>>(list, units, xh, xsum, part_buf, d.q4k_tile_done, lt, lora);
    } else {
        if (tail) q4k_soa_fp16_vec1_kernel<1, true><<<grid, 32, 0, d.stream>>>(list, units, xh, xsum, part_buf, d.q4k_tile_done, lt, lora);
        else      q4k_soa_fp16_vec1_kernel<1, false><<<grid, 32, 0, d.stream>>>(list, units, xh, xsum, part_buf, d.q4k_tile_done, lt, lora);
    }
    check(hipGetLastError());
    return true;
}

// Fused FFN Gate + Up + SwiGLU for single-token decode (steps == 1) on 16-row SoA Q4_K.
// 2 waves (64 threads) per block = 32 contiguous output rows = 1 exact Fp16Group32 for ffn_down!
// Reads xh_in/xsum_in once for both gate and up, writes hidden_out + pre-packed xh_next/xsum_next,
// and optionally emits deterministic per-block LoRA A partials into tile_lora.
template <int SPLIT, bool HAS_LORA>
__global__ void __launch_bounds__(64) q4k_soa_fused_gate_up_swiglu_vec1_kernel(
    const uint8_t* __restrict__ gate_ptr,
    const uint8_t* __restrict__ up_ptr,
    size_t rows,
    size_t units,
    const uint32_t* __restrict__ xh_in,
    const float* __restrict__ xsum_in,
    float* __restrict__ hidden_out,
    uint32_t* __restrict__ xh_next,
    float* __restrict__ xsum_next,
    float* __restrict__ part_buf,
    uint32_t* __restrict__ tile_done,
    const float* __restrict__ lora_a,
    uint32_t lora_rank,
    float* __restrict__ tile_lora,
    uint32_t* __restrict__ lora_done,
    float* __restrict__ lora_t_out) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const unsigned g_blk = blockIdx.x;
    const unsigned split = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;

    const size_t tile = size_t(g_blk) * 2 + size_t(wave);
    const size_t row = tile * Q4K_SOA_TILE_ROWS + size_t(r);
    const size_t u_start = (units * size_t(split)) / size_t(SPLIT);
    const size_t u_end = (units * size_t(split + 1u)) / size_t(SPLIT);

    // Single live Q4kSoaSb + sched_barrier between gate and up prevents LLVM from overlapping
    // their live ranges (keeps VGPR <= 96 and PRIV == 0 -> full CU wave occupancy).
    Q4kSoaSb sb;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (size_t u = u_start; u < u_end; ++u) {
        q4k_soa_load_sb(sb, gate_ptr, tile, u, units, lane);
        acc_g = q4k_soa_accum_sb(sb, xh_in, xsum_in, u, half, acc_g);
        __builtin_amdgcn_sched_barrier(0);
        q4k_soa_load_sb(sb, up_ptr, tile, u, units, lane);
        acc_u = q4k_soa_accum_sb(sb, xh_in, xsum_in, u, half, acc_u);
        __builtin_amdgcn_sched_barrier(0);
    }

    float gv = acc_g + __shfl_xor(acc_g, 16, 32);
    float uv = acc_u + __shfl_xor(acc_u, 16, 32);

    if constexpr (SPLIT > 1) {
        if (half == 0u) {
            float* pdst = part_buf + (tile * size_t(SPLIT) + size_t(split)) * 32;
            pdst[r] = gv;
            pdst[16 + r] = uv;
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __shared__ uint32_t s_prev;
        if (tid == 0u) {
            s_prev = __hip_atomic_fetch_add(tile_done + g_blk, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (s_prev != uint32_t(SPLIT - 1)) return;
        if (tid == 0u) {
            tile_done[g_blk] = 0u;
        }
        if (half == 0u) {
            float sg = 0.0f;
            float su = 0.0f;
            const float* pbase = part_buf + tile * size_t(SPLIT) * 32;
            #pragma unroll
            for (int s = 0; s < SPLIT; ++s) {
                sg += pbase[size_t(s) * 32 + r];
                su += pbase[size_t(s) * 32 + 16 + r];
            }
            gv = sg;
            uv = su;
        }
    }

    float h = 0.0f;
    float hf = 0.0f;
    if (half == 0u) {
        h = (gv / (1.0f + expf(-gv))) * uv;
        hidden_out[row] = h;
        const __half hh = float_to_half_sat(h);
        reinterpret_cast<__half*>(xh_next)[row] = hh;
        hf = __half2float(hh);
    }
    #pragma unroll
    for (unsigned off = 8; off > 0; off >>= 1) hf += __shfl_xor(hf, off, 32);
    __shared__ float s_sum[2];
    if (lane == 0u) s_sum[wave] = hf;
    __syncthreads();
    if (tid == 0u) {
        xsum_next[g_blk] = s_sum[0] + s_sum[1];
    }

    if constexpr (HAS_LORA) {
        const size_t num_g_blks = rows / 32;
        __shared__ float s_lora[2];
        for (uint32_t k = 0; k < lora_rank; ++k) {
            float lp = (half == 0u) ? (h * lora_a[size_t(k) * rows + row]) : 0.0f;
            #pragma unroll
            for (unsigned off = 8; off > 0; off >>= 1) lp += __shfl_xor(lp, off, 32);
            if (lane == 0u) s_lora[wave] = lp;
            __syncthreads();
            if (tid == 0u) {
                tile_lora[size_t(k) * num_g_blks + size_t(g_blk)] = s_lora[0] + s_lora[1];
            }
            __syncthreads();
        }
        if (lora_done) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __shared__ uint32_t s_lora_last;
            if (tid == 0u) {
                s_lora_last = (__hip_atomic_fetch_add(lora_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                               == uint32_t(num_g_blks - 1)) ? 1u : 0u;
            }
            __syncthreads();
            if (s_lora_last) {
                if (tid == 0u) *lora_done = 0u;
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                for (uint32_t k = 0; k < lora_rank; ++k) {
                    const float* src = tile_lora + size_t(k) * num_g_blks;
                    float s = 0.0f;
                    for (size_t i = tid; i < num_g_blks; i += 64) {
                        s += src[i];
                    }
                    #pragma unroll
                    for (unsigned off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
                    if (lane == 0u) s_lora[wave] = s;
                    __syncthreads();
                    if (tid == 0u) lora_t_out[k] = s_lora[0] + s_lora[1];
                    __syncthreads();
                }
            }
        }
    }
#else
    (void)gate_ptr; (void)up_ptr; (void)rows; (void)units; (void)xh_in; (void)xsum_in;
    (void)hidden_out; (void)xh_next; (void)xsum_next; (void)part_buf; (void)tile_done;
    (void)lora_a; (void)lora_rank; (void)tile_lora; (void)lora_done; (void)lora_t_out;
#endif
}

// Deterministic reduction of tile_lora[rank, num_g_blks] -> lora_t_out[rank].
__global__ void __launch_bounds__(256) q4k_soa_lora_reduce_kernel(
    const float* __restrict__ tile_lora,
    size_t num_g_blks,
    float* __restrict__ lora_t_out) {
    SD_KERNEL_ACQUIRE;
    const uint32_t k = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const float* src = tile_lora + size_t(k) * num_g_blks;
    float sum = 0.0f;
    for (size_t i = tid; i < num_g_blks; i += 256) {
        sum += src[i];
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    __shared__ float ws[8];
    if (lane == 0u) ws[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float total = (lane < 8u) ? ws[lane] : 0.0f;
        #pragma unroll
        for (unsigned off = 4; off > 0; off >>= 1) total += __shfl_xor(total, off, 32);
        if (lane == 0u) lora_t_out[k] = total;
    }
}

inline bool launch_q4k_soa_fused_gate_up_swiglu(
    Device& d,
    const uint8_t* gate_ptr,
    const uint8_t* up_ptr,
    size_t rows,
    size_t cols,
    const float* input,
    float* hidden_out,
    const float* lora_a,
    uint32_t lora_rank,
    float* lora_t_out) {
    if (!d.rdna4 || !d.q8_stage || d.q8_stage_bytes < Q4K_STAGE_PARTS_OFF ||
        !rows || (rows % 32) != 0 || rows > 32768 || !cols || (cols % 256) != 0 || cols > 32768) {
        return false;
    }
    if (!q4k_can_repack_soa(d, gate_ptr, rows, cols) ||
        !q4k_can_repack_soa(d, up_ptr, rows, cols)) {
        return false;
    }
    if (!q4k_maybe_repack_soa(d, gate_ptr, rows, cols) ||
        !q4k_maybe_repack_soa(d, up_ptr, rows, cols)) {
        return false;
    }
    const size_t units = cols / 256;
    const size_t groups_in = cols / 32;
    const size_t num_g_blks = rows / 32;
    const bool has_lora = (lora_a != nullptr && lora_rank > 0u && lora_t_out != nullptr);
    if (has_lora && lora_rank > 64u) {
        return false;
    }

    int in_slot = 0;
    const bool already_packed = (d.q4k_prepacked_input == input && d.q4k_prepacked_cols == cols && !d.q4k_prepacked_is_q8);
    if (already_packed) {
        in_slot = d.q4k_prepacked_slot;
    }
    const int out_slot = in_slot ^ 1;
    uint8_t* stage_bytes = reinterpret_cast<uint8_t*>(d.q8_stage);
    uint32_t* xh_in = reinterpret_cast<uint32_t*>(stage_bytes + size_t(in_slot) * Q4K_STAGE_SLOT_BYTES);
    float* xsum_in = reinterpret_cast<float*>(stage_bytes + size_t(in_slot) * Q4K_STAGE_SLOT_BYTES + Q4K_STAGE_XSUM_OFF);
    uint32_t* xh_next = reinterpret_cast<uint32_t*>(stage_bytes + size_t(out_slot) * Q4K_STAGE_SLOT_BYTES);
    float* xsum_next = reinterpret_cast<float*>(stage_bytes + size_t(out_slot) * Q4K_STAGE_SLOT_BYTES + Q4K_STAGE_XSUM_OFF);
    float* part_buf = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_PARTS_OFF);
    const size_t part_cap_floats = (d.q8_stage_bytes - Q4K_STAGE_PARTS_OFF) / sizeof(float);
    const size_t lora_floats = has_lora ? (size_t(lora_rank) * num_g_blks) : 0;

    int split = 1;
    if (d.q4k_tile_done && num_g_blks <= d.q4k_tile_done_count) {
        const size_t f4 = rows * 2 * 4;
        const size_t f2 = rows * 2 * 2;
        if (num_g_blks <= 384 && units >= 24 && f4 + lora_floats <= part_cap_floats) {
            split = 4;
        } else if (num_g_blks <= 1024 && units >= 8 && f2 + lora_floats <= part_cap_floats) {
            split = 2;
        }
    }
    const size_t part_floats = (split > 1) ? (rows * 2 * size_t(split)) : 0;
    if (part_floats + lora_floats > part_cap_floats) {
        return false;
    }
    float* tile_lora = has_lora ? (part_buf + part_floats) : nullptr;

    if (!already_packed) {
        q4k_pack_fp16_g32_kernel<<<unsigned((groups_in + 3) / 4), 128, 0, d.stream>>>(
            input, xh_in, xsum_in, groups_in);
        check(hipGetLastError());
    }

    const dim3 grid{unsigned(num_g_blks), unsigned(split)};
    if (has_lora) {
        uint32_t* lora_done = (d.q4k_tile_done && num_g_blks < d.q4k_tile_done_count)
            ? (d.q4k_tile_done + num_g_blks) : nullptr;
        if (split == 4) {
            q4k_soa_fused_gate_up_swiglu_vec1_kernel<4, true><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xh_in, xsum_in, hidden_out, xh_next, xsum_next,
                part_buf, d.q4k_tile_done, lora_a, lora_rank, tile_lora, lora_done, lora_t_out);
        } else if (split == 2) {
            q4k_soa_fused_gate_up_swiglu_vec1_kernel<2, true><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xh_in, xsum_in, hidden_out, xh_next, xsum_next,
                part_buf, d.q4k_tile_done, lora_a, lora_rank, tile_lora, lora_done, lora_t_out);
        } else {
            q4k_soa_fused_gate_up_swiglu_vec1_kernel<1, true><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xh_in, xsum_in, hidden_out, xh_next, xsum_next,
                part_buf, d.q4k_tile_done, lora_a, lora_rank, tile_lora, lora_done, lora_t_out);
        }
        check(hipGetLastError());
        if (!lora_done) {
            q4k_soa_lora_reduce_kernel<<<lora_rank, 256, 0, d.stream>>>(tile_lora, num_g_blks, lora_t_out);
            check(hipGetLastError());
        }
    } else {
        if (split == 4) {
            q4k_soa_fused_gate_up_swiglu_vec1_kernel<4, false><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xh_in, xsum_in, hidden_out, xh_next, xsum_next,
                part_buf, d.q4k_tile_done, nullptr, 0u, nullptr, nullptr, nullptr);
        } else if (split == 2) {
            q4k_soa_fused_gate_up_swiglu_vec1_kernel<2, false><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xh_in, xsum_in, hidden_out, xh_next, xsum_next,
                part_buf, d.q4k_tile_done, nullptr, 0u, nullptr, nullptr, nullptr);
        } else {
            q4k_soa_fused_gate_up_swiglu_vec1_kernel<1, false><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xh_in, xsum_in, hidden_out, xh_next, xsum_next,
                part_buf, d.q4k_tile_done, nullptr, 0u, nullptr, nullptr, nullptr);
        }
        check(hipGetLastError());
    }
    // Publish out_slot pre-packed FP16 activations for the immediately following ffn_down projection.
    d.q4k_prepacked_input = hidden_out;
    d.q4k_prepacked_cols = rows;
    d.q4k_prepacked_slot = out_slot;
    d.q4k_prepacked_is_q8 = false;
    return true;
}

// ---- 16-row SoA Q8_0 single-token (n == 1) Split-K sdot4 GEMV + Fused Gate+Up+SwiGLU ----

__global__ void __launch_bounds__(128) q8_muse_pack_q8_g32_kernel(
    const float* __restrict__ input,
    uint32_t* __restrict__ xq_out,
    float* __restrict__ xd_out,
    size_t groups) {
    SD_KERNEL_ACQUIRE;
    const size_t g = size_t(blockIdx.x) * 4 + size_t(threadIdx.x >> 5);
    if (g >= groups) return;
    const unsigned lane = threadIdx.x & 31u;
    const float x = input[g * 32 + size_t(lane)];
    float amax = fabsf(x);
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t b0 = uint32_t(int(rintf(x * inv)) & 255);
    const uint32_t b1 = __shfl_xor(b0, 1, 32);
    const uint32_t b2 = __shfl_xor(b0, 2, 32);
    const uint32_t b3 = __shfl_xor(b1, 2, 32);
    if ((lane & 3u) == 0u) {
        xq_out[g * 8 + size_t(lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (lane == 0u) {
        xd_out[g] = amax / 127.0f;
    }
}

struct Q8SoaUnit {
    uint32_t d_pair;
    uint4 q0;
    uint4 q1;
};

__device__ __forceinline__ void q8_soa_load_unit(
    Q8SoaUnit& dst, const uint8_t* data, size_t tile, size_t u, size_t units, unsigned lane) {
    const uint8_t* tb = data + (tile * units + u) * Q8_SOA_UNIT_BYTES;
    const unsigned r = lane & 15u;
    dst.d_pair = *reinterpret_cast<const uint32_t*>(tb + size_t(r) * 4);
    dst.q0 = *reinterpret_cast<const uint4*>(tb + 64 + size_t(lane) * 16);
    dst.q1 = *reinterpret_cast<const uint4*>(tb + 576 + size_t(lane) * 16);
}

__device__ __forceinline__ float q8_soa_accum_unit(
    const Q8SoaUnit& sb, const uint32_t* xq, const float* xd, size_t u, unsigned half, float acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const float dw = __half2float(__ushort_as_half(uint16_t(half ? (sb.d_pair >> 16) : (sb.d_pair & 0xffffu))));
    const size_t g = 2 * u + size_t(half);
    const uint4* xp = reinterpret_cast<const uint4*>(xq + g * 8);
    const uint4 x0 = xp[0];
    const uint4 x1 = xp[1];
    int dot = __builtin_amdgcn_sudot4(true, int(sb.q0.x), true, int(x0.x), 0, false);
    dot = __builtin_amdgcn_sudot4(true, int(sb.q0.y), true, int(x0.y), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(sb.q0.z), true, int(x0.z), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(sb.q0.w), true, int(x0.w), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(sb.q1.x), true, int(x1.x), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(sb.q1.y), true, int(x1.y), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(sb.q1.z), true, int(x1.z), dot, false);
    dot = __builtin_amdgcn_sudot4(true, int(sb.q1.w), true, int(x1.w), dot, false);
    return fmaf(dw * xd[g], float(dot), acc);
#else
    (void)sb; (void)xq; (void)xd; (void)u; (void)half;
    return acc;
#endif
}

template <int SPLIT, bool LINKED>
__global__ void __launch_bounds__(32) q8_soa_sdot4_vec1_kernel(
    DenseWmmaList list,
    size_t units,
    const uint32_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ part_buf,
    uint32_t* __restrict__ tile_done,
    LinkTail tail,
    LoraEpilogue lora) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const unsigned blk_tile = blockIdx.x;
    const unsigned split = blockIdx.y;
    int mi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < list.count && blk_tile >= list.items[i].block_start && blk_tile < list.items[i].block_end) {
            mi = i;
        }
    }
    const DenseWmmaItem it = list.items[mi];
    const size_t local_tile = size_t(blk_tile - it.block_start);
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row = local_tile * Q8_SOA_TILE_ROWS + size_t(r);

    const size_t u_start = (units * size_t(split)) / size_t(SPLIT);
    const size_t u_end = (units * size_t(split + 1u)) / size_t(SPLIT);

    Q8SoaUnit next_u, cur_u;
    q8_soa_load_unit(next_u, it.data, local_tile, u_start, units, lane);
    float acc = 0.0f;
    for (size_t u = u_start; u < u_end; ++u) {
        cur_u = next_u;
        if (u + 1 < u_end) {
            q8_soa_load_unit(next_u, it.data, local_tile, u + 1, units, lane);
        }
        acc = q8_soa_accum_unit(cur_u, xq, xd, u, half, acc);
    }

    float val = acc + __shfl_xor(acc, 16, 32);
    bool emit = true;
    if constexpr (SPLIT > 1) {
        if (half == 0u) {
            part_buf[(size_t(blk_tile) * size_t(SPLIT) + size_t(split)) * 16 + size_t(r)] = val;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        uint32_t prev = 0u;
        if (lane == 0u) {
            prev = __hip_atomic_fetch_add(tile_done + blk_tile, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        prev = __shfl(prev, 0, 32);
        emit = (prev == uint32_t(SPLIT - 1));
        if (emit) {
            if (lane == 0u) {
                tile_done[blk_tile] = 0u;
            }
            if (half == 0u) {
                float sum = 0.0f;
                const float* pbase = part_buf + size_t(blk_tile) * size_t(SPLIT) * 16 + size_t(r);
                #pragma unroll
                for (int s = 0; s < SPLIT; ++s) {
                    sum += pbase[size_t(s) * 16];
                }
                val = sum;
            }
        }
    }

    if (!emit) return;

    float* peer_slot = LINKED ? link_tail_slot(tail) : nullptr;
    if (half == 0u && row < it.rows) {
        if (lora.b) {
            if (lora.rank == 1u) {
                val = fmaf(lora.b[row], lora.t[0], val);
            } else {
                for (uint32_t k = 0; k < lora.rank; ++k) {
                    val = fmaf(lora.b[size_t(k) * lora.width + row], lora.t[k], val);
                }
            }
        }
        it.output[row] = val;
    }
    if constexpr (LINKED) {
        const float odd_val = __shfl_xor(val, 1, 32);
        if (half == 0u && (r & 1u) == 0u && row + 1 < it.rows) {
            const uint64_t packed = uint64_t(__float_as_uint(val)) | (uint64_t(__float_as_uint(odd_val)) << 32);
            link_send64(peer_slot + row, packed);
        }
        link_tail_blocks(tail, gridDim.x);
    }
#else
    (void)list; (void)units; (void)xq; (void)xd; (void)part_buf; (void)tile_done; (void)tail; (void)lora;
#endif
}

inline bool launch_q8_soa_sdot4_vec1(
    Device& d,
    const DenseWmmaList& list_in,
    size_t cols,
    const float* input,
    const LinkTail* tail,
    LoraEpilogue lora) {
    if (!d.rdna4 || !d.q8_stage || d.q8_stage_bytes < Q4K_STAGE_PARTS_OFF || !cols || (cols % 256) != 0 || cols > 32768) {
        return false;
    }
    const size_t units = cols / 64;
    const size_t groups = cols / 32;
    DenseWmmaList list = list_in;
    unsigned total_tiles = 0;
    for (int i = 0; i < list.count; ++i) {
        if (!list.items[i].rows || (list.items[i].rows % Q8_SOA_TILE_ROWS) != 0) return false;
        list.items[i].block_start = total_tiles;
        total_tiles += unsigned(list.items[i].rows / Q8_SOA_TILE_ROWS);
        list.items[i].block_end = total_tiles;
    }
    if (!total_tiles) return false;

    int slot = 0;
    uint8_t* stage_bytes = reinterpret_cast<uint8_t*>(d.q8_stage);
    if (d.q4k_prepacked_input == input && d.q4k_prepacked_cols == cols && d.q4k_prepacked_is_q8) {
        slot = d.q4k_prepacked_slot;
        d.q4k_prepacked_input = nullptr;
        d.q4k_prepacked_cols = 0;
        d.q4k_prepacked_is_q8 = false;
    } else {
        slot = 0;
        d.q4k_prepacked_input = nullptr;
        d.q4k_prepacked_cols = 0;
        d.q4k_prepacked_is_q8 = false;
        uint32_t* xq = reinterpret_cast<uint32_t*>(stage_bytes);
        float* xd = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_XSUM_OFF);
        q8_muse_pack_q8_g32_kernel<<<unsigned((groups + 3) / 4), 128, 0, d.stream>>>(input, xq, xd, groups);
        check(hipGetLastError());
    }
    const uint32_t* xq = reinterpret_cast<const uint32_t*>(stage_bytes + size_t(slot) * Q4K_STAGE_SLOT_BYTES);
    const float* xd = reinterpret_cast<const float*>(stage_bytes + size_t(slot) * Q4K_STAGE_SLOT_BYTES + Q4K_STAGE_XSUM_OFF);
    float* part_buf = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_PARTS_OFF);
    const size_t part_cap_floats = (d.q8_stage_bytes - Q4K_STAGE_PARTS_OFF) / sizeof(float);

    int split = 1;
    if (d.q4k_tile_done && size_t(total_tiles) <= d.q4k_tile_done_count) {
        if (total_tiles <= 384 && units >= 48 && size_t(total_tiles) * 4 * 16 <= part_cap_floats) {
            split = 4;
        } else if (total_tiles <= 1024 && units >= 16 && size_t(total_tiles) * 2 * 16 <= part_cap_floats) {
            split = 2;
        }
    }

    const LinkTail lt = tail ? *tail : LinkTail{};
    const dim3 grid{total_tiles, unsigned(split)};
    if (split == 4) {
        if (tail) q8_soa_sdot4_vec1_kernel<4, true><<<grid, 32, 0, d.stream>>>(list, units, xq, xd, part_buf, d.q4k_tile_done, lt, lora);
        else      q8_soa_sdot4_vec1_kernel<4, false><<<grid, 32, 0, d.stream>>>(list, units, xq, xd, part_buf, d.q4k_tile_done, lt, lora);
    } else if (split == 2) {
        if (tail) q8_soa_sdot4_vec1_kernel<2, true><<<grid, 32, 0, d.stream>>>(list, units, xq, xd, part_buf, d.q4k_tile_done, lt, lora);
        else      q8_soa_sdot4_vec1_kernel<2, false><<<grid, 32, 0, d.stream>>>(list, units, xq, xd, part_buf, d.q4k_tile_done, lt, lora);
    } else {
        if (tail) q8_soa_sdot4_vec1_kernel<1, true><<<grid, 32, 0, d.stream>>>(list, units, xq, xd, part_buf, d.q4k_tile_done, lt, lora);
        else      q8_soa_sdot4_vec1_kernel<1, false><<<grid, 32, 0, d.stream>>>(list, units, xq, xd, part_buf, d.q4k_tile_done, lt, lora);
    }
    check(hipGetLastError());
    return true;
}

// Fused FFN Gate + Up + SwiGLU for single-token decode (steps == 1) on 16-row SoA Q8_0.
// 2 waves (64 threads) per block = 32 contiguous output rows = 1 exact Q8_1 group for ffn_down!
// Reads xq_in/xd_in once for both gate and up, writes hidden_out + pre-quantized xq_next/xd_next,
// and optionally emits deterministic per-block LoRA A partials into tile_lora.
template <int SPLIT, bool HAS_LORA>
__global__ void __launch_bounds__(64) q8_soa_fused_gate_up_swiglu_vec1_kernel(
    const uint8_t* __restrict__ gate_ptr,
    const uint8_t* __restrict__ up_ptr,
    size_t rows,
    size_t units,
    const uint32_t* __restrict__ xq_in,
    const float* __restrict__ xd_in,
    float* __restrict__ hidden_out,
    uint32_t* __restrict__ xq_next,
    float* __restrict__ xd_next,
    float* __restrict__ part_buf,
    uint32_t* __restrict__ tile_done,
    const float* __restrict__ lora_a,
    uint32_t lora_rank,
    float* __restrict__ tile_lora,
    uint32_t* __restrict__ lora_done,
    float* __restrict__ lora_t_out) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const unsigned g_blk = blockIdx.x;
    const unsigned split = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;

    const size_t tile = size_t(g_blk) * 2 + size_t(wave);
    const size_t row = tile * Q8_SOA_TILE_ROWS + size_t(r);
    const size_t u_start = (units * size_t(split)) / size_t(SPLIT);
    const size_t u_end = (units * size_t(split + 1u)) / size_t(SPLIT);

    Q8SoaUnit sb;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (size_t u = u_start; u < u_end; ++u) {
        q8_soa_load_unit(sb, gate_ptr, tile, u, units, lane);
        acc_g = q8_soa_accum_unit(sb, xq_in, xd_in, u, half, acc_g);
        __builtin_amdgcn_sched_barrier(0);
        q8_soa_load_unit(sb, up_ptr, tile, u, units, lane);
        acc_u = q8_soa_accum_unit(sb, xq_in, xd_in, u, half, acc_u);
        __builtin_amdgcn_sched_barrier(0);
    }

    float gv = acc_g + __shfl_xor(acc_g, 16, 32);
    float uv = acc_u + __shfl_xor(acc_u, 16, 32);

    if constexpr (SPLIT > 1) {
        if (half == 0u) {
            float* pdst = part_buf + (tile * size_t(SPLIT) + size_t(split)) * 32;
            pdst[r] = gv;
            pdst[16 + r] = uv;
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __shared__ uint32_t s_prev;
        if (tid == 0u) {
            s_prev = __hip_atomic_fetch_add(tile_done + g_blk, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (s_prev != uint32_t(SPLIT - 1)) return;
        if (tid == 0u) {
            tile_done[g_blk] = 0u;
        }
        if (half == 0u) {
            float sg = 0.0f;
            float su = 0.0f;
            const float* pbase = part_buf + tile * size_t(SPLIT) * 32;
            #pragma unroll
            for (int s = 0; s < SPLIT; ++s) {
                sg += pbase[size_t(s) * 32 + r];
                su += pbase[size_t(s) * 32 + 16 + r];
            }
            gv = sg;
            uv = su;
        }
    }

    float h = 0.0f;
    float a = 0.0f;
    if (half == 0u) {
        h = (gv / (1.0f + expf(-gv))) * uv;
        hidden_out[row] = h;
        a = fabsf(h);
    }
    #pragma unroll
    for (unsigned off = 8; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor(a, off, 32));
    }
    __shared__ float s_amax[2];
    if (lane == 0u) s_amax[wave] = a;
    __syncthreads();
    const float amax = fmaxf(s_amax[0], s_amax[1]);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t b0 = uint32_t(int(rintf(h * inv)) & 255);
    const uint32_t b1 = __shfl_xor(b0, 1, 32);
    const uint32_t b2 = __shfl_xor(b0, 2, 32);
    const uint32_t b3 = __shfl_xor(b1, 2, 32);
    if (half == 0u && (r & 3u) == 0u) {
        xq_next[size_t(g_blk) * 8 + size_t(wave) * 4 + size_t(r >> 2)] =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (tid == 0u) {
        xd_next[g_blk] = amax / 127.0f;
    }

    if constexpr (HAS_LORA) {
        const size_t num_g_blks = rows / 32;
        __shared__ float s_lora[2];
        for (uint32_t k = 0; k < lora_rank; ++k) {
            float lp = (half == 0u) ? (h * lora_a[size_t(k) * rows + row]) : 0.0f;
            #pragma unroll
            for (unsigned off = 8; off > 0; off >>= 1) lp += __shfl_xor(lp, off, 32);
            if (lane == 0u) s_lora[wave] = lp;
            __syncthreads();
            if (tid == 0u) {
                tile_lora[size_t(k) * num_g_blks + size_t(g_blk)] = s_lora[0] + s_lora[1];
            }
            __syncthreads();
        }
        if (lora_done) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __shared__ uint32_t s_lora_last;
            if (tid == 0u) {
                s_lora_last = (__hip_atomic_fetch_add(lora_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                               == uint32_t(num_g_blks - 1)) ? 1u : 0u;
            }
            __syncthreads();
            if (s_lora_last) {
                if (tid == 0u) *lora_done = 0u;
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                for (uint32_t k = 0; k < lora_rank; ++k) {
                    const float* src = tile_lora + size_t(k) * num_g_blks;
                    float s = 0.0f;
                    for (size_t i = tid; i < num_g_blks; i += 64) {
                        s += src[i];
                    }
                    #pragma unroll
                    for (unsigned off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
                    if (lane == 0u) s_lora[wave] = s;
                    __syncthreads();
                    if (tid == 0u) lora_t_out[k] = s_lora[0] + s_lora[1];
                    __syncthreads();
                }
            }
        }
    }
#else
    (void)gate_ptr; (void)up_ptr; (void)rows; (void)units; (void)xq_in; (void)xd_in;
    (void)hidden_out; (void)xq_next; (void)xd_next; (void)part_buf; (void)tile_done;
    (void)lora_a; (void)lora_rank; (void)tile_lora; (void)lora_done; (void)lora_t_out;
#endif
}

inline bool launch_q8_soa_fused_gate_up_swiglu(
    Device& d,
    const uint8_t* gate_ptr,
    const uint8_t* up_ptr,
    size_t rows,
    size_t cols,
    const float* input,
    float* hidden_out,
    const float* lora_a,
    uint32_t lora_rank,
    float* lora_t_out) {
    if (!d.rdna4 || !d.q8_stage || d.q8_stage_bytes < Q4K_STAGE_PARTS_OFF ||
        !rows || (rows % 32) != 0 || rows > 32768 || !cols || (cols % 256) != 0 || cols > 32768) {
        return false;
    }
    if (!q8_can_repack_soa(d, gate_ptr, rows, cols) ||
        !q8_can_repack_soa(d, up_ptr, rows, cols)) {
        return false;
    }
    if (!q8_maybe_repack_soa(d, gate_ptr, rows, cols) ||
        !q8_maybe_repack_soa(d, up_ptr, rows, cols)) {
        return false;
    }
    const size_t units = cols / 64;
    const size_t groups_in = cols / 32;
    const size_t num_g_blks = rows / 32;
    const bool has_lora = (lora_a != nullptr && lora_rank > 0u && lora_t_out != nullptr);
    if (has_lora && lora_rank > 64u) {
        return false;
    }

    int in_slot = 0;
    const bool already_packed = (d.q4k_prepacked_input == input && d.q4k_prepacked_cols == cols && d.q4k_prepacked_is_q8);
    if (already_packed) {
        in_slot = d.q4k_prepacked_slot;
    }
    const int out_slot = in_slot ^ 1;
    uint8_t* stage_bytes = reinterpret_cast<uint8_t*>(d.q8_stage);
    uint32_t* xq_in = reinterpret_cast<uint32_t*>(stage_bytes + size_t(in_slot) * Q4K_STAGE_SLOT_BYTES);
    float* xd_in = reinterpret_cast<float*>(stage_bytes + size_t(in_slot) * Q4K_STAGE_SLOT_BYTES + Q4K_STAGE_XSUM_OFF);
    uint32_t* xq_next = reinterpret_cast<uint32_t*>(stage_bytes + size_t(out_slot) * Q4K_STAGE_SLOT_BYTES);
    float* xd_next = reinterpret_cast<float*>(stage_bytes + size_t(out_slot) * Q4K_STAGE_SLOT_BYTES + Q4K_STAGE_XSUM_OFF);
    float* part_buf = reinterpret_cast<float*>(stage_bytes + Q4K_STAGE_PARTS_OFF);
    const size_t part_cap_floats = (d.q8_stage_bytes - Q4K_STAGE_PARTS_OFF) / sizeof(float);
    const size_t lora_floats = has_lora ? (size_t(lora_rank) * num_g_blks) : 0;

    int split = 1;
    if (d.q4k_tile_done && num_g_blks <= d.q4k_tile_done_count) {
        const size_t f4 = rows * 2 * 4;
        const size_t f2 = rows * 2 * 2;
        if (num_g_blks <= 384 && units >= 48 && f4 + lora_floats <= part_cap_floats) {
            split = 4;
        } else if (num_g_blks <= 1024 && units >= 16 && f2 + lora_floats <= part_cap_floats) {
            split = 2;
        }
    }
    const size_t part_floats = (split > 1) ? (rows * 2 * size_t(split)) : 0;
    if (part_floats + lora_floats > part_cap_floats) {
        return false;
    }
    float* tile_lora = has_lora ? (part_buf + part_floats) : nullptr;

    if (!already_packed) {
        q8_muse_pack_q8_g32_kernel<<<unsigned((groups_in + 3) / 4), 128, 0, d.stream>>>(
            input, xq_in, xd_in, groups_in);
        check(hipGetLastError());
    }

    const dim3 grid{unsigned(num_g_blks), unsigned(split)};
    if (has_lora) {
        uint32_t* lora_done = (d.q4k_tile_done && num_g_blks < d.q4k_tile_done_count)
            ? (d.q4k_tile_done + num_g_blks) : nullptr;
        if (split == 4) {
            q8_soa_fused_gate_up_swiglu_vec1_kernel<4, true><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xq_in, xd_in, hidden_out, xq_next, xd_next,
                part_buf, d.q4k_tile_done, lora_a, lora_rank, tile_lora, lora_done, lora_t_out);
        } else if (split == 2) {
            q8_soa_fused_gate_up_swiglu_vec1_kernel<2, true><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xq_in, xd_in, hidden_out, xq_next, xd_next,
                part_buf, d.q4k_tile_done, lora_a, lora_rank, tile_lora, lora_done, lora_t_out);
        } else {
            q8_soa_fused_gate_up_swiglu_vec1_kernel<1, true><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xq_in, xd_in, hidden_out, xq_next, xd_next,
                part_buf, d.q4k_tile_done, lora_a, lora_rank, tile_lora, lora_done, lora_t_out);
        }
        check(hipGetLastError());
        if (!lora_done) {
            q4k_soa_lora_reduce_kernel<<<lora_rank, 256, 0, d.stream>>>(tile_lora, num_g_blks, lora_t_out);
            check(hipGetLastError());
        }
    } else {
        if (split == 4) {
            q8_soa_fused_gate_up_swiglu_vec1_kernel<4, false><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xq_in, xd_in, hidden_out, xq_next, xd_next,
                part_buf, d.q4k_tile_done, nullptr, 0u, nullptr, nullptr, nullptr);
        } else if (split == 2) {
            q8_soa_fused_gate_up_swiglu_vec1_kernel<2, false><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xq_in, xd_in, hidden_out, xq_next, xd_next,
                part_buf, d.q4k_tile_done, nullptr, 0u, nullptr, nullptr, nullptr);
        } else {
            q8_soa_fused_gate_up_swiglu_vec1_kernel<1, false><<<grid, 64, 0, d.stream>>>(
                gate_ptr, up_ptr, rows, units, xq_in, xd_in, hidden_out, xq_next, xd_next,
                part_buf, d.q4k_tile_done, nullptr, 0u, nullptr, nullptr, nullptr);
        }
        check(hipGetLastError());
    }
    // Publish out_slot pre-quantized Q8_1 activations for the immediately following ffn_down projection.
    d.q4k_prepacked_input = hidden_out;
    d.q4k_prepacked_cols = rows;
    d.q4k_prepacked_slot = out_slot;
    d.q4k_prepacked_is_q8 = true;
    return true;
}

// ---- 16-row SoA F16 repacking (for Muse-Glimmer DFlash2 promoted BF16->F16 conv_proj weights) ----

__global__ void __launch_bounds__(32) f16_repack_soa_strip_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t units) {
    const size_t blk = size_t(blockIdx.x);
    const size_t t_local = blk / units;
    const size_t u = blk % units;
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row_bytes = units * 128;

    const uint8_t* src_b = src + (t_local * F16_SOA_TILE_ROWS + size_t(r)) * row_bytes + (2 * u + size_t(half)) * 64;
    uint8_t* dst_tb = dst + (t_local * units + u) * F16_SOA_UNIT_BYTES;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<uint4*>(dst_tb + size_t(i) * 512 + size_t(lane) * 16) =
            *reinterpret_cast<const uint4*>(src_b + size_t(i) * 16);
    }
}

inline bool f16_can_repack_soa(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!d.rdna4 || !d.muse_q8_soa || !ptr || !rows || (rows % F16_SOA_TILE_ROWS) != 0 ||
        !cols || (cols % 64) != 0) {
        return false;
    }
    if (f16_is_soa_exact(d, ptr, rows, cols)) {
        return true;
    }
    if (d.op_recording || !d.q8_stage || d.q8_stage_bytes < 256u * 1024u) {
        return false;
    }
    if (d.f16_promoted.find(ptr) == d.f16_promoted.end()) {
        return false;
    }
    const size_t units = cols / 64;
    const size_t num_tiles = rows / F16_SOA_TILE_ROWS;
    const size_t tile_bytes = units * F16_SOA_UNIT_BYTES;
    const size_t total_bytes = num_tiles * tile_bytes;
    if (tile_bytes > d.q8_stage_bytes) {
        return false;
    }
    if (d.host_states.find(const_cast<uint8_t*>(ptr)) != d.host_states.end()) {
        return false;
    }
    const auto alloc = d.allocations.find(const_cast<uint8_t*>(ptr));
    return alloc != d.allocations.end() && alloc->second >= total_bytes;
}

inline bool f16_maybe_repack_soa(Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!f16_can_repack_soa(d, ptr, rows, cols)) {
        return false;
    }
    if (f16_is_soa_exact(d, ptr, rows, cols)) {
        return true;
    }
    const size_t units = cols / 64;
    const size_t num_tiles = rows / F16_SOA_TILE_ROWS;
    const size_t tile_bytes = units * F16_SOA_UNIT_BYTES;
    uint8_t* dst_mut = const_cast<uint8_t*>(ptr);
    uint8_t* tmp = reinterpret_cast<uint8_t*>(d.q8_stage);
    const size_t batch_tiles = std::min(num_tiles, d.q8_stage_bytes / tile_bytes);
    for (size_t t0 = 0; t0 < num_tiles; t0 += batch_tiles) {
        const size_t cnt = std::min(batch_tiles, num_tiles - t0);
        const size_t off = t0 * tile_bytes;
        f16_repack_soa_strip_kernel<<<unsigned(cnt * units), 32, 0, d.stream>>>(
            dst_mut + off, tmp, units);
        check(hipGetLastError());
        check(hipMemcpyAsync(dst_mut + off, tmp, cnt * tile_bytes, hipMemcpyDeviceToDevice, d.stream));
    }
    d.f16_soa.emplace(ptr, Device::Q4kSoaMeta{rows, cols});
    soa_invalidate_graphs(d);
    d.q4k_prepacked_input = nullptr;
    d.q4k_prepacked_cols = 0;
    return true;
}

// ---- Multi-row (2 <= steps <= 16) Pipelined Fused Gate + Up + SwiGLU (+ optional deterministic LoRA A) ----
// Executes the exact same wmma_f32_16x16x16_f16_w32_gfx12 sequence on 16-row SoA Q4_K / Q8_0 weights
// as dense_q_wmma_rdna4_kernel (0-ULP bitwise identical). Stages a full Unit::span (256 cols for Q4_K,
// 64 cols for Q8_0) in double-buffered LDS (1 barrier/superblock instead of 4) and interleaves
// prefetching up[u] behind gate[u] and gate[u+1] behind up[u] using only 2 live Units (PRIV == 0).
template <int kind, int WAVES, bool STEPS_LE8, bool HAS_LORA>
__global__ void __launch_bounds__(32 * WAVES) dense_soa_fused_gate_up_swiglu_wmma_rdna4_kernel(
    const uint8_t* __restrict__ gate_ptr,
    const uint8_t* __restrict__ up_ptr,
    size_t rows,
    size_t cols,
    const float* __restrict__ input,
    size_t steps,
    float* __restrict__ hidden_out,
    const float* __restrict__ lora_a,
    uint32_t lora_rank,
    float* __restrict__ tile_lora,
    uint32_t* __restrict__ lora_done,
    float* __restrict__ lora_t_out) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Unit = DenseUnit<kind>;
    constexpr int SPAN = Unit::span;         // 256 for Q4_K, 64 for Q8_0
    constexpr int N_P = SPAN / 16;           // 16 for Q4_K, 4 for Q8_0
    constexpr int LDS_STRIDE = SPAN + 8;     // 264 for Q4_K, 72 for Q8_0 (16B-aligned)
    constexpr int ROWS_PER_BLOCK = 16 * WAVES;
    constexpr int A_ROWS = STEPS_LE8 ? 8 : 16;
    constexpr int CHUNKS_PER_ROW = SPAN / 8; // 32 for Q4_K, 8 for Q8_0
    constexpr int TOTAL_CHUNKS = A_ROWS * CHUNKS_PER_ROW;
    constexpr int THREADS = 32 * WAVES;
    constexpr int ITERS = (TOTAL_CHUNKS + THREADS - 1) / THREADS;

    const unsigned blk = blockIdx.x;
    const int t = threadIdx.x;
    const int wave = t >> 5;
    const int lane = t & 31;
    const unsigned half = unsigned(lane >> 4);
    const size_t n_row = size_t(blk) * ROWS_PER_BLOCK + size_t(wave) * 16 + size_t(lane & 15);
    const size_t raw_tile = size_t(blk) * WAVES + size_t(wave);
    const size_t num_tiles = (rows + 15) / 16;
    const size_t safe_tile = (raw_tile < num_tiles) ? raw_tile : (num_tiles - 1);

    __shared__ __attribute__((aligned(16))) _Float16 lds_a[2][A_ROWS * LDS_STRIDE];
    auto stage_u = [&](int u, int buf) {
        const size_t u_col = size_t(u) * SPAN;
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int idx = it * THREADS + t;
            if (idx < TOTAL_CHUNKS) {
                const int r = idx / CHUNKS_PER_ROW;
                const int c8 = idx % CHUNKS_PER_ROW;
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (size_t(r) < steps) {
                    const float* src = input + size_t(r) * cols + u_col + size_t(c8) * 8;
                    const float4 f0 = *reinterpret_cast<const float4*>(src);
                    const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                    packed = make_uint4(dw_pack(f0.x, f0.y), dw_pack(f0.z, f0.w),
                                        dw_pack(f1.x, f1.y), dw_pack(f1.z, f1.w));
                }
                *reinterpret_cast<uint4*>(&lds_a[buf][r * LDS_STRIDE + c8 * 8]) = packed;
            }
        }
    };
    auto sync_a = [&]() {
        if constexpr (WAVES == 1) {
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        } else {
            __syncthreads();
        }
    };

    const int total_units = int(cols / SPAN);
    Unit cur_u, next_u;
    cur_u.load_soa(gate_ptr, safe_tile, 0, size_t(total_units), unsigned(lane));
    stage_u(0, 0);
    sync_a();

    moe_float8 sum_g = {};
    moe_float8 sum_u = {};
    for (int u = 0; u < total_units; ++u) {
        const int buf = u & 1;
        // Prefetch up[u] while computing gate[u] (N_P WMMAs hide GDDR6 latency).
        next_u.load_soa(up_ptr, safe_tile, size_t(u), size_t(total_units), unsigned(lane));
        const _Float16* xbase = &lds_a[buf][(lane & 15) * LDS_STRIDE + half * (SPAN / 2)];
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            uint32_t w4[4];
            cur_u.decode(p, w4);
            const moe_half8 b = __builtin_bit_cast(moe_half8, moe_word4{w4[0], w4[1], w4[2], w4[3]});
            const moe_half8 x = (!STEPS_LE8 || (lane & 15) < 8)
                ? *reinterpret_cast<const moe_half8*>(xbase + p * 8)
                : moe_half8{};
            sum_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, b, sum_g);
        }
        // Prefetch gate[u+1] and stage x[u+1] into double buffer while computing up[u].
        if (u + 1 < total_units) {
            cur_u.load_soa(gate_ptr, safe_tile, size_t(u + 1), size_t(total_units), unsigned(lane));
            stage_u(u + 1, buf ^ 1);
        }
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            uint32_t w4[4];
            next_u.decode(p, w4);
            const moe_half8 b = __builtin_bit_cast(moe_half8, moe_word4{w4[0], w4[1], w4[2], w4[3]});
            const moe_half8 x = (!STEPS_LE8 || (lane & 15) < 8)
                ? *reinterpret_cast<const moe_half8*>(xbase + p * 8)
                : moe_half8{};
            sum_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, b, sum_u);
        }
        if (u + 1 < total_units) sync_a();
    }

    const bool row_ok = (n_row < rows) && (!STEPS_LE8 || half == 0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const size_t m_idx = STEPS_LE8 ? size_t(i) : (size_t(half) * 8 + size_t(i));
        if (row_ok && m_idx < steps) {
            const float gv = sum_g[i];
            const float h = (gv / (1.0f + expf(-gv))) * sum_u[i];
            hidden_out[m_idx * rows + n_row] = h;
            sum_g[i] = h;
        } else {
            sum_g[i] = 0.0f;
        }
    }

    if constexpr (HAS_LORA) {
        __shared__ float s_lora[WAVES][16];
        const size_t n_blocks = size_t(gridDim.x);
        for (uint32_t k = 0; k < lora_rank; ++k) {
            const float a_val = (n_row < rows) ? lora_a[size_t(k) * rows + n_row] : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const size_t m_idx = STEPS_LE8 ? size_t(i) : (size_t(half) * 8 + size_t(i));
                float lp = (row_ok && m_idx < steps) ? (sum_g[i] * a_val) : 0.0f;
                #pragma unroll
                for (unsigned off = 8; off > 0; off >>= 1) lp += __shfl_xor(lp, off, 32);
                if ((lane & 15) == 0 && (!STEPS_LE8 || half == 0u) && m_idx < steps) {
                    s_lora[wave][m_idx] = lp;
                }
            }
            __syncthreads();
            if (wave == 0 && size_t(lane) < steps) {
                float bsum = 0.0f;
                #pragma unroll
                for (int w = 0; w < WAVES; ++w) bsum += s_lora[w][lane];
                tile_lora[(size_t(lane) * size_t(lora_rank) + size_t(k)) * n_blocks + size_t(blk)] = bsum;
            }
            __syncthreads();
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __shared__ uint32_t s_last;
        if (t == 0) {
            s_last = (__hip_atomic_fetch_add(lora_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                      == uint32_t(gridDim.x - 1u)) ? 1u : 0u;
        }
        __syncthreads();
        if (s_last) {
            if (t == 0) *lora_done = 0u;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            const size_t total_mk = steps * size_t(lora_rank);
            for (size_t mk = size_t(wave); mk < total_mk; mk += size_t(WAVES)) {
                const float* src = tile_lora + mk * n_blocks;
                float s = 0.0f;
                for (size_t b = size_t(lane); b < n_blocks; b += 32) {
                    s += src[b];
                }
                #pragma unroll
                for (unsigned off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
                if (lane == 0) lora_t_out[mk] = s;
            }
        }
    }
#else
    (void)gate_ptr; (void)up_ptr; (void)rows; (void)cols; (void)input; (void)steps;
    (void)hidden_out; (void)lora_a; (void)lora_rank; (void)tile_lora; (void)lora_done; (void)lora_t_out;
#endif
}

inline bool launch_dense_soa_fused_gate_up_swiglu(
    Device& d,
    int kind,
    const uint8_t* gate_ptr,
    const uint8_t* up_ptr,
    size_t rows,
    size_t cols,
    size_t steps,
    const float* input,
    float* hidden_out,
    const float* lora_a,
    uint32_t lora_rank,
    float* lora_t_out) {
    if (!d.rdna4 || !d.muse_q8_soa || (kind != 12 && kind != 8) ||
        steps < 2 || steps > 12 || !rows || (rows % 16) != 0 || !cols || (cols % 256) != 0) {
        return false;
    }
    if (kind == 12) {
        if (!q4k_can_repack_soa(d, gate_ptr, rows, cols) ||
            !q4k_can_repack_soa(d, up_ptr, rows, cols)) {
            return false;
        }
        if (!q4k_maybe_repack_soa(d, gate_ptr, rows, cols) ||
            !q4k_maybe_repack_soa(d, up_ptr, rows, cols)) {
            return false;
        }
    } else {
        if (!q8_can_repack_soa(d, gate_ptr, rows, cols) ||
            !q8_can_repack_soa(d, up_ptr, rows, cols)) {
            return false;
        }
        if (!q8_maybe_repack_soa(d, gate_ptr, rows, cols) ||
            !q8_maybe_repack_soa(d, up_ptr, rows, cols)) {
            return false;
        }
    }

    const bool steps_le8 = (steps <= 8);
    const int waves = (rows <= 1024) ? 1 : 4;
    const size_t rpb = size_t(16 * waves);
    const unsigned blocks = unsigned((rows + rpb - 1) / rpb);

    const bool has_lora = (lora_a != nullptr && lora_rank > 0u && lora_t_out != nullptr);
    float* tile_lora = nullptr;
    uint32_t* lora_done = nullptr;
    if (has_lora) {
        if (!d.q8_stage || d.q8_stage_bytes < Q4K_STAGE_PARTS_OFF ||
            !d.q4k_tile_done || d.q4k_tile_done_count == 0 || lora_rank > 16u) {
            return false;
        }
        const size_t need_floats = steps * size_t(lora_rank) * size_t(blocks);
        const size_t cap_floats = (d.q8_stage_bytes - Q4K_STAGE_PARTS_OFF) / sizeof(float);
        if (need_floats > cap_floats) {
            return false;
        }
        tile_lora = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d.q8_stage) + Q4K_STAGE_PARTS_OFF);
        lora_done = d.q4k_tile_done + (d.q4k_tile_done_count - 1);
    }

    #define SD_FUSED_GU_LAUNCH(K, W, LE8, LORA) \
        dense_soa_fused_gate_up_swiglu_wmma_rdna4_kernel<K, W, LE8, LORA><<<blocks, 32 * W, 0, d.stream>>>( \
            gate_ptr, up_ptr, rows, cols, input, steps, hidden_out, \
            lora_a, lora_rank, tile_lora, lora_done, lora_t_out)
    #define SD_FUSED_GU_DISPATCH_K(K) \
        if (has_lora) { \
            if (steps_le8) { \
                if (waves == 1) SD_FUSED_GU_LAUNCH(K, 1, true, true); \
                else            SD_FUSED_GU_LAUNCH(K, 4, true, true); \
            } else { \
                if (waves == 1) SD_FUSED_GU_LAUNCH(K, 1, false, true); \
                else            SD_FUSED_GU_LAUNCH(K, 4, false, true); \
            } \
        } else { \
            if (steps_le8) { \
                if (waves == 1) SD_FUSED_GU_LAUNCH(K, 1, true, false); \
                else            SD_FUSED_GU_LAUNCH(K, 4, true, false); \
            } else { \
                if (waves == 1) SD_FUSED_GU_LAUNCH(K, 1, false, false); \
                else            SD_FUSED_GU_LAUNCH(K, 4, false, false); \
            } \
        }

    if (kind == 12) {
        SD_FUSED_GU_DISPATCH_K(12)
    } else {
        SD_FUSED_GU_DISPATCH_K(8)
    }
    #undef SD_FUSED_GU_DISPATCH_K
    #undef SD_FUSED_GU_LAUNCH
    check(hipGetLastError());
    return true;
}

#else

inline bool q4k_maybe_repack_soa(Device&, const uint8_t*, size_t, size_t) { return false; }

#endif
