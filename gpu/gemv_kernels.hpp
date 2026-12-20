#pragma once
template<int V>
__global__ void gemv_fixed(FixedGemv list, const float* input, float* output) {
    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned selected = 0;
    for (unsigned i = 1; i < list.count; ++i) if (list.items[i].first_wave <= wave) selected = i;
    const GemvItem& item = list.items[selected];
    gemv_wave<V>(item.matrix, wave - item.first_wave, item.lanes, input, list.input_stride, output, list.output_stride,
                 list.residual);
}
// Same kernel for one shared format: only that format's registers are allocated.
template<int kind, int V>
__global__ void gemv_fixed_kind(FixedGemv list, const float* input, float* output) { SD_KERNEL_ACQUIRE;
    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned selected = 0;
    for (unsigned i = 1; i < list.count; ++i) if (list.items[i].first_wave <= wave) selected = i;
    const GemvItem& item = list.items[selected];
    gemv_rows<kind, V>(item.matrix, (wave - item.first_wave) * (32 / item.lanes), item.lanes, input, list.input_stride,
                       output, list.output_stride, list.residual);
}
// gemv_fixed_kind of one matrix and one vector whose output is this device's part of a linked sum:
// the rows also go to the other device's inbox, and the last block adds the parts (link_tail; or,
// sending only, raises the other's flag).
template<int kind>
__global__ void gemv_linked_kind(FixedGemv list, const float* input, float* output, LinkTail tail) {
    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const GemvItem& item = list.items[0];
    GemvResidual residual = list.residual;
    residual.peer = link_tail_slot(tail);
    gemv_rows<kind, 1>(item.matrix, wave * (32 / item.lanes), item.lanes, input, list.input_stride, output, list.output_stride,
                       residual);
    link_tail(tail);
}

#if !defined(__HIPCC__)
// A block owns only one matrix, so its waves can share the same activation
// vector even when adjacent matrices have different kinds or input offsets.
// Padding is in waves only; each row keeps its original lanes and reduction.
// Two vectors: the second's activations after the first's.
template<bool compact, int V>
__global__ void gemv_mixed_shared(FixedGemv list, const float* input, float* output) {
    __shared__ __align__(16) float cached[V * 2560];
    const size_t first_wave = size_t(blockIdx.x) * (blockDim.x / 32);
    unsigned selected = 0;
    for (unsigned i = 1; i < list.count; ++i) if (list.items[i].first_wave <= first_wave) selected = i;
    const GemvItem& item = list.items[selected];
    Matrix matrix = item.matrix;
    for (unsigned i = threadIdx.x; i < 2560; i += blockDim.x) {
        #pragma unroll
        for (int v = 0; v < V; ++v) cached[v * 2560 + i] = input[matrix.input_offset + v * list.input_stride + i];
    }
    __syncthreads();
    matrix.input_offset = 0;
    // Eligibility excludes the reference decoder; keeping its code out of this
    // kernel also keeps its register and instruction footprint out of the mix.
    const size_t row = (first_wave - item.first_wave + threadIdx.x / 32) * (32 / item.lanes);
    #define SD_MIXED(format) case format: \
        if constexpr (!compact || format == 12 || format == 23 || format == 30) \
            gemv_rows<format, V>(matrix, row, item.lanes, cached, 2560, output, list.output_stride, list.residual); \
        break;
    switch (matrix.kind) { SD_FAST_FORMATS(SD_MIXED) }
    #undef SD_MIXED
}

// Wide single-token output projections reuse the same F32 input for every row (gemv_output_projection: a Qwen model's
// DeltaNet and attention output projections, up to gemv_shared_cols columns). Cache it once per block without changing lane assignment or sum order.
template<int kind>
__global__ void gemv_decode_shared(Matrix matrix, unsigned lanes, const float* input, float* output,
                                    GemvResidual residual) {
    __shared__ __align__(16) float cached[gemv_shared_cols];
    for (unsigned i = threadIdx.x; i < matrix.cols; i += blockDim.x) cached[i] = input[matrix.input_offset + i];
    __syncthreads();
    matrix.input_offset = 0;
    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    gemv_rows<kind, 1>(matrix, wave * (32 / lanes), lanes, cached, 0, output, 0, residual);
}
#endif

#if defined(__HIPCC__)
// Q3_K/Q6_K use 128-value lane units: padding each unit by four floats keeps
// the eight lanes on distinct LDS banks. Dots and reductions retain their order.
template<int kind>
__global__ void gemv_decode_shared_rdna4(Matrix matrix, unsigned lanes, const float* input, float* output,
                                        GemvResidual residual) {
    constexpr size_t elements=GemvFormat<kind>::elements, units=gemv_shared_cols/elements;
    __shared__ __align__(16) float cached[units*(elements+4)];
    for (unsigned i=threadIdx.x;i<matrix.cols;i+=blockDim.x)
        cached[(i/elements)*(elements+4)+i%elements]=input[matrix.input_offset+i];
    __syncthreads();
    matrix.input_offset=0;
    const size_t wave=size_t(blockIdx.x)*(blockDim.x/32)+threadIdx.x/32;
    gemv_rows<kind,1,4>(matrix,wave*(32/lanes),lanes,cached,0,output,0,residual);
}
#endif

// gemv_fixed_kind (LINKED, one vector: gemv_linked_kind) on the staged input.
#if !defined(__HIPCC__)
// (CUDA) The lanes of a row ask the L2 for the first 128-byte line each of its weights before the block stages the input: the staging leaves
// the memory idle otherwise, some microseconds of a launch of ten to thirty. (More lines a lane, all of a row, were slower: the requests
// fill the queues ahead of the loads the first units wait for.)
__device__ __forceinline__ void gemv_q8_prefetch_row(const Matrix& m, size_t first_row, unsigned lanes) {
    const unsigned lane = threadIdx.x % 32, sub = lane % lanes;
    const size_t row = first_row + lane / lanes;
    if (row < m.rows && size_t(sub) * 128 < m.row_bytes)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(m.data + row * m.row_bytes + size_t(sub) * 128));
}
#endif
template<int kind, int V, bool LINKED>
__global__ void __launch_bounds__(256) gemv_q8_kind(FixedGemv list, const float* input, float* output, LinkTail tail) { SD_KERNEL_ACQUIRE;
#if !defined(__HIPCC__)
    {
        const size_t first = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
        const GemvItem& at = gemv_q8_item(list, first);
        gemv_q8_prefetch_row(at.matrix, (first - at.first_wave) * (32 / at.lanes), at.lanes);
    }
#endif
    const GemvQ8Input in = gemv_q8_stage_list<kind, V>(list, input);
    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const GemvItem& item = gemv_q8_item(list, wave);
    GemvResidual residual = list.residual;
    if (LINKED) residual.peer = link_tail_slot(tail);
    gemv_q8_rows<kind, V, gemv_q8_pad(kind)>(item.matrix, (wave - item.first_wave) * (32 / item.lanes), item.lanes, in, output, list.output_stride,
                                             residual);
    if (LINKED) link_tail(tail);
}

// Quantize V shared input vectors once into L2-resident device staging (PAD = 0, zero LDS) so large cols
// (e.g. 10240/20480/33280) and wide verify passes (V = 2..8) never overflow LDS or lose CU occupancy.
template<int kind, int V>
__global__ void __launch_bounds__(256) gemv_q8_quantize_global(
    const float* input, size_t input_offset, size_t input_stride, size_t cols, uint32_t* stage) {
    const size_t groups = cols / 32;
    const size_t value_words = cols / 4;
    const size_t stride = value_words + groups * (gemv_q8_needs_sum(kind) ? 2 : 1);
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= size_t(V) * groups) return;
    const size_t v = at / groups, group = at % groups;
    uint32_t* values = stage + v * stride;
    float* scales = reinterpret_cast<float*>(values + value_words);
    gemv_q8_group(input + input_offset + v * input_stride + group * 32,
                  values + group * 8,
                  scales + group,
                  gemv_q8_needs_sum(kind) ? scales + groups + group : nullptr);
}

__host__ __device__ constexpr size_t gemv_q8_bytes_per_256(int kind) {
    return kind == 8 ? 272 : kind == 12 ? 144 : kind == 13 ? 176 : kind == 14 ? 210 : 136;
}

// K-tiled LDS consumer over pre-quantized `stage`: keeps LDS tiny (7-12 KiB -> full CU/SM occupancy)
// while moving the 48-instruction/unit `x` reads off the VMEM pipe onto LDS (ds_read_b128) with
// zero redundant float->int8 quantization, optional fused PartLink send, and exact bitwise parity with V = 1.
template<int kind, int V, bool LINKED>
__global__ void __launch_bounds__(256) gemv_q8_global_tiled(
    FixedGemv list, const uint32_t* stage, size_t tile_cols, float* output, LinkTail tail) { SD_KERNEL_ACQUIRE;
    extern __shared__ __align__(16) uint32_t tile_lds[];
    constexpr size_t unit_elems = GemvQ8<kind>::elements;
    constexpr size_t unit_groups = gemv_q8_unit_groups(kind);
    constexpr uint32_t pad = gemv_q8_pad(kind);
    constexpr bool needs_sum = gemv_q8_needs_sum(kind);
    constexpr size_t bytes_256 = gemv_q8_bytes_per_256(kind);

    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const GemvItem& item = gemv_q8_item(list, wave);
    const Matrix& m = item.matrix;
    const unsigned lanes = item.lanes;
    const unsigned lane = threadIdx.x % 32, sub = lane % lanes;
    const size_t first_row = (wave - item.first_wave) * (32 / lanes);
    const size_t row = first_row + lane / lanes;

    const size_t cols = m.cols;
    const size_t units = cols / unit_elems;
    const size_t global_groups = cols / 32;
    const size_t global_vwords = cols / 4;
    const size_t global_stride = global_vwords + global_groups * (needs_sum ? 2 : 1);
    const float* global_xd = reinterpret_cast<const float*>(stage + global_vwords);

    const size_t tile_units = tile_cols / unit_elems;
    const size_t tile_groups = tile_cols / 32;
    const size_t tile_vwords = gemv_q8_value_words(tile_cols, kind);
    const size_t tile_stride = gemv_q8_vector_words(tile_cols, kind);
    float* tile_xd = reinterpret_cast<float*>(tile_lds + tile_vwords);
    const GemvQ8Input tile_in{tile_lds, tile_xd, needs_sum ? tile_xd + tile_groups : nullptr, tile_stride};

    const uint8_t* row_base = row < m.rows ? m.data + row * m.row_bytes : nullptr;
    float sum[V] = {};

    for (size_t u0 = 0; u0 < units; u0 += tile_units) {
        const size_t u_cnt = (units - u0 < tile_units) ? (units - u0) : tile_units;
        const size_t g0 = u0 * unit_groups;
        const size_t g_cnt = u_cnt * unit_groups;
        for (size_t at = threadIdx.x; at < size_t(V) * g_cnt; at += blockDim.x) {
            const size_t v = at / g_cnt;
            const size_t g = at % g_cnt;
            const uint4* src4 = reinterpret_cast<const uint4*>(stage + v * global_stride + (g0 + g) * 8);
            uint4* dst4 = reinterpret_cast<uint4*>(tile_lds + v * tile_stride + gemv_q8_group_word<kind>(g));
            dst4[0] = src4[0];
            dst4[1] = src4[1];
            const float* g_sc = global_xd + v * global_stride;
            float* t_sc = tile_xd + v * tile_stride;
            t_sc[g] = g_sc[g0 + g];
            if constexpr (needs_sum) t_sc[tile_groups + g] = g_sc[global_groups + g0 + g];
        }
        __syncthreads();
        if (row_base) {
            const uint8_t* data_tile = row_base + ((u0 * unit_elems) / 256) * bytes_256;
            for (size_t lu = sub; lu < u_cnt; lu += lanes) {
                float r[V];
                GemvQ8<kind>::template dots<V, pad>(data_tile, lu, tile_in, r);
                #pragma unroll
                for (int v = 0; v < V; ++v) {
#if defined(__HIPCC__)
                    sum[v] += r[v];
#else
                    sum[v] = __fadd_rn(sum[v], r[v]);
#endif
                }
            }
        }
        __syncthreads();
    }

    GemvResidual res = list.residual;
    if constexpr (LINKED) res.peer = link_tail_slot(tail);
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float total = sum[v];
        for (unsigned offset = lanes / 2; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
        if (sub == 0 && row < m.rows) gemv_store(m, row, v, total, output, list.output_stride, res);
    }
    if constexpr (LINKED) link_tail(tail);
}

template<int kind, int V, bool LINKED>
__global__ void __launch_bounds__(256) gemv_q8_global_kind(FixedGemv list, const uint32_t* stage, float* output, LinkTail tail) { SD_KERNEL_ACQUIRE;
    const size_t cols = list.items[0].matrix.cols;
    const size_t groups = cols / 32;
    const size_t value_words = cols / 4;
    const size_t stride = value_words + groups * (gemv_q8_needs_sum(kind) ? 2 : 1);
    const float* xd = reinterpret_cast<const float*>(stage + value_words);
    const GemvQ8Input in{stage, xd, gemv_q8_needs_sum(kind) ? xd + groups : nullptr, stride};
    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const GemvItem& item = gemv_q8_item(list, wave);
    GemvResidual res = list.residual;
    if constexpr (LINKED) res.peer = link_tail_slot(tail);
    gemv_q8_rows<kind, V, 0>(item.matrix, (wave - item.first_wave) * (32 / item.lanes), item.lanes, in, output, list.output_stride, res);
    if constexpr (LINKED) link_tail(tail);
}

// Runtime-V (9 <= vectors <= 16) Q8 quantizer + K-tiled LDS consumer: processes v=0..7 and v=8..15
// through the exact same GemvQ8<kind>::dots<8, pad> arithmetic and reduction order as V=1..8, giving
// 100% bitwise greedy parity across all speculative draft widths (0..15) with 1x weight VRAM traffic.
template<int kind>
__global__ void __launch_bounds__(256) gemv_q8_quantize_global_wide(
    const float* input, size_t input_offset, size_t input_stride, size_t cols, size_t vectors, uint32_t* stage) {
    const size_t groups = cols / 32;
    const size_t value_words = cols / 4;
    const size_t stride = value_words + groups * (gemv_q8_needs_sum(kind) ? 2 : 1);
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= size_t(16) * groups) return;
    const size_t v = at / groups, group = at % groups;
    uint32_t* values = stage + v * stride;
    float* scales = reinterpret_cast<float*>(values + value_words);
    if (v < vectors) {
        gemv_q8_group(input + input_offset + v * input_stride + group * 32,
                      values + group * 8,
                      scales + group,
                      gemv_q8_needs_sum(kind) ? scales + groups + group : nullptr);
    } else {
        uint4* dst4 = reinterpret_cast<uint4*>(values + group * 8);
        dst4[0] = make_uint4(0, 0, 0, 0);
        dst4[1] = make_uint4(0, 0, 0, 0);
        scales[group] = 0.0f;
        if (gemv_q8_needs_sum(kind)) scales[groups + group] = 0.0f;
    }
}

template<int kind, bool LINKED>
__global__ void __launch_bounds__(256) gemv_q8_global_tiled_wide(
    FixedGemv list, const uint32_t* stage, size_t tile_cols, size_t vectors, float* output, LinkTail tail) { SD_KERNEL_ACQUIRE;
    extern __shared__ __align__(16) uint32_t tile_lds[];
    constexpr size_t unit_elems = GemvQ8<kind>::elements;
    constexpr size_t unit_groups = gemv_q8_unit_groups(kind);
    constexpr uint32_t pad = gemv_q8_pad(kind);
    constexpr bool needs_sum = gemv_q8_needs_sum(kind);
    constexpr size_t bytes_256 = gemv_q8_bytes_per_256(kind);

    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const GemvItem& item = gemv_q8_item(list, wave);
    const Matrix& m = item.matrix;
    const unsigned lanes = item.lanes;
    const unsigned lane = threadIdx.x % 32, sub = lane % lanes;
    const size_t first_row = (wave - item.first_wave) * (32 / lanes);
    const size_t row = first_row + lane / lanes;

    const size_t cols = m.cols;
    const size_t units = cols / unit_elems;
    const size_t global_groups = cols / 32;
    const size_t global_vwords = cols / 4;
    const size_t global_stride = global_vwords + global_groups * (needs_sum ? 2 : 1);
    const float* global_xd = reinterpret_cast<const float*>(stage + global_vwords);

    const size_t tile_units = tile_cols / unit_elems;
    const size_t tile_groups = tile_cols / 32;
    const size_t tile_vwords = gemv_q8_value_words(tile_cols, kind);
    const size_t tile_stride = gemv_q8_vector_words(tile_cols, kind);
    float* tile_xd = reinterpret_cast<float*>(tile_lds + tile_vwords);
    const GemvQ8Input tile_lo{tile_lds, tile_xd, needs_sum ? tile_xd + tile_groups : nullptr, tile_stride};
    const GemvQ8Input tile_hi{tile_lds + 8 * tile_stride, tile_xd + 8 * tile_stride,
                              needs_sum ? tile_xd + 8 * tile_stride + tile_groups : nullptr, tile_stride};

    const uint8_t* row_base = row < m.rows ? m.data + row * m.row_bytes : nullptr;
    float sum[16] = {};

    for (size_t u0 = 0; u0 < units; u0 += tile_units) {
        const size_t u_cnt = (units - u0 < tile_units) ? (units - u0) : tile_units;
        const size_t g0 = u0 * unit_groups;
        const size_t g_cnt = u_cnt * unit_groups;
        for (size_t at = threadIdx.x; at < 16 * g_cnt; at += blockDim.x) {
            const size_t v = at / g_cnt;
            const size_t g = at % g_cnt;
            uint4* dst4 = reinterpret_cast<uint4*>(tile_lds + v * tile_stride + gemv_q8_group_word<kind>(g));
            float* t_sc = tile_xd + v * tile_stride;
            if (v < vectors) {
                const uint4* src4 = reinterpret_cast<const uint4*>(stage + v * global_stride + (g0 + g) * 8);
                dst4[0] = src4[0];
                dst4[1] = src4[1];
                const float* g_sc = global_xd + v * global_stride;
                t_sc[g] = g_sc[g0 + g];
                if constexpr (needs_sum) t_sc[tile_groups + g] = g_sc[global_groups + g0 + g];
            } else {
                dst4[0] = make_uint4(0, 0, 0, 0);
                dst4[1] = make_uint4(0, 0, 0, 0);
                t_sc[g] = 0.0f;
                if constexpr (needs_sum) t_sc[tile_groups + g] = 0.0f;
            }
        }
        __syncthreads();
        if (row_base) {
            const uint8_t* data_tile = row_base + ((u0 * unit_elems) / 256) * bytes_256;
            for (size_t lu = sub; lu < u_cnt; lu += lanes) {
                float r0[8], r1[8];
                GemvQ8<kind>::template dots<8, pad>(data_tile, lu, tile_lo, r0);
                GemvQ8<kind>::template dots<8, pad>(data_tile, lu, tile_hi, r1);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
#if defined(__HIPCC__)
                    sum[v] += r0[v];
#else
                    sum[v] = __fadd_rn(sum[v], r0[v]);
#endif
                }
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
#if defined(__HIPCC__)
                    sum[8 + v] += r1[v];
#else
                    sum[8 + v] = __fadd_rn(sum[8 + v], r1[v]);
#endif
                }
            }
        }
        __syncthreads();
    }

    GemvResidual res = list.residual;
    if constexpr (LINKED) res.peer = link_tail_slot(tail);
    #pragma unroll
    for (int v = 0; v < 16; ++v) {
        if (size_t(v) >= vectors) break;
        float total = sum[v];
        for (unsigned offset = lanes / 2; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
        if (sub == 0 && row < m.rows) gemv_store(m, row, v, total, output, list.output_stride, res);
    }
    if constexpr (LINKED) link_tail(tail);
}

template<int kind, bool LINKED>
__global__ void __launch_bounds__(256) gemv_q8_global_kind_wide(
    FixedGemv list, const uint32_t* stage, size_t vectors, float* output, LinkTail tail) { SD_KERNEL_ACQUIRE;
    const size_t cols = list.items[0].matrix.cols;
    const size_t groups = cols / 32;
    const size_t value_words = cols / 4;
    const size_t stride = value_words + groups * (gemv_q8_needs_sum(kind) ? 2 : 1);
    const float* xd = reinterpret_cast<const float*>(stage + value_words);
    const GemvQ8Input in_lo{stage, xd, gemv_q8_needs_sum(kind) ? xd + groups : nullptr, stride};
    const GemvQ8Input in_hi{stage + 8 * stride, xd + 8 * stride,
                            gemv_q8_needs_sum(kind) ? xd + 8 * stride + groups : nullptr, stride};
    const size_t wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const GemvItem& item = gemv_q8_item(list, wave);
    const Matrix& m = item.matrix;
    const unsigned lanes = item.lanes;
    const unsigned lane = threadIdx.x % 32, sub = lane % lanes;
    const size_t row = (wave - item.first_wave) * (32 / lanes) + lane / lanes;
    const size_t units = cols / GemvQ8<kind>::elements;
    const uint8_t* row_base = row < m.rows ? m.data + row * m.row_bytes : nullptr;
    float sum[16] = {};
    if (row_base) {
        for (size_t u = sub; u < units; u += lanes) {
            float r0[8], r1[8];
            GemvQ8<kind>::template dots<8, 0>(row_base, u, in_lo, r0);
            GemvQ8<kind>::template dots<8, 0>(row_base, u, in_hi, r1);
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
#if defined(__HIPCC__)
                sum[v] += r0[v];
#else
                sum[v] = __fadd_rn(sum[v], r0[v]);
#endif
            }
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
#if defined(__HIPCC__)
                sum[8 + v] += r1[v];
#else
                sum[8 + v] = __fadd_rn(sum[8 + v], r1[v]);
#endif
            }
        }
    }
    GemvResidual res = list.residual;
    if constexpr (LINKED) res.peer = link_tail_slot(tail);
    #pragma unroll
    for (int v = 0; v < 16; ++v) {
        if (size_t(v) >= vectors) break;
        float total = sum[v];
        for (unsigned offset = lanes / 2; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
        if (sub == 0 && row < m.rows) gemv_store(m, row, v, total, output, list.output_stride, res);
    }
    if constexpr (LINKED) link_tail(tail);
}
#if defined(__HIPCC__)
// (DeepSeek-V4.1's q_b rows: HIP only)
// The 32-lane butterfly sums of gemv_q8_rows (total += __shfl_xor(total, offset, 32), offsets 16, 8, 4, 2, 1) of four rows' partial sums at
// once, 6 exchanges where four rows one after another take 20. After the offset-16 step a row's sums are the same in lanes l and l ^ 16, and after
// the offset-8 step in l and l ^ 8: so the step of two rows is one exchange (lanes with the bit set send the row the others keep, the others the
// row they do not), their sums in the lanes the bit picks, and the last three steps run on the four rows at once. Every lane adds the same two
// values it would in the row's own butterfly (an addition commutes), so the sums are the same. The rows' totals: row 0 in lane 0, row 1 in lane 16,
// row 2 in lane 8, row 3 in lane 24.
__device__ __forceinline__ float gemv_reduce4(float p0, float p1, float p2, float p3) {
    const unsigned lane = threadIdx.x % 32;
    const bool upper = lane & 16, middle = lane & 8;
    const float ab = (upper ? p1 : p0) + __shfl_xor(upper ? p0 : p1, 16, 32);
    const float cd = (upper ? p3 : p2) + __shfl_xor(upper ? p2 : p3, 16, 32);
    float q = (middle ? cd : ab) + __shfl_xor(middle ? ab : cd, 8, 32);
    q += __shfl_xor(q, 4, 32);
    q += __shfl_xor(q, 2, 32);
    q += __shfl_xor(q, 1, 32);
    return q;
}
// gemv_q8_kind of a Q5_K list whose rows take a wave each and a unit a lane at most (gemv_q8_lanes: 32 lanes over 16 to 31 units; DeepSeek-V4.1's
// q_b, 20), ROWS consecutive waves' rows to a wave, ROWS a multiple of four. Past its weights (14 MB: 28 us) a q_b row cost the LDS pipe, per vector
// 4 reads of the lane's unit of the staged activations and 5 exchanges of the butterfly: 4 vectors took 59 us. Here the lane keeps its unit's
// activations in registers for every row it meets, the next row's unit is loaded while this one is summed (the first, while the block stages),
// and four rows' butterflies are one (gemv_reduce4): 33 us. Every row's sum is gemv_q8_rows': its unit's dot added to zero in the lane, the
// lanes' sums butterflied.
template<int V, int ROWS>
__global__ void __launch_bounds__(256) gemv_q8_rows_wave(FixedGemv list, const float* input, float* output) { SD_KERNEL_ACQUIRE;
    using Q5 = GemvQ8<13>;
    const GemvItem& last = list.items[list.count - 1];
    const size_t waves = last.first_wave + last.matrix.rows;
    const size_t first = (size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * ROWS;
    const unsigned sub = threadIdx.x % 32;
    const size_t units = list.items[0].matrix.cols / Q5::elements;
    const auto fetch = [&](size_t wave) {
        Q5::Unit unit{};
        if (wave < waves && sub < units) {
            const GemvItem& item = gemv_q8_item(list, wave);
            const size_t row = wave - item.first_wave;
            if (row < item.matrix.rows) unit = Q5::load(item.matrix.data + row * item.matrix.row_bytes, sub);
        }
        return unit;
    };
    Q5::Unit current = fetch(first);
    const GemvQ8Input in = gemv_q8_stage_list<13, V>(list, input);
    Q5::Held<V> held{};
    if (sub < units) held.template take<gemv_q8_pad(13)>(in, sub);
    #pragma unroll 1
    for (int k = 0; k < ROWS && first + k < waves; k += 4) {
        float part[V][4] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const size_t wave = first + k + j;
            const Q5::Unit next = fetch(wave + 1);
            if (wave < waves && sub < units) {
                const GemvItem& item = gemv_q8_item(list, wave);
                if (wave - item.first_wave < item.matrix.rows) {
                    float r[V];
                    Q5::dots<V>(current, sub, held, r);
                    #pragma unroll
                    for (int v = 0; v < V; ++v) part[v][j] += r[v];
                }
            }
            current = next;
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float total = gemv_reduce4(part[v][0], part[v][1], part[v][2], part[v][3]);
            if (sub % 8 == 0) {
                const size_t wave = first + k + (sub & 16 ? 1 : 0) + (sub & 8 ? 2 : 0);
                if (wave < waves) {
                    const GemvItem& item = gemv_q8_item(list, wave);
                    const size_t row = wave - item.first_wave;
                    if (row < item.matrix.rows) gemv_store(item.matrix, row, v, total, output, list.output_stride, list.residual);
                }
            }
        }
    }
}
#endif

// A list of the wide kinds and BF16 (Device::q8_wide: Qwen3.8's projections, a layer's qkv, gate, beta and alpha in one launch; a
// matrix once a token, hc_project's): every block owns one matrix (its waves padded to the block) and stages that matrix's input of
// the V vectors, end to end; a wide kind's rows run on it as gemv_q8_kind's, a BF16 row on the F32 input as gemv_fixed_kind's. A
// row's sum is the same whatever shares its launch, so one token's decode and a verification's rows agree.
template<int V>
__global__ void __launch_bounds__(256) gemv_q8_mixed(FixedGemv list, const float* input, float* output) { SD_KERNEL_ACQUIRE;
    extern __shared__ __align__(16) uint32_t gemv_lds[];
    const size_t first_wave = size_t(blockIdx.x) * (blockDim.x / 32);
    const GemvItem& item = gemv_q8_item(list, first_wave);
    const int kind = item.matrix.kind;
#if !defined(__HIPCC__)
    if (kind != 30) gemv_q8_prefetch_row(item.matrix, (first_wave - item.first_wave + threadIdx.x / 32) * (32 / item.lanes), item.lanes);
#endif
    const size_t cols = item.matrix.cols, groups = cols / 32, stride = gemv_q8_vector_words(cols, kind);
    float* xd = reinterpret_cast<float*>(gemv_lds + gemv_q8_value_words(cols, kind));
    const bool need_sum = gemv_q8_needs_sum(kind);
    if (kind != 30) {
#if defined(__HIPCC__)
        for (size_t at = threadIdx.x; at < V * groups; at += blockDim.x) {
            const size_t v = at / groups, group = at % groups;
            const float* from = input + item.matrix.input_offset + v * list.input_stride;
            gemv_q8_group(from + group * 32, gemv_lds + v * stride + gemv_q8_group_word_of(kind, group), xd + v * stride + group,
                          need_sum ? xd + v * stride + groups + group : nullptr);
        }
#else
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float* from = input + item.matrix.input_offset + v * list.input_stride;
            for (size_t group = threadIdx.x; group < groups; group += blockDim.x)
                gemv_q8_group(from + group * 32, gemv_lds + v * stride + gemv_q8_group_word_of(kind, group), xd + v * stride + group,
                              need_sum ? xd + v * stride + groups + group : nullptr);
        }
#endif
    }
    __syncthreads();
    Matrix matrix = item.matrix;
    const GemvQ8Input in{gemv_lds, xd, need_sum ? xd + groups : nullptr, stride};
    const size_t row = (first_wave - item.first_wave + threadIdx.x / 32) * (32 / item.lanes);
    #define SD_Q8_MIXED(format) case format: \
        matrix.input_offset = 0; \
        gemv_q8_rows<format, V, gemv_q8_pad(format)>(matrix, row, item.lanes, in, output, list.output_stride, list.residual); break;
    switch (matrix.kind) {
        SD_Q8_MIXED(8) SD_Q8_MIXED(12) SD_Q8_MIXED(13) SD_Q8_MIXED(14) SD_Q8_MIXED(23)
        case 30: gemv_rows<30, V>(matrix, row, item.lanes, input, list.input_stride, output, list.output_stride, list.residual); break;
    }
    #undef SD_Q8_MIXED
}

// ---- The launches (declared in gemv_common.hpp) ----
template<int V> void launch_gemv_fixed(unsigned blocks, unsigned threads, hipStream_t stream, const FixedGemv& list, const float* input, float* output) {
    gemv_fixed<V><<<blocks, threads, 0, stream>>>(list, input, output);
}
template<int kind, int V> void launch_gemv_fixed_kind(unsigned blocks, unsigned threads, hipStream_t stream, const FixedGemv& list, const float* input, float* output) {
    gemv_fixed_kind<kind, V><<<blocks, threads, 0, stream>>>(list, input, output);
}
template<int kind> void launch_gemv_linked_kind(unsigned blocks, hipStream_t stream, const FixedGemv& list, const float* input, float* output, const LinkTail& tail) {
    gemv_linked_kind<kind><<<blocks, 256, 0, stream>>>(list, input, output, tail);
}
template<int kind, int V, bool LINKED> void launch_gemv_q8_kind(unsigned blocks, size_t lds, hipStream_t stream, const FixedGemv& list, const float* input, float* output, const LinkTail& tail) {
    gemv_q8_kind<kind, V, LINKED><<<blocks, 256, lds, stream>>>(list, input, output, tail);
}
template<int kind, int V> void launch_gemv_q8_global_kind(unsigned blocks, hipStream_t stream, const FixedGemv& list, const float* input, uint32_t* stage, float* output, const LinkTail* tail) {
    const Matrix& first = list.items[0].matrix;
    const size_t total = size_t(V) * (first.cols / 32);
    const unsigned qblocks = unsigned((total + 255) / 256);
    gemv_q8_quantize_global<kind, V><<<qblocks, 256, 0, stream>>>(input, first.input_offset, list.input_stride, first.cols, stage);
    unsigned max_lanes = 1;
    for (unsigned i = 0; i < list.count; ++i) {
        if (list.items[i].lanes > max_lanes) max_lanes = list.items[i].lanes;
    }
    const size_t min_tile = size_t(max_lanes) * GemvQ8<kind>::elements;
    size_t tile_cols = 1024;
    while (tile_cols < min_tile) tile_cols *= 2;
    const size_t tile_lds = size_t(V) * gemv_q8_vector_words(tile_cols, kind) * 4;
    const LinkTail lt = tail ? *tail : LinkTail{};
    if (tile_cols % 256 == 0 && tile_lds <= 24576) {
        if (tail) gemv_q8_global_tiled<kind, V, true><<<blocks, 256, tile_lds, stream>>>(list, stage, tile_cols, output, lt);
        else gemv_q8_global_tiled<kind, V, false><<<blocks, 256, tile_lds, stream>>>(list, stage, tile_cols, output, lt);
    } else {
        if (tail) gemv_q8_global_kind<kind, V, true><<<blocks, 256, 0, stream>>>(list, stage, output, lt);
        else gemv_q8_global_kind<kind, V, false><<<blocks, 256, 0, stream>>>(list, stage, output, lt);
    }
}
template<int kind> void launch_gemv_q8_global_wide(unsigned blocks, hipStream_t stream, const FixedGemv& list, const float* input, size_t vectors, uint32_t* stage, float* output, const LinkTail* tail) {
    const Matrix& first = list.items[0].matrix;
    const size_t total = size_t(16) * (first.cols / 32);
    const unsigned qblocks = unsigned((total + 255) / 256);
    gemv_q8_quantize_global_wide<kind><<<qblocks, 256, 0, stream>>>(input, first.input_offset, list.input_stride, first.cols, vectors, stage);
    unsigned max_lanes = 1;
    for (unsigned i = 0; i < list.count; ++i) {
        if (list.items[i].lanes > max_lanes) max_lanes = list.items[i].lanes;
    }
    const size_t min_tile = size_t(max_lanes) * GemvQ8<kind>::elements;
    size_t tile_cols = 1024;
    while (tile_cols < min_tile) tile_cols *= 2;
    const size_t tile_lds = size_t(16) * gemv_q8_vector_words(tile_cols, kind) * 4;
    const LinkTail lt = tail ? *tail : LinkTail{};
    if (tile_cols % 256 == 0 && tile_lds <= 32768) {
        if (tail) gemv_q8_global_tiled_wide<kind, true><<<blocks, 256, tile_lds, stream>>>(list, stage, tile_cols, vectors, output, lt);
        else gemv_q8_global_tiled_wide<kind, false><<<blocks, 256, tile_lds, stream>>>(list, stage, tile_cols, vectors, output, lt);
    } else {
        if (tail) gemv_q8_global_kind_wide<kind, true><<<blocks, 256, 0, stream>>>(list, stage, vectors, output, lt);
        else gemv_q8_global_kind_wide<kind, false><<<blocks, 256, 0, stream>>>(list, stage, vectors, output, lt);
    }
}
template<int V> void launch_gemv_q8_mixed(unsigned blocks, size_t lds, hipStream_t stream, const FixedGemv& list, const float* input, float* output) {
    gemv_q8_mixed<V><<<blocks, 256, lds, stream>>>(list, input, output);
}
#if !defined(__HIPCC__)
template<bool compact, int V> void launch_gemv_mixed_shared(unsigned blocks, hipStream_t stream, const FixedGemv& list, const float* input, float* output) {
    gemv_mixed_shared<compact, V><<<blocks, 128, 0, stream>>>(list, input, output);
}
template<int kind> void launch_gemv_decode_shared(unsigned blocks, hipStream_t stream, const Matrix& matrix, unsigned lanes, const float* input, float* output, const GemvResidual& residual) {
    gemv_decode_shared<kind><<<blocks, 128, 0, stream>>>(matrix, lanes, input, output, residual);
}
#else
template<int V, int ROWS> void launch_gemv_q8_rows_wave(unsigned blocks, size_t lds, hipStream_t stream, const FixedGemv& list, const float* input, float* output) {
    gemv_q8_rows_wave<V, ROWS><<<blocks, 256, lds, stream>>>(list, input, output);
}
template<int kind> void launch_gemv_decode_shared_rdna4(unsigned blocks, hipStream_t stream, const Matrix& matrix, unsigned lanes, const float* input, float* output, const GemvResidual& residual) {
    gemv_decode_shared_rdna4<kind><<<blocks, 256, 0, stream>>>(matrix, lanes, input, output, residual);
}
#endif
