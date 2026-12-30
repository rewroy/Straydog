// Single-token HyperConnection in two dispatches. Stage one splits the down and
// injection projections by residual stream, so each block owns its stream's RMS;
// stage two rebuilds the activated low-rank vector and finishes all four
// streams per output column. Arithmetic stays F32 with the same equations.

// A Q8_0 unit's eight bytes, two-byte aligned in its block.
#if defined(__HIPCC__)
typedef uint32_t hc_word2 __attribute__((ext_vector_type(2)));
typedef hc_word2 hc_word2_u __attribute__((aligned(2)));
__device__ __forceinline__ hc_word2 hc_load_word2(const uint8_t* at) { return *reinterpret_cast<const hc_word2_u*>(at); }
#else
// (nvcc has no vector types, and PTX loads are naturally aligned: four loads of a pair each)
struct hc_word2 {
    uint32_t words[2];
    __device__ __forceinline__ uint32_t operator[](int i) const { return words[i]; }
};
__device__ __forceinline__ hc_word2 hc_load_word2(const uint8_t* at) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(at);
    return {{uint32_t(q[0]) | uint32_t(q[1]) << 16, uint32_t(q[2]) | uint32_t(q[3]) << 16}};
}
#endif
// A Q8_0 unit's eight values from its block's scale and its eight bytes.
__device__ __forceinline__ void hc_q8_unit(uint16_t scale, hc_word2 q, float (&w)[8]) {
    const float d = gemv_half(scale);
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = d * float(int8_t(uint8_t(q[i / 4] >> (8 * (i % 4)))));
}
// A Q8_0 unit's bytes as read, decoded by hc_q8_unit when used (hc_load8<8>'s).
struct HcRaw8 { uint16_t scale; hc_word2 quants; };
__device__ __forceinline__ HcRaw8 hc_raw8(const uint8_t* row, size_t unit) {
    const uint8_t* block = row + (unit / 4) * 34;
    return {*reinterpret_cast<const uint16_t*>(block), hc_load_word2(block + 2 + (unit % 4) * 8)};
}
template<int kind>
__device__ __forceinline__ void hc_load8(const uint8_t* row, size_t unit, float (&w)[8]) {
    if constexpr (kind == 8) {
        // Q8_0 (the weights quantized at load): a unit is a quarter of a 34-byte block, its scale the block's; its eight
        // bytes in one two-byte-aligned load (four loads of a pair each were a HyperConnection's issue limit)
        const uint8_t* block = row + (unit / 4) * 34;
        hc_q8_unit(*reinterpret_cast<const uint16_t*>(block), hc_load_word2(block + 2 + (unit % 4) * 8), w);
    } else if (kind == 0) {
        const float4 a = reinterpret_cast<const float4*>(row)[2 * unit], b = reinterpret_cast<const float4*>(row)[2 * unit + 1];
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    } else {
        const uint4 v = reinterpret_cast<const uint4*>(row)[unit];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (kind == 30) { w[2 * i] = __uint_as_float(words[i] << 16); w[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u); }
            else { w[2 * i] = gemv_half(words[i]); w[2 * i + 1] = gemv_half(words[i] >> 16); }
        }
    }
}

// V tokens share each weight read: token v reads x + v * 4 * hidden and keeps its partial sums at scratch + v * hc_decode_scratch<M>,
// with the one-token arithmetic: each stream's hc_rank + 4 sums (the down rows, then the injection's), then the four streams' scales.
template<class M> constexpr size_t hc_decode_stride = M::hc_rank + 4;
template<class M> constexpr size_t hc_decode_scratch = 4 * hc_decode_stride<M> + 4;
static_assert(hc_decode_scratch<Qwen38> == 4 * 324 + 4, "Qwen3.8's HyperConnection decode scratch");
// One or two tokens: a block of 24 rows (768 threads, a row a wave) and one stream, the stream's x * norm of the V tokens
// staged in LDS once: the same products, sums and scale as hc_decode_partial_pairs'. Two blocks share a WGP, so all 56 of a
// launch run at once (32-row blocks of 1024 threads, one a WGP, took two rounds for 44).
constexpr unsigned hc_partial_rows = 24;
template<class M, int down_kind, int inject_kind, int V>
__global__ void __launch_bounds__(hc_partial_rows * 32) hc_decode_partial(Matrix down, Matrix inject, bool has_inject, const float* x,
                                                          const float* norm, float* partial, float* inverse) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, units = H / 8, stride = hc_decode_stride<M>;
    const size_t stream = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float reduce[V][8];
    __shared__ __align__(16) float scaled[V][H];
    const float* ns = norm + stream * H;
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const float* xs = x + v * 4 * H + stream * H;
        for (size_t c = threadIdx.x * 4; c < H; c += 4 * hc_partial_rows * 32) {
            const float4 a = gemv_load4(xs + c), p = gemv_load4(ns + c);
            *reinterpret_cast<float4*>(&scaled[v][c]) = make_float4(a.x * p.x, a.y * p.y, a.z * p.z, a.w * p.w);
        }
        // (the first eight waves take the mean squares as 256 threads did)
        if (threadIdx.x < 256) {
            float squares = 0;
            for (size_t c = threadIdx.x * 4; c < H; c += 1024) {
                const float4 value = gemv_load4(xs + c);
                squares += (value.x * value.x + value.y * value.y) + (value.z * value.z + value.w * value.w);
            }
            for (unsigned offset = 16; offset; offset /= 2) squares += __shfl_xor(squares, offset, 32);
            if (lane == 0) reduce[v][wave] = squares;
        }
    }
    __syncthreads();
    float scale[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float total = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += reduce[v][i];
        scale[v] = 1.0f / sqrtf(total / float(H) + 1e-6f);
        if (blockIdx.x == 0 && threadIdx.x == 0) inverse[v * hc_decode_scratch<M> + stream] = scale[v];
    }
    const size_t row = size_t(blockIdx.x) * hc_partial_rows + wave, rows = R + (has_inject ? 4 : 0);
    if (row >= rows) return;
    const bool injection = row >= R;
    const Matrix& m = injection ? inject : down;
    const uint8_t* data = m.data + (injection ? row - R : row) * m.row_bytes;
    float sum[V] = {};
    auto accumulate = [&](size_t unit, const float (&w)[8]) {
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float4 a = *reinterpret_cast<const float4*>(&scaled[v][unit * 8]);
            const float4 b = *reinterpret_cast<const float4*>(&scaled[v][unit * 8 + 4]);
            float total = sum[v];
            total = fmaf(w[0], a.x, total); total = fmaf(w[1], a.y, total);
            total = fmaf(w[2], a.z, total); total = fmaf(w[3], a.w, total);
            total = fmaf(w[4], b.x, total); total = fmaf(w[5], b.y, total);
            total = fmaf(w[6], b.z, total); total = fmaf(w[7], b.w, total);
            sum[v] = total;
        }
    };
    for (size_t unit = lane; unit < units; unit += 32) {
        float w[8];
        if (injection) hc_load8<inject_kind>(data, stream * units + unit, w);
        else hc_load8<down_kind>(data, stream * units + unit, w);
        accumulate(unit, w);
    }
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float total = sum[v];
        for (unsigned offset = 16; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
        if (lane == 0) partial[v * hc_decode_scratch<M> + stream * stride + row] = total * scale[v];
    }
}

// Three to eight tokens (single launch): 16 rows per block (2 rows per wave; Qwen3.8 80/84 blocks total),
// tiling K = hidden into chunks of 1024 floats and the rest (Qwen3.8: 1024, 1024, 512 floats, 128, 128, 64 units).
// LDS is exactly V*1024*4 bytes (12-16 KiB at V=3..4 -> 4 blocks/WGP; <=32 KiB at V=5..8 -> 2 blocks/WGP on RDNA4);
// reduce reuses scaled after the chunks. RMSnorm squares accumulate in the exact same stride-1024 order as
// hc_decode_partial while staging x * norm (single read of x instead of two), and Q8_0 down weights issue
// both rows' loads in flight before decoding.
template<class M, int down_kind, int inject_kind, int V>
__global__ void __launch_bounds__(256) hc_decode_partial_wide(Matrix down, Matrix inject, bool has_inject, const float* x,
                                                              const float* norm, float* partial, float* inverse) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, units = H / 8, chunks = (H + 1023) / 1024;
    static_assert(H % 256 == 0, "a chunk's units are whole waves");
    const size_t stream = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ __align__(16) float scaled[V][1024];
    const float* ns = norm + stream * H;
    const size_t first = size_t(blockIdx.x) * 16 + wave * 2, rows = R + (has_inject ? 4 : 0);
    const bool active = first < rows;
    const bool two = first + 1 < rows;
    const uint8_t* data[2] = {nullptr, nullptr};
    bool injection[2] = {false, false};
    if (active) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const size_t row = std::min(first + r, rows - 1);
            injection[r] = row >= R;
            const Matrix& m = injection[r] ? inject : down;
            data[r] = m.data + (injection[r] ? row - R : row) * m.row_bytes;
        }
    }
    float sq[V] = {};
    float sum[2][V] = {};
    auto accumulate = [&](size_t u_local, const float (&w)[2][8]) {
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float4 a = *reinterpret_cast<const float4*>(&scaled[v][u_local * 8]);
            const float4 b = *reinterpret_cast<const float4*>(&scaled[v][u_local * 8 + 4]);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float total = sum[r][v];
                total = fmaf(w[r][0], a.x, total); total = fmaf(w[r][1], a.y, total);
                total = fmaf(w[r][2], a.z, total); total = fmaf(w[r][3], a.w, total);
                total = fmaf(w[r][4], b.x, total); total = fmaf(w[r][5], b.y, total);
                total = fmaf(w[r][6], b.z, total); total = fmaf(w[r][7], b.w, total);
                sum[r][v] = total;
            }
        }
    };
    #pragma unroll 1
    for (size_t ch = 0; ch < chunks; ++ch) {
        const size_t base = ch * 1024;
        const size_t c = size_t(threadIdx.x) * 4;
        if (base + c < H) {
            const float4 p = gemv_load4(ns + base + c);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float4 a = gemv_load4(x + v * 4 * H + stream * H + base + c);
                *reinterpret_cast<float4*>(&scaled[v][c]) = make_float4(a.x * p.x, a.y * p.y, a.z * p.z, a.w * p.w);
                sq[v] += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
            }
        }
        __syncthreads();
        if (active) {
            const size_t unit_base = ch * 128;
            const size_t steps = std::min<size_t>(1024, H - base) / 256;
            if (down_kind == 8 && !injection[0]) {
                #pragma unroll 1
                for (size_t step = 0; step < steps; ++step) {
                    const size_t u_local = lane + step * 32;
                    const size_t unit = unit_base + u_local;
                    HcRaw8 raw[2];
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) raw[r] = hc_raw8(data[r], stream * units + unit);
                    float w[2][8];
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) hc_q8_unit(raw[r].scale, raw[r].quants, w[r]);
                    accumulate(u_local, w);
                }
            } else {
                #pragma unroll 1
                for (size_t step = 0; step < steps; ++step) {
                    const size_t u_local = lane + step * 32;
                    const size_t unit = unit_base + u_local;
                    float w[2][8];
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        if (injection[r]) hc_load8<inject_kind>(data[r], stream * units + unit, w[r]);
                        else hc_load8<down_kind>(data[r], stream * units + unit, w[r]);
                    }
                    accumulate(u_local, w);
                }
            }
        }
        __syncthreads();
    }
    // Reuse scaled[0] (now dead) for the 8-wave RMS reduction so LDS stays <= 32 KiB at V=8.
    float* reduce = &scaled[0][0];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float squares = sq[v];
        for (unsigned offset = 16; offset; offset /= 2) squares += __shfl_xor(squares, offset, 32);
        if (lane == 0) reduce[v * 8 + wave] = squares;
    }
    __syncthreads();
    float scale[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float total = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += reduce[v * 8 + i];
        scale[v] = 1.0f / sqrtf(total / float(H) + 1e-6f);
        if (blockIdx.x == 0 && threadIdx.x == 0) inverse[v * hc_decode_scratch<M> + stream] = scale[v];
    }
    if (!active) return;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            float total = sum[r][v];
            for (unsigned offset = 16; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
            if (lane == 0 && (r == 0 || two)) partial[v * hc_decode_scratch<M> + stream * hc_decode_stride<M> + first + r] = total * scale[v];
        }
    }
}

// A copy that rides in a HyperConnection's second launch (blocks from `first_block` on): a DeltaNet layer's convolution history
// into the scratch its tokens read (gdn_history_snapshot's copy, a launch a layer less). count 0: none.
struct HcCopy { const float4* from = nullptr; float4* to = nullptr; uint32_t count = 0, first_block = 0; };
struct HcCopyBatch {
    const E2StaticTable* stat = nullptr;
    const E2BatchMeta* meta = nullptr;
    float* snap_base = nullptr;
    size_t snap_stride_floats = 0;
    uint32_t layer_idx = 0;
    uint32_t first_block = 0;
};
__device__ __forceinline__ bool hc_copy_block(const HcCopy& copy) {
    if (blockIdx.x < copy.first_block) return false;
    for (size_t i = size_t(blockIdx.x - copy.first_block) * blockDim.x + threadIdx.x; i < copy.count; i += size_t(gridDim.x - copy.first_block) * blockDim.x)
        copy.to[i] = copy.from[i];
    return true;
}
// Three to eight tokens: hc_decode_finish with two columns a wave (16 a block, hidden / 16 blocks), balancing low-rank rebuild
// overhead against 64-CU wave quantization tail. Non-unrolled column and unit loops keep VGPRs low (59-109, 0 spill).
// Each column's products and sums are hc_decode_finish's.
template<class M, int up_kind, int V>
__global__ void __launch_bounds__(256) hc_decode_finish_columns(Matrix up, bool has_inject, const float* partial, const float* inverse,
                                                                const float* x, const float* norm, float* output, size_t output_stride,
                                                                HcCopy copy) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    static_assert(R % 64 == 0, "a column's eight lanes read whole units");
    if (copy.count && hc_copy_block(copy)) return;
    __shared__ float low[V][R];
    // (every token's four partial sums read first, then added in the same order: one wait for memory, not one a token)
    for (size_t i = threadIdx.x; i < R; i += 256) {
        float sums[V][4];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float* own = partial + v * hc_decode_scratch<M>;
            sums[v][0] = own[i]; sums[v][1] = own[S + i]; sums[v][2] = own[2 * S + i]; sums[v][3] = own[3 * S + i];
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float value = ((sums[v][0] + sums[v][1]) + (sums[v][2] + sums[v][3])) / 4.0f;
            low[v][i] = value * hc_sigmoid(value);
        }
    }
    __syncthreads();
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32, stream = lane / 8, sub = lane % 8;
    if (has_inject && blockIdx.x == 0 && threadIdx.x < 4) {
        const size_t k = R + threadIdx.x;
        #pragma unroll 1
        for (int v = 0; v < V; ++v) {
            const float* own = partial + v * hc_decode_scratch<M>;
            const float value = (own[k] + own[S + k]) + (own[2 * S + k] + own[3 * S + k]);
            output[v * output_stride + H + threadIdx.x] = 2.0f * hc_sigmoid(value / 4.0f);
        }
    }
    float inverses[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) inverses[v] = inverse[v * hc_decode_scratch<M> + stream];
    // (the inputs and norms of both columns read before their sums, not one token at a time after each)
    float inputs[2][V], norms[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const size_t row = stream * H + size_t(blockIdx.x) * 16 + wave * 2 + j;
        norms[j] = norm[row];
        #pragma unroll
        for (int v = 0; v < V; ++v) inputs[j][v] = x[v * 4 * H + row];
    }
    #pragma unroll 1
    for (int j = 0; j < 2; ++j) {
        const size_t column = size_t(blockIdx.x) * 16 + wave * 2 + j, row = stream * H + column;
        const uint8_t* data = up.data + row * up.row_bytes;
        float dot[V] = {};
        #pragma unroll 1
        for (size_t i = 0; i < R / 64; ++i) {
            const size_t unit = sub + 8 * i;
            float w[8];
            hc_load8<up_kind>(data, unit, w);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float4 a = *reinterpret_cast<const float4*>(low[v] + unit * 8), b = *reinterpret_cast<const float4*>(low[v] + unit * 8 + 4);
                float total = dot[v];
                total = fmaf(w[0], a.x, total); total = fmaf(w[1], a.y, total); total = fmaf(w[2], a.z, total); total = fmaf(w[3], a.w, total);
                total = fmaf(w[4], b.x, total); total = fmaf(w[5], b.y, total); total = fmaf(w[6], b.z, total); total = fmaf(w[7], b.w, total);
                dot[v] = total;
            }
        }
        const float nr = j ? norms[1] : norms[0];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            float total = dot[v];
            for (unsigned offset = 4; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
            float value = hc_sigmoid(total) * ((j ? inputs[1][v] : inputs[0][v]) * inverses[v] * nr);
            value += __shfl_xor(value, 8, 32);
            value += __shfl_xor(value, 16, 32);
            if (lane == 0) output[v * output_stride + column] = value / 4.0f;
        }
    }
}

template<class M, int up_kind, int V>
__global__ void hc_decode_finish(Matrix up, bool has_inject, const float* partial, const float* inverse,
                                 const float* x, const float* norm, float* output, size_t output_stride, HcCopy copy = {}) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>, units = R / 64;
    static_assert(R % 64 == 0, "a column's eight lanes read whole units");
    if (copy.count && hc_copy_block(copy)) return;
    __shared__ float low[V][R];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const float* own = partial + v * hc_decode_scratch<M>;
        for (size_t i = threadIdx.x; i < R; i += 256) {
            const float value = ((own[i] + own[S + i]) + (own[2 * S + i] + own[3 * S + i])) / 4.0f;
            low[v][i] = value * hc_sigmoid(value);
        }
    }
    __syncthreads();
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32, stream = lane / 8, sub = lane % 8;
    const size_t column = size_t(blockIdx.x) * 8 + wave;
    if (has_inject && blockIdx.x == 0 && threadIdx.x < 4) {
        const size_t k = R + threadIdx.x;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float* own = partial + v * hc_decode_scratch<M>;
            const float value = (own[k] + own[S + k]) + (own[2 * S + k] + own[3 * S + k]);
            output[v * output_stride + H + threadIdx.x] = 2.0f * hc_sigmoid(value / 4.0f);
        }
    }
    if (column >= H) return;
    const size_t row = stream * H + column;
    const uint8_t* data = up.data + row * up.row_bytes;
    float dot[V] = {};
    if constexpr (up_kind == 8) {
        HcRaw8 raw[units];
        #pragma unroll
        for (size_t i = 0; i < units; ++i) raw[i] = hc_raw8(data, sub + 8 * i);
        #pragma unroll
        for (size_t i = 0; i < units; ++i) {
            const size_t unit = sub + 8 * i;
            float w[8];
            hc_q8_unit(raw[i].scale, raw[i].quants, w);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float4 a = *reinterpret_cast<const float4*>(low[v] + unit * 8), b = *reinterpret_cast<const float4*>(low[v] + unit * 8 + 4);
                float total = dot[v];
                total = fmaf(w[0], a.x, total); total = fmaf(w[1], a.y, total); total = fmaf(w[2], a.z, total); total = fmaf(w[3], a.w, total);
                total = fmaf(w[4], b.x, total); total = fmaf(w[5], b.y, total); total = fmaf(w[6], b.z, total); total = fmaf(w[7], b.w, total);
                dot[v] = total;
            }
        }
    } else {
        #pragma unroll
        for (size_t i = 0; i < units; ++i) {
            const size_t unit = sub + 8 * i;
            float w[8];
            hc_load8<up_kind>(data, unit, w);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float4 a = *reinterpret_cast<const float4*>(low[v] + unit * 8), b = *reinterpret_cast<const float4*>(low[v] + unit * 8 + 4);
                float total = dot[v];
                total = fmaf(w[0], a.x, total); total = fmaf(w[1], a.y, total); total = fmaf(w[2], a.z, total); total = fmaf(w[3], a.w, total);
                total = fmaf(w[4], b.x, total); total = fmaf(w[5], b.y, total); total = fmaf(w[6], b.z, total); total = fmaf(w[7], b.w, total);
                dot[v] = total;
            }
        }
    }
    const float nr = norm[row];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float total = dot[v];
        for (unsigned offset = 4; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
        float value = hc_sigmoid(total) * (x[v * 4 * H + row] * inverse[v * hc_decode_scratch<M> + stream] * nr);
        value += __shfl_xor(value, 8, 32);
        value += __shfl_xor(value, 16, 32);
        if (lane == 0) output[v * output_stride + column] = value / 4.0f;
    }
}

#if defined(__HIPCC__)
// The counters of hc_decode_fused, in the device's flag words (zeroed at its creation): tickets taken, partial blocks done, and the
// blocks past their wait that are done. The last of those sets the three back to zero for the next launch on the stream.
constexpr size_t hc_barrier_word = 32;
// One or two tokens with a Q8_0 down and up in one launch: hc_decode_partial's blocks, then hc_decode_finish's columns (24 a block, one
// a wave), the finish waiting on the device for every partial block instead of for a second dispatch: on an R9700 a dependent
// dispatch leaves 2.3 us between two kernels, and the finish blocks read their up rows before they wait. A block takes its role by
// the order it starts in (a ticket), not by its index: the partial blocks are the first ones running whatever order the blocks are
// dispatched in, so no finish block waits for a block that cannot start. The products, sums and their order are the two kernels':
// the same values.
template<class M, int inject_kind, int V>
__global__ void __launch_bounds__(hc_partial_rows * 32) hc_decode_fused(Matrix down, Matrix inject, Matrix up, bool has_inject,
                                                                        const float* x, const float* norm, float* partial, float* inverse,
                                                                        float* output, size_t output_stride, HcCopy copy, uint32_t* barrier,
                                                                        uint32_t row_blocks, uint32_t finish_blocks) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, units = H / 8, stride = hc_decode_stride<M>, S = stride, up_units = R / 64;
    static_assert(V <= 2 && R % 64 == 0, "one or two tokens; a column's eight lanes read whole units");
    constexpr uint32_t columns_per_block = hc_partial_rows;
    __shared__ uint32_t ticket;
    __shared__ float reduce[V][8];
    __shared__ __align__(16) float scaled[V][H];
    __shared__ __align__(16) float low[V][R];
    if (threadIdx.x == 0) ticket = atomicAdd(barrier, 1u);
    __syncthreads();
    const uint32_t role = ticket, partial_blocks = 4 * row_blocks;
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (role < partial_blocks) {
        // hc_decode_partial's block (role % row_blocks, stream role / row_blocks)
        const size_t block = role % row_blocks, stream = role / row_blocks;
        const float* ns = norm + stream * H;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float* xs = x + v * 4 * H + stream * H;
            for (size_t c = threadIdx.x * 4; c < H; c += 4 * hc_partial_rows * 32) {
                const float4 a = gemv_load4(xs + c), p = gemv_load4(ns + c);
                *reinterpret_cast<float4*>(&scaled[v][c]) = make_float4(a.x * p.x, a.y * p.y, a.z * p.z, a.w * p.w);
            }
            if (threadIdx.x < 256) {
                float squares = 0;
                for (size_t c = threadIdx.x * 4; c < H; c += 1024) {
                    const float4 value = gemv_load4(xs + c);
                    squares += (value.x * value.x + value.y * value.y) + (value.z * value.z + value.w * value.w);
                }
                for (unsigned offset = 16; offset; offset /= 2) squares += __shfl_xor(squares, offset, 32);
                if (lane == 0) reduce[v][wave] = squares;
            }
        }
        __syncthreads();
        float scale[V];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            float total = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) total += reduce[v][i];
            scale[v] = 1.0f / sqrtf(total / float(H) + 1e-6f);
            if (block == 0 && threadIdx.x == 0) inverse[v * hc_decode_scratch<M> + stream] = scale[v];
        }
        const size_t row = block * hc_partial_rows + wave, rows = R + (has_inject ? 4 : 0);
        if (row < rows) {
            const bool injection = row >= R;
            const Matrix& m = injection ? inject : down;
            const uint8_t* data = m.data + (injection ? row - R : row) * m.row_bytes;
            float sum[V] = {};
            for (size_t unit = lane; unit < units; unit += 32) {
                float w[8];
                if (injection) hc_load8<inject_kind>(data, stream * units + unit, w);
                else hc_load8<8>(data, stream * units + unit, w);
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    const float4 a = *reinterpret_cast<const float4*>(&scaled[v][unit * 8]);
                    const float4 b = *reinterpret_cast<const float4*>(&scaled[v][unit * 8 + 4]);
                    float total = sum[v];
                    total = fmaf(w[0], a.x, total); total = fmaf(w[1], a.y, total);
                    total = fmaf(w[2], a.z, total); total = fmaf(w[3], a.w, total);
                    total = fmaf(w[4], b.x, total); total = fmaf(w[5], b.y, total);
                    total = fmaf(w[6], b.z, total); total = fmaf(w[7], b.w, total);
                    sum[v] = total;
                }
            }
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                float total = sum[v];
                for (unsigned offset = 16; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
                if (lane == 0) partial[v * hc_decode_scratch<M> + stream * stride + row] = total * scale[v];
            }
        }
        // (every thread's stores performed before the block counts as done)
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(barrier + 1, 1u);
        return;
    }
    const uint32_t finish = role - partial_blocks;
    if (finish < finish_blocks) {
        // hc_decode_finish's columns, the up rows read before the wait
        const size_t stream = lane / 8, sub = lane % 8, column = size_t(finish) * columns_per_block + wave;
        const bool owns = column < H;
        const size_t row = stream * H + (owns ? column : 0);
        const uint8_t* data = up.data + row * up.row_bytes;
        HcRaw8 raw[up_units];
        #pragma unroll
        for (size_t i = 0; i < up_units; ++i) raw[i] = hc_raw8(data, sub + 8 * i);
        const float nr = norm[row];
        if (threadIdx.x == 0) {
            while (__hip_atomic_load(barrier + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < partial_blocks) __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float* own = partial + v * hc_decode_scratch<M>;
            for (size_t i = threadIdx.x; i < R; i += hc_partial_rows * 32) {
                const float value = ((own[i] + own[S + i]) + (own[2 * S + i] + own[3 * S + i])) / 4.0f;
                low[v][i] = value * hc_sigmoid(value);
            }
        }
        __syncthreads();
        if (has_inject && finish == 0 && threadIdx.x < 4) {
            const size_t k = R + threadIdx.x;
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float* own = partial + v * hc_decode_scratch<M>;
                const float value = (own[k] + own[S + k]) + (own[2 * S + k] + own[3 * S + k]);
                output[v * output_stride + H + threadIdx.x] = 2.0f * hc_sigmoid(value / 4.0f);
            }
        }
        if (owns) {
            float dot[V] = {};
            #pragma unroll
            for (size_t i = 0; i < up_units; ++i) {
                const size_t unit = sub + 8 * i;
                float w[8];
                hc_q8_unit(raw[i].scale, raw[i].quants, w);
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    const float4 a = *reinterpret_cast<const float4*>(low[v] + unit * 8), b = *reinterpret_cast<const float4*>(low[v] + unit * 8 + 4);
                    float total = dot[v];
                    total = fmaf(w[0], a.x, total); total = fmaf(w[1], a.y, total); total = fmaf(w[2], a.z, total); total = fmaf(w[3], a.w, total);
                    total = fmaf(w[4], b.x, total); total = fmaf(w[5], b.y, total); total = fmaf(w[6], b.z, total); total = fmaf(w[7], b.w, total);
                    dot[v] = total;
                }
            }
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                float total = dot[v];
                for (unsigned offset = 4; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
                float value = hc_sigmoid(total) * (x[v * 4 * H + row] * inverse[v * hc_decode_scratch<M> + stream] * nr);
                value += __shfl_xor(value, 8, 32);
                value += __shfl_xor(value, 16, 32);
                if (lane == 0) output[v * output_stride + column] = value / 4.0f;
            }
        }
    } else {
        // the copy riding in the launch (hc_copy_block's, over the copy blocks)
        const uint32_t first = partial_blocks + finish_blocks;
        for (size_t i = size_t(role - first) * blockDim.x + threadIdx.x; i < copy.count; i += size_t(gridDim.x - first) * blockDim.x)
            copy.to[i] = copy.from[i];
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(barrier + 2, 1u) == gridDim.x - partial_blocks - 1) {
        barrier[0] = 0; barrier[1] = 0; barrier[2] = 0;
    }
}
#endif

// Supported weight kinds are F32, F16, BF16 and (down and up) Q8_0 (validated by the caller).
template<class M, int down_kind, int V>
void hc_decode_stage_one(Device& d, const Matrix& down, const Matrix& inject, bool has_inject,
                         const float* x, const float* norm, float* partial, float* inverse) {
    const unsigned rows = unsigned(M::hc_rank + (has_inject ? 4 : 0));
    if constexpr (V >= 3) {
        const dim3 grid((rows + 15) / 16, 4);
        switch (has_inject ? inject.kind : down_kind) {
            case 0: hc_decode_partial_wide<M, down_kind, 0, V><<<grid, 256, 0, d.stream>>>(down, inject, has_inject, x, norm, partial, inverse); break;
            case 1: hc_decode_partial_wide<M, down_kind, 1, V><<<grid, 256, 0, d.stream>>>(down, inject, has_inject, x, norm, partial, inverse); break;
            default: hc_decode_partial_wide<M, down_kind, 30, V><<<grid, 256, 0, d.stream>>>(down, inject, has_inject, x, norm, partial, inverse); break;
        }
        return;
    } else {
        const dim3 grid((rows + hc_partial_rows - 1) / hc_partial_rows, 4);
        constexpr unsigned threads = hc_partial_rows * 32;
        switch (has_inject ? inject.kind : down_kind) {
            case 0: hc_decode_partial<M, down_kind, 0, V><<<grid, threads, 0, d.stream>>>(down, inject, has_inject, x, norm, partial, inverse); break;
            case 1: hc_decode_partial<M, down_kind, 1, V><<<grid, threads, 0, d.stream>>>(down, inject, has_inject, x, norm, partial, inverse); break;
            default: hc_decode_partial<M, down_kind, 30, V><<<grid, threads, 0, d.stream>>>(down, inject, has_inject, x, norm, partial, inverse); break;
        }
    }
}
inline bool hc_q8_enabled() {
    static const bool on = []() {
        const char* p = std::getenv("STRAYDOG_HC_Q8");
        return !p || std::string(p) != "0";
    }();
    return on;
}

__device__ __forceinline__ uint32_t hc_q8_pack4(float4 v, float inv_scale) {
    const uint32_t b0 = uint32_t(int(rintf(v.x * inv_scale)) & 255);
    const uint32_t b1 = uint32_t(int(rintf(v.y * inv_scale)) & 255);
    const uint32_t b2 = uint32_t(int(rintf(v.z * inv_scale)) & 255);
    const uint32_t b3 = uint32_t(int(rintf(v.w * inv_scale)) & 255);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Load one 34-byte Q8_0 block (scale + 32 signed int8 weights). On CUDA, rows contain an even number
// of 34-byte blocks and start 16-byte aligned, so every block is 2-byte aligned and reads safely in
// 9 aligned 32-bit loads with zero out-of-bounds access.
__device__ __forceinline__ void hc_load_q8_block(const uint8_t* block, float& d, uint32_t (&q)[8]) {
#if defined(__HIPCC__)
    d = gemv_half(*reinterpret_cast<const uint16_t*>(block));
    const gemv_word4 qa = *reinterpret_cast<const gemv_word4_u*>(block + 2);
    const gemv_word4 qb = *reinterpret_cast<const gemv_word4_u*>(block + 18);
    q[0] = qa[0]; q[1] = qa[1]; q[2] = qa[2]; q[3] = qa[3];
    q[4] = qb[0]; q[5] = qb[1]; q[6] = qb[2]; q[7] = qb[3];
#else
    const uintptr_t addr = reinterpret_cast<uintptr_t>(block);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    uint32_t w[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) w[i] = base[i];
    if (addr & 2u) {
        d = gemv_half(w[0] >> 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = w[i + 1];
    } else {
        d = gemv_half(w[0]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = __funnelshift_r(w[i], w[i + 1], 16);
    }
#endif
}

// Qwen4 (H=2048, R=256) two-launch mixed-precision HyperConnection for V=1..8:
// Launch 1 (hc_decode_q8_partial, 64 blocks x 256t, 2 rows/wave): quantizes x*norm to INT8 in LDS alongside RMS,
// runs down with v_dot4_i32_iu8 / dp4a, and computes 4 inject rows in parallel on blk=0..3.
// Launch 2: RDNA4 runs hc_decode_finish_q8 (v_dot4_i32_iu8); CUDA runs hc_decode_finish_q8_cuda with
// 32-bit aligned Q8_0 block loads and full F32 low-rank activations.
template<class M, int inject_kind, int V>
__global__ void __launch_bounds__(256) hc_decode_q8_partial(Matrix down, Matrix inject, bool has_inject,
                                                            const float* x, const float* norm, float* partial, float* inverse) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    static_assert(H == 2048 && R == 256 && V >= 1 && V <= 8, "Qwen4 H=2048 R=256 V=1..8 INT8 partial HC");
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t stream = blockIdx.x >> 4;
    const uint32_t blk = blockIdx.x & 15u;
    __shared__ float reduce[V][8];
    __shared__ float ireduce[V][8];
    __shared__ __align__(16) uint32_t xq[V][H / 4];
    __shared__ __align__(16) float xd[V][H / 32];
    const float* ns = norm + size_t(stream) * H;
    const float4 n0 = gemv_load4(ns + t * 8u), n1 = gemv_load4(ns + t * 8u + 4u);
    const bool do_inject = has_inject && blk < 4u;
    float iw[8];
    if (do_inject) hc_load8<inject_kind>(inject.data + size_t(blk) * inject.row_bytes, size_t(stream) * (H / 8) + t, iw);
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const float* xs = x + size_t(v) * 4u * H + size_t(stream) * H + t * 8u;
        const float4 a0 = gemv_load4(xs), a1 = gemv_load4(xs + 4u);
        float sq = ((a0.x * a0.x + a0.y * a0.y) + (a0.z * a0.z + a0.w * a0.w))
                 + ((a1.x * a1.x + a1.y * a1.y) + (a1.z * a1.z + a1.w * a1.w));
        for (unsigned off = 16; off; off >>= 1) sq += __shfl_xor(sq, off, 32);
        if (lane == 0) reduce[v][wave] = sq;
        const float4 p0 = make_float4(a0.x * n0.x, a0.y * n0.y, a0.z * n0.z, a0.w * n0.w);
        const float4 p1 = make_float4(a1.x * n1.x, a1.y * n1.y, a1.z * n1.z, a1.w * n1.w);
        if (do_inject) {
            float idot = fmaf(iw[0], p0.x, fmaf(iw[1], p0.y, fmaf(iw[2], p0.z, iw[3] * p0.w)))
                       + fmaf(iw[4], p1.x, fmaf(iw[5], p1.y, fmaf(iw[6], p1.z, iw[7] * p1.w)));
            for (unsigned off = 16; off; off >>= 1) idot += __shfl_xor(idot, off, 32);
            if (lane == 0) ireduce[v][wave] = idot;
        }
        float top = fmaxf(fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p0.z), fabsf(p0.w))),
                          fmaxf(fmaxf(fabsf(p1.x), fabsf(p1.y)), fmaxf(fabsf(p1.z), fabsf(p1.w))));
        top = fmaxf(top, __shfl_xor(top, 1, 32));
        top = fmaxf(top, __shfl_xor(top, 2, 32));
        const float inv_q = top > 0.0f ? 127.0f / top : 0.0f;
        xq[v][2u * t] = hc_q8_pack4(p0, inv_q);
        xq[v][2u * t + 1u] = hc_q8_pack4(p1, inv_q);
        if ((t & 3u) == 0u) xd[v][t >> 2] = top * (1.0f / 127.0f);
    }
    __syncthreads();
    float scale[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += reduce[v][i];
        scale[v] = 1.0f / sqrtf(total / float(H) + 1e-6f);
        if (blk == 0 && t == 0) inverse[size_t(v) * hc_decode_scratch<M> + stream] = scale[v];
        if (do_inject && t == 0) {
            float itot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) itot += ireduce[v][i];
            partial[size_t(v) * hc_decode_scratch<M> + size_t(stream) * S + R + blk] = itot * scale[v];
        }
    }
    const uint32_t row0 = blk * 16u + wave * 2u, row1 = row0 + 1u;
    const uint8_t* ptr0 = down.data + size_t(row0) * down.row_bytes + size_t(stream) * 64u * 34u;
    const uint8_t* ptr1 = down.data + size_t(row1) * down.row_bytes + size_t(stream) * 64u * 34u;
    float sum0[V] = {}, sum1[V] = {};
    #pragma unroll 1
    for (uint32_t u = lane; u < 64u; u += 32u) {
        const uint8_t* b0 = ptr0 + u * 34u;
        const uint8_t* b1 = ptr1 + u * 34u;
        float d0, d1;
        uint32_t q0[8], q1[8];
        hc_load_q8_block(b0, d0, q0);
        hc_load_q8_block(b1, d1, q1);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const uint4* x4 = reinterpret_cast<const uint4*>(&xq[v][u * 8u]);
            const uint4 xa = x4[0], xb = x4[1];
            const float xdv = xd[v][u];
            int acc0 = 0, acc1 = 0;
            acc0 = gemv_dot_s8s8(q0[0], xa.x, acc0); acc0 = gemv_dot_s8s8(q0[1], xa.y, acc0);
            acc0 = gemv_dot_s8s8(q0[2], xa.z, acc0); acc0 = gemv_dot_s8s8(q0[3], xa.w, acc0);
            acc0 = gemv_dot_s8s8(q0[4], xb.x, acc0); acc0 = gemv_dot_s8s8(q0[5], xb.y, acc0);
            acc0 = gemv_dot_s8s8(q0[6], xb.z, acc0); acc0 = gemv_dot_s8s8(q0[7], xb.w, acc0);
            acc1 = gemv_dot_s8s8(q1[0], xa.x, acc1); acc1 = gemv_dot_s8s8(q1[1], xa.y, acc1);
            acc1 = gemv_dot_s8s8(q1[2], xa.z, acc1); acc1 = gemv_dot_s8s8(q1[3], xa.w, acc1);
            acc1 = gemv_dot_s8s8(q1[4], xb.x, acc1); acc1 = gemv_dot_s8s8(q1[5], xb.y, acc1);
            acc1 = gemv_dot_s8s8(q1[6], xb.z, acc1); acc1 = gemv_dot_s8s8(q1[7], xb.w, acc1);
            sum0[v] = fmaf(d0 * xdv, float(acc0), sum0[v]);
            sum1[v] = fmaf(d1 * xdv, float(acc1), sum1[v]);
        }
    }
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float t0 = sum0[v], t1 = sum1[v];
        for (unsigned off = 16; off; off >>= 1) { t0 += __shfl_xor(t0, off, 32); t1 += __shfl_xor(t1, off, 32); }
        if (lane == 0) {
            float* dst = partial + size_t(v) * hc_decode_scratch<M> + size_t(stream) * S;
            dst[row0] = t0 * scale[v];
            dst[row1] = t1 * scale[v];
        }
    }
}

#if defined(__HIPCC__)
// RDNA4 INT8-dot (v_dot4_i32_iu8) HyperConnection finish for Qwen4 (H=2048, R=256, V=1..8):
// Quantizes each 32-element group of SiLU(mean) in-warp via wave shuffles (zero extra barriers,
// 288 B/token LDS vs 512 B/token FP16), eliminates 64 int8->fp16 conversions per thread and
// halves inner dot instructions (8 sudot4 vs 16 fdot2 per token), eliminates dot[V] register array,
// and restricts x/norm/inverse/sigmoid to sub==0 lanes (87.5% fewer posterior loads/expf).
// Batch-invariant (0-ULP bit-identical across V=1..8).
template<class M, int V>
__global__ void __launch_bounds__(256) hc_decode_finish_q8(Matrix up, bool has_inject, const float* partial, const float* inverse,
                                                           const float* x, const float* norm, float* output, size_t output_stride,
                                                           HcCopy copy) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    static_assert(H == 2048 && R == 256 && V >= 1 && V <= 8, "Qwen4 H=2048 R=256 V=1..8 INT8-dot finish HC");
    if (copy.count && hc_copy_block(copy)) return;
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    __shared__ __align__(16) uint32_t low_q[V][R / 4];
    __shared__ __align__(16) float low_d[V][R / 32];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const float* own = partial + size_t(v) * hc_decode_scratch<M>;
        const float mean = ((own[t] + own[S + t]) + (own[2u * S + t] + own[3u * S + t])) * 0.25f;
        const float lv = mean * hc_sigmoid(mean);
        float top = fabsf(lv);
        top = fmaxf(top, __shfl_xor(top, 16, 32));
        top = fmaxf(top, __shfl_xor(top, 8, 32));
        top = fmaxf(top, __shfl_xor(top, 4, 32));
        top = fmaxf(top, __shfl_xor(top, 2, 32));
        top = fmaxf(top, __shfl_xor(top, 1, 32));
        const float inv_q = top > 0.0f ? 127.0f / top : 0.0f;
        const uint32_t b = uint32_t(int(rintf(lv * inv_q)) & 255);
        const uint32_t b1 = __shfl_down(b, 1, 32);
        const uint32_t b2 = __shfl_down(b, 2, 32);
        const uint32_t b3 = __shfl_down(b, 3, 32);
        if ((lane & 3u) == 0u) low_q[v][wave * 8u + (lane >> 2)] = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (lane == 0u) low_d[v][wave] = top * (1.0f / 127.0f);
    }
    if (has_inject && blockIdx.x == 0u && t < 4u) {
        const size_t k = R + t;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float* own = partial + size_t(v) * hc_decode_scratch<M>;
            const float val = (own[k] + own[S + k]) + (own[2u * S + k] + own[3u * S + k]);
            output[size_t(v) * output_stride + H + t] = 2.0f * hc_sigmoid(val * 0.25f);
        }
    }
    __syncthreads();
    const uint32_t stream = lane >> 3, sub = lane & 7u;
    float inverses[V];
    if (sub == 0u) {
        #pragma unroll
        for (int v = 0; v < V; ++v) inverses[v] = inverse[size_t(v) * hc_decode_scratch<M> + stream];
    }
    #pragma unroll 1
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t col = blockIdx.x * 16u + wave * 2u + j;
        const size_t row = size_t(stream) * H + col;
        const uint8_t* blk = up.data + row * up.row_bytes + size_t(sub) * 34u;
        const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
        const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
        const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(blk + 18);
        const float nr = (sub == 0u) ? norm[row] : 0.0f;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const uint4* x4 = reinterpret_cast<const uint4*>(&low_q[v][sub * 8u]);
            const uint4 xa = x4[0], xb = x4[1];
            int acc = 0;
            acc = gemv_dot_s8s8(q0[0], xa.x, acc);
            acc = gemv_dot_s8s8(q0[1], xa.y, acc);
            acc = gemv_dot_s8s8(q0[2], xa.z, acc);
            acc = gemv_dot_s8s8(q0[3], xa.w, acc);
            acc = gemv_dot_s8s8(q1[0], xb.x, acc);
            acc = gemv_dot_s8s8(q1[1], xb.y, acc);
            acc = gemv_dot_s8s8(q1[2], xb.z, acc);
            acc = gemv_dot_s8s8(q1[3], xb.w, acc);
            float total;
            {
                #pragma clang fp contract(off)
                total = (d * low_d[v][sub]) * float(acc);
                total += __shfl_xor(total, 4, 32);
                total += __shfl_xor(total, 2, 32);
                total += __shfl_xor(total, 1, 32);
            }
            float value = 0.0f;
            if (sub == 0u) {
                const float sig = hc_sigmoid(total);
                {
                    #pragma clang fp contract(off)
                    value = sig * (x[size_t(v) * 4u * H + row] * inverses[v] * nr);
                }
            }
            {
                #pragma clang fp contract(off)
                value += __shfl_xor(value, 8, 32);
                value += __shfl_xor(value, 16, 32);
                if (lane == 0u) output[size_t(v) * output_stride + col] = value * 0.25f;
            }
        }
    }
}
#else
template<class M, int V>
__global__ void __launch_bounds__(256) hc_decode_finish_q8_cuda(Matrix up, bool has_inject, const float* partial, const float* inverse,
                                                                const float* x, const float* norm, float* output, size_t output_stride,
                                                                HcCopy copy) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    constexpr uint32_t row_bytes = 272u;           // (R / 32) * 34 bytes = 17 * 16 bytes
    constexpr uint32_t stream_stride_u32 = 548u;   // 8 * 272 / 4 = 544 words + 4-word pad (16-byte aligned)
    static_assert(H == 2048 && R == 256 && V >= 1 && V <= 8, "Qwen4 H=2048 R=256 V=1..8 CUDA Q8_0 finish HC");
    if (copy.count && hc_copy_block(copy)) return;
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    // Issue coalesced 128-bit loads for this block's 8 columns x 4 streams (136 uint4 per stream)
    // before rebuilding low-rank activations so memory latency overlaps with SiLU.
    const uint32_t ls = t >> 6, lt = t & 63u;
    const uint4* up_src = reinterpret_cast<const uint4*>(up.data + (size_t(ls) * H + size_t(blockIdx.x) * 8u) * row_bytes);
    const uint4 g0 = up_src[lt];
    const uint4 g1 = up_src[64u + lt];
    uint4 g2{};
    if (lt < 8u) g2 = up_src[128u + lt];

    // Pad each 32-float group to 36 floats (stride 4 mod 32 banks) so sub=0..7 float4 loads are conflict-free.
    __shared__ __align__(16) float low[V][8][36];
    __shared__ __align__(16) uint32_t up_lds[4][stream_stride_u32];
    const uint32_t t_grp = t >> 5, t_off = t & 31u;
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const float* own = partial + size_t(v) * hc_decode_scratch<M>;
        const float mean = ((own[t] + own[S + t]) + (own[2u * S + t] + own[3u * S + t])) * 0.25f;
        low[v][t_grp][t_off] = mean * hc_sigmoid(mean);
    }
    if (has_inject && blockIdx.x == 0u && t < 4u) {
        const size_t k = R + t;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float* own = partial + size_t(v) * hc_decode_scratch<M>;
            const float val = (own[k] + own[S + k]) + (own[2u * S + k] + own[3u * S + k]);
            output[size_t(v) * output_stride + H + t] = 2.0f * hc_sigmoid(val * 0.25f);
        }
    }
    uint4* up_dst = reinterpret_cast<uint4*>(up_lds[ls]);
    up_dst[lt] = g0;
    up_dst[64u + lt] = g1;
    if (lt < 8u) up_dst[128u + lt] = g2;
    __syncthreads();

    const uint32_t stream = lane >> 3, sub = lane & 7u;
    const uint32_t col = blockIdx.x * 8u + wave;
    const size_t row = size_t(stream) * H + col;
    const float nr = (sub == 0u) ? norm[row] : 0.0f;
    const uint32_t byte_off = wave * row_bytes + sub * 34u;
    const uint32_t* wptr = &up_lds[stream][byte_off >> 2];
    const bool odd = (sub & 1u) != 0u;
    uint32_t w_prev = wptr[0];
    const float d = gemv_half(odd ? (w_prev >> 16) : w_prev);
    float dot[V] = {};
    auto step_unit = [&](int i) {
        const uint32_t w_cur = wptr[i + 1];
        const uint32_t p = odd ? w_cur : __funnelshift_r(w_prev, w_cur, 16);
        w_prev = w_cur;
        const float w0 = float(int8_t(uint8_t(p)));
        const float w1 = float(int8_t(uint8_t(p >> 8)));
        const float w2 = float(int8_t(uint8_t(p >> 16)));
        const float w3 = float(int8_t(uint8_t(p >> 24)));
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float4 a = *reinterpret_cast<const float4*>(&low[v][sub][uint32_t(i) * 4u]);
            float acc = dot[v];
            acc = fmaf(w0, a.x, acc);
            acc = fmaf(w1, a.y, acc);
            acc = fmaf(w2, a.z, acc);
            acc = fmaf(w3, a.w, acc);
            dot[v] = acc;
        }
    };
    if constexpr (V <= 3) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) step_unit(i);
    } else {
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) step_unit(i);
    }
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float total = d * dot[v];
        total += __shfl_xor(total, 4, 32);
        total += __shfl_xor(total, 2, 32);
        total += __shfl_xor(total, 1, 32);
        float value = 0.0f;
        if (sub == 0u) {
            const float inv = inverse[size_t(v) * hc_decode_scratch<M> + stream];
            value = hc_sigmoid(total) * (x[size_t(v) * 4u * H + row] * inv * nr);
        }
        value += __shfl_xor(value, 8, 32);
        value += __shfl_xor(value, 16, 32);
        if (lane == 0) output[size_t(v) * output_stride + col] = value * 0.25f;
    }
}
#endif

template<class M, int V>
void hc_decode_vectors(Device& d, const Matrix* matrices, bool has_inject, const float* x, float* scratch, float* output,
                       size_t output_stride, const HcCopy& copy) {
    constexpr unsigned columns = unsigned(M::hidden);
    const unsigned copy_blocks = copy.count ? 4 : 0;
    HcCopy own = copy, own_wide = copy;
    own.first_block = columns / 16; own_wide.first_block = columns / 8;
    const Matrix& down = matrices[1];
    const Matrix& up = matrices[2];
    const Matrix inject = has_inject ? matrices[3] : matrices[1];
    const float* norm = reinterpret_cast<const float*>(matrices[0].data);
    float* partial = scratch;
    float* inverse = scratch + 4 * hc_decode_stride<M>;
#if defined(__HIPCC__)
    if constexpr (M::id == Qwen4::id) {
        if (d.rdna4 && hc_q8_enabled() && down.kind == 8 && up.kind == 8 && (!has_inject || inject.kind == 0 || inject.kind == 30)) {
            if (has_inject && inject.kind == 0)
                hc_decode_q8_partial<M, 0, V><<<64, 256, 0, d.stream>>>(down, inject, true, x, norm, partial, inverse);
            else
                hc_decode_q8_partial<M, 30, V><<<64, 256, 0, d.stream>>>(down, inject, has_inject, x, norm, partial, inverse);
            hc_decode_finish_q8<M, V><<<columns / 16 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own);
            check(hipGetLastError());
            return;
        }
    }
    // (one launch for one or two tokens of a Q8_0 HyperConnection on the device's own stream: its counters are the device's, one
    // launch at a time)
    if constexpr (V <= 2) {
        if (down.kind == 8 && up.kind == 8 && (!has_inject || inject.kind == 0) && d.stream != d.side_stream && d.stream != d.helper_stream) {
            const unsigned rows = unsigned(M::hc_rank + (has_inject ? 4 : 0)), row_blocks = (rows + hc_partial_rows - 1) / hc_partial_rows;
            const unsigned finish_blocks = (columns + hc_partial_rows - 1) / hc_partial_rows;
            const unsigned blocks = 4 * row_blocks + finish_blocks + copy_blocks;
            uint32_t* barrier = d.flags + hc_barrier_word;
            if (has_inject)
                hc_decode_fused<M, 0, V><<<blocks, hc_partial_rows * 32, 0, d.stream>>>(down, inject, up, true, x, norm, partial, inverse,
                                                                                         output, output_stride, copy, barrier, row_blocks, finish_blocks);
            else
                hc_decode_fused<M, 30, V><<<blocks, hc_partial_rows * 32, 0, d.stream>>>(down, inject, up, false, x, norm, partial, inverse,
                                                                                          output, output_stride, copy, barrier, row_blocks, finish_blocks);
            check(hipGetLastError());
            return;
        }
    }
#else
    if constexpr (M::id == Qwen4::id) {
        if (hc_q8_enabled() && down.kind == 8 && up.kind == 8 && up.row_bytes == 272 &&
            (reinterpret_cast<uintptr_t>(up.data) & 15u) == 0u &&
            (!has_inject || inject.kind == 0 || inject.kind == 30)) {
            if (has_inject && inject.kind == 0)
                hc_decode_q8_partial<M, 0, V><<<64, 256, 0, d.stream>>>(down, inject, true, x, norm, partial, inverse);
            else
                hc_decode_q8_partial<M, 30, V><<<64, 256, 0, d.stream>>>(down, inject, has_inject, x, norm, partial, inverse);
            hc_decode_finish_q8_cuda<M, V><<<columns / 8 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own_wide);
            check(hipGetLastError());
            return;
        }
    }
#endif
    switch (down.kind) {
        case 0: hc_decode_stage_one<M, 0, V>(d, down, inject, has_inject, x, norm, partial, inverse); break;
        case 1: hc_decode_stage_one<M, 1, V>(d, down, inject, has_inject, x, norm, partial, inverse); break;
        case 8: hc_decode_stage_one<M, 8, V>(d, down, inject, has_inject, x, norm, partial, inverse); break;
        default: hc_decode_stage_one<M, 30, V>(d, down, inject, has_inject, x, norm, partial, inverse); break;
    }
    if constexpr (V >= 3) {
        switch (up.kind) {
            case 0: hc_decode_finish_columns<M, 0, V><<<columns / 16 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own); break;
            case 1: hc_decode_finish_columns<M, 1, V><<<columns / 16 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own); break;
            case 8: hc_decode_finish_columns<M, 8, V><<<columns / 16 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own); break;
            default: hc_decode_finish_columns<M, 30, V><<<columns / 16 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own); break;
        }
        check(hipGetLastError());
        return;
    } else {
        switch (up.kind) {
            case 0: hc_decode_finish<M, 0, V><<<columns / 8 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own_wide); break;
            case 1: hc_decode_finish<M, 1, V><<<columns / 8 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own_wide); break;
            case 8: hc_decode_finish<M, 8, V><<<columns / 8 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own_wide); break;
            default: hc_decode_finish<M, 30, V><<<columns / 8 + copy_blocks, 256, 0, d.stream>>>(up, has_inject, partial, inverse, x, norm, output, output_stride, own_wide); break;
        }
        check(hipGetLastError());
    }
}
// x holds `vectors` rows of 4 x hidden; output rows are output_stride apart (hidden mixed + 4 injection).
template<class M>
void hc_decode(Device& d, const Matrix* matrices, bool has_inject, const float* x, float* scratch, float* output,
               size_t vectors=1, size_t output_stride=M::hidden + 4, const HcCopy& copy={}) {
    switch (vectors) {
        case 1: hc_decode_vectors<M, 1>(d, matrices, has_inject, x, scratch, output, output_stride, copy); break;
        case 2: hc_decode_vectors<M, 2>(d, matrices, has_inject, x, scratch, output, output_stride, copy); break;
        case 3: hc_decode_vectors<M, 3>(d, matrices, has_inject, x, scratch, output, output_stride, copy); break;
        case 4: hc_decode_vectors<M, 4>(d, matrices, has_inject, x, scratch, output, output_stride, copy); break;
        case 5: hc_decode_vectors<M, 5>(d, matrices, has_inject, x, scratch, output, output_stride, copy); break;
        case 6: hc_decode_vectors<M, 6>(d, matrices, has_inject, x, scratch, output, output_stride, copy); break;
        case 7: hc_decode_vectors<M, 7>(d, matrices, has_inject, x, scratch, output, output_stride, copy); break;
        case 8: hc_decode_vectors<M, 8>(d, matrices, has_inject, x, scratch, output, output_stride, copy); break;
        default: throw std::runtime_error("invalid Straydog HyperConnection vector count");
    }
}
// Wide (9 <= vectors <= 64) 0-ULP Qwen4 HyperConnection staged in `d.q8_stage`:
// Stage 1: per-(stream, vector) RMS + inject dots + INT8 quantization of x*norm (bit-exact with hc_decode_q8_partial).
// Stage 2: Q8_0 `down` projection across all V vectors (HIP: RDNA4 INT8 WMMA 2D 1 M-tile/block over L2-resident weights; CUDA: 1 row/wave).
// Stage 3a: per-vector 4-stream mean + SiLU + inject outputs + low-rank staging in d.q8_stage (INT8 on HIP, F32 on CUDA).
// Stage 3b: Q8_0 `up` projection + HcCopy/HcCopyBatch + sigmoid-gated residual mix (bit-exact with hc_decode_finish_q8 / _cuda).
#if !defined(__HIPCC__)
constexpr size_t hc_wide_stream_words = 512 + 64; // H/4 uint32_t xq + H/32 float xd per (vector, stream)

template<class M, int inject_kind>
__global__ void __launch_bounds__(256) hc_q8_wide_quant_kernel(
    Matrix inject, bool has_inject, const float* x, const float* norm,
    uint32_t* q8_stage, float* partial, float* inverse) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    static_assert(H == 2048 && R == 256, "Qwen4 H=2048 R=256 wide HC stage 1");
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t stream = blockIdx.x;
    const uint32_t v = blockIdx.y;
    __shared__ float reduce[8];
    __shared__ float ireduce[4][8];
    const float* ns = norm + size_t(stream) * H;
    const float4 n0 = gemv_load4(ns + t * 8u), n1 = gemv_load4(ns + t * 8u + 4u);
    const float* xs = x + size_t(v) * 4u * H + size_t(stream) * H + t * 8u;
    const float4 a0 = gemv_load4(xs), a1 = gemv_load4(xs + 4u);
    float sq = ((a0.x * a0.x + a0.y * a0.y) + (a0.z * a0.z + a0.w * a0.w))
             + ((a1.x * a1.x + a1.y * a1.y) + (a1.z * a1.z + a1.w * a1.w));
    for (unsigned off = 16; off; off >>= 1) sq += __shfl_xor(sq, off, 32);
    if (lane == 0) reduce[wave] = sq;
    const float4 p0 = make_float4(a0.x * n0.x, a0.y * n0.y, a0.z * n0.z, a0.w * n0.w);
    const float4 p1 = make_float4(a1.x * n1.x, a1.y * n1.y, a1.z * n1.z, a1.w * n1.w);
    if (has_inject) {
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            float iw[8];
            hc_load8<inject_kind>(inject.data + size_t(k) * inject.row_bytes, size_t(stream) * (H / 8) + t, iw);
            float idot = fmaf(iw[0], p0.x, fmaf(iw[1], p0.y, fmaf(iw[2], p0.z, iw[3] * p0.w)))
                       + fmaf(iw[4], p1.x, fmaf(iw[5], p1.y, fmaf(iw[6], p1.z, iw[7] * p1.w)));
            for (unsigned off = 16; off; off >>= 1) idot += __shfl_xor(idot, off, 32);
            if (lane == 0) ireduce[k][wave] = idot;
        }
    }
    float top = fmaxf(fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p0.z), fabsf(p0.w))),
                      fmaxf(fmaxf(fabsf(p1.x), fabsf(p1.y)), fmaxf(fabsf(p1.z), fabsf(p1.w))));
    top = fmaxf(top, __shfl_xor(top, 1, 32));
    top = fmaxf(top, __shfl_xor(top, 2, 32));
    const float inv_q = top > 0.0f ? 127.0f / top : 0.0f;
    uint32_t* st = q8_stage + (size_t(v) * 4u + size_t(stream)) * hc_wide_stream_words;
    st[2u * t] = hc_q8_pack4(p0, inv_q);
    st[2u * t + 1u] = hc_q8_pack4(p1, inv_q);
    if ((t & 3u) == 0u) reinterpret_cast<float*>(st + 512)[t >> 2] = top * (1.0f / 127.0f);
    __syncthreads();
    if (t == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += reduce[i];
        const float scale = 1.0f / sqrtf(total / float(H) + 1e-6f);
        inverse[size_t(v) * hc_decode_scratch<M> + stream] = scale;
        if (has_inject) {
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                float itot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) itot += ireduce[k][i];
                partial[size_t(v) * hc_decode_scratch<M> + size_t(stream) * S + R + k] = itot * scale;
            }
        }
    }
}

template<class M>
__global__ void __launch_bounds__(256) hc_q8_wide_down_kernel(
    Matrix down, const uint32_t* q8_stage, const float* inverse, float* partial, uint32_t vectors) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    static_assert(H == 2048 && R == 256, "Qwen4 H=2048 R=256 wide HC stage 2");
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t stream = blockIdx.x >> 5;   // 4 streams
    const uint32_t blk = blockIdx.x & 31u;     // 32 blocks x 8 rows = 256 rows
    const uint32_t row = blk * 8u + wave;
    const uint8_t* ptr = down.data + size_t(row) * down.row_bytes + size_t(stream) * 64u * 34u;
    float da, db;
    uint32_t qa[8], qb[8];
    hc_load_q8_block(ptr + lane * 34u, da, qa);
    hc_load_q8_block(ptr + (lane + 32u) * 34u, db, qb);
    const uint32_t v_chunk = (vectors + gridDim.y - 1u) / gridDim.y;
    const uint32_t v0 = blockIdx.y * v_chunk;
    const uint32_t v_end = (v0 + v_chunk < vectors) ? (v0 + v_chunk) : vectors;
    #pragma unroll 1
    for (uint32_t v = v0; v < v_end; ++v) {
        const uint32_t* st = q8_stage + (size_t(v) * 4u + size_t(stream)) * hc_wide_stream_words;
        const float* xd = reinterpret_cast<const float*>(st + 512);
        const uint4* x4a = reinterpret_cast<const uint4*>(st + lane * 8u);
        const uint4* x4b = reinterpret_cast<const uint4*>(st + (lane + 32u) * 8u);
        const uint4 xa0 = x4a[0], xa1 = x4a[1];
        int acca = 0;
        acca = gemv_dot_s8s8(qa[0], xa0.x, acca); acca = gemv_dot_s8s8(qa[1], xa0.y, acca);
        acca = gemv_dot_s8s8(qa[2], xa0.z, acca); acca = gemv_dot_s8s8(qa[3], xa0.w, acca);
        acca = gemv_dot_s8s8(qa[4], xa1.x, acca); acca = gemv_dot_s8s8(qa[5], xa1.y, acca);
        acca = gemv_dot_s8s8(qa[6], xa1.z, acca); acca = gemv_dot_s8s8(qa[7], xa1.w, acca);
        float sum = fmaf(da * xd[lane], float(acca), 0.0f);
        const uint4 xb0 = x4b[0], xb1 = x4b[1];
        int accb = 0;
        accb = gemv_dot_s8s8(qb[0], xb0.x, accb); accb = gemv_dot_s8s8(qb[1], xb0.y, accb);
        accb = gemv_dot_s8s8(qb[2], xb0.z, accb); accb = gemv_dot_s8s8(qb[3], xb0.w, accb);
        accb = gemv_dot_s8s8(qb[4], xb1.x, accb); accb = gemv_dot_s8s8(qb[5], xb1.y, accb);
        accb = gemv_dot_s8s8(qb[6], xb1.z, accb); accb = gemv_dot_s8s8(qb[7], xb1.w, accb);
        sum = fmaf(db * xd[lane + 32u], float(accb), sum);
        for (unsigned off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if (lane == 0) {
            const float sc = inverse[size_t(v) * hc_decode_scratch<M> + stream];
            partial[size_t(v) * hc_decode_scratch<M> + size_t(stream) * S + row] = sum * sc;
        }
    }
}
#endif

#if defined(__HIPCC__)
constexpr size_t hc_wmma_stream_tile_words = 64 * 144; // 64 groups * (16*8 xq + 16 xd) per (stream, 16-vec M-tile)
constexpr size_t hc_wmma_low_tile_words = 8 * 144;     // 8 groups * (16*8 xq + 16 xd) per 16-vec M-tile

typedef int hc_i32x2 __attribute__((ext_vector_type(2)));
typedef int hc_i32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hc_i32x8 hc_wmma_iu8(uint2 a, uint2 b, hc_i32x8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const hc_i32x2 va = {int(a.x), int(a.y)};
    const hc_i32x2 vb = {int(b.x), int(b.y)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, true, vb, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

// Stage 1 (HIP RDNA4 WMMA): per-(stream, vector) RMS + inject dots + 16-vector M-tile Q8_0 staging.
// Padding rows `v >= active_steps` zero-fill their M-tile stage entries and skip global reads.
template<class M, int inject_kind>
__global__ void __launch_bounds__(256) hc_q8_wide_quant_wmma_kernel(
    Matrix inject, bool has_inject, const float* x, const float* norm,
    uint32_t* q8_stage, float* partial, float* inverse,
    uint32_t vectors, uint32_t m_tiles, const E2BatchMeta* e2_meta) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    static_assert(H == 2048 && R == 256, "Qwen4 H=2048 R=256 wide HC WMMA stage 1");
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t stream = blockIdx.x;
    const uint32_t v = blockIdx.y;
    const uint32_t mt = v >> 4, vl = v & 15u;
    const uint32_t grp = t >> 2, sub_t = t & 3u;
    uint32_t* stage_mt = q8_stage + (size_t(stream) * size_t(m_tiles) + size_t(mt)) * hc_wmma_stream_tile_words;
    uint32_t* xq_dst = stage_mt + (size_t(grp) * 16u + size_t(vl)) * 8u;
    float* xd_dst = reinterpret_cast<float*>(stage_mt + 64u * 128u) + size_t(grp) * 16u + size_t(vl);
    const uint32_t active_steps = e2_meta ? min(vectors, e2_meta->total_steps) : vectors;
    if (v >= active_steps) {
        xq_dst[sub_t * 2u] = 0u;
        xq_dst[sub_t * 2u + 1u] = 0u;
        if (sub_t == 0u) *xd_dst = 0.0f;
        return;
    }
    __shared__ float reduce[8];
    __shared__ float ireduce[4][8];
    const float* ns = norm + size_t(stream) * H;
    const float4 n0 = gemv_load4(ns + t * 8u), n1 = gemv_load4(ns + t * 8u + 4u);
    const float* xs = x + size_t(v) * 4u * H + size_t(stream) * H + t * 8u;
    const float4 a0 = gemv_load4(xs), a1 = gemv_load4(xs + 4u);
    float sq = ((a0.x * a0.x + a0.y * a0.y) + (a0.z * a0.z + a0.w * a0.w))
             + ((a1.x * a1.x + a1.y * a1.y) + (a1.z * a1.z + a1.w * a1.w));
    for (unsigned off = 16; off; off >>= 1) sq += __shfl_xor(sq, off, 32);
    if (lane == 0) reduce[wave] = sq;
    const float4 p0 = make_float4(a0.x * n0.x, a0.y * n0.y, a0.z * n0.z, a0.w * n0.w);
    const float4 p1 = make_float4(a1.x * n1.x, a1.y * n1.y, a1.z * n1.z, a1.w * n1.w);
    if (has_inject) {
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            float iw[8];
            hc_load8<inject_kind>(inject.data + size_t(k) * inject.row_bytes, size_t(stream) * (H / 8) + t, iw);
            float idot = fmaf(iw[0], p0.x, fmaf(iw[1], p0.y, fmaf(iw[2], p0.z, iw[3] * p0.w)))
                       + fmaf(iw[4], p1.x, fmaf(iw[5], p1.y, fmaf(iw[6], p1.z, iw[7] * p1.w)));
            for (unsigned off = 16; off; off >>= 1) idot += __shfl_xor(idot, off, 32);
            if (lane == 0) ireduce[k][wave] = idot;
        }
    }
    float top = fmaxf(fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p0.z), fabsf(p0.w))),
                      fmaxf(fmaxf(fabsf(p1.x), fabsf(p1.y)), fmaxf(fabsf(p1.z), fabsf(p1.w))));
    top = fmaxf(top, __shfl_xor(top, 1, 32));
    top = fmaxf(top, __shfl_xor(top, 2, 32));
    const float inv_q = top > 0.0f ? 127.0f / top : 0.0f;
    xq_dst[sub_t * 2u] = hc_q8_pack4(p0, inv_q);
    xq_dst[sub_t * 2u + 1u] = hc_q8_pack4(p1, inv_q);
    if (sub_t == 0u) *xd_dst = top * (1.0f / 127.0f);
    __syncthreads();
    if (t == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += reduce[i];
        const float scale = 1.0f / sqrtf(total / float(H) + 1e-6f);
        inverse[size_t(v) * hc_decode_scratch<M> + stream] = scale;
        if (has_inject) {
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                float itot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) itot += ireduce[k][i];
                partial[size_t(v) * hc_decode_scratch<M> + size_t(stream) * S + R + k] = itot * scale;
            }
        }
    }
}

// Stage 2 (HIP RDNA4 WMMA): 0-ULP INT8 WMMA `down` projection (`gridDim = (64, m_tiles)`, 256 threads = 8 waves).
// One 16-vector M-tile per blockIdx.y keeps VGPRs low (<= 112 -> 2x occupancy, 0 B spill), executes a single
// `__syncthreads()`, skips pure-padding M-tiles immediately, and preserves exact `hc_decode_q8_partial`
// leaf FMA (`g` + `g+32`) and `xor 16 -> 8 -> 4 -> 2 -> 1` reduction order.
template<class M>
__global__ void __launch_bounds__(256) hc_q8_wide_down_wmma_kernel(
    Matrix down, const uint32_t* q8_stage, const float* inverse, float* partial,
    uint32_t vectors, uint32_t m_tiles, const E2BatchMeta* e2_meta) { SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    static_assert(H == 2048 && R == 256, "Qwen4 H=2048 R=256 wide HC WMMA stage 2");
    const uint32_t active_steps = e2_meta ? min(vectors, e2_meta->total_steps) : vectors;
    const uint32_t active_m_tiles = (active_steps + 15u) >> 4;
    const uint32_t mt = blockIdx.y;
    if (mt >= active_m_tiles) return;

    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t r = lane & 15u, g = lane >> 4;
    const uint32_t stream = blockIdx.x >> 4; // 0..3
    const uint32_t tile = blockIdx.x & 15u;  // 0..15 (16 rows/block -> 256 rows)
    const uint32_t row = tile * 16u + r;
    const uint8_t* ptr = down.data + size_t(row) * down.row_bytes + size_t(stream) * 64u * 34u;
    const uint32_t* stage_mt = q8_stage + (size_t(stream) * size_t(m_tiles) + size_t(mt)) * hc_wmma_stream_tile_words;
    const float* xd_mt = reinterpret_cast<const float*>(stage_mt + 64u * 128u);

    auto run_grp = [&](uint32_t grp, float (&dst)[8], bool accum_fma) {
        const uint8_t* blk = ptr + size_t(grp) * 34u;
        const float dw = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
        const hc_word2 wl = hc_load_word2(blk + 2u + size_t(g) * 8u);
        const hc_word2 wh = hc_load_word2(blk + 18u + size_t(g) * 8u);
        const uint2 w_lo = make_uint2(wl[0], wl[1]);
        const uint2 w_hi = make_uint2(wh[0], wh[1]);
        const uint32_t* pa = stage_mt + (size_t(grp) * 16u + size_t(r)) * 8u + size_t(g) * 2u;
        const uint2 a_lo = *reinterpret_cast<const uint2*>(pa);
        const uint2 a_hi = *reinterpret_cast<const uint2*>(pa + 4u);
        hc_i32x8 dot = {};
        dot = hc_wmma_iu8(a_lo, w_lo, dot);
        dot = hc_wmma_iu8(a_hi, w_hi, dot);
        const float* pxd = xd_mt + size_t(grp) * 16u + size_t(g) * 8u;
        const float4 d0 = *reinterpret_cast<const float4*>(pxd);
        const float4 d1 = *reinterpret_cast<const float4*>(pxd + 4u);
        float dd[8];
        {
            #pragma clang fp contract(off)
            dd[0] = dw * d0.x; dd[1] = dw * d0.y; dd[2] = dw * d0.z; dd[3] = dw * d0.w;
            dd[4] = dw * d1.x; dd[5] = dw * d1.y; dd[6] = dw * d1.z; dd[7] = dw * d1.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = fmaf(dd[i], float(dot[i]), accum_fma ? dst[i] : 0.0f);
        }
    };

    float acc0[8] = {}, acc1[8] = {}, acc2[8] = {};
    run_grp(wave, acc0, false);
    run_grp(wave + 32u, acc0, true);
    __builtin_amdgcn_sched_barrier(0);
    run_grp(wave + 16u, acc1, false);
    run_grp(wave + 48u, acc1, true);
    {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc0[i] = acc0[i] + acc1[i];
    }
    __builtin_amdgcn_sched_barrier(0);

    run_grp(wave + 8u, acc1, false);
    run_grp(wave + 40u, acc1, true);
    __builtin_amdgcn_sched_barrier(0);
    run_grp(wave + 24u, acc2, false);
    run_grp(wave + 56u, acc2, true);
    {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc0[i] = acc0[i] + (acc1[i] + acc2[i]);
    }

    __shared__ float s_red[8][8][32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_red[wave][i][lane] = acc0[i];
    __syncthreads();

    const uint32_t v = mt * 16u + g * 8u + wave;
    if (v < active_steps) {
        #pragma clang fp contract(off)
        const float a0 = s_red[0][wave][lane] + s_red[4][wave][lane];
        const float a1 = s_red[1][wave][lane] + s_red[5][wave][lane];
        const float a2 = s_red[2][wave][lane] + s_red[6][wave][lane];
        const float a3 = s_red[3][wave][lane] + s_red[7][wave][lane];
        const float sum = (a0 + a2) + (a1 + a3);
        const float sc = inverse[size_t(v) * hc_decode_scratch<M> + stream];
        partial[size_t(v) * hc_decode_scratch<M> + size_t(stream) * S + row] = sum * sc;
    }
#else
    (void)down; (void)q8_stage; (void)inverse; (void)partial; (void)vectors; (void)m_tiles; (void)e2_meta;
#endif
}

// Stage 3a (HIP RDNA4 WMMA): 4-stream mean + SiLU + inject outputs + 16-vector M-tile low-rank Q8_0 staging.
template<class M>
__global__ void __launch_bounds__(256) hc_q8_wide_low_wmma_kernel(
    bool has_inject, const float* partial, uint32_t* low_stage, float* output, size_t output_stride,
    uint32_t vectors, const E2BatchMeta* e2_meta) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    const uint32_t v = blockIdx.x, t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t mt = v >> 4, vl = v & 15u;
    uint32_t* stage_mt = low_stage + size_t(mt) * hc_wmma_low_tile_words;
    uint32_t* xq_dst = stage_mt + (size_t(wave) * 16u + size_t(vl)) * 8u;
    float* xd_dst = reinterpret_cast<float*>(stage_mt + 8u * 128u) + size_t(wave) * 16u + size_t(vl);
    const uint32_t active_steps = e2_meta ? min(vectors, e2_meta->total_steps) : vectors;
    if (v >= active_steps) {
        if ((lane & 3u) == 0u) xq_dst[lane >> 2] = 0u;
        if (lane == 0u) *xd_dst = 0.0f;
        if (has_inject && v < vectors && t < 4u) output[size_t(v) * output_stride + H + t] = 0.0f;
        return;
    }
    const float* own = partial + size_t(v) * hc_decode_scratch<M>;
    const float mean = ((own[t] + own[S + t]) + (own[2u * S + t] + own[3u * S + t])) * 0.25f;
    const float lv = mean * hc_sigmoid(mean);
    float top = fabsf(lv);
    top = fmaxf(top, __shfl_xor(top, 16, 32));
    top = fmaxf(top, __shfl_xor(top, 8, 32));
    top = fmaxf(top, __shfl_xor(top, 4, 32));
    top = fmaxf(top, __shfl_xor(top, 2, 32));
    top = fmaxf(top, __shfl_xor(top, 1, 32));
    const float inv_q = top > 0.0f ? 127.0f / top : 0.0f;
    const uint32_t b = uint32_t(int(rintf(lv * inv_q)) & 255);
    const uint32_t b1 = __shfl_down(b, 1, 32);
    const uint32_t b2 = __shfl_down(b, 2, 32);
    const uint32_t b3 = __shfl_down(b, 3, 32);
    if ((lane & 3u) == 0u) xq_dst[lane >> 2] = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (lane == 0u) *xd_dst = top * (1.0f / 127.0f);
    if (has_inject && t < 4u) {
        const size_t k = R + t;
        const float val = (own[k] + own[S + k]) + (own[2u * S + k] + own[3u * S + k]);
        output[size_t(v) * output_stride + H + t] = 2.0f * hc_sigmoid(val * 0.25f);
    }
}

// Stage 3b (HIP RDNA4 WMMA): 0-ULP INT8 WMMA `up` projection + fused HcCopy / HcCopyBatch + 4-stream gated mix.
// Grid: `dim3(columns/16 + copy_blocks, m_tiles)` (one 16-vector M-tile per blockIdx.y -> low VGPRs, 0 B spill).
// Preserves exact non-FMA `(d * ld) * float(acc)`, `xor 4 -> 2 -> 1`, and 4-stream `(val0+val1)+(val2+val3)` via
// `#pragma clang fp contract(off)` on plain `*` / `+` operators so LLVM cannot contract into FMA across streams.
template<class M>
__global__ void __launch_bounds__(256) hc_q8_wide_finish_wmma_kernel(
    Matrix up, const uint32_t* low_stage, const float* inverse,
    const float* x, const float* norm, float* output, size_t output_stride,
    uint32_t vectors, const E2BatchMeta* e2_meta,
    HcCopy copy, HcCopyBatch batch_copy) { SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr size_t H = M::hidden, R = M::hc_rank;
    static_assert(H == 2048 && R == 256, "Qwen4 H=2048 R=256 wide HC WMMA stage 3");
    if (batch_copy.stat && blockIdx.x >= batch_copy.first_block) {
        if (blockIdx.y == 0u) {
            const uint32_t s = blockIdx.x - batch_copy.first_block;
            if (s < batch_copy.meta->num_slots) {
                const uint32_t slot = batch_copy.meta->slots[s].slot_id;
                const float4* src = reinterpret_cast<const float4*>(batch_copy.stat->gdn[batch_copy.layer_idx][slot].conv);
                float4* dst = reinterpret_cast<float4*>(batch_copy.snap_base + size_t(s) * batch_copy.snap_stride_floats);
                const size_t count4 = batch_copy.snap_stride_floats / 4;
                for (size_t i = threadIdx.x; i < count4; i += blockDim.x) dst[i] = src[i];
            }
        }
        return;
    }
    if (copy.count && blockIdx.x >= copy.first_block) {
        if (blockIdx.y == 0u) (void)hc_copy_block(copy);
        return;
    }

    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t r = lane & 15u, g = lane >> 4;
    const uint32_t col = blockIdx.x * 16u + r;
    const uint32_t mt = blockIdx.y;
    const uint32_t active_steps = e2_meta ? min(vectors, e2_meta->total_steps) : vectors;
    const uint32_t active_m_tiles = (active_steps + 15u) >> 4;
    const uint32_t v = mt * 16u + g * 8u + wave;

    if (mt >= active_m_tiles) {
        if (v < vectors) output[size_t(v) * output_stride + col] = 0.0f;
        return;
    }

    const uint32_t stream = wave >> 1;   // 0..3
    const uint32_t half_sub = wave & 1u; // 0: subs {0,4,2,6}; 1: subs {1,5,3,7}
    const uint8_t* ptr = up.data + (size_t(stream) * H + size_t(col)) * up.row_bytes;
    const uint32_t* stage_mt = low_stage + size_t(mt) * hc_wmma_low_tile_words;
    const float* xd_mt = reinterpret_cast<const float*>(stage_mt + 8u * 128u);

    auto run_sub = [&](uint32_t sub, float (&dst)[8], bool add_plain) {
        const uint8_t* blk = ptr + size_t(sub) * 34u;
        const float dw = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
        const hc_word2 wl = hc_load_word2(blk + 2u + size_t(g) * 8u);
        const hc_word2 wh = hc_load_word2(blk + 18u + size_t(g) * 8u);
        const uint2 w_lo = make_uint2(wl[0], wl[1]);
        const uint2 w_hi = make_uint2(wh[0], wh[1]);
        const uint32_t* pa = stage_mt + (size_t(sub) * 16u + size_t(r)) * 8u + size_t(g) * 2u;
        const uint2 a_lo = *reinterpret_cast<const uint2*>(pa);
        const uint2 a_hi = *reinterpret_cast<const uint2*>(pa + 4u);
        hc_i32x8 dot = {};
        dot = hc_wmma_iu8(a_lo, w_lo, dot);
        dot = hc_wmma_iu8(a_hi, w_hi, dot);
        const float* pxd = xd_mt + size_t(sub) * 16u + size_t(g) * 8u;
        const float4 d0 = *reinterpret_cast<const float4*>(pxd);
        const float4 d1 = *reinterpret_cast<const float4*>(pxd + 4u);
        {
            #pragma clang fp contract(off)
            const float dd[8] = {dw * d0.x, dw * d0.y, dw * d0.z, dw * d0.w,
                                 dw * d1.x, dw * d1.y, dw * d1.z, dw * d1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float term = dd[i] * float(dot[i]);
                dst[i] = add_plain ? (dst[i] + term) : term;
            }
        }
    };

    float acc0[8] = {}, acc1[8] = {};
    run_sub(half_sub, acc0, false);
    run_sub(half_sub + 4u, acc0, true);
    run_sub(half_sub + 2u, acc1, false);
    run_sub(half_sub + 6u, acc1, true);
    {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc0[i] = acc0[i] + acc1[i];
    }

    __shared__ float s_red[8][8][32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_red[wave][i][lane] = acc0[i];
    __syncthreads();

    if (v < active_steps) {
        float tot0, tot1, tot2, tot3;
        {
            #pragma clang fp contract(off)
            tot0 = s_red[0][wave][lane] + s_red[1][wave][lane];
            tot1 = s_red[2][wave][lane] + s_red[3][wave][lane];
            tot2 = s_red[4][wave][lane] + s_red[5][wave][lane];
            tot3 = s_red[6][wave][lane] + s_red[7][wave][lane];
        }
        const float sig0 = hc_sigmoid(tot0);
        const float sig1 = hc_sigmoid(tot1);
        const float sig2 = hc_sigmoid(tot2);
        const float sig3 = hc_sigmoid(tot3);
        const float* inv_v = inverse + size_t(v) * hc_decode_scratch<M>;
        const float* xv = x + size_t(v) * 4u * H + col;
        const float nr0 = norm[col];
        const float nr1 = norm[H + col];
        const float nr2 = norm[2u * H + col];
        const float nr3 = norm[3u * H + col];
        {
            #pragma clang fp contract(off)
            const float val0 = sig0 * (xv[0] * inv_v[0] * nr0);
            const float val1 = sig1 * (xv[H] * inv_v[1] * nr1);
            const float val2 = sig2 * (xv[2u * H] * inv_v[2] * nr2);
            const float val3 = sig3 * (xv[3u * H] * inv_v[3] * nr3);
            const float value = (val0 + val1) + (val2 + val3);
            output[size_t(v) * output_stride + col] = value * 0.25f;
        }
    } else if (v < vectors) {
        output[size_t(v) * output_stride + col] = 0.0f;
    }
#else
    (void)up; (void)low_stage; (void)inverse; (void)x; (void)norm; (void)output; (void)output_stride;
    (void)vectors; (void)e2_meta; (void)copy; (void)batch_copy;
#endif
}
#else
template<class M>
__global__ void __launch_bounds__(256) hc_q8_wide_low_cuda_kernel(
    bool has_inject, const float* partial, float* low_stage, float* output, size_t output_stride) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank, S = hc_decode_stride<M>;
    const uint32_t v = blockIdx.x, t = threadIdx.x;
    const float* own = partial + size_t(v) * hc_decode_scratch<M>;
    const float mean = ((own[t] + own[S + t]) + (own[2u * S + t] + own[3u * S + t])) * 0.25f;
    low_stage[size_t(v) * R + t] = mean * hc_sigmoid(mean);
    if (has_inject && t < 4u) {
        const size_t k = R + t;
        const float val = (own[k] + own[S + k]) + (own[2u * S + k] + own[3u * S + k]);
        output[size_t(v) * output_stride + H + t] = 2.0f * hc_sigmoid(val * 0.25f);
    }
}

template<class M>
__global__ void __launch_bounds__(256) hc_q8_wide_finish_cuda_kernel(
    Matrix up, const float* low_stage, const float* inverse,
    const float* x, const float* norm, float* output, size_t output_stride,
    uint32_t vectors, HcCopy copy) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, R = M::hc_rank;
    constexpr uint32_t row_bytes = 272u;
    constexpr uint32_t stream_stride_u32 = 548u;
    static_assert(H == 2048 && R == 256, "Qwen4 H=2048 R=256 wide CUDA HC stage 3");
    if (copy.count && blockIdx.x >= copy.first_block) {
        if (blockIdx.y == 0u) (void)hc_copy_block(copy);
        return;
    }
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t ls = t >> 6, lt = t & 63u;
    const uint4* up_src = reinterpret_cast<const uint4*>(up.data + (size_t(ls) * H + size_t(blockIdx.x) * 8u) * row_bytes);
    __shared__ __align__(16) uint32_t up_lds[4][stream_stride_u32];
    uint4* up_dst = reinterpret_cast<uint4*>(up_lds[ls]);
    up_dst[lt] = up_src[lt];
    up_dst[64u + lt] = up_src[64u + lt];
    if (lt < 8u) up_dst[128u + lt] = up_src[128u + lt];
    __syncthreads();

    const uint32_t stream = lane >> 3, sub = lane & 7u;
    const uint32_t col = blockIdx.x * 8u + wave;
    const size_t row = size_t(stream) * H + col;
    const float nr = (sub == 0u) ? norm[row] : 0.0f;
    const uint32_t byte_off = wave * row_bytes + sub * 34u;
    const uint32_t* wptr = &up_lds[stream][byte_off >> 2];
    const bool odd = (sub & 1u) != 0u;
    uint32_t w_words[8];
    uint32_t w_prev = wptr[0];
    const float d = gemv_half(odd ? (w_prev >> 16) : w_prev);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w_cur = wptr[i + 1];
        w_words[i] = odd ? w_cur : __funnelshift_r(w_prev, w_cur, 16);
        w_prev = w_cur;
    }
    const uint32_t v_chunk = (vectors + gridDim.y - 1u) / gridDim.y;
    const uint32_t v0 = blockIdx.y * v_chunk;
    const uint32_t v_end = (v0 + v_chunk < vectors) ? (v0 + v_chunk) : vectors;
    #pragma unroll 1
    for (uint32_t v = v0; v < v_end; ++v) {
        const float* lv = low_stage + size_t(v) * R + size_t(sub) * 32u;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t p = w_words[i];
            const float4 a = *reinterpret_cast<const float4*>(lv + uint32_t(i) * 4u);
            dot = fmaf(float(int8_t(uint8_t(p))), a.x, dot);
            dot = fmaf(float(int8_t(uint8_t(p >> 8))), a.y, dot);
            dot = fmaf(float(int8_t(uint8_t(p >> 16))), a.z, dot);
            dot = fmaf(float(int8_t(uint8_t(p >> 24))), a.w, dot);
        }
        float total = d * dot;
        total += __shfl_xor(total, 4, 32);
        total += __shfl_xor(total, 2, 32);
        total += __shfl_xor(total, 1, 32);
        float value = 0.0f;
        if (sub == 0u) {
            const float inv = inverse[size_t(v) * hc_decode_scratch<M> + stream];
            value = hc_sigmoid(total) * (x[size_t(v) * 4u * H + row] * inv * nr);
        }
        value += __shfl_xor(value, 8, 32);
        value += __shfl_xor(value, 16, 32);
        if (lane == 0u) output[size_t(v) * output_stride + col] = value * 0.25f;
    }
}
#endif

// Qwen4 multi-row HyperConnection supporting up to 64 vectors (`qwen_verify_max`):
// - `vectors <= 8`: dispatches directly to `hc_decode()` (V=1..8 untouched), returns `false`.
// - `9..=64`: 0-ULP RDNA4 INT8 WMMA path on HIP (returns `true` iff `batch_copy` was fused into
//   stage 3b) or 0-ULP wide path on CUDA (returns `false`); otherwise 8-row chunks (returns `false`).
template<class M>
bool hc_decode_qwen(Device& d, const Matrix* matrices, bool has_inject, const float* x, float* scratch, float* output,
                    size_t vectors = 1, size_t output_stride = M::hidden + 4, const HcCopy& copy = {},
                    const E2BatchMeta* e2_meta = nullptr, const HcCopyBatch* batch_copy = nullptr) {
    if (copy.count && batch_copy && batch_copy->stat) {
        throw std::runtime_error("hc_decode_qwen: copy and batch_copy are mutually exclusive");
    }
    if (vectors <= 8) {
        hc_decode<M>(d, matrices, has_inject, x, scratch, output, vectors, output_stride, copy);
        return false;
    }
    if (vectors > 64) throw std::runtime_error("invalid Straydog Qwen HyperConnection vector count");
    if constexpr (M::id == Qwen4::id) {
        const Matrix& down = matrices[1];
        const Matrix& up = matrices[2];
        const Matrix inject = has_inject ? matrices[3] : matrices[1];
        const size_t m_tiles = (vectors + 15) / 16;
        const size_t needed_stage_bytes =
#if defined(__HIPCC__)
            m_tiles * 4 * hc_wmma_stream_tile_words * sizeof(uint32_t);
#else
            vectors * 4 * hc_wide_stream_words * sizeof(uint32_t);
#endif
        const bool backend_ok =
#if defined(__HIPCC__)
            d.rdna4;
#else
            up.row_bytes == 272 && (reinterpret_cast<uintptr_t>(up.data) & 15u) == 0u;
#endif
        if (backend_ok && hc_q8_enabled() && d.q8_stage &&
            d.q8_stage_bytes >= needed_stage_bytes &&
            d.stream != d.side_stream && d.stream != d.helper_stream &&
            down.kind == 8 && up.kind == 8 && (!has_inject || inject.kind == 0 || inject.kind == 30)) {
            const float* norm = reinterpret_cast<const float*>(matrices[0].data);
            float* partial = scratch;
            float* inverse = scratch + 4 * hc_decode_stride<M>;
            constexpr unsigned columns = unsigned(M::hidden);
#if defined(__HIPCC__)
            const unsigned padded_vecs = unsigned(m_tiles * 16);
            if (has_inject && inject.kind == 0)
                hc_q8_wide_quant_wmma_kernel<M, 0><<<dim3(4u, padded_vecs), 256, 0, d.stream>>>(
                    inject, true, x, norm, d.q8_stage, partial, inverse, uint32_t(vectors), uint32_t(m_tiles), e2_meta);
            else
                hc_q8_wide_quant_wmma_kernel<M, 30><<<dim3(4u, padded_vecs), 256, 0, d.stream>>>(
                    inject, has_inject, x, norm, d.q8_stage, partial, inverse, uint32_t(vectors), uint32_t(m_tiles), e2_meta);
            hc_q8_wide_down_wmma_kernel<M><<<dim3(64u, unsigned(m_tiles)), 256, 0, d.stream>>>(
                down, d.q8_stage, inverse, partial, uint32_t(vectors), uint32_t(m_tiles), e2_meta);
            hc_q8_wide_low_wmma_kernel<M><<<padded_vecs, 256, 0, d.stream>>>(
                has_inject, partial, d.q8_stage, output, output_stride, uint32_t(vectors), e2_meta);
            const bool fused_batch = batch_copy && batch_copy->stat != nullptr;
            HcCopy own = copy;
            HcCopyBatch own_batch = fused_batch ? *batch_copy : HcCopyBatch{};
            const unsigned main_blocks = columns / 16u;
            unsigned copy_blocks = 0u;
            if (fused_batch) {
                own.count = 0u;
                own_batch.first_block = main_blocks;
                copy_blocks = unsigned(E2StaticTable::max_slots);
            } else if (own.count) {
                own.first_block = main_blocks;
                copy_blocks = 4u;
            }
            hc_q8_wide_finish_wmma_kernel<M><<<dim3(main_blocks + copy_blocks, unsigned(m_tiles)), 256, 0, d.stream>>>(
                up, d.q8_stage, inverse, x, norm, output, output_stride, uint32_t(vectors), e2_meta,
                own, own_batch);
            check(hipGetLastError());
            return fused_batch;
#else
            if (has_inject && inject.kind == 0)
                hc_q8_wide_quant_kernel<M, 0><<<dim3(4u, unsigned(vectors)), 256, 0, d.stream>>>(
                    inject, true, x, norm, d.q8_stage, partial, inverse);
            else
                hc_q8_wide_quant_kernel<M, 30><<<dim3(4u, unsigned(vectors)), 256, 0, d.stream>>>(
                    inject, has_inject, x, norm, d.q8_stage, partial, inverse);
            const unsigned v_tiles = vectors > 16 ? 2u : 1u;
            hc_q8_wide_down_kernel<M><<<dim3(128u, v_tiles), 256, 0, d.stream>>>(
                down, d.q8_stage, inverse, partial, uint32_t(vectors));
            const unsigned copy_blocks = copy.count ? 4u : 0u;
            HcCopy own_wide = copy;
            own_wide.first_block = columns / 8u;
            float* low_f = reinterpret_cast<float*>(d.q8_stage);
            hc_q8_wide_low_cuda_kernel<M><<<unsigned(vectors), 256, 0, d.stream>>>(
                has_inject, partial, low_f, output, output_stride);
            hc_q8_wide_finish_cuda_kernel<M><<<dim3(columns / 8u + copy_blocks, v_tiles), 256, 0, d.stream>>>(
                up, low_f, inverse, x, norm, output, output_stride, uint32_t(vectors), own_wide);
            check(hipGetLastError());
            return false;
#endif
        }
    }
    for (size_t off = 0; off < vectors; off += 8) {
        const size_t chunk = std::min<size_t>(8, vectors - off);
        hc_decode<M>(d, matrices, has_inject, x + off * 4 * M::hidden, scratch,
                     output + off * output_stride, chunk, output_stride, off == 0 ? copy : HcCopy{});
    }
    return false;
}

