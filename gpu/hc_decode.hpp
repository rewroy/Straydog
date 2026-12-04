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

