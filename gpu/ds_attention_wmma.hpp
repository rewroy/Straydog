// DeepSeek-V4.1's sparse attention over a prompt pass's rows in FP16 mode (RDNA4): its two products
// through WMMA, every head of a row in one block, so a row's keys are read once a block rather than
// once per group of heads (the F32 kernels read them two to four times, and their F32 FMA loops
// ran at a tenth of the device's rate). The scores Q K^T and the weighted sums P V take FP16
// operands and sum in F32, as the pass's other products do; the softmax stays F32. The scores and
// each chunk's maximum and sum are laid out as op_attention_scores_kernel's (chunks of
// ds_attention_chunk keys), the output as op_attention_output_kernel's.
#pragma once

#if defined(__HIPCC__)
constexpr int ds_attention_chunk = 64;   // keys a scores block takes: four waves of 16
constexpr int ds_attention_lds = 72;     // halves an LDS row of 64 values takes (16-byte rows, fewer bank conflicts)

// Eight F32 values as FP16 (round to nearest).
__device__ __forceinline__ moe_half8 ds_half8(float4 a, float4 b) {
    return moe_half8{_Float16(a.x), _Float16(a.y), _Float16(a.z), _Float16(a.w), _Float16(b.x), _Float16(b.y), _Float16(b.z),
                     _Float16(b.w)};
}

// Scores: grid (chunks of ds_attention_chunk keys, rows), 128 threads; HM tiles of 16 heads (all a
// row's). Wave w takes keys 16w.. of the chunk for every head. The next 64 columns of q and of the
// keys load into registers while the current ones' products run (LDS in two buffers).
// With PREPARED, the queries are ds_attention_query_rows's FP16 rows (`prepared`), not q's: the same values. With BUFFERS 1, the
// LDS holds one stage (the next waits in registers until every wave has read the current one): half the LDS, more blocks a WGP.
template<int HM, bool PREPARED = false, int BUFFERS = 2>
__global__ void __launch_bounds__(128) ds_attention_scores_wmma(
        const float* q, const float* raw, size_t raw_rows, const int32_t* positions, size_t window, const float* compressed,
        const int32_t* selected, size_t selections, size_t heads, size_t dim, float scale, size_t pairs, const double2* forward,
        size_t stride, float* scores, float2* partial, const _Float16* prepared = nullptr) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int S = 64, L = ds_attention_lds, H = HM * 16, QG = H * 8 / 128, KG = ds_attention_chunk * 8 / 128;
    const size_t row = blockIdx.y, chunk = blockIdx.x, chunks = gridDim.x;
    const int64_t p = positions[row];
    const int64_t first = p - int64_t(window) + 1 < 0 ? 0 : p - int64_t(window) + 1;
    const size_t raw_count = size_t(p - first + 1), total = raw_count + selections;
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32, half = lane / 16;
    __shared__ __attribute__((aligned(16))) _Float16 qs[BUFFERS][H][L];
    __shared__ __attribute__((aligned(16))) _Float16 ks[BUFFERS][ds_attention_chunk][L];
    __shared__ const float* keys[ds_attention_chunk];
    __shared__ double turns[64][2];   // the row's rotation per rope pair
    __shared__ float2 reduce[4][H];
    if (!PREPARED)
        for (size_t pair = t; pair < pairs; pair += blockDim.x) {
            const double2 g = forward[row * pairs + pair];
            turns[pair][0] = g.x;
            turns[pair][1] = g.y;
        }
    if (t < ds_attention_chunk)
        keys[t] = attention_key(chunk * ds_attention_chunk + t, raw_count, first, raw, raw_rows, compressed, selected + row * selections,
                                total, dim);
    __syncthreads();
    const size_t rotated = dim - 2 * pairs;
    const float* row_q = q + row * heads * dim;
    // A thread's eight q values of a head (rotated past `rotated`) and eight values of a key.
    float4 qa[QG][2], ka[KG][2];
    moe_half8 qh[QG];
    auto load = [&](size_t d0) {
        #pragma unroll
        for (int g = 0; g < QG; ++g) {
            const unsigned at = t + g * 128, h = at / 8, c0 = (at % 8) * 8;
            if (PREPARED) {
                qh[g] = h < heads ? *reinterpret_cast<const moe_half8*>(prepared + (row * heads + h) * dim + d0 + c0) : moe_half8{};
                continue;
            }
            qa[g][0] = qa[g][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (h >= heads) continue;
            const float* source = row_q + h * dim + d0 + c0;
            if (d0 + c0 + 8 <= rotated) {
                qa[g][0] = reinterpret_cast<const float4*>(source)[0];
                qa[g][1] = reinterpret_cast<const float4*>(source)[1];
            } else {
                float x[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const size_t c = d0 + c0 + j;
                    if (c < rotated) { x[j] = row_q[h * dim + c]; continue; }
                    const size_t pair = (c - rotated) / 2;
                    const double a = row_q[h * dim + rotated + 2 * pair], b = row_q[h * dim + rotated + 2 * pair + 1];
                    const double cs = turns[pair][0], sn = turns[pair][1];
                    x[j] = (c - rotated) % 2 == 0 ? float(a * cs - b * sn) : float(a * sn + b * cs);
                }
                qa[g][0] = make_float4(x[0], x[1], x[2], x[3]);
                qa[g][1] = make_float4(x[4], x[5], x[6], x[7]);
            }
        }
        #pragma unroll
        for (int g = 0; g < KG; ++g) {
            const unsigned at = t + g * 128, k = at / 8, c0 = (at % 8) * 8;
            const float* key = keys[k];
            ka[g][0] = state_float4(key, d0 + c0);
            ka[g][1] = state_float4(key, d0 + c0 + 4);
        }
    };
    auto store = [&](int buffer) {
        #pragma unroll
        for (int g = 0; g < QG; ++g) {
            const unsigned at = t + g * 128;
            *reinterpret_cast<moe_half8*>(&qs[buffer][at / 8][(at % 8) * 8]) = PREPARED ? qh[g] : ds_half8(qa[g][0], qa[g][1]);
        }
        #pragma unroll
        for (int g = 0; g < KG; ++g) {
            const unsigned at = t + g * 128;
            *reinterpret_cast<moe_half8*>(&ks[buffer][at / 8][(at % 8) * 8]) = ds_half8(ka[g][0], ka[g][1]);
        }
    };
    moe_float8 acc[HM] = {};
    load(0);
    store(0);
    __syncthreads();
    const size_t steps = dim / S;
    for (size_t step = 0; step < steps; ++step) {
        const int buffer = BUFFERS == 2 ? int(step & 1) : 0;
        if (step + 1 < steps) load((step + 1) * S);
        #pragma unroll
        for (int kk = 0; kk < S; kk += 16) {
            const moe_half8 b = *reinterpret_cast<const moe_half8*>(&ks[buffer][wave * 16 + lane % 16][kk + 8 * half]);
            #pragma unroll
            for (int m = 0; m < HM; ++m) {
                const moe_half8 a = *reinterpret_cast<const moe_half8*>(&qs[buffer][m * 16 + lane % 16][kk + 8 * half]);
                acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[m]);
            }
        }
        if (BUFFERS == 1) {
            // (every wave past its reads of the stage before it is overwritten)
            if (step + 1 < steps) {
                __syncthreads();
                store(0);
            }
        } else if (step + 1 < steps) {
            store(buffer ^ 1);
        }
        __syncthreads();
    }
    // acc[m][i]: head m * 16 + half * 8 + i, this lane's key. Each half of the wave reduces its 16
    // keys per head; the waves' maxima and sums combine below.
    const unsigned key = wave * 16 + lane % 16;
    const size_t index = chunk * ds_attention_chunk + key;
    const bool valid = keys[key] != nullptr;
    #pragma unroll
    for (int m = 0; m < HM; ++m)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned head = m * 16 + half * 8 + i;
            const float score = valid ? acc[m][i] * scale : -INFINITY;
            if (head < heads && index < total) scores[(row * heads + head) * stride + index] = score;
            float top = score;
            for (unsigned offset = 8; offset; offset /= 2) top = fmaxf(top, __shfl_xor(top, offset, 32));
            float sum = valid ? expf(score - top) : 0.0f;
            for (unsigned offset = 8; offset; offset /= 2) sum += __shfl_xor(sum, offset, 32);
            if (lane % 16 == 0) reduce[wave][head] = make_float2(top, sum);
        }
    __syncthreads();
    if (t < H && t < heads) {
        float top = -INFINITY;
        for (int w = 0; w < 4; ++w) top = fmaxf(top, reduce[w][t].x);
        float sum = 0.0f;
        if (top != -INFINITY)
            for (int w = 0; w < 4; ++w)
                if (reduce[w][t].y > 0.0f) sum += reduce[w][t].y * expf(reduce[w][t].x - top);
        partial[(row * heads + t) * chunks + chunk] = make_float2(top, sum);
    }
#endif
}

// A row's softmax, once: each head's denominator into its first partial's x, each score into its weight (0 past a masked key), in place.
// The output's blocks of a row then read them: a row has dim / 64 blocks, and each computing them was most of what they did.
// Grid (1, rows) for prefill, or (HM * 4, rows) for small decode/verify rows (4 heads per block) so CUs stay saturated.
template<int HM>
__global__ void __launch_bounds__(256) ds_attention_weights_wmma(
        float* scores, float2* partial, size_t chunks, const int32_t* positions, size_t window, size_t selections, const float* sinks,
        size_t heads, size_t stride) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int H = HM * 16;
    const size_t row = blockIdx.y;
    const size_t per_block = (heads + gridDim.x - 1) / gridDim.x;
    const size_t h0 = size_t(blockIdx.x) * per_block;
    if (h0 >= heads) return;
    const size_t h_count = std::min(per_block, heads - h0);
    const int64_t p = positions[row];
    const int64_t first = p - int64_t(window) + 1 < 0 ? 0 : p - int64_t(window) + 1;
    const size_t total = size_t(p - first + 1) + selections;
    const unsigned t = threadIdx.x;
    __shared__ float tops[H];
    if (t < h_count) {
        const size_t h = h0 + t;
        float2* parts = partial + (row * heads + h) * chunks;
        float top = sinks[h];
        for (size_t c = 0; c < chunks; ++c) top = fmaxf(top, parts[c].x);
        float denominator = expf(sinks[h] - top);
        for (size_t c = 0; c < chunks; ++c)
            if (parts[c].y > 0.0f) denominator += parts[c].y * expf(parts[c].x - top);
        tops[t] = top;
        parts[0].x = denominator;
    }
    __syncthreads();
    for (size_t at = t; at < h_count * total; at += blockDim.x) {
        const size_t lh = at / total, k = at % total;
        float& score = scores[(row * heads + h0 + lh) * stride + k];
        score = score == -INFINITY ? 0.0f : expf(score - tops[lh]);
    }
#endif
}

// Weighted sums: grid (dim / 64, rows), 128 threads, every head of the row (HM tiles of 16); wave w
// takes columns d0 + 16w ... Keys go 64 a stage: the next stage's weights and values load into
// registers while the current one's products run (LDS in two buffers). Dynamic LDS: the row's key
// addresses. `weights` and `partial` as ds_attention_weights_wmma leaves them.
// With BUFFERS 1, the LDS holds one stage, as ds_attention_scores_wmma's.
template<int HM, int BUFFERS = 2>
__global__ void __launch_bounds__(128) ds_attention_output_wmma(
        const float* weights, const float2* partial, size_t chunks, const float* raw, size_t raw_rows, const int32_t* positions,
        size_t window, const float* compressed, const int32_t* selected, size_t selections, size_t heads,
        size_t dim, size_t pairs, const double2* inverse, size_t stride, float* out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int H = HM * 16, KS = 64, L = ds_attention_lds, PW = H * KS / 128;
    const size_t row = blockIdx.y, d0 = size_t(blockIdx.x) * 64;
    const int64_t p = positions[row];
    const int64_t first = p - int64_t(window) + 1 < 0 ? 0 : p - int64_t(window) + 1;
    const size_t raw_count = size_t(p - first + 1), total = raw_count + selections;
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32, half = lane / 16;
    __shared__ float denominators[H];
    __shared__ __attribute__((aligned(16))) _Float16 ps[BUFFERS][H][L];
    __shared__ __attribute__((aligned(16))) _Float16 vt[BUFFERS][64][L];
    extern __shared__ const float* keys[];
    for (size_t index = t; index < total; index += blockDim.x)
        keys[index] = attention_key(index, raw_count, first, raw, raw_rows, compressed, selected + row * selections, total, dim);
    if (t < H && t < heads) denominators[t] = partial[(row * heads + t) * chunks].x;
    __syncthreads();
    // A thread's weights of the stage (heads x 64 keys, PW of them) and one key's 32 columns.
    float pw[PW];
    float4 va[8];
    const unsigned vkey = t / 2, vc0 = (t % 2) * 32;
    auto load = [&](size_t k0) {
        #pragma unroll
        for (int j = 0; j < PW; ++j) {
            const unsigned at = t + j * 128, h = at / KS, k = at % KS;
            const size_t index = k0 + k;
            pw[j] = h < heads && index < total ? weights[(row * heads + h) * stride + index] : 0.0f;
        }
        const size_t index = k0 + vkey;
        const float* key = index < total ? keys[index] : nullptr;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            va[j] = state_float4(key, d0 + vc0 + 4 * j);
    };
    auto store = [&](int buffer) {
        #pragma unroll
        for (int j = 0; j < PW; ++j) {
            const unsigned at = t + j * 128;
            ps[buffer][at / KS][at % KS] = _Float16(pw[j]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vt[buffer][vc0 + 4 * j][vkey] = _Float16(va[j].x);
            vt[buffer][vc0 + 4 * j + 1][vkey] = _Float16(va[j].y);
            vt[buffer][vc0 + 4 * j + 2][vkey] = _Float16(va[j].z);
            vt[buffer][vc0 + 4 * j + 3][vkey] = _Float16(va[j].w);
        }
    };
    moe_float8 acc[HM] = {};
    load(0);
    store(0);
    __syncthreads();
    for (size_t k0 = 0, step = 0; k0 < total; k0 += KS, ++step) {
        const int buffer = BUFFERS == 2 ? int(step & 1) : 0;
        const bool more = k0 + KS < total;
        if (more) load(k0 + KS);
        #pragma unroll
        for (int kk = 0; kk < KS; kk += 16) {
            const moe_half8 b = *reinterpret_cast<const moe_half8*>(&vt[buffer][wave * 16 + lane % 16][kk + 8 * half]);
            #pragma unroll
            for (int m = 0; m < HM; ++m) {
                const moe_half8 a = *reinterpret_cast<const moe_half8*>(&ps[buffer][m * 16 + lane % 16][kk + 8 * half]);
                acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[m]);
            }
        }
        if (BUFFERS == 1) {
            if (more) {
                __syncthreads();
                store(0);
            }
        } else if (more) {
            store(buffer ^ 1);
        }
        __syncthreads();
    }
    // acc[m][i]: head m * 16 + half * 8 + i, column d0 + 16 * wave + lane % 16; a rope pair's two
    // columns are neighbouring lanes.
    const size_t col = d0 + wave * 16 + lane % 16, rotated = dim - 2 * pairs;
    #pragma unroll
    for (int m = 0; m < HM; ++m)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned head = m * 16 + half * 8 + i;
            float o = acc[m][i] / denominators[head];
            const float other = __shfl_xor(o, 1, 32);
            if (col >= rotated) {
                const double2 g = inverse[row * pairs + (col - rotated) / 2];
                const bool even = (col - rotated) % 2 == 0;
                const double a = even ? o : other, b = even ? other : o;
                o = even ? float(a * g.x - b * g.y) : float(a * g.y + b * g.x);
            }
            if (head < heads) out[(row * heads + head) * dim + col] = o;
        }
#endif
}

// Split-K WMMA weighted sums for decode/verify rows (1..6): grid (dim / 64, rows * shares), 128 threads,
// all HM * 16 heads per block (reading each KV row once instead of once per 8-head slice). Each share accumulates
// `share_keys` keys into `sums` and the last share of each (row, d0) tile reduces `sums` in share order, divides by
// the head denominator, applies inverse RoPE, and writes `out`.
template<int HM, int BUFFERS = 1>
__global__ void __launch_bounds__(128) ds_attention_output_wmma_split(
        const float* weights, const float2* partial, size_t chunks, const float* raw, size_t raw_rows, const int32_t* positions,
        size_t window, const float* compressed, const int32_t* selected, size_t selections, size_t heads,
        size_t dim, size_t pairs, const double2* inverse, size_t stride, size_t shares, size_t share_keys,
        float* sums, unsigned* tiles, float* out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int H = HM * 16, KS = 64, L = ds_attention_lds, PW = H * KS / 128;
    const size_t row = blockIdx.y / shares, share = blockIdx.y % shares, d0 = size_t(blockIdx.x) * 64;
    const int64_t p = positions[row];
    const int64_t first = p - int64_t(window) + 1 < 0 ? 0 : p - int64_t(window) + 1;
    const size_t raw_count = size_t(p - first + 1), full_total = raw_count + selections;
    const size_t begin = share * share_keys, total = std::min(full_total, begin + share_keys);
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32, half = lane / 16;
    __shared__ float denominators[H];
    __shared__ __attribute__((aligned(16))) _Float16 ps[BUFFERS][H][L];
    __shared__ __attribute__((aligned(16))) _Float16 vt[BUFFERS][64][L];
    __shared__ bool last;
    extern __shared__ const float* keys[];
    for (size_t index = begin + t; index < total; index += blockDim.x)
        keys[index - begin] = attention_key(index, raw_count, first, raw, raw_rows, compressed, selected + row * selections, full_total, dim);
    if (t < H && t < heads) denominators[t] = partial[(row * heads + t) * chunks].x;
    __syncthreads();
    moe_float8 acc[HM] = {};
    if (begin < total) {
        float pw[PW];
        float4 va[8];
        const unsigned vkey = t / 2, vc0 = (t % 2) * 32;
        auto load = [&](size_t k0) {
            #pragma unroll
            for (int j = 0; j < PW; ++j) {
                const unsigned at = t + j * 128, h = at / KS, k = at % KS;
                const size_t index = k0 + k;
                pw[j] = h < heads && index < total ? weights[(row * heads + h) * stride + index] : 0.0f;
            }
            const size_t index = k0 + vkey;
            const float* key = index < total ? keys[index - begin] : nullptr;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                va[j] = state_float4(key, d0 + vc0 + 4 * j);
        };
        auto store = [&](int buffer) {
            #pragma unroll
            for (int j = 0; j < PW; ++j) {
                const unsigned at = t + j * 128;
                ps[buffer][at / KS][at % KS] = _Float16(pw[j]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                vt[buffer][vc0 + 4 * j][vkey] = _Float16(va[j].x);
                vt[buffer][vc0 + 4 * j + 1][vkey] = _Float16(va[j].y);
                vt[buffer][vc0 + 4 * j + 2][vkey] = _Float16(va[j].z);
                vt[buffer][vc0 + 4 * j + 3][vkey] = _Float16(va[j].w);
            }
        };
        load(begin);
        store(0);
        __syncthreads();
        for (size_t k0 = begin, step = 0; k0 < total; k0 += KS, ++step) {
            const int buffer = BUFFERS == 2 ? int(step & 1) : 0;
            const bool more = k0 + KS < total;
            if (more) load(k0 + KS);
            #pragma unroll
            for (int kk = 0; kk < KS; kk += 16) {
                const moe_half8 b = *reinterpret_cast<const moe_half8*>(&vt[buffer][wave * 16 + lane % 16][kk + 8 * half]);
                #pragma unroll
                for (int m = 0; m < HM; ++m) {
                    const moe_half8 a = *reinterpret_cast<const moe_half8*>(&ps[buffer][m * 16 + lane % 16][kk + 8 * half]);
                    acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[m]);
                }
            }
            if (BUFFERS == 1) {
                if (more) {
                    __syncthreads();
                    store(0);
                }
            } else if (more) {
                store(buffer ^ 1);
            }
            __syncthreads();
        }
    }
    const size_t col = d0 + wave * 16 + lane % 16, rotated = dim - 2 * pairs;
    #pragma unroll
    for (int m = 0; m < HM; ++m)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned head = m * 16 + half * 8 + i;
            if (head < heads) sums[((row * shares + share) * heads + head) * dim + col] = acc[m][i];
        }
    __threadfence();
    __syncthreads();
    unsigned* tile = tiles + row * gridDim.x + blockIdx.x;
    if (t == 0) last = atomicAdd(tile, 1u) == shares - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t == 0) *tile = 0;
    #pragma unroll
    for (int m = 0; m < HM; ++m)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned head = m * 16 + half * 8 + i;
            float total_val = 0.0f;
            if (head < heads) {
                for (size_t other = 0; other < shares; ++other)
                    total_val += hc_step_load(sums + ((row * shares + other) * heads + head) * dim + col);
            }
            float o = total_val / denominators[head < heads ? head : 0];
            const float other = __shfl_xor(o, 1, 32);
            if (col >= rotated) {
                const double2 g = inverse[row * pairs + (col - rotated) / 2];
                const bool even = (col - rotated) % 2 == 0;
                const double a = even ? o : other, b = even ? other : o;
                o = even ? float(a * g.x - b * g.y) : float(a * g.y + b * g.x);
            }
            if (head < heads) out[(row * heads + head) * dim + col] = o;
        }
#endif
}

// A row's attention queries as ds_attention_scores_wmma<HM, true> reads them: FP16, every head's `dim` columns, the last 2 * pairs
// turned by the row's angle (`forward`), with the scores kernel's own arithmetic. Every scores block of a row made them again (some
// ten a row, the rotated ones in double) from twice the bytes. Grid (rows), 256 threads.
__global__ void __launch_bounds__(256) ds_attention_query_rows(const float* q, size_t heads, size_t dim, size_t pairs, const double2* forward,
                                                              _Float16* out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const size_t row = blockIdx.x, rotated = dim - 2 * pairs;
    const float* row_q = q + row * heads * dim;
    _Float16* row_out = out + row * heads * dim;
    __shared__ double2 turns[64];
    for (size_t pair = threadIdx.x; pair < pairs; pair += blockDim.x)
        turns[pair] = forward[row * pairs + pair];
    __syncthreads();
    if (dim % 8 == 0 && rotated % 8 == 0 && pairs <= 64) {
        const size_t chunks = dim / 8, total = heads * chunks;
        for (size_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const size_t h = idx / chunks, c = (idx % chunks) * 8;
            const float* src = row_q + h * dim + c;
            const float4 a = *reinterpret_cast<const float4*>(src);
            const float4 b = *reinterpret_cast<const float4*>(src + 4);
            moe_half8 packed;
            if (c < rotated) {
                packed[0] = _Float16(a.x); packed[1] = _Float16(a.y); packed[2] = _Float16(a.z); packed[3] = _Float16(a.w);
                packed[4] = _Float16(b.x); packed[5] = _Float16(b.y); packed[6] = _Float16(b.z); packed[7] = _Float16(b.w);
            } else {
                const float vals[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const double2 g = turns[(c - rotated) / 2 + k];
                    const double u = vals[2 * k], v = vals[2 * k + 1];
                    packed[2 * k]     = _Float16(float(u * g.x - v * g.y));
                    packed[2 * k + 1] = _Float16(float(u * g.y + v * g.x));
                }
            }
            *reinterpret_cast<moe_half8*>(row_out + h * dim + c) = packed;
        }
        return;
    }
    for (size_t at = threadIdx.x; at < heads * dim; at += blockDim.x) {
        const size_t h = at / dim, c = at % dim;
        float x;
        if (c < rotated) {
            x = row_q[at];
        } else {
            const size_t pair = (c - rotated) / 2;
            const double a = row_q[h * dim + rotated + 2 * pair], b = row_q[h * dim + rotated + 2 * pair + 1];
            const double2 g = pair < 64 ? turns[pair] : forward[row * pairs + pair];
            const double cs = g.x, sn = g.y;
            x = (c - rotated) % 2 == 0 ? float(a * cs - b * sn) : float(a * sn + b * cs);
        }
        row_out[at] = _Float16(x);
    }
#endif
}

// The indexer's scores over a prompt pass's rows, a block 256 groups (8 waves, 32 groups each) and up to
// ds_index_rows rows: the block's keys read once, into each wave's registers as WMMA B operands (FP16;
// past the row's visible groups too, their scores -inf whatever they hold), then a row at a time every
// index head of its q (HM tiles of 16, the rotated columns turned by the row's angle) in LDS for every
// wave. A group's score is scale * sum over heads of relu(q . key) * the row's head weight
// (op_index_select_kernel's), or -inf past the row's visible groups; the top groups are then
// op_top_k_kernel's.
constexpr int ds_index_rows = 32, ds_index_wide_groups = 256;
// Rows of index queries prepared at a time (ds_index_query_rows; the device keeps room for so many: ds_index_queries).
constexpr size_t ds_index_query_capacity = 256;
// A row's index queries as ds_index_scores_wmma_rows reads them: FP16, H heads of DIM columns (zero past `heads`), the rotated
// columns turned by the row's angle. Its arithmetic was the scores kernel's own, made there by every block of groups for every row
// (a row's angles in double, then its heads): at 45K tokens some 44 blocks a row, against 32 WMMAs a wave a row. Grid (rows).
template<int H, int DIM>
__global__ void __launch_bounds__(256) ds_index_query_rows(const float* q, size_t heads, size_t pairs, const int32_t* positions,
                                                           const float* frequencies, _Float16* out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const size_t row = blockIdx.x;
    const unsigned t = threadIdx.x;
    __shared__ double turns[64][2];
    for (size_t pair = t; pair < pairs; pair += blockDim.x) {
        double sine, cosine;
        sincos(double(positions[row]) * double(frequencies[pair]), &sine, &cosine);
        turns[pair][0] = cosine;
        turns[pair][1] = sine;
    }
    __syncthreads();
    const size_t rotated = DIM - 2 * pairs;
    const float* row_q = q + row * heads * DIM;
    for (unsigned at = t; at < unsigned(H) * (DIM / 8); at += blockDim.x) {
        const unsigned h = at / (DIM / 8), c0 = (at % (DIM / 8)) * 8;
        moe_half8 v = {};
        if (h < heads) {
            if (c0 + 8 <= rotated) {
                v = ds_half8(reinterpret_cast<const float4*>(row_q + h * DIM + c0)[0], reinterpret_cast<const float4*>(row_q + h * DIM + c0)[1]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const size_t c = c0 + j;
                    float x;
                    if (c < rotated) x = row_q[h * DIM + c];
                    else {
                        const size_t pair = (c - rotated) / 2;
                        const double a = row_q[h * DIM + rotated + 2 * pair], bb = row_q[h * DIM + rotated + 2 * pair + 1];
                        const double cs = turns[pair][0], sn = turns[pair][1];
                        x = (c - rotated) % 2 == 0 ? float(a * cs - bb * sn) : float(a * sn + bb * cs);
                    }
                    v[j] = _Float16(x);
                }
            }
        }
        *reinterpret_cast<moe_half8*>(out + (row * H + h) * DIM + c0) = v;
    }
#endif
}
template<int HM, int DIM>
__global__ void __launch_bounds__(256) ds_index_scores_wmma_rows(const _Float16* queries, const float* keys, const float* weights,
                                                                 const int32_t* visible, size_t rows, size_t groups, size_t heads,
                                                                 float scale, float* scores) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int H = HM * 16, L = DIM + 8, KS = DIM / 16;
    const size_t g0 = size_t(blockIdx.x) * ds_index_wide_groups, r0 = size_t(blockIdx.y) * ds_index_rows;
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32, half = lane / 16;
    __shared__ __attribute__((aligned(16))) _Float16 qs[H][L];
    __shared__ float head_weights[H];
    // b[n][s]: group g0 + 32 wave + 16 n + lane % 16, columns 16 s + 8 half .. + 8 (the last group's past the row's)
    moe_half8 b[2][KS];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const size_t g = std::min(g0 + wave * 32 + n * 16 + lane % 16, groups - 1);
        const float* key = state_row(keys, g, DIM);
        #pragma unroll
        for (int s = 0; s < KS; ++s) b[n][s] = ds_half8(state_float4(key, 16 * s + 8 * half), state_float4(key, 16 * s + 8 * half + 4));
    }
    const size_t last = std::min(rows, r0 + ds_index_rows);
    for (size_t row = r0; row < last; ++row) {
        __syncthreads();   // (the previous row's q and weights read)
        if (t < H) head_weights[t] = t < heads ? weights[row * heads + t] : 0.0f;
        // q: the row's prepared queries (ds_index_query_rows), eight columns a thread at a time
        const _Float16* row_q = queries + row * H * DIM;
        for (unsigned at = t; at < unsigned(H) * (DIM / 8); at += blockDim.x) {
            const unsigned h = at / (DIM / 8), c0 = (at % (DIM / 8)) * 8;
            *reinterpret_cast<moe_half8*>(&qs[h][c0]) = *reinterpret_cast<const moe_half8*>(row_q + h * DIM + c0);
        }
        __syncthreads();
        moe_float8 acc[HM][2] = {};
        #pragma unroll
        for (int s = 0; s < KS; ++s) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int m = 0; m < HM; ++m) {
                    const moe_half8 a = *reinterpret_cast<const moe_half8*>(&qs[m * 16 + lane % 16][16 * s + 8 * half]);
                    acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[n][s], acc[m][n]);
                }
            }
        }
        const size_t limit = std::min<size_t>(groups, size_t(max(visible[row], 0)));
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            float total = 0.0f;
            #pragma unroll
            for (int m = 0; m < HM; ++m)
                #pragma unroll
                for (int i = 0; i < 8; ++i) total += fmaxf(acc[m][n][i], 0.0f) * head_weights[m * 16 + half * 8 + i];
            total += __shfl_xor(total, 16, 32);
            const size_t g = g0 + wave * 32 + n * 16 + lane % 16;
            if (half == 0 && g < groups) scores[row * groups + g] = g < limit ? total * scale : -INFINITY;
        }
    }
#endif
}

// 4-head prompt indexer on RDNA4 (NemoChonk: heads == 4, dim == 128): packs 4 rows x 4 heads = 16
// query vectors per WMMA M-tile (16 rows = 4 M-tiles per pass, 64 rows per block), reusing each
// 256-group key load across 64 query rows and skipping strictly-masked upper-triangle blocks.
constexpr int ds_index_h4_rows = 64;
template<int DIM>
__global__ void __launch_bounds__(256) ds_index_scores_wmma_rows_h4(
    const _Float16* queries, const float* keys, const float* weights,
    const int32_t* visible, size_t rows, size_t groups, float scale, float* scores) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int L = DIM + 8, KS = DIM / 16;
    const size_t g0 = size_t(blockIdx.x) * ds_index_wide_groups;
    const size_t r0 = size_t(blockIdx.y) * ds_index_h4_rows;
    const size_t last = std::min(rows, r0 + ds_index_h4_rows);
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32, half = lane / 16, n_lane = lane % 16;

    __shared__ int32_t s_vis[ds_index_h4_rows];
    if (t < last - r0) s_vis[t] = max(visible[r0 + t], 0);
    __syncthreads();
    int32_t max_vis = 0;
    for (size_t i = 0; i < last - r0; ++i) max_vis = max(max_vis, s_vis[i]);
    if (size_t(max_vis) <= g0) {
        const size_t g_count = std::min<size_t>(ds_index_wide_groups, groups - g0);
        for (size_t row = r0; row < last; ++row) {
            if (t < g_count) scores[row * groups + g0 + t] = -INFINITY;
        }
        return;
    }

    moe_half8 b[2][KS];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const size_t g = std::min(g0 + wave * 32 + n * 16 + n_lane, groups - 1);
        const float* key = state_row(keys, g, DIM);
        #pragma unroll
        for (int s = 0; s < KS; ++s)
            b[n][s] = ds_half8(state_float4(key, 16 * s + 8 * half), state_float4(key, 16 * s + 8 * half + 4));
    }

    __shared__ __attribute__((aligned(16))) _Float16 qs[64][L];
    __shared__ float hw[64];
    for (size_t rb = r0; rb < last; rb += 16) {
        const size_t rc = std::min<size_t>(16, last - rb);
        const unsigned vecs = unsigned(rc * 4);
        __syncthreads();
        if (t < 64) hw[t] = (t < vecs) ? weights[rb * 4 + t] : 0.0f;
        const _Float16* base_q = queries + rb * 4 * DIM;
        for (unsigned at = t; at < 64u * (DIM / 8); at += 256u) {
            const unsigned v = at / (DIM / 8), c0 = (at % (DIM / 8)) * 8;
            *reinterpret_cast<moe_half8*>(&qs[v][c0]) =
                (v < vecs) ? *reinterpret_cast<const moe_half8*>(base_q + size_t(v) * DIM + c0) : moe_half8{};
        }
        __syncthreads();

        moe_float8 acc[4][2] = {};
        #pragma unroll
        for (int s = 0; s < KS; ++s) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const moe_half8 a = *reinterpret_cast<const moe_half8*>(&qs[m * 16 + n_lane][16 * s + 8 * half]);
                    acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[n][s], acc[m][n]);
                }
            }
        }

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const size_t g = g0 + wave * 32 + n * 16 + n_lane;
            if (g >= groups) continue;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const size_t rA = rb + size_t(m * 4 + half * 2);
                const size_t rB = rA + 1;
                const unsigned wbase = unsigned(m * 16 + half * 8);
                if (rA < last) {
                    const size_t limA = size_t(s_vis[rA - r0]);
                    float sumA = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) sumA += fmaxf(acc[m][n][h], 0.0f) * hw[wbase + h];
                    scores[rA * groups + g] = g < limA ? sumA * scale : -INFINITY;
                }
                if (rB < last) {
                    const size_t limB = size_t(s_vis[rB - r0]);
                    float sumB = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) sumB += fmaxf(acc[m][n][4 + h], 0.0f) * hw[wbase + 4 + h];
                    scores[rB * groups + g] = g < limB ? sumB * scale : -INFINITY;
                }
            }
        }
    }
#endif
}
#endif
