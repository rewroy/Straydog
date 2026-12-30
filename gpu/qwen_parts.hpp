// A Qwen model's layers split across two GPUs (docs/DESIGN.md §8). Both devices run every layer of a pass at once, each its part
// (QwenHeads<M, 2>): half of a DeltaNet's heads (half its key heads and the value heads that read them) or of an attention layer's
// (half its query heads and their K/V head), with their rows of the projections and their columns of the output projection; half of the
// routed experts; and half of the shared expert's width (rows of gate and up, columns of down). Both keep the whole residual
// streams and compute the HyperConnections and the router alike, so they select the same experts; the attention's indexer alike
// for a pass's few rows, and for a prompt's chunks shared out in turn (qsa_prefill's), the selected blocks exchanged: both hold the
// same K/V blocks (as marks, or as each token's own selection list from 8192 tokens). A
// layer's two outputs, the attention's projection and the experts', are each this device's part of a sum the devices add (the
// SumLink of device_link.hpp) before it goes into the streams; both add the same two values, so their streams stay equal. A
// part's states are its own: its DeltaNet heads' recurrence and convolution, its K/V head's planes.
// Included in the GPU TU after device_link.hpp; its steps join the TU's anonymous namespace (verify_span.hpp declares
// verify_layer_part there).

namespace sdgpu {

// The rows of the link's inbox slots keep Qwen3.8's width for every model: qwen_inbox_row values a row (floats in a sum's slot, halves in a
// scatter's or a gather's), a narrower model's row using its front; the slots' capacities are sized by them.
constexpr size_t qwen_inbox_row = 2560;
// Where value g * width of a model's rows laid end to end (`width` values a unit, a row of whole units) is in rows of qwen_inbox_row.
template<class M, size_t width>
__device__ __forceinline__ size_t qwen_inbox_at(size_t g) {
    constexpr size_t units = M::hidden / width;
    static_assert(M::hidden % width == 0 && M::hidden <= qwen_inbox_row, "a row of whole units within an inbox row");
    if constexpr (M::hidden == qwen_inbox_row) return g * width;
    else return (g / units) * qwen_inbox_row + (g % units) * width;
}

// A part's sum for a pass's rows (at most ROWS, 4 or 8): this device's part of `steps` rows of hidden values goes into the other's inbox
// slot, the other's flag is raised, and once this device's is, each row's two parts are added and go into the four residual streams
// as a whole layer's residual update does (hidden[s] += mix[s] * sum, mix after the row's hidden inputs, `mixed_stride` apart):
// link_sum_kernel's steps.
#if defined(__HIPCC__)
// A layer's expert outputs as a part (moe_part_partial's sum, formed by the sum's own block: one launch less a layer).
struct QwenExpertPart {
    const float* outputs; const float* probabilities; const int32_t* selected; const MoeGroup* groups; bool shared;
};
// The HyperConnection that follows a sum: its weights' bytes (down, up, injection), read into the cache by the sum's launch while
// it waits for the other device's part. The HyperConnection's lanes wait for their weight units one after another (~250 GB/s
// from VRAM); from L2 they wait less. A range of 64-byte lines: `lines` of them from `data`.
struct QwenAhead { const uint8_t* data[3]; uint32_t lines[3]; };
constexpr unsigned qwen_ahead_threads = 12288;   // the read-ahead blocks' threads: 4.5 MB in about six lines a thread
// One line in each 64 bytes of the ranges, four in flight a thread; the values only feed an empty asm (the loads stay).
__device__ __forceinline__ void qwen_read_ahead(const QwenAhead& ahead, uint32_t block, uint32_t blocks) {
    const uint32_t stride = blocks * blockDim.x;
    uint32_t keep = 0;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const uint8_t* data = ahead.data[r];
        const uint32_t lines = ahead.lines[r];
        uint32_t i = block * blockDim.x + threadIdx.x;
        for (; i + 3 * stride < lines; i += 4 * stride) {
            const uint32_t a = *reinterpret_cast<const uint32_t*>(data + size_t(i) * 64);
            const uint32_t b = *reinterpret_cast<const uint32_t*>(data + size_t(i + stride) * 64);
            const uint32_t c = *reinterpret_cast<const uint32_t*>(data + size_t(i + 2 * stride) * 64);
            const uint32_t e = *reinterpret_cast<const uint32_t*>(data + size_t(i + 3 * stride) * 64);
            keep ^= a ^ b ^ c ^ e;
        }
        for (; i < lines; i += stride) keep ^= *reinterpret_cast<const uint32_t*>(data + size_t(i) * 64);
    }
    asm volatile("" :: "v"(keep));
}
// Vectorized 2-rank all-reduce + residual stream update for 1..=64 decode/verify rows (hidden / 4 float4s per row).
// Single row (multi == false): 1 block x hidden / 4 threads (1 float4/thread, zero grid-barrier atomic).
// Multiple rows <= 32 (multi == true, single_slice == true): 2*steps blocks x hidden / 8 threads, single slice per block
// (zero loop, zero branch_cache, single merged __syncthreads before send — exact pre-Phase-C fast path).
// Wide rows > 32 (multi == true, single_slice == false): 64 blocks x hidden / 8 threads in two phases using branch_cache.
template<class M, bool experts, bool multi, bool single_slice = true>
__global__ void __launch_bounds__(multi ? M::hidden / 8 : M::hidden / 4) qwen_part_sum(
    const float* part, float* branch_cache, QwenExpertPart moe, uint32_t steps, float* hidden,
    const float* mixed, size_t mixed_stride, uint32_t* state, uint32_t* peer_flag,
    float* peer_inbox, const float* inbox, size_t capacity, uint64_t timeout,
    QwenAhead ahead, uint32_t sum_blocks, const E2BatchMeta* e2_meta = nullptr) { SD_KERNEL_ACQUIRE;
    // (the blocks past the sum's read the next HyperConnection's weights into the cache, on CUs the sum leaves idle while it waits)
    if (blockIdx.x >= sum_blocks) { qwen_read_ahead(ahead, blockIdx.x - sum_blocks, gridDim.x - sum_blocks); return; }
    constexpr uint32_t H = uint32_t(M::hidden), K = uint32_t(M::top_k);
    static_assert(M::hidden % 8 == 0 && M::hidden / 8 > M::top_k, "a thread a float4, and the routes' flags within the block");
    __shared__ uint32_t sent;
    __shared__ bool held[K];
    __shared__ float prob[K + 1];
    const uint32_t active_steps = e2_meta ? min(steps, e2_meta->total_steps) : steps;
    const uint32_t total_slices = multi ? (active_steps * 2u) : 1u;
    if (!threadIdx.x) sent = state[0] + 1;
    if constexpr (single_slice) {
        const bool active_block = !multi || (blockIdx.x < total_slices);
        const uint32_t token = multi ? (blockIdx.x >> 1) : 0u;
        const uint32_t col4 = multi ? ((blockIdx.x & 1u) * (H / 8) + threadIdx.x) : threadIdx.x;
        const uint32_t col = col4 * 4u;
        if constexpr (experts) {
            if (active_block) {
                if (threadIdx.x < K) {
                    held[threadIdx.x] = moe.groups[moe.selected[token * K + threadIdx.x]].weights[2].data != nullptr;
                    prob[threadIdx.x] = moe.probabilities[token * (K + 1) + threadIdx.x];
                } else if (threadIdx.x == K) {
                    prob[K] = moe.probabilities[token * (K + 1) + K];
                }
            }
        }
        __syncthreads();
        const uint32_t next = sent;
        const size_t slot = size_t(next & 1) * capacity;
        const uint32_t idx = token * H + col, at = token * uint32_t(qwen_inbox_row) + col;
        float4 own = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active_block) {
            if constexpr (experts) {
                #pragma unroll
                for (size_t route = 0; route < K; ++route) {
                    if (held[route]) {
                        const float p = prob[route];
                        const float4 v = *reinterpret_cast<const float4*>(moe_route_output<M>(moe.outputs, steps, false, token, route) + col);
                        own.x += p * v.x; own.y += p * v.y; own.z += p * v.z; own.w += p * v.w;
                    }
                }
                if (moe.shared) {
                    const float p = prob[K];
                    const float4 v = *reinterpret_cast<const float4*>(moe.outputs + (token * (K + 1) + K) * H + col);
                    own.x += p * v.x; own.y += p * v.y; own.z += p * v.z; own.w += p * v.w;
                }
            } else {
                own = *reinterpret_cast<const float4*>(part + idx);
            }
            uint64_t lo, hi;
            memcpy(&lo, &own.x, 8);
            memcpy(&hi, &own.z, 8);
            link_send64(peer_inbox + slot + at, lo);
            link_send64(peer_inbox + slot + at + 2, hi);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (!threadIdx.x) {
            if constexpr (multi) {
                if (atomicAdd(state + 3, 1u) == sum_blocks - 1) {
                    state[3] = 0;
                    state[0] = next;
                    __threadfence_system();
                    peer_store(peer_flag, next);
                }
            } else {
                state[0] = next;
                __threadfence_system();
                peer_store(peer_flag, next);
            }
            const uint64_t start = peer_clock();
            while (int32_t(peer_flag_load(state + 1) - next) < 0) {
                if (peer_clock() - start > timeout) { state[2] = next; break; }
                __builtin_amdgcn_s_sleep(1);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }
        __syncthreads();
        if (active_block) {
            const uint64_t rlo = link_load64(inbox + slot + at);
            const uint64_t rhi = link_load64(inbox + slot + at + 2);
            float4 theirs;
            memcpy(&theirs.x, &rlo, 8);
            memcpy(&theirs.z, &rhi, 8);
            const float4 total = make_float4(own.x + theirs.x, own.y + theirs.y, own.z + theirs.z, own.w + theirs.w);
            const float* mix = mixed + token * mixed_stride + H;
            #pragma unroll
            for (uint32_t stream = 0; stream < 4; ++stream) {
                float4* dst = reinterpret_cast<float4*>(hidden + token * 4 * H + stream * H + col);
                float4 h = *dst;
                const float m = mix[stream];
                h.x += m * total.x; h.y += m * total.y; h.z += m * total.z; h.w += m * total.w;
                *dst = h;
            }
        }
        return;
    }
    __syncthreads();
    const uint32_t next = sent;
    const size_t slot = size_t(next & 1) * capacity;
    const uint32_t slice_step = sum_blocks;

    // Phase 1: compute and send all slices owned by this workgroup (caching `own` in `branch_cache`).
    for (uint32_t slice = blockIdx.x; slice < total_slices; slice += slice_step) {
        const uint32_t token = slice >> 1;
        const uint32_t col4 = (slice & 1u) * (H / 8) + threadIdx.x;
        const uint32_t col = col4 * 4u;
        if constexpr (experts) {
            if (threadIdx.x < K) {
                held[threadIdx.x] = moe.groups[moe.selected[token * K + threadIdx.x]].weights[2].data != nullptr;
                prob[threadIdx.x] = moe.probabilities[token * (K + 1) + threadIdx.x];
            } else if (threadIdx.x == K) {
                prob[K] = moe.probabilities[token * (K + 1) + K];
            }
            __syncthreads();
        }
        const uint32_t idx = token * H + col, at = token * uint32_t(qwen_inbox_row) + col;
        float4 own;
        if constexpr (experts) {
            own = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (size_t route = 0; route < K; ++route) {
                if (held[route]) {
                    const float p = prob[route];
                    const float4 v = *reinterpret_cast<const float4*>(moe_route_output<M>(moe.outputs, steps, false, token, route) + col);
                    own.x += p * v.x; own.y += p * v.y; own.z += p * v.z; own.w += p * v.w;
                }
            }
            if (moe.shared) {
                const float p = prob[K];
                const float4 v = *reinterpret_cast<const float4*>(moe.outputs + (token * (K + 1) + K) * H + col);
                own.x += p * v.x; own.y += p * v.y; own.z += p * v.z; own.w += p * v.w;
            }
            *reinterpret_cast<float4*>(branch_cache + idx) = own;
        } else {
            own = *reinterpret_cast<const float4*>(part + idx);
        }
        uint64_t lo, hi;
        memcpy(&lo, &own.x, 8);
        memcpy(&hi, &own.z, 8);
        link_send64(peer_inbox + slot + at, lo);
        link_send64(peer_inbox + slot + at + 2, hi);
        if constexpr (experts) {
            __syncthreads();
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (!threadIdx.x) {
        if (atomicAdd(state + 3, 1u) == sum_blocks - 1) {
            state[3] = 0;
            state[0] = next;
            __threadfence_system();
            peer_store(peer_flag, next);
        }
        const uint64_t start = peer_clock();
        while (int32_t(peer_flag_load(state + 1) - next) < 0) {
            if (peer_clock() - start > timeout) { state[2] = next; break; }
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();

    // Phase 2: receive peer slices and apply HyperConnection residual updates.
    for (uint32_t slice = blockIdx.x; slice < total_slices; slice += slice_step) {
        const uint32_t token = slice >> 1;
        const uint32_t col4 = (slice & 1u) * (H / 8) + threadIdx.x;
        const uint32_t col = col4 * 4u;
        const uint32_t idx = token * H + col, at = token * uint32_t(qwen_inbox_row) + col;
        const float4 own = *reinterpret_cast<const float4*>((experts ? branch_cache : part) + idx);
        const uint64_t rlo = link_load64(inbox + slot + at);
        const uint64_t rhi = link_load64(inbox + slot + at + 2);
        float4 theirs;
        memcpy(&theirs.x, &rlo, 8);
        memcpy(&theirs.z, &rhi, 8);
        const float4 total = make_float4(own.x + theirs.x, own.y + theirs.y, own.z + theirs.z, own.w + theirs.w);
        const float* mix = mixed + token * mixed_stride + H;
        #pragma unroll
        for (uint32_t stream = 0; stream < 4; ++stream) {
            float4* dst = reinterpret_cast<float4*>(hidden + token * 4 * H + stream * H + col);
            float4 h = *dst;
            const float m = mix[stream];
            h.x += m * total.x; h.y += m * total.y; h.z += m * total.z; h.w += m * total.w;
            *dst = h;
        }
    }
}
#endif
// A prompt batch's rows are split between the devices for what they compute alike (BatchRows: part 0 the first (steps + 1) / 2):
// each runs the HyperConnections and the residual updates of its rows only, and their outputs are exchanged where every row is
// read: a HyperConnection's mixed rows go to the other (all-gather, the rows rounded to FP16 on both: the projections take them
// in FP16), and a layer's two parts of an output are added only for each device's rows (reduce-scatter: the other's rows of this
// device's part rounded to FP16 into its inbox, this device's alike when it adds them). Both cost the bus what an all-reduce
// did, and the HyperConnections, run by both on every row, were a fifth of a 60K prompt.
struct BatchRows { size_t first, count; };
inline BatchRows batch_rows(size_t steps, size_t part) {
    const size_t half = (steps + 1) / 2;
    return part ? BatchRows{half, steps - half} : BatchRows{0, half};
}
// The exchanges move 8 values a thread into the other's inbox (16-byte stores) and 4 out of this device's (8-byte system-scope
// loads, never a stale cached line): a 95K prompt's exchanges were 1.2% faster than with a value or two a thread.
__device__ inline uint32_t qwen_half2_bits(__half2 value) { uint32_t bits; memcpy(&bits, &value, 4); return bits; }
__device__ inline uint64_t qwen_inbox_bits(const void* at) { return link_load64(at); }
// Four halves (their bits), as floats.
__device__ inline float4 qwen_bits_half4(uint64_t bits) {
    const uint32_t low = uint32_t(bits), high = uint32_t(bits >> 32);
    __half2 a, b;
    memcpy(&a, &low, 4); memcpy(&b, &high, 4);
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}
// Four halves of this device's inbox, as floats.
__device__ inline float4 qwen_inbox_half4(const __half* at) { return qwen_bits_half4(qwen_inbox_bits(at)); }
// Four floats of this device's inbox.
__device__ inline float4 qwen_inbox_float4(const float* at) {
    const uint64_t a = qwen_inbox_bits(at), b = qwen_inbox_bits(at + 2);
    float4 value;
    memcpy(&value, &a, 8); memcpy(reinterpret_cast<char*>(&value) + 8, &b, 8);
    return value;
}
// 8 floats rounded to FP16: their halves as 16 bytes, and the halves back as floats into `back` unless it is null.
__device__ inline uint4 qwen_round8(const float* from, float* back) {
    const float4 a = reinterpret_cast<const float4*>(from)[0], b = reinterpret_cast<const float4*>(from)[1];
    const __half2 h0 = floats_to_half2_rn_sat(a.x, a.y), h1 = floats_to_half2_rn_sat(a.z, a.w), h2 = floats_to_half2_rn_sat(b.x, b.y),
                  h3 = floats_to_half2_rn_sat(b.z, b.w);
    if (back) {
        reinterpret_cast<float4*>(back)[0] = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        reinterpret_cast<float4*>(back)[1] = make_float4(__low2float(h2), __high2float(h2), __low2float(h3), __high2float(h3));
    }
    return make_uint4(qwen_half2_bits(h0), qwen_half2_bits(h1), qwen_half2_bits(h2), qwen_half2_bits(h3));
}
// The other's rows [first, first + count) of this device's part, in FP16, into the other's inbox slot.
template<class M>
__global__ void qwen_scatter_send(const float* part, size_t first, size_t count, __half* peer_inbox, const uint32_t* state,
                                  size_t capacity) {
    __half* slot = peer_inbox + size_t((state[0] + 1) & 1) * capacity;
    const float* rows = part + first * M::hidden;
    for (size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x; g < count * (M::hidden / 8); g += size_t(gridDim.x) * blockDim.x)
        *reinterpret_cast<uint4*>(slot + qwen_inbox_at<M, 8>(g)) = qwen_round8(rows + 8 * g, nullptr);
}
// This device's rows of the sum into their streams: its part rounded as the other's was, plus the other's (the mixes after all
// of the batch's rows of hidden values, decoder_batch_residual's update). A thread adds four columns into the four streams.
template<class M>
__global__ void qwen_scatter_residual(const float* part, size_t steps, size_t first, size_t count, const uint32_t* state,
                                      const __half* inbox, size_t capacity, const float* mixed, float* hidden) {
    constexpr size_t H = M::hidden;
    const size_t g = size_t(blockIdx.x) * 256 + threadIdx.x, local = g / (H / 4), row = first + local;
    if (local >= count) return;
    const size_t column = (g % (H / 4)) * 4;
    const float4 mine = *reinterpret_cast<const float4*>(part + row * H + column);
    const float4 theirs = qwen_inbox_half4(inbox + size_t(state[0] & 1) * capacity + local * qwen_inbox_row + column);
    const float4 total = make_float4(__half2float(float_to_half_rn_sat(mine.x)) + theirs.x, __half2float(float_to_half_rn_sat(mine.y)) + theirs.y,
                                     __half2float(float_to_half_rn_sat(mine.z)) + theirs.z, __half2float(float_to_half_rn_sat(mine.w)) + theirs.w);
    const float* mixes = mixed + steps * H + row * 4;
    for (size_t stream = 0; stream < 4; ++stream) {
        float4* at = reinterpret_cast<float4*>(hidden + row * 4 * H + stream * H + column);
        float4 value = *at;
        const float mix = mixes[stream];
        value.x += mix * total.x; value.y += mix * total.y; value.z += mix * total.z; value.w += mix * total.w;
        *at = value;
    }
}
// The next HyperConnection's normalize folded into a scatter's residual update (hc_prefill's FP16 path, `normalized`): where
// hc_normalize_half's halves and denominators of this device's rows go, and the norm it reads.
struct HcNext { const float* norm; __half* half; float* denominators; };
template<class M>
inline HcNext hc_next(const float* norm, float* scratch, size_t steps) { return {norm, hc_scratch_half<M>(scratch, steps), scratch}; }
// A half of this device's inbox.
__device__ inline float qwen_inbox_half(const __half* at) {
#if defined(__HIPCC__)
    return __half2float(__ushort_as_half(__hip_atomic_load(reinterpret_cast<const uint16_t*>(at), __ATOMIC_RELAXED,
                                                           __HIP_MEMORY_SCOPE_SYSTEM)));
#else
    return __half2float(__ushort_as_half(*reinterpret_cast<const volatile uint16_t*>(at)));
#endif
}
// qwen_scatter_residual with hc_normalize_half after it, on the updated rows still in registers: a block a row, its threads the
// columns t + 256k of the four streams, each stream's sum of squares in hc_normalize_half's order (the same bits as the two).
template<class M>
__global__ void __launch_bounds__(256) qwen_scatter_residual_normalize(const float* part, size_t steps, size_t first, size_t count,
                                                                       const uint32_t* state, const __half* inbox, size_t capacity,
                                                                       const float* mixed, float* hidden, HcNext next) {
    constexpr size_t H = M::hidden, per_thread = M::hidden / 256;
    static_assert(M::hidden % 256 == 0, "a stream's columns are whole rounds of the block");
    const size_t local = blockIdx.x, row = first + local, t = threadIdx.x;
    const __half* theirs = inbox + size_t(state[0] & 1) * capacity + local * qwen_inbox_row;
    const float* mixes = mixed + steps * H + row * 4;
    const float mix[4] = {mixes[0], mixes[1], mixes[2], mixes[3]};
    float* streams = hidden + row * 4 * H;
    float values[4][per_thread], totals[4] = {0, 0, 0, 0};
    for (size_t k = 0; k < per_thread; ++k) {
        const size_t column = t + 256 * k;
        const float total = __half2float(float_to_half_rn_sat(part[row * H + column])) + qwen_inbox_half(theirs + column);
        for (size_t stream = 0; stream < 4; ++stream) {
            // (explicit FMAs: the residual's as qwen_scatter_residual's compile to, the squares' as hc_normalize_half's)
            const float value = fmaf(mix[stream], total, streams[stream * H + column]);
            streams[stream * H + column] = value;
            values[stream][k] = value;
            totals[stream] = fmaf(value, value, totals[stream]);
        }
    }
    __shared__ float sum[4][256];
    for (size_t stream = 0; stream < 4; ++stream) sum[stream][t] = totals[stream];
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (t < stride)
            for (size_t stream = 0; stream < 4; ++stream) sum[stream][t] += sum[stream][t + stride];
        __syncthreads();
    }
    for (size_t stream = 0; stream < 4; ++stream) {
        const float denominator = sqrtf(sum[stream][0] / float(H) + 1e-6f);
        if (t == 0) next.denominators[local * 4 + stream] = denominator;
        for (size_t k = 0; k < per_thread; ++k) {
            const size_t column = t + 256 * k;
            next.half[local * 4 * H + stream * H + column] =
                float_to_half_sat(hc_f32(values[stream][k] / denominator * next.norm[stream * H + column]));
        }
    }
}
// A HyperConnection's mixed rows of this device's rows (`local`: their rows of hidden values, then their four mixes each) into the
// batch's layout, rounded to FP16 as they go to the other's inbox slot (the rows' halves, qwen_inbox_row a row, then the mixes as floats).
// `halves` (or none): the batch's rows of mixed as halves too, rows of H (a consumer's FP16 GEMM input: gdn_input_halves, qsa_input_halves).
template<class M>
__global__ void qwen_gather_send(const float* local, size_t steps, size_t first, size_t count, float* mixed, __half* peer_inbox,
                                 const uint32_t* state, size_t capacity, __half* halves) {
    constexpr size_t H = M::hidden, units = M::hidden / 8;
    __half* slot = peer_inbox + size_t((state[0] + 1) & 1) * capacity;
    for (size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x; g < count * (units + 1); g += size_t(gridDim.x) * blockDim.x) {
        if (g < count * units) {
            const uint4 rounded = qwen_round8(local + 8 * g, mixed + first * H + 8 * g);
            *reinterpret_cast<uint4*>(slot + qwen_inbox_at<M, 8>(g)) = rounded;
            if (halves) *reinterpret_cast<uint4*>(halves + first * H + 8 * g) = rounded;
        } else {
            const size_t j = g - count * units;
            const float4 mixes = reinterpret_cast<const float4*>(local + count * H)[j];
            reinterpret_cast<float4*>(mixed + steps * H + first * 4)[j] = mixes;
            reinterpret_cast<float4*>(slot + count * qwen_inbox_row)[j] = mixes;
        }
    }
}
// The other's rows [first, first + count) of mixed from this device's inbox slot (`fixed`: from `inbox` as given, one of the slots past
// the two the sums alternate between).
template<class M, bool fixed = false>
__global__ void qwen_gather_receive(size_t steps, size_t first, size_t count, const uint32_t* state, const __half* inbox, size_t capacity,
                                    float* mixed, __half* halves) {
    constexpr size_t H = M::hidden, units = M::hidden / 4;
    const __half* slot = fixed ? inbox : inbox + size_t(state[0] & 1) * capacity;
    for (size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x; g < count * (units + 1); g += size_t(gridDim.x) * blockDim.x) {
        if (g < count * units) {
            const uint64_t bits = qwen_inbox_bits(slot + qwen_inbox_at<M, 4>(g));
            reinterpret_cast<float4*>(mixed + first * H)[g] = qwen_bits_half4(bits);
            if (halves) reinterpret_cast<uint64_t*>(halves + first * H)[g] = bits;
        } else {
            const size_t j = g - count * units;
            reinterpret_cast<float4*>(mixed + steps * H + first * 4)[j] =
                qwen_inbox_float4(reinterpret_cast<const float*>(slot + count * qwen_inbox_row) + 4 * j);
        }
    }
}
// `part` null: the part is the experts' of `moe` (verify_layer_part's). `next`: the HyperConnection after the sum (hc_operands'
// matrices), its weights read into the cache while the sum waits.
template<class M>
void qwen_sum_rows(Device& d, const float* part, size_t steps, float* hidden, const float* mixed, size_t mixed_stride,
                   const TokenMoe* moe = nullptr, const Matrix* next = nullptr, float* branch_cache = nullptr,
                   const E2BatchMeta* e2_meta = nullptr) {
    SumLink& link = d.sums;
    if (!link.peer || !steps || steps > qwen_verify_max || steps * qwen_inbox_row > link.capacity || (!part && !moe) ||
        (!part && steps > 32 && !branch_cache))
        throw std::runtime_error("invalid Straydog part sum");
#if defined(__HIPCC__)
    constexpr unsigned one = unsigned(M::hidden / 4), half = unsigned(M::hidden / 8);   // (Qwen3.8: 640 and 320 threads)
    const QwenExpertPart experts = part ? QwenExpertPart{} : QwenExpertPart{moe->outputs, moe->probabilities, moe->selected, moe->groups, moe->plan->shared};
    if constexpr (M::id != Qwen4::id) next = nullptr;
    QwenAhead ahead{};
    if (next)
        for (int r = 0; r < 3; ++r) {
            ahead.data[r] = next[r + 1].data;
            ahead.lines[r] = next[r + 1].data ? uint32_t(next[r + 1].rows * next[r + 1].row_bytes / 64) : 0;
        }
    const unsigned sum_blocks = steps == 1 ? 1 : std::min<unsigned>(unsigned(steps * 2), 64u), threads = steps == 1 ? one : half;
    const unsigned grid = sum_blocks + (next ? qwen_ahead_threads / threads : 0);
    #define SD_PART_SUM(HOLDS, MULTI, SINGLE) qwen_part_sum<M, HOLDS, MULTI, SINGLE><<<grid, threads, 0, d.stream>>>(part, branch_cache, experts, uint32_t(steps), hidden, mixed, mixed_stride, link.state, \
        link.peer_flag, link.peer_inbox, link.inbox, link.capacity, d.await_timeout, ahead, sum_blocks, e2_meta)
    if (steps == 1) { if (part) SD_PART_SUM(false, false, true); else SD_PART_SUM(true, false, true); }
    else if (steps <= 32) { if (part) SD_PART_SUM(false, true, true); else SD_PART_SUM(true, true, true); }
    else { if (part) SD_PART_SUM(false, true, false); else SD_PART_SUM(true, true, false); }
    #undef SD_PART_SUM
    check(hipGetLastError());
#else
    (void)hidden; (void)mixed; (void)mixed_stride; (void)branch_cache; (void)e2_meta;
    throw std::runtime_error("Straydog splits a Qwen model's layers on RDNA4 only");
#endif
}
// This device's rows of a batch's sum into their streams (reduce-scatter).
// `next`: the residual update also normalizes the rows for the next HyperConnection (qwen_scatter_residual_normalize).
template<class M>
void qwen_scatter_prefill(Device& d, const float* part, size_t steps, BatchRows own, BatchRows other, float* hidden, const float* mixed,
                          const HcNext* next = nullptr) {
    constexpr size_t units = M::hidden / 8, quads = M::hidden / 4;   // (Qwen3.8: 320 and 640 a row)
    SumLink& link = d.sums;
    // (an inbox slot of `capacity` floats holds twice as many halves; whole 32 bytes, for the 16-byte stores and loads)
    if (!link.peer || !steps || std::max(own.count, other.count) * qwen_inbox_row > link.capacity * 2 || link.capacity % 8)
        throw std::runtime_error("invalid Straydog part sum");
    qwen_scatter_send<M><<<unsigned(std::min<size_t>((other.count * units + 255) / 256, 1024)), 256, 0, d.stream>>>(
        part, other.first, other.count, reinterpret_cast<__half*>(link.peer_inbox), link.state, link.capacity * 2);
    link_signal_kernel<<<1, 1, 0, d.stream>>>(link.state, link.peer_flag, d.await_timeout);
    if (next)
        qwen_scatter_residual_normalize<M><<<unsigned(own.count), 256, 0, d.stream>>>(
            part, steps, own.first, own.count, link.state, reinterpret_cast<const __half*>(link.inbox), link.capacity * 2, mixed, hidden,
            *next);
    else
        qwen_scatter_residual<M><<<unsigned((own.count * quads + 255) / 256), 256, 0, d.stream>>>(
            part, steps, own.first, own.count, link.state, reinterpret_cast<const __half*>(link.inbox), link.capacity * 2, mixed, hidden);
    check(hipGetLastError());
}
// A gather's slot: each row's halves (qwen_inbox_row a row), then each row's four mixes as floats (eight halves): Qwen3.8's 2568 halves a row.
constexpr size_t qwen_gather_row = qwen_inbox_row + 8;
// A HyperConnection's mixed rows of every row of the batch, from this device's rows' (`local`, hc_prefill's layout) and the other's.
template<class M>
void qwen_gather_mixed(Device& d, const float* local, size_t steps, BatchRows own, BatchRows other, float* mixed, __half* halves = nullptr) {
    constexpr size_t units = M::hidden / 8, quads = M::hidden / 4;   // (Qwen3.8: 320 and 640 a row)
    SumLink& link = d.sums;
    if (!link.peer || std::max(own.count, other.count) * qwen_gather_row > link.capacity * 2 || link.capacity % 8)
        throw std::runtime_error("invalid Straydog row gather");
    qwen_gather_send<M><<<unsigned(std::min<size_t>((own.count * (units + 1) + 255) / 256, 1024)), 256, 0, d.stream>>>(
        local, steps, own.first, own.count, mixed, reinterpret_cast<__half*>(link.peer_inbox), link.state, link.capacity * 2, halves);
    link_signal_kernel<<<1, 1, 0, d.stream>>>(link.state, link.peer_flag, d.await_timeout);
    qwen_gather_receive<M, false><<<unsigned(std::min<size_t>((other.count * (quads + 1) + 255) / 256, 1024)), 256, 0, d.stream>>>(
        steps, other.first, other.count, link.state, reinterpret_cast<const __half*>(link.inbox), link.capacity * 2, mixed, halves);
    check(hipGetLastError());
}
// qwen_gather_mixed in the experts' order (prefill_layer_part): the send of this device's rows to the other goes on the send stream while
// the device stream goes on with them, and once it has done what it can with its own rows alone it signals and takes the other's.
// The send is a copy (the copy engine, which takes no compute units: a send as a kernel did not overlap a GEMM, 1.4 ms for two
// that take 0.7 ms each) of this device's rows as an inbox slot holds them, staged by qwen_gather_stage in the other's rows of
// `mixed`, which nothing reads until qwen_gather_receive; into a slot of its own in the other's inbox (past the two the sums alternate
// between: the copy's address is the host's, the alternating slot's the device's count). The slot is free to write once this device's
// last signal has returned: the other raised its flag for it after it had read the slot's last use (the gather before), as with every slot.
template<class M>
__global__ void qwen_gather_stage(const float* local, size_t steps, size_t first, size_t count, float* mixed, __half* stage, __half* halves) {
    constexpr size_t H = M::hidden, units = M::hidden / 8;
    for (size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x; g < count * (units + 1); g += size_t(gridDim.x) * blockDim.x) {
        if (g < count * units) {
            const uint4 rounded = qwen_round8(local + 8 * g, mixed + first * H + 8 * g);
            *reinterpret_cast<uint4*>(stage + qwen_inbox_at<M, 8>(g)) = rounded;
            if (halves) *reinterpret_cast<uint4*>(halves + first * H + 8 * g) = rounded;
        } else {
            const size_t j = g - count * units;
            const float4 mixes = reinterpret_cast<const float4*>(local + count * H)[j];
            reinterpret_cast<float4*>(mixed + steps * H + first * 4)[j] = mixes;
            reinterpret_cast<float4*>(stage + count * qwen_inbox_row)[j] = mixes;
        }
    }
}
constexpr size_t qwen_gather_slot = 2;   // (in slots of `capacity` floats from the inbox's start)
void qwen_send_streams(Device& d) {
    if (d.send_stream) return;
    // (of the highest priority: the runtime shares a few hardware queues among the streams of a priority, in the order they were made, so a
    // stream of the device's default priority may share one with its compute stream, as the stream of the copy did after the GEMM priming of the
    // worker's start had moved the order; the helper stream, made so too, is not used by a prompt batch of parts)
    int least = 0, greatest = 0;
    check(hipDeviceGetStreamPriorityRange(&least, &greatest));
    check(hipStreamCreateWithPriority(&d.send_stream, hipStreamDefault, greatest));
    check(hipEventCreateWithFlags(&d.send_fork, hipEventDisableTiming));
    check(hipEventCreateWithFlags(&d.send_done, hipEventDisableTiming));
}
// (the stage sits in the other's rows of `mixed`, own.count * qwen_gather_row halves within other.count rows of hidden floats)
template<class M>
void qwen_gather_fork(Device& d, const float* local, size_t steps, BatchRows own, BatchRows other, float* mixed, __half* halves = nullptr) {
    constexpr size_t H = M::hidden, units = M::hidden / 8;
    SumLink& link = d.sums;
    if (!link.peer || d.send_pending || own.count * qwen_gather_row > link.capacity * 2 || link.capacity % 8 ||
        own.count * qwen_gather_row * 2 > other.count * H * 4)
        throw std::runtime_error("invalid Straydog row gather");
    qwen_send_streams(d);
    auto* stage = reinterpret_cast<__half*>(mixed + other.first * H);
    qwen_gather_stage<M><<<unsigned(std::min<size_t>((own.count * (units + 1) + 255) / 256, 1024)), 256, 0, d.stream>>>(
        local, steps, own.first, own.count, mixed, stage, halves);
    check(hipGetLastError());
    // (after the stream's last signal and the stage: the slot is free, and the copy reads what the stage wrote)
    check(hipEventRecord(d.send_fork, d.stream));
    check(hipStreamWaitEvent(d.send_stream, d.send_fork, 0));
    check(hipMemcpyAsync(link.peer_inbox + qwen_gather_slot * link.capacity, stage, own.count * qwen_gather_row * 2, hipMemcpyDefault,
                         d.send_stream));
    check(hipEventRecord(d.send_done, d.send_stream));
    d.send_pending = true;
}
// The signal waits for the copy (an event after it on the send stream); then the other's rows.
template<class M>
void qwen_gather_complete(Device& d, size_t steps, BatchRows other, float* mixed, __half* halves = nullptr) {
    constexpr size_t quads = M::hidden / 4;
    SumLink& link = d.sums;
    if (!link.peer || !d.send_pending || other.count * qwen_gather_row > link.capacity * 2) throw std::runtime_error("invalid Straydog row gather");
    check(hipStreamWaitEvent(d.stream, d.send_done, 0));
    d.send_pending = false;
    link_signal_kernel<<<1, 1, 0, d.stream>>>(link.state, link.peer_flag, d.await_timeout);
    qwen_gather_receive<M, true><<<unsigned(std::min<size_t>((other.count * (quads + 1) + 255) / 256, 1024)), 256, 0, d.stream>>>(
        steps, other.first, other.count, link.state, reinterpret_cast<const __half*>(link.inbox + qwen_gather_slot * link.capacity),
        link.capacity * 2, mixed, halves);
    check(hipGetLastError());
}
void qsa_share_signal(Device& d) {
    link_signal_kernel<<<1, 1, 0, d.stream>>>(d.sums.state, d.sums.peer_flag, d.await_timeout);
    check(hipGetLastError());
}
// This device's rows of the residual streams into the other's (`peer_hidden`, its workspace), then the other's flag raised and this
// device's waited for: every row on both, as F32.
template<class M>
void qwen_gather_hidden(Device& d, const float* hidden, float* peer_hidden, BatchRows own) {
    constexpr size_t S = 4 * M::hidden;
    check(hipMemcpyAsync(peer_hidden + own.first * S, hidden + own.first * S, own.count * S * 4, hipMemcpyDefault, d.stream));
    link_signal_kernel<<<1, 1, 0, d.stream>>>(d.sums.state, d.sums.peer_flag, d.await_timeout);
    check(hipGetLastError());
}

// After both devices' streams are idle: a sum whose wait gave up voids the pass and leaves the counts out of step, so both
// start over from zero and the call fails (peer_settle's for the sums).
void qwen_sums_settle(Device& d) {
    Device* peer = d.sums.peer;
    if (!peer) return;
    uint32_t failed[2] = {};
    for (size_t side = 0; side < 2; ++side) {
        Device& x = side ? *peer : d;
        on_device(x.ordinal, [&]() { check(hipMemcpy(&failed[side], x.sums.state + 2, 4, hipMemcpyDeviceToHost)); });
    }
    if (!failed[0] && !failed[1]) return;
    for (Device* side : {&d, peer})
        on_device(side->ordinal, [&]() { side->sums_primed = false; check(hipMemset(side->sums.state, 0, 256)); check(hipDeviceSynchronize()); });
    throw std::runtime_error("a Straydog GPU waited too long for its peer's part");
}

// A device's part of a layer's experts: its routed experts' weighted outputs, in route order, then the shared expert's when it
// holds it (decode: top_k + 1 output slots a row; prefill: the routed rows, then the shared rows).
template<class M>
__global__ void moe_part_partial(const float* outputs, const float* probabilities, const int32_t* selected, const MoeGroup* groups,
                                 size_t steps, bool prefill, bool shared, float* partial) {
    constexpr size_t H = M::hidden, K = M::top_k;
    const size_t column = size_t(blockIdx.x) * 256 + threadIdx.x, token = blockIdx.y;
    if (column >= H) return;
    float sum = moe_own_partial<M>(outputs, probabilities, selected, groups, steps, prefill, token, column);
    if (shared) {
        const float* row = prefill ? outputs + (steps * K + token) * H : outputs + (token * (K + 1) + K) * H;
        sum += probabilities[token * (K + 1) + K] * row[column];
    }
    partial[token * H + column] = sum;
}

// The shared expert's half (ResidentMoe::half): silu(gate) * up of its ffn / 2 columns (Qwen3.8 320), rows of gate and up `stride` apart
// into rows `product_stride` apart.
template<class M>
__global__ void moe_half_product(const float* gate, const float* up, size_t stride, float* product, size_t product_stride) {
    const size_t row = blockIdx.x;
    for (size_t column = threadIdx.x; column < M::ffn / 2; column += blockDim.x) {
        const float g = gate[row * stride + column];
        product[row * product_stride + column] = g * hc_sigmoid(g) * up[row * stride + column];
    }
}
// A prompt batch's rows through the part's half of the shared expert (beside the grouped experts, which run without it): FP16
// GEMMs as the batch's other projections, its rows into the shared rows of the outputs. (Its scratch: the gate/up area, whose
// routed rows the kernels queued before it have read.)
template<class M>
void moe_half_batch(Device& d, const StepMoe& moe, size_t steps, const float* input) {
    constexpr size_t hidden = M::hidden, width = M::ffn / 2;   // (Qwen3.8: 2560 and the half's 320 columns)
    const ResidentMoe& plan = *moe.plan;
    float* gate = moe.gate_up; float* up = gate + steps * width; float* product = up + steps * width;
    auto* half = reinterpret_cast<__half*>(product + steps * width);
    const bool cast = batch_half(d, steps);
    if (cast) batch_cast(d, input, half, steps * hidden);
    batch_project(d, plan.half[0], steps, input, half, gate);
    batch_project(d, plan.half[1], steps, input, half, up);
    moe_half_product<M><<<unsigned(steps), unsigned(width), 0, d.stream>>>(gate, up, width, product, width);
    if (cast) batch_cast(d, product, half, steps * width);
    batch_project(d, plan.half[2], steps, product, half, moe.outputs + steps * M::top_k * hidden);
    check(hipGetLastError());
}

// A chunk of this device's own rows through every routed expert and the whole shared expert (DecoderLayer::moe_rows): each row's
// weighted sum of its routes and the shared expert, into `result` (the rows' own place in `branch`), as moe_combine forms it.
template<class M>
__global__ void qwen_rows_combine(const float* outputs, const float* probabilities, size_t steps, float* result) {
    constexpr size_t H = M::hidden, K = M::top_k;
    const size_t index = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (index >= steps * H) return;
    const size_t token = index / H, col = index % H;
    float sum = 0;
    for (size_t route = 0; route < K; ++route) sum += probabilities[token * (K + 1) + route] * outputs[(token * K + route) * H + col];
    result[index] = sum + probabilities[token * (K + 1) + K] * outputs[(steps * K + token) * H + col];
}
// The residual update of this device's own rows from their sums held here (qwen_rows_combine's: no other device's part), and with `next`
// the normalize of the next HyperConnection folded in, as qwen_scatter_residual_normalize's; `mixes`: the rows' four mixes each.
template<class M, bool normalize>
__global__ void __launch_bounds__(256) qwen_rows_residual(const float* sums, size_t count, const float* mixes, float* hidden, HcNext next) {
    constexpr size_t H = M::hidden, per_thread = M::hidden / 256;
    static_assert(M::hidden % 256 == 0, "a stream's columns are whole rounds of the block");
    const size_t local = blockIdx.x, t = threadIdx.x;
    if (local >= count) return;
    const float mix[4] = {mixes[local * 4], mixes[local * 4 + 1], mixes[local * 4 + 2], mixes[local * 4 + 3]};
    float* streams = hidden + local * 4 * H;
    float values[4][per_thread], totals[4] = {0, 0, 0, 0};
    for (size_t k = 0; k < per_thread; ++k) {
        const size_t column = t + 256 * k;
        const float total = sums[local * H + column];
        for (size_t stream = 0; stream < 4; ++stream) {
            const float value = fmaf(mix[stream], total, streams[stream * H + column]);
            streams[stream * H + column] = value;
            values[stream][k] = value;
            totals[stream] = fmaf(value, value, totals[stream]);
        }
    }
    if constexpr (!normalize) return;
    __shared__ float sum[4][256];
    for (size_t stream = 0; stream < 4; ++stream) sum[stream][t] = totals[stream];
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (t < stride)
            for (size_t stream = 0; stream < 4; ++stream) sum[stream][t] += sum[stream][t + stride];
        __syncthreads();
    }
    for (size_t stream = 0; stream < 4; ++stream) {
        const float denominator = sqrtf(sum[stream][0] / float(H) + 1e-6f);
        if (t == 0) next.denominators[local * 4 + stream] = denominator;
        for (size_t k = 0; k < per_thread; ++k) {
            const size_t column = t + 256 * k;
            next.half[local * 4 * H + stream * H + column] =
                float_to_half_sat(hc_f32(values[stream][k] / denominator * next.norm[stream * H + column]));
        }
    }
}

// The part's matrices of a layer, from its registered operands (register_decoder_layer's rows and columns for two parts).
template<class M>
void qwen_part_matrices(const DecoderLayer& plan, bool linear, Matrix (&m)[6]) {
    using H = QwenHeads<M, 2>;
    constexpr size_t W = M::hidden;
    const size_t gd_rows[5] = {H::channels, H::gate, H::value, H::value, W}, gd_cols[5] = {W, W, W, W, H::gate};
    const size_t qs_rows[6] = {H::query * 512, H::kv * 256, H::kv * 256, 512, 128, W};
    const size_t qs_cols[6] = {W, W, W, W, W, H::query * 256};
    const size_t count = linear ? 5 : 6;
    for (size_t i = 0; i < count; ++i) {
        const size_t rows = linear ? gd_rows[i] : qs_rows[i], cols = linear ? gd_cols[i] : qs_cols[i];
        const int kind = plan.kinds[4 + i];
        m[i] = {static_cast<const uint8_t*>(plan.pointers[4 + i]), matrix_row_bytes(kind, cols), rows, cols, 0, 0, 0, kind};
    }
}

// verify_layer's steps for a part: the attention or DeltaNet heads of the part into its part of the output projection, summed
// into the streams; then the experts it holds, summed alike.
// `next`: the layer after it in the same launch sequence (its first HyperConnection's weights read ahead by this layer's last sum).
template<class M>
void verify_layer_part(Device& d, DecoderLayer& plan, size_t steps, const VerifyLayout& v, const DecoderLayer* next) {
    using H = QwenHeads<M, 2>;
    constexpr size_t W = M::hidden;
    void* const* pointers = plan.pointers.data(); const int* kinds = plan.kinds.data();
    const bool linear = decoder_linear<M>(plan.index);
    const size_t attention = linear ? 9 : 10;
    Matrix hc[4];
    hc_operands<M>(pointers, kinds, hc);
    // (a DeltaNet layer's history copy for its tokens rides in the HyperConnection's second launch)
    const HcCopy copy = linear ? gdn_history_copy<M>(d, static_cast<float*>(plan.states[0]), 2) : HcCopy{};
    hc_decode_qwen<M>(d, hc, true, v.hidden, d.output, v.mixed, steps, W + 4, copy);
    dflash2_tap_input_verify<M>(d, plan.index, v.mixed, W + 4, 0, steps);
    Matrix m[6];
    qwen_part_matrices<M>(plan, linear, m);
    if (linear) {
        size_t offset = 0;
        for (size_t i = 0; i < 4; ++i) { m[i].output_offset = offset; offset += m[i].rows; }
        gemv_qwen(d, m, 4, v.mixed, plan.projections, steps, W + 4, H::projection);
        void* const* p = pointers + 4;
        auto* conv = static_cast<float*>(plan.states[0]); auto* recurrent = static_cast<float*>(plan.states[1]);
        gdn_tokens<H><<<unsigned(H::value), gdn_threads, 0, d.stream>>>(recurrent, gdn_history_snapshot<M>(d, conv, 2, false), recurrent, conv,
            static_cast<const float*>(p[5]), static_cast<const float*>(p[6]), static_cast<const float*>(p[7]),
            static_cast<const float*>(p[8]), plan.projections, H::projection, steps, plan.snapshot, v.post);
        gemv_qwen(d, &m[4], 1, v.post, v.branch, steps, H::gate, W);
    } else {
        size_t offset = 0;
        for (size_t i = 0; i < 5; ++i) { m[i].output_offset = offset; offset += m[i].rows; }
        gemv_qwen(d, m, 5, v.mixed, v.qsa, steps, W + 4, verify_qsa<M>);
        qsa_decode_attend_rows<H>(d, pointers + 4, plan.states[0], plan.states[1], plan.states[2], plan.context, v.positions,
                                  v.positions + verify_ropes_for<M>(), v.qsa, verify_qsa<M>, v.attended, steps,
                                  paged_kv_desc_for(d, plan.paged_qsa_layer, plan.active_paged_slot),
                                  paged_kv_history_for(d, plan.paged_qsa_layer, plan.active_paged_slot,
                                                       static_cast<float*>(plan.states[1]), plan.context / 4 + 1));
        gemv_qwen(d, &m[5], 1, v.attended, v.branch, steps, H::query * 256, W);
    }
    hc_operands<M>(pointers + 4 + attention, kinds + 4 + attention, hc);
    qwen_sum_rows<M>(d, v.branch, steps, v.hidden, v.mixed, W + 4, nullptr, hc);
    hc_decode_qwen<M>(d, hc, true, v.hidden, d.output, v.mixed, steps, W + 4);
    const TokenMoe moe = token_moe<M>(d, plan.moe, steps);
    moe_tokens_experts<M>(d, moe, steps, v.mixed, W + 4);
    Matrix after[4];
    if (next) hc_operands<M>(next->pointers.data(), next->kinds.data(), after);
    qwen_sum_rows<M>(d, nullptr, steps, v.hidden, v.mixed, W + 4, &moe, next ? after : nullptr, v.branch);
    dflash2_tap_verify<M>(d, plan.index, v.hidden, 0, steps);
}

// E2 continuous-batched counterpart of `verify_layer_part`: shares HyperConnection, dense projections,
// SumLink reductions, and Routed+Shared MoE across all `total_steps` rows while running batched
// meta-driven (Paged KV) or per-slot DeltaNet recurrence / QSA attention.
template<class M>
void verify_layer_part_batch(Device& d, DecoderLayer& plan, const sd_batch_slot* slots, size_t num_slots,
                             size_t total_steps, const VerifyLayout& v, const DecoderLayer* next,
                             bool use_e2_meta, size_t total_groups) {
    using H = QwenHeads<M, 2>;
    constexpr size_t W = M::hidden;
    void* const* pointers = plan.pointers.data(); const int* kinds = plan.kinds.data();
    const bool linear = decoder_linear<M>(plan.index);
    const size_t attention = linear ? 9 : 10;
    Matrix hc[4];
    hc_operands<M>(pointers, kinds, hc);
    const E2BatchMeta* meta_ptr = use_e2_meta ? d.e2_meta_dev : nullptr;
    const HcCopyBatch batch_copy = (use_e2_meta && linear) ? gdn_history_copy_batch<M>(d, uint32_t(plan.index), 2) : HcCopyBatch{};
    const bool conv_copied = hc_decode_qwen<M>(d, hc, true, v.hidden, d.output, v.mixed, total_steps, W + 4, HcCopy{},
                                               meta_ptr, (use_e2_meta && linear) ? &batch_copy : nullptr);
    dflash2_tap_input_verify<M>(d, plan.index, v.mixed, W + 4, 0, total_steps);
    Matrix m[6];
    qwen_part_matrices<M>(plan, linear, m);
    if (linear) {
        size_t offset = 0;
        for (size_t i = 0; i < 4; ++i) { m[i].output_offset = offset; offset += m[i].rows; }
        gemv_qwen(d, m, 4, v.mixed, plan.projections, total_steps, W + 4, H::projection);
        void* const* p = pointers + 4;
        if (use_e2_meta) {
            gdn_tokens_batch<M, H>(d, uint32_t(plan.index), 2, num_slots, p, plan.projections, H::projection, v.post, total_steps, conv_copied);
        } else {
            for (size_t s = 0; s < num_slots; ++s) {
                const DecoderSlotState& st = plan.slot_states[slots[s].slot];
                const size_t off = slots[s].row_off;
                const size_t n_i = slots[s].rows;
                auto* conv = static_cast<float*>(st.states[0]);
                auto* recurrent = static_cast<float*>(st.states[1]);
                const float* history_in = gdn_history_snapshot_kernel<M>(d, conv, 2);
                gdn_tokens<H><<<unsigned(H::value), gdn_threads, 0, d.stream>>>(
                    recurrent, history_in, recurrent, conv,
                    static_cast<const float*>(p[5]), static_cast<const float*>(p[6]), static_cast<const float*>(p[7]),
                    static_cast<const float*>(p[8]), plan.projections + off * H::projection, H::projection,
                    n_i, st.snapshot, v.post + off * H::gate);
            }
        }
        gemv_qwen(d, &m[4], 1, v.post, v.branch, total_steps, H::gate, W);
    } else {
        size_t offset = 0;
        for (size_t i = 0; i < 5; ++i) { m[i].output_offset = offset; offset += m[i].rows; }
        gemv_qwen(d, m, 5, v.mixed, v.qsa, total_steps, W + 4, verify_qsa<M>);
        if (use_e2_meta) {
            qsa_decode_attend_batch<H>(d, uint32_t(plan.index), plan.paged_qsa_layer, pointers + 4,
                                       d.paged_kv.kv_pool, d.paged_kv.index_pool, plan.states[2], plan.context,
                                       v.qsa, verify_qsa<M>, v.attended, total_steps, total_groups);
        } else {
            for (size_t s = 0; s < num_slots; ++s) {
                const DecoderSlotState& st = plan.slot_states[slots[s].slot];
                const size_t off = slots[s].row_off;
                const size_t n_i = slots[s].rows;
                qsa_decode_attend_rows<H>(d, pointers + 4, st.states[0], st.states[1], st.states[2], plan.context,
                                          v.positions + off, v.positions + verify_ropes_for<M>() + off,
                                          v.qsa + off * verify_qsa<M>, verify_qsa<M>,
                                          v.attended + off * H::query * 256, n_i,
                                          paged_kv_desc_for(d, plan.paged_qsa_layer, st.paged_slot),
                                          paged_kv_history_for(d, plan.paged_qsa_layer, st.paged_slot,
                                                               static_cast<float*>(st.states[1]), plan.context / 4 + 1));
            }
        }
        gemv_qwen(d, &m[5], 1, v.attended, v.branch, total_steps, H::query * 256, W);
    }
    hc_operands<M>(pointers + 4 + attention, kinds + 4 + attention, hc);
    qwen_sum_rows<M>(d, v.branch, total_steps, v.hidden, v.mixed, W + 4, nullptr, hc, nullptr, meta_ptr);
    hc_decode_qwen<M>(d, hc, true, v.hidden, d.output, v.mixed, total_steps, W + 4, HcCopy{}, meta_ptr);
    const TokenMoe moe = token_moe<M>(d, plan.moe, total_steps);
    moe_tokens_experts<M>(d, moe, total_steps, v.mixed, W + 4, meta_ptr);
    Matrix after[4];
    if (next) hc_operands<M>(next->pointers.data(), next->kinds.data(), after);
    qwen_sum_rows<M>(d, nullptr, total_steps, v.hidden, v.mixed, W + 4, &moe, next ? after : nullptr, v.branch, meta_ptr);
    dflash2_tap_verify<M>(d, plan.index, v.hidden, 0, total_steps);
}

// A prefill batch through a layer's part: prefill_span's steps, the HyperConnections and residual updates of this device's rows
// (BatchRows), each output a part of a sum.
// `normalized`: the layer before's last scatter normalized the rows for this layer's first HyperConnection; `next`: this layer's
// last scatter does so for the next layer's.
template<class M>
void prefill_layer_part(Device& d, size_t layer, size_t position, size_t steps, float* hidden, float* mixed, float* branch,
                        bool normalized = false, bool next = false) {
    using H = QwenHeads<M, 2>;
    constexpr size_t W = M::hidden;
    const auto& plan = d.decoder.find(layer)->second;
    auto* pointers = plan.pointers.data(); const int* kinds = plan.kinds.data();
    const auto& experts = *d.resident.find(plan.moe)->second;
    float* scratch = experts.workspace;
    // (the workspace holds the rows' scratch of every stage but the experts', which run in chunks of the plan's capacity, below: a part's, with the
    // HyperConnections' over this device's half of the rows)
    const auto workspace = d.allocations.find(scratch);
    if (workspace == d.allocations.end() || steps > prefill_rows_max ||
        std::max({(steps + 1) / 2 * hc_batch_floats_of<M>(), steps * gdn_batch_floats_of<H>(), steps * qsa_batch_floats_of<H>()}) >
            workspace->second / 4)
        throw std::runtime_error("prefill batch exceeds the resident expert workspace");
    const bool linear = decoder_linear<M>(layer);
    // (STRAYDOG_PREFILL_PHASES: a batch begins at this device's first layer, as prefill_span counts them; each layer is its own call here)
    if (d.phase_on) {
        d.phase_mtp = layer == M::layers;
        if (d.phase_first == size_t(-1)) {
            d.phase_first = M::layers;
            for (const auto& entry : d.decoder) d.phase_first = std::min(d.phase_first, entry.first);
        }
        const bool start = layer == d.phase_first;
        if (start) ++d.phase_batches;
        ++d.phase_layers;
        phase(d, start ? "gap_batch_start" : "gap_layer_start");
    }
    const BatchRows own = batch_rows(steps, plan.part), other = batch_rows(steps, 1 - plan.part);
    // (with FP16 projections, each scatter's residual update normalizes the rows for the HyperConnection after it)
    const bool fold = batch_half(d, own.count);
    // (the HyperConnections' rows in `branch` before they are gathered: the last sum has read the branch there)
    hc_prefill<M>(d, pointers, kinds, own.count, hidden + own.first * 4 * W, branch, scratch, fold && normalized);
    // (this device's rows of the layer's attention input, before they are gathered: `branch` holds them from row own.first)
    dflash2_tap_input_prefill<M>(d, layer, branch - own.first * W, position, own.first, own.count);
    // A DeltaNet layer's big projections (qkv, gate) of this device's rows run while its rows go to the other (qwen_gather_fork), the other's after
    // they have come: for the halves of a batch of 8192 rows, whose GEMMs over 4096 rows give each row the bits they do over 8192 (the beta and
    // alpha products of a few rows each, whose GEMMs do not, stay over the whole batch). A batch of 4096 rows was slower so (2048-row GEMMs).
    const bool project_first = linear && d.parts_overlap && batch_half(d, steps) && fold && own.count == other.count && own.count == 4096;
    // (with FP16 projections, the gather leaves the rows' halves where the attention's GEMMs read them: the halves it rounded them to, which
    // the attention's own cast of the rows would make again)
    __half* halves = !batch_half(d, steps) ? nullptr : linear ? gdn_input_halves<H>(scratch, steps) : qsa_input_halves<H>(scratch, steps);
    if (reinterpret_cast<uintptr_t>(halves) % 16) throw std::runtime_error("a gather's halves are not 16-byte aligned");
    if (project_first) qwen_gather_fork<M>(d, branch, steps, own, other, mixed, halves);
    else qwen_gather_mixed<M>(d, branch, steps, own, other, mixed, halves);
    if (linear) {
        const size_t chunk = d.input_capacity >= 16 * 1024 * 1024 ? 512 : 128;
        GdnSplit split{{own.first, other.first}, {own.count, other.count}, [&]() { qwen_gather_complete<M>(d, steps, other, mixed, halves); }};
        gdn_prefill<H>(d, pointers + 4, kinds + 4, plan.states[0], plan.states[1], steps, chunk, mixed, branch, scratch,
                       project_first ? &split : nullptr, halves != nullptr);
    } else {
        qsa_prefill<H>(d, pointers + 4, kinds + 4, plan.states[0], plan.states[1], plan.states[2], plan.context, position, steps, mixed,
                       branch, scratch, int(plan.part), halves != nullptr,
                       paged_kv_desc_for(d, plan.paged_qsa_layer, plan.active_paged_slot),
                       paged_kv_history_for(d, plan.paged_qsa_layer, plan.active_paged_slot,
                                            static_cast<float*>(plan.states[1]), plan.context / 4 + 1));
        if (steps > 1) kv_prefetch_from(d, layer + 1, position);
    }
    void* const* second = pointers + 4 + (linear ? 9 : 10);
    const HcNext second_next = hc_next<M>(static_cast<const float*>(second[0]), scratch, own.count);
    qwen_scatter_prefill<M>(d, branch, steps, own, other, hidden, mixed, fold ? &second_next : nullptr);
    hc_prefill<M>(d, second, kinds + 4 + (linear ? 9 : 10), own.count, hidden + own.first * 4 * W, branch, scratch, fold);
    // Experts on both GPUs (DecoderLayer::moe_rows): this device's own rows through every routed expert and the whole shared expert, at
    // most a chunk of the plan's capacity at a time; no gather before and no sum of parts after: each row's weighted sum goes into
    // `branch` in its own place and into its streams here.
    if (plan.moe_rows && batch_half(d, own.count)) {
        const ResidentMoe& whole = *d.resident.find(plan.moe_rows)->second;
        const float* mixes = branch + own.count * W;
        for (size_t first = 0, count = 0; first < own.count; first += count) {
            const size_t left = own.count - first, chunks = (left + whole.capacity - 1) / whole.capacity;
            count = left / chunks + (left % chunks ? 1 : 0);
            if (left - count == 1) --count;   // (none of a lone row)
            float* rows = branch + first * W;
            const StepMoe moe = step_moe<M>(d, plan.moe_rows, count);
            moe_steps_route<M>(d, moe, count, rows);
            moe_steps_compute<M>(d, moe, count, rows);
            qwen_rows_combine<M><<<unsigned((count * W + 255) / 256), 256, 0, d.stream>>>(moe.outputs, moe.probabilities, count, rows);
            check(hipGetLastError());
        }
        float* own_hidden = hidden + own.first * 4 * W;
        if (fold && next) {
            const auto& following = d.decoder.find(layer + 1)->second;
            const HcNext first_next = hc_next<M>(static_cast<const float*>(following.pointers[0]),
                                                 d.resident.find(following.moe)->second->workspace, own.count);
            qwen_rows_residual<M, true><<<unsigned(own.count), 256, 0, d.stream>>>(branch, own.count, mixes, own_hidden, first_next);
        } else {
            qwen_rows_residual<M, false><<<unsigned(own.count), 256, 0, d.stream>>>(branch, own.count, mixes, own_hidden, HcNext{});
        }
        check(hipGetLastError());
        dflash2_tap_prefill<M>(d, layer, hidden, position, own.first, own.count);
        return;
    }
    // The experts of at most `experts.capacity` rows at a time (a batch of no more is one chunk, as ever): each row's routes and outputs are its own,
    // so the chunks give a row the sum a batch of its own would; a wider batch's chunks read the experts again, as the batches of that width do. The
    // chunks are as even as can be, none of a lone row (a row alone takes the decode layout of the experts' outputs).
    const size_t chunks = (steps + experts.capacity - 1) / experts.capacity;
    struct Chunk { size_t first, count; };
    std::vector<Chunk> order(chunks);
    for (size_t chunk_index = 0, first = 0; chunk_index < chunks; ++chunk_index) {
        order[chunk_index] = {first, steps / chunks + (chunk_index < steps % chunks ? 1 : 0)};
        first += order[chunk_index].count;
    }
    // Where the chunks fall within the devices' rows (BatchRows), this device's rows' chunks run first, beside its send of them to the other
    // (qwen_gather_fork), and the other's rows' chunks once those have arrived: only the order of the chunks changes.
    size_t own_chunks = 0;
    if (d.parts_overlap && chunks >= 2)
        for (size_t at = 1; at < chunks; ++at)
            if (order[at].first == batch_rows(steps, 0).count) own_chunks = plan.part ? chunks - at : at;
    if (own_chunks) {
        if (plan.part) std::rotate(order.begin(), order.begin() + (chunks - own_chunks), order.end());
        qwen_gather_fork<M>(d, branch, steps, own, other, mixed);
    } else {
        qwen_gather_mixed<M>(d, branch, steps, own, other, mixed);
    }
    for (size_t at = 0; at < chunks; ++at) {
        if (own_chunks && at == own_chunks) qwen_gather_complete<M>(d, steps, other, mixed);
        const size_t first = order[at].first, count = order[at].count;
        const float* rows = mixed + first * W;
        const StepMoe moe = step_moe<M>(d, plan.moe, count);
        moe_steps_route<M>(d, moe, count, rows);
        moe_steps_compute<M>(d, moe, count, rows);
        const bool half = moe.plan->half[0].data != nullptr;
        if (half) moe_half_batch<M>(d, moe, count, rows);
        moe_part_partial<M><<<dim3(unsigned(W / 256), unsigned(count)), 256, 0, d.stream>>>(moe.outputs, moe.probabilities, moe.selected,
                                                                                            moe.groups, count, true, moe.plan->shared || half,
                                                                                            branch + first * W);
    }
    if (fold && next) {
        const auto& following = d.decoder.find(layer + 1)->second;
        const HcNext first_next = hc_next<M>(static_cast<const float*>(following.pointers[0]),
                                             d.resident.find(following.moe)->second->workspace, own.count);
        qwen_scatter_prefill<M>(d, branch, steps, own, other, hidden, mixed, &first_next);
    } else {
        qwen_scatter_prefill<M>(d, branch, steps, own, other, hidden, mixed);
    }
    dflash2_tap_prefill<M>(d, layer, hidden, position, own.first, own.count);
}

// Layers [begin, end) of a prompt's batch on both devices, layer by layer (each device queues a layer before the other device's
// sums of it wait for it: nothing on the host waits until both have queued the span). The input rows (none: the rows the
// span before left in the workspaces) go to both; the last `output_rows` rows come back from the second. Between a batch's spans
// each device holds its rows (BatchRows); after the first layer (the PLE layer reads every row on both) and the last, both hold
// every row. A span without output rows is only queued: its check for non-finite rows accumulates (flags[3]) until a span with
// them waits for both devices (a batch's spans then run with no host round trip between them).
template<class M>
void prefill_span_parts(Device& a, Device& b, size_t begin, size_t end, size_t position, size_t steps, const float* input,
                        float* output, size_t output_rows) {
    constexpr size_t W = M::hidden, S = 4 * M::hidden;
    if (begin >= end || end > M::layers + 1 || !steps || steps > prefill_rows_max || end - begin > 4 || output_rows > steps ||
        (output_rows && !output) || a.sums.peer != &b || b.sums.peer != &a || a.qwen_model != b.qwen_model)
        throw std::runtime_error("invalid prefill span of parts");
    Device* sides[2] = {&a, &b};
    float* workspaces[2] = {};
    for (size_t side = 0; side < 2; ++side) {
        Device& d = *sides[side];
        for (size_t layer = begin; layer < end; ++layer) {
            auto found = d.decoder.find(layer);
            if (found == d.decoder.end() || found->second.parts != 2 || found->second.part != side || steps > found->second.capacity ||
                position > found->second.context || steps > found->second.context - position ||
                (workspaces[side] && workspaces[side] != found->second.workspace))
                throw std::runtime_error("prefill span has no compatible layer part");
            workspaces[side] = found->second.workspace;
        }
    }
    for (size_t side = 0; side < 2; ++side) {
        Device& d = *sides[side];
        on_device(d.ordinal, [&]() {
            // (a send left queued by a span that failed half way: finished, and forgotten)
            if (d.send_pending) { check(hipStreamSynchronize(d.send_stream)); d.send_pending = false; }
            if (input) upload(d, workspaces[side], input, steps * S * 4);
            if (steps > 1) kv_prefetch_from(d, begin, position);
        });
    }
    for (size_t layer = begin; layer < end; ++layer)
        for (size_t side = 0; side < 2; ++side) {
            Device& d = *sides[side];
            float* hidden = workspaces[side]; float* mixed = hidden + steps * S; float* branch = mixed + steps * (W + 4);
            on_device(d.ordinal, [&]() {
                prefill_layer_part<M>(d, layer, position, steps, hidden, mixed, branch, layer > begin, layer + 1 < end);
            });
        }
    const bool whole = end == 1 || end == M::layers || output_rows;
    for (size_t side = 0; side < 2; ++side) {
        Device& d = *sides[side];
        const BatchRows own = batch_rows(steps, side);
        on_device(d.ordinal, [&]() {
            if (whole) qwen_gather_hidden<M>(d, workspaces[side], workspaces[1 - side], own);
            decoder_nonfinite<<<256, 256, 0, d.stream>>>(workspaces[side] + own.first * S, own.count * S, d.flags + 3);
            check(hipGetLastError());
        });
    }
    if (!output_rows) return;
    unsigned flags[2] = {};
    for (size_t side = 0; side < 2; ++side) {
        Device& d = *sides[side];
        on_device(d.ordinal, [&]() {
            download(d, &flags[side], d.flags + 3, 4);
            check(hipMemsetAsync(d.flags + 3, 0, 4, d.stream));
            if (side == 1) download(d, output, workspaces[side] + (steps - output_rows) * S, output_rows * S * 4);
        });
    }
    qwen_sums_settle(a);
    if (flags[0] || flags[1]) throw std::runtime_error("Straydog GPU produced non-finite decoder state");
}
void prefill_span_parts(Device& a, Device& b, size_t begin, size_t end, size_t position, size_t steps, const float* input,
                        float* output, size_t output_rows) {
    with_qwen_model(a.qwen_model, [&](auto m) {
        prefill_span_parts<decltype(m)>(a, b, begin, end, position, steps, input, output, output_rows);
    });
}

// Phase 4C: 2-GPU TP=2 multi-request batched prefill layer part (3-stage split: shared HC + input GEMMs,
// per-slot DeltaNet recurrence / Paged QSA attention, shared o_proj + Grouped MoE + scatter residual).
template<class M>
void prefill_layer_part_multi(Device& d, size_t layer, const sd_prefill_slot* slots, size_t num_slots,
                              size_t total_steps, float* hidden, float* mixed, float* branch,
                              bool normalized = false, bool next = false) {
    using H = QwenHeads<M, 2>;
    constexpr size_t W = M::hidden;
    const auto& plan = d.decoder.find(layer)->second;
    auto* pointers = plan.pointers.data(); const int* kinds = plan.kinds.data();
    const auto& experts = *d.resident.find(plan.moe)->second;
    float* scratch = experts.workspace;
    const auto workspace = d.allocations.find(scratch);
    if (workspace == d.allocations.end() || total_steps > prefill_rows_max ||
        std::max({(total_steps + 1) / 2 * hc_batch_floats_of<M>(), total_steps * gdn_batch_floats_of<H>(), total_steps * qsa_batch_floats_of<H>()}) >
            workspace->second / 4)
        throw std::runtime_error("multi-slot prefill batch exceeds the resident expert workspace");
    const bool linear = decoder_linear<M>(layer);
    const BatchRows own = batch_rows(total_steps, plan.part), other = batch_rows(total_steps, 1 - plan.part);
    const bool fold = batch_half(d, own.count);
    hc_prefill<M>(d, pointers, kinds, own.count, hidden + own.first * 4 * W, branch, scratch, fold && normalized);
    dflash2_tap_input_prefill_multi<M>(d, layer, branch - own.first * W, own.first, own.count, slots, num_slots);
    __half* halves = !batch_half(d, total_steps) ? nullptr : linear ? gdn_input_halves<H>(scratch, total_steps) : qsa_input_halves<H>(scratch, total_steps);
    if (reinterpret_cast<uintptr_t>(halves) % 16) throw std::runtime_error("multi-slot gather halves are not 16-byte aligned");
    qwen_gather_mixed<M>(d, branch, total_steps, own, other, mixed, halves);
    if (linear) {
        const size_t chunk = d.input_capacity >= 16 * 1024 * 1024 ? 512 : 128;
        gdn_prefill_multi<H>(d, plan, slots, num_slots, total_steps, chunk, mixed, branch, scratch, halves != nullptr);
    } else {
        qsa_prefill_multi<H>(d, plan, slots, num_slots, total_steps, mixed, branch, scratch, int(plan.part), halves != nullptr);
    }
    void* const* second = pointers + 4 + (linear ? 9 : 10);
    const HcNext second_next = hc_next<M>(static_cast<const float*>(second[0]), scratch, own.count);
    qwen_scatter_prefill<M>(d, branch, total_steps, own, other, hidden, mixed, fold ? &second_next : nullptr);
    hc_prefill<M>(d, second, kinds + 4 + (linear ? 9 : 10), own.count, hidden + own.first * 4 * W, branch, scratch, fold);
    if (plan.moe_rows && batch_half(d, own.count)) {
        const ResidentMoe& whole = *d.resident.find(plan.moe_rows)->second;
        const float* mixes = branch + own.count * W;
        for (size_t first = 0, count = 0; first < own.count; first += count) {
            const size_t left = own.count - first, chunks = (left + whole.capacity - 1) / whole.capacity;
            count = left / chunks + (left % chunks ? 1 : 0);
            if (left - count == 1) --count;
            float* rows = branch + first * W;
            const StepMoe moe = step_moe<M>(d, plan.moe_rows, count);
            moe_steps_route<M>(d, moe, count, rows);
            moe_steps_compute<M>(d, moe, count, rows);
            qwen_rows_combine<M><<<unsigned((count * W + 255) / 256), 256, 0, d.stream>>>(moe.outputs, moe.probabilities, count, rows);
            check(hipGetLastError());
        }
        float* own_hidden = hidden + own.first * 4 * W;
        if (fold && next) {
            const auto& following = d.decoder.find(layer + 1)->second;
            const HcNext first_next = hc_next<M>(static_cast<const float*>(following.pointers[0]),
                                                 d.resident.find(following.moe)->second->workspace, own.count);
            qwen_rows_residual<M, true><<<unsigned(own.count), 256, 0, d.stream>>>(branch, own.count, mixes, own_hidden, first_next);
        } else {
            qwen_rows_residual<M, false><<<unsigned(own.count), 256, 0, d.stream>>>(branch, own.count, mixes, own_hidden, HcNext{});
        }
        check(hipGetLastError());
        dflash2_tap_prefill_multi<M>(d, layer, hidden, own.first, own.count, slots, num_slots);
        return;
    }
    const size_t chunks = (total_steps + experts.capacity - 1) / experts.capacity;
    struct Chunk { size_t first, count; };
    std::vector<Chunk> order(chunks);
    for (size_t chunk_index = 0, first = 0; chunk_index < chunks; ++chunk_index) {
        order[chunk_index] = {first, total_steps / chunks + (chunk_index < total_steps % chunks ? 1 : 0)};
        first += order[chunk_index].count;
    }
    qwen_gather_mixed<M>(d, branch, total_steps, own, other, mixed);
    for (size_t at = 0; at < chunks; ++at) {
        const size_t first = order[at].first, count = order[at].count;
        const float* rows = mixed + first * W;
        const StepMoe moe = step_moe<M>(d, plan.moe, count);
        moe_steps_route<M>(d, moe, count, rows);
        moe_steps_compute<M>(d, moe, count, rows);
        const bool half = moe.plan->half[0].data != nullptr;
        if (half) moe_half_batch<M>(d, moe, count, rows);
        moe_part_partial<M><<<dim3(unsigned(W / 256), unsigned(count)), 256, 0, d.stream>>>(
            moe.outputs, moe.probabilities, moe.selected, moe.groups, count, true, moe.plan->shared || half,
            branch + first * W);
    }
    if (fold && next) {
        const auto& following = d.decoder.find(layer + 1)->second;
        const HcNext first_next = hc_next<M>(static_cast<const float*>(following.pointers[0]),
                                             d.resident.find(following.moe)->second->workspace, own.count);
        qwen_scatter_prefill<M>(d, branch, total_steps, own, other, hidden, mixed, &first_next);
    } else {
        qwen_scatter_prefill<M>(d, branch, total_steps, own, other, hidden, mixed);
    }
    dflash2_tap_prefill_multi<M>(d, layer, hidden, own.first, own.count, slots, num_slots);
}

template<class M>
void prefill_span_parts_multi(Device& a, Device& b, size_t begin, size_t end, const sd_prefill_slot* slots,
                              size_t num_slots, const float* input, float* output, size_t output_rows) {
    constexpr size_t W = M::hidden, S = 4 * M::hidden;
    if (begin >= end || end > M::layers || !slots || num_slots < 2 || num_slots > 8 || end - begin > 4 ||
        (output_rows && !output) || a.sums.peer != &b || b.sums.peer != &a || a.qwen_model != b.qwen_model)
        throw std::runtime_error("invalid multi-slot prefill span of parts");
    size_t total_steps = 0, wanted_count = 0;
    for (size_t s = 0; s < num_slots; ++s) {
        if (!slots[s].rows || slots[s].row_off != total_steps || slots[s].tap_rows > slots[s].rows)
            throw std::runtime_error("invalid multi-slot prefill parts slot layout");
        if (slots[s].want_output) ++wanted_count;
        total_steps += slots[s].rows;
    }
    if (!total_steps || total_steps > prefill_rows_max || (output_rows && output_rows != wanted_count))
        throw std::runtime_error("invalid multi-slot prefill parts total steps");
    Device* sides[2] = {&a, &b};
    float* workspaces[2] = {};
    for (size_t side = 0; side < 2; ++side) {
        Device& d = *sides[side];
        for (size_t s = 0; s < num_slots; ++s) {
            if (slots[s].tap_rows && (!d.dflash_prefill_tap || size_t(slots[s].tap_off) + size_t(slots[s].tap_rows) > d.dflash_prefill_cap))
                throw std::runtime_error("multi-slot prefill parts DFlash2 tap exceeds allocated capacity");
        }
        for (size_t layer = begin; layer < end; ++layer) {
            auto found = d.decoder.find(layer);
            if (found == d.decoder.end() || found->second.parts != 2 || found->second.part != side ||
                total_steps > found->second.capacity || (workspaces[side] && workspaces[side] != found->second.workspace))
                throw std::runtime_error("multi-slot prefill span has no compatible layer part");
            for (size_t s = 0; s < num_slots; ++s) {
                if (slots[s].slot >= found->second.slot_states.size() ||
                    size_t(slots[s].position) + size_t(slots[s].rows) > found->second.context)
                    throw std::runtime_error("multi-slot prefill parts slot out of range");
            }
            workspaces[side] = found->second.workspace;
        }
    }
    for (size_t side = 0; side < 2; ++side) {
        Device& d = *sides[side];
        on_device(d.ordinal, [&]() {
            if (d.send_pending) { check(hipStreamSynchronize(d.send_stream)); d.send_pending = false; }
            if (input) upload(d, workspaces[side], input, total_steps * S * 4);
        });
    }
    for (size_t layer = begin; layer < end; ++layer)
        for (size_t side = 0; side < 2; ++side) {
            Device& d = *sides[side];
            float* hidden = workspaces[side];
            float* mixed = hidden + total_steps * S;
            float* branch = mixed + total_steps * (W + 4);
            on_device(d.ordinal, [&]() {
                prefill_layer_part_multi<M>(d, layer, slots, num_slots, total_steps, hidden, mixed, branch,
                                            layer > begin, layer + 1 < end);
            });
        }
    const bool whole = end == 1 || end == M::layers || output_rows;
    for (size_t side = 0; side < 2; ++side) {
        Device& d = *sides[side];
        const BatchRows own = batch_rows(total_steps, side);
        on_device(d.ordinal, [&]() {
            if (whole) qwen_gather_hidden<M>(d, workspaces[side], workspaces[1 - side], own);
            decoder_nonfinite<<<256, 256, 0, d.stream>>>(workspaces[side] + own.first * S, own.count * S, d.flags + 3);
            check(hipGetLastError());
        });
    }
    if (!output_rows) return;
    unsigned flags[2] = {};
    for (size_t side = 0; side < 2; ++side) {
        Device& d = *sides[side];
        on_device(d.ordinal, [&]() {
            download(d, &flags[side], d.flags + 3, 4);
            check(hipMemsetAsync(d.flags + 3, 0, 4, d.stream));
            if (side == 1) {
                size_t out_i = 0;
                for (size_t s = 0; s < num_slots; ++s) {
                    if (!slots[s].want_output) continue;
                    const size_t last_row = size_t(slots[s].row_off) + size_t(slots[s].rows) - 1;
                    download(d, output + out_i * S, workspaces[side] + last_row * S, S * 4);
                    ++out_i;
                }
            }
        });
    }
    qwen_sums_settle(a);
    if (flags[0] || flags[1]) throw std::runtime_error("Straydog GPU produced non-finite decoder state");
}
void prefill_span_parts_multi(Device& a, Device& b, size_t begin, size_t end, const sd_prefill_slot* slots,
                              size_t num_slots, const float* input, float* output, size_t output_rows) {
    with_qwen_model(a.qwen_model, [&](auto m) {
        prefill_span_parts_multi<decltype(m)>(a, b, begin, end, slots, num_slots, input, output, output_rows);
    });
}

} // namespace sdgpu

// The Qwen model whose layers this device runs, by its sizes (sd_qwen_model's order): before any of its layers or K/V states are registered.
int sd_qwen_model(void* handle, const uint64_t* sizes, uint64_t count) {
    try {
        Device& d = device(handle);
        if (!sizes || count != 10 || !d.decoder.empty() || !d.host_states.empty() || d.kv_stage)
            throw std::runtime_error("invalid Straydog Qwen model");
        auto matches = [&](auto m) {
            using M = decltype(m);
            const uint64_t own[10] = {M::hidden, M::layers, M::experts, M::top_k, M::ffn, M::hc_rank, M::delta_keys, M::delta_values,
                                      M::queries, M::kvs};
            return std::equal(own, own + 10, sizes);
        };
        if (matches(Qwen38{})) d.qwen_model = Qwen38::id;
        else if (matches(Qwen4{})) d.qwen_model = Qwen4::id;
        else throw std::runtime_error("Straydog has no GPU code for this Qwen model's sizes");
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// Split a Qwen model's layers across this many GPUs (1 or 2): before any of its layers or K/V states are registered.
int sd_qwen_parts(void* handle, uint64_t parts) {
    try {
        Device& d = device(handle);
        if ((parts != 1 && parts != 2) || !d.decoder.empty() || !d.host_states.empty() || d.kv_stage)
            throw std::runtime_error("invalid Straydog layer parts");
#if !defined(__HIPCC__)
        if (parts == 2) throw std::runtime_error("Straydog splits a Qwen model's layers on RDNA4 only");
#endif
        d.qwen_parts = size_t(parts);
        d.parts_overlap = true;
        check(hipMemset(d.flags + 3, 0, 4));   // (prefill_span_parts' accumulated check)
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_decoder_part(void* handle, uint64_t layer, uint64_t context, void* const* pointers, const int* kinds, uint64_t count,
                    void* const* states, void* workspace, void* moe, uint64_t part) {
    try {
        register_decoder_layer(device(handle), size_t(layer), size_t(context), pointers, kinds, size_t(count), states, workspace, moe, 2,
                               size_t(part));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// Both devices' streams finished, then qwen_sums_settle (after a pass whose parts the host queued on both).
int sd_parts_settle(void* first, void* second) {
    try {
        Device& a = device(first);
        Device& b = device(second);
        if (a.sums.peer != &b) throw std::runtime_error("invalid Straydog parts");
        for (Device* side : {&a, &b}) on_device(side->ordinal, [&]() { check(hipStreamSynchronize(side->stream)); });
        qwen_sums_settle(a);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// A layer part's rows plan (experts on both GPUs): a whole layer's plan, every routed expert and the whole shared expert, over the
// banks the part's plan reads its half of.
int sd_decoder_moe_rows(void* handle, uint64_t layer, void* plan) {
    try {
        Device& d = device(handle);
        auto found = d.decoder.find(size_t(layer));
        auto rows = d.resident.find(plan);
        if (found == d.decoder.end() || rows == d.resident.end() || found->second.parts != 2 || rows->second->part || !rows->second->shared ||
            rows->second->hybrid)
            throw std::runtime_error("invalid Straydog layer rows plan");
        found->second.moe_rows = plan;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// A layer part's resident MoE plan (sd_resident_moe_part, without the shared expert): its half of the shared expert's width, the
// model's ffn / 2 rows (Qwen3.8: rows [320p, +320) of gate and up, 320 x 2560, and those columns of down, 2560 x 320).
int sd_moe_shared_half(void* handle, void* plan, void* const* pointers, const int* kinds) {
    try {
        Device& d = device(handle);
        auto found = d.resident.find(plan);
        if (found == d.resident.end() || !pointers || !kinds || found->second->shared || found->second->half[0].data ||
            found->second->hybrid)
            throw std::runtime_error("invalid Straydog shared expert half");
        const size_t width = with_qwen_model(d.qwen_model, [](auto m) { return decltype(m)::ffn / 2; }), hidden = qwen_hidden(d);
        const size_t rows[3] = {width, width, hidden}, cols[3] = {hidden, hidden, width};
        ResidentMoe& moe = *found->second;
        for (size_t i = 0; i < 3; ++i) {
            const size_t row_bytes = matrix_row_bytes(kinds[i], cols[i]);
            auto allocation = d.allocations.find(pointers[i]);
            if (allocation == d.allocations.end() || allocation->second != rows[i] * row_bytes)
                throw std::runtime_error("invalid Straydog shared expert half");
            moe.half[i] = {static_cast<const uint8_t*>(pointers[i]), row_bytes, rows[i], cols[i], 0, 0, 0, kinds[i]};
            moe.dependencies.push_back(pointers[i]);
            if (kinds[i] == 8 && pointers[i]) d.q8_no_repack.insert(static_cast<const uint8_t*>(pointers[i]));
        }
        // The table as it is (no shared expert) for prompts; the half as the shared expert for decode.
        const size_t bytes = (moe.experts + 1) * sizeof(MoeGroup);
        if (bytes > budget_available(d)) throw std::runtime_error("resident MoE metadata exceeds VRAM budget");
        void* table = nullptr;
        check(hipMalloc(&table, bytes));
        d.allocations.emplace(table, bytes); d.used += bytes;
        check(hipMemcpy(table, moe.table, bytes, hipMemcpyDeviceToDevice));
        moe.batch_table = table;
        moe.dependencies.push_back(table);
        for (size_t i = 0; i < 3; ++i) moe.weights[moe.experts * 3 + i] = moe.half[i];
        const MoeGroup shared{{moe.half[0], moe.half[1], moe.half[2]}, 0, 0, 0};
        check(hipMemcpy(static_cast<MoeGroup*>(moe.table) + moe.experts, &shared, sizeof(MoeGroup), hipMemcpyHostToDevice));
        moe.shared = true;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_prefill_parts(void* first, void* second, uint64_t begin, uint64_t end, uint64_t position, uint64_t steps, const float* input,
                     float* output, uint64_t output_rows) {
    try {
        prefill_span_parts(device(first), device(second), size_t(begin), size_t(end), size_t(position), size_t(steps), input, output,
                           size_t(output_rows));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_prefill_parts_multi(void* first, void* second, uint64_t begin, uint64_t end, const sd_prefill_slot* slots,
                           uint64_t num_slots, const float* input, float* output, uint64_t output_rows) {
    try {
        prefill_span_parts_multi(device(first), device(second), size_t(begin), size_t(end), slots, size_t(num_slots),
                                 input, output, size_t(output_rows));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
