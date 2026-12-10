// DSpark's noncausal block attention: every query sees the history positions [anchor - history, anchor) of
// the K = V ring and all the block's keys, with the head's sink in the denominator only.
// One block per head handles all SLOTS (1..=5) query rows together:
// - 8 warps of 32 lanes read each K = V row coalesced (16 floats/lane via 4x float4) once for all slots.
// - All slots softmax in parallel across warps (1 warp per slot, 1 barrier).
// - All 256 threads accumulate 2 output dims/thread across all slots while reading each V row once coalesced.
namespace sdgpu {
constexpr size_t dspark_dim = 512, dspark_ring_rows = 128;

template <int SLOTS>
__global__ void __launch_bounds__(256) dspark_attention_kernel(const float* q, const float* ring, const float* block,
                                                               const float* sinks, size_t heads, uint32_t anchor,
                                                               const int32_t* anchor_at, size_t window, float scale, float* out) { SD_KERNEL_ACQUIRE;
    const size_t head = blockIdx.x;
    const int64_t p = int64_t(anchor_at ? anchor_at[0] : int32_t(anchor)) - 1;
    const int64_t first = p - int64_t(window) + 1 < 0 ? 0 : p - int64_t(window) + 1;
    const size_t raw_count = size_t(p - first + 1), total = raw_count + size_t(SLOTS);
    extern __shared__ __align__(16) float dspark_shared[];
    float* qs = dspark_shared;                                  // SLOTS * dspark_dim
    float* scores = dspark_shared + size_t(SLOTS) * dspark_dim; // SLOTS * total
    __shared__ float denom_s[SLOTS];

    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const float* query = q + (size_t(s) * heads + head) * dspark_dim;
        for (size_t i = threadIdx.x; i < dspark_dim; i += 256) {
            qs[size_t(s) * dspark_dim + i] = query[i];
        }
    }
    __syncthreads();

    const auto key = [&](size_t index) {
        return index < raw_count ? ring + size_t(first + int64_t(index)) % dspark_ring_rows * dspark_dim
                                 : block + (index - raw_count) * dspark_dim;
    };

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;

    // Pass 1: Q·K^T scores, 8 warps stepping over keys, 100% coalesced 16-float/lane loads shared across all SLOTS.
    for (size_t index = warp; index < total; index += 8) {
        const float* k = key(index);
        const float4 k0 = *reinterpret_cast<const float4*>(k + lane * 4);
        const float4 k1 = *reinterpret_cast<const float4*>(k + 128 + lane * 4);
        const float4 k2 = *reinterpret_cast<const float4*>(k + 256 + lane * 4);
        const float4 k3 = *reinterpret_cast<const float4*>(k + 384 + lane * 4);
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const float* qrow = qs + size_t(s) * dspark_dim;
            const float4 q0 = *reinterpret_cast<const float4*>(qrow + lane * 4);
            const float4 q1 = *reinterpret_cast<const float4*>(qrow + 128 + lane * 4);
            const float4 q2 = *reinterpret_cast<const float4*>(qrow + 256 + lane * 4);
            const float4 q3 = *reinterpret_cast<const float4*>(qrow + 384 + lane * 4);
            float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
            dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
            dot = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, fmaf(q2.z, k2.z, fmaf(q2.w, k2.w, dot))));
            dot = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, fmaf(q3.z, k3.z, fmaf(q3.w, k3.w, dot))));
            #pragma unroll
            for (unsigned off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
            if (lane == 0) scores[size_t(s) * total + index] = dot * scale;
        }
    }
    __syncthreads();

    // Pass 2: Softmax per slot in parallel across warps 0..SLOTS-1 (sink in denominator only).
    const float sink = sinks[head];
    if (warp < unsigned(SLOTS)) {
        float* row_scores = scores + size_t(warp) * total;
        float top = sink;
        for (size_t index = lane; index < total; index += 32) top = fmaxf(top, row_scores[index]);
        #pragma unroll
        for (unsigned off = 16; off; off >>= 1) top = fmaxf(top, __shfl_xor(top, off, 32));
        float sum = 0.0f;
        for (size_t index = lane; index < total; index += 32) {
            const float sc = row_scores[index];
            const float w = sc == -INFINITY ? 0.0f : expf(sc - top);
            row_scores[index] = w;
            sum += w;
        }
        #pragma unroll
        for (unsigned off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if (lane == 0) denom_s[warp] = sum + expf(sink - top);
    }
    __syncthreads();

    // Pass 3: Weighted V (= K) sum. Two adjacent dims per thread, each V row read once coalesced across all SLOTS.
    const size_t dim = 2 * size_t(threadIdx.x);
    float a0[SLOTS], a1[SLOTS];
    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) { a0[s] = 0.0f; a1[s] = 0.0f; }
    #pragma unroll 4
    for (size_t index = 0; index < total; ++index) {
        const float2 v = *reinterpret_cast<const float2*>(key(index) + dim);
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const float w = scores[size_t(s) * total + index];
            a0[s] = w == 0.0f ? a0[s] : fmaf(w, v.x, a0[s]);
            a1[s] = w == 0.0f ? a1[s] : fmaf(w, v.y, a1[s]);
        }
    }
    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const float denom = denom_s[s];
        float* o = out + (size_t(s) * heads + head) * dspark_dim;
        o[dim] = a0[s] / denom;
        o[dim + 1] = a1[s] / denom;
    }
}
}

int sd_op_dspark_attention(void* handle, const float* q, const float* ring, const float* block,
                           const float* sinks, uint64_t heads, uint64_t slots, uint32_t anchor, const int32_t* anchor_at,
                           uint64_t history, float* out) {
    SD_OP_BEGIN
    if (!heads || heads > 64 || !slots || slots > 5 || history > 128 || anchor > INT32_MAX || history > anchor)
        throw std::runtime_error("invalid DSpark attention block or history range");
    op_span(value, q, checked_floats({slots, heads, 512}), "DSpark rotated queries");
    op_span(value, ring, 128 * 512 * 4, "DSpark history K ring");
    op_span(value, block, checked_floats({slots, 512}), "DSpark rotated block keys");
    op_span(value, sinks, checked_floats({heads}), "DSpark attention sinks");
    op_span(value, out, checked_floats({slots, heads, 512}), "DSpark attention output");
    if (anchor_at) op_span(value, anchor_at, 4, "DSpark anchor position");
    // p = anchor - 1 and window = history give exactly [anchor - history, anchor).
    // For anchor = history = 0, p = -1 gives zero raw keys. All block keys remain visible.
    const size_t shared = size_t(slots * (512 + history + slots)) * 4;
    const float scale = 1.0f / sqrtf(512.0f);
    switch (slots) {
    case 1: dspark_attention_kernel<1><<<unsigned(heads), 256, shared, value.stream>>>(q, ring, block, sinks, size_t(heads), anchor, anchor_at, size_t(history), scale, out); break;
    case 2: dspark_attention_kernel<2><<<unsigned(heads), 256, shared, value.stream>>>(q, ring, block, sinks, size_t(heads), anchor, anchor_at, size_t(history), scale, out); break;
    case 3: dspark_attention_kernel<3><<<unsigned(heads), 256, shared, value.stream>>>(q, ring, block, sinks, size_t(heads), anchor, anchor_at, size_t(history), scale, out); break;
    case 4: dspark_attention_kernel<4><<<unsigned(heads), 256, shared, value.stream>>>(q, ring, block, sinks, size_t(heads), anchor, anchor_at, size_t(history), scale, out); break;
    case 5: dspark_attention_kernel<5><<<unsigned(heads), 256, shared, value.stream>>>(q, ring, block, sinks, size_t(heads), anchor, anchor_at, size_t(history), scale, out); break;
    }
    SD_OP_END
}
