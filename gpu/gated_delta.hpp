// Independently authored Qwen Gated DeltaNet: the model's geometry (H: QwenHeads<M, P>, a whole layer or one GPU's part), persistent state.
// A value head h reads key head h % H::key: every key head's query and key serve H::value / H::key value heads (Qwen3.8 three, Qwen4 two).
template<class H>
__global__ void gdn_conv(float* qkv, float* history, const float* coefficients, size_t steps) {
    constexpr size_t C = H::channels;
    const size_t column = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (column >= C) return;
    float a = history[column], b = history[C+column];
    float c = history[2*C+column], d = history[3*C+column];
    for (size_t token = 0; token < steps; ++token) {
        a=b; b=c; c=d; d=qkv[token*C+column];
        float value = a*coefficients[column*4] + b*coefficients[column*4+1];
        value += c*coefficients[column*4+2]; value += d*coefficients[column*4+3];
        qkv[token*C+column] = value * hc_sigmoid(value);
    }
    history[column]=a; history[C+column]=b; history[2*C+column]=c; history[3*C+column]=d;
}

// gdn_conv over runs of a chunk's rows at once (its arithmetic, the same windows): first the inputs before each run of
// gdn_conv_run rows (the history's for the first) set aside in `edges` and the history moved on to the chunk's last inputs,
// then a thread a column and run. (gdn_conv walked a chunk's rows one after the other: 20 or 40 blocks, 0.65 s of a 60K prompt.)
constexpr size_t gdn_conv_run = 32;
template<class H>
__global__ void gdn_conv_edges(const float* qkv, float* history, size_t steps, float* edges) {
    constexpr size_t C = H::channels;
    const size_t column = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (column >= C) return;
    const float old[4] = {history[column], history[C + column], history[2 * C + column], history[3 * C + column]};
    // input i of the chunk with the history before it: i < 0 the history's (old[4 + i])
    auto at = [&](long i) { return i < 0 ? old[4 + i] : qkv[size_t(i) * C + column]; };
    for (size_t run = 0; run * gdn_conv_run < steps; ++run)
        for (int tap = 0; tap < 3; ++tap) edges[(run * 3 + tap) * C + column] = at(long(run * gdn_conv_run) - 3 + tap);
    for (int row = 0; row < 4; ++row) history[row * C + column] = at(long(steps) - 4 + row);
}
template<class H>
__global__ void gdn_conv_runs(float* qkv, const float* edges, const float* coefficients, size_t steps) {
    constexpr size_t C = H::channels;
    const size_t column = size_t(blockIdx.x) * 256 + threadIdx.x, run = blockIdx.y;
    if (column >= C) return;
    float b = edges[(run * 3) * C + column], c = edges[(run * 3 + 1) * C + column], d = edges[(run * 3 + 2) * C + column];
    const size_t last = std::min(steps, (run + 1) * gdn_conv_run);
    for (size_t token = run * gdn_conv_run; token < last; ++token) {
        const float a = b;
        b = c; c = d; d = qkv[token * C + column];
        float value = a*coefficients[column*4] + b*coefficients[column*4+1];
        value += c*coefficients[column*4+2]; value += d*coefficients[column*4+3];
        qkv[token * C + column] = value * hc_sigmoid(value);
    }
}

template<class H>
__global__ void gdn_normalize_qk(const float* qkv, size_t steps, float* packed) {
    static_assert(H::value % H::key == 0, "every key head serves the same number of value heads");
    const size_t token = blockIdx.x / H::key, head = blockIdx.x % H::key, col = threadIdx.x;
    const size_t source = token*H::channels+head*128+col, elements = steps*H::value*128;
    const float q = qkv[source], k = qkv[source+H::key*128];
    __shared__ float sums[2][128];
    sums[0][col]=q*q; sums[1][col]=k*k;
    __syncthreads();
    for (unsigned stride = 64; stride; stride /= 2) {
        if (col < stride) { sums[0][col]+=sums[0][col+stride]; sums[1][col]+=sums[1][col+stride]; }
        __syncthreads();
    }
    const float query = q / sqrtf(sums[0][0]+1e-6f) / sqrtf(128.0f);
    const float key = k / sqrtf(sums[1][0]+1e-6f);
    for (size_t tile=0; tile<H::value/H::key; ++tile) {
        const size_t target = (token*H::value+head+tile*H::key)*128+col;
        packed[target]=query; packed[elements+target]=key;
    }
}

template<class H>
__global__ void gdn_pack_values(const float* qkv, const float* beta, const float* alpha,
                               const float* bias, const float* decay, size_t steps, float* packed) {
    const size_t index = size_t(blockIdx.x)*256+threadIdx.x, elements=steps*H::value*128;
    if (index >= elements) return;
    const size_t token=index/H::gate, head=(index%H::gate)/128, col=index%128;
    packed[2*elements+index]=qkv[token*H::channels+H::key*256+head*128+col];
    if (col == 0) {
        const size_t scalar=token*H::value+head;
        const float value=alpha[scalar]+bias[head];
        const float softplus=fmaxf(value,0.0f)+log1pf(expf(-fabsf(value)));
        packed[3*elements+scalar]=expf(decay[head]*softplus);
        packed[3*elements+steps*H::value+scalar]=hc_sigmoid(beta[scalar]);
    }
}

__global__ void gdn_post(const float* recurrent, const float* gate, const float* norm, float* output) {
    const size_t head=blockIdx.x, col=threadIdx.x, index=head*128+col;
    const float x=recurrent[index];
    __shared__ float sum[128]; sum[col]=x*x;
    __syncthreads();
    for (unsigned stride=64; stride; stride/=2) {
        if (col<stride) sum[col]+=sum[col+stride];
        __syncthreads();
    }
    output[index]=x/sqrtf(sum[0]/128.0f+1e-6f)*norm[col]*hc_sigmoid(gate[index]);
}


// Single-token DeltaNet: causal convolution, q/k normalization and value/decay
// packing in one dispatch (a block a key head's queries, then a block a key head's
// keys, then a block a value head's values: Qwen3.8 0-15, 16-31, 32-79), then the
// recurrence fused with its gated RMS output norm. Same equations as the batched
// kernels above.
template<class M>
__global__ void gdn_prepare_one(float* qkv, float* history, const float* coefficients, const float* beta,
                                const float* alpha, const float* bias, const float* decay, float* packed) {
    using H = QwenLayer<M>;
    constexpr size_t C = H::channels;
    const size_t block = blockIdx.x, t = threadIdx.x;
    const size_t column = block < H::key ? block * 128 + t : block < 2 * H::key ? H::keys + (block - H::key) * 128 + t
                                                                                : 2 * H::keys + (block - 2 * H::key) * 128 + t;
    const float a = history[C + column], b = history[2 * C + column], c = history[3 * C + column], d = qkv[column];
    history[column] = a; history[C + column] = b; history[2 * C + column] = c; history[3 * C + column] = d;
    float value = a * coefficients[column * 4] + b * coefficients[column * 4 + 1];
    value += c * coefficients[column * 4 + 2]; value += d * coefficients[column * 4 + 3];
    value *= hc_sigmoid(value);
    constexpr size_t elements = H::value * 128;
    if (block >= 2 * H::key) {
        const size_t head = block - 2 * H::key;
        packed[2 * elements + head * 128 + t] = value;
        if (t == 0) {
            const float raw = alpha[head] + bias[head];
            const float softplus = fmaxf(raw, 0.0f) + log1pf(expf(-fabsf(raw)));
            packed[3 * elements + head] = expf(decay[head] * softplus);
            packed[3 * elements + H::value + head] = hc_sigmoid(beta[head]);
        }
        return;
    }
    __shared__ float sums[128];
    sums[t] = value * value;
    __syncthreads();
    for (unsigned stride = 64; stride; stride /= 2) {
        if (t < stride) sums[t] += sums[t + stride];
        __syncthreads();
    }
    const bool query = block < H::key;
    const size_t head = query ? block : block - H::key;
    const float normalized = query ? value / sqrtf(sums[0] + 1e-6f) / sqrtf(128.0f) : value / sqrtf(sums[0] + 1e-6f);
    for (size_t tile = 0; tile < H::value / H::key; ++tile) packed[(query ? 0 : elements) + (head + tile * H::key) * 128 + t] = normalized;
}
template<class M>
__global__ void delta_post_one(float* state, const float* packed, const float* gate, const float* norm, float* output) {
    using H = QwenLayer<M>;
    const size_t head = blockIdx.x, col = threadIdx.x;
    constexpr size_t elements = H::value * 128;
    __shared__ float query[128], keys[128], sums[128];
    query[col] = packed[head * 128 + col]; keys[col] = packed[elements + head * 128 + col];
    __syncthreads();
    const float factor = packed[3 * elements + head], beta = packed[3 * elements + H::value + head];
    float memory[128];
    #pragma unroll
    for (unsigned key = 0; key < 128; ++key) memory[key] = state[(head * 128 + key) * 128 + col];
    float prediction = 0;
    #pragma unroll
    for (unsigned key = 0; key < 128; ++key) prediction += (memory[key] * factor) * keys[key];
    const float correction = (packed[2 * elements + head * 128 + col] - prediction) * beta;
    float result = 0;
    #pragma unroll
    for (unsigned key = 0; key < 128; ++key) {
        memory[key] = memory[key] * factor + keys[key] * correction;
        result += memory[key] * query[key];
        state[(head * 128 + key) * 128 + col] = memory[key];
    }
    sums[col] = result * result;
    __syncthreads();
    for (unsigned stride = 64; stride; stride /= 2) {
        if (col < stride) sums[col] += sums[col + stride];
        __syncthreads();
    }
    const size_t index = head * 128 + col;
    output[index] = result / sqrtf(sums[0] / 128.0f + 1e-6f) * norm[col] * hc_sigmoid(gate[index]);
}

// Up to eight consecutive tokens with the single-token equations of
// gdn_prepare_one/delta_post_one. Block h owns value head h, recomputes its query/key
// head (h % H::key) from a private convolution window and keeps its recurrent state in
// registers across the tokens: two threads per state column, each holding 64 keys
// (their partial sums are added low half first). State and history are read from
// *_in and written to state/history at the end; snapshot, when set, receives them
// first. projections: per token qkv (H::channels) | gate (H::gate) | beta (H::value) | alpha (H::value)
// (Qwen3.8 whole layer: 10240 | 6144 | 48 | 48).
constexpr unsigned gdn_threads = 256;
// Q/K convolution columns are shared by heads h, h + H::key, ... (Qwen3.8: h, h+16 and h+32). history_in
// must not alias history: an owner block can finish before another block reads.
// (output null: the tokens' outputs are not kept, a replay's)
template<class H>
__device__ __forceinline__ void
gdn_tokens_head(size_t head, const float* state_in, const float* history_in, float* state, float* history,
                const float* coefficients, const float* bias, const float* decay, const float* norm,
                const float* projections, size_t stride, size_t tokens, float* snapshot, float* output) {
    constexpr size_t C = H::channels;
    const size_t t = threadIdx.x % 128, qk = head % H::key;
    const bool low = threadIdx.x < 128;
    const unsigned first = low ? 0 : 64;
    const size_t columns[3] = {qk * 128 + t, H::key * 128 + qk * 128 + t, H::key * 256 + head * 128 + t};
    float window[3][4] = {};
    if (low)
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            #pragma unroll
            for (int i = 0; i < 4; ++i) window[c][i] = history_in[i * C + columns[c]];
    float memory[64];
    #pragma unroll
    for (unsigned key = 0; key < 64; ++key) memory[key] = state_in[(head * 128 + first + key) * 128 + t];
    if (snapshot) {
        if (low)
            #pragma unroll
            for (int c = 0; c < 3; ++c)
                if (c == 2 || head < H::key)
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) snapshot[i * C + columns[c]] = window[c][i];
        #pragma unroll
        for (unsigned key = 0; key < 64; ++key) snapshot[4 * C + (head * 128 + first + key) * 128 + t] = memory[key];
    }
    // A sum of 128 threads' values is the tree's (t += t + 64, then + 32, ... + 1) with two barriers for its seven: the
    // first level across the block's shared memory, the second into wave 0 from wave 1's, and the last five within wave 0, lane to lane.
    // The query's and the key's sums go side by side, and the high half's result into the second row of sums, which nothing reads by
    // then: ten barriers a token for thirty-three, the same values.
    __shared__ float query[128], keys[128], sums[2][128], high[128], scalars[5];
    const bool head_wave = threadIdx.x < 32;
    // (what every token reads besides its state, read once: the convolution's coefficients, the head's bias and decay, the norm; and a
    // token's own projections read while the token before it runs, not at its start: each token waited for them in turn)
    const size_t index = head * 128 + t;
    float coef[3][4] = {}, cur[3] = {}, gate_cur = 0.0f, alpha_cur = 0.0f, beta_cur = 0.0f, nrm = 0.0f, head_bias = 0.0f, head_decay = 0.0f;
    if (low) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) coef[c][i] = coefficients[columns[c] * 4 + i];
            cur[c] = projections[columns[c]];
        }
        gate_cur = projections[C + index];
        nrm = norm[t];
    }
    if (threadIdx.x == 0) {
        alpha_cur = projections[H::alpha + head]; beta_cur = projections[H::beta + head];
        head_bias = bias[head]; head_decay = decay[head];
    }
    for (size_t token = 0; token < tokens; ++token) {
        float next[3] = {}, gate_next = 0.0f, alpha_next = 0.0f, beta_next = 0.0f;
        if (token + 1 < tokens) {
            const float* q = projections + (token + 1) * stride;
            if (low) {
                #pragma unroll
                for (int c = 0; c < 3; ++c) next[c] = q[columns[c]];
                gate_next = q[C + index];
            }
            if (threadIdx.x == 0) { alpha_next = q[H::alpha + head]; beta_next = q[H::beta + head]; }
        }
        float values[3] = {};
        if (low) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float a = window[c][1], b = window[c][2], e = window[c][3], f = cur[c];
                window[c][0] = a; window[c][1] = b; window[c][2] = e; window[c][3] = f;
                float value = a * coef[c][0] + b * coef[c][1];
                value += e * coef[c][2]; value += f * coef[c][3];
                value *= hc_sigmoid(value);
                values[c] = value;
            }
            sums[0][t] = values[0] * values[0];
            sums[1][t] = values[1] * values[1];
        }
        __syncthreads();
        float folded[2] = {};
        if (low && t < 64) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                sums[c][t] += sums[c][t + 64];
                folded[c] = sums[c][t];
            }
        }
        __syncthreads();
        if (head_wave) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                float total = folded[c] + sums[c][t + 32];
                #pragma unroll
                for (unsigned width = 16; width; width /= 2) total += __shfl_down(total, width, 32);
                if (threadIdx.x == 0) scalars[2 + c] = total;
            }
            if (threadIdx.x == 0) {
                const float raw = alpha_cur + head_bias;
                const float softplus = fmaxf(raw, 0.0f) + log1pf(expf(-fabsf(raw)));
                scalars[0] = expf(head_decay * softplus);
                scalars[1] = hc_sigmoid(beta_cur);
            }
        }
        __syncthreads();
        if (low) {
            query[t] = values[0] / sqrtf(scalars[2] + 1e-6f) / sqrtf(128.0f);
            keys[t] = values[1] / sqrtf(scalars[3] + 1e-6f);
        }
        __syncthreads();
        const float factor = scalars[0], beta = scalars[1];
        float prediction = 0;
        #pragma unroll
        for (unsigned key = 0; key < 64; ++key) prediction += (memory[key] * factor) * keys[first + key];
        if (!low) high[t] = prediction;
        __syncthreads();
        if (low) high[t] = (values[2] - (prediction + high[t])) * beta;
        __syncthreads();
        const float correction = high[t];
        float result = 0;
        #pragma unroll
        for (unsigned key = 0; key < 64; ++key) {
            memory[key] = memory[key] * factor + keys[first + key] * correction;
            result += memory[key] * query[first + key];
        }
        if (!low) sums[1][t] = result;
        __syncthreads();
        if (low) { result += sums[1][t]; sums[0][t] = result * result; }
        __syncthreads();
        float fold = 0;
        if (low && t < 64) {
            sums[0][t] += sums[0][t + 64];
            fold = sums[0][t];
        }
        __syncthreads();
        if (head_wave) {
            float total = fold + sums[0][t + 32];
            #pragma unroll
            for (unsigned width = 16; width; width /= 2) total += __shfl_down(total, width, 32);
            if (threadIdx.x == 0) scalars[4] = total;
        }
        __syncthreads();
        if (low && output) output[token * H::gate + index] = result / sqrtf(scalars[4] / 128.0f + 1e-6f) * nrm * hc_sigmoid(gate_cur);
        #pragma unroll
        for (int c = 0; c < 3; ++c) cur[c] = next[c];
        gate_cur = gate_next; alpha_cur = alpha_next; beta_cur = beta_next;
    }
    #pragma unroll
    for (unsigned key = 0; key < 64; ++key) state[(head * 128 + first + key) * 128 + t] = memory[key];
    if (low)
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            if (c == 2 || head < H::key)
                #pragma unroll
                for (int i = 0; i < 4; ++i) history[i * C + columns[c]] = window[c][i];
}
template<class H>
__global__ void __launch_bounds__(gdn_threads)
gdn_tokens(const float* state_in, const float* history_in, float* state, float* history,
           const float* coefficients, const float* bias, const float* decay, const float* norm,
           const float* projections, size_t stride, size_t tokens, float* snapshot, float* output) { SD_KERNEL_ACQUIRE;
    gdn_tokens_head<H>(blockIdx.x, state_in, history_in, state, history, coefficients, bias, decay, norm, projections, stride, tokens,
                    snapshot, output);
}

// Where a single token's DeltaNet output sits in the input arena (gated_delta's steps == 1), and where the convolution history's
// snapshot goes after it: fixed offsets for every model, Qwen3.8's room (its packed queries, keys, values and scalars, 4 x 48 heads
// x 128 floats; then its 6144-value output), which every model's fit under.
constexpr size_t gdn_one_output = 4 * 48 * 128, gdn_history_offset = gdn_one_output + 6144;
// Keep every head's old convolution window immutable until all blocks have read
// it. Reuse the input arena after the projected output, so graphs keep
// fixed pointers and no allocation or floating-point operation is added.
// (queue: false, the copy rides in an earlier launch, gdn_history_copy's)
template<class M>
const float* gdn_history_snapshot(Device& d, const float* history, size_t parts = 1, bool queue = true) {
    static_assert(4 * QwenLayer<M>::values <= gdn_one_output && gdn_one_output + QwenLayer<M>::values <= gdn_history_offset,
                  "the model's packed inputs and output fit under the snapshot");
    constexpr size_t offset = gdn_history_offset;
    const size_t count = 4 * QwenLayer<M>::channels / parts;
    if (offset + count > d.input_capacity) throw std::runtime_error("DeltaNet history scratch exceeds capacity");
    float* snapshot = d.input + offset;
    if (queue) check(hipMemcpyAsync(snapshot, history, count * sizeof(float), hipMemcpyDeviceToDevice, d.stream));
    return snapshot;
}
// Single-block kernel copy of a DeltaNet conv history into `d.input + gdn_history_offset` so
// E2 continuous batching avoids `hipMemcpyAsync` inside graphs (preserving RDNA4 `direct_replay`).
__global__ void __launch_bounds__(256) gdn_copy_history_kernel(float4* __restrict__ dst, const float4* __restrict__ src, size_t count4) {
    SD_KERNEL_ACQUIRE;
    for (size_t i = threadIdx.x; i < count4; i += blockDim.x) dst[i] = src[i];
}
template<class M>
const float* gdn_history_snapshot_kernel(Device& d, const float* history, size_t parts = 1) {
    const float* snapshot = gdn_history_snapshot<M>(d, history, parts, false);
    const size_t count4 = (4 * QwenLayer<M>::channels / parts) / 4;
    gdn_copy_history_kernel<<<1, 256, 0, d.stream>>>(
        reinterpret_cast<float4*>(const_cast<float*>(snapshot)),
        reinterpret_cast<const float4*>(history),
        count4);
    return snapshot;
}
// E2 batched DeltaNet history copy: snapshots each participating slot's conv history into its own
// disjoint region in `d.input + gdn_history_offset + s * snap_stride_floats` (zero inter-slot conflict,
// 1 launch across all slots instead of `num_slots` launches).
__global__ void __launch_bounds__(256) gdn_copy_history_batch_kernel(
    const E2StaticTable* __restrict__ stat, const E2BatchMeta* __restrict__ meta,
    uint32_t layer_idx, float* __restrict__ snap_base, size_t snap_stride_floats) {
    SD_KERNEL_ACQUIRE;
    const uint32_t s = blockIdx.x;
    if (s >= meta->num_slots) return;
    const uint32_t slot = meta->slots[s].slot_id;
    const float4* src = reinterpret_cast<const float4*>(stat->gdn[layer_idx][slot].conv);
    float4* dst = reinterpret_cast<float4*>(snap_base + size_t(s) * snap_stride_floats);
    const size_t count4 = snap_stride_floats / 4;
    for (size_t i = threadIdx.x; i < count4; i += blockDim.x) dst[i] = src[i];
}
// E2 batched DeltaNet recurrence: `blockIdx.x` = value head, `blockIdx.y` = participant slot index (fixed 8-slot grid).
// Bit-exact with per-slot `gdn_tokens<H>` while cutting ~420 launches/pass across 30 DeltaNet layers.
template<class H>
__global__ void __launch_bounds__(gdn_threads) gdn_tokens_batch_kernel(
    const E2StaticTable* __restrict__ stat, const E2BatchMeta* __restrict__ meta,
    uint32_t layer_idx, const float* __restrict__ snap_base, size_t snap_stride_floats,
    const float* coefficients, const float* bias, const float* decay, const float* norm,
    const float* projections, size_t stride, float* output, uint32_t b_pad) {
    SD_KERNEL_ACQUIRE;
    const uint32_t s = blockIdx.y;
    if (s == 0u) {
        for (uint32_t r = meta->total_steps; r < b_pad; ++r) {
            if (threadIdx.x < 128u) output[size_t(r) * H::gate + size_t(blockIdx.x) * 128u + threadIdx.x] = 0.0f;
        }
    }
    if (s >= meta->num_slots) return;
    const E2SlotMeta sm = meta->slots[s];
    if (sm.rows == 0) return;
    const E2GdnSlotPtrs ptrs = stat->gdn[layer_idx][sm.slot_id];
    const float* history_in = snap_base + size_t(s) * snap_stride_floats;
    gdn_tokens_head<H>(blockIdx.x, ptrs.recurrent, history_in, ptrs.recurrent, ptrs.conv,
                       coefficients, bias, decay, norm,
                       projections + size_t(sm.row_off) * stride, stride,
                       size_t(sm.rows), ptrs.snapshot, output + size_t(sm.row_off) * H::gate);
}
// Build a validated E2 batched DeltaNet history copy descriptor for fusion into `hc_decode_qwen`.
// Validates `d.input_capacity` upfront BEFORE HC launches so the fused writer is always in bounds.
template<class M>
HcCopyBatch gdn_history_copy_batch(Device& d, uint32_t layer_idx, size_t parts) {
    constexpr size_t e2_slots = E2StaticTable::max_slots;
    const size_t snap_stride = 4 * QwenLayer<M>::channels / parts;
    if (gdn_history_offset + e2_slots * snap_stride > d.input_capacity)
        throw std::runtime_error("DeltaNet E2 batch history scratch exceeds capacity");
    return {d.e2_static_dev, d.e2_meta_dev, d.input + gdn_history_offset, snap_stride, layer_idx, 0u};
}
template<class M, class H>
void gdn_tokens_batch(Device& d, uint32_t layer_idx, size_t parts, size_t num_slots,
                      void* const* p, const float* projections, size_t stride, float* output,
                      size_t b_pad = 0, bool conv_already_copied = false) {
    (void)num_slots;
    constexpr size_t e2_slots = E2StaticTable::max_slots;
    const size_t snap_stride = 4 * QwenLayer<M>::channels / parts;
    if (gdn_history_offset + e2_slots * snap_stride > d.input_capacity)
        throw std::runtime_error("DeltaNet E2 batch history scratch exceeds capacity");
    float* snap_base = d.input + gdn_history_offset;
    if (!conv_already_copied) {
        gdn_copy_history_batch_kernel<<<unsigned(e2_slots), 256, 0, d.stream>>>(
            d.e2_static_dev, d.e2_meta_dev, layer_idx, snap_base, snap_stride);
    }
    gdn_tokens_batch_kernel<H><<<dim3(unsigned(H::value), unsigned(e2_slots)), gdn_threads, 0, d.stream>>>(
        d.e2_static_dev, d.e2_meta_dev, layer_idx, snap_base, snap_stride,
        static_cast<const float*>(p[5]), static_cast<const float*>(p[6]),
        static_cast<const float*>(p[7]), static_cast<const float*>(p[8]),
        projections, stride, output, uint32_t(b_pad));
}
// gdn_history_snapshot's copy for a HyperConnection's launch to carry (HcCopy).
template<class M>
HcCopy gdn_history_copy(Device& d, const float* history, size_t parts) {
    const float* snapshot = gdn_history_snapshot<M>(d, history, parts, false);
    return {reinterpret_cast<const float4*>(history), reinterpret_cast<float4*>(const_cast<float*>(snapshot)),
            uint32_t(4 * QwenLayer<M>::channels / parts / 4), 0};
}

// A whole DeltaNet layer of a Qwen model (M): its projections (qkv, gate, beta, alpha), the recurrence and the output projection.
// residual (one device-resident token): the output projection adds into the
// decoder hidden state instead of writing `output`.
template<class M>
void gated_delta(Device& d, void* const* pointers, const int* kinds, void* conv, void* recurrent,
                 size_t steps, const float* input, float* output, bool device_io=false,
                 const GemvResidual& residual={}) {
    using H = QwenLayer<M>;
    constexpr size_t hidden = M::hidden;
    if (!pointers || !kinds || !input || (!output && !residual.hidden) || !steps || steps>512 || !d.half_input ||
        (residual.hidden && (steps!=1 || !device_io)) ||
        steps*H::value*(3*128+2)>d.input_capacity || steps*H::projection>d.output_capacity)
        throw std::runtime_error("invalid Straydog fused DeltaNet workspace");
    const size_t rows[9]={H::channels,H::gate,H::value,H::value,hidden,H::channels,1,1,1};
    const size_t cols[9]={hidden,hidden,hidden,hidden,H::values,4,H::value,H::value,128};
    Matrix matrices[9]{};
    for (size_t i=0;i<9;++i) {
        if (i>=5 && kinds[i]!=0) throw std::runtime_error("invalid DeltaNet vector type");
        const size_t bytes=matrix_row_bytes(kinds[i],cols[i]);
        auto found=d.allocations.find(pointers[i]);
        if (found==d.allocations.end() || found->second!=rows[i]*bytes)
            throw std::runtime_error("invalid DeltaNet weight size");
        matrices[i]={static_cast<const uint8_t*>(pointers[i]),bytes,rows[i],cols[i],0,0,0,kinds[i]};
    }
    auto cs=d.allocations.find(conv), rs=d.allocations.find(recurrent);
    if (cs==d.allocations.end() || cs->second!=4*H::channels*4 ||
        rs==d.allocations.end() || rs->second!=H::value*128*128*4)
        throw std::runtime_error("invalid DeltaNet state size");
    Matrix descriptors[5][max_batch]{};
    // Device-resident inputs are read in place; host inputs are staged once.
    const float* source=input;
    if (!device_io) { upload(d,d.input,input,steps*hidden*4); source=d.input; }
    float* result=device_io ? output : d.output;
    float* qkv=d.output;
    float* gate=qkv+steps*H::channels;
    float* beta=gate+steps*H::gate;
    float* alpha=beta+steps*H::value;
    float* targets[4]={qkv,gate,beta,alpha};
    auto submit=[&]() {
    if (steps==1) {
        Matrix projections[4];
        size_t offset=0;
        for (size_t i=0;i<4;++i) {
            projections[i]=matrices[i]; projections[i].output_offset=offset; offset+=matrices[i].rows;
        }
        gemv(d,projections,4,source,d.output);
    } else {
        for (size_t i=0;i<4;++i) hc_project(d,matrices[i],steps,source,targets[i],descriptors[i]);
    }
    if (steps==1) {
        // The same kernel verifies speculative tokens, so both paths agree bitwise.
        const float* history_in = gdn_history_snapshot<M>(d, static_cast<float*>(conv));
        gdn_tokens<H><<<unsigned(H::value),gdn_threads,0,d.stream>>>(static_cast<float*>(recurrent),history_in,
            static_cast<float*>(recurrent),static_cast<float*>(conv),static_cast<const float*>(pointers[5]),
            static_cast<const float*>(pointers[6]),static_cast<const float*>(pointers[7]),static_cast<const float*>(pointers[8]),
            qkv,H::projection,1,nullptr,d.input+gdn_one_output);
    } else {
    gdn_conv<H><<<unsigned((H::channels+255)/256),256,0,d.stream>>>(qkv,static_cast<float*>(conv),static_cast<const float*>(pointers[5]),steps);
    gdn_normalize_qk<H><<<unsigned(steps*H::key),128,0,d.stream>>>(qkv,steps,d.input);
    gdn_pack_values<H><<<unsigned((steps*H::gate+255)/256),256,0,d.stream>>>(qkv,beta,alpha,
        static_cast<const float*>(pointers[6]),static_cast<const float*>(pointers[7]),steps,d.input);
    if (d.rdna4 && steps>1)
        delta_split_sequence<H><<<delta_split_blocks<H>(),delta_columns*8,0,d.stream>>>(static_cast<float*>(recurrent),steps,d.input,qkv);
    else delta_register_sequence<<<unsigned(H::value),128,0,d.stream>>>(static_cast<float*>(recurrent),H::value,steps,d.input,qkv);
    gdn_post<<<unsigned(steps*H::value),128,0,d.stream>>>(qkv,gate,static_cast<const float*>(pointers[8]),d.input);
    }
    const float* projected=steps==1 ? d.input+gdn_one_output : d.input;
    if (residual.hidden) gemv(d,&matrices[4],1,projected,nullptr,1,0,0,residual);
    else hc_project(d,matrices[4],steps,projected,result,descriptors[4]);
    };
    if (steps==1 && !device_io) {
        void* dependencies[11]; std::copy(pointers,pointers+9,dependencies);
        dependencies[9]=conv; dependencies[10]=recurrent;
        run_graph(d,"gdn",dependencies,11,1,submit);
    } else submit();
    check(hipGetLastError());
    if (!device_io) download(d,output,d.output,steps*hidden*4);
}
