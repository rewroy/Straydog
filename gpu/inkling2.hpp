// Inkling-2-Mini (GGUF architecture inkling2_loop): a decoder of 24 layers whose middle twelve run three times, with
// relative-position attention (no RoPE), short causal convolutions, attention over the depth's block outputs, and routed
// experts under a sigmoid router (NVFP4 in the larger quants; the smaller ones mix K-quants, IQ types, Q2_0 and MXFP4). The
// arithmetic follows the model's reference graph: every row of a pass in F32, the weights decoded as their GGUF types define them.
//
// A pass (sd_ink_forward) runs on one device: the token rows, then every layer slot in order (the looped layers' later
// passes are slots of their own, with their own K/V and convolution state), then the output head on the last row.
//
// Partially resident (sd_ink_layer's gate_up_experts): the experts not on the device are computed on the CPU from the tensors in host
// memory, beside the device's own; a decode pass's are a host node of its graph on a side stream, a prompt pass's a synchronous step.

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace sdgpu {

// ---- NVFP4 (GGML type 40): 64 values a block, a UE4M3 scale to every 16, doubled E2M1 values ----
__device__ __forceinline__ float ink_ue4m3(uint8_t x) {
    // (half of (1 + m/8) 2^(e-7), or m 2^-9 below e = 1; 0x7F a NaN read as zero, as ggml does): the F32 bits of e - 8 and m
    if (x == 0 || x == 0x7F) return 0.0f;
    const unsigned e = (x >> 3) & 15, m = x & 7;
    return e ? __uint_as_float(((e + 119u) << 23) | (m << 20)) : float(m) * 0.0009765625f;   // (2^-10: m 2^-9, halved)
}
__device__ __forceinline__ float ink_e2m1(unsigned code) {
    // (doubled values {0, 1, 2, 3, 4, 6, 8, 12} in a word's nibbles, and their negatives)
    const float magnitude = float((0xC8643210u >> (4 * (code & 7))) & 15);
    return code & 8 ? -magnitude : magnitude;
}
constexpr size_t ink_nvfp4_block = 36;   // 4 scale bytes, 32 bytes of codes
// FP16 (the K/V rings, and the inputs of a batch's matrix-core kernels): HIP's _Float16, CUDA's __half
#if defined(__HIPCC__)
using ink_half = _Float16;
__device__ __forceinline__ ink_half ink_to_half(float x) { return _Float16(x); }
#else
using ink_half = __half;
__device__ __forceinline__ ink_half ink_to_half(float x) { return __float2half(x); }
#endif
// Eight FP16 values from 16 aligned bytes, as floats
__device__ __forceinline__ void ink_load8(const ink_half* p, float out[8]) {
#if defined(__HIPCC__)
    const auto v = *reinterpret_cast<const _Float16 __attribute__((ext_vector_type(8)))*>(p);
    #pragma unroll
    for (int e = 0; e < 8; ++e) out[e] = float(v[e]);
#else
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h[e]); out[2 * e] = f.x; out[2 * e + 1] = f.y; }
#endif
}

// ---- the model ----
// (stride: the bytes from a row to the next where the matrix is some columns of a wider one; 0: the row's own)
struct InkMatrix { const uint8_t* data; size_t rows, cols; int kind; size_t stride = 0; };
struct InkLayer {
    InkMatrix q, k, v, gate, out, rel, sink, k_dyn, v_dyn, router;
    const float *attn_norm, *q_norm, *k_norm, *v_norm, *q_clip, *rel_clip, *rel_bias, *k_conv, *v_conv, *attn_post_conv, *ffn_post_conv;
    const float* attn_res_query; size_t attn_res_queries;
    const float *ffn_res_query, *ffn_norm, *probs_bias;
    const uint8_t *gate_up, *down; const float *gate_up_scale, *down_scale;
    int expert_kind, down_kind;   // (the gate/up and the down matrices' GGML types: they differ in the smaller quants)
    size_t down_stride = 0;       // (a tensor-parallel part's down: some columns of each row, its rows this far apart)
    // (on the device: each expert's gate/up and down matrix, null for one not on the device)
    const uint8_t* const* gate_up_table = nullptr;
    const uint8_t* const* down_table = nullptr;
    // (partial residency: the whole tensors and their scales in host memory, and which experts are on the device; empty: all)
    const uint8_t *gate_up_host = nullptr, *down_host = nullptr;
    const float *gate_up_scale_host = nullptr, *down_scale_host = nullptr;
    std::vector<uint8_t> on_device;
    std::vector<const uint8_t*> host_up_table, host_down_table;   // (the device tables' entries, kept here for a prompt pass's own tables)
    bool swa;
    const float* msg_query; InkMatrix ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
};
// A layer slot's state: K and V rows by position modulo `capacity` (a sliding-window layer's ring: the window and a batch), the
// convolutions' history
struct InkSlot { ink_half *k, *v; float* conv; size_t physical, capacity; };
// A tile of a batch's pairs sorted by expert: its expert, its first sorted pair, how many of its 64 are there
struct InkTile { int32_t expert, first, count; };
struct InkEngine;
// A layer slot's host node (partial residency): the engine, which layer, and whether the down rows' scale is the CPU's to apply
struct InkHostTask { InkEngine* m; size_t layer; bool down_scaled; };
struct InkCpu;
struct InkEngine {
    size_t hidden, heads, kv_heads, head_dim, rel, rel_extent, window, conv, block, experts, used, ffn, vocab, vocab_unpadded;
    size_t loop_start, loop_end, passes, rank, layers;
    // (a tensor-parallel part `tp` of `tps`: heads, kv_heads, ffn and vocab are its share; the experts' gate and up rows start at
    // gate_row0 of each half of ffn_full; its logits are the vocabulary's from vocab_first)
    size_t tp = 0, tps = 1, ffn_full = 0, gate_row0 = 0, vocab_first = 0;
    double log_floor;
    float eps, qk_clip, rel_clip, log_alpha, situ_beta, situ_linear_beta, expert_scale, softcap;
    InkMatrix embed, head; const float *embed_norm, *output_norm, *output_res_query;
    std::vector<InkLayer> layer;
    std::vector<InkSlot> slots;
    size_t context, max_rows, channels;
    // scratch, max_rows rows each unless said
    float *x, *inputs[3], *normed[3], *q, *k, *v, *r, *sinks, *dyn_k, *dyn_v, *attn, *gate, *o, *mixed, *ffn_in, *router_logits,
          *weights, *gate_up, *act, *expert_out, *moe, *messages, *ctrl_in, *ctrl_low, *ctrl_gain, *ctrl_forget, *taus, *logits;
    int32_t *selected, *starts, *order, *tile_count;
    float *part_ml, *part_o;            // the split attention's partial maxima and sums, and outputs
    float *projected, *normed_base;     // the regions of q .. dyn_v and of normed[0..2]
    float* mix_scores;                  // the mix's (scale, score) a row, query and state
    size_t split_rows = 16, splits = 128;   // (a full-attention layer's key splits: 32 left 2 waves a SIMD and 3 chunks a block at 8.5K)
    uint32_t* tokens;
    uint64_t* position;
    const uint64_t* at = nullptr;   // the position a captured pass reads on the device (null: its kernels' argument)
    InkTile* tiles;
    ink_half *half_in, *half_act;
    size_t half_in_count = 0;
    // block outputs, rows x hidden each, in two sets: a second device's part of a pass takes one set while the first device fills the
    // other with the next batch's
    std::vector<float*> pools[2];
    // a part of the pass's layer slots, in their order of execution: [step_begin, step_end) (all of them on one device)
    size_t step_begin = 0, step_end = SIZE_MAX;
    // (a second device's part: x as it arrives for each set, the set's last use, and which set the next batch takes)
    float* staged_x[2] = {nullptr, nullptr};
    hipEvent_t set_free[2] = {nullptr, nullptr}, sent = nullptr;
    int next_set = 0;
    // (a decode row's handover inside the captured passes: [0] sent, [1] received, [2] a wait that gave up, [3] the flag the peer raises)
    uint32_t* link = nullptr;
    uint32_t* route_done = nullptr;   // (the decode router's count of finished blocks)
    size_t sent_pool = 0;   // (how many pool buffers this part's passes take)
    bool peer_direct = false;   // (this device writes its pair's memory: peer access on)
    // (partial residency: the CPU's threads, a side stream and its events for a decode pass's host node, its pinned exchange (the
    // pass's expert ids and input, the CPU's rows), the device's copy of those rows and their pairs, and each layer slot's task)
    std::shared_ptr<InkCpu> cpu;
    hipStream_t side = nullptr;
    hipEvent_t fork = nullptr, joined = nullptr;
    int32_t* x_ids = nullptr; float *x_in = nullptr, *x_out = nullptr;
    float* cpu_rows = nullptr; int32_t* cpu_pairs = nullptr;
    std::vector<std::unique_ptr<InkHostTask>> tasks;
    int cpu_level = 2;
    std::string cpu_failure;   // (a decode pass's host node's failure, thrown after the pass)
    uint32_t* counts = nullptr;   // (each layer's experts' choices since the engine was made: layers x experts, sd_ink_counts)
    // (partial residency, a prompt pass: the staging of a layer's chosen experts not on the device, and the pass's tables pointing there)
    uint8_t *stage_up = nullptr, *stage_down = nullptr;
    const uint8_t **pass_up = nullptr, **pass_down = nullptr;
    ~InkEngine() {
        for (auto& e : set_free) if (e) cleanup(hipEventDestroy(e));
        if (sent) cleanup(hipEventDestroy(sent));
        if (side) {
            cleanup(hipStreamSynchronize(side));
            cpu.reset();
            cleanup(hipStreamDestroy(side));
            cleanup(hipEventDestroy(fork));
            cleanup(hipEventDestroy(joined));
            cleanup(hipHostFree(x_ids));
            cleanup(hipHostFree(x_in));
            cleanup(hipHostFree(x_out));
        }
    }
};
// A position's bucket of keys: ceil(log2(ceil((position + 1) / 128))), at most 10 (the split attention's blocks grow with it)
inline size_t ink_key_bucket(size_t position) {
    size_t chunks = (position + 1 + 127) / 128, bucket = 0;
    while ((size_t(1) << bucket) < chunks && bucket < 10) ++bucket;
    return bucket;
}
// The layer slots in their order of execution: the prelude's, each pass of the loop's, the coda's
inline size_t ink_steps(const InkEngine& m) { return m.layers + (m.passes - 1) * (m.loop_end - m.loop_start); }
inline size_t ink_step_slot(const InkEngine& m, size_t step) {
    const size_t span = m.loop_end - m.loop_start, looped = m.loop_start + m.passes * span;
    if (step < m.loop_end) return step;
    if (step < looped) return m.layers + (step - m.loop_end);
    return m.loop_end + (step - looped);
}

// ---- kernels (one block a row unless said) ----
template<int kind> __device__ __forceinline__ float ink_weight(const uint8_t* row, size_t c);
// A token's row of the embedding table (any type ink_weight reads)
template<int kind>
__global__ void ink_embed(const uint8_t* table, size_t row_bytes, const uint32_t* tokens, size_t hidden, float* out) {
    const uint8_t* row = table + size_t(tokens[blockIdx.x]) * row_bytes;
    for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) out[size_t(blockIdx.x) * hidden + c] = ink_weight<kind>(row, c);
}
__device__ float ink_block_sum(float value, float* shared) {
    for (unsigned off = 16; off; off >>= 1) value += __shfl_xor(value, off, 32);
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32, waves = (blockDim.x + 31) / 32;
    __syncthreads();
    if (lane == 0) shared[wave] = value;
    __syncthreads();
    float total = 0.0f;
    for (unsigned w = 0; w < waves; ++w) total += shared[w];
    return total;
}
__device__ float ink_block_max(float value, float* shared) {
    for (unsigned off = 16; off; off >>= 1) value = fmaxf(value, __shfl_xor(value, off, 32));
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32, waves = (blockDim.x + 31) / 32;
    __syncthreads();
    if (lane == 0) shared[wave] = value;
    __syncthreads();
    float total = -INFINITY;
    for (unsigned w = 0; w < waves; ++w) total = fmaxf(total, shared[w]);
    return total;
}
// RMS norm of segments of `width` (one block a segment), times weight[width] if given.
__global__ void ink_rms_norm(const float* input, size_t width, size_t in_stride, const float* weight, float eps, float* output,
                             size_t out_stride, size_t segments_per_row) {
    __shared__ float shared[32];
    const size_t row = blockIdx.x / segments_per_row, segment = blockIdx.x % segments_per_row;
    const float* in = input + row * in_stride + segment * width;
    float* out = output + row * out_stride + segment * width;
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) sum += in[c] * in[c];
    const float scale = rsqrtf(ink_block_sum(sum, shared) / float(width) + eps);
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) out[c] = in[c] * scale * (weight ? weight[c] : 1.0f);
}
// Up to three RMS norms of `rows` rows in one launch (a block a row of one of them): in[j] rows of in_stride, weight[j], out[j] rows of
// `width`. ink_rms_norm's sums.
struct InkNorms { const float* in[3]; const float* weight[3]; float* out[3]; };
__global__ void ink_rms_norm_many(InkNorms n, size_t rows, size_t width, size_t in_stride, float eps) {
    __shared__ float shared[32];
    const size_t j = blockIdx.x / rows, row = blockIdx.x % rows;
    const float* in = n.in[j] + row * in_stride;
    float* out = n.out[j] + row * width;
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) sum += in[c] * in[c];
    const float scale = rsqrtf(ink_block_sum(sum, shared) / float(width) + eps);
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) out[c] = in[c] * scale * (n.weight[j] ? n.weight[j][c] : 1.0f);
}
// Attention over the depth: the earlier block outputs and the current row, each RMS-normed, mixed by the
// softmax of each query's dot with them over sqrt(hidden); out[row][q] for each of `queries`.
struct InkBlocks { const float* p[15]; };
// The mix's scores in two steps: for each (row, query, state) its RMS scale and its scaled dot with the query (a block each,
// scores[(row * queries + query) * 16 + state] = (scale, score)), then each output channel from them (blocks across the channels).
__global__ void ink_mix_scores(InkBlocks blocks, size_t count, const float* cur, const float* query, size_t queries, size_t hidden,
                               float* scores) {
    __shared__ float shared[32];
    const size_t states = count + 1, s = blockIdx.x % states, rq = blockIdx.x / states, row = rq / queries, qi = rq % queries;
    const float* x = (s < count ? blocks.p[s] : cur) + row * hidden;
    const float* qv = query + qi * hidden;
    float sum = 0.0f, dot = 0.0f;
    for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) { sum += x[c] * x[c]; dot += qv[c] * x[c]; }
    sum = ink_block_sum(sum, shared);
    dot = ink_block_sum(dot, shared);
    if (threadIdx.x == 0) {
        const float scale = rsqrtf(sum / float(hidden) + 1e-6f);
        scores[(rq * 16 + s) * 2] = scale;
        scores[(rq * 16 + s) * 2 + 1] = dot * scale * rsqrtf(float(hidden));
    }
}
__global__ void ink_mix_out(InkBlocks blocks, size_t count, const float* cur, size_t queries, size_t hidden, const float* scores, float* out) {
    const size_t rq = blockIdx.y, row = rq / queries, states = count + 1;
    const float* sc = scores + rq * 32;
    float m = -INFINITY;
    for (size_t s = 0; s < states; ++s) m = fmaxf(m, sc[s * 2 + 1]);
    float denominator = 0.0f;
    for (size_t s = 0; s < states; ++s) denominator += expf(sc[s * 2 + 1] - m);
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    float value = 0.0f;
    for (size_t s = 0; s < states; ++s)
        value += expf(sc[s * 2 + 1] - m) / denominator * ((s < count ? blocks.p[s] : cur) + row * hidden)[c] * sc[s * 2];
    out[rq * hidden + c] = value;
}
// A decode row's depth mix and the RMS norm after it, one launch: a block per 256 of hidden and per query, each block reckoning every
// state's scale and score itself (a wave a state) and, for the norm, the whole mixed row's sum of squares; out[q] = the mixed row
// normed by weight[q] (or the mixed row where weight[q] is null and `normed` false). The sums of ink_mix_scores, ink_mix_out and
// ink_rms_norm, a row at a time.
struct InkMixOut { float* out[4]; const float* weight[4]; };
__global__ void __launch_bounds__(256) ink_mix_one(InkBlocks blocks, size_t count, const float* cur, const float* query, size_t hidden,
                                                   InkMixOut o, bool normed, float eps) {
    __shared__ float scale[16], score[16], shared[32];
    __shared__ float partial[8][32];
    const size_t qi = blockIdx.y, states = count + 1, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto state = [&](size_t s) { return s < count ? blocks.p[s] : cur; };
    const float* qv = query + qi * hidden;
    // (every state at once: a thread's channels of each state, their loads independent, then a block sum of the 2 x 16 partials)
    float sums[16], dots[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) { sums[s] = 0.0f; dots[s] = 0.0f; }
    for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        const float qc = qv[c];
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            if (size_t(s) >= states) break;
            const float x = state(s)[c];
            sums[s] += x * x;
            dots[s] += qc * x;
        }
    }
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        if (size_t(s) >= states) break;
        float a = sums[s], b = dots[s];
        for (int off = 16; off; off >>= 1) { a += __shfl_xor(a, off, 32); b += __shfl_xor(b, off, 32); }
        if (lane == 0) { partial[wave][2 * s] = a; partial[wave][2 * s + 1] = b; }
    }
    __syncthreads();
    if (threadIdx.x < states) {
        const size_t s = threadIdx.x;
        float sum = 0.0f, dot = 0.0f;
        for (size_t w = 0; w < blockDim.x / 32; ++w) { sum += partial[w][2 * s]; dot += partial[w][2 * s + 1]; }
        scale[s] = rsqrtf(sum / float(hidden) + 1e-6f);
        score[s] = dot * scale[s] * rsqrtf(float(hidden));
    }
    __syncthreads();
    // (each state's weight once: its softmax share times its scale, the sums' factors as ink_mix_out's)
    __shared__ float share[16];
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (size_t s = 0; s < states; ++s) m = fmaxf(m, score[s]);
        float denominator = 0.0f;
        for (size_t s = 0; s < states; ++s) denominator += expf(score[s] - m);
        for (size_t s = 0; s < states; ++s) share[s] = expf(score[s] - m) / denominator;
    }
    __syncthreads();
    auto mixed = [&](size_t c) {
        float value = 0.0f;
        for (size_t s = 0; s < states; ++s) value += share[s] * state(s)[c] * scale[s];
        return value;
    };
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    float own = 0.0f, factor = 1.0f;
    if (normed) {
        float sum = 0.0f;
        for (size_t at = threadIdx.x; at < hidden; at += blockDim.x) {
            const float v = mixed(at);
            sum += v * v;
            if (at == c) own = v;
        }
        factor = rsqrtf(ink_block_sum(sum, shared) / float(hidden) + eps);
    } else if (c < hidden) {
        own = mixed(c);
    }
    if (c >= hidden) return;
    const float* w = o.weight[qi];
    o.out[qi][c] = own * factor * (normed && w ? w[c] : 1.0f);
}
// Scale each segment (a head's row of `width`) by scale[head][width] if given, then down to an L2 norm of at most `threshold`,
// then by taus[row] if given.
__global__ void ink_clip(float* x, size_t width, size_t heads, const float* scale, float threshold, const float* taus) {
    __shared__ float shared[32];
    const size_t row = blockIdx.x / heads, head = blockIdx.x % heads;
    float* v = x + blockIdx.x * width;
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float value = v[c] * (scale ? scale[head * width + c] : 1.0f);
        sum += value * value;
    }
    const float norm = sqrtf(ink_block_sum(sum, shared)) + 1e-6f;
    const float factor = fminf(fmaxf(threshold / norm, 0.0f), 1.0f) * (taus ? taus[row] : 1.0f);
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) v[c] = v[c] * (scale ? scale[head * width + c] : 1.0f) * factor;
}
// A batch's causal convolution in parallel over rows and channels, out of place: row t's output from the inputs t - conv + 1 .. t
// (those before the batch in history[conv - 1][channels], oldest first), dyn[row][heads][conv] taps where given; out[t][c] = y, or
// += y where `accumulate`. The history is left for ink_conv_history.
template<int CONV>
__global__ void ink_conv_par(const float* in, float* out, size_t rows, size_t channels, const float* weight, const float* dyn, size_t heads,
                             const float* history, bool accumulate) {
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= channels || t >= rows) return;
    const size_t head = dyn ? c / (channels / heads) : 0;
    const float scale = rsqrtf(float((dyn ? 2 : 1) * CONV + 1));
    auto input = [&](long long u) { return u >= 0 ? in[size_t(u) * channels + c] : history[size_t(CONV - 1 + u) * channels + c]; };
    const float current = in[t * channels + c];
    float y = weight[c * CONV + CONV - 1] * current;
    #pragma unroll
    for (int k = 0; k + 1 < CONV; ++k) y += weight[c * CONV + k] * input((long long)t - (CONV - 1) + k);
    if (dyn) {
        const float* taps = dyn + (t * heads + head) * CONV;
        y += taps[0] * current;
        #pragma unroll
        for (int lag = 1; lag < CONV; ++lag) y += taps[lag] * input((long long)t - lag);
    }
    y = (current + y) * scale;
    if (accumulate) out[t * channels + c] += y;
    else out[t * channels + c] = y;
}
// The history after a batch: the last conv - 1 inputs (one thread a channel)
template<int CONV>
__global__ void ink_conv_history(const float* in, size_t rows, size_t channels, float* history) {
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    #pragma unroll
    for (int k = 0; k + 1 < CONV; ++k) {
        const long long u = (long long)rows - (CONV - 1) + k;
        history[k * channels + c] = u >= 0 ? in[size_t(u) * channels + c] : history[size_t(CONV - 1 + u) * channels + c];
    }
}
// A few rows' output convolution into the residual (one thread a channel, the rows in order): the input is src[row][c], or the
// router-weighted sum of the row's expert outputs where expert_out is given; x[row][c] += the result, or = it where `replace`.
// ink_combine, the convolution and the residual add (or the copy of a block's start) in one launch, the same sums as ink_conv_par.
template<int CONV>
__global__ void ink_conv_residual(const float* src, const float* expert_out, const float* weights, size_t used, size_t rows,
                                  size_t channels, const float* weight, float* history, float* x, bool replace) {
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float scale = rsqrtf(float(CONV + 1));
    float past[CONV];
    for (int k = 0; k + 1 < CONV; ++k) past[k] = history[k * channels + c];
    for (size_t t = 0; t < rows; ++t) {
        float current;
        if (expert_out) {
            current = 0.0f;
            for (size_t k = 0; k < used; ++k) current += weights[t * used + k] * expert_out[(t * used + k) * channels + c];
        } else {
            current = src[t * channels + c];
        }
        float out = weight[c * CONV + CONV - 1] * current;
        for (int k = 0; k + 1 < CONV; ++k) out += weight[c * CONV + k] * past[k];
        for (int k = 0; k + 2 < CONV; ++k) past[k] = past[k + 1];
        if (CONV > 1) past[CONV - 2] = current;
        const float y = (current + out) * scale;
        if (replace) x[t * channels + c] = y;
        else x[t * channels + c] += y;
    }
    for (int k = 0; k + 1 < CONV; ++k) history[k * channels + c] = past[k];
}
// x[i] *= sigmoid(g[i])
__global__ void ink_gate(float* x, const float* g, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] = x[i] / (1.0f + expf(-g[i]));
}
__global__ void ink_add(float* x, const float* y, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] += y[i];
}
// taus[row] = 1 + alpha * log(max(1, (position + row + 1) / floor))
__global__ void ink_taus(float* taus, size_t rows, size_t position, const uint64_t* at, double floor, float alpha) {
    if (at) position = size_t(*at);
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < rows) taus[i] = 1.0f + alpha * logf(fmaxf(1.0f, float(double(position + i + 1) / floor)));
}
// A ring place from a base place (< capacity) plus less than 256: one subtraction, not a 64-bit remainder (a remainder on a ring
// shorter than 256)
__device__ __forceinline__ size_t ink_wrap(size_t place, size_t capacity) {
    return place < capacity ? place : capacity >= 256 ? place - capacity : place % capacity;
}
// K and V rows of the pass into the slot's cache at their positions
__global__ void ink_store_kv(const float* k, const float* v, size_t width, ink_half* cache_k, ink_half* cache_v, size_t position,
                             const uint64_t* at, size_t capacity) {
    if (at) position = size_t(*at);
    const size_t row = blockIdx.x, place = (position + row) % capacity;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        cache_k[place * width + c] = ink_to_half(k[row * width + c]);
        cache_v[place * width + c] = ink_to_half(v[row * width + c]);
    }
}
// Attention of one query row and head (one block each): keys from the window (or the whole sequence) up to the row's position,
// logit q.k / sqrt(d) + r . rel_bias[distance] (0 past the extent) - sink, and a zero logit beside them (the sink). An online softmax
// over tiles of the block's width of keys: no scratch whatever the context.
__global__ void __launch_bounds__(256) ink_attention(const float* q, const float* r, const float* sinks, const ink_half* cache_k,
                                                     const ink_half* cache_v, const float* rel_bias, size_t heads, size_t kv_heads,
                                                     size_t dim, size_t rel, size_t extent, size_t window, size_t position,
                                                     const uint64_t* at, float* out, size_t capacity) {
    __shared__ float shared[32];
    __shared__ float weight[256];
    if (at) position = size_t(*at);
    const size_t row = blockIdx.x / heads, head = blockIdx.x % heads, kvh = head / (heads / kv_heads);
    const size_t pos = position + row;
    const size_t first = window && pos + 1 > window ? pos + 1 - window : 0;
    const size_t keys = pos + 1 - first;
    const float* qv = q + (row * heads + head) * dim;
    const float* rv = r + (row * heads + head) * rel;
    const float sink = sinks[row * heads + head];
    const float inv = rsqrtf(float(dim));
    // (the sink's zero logit: the running maximum starts there, and the sum with its exp(0))
    float m = 0.0f, sum = 1.0f, acc = 0.0f;
    for (size_t base = 0; base < keys; base += blockDim.x) {
        const size_t j = base + threadIdx.x, start = (first + base) % capacity;
        float logit = -INFINITY;
        if (j < keys) {
            const size_t key = first + j, distance = pos - key;
            const ink_half* kv = cache_k + (ink_wrap(start + threadIdx.x, capacity) * kv_heads + kvh) * dim;
            float dot = 0.0f;
            for (size_t c = 0; c < dim; ++c) dot += qv[c] * float(kv[c]);
            float bias = 0.0f;
            if (distance < extent) for (size_t i = 0; i < rel; ++i) bias += rv[i] * rel_bias[distance * rel + i];
            logit = dot * inv + bias - sink;
        }
        const float next = fmaxf(m, ink_block_max(logit, shared));
        const float p = j < keys ? expf(logit - next) : 0.0f;
        weight[threadIdx.x] = p;
        const float correction = expf(m - next);
        sum = sum * correction + ink_block_sum(p, shared);
        __syncthreads();
        const size_t count = min(size_t(blockDim.x), keys - base);
        if (threadIdx.x < dim) {
            float value = acc * correction;
            for (size_t t = 0; t < count; ++t)
                value += weight[t] * float(cache_v[(ink_wrap(start + t, capacity) * kv_heads + kvh) * dim + threadIdx.x]);
            acc = value;
        }
        m = next;
        __syncthreads();
    }
    if (threadIdx.x < dim) out[(row * heads + head) * dim + threadIdx.x] = acc / sum;
}
// A decode row's attention inputs after its projections, one launch (a block of 128 threads a head): blocks 0 .. heads - 1 clip
// their head's q (scaled by q_clip, by tau where given) and r (scaled by rel_clip, by tau); blocks heads .. heads + kv_heads - 1 run
// their K/V head's 128 channels through the convolutions (the dynamic taps of a full-attention layer where given), clip K, RMS-norm
// V and store both at the position. The batch path's ink_conv_par, ink_clip, ink_rms_norm and ink_store_kv, the same sums.
__global__ void __launch_bounds__(128) ink_attn_post(float* q, float* k, float* v, float* r, const float* dyn_k, const float* dyn_v,
                                                     const float* k_conv, const float* v_conv, float* history, size_t conv, size_t heads,
                                                     size_t kv_heads, size_t rel, const float* q_clip, const float* rel_clip,
                                                     float qk_threshold, float rel_threshold, const float* taus, float eps,
                                                     ink_half* cache_k, ink_half* cache_v, size_t position, const uint64_t* at,
                                                     size_t capacity) {
    constexpr size_t D = 128;
    __shared__ float shared[32];
    const size_t t = threadIdx.x;
    if (blockIdx.x < heads) {
        const size_t head = blockIdx.x;
        const float tau = taus ? taus[0] : 1.0f;
        float* x = q + head * D;
        const float qv = x[t] * (q_clip ? q_clip[head * D + t] : 1.0f);
        const float qn = sqrtf(ink_block_sum(qv * qv, shared)) + 1e-6f;
        x[t] = qv * fminf(fmaxf(qk_threshold / qn, 0.0f), 1.0f) * tau;
        float* y = r + head * rel;
        const float rv = t < rel ? y[t] * (rel_clip ? rel_clip[head * rel + t] : 1.0f) : 0.0f;
        const float rn = sqrtf(ink_block_sum(rv * rv, shared)) + 1e-6f;
        if (t < rel) y[t] = rv * fminf(fmaxf(rel_threshold / rn, 0.0f), 1.0f) * tau;
        return;
    }
    if (at) position = size_t(*at);
    const size_t kvh = blockIdx.x - heads, KW = kv_heads * D, c = kvh * D + t, place = position % capacity;
    const float scale = rsqrtf(float((dyn_k ? 2 : 1) * conv + 1));
    for (int part = 0; part < 2; ++part) {
        float* x = part ? v : k;
        const float* weight = part ? v_conv : k_conv;
        const float* dyn = part ? dyn_v : dyn_k;
        float* hist = history + (part ? (conv - 1) * KW : 0);
        const float current = x[c];
        float out = weight[c * conv + conv - 1] * current;
        for (size_t j = 0; j + 1 < conv; ++j) out += weight[c * conv + j] * hist[j * KW + c];
        if (dyn) {
            const float* taps = dyn + kvh * conv;
            out += taps[0] * current;
            for (size_t lag = 1; lag < conv; ++lag) out += taps[lag] * hist[(conv - 1 - lag) * KW + c];
        }
        for (size_t j = 0; j + 2 < conv; ++j) hist[j * KW + c] = hist[(j + 1) * KW + c];
        if (conv > 1) hist[(conv - 2) * KW + c] = current;
        const float y = (current + out) * scale;
        const float sum = ink_block_sum(y * y, shared);
        if (part == 0) {
            const float factor = fminf(fmaxf(qk_threshold / (sqrtf(sum) + 1e-6f), 0.0f), 1.0f);
            cache_k[place * KW + c] = ink_to_half(y * factor);
        } else {
            cache_v[place * KW + c] = ink_to_half(y * rsqrtf(sum / float(D) + eps));
        }
    }
}
// Attention of a few rows (decode, drafts) split over the keys: a block takes one row, one K/V head and its G query heads over the
// key chunks split, split + splits, .. (128 keys a chunk, a thread a key, then a thread a dimension), and writes its running maximum,
// sum and output for each head; ink_attention_merge folds the splits and the sink's zero logit. Logits as ink_attention.
template<int G>
__global__ void __launch_bounds__(128) ink_attention_split(const float* q, const float* r, const float* sinks, const ink_half* cache_k,
                                                           const ink_half* cache_v, const float* rel_bias, size_t heads, size_t kv_heads,
                                                           size_t rel, size_t extent, size_t window, size_t position, const uint64_t* at,
                                                           size_t capacity, size_t splits, float* part_ml, float* part_o) {
    // (32-bit indices and bounded unrolls: 64-bit remainders and full unrolls took 256 VGPRs and 980 bytes of scratch a thread)
    constexpr uint32_t D = 128, C = 128;
    __shared__ float qs[G][D], rs[G][16], probs[G][C], reduce[4][G];
    if (at) position = size_t(*at);
    const uint32_t split = blockIdx.x, kvh = blockIdx.y, row = blockIdx.z, t = threadIdx.x, wave = t / 32, lane = t % 32;
    const size_t pos = position + row, first = window && pos + 1 > window ? pos + 1 - window : 0;
    const uint32_t keys = uint32_t(pos + 1 - first), cap = uint32_t(capacity), stride = uint32_t(kv_heads * D), nrel = uint32_t(rel);
    const uint32_t first_place = uint32_t(first % capacity);
    for (uint32_t i = t; i < G * D; i += blockDim.x) qs[i / D][i % D] = q[(row * heads + kvh * G + i / D) * D + i % D];
    for (uint32_t i = t; i < G * 16; i += blockDim.x) rs[i / 16][i % 16] = i % 16 < nrel ? r[(row * heads + kvh * G + i / 16) * rel + i % 16] : 0.0f;
    float sink[G], run_max[G], run_sum[G], acc[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        sink[g] = sinks[row * heads + kvh * G + g];
        run_max[g] = -INFINITY;
        run_sum[g] = 0.0f;
        acc[g] = 0.0f;
    }
    __syncthreads();
    const float inv = rsqrtf(float(D));
    for (uint32_t chunk = split; chunk * C < keys; chunk += uint32_t(splits)) {
        // (the chunk's first key's place in the ring, then each key's by one subtraction at most)
        uint32_t base = first_place + (chunk * C) % cap;
        if (base >= cap) base -= cap;
        const uint32_t j = chunk * C + t;
        float logit[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) logit[g] = -INFINITY;
        if (j < keys) {
            uint32_t place = base + t;
            while (place >= cap) place -= cap;
            const ink_half* kv = cache_k + size_t(place) * stride + kvh * D;
            float dot[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) dot[g] = 0.0f;
            #pragma unroll 4
            for (uint32_t c = 0; c < D; c += 8) {
                float k8[8];
                ink_load8(kv + c, k8);
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    #pragma unroll
                    for (int g = 0; g < G; ++g) dot[g] += qs[g][c + e] * k8[e];
            }
            const uint32_t distance = uint32_t(pos - (first + j));
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float bias = 0.0f;
                if (distance < extent) for (uint32_t i = 0; i < nrel; ++i) bias += rs[g][i] * rel_bias[distance * nrel + i];
                logit[g] = dot[g] * inv + bias - sink[g];
            }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = logit[g];
            for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
            if (lane == 0) reduce[wave][g] = v;
        }
        __syncthreads();
        float correction[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const float tile_max = fmaxf(fmaxf(reduce[0][g], reduce[1][g]), fmaxf(reduce[2][g], reduce[3][g]));
            const float next = fmaxf(run_max[g], tile_max);
            correction[g] = run_max[g] == -INFINITY ? 0.0f : expf(run_max[g] - next);
            run_max[g] = next;
            probs[g][t] = logit[g] == -INFINITY ? 0.0f : expf(logit[g] - next);
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = probs[g][t];
            for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) reduce[wave][g] = v;
        }
        __syncthreads();
        const uint32_t count = min(C, keys - chunk * C);
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            run_sum[g] = run_sum[g] * correction[g] + reduce[0][g] + reduce[1][g] + reduce[2][g] + reduce[3][g];
            acc[g] *= correction[g];
        }
        // (a thread a dimension: the values of the chunk's keys, 8 loads in flight)
        const ink_half* vcol = cache_v + kvh * D + t;
        #pragma unroll 8
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t place = base + k;
            while (place >= cap) place -= cap;
            const float v = float(vcol[size_t(place) * stride]);
            #pragma unroll
            for (int g = 0; g < G; ++g) acc[g] += probs[g][k] * v;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t at_part = (size_t(row) * heads + kvh * G + g) * splits + split;
        if (t == 0) { part_ml[at_part * 2] = run_max[g]; part_ml[at_part * 2 + 1] = run_sum[g]; }
        part_o[at_part * D + t] = acc[g];
    }
}
// The splits of ink_attention_split folded with the sink's zero logit: out[row][head][dim] (a block a row and head, a thread a dimension),
// times sigmoid(gate) where given
__global__ void ink_attention_merge(const float* part_ml, const float* part_o, size_t splits, size_t dim, const float* gate, float* out) {
    const size_t rh = blockIdx.x, t = threadIdx.x;
    float top = 0.0f;   // the sink's logit
    for (size_t s = 0; s < splits; ++s) top = fmaxf(top, part_ml[(rh * splits + s) * 2]);
    float total = expf(-top), value = 0.0f;
    for (size_t s = 0; s < splits; ++s) {
        const float mx = part_ml[(rh * splits + s) * 2];
        if (mx == -INFINITY) continue;
        const float w = expf(mx - top);
        total += part_ml[(rh * splits + s) * 2 + 1] * w;
        if (t < dim) value += part_o[(rh * splits + s) * dim + t] * w;
    }
    if (t < dim) out[rh * dim + t] = value / total / (gate ? 1.0f + expf(-gate[rh * dim + t]) : 1.0f);
}
#if defined(__HIPCC__)
// A WMMA operand's 8 halves for a lane from a row of halves in LDS: k = base .. base + 3 and base + 8 .. base + 11, as two 8-byte reads
__device__ __forceinline__ _Float16 __attribute__((ext_vector_type(8))) ink_frag(const _Float16* row) {
    using Half4 = _Float16 __attribute__((ext_vector_type(4)));
    const Half4 lo = *reinterpret_cast<const Half4*>(row), hi = *reinterpret_cast<const Half4*>(row + 8);
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
}
#endif
// A batch's attention on the matrix cores (RDNA4): a block of 4 waves takes 64 query rows of one head (a wave 16 of them) through
// the keys in tiles of 32 (K and V in FP16 in LDS: 32 KB a block, four blocks a WGP). The relative bias of a wave's rows against a
// tile's 47 distances is one more product (r . rel_bias, 16 wide); an online softmax with the sink's zero logit. The logits of
// ink_attention, products in FP16.
__global__ void __launch_bounds__(128) ink_attention_wmma(const float* q, const float* r, const float* sinks, const ink_half* cache_k,
                                                          const ink_half* cache_v, const float* rel_bias, size_t rows, size_t heads,
                                                          size_t kv_heads, size_t rel, size_t extent, size_t window, size_t position,
                                                          float* out, size_t capacity) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    constexpr size_t D = 128, KT = 32, KS = D + 8, VS = KT + 8, TS = 52;
    __shared__ __attribute__((aligned(16))) _Float16 kt[KT * KS];
    __shared__ __attribute__((aligned(16))) _Float16 vt[D * VS];
    __shared__ __attribute__((aligned(16))) float scratch[4 * 16 * TS];   // a wave's bias over a tile's distances, then its probabilities (FP16)
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32, head = blockIdx.y, kvh = head / (heads / kv_heads);
    const size_t block_row = size_t(blockIdx.x) * 64, row0 = block_row + wave * 16;
    const size_t last_row = min(rows, block_row + 64) - 1;
    const size_t first_pos = position + block_row, key_end = position + last_row + 1;
    const size_t key_begin = window && first_pos + 1 > window ? first_pos + 1 - window : 0;
    const float inv = rsqrtf(float(D));
    float* bias = scratch + wave * 16 * TS;
    _Float16* probs = reinterpret_cast<_Float16*>(bias);
    // (the A operands: lane % 16 a row, k = (lane / 16) * 4 + (i / 4) * 8 + i % 4 in a step of 16)
    const size_t own = min(row0 + lane % 16, rows - 1), kl = (lane / 16) * 4;
    Half8 qa[8], ra;
    #pragma unroll
    for (int step = 0; step < 8; ++step)
        #pragma unroll
        for (int i = 0; i < 8; ++i) qa[step][i] = _Float16(q[(own * heads + head) * D + step * 16 + kl + (i / 4) * 8 + i % 4]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const size_t k = kl + (i / 4) * 8 + i % 4;
        ra[i] = _Float16(k < rel ? r[(own * heads + head) * rel + k] : 0.0f);
    }
    // (a lane's rows in the C layout: M = (lane / 16) * 8 + i, column lane % 16)
    float run_max[8], run_sum[8], sink[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        run_max[i] = 0.0f;
        run_sum[i] = 1.0f;
        sink[i] = sinks[min(row0 + (lane / 16) * 8 + i, rows - 1) * heads + head];
    }
    Float8 acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = Float8{};
    for (size_t kb = key_begin; kb < key_end; kb += KT) {
        // the tile's K rows and V columns
        for (size_t idx = threadIdx.x; idx < KT * D / 8; idx += blockDim.x) {
            const size_t key = idx / (D / 8), c = (idx % (D / 8)) * 8;
            Half8 v8{}, k8{};
            if (kb + key < key_end) {
                const size_t at = (ink_wrap(kb % capacity + key, capacity) * kv_heads + kvh) * D + c;
                k8 = *reinterpret_cast<const Half8*>(cache_k + at);
                v8 = *reinterpret_cast<const Half8*>(cache_v + at);
            }
            *reinterpret_cast<Half8*>(kt + key * KS + c) = k8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) vt[(c + j) * VS + key] = v8[j];
        }
        // the wave's bias over the distances (position + row0 + M) - (kb + N): index KT - 1 + M - N
        const long long dmin = (long long)(position + row0) - (long long)kb - (long long)(KT - 1);
        // (a tile whose distances are all past the table's extent has no bias)
        const bool biased = dmin < (long long)extent;
        if (biased)
        #pragma unroll
        for (int t = 0; t < int((KT + 15 + 15) / 16); ++t) {   // (KT + 15 distances)
            Half8 b;
            const long long dist = dmin + t * 16 + (long long)(lane % 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const size_t k = kl + (i / 4) * 8 + i % 4;
                b[i] = _Float16(dist >= 0 && dist < (long long)extent && k < rel ? rel_bias[size_t(dist) * rel + k] : 0.0f);
            }
            const Float8 c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ra, b, Float8{});
            #pragma unroll
            for (int i = 0; i < 8; ++i) bias[((lane / 16) * 8 + i) * TS + t * 16 + lane % 16] = c[i];
        }
        __syncthreads();
        // the logits of 16 rows x KT keys
        Float8 sc[KT / 16];
        #pragma unroll
        for (int n = 0; n < int(KT / 16); ++n) {
            Float8 c{};
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const Half8 b = ink_frag(kt + (n * 16 + lane % 16) * KS + step * 16 + kl);
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa[step], b, c);
            }
            sc[n] = c;
        }
        float tile_max[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t M = (lane / 16) * 8 + i, qpos = position + row0 + M;
            float mx = -INFINITY;
            #pragma unroll
            for (int n = 0; n < int(KT / 16); ++n) {
                const size_t N = n * 16 + lane % 16, kpos = kb + N;
                const bool valid = row0 + M < rows && kpos <= qpos && (!window || qpos - kpos < window);
                const float logit = valid ? sc[n][i] * inv + (biased ? bias[M * TS + KT - 1 + M - N] : 0.0f) - sink[i] : -INFINITY;
                sc[n][i] = logit;
                mx = fmaxf(mx, logit);
            }
            #pragma unroll
            for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            tile_max[i] = mx;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t M = (lane / 16) * 8 + i;
            const float next = fmaxf(run_max[i], tile_max[i]), correction = expf(run_max[i] - next);
            float sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < int(KT / 16); ++n) {
                const float p = expf(sc[n][i] - next);
                sum += p;
                probs[M * (2 * TS) + n * 16 + lane % 16] = _Float16(p);
            }
            #pragma unroll
            for (int off = 8; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
            run_sum[i] = run_sum[i] * correction + sum;
            run_max[i] = next;
            #pragma unroll
            for (int t = 0; t < 8; ++t) acc[t][i] *= correction;
        }
        __syncthreads();
        // the values: probabilities (16 x KT) x V (KT x 128)
        #pragma unroll
        for (int step = 0; step < int(KT / 16); ++step) {
            const Half8 a = ink_frag(probs + (lane % 16) * (2 * TS) + step * 16 + kl);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const Half8 b = ink_frag(vt + (t * 16 + lane % 16) * VS + step * 16 + kl);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[t]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const size_t row = row0 + (lane / 16) * 8 + i;
        if (row >= rows) continue;
        #pragma unroll
        for (int t = 0; t < 8; ++t) out[(row * heads + head) * D + t * 16 + lane % 16] = acc[t][i] / run_sum[i];
    }
#endif
}
#if !defined(__HIPCC__)
// ---- a batch's attention on the matrix cores (CUDA, sm_80+) ----
__device__ __forceinline__ uint32_t ink_half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// c += a . b: mma.sync m16n8k16, FP16 operands, F32 sums (a: rows g and g + 8, columns 2t, 2t + 1 and 8 on; b and c: column g, 2t)
__device__ __forceinline__ void ink_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// (the tile's K rows, its V columns, and each warp's bias over a tile's 79 distances)
constexpr size_t ink_attn_kt = 64, ink_attn_ks = 128 + 8, ink_attn_vs = 64 + 8, ink_attn_ts = 80;
constexpr size_t ink_attn_shared = (ink_attn_kt * ink_attn_ks + 128 * ink_attn_vs) * 2 + 4 * 16 * ink_attn_ts * 4;
// As ink_attention_wmma, with mma.sync m16n8k16: a block of 4 warps takes 64 query rows of one head (a warp 16) through the keys in
// tiles of 64, K and V in FP16 in shared memory; the bias of a warp's rows against a tile's distances one more product (r . rel_bias);
// an online softmax with the sink's zero logit, the probabilities kept in registers as the A operand of P . V.
__global__ void __launch_bounds__(128) ink_attention_mma(const float* q, const float* r, const float* sinks, const ink_half* cache_k,
                                                         const ink_half* cache_v, const float* rel_bias, size_t rows, size_t heads,
                                                         size_t kv_heads, size_t rel, size_t extent, size_t window, size_t position,
                                                         float* out, size_t capacity) {
    constexpr size_t D = 128, KT = ink_attn_kt, KS = ink_attn_ks, VS = ink_attn_vs, TS = ink_attn_ts;
    extern __shared__ __align__(16) unsigned char ink_attn_space[];
    ink_half* kt = reinterpret_cast<ink_half*>(ink_attn_space);
    ink_half* vt = kt + KT * KS;
    const size_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    float* bias = reinterpret_cast<float*>(vt + D * VS) + warp * 16 * TS;
    const size_t head = blockIdx.y, kvh = head / (heads / kv_heads);
    const size_t block_row = size_t(blockIdx.x) * 64, row0 = block_row + warp * 16;
    const size_t last_row = min(rows, block_row + 64) - 1;
    const size_t first_pos = position + block_row, key_end = position + last_row + 1;
    const size_t key_begin = window && first_pos + 1 > window ? first_pos + 1 - window : 0;
    const float inv = rsqrtf(float(D));
    // the A operands: q (8 steps of 16) and r of the warp's rows g and g + 8
    const size_t own[2] = {min(row0 + g, rows - 1), min(row0 + g + 8, rows - 1)};
    const float* qv[2] = {q + (own[0] * heads + head) * D, q + (own[1] * heads + head) * D};
    const float* rv[2] = {r + (own[0] * heads + head) * rel, r + (own[1] * heads + head) * rel};
    uint32_t qa[8][4];
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const size_t c = step * 16 + 2 * t;
        qa[step][0] = ink_half2_bits(qv[0][c], qv[0][c + 1]);
        qa[step][1] = ink_half2_bits(qv[1][c], qv[1][c + 1]);
        qa[step][2] = ink_half2_bits(qv[0][c + 8], qv[0][c + 9]);
        qa[step][3] = ink_half2_bits(qv[1][c + 8], qv[1][c + 9]);
    }
    auto r_at = [&](int h, size_t k) { return k < rel ? rv[h][k] : 0.0f; };
    const uint32_t ra0 = ink_half2_bits(r_at(0, 2 * t), r_at(0, 2 * t + 1)), ra1 = ink_half2_bits(r_at(1, 2 * t), r_at(1, 2 * t + 1));
    const uint32_t ra2 = ink_half2_bits(r_at(0, 2 * t + 8), r_at(0, 2 * t + 9)), ra3 = ink_half2_bits(r_at(1, 2 * t + 8), r_at(1, 2 * t + 9));
    // (a thread's rows: g (h 0) and g + 8 (h 1); the sink's zero logit starts the running maximum and sum)
    float run_max[2] = {0.0f, 0.0f}, run_sum[2] = {1.0f, 1.0f};
    const float sink[2] = {sinks[own[0] * heads + head], sinks[own[1] * heads + head]};
    float acc[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    for (size_t kb = key_begin; kb < key_end; kb += KT) {
        // the tile's K rows and V columns
        for (size_t idx = threadIdx.x; idx < KT * D / 8; idx += blockDim.x) {
            const size_t key = idx / (D / 8), c = (idx % (D / 8)) * 8;
            uint4 k8 = make_uint4(0, 0, 0, 0), v8 = make_uint4(0, 0, 0, 0);
            if (kb + key < key_end) {
                const size_t at = (((kb + key) % capacity) * kv_heads + kvh) * D + c;
                k8 = *reinterpret_cast<const uint4*>(cache_k + at);
                v8 = *reinterpret_cast<const uint4*>(cache_v + at);
            }
            *reinterpret_cast<uint4*>(kt + key * KS + c) = k8;
            const ink_half* vh = reinterpret_cast<const ink_half*>(&v8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) vt[(c + j) * VS + key] = vh[j];
        }
        // the warp's bias over the distances (position + row0 + M) - (kb + N) = dmin + column, column 63 + M - N
        const long long dmin = (long long)(position + row0) - (long long)kb - 63;
        #pragma unroll
        for (int nt = 0; nt < int(TS / 8); ++nt) {
            const long long dist = dmin + nt * 8 + (long long)g;
            const bool reach = dist >= 0 && dist < (long long)extent;
            auto rb = [&](size_t k) { return reach && k < rel ? rel_bias[size_t(dist) * rel + k] : 0.0f; };
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ink_mma(c, ra0, ra1, ra2, ra3, ink_half2_bits(rb(2 * t), rb(2 * t + 1)), ink_half2_bits(rb(2 * t + 8), rb(2 * t + 9)));
            bias[g * TS + nt * 8 + 2 * t] = c[0];
            bias[g * TS + nt * 8 + 2 * t + 1] = c[1];
            bias[(g + 8) * TS + nt * 8 + 2 * t] = c[2];
            bias[(g + 8) * TS + nt * 8 + 2 * t + 1] = c[3];
        }
        __syncthreads();
        // the logits of 16 rows x 64 keys
        float sc[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sc[n][i] = 0.0f;
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const ink_half* kp = kt + (n * 8 + g) * KS + step * 16 + 2 * t;
                ink_mma(sc[n], qa[step][0], qa[step][1], qa[step][2], qa[step][3], *reinterpret_cast<const uint32_t*>(kp),
                        *reinterpret_cast<const uint32_t*>(kp + 8));
            }
        }
        float tile_max[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int n = 0; n < 8; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const size_t M = g + (i >> 1) * 8, N = n * 8 + 2 * t + (i & 1), qpos = position + row0 + M, kpos = kb + N;
                const bool valid = row0 + M < rows && kpos <= qpos && (!window || qpos - kpos < window);
                const float logit = valid ? sc[n][i] * inv + bias[M * TS + 63 + M - N] - sink[i >> 1] : -INFINITY;
                sc[n][i] = logit;
                tile_max[i >> 1] = fmaxf(tile_max[i >> 1], logit);
            }
        float next[2], correction[2], sum[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int off = 1; off < 4; off <<= 1) tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], off));
            next[h] = fmaxf(run_max[h], tile_max[h]);
            correction[h] = expf(run_max[h] - next[h]);
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p = expf(sc[n][i] - next[i >> 1]);
                sc[n][i] = p;
                sum[i >> 1] += p;
            }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int off = 1; off < 4; off <<= 1) sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], off);
            run_sum[h] = run_sum[h] * correction[h] + sum[h];
            run_max[h] = next[h];
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            acc[n][0] *= correction[0]; acc[n][1] *= correction[0];
            acc[n][2] *= correction[1]; acc[n][3] *= correction[1];
        }
        // the values: P (16 x 64, the logits' C layout read as A) x V (64 x 128)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t a0 = ink_half2_bits(sc[2 * step][0], sc[2 * step][1]), a1 = ink_half2_bits(sc[2 * step][2], sc[2 * step][3]);
            const uint32_t a2 = ink_half2_bits(sc[2 * step + 1][0], sc[2 * step + 1][1]);
            const uint32_t a3 = ink_half2_bits(sc[2 * step + 1][2], sc[2 * step + 1][3]);
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                const ink_half* vp = vt + (n * 8 + g) * VS + step * 16 + 2 * t;
                ink_mma(acc[n], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(vp), *reinterpret_cast<const uint32_t*>(vp + 8));
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const size_t row = row0 + g + h * 8;
        if (row >= rows) continue;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            out[(row * heads + head) * D + n * 8 + 2 * t] = acc[n][2 * h] / run_sum[h];
            out[(row * heads + head) * D + n * 8 + 2 * t + 1] = acc[n][2 * h + 1] / run_sum[h];
        }
    }
}
#endif
// The router (one block a row): sigmoid of the logits, the top `used` of sigmoid + bias, their sigmoids normalized to a sum of
// one and times `scale`.
// (one block of 256 threads a row, a thread an expert; each round the highest score, the lowest index among equals)
__device__ __forceinline__ void ink_route_row(const volatile float* l, const float* bias, size_t experts, size_t used, float scale,
                                              int32_t* selected, float* weights) {
    // (each expert's rank: the experts scoring higher, or as high with a lower index; the first `used` ranks are the choice, in the
    // order the highest-first rounds would pick them)
    __shared__ float scores[256];
    __shared__ float chosen[16];
    __shared__ int chosen_index[16];
    const size_t e = threadIdx.x;
    const float prob = e < experts ? 1.0f / (1.0f + expf(-l[e])) : 0.0f;
    const float score = e < experts ? prob + (bias ? bias[e] : 0.0f) : -INFINITY;
    scores[e] = score;
    __syncthreads();
    if (e < experts) {
        size_t rank = 0;
        for (size_t f = 0; f < experts; ++f) rank += scores[f] > score || (scores[f] == score && f < e);
        if (rank < used) { chosen[rank] = prob; chosen_index[rank] = int(e); }
    }
    __syncthreads();
    if (e == 0) {
        float sum = 0.0f;
        for (size_t k = 0; k < used; ++k) sum += chosen[k];
        for (size_t k = 0; k < used; ++k) {
            selected[k] = int32_t(chosen_index[k]);
            weights[k] = chosen[k] / (sum + 1e-20f) * scale;
        }
    }
}
__global__ void __launch_bounds__(256) ink_route(const float* logits, const float* bias, size_t experts, size_t used, float scale,
                                                 int32_t* selected, float* weights) {
    ink_route_row(logits + size_t(blockIdx.x) * experts, bias, experts, used, scale, selected + blockIdx.x * used, weights + blockIdx.x * used);
}
// A decode row's router (F32, a wave an expert's logit) and its routing by the block that finishes last (the others' logits seen
// after their fences and its count): ink_linear of the router and ink_route, one launch. `done` is back at zero after.
__global__ void __launch_bounds__(256) ink_router_route(const float* router, size_t experts, size_t hidden, const float* in, float* logits,
                                                        const float* bias, size_t used, float scale, int32_t* selected, float* weights,
                                                        uint32_t* done) {
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32, e = size_t(blockIdx.x) * (blockDim.x / 32) + wave;
    if (e < experts) {
        const float* w = router + e * hidden;
        float sum = 0.0f;
        for (size_t c = lane * 4; c < hidden; c += 128) {
            const float4 a = *reinterpret_cast<const float4*>(w + c), x = *reinterpret_cast<const float4*>(in + c);
            sum += a.x * x.x + a.y * x.y + a.z * x.z + a.w * x.w;
        }
        for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if (lane == 0) logits[e] = sum;
    }
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    ink_route_row(logits, bias, experts, used, scale, selected, weights);
    if (threadIdx.x == 0) *done = 0;
}
// A lane's share of an expert row's dot with x (NVFP4, Q8_0 and BF16 in their own loops, every other type a weight at a time); the
// wave's lanes sum them after
template<int kind>
__device__ __forceinline__ float ink_expert_dot(const uint8_t* w, size_t cols, const float* x, size_t lane) {
    float sum = 0.0f;
    if (kind == 8) {
        for (size_t block = lane; block < cols / 32; block += 32) {
            const uint8_t* b = w + block * 34;
            const int8_t* q = reinterpret_cast<const int8_t*>(b + 2);
            const float* xs = x + block * 32;
            float part = 0.0f;
            for (size_t j = 0; j < 32; ++j) part += float(q[j]) * xs[j];
            sum += part * half_at(b);
        }
    }
    if (kind == 30) {
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(w);
        for (size_t c = lane; c < cols; c += 32) sum += __uint_as_float(uint32_t(bf[c]) << 16) * x[c];
    }
    if (kind == 40) for (size_t sub = lane; sub < cols / 16; sub += 32) {
        const uint8_t* b = w + (sub / 4) * ink_nvfp4_block;
        const size_t s = sub % 4;
        uint32_t codes[2];
        memcpy(codes, b + 4 + s * 8, 8);
        const float* xs = x + sub * 16;
        float part = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned code = (codes[j / 4] >> (8 * (j % 4))) & 0xFF;
            part += ink_e2m1(code & 15) * xs[j] + ink_e2m1(code >> 4) * xs[j + 8];
        }
        sum += part * ink_ue4m3(b[s]);
    }
    if (kind != 8 && kind != 30 && kind != 40) for (size_t c = lane; c < cols; c += 32) sum += ink_weight<kind>(w, c) * x[c];
    return sum;
}
// One expert matrix (rows x cols of row_bytes; experts[e] expert e's, null where it is not on the device) on the selected experts'
// inputs (one wave a row of a (token, k)): out[token][k][row] = (W_e row . in[token][k or 0]) * scale[e] (none: 1), 0 for an expert not
// on the device. `shared_input`: every k reads the token's one input row. NVFP4, Q8_0 and BF16 have their own loops; every other type
// is read a weight at a time (ink_weight).
template<int kind>
__global__ void ink_experts(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes, const float* scale,
                            const int32_t* selected, size_t used, const float* in, bool shared_input, float* out) {
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t row = size_t(blockIdx.x) * (blockDim.x / 32) + wave;
    const size_t pair = blockIdx.y;   // token * used + k
    if (row >= rows) return;
    const size_t token = pair / used;
    const int32_t e = selected[pair];
    if (!experts[e]) { if (lane == 0) out[pair * rows + row] = 0.0f; return; }
    const uint8_t* w = experts[e] + row * row_bytes;
    const float* x = in + (shared_input ? token : pair) * cols;
    float sum = ink_expert_dot<kind>(w, cols, x, lane);
    for (unsigned off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) out[pair * rows + row] = sum * (scale ? scale[e] : 1.0f);
}
// A decode row's gate and up of the selected experts with SITU after them (a wave the rows c and ffn + c of a (token, k)):
// act[token][k][c] = SITU(gate, up), each of the row's dot times scale[e]. ink_experts over 2 x ffn rows and ink_situ, one launch.
template<int kind>
__global__ void ink_experts_situ(const uint8_t* const* experts, size_t ffn, size_t cols, size_t row_bytes, const float* scale,
                                 const int32_t* selected, size_t used, const float* in, float beta, float linear_beta, float* act,
                                 size_t ffn_full, size_t gate_row0) {
    // (a tensor-parallel part's columns c of this part's ffn: rows gate_row0 + c and ffn_full + gate_row0 + c of the expert's 2 ffn_full;
    // experts[e] the expert's whole matrix, null where it is not on the device)
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t c = size_t(blockIdx.x) * (blockDim.x / 32) + wave, pair = blockIdx.y;
    if (c >= ffn) return;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    if (!base) { if (lane == 0) act[pair * ffn + c] = 0.0f; return; }   // (not on the device)
    const float* x = in + (pair / used) * cols;
    float g = ink_expert_dot<kind>(base + (gate_row0 + c) * row_bytes, cols, x, lane);
    float u = ink_expert_dot<kind>(base + (ffn_full + gate_row0 + c) * row_bytes, cols, x, lane);
    for (unsigned off = 16; off; off >>= 1) { g += __shfl_xor(g, off, 32); u += __shfl_xor(u, off, 32); }
    if (lane != 0) return;
    const float factor = scale ? scale[e] : 1.0f;
    g *= factor;
    u *= factor;
    const float a = beta * tanhf(g / beta) / (1.0f + expf(-g));
    act[pair * ffn + c] = a * (linear_beta > 0.0f ? linear_beta * tanhf(u / linear_beta) : u);
}
// A (token, k) pair's expert rows by the library's GEMV units (gemv_rows: every type but NVFP4), the few pairs of a decode pass:
// blockIdx.y the pair, a wave 32 / lanes rows. out[pair][row] = W_e row . in[pair, or its token's]; the expert's scale is applied
// after (ink_situ, ink_scale_rows).
template<int kind>
__global__ void __launch_bounds__(256) ink_experts_rows(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                        const int32_t* selected, size_t used, const float* in, bool shared_input,
                                                        float* out, unsigned lanes) {
    const size_t pair = blockIdx.y, wave = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const uint8_t* weights = experts[selected[pair]];
    if (!weights) {   // (not on the device: its rows are 0 here)
        const unsigned lane = threadIdx.x % 32;
        const size_t row = wave * (32 / lanes) + lane / lanes;
        if (lane % lanes == 0 && row < rows) out[pair * rows + row] = 0.0f;
        return;
    }
    const Matrix m{weights, row_bytes, rows, cols, 0, pair * rows, 0, kind};
    gemv_rows<kind, 1>(m, wave * (32 / lanes), lanes, in + (shared_input ? pair / used : pair) * cols, 0, out, 0);
}
// One weight of a row: NVFP4 here, every other type as the library's matrices read it
template<int kind>
__device__ __forceinline__ float ink_weight(const uint8_t* row, size_t c) {
    if (kind == 40) {
        const uint8_t* b = row + (c / 64) * ink_nvfp4_block;
        const size_t s = (c % 64) / 16, j = c % 16;
        const uint8_t code = b[4 + s * 8 + (j % 8)];
        return ink_e2m1(j < 8 ? code & 15 : code >> 4) * ink_ue4m3(b[s]);
    }
    if (kind == 8) {
        const uint8_t* b = row + (c / 32) * 34;
        return half_at(b) * float(reinterpret_cast<const int8_t*>(b + 2)[c % 32]);
    }
    return weight<kind>(row, c);
}
// The (token, k) pairs in order of their experts: starts[e] .. starts[e + 1] of `order` (one block; experts at most 256)
__global__ void ink_sort_pairs(const int32_t* selected, size_t pairs, size_t experts, int32_t* starts, int32_t* order) {
    __shared__ int32_t count[257], next[257];
    for (size_t e = threadIdx.x; e <= experts; e += blockDim.x) count[e] = 0;
    __syncthreads();
    for (size_t p = threadIdx.x; p < pairs; p += blockDim.x) atomicAdd(&count[selected[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t at = 0;
        for (size_t e = 0; e < experts; ++e) { next[e] = at; starts[e] = at; at += count[e]; }
        starts[experts] = at;
    }
    __syncthreads();
    for (size_t p = threadIdx.x; p < pairs; p += blockDim.x) order[atomicAdd(&next[selected[p]], 1)] = int32_t(p);
}
// An expert matrix on every pair routed to it (one wave a row of an expert): the row decoded once into the lanes' registers, then
// each pair's dot with it. out[pair][row] = (W_e row . in[pair, or its token's]) * scale[e] (none: 1). cols at most 32 * MAXC.
template<int kind, int MAXC>
__global__ void __launch_bounds__(256) ink_experts_grouped(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                           const float* scale, const int32_t* starts, const int32_t* order, size_t used,
                                                           const float* in, bool shared_input, float* out) {
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t row = size_t(blockIdx.x) * (blockDim.x / 32) + wave;
    const size_t e = blockIdx.y;
    const int32_t begin = starts[e], end = starts[e + 1];
    if (row >= rows || begin == end) return;
    if (!experts[e]) {   // (not on the device: 0 for its pairs)
        if (lane == 0) for (int32_t at = begin; at < end; ++at) out[size_t(order[at]) * rows + row] = 0.0f;
        return;
    }
    const uint8_t* w = experts[e] + row * row_bytes;
    float weight[MAXC];
    const size_t per_lane = cols / 32;
    #pragma unroll
    for (int i = 0; i < MAXC; ++i) weight[i] = size_t(i) < per_lane ? ink_weight<kind>(w, lane + 32 * size_t(i)) : 0.0f;
    const float factor = scale ? scale[e] : 1.0f;
    for (int32_t at = begin; at < end; ++at) {
        const size_t pair = size_t(order[at]);
        const float* x = in + (shared_input ? pair / used : pair) * cols;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAXC; ++i) if (size_t(i) < per_lane) sum += weight[i] * x[lane + 32 * size_t(i)];
        for (unsigned off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if (lane == 0) out[pair * rows + row] = sum * factor;
    }
}
// ---- a batch's NVFP4 experts on the matrix cores (RDNA4) ----
// The pairs sorted by expert (ink_sort_pairs) in tiles of up to 64 of one expert: tiles[t] = (expert, first sorted pair, pairs), count in *tiles_count.
__global__ void ink_tiles(const int32_t* starts, size_t experts, InkTile* tiles, int32_t* count) {
    if (threadIdx.x != 0) return;
    int32_t n = 0;
    for (size_t e = 0; e < experts; ++e)
        for (int32_t at = starts[e]; at < starts[e + 1]; at += 64) tiles[n++] = InkTile{int32_t(e), at, min(64, starts[e + 1] - at)};
    *count = n;
}
// The sorted pairs' inputs in FP16: half[i] = in[order[i] (/ used: a token's row)]
__global__ void ink_gather_half(const float* in, const int32_t* order, size_t pairs, size_t used, bool by_token, size_t cols, ink_half* out) {
    const size_t i = blockIdx.x;
    if (i >= pairs) return;
    const size_t source = by_token ? size_t(order[i]) / used : size_t(order[i]);
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) out[i * cols + c] = ink_to_half(in[source * cols + c]);
}
// One tile's pairs (up to 64 of one expert) against 128 rows of its expert's matrix: a wave 16 rows, its weights decoded once a
// k-step for the tile's four groups of 16 pairs, whose inputs the block stages in LDS 128 columns at a time. NVFP4: each k-step of 16
// is one block of 16 codes and their UE4M3 scale, exact in FP16 times the scale. Q8_0: the integers (exact in FP16) through a 32-value
// block, its sum times the block's scale. BF16: the weights in FP16. out[sorted pair][row] (sorted: the pair's order in `order`), or
// out[pair][row] where `unsorted`. Inputs half[sorted pair][cols].
template<int kind>
__global__ void __launch_bounds__(256) ink_experts_wmma(const uint8_t* weights, size_t rows, size_t cols, const float* scale,
                                                        const InkTile* tiles, const int32_t* tile_count, const int32_t* order,
                                                        size_t pairs, const ink_half* half, bool unsorted, float* out, size_t row_bytes,
                                                        size_t expert_rows, size_t row0, size_t out_stride, size_t out_col0) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (int32_t(blockIdx.y) >= *tile_count) return;
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    constexpr size_t STAGE = 128, XS = STAGE + 8;
    constexpr int GROUPS = 4;   // groups of 16 pairs in a tile (8 took 224 VGPRs and ran 18% slower)
    __shared__ __attribute__((aligned(16))) _Float16 xs[GROUPS * 16 * XS];
    const InkTile tile = tiles[blockIdx.y];
    const int groups = (tile.count + 15) / 16;
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t row = size_t(blockIdx.x) * 128 + wave * 16 + lane % 16;
    const uint8_t* w = weights + (size_t(tile.expert) * expert_rows + row0 + min(row, rows - 1)) * row_bytes;
    const size_t kb = (lane / 16) * 4;
    Float8 result[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) result[g] = Float8{};
    for (size_t k0 = 0; k0 < cols; k0 += STAGE) {
        __syncthreads();
        // (the tile's pairs x 128 columns, 8 halves a load)
        for (size_t idx = threadIdx.x; idx < GROUPS * 16 * (STAGE / 8); idx += blockDim.x) {
            const size_t pair = idx / (STAGE / 8), col = (idx % (STAGE / 8)) * 8;
            *reinterpret_cast<Half8*>(xs + pair * XS + col) = int32_t(pair) < tile.count && k0 + col < cols
                ? *reinterpret_cast<const Half8*>(half + (size_t(tile.first) + pair) * cols + k0 + col) : Half8{};
        }
        __syncthreads();
        for (size_t k = k0; k < min(cols, k0 + STAGE); k += 32) {
        Half8 bw[2];
        float d = 1.0f;
        if (kind == 40) {
            const uint8_t* b = w + (k / 64) * ink_nvfp4_block;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const size_t sub = (k % 64) / 16 + h;
                uint32_t codes;
                memcpy(&codes, b + 4 + sub * 8 + kb, 4);
                const float sd = ink_ue4m3(b[sub]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned byte = (codes >> (8 * i)) & 0xFF;
                    bw[h][i] = _Float16(ink_e2m1(byte & 15) * sd);
                    bw[h][i + 4] = _Float16(ink_e2m1(byte >> 4) * sd);
                }
            }
        } else if (kind == 8) {
            const uint8_t* b = w + (k / 32) * 34;
            d = half_at(b);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int8_t* q = reinterpret_cast<const int8_t*>(b + 2 + h * 16 + kb);
                #pragma unroll
                for (int i = 0; i < 4; ++i) { bw[h][i] = _Float16(float(q[i])); bw[h][i + 4] = _Float16(float(q[8 + i])); }
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint16_t* bf = reinterpret_cast<const uint16_t*>(w) + k + h * 16 + kb;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bw[h][i] = _Float16(__uint_as_float(uint32_t(bf[i]) << 16));
                    bw[h][i + 4] = _Float16(__uint_as_float(uint32_t(bf[8 + i]) << 16));
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            if (g >= groups) break;
            Half8 a[2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) a[h] = ink_frag(xs + (g * 16 + lane % 16) * XS + (k - k0) + h * 16 + kb);
            if (kind == 8) {
                Float8 part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[0], bw[0], Float8{});
                part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[1], bw[1], part);
                // (the C layout's column is lane % 16: this lane's output row, whose block scale d is)
                #pragma unroll
                for (int i = 0; i < 8; ++i) result[g][i] += part[i] * d;
            } else {
                result[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[0], bw[0], result[g]);
                result[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[1], bw[1], result[g]);
            }
        }
        }
    }
    const float factor = scale ? scale[tile.expert] : 1.0f;
    if (row >= rows) return;
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t local = int32_t(g * 16 + (lane / 16) * 8 + i);
            if (local < tile.count) {
                const size_t sorted = size_t(tile.first + local);
                const size_t target = unsorted ? size_t(order[sorted]) : sorted;
                out[target * out_stride + out_col0 + row] = result[g][i] * factor;
            }
        }
    }
#endif
}
#if !defined(__HIPCC__)
// ---- a batch's experts on the matrix cores (CUDA, sm_80+) ----
// One tile's pairs (up to 64 of one expert, ink_tiles) against 128 rows of its expert's matrix, mma.sync m16n8k16 with FP16 operands
// and F32 sums: a warp 16 rows, whose weights each lane decodes (ink_weight: any type) once a k-step for the tile's eight groups of 8
// pairs; the block stages the pairs' inputs 32 columns at a time. out[sorted pair][row], or out[pair][row] where `unsorted`, times
// scale[expert] (none: 1). Inputs half[sorted pair][cols].
template<int kind>
__global__ void __launch_bounds__(256) ink_experts_mma(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                       const float* scale, const InkTile* tiles, const int32_t* tile_count,
                                                       const int32_t* order, size_t pairs, const ink_half* half, bool unsorted, float* out) {
    if (int32_t(blockIdx.y) >= *tile_count) return;
    constexpr size_t XS = 40;   // (halves a staged pair: 32 and 8 more, so a warp's reads of its pairs fall in distinct banks)
    __shared__ __align__(16) ink_half xs[64 * XS];
    const InkTile tile = tiles[blockIdx.y];
    const int groups = (tile.count + 7) / 8;
    const size_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    // (the m16n8k16 fragments: A rows g and g + 8, columns 2t, 2t + 1 and 8 on; B and C columns, here pairs, g and 2t)
    const size_t row_lo = size_t(blockIdx.x) * 128 + warp * 16 + g, row_hi = row_lo + 8;
    const uint8_t* weights = experts[tile.expert];
    if (!weights) {   // (not on the device: 0 for the tile's pairs)
        for (size_t i = threadIdx.x; i < 128 * size_t(tile.count); i += blockDim.x) {
            const size_t row = size_t(blockIdx.x) * 128 + i % 128, sorted = size_t(tile.first) + i / 128;
            if (row < rows) out[(unsorted ? size_t(order[sorted]) : sorted) * rows + row] = 0.0f;
        }
        return;
    }
    const uint8_t* w_lo = weights + min(row_lo, rows - 1) * row_bytes;
    const uint8_t* w_hi = weights + min(row_hi, rows - 1) * row_bytes;
    // (a thread stages one pair's 8 columns)
    const size_t stage_pair = threadIdx.x / 4, stage_col = (threadIdx.x % 4) * 8;
    const bool staged = int32_t(stage_pair) < tile.count;
    const ink_half* source = half + (size_t(tile.first) + (staged ? stage_pair : 0)) * cols + stage_col;
    float acc[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    for (size_t k = 0; k < cols; k += 32) {
        __syncthreads();
        *reinterpret_cast<uint4*>(xs + stage_pair * XS + stage_col) = staged ? *reinterpret_cast<const uint4*>(source + k) : make_uint4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const size_t c = k + h * 16 + 2 * t;
            const uint32_t a0 = ink_half2_bits(ink_weight<kind>(w_lo, c), ink_weight<kind>(w_lo, c + 1));
            const uint32_t a1 = ink_half2_bits(ink_weight<kind>(w_hi, c), ink_weight<kind>(w_hi, c + 1));
            const uint32_t a2 = ink_half2_bits(ink_weight<kind>(w_lo, c + 8), ink_weight<kind>(w_lo, c + 9));
            const uint32_t a3 = ink_half2_bits(ink_weight<kind>(w_hi, c + 8), ink_weight<kind>(w_hi, c + 9));
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (n >= groups) break;
                const ink_half* x = xs + (n * 8 + g) * XS + h * 16 + 2 * t;
                ink_mma(acc[n], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(x), *reinterpret_cast<const uint32_t*>(x + 8));
            }
        }
    }
    const float factor = scale ? scale[tile.expert] : 1.0f;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        if (n >= groups) break;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const size_t row = i < 2 ? row_lo : row_hi;
            const int32_t local = int32_t(n * 8 + 2 * t + (i & 1));
            if (row < rows && local < tile.count) {
                const size_t sorted = size_t(tile.first + local);
                out[(unsorted ? size_t(order[sorted]) : sorted) * rows + row] = acc[n][i] * factor;
            }
        }
    }
}
#endif
// SITU over sorted pairs into FP16 (the down projection's inputs on the matrix cores)
__global__ void ink_situ_half(const float* gate_up, size_t ffn, size_t pairs, float beta, float linear_beta, ink_half* act) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs * ffn) return;
    const size_t pair = i / ffn, c = i % ffn;
    const float g = gate_up[pair * 2 * ffn + c], u = gate_up[pair * 2 * ffn + ffn + c];
    const float a = beta * tanhf(g / beta) / (1.0f + expf(-g));
    act[i] = ink_to_half(a * (linear_beta > 0.0f ? linear_beta * tanhf(u / linear_beta) : u));
}
// SITU over a (token, k)'s gate and up halves: beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb)
// `scale` (or none): the pair's expert's scale, not yet applied to its gate and up rows (scale[selected[pair]]).
__global__ void ink_situ(const float* gate_up, size_t ffn, size_t pairs, float beta, float linear_beta, float* act,
                         const float* scale = nullptr, const int32_t* selected = nullptr) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs * ffn) return;
    const size_t pair = i / ffn, c = i % ffn;
    const float factor = scale ? scale[selected[pair]] : 1.0f;
    const float g = gate_up[pair * 2 * ffn + c] * factor, u = gate_up[pair * 2 * ffn + ffn + c] * factor;
    const float a = beta * tanhf(g / beta) / (1.0f + expf(-g));
    act[i] = a * (linear_beta > 0.0f ? linear_beta * tanhf(u / linear_beta) : u);
}
// ink_combine over blocks of 256 channels (a few rows: a block a row left most of the device idle)
__global__ void ink_combine_wide(const float* expert_out, const float* weights, size_t used, size_t hidden, float* out) {
    const size_t token = blockIdx.y, c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    float value = 0.0f;
    for (size_t k = 0; k < used; ++k) value += weights[token * used + k] * expert_out[(token * used + k) * hidden + c];
    out[token * hidden + c] = value;
}
// rows[pair][c] *= scale[selected[pair]]: the down rows' scale, after the GEMV units
__global__ void ink_scale_rows(float* rows, const float* scale, const int32_t* selected, size_t pairs, size_t width) {
    const size_t pair = blockIdx.y, c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair < pairs && c < width) rows[pair * width + c] *= scale[selected[pair]];
}
// out[token] = sum over k of weights[token][k] * expert_out[token][k]
__global__ void ink_combine(const float* expert_out, const float* weights, size_t used, size_t hidden, float* out) {
    const size_t token = blockIdx.x;
    for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        float value = 0.0f;
        for (size_t k = 0; k < used; ++k) value += weights[token * used + k] * expert_out[(token * used + k) * hidden + c];
        out[token * hidden + c] = value;
    }
}
// Several controls at once (count of them, their rows `rows`): control j reads source[j] (rows of source_stride floats), copies it to
// cur[j] where they differ (rows of hidden), and writes rms(cur) and rms(message[j]) side by side as row (j * rows + row) of out.
struct InkControls { const float* source[4]; float* cur[4]; const float* message[4]; };
__global__ void ink_ctrl_in_many(InkControls c, size_t rows, size_t source_stride, size_t message_stride, size_t hidden, float* out) {
    __shared__ float shared[32];
    const size_t j = blockIdx.x / rows, row = blockIdx.x % rows;
    const float* src = c.source[j] + row * source_stride;
    float* cur = c.cur[j] + row * hidden;
    float* o = out + (j * rows + row) * 2 * hidden;
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float x = src[i];
        if (cur != src) cur[i] = x;
        sum += x * x;
    }
    float scale = rsqrtf(ink_block_sum(sum, shared) / float(hidden) + 1e-6f);
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = src[i] * scale;
    const float* msg = c.message[j] + row * message_stride;
    sum = 0.0f;
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) sum += msg[i] * msg[i];
    scale = rsqrtf(ink_block_sum(sum, shared) / float(hidden) + 1e-6f);
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) o[hidden + i] = msg[i] * scale;
}
// A decode row's controls in two launches. The first: a block a control and 8 rows of its down projection (a wave a row): the RMS
// scales of the control's input and message (each block reckons them itself), the copy of the input to cur (the first block of a
// control), and low[j][row] = W_down[row] . [input * s | message * s']. The second: a block a control and 256 of hidden: the gain and
// forget of each from low (64 wide), and cur moved by the message. The sums of ink_ctrl_in_many, the two GEMVs and ink_ctrl_apply_many.
struct InkControlWeights { const float* down[4]; const float* gain[4]; const float* forget[4]; };
__global__ void __launch_bounds__(256) ink_ctrl_down_one(InkControls c, InkControlWeights w, size_t hidden, size_t rank, float* low) {
    __shared__ float shared[32];
    const size_t j = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float* src = c.source[j];
    const float* msg = c.message[j];
    float a = 0.0f, b = 0.0f;
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) { a += src[i] * src[i]; b += msg[i] * msg[i]; }
    const float sa = rsqrtf(ink_block_sum(a, shared) / float(hidden) + 1e-6f);
    const float sb = rsqrtf(ink_block_sum(b, shared) / float(hidden) + 1e-6f);
    if (blockIdx.x == 0 && c.cur[j] != src)
        for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) c.cur[j][i] = src[i];
    const size_t row = size_t(blockIdx.x) * 8 + wave;
    if (row >= rank) return;
    const float* wr = w.down[j] + row * 2 * hidden;
    float sum_a = 0.0f, sum_b = 0.0f;
    for (size_t i = lane * 4; i < hidden; i += 128) {
        const float4 wa = *reinterpret_cast<const float4*>(wr + i), wb = *reinterpret_cast<const float4*>(wr + hidden + i);
        const float4 xa = *reinterpret_cast<const float4*>(src + i), xb = *reinterpret_cast<const float4*>(msg + i);
        sum_a += wa.x * xa.x + wa.y * xa.y + wa.z * xa.z + wa.w * xa.w;
        sum_b += wb.x * xb.x + wb.y * xb.y + wb.z * xb.z + wb.w * xb.w;
    }
    float sum = sum_a * sa + sum_b * sb;
    for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) low[j * rank + row] = sum;
}
__global__ void __launch_bounds__(256) ink_ctrl_up_one(InkControls c, InkControlWeights w, size_t hidden, size_t rank, const float* low) {
    __shared__ float lows[256];
    const size_t j = blockIdx.y, h = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t i = threadIdx.x; i < rank; i += blockDim.x) lows[i] = low[j * rank + i];
    __syncthreads();
    if (h >= hidden) return;
    const float* wg = w.gain[j] + h * rank;
    const float* wf = w.forget[j] + h * rank;
    float g = 0.0f, f = 0.0f;
    for (size_t r = 0; r < rank; r += 4) {
        const float4 a = *reinterpret_cast<const float4*>(wg + r), b = *reinterpret_cast<const float4*>(wf + r);
        g += a.x * lows[r] + a.y * lows[r + 1] + a.z * lows[r + 2] + a.w * lows[r + 3];
        f += b.x * lows[r] + b.y * lows[r + 1] + b.z * lows[r + 2] + b.w * lows[r + 3];
    }
    float& x = c.cur[j][h];
    x = x - tanhf(f) * x + tanhf(g) * c.message[j][h];
}
// cur[j] = cur[j] - tanh(forget[j]) * cur[j] + tanh(gain[j]) * message[j] for each of `count` controls (gain[j], forget[j]: rows x hidden
// at j * rows * hidden)
__global__ void ink_ctrl_apply_many(InkControls c, size_t count, size_t rows, size_t message_stride, const float* gain, const float* forget,
                                    size_t hidden) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count * rows * hidden) return;
    const size_t j = i / (rows * hidden), row = (i / hidden) % rows, h = i % hidden;
    float& x = c.cur[j][row * hidden + h];
    x = x - tanhf(forget[i]) * x + tanhf(gain[i]) * c.message[j][row * message_stride + h];
}
__global__ void ink_softcap(float* x, size_t count, float cap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] = cap * tanhf(x[i] / cap);
}

// ---- partial residency: the experts not on the device, on the CPU ----
// The CPU's threads: parallel(n, job) runs job(0) .. job(n - 1) on them and the caller, returning when all are done.
struct InkCpu {
    std::vector<std::thread> threads;
    std::mutex lock;
    std::condition_variable wake, done;
    std::function<void(size_t)> job;
    size_t jobs = 0, next = 0, finished = 0;
    uint64_t generation = 0;
    bool stop = false;
    std::exception_ptr error;   // (a job's first failure, rethrown by parallel)
    explicit InkCpu(size_t count) { for (size_t i = 0; i < count; ++i) threads.emplace_back([this] { work(); }); }
    ~InkCpu() {
        { std::lock_guard<std::mutex> hold(lock); stop = true; }
        wake.notify_all();
        for (auto& thread : threads) thread.join();
    }
    void take(std::unique_lock<std::mutex>& hold) {
        while (next < jobs) {
            const size_t i = next++;
            hold.unlock();
            std::exception_ptr failed;
            try { job(i); } catch (...) { failed = std::current_exception(); }
            hold.lock();
            if (failed && !error) error = failed;
            if (++finished == jobs) done.notify_all();
        }
    }
    void work() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> hold(lock);
        for (;;) {
            wake.wait(hold, [&] { return stop || generation != seen; });
            if (stop) return;
            seen = generation;
            take(hold);
        }
    }
    void parallel(size_t count, std::function<void(size_t)> f) {
        std::unique_lock<std::mutex> hold(lock);
        job = std::move(f); jobs = count; next = 0; finished = 0; ++generation;
        wake.notify_all();
        take(hold);
        done.wait(hold, [&] { return finished == jobs; });
        if (error) { std::exception_ptr failed = error; error = nullptr; std::rethrow_exception(failed); }
    }
};
inline size_t ink_row_bytes(int kind, size_t cols);
// rows of `kind` (row_bytes apart) against x, on the widest instruction set this CPU has (sd_cpu_rows; the level found once)
inline void ink_cpu_rows(InkEngine& m, int kind, const uint8_t* row, size_t row_bytes, size_t count, const float* x, size_t cols, float* out) {
    while (sd_cpu_rows(kind, m.cpu_level, row, row_bytes, uint32_t(count), x, cols, out) != 0) {
        if (m.cpu_level == 0) throw std::runtime_error(std::string("Inkling CPU experts: ") + sd_cpu_error());
        --m.cpu_level;
    }
}
// Pairs on the CPU, as the device computes them: for pair i (expert ids[i], input x[i]) out[i][hidden] = W_down (SITU of W_gate_up x
// times the gate/up scale), times the down scale where `down_scaled`. Every pair's gate/up rows, then every pair's down rows, split
// over the CPU's threads in one round each.
inline void ink_cpu_pairs(InkEngine& m, const InkLayer& L, size_t count, const int32_t* ids, const float* const* x, float* const* out,
                          bool down_scaled) {
    if (!count) return;
    const size_t H = m.hidden, F = m.ffn, chunk = 64, up_chunks = (2 * F + chunk - 1) / chunk, down_chunks = (H + chunk - 1) / chunk;
    const size_t up_bytes = ink_row_bytes(L.expert_kind, H), down_bytes = ink_row_bytes(L.down_kind, F);
    std::vector<float> gate_up(count * 2 * F), act(count * F);
    m.cpu->parallel(count * up_chunks, [&](size_t job) {
        const size_t i = job / up_chunks, first = (job % up_chunks) * chunk, rows = std::min(chunk, 2 * F - first);
        const uint8_t* up = L.gate_up_host + (size_t(ids[i]) * 2 * F + first) * up_bytes;
        ink_cpu_rows(m, L.expert_kind, up, up_bytes, rows, x[i], H, gate_up.data() + i * 2 * F + first);
    });
    for (size_t i = 0; i < count; ++i) {
        const float up_scale = L.gate_up_scale_host ? L.gate_up_scale_host[ids[i]] : 1.0f;
        for (size_t c = 0; c < F; ++c) {
            const float g = gate_up[i * 2 * F + c] * up_scale, u = gate_up[i * 2 * F + F + c] * up_scale;
            const float a = m.situ_beta * std::tanh(g / m.situ_beta) / (1.0f + std::exp(-g));
            act[i * F + c] = a * (m.situ_linear_beta > 0.0f ? m.situ_linear_beta * std::tanh(u / m.situ_linear_beta) : u);
        }
    }
    m.cpu->parallel(count * down_chunks, [&](size_t job) {
        const size_t i = job / down_chunks, first = (job % down_chunks) * chunk, rows = std::min(chunk, H - first);
        const uint8_t* down = L.down_host + (size_t(ids[i]) * H + first) * down_bytes;
        ink_cpu_rows(m, L.down_kind, down, down_bytes, rows, act.data() + i * F, F, out[i] + first);
    });
    if (down_scaled && L.down_scale_host)
        for (size_t i = 0; i < count; ++i)
            for (size_t c = 0; c < H; ++c) out[i][c] *= L.down_scale_host[ids[i]];
}
// A decode pass's host node: the CPU's rows for each of the row's pairs (0 for an expert on the device)
inline void ink_cpu_decode(void* data) {
    const InkHostTask& task = *static_cast<InkHostTask*>(data);
    InkEngine& m = *task.m;
    const InkLayer& L = m.layer[task.layer];
    try {
        std::vector<int32_t> ids;
        std::vector<const float*> x;
        std::vector<float*> out;
        for (size_t k = 0; k < m.used; ++k) {
            float* row = m.x_out + k * m.hidden;
            const int32_t e = m.x_ids[k];
            if (L.on_device[size_t(e)]) { std::fill(row, row + m.hidden, 0.0f); continue; }
            ids.push_back(e); x.push_back(m.x_in); out.push_back(row);
        }
        ink_cpu_pairs(m, L, ids.size(), ids.data(), x.data(), out.data(), task.down_scaled);
    } catch (const std::exception& error) {
        if (m.cpu_failure.empty()) m.cpu_failure = error.what();
    }
}
// counts[selected[i]] += 1 for each of `pairs` choices (a layer's experts' choices, for placing the most chosen on the device)
__global__ void ink_count(const int32_t* selected, size_t pairs, uint32_t* counts) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < pairs) atomicAdd(&counts[selected[i]], 1u);
}
// expert_out[pairs[i] (or i)][c] += rows[i][c]
__global__ void ink_add_rows(const float* rows, const int32_t* pairs, size_t count, size_t hidden, float* expert_out) {
    const size_t i = blockIdx.y, c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count || c >= hidden) return;
    expert_out[size_t(pairs ? pairs[i] : int32_t(i)) * hidden + c] += rows[i * hidden + c];
}

// ---- the pass ----
// A tensor-parallel part's partial sums added to its pair's, in place (both parts get the same sum): the device's sum link
// (device_link.hpp), inside a captured pass as well
inline void ink_sum(Device& d, float* data, size_t count) {
#if defined(__HIPCC__)
    SumLink& link = d.sums;
    if (!link.peer || !count || count > link.capacity) throw std::runtime_error("Inkling: a tensor-parallel sum without its link");
    if (count <= link_single_floats) {
        link_sum_kernel<<<1, 1024, 0, d.stream>>>(data, count, link.state, link.peer_flag, link.peer_inbox, link.inbox, link.capacity,
                                                  d.await_timeout, 0, data);
    } else if (count <= link_grid_floats) {
        const size_t room = std::max<size_t>(size_t(d.compute_units) / 2, 1);
        const unsigned blocks = unsigned(std::min<size_t>({(count + 255) / 256, link_grid_blocks, room}));
        link_sum_grid_kernel<<<blocks, 256, 0, d.stream>>>(data, count, link.state, link.peer_flag, link.peer_inbox, link.inbox, link.capacity,
                                                           d.await_timeout, 0, data);
    } else {
        const unsigned blocks = unsigned(std::min<size_t>((count + 255) / 256, 1024));
        link_copy_kernel<<<blocks, 256, 0, d.stream>>>(data, count, link.peer_inbox, link.state, link.capacity);
        link_signal_kernel<<<1, 1, 0, d.stream>>>(link.state, link.peer_flag, d.await_timeout);
        link_add_grid_kernel<<<blocks, 256, 0, d.stream>>>(data, count, link.state, link.inbox, link.capacity, 0, data);
    }
    check(hipGetLastError());
#else
    (void)d; (void)data; (void)count;
    throw std::runtime_error("Inkling: tensor-parallel parts run on HIP");
#endif
}
// A batch's convolution of `in` into `out` (= or +=), then the history (conv 4: in parallel over rows)
inline void ink_conv_batch(Device& d, const float* in, float* out, size_t rows, size_t channels, const float* weight, size_t conv,
                           const float* dyn, size_t heads, float* history, bool accumulate) {
    if (conv != 4) throw std::runtime_error("Inkling: a batch's convolution of width other than 4");
    ink_conv_par<4><<<dim3(unsigned((channels + 255) / 256), unsigned(rows)), 256, 0, d.stream>>>(in, out, rows, channels, weight, dyn, heads,
                                                                                               history, accumulate);
    ink_conv_history<4><<<unsigned((channels + 255) / 256), 256, 0, d.stream>>>(in, rows, channels, history);
    check(hipGetLastError());
}
inline unsigned ink_blocks(size_t count, size_t threads = 256) { return unsigned((count + threads - 1) / threads); }
// The GGML types the routed experts and the embedding table are read in (what the published quants use), a kernel each:
// f(std::integral_constant<int, kind>)
template<class F> inline void ink_by_kind(int kind, F&& f) {
    switch (kind) {
#define INK_KIND(k) case k: f(std::integral_constant<int, k>{}); return;
    INK_KIND(40) INK_KIND(30) INK_KIND(8) INK_KIND(6) INK_KIND(11) INK_KIND(12) INK_KIND(13) INK_KIND(14) INK_KIND(16)
    INK_KIND(17) INK_KIND(18) INK_KIND(19) INK_KIND(20) INK_KIND(21) INK_KIND(22) INK_KIND(23) INK_KIND(39) INK_KIND(42)
#undef INK_KIND
    default: throw std::runtime_error("Inkling: weights of GGML type " + std::to_string(kind) + " are not read");
    }
}
inline bool ink_reads(int kind) {
    for (int k : {40, 30, 8, 6, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 39, 42}) if (k == kind) return true;
    return false;
}
inline size_t ink_row_bytes(int kind, size_t cols) {
    return kind == 40 ? cols / 64 * ink_nvfp4_block : matrix_row_bytes(kind, cols);
}
inline Matrix ink_matrix(const InkMatrix& m) {
    return Matrix{m.data, m.stride ? m.stride : matrix_row_bytes(m.kind, m.cols), m.rows, m.cols, 0, 0, 0, m.kind};
}
// out[rows][m.rows] = m . in[rows][m.cols], in strides of `in_stride` and `out_stride` floats, eight rows a launch. `half`: a scratch of
// rows x cols halves for a batch's inputs.
inline void ink_linear(Device& d, const InkMatrix& m, const float* in, size_t in_stride, float* out, size_t out_stride, size_t rows,
                       ink_half* half = nullptr, size_t half_count = 0) {
    // (a batch's FP16 inputs only where the scratch holds rows x cols of them)
    if (half && rows * m.cols > half_count) half = nullptr;
    const Matrix matrix = ink_matrix(m);
    // (a batch of contiguous rows: one GEMM. F32 matrices (the router, the loop controllers) in F32; quantized ones expanded to FP16 once
    // a call and multiplied with the inputs in FP16, sums in F32. Decode rows and strided ones take GEMVs.)
    if (rows >= 16 && in_stride == m.cols && out_stride == m.rows && d.blas && m.rows * m.cols <= gemm_elements) {
        const float alpha = 1, beta = 0;
        if (m.kind == 0 || !half) {
            const float* weights = reinterpret_cast<const float*>(m.data);
            if (m.kind != 0) { expand(matrix, d.expanded, d.stream, false); weights = d.expanded; }
            blas_check(hipblasSgemm(d.blas_f32, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m.rows), int(rows), int(m.cols), &alpha, weights, int(m.cols),
                                    in, int(m.cols), &beta, out, int(m.rows)));
        } else {
            __half* weights = reinterpret_cast<__half*>(d.expanded);
            expand(matrix, d.expanded, d.stream, true);
            batch_cast(d, in, reinterpret_cast<__half*>(half), rows * m.cols);
            blas_check(hipblasGemmEx(d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m.rows), int(rows), int(m.cols), &alpha, weights, HIP_R_16F,
                                     int(m.cols), half, HIP_R_16F, int(m.cols), &beta, out, HIP_R_32F, int(m.rows), HIPBLAS_COMPUTE_32F,
                                     HIPBLAS_GEMM_DEFAULT));
        }
        return;
    }
    for (size_t first = 0; first < rows; first += 8) {
        const size_t count = std::min<size_t>(8, rows - first);
        gemv(d, &matrix, 1, in + first * in_stride, out + first * out_stride, count, count > 1 ? in_stride : 0, count > 1 ? out_stride : 0);
    }
}
inline void ink_norm(Device& d, const float* in, size_t in_stride, const float* weight, float eps, float* out, size_t out_stride,
                     size_t rows, size_t width, size_t segments = 1) {
    ink_rms_norm<<<unsigned(rows * segments), 256, 0, d.stream>>>(in, width, in_stride, weight, eps, out, out_stride, segments);
    check(hipGetLastError());
}
// A decode row's mix of `queries` (at most 4) into out[q], each normed by weight[q] where `normed`: one launch (ink_mix_one)
inline void ink_mix_decode(Device& d, InkEngine& m, const std::vector<float*>& blocks, const float* cur, const float* query, size_t queries,
                           float* const* out, const float* const* weight, bool normed) {
    if (blocks.size() > 15 || queries > 4) throw std::runtime_error("Inkling: too many block outputs to mix");
    InkBlocks table{};
    for (size_t i = 0; i < blocks.size(); ++i) table.p[i] = blocks[i];
    InkMixOut o{};
    for (size_t q = 0; q < queries; ++q) { o.out[q] = out[q]; o.weight[q] = weight ? weight[q] : nullptr; }
    ink_mix_one<<<dim3(unsigned((m.hidden + 255) / 256), unsigned(queries)), 256, 0, d.stream>>>(table, blocks.size(), cur, query, m.hidden,
                                                                                               o, normed, m.eps);
    check(hipGetLastError());
}
inline void ink_mix_rows(Device& d, InkEngine& m, const std::vector<float*>& blocks, const float* cur, const float* query,
                         size_t queries, size_t rows, float* out) {
    if (blocks.size() > 15) throw std::runtime_error("Inkling: too many block outputs to mix");
    InkBlocks table{};
    for (size_t i = 0; i < blocks.size(); ++i) table.p[i] = blocks[i];
    (void)m;
    ink_mix_scores<<<unsigned(rows * queries * (blocks.size() + 1)), 256, 0, d.stream>>>(table, blocks.size(), cur, query, queries, m.hidden,
                                                                                         m.mix_scores);
    ink_mix_out<<<dim3(unsigned((m.hidden + 255) / 256), unsigned(rows * queries)), 256, 0, d.stream>>>(table, blocks.size(), cur, queries,
                                                                                                     m.hidden, m.mix_scores, out);
    check(hipGetLastError());
}
// The loop's controls of `count` inputs at once with controllers first .. first + count - 1 of layer `L`: control j copies
// source[j] (rows of source_stride floats) to cur[j] (rows of hidden) and moves it by message[j] (rows of message_stride). A decode
// row's projections go in one GEMV launch for all of them.
inline void ink_controls(Device& d, InkEngine& m, const InkLayer& L, int first, size_t count, const InkControls& c, size_t source_stride,
                         size_t message_stride, size_t rows) {
    const size_t H = m.hidden, K = m.rank;
    if (rows == 1 && K <= 256 && K % 4 == 0 && H % 128 == 0) {
        // (a decode row: two launches, the projections' F32 weights read across many blocks)
        InkControlWeights w{};
        for (size_t j = 0; j < count; ++j) {
            const InkMatrix &down = L.ctrl_down[first + j], &gain = L.ctrl_gain[first + j], &forget = L.ctrl_forget[first + j];
            if (down.kind != 0 || gain.kind != 0 || forget.kind != 0) { w.down[0] = nullptr; break; }
            w.down[j] = reinterpret_cast<const float*>(down.data);
            w.gain[j] = reinterpret_cast<const float*>(gain.data);
            w.forget[j] = reinterpret_cast<const float*>(forget.data);
        }
        if (w.down[0]) {
            ink_ctrl_down_one<<<dim3(unsigned((K + 7) / 8), unsigned(count)), 256, 0, d.stream>>>(c, w, H, K, m.ctrl_low);
            ink_ctrl_up_one<<<dim3(unsigned((H + 255) / 256), unsigned(count)), 256, 0, d.stream>>>(c, w, H, K, m.ctrl_low);
            check(hipGetLastError());
            return;
        }
    }
    ink_ctrl_in_many<<<unsigned(count * rows), 256, 0, d.stream>>>(c, rows, source_stride, message_stride, H, m.ctrl_in);
    check(hipGetLastError());
    if (rows == 1) {
        Matrix down[4], up[8];
        for (size_t j = 0; j < count; ++j) {
            down[j] = ink_matrix(L.ctrl_down[first + j]);
            down[j].input_offset = j * 2 * H;
            down[j].output_offset = j * K;
            up[2 * j] = ink_matrix(L.ctrl_gain[first + j]);
            up[2 * j].input_offset = j * K;
            up[2 * j].output_offset = j * H;
            up[2 * j + 1] = ink_matrix(L.ctrl_forget[first + j]);
            up[2 * j + 1].input_offset = j * K;
            up[2 * j + 1].output_offset = size_t(m.ctrl_forget - m.ctrl_gain) + j * H;
        }
        gemv(d, down, count, m.ctrl_in, m.ctrl_low);
        gemv(d, up, 2 * count, m.ctrl_low, m.ctrl_gain);
    } else {
        for (size_t j = 0; j < count; ++j) {
            ink_linear(d, L.ctrl_down[first + j], m.ctrl_in + j * rows * 2 * H, 2 * H, m.ctrl_low + j * rows * K, K, rows);
            ink_linear(d, L.ctrl_gain[first + j], m.ctrl_low + j * rows * K, K, m.ctrl_gain + j * rows * H, H, rows);
            ink_linear(d, L.ctrl_forget[first + j], m.ctrl_low + j * rows * K, K, m.ctrl_forget + j * rows * H, H, rows);
        }
    }
    ink_ctrl_apply_many<<<ink_blocks(count * rows * H), 256, 0, d.stream>>>(c, count, rows, message_stride, m.ctrl_gain, m.ctrl_forget, H);
    check(hipGetLastError());
}
// One layer slot over `rows` rows at `position`: x in place. `messages` (rows x 4 x hidden) on a looped pass after the first.
template<class Take>
inline void ink_layer(Device& d, InkEngine& m, size_t slot_index, size_t ip, size_t rows, size_t position, std::vector<float*>& blocks,
                      const float* messages, Take&& take) {
    const InkSlot& slot = m.slots[slot_index];
    const InkLayer& L = m.layer[slot.physical];
    const size_t H = m.hidden, D = m.head_dim, NH = m.heads, NKV = m.kv_heads, KW = NKV * D, QW = NH * D;
    // the attention's inputs: one (a sliding-window layer) or three (q, k, v) mixes of the block outputs and x
    const size_t queries = L.attn_res_query ? L.attn_res_queries : 0;
    float* in[3];
    float* normed[3] = {m.normed[0], m.normed[1], m.normed[2]};
    // (a decode row with no controls: the mix and its norms in one launch, into the normed inputs)
    const bool mixed_normed = rows == 1 && queries && !messages && (L.swa ? queries == 1 : queries == 3);
    if (mixed_normed) {
        const float* weights[3] = {L.swa ? L.attn_norm : L.q_norm, L.k_norm, L.v_norm};
        ink_mix_decode(d, m, blocks, m.x, L.attn_res_query, queries, normed, weights, true);
        if (L.swa) normed[1] = normed[2] = normed[0];
        for (int j = 0; j < 3; ++j) in[j] = normed[j];
    } else if (queries) {
        if (rows == 1) {
            float* outs[3] = {m.mixed, m.mixed + H, m.mixed + 2 * H};
            ink_mix_decode(d, m, blocks, m.x, L.attn_res_query, queries, outs, nullptr, false);
        } else {
            ink_mix_rows(d, m, blocks, m.x, L.attn_res_query, queries, rows, m.mixed);
        }
        for (int j = 0; j < 3; ++j) in[j] = m.mixed + (L.swa ? 0 : j) * H;
    } else {
        for (int j = 0; j < 3; ++j) in[j] = m.x;
    }
    const size_t in_stride = queries ? queries * H : H;
    // (the controls make a sliding-window layer's three inputs differ: each its own copy)
    if (messages) {
        InkControls c{};
        for (int j = 0; j < 3; ++j) { c.source[j] = in[j]; c.cur[j] = m.inputs[j]; c.message[j] = messages + j * H; }
        ink_controls(d, m, L, 0, 3, c, in_stride, 4 * H, rows);
    }
    const float* source[3];
    size_t source_stride = messages ? H : in_stride;
    for (int j = 0; j < 3; ++j) source[j] = messages ? m.inputs[j] : in[j];
    if (mixed_normed) {
    } else if (L.swa && !messages) {
        ink_norm(d, source[0], source_stride, L.attn_norm, m.eps, normed[0], H, rows, H);
        normed[1] = normed[2] = normed[0];
    } else {
        // (three inputs: one launch)
        InkNorms n{};
        for (int j = 0; j < 3; ++j) {
            n.in[j] = source[j];
            n.weight[j] = L.swa ? L.attn_norm : j == 0 ? L.q_norm : j == 1 ? L.k_norm : L.v_norm;
            n.out[j] = normed[j];
        }
        ink_rms_norm_many<<<unsigned(3 * rows), 256, 0, d.stream>>>(n, rows, H, source_stride, m.eps);
        check(hipGetLastError());
    }
    float* nq = normed[0];
    float* nk = normed[1];
    float* nv = normed[2];
    // projections
    if (rows == 1) {
        // (a decode row: every projection in one GEMV launch, each reading its normed input in m.normed_base)
        Matrix items[8];
        size_t n = 0;
        auto add = [&](const InkMatrix& w, const float* input, float* output) {
            Matrix item = ink_matrix(w);
            item.input_offset = size_t(input - m.normed_base);
            item.output_offset = size_t(output - m.projected);
            items[n++] = item;
        };
        add(L.q, nq, m.q); add(L.k, nk, m.k); add(L.v, nv, m.v); add(L.rel, nq, m.r); add(L.sink, nq, m.sinks); add(L.gate, nq, m.gate);
        if (!L.swa) { add(L.k_dyn, nk, m.dyn_k); add(L.v_dyn, nv, m.dyn_v); }
        gemv(d, items, n, m.normed_base, m.projected);
    } else {
        ink_linear(d, L.q, nq, H, m.q, QW, rows, m.half_in, m.half_in_count);
        ink_linear(d, L.k, nk, H, m.k, KW, rows, m.half_in, m.half_in_count);
        ink_linear(d, L.v, nv, H, m.v, KW, rows, m.half_in, m.half_in_count);
        ink_linear(d, L.rel, nq, H, m.r, NH * m.rel, rows, m.half_in, m.half_in_count);
        ink_linear(d, L.sink, nq, H, m.sinks, NH, rows, m.half_in, m.half_in_count);
        ink_linear(d, L.gate, nq, H, m.gate, QW, rows, m.half_in, m.half_in_count);
        if (!L.swa) {
            ink_linear(d, L.k_dyn, nk, H, m.dyn_k, NKV * m.conv, rows, m.half_in, m.half_in_count);
            ink_linear(d, L.v_dyn, nv, H, m.dyn_v, NKV * m.conv, rows, m.half_in, m.half_in_count);
        }
    }
    // the convolutions of K and V (state channels 0 and KW); q, k clipped; v normed; r clipped; q and r of a full-attention layer scaled
    // by the log of the position; K and V stored
    const float* taus = L.swa ? nullptr : m.taus;
    if (rows == 1 && D == 128 && m.rel <= 128) {
        ink_attn_post<<<unsigned(NH + NKV), 128, 0, d.stream>>>(m.q, m.k, m.v, m.r, L.swa ? nullptr : m.dyn_k, L.swa ? nullptr : m.dyn_v,
                                                                L.k_conv, L.v_conv, slot.conv, m.conv, NH, NKV, m.rel, L.q_clip, L.rel_clip,
                                                                m.qk_clip, m.rel_clip, taus, m.eps, slot.k, slot.v, position, m.at,
                                                                slot.capacity);
        check(hipGetLastError());
    } else {
        // (K and V through their convolutions into scratch rows, in parallel over the rows)
        float* kc = m.o;
        float* vc = m.o + rows * KW;
        ink_conv_batch(d, m.k, kc, rows, KW, L.k_conv, m.conv, L.swa ? nullptr : m.dyn_k, NKV, slot.conv, false);
        ink_conv_batch(d, m.v, vc, rows, KW, L.v_conv, m.conv, L.swa ? nullptr : m.dyn_v, NKV, slot.conv + (m.conv - 1) * KW, false);
        ink_clip<<<unsigned(rows * NH), 128, 0, d.stream>>>(m.q, D, NH, L.q_clip, m.qk_clip, taus);
        ink_clip<<<unsigned(rows * NKV), 128, 0, d.stream>>>(kc, D, NKV, nullptr, m.qk_clip, nullptr);
        ink_norm(d, vc, D, nullptr, m.eps, vc, D, rows * NKV, D);
        ink_clip<<<unsigned(rows * NH), 32, 0, d.stream>>>(m.r, m.rel, NH, L.rel_clip, m.rel_clip, taus);
        check(hipGetLastError());
        ink_store_kv<<<unsigned(rows), 256, 0, d.stream>>>(kc, vc, KW, slot.k, slot.v, position, m.at, slot.capacity);
        check(hipGetLastError());
    }
    bool gated = false;
#if !defined(__HIPCC__)
    if (rows >= 16 && d.mma_f16 && D == 128 && m.rel <= 16 && !m.at) {
        // (its shared memory is past the static 48 KiB: allowed for the function, on this device)
        check(cudaFuncSetAttribute(ink_attention_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, int(ink_attn_shared)));
        ink_attention_mma<<<dim3(unsigned((rows + 63) / 64), unsigned(NH)), 128, ink_attn_shared, d.stream>>>(
            m.q, m.r, m.sinks, slot.k, slot.v, L.rel_bias, rows, NH, NKV, m.rel, L.swa ? m.window : m.rel_extent, L.swa ? m.window : 0,
            position, m.attn, slot.capacity);
    } else
#endif
    if (rows >= 16 && d.rdna4 && D == 128 && m.rel <= 16 && !m.at) {
        ink_attention_wmma<<<dim3(unsigned((rows + 63) / 64), unsigned(NH)), 128, 0, d.stream>>>(
            m.q, m.r, m.sinks, slot.k, slot.v, L.rel_bias, rows, NH, NKV, m.rel, L.swa ? m.window : m.rel_extent, L.swa ? m.window : 0,
            position, m.attn, slot.capacity);
    } else if (rows <= m.split_rows && D == 128 && NH == 3 * NKV && m.rel <= 16) {
        // (a few rows: the keys split over blocks by the position's bucket, a captured pass's variant: a sliding-window layer's to 8, a
        // full-attention layer's to m.splits)
        const size_t bucket = ink_key_bucket(position);
        const size_t splits = L.swa ? std::min<size_t>(std::max<size_t>(1, (m.window + 127) / 128), size_t(1) << bucket)
                                    : std::min<size_t>(m.splits, size_t(1) << (bucket ? bucket - 1 : 0));
        ink_attention_split<3><<<dim3(unsigned(splits), unsigned(NKV), unsigned(rows)), 128, 0, d.stream>>>(
            m.q, m.r, m.sinks, slot.k, slot.v, L.rel_bias, NH, NKV, m.rel, L.swa ? m.window : m.rel_extent, L.swa ? m.window : 0, position,
            m.at, slot.capacity, splits, m.part_ml, m.part_o);
        ink_attention_merge<<<unsigned(rows * NH), 128, 0, d.stream>>>(m.part_ml, m.part_o, splits, D, m.gate, m.attn);
        gated = true;
    } else {
        ink_attention<<<unsigned(rows * NH), 256, 0, d.stream>>>(m.q, m.r, m.sinks, slot.k, slot.v, L.rel_bias, NH, NKV, D, m.rel,
                                                                 L.swa ? m.window : m.rel_extent, L.swa ? m.window : 0, position, m.at,
                                                                 m.attn, slot.capacity);
    }
    check(hipGetLastError());
    if (!gated) ink_gate<<<ink_blocks(rows * QW), 256, 0, d.stream>>>(m.attn, m.gate, rows * QW);
    ink_linear(d, L.out, m.attn, QW, m.o, H, rows, m.half_in, m.half_in_count);
    if (m.tps > 1) ink_sum(d, m.o, rows * H);   // (this part's heads' share of the output)
    const size_t conv_rows = m.conv - 1;
    // (a few rows: the convolution writes into the residual, one launch)
    const bool few = rows <= 8 && m.conv == 4;
    if (few) {
        if (ip % m.block == 0) {
            float* block_out = take();
            check(hipMemcpyAsync(block_out, m.x, rows * H * 4, hipMemcpyDeviceToDevice, d.stream));
            blocks.push_back(block_out);
        }
        ink_conv_residual<4><<<ink_blocks(H), 256, 0, d.stream>>>(m.o, nullptr, nullptr, 0, rows, H, L.attn_post_conv,
                                                                  slot.conv + conv_rows * 2 * KW, m.x, ip % m.block == 0);
        check(hipGetLastError());
    } else {
        // (the block's residual: the first layer of a block starts a new stream, the earlier one joining the mixed blocks)
        if (ip % m.block == 0) {
            float* block_out = take();
            check(hipMemcpyAsync(block_out, m.x, rows * H * 4, hipMemcpyDeviceToDevice, d.stream));
            blocks.push_back(block_out);
        }
        ink_conv_batch(d, m.o, m.x, rows, H, L.attn_post_conv, m.conv, nullptr, 1, slot.conv + conv_rows * 2 * KW, ip % m.block != 0);
    }
    // the experts
    if (rows == 1) {
        // (a decode row: the mix and, with no controls, its norm in one launch)
        float* outs[1] = {m.ffn_in};
        const float* weights[1] = {L.ffn_norm};
        ink_mix_decode(d, m, blocks, m.x, L.ffn_res_query, 1, outs, weights, !messages);
    } else {
        ink_mix_rows(d, m, blocks, m.x, L.ffn_res_query, 1, rows, m.ffn_in);
    }
    if (messages) {
        InkControls c{};
        c.source[0] = m.ffn_in; c.cur[0] = m.ffn_in; c.message[0] = messages + 3 * H;
        ink_controls(d, m, L, 3, 1, c, H, 4 * H, rows);
    }
    if (rows != 1 || messages) ink_norm(d, m.ffn_in, H, L.ffn_norm, m.eps, m.ffn_in, H, rows, H);
    if (rows == 1 && L.router.kind == 0 && H % 128 == 0 && m.experts <= 256) {
        // (a decode row: the router and the routing in one launch)
        ink_router_route<<<unsigned((m.experts + 7) / 8), 256, 0, d.stream>>>(reinterpret_cast<const float*>(L.router.data), m.experts, H,
                                                                             m.ffn_in, m.router_logits, L.probs_bias, m.used, m.expert_scale,
                                                                             m.selected, m.weights, m.route_done);
    } else {
        ink_linear(d, L.router, m.ffn_in, H, m.router_logits, m.experts, rows);
        ink_route<<<unsigned(rows), 256, 0, d.stream>>>(m.router_logits, L.probs_bias, m.experts, m.used, m.expert_scale, m.selected, m.weights);
    }
    check(hipGetLastError());
    const size_t pairs = rows * m.used, F = m.ffn;
    const dim3 up_grid(unsigned((2 * F + 7) / 8), unsigned(pairs)), down_grid(unsigned((H + 7) / 8), unsigned(pairs));
    // (a batch's pairs grouped by their experts: each expert's rows read once for all of them)
    const bool grouped = pairs >= 32;
    if (grouped) {
        ink_sort_pairs<<<1, 256, 0, d.stream>>>(m.selected, pairs, m.experts, m.starts, m.order);
        check(hipGetLastError());
    }
    auto experts = [&](int type, dim3 grid, const uint8_t* const* w, size_t rows, size_t cols, size_t stride, const float* scale,
                       const float* in, bool shared, float* out) {
        const size_t row_bytes = stride ? stride : ink_row_bytes(type, cols);
        ink_by_kind(type, [&](auto kind) {
            constexpr int K = decltype(kind)::value;
            if (!grouped) {
                ink_experts<K><<<grid, 256, 0, d.stream>>>(w, rows, cols, row_bytes, scale, m.selected, m.used, in, shared, out);
            } else if (cols <= 32 * 36) {
                ink_experts_grouped<K, 36><<<dim3(grid.x, unsigned(m.experts)), 256, 0, d.stream>>>(w, rows, cols, row_bytes, scale, m.starts,
                                                                                                    m.order, m.used, in, shared, out);
            } else if (cols <= 32 * 72) {
                ink_experts_grouped<K, 72><<<dim3(grid.x, unsigned(m.experts)), 256, 0, d.stream>>>(w, rows, cols, row_bytes, scale, m.starts,
                                                                                                    m.order, m.used, in, shared, out);
            } else {
                ink_experts<K><<<grid, 256, 0, d.stream>>>(w, rows, cols, row_bytes, scale, m.selected, m.used, in, shared, out);
            }
        });
    };
    // (a decode pass's few pairs: every type but NVFP4, Q8_0 and BF16 through the library's GEMV units, their lanes here, 0 where the
    // fused kernel takes the matrix. The experts' scales are applied after: the gate and up rows' in SITU, the down rows' by
    // ink_scale_rows.)
    auto gemv_plan = [&](int type, const uint8_t* base, size_t out_rows, size_t cols, const float* in) -> unsigned {
        if (grouped || type == 40 || type == 8 || type == 30) return 0;
        return gemv_lanes(Matrix{base, ink_row_bytes(type, cols), out_rows, cols, 0, 0, 0, type}, in, pairs);
    };
    const unsigned up_lanes = gemv_plan(L.expert_kind, L.gate_up, 2 * F, H, m.ffn_in);
    const unsigned down_lanes = gemv_plan(L.down_kind, L.down, H, F, m.act);
    auto gemv_rows_of = [&](int type, const uint8_t* const* w, size_t out_rows, size_t cols, const float* in, bool shared, float* out,
                            unsigned lanes) {
        const Matrix probe{nullptr, ink_row_bytes(type, cols), out_rows, cols, 0, 0, 0, type};
        const unsigned blocks = unsigned((gemv_waves(probe, lanes) + 7) / 8);
        ink_by_kind(type, [&](auto kind) {
            constexpr int K = decltype(kind)::value;
            if constexpr (K != 40)
                ink_experts_rows<K><<<dim3(blocks, unsigned(pairs)), 256, 0, d.stream>>>(w, out_rows, cols, probe.row_bytes, m.selected, m.used,
                                                                                         in, shared, out, lanes);
        });
    };
    ink_count<<<ink_blocks(pairs), 256, 0, d.stream>>>(m.selected, pairs, m.counts + slot.physical * m.experts);
    check(hipGetLastError());
    // (partial residency: the experts not on the device go to the CPU, beside the device's own, whose kernels give them zero rows. The
    // device's down rows carry their scale before the CPU's join them, so the CPU applies it too.)
    const bool partial = !L.on_device.empty(), down_scaled = true;
    const uint8_t* const* up_tab = L.gate_up_table;
    const uint8_t* const* down_tab = L.down_table;
    std::vector<float> cpu_out;
    std::vector<int32_t> cpu_pairs;
    if (partial && m.at) {
        // (a captured decode pass: a host node on the side stream, between copies through the pinned exchange)
        if (m.tasks.size() <= slot_index) m.tasks.resize(slot_index + 1);
        m.tasks[slot_index] = std::make_unique<InkHostTask>(InkHostTask{&m, slot.physical, down_scaled});
        check(hipEventRecord(m.fork, d.stream));
        check(hipStreamWaitEvent(m.side, m.fork, 0));
        check(hipMemcpyAsync(m.x_ids, m.selected, m.used * 4, hipMemcpyDeviceToHost, m.side));
        check(hipMemcpyAsync(m.x_in, m.ffn_in, H * 4, hipMemcpyDeviceToHost, m.side));
        check(cudaLaunchHostFunc(m.side, ink_cpu_decode, m.tasks[slot_index].get()));
        check(hipMemcpyAsync(m.cpu_rows, m.x_out, m.used * H * 4, hipMemcpyHostToDevice, m.side));
        check(hipEventRecord(m.joined, m.side));
    } else if (partial) {
        // (a prompt pass: the experts its pairs chose that are not on the device are copied to the staging area first (pageable copies
        // from host memory), and the layer's launches read tables pointing at them there, so every pair runs on the device)
        std::vector<int32_t> ids(pairs);
        download(d, ids.data(), m.selected, pairs * 4);
        std::vector<uint8_t> chosen(m.experts, 0);
        for (size_t pair = 0; pair < pairs; ++pair) chosen[size_t(ids[pair])] = 1;
        const size_t up_bytes = 2 * F * ink_row_bytes(L.expert_kind, H), down_bytes = H * ink_row_bytes(L.down_kind, F);
        std::vector<const uint8_t*> up_table = L.host_up_table, down_table = L.host_down_table;
        size_t staged = 0;
        for (size_t e = 0; e < m.experts; ++e) {
            if (L.on_device[e] || !chosen[e]) continue;
            uint8_t* up = m.stage_up + staged * up_bytes;
            uint8_t* down = m.stage_down + staged * down_bytes;
            upload(d, up, L.gate_up_host + e * up_bytes, up_bytes);
            upload(d, down, L.down_host + e * down_bytes, down_bytes);
            up_table[e] = up;
            down_table[e] = down;
            ++staged;
        }
        if (staged) {
            upload(d, m.pass_up, up_table.data(), m.experts * sizeof(void*));
            upload(d, m.pass_down, down_table.data(), m.experts * sizeof(void*));
            up_tab = m.pass_up;
            down_tab = m.pass_down;
        }
    }
    // (a batch's experts on the matrix cores, their inputs in FP16, the pairs in their experts' order until the down projection writes
    // each pair's row back: CUDA's kernel reads every type, RDNA4's NVFP4, Q8_0 and BF16)
    const auto wmma_kind = [](int kind) { return kind == 40 || kind == 8 || kind == 30; };
#if !defined(__HIPCC__)
    if (grouped && d.mma_f16) {
        const unsigned tiles = unsigned(pairs / 64 + m.experts);
        ink_tiles<<<1, 1, 0, d.stream>>>(m.starts, m.experts, m.tiles, m.tile_count);
        ink_gather_half<<<unsigned(pairs), 256, 0, d.stream>>>(m.ffn_in, m.order, pairs, m.used, true, H, m.half_in);
        auto mma = [&](int type, const uint8_t* const* w, size_t out_rows, size_t cols, const float* scale, const ink_half* in, bool unsorted,
                       float* out) {
            const size_t row_bytes = ink_row_bytes(type, cols);
            ink_by_kind(type, [&](auto kind) {
                ink_experts_mma<decltype(kind)::value><<<dim3(unsigned((out_rows + 127) / 128), tiles), 256, 0, d.stream>>>(
                    w, out_rows, cols, row_bytes, scale, m.tiles, m.tile_count, m.order, pairs, in, unsorted, out);
            });
        };
        mma(L.expert_kind, up_tab, 2 * F, H, L.gate_up_scale, m.half_in, false, m.gate_up);
        ink_situ_half<<<ink_blocks(pairs * F), 256, 0, d.stream>>>(m.gate_up, F, pairs, m.situ_beta, m.situ_linear_beta, m.half_act);
        mma(L.down_kind, down_tab, H, F, L.down_scale, m.half_act, true, m.expert_out);
        check(hipGetLastError());
    } else
#endif
    if (grouped && d.rdna4 && wmma_kind(L.expert_kind) && wmma_kind(L.down_kind) && L.on_device.empty()) {
        const unsigned tiles = unsigned(pairs / 64 + m.experts);
        ink_tiles<<<1, 1, 0, d.stream>>>(m.starts, m.experts, m.tiles, m.tile_count);
        ink_gather_half<<<unsigned(pairs), 256, 0, d.stream>>>(m.ffn_in, m.order, pairs, m.used, true, H, m.half_in);
        // (out_rows of the experts' matrices from row0 of each expert's expert_rows, rows row_bytes apart; into out's columns from
        // out_col0 of rows out_stride wide)
        auto wmma = [&](int kind, const uint8_t* w, size_t out_rows, size_t cols, size_t row_bytes, size_t expert_rows, size_t row0,
                        const float* scale, const ink_half* in, bool unsorted, float* out, size_t out_stride, size_t out_col0) {
            const dim3 grid(unsigned((out_rows + 127) / 128), tiles);
            if (cols % 64) throw std::runtime_error("Inkling: an expert matrix whose columns are not a multiple of 64");
            if (kind == 40)
                ink_experts_wmma<40><<<grid, 256, 0, d.stream>>>(w, out_rows, cols, scale, m.tiles, m.tile_count, m.order, pairs, in, unsorted, out,
                                                                 row_bytes, expert_rows, row0, out_stride, out_col0);
            else if (kind == 8)
                ink_experts_wmma<8><<<grid, 256, 0, d.stream>>>(w, out_rows, cols, scale, m.tiles, m.tile_count, m.order, pairs, in, unsorted, out,
                                                                row_bytes, expert_rows, row0, out_stride, out_col0);
            else
                ink_experts_wmma<30><<<grid, 256, 0, d.stream>>>(w, out_rows, cols, scale, m.tiles, m.tile_count, m.order, pairs, in, unsorted, out,
                                                                 row_bytes, expert_rows, row0, out_stride, out_col0);
        };
        const size_t FF = m.ffn_full, up_bytes = ink_row_bytes(L.expert_kind, H);
        // (gate and up: this part's rows of each half, side by side in the output)
        wmma(L.expert_kind, L.gate_up, F, H, up_bytes, 2 * FF, m.gate_row0, L.gate_up_scale, m.half_in, false, m.gate_up, 2 * F, 0);
        wmma(L.expert_kind, L.gate_up, F, H, up_bytes, 2 * FF, FF + m.gate_row0, L.gate_up_scale, m.half_in, false, m.gate_up, 2 * F, F);
        ink_situ_half<<<ink_blocks(pairs * F), 256, 0, d.stream>>>(m.gate_up, F, pairs, m.situ_beta, m.situ_linear_beta, m.half_act);
        wmma(L.down_kind, L.down, H, F, L.down_stride ? L.down_stride : ink_row_bytes(L.down_kind, F), H, 0, L.down_scale, m.half_act, true,
             m.expert_out, H, 0);
        check(hipGetLastError());
    } else {
    if (up_lanes) {
        gemv_rows_of(L.expert_kind, up_tab, 2 * F, H, m.ffn_in, true, m.gate_up, up_lanes);
        ink_situ<<<ink_blocks(pairs * F), 256, 0, d.stream>>>(m.gate_up, F, pairs, m.situ_beta, m.situ_linear_beta, m.act, L.gate_up_scale,
                                                              m.selected);
    } else if (!grouped) {
        // (a few rows: gate, up and SITU in one launch, a wave a column of the activation)
        const size_t row_bytes = ink_row_bytes(L.expert_kind, H);
        ink_by_kind(L.expert_kind, [&](auto kind) {
            ink_experts_situ<decltype(kind)::value><<<dim3(unsigned((F + 7) / 8), unsigned(pairs)), 256, 0, d.stream>>>(
                up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full,
                m.gate_row0);
        });
        check(hipGetLastError());
    } else {
        if (m.tps > 1) throw std::runtime_error("Inkling: a tensor-parallel part's batch experts need the RDNA4 kernels");
        experts(L.expert_kind, up_grid, up_tab, 2 * F, H, 0, L.gate_up_scale, m.ffn_in, true, m.gate_up);
        ink_situ<<<ink_blocks(pairs * F), 256, 0, d.stream>>>(m.gate_up, F, pairs, m.situ_beta, m.situ_linear_beta, m.act);
    }
    if (down_lanes) {
        gemv_rows_of(L.down_kind, down_tab, H, F, m.act, false, m.expert_out, down_lanes);
        if (L.down_scale) ink_scale_rows<<<dim3(ink_blocks(H), unsigned(pairs)), 256, 0, d.stream>>>(m.expert_out, L.down_scale, m.selected, pairs, H);
    } else {
        experts(L.down_kind, down_grid, down_tab, H, F, L.down_stride, L.down_scale, m.act, false, m.expert_out);
    }
    check(hipGetLastError());
    }
    // (the CPU's rows join the device's)
    if (partial && m.at) {
        check(hipStreamWaitEvent(d.stream, m.joined, 0));
        ink_add_rows<<<dim3(ink_blocks(H), unsigned(m.used)), 256, 0, d.stream>>>(m.cpu_rows, nullptr, m.used, H, m.expert_out);
        check(hipGetLastError());
    } else if (partial && !cpu_pairs.empty()) {
        ink_add_rows<<<dim3(ink_blocks(H), unsigned(cpu_pairs.size())), 256, 0, d.stream>>>(m.cpu_rows, m.cpu_pairs, cpu_pairs.size(), H,
                                                                                           m.expert_out);
        check(hipGetLastError());
    }
    if (few && m.tps > 1) {
        // (a tensor-parallel part: its experts' share combined, summed with its pair's, then the convolution into the residual)
        ink_combine_wide<<<dim3(unsigned((H + 255) / 256), unsigned(rows)), 256, 0, d.stream>>>(m.expert_out, m.weights, m.used, H, m.moe);
        ink_sum(d, m.moe, rows * H);
        ink_conv_residual<4><<<ink_blocks(H), 256, 0, d.stream>>>(m.moe, nullptr, nullptr, 0, rows, H, L.ffn_post_conv,
                                                                  slot.conv + conv_rows * (2 * KW + H), m.x, false);
        check(hipGetLastError());
    } else if (few) {
        ink_conv_residual<4><<<ink_blocks(H), 256, 0, d.stream>>>(nullptr, m.expert_out, m.weights, m.used, rows, H, L.ffn_post_conv,
                                                                  slot.conv + conv_rows * (2 * KW + H), m.x, false);
        check(hipGetLastError());
    } else {
        ink_combine<<<unsigned(rows), 256, 0, d.stream>>>(m.expert_out, m.weights, m.used, H, m.moe);
        check(hipGetLastError());
        if (m.tps > 1) ink_sum(d, m.moe, rows * H);
        ink_conv_batch(d, m.moe, m.x, rows, H, L.ffn_post_conv, m.conv, nullptr, 1, slot.conv + conv_rows * (2 * KW + H), true);
    }
}
inline size_t ink_pass(Device& d, InkEngine& m, size_t rows, size_t position, int set);
// This engine's part of a pass of `rows` tokens at `position` (a decode row's captured once, then replayed with its position on the
// device). Returns how many pool buffers the pass has taken.
inline size_t ink_part(Device& d, InkEngine& m, const uint32_t* tokens, size_t rows, size_t position, int set) {
    if (!rows || rows > m.max_rows || position + rows > m.context) throw std::runtime_error("Inkling pass out of range");
    if (m.step_begin == 0) upload(d, m.tokens, tokens, rows * 4);
    size_t taken = 0;
    if (rows == 1 && d.graph_capture) {
        const uint64_t at = position;
        upload(d, m.position, &at, 8);
        m.at = m.position;
        void* const dependencies[] = {&m};
        try {
            run_graph(d, "inkling decode", dependencies, 1, size_t(set) + 2 * ink_key_bucket(position),
                      [&]() { taken = ink_pass(d, m, 1, position, set); });
        } catch (...) { m.at = nullptr; throw; }
        m.at = nullptr;
    } else {
        taken = ink_pass(d, m, rows, position, set);
    }
    // (a replayed graph runs no host code: the count of the last pass that did, the same for every pass of this part)
    if (taken) m.sent_pool = taken;
    return m.sent_pool;
}
// A pass of `rows` tokens at `position` on one device: the logits of the last row (the unpadded vocabulary) into `logits` (host), or
// none (a prompt's earlier batch: nothing waits for the device).
inline void ink_forward(Device& d, InkEngine& m, const uint32_t* tokens, size_t rows, size_t position, float* logits) {
    ink_part(d, m, tokens, rows, position, 0);
    if (logits) download(d, logits, m.logits, m.vocab_unpadded * 4);
    if (!m.cpu_failure.empty()) {
        const std::string failure = m.cpu_failure;
        m.cpu_failure.clear();
        throw std::runtime_error("Inkling CPU experts: " + failure);
    }
}
// A decode row handed to the second device's memory from the first's kernels: x, then the taken pool buffers' rows (rows x hidden each,
// max_rows x hidden apart on both)
__global__ void ink_push(const float* x, const float* pool, size_t taken, size_t count, size_t stride, float* peer_x, float* peer_pool) {
    const size_t which = blockIdx.y;
    const float* from = which == 0 ? x : pool + (which - 1) * stride;
    float* to = which == 0 ? peer_x : peer_pool + (which - 1) * stride;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) to[i] = from[i];
    (void)taken;
}
// A pass on two devices: `a` runs the first steps, hands x and the block buffers it has taken to `b` (into the set `b` takes next,
// once `b` is done with that set's last batch), and `b` runs the rest. A prompt's batches overlap: `a` reads batch n + 1 while `b`
// reads batch n.
inline void ink_forward_pair(Device& da, InkEngine& a, Device& db, InkEngine& b, const uint32_t* tokens, size_t rows, size_t position,
                             float* logits) {
    if (a.step_begin != 0 || a.step_end != b.step_begin || b.step_end < ink_steps(b) || a.hidden != b.hidden || rows > b.max_rows ||
        a.max_rows != b.max_rows)
        throw std::runtime_error("Inkling: the two parts do not fit together");
    const size_t H = a.hidden, bytes = rows * H * 4;
    if (rows == 1 && da.graph_capture && db.graph_capture && a.peer_direct) {
        // (a decode row: a's captured part ends by writing x and its blocks into b's memory and raising b's flag; b's captured part
        // starts by waiting for it. No host wait between them; set 0, as the host waits for each token's logits.)
        check(hipSetDevice(da.ordinal));
        upload(da, a.tokens, tokens, 4);
        const uint64_t at = position;
        upload(da, a.position, &at, 8);
        a.at = a.position;
        void* const deps_a[] = {&a, &b};
        try {
            run_graph(da, "inkling decode first", deps_a, 2, ink_key_bucket(position), [&]() {
                const size_t taken = ink_pass(da, a, 1, position, 0);
                a.sent_pool = taken;
                ink_push<<<dim3(unsigned((H + 255) / 256), unsigned(taken + 1)), 256, 0, da.stream>>>(
                    a.x, a.pools[0][0], taken, H, a.max_rows * H, b.x, b.pools[0][0]);
                peer_signal<<<1, 32, 0, da.stream>>>(a.link, b.link + 3);
                check(hipGetLastError());
            });
        } catch (...) { a.at = nullptr; throw; }
        a.at = nullptr;
        check(hipSetDevice(db.ordinal));
        upload(db, b.position, &at, 8);
        b.at = b.position;
        void* const deps_b[] = {&b};
        try {
            run_graph(db, "inkling decode second", deps_b, 1, ink_key_bucket(position), [&]() {
                peer_wait<<<1, 32, 0, db.stream>>>(b.link, b.link + 3, db.await_timeout);
                check(hipGetLastError());
                ink_pass(db, b, 1, position, 0);
            });
        } catch (...) { b.at = nullptr; check(hipSetDevice(da.ordinal)); throw; }
        b.at = nullptr;
        if (logits) download(db, logits, b.logits, b.vocab_unpadded * 4);
        check(hipSetDevice(da.ordinal));
        return;
    }
    const int set = b.next_set;
    b.next_set ^= 1;
    check(hipSetDevice(da.ordinal));
    const size_t taken = ink_part(da, a, tokens, rows, position, 0);
    // (the handover: on a's stream, once b is done with the set)
    check(hipStreamWaitEvent(da.stream, b.set_free[set], 0));
    check(hipMemcpyPeerAsync(b.staged_x[set], db.ordinal, a.x, da.ordinal, bytes, da.stream));
    // (the taken buffers' rows in one strided copy: the sets' buffers lie max_rows x hidden apart on both devices)
    if (taken)
        check(hipMemcpy2DAsync(b.pools[set][0], b.max_rows * H * 4, a.pools[0][0], a.max_rows * H * 4, bytes, taken, hipMemcpyDeviceToDevice,
                               da.stream));
    check(hipEventRecord(a.sent, da.stream));
    check(hipSetDevice(db.ordinal));
    check(hipStreamWaitEvent(db.stream, a.sent, 0));
    check(hipMemcpyAsync(b.x, b.staged_x[set], bytes, hipMemcpyDeviceToDevice, db.stream));
    ink_part(db, b, tokens, rows, position, set);
    check(hipEventRecord(b.set_free[set], db.stream));
    if (logits) download(db, logits, b.logits, b.vocab_unpadded * 4);
    check(hipSetDevice(da.ordinal));
}
// This engine's part of a pass (its steps [step_begin, step_end)) with block buffers from pool set `set`: the steps before the part
// only planned, their buffers taken and their blocks noted as the device before did, so the buffers it handed on are where this
// part looks for them. The embedding on the first part, the logits on the last. Returns how many pool buffers the pass has taken.
inline size_t ink_pass(Device& d, InkEngine& m, size_t rows, size_t position, int set = 0) {
    const size_t H = m.hidden, total = ink_steps(m);
    const size_t first = m.step_begin, last = std::min(m.step_end, total);
    auto live = [&](size_t step) { return step >= first && step < last; };
    if (first == 0) {
        const uint32_t* device_tokens = m.tokens;
        const size_t embed_row = ink_row_bytes(m.embed.kind, m.embed.cols);
        ink_by_kind(m.embed.kind, [&](auto kind) {
            ink_embed<decltype(kind)::value><<<unsigned(rows), 256, 0, d.stream>>>(m.embed.data, embed_row, device_tokens, H, m.x);
        });
        check(hipGetLastError());
        ink_norm(d, m.x, H, m.embed_norm, m.eps, m.x, H, rows, H);
    }
    ink_taus<<<ink_blocks(rows), 256, 0, d.stream>>>(m.taus, rows, position, m.at, m.log_floor, m.log_alpha);
    check(hipGetLastError());
    // block output buffers: a pool reused pass by pass
    const std::vector<float*>& pool = m.pools[set];
    size_t next = 0;
    auto take = [&]() { if (next >= pool.size()) throw std::runtime_error("Inkling: block pool exhausted"); return pool[next++]; };
    std::vector<float*> blocks;
    // (a step before this part: its block noted, nothing run)
    auto layer = [&](size_t step, size_t ip, const float* messages) {
        if (live(step)) ink_layer(d, m, ink_step_slot(m, step), ip, rows, position, blocks, messages, take);
        else if (ip % m.block == 0) blocks.push_back(take());
    };
    const size_t start = m.loop_start, end = m.loop_end;
    size_t step = 0;
    for (size_t il = 0; il < start; ++il, ++step) layer(step, il, nullptr);
    // every pass of the loop starts from the prelude's output
    float* prelude = take();
    if (live(step)) check(hipMemcpyAsync(prelude, m.x, rows * H * 4, hipMemcpyDeviceToDevice, d.stream));
    const std::vector<float*> prelude_blocks = blocks;
    float* bank_out = take();
    for (size_t pass = 0; pass < m.passes && step < last; ++pass) {
        std::vector<float*> bank;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            if (live(step)) {
                check(hipMemcpyAsync(bank_out, m.x, rows * H * 4, hipMemcpyDeviceToDevice, d.stream));
                check(hipMemcpyAsync(m.x, prelude, rows * H * 4, hipMemcpyDeviceToDevice, d.stream));
            }
            blocks = prelude_blocks;
        }
        // (the bank's blocks are this pass's inputs: the pool's next ones are taken after them)
        for (size_t ip = start; ip < end && step < last; ++ip, ++step) {
            if (pass == 0) {
                layer(step, ip, nullptr);
            } else {
                if (live(step)) {
                    if (rows == 1) {
                        float* outs[4] = {m.messages, m.messages + H, m.messages + 2 * H, m.messages + 3 * H};
                        ink_mix_decode(d, m, bank, bank_out, m.layer[ip].msg_query, 4, outs, nullptr, false);
                    } else {
                        ink_mix_rows(d, m, bank, bank_out, m.layer[ip].msg_query, 4, rows, m.messages);
                    }
                }
                layer(step, ip, m.messages);
            }
        }
        // (a pass's blocks stay where they are; the bank keeps the latest pass's)
    }
    for (size_t il = end; il < m.layers && step < last; ++il, ++step) layer(step, il, nullptr);
    if (last < total) return next;
    // the output: the mix of the blocks and the last row, normed, the head, the soft cap
    ink_mix_rows(d, m, blocks, m.x, m.output_res_query, 1, rows, m.ffn_in);
    const float* last_row = m.ffn_in + (rows - 1) * H;
    ink_norm(d, last_row, H, m.output_norm, m.eps, m.moe, H, 1, H);
    ink_linear(d, m.head, m.moe, H, m.logits, m.vocab, 1);
    ink_softcap<<<ink_blocks(m.vocab), 256, 0, d.stream>>>(m.logits, m.vocab, m.softcap);
    check(hipGetLastError());
    return next;
}

} // namespace sdgpu

extern "C" {

// An engine for the layer slots [step_begin, step_end) of a pass in their order of execution (0 and UINT64_MAX: all of them): their
// state on this device and the pass buffers; the weights the model gives for the slots' layers.
int sd_ink_create_tp(void* handle, const sd_ink_model* model, uint64_t context, uint64_t max_rows, uint64_t step_begin, uint64_t step_end,
                     uint64_t tp, uint64_t tps, void** engine);
int sd_ink_create_part(void* handle, const sd_ink_model* model, uint64_t context, uint64_t max_rows, uint64_t step_begin, uint64_t step_end,
                       void** engine) {
    return sd_ink_create_tp(handle, model, context, max_rows, step_begin, step_end, 0, 1, engine);
}
// An engine for the tensor-parallel part `tp` of `tps` (1 or 2): its share of the attention's heads (their projections' rows, the
// output projection's columns), of each expert's rows (gate and up) and columns (down), and of the vocabulary; the rest whole. The
// model's matrices are this device's copies of the whole ones.
int sd_ink_create_tp(void* handle, const sd_ink_model* model, uint64_t context, uint64_t max_rows, uint64_t step_begin, uint64_t step_end,
                     uint64_t tp, uint64_t tps, void** engine) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!model || !engine || !context || !max_rows || model->layers == 0 || model->head_dim == 0 || model->conv < 2 || model->conv > 16 ||
            model->experts > 256 || model->ffn % 64 || model->hidden % 64 || model->loop_end > model->layers || model->loop_start >= model->loop_end)
            throw std::runtime_error("invalid Inkling model");
        auto m = std::make_unique<InkEngine>();
        auto matrix = [](const sd_ink_matrix& x) { return InkMatrix{static_cast<const uint8_t*>(x.data), size_t(x.rows), size_t(x.cols), int(x.kind)}; };
        m->hidden = model->hidden; m->heads = model->heads; m->kv_heads = model->kv_heads; m->head_dim = model->head_dim; m->rel = model->rel;
        m->rel_extent = model->rel_extent; m->window = model->window; m->conv = model->conv; m->block = model->block; m->experts = model->experts;
        m->used = model->used; m->ffn = model->ffn; m->vocab = model->vocab; m->vocab_unpadded = model->vocab_unpadded;
        m->loop_start = model->loop_start; m->loop_end = model->loop_end; m->passes = model->passes; m->rank = model->rank; m->layers = model->layers;
        m->log_floor = double(model->log_floor); m->eps = model->eps; m->qk_clip = model->qk_clip; m->rel_clip = model->rel_clip;
        m->log_alpha = model->log_alpha; m->situ_beta = model->situ_beta; m->situ_linear_beta = model->situ_linear_beta;
        m->expert_scale = model->expert_scale; m->softcap = model->softcap;
        m->embed = matrix(model->embed); m->head = matrix(model->head);
        if (!ink_reads(m->embed.kind)) throw std::runtime_error("Inkling: an embedding table of GGML type " + std::to_string(m->embed.kind) + " is not read");
        m->embed_norm = model->embed_norm; m->output_norm = model->output_norm; m->output_res_query = model->output_res_query;
        for (size_t i = 0; i < m->layers; ++i) {
            const sd_ink_layer& s = model->layer[i];
            InkLayer L{};
            L.q = matrix(s.q); L.k = matrix(s.k); L.v = matrix(s.v); L.gate = matrix(s.gate); L.out = matrix(s.out); L.rel = matrix(s.rel);
            L.sink = matrix(s.sink); L.k_dyn = matrix(s.k_dyn); L.v_dyn = matrix(s.v_dyn); L.router = matrix(s.router);
            L.attn_norm = s.attn_norm; L.q_norm = s.q_norm; L.k_norm = s.k_norm; L.v_norm = s.v_norm; L.q_clip = s.q_clip; L.rel_clip = s.rel_clip;
            L.rel_bias = s.rel_bias; L.k_conv = s.k_conv; L.v_conv = s.v_conv; L.attn_post_conv = s.attn_post_conv; L.ffn_post_conv = s.ffn_post_conv;
            L.attn_res_query = s.attn_res_query; L.attn_res_queries = size_t(s.attn_res_queries); L.ffn_res_query = s.ffn_res_query;
            L.ffn_norm = s.ffn_norm; L.probs_bias = s.probs_bias;
            L.gate_up = static_cast<const uint8_t*>(s.gate_up); L.down = static_cast<const uint8_t*>(s.down);
            L.gate_up_scale = s.gate_up_scale; L.down_scale = s.down_scale; L.expert_kind = int(s.expert_kind); L.down_kind = int(s.down_kind);
            L.swa = s.swa != 0;
            L.msg_query = s.msg_query;
            for (const int kind : {L.expert_kind, L.down_kind})
                if (!ink_reads(kind)) throw std::runtime_error("Inkling layer " + std::to_string(i) + ": experts of GGML type " + std::to_string(kind) + " are not read");
            for (int c = 0; c < 4; ++c) { L.ctrl_down[c] = matrix(s.ctrl_down[c]); L.ctrl_gain[c] = matrix(s.ctrl_gain[c]); L.ctrl_forget[c] = matrix(s.ctrl_forget[c]); }
            // (every weight the layer reads is there)
            const bool looped = i >= m->loop_start && i < m->loop_end;
            const std::pair<const void*, const char*> needed[] = {
                {L.q.data, "attn_q"}, {L.k.data, "attn_k"}, {L.v.data, "attn_v"}, {L.gate.data, "attn_gate"}, {L.out.data, "attn_output"},
                {L.rel.data, "attn_rel"}, {L.sink.data, "attn_sink_proj"}, {L.router.data, "ffn_gate_inp"}, {L.q_clip, "attn_q_clip"},
                {L.rel_clip, "attn_rel_clip"}, {L.rel_bias, "attn_rel_bias"}, {L.k_conv, "attn_k_conv"}, {L.v_conv, "attn_v_conv"},
                {L.attn_post_conv, "attn_post_conv"}, {L.ffn_post_conv, "ffn_post_conv"}, {L.ffn_res_query, "ffn_res_query"},
                {L.ffn_norm, "ffn_norm"}, {L.gate_up ? static_cast<const void*>(L.gate_up) : static_cast<const void*>(s.gate_up_experts), "ffn_gate_up_exps"},
                {L.down ? static_cast<const void*>(L.down) : static_cast<const void*>(s.down_experts), "ffn_down_exps"}, {L.expert_kind == 40 ? static_cast<const void*>(L.gate_up_scale) : L.q.data, "ffn_gate_up_exps.scale"},
                {L.down_kind == 40 ? static_cast<const void*>(L.down_scale) : L.q.data, "ffn_down_exps.scale"},
                {L.swa ? L.attn_norm : L.q_norm, "attn_norm / attn_q_inp_norm"}, {L.swa ? L.attn_norm : L.k_norm, "attn_k_inp_norm"},
                {L.swa ? L.attn_norm : L.v_norm, "attn_v_inp_norm"}, {L.swa ? L.q.data : L.k_dyn.data, "attn_k_conv_proj"},
                {L.swa ? L.q.data : L.v_dyn.data, "attn_v_conv_proj"}, {i == 0 ? static_cast<const void*>(L.q.data) : L.attn_res_query, "attn_res_query"},
                {looped ? static_cast<const void*>(L.msg_query) : L.q.data, "loop_msg_query"},
                {looped ? L.ctrl_down[3].data : L.q.data, "loop_ffn_ctrl_down"}, {looped ? L.ctrl_gain[3].data : L.q.data, "loop_ffn_ctrl_gain"},
                {looped ? L.ctrl_forget[3].data : L.q.data, "loop_ffn_ctrl_forget"},
            };
            for (const auto& [pointer, name] : needed)
                if (!pointer) throw std::runtime_error("Inkling layer " + std::to_string(i) + " has no " + name);
            m->layer.push_back(L);
        }
        m->ffn_full = m->ffn;
        if (tps > 1) {
            // (this part's share: whole heads, whole 64-value blocks of the experts' columns, whole vocabulary rows)
            const size_t NH = m->heads, NKV = m->kv_heads, D = m->head_dim, F = m->ffn, V = m->vocab, C = m->conv;
            if (tps != 2 || tp >= tps || NH % tps || NKV % tps || (NH / tps) % (NH / NKV) || F % (64 * tps) || V % tps || (NH / tps) * D % 64)
                throw std::runtime_error("Inkling: a model this tensor-parallel split does not fit");
            const size_t nh = NH / tps, nkv = NKV / tps, f = F / tps, v = V / tps;
            auto rows = [](InkMatrix& x, size_t first, size_t count) {
                if (!x.data) return;
                x.data += first * matrix_row_bytes(x.kind, x.cols);
                x.rows = count;
            };
            for (auto& L : m->layer) {
                rows(L.q, tp * nh * D, nh * D); rows(L.gate, tp * nh * D, nh * D);
                rows(L.k, tp * nkv * D, nkv * D); rows(L.v, tp * nkv * D, nkv * D);
                rows(L.rel, tp * nh * m->rel, nh * m->rel); rows(L.sink, tp * nh, nh);
                rows(L.k_dyn, tp * nkv * C, nkv * C); rows(L.v_dyn, tp * nkv * C, nkv * C);
                L.out.stride = matrix_row_bytes(L.out.kind, L.out.cols);
                L.out.data += matrix_row_bytes(L.out.kind, tp * nh * D);
                L.out.cols = nh * D;
                L.q_clip += tp * nh * D; L.rel_clip += tp * nh * m->rel;
                L.k_conv += tp * nkv * D * C; L.v_conv += tp * nkv * D * C;
                L.down_stride = ink_row_bytes(L.down_kind, F);
                L.down += ink_row_bytes(L.down_kind, tp * f);
            }
            rows(m->head, tp * v, v);
            m->heads = nh; m->kv_heads = nkv; m->ffn = f; m->gate_row0 = tp * f;
            m->vocab_first = tp * v;
            m->vocab_unpadded = m->vocab_unpadded > tp * v ? std::min(v, size_t(m->vocab_unpadded) - tp * v) : 0;
            m->vocab = v;
            m->tp = size_t(tp); m->tps = size_t(tps);
        }
        m->context = size_t(context); m->max_rows = size_t(max_rows);
        const size_t H = m->hidden, KW = m->kv_heads * m->head_dim, QW = m->heads * m->head_dim, R = m->max_rows;
        m->channels = 2 * KW + 2 * H;
        auto buffer = [&](size_t floats) { float* p = static_cast<float*>(allocate(d, floats * 4)); check(hipMemsetAsync(p, 0, floats * 4, d.stream)); return p; };
        if (m->tps > 1) {
            // (a part's columns of the output projection and of the experts' down, laid out row after row here: read as half of each row
            // of the whole, they ran at half the bandwidth)
            auto relay = [&](const uint8_t* from, size_t rows, size_t bytes, size_t stride) {
                uint8_t* to = static_cast<uint8_t*>(allocate(d, rows * bytes));
                check(hipMemcpy2DAsync(to, bytes, from, stride, bytes, rows, hipMemcpyDeviceToDevice, d.stream));
                return to;
            };
            for (auto& L : m->layer) {
                const size_t out_bytes = matrix_row_bytes(L.out.kind, L.out.cols);
                L.out.data = relay(L.out.data, L.out.rows, out_bytes, L.out.stride);
                L.out.stride = 0;
                const size_t down_bytes = ink_row_bytes(L.down_kind, m->ffn);
                L.down = relay(L.down, m->experts * m->hidden, down_bytes, L.down_stride);
                L.down_stride = 0;
            }
        }
        // (each expert's matrices on the device, as the layer's kernels read them: from the given pointers (partial residency), else
        // expert e at e times a matrix's bytes from the tensor's start, after a tensor-parallel part's own layout)
        for (size_t i = 0; i < m->layer.size(); ++i) {
            InkLayer& L = m->layer[i];
            const sd_ink_layer& s = model->layer[i];
            // (partial residency: the given matrices, null for an expert the CPU computes)
            auto table = [&](const uint8_t* base, const void* const* given, size_t bytes) {
                std::vector<const uint8_t*> host(m->experts, nullptr);
                if (given) for (size_t e = 0; e < m->experts; ++e) host[e] = static_cast<const uint8_t*>(given[e]);
                else if (base) for (size_t e = 0; e < m->experts; ++e) host[e] = base + e * bytes;
                auto* device = static_cast<const uint8_t**>(allocate(d, host.size() * sizeof(void*)));
                upload(d, device, host.data(), host.size() * sizeof(void*));
                return std::make_pair(static_cast<const uint8_t* const*>(device), host);
            };
            std::tie(L.gate_up_table, L.host_up_table) = table(L.gate_up, s.gate_up_experts, 2 * m->ffn_full * ink_row_bytes(L.expert_kind, m->hidden));
            std::tie(L.down_table, L.host_down_table) = table(L.down, s.down_experts, m->hidden * ink_row_bytes(L.down_kind, m->ffn));
            if (s.gate_up_experts || s.down_experts) {
                if (!s.gate_up_experts || !s.down_experts || !s.gate_up_host || !s.down_host)
                    throw std::runtime_error("Inkling layer " + std::to_string(i) + ": a partially resident layer needs both tables and both host tensors");
                if (m->tps > 1) throw std::runtime_error("Inkling: a tensor-parallel part keeps every expert on its device");
                L.gate_up_host = static_cast<const uint8_t*>(s.gate_up_host); L.down_host = static_cast<const uint8_t*>(s.down_host);
                L.gate_up_scale_host = s.gate_up_scale_host; L.down_scale_host = s.down_scale_host;
                L.on_device.resize(m->experts);
                for (size_t e = 0; e < m->experts; ++e) {
                    if (!s.gate_up_experts[e] != !s.down_experts[e])
                        throw std::runtime_error("Inkling layer " + std::to_string(i) + ": an expert's two matrices are on the device or off it together");
                    L.on_device[e] = s.gate_up_experts[e] != nullptr;
                }
            }
        }
        const size_t slots = m->layers + (m->passes - 1) * (m->loop_end - m->loop_start);
        if (step_begin >= std::min<uint64_t>(step_end, slots)) throw std::runtime_error("Inkling: an empty part of the pass");
        m->step_begin = size_t(step_begin);
        m->step_end = size_t(std::min<uint64_t>(step_end, slots));
        // (the slots of this part's steps hold state here)
        std::vector<bool> mine(slots, false);
        for (size_t step = m->step_begin; step < m->step_end; ++step) mine[ink_step_slot(*m, step)] = true;
        for (size_t s = 0; s < slots; ++s) {
            const size_t physical = s < m->layers ? s : m->loop_start + (s - m->layers) % (m->loop_end - m->loop_start);
            if (!mine[s]) { m->slots.push_back(InkSlot{nullptr, nullptr, nullptr, physical, 0}); continue; }
            // (a sliding-window layer's ring holds the window before a batch and the batch)
            const size_t capacity = m->layer[physical].swa ? std::min(m->context, m->window + m->max_rows) : m->context;
            m->slots.push_back(InkSlot{reinterpret_cast<ink_half*>(buffer(capacity * KW / 2 + 1)), reinterpret_cast<ink_half*>(buffer(capacity * KW / 2 + 1)),
                                       buffer((m->conv - 1) * m->channels), physical, capacity});
        }
        m->x = buffer(R * H);
        m->normed_base = buffer(3 * R * H);
        for (int j = 0; j < 3; ++j) { m->inputs[j] = buffer(R * H); m->normed[j] = m->normed_base + j * R * H; }
        // (the attention's projections in one region, so a decode pass reads them in one GEMV launch)
        const size_t projected = R * (2 * QW + 2 * KW + m->heads * m->rel + m->heads + 2 * m->kv_heads * m->conv);
        m->q = m->projected = buffer(projected);
        m->k = m->q + R * QW; m->v = m->k + R * KW; m->r = m->v + R * KW; m->sinks = m->r + R * m->heads * m->rel;
        m->gate = m->sinks + R * m->heads; m->dyn_k = m->gate + R * QW; m->dyn_v = m->dyn_k + R * m->kv_heads * m->conv;
        m->attn = buffer(R * QW);
        // (m->o also holds the batch path's K and V convolution outputs)
        m->o = buffer(R * std::max(H, 2 * KW)); m->mixed = buffer(R * 3 * H); m->ffn_in = buffer(R * H); m->router_logits = buffer(R * m->experts);
        m->weights = buffer(R * m->used); m->gate_up = buffer(R * m->used * 2 * m->ffn); m->act = buffer(R * m->used * m->ffn);
        m->expert_out = buffer(R * m->used * H);
        m->moe = buffer(R * H); m->messages = buffer(R * 4 * H); m->ctrl_in = buffer(3 * R * 2 * H); m->ctrl_low = buffer(std::max<size_t>(3 * R * m->rank, 64));
        m->ctrl_gain = buffer(6 * R * H); m->ctrl_forget = m->ctrl_gain + 3 * R * H; m->taus = buffer(R); m->logits = buffer(m->vocab);
        m->selected = reinterpret_cast<int32_t*>(buffer(std::max(R * m->used, R)));
        m->starts = reinterpret_cast<int32_t*>(buffer(m->experts + 1));
        m->order = reinterpret_cast<int32_t*>(buffer(R * m->used));
        m->tile_count = reinterpret_cast<int32_t*>(buffer(1));
        m->mix_scores = buffer(R * 4 * 32);
        {
            const size_t split_max = std::max<size_t>(m->splits, (m->window + 127) / 128);
            m->part_ml = buffer(m->split_rows * m->heads * split_max * 2);
            m->part_o = buffer(m->split_rows * m->heads * split_max * m->head_dim);
        }
        m->tokens = reinterpret_cast<uint32_t*>(buffer(R));
        m->position = reinterpret_cast<uint64_t*>(buffer(2));
        m->tiles = reinterpret_cast<InkTile*>(buffer((R * m->used / 16 + m->experts + 1) * 3));
        // (the experts' inputs, R x used rows of hidden, and a batch's dense inputs, R rows of the widest projection input)
        m->half_in_count = R * std::max({m->used * H, QW, 2 * H, H});
        m->half_in = reinterpret_cast<ink_half*>(buffer(m->half_in_count / 2 + 1));
        m->half_act = reinterpret_cast<ink_half*>(buffer(R * m->used * m->ffn / 2 + 1));
        // (a set's buffers one after another: a handover is one strided copy. The second set, and the rows handed over, only on the
        // second part of a layer-split pair: anywhere else set 1 is set 0)
        const bool receives = m->step_begin > 0;
        for (int set = 0; set < 2; ++set) {
            if (set == 1 && !receives) { m->pools[1] = m->pools[0]; break; }
            float* base = buffer(12 * R * H);
            for (int i = 0; i < 12; ++i) m->pools[set].push_back(base + i * R * H);
        }
        m->counts = reinterpret_cast<uint32_t*>(buffer(m->layers * m->experts));
        // (partial residency: the CPU's threads, the side stream and its events, the pinned exchange, the device's copy of the CPU's rows)
        bool partial = false;
        for (const auto& layer : m->layer) partial = partial || !layer.on_device.empty();
        if (partial) {
            m->cpu = std::make_shared<InkCpu>(std::max<size_t>(2, std::thread::hardware_concurrency() / 2) - 1);
            check(hipStreamCreateWithFlags(&m->side, hipStreamNonBlocking));
            check(hipEventCreateWithFlags(&m->fork, hipEventDisableTiming));
            check(hipEventCreateWithFlags(&m->joined, hipEventDisableTiming));
            check(hipHostMalloc(reinterpret_cast<void**>(&m->x_ids), m->used * 4, hipHostMallocDefault));
            check(hipHostMalloc(reinterpret_cast<void**>(&m->x_in), H * 4, hipHostMallocDefault));
            check(hipHostMalloc(reinterpret_cast<void**>(&m->x_out), m->used * H * 4, hipHostMallocDefault));
            m->cpu_rows = buffer(R * m->used * H);
            m->cpu_pairs = reinterpret_cast<int32_t*>(buffer(R * m->used));
            // (a prompt pass's staging: room for the most experts any layer keeps off the device)
            size_t up_stage = 0, down_stage = 0;
            for (const auto& layer : m->layer) {
                if (layer.on_device.empty()) continue;
                const size_t missing = size_t(std::count(layer.on_device.begin(), layer.on_device.end(), uint8_t(0)));
                up_stage = std::max(up_stage, missing * 2 * m->ffn * ink_row_bytes(layer.expert_kind, H));
                down_stage = std::max(down_stage, missing * H * ink_row_bytes(layer.down_kind, m->ffn));
            }
            m->stage_up = static_cast<uint8_t*>(allocate(d, std::max<size_t>(up_stage, 256)));
            m->stage_down = static_cast<uint8_t*>(allocate(d, std::max<size_t>(down_stage, 256)));
            m->pass_up = static_cast<const uint8_t**>(allocate(d, m->experts * sizeof(void*)));
            m->pass_down = static_cast<const uint8_t**>(allocate(d, m->experts * sizeof(void*)));
        }
        for (int set = 0; set < 2; ++set) {
            m->staged_x[set] = receives ? buffer(R * H) : nullptr;
            check(hipEventCreateWithFlags(&m->set_free[set], hipEventDisableTiming));
            check(hipEventRecord(m->set_free[set], d.stream));
        }
        check(hipEventCreateWithFlags(&m->sent, hipEventDisableTiming));
        m->link = reinterpret_cast<uint32_t*>(buffer(4));
        m->route_done = reinterpret_cast<uint32_t*>(buffer(1));
        check(hipStreamSynchronize(d.stream));
        *engine = m.release();
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_create(void* handle, const sd_ink_model* model, uint64_t context, uint64_t max_rows, void** engine) {
    return sd_ink_create_part(handle, model, context, max_rows, 0, UINT64_MAX, engine);
}

// A pass on one device; `logits` may be null (a prompt's earlier batch: nothing waits for the device)
int sd_ink_forward(void* handle, void* engine, const uint32_t* tokens, uint64_t rows, uint64_t position, float* logits) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine || !tokens) throw std::runtime_error("invalid Inkling pass");
        auto& m = *static_cast<InkEngine*>(engine);
        if (m.step_begin != 0 || m.step_end < ink_steps(m)) throw std::runtime_error("Inkling: a part of the pass needs its pair");
        ink_forward(d, m, tokens, size_t(rows), size_t(position), logits);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// A pass on two devices: engine `first` (the pass's first steps, on device `handle_first`) then engine `second` (the rest); `logits`
// may be null. The two engines' devices may read each other's memory (asked for here once).
int sd_ink_forward_pair(void* handle_first, void* first, void* handle_second, void* second, const uint32_t* tokens, uint64_t rows,
                        uint64_t position, float* logits) {
    using namespace sdgpu;
    try {
        Device& db = device(handle_second);
        Device& da = device(handle_first);
        if (!first || !second || !tokens || &da == &db) throw std::runtime_error("invalid Inkling pass on two devices");
        static bool peers = false;
        if (!peers) {
            int can = 0;
            check(hipDeviceCanAccessPeer(&can, da.ordinal, db.ordinal));
            if (can) {
                const hipError_t ab = hipDeviceEnablePeerAccess(db.ordinal, 0);
                if (ab != hipSuccess && ab != hipErrorPeerAccessAlreadyEnabled) check(ab);
                check(hipSetDevice(db.ordinal));
                const hipError_t ba = hipDeviceEnablePeerAccess(da.ordinal, 0);
                if (ba != hipSuccess && ba != hipErrorPeerAccessAlreadyEnabled) check(ba);
                check(hipSetDevice(da.ordinal));
                (void)hipGetLastError();
            }
            peers = true;
        }
        static bool direct = false;
        if (!direct) {
            int can_ab = 0, can_ba = 0;
            check(hipDeviceCanAccessPeer(&can_ab, da.ordinal, db.ordinal));
            check(hipDeviceCanAccessPeer(&can_ba, db.ordinal, da.ordinal));
            direct = can_ab && can_ba;
        }
        static_cast<InkEngine*>(first)->peer_direct = direct;
        ink_forward_pair(da, *static_cast<InkEngine*>(first), db, *static_cast<InkEngine*>(second), tokens, size_t(rows), size_t(position),
                         logits);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Two tensor-parallel parts' sums linked (their devices' sum links, rows x hidden floats at most)
int sd_ink_link_tp(void* handle_first, void* first, void* handle_second, void* second) {
    using namespace sdgpu;
    try {
        auto& a = *static_cast<InkEngine*>(first);
        auto& b = *static_cast<InkEngine*>(second);
        if (a.tps != 2 || b.tps != 2 || a.tp != 0 || b.tp != 1 || a.max_rows != b.max_rows) throw std::runtime_error("invalid Inkling parts to link");
        if (sd_link_sums(handle_first, handle_second, uint64_t(a.max_rows * a.hidden)) != 0) return -1;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// A pass on two tensor-parallel parts: each device runs its share of every layer slot (the second's queued from a thread of its own,
// as the parts wait for each other's sums); the logits of both halves of the vocabulary, or none
int sd_ink_forward_tp(void* handle_first, void* first, void* handle_second, void* second, const uint32_t* tokens, uint64_t rows,
                      uint64_t position, float* logits) {
    using namespace sdgpu;
    try {
        Device& da = device(handle_first);
        Device& db = device(handle_second);
        auto& a = *static_cast<InkEngine*>(first);
        auto& b = *static_cast<InkEngine*>(second);
        if (!tokens || a.tps != 2 || b.tps != 2 || a.tp != 0 || b.tp != 1) throw std::runtime_error("invalid Inkling tensor-parallel pass");
        std::string error;
        std::thread second_part([&]() {
            try {
                check(hipSetDevice(db.ordinal));
                ink_part(db, b, tokens, size_t(rows), size_t(position), 0);
                if (logits && b.vocab_unpadded) download(db, logits + b.vocab_first, b.logits, b.vocab_unpadded * 4);
            } catch (const std::exception& e) { error = e.what(); }
        });
        try {
            check(hipSetDevice(da.ordinal));
            ink_part(da, a, tokens, size_t(rows), size_t(position), 0);
            if (logits) download(da, logits + a.vocab_first, a.logits, a.vocab_unpadded * 4);
        } catch (...) { second_part.join(); throw; }
        second_part.join();
        if (!error.empty()) throw std::runtime_error(error);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Forget the sequence: the convolutions' history zeroed (the K/V rows past a position are never read before they are written).
// Each layer's experts' choices since the engine was made, layers x experts, into `out`
int sd_ink_counts(void* handle, void* engine, uint32_t* out) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        auto& m = *static_cast<InkEngine*>(engine);
        download(d, out, m.counts, m.layers * m.experts * 4);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_ink_reset(void* handle, void* engine) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        auto& m = *static_cast<InkEngine*>(engine);
        for (const auto& slot : m.slots)
            if (slot.conv) check(hipMemsetAsync(slot.conv, 0, (m.conv - 1) * m.channels * 4, d.stream));
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_destroy(void* handle, void* engine) {
    using namespace sdgpu;
    try {
        (void)handle;
        delete static_cast<InkEngine*>(engine);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"
