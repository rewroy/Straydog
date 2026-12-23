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

extern "C" {
void* sd_ink_cpu_create(uint64_t threads);
void sd_ink_cpu_destroy(void* handle);
int sd_ink_cpu_layer(void* handle, int up_kind, int down_kind, const uint8_t* gate_up_host, const uint8_t* down_host,
                     const float* gate_up_scale, const float* down_scale, uint64_t hidden, uint64_t ffn,
                     uint64_t up_row_bytes, uint64_t down_row_bytes, float situ_beta, float situ_linear_beta,
                     uint32_t count, const int32_t* ids, const int32_t* slots, const float* x_in, float* out_base,
                     int down_scaled);
int sd_ink_cpu_copy(void* handle, const uint8_t* const* sources, uint8_t* const* targets, const uint64_t* bytes, uint32_t count);
}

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
__device__ __forceinline__ ink_half ink_to_half(float x) { return float_to_f16_sat(x); }
__device__ __forceinline__ float ink_from_half(ink_half x) { return float(x); }
#else
using ink_half = __half;
__device__ __forceinline__ ink_half ink_to_half(float x) { return float_to_half_sat(x); }
__device__ __forceinline__ float ink_from_half(ink_half x) { return __half2float(x); }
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
// convolutions' history, and the verify snapshot (pre-verify history + up to 8 verify inputs, for lossless rewind).
constexpr size_t ink_max_verify_rows = 8;
struct InkSlot { ink_half *k, *v; float* conv; float* conv_snap; size_t physical, capacity; };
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
    uint32_t* q8_in = nullptr;        // (pre-quantized Q8_0 decode ffn_in: xq, xd, xsum for zero-LDS RDNA4 experts)
    uint32_t* q8_act = nullptr;       // (pre-quantized Q8_0 decode expert act: used * (ffn/4 + ffn/32 * 2) for zero-LDS down)
    uint32_t* attn_done = nullptr;    // (fused attention split+merge finished split counters, split_rows * kv_heads)
    size_t sent_pool = 0;   // (how many pool buffers this part's passes take)
    bool peer_direct = false;   // (this device writes its pair's memory: peer access on)
    // (partial residency: the CPU's worker pool, a side stream and its events for a decode pass's host node, its pinned exchange (the
    // pass's expert ids and input, the CPU's rows), the device's copy of those rows and their pairs, and each layer slot's task)
    void* cpu = nullptr;
    hipStream_t side = nullptr;
    hipEvent_t fork = nullptr, joined = nullptr;
    int32_t* x_ids = nullptr; float *x_in = nullptr, *x_out = nullptr;
    float* cpu_rows = nullptr; int32_t* cpu_pairs = nullptr;
    std::vector<std::unique_ptr<InkHostTask>> tasks;
    std::string cpu_failure;   // (a decode pass's host node's failure, thrown after the pass)
    uint32_t* counts = nullptr;   // (each layer's experts' choices since the engine was made: layers x experts, sd_ink_counts)
    // (verify & rewind: whether any layer is partially resident, whether the current pass saves conv snapshots & all rows' logits,
    // the rows of the last verify pass, and the device tables of all live slots' conv/snap pointers for one-launch rewind)
    bool partial_any = false;
    bool verify_save = false;
    size_t last_verify_rows = 0;
    float** rewind_convs = nullptr;
    float** rewind_snaps = nullptr;
    size_t rewind_slot_count = 0;
    // (DSpark target feature taps: up to 4 target steps, BF16 [max_rows, hidden] each, allocated on sd_ink_enable_taps)
    bool tap_enabled = false;
    size_t tap_count = 0;
    size_t tap_steps[4] = {0, 0, 0, 0};
    uint16_t* taps[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t last_tap_rows = 0;
    // (scratch for multi-row Q8_0 input pre-quantization in ink_head_linear / DSpark: 8 rows x max_cols)
    uint32_t* q8_rows = nullptr;
    // (partial residency, a prompt pass: the staging of a layer's chosen experts not on the device, and the pass's tables pointing there)
    uint8_t *stage_up = nullptr, *stage_down = nullptr;
    const uint8_t **pass_up = nullptr, **pass_down = nullptr;
    // (optional per-pass image row overrides staged in scratch m.order / m.o before ink_pass and cleared right after embed_norm)
    size_t img_count = 0;
    ~InkEngine() {
        for (auto& e : set_free) if (e) cleanup(hipEventDestroy(e));
        if (sent) cleanup(hipEventDestroy(sent));
        if (side) {
            cleanup(hipStreamSynchronize(side));
            if (cpu) { sd_ink_cpu_destroy(cpu); cpu = nullptr; }
            cleanup(hipStreamDestroy(side));
            cleanup(hipEventDestroy(fork));
            cleanup(hipEventDestroy(joined));
            cleanup(hipHostFree(x_ids));
            cleanup(hipHostFree(x_in));
            cleanup(hipHostFree(x_out));
        } else if (cpu) {
            sd_ink_cpu_destroy(cpu);
            cpu = nullptr;
        }
    }
};
// A position's bucket of keys: ceil(log2(ceil((position + 1) / 32))), at most 11 (the split attention's blocks grow with it)
inline size_t ink_key_bucket(size_t position) {
    size_t chunks = (position + 1 + 31) / 32, bucket = 0;
    while ((size_t(1) << bucket) < chunks && bucket < 11) ++bucket;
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

// Device-wide cache-coherent load & fences for cross-block last-block reductions (RDNA4 L0 coherency & CUDA).
__device__ __forceinline__ void ink_agent_release() {
#if defined(__HIPCC__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
}
__device__ __forceinline__ void ink_agent_acquire() {
#if defined(__HIPCC__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
    __threadfence();
#endif
}
__device__ __forceinline__ float ink_agent_load(const float* p) {
#if defined(__HIPCC__)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *static_cast<const volatile float*>(p);
#endif
}
__device__ __forceinline__ void ink_agent_store(float* p, float v) {
#if defined(__HIPCC__)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *static_cast<volatile float*>(p) = v;
#endif
}

// ---- kernels (one block a row unless said) ----
template<int kind> __device__ __forceinline__ float ink_weight(const uint8_t* row, size_t c);
// A token's row of the embedding table (any type ink_weight reads)
template<int kind>
__global__ void ink_embed(const uint8_t* table, size_t row_bytes, const uint32_t* tokens, size_t hidden, float* out) {
    const uint8_t* row = table + size_t(tokens[blockIdx.x]) * row_bytes;
    for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) out[size_t(blockIdx.x) * hidden + c] = ink_weight<kind>(row, c);
}
// Overwrite selected prefill rows of `x` right after embed + embed_norm with externally encoded image embeddings.
__global__ void __launch_bounds__(256) ink_scatter_image_rows(
    const uint32_t* row_indices, const float* image_vecs, size_t count, size_t hidden, float* x) {
    const size_t i = blockIdx.x;
    if (i >= count) return;
    const size_t dst_row = size_t(row_indices[i]);
    const float* src = image_vecs + i * hidden;
    float* dst = x + dst_row * hidden;
    for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) dst[c] = src[c];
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
    if ((width & 3) == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0 &&
        (!weight || (reinterpret_cast<uintptr_t>(weight) & 15) == 0)) {
        const size_t n4 = width >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in);
        float4* out4 = reinterpret_cast<float4*>(out);
        for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
            const float4 v = in4[c];
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float scale = rsqrtf(ink_block_sum(sum, shared) / float(width) + eps);
        if (weight) {
            const float4* w4 = reinterpret_cast<const float4*>(weight);
            for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
                const float4 v = in4[c], w = w4[c];
                out4[c] = make_float4(v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w);
            }
        } else {
            for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
                const float4 v = in4[c];
                out4[c] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
            }
        }
        return;
    }
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) sum += in[c] * in[c];
    const float scale = rsqrtf(ink_block_sum(sum, shared) / float(width) + eps);
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) out[c] = in[c] * scale * (weight ? weight[c] : 1.0f);
}
// Up to three RMS norms of `rows` rows in one launch (a block a row of one of them): in[j] rows of in_stride, weight[j], out[j] rows of
// `width`. ink_rms_norm's sums. Constant-index switch getters keep InkNorms in constant memory (zero stack spill).
struct InkNorms { const float* in[3]; const float* weight[3]; float* out[3]; };
__device__ __forceinline__ const float* ink_norm_in(const InkNorms& n, size_t j) { return j == 0 ? n.in[0] : j == 1 ? n.in[1] : n.in[2]; }
__device__ __forceinline__ const float* ink_norm_weight(const InkNorms& n, size_t j) { return j == 0 ? n.weight[0] : j == 1 ? n.weight[1] : n.weight[2]; }
__device__ __forceinline__ float* ink_norm_out(const InkNorms& n, size_t j) { return j == 0 ? n.out[0] : j == 1 ? n.out[1] : n.out[2]; }
__global__ void ink_rms_norm_many(InkNorms n, size_t rows, size_t width, size_t in_stride, float eps) {
    __shared__ float shared[32];
    const size_t j = blockIdx.x / rows, row = blockIdx.x % rows;
    const float* in = ink_norm_in(n, j) + row * in_stride;
    const float* weight = ink_norm_weight(n, j);
    float* out = ink_norm_out(n, j) + row * width;
    float sum = 0.0f;
    if ((width & 3) == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0 &&
        (!weight || (reinterpret_cast<uintptr_t>(weight) & 15) == 0)) {
        const size_t n4 = width >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in);
        float4* out4 = reinterpret_cast<float4*>(out);
        for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
            const float4 v = in4[c];
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float scale = rsqrtf(ink_block_sum(sum, shared) / float(width) + eps);
        if (weight) {
            const float4* w4 = reinterpret_cast<const float4*>(weight);
            for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
                const float4 v = in4[c], w = w4[c];
                out4[c] = make_float4(v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w);
            }
        } else {
            for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
                const float4 v = in4[c];
                out4[c] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
            }
        }
        return;
    }
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) sum += in[c] * in[c];
    const float scale = rsqrtf(ink_block_sum(sum, shared) / float(width) + eps);
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) out[c] = in[c] * scale * (weight ? weight[c] : 1.0f);
}
// Attention over the depth: the earlier block outputs and the current row, each RMS-normed, mixed by the
// softmax of each query's dot with them over sqrt(hidden); out[row][q] for each of `queries`.
struct InkBlocks { const float* p[15]; };
__device__ __forceinline__ const float* ink_block_ptr(const InkBlocks& b, size_t s) {
    switch (s) {
        case 0: return b.p[0]; case 1: return b.p[1]; case 2: return b.p[2]; case 3: return b.p[3];
        case 4: return b.p[4]; case 5: return b.p[5]; case 6: return b.p[6]; case 7: return b.p[7];
        case 8: return b.p[8]; case 9: return b.p[9]; case 10: return b.p[10]; case 11: return b.p[11];
        case 12: return b.p[12]; case 13: return b.p[13]; default: return b.p[14];
    }
}
// The mix's scores in two steps: for each (row, query, state) its RMS scale and its scaled dot with the query (a block each,
// scores[(row * queries + query) * 16 + state] = (scale, score)), then each output channel from them (blocks across the channels).
__global__ void ink_mix_scores(InkBlocks blocks, size_t count, const float* cur, const float* query, size_t queries, size_t hidden,
                               float* scores) {
    __shared__ float shared[32];
    const size_t states = count + 1, s = blockIdx.x % states, rq = blockIdx.x / states, row = rq / queries, qi = rq % queries;
    const float* x = (s < count ? ink_block_ptr(blocks, s) : cur) + row * hidden;
    const float* qv = query + qi * hidden;
    float sum = 0.0f, dot = 0.0f;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0 && (reinterpret_cast<uintptr_t>(qv) & 15) == 0) {
        const size_t n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* q4 = reinterpret_cast<const float4*>(qv);
        for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
            const float4 xv = x4[c], q = q4[c];
            sum = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sum))));
            dot = fmaf(q.x, xv.x, fmaf(q.y, xv.y, fmaf(q.z, xv.z, fmaf(q.w, xv.w, dot))));
        }
    } else {
        for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) { sum += x[c] * x[c]; dot += qv[c] * x[c]; }
    }
    sum = ink_block_sum(sum, shared);
    dot = ink_block_sum(dot, shared);
    if (threadIdx.x == 0) {
        const float scale = rsqrtf(sum / float(hidden) + 1e-6f);
        scores[(rq * 16 + s) * 2] = scale;
        scores[(rq * 16 + s) * 2 + 1] = dot * scale * rsqrtf(float(hidden));
    }
}
__global__ void ink_mix_out(InkBlocks blocks, size_t count, const float* cur, size_t queries, size_t hidden, const float* scores, float* out) {
    __shared__ float w[16];
    const size_t rq = blockIdx.y, row = rq / queries, states = count + 1;
    if (threadIdx.x == 0) {
        const float* sc = scores + rq * 32;
        float m = -INFINITY;
        for (size_t s = 0; s < states; ++s) m = fmaxf(m, sc[s * 2 + 1]);
        float denominator = 0.0f;
        for (size_t s = 0; s < states; ++s) {
            const float e = expf(sc[s * 2 + 1] - m);
            w[s] = e;
            denominator += e;
        }
        const float inv = 1.0f / denominator;
        for (size_t s = 0; s < states; ++s) w[s] = w[s] * inv * sc[s * 2];
    }
    __syncthreads();
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0 && (reinterpret_cast<uintptr_t>(cur) & 15) == 0) {
        const size_t n4 = hidden >> 2;
        const size_t c4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (c4 >= n4) return;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (size_t s = 0; s < states; ++s) {
            const float ws = w[s];
            const float4* x4 = reinterpret_cast<const float4*>((s < count ? ink_block_ptr(blocks, s) : cur) + row * hidden);
            const float4 xv = x4[c4];
            acc.x = fmaf(ws, xv.x, acc.x);
            acc.y = fmaf(ws, xv.y, acc.y);
            acc.z = fmaf(ws, xv.z, acc.z);
            acc.w = fmaf(ws, xv.w, acc.w);
        }
        reinterpret_cast<float4*>(out + rq * hidden)[c4] = acc;
        return;
    }
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    float value = 0.0f;
    for (size_t s = 0; s < states; ++s)
        value = fmaf(w[s], ((s < count ? ink_block_ptr(blocks, s) : cur) + row * hidden)[c], value);
    out[rq * hidden + c] = value;
}
// A decode row's depth mix and the RMS norm after it, one launch: one block per query (when gridDim.x == 1 and hidden <= 4096,
// each thread holds up to 4 float4s so every state is read once without redundant blocks or stack spills).
struct InkMixOut { float* out[4]; const float* weight[4]; };
__device__ __forceinline__ float* ink_mix_out_ptr(const InkMixOut& o, size_t q) { return q == 0 ? o.out[0] : q == 1 ? o.out[1] : q == 2 ? o.out[2] : o.out[3]; }
__device__ __forceinline__ const float* ink_mix_w_ptr(const InkMixOut& o, size_t q) { return q == 0 ? o.weight[0] : q == 1 ? o.weight[1] : q == 2 ? o.weight[2] : o.weight[3]; }
// Shared single-block decode depth-mix body (hidden <= 3072, aligned to 4 floats) used by ink_mix_one and ink_mix_pair.
__device__ __forceinline__ void ink_mix_one_fast(const InkBlocks& blocks, size_t count, const float* cur, const float* qv, size_t hidden,
                                                 float* out_ptr, const float* w_ptr, bool normed, float eps) {
    __shared__ float share[16], shared[32];
    __shared__ float part_s[8][16], part_d[8][16];
    const size_t states = count + 1, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float inv_h = 1.0f / float(hidden), inv_sqrt_h = rsqrtf(float(hidden));
    const size_t n4 = hidden >> 2;
    const float4* q4 = reinterpret_cast<const float4*>(qv);
    float4 qreg[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const size_t idx = threadIdx.x + size_t(i) * 256;
        qreg[i] = idx < n4 ? q4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (size_t s = 0; s < states; ++s) {
        const float4* x4 = reinterpret_cast<const float4*>(s < count ? ink_block_ptr(blocks, s) : cur);
        float sm = 0.0f, dt = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const size_t idx = threadIdx.x + size_t(i) * 256;
            if (idx < n4) {
                const float4 x = x4[idx];
                sm = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sm))));
                dt = fmaf(qreg[i].x, x.x, fmaf(qreg[i].y, x.y, fmaf(qreg[i].z, x.z, fmaf(qreg[i].w, x.w, dt))));
            }
        }
        #pragma unroll
        for (int off = 16; off; off >>= 1) { sm += __shfl_xor(sm, off, 32); dt += __shfl_xor(dt, off, 32); }
        if (lane == 0) { part_s[wave][s] = sm; part_d[wave][s] = dt; }
    }
    __syncthreads();
    if (wave == 0) {
        const size_t s = lane;
        float sc_val = 0.0f, score_val = -INFINITY;
        if (s < states) {
            float total_sum = 0.0f, total_dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { total_sum += part_s[w][s]; total_dot += part_d[w][s]; }
            sc_val = rsqrtf(total_sum * inv_h + 1e-6f);
            score_val = total_dot * sc_val * inv_sqrt_h;
        }
        float m = score_val;
        #pragma unroll
        for (int off = 8; off; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        const float ex = s < states ? expf(score_val - m) : 0.0f;
        float denom = ex;
        #pragma unroll
        for (int off = 8; off; off >>= 1) denom += __shfl_xor(denom, off, 32);
        if (s < states) share[s] = (ex / denom) * sc_val;
    }
    __syncthreads();
    float4 own[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) own[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t s = 0; s < states; ++s) {
        const float ws = share[s];
        const float4* x4 = reinterpret_cast<const float4*>(s < count ? ink_block_ptr(blocks, s) : cur);
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const size_t idx = threadIdx.x + size_t(i) * 256;
            if (idx < n4) {
                const float4 x = x4[idx];
                own[i].x = fmaf(ws, x.x, own[i].x);
                own[i].y = fmaf(ws, x.y, own[i].y);
                own[i].z = fmaf(ws, x.z, own[i].z);
                own[i].w = fmaf(ws, x.w, own[i].w);
            }
        }
    }
    float factor = 1.0f;
    if (normed) {
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const size_t idx = threadIdx.x + size_t(i) * 256;
            if (idx < n4) sq = fmaf(own[i].x, own[i].x, fmaf(own[i].y, own[i].y, fmaf(own[i].z, own[i].z, fmaf(own[i].w, own[i].w, sq))));
        }
        factor = rsqrtf(ink_block_sum(sq, shared) * inv_h + eps);
    }
    float4* out4 = reinterpret_cast<float4*>(out_ptr);
    const float4* w4 = reinterpret_cast<const float4*>(normed ? w_ptr : nullptr);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const size_t idx = threadIdx.x + size_t(i) * 256;
        if (idx < n4) {
            if (w4) {
                const float4 wt = w4[idx];
                out4[idx] = make_float4(own[i].x * factor * wt.x, own[i].y * factor * wt.y, own[i].z * factor * wt.z, own[i].w * factor * wt.w);
            } else {
                out4[idx] = make_float4(own[i].x * factor, own[i].y * factor, own[i].z * factor, own[i].w * factor);
            }
        }
    }
}
__global__ void __launch_bounds__(256) ink_mix_one(InkBlocks blocks, size_t count, const float* cur, const float* query, size_t hidden,
                                                   InkMixOut o, bool normed, float eps) {
    const size_t qi = blockIdx.y;
    if (gridDim.x == 1 && (hidden & 3) == 0 && hidden <= 3072) {
        ink_mix_one_fast(blocks, count, cur, query + qi * hidden, hidden, ink_mix_out_ptr(o, qi), ink_mix_w_ptr(o, qi), normed, eps);
        return;
    }
    __shared__ float scale[16], score[16], share[16], shared[32];
    const size_t states = count + 1;
    const float* qv = query + qi * hidden;
    const float inv_h = 1.0f / float(hidden), inv_sqrt_h = rsqrtf(float(hidden));
    // Generic fallback for hidden > 4096 or unaligned hidden
    for (size_t s = 0; s < states; ++s) {
        const float* xp = s < count ? ink_block_ptr(blocks, s) : cur;
        float sum = 0.0f, dot = 0.0f;
        for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) {
            const float x = xp[c];
            sum += x * x;
            dot += qv[c] * x;
        }
        const float total_sum = ink_block_sum(sum, shared);
        const float total_dot = ink_block_sum(dot, shared);
        if (threadIdx.x == 0) {
            const float sc = rsqrtf(total_sum * inv_h + 1e-6f);
            scale[s] = sc;
            score[s] = total_dot * sc * inv_sqrt_h;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (size_t s = 0; s < states; ++s) m = fmaxf(m, score[s]);
        float denominator = 0.0f;
        for (size_t s = 0; s < states; ++s) denominator += expf(score[s] - m);
        for (size_t s = 0; s < states; ++s) share[s] = (expf(score[s] - m) / denominator) * scale[s];
    }
    __syncthreads();
    auto mixed = [&](size_t c) {
        float value = 0.0f;
        for (size_t s = 0; s < states; ++s) value += share[s] * (s < count ? ink_block_ptr(blocks, s) : cur)[c];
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
        factor = rsqrtf(ink_block_sum(sum, shared) * inv_h + eps);
    } else if (c < hidden) {
        own = mixed(c);
    }
    if (c >= hidden) return;
    const float* w = ink_mix_w_ptr(o, qi);
    ink_mix_out_ptr(o, qi)[c] = own * factor * (normed && w ? w[c] : 1.0f);
}
// Fused loop-pass decode mix: runs both bank->messages (4 queries) and blocks->mixed (queries_b) in one parallel launch (-24 launches/tok).
__global__ void __launch_bounds__(256) ink_mix_pair(InkBlocks bank, size_t bank_count, const float* bank_out, const float* msg_query,
                                                    float* messages, InkBlocks blocks, size_t block_count, const float* cur,
                                                    const float* attn_query, float* mixed, size_t hidden) {
    if (blockIdx.y < 4) {
        const size_t q = blockIdx.y;
        ink_mix_one_fast(bank, bank_count, bank_out, msg_query + q * hidden, hidden, messages + q * hidden, nullptr, false, 0.0f);
    } else {
        const size_t q = blockIdx.y - 4;
        ink_mix_one_fast(blocks, block_count, cur, attn_query + q * hidden, hidden, mixed + q * hidden, nullptr, false, 0.0f);
    }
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
// The history after a batch: the last conv - 1 inputs (one thread a channel). When `snap` is given (verify pass), saves the
// pre-verify history and the `rows` inputs contiguously so sd_ink_rewind can restore any prefix length.
template<int CONV>
__global__ void ink_conv_history(const float* in, size_t rows, size_t channels, float* history, float* snap = nullptr) {
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    if (snap) {
        #pragma unroll
        for (int k = 0; k + 1 < CONV; ++k) snap[k * channels + c] = history[k * channels + c];
        for (size_t t = 0; t < rows; ++t) snap[(CONV - 1 + t) * channels + c] = in[t * channels + c];
    }
    #pragma unroll
    for (int k = 0; k + 1 < CONV; ++k) {
        const long long u = (long long)rows - (CONV - 1) + k;
        history[k * channels + c] = u >= 0 ? in[size_t(u) * channels + c] : history[size_t(CONV - 1 + u) * channels + c];
    }
}
// A few rows' output convolution into the residual (one thread a channel, the rows in order): the input is src[row][c], or the
// router-weighted sum of the row's expert outputs where expert_out is given; x[row][c] += the result, or = it where `replace`
// (saving the old x into save_x where given). ink_combine, block save, convolution and residual add in one launch.
// When `snap` is given (verify pass), saves the pre-verify history and each row's input for lossless rewind.
template<int CONV>
__global__ void ink_conv_residual(const float* src, const float* expert_out, const float* weights, size_t used, size_t rows,
                                  size_t channels, const float* weight, float* history, float* x, bool replace, float* save_x = nullptr,
                                  float* snap = nullptr) {
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float scale = rsqrtf(float(CONV + 1));
    float past[CONV];
    for (int k = 0; k + 1 < CONV; ++k) past[k] = history[k * channels + c];
    if (snap) {
        #pragma unroll
        for (int k = 0; k + 1 < CONV; ++k) snap[k * channels + c] = past[k];
    }
    for (size_t t = 0; t < rows; ++t) {
        float current;
        if (expert_out) {
            current = 0.0f;
            for (size_t k = 0; k < used; ++k) current += weights[t * used + k] * expert_out[(t * used + k) * channels + c];
        } else {
            current = src[t * channels + c];
        }
        if (snap) snap[(CONV - 1 + t) * channels + c] = current;
        float out = weight[c * CONV + CONV - 1] * current;
        for (int k = 0; k + 1 < CONV; ++k) out += weight[c * CONV + k] * past[k];
        for (int k = 0; k + 2 < CONV; ++k) past[k] = past[k + 1];
        if (CONV > 1) past[CONV - 2] = current;
        const float y = (current + out) * scale;
        if (save_x) save_x[t * channels + c] = x[t * channels + c];
        if (replace) x[t * channels + c] = y;
        else x[t * channels + c] += y;
    }
    for (int k = 0; k + 1 < CONV; ++k) history[k * channels + c] = past[k];
}
// Restore every active slot's four short-convolution histories from their verify snapshots to the state after `kept` tokens.
__global__ void ink_rewind_conv(float* const* convs, const float* const* snaps, size_t n_slots,
                                size_t kw, size_t h, size_t conv, size_t snap_rows, size_t kept) {
    const size_t s = blockIdx.y;
    if (s >= n_slots) return;
    const size_t conv_rows = conv - 1;
    const size_t channels = 2 * kw + 2 * h;
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    size_t base_h, base_s, sub_ch, local_c;
    if (c < kw) { base_h = 0; base_s = 0; sub_ch = kw; local_c = c; }
    else if (c < 2 * kw) { base_h = conv_rows * kw; base_s = snap_rows * kw; sub_ch = kw; local_c = c - kw; }
    else if (c < 2 * kw + h) { base_h = conv_rows * 2 * kw; base_s = snap_rows * 2 * kw; sub_ch = h; local_c = c - 2 * kw; }
    else { base_h = conv_rows * (2 * kw + h); base_s = snap_rows * (2 * kw + h); sub_ch = h; local_c = c - (2 * kw + h); }
    float* dst = convs[s] + base_h;
    const float* src = snaps[s] + base_s;
    for (size_t k = 0; k < conv_rows; ++k) dst[k * sub_ch + local_c] = src[(kept + k) * sub_ch + local_c];
}
// Round-to-nearest-even F32 -> BF16 copy for DSpark target hidden-state taps.
__global__ void ink_tap_store_bf16(const float* src, uint16_t* dst, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t u = __float_as_uint(src[i]);
    dst[i] = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
// Pre-quantize `rows` (1..8) input vectors of length `cols` (multiple of 32) into Q8_0 blocks:
// per (row, block): 8 int32_t words (32 int8s) followed by float d (stored as 9 uint32_t = 36 bytes/block).
__global__ void ink_q8_quantize_rows(const float* in, size_t in_stride, size_t rows, size_t cols, uint32_t* out) {
    const size_t nb = cols / 32;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = idx / 32;
    const uint32_t lane = uint32_t(idx & 31);
    const size_t row = blk / nb;
    const size_t b = blk % nb;
    if (row >= rows) return;
    const float v = in[row * in_stride + b * 32 + lane];
    float amax = fabsf(v);
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    const uint8_t qb = uint8_t(int8_t(q));
    // Pack 4 lanes into 1 uint32_t via warp shuffle (lane 0,4,8,... writes)
    const uint32_t b0 = uint32_t(qb);
    const uint32_t b1 = uint32_t(__shfl_xor(int(b0), 1, 32)) & 0xFFu;
    const uint32_t b2 = uint32_t(__shfl_xor(int(b0), 2, 32)) & 0xFFu;
    const uint32_t b3 = uint32_t(__shfl_xor(int(b0), 3, 32)) & 0xFFu;
    uint32_t* dst = out + (row * nb + b) * 9;
    if ((lane & 3u) == 0) dst[lane >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (lane == 0) dst[8] = __float_as_uint(d);
}
// Multi-row Q8_0 GEMV (1..8 rows): reads each Q8_0 weight row ONCE for all R rows using sudot4/__dp4a.
template<int R>
__global__ void __launch_bounds__(256) ink_q8_gemv_rows_kernel(const uint8_t* w, size_t out_rows, size_t cols, size_t w_stride,
                                                               const uint32_t* xq, float* out, size_t out_stride) {
    const size_t warp = threadIdx.x >> 5;
    const uint32_t lane = uint32_t(threadIdx.x & 31);
    const size_t row = size_t(blockIdx.x) * 8 + warp;
    if (row >= out_rows) return;
    const size_t nb = cols / 32;
    const uint8_t* wrow = w + row * w_stride;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (size_t b = lane; b < nb; b += 32) {
        const uint8_t* blk = wrow + b * 34;
        uint16_t raw_d;
        memcpy(&raw_d, blk, 2);
        const float wd = __half2float(__ushort_as_half(raw_d));
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 2);
        int32_t wq[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = int32_t(uint32_t(p16[2 * k]) | (uint32_t(p16[2 * k + 1]) << 16));
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t* xb = xq + (size_t(r) * nb + b) * 9;
            int isum = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) isum = gemv_dot_s8s8(wq[k], int32_t(xb[k]), isum);
            acc[r] = fmaf(wd * __uint_as_float(xb[8]), float(isum), acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) out[size_t(r) * out_stride + row] = v;
    }
}
// Multi-row BF16 GEMV (1..8 rows): reads each BF16 weight row ONCE (uint4 = 8 BF16s) for all R rows.
template<int R>
__global__ void __launch_bounds__(256) ink_bf16_gemv_rows_kernel(const uint8_t* w, size_t out_rows, size_t cols, size_t w_stride,
                                                                 const float* x, size_t in_stride, float* out, size_t out_stride) {
    const size_t warp = threadIdx.x >> 5;
    const uint32_t lane = uint32_t(threadIdx.x & 31);
    const size_t row = size_t(blockIdx.x) * 8 + warp;
    if (row >= out_rows) return;
    const size_t n8 = cols >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + row * w_stride);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (size_t k8 = lane; k8 < n8; k8 += 32) {
        const uint4 raw = wrow[k8];
        const float w0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(raw.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(raw.y & 0xFFFF0000u);
        const float w4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
        const float w5 = __uint_as_float(raw.z & 0xFFFF0000u);
        const float w6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
        const float w7 = __uint_as_float(raw.w & 0xFFFF0000u);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r) * in_stride);
            const float4 a = x4[2 * k8], b = x4[2 * k8 + 1];
            float s = acc[r];
            s = fmaf(w0, a.x, s); s = fmaf(w1, a.y, s); s = fmaf(w2, a.z, s); s = fmaf(w3, a.w, s);
            s = fmaf(w4, b.x, s); s = fmaf(w5, b.y, s); s = fmaf(w6, b.z, s); s = fmaf(w7, b.w, s);
            acc[r] = s;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) out[size_t(r) * out_stride + row] = v;
    }
}
inline void ink_q8_gemv_rows(Device& d, const InkMatrix& w, const float* x, size_t in_stride, float* out, size_t out_stride,
                             size_t rows, uint32_t* q8_scratch, bool prequantized = false) {
    const size_t nb = w.cols / 32;
    if (!prequantized) {
        const size_t total_threads = rows * nb * 32;
        ink_q8_quantize_rows<<<unsigned((total_threads + 255) / 256), 256, 0, d.stream>>>(x, in_stride, rows, w.cols, q8_scratch);
    }
    const size_t w_stride = w.stride ? w.stride : matrix_row_bytes(8, w.cols);
    const unsigned blocks = unsigned((w.rows + 7) / 8);
    switch (rows) {
        case 1: ink_q8_gemv_rows_kernel<1><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, q8_scratch, out, out_stride); break;
        case 2: ink_q8_gemv_rows_kernel<2><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, q8_scratch, out, out_stride); break;
        case 3: ink_q8_gemv_rows_kernel<3><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, q8_scratch, out, out_stride); break;
        case 4: ink_q8_gemv_rows_kernel<4><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, q8_scratch, out, out_stride); break;
        case 5: ink_q8_gemv_rows_kernel<5><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, q8_scratch, out, out_stride); break;
        case 6: ink_q8_gemv_rows_kernel<6><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, q8_scratch, out, out_stride); break;
        case 7: ink_q8_gemv_rows_kernel<7><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, q8_scratch, out, out_stride); break;
        case 8: ink_q8_gemv_rows_kernel<8><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, q8_scratch, out, out_stride); break;
        default: throw std::runtime_error("ink_q8_gemv_rows: rows out of range");
    }
    check(hipGetLastError());
}
// Multi-row F32 GEMV (1..8 rows): reads each F32 weight row ONCE (float4) for all R rows.
template<int R, int LANES>
__global__ void __launch_bounds__(256) ink_f32_gemv_rows_kernel(const float* w, size_t out_rows, size_t cols, size_t w_stride_floats,
                                                                const float* x, size_t in_stride, float* out, size_t out_stride) {
    const unsigned sub_lane = threadIdx.x & (LANES - 1);
    const size_t row = size_t(blockIdx.x) * (256 / LANES) + (threadIdx.x / LANES);
    if (row >= out_rows) return;
    const size_t n4 = cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w + row * w_stride_floats);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (size_t k4 = sub_lane; k4 < n4; k4 += LANES) {
        const float4 wv = w4[k4];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 xv = reinterpret_cast<const float4*>(x + size_t(r) * in_stride)[k4];
            acc[r] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[r]))));
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        #pragma unroll
        for (unsigned off = LANES / 2; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (sub_lane == 0) out[size_t(r) * out_stride + row] = v;
    }
}
// Wide multi-row F32 GEMV (1..8 rows) for tall-skinny-transposed matrices (out_rows <= 64, cols >= 512: sink, k/v_dyn, ctrl_down):
// 1 output row per block of 128 threads (4 warps), maximizing CU utilization with coalesced float4 weight reads.
template<int R>
__global__ void __launch_bounds__(128) ink_f32_gemv_rows_wide_kernel(const float* w, size_t out_rows, size_t cols, size_t w_stride_floats,
                                                                     const float* x, size_t in_stride, float* out, size_t out_stride) {
    __shared__ float sm[4][R];
    const size_t row = blockIdx.x;
    if (row >= out_rows) return;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t n4 = cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w + row * w_stride_floats);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (size_t k4 = threadIdx.x; k4 < n4; k4 += 128) {
        const float4 wv = w4[k4];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 xv = reinterpret_cast<const float4*>(x + size_t(r) * in_stride)[k4];
            acc[r] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[r]))));
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) sm[warp][r] = v;
    }
    __syncthreads();
    if (threadIdx.x < uint32_t(R)) {
        const size_t r = threadIdx.x;
        out[r * out_stride + row] = sm[0][r] + sm[1][r] + sm[2][r] + sm[3][r];
    }
}
inline void ink_f32_gemv_rows(Device& d, const InkMatrix& w, const float* x, size_t in_stride, float* out, size_t out_stride, size_t rows) {
    const float* wp = reinterpret_cast<const float*>(w.data);
    const size_t w_stride_floats = (w.stride ? w.stride : matrix_row_bytes(0, w.cols)) / sizeof(float);
    if (w.cols >= 512 && w.rows <= 64) {
        const unsigned blocks = unsigned(w.rows);
        switch (rows) {
            case 2: ink_f32_gemv_rows_wide_kernel<2><<<blocks, 128, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 3: ink_f32_gemv_rows_wide_kernel<3><<<blocks, 128, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 4: ink_f32_gemv_rows_wide_kernel<4><<<blocks, 128, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 5: ink_f32_gemv_rows_wide_kernel<5><<<blocks, 128, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 6: ink_f32_gemv_rows_wide_kernel<6><<<blocks, 128, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 7: ink_f32_gemv_rows_wide_kernel<7><<<blocks, 128, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 8: ink_f32_gemv_rows_wide_kernel<8><<<blocks, 128, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            default: throw std::runtime_error("ink_f32_gemv_rows: rows out of range");
        }
    } else if (w.cols <= 128) {
        const unsigned blocks = unsigned((w.rows + 31) / 32);
        switch (rows) {
            case 2: ink_f32_gemv_rows_kernel<2, 8><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 3: ink_f32_gemv_rows_kernel<3, 8><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 4: ink_f32_gemv_rows_kernel<4, 8><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 5: ink_f32_gemv_rows_kernel<5, 8><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 6: ink_f32_gemv_rows_kernel<6, 8><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 7: ink_f32_gemv_rows_kernel<7, 8><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 8: ink_f32_gemv_rows_kernel<8, 8><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            default: throw std::runtime_error("ink_f32_gemv_rows: rows out of range");
        }
    } else {
        const unsigned blocks = unsigned((w.rows + 7) / 8);
        switch (rows) {
            case 2: ink_f32_gemv_rows_kernel<2, 32><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 3: ink_f32_gemv_rows_kernel<3, 32><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 4: ink_f32_gemv_rows_kernel<4, 32><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 5: ink_f32_gemv_rows_kernel<5, 32><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 6: ink_f32_gemv_rows_kernel<6, 32><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 7: ink_f32_gemv_rows_kernel<7, 32><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            case 8: ink_f32_gemv_rows_kernel<8, 32><<<blocks, 256, 0, d.stream>>>(wp, w.rows, w.cols, w_stride_floats, x, in_stride, out, out_stride); break;
            default: throw std::runtime_error("ink_f32_gemv_rows: rows out of range");
        }
    }
    check(hipGetLastError());
}
inline void ink_bf16_gemv_rows(Device& d, const InkMatrix& w, const float* x, size_t in_stride, float* out, size_t out_stride, size_t rows) {
    const size_t w_stride = w.stride ? w.stride : matrix_row_bytes(30, w.cols);
    const unsigned blocks = unsigned((w.rows + 7) / 8);
    switch (rows) {
        case 1: ink_bf16_gemv_rows_kernel<1><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, x, in_stride, out, out_stride); break;
        case 2: ink_bf16_gemv_rows_kernel<2><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, x, in_stride, out, out_stride); break;
        case 3: ink_bf16_gemv_rows_kernel<3><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, x, in_stride, out, out_stride); break;
        case 4: ink_bf16_gemv_rows_kernel<4><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, x, in_stride, out, out_stride); break;
        case 5: ink_bf16_gemv_rows_kernel<5><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, x, in_stride, out, out_stride); break;
        case 6: ink_bf16_gemv_rows_kernel<6><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, x, in_stride, out, out_stride); break;
        case 7: ink_bf16_gemv_rows_kernel<7><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, x, in_stride, out, out_stride); break;
        case 8: ink_bf16_gemv_rows_kernel<8><<<blocks, 256, 0, d.stream>>>(w.data, w.rows, w.cols, w_stride, x, in_stride, out, out_stride); break;
        default: throw std::runtime_error("ink_bf16_gemv_rows: rows out of range");
    }
    check(hipGetLastError());
}
#if defined(__HIPCC__)
// Fused TP MoE combine + P2P all-reduce + output convolution + residual add (one block of 1024 threads, 2 barriers, ~8 us on R9700).
template<int CONV>
__global__ void __launch_bounds__(1024) ink_combine_link_conv(const float* expert_out, const float* weights, size_t used, size_t channels,
                                                              uint32_t* state, uint32_t* peer_flag, float* peer_inbox, const float* inbox,
                                                              size_t capacity, uint64_t timeout, const float* conv_weight, float* history,
                                                              float* x) {
    __shared__ uint32_t sent;
    const uint32_t next = state[0] + 1;
    const size_t slot = size_t(next & 1) * capacity;
    // Combine up to 8 channels per thread (channels <= 8192) into registers and push to peer inbox
    float mine[8];
    int n_own = 0;
    for (size_t c = threadIdx.x; c < channels; c += blockDim.x) {
        float val = 0.0f;
        for (size_t k = 0; k < used; ++k) val = fmaf(weights[k], expert_out[k * channels + c], val);
        mine[n_own++] = val;
        __hip_atomic_store(peer_inbox + slot + c, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (!threadIdx.x) {
        sent = next;
        state[0] = sent;
        __threadfence_system();
        peer_store(peer_flag, sent);
        const uint64_t start = peer_clock();
        while (int32_t(peer_load(state + 1) - sent) < 0) {
            if (peer_clock() - start > timeout) { state[2] = sent; break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    const float scale = rsqrtf(float(CONV + 1));
    int idx = 0;
    for (size_t c = threadIdx.x; c < channels; c += blockDim.x) {
        const float current = mine[idx++] + link_load(inbox + slot + c);
        float past[CONV];
        #pragma unroll
        for (int k = 0; k + 1 < CONV; ++k) past[k] = history[k * channels + c];
        float out = conv_weight[c * CONV + CONV - 1] * current;
        #pragma unroll
        for (int k = 0; k + 1 < CONV; ++k) out += conv_weight[c * CONV + k] * past[k];
        #pragma unroll
        for (int k = 0; k + 2 < CONV; ++k) history[k * channels + c] = past[k + 1];
        if (CONV > 1) history[(CONV - 2) * channels + c] = current;
        x[c] += (current + out) * scale;
    }
}
// Fully fused decode(1) BF16 L.out GEMV + pipelined 64-bit PCIe P2P all-reduce + attn_post_conv + residual add (+ save_x).
// Zero loop barriers in the tail epilogue; eliminates separate P2P & conv launches and overlaps PCIe writes with GEMV blocks.
template<int CONV>
__global__ void __launch_bounds__(256) ink_out_bf16_link_conv(const uint8_t* w_base, size_t rows, size_t cols, size_t row_bytes,
                                                              const float* in, float* part_out,
                                                              uint32_t* state, uint32_t* peer_flag, float* peer_inbox, const float* inbox,
                                                              size_t capacity, uint64_t timeout, const float* conv_weight, float* history,
                                                              float* x, bool replace, float* save_x) {
    __shared__ __align__(16) float xs[2048];
    __shared__ __align__(16) float o_blk[32];
    __shared__ uint32_t last, count;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    const size_t n4 = cols >> 2;
    for (size_t i = threadIdx.x; i < n4; i += 256) xs4[i] = in4[i];
    __syncthreads();
    const unsigned sub_lane = threadIdx.x & 7u;
    const unsigned local_r = threadIdx.x >> 3;
    const size_t row0 = size_t(blockIdx.x) * 32;
    const size_t row = row0 + local_r;
    if (row < rows) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_base + row * row_bytes);
        const size_t units = cols >> 3;
        float sum = 0.0f;
        #pragma unroll 4
        for (size_t u = sub_lane; u < units; u += 8) {
            const uint4 q = w4[u];
            const float4 x0 = xs4[u * 2];
            const float4 x1 = xs4[u * 2 + 1];
            sum = fmaf(__uint_as_float(q.x << 16), x0.x, sum);
            sum = fmaf(__uint_as_float(q.x & 0xffff0000u), x0.y, sum);
            sum = fmaf(__uint_as_float(q.y << 16), x0.z, sum);
            sum = fmaf(__uint_as_float(q.y & 0xffff0000u), x0.w, sum);
            sum = fmaf(__uint_as_float(q.z << 16), x1.x, sum);
            sum = fmaf(__uint_as_float(q.z & 0xffff0000u), x1.y, sum);
            sum = fmaf(__uint_as_float(q.w << 16), x1.z, sum);
            sum = fmaf(__uint_as_float(q.w & 0xffff0000u), x1.w, sum);
        }
        #pragma unroll
        for (unsigned off = 4; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if (sub_lane == 0) {
            o_blk[local_r] = sum;
            part_out[row] = sum;
        }
    }
    __syncthreads();
    const uint32_t next = state[0] + 1;
    const size_t slot = size_t(next & 1) * capacity;
    const bool use64 = ((rows | capacity) & 1u) == 0 && (reinterpret_cast<uintptr_t>(peer_inbox) & 7u) == 0 &&
                       (reinterpret_cast<uintptr_t>(inbox) & 7u) == 0;
    if (use64) {
        if (threadIdx.x < 16) {
            const size_t r2 = row0 + size_t(threadIdx.x) * 2;
            if (r2 + 1 < rows) {
                uint64_t bits;
                memcpy(&bits, o_blk + threadIdx.x * 2, 8);
                link_send64(peer_inbox + slot + r2, bits);
            }
        }
    } else if (threadIdx.x < 32 && row0 + threadIdx.x < rows) {
        link_send(peer_inbox + slot + row0 + threadIdx.x, o_blk[threadIdx.x]);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (!threadIdx.x) {
        last = atomicAdd(state + 3, 1u) == gridDim.x - 1;
        count = state[0];
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const uint32_t sent = count + 1;
    const size_t rslot = size_t(sent & 1) * capacity;
    if (!threadIdx.x) {
        state[3] = 0;
        state[0] = sent;
        __threadfence_system();
        peer_store(peer_flag, sent);
        const uint64_t start = peer_clock();
        while (int32_t(peer_load(state + 1) - sent) < 0) {
            if (peer_clock() - start > timeout) { state[2] = sent; break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    const float scale = rsqrtf(float(CONV + 1));
    for (size_t c = threadIdx.x; c < rows; c += 256) {
        const float current = part_out[c] + link_load(inbox + rslot + c);
        float past[CONV];
        #pragma unroll
        for (int k = 0; k + 1 < CONV; ++k) past[k] = history[k * rows + c];
        float out = conv_weight[c * CONV + CONV - 1] * current;
        #pragma unroll
        for (int k = 0; k + 1 < CONV; ++k) out += conv_weight[c * CONV + k] * past[k];
        #pragma unroll
        for (int k = 0; k + 2 < CONV; ++k) history[k * rows + c] = past[k + 1];
        if (CONV > 1) history[(CONV - 2) * rows + c] = current;
        const float y = (current + out) * scale;
        if (save_x) save_x[c] = x[c];
        if (replace) x[c] = y;
        else x[c] += y;
    }
}
#endif
// High-bandwidth decode(1) BF16 attention projection (up to 8 matrices sharing up to 3 normed inputs).
// 32 rows/block, 8 lanes/row (128B L2 cacheline coalesced uint4 loads), LDS-cached input (32x input reuse), ~600 GB/s on RDNA4/CUDA.
struct InkAttnProjBf16 {
    const uint8_t* data[8];
    float* out[8];
    size_t rows[8];
    size_t row_bytes[8];
    uint32_t block_end[8];
    uint8_t in_idx[8];
    const float* in[3];
    uint32_t count;
};
__global__ void __launch_bounds__(256) ink_attn_proj_bf16(InkAttnProjBf16 p, size_t cols) {
    __shared__ __align__(16) float xs[3072];
    uint32_t sel = 0;
    const uint32_t b = blockIdx.x;
    while (sel + 1 < p.count && b >= p.block_end[sel]) ++sel;
    const uint32_t b0 = sel ? p.block_end[sel - 1] : 0u;
    const float4* in4 = reinterpret_cast<const float4*>(p.in[p.in_idx[sel]]);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    const size_t n4 = cols >> 2;
    for (size_t i = threadIdx.x; i < n4; i += 256) xs4[i] = in4[i];
    __syncthreads();
    const unsigned sub_lane = threadIdx.x & 7u;
    const size_t row = size_t(b - b0) * 32 + (threadIdx.x >> 3);
    if (row >= p.rows[sel]) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(p.data[sel] + row * p.row_bytes[sel]);
    const size_t units = cols >> 3;
    float sum = 0.0f;
    #pragma unroll 4
    for (size_t u = sub_lane; u < units; u += 8) {
        const uint4 q = w4[u];
        const float4 x0 = xs4[u * 2];
        const float4 x1 = xs4[u * 2 + 1];
        sum = fmaf(__uint_as_float(q.x << 16), x0.x, sum);
        sum = fmaf(__uint_as_float(q.x & 0xffff0000u), x0.y, sum);
        sum = fmaf(__uint_as_float(q.y << 16), x0.z, sum);
        sum = fmaf(__uint_as_float(q.y & 0xffff0000u), x0.w, sum);
        sum = fmaf(__uint_as_float(q.z << 16), x1.x, sum);
        sum = fmaf(__uint_as_float(q.z & 0xffff0000u), x1.y, sum);
        sum = fmaf(__uint_as_float(q.w << 16), x1.z, sum);
        sum = fmaf(__uint_as_float(q.w & 0xffff0000u), x1.w, sum);
    }
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) {
#if defined(__HIPCC__)
        sum += __shfl_xor(sum, off, 32);
#else
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
#endif
    }
    if (sub_lane == 0) p.out[sel][row] = sum;
}
// High-bandwidth decode(1) BF16 output projection (L.out: rows=H, cols=QW<=2048): LDS-cached input, 32 rows/block, 8 lanes/row.
__global__ void __launch_bounds__(256) ink_out_bf16(const uint8_t* w_base, size_t rows, size_t cols, size_t row_bytes,
                                                    const float* in, float* out) {
    __shared__ __align__(16) float xs[2048];
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    const size_t n4 = cols >> 2;
    for (size_t i = threadIdx.x; i < n4; i += 256) xs4[i] = in4[i];
    __syncthreads();
    const unsigned sub_lane = threadIdx.x & 7u;
    const size_t row = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_base + row * row_bytes);
    const size_t units = cols >> 3;
    float sum = 0.0f;
    #pragma unroll 4
    for (size_t u = sub_lane; u < units; u += 8) {
        const uint4 q = w4[u];
        const float4 x0 = xs4[u * 2];
        const float4 x1 = xs4[u * 2 + 1];
        sum = fmaf(__uint_as_float(q.x << 16), x0.x, sum);
        sum = fmaf(__uint_as_float(q.x & 0xffff0000u), x0.y, sum);
        sum = fmaf(__uint_as_float(q.y << 16), x0.z, sum);
        sum = fmaf(__uint_as_float(q.y & 0xffff0000u), x0.w, sum);
        sum = fmaf(__uint_as_float(q.z << 16), x1.x, sum);
        sum = fmaf(__uint_as_float(q.z & 0xffff0000u), x1.y, sum);
        sum = fmaf(__uint_as_float(q.w << 16), x1.z, sum);
        sum = fmaf(__uint_as_float(q.w & 0xffff0000u), x1.w, sum);
    }
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) {
#if defined(__HIPCC__)
        sum += __shfl_xor(sum, off, 32);
#else
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
#endif
    }
    if (sub_lane == 0) out[row] = sum;
}
// x[i] *= sigmoid(g[i]) (or writes directly to out_half as FP16 when given, skipping a separate cast_half launch)
__global__ void ink_gate(float* x, const float* g, size_t count, ink_half* out_half = nullptr) {
    if (out_half && (count & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0 && (reinterpret_cast<uintptr_t>(g) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(out_half) & 7) == 0) {
        const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i4 >= (count >> 2)) return;
        const float4 xv = reinterpret_cast<const float4*>(x)[i4];
        const float4 gv = reinterpret_cast<const float4*>(g)[i4];
        ink_half h[4] = {
            ink_to_half(xv.x / (1.0f + expf(-gv.x))),
            ink_to_half(xv.y / (1.0f + expf(-gv.y))),
            ink_to_half(xv.z / (1.0f + expf(-gv.z))),
            ink_to_half(xv.w / (1.0f + expf(-gv.w))),
        };
        reinterpret_cast<uint2*>(out_half)[i4] = *reinterpret_cast<const uint2*>(h);
        return;
    }
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float v = x[i] / (1.0f + expf(-g[i]));
        if (out_half) out_half[i] = ink_to_half(v);
        else x[i] = v;
    }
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
                                                           size_t capacity, size_t splits, float* part_ml, float* part_o,
                                                           const float* gate = nullptr, float* out = nullptr, uint32_t* attn_done = nullptr) {
    // (32-bit indices, 32-key chunks for 4x CU occupancy + single-warp online softmax with 2 fewer barriers per chunk)
    constexpr uint32_t D = 128, C = 32;
    __shared__ float qs[G][D], rs[G][16], probs[G][C], s_corr[G], s_rmax[G], s_rsum[G];
    if (at) position = size_t(*at);
    const uint32_t split = blockIdx.x, kvh = blockIdx.y, row = blockIdx.z, t = threadIdx.x, wave = t >> 5, lane = t & 31;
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
    const uint32_t key_group = t >> 3, sub = t & 7;
    const ink_half* vcol = cache_v + kvh * D + t;
    for (uint32_t chunk = split; chunk * C < keys; chunk += uint32_t(splits)) {
        uint32_t base = first_place + (chunk * C) % cap;
        if (base >= cap) base -= cap;
        const uint32_t count = min(C, keys - chunk * C);
        const bool contiguous = (base + count <= cap);
        for (uint32_t step = 0; step < count; step += 16) {
            const uint32_t local_k = step + key_group;
            const bool active = local_k < count;
            float dot[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) dot[g] = 0.0f;
            float rb0 = 0.0f, rb1 = 0.0f;
            if (active) {
                uint32_t place = base + local_k;
                if (!contiguous && place >= cap) place -= cap;
                const ink_half* kv = cache_k + size_t(place) * stride + kvh * D;
                float k_lo[8], k_hi[8];
                ink_load8(kv + sub * 8, k_lo);
                ink_load8(kv + 64 + sub * 8, k_hi);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    #pragma unroll
                    for (int g = 0; g < G; ++g)
                        dot[g] = fmaf(qs[g][sub * 8 + e], k_lo[e], fmaf(qs[g][64 + sub * 8 + e], k_hi[e], dot[g]));
                }
                const uint32_t j_cur = chunk * C + local_k;
                const uint32_t distance = uint32_t(pos - (first + j_cur));
                if (distance < extent) {
                    const uint32_t r0 = sub * 2, r1 = r0 + 1;
                    if (r0 < nrel) rb0 = rel_bias[distance * nrel + r0];
                    if (r1 < nrel) rb1 = rel_bias[distance * nrel + r1];
                }
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float dsum = dot[g];
                float bsum = rs[g][sub * 2] * rb0 + rs[g][sub * 2 + 1] * rb1;
                #pragma unroll
                for (int off = 4; off; off >>= 1) {
                    dsum += __shfl_xor(dsum, off, 32);
                    bsum += __shfl_xor(bsum, off, 32);
                }
                if (active && sub == 0) probs[g][local_k] = dsum * inv + bsum - sink[g];
            }
        }
        __syncthreads();
        // Single-warp online softmax over C = 32 keys (eliminates 2 block barriers per chunk)
        if (wave == 0) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const float lg = lane < count ? probs[g][lane] : -INFINITY;
                float tile_max = lg;
                #pragma unroll
                for (int off = 16; off; off >>= 1) tile_max = fmaxf(tile_max, __shfl_xor(tile_max, off, 32));
                const float next = fmaxf(run_max[g], tile_max);
                const float corr = run_max[g] == -INFINITY ? 0.0f : expf(run_max[g] - next);
                const float p = lg == -INFINITY ? 0.0f : expf(lg - next);
                probs[g][lane] = p;
                float psum = p;
                #pragma unroll
                for (int off = 16; off; off >>= 1) psum += __shfl_xor(psum, off, 32);
                if (lane == 0) {
                    s_corr[g] = corr;
                    s_rmax[g] = next;
                    s_rsum[g] = run_sum[g] * corr + psum;
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            run_max[g] = s_rmax[g];
            run_sum[g] = s_rsum[g];
            acc[g] *= s_corr[g];
        }
        if (contiguous) {
            const ink_half* vp = vcol + size_t(base) * stride;
            #pragma unroll 8
            for (uint32_t k = 0; k < count; ++k) {
                const float v = ink_from_half(vp[size_t(k) * stride]);
                #pragma unroll
                for (int g = 0; g < G; ++g) acc[g] = fmaf(probs[g][k], v, acc[g]);
            }
        } else {
            #pragma unroll 8
            for (uint32_t k = 0; k < count; ++k) {
                uint32_t place = base + k;
                if (place >= cap) place -= cap;
                const float v = ink_from_half(vcol[size_t(place) * stride]);
                #pragma unroll
                for (int g = 0; g < G; ++g) acc[g] = fmaf(probs[g][k], v, acc[g]);
            }
        }
        __syncthreads();
    }
    if (splits == 1 && out) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const size_t rh = size_t(row) * heads + kvh * G + g;
            const float mx = run_max[g];
            const float top = fmaxf(0.0f, mx);
            float total = expf(-top), value = 0.0f;
            if (mx != -INFINITY) {
                const float w = expf(mx - top);
                total += run_sum[g] * w;
                value = acc[g] * w;
            }
            out[rh * D + t] = value / total / (gate ? 1.0f + expf(-gate[rh * D + t]) : 1.0f);
        }
        return;
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t at_part = (size_t(row) * heads + kvh * G + g) * splits + split;
        if (t == 0) {
            ink_agent_store(&part_ml[at_part * 2], run_max[g]);
            ink_agent_store(&part_ml[at_part * 2 + 1], run_sum[g]);
        }
        ink_agent_store(&part_o[at_part * D + t], acc[g]);
    }
    if (!out || !attn_done) return;
    ink_agent_release();
    __syncthreads();
    __shared__ bool last_split;
    const size_t done_idx = size_t(row) * kv_heads + kvh;
    if (t == 0) last_split = atomicAdd(&attn_done[done_idx], 1u) == uint32_t(splits - 1);
    __syncthreads();
    if (!last_split) return;
    ink_agent_acquire();
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t rh = size_t(row) * heads + kvh * G + g;
        float top = 0.0f;
        for (size_t s = 0; s < splits; ++s) top = fmaxf(top, ink_agent_load(&part_ml[(rh * splits + s) * 2]));
        float total = expf(-top), value = 0.0f;
        for (size_t s = 0; s < splits; ++s) {
            const float mx = ink_agent_load(&part_ml[(rh * splits + s) * 2]);
            if (mx == -INFINITY) continue;
            const float w = expf(mx - top);
            total += ink_agent_load(&part_ml[(rh * splits + s) * 2 + 1]) * w;
            value += ink_agent_load(&part_o[(rh * splits + s) * D + t]) * w;
        }
        out[rh * D + t] = value / total / (gate ? 1.0f + expf(-gate[rh * D + t]) : 1.0f);
    }
    __syncthreads();
    if (t == 0) attn_done[done_idx] = 0u;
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
    constexpr float log2e = 1.4426950408889634f;
    const float inv_l2 = inv * log2e;
    for (size_t kb = key_begin; kb < key_end; kb += KT) {
        // the tile's K rows and V columns (kb_mod hoisted out of inner loop)
        const size_t kb_mod = kb % capacity;
        for (size_t idx = threadIdx.x; idx < KT * D / 8; idx += blockDim.x) {
            const size_t key = idx / (D / 8), c = (idx % (D / 8)) * 8;
            Half8 v8{}, k8{};
            if (kb + key < key_end) {
                const size_t at = (ink_wrap(kb_mod + key, capacity) * kv_heads + kvh) * D + c;
                k8 = *reinterpret_cast<const Half8*>(cache_k + at);
                v8 = *reinterpret_cast<const Half8*>(cache_v + at);
            }
            *reinterpret_cast<Half8*>(kt + key * KS + c) = k8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) vt[(c + j) * VS + key] = v8[j];
        }
        // skip causal-masked tiles for earlier waves (all waves still participate in tile load & barrier)
        const bool wave_active = row0 < rows && kb <= position + min(row0 + 15, rows - 1);
        const long long dmin = (long long)(position + row0) - (long long)kb - (long long)(KT - 1);
        const bool biased = wave_active && dmin < (long long)extent;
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
            for (int i = 0; i < 8; ++i) bias[((lane / 16) * 8 + i) * TS + t * 16 + lane % 16] = c[i] * log2e;
        }
        __syncthreads();
        if (wave_active) {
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
                const float sink_l2 = sink[i] * log2e;
                float mx = -INFINITY;
                #pragma unroll
                for (int n = 0; n < int(KT / 16); ++n) {
                    const size_t N = n * 16 + lane % 16, kpos = kb + N;
                    const bool valid = row0 + M < rows && kpos <= qpos && (!window || qpos - kpos < window);
                    const float logit = valid ? sc[n][i] * inv_l2 + (biased ? bias[M * TS + KT - 1 + M - N] : 0.0f) - sink_l2 : -INFINITY;
                    sc[n][i] = logit;
                    mx = fmaxf(mx, logit);
                }
                #pragma unroll
                for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
                tile_max[i] = mx;
            }
            // bias/probs are strictly per-wave (wave32 SIMD lockstep: no workgroup __syncthreads needed!)
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const size_t M = (lane / 16) * 8 + i;
                const float next = fmaxf(run_max[i], tile_max[i]), correction = exp2f(run_max[i] - next);
                float sum = 0.0f;
                #pragma unroll
                for (int n = 0; n < int(KT / 16); ++n) {
                    const float p = exp2f(sc[n][i] - next);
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
            __builtin_amdgcn_wave_barrier();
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
    const __half2 h = floats_to_half2_rn_sat(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// c += a . b: mma.sync m16n8k16, FP16 operands, F32 sums (a: rows g and g + 8, columns 2t, 2t + 1 and 8 on; b and c: column g, 2t)
__device__ __forceinline__ void ink_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800   // (sm_75 has no m16n8k16: ink_attention_mma and ink_experts_mma are launched only where the device has mma_f16)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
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
__device__ __forceinline__ void ink_route_row(const float* l, const float* bias, size_t experts, size_t used, float scale,
                                              int32_t* selected, float* weights, uint32_t* counts = nullptr, bool agent_coherent = false) {
    __shared__ float scores[256], probs[256];
    __shared__ float chosen[16];
    __shared__ int chosen_index[16];
    for (size_t e = threadIdx.x; e < experts; e += blockDim.x) {
        const float lv = agent_coherent ? ink_agent_load(l + e) : l[e];
        const float prob = 1.0f / (1.0f + expf(-lv));
        probs[e] = prob;
        scores[e] = prob + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();
    for (size_t e = threadIdx.x; e < experts; e += blockDim.x) {
        const float score = scores[e];
        size_t rank = 0;
        for (size_t f = 0; f < experts; ++f) rank += scores[f] > score || (scores[f] == score && f < e);
        if (rank < used) { chosen[rank] = probs[e]; chosen_index[rank] = int(e); }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (size_t k = 0; k < used; ++k) sum += chosen[k];
        const float inv_sum = scale / (sum + 1e-20f);
        for (size_t k = 0; k < used; ++k) {
            const int32_t idx = int32_t(chosen_index[k]);
            selected[k] = idx;
            weights[k] = chosen[k] * inv_sum;
            if (counts) counts[idx] += 1u;
        }
    }
}
__global__ void __launch_bounds__(256) ink_route(const float* logits, const float* bias, size_t experts, size_t used, float scale,
                                                 int32_t* selected, float* weights) {
    ink_route_row(logits + size_t(blockIdx.x) * experts, bias, experts, used, scale, selected + blockIdx.x * used, weights + blockIdx.x * used);
}
// Warp-collaborative Q8_0 quantization of one 32-element group (bit-identical to gemv_q8_group, 10x faster than 1-thread serial).
#if defined(__HIPCC__)
__device__ __forceinline__ void ink_q8_group_warp(const float* src32, unsigned lane, uint32_t* dst8, float* dst_d, float* dst_xs) {
    const float v = src32[lane];
    float top = fabsf(v);
    #pragma unroll
    for (int off = 16; off; off >>= 1) top = fmaxf(top, __shfl_xor(top, off, 32));
    const float inv = top > 0.0f ? 127.0f / top : 0.0f;
    const uint32_t b0 = uint32_t(int(rintf(v * inv)) & 255);
    const uint32_t b1 = __shfl_xor(b0, 1, 32) & 255u;
    const uint32_t b2 = __shfl_xor(b0, 2, 32) & 255u;
    const uint32_t b3 = __shfl_xor(b0, 3, 32) & 255u;
    if ((lane & 3u) == 0) dst8[lane >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (dst_xs) {
        float s = v;
        #pragma unroll
        for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) *dst_xs = s;
    }
    if (lane == 0) *dst_d = top / 127.0f;
}
// On HIP/RDNA4: 2 experts per block of 128 threads (64 blocks = 100% CU saturation on R9700, 64 lanes/expert),
// warp-parallel Q8 pre-quantization of `in -> q8_in` across 72 warps in parallel with the router dot product.
__global__ void __launch_bounds__(128) ink_router_route(const float* router, size_t experts, size_t hidden, const float* in, float* logits,
                                                        const float* bias, size_t used, float scale, int32_t* selected, float* weights,
                                                        uint32_t* done, uint32_t* counts, uint32_t* q8_in) {
    __shared__ float wsum[2][2];
    const size_t n4 = hidden >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    const size_t sub_e = threadIdx.x >> 6, sub_lane = threadIdx.x & 63, e = size_t(blockIdx.x) * 2 + sub_e;
    if (q8_in && sub_lane < 32) {
        const size_t groups = hidden >> 5;
        const size_t g = size_t(blockIdx.x) * 2 + sub_e;
        if (g < groups) {
            uint32_t* xq = q8_in;
            float* xd = reinterpret_cast<float*>(q8_in + (hidden >> 2));
            float* xs_sum = xd + groups;
            ink_q8_group_warp(in + g * 32, unsigned(sub_lane), xq + g * 8, xd + g, xs_sum + g);
        }
    }
    if (e < experts) {
        const float4* w4 = reinterpret_cast<const float4*>(router + e * hidden);
        float sum = 0.0f;
        for (size_t c = sub_lane; c < n4; c += 64) {
            const float4 a = w4[c], x = in4[c];
            sum = fmaf(a.x, x.x, fmaf(a.y, x.y, fmaf(a.z, x.z, fmaf(a.w, x.w, sum))));
        }
        #pragma unroll
        for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if ((sub_lane & 31) == 0) wsum[sub_e][sub_lane >> 5] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 2) {
        const size_t ee = size_t(blockIdx.x) * 2 + threadIdx.x;
        if (ee < experts) ink_agent_store(logits + ee, wsum[threadIdx.x][0] + wsum[threadIdx.x][1]);
    }
    ink_agent_release();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    ink_agent_acquire();
    ink_route_row(logits, bias, experts, used, scale, selected, weights, counts, true);
    __syncthreads();
    if (threadIdx.x == 0) *done = 0;
}
#else
__global__ void __launch_bounds__(256) ink_router_route(const float* router, size_t experts, size_t hidden, const float* in, float* logits,
                                                        const float* bias, size_t used, float scale, int32_t* selected, float* weights,
                                                        uint32_t* done, uint32_t* counts, uint32_t* q8_in) {
    (void)q8_in;
    extern __shared__ __align__(16) float ink_router_xs[];
    const size_t n4 = hidden >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* xs4 = reinterpret_cast<float4*>(ink_router_xs);
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) xs4[i] = in4[i];
    __syncthreads();
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32, e = size_t(blockIdx.x) * 8 + wave;
    if (e < experts) {
        const float4* w4 = reinterpret_cast<const float4*>(router + e * hidden);
        float sum = 0.0f;
        for (size_t c = lane; c < n4; c += 32) {
            const float4 a = w4[c], x = xs4[c];
            sum += a.x * x.x + a.y * x.y + a.z * x.z + a.w * x.w;
        }
        for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if (lane == 0) ink_agent_store(logits + e, sum);
    }
    ink_agent_release();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    ink_agent_acquire();
    ink_route_row(logits, bias, experts, used, scale, selected, weights, counts, true);
    __syncthreads();
    if (threadIdx.x == 0) *done = 0;
}
#endif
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
// Fast decode NVFP4 & Q8_0 experts on HIP/RDNA4:
// Zero LDS for activations (pre-quantized Q8_0 in L2 via ink_router_route / fused into situ epilogue),
// hardware v_perm_b32 + sdot4 for NVFP4 (zero LDS LUT bank conflicts, 600 GB/s class), exact LANES=8/4 matching cols.
#if defined(__HIPCC__)
__host__ __device__ __forceinline__ size_t ink_q8_vec_words(size_t cols) {
    return ((cols >> 2) + (cols >> 4) + 3u) & ~size_t(3u);
}
__device__ __forceinline__ uint32_t ink_e2m1_s8x4(uint32_t nibbles) {
    const uint32_t sel = nibbles & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
    const uint32_t mask = ((nibbles & 0x08080808u) >> 3) * 255u;
    return (neg & mask) | (pos & ~mask);
}
__device__ __forceinline__ int ink_nvfp4_sub_dot(uint32_t c0, uint32_t c1, const uint4& xv) {
    int isum = gemv_dot_s8s8(ink_e2m1_s8x4(c0), xv.x, 0);
    isum = gemv_dot_s8s8(ink_e2m1_s8x4(c0 >> 4), xv.z, isum);
    isum = gemv_dot_s8s8(ink_e2m1_s8x4(c1), xv.y, isum);
    isum = gemv_dot_s8s8(ink_e2m1_s8x4(c1 >> 4), xv.w, isum);
    return isum;
}
template<int LANES>
__device__ __forceinline__ float ink_nvfp4_sdot4_hip(const uint8_t* w, size_t cols, const uint32_t* xq, const float* xd, unsigned sub_lane) {
    float sum = 0.0f;
    // Process 32 elements (2 NVFP4 subs = 16 bytes of codes + 2 scale bytes) per iteration, sharing one Q8 xd scale.
    const size_t groups32 = cols >> 5;
    for (size_t g32 = sub_lane; g32 < groups32; g32 += LANES) {
        const uint8_t* b = w + (g32 >> 1) * ink_nvfp4_block;
        const size_t half = g32 & 1;
        uint4 c;
        memcpy(&c, b + 4 + half * 16, 16);
        const uint8_t s0 = b[half * 2], s1 = b[half * 2 + 1];
        const uint4 xv0 = *reinterpret_cast<const uint4*>(xq + g32 * 8);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(xq + g32 * 8 + 4);
        const float xdv = xd[g32];
        const float p0 = float(ink_nvfp4_sub_dot(c.x, c.y, xv0)) * ink_ue4m3(s0);
        const float p1 = float(ink_nvfp4_sub_dot(c.z, c.w, xv1)) * ink_ue4m3(s1);
        sum = fmaf(p0 + p1, xdv, sum);
    }
    return sum;
}
template<int LANES>
__global__ void __launch_bounds__(256) ink_experts_nvfp4_sdot4(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                               const float* scale, const int32_t* selected, size_t used,
                                                               const uint32_t* q8_base, bool shared_input, float* out) {
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & (LANES - 1);
    const size_t rows_per_block = blockDim.x / LANES;
    const size_t row = size_t(blockIdx.x) * rows_per_block + (threadIdx.x / LANES);
    if (!base) { if (sub_lane == 0 && row < rows) out[pair * rows + row] = 0.0f; return; }
    const uint32_t* q8 = q8_base + (shared_input ? pair / used : pair) * ink_q8_vec_words(cols);
    const float* xd = reinterpret_cast<const float*>(q8 + (cols >> 2));
    float sum = row < rows ? ink_nvfp4_sdot4_hip<LANES>(base + row * row_bytes, cols, q8, xd, sub_lane) : 0.0f;
    #pragma unroll
    for (unsigned off = LANES / 2; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (sub_lane == 0 && row < rows) out[pair * rows + row] = sum * (scale ? scale[e] : 1.0f);
}
__global__ void __launch_bounds__(256) ink_experts_situ_nvfp4_sdot4(const uint8_t* const* experts, size_t ffn, size_t cols, size_t row_bytes,
                                                                    const float* scale, const int32_t* selected, size_t used,
                                                                    const uint32_t* q8_in, float beta, float linear_beta, float* act,
                                                                    uint32_t* q8_act, size_t ffn_full, size_t gate_row0) {
    __shared__ float act_grp[32];
    (void)used;
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const unsigned local_r = threadIdx.x >> 3;
    const size_t c = size_t(blockIdx.x) * 32 + local_r;
    if (!base) {
        if (sub_lane == 0 && c < ffn) {
            if (act) act[pair * ffn + c] = 0.0f;
            act_grp[local_r] = 0.0f;
        }
        if (q8_act) {
            __syncthreads();
            if (threadIdx.x < 32) {
                uint32_t* dst = q8_act + pair * ink_q8_vec_words(ffn);
                float* dxd = reinterpret_cast<float*>(dst + (ffn >> 2));
                float* dxs = dxd + (ffn >> 5);
                ink_q8_group_warp(act_grp, threadIdx.x, dst + blockIdx.x * 8, dxd + blockIdx.x, dxs + blockIdx.x);
            }
        }
        return;
    }
    const float* xd = reinterpret_cast<const float*>(q8_in + (cols >> 2));
    float g = 0.0f, u = 0.0f;
    if (c < ffn) {
        // Interleave gate & up in 32-element (2-sub, 16-byte) steps: reads q8_in & xd once, halves weight load count
        const uint8_t* wg = base + (gate_row0 + c) * row_bytes;
        const uint8_t* wu = base + (ffn_full + gate_row0 + c) * row_bytes;
        const size_t groups32 = cols >> 5;
        for (size_t g32 = sub_lane; g32 < groups32; g32 += 8) {
            const size_t blk_off = (g32 >> 1) * ink_nvfp4_block, half = g32 & 1;
            const uint8_t* bg = wg + blk_off;
            const uint8_t* bu = wu + blk_off;
            uint4 cg, cu;
            memcpy(&cg, bg + 4 + half * 16, 16);
            memcpy(&cu, bu + 4 + half * 16, 16);
            const uint8_t sg0 = bg[half * 2], sg1 = bg[half * 2 + 1];
            const uint8_t su0 = bu[half * 2], su1 = bu[half * 2 + 1];
            const uint4 xv0 = *reinterpret_cast<const uint4*>(q8_in + g32 * 8);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(q8_in + g32 * 8 + 4);
            const float xdv = xd[g32];
            const float gp = float(ink_nvfp4_sub_dot(cg.x, cg.y, xv0)) * ink_ue4m3(sg0) +
                             float(ink_nvfp4_sub_dot(cg.z, cg.w, xv1)) * ink_ue4m3(sg1);
            const float up = float(ink_nvfp4_sub_dot(cu.x, cu.y, xv0)) * ink_ue4m3(su0) +
                             float(ink_nvfp4_sub_dot(cu.z, cu.w, xv1)) * ink_ue4m3(su1);
            g = fmaf(gp, xdv, g);
            u = fmaf(up, xdv, u);
        }
    }
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) { g += __shfl_xor(g, off, 32); u += __shfl_xor(u, off, 32); }
    if (sub_lane == 0 && c < ffn) {
        const float factor = scale ? scale[e] : 1.0f;
        g *= factor;
        u *= factor;
        const float a = beta * tanhf(g / beta) / (1.0f + expf(-g));
        const float val = a * (linear_beta > 0.0f ? linear_beta * tanhf(u / linear_beta) : u);
        if (act) act[pair * ffn + c] = val;
        if (q8_act) act_grp[local_r] = val;
    }
    if (q8_act) {
        __syncthreads();
        if (threadIdx.x < 32) {
            uint32_t* dst = q8_act + pair * ink_q8_vec_words(ffn);
            float* dxd = reinterpret_cast<float*>(dst + (ffn >> 2));
            float* dxs = dxd + (ffn >> 5);
            ink_q8_group_warp(act_grp, threadIdx.x, dst + blockIdx.x * 8, dxd + blockIdx.x, dxs + blockIdx.x);
        }
    }
}
// Zero-LDS Q8_0 gate/up+SITU reading pre-quantized L2-cached q8_in (and optionally writing q8_act for zero-LDS down).
__global__ void __launch_bounds__(256) ink_experts_situ_q8_preq(const uint8_t* const* experts, size_t ffn, size_t cols, size_t row_bytes,
                                                                const float* scale, const int32_t* selected, size_t used, const uint32_t* q8_in,
                                                                float beta, float linear_beta, float* act, uint32_t* q8_act,
                                                                size_t ffn_full, size_t gate_row0) {
    __shared__ float act_grp[32];
    (void)used;
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const unsigned local_r = threadIdx.x >> 3;
    const size_t c = size_t(blockIdx.x) * 32 + local_r;
    if (!base) {
        if (sub_lane == 0 && c < ffn) {
            if (act) act[pair * ffn + c] = 0.0f;
            act_grp[local_r] = 0.0f;
        }
        if (q8_act) {
            __syncthreads();
            if (threadIdx.x < 32) {
                uint32_t* dst = q8_act + pair * ink_q8_vec_words(ffn);
                float* dxd = reinterpret_cast<float*>(dst + (ffn >> 2));
                float* dxs = dxd + (ffn >> 5);
                ink_q8_group_warp(act_grp, threadIdx.x, dst + blockIdx.x * 8, dxd + blockIdx.x, dxs + blockIdx.x);
            }
        }
        return;
    }
    const size_t groups = cols >> 5;
    const uint32_t* xq = q8_in;
    const float* xd = reinterpret_cast<const float*>(q8_in + (cols >> 2));
    const float* xs_sum = xd + groups;
    const GemvQ8Input qin{xq, xd, xs_sum, 0};
    float gsum = 0.0f, usum = 0.0f;
    if (c < ffn) {
        const uint8_t* wg = base + (gate_row0 + c) * row_bytes;
        const uint8_t* wu = base + (ffn_full + gate_row0 + c) * row_bytes;
        for (size_t u = sub_lane; u < groups; u += 8) {
            float rg[1], ru[1];
            GemvQ8<8>::template dots<1, 0>(wg, u, qin, rg);
            GemvQ8<8>::template dots<1, 0>(wu, u, qin, ru);
            gsum += rg[0];
            usum += ru[0];
        }
    }
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) { gsum += __shfl_xor(gsum, off, 32); usum += __shfl_xor(usum, off, 32); }
    if (sub_lane == 0 && c < ffn) {
        const float factor = scale ? scale[e] : 1.0f;
        gsum *= factor;
        usum *= factor;
        const float a = beta * tanhf(gsum / beta) / (1.0f + expf(-gsum));
        const float val = a * (linear_beta > 0.0f ? linear_beta * tanhf(usum / linear_beta) : usum);
        if (act) act[pair * ffn + c] = val;
        if (q8_act) act_grp[local_r] = val;
    }
    if (q8_act) {
        __syncthreads();
        if (threadIdx.x < 32) {
            uint32_t* dst = q8_act + pair * ink_q8_vec_words(ffn);
            float* dxd = reinterpret_cast<float*>(dst + (ffn >> 2));
            float* dxs = dxd + (ffn >> 5);
            ink_q8_group_warp(act_grp, threadIdx.x, dst + blockIdx.x * 8, dxd + blockIdx.x, dxs + blockIdx.x);
        }
    }
}
template<int LANES>
__global__ void __launch_bounds__(256) ink_experts_q8_preq(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                           const float* scale, const int32_t* selected, size_t used,
                                                           const uint32_t* q8_base, bool shared_input, float* out) {
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & (LANES - 1);
    const size_t rows_per_block = blockDim.x / LANES;
    const size_t row = size_t(blockIdx.x) * rows_per_block + (threadIdx.x / LANES);
    if (!base) { if (sub_lane == 0 && row < rows) out[pair * rows + row] = 0.0f; return; }
    const size_t groups = cols >> 5;
    const uint32_t* q8 = q8_base + (shared_input ? pair / used : pair) * ink_q8_vec_words(cols);
    const float* xd = reinterpret_cast<const float*>(q8 + (cols >> 2));
    const float* xs_sum = xd + groups;
    const GemvQ8Input qin{q8, xd, xs_sum, 0};
    float sum = 0.0f;
    if (row < rows) {
        const uint8_t* w = base + row * row_bytes;
        for (size_t u = sub_lane; u < groups; u += LANES) {
            float r[1];
            GemvQ8<8>::template dots<1, 0>(w, u, qin, r);
            sum += r[0];
        }
    }
    #pragma unroll
    for (unsigned off = LANES / 2; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (sub_lane == 0 && row < rows) out[pair * rows + row] = sum * (scale ? scale[e] : 1.0f);
}
// Grouped multi-row (rows <= 8) fused gate+up+SITU+Q8-quantize for NVFP4 (40) & Q8_0 (8) on HIP/RDNA4:
// Reads each active expert's weights ONCE for all tokens (1..8) selecting it, with zero input LDS staging,
// and quantizes the 32-channel SITU outputs directly into q8_act in parallel across warps.
template<int kind>
__global__ void __launch_bounds__(256) ink_experts_grouped_situ_sdot4(
    const uint8_t* const* experts, size_t ffn, size_t cols, size_t row_bytes, const float* scale,
    const int32_t* starts, const int32_t* order, size_t used, const uint32_t* q8_in,
    float beta, float linear_beta, uint32_t* q8_act, size_t ffn_full, size_t gate_row0) {
    const size_t e = blockIdx.y;
    const int32_t begin = starts[e], end = starts[e + 1];
    const int32_t cnt = end - begin;
    if (cnt <= 0) return;
    __shared__ int32_t s_tok[8];
    __shared__ float act_grp[8][32];
    if (threadIdx.x < uint32_t(cnt)) s_tok[threadIdx.x] = int32_t(size_t(order[begin + int32_t(threadIdx.x)]) / used);
    __syncthreads();
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const unsigned local_r = threadIdx.x >> 3;
    const size_t c = size_t(blockIdx.x) * 32 + local_r;
    const size_t nb = cols >> 5;
    float g[8], u[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { g[t] = 0.0f; u[t] = 0.0f; }
    if (base && c < ffn) {
        const uint8_t* wg = base + (gate_row0 + c) * row_bytes;
        const uint8_t* wu = base + (ffn_full + gate_row0 + c) * row_bytes;
        if constexpr (kind == 40) {
            const size_t subs = cols >> 4;
            for (size_t sub = sub_lane; sub < subs; sub += 8) {
                const size_t blk_off = (sub >> 2) * ink_nvfp4_block, s = sub & 3;
                const uint8_t* bg = wg + blk_off;
                const uint8_t* bu = wu + blk_off;
                const uint32_t* cpg = reinterpret_cast<const uint32_t*>(bg + 4 + s * 8);
                const uint32_t* cpu = reinterpret_cast<const uint32_t*>(bu + 4 + s * 8);
                const uint32_t cg0 = cpg[0], cg1 = cpg[1], cu0 = cpu[0], cu1 = cpu[1];
                const uint32_t wg0 = ink_e2m1_s8x4(cg0), wg1 = ink_e2m1_s8x4(cg0 >> 4);
                const uint32_t wg2 = ink_e2m1_s8x4(cg1), wg3 = ink_e2m1_s8x4(cg1 >> 4);
                const uint32_t wu0 = ink_e2m1_s8x4(cu0), wu1 = ink_e2m1_s8x4(cu0 >> 4);
                const uint32_t wu2 = ink_e2m1_s8x4(cu1), wu3 = ink_e2m1_s8x4(cu1 >> 4);
                const float sg = ink_ue4m3(bg[s]), su = ink_ue4m3(bu[s]);
                const size_t b = sub >> 1, half_off = (sub & 1) << 2;
                for (int t = 0; t < cnt; ++t) {
                    const uint32_t* xb = q8_in + (size_t(s_tok[t]) * nb + b) * 9;
                    const uint32_t x0 = xb[half_off + 0], x1 = xb[half_off + 1];
                    const uint32_t x2 = xb[half_off + 2], x3 = xb[half_off + 3];
                    const float xd = __uint_as_float(xb[8]);
                    int ig = gemv_dot_s8s8(wg0, x0, 0);
                    ig = gemv_dot_s8s8(wg1, x2, ig);
                    ig = gemv_dot_s8s8(wg2, x1, ig);
                    ig = gemv_dot_s8s8(wg3, x3, ig);
                    int iu = gemv_dot_s8s8(wu0, x0, 0);
                    iu = gemv_dot_s8s8(wu1, x2, iu);
                    iu = gemv_dot_s8s8(wu2, x1, iu);
                    iu = gemv_dot_s8s8(wu3, x3, iu);
                    g[t] = fmaf(float(ig), sg * xd, g[t]);
                    u[t] = fmaf(float(iu), su * xd, u[t]);
                }
            }
        } else {
            for (size_t b = sub_lane; b < nb; b += 8) {
                const uint8_t* bg = wg + b * 34;
                const uint8_t* bu = wu + b * 34;
                const float dg = half_at(bg), du = half_at(bu);
                const uint16_t* pg = reinterpret_cast<const uint16_t*>(bg + 2);
                const uint16_t* pu = reinterpret_cast<const uint16_t*>(bu + 2);
                int32_t wqg[8], wqu[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    wqg[k] = int32_t(uint32_t(pg[2 * k]) | (uint32_t(pg[2 * k + 1]) << 16));
                    wqu[k] = int32_t(uint32_t(pu[2 * k]) | (uint32_t(pu[2 * k + 1]) << 16));
                }
                for (int t = 0; t < cnt; ++t) {
                    const uint32_t* xb = q8_in + (size_t(s_tok[t]) * nb + b) * 9;
                    int ig = 0, iu = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int32_t xv = int32_t(xb[k]);
                        ig = gemv_dot_s8s8(wqg[k], xv, ig);
                        iu = gemv_dot_s8s8(wqu[k], xv, iu);
                    }
                    const float xd = __uint_as_float(xb[8]);
                    g[t] = fmaf(dg * xd, float(ig), g[t]);
                    u[t] = fmaf(du * xd, float(iu), u[t]);
                }
            }
        }
    }
    const float factor = scale ? scale[e] : 1.0f;
    for (int t = 0; t < cnt; ++t) {
        float gv = g[t], uv = u[t];
        #pragma unroll
        for (unsigned off = 4; off; off >>= 1) {
            gv += __shfl_xor(gv, off, 32);
            uv += __shfl_xor(uv, off, 32);
        }
        if (sub_lane == 0) {
            float val = 0.0f;
            if (base && c < ffn) {
                gv *= factor;
                uv *= factor;
                const float a = beta * tanhf(gv / beta) / (1.0f + expf(-gv));
                val = a * (linear_beta > 0.0f ? linear_beta * tanhf(uv / linear_beta) : uv);
            }
            act_grp[t][local_r] = val;
        }
    }
    __syncthreads();
    const int warp = int(threadIdx.x >> 5);
    const uint32_t lane = uint32_t(threadIdx.x & 31);
    if (warp < cnt) {
        const float v = act_grp[warp][lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float d = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * inv)));
        const uint32_t b0 = uint32_t(uint8_t(int8_t(q)));
        const uint32_t b1 = uint32_t(__shfl_xor(int(b0), 1, 32)) & 0xFFu;
        const uint32_t b2 = uint32_t(__shfl_xor(int(b0), 2, 32)) & 0xFFu;
        const uint32_t b3 = uint32_t(__shfl_xor(int(b0), 3, 32)) & 0xFFu;
        const size_t nb_ffn = ffn >> 5;
        const size_t sorted_pair = size_t(begin + warp);
        uint32_t* dst = q8_act + (sorted_pair * nb_ffn + size_t(blockIdx.x)) * 9;
        if ((lane & 3u) == 0) dst[lane >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (lane == 0) dst[8] = __float_as_uint(d);
    }
}
// Grouped multi-row (rows <= 8) down projection for NVFP4 (40) & Q8_0 (8) on HIP/RDNA4:
// Reads each active expert's down weights ONCE for all tokens (1..8) selecting it, writing unsorted expert_out directly.
template<int kind>
__global__ void __launch_bounds__(256) ink_experts_grouped_down_sdot4(
    const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes, const float* scale,
    const int32_t* starts, const int32_t* order, const uint32_t* q8_act, float* out) {
    const size_t e = blockIdx.y;
    const int32_t begin = starts[e], end = starts[e + 1];
    const int32_t cnt = end - begin;
    if (cnt <= 0) return;
    __shared__ int32_t s_ord[8];
    if (threadIdx.x < uint32_t(cnt)) s_ord[threadIdx.x] = order[begin + int32_t(threadIdx.x)];
    __syncthreads();
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t row = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    const size_t nb = cols >> 5;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (base && row < rows) {
        const uint8_t* w = base + row * row_bytes;
        if constexpr (kind == 40) {
            const size_t subs = cols >> 4;
            for (size_t sub = sub_lane; sub < subs; sub += 8) {
                const uint8_t* b = w + (sub >> 2) * ink_nvfp4_block;
                const size_t s = sub & 3;
                const uint32_t* cp = reinterpret_cast<const uint32_t*>(b + 4 + s * 8);
                const uint32_t c0 = cp[0], c1 = cp[1];
                const uint32_t w0 = ink_e2m1_s8x4(c0), w1 = ink_e2m1_s8x4(c0 >> 4);
                const uint32_t w2 = ink_e2m1_s8x4(c1), w3 = ink_e2m1_s8x4(c1 >> 4);
                const float sw = ink_ue4m3(b[s]);
                const size_t blk = sub >> 1, half_off = (sub & 1) << 2;
                for (int t = 0; t < cnt; ++t) {
                    const uint32_t* xb = q8_act + (size_t(begin + t) * nb + blk) * 9;
                    const uint32_t x0 = xb[half_off + 0], x1 = xb[half_off + 1];
                    const uint32_t x2 = xb[half_off + 2], x3 = xb[half_off + 3];
                    const float xd = __uint_as_float(xb[8]);
                    int isum = gemv_dot_s8s8(w0, x0, 0);
                    isum = gemv_dot_s8s8(w1, x2, isum);
                    isum = gemv_dot_s8s8(w2, x1, isum);
                    isum = gemv_dot_s8s8(w3, x3, isum);
                    acc[t] = fmaf(float(isum), sw * xd, acc[t]);
                }
            }
        } else {
            for (size_t b = sub_lane; b < nb; b += 8) {
                const uint8_t* blk = w + b * 34;
                const float dw = half_at(blk);
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 2);
                int32_t wq[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) wq[k] = int32_t(uint32_t(p16[2 * k]) | (uint32_t(p16[2 * k + 1]) << 16));
                for (int t = 0; t < cnt; ++t) {
                    const uint32_t* xb = q8_act + (size_t(begin + t) * nb + b) * 9;
                    int isum = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) isum = gemv_dot_s8s8(wq[k], int32_t(xb[k]), isum);
                    acc[t] = fmaf(dw * __uint_as_float(xb[8]), float(isum), acc[t]);
                }
            }
        }
    }
    const float factor = scale ? scale[e] : 1.0f;
    for (int t = 0; t < cnt; ++t) {
        float v = acc[t];
        #pragma unroll
        for (unsigned off = 4; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (sub_lane == 0 && row < rows) out[size_t(s_ord[t]) * rows + row] = base ? v * factor : 0.0f;
    }
}
#endif
// Vectorized BF16 (kind 30) decode experts: 16B uint4 (8 BF16) weight loads + float4 inputs, 8 lanes/row (32 rows/block), zero LDS.
__device__ __forceinline__ float ink_bf16_dot8_vec(const uint4* w8, const float4* x4, size_t n8, unsigned sub_lane) {
    float s = 0.0f;
    for (size_t k = sub_lane; k < n8; k += 8) {
        const uint4 raw = w8[k];
        const float4 a = x4[2 * k], b = x4[2 * k + 1];
        s = fmaf(__uint_as_float((raw.x & 0xFFFFu) << 16), a.x, s);
        s = fmaf(__uint_as_float(raw.x & 0xFFFF0000u), a.y, s);
        s = fmaf(__uint_as_float((raw.y & 0xFFFFu) << 16), a.z, s);
        s = fmaf(__uint_as_float(raw.y & 0xFFFF0000u), a.w, s);
        s = fmaf(__uint_as_float((raw.z & 0xFFFFu) << 16), b.x, s);
        s = fmaf(__uint_as_float(raw.z & 0xFFFF0000u), b.y, s);
        s = fmaf(__uint_as_float((raw.w & 0xFFFFu) << 16), b.z, s);
        s = fmaf(__uint_as_float(raw.w & 0xFFFF0000u), b.w, s);
    }
    return s;
}
__global__ void __launch_bounds__(256) ink_experts_bf16_vec(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                            const float* scale, const int32_t* selected, size_t used,
                                                            const float* in, bool shared_input, float* out) {
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t row = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (!base) { if (sub_lane == 0 && row < rows) out[pair * rows + row] = 0.0f; return; }
    const float4* x4 = reinterpret_cast<const float4*>(in + (shared_input ? pair / used : pair) * cols);
    float sum = row < rows ? ink_bf16_dot8_vec(reinterpret_cast<const uint4*>(base + row * row_bytes), x4, cols >> 3, sub_lane) : 0.0f;
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (sub_lane == 0 && row < rows) out[pair * rows + row] = sum * (scale ? scale[e] : 1.0f);
}
__global__ void __launch_bounds__(256) ink_experts_situ_bf16_vec(const uint8_t* const* experts, size_t ffn, size_t cols, size_t row_bytes,
                                                                 const float* scale, const int32_t* selected, size_t used,
                                                                 const float* in, float beta, float linear_beta, float* act,
                                                                 size_t ffn_full, size_t gate_row0) {
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t c = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (!base) { if (sub_lane == 0 && c < ffn) act[pair * ffn + c] = 0.0f; return; }
    const float4* x4 = reinterpret_cast<const float4*>(in + (pair / used) * cols);
    const size_t n8 = cols >> 3;
    float g = 0.0f, u = 0.0f;
    if (c < ffn) {
        const uint4* wg = reinterpret_cast<const uint4*>(base + (gate_row0 + c) * row_bytes);
        const uint4* wu = reinterpret_cast<const uint4*>(base + (ffn_full + gate_row0 + c) * row_bytes);
        for (size_t k = sub_lane; k < n8; k += 8) {
            const uint4 rg = wg[k], ru = wu[k];
            const float4 a = x4[2 * k], b = x4[2 * k + 1];
            g = fmaf(__uint_as_float((rg.x & 0xFFFFu) << 16), a.x, g);
            g = fmaf(__uint_as_float(rg.x & 0xFFFF0000u), a.y, g);
            g = fmaf(__uint_as_float((rg.y & 0xFFFFu) << 16), a.z, g);
            g = fmaf(__uint_as_float(rg.y & 0xFFFF0000u), a.w, g);
            g = fmaf(__uint_as_float((rg.z & 0xFFFFu) << 16), b.x, g);
            g = fmaf(__uint_as_float(rg.z & 0xFFFF0000u), b.y, g);
            g = fmaf(__uint_as_float((rg.w & 0xFFFFu) << 16), b.z, g);
            g = fmaf(__uint_as_float(rg.w & 0xFFFF0000u), b.w, g);
            u = fmaf(__uint_as_float((ru.x & 0xFFFFu) << 16), a.x, u);
            u = fmaf(__uint_as_float(ru.x & 0xFFFF0000u), a.y, u);
            u = fmaf(__uint_as_float((ru.y & 0xFFFFu) << 16), a.z, u);
            u = fmaf(__uint_as_float(ru.y & 0xFFFF0000u), a.w, u);
            u = fmaf(__uint_as_float((ru.z & 0xFFFFu) << 16), b.x, u);
            u = fmaf(__uint_as_float(ru.z & 0xFFFF0000u), b.y, u);
            u = fmaf(__uint_as_float((ru.w & 0xFFFFu) << 16), b.z, u);
            u = fmaf(__uint_as_float(ru.w & 0xFFFF0000u), b.w, u);
        }
    }
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) { g += __shfl_xor(g, off, 32); u += __shfl_xor(u, off, 32); }
    if (sub_lane == 0 && c < ffn) {
        const float factor = scale ? scale[e] : 1.0f;
        g *= factor;
        u *= factor;
        const float a = beta * tanhf(g / beta) / (1.0f + expf(-g));
        act[pair * ffn + c] = a * (linear_beta > 0.0f ? linear_beta * tanhf(u / linear_beta) : u);
    }
}
__device__ __forceinline__ float ink_nvfp4_dot8(const uint8_t* w, size_t cols, const float4* xs4, unsigned sub_lane) {
    float sum = 0.0f;
    const size_t subs = cols >> 4;
    for (size_t sub = sub_lane; sub < subs; sub += 8) {
        const uint8_t* b = w + (sub >> 2) * ink_nvfp4_block;
        const size_t s = sub & 3;
        const uint32_t* cp = reinterpret_cast<const uint32_t*>(b + 4 + s * 8);
        const uint32_t c0 = cp[0], c1 = cp[1];
        const float sc = ink_ue4m3(b[s]);
        const float4 x0 = xs4[sub * 4 + 0];
        const float4 x1 = xs4[sub * 4 + 1];
        const float4 x2 = xs4[sub * 4 + 2];
        const float4 x3 = xs4[sub * 4 + 3];
        float part = ink_e2m1(c0 & 15) * x0.x + ink_e2m1((c0 >> 4) & 15) * x2.x;
        part = fmaf(ink_e2m1((c0 >> 8) & 15), x0.y, fmaf(ink_e2m1((c0 >> 12) & 15), x2.y, part));
        part = fmaf(ink_e2m1((c0 >> 16) & 15), x0.z, fmaf(ink_e2m1((c0 >> 20) & 15), x2.z, part));
        part = fmaf(ink_e2m1((c0 >> 24) & 15), x0.w, fmaf(ink_e2m1((c0 >> 28) & 15), x2.w, part));
        part = fmaf(ink_e2m1(c1 & 15), x1.x, fmaf(ink_e2m1((c1 >> 4) & 15), x3.x, part));
        part = fmaf(ink_e2m1((c1 >> 8) & 15), x1.y, fmaf(ink_e2m1((c1 >> 12) & 15), x3.y, part));
        part = fmaf(ink_e2m1((c1 >> 16) & 15), x1.z, fmaf(ink_e2m1((c1 >> 20) & 15), x3.z, part));
        part = fmaf(ink_e2m1((c1 >> 24) & 15), x1.w, fmaf(ink_e2m1((c1 >> 28) & 15), x3.w, part));
        sum = fmaf(part, sc, sum);
    }
    return sum;
}
__global__ void __launch_bounds__(256) ink_experts_nvfp4(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                         const float* scale, const int32_t* selected, size_t used, const float* in,
                                                         bool shared_input, float* out) {
    extern __shared__ __align__(16) float ink_nvfp4_xs[];
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t row = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (!base) { if (sub_lane == 0 && row < rows) out[pair * rows + row] = 0.0f; return; }
    const float4* src4 = reinterpret_cast<const float4*>(in + (shared_input ? pair / used : pair) * cols);
    float4* xs4 = reinterpret_cast<float4*>(ink_nvfp4_xs);
    const size_t n4 = cols >> 2;
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) xs4[i] = src4[i];
    __syncthreads();
    float sum = row < rows ? ink_nvfp4_dot8(base + row * row_bytes, cols, xs4, sub_lane) : 0.0f;
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (sub_lane == 0 && row < rows) out[pair * rows + row] = sum * (scale ? scale[e] : 1.0f);
}
__global__ void __launch_bounds__(256) ink_experts_situ_nvfp4(const uint8_t* const* experts, size_t ffn, size_t cols, size_t row_bytes,
                                                              const float* scale, const int32_t* selected, size_t used, const float* in,
                                                              float beta, float linear_beta, float* act, size_t ffn_full, size_t gate_row0) {
    extern __shared__ __align__(16) float ink_nvfp4_xs[];
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t c = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (!base) { if (sub_lane == 0 && c < ffn) act[pair * ffn + c] = 0.0f; return; }
    const float4* src4 = reinterpret_cast<const float4*>(in + (pair / used) * cols);
    float4* xs4 = reinterpret_cast<float4*>(ink_nvfp4_xs);
    const size_t n4 = cols >> 2;
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) xs4[i] = src4[i];
    __syncthreads();
    float g = c < ffn ? ink_nvfp4_dot8(base + (gate_row0 + c) * row_bytes, cols, xs4, sub_lane) : 0.0f;
    float u = c < ffn ? ink_nvfp4_dot8(base + (ffn_full + gate_row0 + c) * row_bytes, cols, xs4, sub_lane) : 0.0f;
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) { g += __shfl_xor(g, off, 32); u += __shfl_xor(u, off, 32); }
    if (sub_lane != 0 || c >= ffn) return;
    const float factor = scale ? scale[e] : 1.0f;
    g *= factor;
    u *= factor;
    const float a = beta * tanhf(g / beta) / (1.0f + expf(-g));
    act[pair * ffn + c] = a * (linear_beta > 0.0f ? linear_beta * tanhf(u / linear_beta) : u);
}
// Fast decode Q8_0 experts using shared-memory Q8-quantized activations and GemvQ8<8> (__dp4a / sudot4), 8 lanes per row (32 rows per block).
__global__ void __launch_bounds__(256) ink_experts_q8(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                      const float* scale, const int32_t* selected, size_t used, const float* in,
                                                      bool shared_input, float* out) {
    extern __shared__ __align__(16) uint32_t ink_q8_smem[];
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t row = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (!base) { if (sub_lane == 0 && row < rows) out[pair * rows + row] = 0.0f; return; }
    const size_t groups = cols >> 5;
    uint32_t* xq = ink_q8_smem;
    float* xd = reinterpret_cast<float*>(ink_q8_smem + (cols >> 2));
    float* xs_sum = xd + groups;
    const float* src = in + (shared_input ? pair / used : pair) * cols;
    for (size_t g = threadIdx.x; g < groups; g += blockDim.x) gemv_q8_group(src + g * 32, xq + g * 8, xd + g, xs_sum + g);
    __syncthreads();
    const GemvQ8Input qin{xq, xd, xs_sum, 0};
    float sum = 0.0f;
    if (row < rows) {
        const uint8_t* w = base + row * row_bytes;
        for (size_t u = sub_lane; u < groups; u += 8) {
            float r[1];
            GemvQ8<8>::template dots<1, 0>(w, u, qin, r);
            sum += r[0];
        }
    }
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (sub_lane == 0 && row < rows) out[pair * rows + row] = sum * (scale ? scale[e] : 1.0f);
}
__global__ void __launch_bounds__(256) ink_experts_situ_q8(const uint8_t* const* experts, size_t ffn, size_t cols, size_t row_bytes,
                                                           const float* scale, const int32_t* selected, size_t used, const float* in,
                                                           float beta, float linear_beta, float* act, size_t ffn_full, size_t gate_row0) {
    extern __shared__ __align__(16) uint32_t ink_q8_smem[];
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t c = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (!base) { if (sub_lane == 0 && c < ffn) act[pair * ffn + c] = 0.0f; return; }
    const size_t groups = cols >> 5;
    uint32_t* xq = ink_q8_smem;
    float* xd = reinterpret_cast<float*>(ink_q8_smem + (cols >> 2));
    float* xs_sum = xd + groups;
    const float* src = in + (pair / used) * cols;
    for (size_t g = threadIdx.x; g < groups; g += blockDim.x) gemv_q8_group(src + g * 32, xq + g * 8, xd + g, xs_sum + g);
    __syncthreads();
    const GemvQ8Input qin{xq, xd, xs_sum, 0};
    float gsum = 0.0f, usum = 0.0f;
    if (c < ffn) {
        const uint8_t* wg = base + (gate_row0 + c) * row_bytes;
        const uint8_t* wu = base + (ffn_full + gate_row0 + c) * row_bytes;
        for (size_t u = sub_lane; u < groups; u += 8) {
            float rg[1], ru[1];
            GemvQ8<8>::template dots<1, 0>(wg, u, qin, rg);
            GemvQ8<8>::template dots<1, 0>(wu, u, qin, ru);
            gsum += rg[0];
            usum += ru[0];
        }
    }
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) { gsum += __shfl_xor(gsum, off, 32); usum += __shfl_xor(usum, off, 32); }
    if (sub_lane != 0 || c >= ffn) return;
    const float factor = scale ? scale[e] : 1.0f;
    gsum *= factor;
    usum *= factor;
    const float a = beta * tanhf(gsum / beta) / (1.0f + expf(-gsum));
    act[pair * ffn + c] = a * (linear_beta > 0.0f ? linear_beta * tanhf(usum / linear_beta) : usum);
}
// Fast decode fused gate+up+SITU for IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), and IQ1_S (19) using shared-memory Q8 activations
// and __dp4a / sudot4 (8 lanes per output, 32 outputs per block).
__device__ __forceinline__ uint32_t ink_spread4(uint32_t bits) { return ((bits * 0x00204081u) & 0x01010101u) * 0xffu; }
__device__ __forceinline__ uint32_t ink_iq_pair(const uint16_t* h, size_t at) { return uint32_t(h[at]) | (uint32_t(h[at + 1]) << 16); }
__device__ __forceinline__ uint32_t ink_iq1_to_s8(uint32_t g) {
    const uint32_t z = (~(g | (g >> 1))) & 0x01010101u;
    return (z * 0xffu) | ((g >> 1) & 0x01010101u);
}
template<int kind>
__device__ __forceinline__ float ink_iq_row_dot8(const uint8_t* w, size_t groups, const uint32_t* xq, const float* xd,
                                                 const float* xsum, const uint2* masks, unsigned sub_lane) {
    float acc = 0.0f;
    if constexpr (kind == 19) {
        const uint2* grid = reinterpret_cast<const uint2*>(iq_grid1s);
        for (size_t unit = sub_lane; unit < groups; unit += 8) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(w + (unit >> 3) * 50);
            const unsigned ib = unsigned(unit & 7);
            const uint32_t q0 = ink_iq_pair(h, 1 + 2 * ib);
            const uint32_t qh = h[17 + ib];
            const float scale = gemv_half(h[0]) * float(2 * ((qh >> 12) & 7) + 1);
            const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            const uint4 xa = reinterpret_cast<const uint4*>(xq + unit * 8)[0];
            const uint4 xb = reinterpret_cast<const uint4*>(xq + unit * 8)[1];
            const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            int s = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const unsigned idx = ((q0 >> (8 * l)) & 255u) | (((qh >> (3 * l)) & 7u) << 8);
                const uint2 raw = grid[idx];
                s = gemv_dot_s8s8(ink_iq1_to_s8(raw.x), xv[2 * l], s);
                s = gemv_dot_s8s8(ink_iq1_to_s8(raw.y), xv[2 * l + 1], s);
            }
            acc = fmaf(scale, fmaf(float(s), xd[unit], delta * xsum[unit]), acc);
        }
    } else {
        constexpr size_t block_bytes = kind == 16 ? 66 : kind == 17 ? 74 : 82;
        const uint2* grid = reinterpret_cast<const uint2*>(kind == 16 ? iq_grid2xxs : kind == 17 ? iq_grid2xs : iq_grid2s);
        for (size_t unit = sub_lane; unit < groups; unit += 8) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(w + (unit >> 3) * block_bytes);
            const unsigned ib = unsigned(unit & 7);
            const float factor = gemv_half(h[0]) * 0.125f;
            uint32_t q0 = 0, q1 = 0, signs = 0, high = 0, sc = 0;
            if constexpr (kind == 16) {
                q0 = ink_iq_pair(h, 1 + 4 * ib);
                signs = ink_iq_pair(h, 3 + 4 * ib);
                sc = signs >> 28;
            } else if constexpr (kind == 17) {
                q0 = ink_iq_pair(h, 1 + 4 * ib);
                q1 = ink_iq_pair(h, 3 + 4 * ib);
                sc = (h[33 + (ib >> 1)] >> (8 * (ib & 1))) & 255u;
            } else {
                q0 = ink_iq_pair(h, 1 + 2 * ib);
                signs = ink_iq_pair(h, 17 + 2 * ib);
                high = (h[33 + (ib >> 1)] >> (8 * (ib & 1))) & 255u;
                sc = (h[37 + (ib >> 1)] >> (8 * (ib & 1))) & 255u;
            }
            const uint4 xa = reinterpret_cast<const uint4*>(xq + unit * 8)[0];
            const uint4 xb = reinterpret_cast<const uint4*>(xq + unit * 8)[1];
            uint32_t words[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint2 g, m;
                if constexpr (kind == 16) {
                    g = grid[(q0 >> (8 * l)) & 255u];
                    m = masks[(signs >> (7 * l)) & 127u];
                } else if constexpr (kind == 17) {
                    const unsigned code = ((l < 2 ? q0 : q1) >> (16 * (l & 1))) & 0xffffu;
                    g = grid[code & 511u];
                    m = masks[code >> 9];
                } else {
                    g = grid[((q0 >> (8 * l)) & 255u) | ((high << (8 - 2 * l)) & 0x300u)];
                    m = masks[(signs >> (8 * l)) & 255u];
                }
                words[2 * l] = (g.x ^ m.x) + (m.x & 0x01010101u);
                words[2 * l + 1] = (g.y ^ m.y) + (m.y & 0x01010101u);
            }
            int first = gemv_dot_s8s8(words[0], xa.x, 0), second = gemv_dot_s8s8(words[4], xb.x, 0);
            first = gemv_dot_s8s8(words[1], xa.y, first); second = gemv_dot_s8s8(words[5], xb.y, second);
            first = gemv_dot_s8s8(words[2], xa.z, first); second = gemv_dot_s8s8(words[6], xb.z, second);
            first = gemv_dot_s8s8(words[3], xa.w, first); second = gemv_dot_s8s8(words[7], xb.w, second);
            int isum;
            if constexpr (kind == 16) isum = int(2 * sc + 1) * (first + second);
            else isum = int(2 * (sc & 15u) + 1) * first + int(2 * (sc >> 4) + 1) * second;
            acc = fmaf(float(isum), factor * xd[unit], acc);
        }
    }
    return acc;
}
template<int kind>
__global__ void __launch_bounds__(256) ink_experts_situ_iq_q8(const uint8_t* const* experts, size_t ffn, size_t cols, size_t row_bytes,
                                                              const float* scale, const int32_t* selected, size_t used, const float* in,
                                                              float beta, float linear_beta, float* act, size_t ffn_full, size_t gate_row0) {
    extern __shared__ __align__(16) uint32_t ink_iq_smem[];
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t c = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (!base) { if (sub_lane == 0 && c < ffn) act[pair * ffn + c] = 0.0f; return; }
    const size_t groups = cols >> 5;
    uint32_t* xq = ink_iq_smem;
    float* xd = reinterpret_cast<float*>(ink_iq_smem + (cols >> 2));
    float* xsum = xd + groups;
    uint2* masks = reinterpret_cast<uint2*>(xsum + groups);
    const float* src = in + (pair / used) * cols;
    for (size_t g = threadIdx.x; g < groups; g += blockDim.x) gemv_q8_group(src + g * 32, xq + g * 8, xd + g, xsum + g);
    if constexpr (kind == 16 || kind == 17) {
        if (threadIdx.x < 128) {
            const unsigned s = iq_signs(threadIdx.x);
            masks[threadIdx.x] = uint2{ink_spread4(s & 15u), ink_spread4(s >> 4)};
        }
    } else if constexpr (kind == 22) {
        const unsigned s = threadIdx.x;
        masks[s] = uint2{ink_spread4(s & 15u), ink_spread4(s >> 4)};
    }
    __syncthreads();
    float gsum = c < ffn ? ink_iq_row_dot8<kind>(base + (gate_row0 + c) * row_bytes, groups, xq, xd, xsum, masks, sub_lane) : 0.0f;
    float usum = c < ffn ? ink_iq_row_dot8<kind>(base + (ffn_full + gate_row0 + c) * row_bytes, groups, xq, xd, xsum, masks, sub_lane) : 0.0f;
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) { gsum += __shfl_xor(gsum, off, 32); usum += __shfl_xor(usum, off, 32); }
    if (sub_lane != 0 || c >= ffn) return;
    const float factor = scale ? scale[e] : 1.0f;
    gsum *= factor;
    usum *= factor;
    const float a = beta * tanhf(gsum / beta) / (1.0f + expf(-gsum));
    act[pair * ffn + c] = a * (linear_beta > 0.0f ? linear_beta * tanhf(usum / linear_beta) : usum);
}
// Fast decode Q2_0 (kind 42) experts with shared-memory Q8 activations, __dp4a / sudot4, and fused down scale (32 rows per block, 8 lanes per row).
__device__ __forceinline__ uint32_t ink_q2_unpack4(uint32_t byte) {
    return (byte & 0x03u) | ((byte & 0x0cu) << 6) | ((byte & 0x30u) << 12) | ((byte & 0xc0u) << 18);
}
__global__ void __launch_bounds__(256) ink_experts_q2_0(const uint8_t* const* experts, size_t rows, size_t cols, size_t row_bytes,
                                                        const float* scale, const int32_t* selected, size_t used, const float* in,
                                                        bool shared_input, float* out) {
    extern __shared__ __align__(16) uint32_t ink_q2_smem[];
    const size_t pair = blockIdx.y;
    const int32_t e = selected[pair];
    const uint8_t* base = experts[e];
    const unsigned sub_lane = threadIdx.x & 7;
    const size_t row = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (!base) { if (sub_lane == 0 && row < rows) out[pair * rows + row] = 0.0f; return; }
    const size_t groups = cols >> 5;
    uint32_t* xq = ink_q2_smem;
    float* xd = reinterpret_cast<float*>(ink_q2_smem + (cols >> 2));
    float* xsum = xd + groups;
    const float* src = in + (shared_input ? pair / used : pair) * cols;
    for (size_t g = threadIdx.x; g < groups; g += blockDim.x) gemv_q8_group(src + g * 32, xq + g * 8, xd + g, xsum + g);
    __syncthreads();
    float sum = 0.0f;
    if (row < rows) {
        const uint8_t* w = base + row * row_bytes;
        const size_t blocks = cols >> 6;
        for (size_t blk = sub_lane; blk < blocks; blk += 8) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(w + blk * 18);
            const float d = gemv_half(h[0]);
            const size_t g0 = blk * 2, g1 = g0 + 1;
            const uint32_t* x0 = xq + g0 * 8;
            const uint32_t* x1 = xq + g1 * 8;
            int s0 = 0, s1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t p0 = h[1 + j], p1 = h[5 + j];
                s0 = gemv_dot_s8s8(ink_q2_unpack4(p0 & 0xffu), x0[2 * j], s0);
                s0 = gemv_dot_s8s8(ink_q2_unpack4(p0 >> 8), x0[2 * j + 1], s0);
                s1 = gemv_dot_s8s8(ink_q2_unpack4(p1 & 0xffu), x1[2 * j], s1);
                s1 = gemv_dot_s8s8(ink_q2_unpack4(p1 >> 8), x1[2 * j + 1], s1);
            }
            sum = fmaf(d, fmaf(float(s0), xd[g0], -xsum[g0]) + fmaf(float(s1), xd[g1], -xsum[g1]), sum);
        }
    }
    #pragma unroll
    for (unsigned off = 4; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (sub_lane == 0 && row < rows) out[pair * rows + row] = sum * (scale ? scale[e] : 1.0f);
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
    const float* src = in + source * cols;
    ink_half* dst = out + i * cols;
    if ((cols & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
        const size_t n4 = cols >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        uint2* d4 = reinterpret_cast<uint2*>(dst);
        for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
            const float4 v = s4[c];
            ink_half h[4] = {ink_to_half(v.x), ink_to_half(v.y), ink_to_half(v.z), ink_to_half(v.w)};
            d4[c] = *reinterpret_cast<const uint2*>(h);
        }
        return;
    }
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = ink_to_half(src[c]);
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
            // Hardware v_perm_b32 FP16 decode: every doubled E2M1 value {0,1,2,3,4,6,8,12} has FP16 low byte 0x00
            // and high byte in {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A} | sign_bit (bit 7). Zero LDS, zero extra VGPRs.
            using Half2 = _Float16 __attribute__((ext_vector_type(2)));
            const uint8_t* b = w + (k / 64) * ink_nvfp4_block;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const size_t sub = (k % 64) / 16 + h;
                uint32_t codes;
                memcpy(&codes, b + 4 + sub * 8 + kb, 4);
                const _Float16 sdh = _Float16(ink_ue4m3(b[sub]));
                const Half2 sd2{sdh, sdh};
                const uint32_t hi_lo = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, codes & 0x07070707u) | ((codes & 0x08080808u) << 4);
                const uint32_t ch = codes >> 4;
                const uint32_t hi_hi = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, ch & 0x07070707u) | ((ch & 0x08080808u) << 4);
                const uint32_t p0 = __builtin_amdgcn_perm(0u, hi_lo, 0x01040004u);
                const uint32_t p1 = __builtin_amdgcn_perm(0u, hi_lo, 0x03040204u);
                const uint32_t p2 = __builtin_amdgcn_perm(0u, hi_hi, 0x01040004u);
                const uint32_t p3 = __builtin_amdgcn_perm(0u, hi_hi, 0x03040204u);
                Half2 v0, v1, v2, v3;
                memcpy(&v0, &p0, 4); memcpy(&v1, &p1, 4); memcpy(&v2, &p2, 4); memcpy(&v3, &p3, 4);
                v0 *= sd2; v1 *= sd2; v2 *= sd2; v3 *= sd2;
                bw[h][0] = v0[0]; bw[h][1] = v0[1]; bw[h][2] = v1[0]; bw[h][3] = v1[1];
                bw[h][4] = v2[0]; bw[h][5] = v2[1]; bw[h][6] = v3[0]; bw[h][7] = v3[1];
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
// Fused gate + up + SITU -> FP16 half_act on RDNA4 matrix cores:
// 4 waves compute 64 gate rows, 4 waves compute the matching 64 up rows sharing one xs LDS stage (halves half_in loads).
// After the k-loop, gate waves reuse xs (17.4 KB >= 64*64*4 B) to hand gate values to up waves, which apply SITU -> _Float16 directly.
// Zero extra LDS, zero extra VGPRs, eliminates m.gate_up global write/read and ink_situ_half kernel completely!
template<int kind>
__global__ void __launch_bounds__(256) ink_experts_wmma_situ(const uint8_t* weights, size_t ffn, size_t cols, const float* scale,
                                                             const InkTile* tiles, const int32_t* tile_count, const ink_half* half,
                                                             float beta, float linear_beta, ink_half* half_act, size_t row_bytes,
                                                             size_t ffn_full, size_t gate_row0) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (int32_t(blockIdx.y) >= *tile_count) return;
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    constexpr size_t STAGE = 128, XS = STAGE + 8;
    constexpr int GROUPS = 4;
    __shared__ __attribute__((aligned(16))) _Float16 xs[GROUPS * 16 * XS];
    const InkTile tile = tiles[blockIdx.y];
    const int groups = (tile.count + 15) / 16;
    const size_t wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t is_up = wave >> 2, sub_w = wave & 3;
    const size_t local_c = sub_w * 16 + lane % 16;
    const size_t c = size_t(blockIdx.x) * 64 + local_c;
    const size_t w_row = (is_up ? ffn_full : 0) + gate_row0 + min(c, ffn - 1);
    const uint8_t* w = weights + (size_t(tile.expert) * (2 * ffn_full) + w_row) * row_bytes;
    const size_t kb = (lane / 16) * 4;
    Float8 result[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) result[g] = Float8{};
    for (size_t k0 = 0; k0 < cols; k0 += STAGE) {
        __syncthreads();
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
                using Half2 = _Float16 __attribute__((ext_vector_type(2)));
                const uint8_t* b = w + (k / 64) * ink_nvfp4_block;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const size_t sub = (k % 64) / 16 + h;
                    uint32_t codes;
                    memcpy(&codes, b + 4 + sub * 8 + kb, 4);
                    const _Float16 sdh = _Float16(ink_ue4m3(b[sub]));
                    const Half2 sd2{sdh, sdh};
                    const uint32_t hi_lo = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, codes & 0x07070707u) | ((codes & 0x08080808u) << 4);
                    const uint32_t ch = codes >> 4;
                    const uint32_t hi_hi = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, ch & 0x07070707u) | ((ch & 0x08080808u) << 4);
                    const uint32_t p0 = __builtin_amdgcn_perm(0u, hi_lo, 0x01040004u);
                    const uint32_t p1 = __builtin_amdgcn_perm(0u, hi_lo, 0x03040204u);
                    const uint32_t p2 = __builtin_amdgcn_perm(0u, hi_hi, 0x01040004u);
                    const uint32_t p3 = __builtin_amdgcn_perm(0u, hi_hi, 0x03040204u);
                    Half2 v0, v1, v2, v3;
                    memcpy(&v0, &p0, 4); memcpy(&v1, &p1, 4); memcpy(&v2, &p2, 4); memcpy(&v3, &p3, 4);
                    v0 *= sd2; v1 *= sd2; v2 *= sd2; v3 *= sd2;
                    bw[h][0] = v0[0]; bw[h][1] = v0[1]; bw[h][2] = v1[0]; bw[h][3] = v1[1];
                    bw[h][4] = v2[0]; bw[h][5] = v2[1]; bw[h][6] = v3[0]; bw[h][7] = v3[1];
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
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) result[g][i] += part[i] * d;
                } else {
                    result[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[0], bw[0], result[g]);
                    result[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[1], bw[1], result[g]);
                }
            }
        }
    }
    __syncthreads();
    float* gate_buf = reinterpret_cast<float*>(xs);
    const float factor = scale ? scale[tile.expert] : 1.0f;
    if (!is_up) {
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t local = int32_t(g * 16 + (lane / 16) * 8 + i);
                if (local < tile.count) gate_buf[size_t(local) * 64 + local_c] = result[g][i] * factor;
            }
        }
    }
    __syncthreads();
    if (!is_up || c >= ffn) return;
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t local = int32_t(g * 16 + (lane / 16) * 8 + i);
            if (local < tile.count) {
                const float gv = gate_buf[size_t(local) * 64 + local_c];
                const float uv = result[g][i] * factor;
                const float a = beta * tanhf(gv / beta) / (1.0f + expf(-gv));
                const float v = a * (linear_beta > 0.0f ? linear_beta * tanhf(uv / linear_beta) : uv);
                half_act[size_t(tile.first + local) * ffn + c] = _Float16(v);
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
            uint32_t a0, a1, a2, a3;
            if constexpr (kind == 40) {
                const size_t blk = c >> 6, s = (c >> 4) & 3, off = 4 + s * 8 + (c & 7);
                const uint8_t* blo = w_lo + blk * ink_nvfp4_block;
                const uint8_t* bhi = w_hi + blk * ink_nvfp4_block;
                const float slo = ink_ue4m3(blo[s]), shi = ink_ue4m3(bhi[s]);
                const uint32_t plo = uint32_t(blo[off]) | (uint32_t(blo[off + 1]) << 8);
                const uint32_t phi = uint32_t(bhi[off]) | (uint32_t(bhi[off + 1]) << 8);
                a0 = ink_half2_bits(ink_e2m1(plo & 15) * slo, ink_e2m1((plo >> 8) & 15) * slo);
                a1 = ink_half2_bits(ink_e2m1(phi & 15) * shi, ink_e2m1((phi >> 8) & 15) * shi);
                a2 = ink_half2_bits(ink_e2m1((plo >> 4) & 15) * slo, ink_e2m1((plo >> 12) & 15) * slo);
                a3 = ink_half2_bits(ink_e2m1((phi >> 4) & 15) * shi, ink_e2m1((phi >> 12) & 15) * shi);
            } else if constexpr (kind == 8) {
                const size_t blk = c >> 5, j = c & 31;
                const uint8_t* blo = w_lo + blk * 34;
                const uint8_t* bhi = w_hi + blk * 34;
                const float dlo = half_at(blo), dhi = half_at(bhi);
                const int8_t* qlo = reinterpret_cast<const int8_t*>(blo + 2);
                const int8_t* qhi = reinterpret_cast<const int8_t*>(bhi + 2);
                a0 = ink_half2_bits(dlo * float(qlo[j]), dlo * float(qlo[j + 1]));
                a1 = ink_half2_bits(dhi * float(qhi[j]), dhi * float(qhi[j + 1]));
                a2 = ink_half2_bits(dlo * float(qlo[j + 8]), dlo * float(qlo[j + 9]));
                a3 = ink_half2_bits(dhi * float(qhi[j + 8]), dhi * float(qhi[j + 9]));
            } else {
                a0 = ink_half2_bits(ink_weight<kind>(w_lo, c), ink_weight<kind>(w_lo, c + 1));
                a1 = ink_half2_bits(ink_weight<kind>(w_hi, c), ink_weight<kind>(w_hi, c + 1));
                a2 = ink_half2_bits(ink_weight<kind>(w_lo, c + 8), ink_weight<kind>(w_lo, c + 9));
                a3 = ink_half2_bits(ink_weight<kind>(w_hi, c + 8), ink_weight<kind>(w_hi, c + 9));
            }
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
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(expert_out) & 15) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
        const size_t n4 = hidden >> 2;
        float4* o4 = reinterpret_cast<float4*>(out + token * hidden);
        for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (size_t k = 0; k < used; ++k) {
                const float wk = weights[token * used + k];
                const float4 ev = reinterpret_cast<const float4*>(expert_out + (token * used + k) * hidden)[c];
                acc.x = fmaf(wk, ev.x, acc.x); acc.y = fmaf(wk, ev.y, acc.y);
                acc.z = fmaf(wk, ev.z, acc.z); acc.w = fmaf(wk, ev.w, acc.w);
            }
            o4[c] = acc;
        }
        return;
    }
    for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        float value = 0.0f;
        for (size_t k = 0; k < used; ++k) value += weights[token * used + k] * expert_out[(token * used + k) * hidden + c];
        out[token * hidden + c] = value;
    }
}
// Several controls at once (count of them, their rows `rows`): control j reads source[j] (rows of source_stride floats), copies it to
// cur[j] where they differ (rows of hidden), and writes rms(cur) and rms(message[j]) side by side as row (j * rows + row) of out.
struct InkControls { const float* source[4]; float* cur[4]; const float* message[4]; };
__device__ __forceinline__ const float* ink_ctrl_src(const InkControls& c, size_t j) { return j == 0 ? c.source[0] : j == 1 ? c.source[1] : j == 2 ? c.source[2] : c.source[3]; }
__device__ __forceinline__ float* ink_ctrl_cur(const InkControls& c, size_t j) { return j == 0 ? c.cur[0] : j == 1 ? c.cur[1] : j == 2 ? c.cur[2] : c.cur[3]; }
__device__ __forceinline__ const float* ink_ctrl_msg(const InkControls& c, size_t j) { return j == 0 ? c.message[0] : j == 1 ? c.message[1] : j == 2 ? c.message[2] : c.message[3]; }
__global__ void ink_ctrl_in_many(InkControls c, size_t rows, size_t source_stride, size_t message_stride, size_t hidden, float* out,
                                 ink_half* out_half = nullptr) {
    __shared__ float shared[32];
    const size_t j = blockIdx.x / rows, row = blockIdx.x % rows;
    const float* src = ink_ctrl_src(c, j) + row * source_stride;
    float* cur = ink_ctrl_cur(c, j) + row * hidden;
    const float* msg = ink_ctrl_msg(c, j) + row * message_stride;
    float* o = out + (j * rows + row) * 2 * hidden;
    ink_half* oh = out_half ? out_half + (j * rows + row) * 2 * hidden : nullptr;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(cur) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(msg) & 15) == 0 && (reinterpret_cast<uintptr_t>(o) & 15) == 0) {
        const size_t n4 = hidden >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* cur4 = reinterpret_cast<float4*>(cur);
        const float4* msg4 = reinterpret_cast<const float4*>(msg);
        float sa = 0.0f, sb = 0.0f;
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 x = src4[i], m = msg4[i];
            if (cur != src) cur4[i] = x;
            sa = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sa))));
            sb = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sb))));
        }
        const float scale_a = rsqrtf(ink_block_sum(sa, shared) / float(hidden) + 1e-6f);
        const float scale_b = rsqrtf(ink_block_sum(sb, shared) / float(hidden) + 1e-6f);
        if (oh) {
            uint2* oh4 = reinterpret_cast<uint2*>(oh);
            for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
                const float4 x = src4[i], m = msg4[i];
                ink_half ha[4] = {ink_to_half(x.x * scale_a), ink_to_half(x.y * scale_a), ink_to_half(x.z * scale_a), ink_to_half(x.w * scale_a)};
                ink_half hb[4] = {ink_to_half(m.x * scale_b), ink_to_half(m.y * scale_b), ink_to_half(m.z * scale_b), ink_to_half(m.w * scale_b)};
                oh4[i] = *reinterpret_cast<const uint2*>(ha);
                oh4[n4 + i] = *reinterpret_cast<const uint2*>(hb);
            }
        } else {
            float4* o4 = reinterpret_cast<float4*>(o);
            for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
                const float4 x = src4[i], m = msg4[i];
                o4[i] = make_float4(x.x * scale_a, x.y * scale_a, x.z * scale_a, x.w * scale_a);
                o4[n4 + i] = make_float4(m.x * scale_b, m.y * scale_b, m.z * scale_b, m.w * scale_b);
            }
        }
        return;
    }
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float x = src[i];
        if (cur != src) cur[i] = x;
        sum += x * x;
    }
    float scale = rsqrtf(ink_block_sum(sum, shared) / float(hidden) + 1e-6f);
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        if (oh) oh[i] = ink_to_half(src[i] * scale);
        else o[i] = src[i] * scale;
    }
    sum = 0.0f;
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) sum += msg[i] * msg[i];
    scale = rsqrtf(ink_block_sum(sum, shared) / float(hidden) + 1e-6f);
    for (size_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        if (oh) oh[hidden + i] = ink_to_half(msg[i] * scale);
        else o[hidden + i] = msg[i] * scale;
    }
}
// A decode row's controls in two launches (zero stack spills via switch getters; KIND = 0 F32 or 30 BF16):
// 1. ink_ctrl_down_one<KIND>: single-pass fused RMS + dot (float4 for F32, uint4 8xBF16 for BF16).
// 2. ink_ctrl_up_one<KIND>: 8 lanes per output channel h (32 channels per block of 256 threads), coalesced rank loads.
struct InkControlWeights { const void* down[4]; const void* gain[4]; const void* forget[4]; };
__device__ __forceinline__ const void* ink_ctrl_w_down(const InkControlWeights& w, size_t j) { return j == 0 ? w.down[0] : j == 1 ? w.down[1] : j == 2 ? w.down[2] : w.down[3]; }
__device__ __forceinline__ const void* ink_ctrl_w_gain(const InkControlWeights& w, size_t j) { return j == 0 ? w.gain[0] : j == 1 ? w.gain[1] : j == 2 ? w.gain[2] : w.gain[3]; }
__device__ __forceinline__ const void* ink_ctrl_w_forget(const InkControlWeights& w, size_t j) { return j == 0 ? w.forget[0] : j == 1 ? w.forget[1] : j == 2 ? w.forget[2] : w.forget[3]; }
#if defined(__HIPCC__)
template<int KIND>
__global__ void __launch_bounds__(64) ink_ctrl_down_one(InkControls c, InkControlWeights w, size_t hidden, size_t rank, float* low) {
    __shared__ float shared[4];
    const size_t row = blockIdx.x, j = blockIdx.y;
    if (row >= rank) return;
    const float* src = ink_ctrl_src(c, j);
    const float* msg = ink_ctrl_msg(c, j);
    float* cur = ink_ctrl_cur(c, j);
    const float4* src4 = reinterpret_cast<const float4*>(src);
    const float4* msg4 = reinterpret_cast<const float4*>(msg);
    float4* cur4 = reinterpret_cast<float4*>(cur);
    float a = 0.0f, b = 0.0f, sum_a = 0.0f, sum_b = 0.0f;
    const bool copy = (row == 0 && cur != src);
    if constexpr (KIND == 30) {
        const size_t n8 = hidden >> 3;
        const uint4* wa8 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(ink_ctrl_w_down(w, j)) + row * 2 * hidden);
        const uint4* wb8 = wa8 + n8;
        for (size_t i = threadIdx.x; i < n8; i += 64) {
            const float4 va0 = src4[2 * i], va1 = src4[2 * i + 1];
            const float4 vb0 = msg4[2 * i], vb1 = msg4[2 * i + 1];
            const uint4 wa = wa8[i], wb = wb8[i];
            if (copy) { cur4[2 * i] = va0; cur4[2 * i + 1] = va1; }
            a = fmaf(va0.x, va0.x, fmaf(va0.y, va0.y, fmaf(va0.z, va0.z, fmaf(va0.w, va0.w, a))));
            a = fmaf(va1.x, va1.x, fmaf(va1.y, va1.y, fmaf(va1.z, va1.z, fmaf(va1.w, va1.w, a))));
            b = fmaf(vb0.x, vb0.x, fmaf(vb0.y, vb0.y, fmaf(vb0.z, vb0.z, fmaf(vb0.w, vb0.w, b))));
            b = fmaf(vb1.x, vb1.x, fmaf(vb1.y, vb1.y, fmaf(vb1.z, vb1.z, fmaf(vb1.w, vb1.w, b))));
            sum_a = fmaf(__uint_as_float((wa.x & 0xFFFFu) << 16), va0.x, sum_a);
            sum_a = fmaf(__uint_as_float(wa.x & 0xFFFF0000u), va0.y, sum_a);
            sum_a = fmaf(__uint_as_float((wa.y & 0xFFFFu) << 16), va0.z, sum_a);
            sum_a = fmaf(__uint_as_float(wa.y & 0xFFFF0000u), va0.w, sum_a);
            sum_a = fmaf(__uint_as_float((wa.z & 0xFFFFu) << 16), va1.x, sum_a);
            sum_a = fmaf(__uint_as_float(wa.z & 0xFFFF0000u), va1.y, sum_a);
            sum_a = fmaf(__uint_as_float((wa.w & 0xFFFFu) << 16), va1.z, sum_a);
            sum_a = fmaf(__uint_as_float(wa.w & 0xFFFF0000u), va1.w, sum_a);
            sum_b = fmaf(__uint_as_float((wb.x & 0xFFFFu) << 16), vb0.x, sum_b);
            sum_b = fmaf(__uint_as_float(wb.x & 0xFFFF0000u), vb0.y, sum_b);
            sum_b = fmaf(__uint_as_float((wb.y & 0xFFFFu) << 16), vb0.z, sum_b);
            sum_b = fmaf(__uint_as_float(wb.y & 0xFFFF0000u), vb0.w, sum_b);
            sum_b = fmaf(__uint_as_float((wb.z & 0xFFFFu) << 16), vb1.x, sum_b);
            sum_b = fmaf(__uint_as_float(wb.z & 0xFFFF0000u), vb1.y, sum_b);
            sum_b = fmaf(__uint_as_float((wb.w & 0xFFFFu) << 16), vb1.z, sum_b);
            sum_b = fmaf(__uint_as_float(wb.w & 0xFFFF0000u), vb1.w, sum_b);
        }
    } else {
        const size_t n4 = hidden >> 2;
        const float4* wa4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ink_ctrl_w_down(w, j)) + row * 2 * hidden);
        const float4* wb4 = wa4 + n4;
        for (size_t i = threadIdx.x; i < n4; i += 64) {
            const float4 va = src4[i], vb = msg4[i];
            const float4 wa = wa4[i], wb = wb4[i];
            if (copy) cur4[i] = va;
            a = fmaf(va.x, va.x, fmaf(va.y, va.y, fmaf(va.z, va.z, fmaf(va.w, va.w, a))));
            b = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, fmaf(vb.z, vb.z, fmaf(vb.w, vb.w, b))));
            sum_a = fmaf(wa.x, va.x, fmaf(wa.y, va.y, fmaf(wa.z, va.z, fmaf(wa.w, va.w, sum_a))));
            sum_b = fmaf(wb.x, vb.x, fmaf(wb.y, vb.y, fmaf(wb.z, vb.z, fmaf(wb.w, vb.w, sum_b))));
        }
    }
    // Single-pass fused RMS + dot! Both src and msg are read ONCE instead of twice!
    const float sa = rsqrtf(ink_block_sum(a, shared) / float(hidden) + 1e-6f);
    const float sb = rsqrtf(ink_block_sum(b, shared) / float(hidden) + 1e-6f);
    const float total = ink_block_sum(sum_a * sa + sum_b * sb, shared);
    if (threadIdx.x == 0) low[j * rank + row] = total;
}
#else
template<int KIND>
__global__ void __launch_bounds__(128) ink_ctrl_down_one(InkControls c, InkControlWeights w, size_t hidden, size_t rank, float* low) {
    __shared__ float shared[32];
    const size_t j = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float* src = ink_ctrl_src(c, j);
    const float* msg = ink_ctrl_msg(c, j);
    float* cur = ink_ctrl_cur(c, j);
    const size_t n4 = hidden >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    const float4* msg4 = reinterpret_cast<const float4*>(msg);
    float4* cur4 = reinterpret_cast<float4*>(cur);
    float a = 0.0f, b = 0.0f;
    const bool copy = (blockIdx.x == 0 && cur != src);
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 va = src4[i], vb = msg4[i];
        if (copy) cur4[i] = va;
        a += va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w;
        b += vb.x * vb.x + vb.y * vb.y + vb.z * vb.z + vb.w * vb.w;
    }
    const float sa = rsqrtf(ink_block_sum(a, shared) / float(hidden) + 1e-6f);
    const float sb = rsqrtf(ink_block_sum(b, shared) / float(hidden) + 1e-6f);
    const size_t row = size_t(blockIdx.x) * 4 + wave;
    if (row >= rank) return;
    float sum_a = 0.0f, sum_b = 0.0f;
    if constexpr (KIND == 30) {
        const size_t n8 = hidden >> 3;
        const uint4* wa8 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(ink_ctrl_w_down(w, j)) + row * 2 * hidden);
        const uint4* wb8 = wa8 + n8;
        for (size_t i = lane; i < n8; i += 32) {
            const uint4 wa = wa8[i], wb = wb8[i];
            const float4 xa0 = src4[2 * i], xa1 = src4[2 * i + 1];
            const float4 xb0 = msg4[2 * i], xb1 = msg4[2 * i + 1];
            sum_a = fmaf(__uint_as_float((wa.x & 0xFFFFu) << 16), xa0.x, sum_a);
            sum_a = fmaf(__uint_as_float(wa.x & 0xFFFF0000u), xa0.y, sum_a);
            sum_a = fmaf(__uint_as_float((wa.y & 0xFFFFu) << 16), xa0.z, sum_a);
            sum_a = fmaf(__uint_as_float(wa.y & 0xFFFF0000u), xa0.w, sum_a);
            sum_a = fmaf(__uint_as_float((wa.z & 0xFFFFu) << 16), xa1.x, sum_a);
            sum_a = fmaf(__uint_as_float(wa.z & 0xFFFF0000u), xa1.y, sum_a);
            sum_a = fmaf(__uint_as_float((wa.w & 0xFFFFu) << 16), xa1.z, sum_a);
            sum_a = fmaf(__uint_as_float(wa.w & 0xFFFF0000u), xa1.w, sum_a);
            sum_b = fmaf(__uint_as_float((wb.x & 0xFFFFu) << 16), xb0.x, sum_b);
            sum_b = fmaf(__uint_as_float(wb.x & 0xFFFF0000u), xb0.y, sum_b);
            sum_b = fmaf(__uint_as_float((wb.y & 0xFFFFu) << 16), xb0.z, sum_b);
            sum_b = fmaf(__uint_as_float(wb.y & 0xFFFF0000u), xb0.w, sum_b);
            sum_b = fmaf(__uint_as_float((wb.z & 0xFFFFu) << 16), xb1.x, sum_b);
            sum_b = fmaf(__uint_as_float(wb.z & 0xFFFF0000u), xb1.y, sum_b);
            sum_b = fmaf(__uint_as_float((wb.w & 0xFFFFu) << 16), xb1.z, sum_b);
            sum_b = fmaf(__uint_as_float(wb.w & 0xFFFF0000u), xb1.w, sum_b);
        }
    } else {
        const float* wr = reinterpret_cast<const float*>(ink_ctrl_w_down(w, j)) + row * 2 * hidden;
        for (size_t i = lane * 4; i < hidden; i += 128) {
            const float4 wa = *reinterpret_cast<const float4*>(wr + i), wb = *reinterpret_cast<const float4*>(wr + hidden + i);
            const float4 xa = *reinterpret_cast<const float4*>(src + i), xb = *reinterpret_cast<const float4*>(msg + i);
            sum_a += wa.x * xa.x + wa.y * xa.y + wa.z * xa.z + wa.w * xa.w;
            sum_b += wb.x * xb.x + wb.y * xb.y + wb.z * xb.z + wb.w * xb.w;
        }
    }
    float sum = sum_a * sa + sum_b * sb;
    for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) low[j * rank + row] = sum;
}
#endif
template<int KIND>
__global__ void __launch_bounds__(256) ink_ctrl_up_one(InkControls c, InkControlWeights w, size_t hidden, size_t rank, const float* low) {
    __shared__ float lows[256];
    const size_t j = blockIdx.y;
    for (size_t i = threadIdx.x; i < rank; i += blockDim.x) lows[i] = low[j * rank + i];
    __syncthreads();
    float* cur = ink_ctrl_cur(c, j);
    const float* msg = ink_ctrl_msg(c, j);
    if constexpr (KIND == 30) {
        // 8 lanes per output channel h (32 channels/block); each lane loads uint4 (8 BF16s) -> 1 iter for rank=64!
        const unsigned sub = threadIdx.x & 7;
        const size_t h = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
        float g = 0.0f, f = 0.0f;
        if (h < hidden) {
            const uint4* wg = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(ink_ctrl_w_gain(w, j)) + h * rank);
            const uint4* wf = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(ink_ctrl_w_forget(w, j)) + h * rank);
            const size_t n8 = rank >> 3;
            for (size_t k = sub; k < n8; k += 8) {
                const uint4 rg = wg[k], rf = wf[k];
                const float4 l0 = *reinterpret_cast<const float4*>(lows + k * 8);
                const float4 l1 = *reinterpret_cast<const float4*>(lows + k * 8 + 4);
                g = fmaf(__uint_as_float((rg.x & 0xFFFFu) << 16), l0.x, g);
                g = fmaf(__uint_as_float(rg.x & 0xFFFF0000u), l0.y, g);
                g = fmaf(__uint_as_float((rg.y & 0xFFFFu) << 16), l0.z, g);
                g = fmaf(__uint_as_float(rg.y & 0xFFFF0000u), l0.w, g);
                g = fmaf(__uint_as_float((rg.z & 0xFFFFu) << 16), l1.x, g);
                g = fmaf(__uint_as_float(rg.z & 0xFFFF0000u), l1.y, g);
                g = fmaf(__uint_as_float((rg.w & 0xFFFFu) << 16), l1.z, g);
                g = fmaf(__uint_as_float(rg.w & 0xFFFF0000u), l1.w, g);
                f = fmaf(__uint_as_float((rf.x & 0xFFFFu) << 16), l0.x, f);
                f = fmaf(__uint_as_float(rf.x & 0xFFFF0000u), l0.y, f);
                f = fmaf(__uint_as_float((rf.y & 0xFFFFu) << 16), l0.z, f);
                f = fmaf(__uint_as_float(rf.y & 0xFFFF0000u), l0.w, f);
                f = fmaf(__uint_as_float((rf.z & 0xFFFFu) << 16), l1.x, f);
                f = fmaf(__uint_as_float(rf.z & 0xFFFF0000u), l1.y, f);
                f = fmaf(__uint_as_float((rf.w & 0xFFFFu) << 16), l1.z, f);
                f = fmaf(__uint_as_float(rf.w & 0xFFFF0000u), l1.w, f);
            }
        }
        #pragma unroll
        for (unsigned off = 4; off; off >>= 1) { g += __shfl_xor(g, off, 32); f += __shfl_xor(f, off, 32); }
        if (sub == 0 && h < hidden) {
            float& x = cur[h];
            x = x - tanhf(f) * x + tanhf(g) * msg[h];
        }
        return;
    }
    const float* wgain = reinterpret_cast<const float*>(ink_ctrl_w_gain(w, j));
    const float* wforget = reinterpret_cast<const float*>(ink_ctrl_w_forget(w, j));
    if ((rank & 31) == 0) {
        // 8 lanes per output channel h -> 32 channels per block, 100% coalesced 128B loads across rank
        const unsigned sub = threadIdx.x & 7;
        const size_t h = size_t(blockIdx.x) * 32 + (threadIdx.x >> 3);
        float g = 0.0f, f = 0.0f;
        if (h < hidden) {
            const float* wg = wgain + h * rank;
            const float* wf = wforget + h * rank;
            for (size_t r = sub * 4; r < rank; r += 32) {
                const float4 a = *reinterpret_cast<const float4*>(wg + r), b = *reinterpret_cast<const float4*>(wf + r);
                const float4 lv = *reinterpret_cast<const float4*>(lows + r);
                g += a.x * lv.x + a.y * lv.y + a.z * lv.z + a.w * lv.w;
                f += b.x * lv.x + b.y * lv.y + b.z * lv.z + b.w * lv.w;
            }
        }
        #pragma unroll
        for (unsigned off = 4; off; off >>= 1) { g += __shfl_xor(g, off, 32); f += __shfl_xor(f, off, 32); }
        if (sub == 0 && h < hidden) {
            float& x = cur[h];
            x = x - tanhf(f) * x + tanhf(g) * msg[h];
        }
        return;
    }
    const size_t h = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (h >= hidden) return;
    const float* wg = wgain + h * rank;
    const float* wf = wforget + h * rank;
    float g = 0.0f, f = 0.0f;
    for (size_t r = 0; r < rank; r += 4) {
        const float4 a = *reinterpret_cast<const float4*>(wg + r), b = *reinterpret_cast<const float4*>(wf + r);
        g += a.x * lows[r] + a.y * lows[r + 1] + a.z * lows[r + 2] + a.w * lows[r + 3];
        f += b.x * lows[r] + b.y * lows[r + 1] + b.z * lows[r + 2] + b.w * lows[r + 3];
    }
    float& x = cur[h];
    x = x - tanhf(f) * x + tanhf(g) * msg[h];
}
// cur[j] = cur[j] - tanh(forget[j]) * cur[j] + tanh(gain[j]) * message[j] for each of `count` controls (gain[j], forget[j]: rows x hidden
// at j * rows * hidden)
__global__ void ink_ctrl_apply_many(InkControls c, size_t count, size_t rows, size_t message_stride, const float* gain, const float* forget,
                                    size_t hidden) {
    if ((hidden & 3) == 0 && (message_stride & 3) == 0) {
        const size_t n4 = hidden >> 2;
        const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= count * rows * n4) return;
        const size_t j = idx / (rows * n4), row = (idx / n4) % rows, h4 = idx % n4;
        float4* cur4 = reinterpret_cast<float4*>(ink_ctrl_cur(c, j) + row * hidden);
        const float4* msg4 = reinterpret_cast<const float4*>(ink_ctrl_msg(c, j) + row * message_stride);
        const float4 x = cur4[h4], m = msg4[h4];
        const float4 g = reinterpret_cast<const float4*>(gain)[idx];
        const float4 f = reinterpret_cast<const float4*>(forget)[idx];
        cur4[h4] = make_float4(
            x.x - tanhf(f.x) * x.x + tanhf(g.x) * m.x,
            x.y - tanhf(f.y) * x.y + tanhf(g.y) * m.y,
            x.z - tanhf(f.z) * x.z + tanhf(g.z) * m.z,
            x.w - tanhf(f.w) * x.w + tanhf(g.w) * m.w);
        return;
    }
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count * rows * hidden) return;
    const size_t j = i / (rows * hidden), row = (i / hidden) % rows, h = i % hidden;
    float& x = ink_ctrl_cur(c, j)[row * hidden + h];
    x = x - tanhf(forget[i]) * x + tanhf(gain[i]) * ink_ctrl_msg(c, j)[row * message_stride + h];
}
__global__ void ink_softcap(float* x, size_t count, float cap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] = cap * tanhf(x[i] / cap);
}

// ---- partial residency: the experts not on the device, on the CPU ----
inline size_t ink_row_bytes(int kind, size_t cols);
// A decode pass's host node: the CPU's rows for each of the row's pairs (0 for an expert on the device), zero heap allocations.
inline void ink_cpu_decode(void* data) {
    const InkHostTask& task = *static_cast<InkHostTask*>(data);
    InkEngine& m = *task.m;
    const InkLayer& L = m.layer[task.layer];
    try {
        int32_t stack_ids[32], stack_slots[32];
        std::vector<int32_t> heap_ids, heap_slots;
        int32_t* ids = stack_ids;
        int32_t* slots = stack_slots;
        if (m.used > 32) {
            heap_ids.resize(m.used); heap_slots.resize(m.used);
            ids = heap_ids.data(); slots = heap_slots.data();
        }
        uint32_t miss = 0;
        for (size_t k = 0; k < m.used; ++k) {
            const int32_t e = m.x_ids[k];
            if (L.on_device[size_t(e)]) {
                std::memset(m.x_out + k * m.hidden, 0, m.hidden * sizeof(float));
            } else {
                ids[miss] = e;
                slots[miss] = int32_t(k);
                ++miss;
            }
        }
        if (miss) {
            const size_t up_bytes = ink_row_bytes(L.expert_kind, m.hidden);
            const size_t down_bytes = ink_row_bytes(L.down_kind, m.ffn);
            if (sd_ink_cpu_layer(m.cpu, L.expert_kind, L.down_kind, L.gate_up_host, L.down_host, L.gate_up_scale_host, L.down_scale_host,
                                 m.hidden, m.ffn, up_bytes, down_bytes, m.situ_beta, m.situ_linear_beta, miss, ids, slots, m.x_in,
                                 m.x_out, task.down_scaled ? 1 : 0) != 0)
                throw std::runtime_error(sd_cpu_error());
        }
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
#if defined(__HIPCC__)
// Wide 16-byte (uint4 = 8 FP16) PCIe P2P all-reduce kernels for large prefill sums:
// halves PCIe bytes (FP16 vs FP32) and widens writes from 4B scalar to 16B coalesced transactions (4x-5x faster on 8.7K TP prefill!).
__global__ void ink_link_copy_half(const float* part, size_t count, float* peer_inbox, const uint32_t* state, size_t capacity) {
    const size_t slot = size_t((state[0] + 1) & 1) * capacity;
    uint4* dst = reinterpret_cast<uint4*>(peer_inbox + slot);
    const float4* src = reinterpret_cast<const float4*>(part);
    const size_t n8 = count >> 3;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += size_t(gridDim.x) * blockDim.x) {
        const float4 a = src[2 * i], b = src[2 * i + 1];
        _Float16 h[8] = {
            _Float16(fminf(fmaxf(a.x, -65504.0f), 65504.0f)), _Float16(fminf(fmaxf(a.y, -65504.0f), 65504.0f)),
            _Float16(fminf(fmaxf(a.z, -65504.0f), 65504.0f)), _Float16(fminf(fmaxf(a.w, -65504.0f), 65504.0f)),
            _Float16(fminf(fmaxf(b.x, -65504.0f), 65504.0f)), _Float16(fminf(fmaxf(b.y, -65504.0f), 65504.0f)),
            _Float16(fminf(fmaxf(b.z, -65504.0f), 65504.0f)), _Float16(fminf(fmaxf(b.w, -65504.0f), 65504.0f)),
        };
        dst[i] = *reinterpret_cast<const uint4*>(h);
    }
}
__global__ void ink_link_add_half(const float* part, size_t count, const uint32_t* state, const float* inbox, size_t capacity, float* out) {
    const size_t slot = size_t(state[0] & 1) * capacity;
    const uint64_t* src_in = reinterpret_cast<const uint64_t*>(inbox + slot);
    const float4* p4 = reinterpret_cast<const float4*>(part);
    float4* o4 = reinterpret_cast<float4*>(out);
    const size_t n8 = count >> 3;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += size_t(gridDim.x) * blockDim.x) {
        const uint64_t lo = link_load64(src_in + 2 * i);
        const uint64_t hi = link_load64(src_in + 2 * i + 1);
        _Float16 ha[4], hb[4];
        memcpy(ha, &lo, 8);
        memcpy(hb, &hi, 8);
        const float4 a = p4[2 * i], b = p4[2 * i + 1];
        o4[2 * i] = make_float4(a.x + float(ha[0]), a.y + float(ha[1]), a.z + float(ha[2]), a.w + float(ha[3]));
        o4[2 * i + 1] = make_float4(b.x + float(hb[0]), b.y + float(hb[1]), b.z + float(hb[2]), b.w + float(hb[3]));
    }
}
#endif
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
    } else if ((count & 7) == 0 && (reinterpret_cast<uintptr_t>(data) & 15) == 0) {
        const size_t n8 = count >> 3;
        const unsigned blocks = unsigned(std::min<size_t>((n8 + 255) / 256, 1024));
        ink_link_copy_half<<<blocks, 256, 0, d.stream>>>(data, count, link.peer_inbox, link.state, link.capacity);
        link_signal_kernel<<<1, 1, 0, d.stream>>>(link.state, link.peer_flag, d.await_timeout);
        ink_link_add_half<<<blocks, 256, 0, d.stream>>>(data, count, link.state, link.inbox, link.capacity, data);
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
                           const float* dyn, size_t heads, float* history, bool accumulate, float* snap = nullptr) {
    if (conv != 4) throw std::runtime_error("Inkling: a batch's convolution of width other than 4");
    ink_conv_par<4><<<dim3(unsigned((channels + 255) / 256), unsigned(rows)), 256, 0, d.stream>>>(in, out, rows, channels, weight, dyn, heads,
                                                                                               history, accumulate);
    ink_conv_history<4><<<unsigned((channels + 255) / 256), 256, 0, d.stream>>>(in, rows, channels, history, snap);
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
                       ink_half* half = nullptr, size_t half_count = 0, bool in_already_half = false) {
    // (a batch's FP16 inputs only where the scratch holds rows x cols of them)
    if (half && rows * m.cols > half_count) half = nullptr;
    const Matrix matrix = ink_matrix(m);
    // (a batch of contiguous rows: one GEMM. On RDNA4, F32 matrices (router, loop controllers) also cast to FP16 for WMMA HGEMM -> F32;
    // quantized ones expanded to FP16 once a call and multiplied with the inputs in FP16, sums in F32. Decode rows take GEMVs.)
    if (rows >= 16 && in_stride == m.cols && out_stride == m.rows && d.blas && m.rows * m.cols <= gemm_elements) {
        const float alpha = 1, beta = 0;
        const bool use_fp16 = half != nullptr && (m.kind != 0 || d.rdna4);
        if (!use_fp16) {
            const float* weights = reinterpret_cast<const float*>(m.data);
            if (m.kind != 0) { expand_device(d, matrix, d.expanded, d.stream, false); weights = d.expanded; }
            blas_check(hipblasSgemm(d.blas_f32, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m.rows), int(rows), int(m.cols), &alpha, weights, int(m.cols),
                                    in, int(m.cols), &beta, out, int(m.rows)));
        } else {
            __half* weights = reinterpret_cast<__half*>(d.expanded);
            if (m.kind == 0) batch_cast(d, reinterpret_cast<const float*>(m.data), weights, m.rows * m.cols);
            else expand_device(d, matrix, d.expanded, d.stream, true);
            if (!in_already_half) batch_cast(d, in, reinterpret_cast<__half*>(half), rows * m.cols);
            blas_check(hipblasGemmEx(d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m.rows), int(rows), int(m.cols), &alpha, weights, HIP_R_16F,
                                     int(m.cols), half, HIP_R_16F, int(m.cols), &beta, out, HIP_R_32F, int(m.rows), HIPBLAS_COMPUTE_32F,
                                     HIPBLAS_GEMM_DEFAULT));
        }
        return;
    }
    if (rows >= 2 && rows <= 8 && m.kind == 0 && (m.cols & 3) == 0 && (in_stride & 3) == 0) {
        const size_t w_stride = m.stride ? m.stride : matrix_row_bytes(0, m.cols);
        if ((w_stride & 15) == 0 && (reinterpret_cast<uintptr_t>(m.data) & 15) == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0) {
            ink_f32_gemv_rows(d, m, in, in_stride, out, out_stride, rows);
            return;
        }
    }
    for (size_t first = 0; first < rows; first += 8) {
        const size_t count = std::min<size_t>(8, rows - first);
        gemv(d, &matrix, 1, in + first * in_stride, out + first * out_stride, count, count > 1 ? in_stride : 0, count > 1 ? out_stride : 0);
    }
}
// Single-weight-read multi-row projection for 2..8 rows (verify head & DSpark head) on Q8_0 / BF16, falling back to ink_linear.
inline void ink_head_linear(Device& d, const InkMatrix& w, const float* x, size_t in_stride, float* out, size_t out_stride,
                            size_t rows, uint32_t* q8_scratch) {
    if (rows >= 2 && rows <= 8) {
        if (w.kind == 8 && (w.cols % 32) == 0 && q8_scratch) {
            ink_q8_gemv_rows(d, w, x, in_stride, out, out_stride, rows, q8_scratch, false);
            return;
        }
        const size_t w_stride = w.stride ? w.stride : matrix_row_bytes(w.kind, w.cols);
        if (w.kind == 30 && (w.cols % 8) == 0 && (in_stride % 4) == 0 && (w_stride % 16) == 0 &&
            (reinterpret_cast<uintptr_t>(w.data) & 15) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
            ink_bf16_gemv_rows(d, w, x, in_stride, out, out_stride, rows);
            return;
        }
    }
    ink_linear(d, w, x, in_stride, out, out_stride, rows);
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
    const unsigned gx = (m.hidden <= 3072 && (m.hidden & 3) == 0) ? 1u : unsigned((m.hidden + 255) / 256);
    ink_mix_one<<<dim3(gx, unsigned(queries)), 256, 0, d.stream>>>(table, blocks.size(), cur, query, m.hidden,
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
    const unsigned gx = (m.hidden & 3) == 0 ? unsigned(((m.hidden >> 2) + 255) / 256) : unsigned((m.hidden + 255) / 256);
    ink_mix_out<<<dim3(gx, unsigned(rows * queries)), 256, 0, d.stream>>>(table, blocks.size(), cur, queries,
                                                                          m.hidden, m.mix_scores, out);
    check(hipGetLastError());
}
// The loop's controls of `count` inputs at once with controllers first .. first + count - 1 of layer `L`: control j copies
// source[j] (rows of source_stride floats) to cur[j] (rows of hidden) and moves it by message[j] (rows of message_stride). A decode
// row's projections go in one GEMV launch for all of them.
inline void ink_controls(Device& d, InkEngine& m, const InkLayer& L, int first, size_t count, const InkControls& c, size_t source_stride,
                         size_t message_stride, size_t rows) {
    const size_t H = m.hidden, K = m.rank;
    if (rows == 1 && K <= 256 && K % 8 == 0 && H % 128 == 0) {
        // (a decode row: two launches for uniform F32 or BF16 controller weights, fused RMS + dot)
        InkControlWeights w{};
        const int ctrl_kind = L.ctrl_down[first].kind;
        if (ctrl_kind == 0 || ctrl_kind == 30) {
            for (size_t j = 0; j < count; ++j) {
                const InkMatrix &down = L.ctrl_down[first + j], &gain = L.ctrl_gain[first + j], &forget = L.ctrl_forget[first + j];
                if (down.kind != ctrl_kind || gain.kind != ctrl_kind || forget.kind != ctrl_kind) { w.down[0] = nullptr; break; }
                w.down[j] = down.data;
                w.gain[j] = gain.data;
                w.forget[j] = forget.data;
            }
        }
        if (w.down[0]) {
            if (ctrl_kind == 30) {
#if defined(__HIPCC__)
                ink_ctrl_down_one<30><<<dim3(unsigned(K), unsigned(count)), 64, 0, d.stream>>>(c, w, H, K, m.ctrl_low);
#else
                ink_ctrl_down_one<30><<<dim3(unsigned((K + 3) / 4), unsigned(count)), 128, 0, d.stream>>>(c, w, H, K, m.ctrl_low);
#endif
                ink_ctrl_up_one<30><<<dim3(unsigned((H + 31) / 32), unsigned(count)), 256, 0, d.stream>>>(c, w, H, K, m.ctrl_low);
            } else {
#if defined(__HIPCC__)
                ink_ctrl_down_one<0><<<dim3(unsigned(K), unsigned(count)), 64, 0, d.stream>>>(c, w, H, K, m.ctrl_low);
#else
                ink_ctrl_down_one<0><<<dim3(unsigned((K + 3) / 4), unsigned(count)), 128, 0, d.stream>>>(c, w, H, K, m.ctrl_low);
#endif
                const unsigned up_gx = (K & 31) == 0 ? unsigned((H + 31) / 32) : unsigned((H + 255) / 256);
                ink_ctrl_up_one<0><<<dim3(up_gx, unsigned(count)), 256, 0, d.stream>>>(c, w, H, K, m.ctrl_low);
            }
            check(hipGetLastError());
            return;
        }
    }
    const bool ctrl_in_half = rows >= 16 && d.rdna4 && d.blas;
    ink_half* ctrl_half = ctrl_in_half ? reinterpret_cast<ink_half*>(m.ctrl_in) : nullptr;
    ink_ctrl_in_many<<<unsigned(count * rows), 256, 0, d.stream>>>(c, rows, source_stride, message_stride, H, m.ctrl_in, ctrl_half);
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
            if (ctrl_in_half) {
                ink_linear(d, L.ctrl_down[first + j], m.ctrl_in + j * rows * 2 * H, 2 * H, m.ctrl_low + j * rows * K, K, rows,
                           ctrl_half + j * rows * 2 * H, rows * 2 * H, true);
            } else {
                ink_linear(d, L.ctrl_down[first + j], m.ctrl_in + j * rows * 2 * H, 2 * H, m.ctrl_low + j * rows * K, K, rows,
                           m.half_in, m.half_in_count);
            }
            const bool cached_low = d.rdna4 && rows >= 16 && m.half_in && rows * K <= m.half_in_count;
            if (cached_low) batch_cast(d, m.ctrl_low + j * rows * K, reinterpret_cast<__half*>(m.half_in), rows * K);
            ink_linear(d, L.ctrl_gain[first + j], m.ctrl_low + j * rows * K, K, m.ctrl_gain + j * rows * H, H, rows, m.half_in, m.half_in_count, cached_low);
            ink_linear(d, L.ctrl_forget[first + j], m.ctrl_low + j * rows * K, K, m.ctrl_forget + j * rows * H, H, rows, m.half_in, m.half_in_count, cached_low);
        }
    }
    const size_t apply_elems = ((H & 3) == 0 && (message_stride & 3) == 0) ? count * rows * (H >> 2) : count * rows * H;
    ink_ctrl_apply_many<<<ink_blocks(apply_elems), 256, 0, d.stream>>>(c, count, rows, message_stride, m.ctrl_gain, m.ctrl_forget, H);
    check(hipGetLastError());
}
// One layer slot over `rows` rows at `position`: x in place. `messages` (rows x 4 x hidden) on a looped pass after the first.
template<class Take>
inline void ink_layer(Device& d, InkEngine& m, size_t slot_index, size_t ip, size_t rows, size_t position, std::vector<float*>& blocks,
                      const float* messages, Take&& take, bool attn_pre_mixed = false) {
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
        if (attn_pre_mixed) {
            // (already computed in parallel with bank->messages by ink_mix_pair)
        } else if (rows == 1) {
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
        // (a decode row: dedicated LDS-cached BF16 kernel when all projections are BF16, else fused GEMV list)
        const bool all_bf16 = L.q.kind == 30 && L.k.kind == 30 && L.v.kind == 30 && L.rel.kind == 30 && L.sink.kind == 30 &&
                              L.gate.kind == 30 && (L.swa || (L.k_dyn.kind == 30 && L.v_dyn.kind == 30)) &&
                              H <= 3072 && (H & 7) == 0 &&
                              (reinterpret_cast<uintptr_t>(nq) & 15) == 0 && (reinterpret_cast<uintptr_t>(nk) & 15) == 0 &&
                              (reinterpret_cast<uintptr_t>(nv) & 15) == 0;
        if (all_bf16) {
            InkAttnProjBf16 proj{};
            proj.in[0] = nq; proj.in[1] = nk; proj.in[2] = nv;
            uint32_t blks = 0;
            bool aligned = true;
            auto add_bf16 = [&](const InkMatrix& w, uint8_t in_i, float* out) {
                const size_t rb = w.stride ? w.stride : matrix_row_bytes(30, w.cols);
                if ((reinterpret_cast<uintptr_t>(w.data) & 15) || (rb & 15)) { aligned = false; return; }
                const uint32_t idx = proj.count++;
                proj.data[idx] = w.data;
                proj.out[idx] = out;
                proj.rows[idx] = w.rows;
                proj.row_bytes[idx] = rb;
                proj.in_idx[idx] = in_i;
                blks += uint32_t((w.rows + 31) / 32);
                proj.block_end[idx] = blks;
            };
            add_bf16(L.q, 0, m.q); add_bf16(L.gate, 0, m.gate); add_bf16(L.rel, 0, m.r); add_bf16(L.sink, 0, m.sinks);
            add_bf16(L.k, 1, m.k); add_bf16(L.v, 2, m.v);
            if (!L.swa) { add_bf16(L.k_dyn, 1, m.dyn_k); add_bf16(L.v_dyn, 2, m.dyn_v); }
            if (aligned && blks) {
                ink_attn_proj_bf16<<<blks, 256, 0, d.stream>>>(proj, H);
                check(hipGetLastError());
            } else {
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
            }
        } else {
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
        }
    } else {
        // Deduplicate batch_cast of nq/nk/nv across all attention input projections (saves ~500 cast_half calls on 8K prefill)
        const bool can_half = rows >= 16 && d.blas && m.half_in && rows * H <= m.half_in_count;
        if (can_half) batch_cast(d, nq, reinterpret_cast<__half*>(m.half_in), rows * H);
        ink_linear(d, L.q, nq, H, m.q, QW, rows, m.half_in, m.half_in_count, can_half);
        ink_linear(d, L.rel, nq, H, m.r, NH * m.rel, rows, m.half_in, m.half_in_count, can_half);
        ink_linear(d, L.sink, nq, H, m.sinks, NH, rows, m.half_in, m.half_in_count, can_half);
        ink_linear(d, L.gate, nq, H, m.gate, QW, rows, m.half_in, m.half_in_count, can_half);
        if (nk == nq) {
            ink_linear(d, L.k, nk, H, m.k, KW, rows, m.half_in, m.half_in_count, can_half);
            if (!L.swa) ink_linear(d, L.k_dyn, nk, H, m.dyn_k, NKV * m.conv, rows, m.half_in, m.half_in_count, can_half);
        } else {
            if (can_half) batch_cast(d, nk, reinterpret_cast<__half*>(m.half_in), rows * H);
            ink_linear(d, L.k, nk, H, m.k, KW, rows, m.half_in, m.half_in_count, can_half);
            if (!L.swa) ink_linear(d, L.k_dyn, nk, H, m.dyn_k, NKV * m.conv, rows, m.half_in, m.half_in_count, can_half);
        }
        if (nv == nk) {
            ink_linear(d, L.v, nv, H, m.v, KW, rows, m.half_in, m.half_in_count, can_half);
            if (!L.swa) ink_linear(d, L.v_dyn, nv, H, m.dyn_v, NKV * m.conv, rows, m.half_in, m.half_in_count, can_half);
        } else {
            if (can_half) batch_cast(d, nv, reinterpret_cast<__half*>(m.half_in), rows * H);
            ink_linear(d, L.v, nv, H, m.v, KW, rows, m.half_in, m.half_in_count, can_half);
            if (!L.swa) ink_linear(d, L.v_dyn, nv, H, m.dyn_v, NKV * m.conv, rows, m.half_in, m.half_in_count, can_half);
        }
    }
    // the convolutions of K and V (state channels 0 and KW); q, k clipped; v normed; r clipped; q and r of a full-attention layer scaled
    // by the log of the position; K and V stored
    const float* taus = L.swa ? nullptr : m.taus;
    const size_t snap_rows = (m.conv - 1) + ink_max_verify_rows;
    if (rows == 1 && !m.verify_save && D == 128 && m.rel <= 128) {
        ink_attn_post<<<unsigned(NH + NKV), 128, 0, d.stream>>>(m.q, m.k, m.v, m.r, L.swa ? nullptr : m.dyn_k, L.swa ? nullptr : m.dyn_v,
                                                                L.k_conv, L.v_conv, slot.conv, m.conv, NH, NKV, m.rel, L.q_clip, L.rel_clip,
                                                                m.qk_clip, m.rel_clip, taus, m.eps, slot.k, slot.v, position, m.at,
                                                                slot.capacity);
        check(hipGetLastError());
    } else {
        // (K and V through their convolutions into scratch rows, in parallel over the rows)
        float* kc = m.o;
        float* vc = m.o + rows * KW;
        float* k_snap = m.verify_save ? slot.conv_snap : nullptr;
        float* v_snap = m.verify_save ? (slot.conv_snap + snap_rows * KW) : nullptr;
        ink_conv_batch(d, m.k, kc, rows, KW, L.k_conv, m.conv, L.swa ? nullptr : m.dyn_k, NKV, slot.conv, false, k_snap);
        ink_conv_batch(d, m.v, vc, rows, KW, L.v_conv, m.conv, L.swa ? nullptr : m.dyn_v, NKV, slot.conv + (m.conv - 1) * KW, false, v_snap);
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
        const size_t splits = L.swa ? std::min<size_t>(std::max<size_t>(1, (m.window + 31) / 32), size_t(1) << bucket)
                                    : std::min<size_t>(m.splits, size_t(1) << (bucket ? bucket - 1 : 0));
        ink_attention_split<3><<<dim3(unsigned(splits), unsigned(NKV), unsigned(rows)), 128, 0, d.stream>>>(
            m.q, m.r, m.sinks, slot.k, slot.v, L.rel_bias, NH, NKV, m.rel, L.swa ? m.window : m.rel_extent, L.swa ? m.window : 0, position,
            m.at, slot.capacity, splits, m.part_ml, m.part_o, m.gate, m.attn, m.attn_done);
        gated = true;
    } else {
        ink_attention<<<unsigned(rows * NH), 256, 0, d.stream>>>(m.q, m.r, m.sinks, slot.k, slot.v, L.rel_bias, NH, NKV, D, m.rel,
                                                                 L.swa ? m.window : m.rel_extent, L.swa ? m.window : 0, position, m.at,
                                                                 m.attn, slot.capacity);
    }
    check(hipGetLastError());
    bool attn_half_ready = false;
    if (!gated) {
        const size_t total_g = rows * QW;
        if (rows >= 16 && d.blas && m.half_in && total_g <= m.half_in_count && L.out.rows * L.out.cols <= gemm_elements &&
            (L.out.kind != 0 || d.rdna4)) {
            const size_t elems = ((total_g & 3) == 0) ? (total_g >> 2) : total_g;
            ink_gate<<<ink_blocks(elems), 256, 0, d.stream>>>(m.attn, m.gate, total_g, m.half_in);
            attn_half_ready = true;
        } else {
            ink_gate<<<ink_blocks(total_g), 256, 0, d.stream>>>(m.attn, m.gate, total_g);
        }
    }
    const size_t conv_rows = m.conv - 1;
    const bool few = rows <= 8 && m.conv == 4;
    bool attn_conv_done = false;
    const size_t out_rb = L.out.stride ? L.out.stride : matrix_row_bytes(L.out.kind, QW);
    const bool fast_out_bf16 = rows == 1 && L.out.kind == 30 && QW <= 2048 && (QW & 7) == 0 && (out_rb & 15) == 0 &&
                               (reinterpret_cast<uintptr_t>(L.out.data) & 15) == 0 && (reinterpret_cast<uintptr_t>(m.attn) & 15) == 0;
#if defined(__HIPCC__)
    if (m.tps > 1 && rows == 1 && H <= link_single_floats && d.sums.peer) {
        SumLink& link = d.sums;
        const Matrix out_mat = ink_matrix(L.out);
        if (fast_out_bf16 && few && !m.verify_save) {
            float* save_x = nullptr;
            if (ip % m.block == 0) {
                save_x = take();
                blocks.push_back(save_x);
            }
            ink_out_bf16_link_conv<4><<<unsigned((H + 31) / 32), 256, 0, d.stream>>>(
                L.out.data, H, QW, out_rb, m.attn, m.o,
                link.state, link.peer_flag, link.peer_inbox, link.inbox, link.capacity, d.await_timeout,
                L.attn_post_conv, slot.conv + conv_rows * 2 * KW, m.x, ip % m.block == 0, save_x);
            check(hipGetLastError());
            attn_conv_done = true;
        } else {
            const LinkTail tail{m.o, uint32_t(H), link.state, link.peer_flag, link.peer_inbox, link.inbox, uint32_t(link.capacity), 0,
                                d.await_timeout, m.o, link.skew};
            if (!gemv_linked_launch(d, out_mat, m.attn, m.o, tail, 0)) {
                if (fast_out_bf16) {
                    ink_out_bf16<<<unsigned((H + 31) / 32), 256, 0, d.stream>>>(L.out.data, H, QW, out_rb, m.attn, m.o);
                    check(hipGetLastError());
                } else {
                    ink_linear(d, L.out, m.attn, QW, m.o, H, rows, m.half_in, m.half_in_count, attn_half_ready);
                }
                ink_sum(d, m.o, rows * H);
            }
        }
    } else
#endif
    {
        if (fast_out_bf16) {
            ink_out_bf16<<<unsigned((H + 31) / 32), 256, 0, d.stream>>>(L.out.data, H, QW, out_rb, m.attn, m.o);
            check(hipGetLastError());
        } else {
            ink_linear(d, L.out, m.attn, QW, m.o, H, rows, m.half_in, m.half_in_count, attn_half_ready);
        }
        if (m.tps > 1) ink_sum(d, m.o, rows * H);   // (this part's heads' share of the output)
    }
    // (a few rows: the convolution writes into the residual, saving the old block start in one launch)
    if (attn_conv_done) {
    } else if (few) {
        float* save_x = nullptr;
        if (ip % m.block == 0) {
            save_x = take();
            blocks.push_back(save_x);
        }
        float* attn_snap = m.verify_save ? (slot.conv_snap + snap_rows * 2 * KW) : nullptr;
        ink_conv_residual<4><<<ink_blocks(H), 256, 0, d.stream>>>(m.o, nullptr, nullptr, 0, rows, H, L.attn_post_conv,
                                                                  slot.conv + conv_rows * 2 * KW, m.x, ip % m.block == 0, save_x, attn_snap);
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
    bool counted = false;
    bool preq_q8 = false;
    if (rows == 1 && L.router.kind == 0 && H % 128 == 0 && m.experts <= 256 && H <= 4096) {
        // (a decode row: the router, routing, expert counts, and Q8 activation pre-quantization in one launch)
#if defined(__HIPCC__)
        preq_q8 = (L.expert_kind == 40 || L.expert_kind == 8) && H % 32 == 0 && m.experts >= (H >> 5);
        ink_router_route<<<unsigned((m.experts + 1) / 2), 128, 0, d.stream>>>(
            reinterpret_cast<const float*>(L.router.data), m.experts, H, m.ffn_in, m.router_logits, L.probs_bias, m.used, m.expert_scale,
            m.selected, m.weights, m.route_done, m.counts + slot.physical * m.experts, preq_q8 ? m.q8_in : nullptr);
#else
        ink_router_route<<<unsigned((m.experts + 7) / 8), 256, H * sizeof(float), d.stream>>>(
            reinterpret_cast<const float*>(L.router.data), m.experts, H, m.ffn_in, m.router_logits, L.probs_bias, m.used, m.expert_scale,
            m.selected, m.weights, m.route_done, m.counts + slot.physical * m.experts, nullptr);
#endif
        counted = true;
    } else {
        ink_linear(d, L.router, m.ffn_in, H, m.router_logits, m.experts, rows, m.half_in, m.half_in_count);
        ink_route<<<unsigned(rows), 256, 0, d.stream>>>(m.router_logits, L.probs_bias, m.experts, m.used, m.expert_scale, m.selected, m.weights);
    }
    check(hipGetLastError());
    const size_t pairs = rows * m.used, F = m.ffn;
    const dim3 up_grid(unsigned((2 * F + 7) / 8), unsigned(pairs)), down_grid(unsigned((H + 7) / 8), unsigned(pairs));
    // (a batch's pairs grouped by their experts: each expert's rows read once for all of them.
    // On small verify batches (rows <= 8), non-NVFP4/Q8/BF16 quants (IQ/Q2_0) are much faster on the fused INT8 __dp4a kernels.)
    const bool wmma_experts = (L.expert_kind == 40 || L.expert_kind == 8 || L.expert_kind == 30) &&
                              (L.down_kind == 40 || L.down_kind == 8 || L.down_kind == 30);
    const bool grouped = pairs >= 32 && (rows > 8 || wmma_experts);
    if (grouped) {
        ink_sort_pairs<<<1, 256, 0, d.stream>>>(m.selected, pairs, m.experts, m.starts, m.order);
        check(hipGetLastError());
    }
    const bool preq_down = preq_q8 && rows == 1 && (L.down_kind == 40 || L.down_kind == 8) && F % 32 == 0 && F <= 4096;
    auto experts = [&](int type, dim3 grid, const uint8_t* const* w, size_t rows, size_t cols, size_t stride, const float* scale,
                       const float* in, bool shared, float* out) {
        const size_t row_bytes = stride ? stride : ink_row_bytes(type, cols);
        ink_by_kind(type, [&](auto kind) {
            constexpr int K = decltype(kind)::value;
            if (!grouped) {
                if constexpr (K == 40) {
                    if (cols % 64 == 0 && cols <= 4096) {
#if defined(__HIPCC__)
                        if (!shared && preq_down) {
                            if (cols >= 128) {
                                ink_experts_nvfp4_sdot4<8><<<dim3(unsigned((rows + 31) / 32), unsigned(pairs)), 256, 0, d.stream>>>(
                                    w, rows, cols, row_bytes, scale, m.selected, m.used, m.q8_act, false, out);
                            } else {
                                ink_experts_nvfp4_sdot4<4><<<dim3(unsigned((rows + 31) / 32), unsigned(pairs)), 128, 0, d.stream>>>(
                                    w, rows, cols, row_bytes, scale, m.selected, m.used, m.q8_act, false, out);
                            }
                            return;
                        }
#else
                        ink_experts_nvfp4<<<dim3(unsigned((rows + 31) / 32), unsigned(pairs)), 256, cols * sizeof(float), d.stream>>>(
                            w, rows, cols, row_bytes, scale, m.selected, m.used, in, shared, out);
                        return;
#endif
                    }
                } else if constexpr (K == 8) {
                    if (cols % 32 == 0 && cols <= 4096) {
#if defined(__HIPCC__)
                        if (!shared && preq_down) {
                            if (cols >= 256) {
                                ink_experts_q8_preq<8><<<dim3(unsigned((rows + 31) / 32), unsigned(pairs)), 256, 0, d.stream>>>(
                                    w, rows, cols, row_bytes, scale, m.selected, m.used, m.q8_act, false, out);
                            } else if (cols >= 128) {
                                ink_experts_q8_preq<4><<<dim3(unsigned((rows + 31) / 32), unsigned(pairs)), 128, 0, d.stream>>>(
                                    w, rows, cols, row_bytes, scale, m.selected, m.used, m.q8_act, false, out);
                            } else {
                                ink_experts_q8_preq<2><<<dim3(unsigned((rows + 63) / 64), unsigned(pairs)), 128, 0, d.stream>>>(
                                    w, rows, cols, row_bytes, scale, m.selected, m.used, m.q8_act, false, out);
                            }
                            return;
                        }
#endif
                        const size_t smem = (cols / 4) * 4 + (cols / 32) * 8;
                        ink_experts_q8<<<dim3(unsigned((rows + 31) / 32), unsigned(pairs)), 256, smem, d.stream>>>(
                            w, rows, cols, row_bytes, scale, m.selected, m.used, in, shared, out);
                        return;
                    }
                } else if constexpr (K == 30) {
                    if ((cols & 7) == 0 && (row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0) {
                        ink_experts_bf16_vec<<<dim3(unsigned((rows + 31) / 32), unsigned(pairs)), 256, 0, d.stream>>>(
                            w, rows, cols, row_bytes, scale, m.selected, m.used, in, shared, out);
                        return;
                    }
                }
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
    if (!counted) {
        ink_count<<<ink_blocks(pairs), 256, 0, d.stream>>>(m.selected, pairs, m.counts + slot.physical * m.experts);
        check(hipGetLastError());
    }
    // (partial residency: the experts not on the device go to the CPU, beside the device's own, whose kernels give them zero rows. The
    // device's down rows carry their scale before the CPU's join them, so the CPU applies it too.)
    const bool partial = !L.on_device.empty(), down_scaled = true;
    const uint8_t* const* up_tab = L.gate_up_table;
    const uint8_t* const* down_tab = L.down_table;
    std::vector<float> cpu_out;
    std::vector<int32_t> cpu_pairs;
    if (partial && m.at) {
        // (a captured decode pass: a host node on the side stream, between copies through the pinned exchange;
        // allocate each slot's task once so earlier cached graphs keep valid host-node pointers across buckets)
        if (m.tasks.size() <= slot_index) m.tasks.resize(slot_index + 1);
        if (!m.tasks[slot_index]) m.tasks[slot_index] = std::make_unique<InkHostTask>(InkHostTask{&m, slot.physical, down_scaled});
        check(hipEventRecord(m.fork, d.stream));
        check(hipStreamWaitEvent(m.side, m.fork, 0));
        check(hipMemcpyAsync(m.x_ids, m.selected, m.used * 4, hipMemcpyDeviceToHost, m.side));
        check(hipMemcpyAsync(m.x_in, m.ffn_in, H * 4, hipMemcpyDeviceToHost, m.side));
#if defined(__HIPCC__)
        check(hipLaunchHostFunc(m.side, ink_cpu_decode, m.tasks[slot_index].get()));
#else
        check(cudaLaunchHostFunc(m.side, ink_cpu_decode, m.tasks[slot_index].get()));
#endif
        check(hipMemcpyAsync(m.cpu_rows, m.x_out, m.used * H * 4, hipMemcpyHostToDevice, m.side));
        check(hipEventRecord(m.joined, m.side));
    } else if (partial) {
        // (a prompt pass: gather all chosen off-device experts in batches through d.io's double-buffered pinned halves using parallel CPU copy)
        std::vector<int32_t> ids(pairs);
        download(d, ids.data(), m.selected, pairs * 4);
        std::vector<uint8_t> chosen(m.experts, 0);
        for (size_t pair = 0; pair < pairs; ++pair) chosen[size_t(ids[pair])] = 1;
        const size_t up_bytes = 2 * F * ink_row_bytes(L.expert_kind, H), down_bytes = H * ink_row_bytes(L.down_kind, F);
        std::vector<const uint8_t*> up_table = L.host_up_table, down_table = L.host_down_table;
        std::vector<size_t> missing_ids;
        missing_ids.reserve(m.experts);
        for (size_t e = 0; e < m.experts; ++e) {
            if (L.on_device[e] || !chosen[e]) continue;
            up_table[e] = m.stage_up + missing_ids.size() * up_bytes;
            down_table[e] = m.stage_down + missing_ids.size() * down_bytes;
            missing_ids.push_back(e);
        }
        if (!missing_ids.empty()) {
            constexpr size_t half = io_arena_bytes / 2;
            size_t piece = 0;
            auto stream_staged = [&](const uint8_t* host_base, uint8_t* dev_base, size_t exp_bytes) {
                const size_t batch_max = std::max<size_t>(1, half / exp_bytes);
                std::vector<const uint8_t*> srcs;
                std::vector<uint8_t*> dsts;
                std::vector<uint64_t> lens;
                srcs.reserve(batch_max); dsts.reserve(batch_max); lens.reserve(batch_max);
                for (size_t idx = 0; idx < missing_ids.size(); ) {
                    const size_t take_n = std::min(batch_max, missing_ids.size() - idx);
                    const size_t which = piece % 2;
                    if (piece >= 2) check(hipEventSynchronize(d.io_halves[which]));
                    uint8_t* slot = d.io + which * half;
                    srcs.clear(); dsts.clear(); lens.clear();
                    for (size_t k = 0; k < take_n; ++k) {
                        srcs.push_back(host_base + missing_ids[idx + k] * exp_bytes);
                        dsts.push_back(slot + k * exp_bytes);
                        lens.push_back(exp_bytes);
                    }
                    if (sd_ink_cpu_copy(m.cpu, srcs.data(), dsts.data(), lens.data(), uint32_t(take_n)) != 0)
                        throw std::runtime_error(sd_cpu_error());
                    check(hipMemcpyAsync(dev_base + idx * exp_bytes, slot, take_n * exp_bytes, hipMemcpyHostToDevice, d.stream));
                    check(hipEventRecord(d.io_halves[which], d.stream));
                    ++piece;
                    idx += take_n;
                }
            };
            stream_staged(L.gate_up_host, m.stage_up, up_bytes);
            stream_staged(L.down_host, m.stage_down, down_bytes);
            d.io_used = io_arena_bytes;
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
#if defined(__HIPCC__)
    if (grouped && rows <= ink_max_verify_rows && d.rdna4 &&
        (L.expert_kind == 40 || L.expert_kind == 8) && (L.down_kind == 40 || L.down_kind == 8) &&
        L.on_device.empty() && H % 64 == 0 && F % 64 == 0) {
        const size_t total_q8_threads = rows * (H >> 5) * 32;
        ink_q8_quantize_rows<<<unsigned((total_q8_threads + 255) / 256), 256, 0, d.stream>>>(m.ffn_in, H, rows, H, m.q8_rows);
        const size_t up_bytes = ink_row_bytes(L.expert_kind, H);
        const size_t down_bytes = L.down_stride ? L.down_stride : ink_row_bytes(L.down_kind, F);
        const dim3 situ_grid(unsigned((F + 31) / 32), unsigned(m.experts));
        if (L.expert_kind == 40)
            ink_experts_grouped_situ_sdot4<40><<<situ_grid, 256, 0, d.stream>>>(
                up_tab, F, H, up_bytes, L.gate_up_scale, m.starts, m.order, m.used, m.q8_rows,
                m.situ_beta, m.situ_linear_beta, m.q8_act, m.ffn_full, m.gate_row0);
        else
            ink_experts_grouped_situ_sdot4<8><<<situ_grid, 256, 0, d.stream>>>(
                up_tab, F, H, up_bytes, L.gate_up_scale, m.starts, m.order, m.used, m.q8_rows,
                m.situ_beta, m.situ_linear_beta, m.q8_act, m.ffn_full, m.gate_row0);
        const dim3 down_grid_g(unsigned((H + 31) / 32), unsigned(m.experts));
        if (L.down_kind == 40)
            ink_experts_grouped_down_sdot4<40><<<down_grid_g, 256, 0, d.stream>>>(
                down_tab, H, F, down_bytes, L.down_scale, m.starts, m.order, m.q8_act, m.expert_out);
        else
            ink_experts_grouped_down_sdot4<8><<<down_grid_g, 256, 0, d.stream>>>(
                down_tab, H, F, down_bytes, L.down_scale, m.starts, m.order, m.q8_act, m.expert_out);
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
        // Fused gate + up + SITU -> m.half_act in one launch (halves half_in loads, eliminates m.gate_up & ink_situ_half!)
        {
            const dim3 situ_grid(unsigned((F + 63) / 64), tiles);
            if (H % 64) throw std::runtime_error("Inkling: an expert matrix whose columns are not a multiple of 64");
            if (L.expert_kind == 40)
                ink_experts_wmma_situ<40><<<situ_grid, 256, 0, d.stream>>>(L.gate_up, F, H, L.gate_up_scale, m.tiles, m.tile_count, m.half_in,
                                                                           m.situ_beta, m.situ_linear_beta, m.half_act, up_bytes, FF, m.gate_row0);
            else if (L.expert_kind == 8)
                ink_experts_wmma_situ<8><<<situ_grid, 256, 0, d.stream>>>(L.gate_up, F, H, L.gate_up_scale, m.tiles, m.tile_count, m.half_in,
                                                                          m.situ_beta, m.situ_linear_beta, m.half_act, up_bytes, FF, m.gate_row0);
            else
                ink_experts_wmma_situ<30><<<situ_grid, 256, 0, d.stream>>>(L.gate_up, F, H, L.gate_up_scale, m.tiles, m.tile_count, m.half_in,
                                                                           m.situ_beta, m.situ_linear_beta, m.half_act, up_bytes, FF, m.gate_row0);
        }
        wmma(L.down_kind, L.down, H, F, L.down_stride ? L.down_stride : ink_row_bytes(L.down_kind, F), H, 0, L.down_scale, m.half_act, true,
             m.expert_out, H, 0);
        check(hipGetLastError());
    } else {
    const bool iq_up_q8 = !grouped && H % 256 == 0 && H <= 4096 &&
                          (L.expert_kind == 16 || L.expert_kind == 17 || L.expert_kind == 19 || L.expert_kind == 22);
    const bool q2_down_q8 = !grouped && F % 64 == 0 && F <= 4096 && L.down_kind == 42;
    if (iq_up_q8) {
        const size_t row_bytes = ink_row_bytes(L.expert_kind, H);
        const size_t masks_bytes = L.expert_kind == 22 ? 256 * sizeof(uint2) : L.expert_kind == 19 ? 0 : 128 * sizeof(uint2);
        const size_t smem = (H / 4) * 4 + (H / 32) * 8 + masks_bytes;
        const dim3 g(unsigned((F + 31) / 32), unsigned(pairs));
        switch (L.expert_kind) {
            case 16: ink_experts_situ_iq_q8<16><<<g, 256, smem, d.stream>>>(up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full, m.gate_row0); break;
            case 17: ink_experts_situ_iq_q8<17><<<g, 256, smem, d.stream>>>(up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full, m.gate_row0); break;
            case 19: ink_experts_situ_iq_q8<19><<<g, 256, smem, d.stream>>>(up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full, m.gate_row0); break;
            default: ink_experts_situ_iq_q8<22><<<g, 256, smem, d.stream>>>(up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full, m.gate_row0); break;
        }
        check(hipGetLastError());
    } else if (up_lanes) {
        gemv_rows_of(L.expert_kind, up_tab, 2 * F, H, m.ffn_in, true, m.gate_up, up_lanes);
        ink_situ<<<ink_blocks(pairs * F), 256, 0, d.stream>>>(m.gate_up, F, pairs, m.situ_beta, m.situ_linear_beta, m.act, L.gate_up_scale,
                                                              m.selected);
    } else if (!grouped) {
        // (a few rows: gate, up and SITU in one launch)
        const size_t row_bytes = ink_row_bytes(L.expert_kind, H);
        if (L.expert_kind == 40 && H % 64 == 0 && H <= 4096) {
#if defined(__HIPCC__)
            if (preq_q8 && H % 128 == 0) {
                ink_experts_situ_nvfp4_sdot4<<<dim3(unsigned((F + 31) / 32), unsigned(pairs)), 256, 0, d.stream>>>(
                    up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.q8_in, m.situ_beta, m.situ_linear_beta,
                    preq_down ? nullptr : m.act, preq_down ? m.q8_act : nullptr, m.ffn_full, m.gate_row0);
            } else {
                ink_experts_situ<40><<<dim3(unsigned((F + 7) / 8), unsigned(pairs)), 256, 0, d.stream>>>(
                    up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full,
                    m.gate_row0);
            }
#else
            ink_experts_situ_nvfp4<<<dim3(unsigned((F + 31) / 32), unsigned(pairs)), 256, H * sizeof(float), d.stream>>>(
                up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full,
                m.gate_row0);
#endif
        } else if (L.expert_kind == 8 && H % 32 == 0 && H <= 4096) {
#if defined(__HIPCC__)
            if (preq_q8) {
                ink_experts_situ_q8_preq<<<dim3(unsigned((F + 31) / 32), unsigned(pairs)), 256, 0, d.stream>>>(
                    up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.q8_in, m.situ_beta, m.situ_linear_beta,
                    preq_down ? nullptr : m.act, preq_down ? m.q8_act : nullptr, m.ffn_full, m.gate_row0);
            } else
#endif
            {
                const size_t smem = (H / 4) * 4 + (H / 32) * 8;
                ink_experts_situ_q8<<<dim3(unsigned((F + 31) / 32), unsigned(pairs)), 256, smem, d.stream>>>(
                    up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full,
                    m.gate_row0);
            }
        } else if (L.expert_kind == 30 && (H & 7) == 0 && (row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(m.ffn_in) & 15) == 0) {
            ink_experts_situ_bf16_vec<<<dim3(unsigned((F + 31) / 32), unsigned(pairs)), 256, 0, d.stream>>>(
                up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full,
                m.gate_row0);
        } else {
            ink_by_kind(L.expert_kind, [&](auto kind) {
                ink_experts_situ<decltype(kind)::value><<<dim3(unsigned((F + 7) / 8), unsigned(pairs)), 256, 0, d.stream>>>(
                    up_tab, F, H, row_bytes, L.gate_up_scale, m.selected, m.used, m.ffn_in, m.situ_beta, m.situ_linear_beta, m.act, m.ffn_full,
                    m.gate_row0);
            });
        }
        check(hipGetLastError());
    } else {
        if (m.tps > 1) throw std::runtime_error("Inkling: a tensor-parallel part's batch experts need the RDNA4 kernels");
        experts(L.expert_kind, up_grid, up_tab, 2 * F, H, 0, L.gate_up_scale, m.ffn_in, true, m.gate_up);
        ink_situ<<<ink_blocks(pairs * F), 256, 0, d.stream>>>(m.gate_up, F, pairs, m.situ_beta, m.situ_linear_beta, m.act);
    }
    if (q2_down_q8) {
        const size_t row_bytes = L.down_stride ? L.down_stride : ink_row_bytes(42, F);
        const size_t smem = (F / 4) * 4 + (F / 32) * 8;
        ink_experts_q2_0<<<dim3(unsigned((H + 31) / 32), unsigned(pairs)), 256, smem, d.stream>>>(
            down_tab, H, F, row_bytes, L.down_scale, m.selected, m.used, m.act, false, m.expert_out);
    } else if (down_lanes) {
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
#if defined(__HIPCC__)
        if (rows == 1 && !m.verify_save && H <= link_single_floats && d.sums.peer) {
            SumLink& link = d.sums;
            ink_combine_link_conv<4><<<1, 1024, 0, d.stream>>>(
                m.expert_out, m.weights, m.used, H, link.state, link.peer_flag, link.peer_inbox, link.inbox, link.capacity,
                d.await_timeout, L.ffn_post_conv, slot.conv + conv_rows * (2 * KW + H), m.x);
            check(hipGetLastError());
        } else
#endif
        {
            float* ffn_snap = m.verify_save ? (slot.conv_snap + snap_rows * (2 * KW + H)) : nullptr;
            ink_combine_wide<<<dim3(unsigned((H + 255) / 256), unsigned(rows)), 256, 0, d.stream>>>(m.expert_out, m.weights, m.used, H, m.moe);
            ink_sum(d, m.moe, rows * H);
            ink_conv_residual<4><<<ink_blocks(H), 256, 0, d.stream>>>(m.moe, nullptr, nullptr, 0, rows, H, L.ffn_post_conv,
                                                                      slot.conv + conv_rows * (2 * KW + H), m.x, false, nullptr, ffn_snap);
            check(hipGetLastError());
        }
    } else if (few) {
        float* ffn_snap = m.verify_save ? (slot.conv_snap + snap_rows * (2 * KW + H)) : nullptr;
        ink_conv_residual<4><<<ink_blocks(H), 256, 0, d.stream>>>(nullptr, m.expert_out, m.weights, m.used, rows, H, L.ffn_post_conv,
                                                                  slot.conv + conv_rows * (2 * KW + H), m.x, false, nullptr, ffn_snap);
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
    if (m.verify_save && rows > ink_max_verify_rows) throw std::runtime_error("Inkling verify rows out of range");
    if (m.step_begin == 0) upload(d, m.tokens, tokens, rows * 4);
    size_t taken = 0;
    const bool capture_decode = rows == 1 && !m.verify_save && d.graph_capture;
    const bool capture_verify = m.verify_save && rows <= ink_max_verify_rows && !m.partial_any && d.graph_capture;
    if (capture_decode || capture_verify) {
        const uint64_t at = position;
        upload(d, m.position, &at, 8);
        m.at = m.position;
        void* const dependencies[] = {&m};
        const char* tag = capture_verify ? "inkling verify" : "inkling decode";
        const size_t variant = capture_verify
            ? ((rows - 1) + 8 * (size_t(set) + 2 * ink_key_bucket(position)) + 512 * size_t(m.tap_enabled))
            : (size_t(set) + 2 * ink_key_bucket(position) + 64 * size_t(m.tap_enabled));
        try {
            run_graph(d, tag, dependencies, 1, variant,
                      [&]() { taken = ink_pass(d, m, rows, position, set); });
        } catch (...) { m.at = nullptr; throw; }
        m.at = nullptr;
    } else {
        taken = ink_pass(d, m, rows, position, set);
    }
    m.last_tap_rows = rows;
    if (m.verify_save) m.last_verify_rows = rows;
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
        if (m.img_count > 0) {
            ink_scatter_image_rows<<<unsigned(m.img_count), 256, 0, d.stream>>>(
                reinterpret_cast<const uint32_t*>(m.order), m.o, m.img_count, H, m.x);
            check(hipGetLastError());
            m.img_count = 0;
        }
    }
    ink_taus<<<ink_blocks(rows), 256, 0, d.stream>>>(m.taus, rows, position, m.at, m.log_floor, m.log_alpha);
    check(hipGetLastError());
    // block output buffers: a pool reused pass by pass
    const std::vector<float*>& pool = m.pools[set];
    size_t next = 0;
    auto take = [&]() { if (next >= pool.size()) throw std::runtime_error("Inkling: block pool exhausted"); return pool[next++]; };
    std::vector<float*> blocks;
    auto maybe_tap = [&](size_t s, const float* vec) {
        if (!m.tap_enabled) return;
        for (size_t ti = 0; ti < m.tap_count; ++ti) {
            if (m.tap_steps[ti] == s) {
                const size_t cnt = rows * H;
                ink_tap_store_bf16<<<ink_blocks(cnt), 256, 0, d.stream>>>(vec, m.taps[ti], cnt);
                check(hipGetLastError());
            }
        }
    };
    // (a step before this part: its block noted, nothing run)
    auto layer = [&](size_t step, size_t ip, const float* messages, bool attn_pre_mixed = false) {
        if (live(step)) {
            maybe_tap(step, m.x);
            ink_layer(d, m, ink_step_slot(m, step), ip, rows, position, blocks, messages, take, attn_pre_mixed);
        }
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
                bool pre_mixed = false;
                if (live(step)) {
                    const InkLayer& L = m.layer[ip];
                    const size_t aq = L.attn_res_query ? L.attn_res_queries : 0;
                    if (rows == 1 && aq && aq <= 3 && H <= 3072 && (H & 3) == 0 && bank.size() <= 15 && blocks.size() <= 15) {
                        InkBlocks bt{}, blt{};
                        for (size_t i = 0; i < bank.size(); ++i) bt.p[i] = bank[i];
                        for (size_t i = 0; i < blocks.size(); ++i) blt.p[i] = blocks[i];
                        ink_mix_pair<<<dim3(1, unsigned(4 + aq)), 256, 0, d.stream>>>(
                            bt, bank.size(), bank_out, L.msg_query, m.messages, blt, blocks.size(), m.x, L.attn_res_query, m.mixed, H);
                        check(hipGetLastError());
                        pre_mixed = true;
                    } else if (rows == 1) {
                        float* outs[4] = {m.messages, m.messages + H, m.messages + 2 * H, m.messages + 3 * H};
                        ink_mix_decode(d, m, bank, bank_out, L.msg_query, 4, outs, nullptr, false);
                    } else {
                        ink_mix_rows(d, m, bank, bank_out, L.msg_query, 4, rows, m.messages);
                    }
                }
                layer(step, ip, m.messages, pre_mixed);
            }
        }
        // (a pass's blocks stay where they are; the bank keeps the latest pass's)
    }
    for (size_t il = end; il < m.layers && step < last; ++il, ++step) layer(step, il, nullptr);
    if (last < total) return next;
    // the output: the mix of the blocks and the row(s), normed, the head, the soft cap
    ink_mix_rows(d, m, blocks, m.x, m.output_res_query, 1, rows, m.ffn_in);
    if (m.tap_enabled || m.verify_save) {
        ink_norm(d, m.ffn_in, H, m.output_norm, m.eps, m.moe, H, rows, H);
        maybe_tap(total, m.moe);
        const size_t logit_rows = m.verify_save ? rows : 1;
        const float* head_in = m.verify_save ? m.moe : (m.moe + (rows - 1) * H);
        ink_head_linear(d, m.head, head_in, H, m.logits, m.vocab, logit_rows, m.q8_rows);
        ink_softcap<<<ink_blocks(logit_rows * m.vocab), 256, 0, d.stream>>>(m.logits, logit_rows * m.vocab, m.softcap);
    } else {
        const float* last_row = m.ffn_in + (rows - 1) * H;
        ink_norm(d, last_row, H, m.output_norm, m.eps, m.moe, H, 1, H);
        ink_linear(d, m.head, m.moe, H, m.logits, m.vocab, 1);
        ink_softcap<<<ink_blocks(m.vocab), 256, 0, d.stream>>>(m.logits, m.vocab, m.softcap);
    }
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
        if (!model || !engine || !max_rows || model->layers == 0 || model->head_dim == 0 || model->conv < 2 || model->conv > 16 ||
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
                bool any_missing = false;
                for (size_t e = 0; e < m->experts; ++e) {
                    if (!s.gate_up_experts[e] != !s.down_experts[e])
                        throw std::runtime_error("Inkling layer " + std::to_string(i) + ": an expert's two matrices are on the device or off it together");
                    L.on_device[e] = s.gate_up_experts[e] != nullptr;
                    any_missing |= !L.on_device[e];
                }
                if (!any_missing) L.on_device.clear();
            }
        }
        const size_t slots = m->layers + (m->passes - 1) * (m->loop_end - m->loop_start);
        if (step_begin >= std::min<uint64_t>(step_end, slots)) throw std::runtime_error("Inkling: an empty part of the pass");
        m->step_begin = size_t(step_begin);
        m->step_end = size_t(std::min<uint64_t>(step_end, slots));
        // (the slots of this part's steps hold state here)
        std::vector<bool> mine(slots, false);
        for (size_t step = m->step_begin; step < m->step_end; ++step) mine[ink_step_slot(*m, step)] = true;
        const size_t snap_rows = (m->conv - 1) + ink_max_verify_rows;
        std::vector<float*> host_convs, host_snaps;
        for (size_t s = 0; s < slots; ++s) {
            const size_t physical = s < m->layers ? s : m->loop_start + (s - m->layers) % (m->loop_end - m->loop_start);
            if (!mine[s]) { m->slots.push_back(InkSlot{nullptr, nullptr, nullptr, nullptr, physical, 0}); continue; }
            float* conv_buf = buffer((m->conv - 1) * m->channels);
            float* snap_buf = buffer(snap_rows * m->channels);
            host_convs.push_back(conv_buf);
            host_snaps.push_back(snap_buf);
            // (a sliding-window layer's ring holds the window before a batch and the batch. A full-attention layer's K/V rows wait for
            // sd_ink_set_context when the engine is made with no context: the budget it leaves then decides them)
            const bool swa = m->layer[physical].swa;
            if (!swa && !m->context) {
                m->slots.push_back(InkSlot{nullptr, nullptr, conv_buf, snap_buf, physical, 0});
                continue;
            }
            const size_t capacity = swa ? (m->context ? std::min(m->context, m->window + m->max_rows) : m->window + m->max_rows) : m->context;
            m->slots.push_back(InkSlot{reinterpret_cast<ink_half*>(buffer(capacity * KW / 2 + 1)), reinterpret_cast<ink_half*>(buffer(capacity * KW / 2 + 1)),
                                       conv_buf, snap_buf, physical, capacity});
        }
        m->rewind_slot_count = host_convs.size();
        if (m->rewind_slot_count) {
            m->rewind_convs = static_cast<float**>(allocate(d, m->rewind_slot_count * sizeof(float*)));
            m->rewind_snaps = static_cast<float**>(allocate(d, m->rewind_slot_count * sizeof(float*)));
            upload(d, m->rewind_convs, host_convs.data(), m->rewind_slot_count * sizeof(float*));
            upload(d, m->rewind_snaps, host_snaps.data(), m->rewind_slot_count * sizeof(float*));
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
        m->ctrl_gain = buffer(6 * R * H); m->ctrl_forget = m->ctrl_gain + 3 * R * H; m->taus = buffer(R);
        m->logits = buffer(ink_max_verify_rows * m->vocab);
        m->q8_rows = reinterpret_cast<uint32_t*>(buffer(ink_max_verify_rows * (std::max<size_t>(H, 9216) / 32) * 9));
        m->selected = reinterpret_cast<int32_t*>(buffer(std::max(R * m->used, R)));
        m->starts = reinterpret_cast<int32_t*>(buffer(m->experts + 1));
        m->order = reinterpret_cast<int32_t*>(buffer(R * m->used));
        m->tile_count = reinterpret_cast<int32_t*>(buffer(1));
        m->mix_scores = buffer(R * 4 * 32);
        {
            const size_t split_max = std::max<size_t>(m->splits, (m->window + 31) / 32);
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
        m->partial_any = partial;
        if (partial) {
            m->cpu = sd_ink_cpu_create(0);
            if (!m->cpu) throw std::runtime_error(std::string("Inkling CPU workers: ") + sd_cpu_error());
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
        m->q8_in = reinterpret_cast<uint32_t*>(buffer(1280));
        m->q8_act = reinterpret_cast<uint32_t*>(buffer(
            std::max(m->used, ink_max_verify_rows * m->used) *
            std::max<size_t>(((m->ffn + 3) / 4) + ((m->ffn + 15) / 16) + 4, (m->ffn / 32) * 9)));
        m->attn_done = reinterpret_cast<uint32_t*>(buffer(m->split_rows * m->kv_heads));
        // Warm up BLAS FP16 GEMM library once at engine creation (avoids 300-550 ms Tensile lazy-load stall on first prompt)
        if (d.blas && m->half_in && d.expanded) {
            const float alpha = 1.0f, beta = 0.0f;
            blas_check(hipblasGemmEx(d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, 16, 16, 16, &alpha, d.expanded, HIP_R_16F, 16,
                                     m->half_in, HIP_R_16F, 16, &beta, m->o, HIP_R_32F, 16, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        }
        check(hipStreamSynchronize(d.stream));
        *engine = m.release();
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// The positions of context this device's budget has room for, at the engine's full-attention slots' K/V bytes a position (FP16):
// for an engine made with no context, after everything else it takes (its parts' link included), before sd_ink_set_context.
int sd_ink_room(void* handle, void* engine, uint64_t* positions) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine || !positions) throw std::runtime_error("invalid Inkling room query");
        const auto& m = *static_cast<InkEngine*>(engine);
        size_t full = 0;
        for (const auto& slot : m.slots) full += slot.conv && !m.layer[slot.physical].swa;
        // (each slot's K and V: context x KW halves, as buffer() takes them: a float more and the allocation's tail)
        const size_t per_position = full * 2 * m.kv_heads * m.head_dim * 2, fixed = full * 2 * (4 + allocation_tail);
        const size_t available = budget_available(d);
        *positions = per_position && available > fixed ? (available - fixed) / per_position : 0;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// An engine made with no context: its full-attention slots' K/V rows for `context` positions, from the device's budget.
int sd_ink_set_context(void* handle, void* engine, uint64_t context) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine) throw std::runtime_error("invalid Inkling engine");
        auto& m = *static_cast<InkEngine*>(engine);
        if (m.context || !context) throw std::runtime_error("Inkling: an engine's context is set once, to a positive length");
        if (context > m.window + m.max_rows) {
            for (const auto& slot : m.slots)
                if (slot.conv && m.layer[slot.physical].swa && slot.capacity < m.window + m.max_rows)
                    throw std::runtime_error("Inkling: a ring shorter than its window and a batch");
        }
        const size_t KW = m.kv_heads * m.head_dim;
        auto buffer = [&](size_t floats) { float* p = static_cast<float*>(allocate(d, floats * 4)); check(hipMemsetAsync(p, 0, floats * 4, d.stream)); return p; };
        for (auto& slot : m.slots) {
            if (!slot.conv || m.layer[slot.physical].swa) continue;
            slot.k = reinterpret_cast<ink_half*>(buffer(size_t(context) * KW / 2 + 1));
            slot.v = reinterpret_cast<ink_half*>(buffer(size_t(context) * KW / 2 + 1));
            slot.capacity = size_t(context);
        }
        m.context = size_t(context);
        check(hipStreamSynchronize(d.stream));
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
int sd_ink_enable_taps(void* handle, void* engine, const uint64_t* target_steps, uint64_t count) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine || !target_steps || !count || count > 4) throw std::runtime_error("invalid Inkling tap configuration");
        auto& m = *static_cast<InkEngine*>(engine);
        const size_t total = ink_steps(m);
        for (size_t i = 0; i < size_t(count); ++i) {
            if (target_steps[i] > total) throw std::runtime_error("Inkling tap step out of range");
            m.tap_steps[i] = size_t(target_steps[i]);
            if (!m.taps[i]) {
                const size_t bytes = m.max_rows * m.hidden * sizeof(uint16_t);
                m.taps[i] = static_cast<uint16_t*>(allocate(d, bytes));
                check(hipMemsetAsync(m.taps[i], 0, bytes, d.stream));
            }
        }
        m.tap_count = size_t(count);
        m.tap_enabled = true;
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_verify(void* handle, void* engine, const uint32_t* tokens, uint64_t rows, uint64_t position, float* logits) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine || !tokens || !logits || !rows || rows > ink_max_verify_rows) throw std::runtime_error("invalid Inkling verify pass");
        auto& m = *static_cast<InkEngine*>(engine);
        if (m.step_begin != 0 || m.step_end < ink_steps(m)) throw std::runtime_error("Inkling: verify requires a full-pass engine");
        struct ResetGuard { InkEngine& e; ~ResetGuard() { e.verify_save = false; } } guard{m};
        m.verify_save = true;
        ink_part(d, m, tokens, size_t(rows), size_t(position), 0);
        check(hipMemcpy2DAsync(logits, m.vocab_unpadded * 4, m.logits, m.vocab * 4, m.vocab_unpadded * 4, size_t(rows),
                               hipMemcpyDeviceToHost, d.stream));
        check(hipStreamSynchronize(d.stream));
        if (!m.cpu_failure.empty()) {
            const std::string failure = m.cpu_failure;
            m.cpu_failure.clear();
            throw std::runtime_error("Inkling CPU experts: " + failure);
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_verify_tp(void* handle_first, void* first, void* handle_second, void* second, const uint32_t* tokens, uint64_t rows,
                     uint64_t position, float* logits) {
    using namespace sdgpu;
    try {
        Device& da = device(handle_first);
        Device& db = device(handle_second);
        auto& a = *static_cast<InkEngine*>(first);
        auto& b = *static_cast<InkEngine*>(second);
        if (!tokens || !logits || !rows || rows > ink_max_verify_rows || a.tps != 2 || b.tps != 2 || a.tp != 0 || b.tp != 1)
            throw std::runtime_error("invalid Inkling tensor-parallel verify pass");
        const size_t total_v = a.vocab_unpadded + b.vocab_unpadded;
        std::string error;
        std::thread second_part([&]() {
            try {
                check(hipSetDevice(db.ordinal));
                struct ResetGuard { InkEngine& e; ~ResetGuard() { e.verify_save = false; } } guard{b};
                b.verify_save = true;
                ink_part(db, b, tokens, size_t(rows), size_t(position), 0);
                if (b.vocab_unpadded) {
                    check(hipMemcpy2DAsync(logits + b.vocab_first, total_v * 4, b.logits, b.vocab * 4, b.vocab_unpadded * 4, size_t(rows),
                                           hipMemcpyDeviceToHost, db.stream));
                    check(hipStreamSynchronize(db.stream));
                }
            } catch (const std::exception& e) { error = e.what(); }
        });
        try {
            check(hipSetDevice(da.ordinal));
            struct ResetGuard { InkEngine& e; ~ResetGuard() { e.verify_save = false; } } guard{a};
            a.verify_save = true;
            ink_part(da, a, tokens, size_t(rows), size_t(position), 0);
            check(hipMemcpy2DAsync(logits + a.vocab_first, total_v * 4, a.logits, a.vocab * 4, a.vocab_unpadded * 4, size_t(rows),
                                   hipMemcpyDeviceToHost, da.stream));
            check(hipStreamSynchronize(da.stream));
        } catch (...) { second_part.join(); throw; }
        second_part.join();
        if (!error.empty()) throw std::runtime_error(error);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_rewind(void* handle, void* engine, uint64_t kept) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine) throw std::runtime_error("invalid Inkling rewind");
        auto& m = *static_cast<InkEngine*>(engine);
        if (kept > m.last_verify_rows) throw std::runtime_error("Inkling rewind exceeds last verify rows");
        if (kept < m.last_verify_rows && m.rewind_slot_count) {
            const size_t kw = m.kv_heads * m.head_dim;
            const size_t snap_rows = (m.conv - 1) + ink_max_verify_rows;
            ink_rewind_conv<<<dim3(ink_blocks(m.channels), unsigned(m.rewind_slot_count)), 256, 0, d.stream>>>(
                m.rewind_convs, m.rewind_snaps, m.rewind_slot_count, kw, m.hidden, m.conv, snap_rows, size_t(kept));
            check(hipGetLastError());
            check(hipStreamSynchronize(d.stream));
        }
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
        m.last_verify_rows = 0;
        m.last_tap_rows = 0;
        m.img_count = 0;
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_set_image_rows(void* handle, void* engine, const uint32_t* row_indices, const float* rows, uint64_t count) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine) throw std::runtime_error("invalid Inkling set_image_rows engine");
        auto& m = *static_cast<InkEngine*>(engine);
        if (count == 0) {
            m.img_count = 0;
            return 0;
        }
        if (!row_indices || !rows || size_t(count) > m.max_rows)
            throw std::runtime_error("invalid Inkling set_image_rows arguments");
        for (size_t i = 0; i < size_t(count); ++i) {
            if (size_t(row_indices[i]) >= m.max_rows)
                throw std::runtime_error("Inkling set_image_rows index out of range");
        }
        check(hipMemcpyAsync(m.order, row_indices, size_t(count) * sizeof(uint32_t), hipMemcpyHostToDevice, d.stream));
        check(hipMemcpyAsync(m.o, rows, size_t(count) * m.hidden * sizeof(float), hipMemcpyHostToDevice, d.stream));
        m.img_count = size_t(count);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

namespace sdgpu {

constexpr uint64_t ink_snapshot_magic = 0x50414E534B4E4953ULL; // "SINKSNAP"
constexpr uint32_t ink_snapshot_version = 1;

struct InkSnapshotHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t tp;
    uint32_t tps;
    uint32_t active_slots;
    uint32_t conv;
    uint32_t channels;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t reserved;
    uint64_t position;
};

static uint64_t ink_snapshot_size_bytes(const InkEngine& m, uint64_t position) {
    size_t active = 0, swa_slots = 0, full_slots = 0;
    for (const auto& slot : m.slots) {
        if (!slot.conv) continue;
        ++active;
        if (m.layer[slot.physical].swa) ++swa_slots;
        else ++full_slots;
    }
    const uint64_t flags_bytes = (uint64_t(active) + 7ULL) & ~7ULL;
    const uint64_t conv_bytes = uint64_t(active) * uint64_t(m.conv - 1) * uint64_t(m.channels) * sizeof(float);
    const uint64_t kw_bytes = uint64_t(m.kv_heads) * uint64_t(m.head_dim) * sizeof(ink_half);
    const uint64_t swa_keep = std::min<uint64_t>(position, uint64_t(m.window));
    const uint64_t swa_kv_bytes = uint64_t(swa_slots) * 2ULL * swa_keep * kw_bytes;
    const uint64_t full_kv_bytes = uint64_t(full_slots) * 2ULL * position * kw_bytes;
    return uint64_t(sizeof(InkSnapshotHeader)) + flags_bytes + conv_bytes + swa_kv_bytes + full_kv_bytes;
}

static uint64_t ink_snapshot_validate(const InkEngine& m, const uint8_t* src, uint64_t bytes) {
    if (!src || bytes < sizeof(InkSnapshotHeader)) throw std::runtime_error("Inkling snapshot cut short");
    InkSnapshotHeader h{};
    memcpy(&h, src, sizeof(h));
    if (h.magic != ink_snapshot_magic || h.version != ink_snapshot_version)
        throw std::runtime_error("not an Inkling sequence snapshot");
    size_t active = 0;
    for (const auto& slot : m.slots) if (slot.conv) ++active;
    if (h.tp != m.tp || h.tps != m.tps || h.active_slots != active || h.conv != m.conv || h.channels != m.channels ||
        h.kv_heads != m.kv_heads || h.head_dim != m.head_dim || h.window != m.window || h.reserved != 0)
        throw std::runtime_error("Inkling snapshot geometry does not match this engine");
    if (h.position > m.context)
        throw std::runtime_error("Inkling snapshot position exceeds engine context");
    const uint64_t need = ink_snapshot_size_bytes(m, h.position);
    if (bytes != need)
        throw std::runtime_error("Inkling snapshot byte length does not match its geometry");
    const uint8_t* flags = src + sizeof(InkSnapshotHeader);
    const size_t flags_bytes = (active + 7) & ~size_t(7);
    size_t idx = 0;
    for (const auto& slot : m.slots) {
        if (!slot.conv) continue;
        const uint8_t expected = m.layer[slot.physical].swa ? 1 : 0;
        if (flags[idx++] != expected)
            throw std::runtime_error("Inkling snapshot SWA slot pattern does not match this engine");
    }
    for (size_t pad = active; pad < flags_bytes; ++pad)
        if (flags[pad] != 0) throw std::runtime_error("Inkling snapshot header padding is non-zero");
    return h.position;
}

} // namespace sdgpu

int sd_ink_snapshot_bytes(void* engine, uint64_t position, uint64_t* bytes) {
    using namespace sdgpu;
    try {
        if (!engine || !bytes) throw std::runtime_error("invalid Inkling snapshot_bytes arguments");
        const auto& m = *static_cast<const InkEngine*>(engine);
        *bytes = ink_snapshot_size_bytes(m, position);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_snapshot_check(void* engine, const void* data, uint64_t bytes, uint64_t* out_position) {
    using namespace sdgpu;
    try {
        if (!engine || !data || !out_position) throw std::runtime_error("invalid Inkling snapshot_check arguments");
        const auto& m = *static_cast<const InkEngine*>(engine);
        *out_position = ink_snapshot_validate(m, static_cast<const uint8_t*>(data), bytes);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_snapshot_save(void* handle, void* engine, uint64_t position, void* out, uint64_t capacity) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine || !out) throw std::runtime_error("invalid Inkling snapshot_save arguments");
        const auto& m = *static_cast<const InkEngine*>(engine);
        if (position > m.context) throw std::runtime_error("Inkling snapshot_save position exceeds context");
        const uint64_t need = ink_snapshot_size_bytes(m, position);
        if (capacity < need) throw std::runtime_error("Inkling snapshot_save buffer too small");
        size_t active = 0;
        for (const auto& slot : m.slots) if (slot.conv) ++active;
        auto* dst = static_cast<uint8_t*>(out);
        InkSnapshotHeader h{};
        h.magic = ink_snapshot_magic;
        h.version = ink_snapshot_version;
        h.tp = uint32_t(m.tp);
        h.tps = uint32_t(m.tps);
        h.active_slots = uint32_t(active);
        h.conv = uint32_t(m.conv);
        h.channels = uint32_t(m.channels);
        h.kv_heads = uint32_t(m.kv_heads);
        h.head_dim = uint32_t(m.head_dim);
        h.window = uint32_t(m.window);
        h.reserved = 0;
        h.position = position;
        memcpy(dst, &h, sizeof(h));
        dst += sizeof(h);
        const size_t flags_bytes = (active + 7) & ~size_t(7);
        memset(dst, 0, flags_bytes);
        size_t idx = 0;
        for (const auto& slot : m.slots) {
            if (!slot.conv) continue;
            dst[idx++] = m.layer[slot.physical].swa ? 1 : 0;
        }
        dst += flags_bytes;
        const size_t conv_bytes = (m.conv - 1) * m.channels * sizeof(float);
        const size_t kw = m.kv_heads * m.head_dim;
        const size_t kw_bytes = kw * sizeof(ink_half);
        for (const auto& slot : m.slots) {
            if (!slot.conv) continue;
            check(hipMemcpyAsync(dst, slot.conv, conv_bytes, hipMemcpyDeviceToHost, d.stream));
            dst += conv_bytes;
            const bool is_swa = m.layer[slot.physical].swa;
            const size_t keep = is_swa ? std::min<size_t>(size_t(position), m.window) : size_t(position);
            if (keep > 0) {
                if (keep > slot.capacity || (!is_swa && size_t(position) > slot.capacity))
                    throw std::runtime_error("Inkling slot capacity too small for snapshot_save");
                const size_t start = is_swa ? (size_t(position) - keep) : 0;
                const size_t first = start % slot.capacity;
                const size_t n1 = std::min<size_t>(keep, slot.capacity - first);
                const size_t n2 = keep - n1;
                check(hipMemcpyAsync(dst, slot.k + first * kw, n1 * kw_bytes, hipMemcpyDeviceToHost, d.stream));
                dst += n1 * kw_bytes;
                if (n2 > 0) {
                    check(hipMemcpyAsync(dst, slot.k, n2 * kw_bytes, hipMemcpyDeviceToHost, d.stream));
                    dst += n2 * kw_bytes;
                }
                check(hipMemcpyAsync(dst, slot.v + first * kw, n1 * kw_bytes, hipMemcpyDeviceToHost, d.stream));
                dst += n1 * kw_bytes;
                if (n2 > 0) {
                    check(hipMemcpyAsync(dst, slot.v, n2 * kw_bytes, hipMemcpyDeviceToHost, d.stream));
                    dst += n2 * kw_bytes;
                }
            }
        }
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_snapshot_restore(void* handle, void* engine, uint64_t position, const void* data, uint64_t bytes) {
    using namespace sdgpu;
    try {
        Device& d = device(handle);
        if (!engine || !data) throw std::runtime_error("invalid Inkling snapshot_restore arguments");
        auto& m = *static_cast<InkEngine*>(engine);
        const auto* src = static_cast<const uint8_t*>(data);
        const uint64_t snap_pos = ink_snapshot_validate(m, src, bytes);
        if (snap_pos != position) throw std::runtime_error("Inkling snapshot_restore position mismatch");
        size_t active = 0;
        for (const auto& slot : m.slots) if (slot.conv) ++active;
        const size_t flags_bytes = (active + 7) & ~size_t(7);
        src += sizeof(InkSnapshotHeader) + flags_bytes;
        const size_t conv_bytes = (m.conv - 1) * m.channels * sizeof(float);
        const size_t kw = m.kv_heads * m.head_dim;
        const size_t kw_bytes = kw * sizeof(ink_half);
        for (const auto& slot : m.slots) {
            if (!slot.conv) continue;
            check(hipMemcpyAsync(slot.conv, src, conv_bytes, hipMemcpyHostToDevice, d.stream));
            src += conv_bytes;
            const bool is_swa = m.layer[slot.physical].swa;
            const size_t keep = is_swa ? std::min<size_t>(size_t(position), m.window) : size_t(position);
            if (keep > 0) {
                if (keep > slot.capacity || (!is_swa && size_t(position) > slot.capacity))
                    throw std::runtime_error("Inkling slot capacity too small for snapshot_restore");
                const size_t start = is_swa ? (size_t(position) - keep) : 0;
                const size_t first = start % slot.capacity;
                const size_t n1 = std::min<size_t>(keep, slot.capacity - first);
                const size_t n2 = keep - n1;
                check(hipMemcpyAsync(slot.k + first * kw, src, n1 * kw_bytes, hipMemcpyHostToDevice, d.stream));
                src += n1 * kw_bytes;
                if (n2 > 0) {
                    check(hipMemcpyAsync(slot.k, src, n2 * kw_bytes, hipMemcpyHostToDevice, d.stream));
                    src += n2 * kw_bytes;
                }
                check(hipMemcpyAsync(slot.v + first * kw, src, n1 * kw_bytes, hipMemcpyHostToDevice, d.stream));
                src += n1 * kw_bytes;
                if (n2 > 0) {
                    check(hipMemcpyAsync(slot.v, src, n2 * kw_bytes, hipMemcpyHostToDevice, d.stream));
                    src += n2 * kw_bytes;
                }
            }
        }
        m.last_verify_rows = 0;
        m.last_tap_rows = 0;
        m.img_count = 0;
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
