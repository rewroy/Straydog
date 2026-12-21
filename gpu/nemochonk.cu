// NemoChonk architecture GPU kernels (HIP and CUDA unified).
// Implements 3-stream scalar hyper-connections, LayerNorm with bias, clamped squared-ReLU,
// Gated DeltaProduct (r = 3, d = 128, v = 64, conv_kernel = 4), FP16 MQA + BF16 indexer KV
// append, dense/sparse NoPE MQA attention, and 2-role (up + down) routed MoE (fast MXFP4
// and generic GGML decoders).
#include "core.hpp"
#include <mutex>
#include <set>
#include <unordered_map>

namespace sdgpu {

void op_span(Device& d, const void* pointer, size_t bytes, const char* what);

namespace {

// Lazy per-device IQ grid upload for this translation unit (only touched if an IQ quant is used).
std::mutex nemo_iq_mutex;
std::set<int> nemo_iq_devices;

void nemo_ensure_iq_grids(Device& d) {
    std::lock_guard<std::mutex> lock(nemo_iq_mutex);
    if (nemo_iq_devices.count(d.ordinal)) return;
    static constexpr int kinds[6] = {16, 17, 22, 18, 21, 29};
    const uint8_t* grids[6];
    size_t bytes[6];
    for (int i = 0; i < 6; ++i) {
        grids[i] = sd_iq_grid(kinds[i], &bytes[i]);
        if (!grids[i]) throw std::runtime_error("missing IQ grid table");
    }
    check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid2xxs), grids[0], bytes[0]));
    check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid2xs), grids[1], bytes[1]));
    check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid2s), grids[2], bytes[2]));
    check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid3xxs), grids[3], bytes[3]));
    check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid3s), grids[4], bytes[4]));
    check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid1s), grids[5], bytes[5]));
    nemo_iq_devices.insert(d.ordinal);
}

// Portable bit-parallel helpers for MXFP4 (kind 39) SWAR decode and INT8 DP4A.
#if defined(__HIPCC__)
typedef uint32_t nemo_word4 __attribute__((ext_vector_type(4)));
typedef nemo_word4 nemo_word4_b __attribute__((aligned(1)));
typedef _Float16 nemo_half2 __attribute__((ext_vector_type(2)));
typedef _Float16 nemo_half8 __attribute__((ext_vector_type(8)));
typedef float nemo_float8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ uint32_t nemo_perm(uint32_t high, uint32_t low, uint32_t select) {
    return __builtin_amdgcn_perm(high, low, select);
}
__device__ __forceinline__ int nemo_dot_s8s8(uint32_t weights, uint32_t x, int acc) {
    return __builtin_amdgcn_sudot4(true, int(weights), true, int(x), acc, false);
}
__device__ __forceinline__ uint32_t nemo_hadd(uint32_t a, uint32_t b) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(nemo_half2, a) + __builtin_bit_cast(nemo_half2, b));
}
__device__ __forceinline__ uint32_t nemo_hmul(uint32_t a, uint32_t b) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(nemo_half2, a) * __builtin_bit_cast(nemo_half2, b));
}
__device__ __forceinline__ uint32_t nemo_byte_pair(uint32_t bytes, int high) {
    return __builtin_amdgcn_perm(0x64646464u, bytes, high ? 0x04030402u : 0x04010400u);
}
#else
__device__ __forceinline__ uint32_t nemo_perm(uint32_t high, uint32_t low, uint32_t select) {
    const uint32_t nibbles = (select & 0x7u) | ((select >> 4) & 0x70u) | ((select >> 8) & 0x700u) | ((select >> 12) & 0x7000u);
    return __byte_perm(low, high, nibbles);
}
__device__ __forceinline__ uint32_t nemo_realign(uint32_t low, uint32_t high, uint32_t shift) {
    return __funnelshift_r(low, high, 8 * (shift & 3));
}
__device__ __forceinline__ int nemo_dot_s8s8(uint32_t weights, uint32_t x, int acc) {
    return __dp4a(int(weights), int(x), acc);
}
#endif

// Decode 4 MXFP4 nibbles (in low nibbles of each byte) into 4 signed doubled E2M1 INT8s.
__device__ __forceinline__ uint32_t nemo_fp4_signed(uint32_t nibbles) {
    const uint32_t select = nibbles & 0x07070707u;
    const uint32_t low = nemo_perm(0x0C080604u, 0x03020100u, select);
    const uint32_t high = nemo_perm(0xF4F8FAFCu, 0xFDFEFF00u, select);
    const uint32_t mask = ((nibbles >> 3) & 0x01010101u) * 0xFFu;
    return (low & ~mask) | (high & mask);
}

__device__ __forceinline__ void nemo_mxfp4_load_words(const uint8_t* codes, uint32_t (&q)[4]) {
#if defined(__HIPCC__)
    const nemo_word4 qv = *reinterpret_cast<const nemo_word4_b*>(codes);
    q[0] = qv[0]; q[1] = qv[1]; q[2] = qv[2]; q[3] = qv[3];
#else
    const uintptr_t addr = reinterpret_cast<uintptr_t>(codes);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    const uint32_t shift = uint32_t(addr & 3);
    const uint32_t w0 = __ldg(base + 0);
    const uint32_t w1 = __ldg(base + 1);
    const uint32_t w2 = __ldg(base + 2);
    const uint32_t w3 = __ldg(base + 3);
    const uint32_t w4 = shift ? __ldg(base + 4) : 0u;
    q[0] = nemo_realign(w0, w1, shift);
    q[1] = nemo_realign(w1, w2, shift);
    q[2] = nemo_realign(w2, w3, shift);
    q[3] = nemo_realign(w3, w4, shift);
#endif
}

// Quantize one 32-float group into 8 packed signed INT8 words + F32 scale.
__device__ __forceinline__ void nemo_q8_group(const float* from, uint32_t* values, float* scale) {
    float4 v[8];
    float top = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = *reinterpret_cast<const float4*>(from + 4 * i);
        top = fmaxf(top, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    const float inv = top > 0.0f ? (127.0f / top) : 0.0f;
    uint32_t words[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto byte = [&](float x) { return uint32_t(int(rintf(x * inv)) & 255); };
        words[i] = byte(v[i].x) | (byte(v[i].y) << 8) | (byte(v[i].z) << 16) | (byte(v[i].w) << 24);
    }
    uint4* to = reinterpret_cast<uint4*>(values);
    to[0] = uint4{words[0], words[1], words[2], words[3]};
    to[1] = uint4{words[4], words[5], words[6], words[7]};
    *scale = top / 127.0f;
}

__device__ __forceinline__ void nemo_q8_stage(uint32_t* xq, float* xd, const float* from, size_t groups) {
    for (size_t g = threadIdx.x; g < groups; g += blockDim.x) {
        nemo_q8_group(from + g * 32, xq + g * 8, xd + g);
    }
}

__device__ __forceinline__ float nemo_mxfp4_q8_block_dot(const uint8_t* b, const uint32_t* xq, float xd) {
    const uint32_t e = b[0];
    uint32_t q[4];
    nemo_mxfp4_load_words(b + 1, q);
    int sum = 0;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t lo = nemo_fp4_signed(q[m] & 0x0F0F0F0Fu);
        const uint32_t hi = nemo_fp4_signed((q[m] >> 4) & 0x0F0F0F0Fu);
        sum = nemo_dot_s8s8(lo, xq[m], sum);
        sum = nemo_dot_s8s8(hi, xq[4 + m], sum);
    }
    const float d = __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));
    return (d * xd) * float(sum);
}

// Per-device async pinned ring buffer for grouped MoE metadata (eliminates synchronous hipMemcpy stalls).
struct NemoMetaRing {
    static constexpr size_t SLOTS = 32;
    static constexpr size_t SLOT_BYTES = 16384; // up to 1024 experts * 16 B
    uint8_t* host = nullptr;
    hipEvent_t events[SLOTS] = {};
    bool armed[SLOTS] = {};
    size_t cursor = 0;
};
std::mutex nemo_ring_mutex;
std::unordered_map<int, NemoMetaRing> nemo_rings;

void nemo_upload_grouped_meta(Device& d, void* dst, const uint64_t* bases, const uint32_t* firsts,
                              const uint32_t* counts, size_t num_experts) {
    const size_t meta_bytes = num_experts * (sizeof(uint64_t) + 2 * sizeof(uint32_t));
    if (meta_bytes > NemoMetaRing::SLOT_BYTES) {
        std::vector<uint8_t> host_meta(meta_bytes);
        auto* hb = reinterpret_cast<uint64_t*>(host_meta.data());
        auto* hf = reinterpret_cast<uint32_t*>(hb + num_experts);
        auto* hc = hf + num_experts;
        std::memcpy(hb, bases, num_experts * sizeof(uint64_t));
        std::memcpy(hf, firsts, num_experts * sizeof(uint32_t));
        std::memcpy(hc, counts, num_experts * sizeof(uint32_t));
        check(hipMemcpy(dst, host_meta.data(), meta_bytes, hipMemcpyHostToDevice));
        return;
    }
    std::lock_guard<std::mutex> lock(nemo_ring_mutex);
    auto& ring = nemo_rings[d.ordinal];
    if (!ring.host) {
        if (hipHostMalloc(reinterpret_cast<void**>(&ring.host), NemoMetaRing::SLOTS * NemoMetaRing::SLOT_BYTES, 0) != hipSuccess) {
            ring.host = nullptr;
            std::vector<uint8_t> host_meta(meta_bytes);
            auto* hb = reinterpret_cast<uint64_t*>(host_meta.data());
            auto* hf = reinterpret_cast<uint32_t*>(hb + num_experts);
            auto* hc = hf + num_experts;
            std::memcpy(hb, bases, num_experts * sizeof(uint64_t));
            std::memcpy(hf, firsts, num_experts * sizeof(uint32_t));
            std::memcpy(hc, counts, num_experts * sizeof(uint32_t));
            check(hipMemcpy(dst, host_meta.data(), meta_bytes, hipMemcpyHostToDevice));
            return;
        }
        for (size_t i = 0; i < NemoMetaRing::SLOTS; ++i) {
            check(hipEventCreateWithFlags(&ring.events[i], hipEventDisableTiming));
        }
    }
    const size_t slot = ring.cursor;
    ring.cursor = (ring.cursor + 1) % NemoMetaRing::SLOTS;
    if (ring.armed[slot]) {
        check(hipEventSynchronize(ring.events[slot]));
    }
    uint8_t* ptr = ring.host + slot * NemoMetaRing::SLOT_BYTES;
    auto* hb = reinterpret_cast<uint64_t*>(ptr);
    auto* hf = reinterpret_cast<uint32_t*>(hb + num_experts);
    auto* hc = hf + num_experts;
    std::memcpy(hb, bases, num_experts * sizeof(uint64_t));
    std::memcpy(hf, firsts, num_experts * sizeof(uint32_t));
    std::memcpy(hc, counts, num_experts * sizeof(uint32_t));
    check(hipMemcpyAsync(dst, ptr, meta_bytes, hipMemcpyHostToDevice, d.stream));
    check(hipEventRecord(ring.events[slot], d.stream));
    ring.armed[slot] = true;
}

__device__ __forceinline__ float nemo_sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

__device__ __forceinline__ float nemo_silu(float x) {
    return x * nemo_sigmoid(x);
}

__device__ __forceinline__ float nemo_softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ float nemo_clamped_relu2_val(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    const float v = clamp > 0.0f ? clamp * tanhf(x / clamp) : x;
    return v * v;
}

__device__ __forceinline__ uint16_t nemo_float_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ float nemo_block_sum_256(float v, float* shared) {
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    for (unsigned offset = 16; offset; offset /= 2) v += __shfl_xor(v, offset, 32);
    if (lane == 0) shared[wave] = v;
    __syncthreads();
    if (wave == 0) {
        float w = lane < (blockDim.x / 32) ? shared[lane] : 0.0f;
        for (unsigned offset = 4; offset; offset /= 2) w += __shfl_xor(w, offset, 32);
        if (lane == 0) shared[0] = w;
    }
    __syncthreads();
    return shared[0];
}

// ============================================================================
// 1. 3-Stream Scalar Hyper-Connections (read + RMSNorm, 3x3 mix + write)
// ============================================================================

__global__ void __launch_bounds__(256) nemo_hc_read_kernel(
    const float* streams, size_t width,
    const float* w0, const float* norm0, float* out0,
    const float* w1, const float* norm1, float* out1, float eps) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const float* s0 = streams + (row * 3 + 0) * width;
    const float* s1 = streams + (row * 3 + 1) * width;
    const float* s2 = streams + (row * 3 + 2) * width;
    const float a0 = w0[0], a1 = w0[1], a2 = w0[2];
    const bool dual = (w1 != nullptr);
    const float b0 = dual ? w1[0] : 0.0f, b1 = dual ? w1[1] : 0.0f, b2 = dual ? w1[2] : 0.0f;

    __shared__ float reduce0[8], reduce1[8];
    float sum0 = 0.0f, sum1 = 0.0f;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float x0 = s0[c], x1 = s1[c], x2 = s2[c];
        const float u0 = a0 * x0 + a1 * x1 + a2 * x2;
        out0[row * width + c] = u0;
        sum0 = fmaf(u0, u0, sum0);
        if (dual) {
            const float u1 = b0 * x0 + b1 * x1 + b2 * x2;
            out1[row * width + c] = u1;
            sum1 = fmaf(u1, u1, sum1);
        }
    }
    const float inv0 = rsqrtf(nemo_block_sum_256(sum0, reduce0) / float(width) + eps);
    const float inv1 = dual ? rsqrtf(nemo_block_sum_256(sum1, reduce1) / float(width) + eps) : 0.0f;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        out0[row * width + c] *= inv0 * norm0[c];
        if (dual) out1[row * width + c] *= inv1 * norm1[c];
    }
}

__global__ void __launch_bounds__(256) nemo_hc_write_kernel(
    float* streams, size_t rows, size_t width,
    const float* mix, const float* w, const float* update) {
    SD_KERNEL_ACQUIRE;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * width) return;
    const size_t row = idx / width, c = idx % width;
    float* s0 = streams + (row * 3 + 0) * width + c;
    float* s1 = streams + (row * 3 + 1) * width + c;
    float* s2 = streams + (row * 3 + 2) * width + c;
    const float x0 = *s0, x1 = *s1, x2 = *s2, u = update[idx];
    *s0 = mix[0] * x0 + mix[1] * x1 + mix[2] * x2 + w[0] * u;
    *s1 = mix[3] * x0 + mix[4] * x1 + mix[5] * x2 + w[1] * u;
    *s2 = mix[6] * x0 + mix[7] * x1 + mix[8] * x2 + w[2] * u;
}

// ============================================================================
// 2. LayerNorm with mean subtraction, weight, and bias
// ============================================================================

__global__ void __launch_bounds__(256) nemo_layernorm_kernel(
    const float* input, const float* weight, const float* bias,
    size_t width, float eps, float* output) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const float* x = input + row * width;
    float* y = output + row * width;
    __shared__ float reduce[8];
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) sum += x[c];
    const float mean = nemo_block_sum_256(sum, reduce) / float(width);
    float var_sum = 0.0f;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float d = x[c] - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv = rsqrtf(nemo_block_sum_256(var_sum, reduce) / float(width) + eps);
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float w = weight ? weight[c] : 1.0f;
        const float b = bias ? bias[c] : 0.0f;
        y[c] = (x[c] - mean) * inv * w + b;
    }
}

// ============================================================================
// 3. Clamped Squared-ReLU
// ============================================================================

__global__ void __launch_bounds__(256) nemo_clamped_relu2_kernel(
    const float* input, size_t count, float clamp, float* output) {
    SD_KERNEL_ACQUIRE;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) output[idx] = nemo_clamped_relu2_val(input[idx], clamp);
}

// ============================================================================
// 4. Gated DeltaProduct (r = 3, d = 128, v = 64, conv_kernel = 4)
// ============================================================================

constexpr unsigned nemo_gdp_d = 128;
constexpr unsigned nemo_gdp_v = 64;
constexpr unsigned nemo_gdp_r = 3;
constexpr unsigned nemo_gdp_ct = 16;

// Fused single/few-token decode kernel (steps <= 8):
// Grid = (heads), Block = 128 threads.
// Each thread t = 0..127 owns:
//   - half = t / 64 (0 => keys 0..63, 1 => keys 64..127), col = t % 64
//   - register-resident state[head, half*64 .. half*64+63, col] (64 floats/thread)
// Performs causal conv1d(4) + SiLU, L2 norm of q & 3 k's, 3 Householder delta steps,
// state read on r=2, out * silu(gate), and per-head RMSNorm(64, rms_eps) * ssm_norm[h*64+col].
__global__ void __launch_bounds__(128) nemo_gdp_decode_kernel(
    const float* qkv, float* conv_history, const float* conv_taps,
    const float* gate, const float* alpha, const float* beta,
    const float* dt_bias, const float* ssm_a, const float* ssm_norm,
    float* state, size_t heads, size_t steps,
    float decay_min, float l2_eps, float rms_eps, float* output) {
    SD_KERNEL_ACQUIRE;
    const size_t h = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned half = tid / 64;
    const unsigned col = tid % 64;
    const unsigned key_base = half * 64;
    const size_t channels = heads * (nemo_gdp_d + nemo_gdp_r * (nemo_gdp_d + nemo_gdp_v));
    const size_t q_base = h * nemo_gdp_d;
    const size_t k_off = heads * nemo_gdp_d;
    const size_t v_off = heads * nemo_gdp_d * (1 + nemo_gdp_r);

    // Load 64 state floats per thread into registers.
    float mem[64];
    float* h_state = state + h * nemo_gdp_d * nemo_gdp_v;
    #pragma unroll
    for (unsigned i = 0; i < 64; ++i) {
        mem[i] = h_state[(key_base + i) * nemo_gdp_v + col];
    }

    // Load conv1d windows (3 previous inputs) and taps (4 floats) for this head's disjoint channels:
    //   - tid = 0..127 owns q[h, tid] and k[r=0..2, h, tid]
    //   - half == 0 (tid = 0..63) also owns v[r=0..2, h, col]
    const size_t ch_q = q_base + tid;
    const size_t ch_k[3] = {
        k_off + (0 * heads + h) * nemo_gdp_d + tid,
        k_off + (1 * heads + h) * nemo_gdp_d + tid,
        k_off + (2 * heads + h) * nemo_gdp_d + tid,
    };
    const size_t ch_v[3] = {
        v_off + (0 * heads + h) * nemo_gdp_v + col,
        v_off + (1 * heads + h) * nemo_gdp_v + col,
        v_off + (2 * heads + h) * nemo_gdp_v + col,
    };

    float wq[3], tq[4];
    float wk[3][3], tk[3][4];
    float wv[3][3], tv[3][4];
    #pragma unroll
    for (int j = 0; j < 3; ++j) wq[j] = conv_history[j * channels + ch_q];
    #pragma unroll
    for (int j = 0; j < 4; ++j) tq[j] = conv_taps[ch_q * 4 + j];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) wk[r][j] = conv_history[j * channels + ch_k[r]];
        #pragma unroll
        for (int j = 0; j < 4; ++j) tk[r][j] = conv_taps[ch_k[r] * 4 + j];
    }
    if (half == 0) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) wv[r][j] = conv_history[j * channels + ch_v[r]];
            #pragma unroll
            for (int j = 0; j < 4; ++j) tv[r][j] = conv_taps[ch_v[r] * 4 + j];
        }
    }

    const float head_dt = dt_bias[h];
    const float head_a = ssm_a[h];
    const float head_norm = (half == 0) ? ssm_norm[h * nemo_gdp_v + col] : 0.0f;

    __shared__ float sq[128], sk[3][128], sv[3][64];
    __shared__ float red[128], partial_col[64];
    __shared__ float s_decay, s_beta[3];

    for (size_t step = 0; step < steps; ++step) {
        const float* row = qkv + step * channels;

        // Conv1d + SiLU for q
        const float xq = row[ch_q];
        const float cq = nemo_silu(wq[0] * tq[0] + wq[1] * tq[1] + wq[2] * tq[2] + xq * tq[3]);
        wq[0] = wq[1]; wq[1] = wq[2]; wq[2] = xq;

        // Conv1d + SiLU for k[0..2]
        float ck[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float xk = row[ch_k[r]];
            ck[r] = nemo_silu(wk[r][0] * tk[r][0] + wk[r][1] * tk[r][1] + wk[r][2] * tk[r][2] + xk * tk[r][3]);
            wk[r][0] = wk[r][1]; wk[r][1] = wk[r][2]; wk[r][2] = xk;
        }

        // Conv1d + SiLU for v[0..2]
        if (half == 0) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float xv = row[ch_v[r]];
                sv[r][col] = nemo_silu(wv[r][0] * tv[r][0] + wv[r][1] * tv[r][1] + wv[r][2] * tv[r][2] + xv * tv[r][3]);
                wv[r][0] = wv[r][1]; wv[r][1] = wv[r][2]; wv[r][2] = xv;
            }
        }

        // Decay (applied on r=0 only) and 3 betas
        if (tid == 0) {
            float g = nemo_softplus(alpha[step * heads + h] + head_dt) * head_a;
            if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
            s_decay = expf(g);
            #pragma unroll
            for (int r = 0; r < 3; ++r) s_beta[r] = nemo_sigmoid(beta[(step * 3 + r) * heads + h]);
        }

        // L2 norm for q (with 1/sqrt(128)) and k[0..2]
        auto l2_reduce = [&](float val) -> float {
            red[tid] = val * val;
            __syncthreads();
            for (unsigned stride = 64; stride; stride /= 2) {
                if (tid < stride) red[tid] += red[tid + stride];
                __syncthreads();
            }
            return red[0];
        };
        const float q_inv = rsqrtf(l2_reduce(cq) + l2_eps) * (1.0f / sqrtf(float(nemo_gdp_d)));
        sq[tid] = cq * q_inv;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float k_inv = rsqrtf(l2_reduce(ck[r]) + l2_eps);
            sk[r][tid] = ck[r] * k_inv;
        }
        __syncthreads();

        // 3 Householder delta steps: r = 0 applies s_decay; r = 1, 2 apply 1.0
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float decay_r = (r == 0) ? s_decay : 1.0f;
            float pred = 0.0f;
            #pragma unroll
            for (unsigned i = 0; i < 64; ++i) {
                mem[i] *= decay_r;
                pred = fmaf(mem[i], sk[r][key_base + i], pred);
            }
            if (half == 1) partial_col[col] = pred;
            __syncthreads();
            if (half == 0) {
                const float total_pred = pred + partial_col[col];
                partial_col[col] = (sv[r][col] - total_pred) * s_beta[r];
            }
            __syncthreads();
            const float corr = partial_col[col];
            #pragma unroll
            for (unsigned i = 0; i < 64; ++i) {
                mem[i] = fmaf(sk[r][key_base + i], corr, mem[i]);
            }
            __syncthreads();
        }

        // State read on r = 2
        float out_part = 0.0f;
        #pragma unroll
        for (unsigned i = 0; i < 64; ++i) {
            out_part = fmaf(mem[i], sq[key_base + i], out_part);
        }
        if (half == 1) partial_col[col] = out_part;
        __syncthreads();

        // Output gate * silu(gate) BEFORE per-head RMSNorm(64, rms_eps) * ssm_norm[h*64+col]
        if (half == 0) {
            const float raw_out = out_part + partial_col[col];
            const size_t out_idx = (step * heads + h) * nemo_gdp_v + col;
            const float gated = raw_out * nemo_silu(gate[out_idx]);
            red[col] = gated * gated;
            partial_col[col] = gated;
        }
        __syncthreads();
        for (unsigned stride = 32; stride; stride /= 2) {
            if (half == 0 && col < stride) red[col] += red[col + stride];
            __syncthreads();
        }
        if (half == 0) {
            const float inv = rsqrtf(red[0] / float(nemo_gdp_v) + rms_eps);
            const size_t out_idx = (step * heads + h) * nemo_gdp_v + col;
            output[out_idx] = partial_col[col] * inv * head_norm;
        }
        __syncthreads();
    }

    // Write back updated state and conv_history.
    #pragma unroll
    for (unsigned i = 0; i < 64; ++i) {
        h_state[(key_base + i) * nemo_gdp_v + col] = mem[i];
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) conv_history[j * channels + ch_q] = wq[j];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) conv_history[j * channels + ch_k[r]] = wk[r][j];
    }
    if (half == 0) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) conv_history[j * channels + ch_v[r]] = wv[r][j];
        }
    }
}

// Prefill conv1d(kernel=4) + SiLU in place over channels (16,896).
__global__ void __launch_bounds__(256) nemo_gdp_conv_prefill_kernel(
    float* qkv, float* history, const float* taps, size_t channels, size_t steps) {
    SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float w0 = history[0 * channels + c];
    float w1 = history[1 * channels + c];
    float w2 = history[2 * channels + c];
    const float t0 = taps[c * 4 + 0], t1 = taps[c * 4 + 1], t2 = taps[c * 4 + 2], t3 = taps[c * 4 + 3];
    for (size_t s = 0; s < steps; ++s) {
        const float x = qkv[s * channels + c];
        const float sum = w0 * t0 + w1 * t1 + w2 * t2 + x * t3;
        w0 = w1; w1 = w2; w2 = x;
        qkv[s * channels + c] = nemo_silu(sum);
    }
    history[0 * channels + c] = w0;
    history[1 * channels + c] = w1;
    history[2 * channels + c] = w2;
}

// Scratch layout for chunked GDP prefill (CT = 16 virtual substeps over 3*steps):
// Per (chunk, head):
//   K: 16 * 128 floats
//   Q: 16 * 128 floats
//   U: 16 * 64  floats
//   W: 16 * 16  floats
//   B: 16 * 16  floats
//   g: 16 floats
//   e: 16 floats  (e[15] is always 1.0 so we also store g_end_hi, g_end_lo in ge[0..1])
//   ge: 2 floats  (g_end_hi, g_end_lo)
struct NemoGdpLayout {
    size_t chunks;
    size_t k_off, q_off, u_off, w_off, b_off, g_off, e_off, ge_off, total;
    __host__ __device__ NemoGdpLayout(size_t heads, size_t steps) {
        const size_t n_virt = steps * nemo_gdp_r;
        chunks = (n_virt + nemo_gdp_ct - 1) / nemo_gdp_ct;
        const size_t ch = chunks * heads;
        k_off = 0;
        q_off = k_off + ch * nemo_gdp_ct * nemo_gdp_d;
        u_off = q_off + ch * nemo_gdp_ct * nemo_gdp_d;
        w_off = u_off + ch * nemo_gdp_ct * nemo_gdp_v;
        b_off = w_off + ch * nemo_gdp_ct * nemo_gdp_ct;
        g_off = b_off + ch * nemo_gdp_ct * nemo_gdp_ct;
        e_off = g_off + ch * nemo_gdp_ct;
        ge_off = e_off + ch * nemo_gdp_ct;
        total = ge_off + ch * 2;
    }
};

// Grid = (chunks, heads), Block = 256 threads.
__global__ void __launch_bounds__(256) nemo_gdp_chunk_prep_kernel(
    const float* qkv, const float* alpha, const float* beta,
    const float* dt_bias, const float* ssm_a,
    size_t heads, size_t steps, float decay_min, float l2_eps, float* scratch) {
    SD_KERNEL_ACQUIRE;
    const NemoGdpLayout lay(heads, steps);
    const size_t chunk = blockIdx.x, h = blockIdx.y;
    const size_t ch_idx = chunk * heads + h;
    const size_t n_virt = steps * nemo_gdp_r;
    const size_t channels = heads * (nemo_gdp_d + nemo_gdp_r * (nemo_gdp_d + nemo_gdp_v));
    const size_t k_base_ch = heads * nemo_gdp_d;
    const size_t v_base_ch = heads * nemo_gdp_d * (1 + nemo_gdp_r);
    const unsigned tid = threadIdx.x;

    __shared__ float sk[16][128], sq[16][128], sv[16][64];
    __shared__ float sf[16], sb[16], sg[16], se[16];
    __shared__ float sL[16][16], sW[16][16], sB[16][16];

    // Load and L2-normalize K and Q (16 substeps x 128 dims).
    // 256 threads: 8 warps, each warp handles 2 substeps (32 lanes x 4 floats = 128).
    const unsigned wave = tid / 32, lane = tid % 32;
    for (unsigned s = wave; s < 16; s += 8) {
        const size_t u = chunk * 16 + s;
        float kv[4] = {0, 0, 0, 0}, qv[4] = {0, 0, 0, 0};
        if (u < n_virt) {
            const size_t tok = u / 3, r = u % 3;
            const float* row = qkv + tok * channels;
            const size_t ck = k_base_ch + (r * heads + h) * nemo_gdp_d;
            #pragma unroll
            for (int m = 0; m < 4; ++m) kv[m] = row[ck + lane + 32 * m];
            if (r == 2) {
                const size_t cq = h * nemo_gdp_d;
                #pragma unroll
                for (int m = 0; m < 4; ++m) qv[m] = row[cq + lane + 32 * m];
            }
        }
        float k_ss = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
        float q_ss = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3];
        for (unsigned off = 16; off; off /= 2) {
            k_ss += __shfl_xor(k_ss, off, 32);
            q_ss += __shfl_xor(q_ss, off, 32);
        }
        const float k_inv = (u < n_virt) ? rsqrtf(k_ss + l2_eps) : 0.0f;
        const float q_inv = (u < n_virt && (u % 3) == 2) ? (rsqrtf(q_ss + l2_eps) * (1.0f / sqrtf(float(nemo_gdp_d)))) : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            sk[s][lane + 32 * m] = kv[m] * k_inv;
            sq[s][lane + 32 * m] = qv[m] * q_inv;
        }
    }

    // Load V (16 x 64 = 1024 floats).
    for (unsigned i = tid; i < 16 * 64; i += 256) {
        const unsigned s = i / 64, c = i % 64;
        const size_t u = chunk * 16 + s;
        if (u < n_virt) {
            const size_t tok = u / 3, r = u % 3;
            sv[s][c] = qkv[tok * channels + v_base_ch + (r * heads + h) * nemo_gdp_v + c];
        } else {
            sv[s][c] = 0.0f;
        }
    }

    // Decays and betas (16 substeps).
    if (tid < 16) {
        const size_t u = chunk * 16 + tid;
        float f = 1.0f, b = 0.0f;
        if (u < n_virt) {
            const size_t tok = u / 3, r = u % 3;
            b = nemo_sigmoid(beta[(tok * 3 + r) * heads + h]);
            if (r == 0) {
                float g = nemo_softplus(alpha[tok * heads + h] + dt_bias[h]) * ssm_a[h];
                if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
                f = expf(g);
            }
        }
        sf[tid] = f;
        sb[tid] = b;
    }
    __syncthreads();

    // Write normalized K and Q to scratch.
    float* k_out = scratch + lay.k_off + ch_idx * 16 * 128;
    float* q_out = scratch + lay.q_off + ch_idx * 16 * 128;
    for (unsigned i = tid; i < 16 * 128; i += 256) {
        const unsigned s = i / 128, d = i % 128;
        k_out[i] = sk[s][d];
        q_out[i] = sq[s][d];
    }

    // Exact F64 decay products g[t] and e[s] = R[15][s], plus g_end split (hi, lo).
    if (tid == 0) {
        double g = 1.0;
        for (int t = 0; t < 16; ++t) {
            g *= double(sf[t]);
            sg[t] = float(g);
            scratch[lay.g_off + ch_idx * 16 + t] = float(g);
        }
        const float g_hi = float(g);
        const float g_lo = float(g - double(g_hi));
        scratch[lay.ge_off + ch_idx * 2 + 0] = g_hi;
        scratch[lay.ge_off + ch_idx * 2 + 1] = g_lo;
        double e = 1.0;
        for (int s = 15; s >= 0; --s) {
            se[s] = float(e);
            scratch[lay.e_off + ch_idx * 16 + s] = float(e);
            e *= double(sf[s]);
        }
    }
    __syncthreads();

    // Gram matrices L[t][s] (s < t) and B[t][s] (s <= t): 256 threads = 1 thread per (t, s) pair!
    const unsigned t = tid / 16, s = tid % 16;
    if (s <= t) {
        double r_ts = 1.0;
        for (unsigned j = s + 1; j <= t; ++j) r_ts *= double(sf[j]);
        const float rf = float(r_ts);
        float gk = 0.0f, gq = 0.0f;
        #pragma unroll 8
        for (unsigned d = 0; d < 128; ++d) {
            const float ks = sk[s][d];
            if (s < t) gk = fmaf(ks, sk[t][d], gk);
            gq = fmaf(ks, sq[t][d], gq);
        }
        sL[t][s] = (s < t) ? (sb[t] * rf * gk) : 0.0f;
        sB[t][s] = rf * gq;
    } else {
        sL[t][s] = 0.0f;
        sB[t][s] = 0.0f;
    }
    __syncthreads();

    // Write B to scratch.
    scratch[lay.b_off + ch_idx * 256 + tid] = sB[t][s];

    // Solve (I + L) W = diag(beta * g): 16 threads, one per column s = 0..15.
    if (tid < 16) {
        const unsigned col = tid;
        for (unsigned row = 0; row < 16; ++row) {
            if (row < col) {
                sW[row][col] = 0.0f;
            } else if (row == col) {
                sW[row][col] = sb[row] * sg[row];
            } else {
                float acc = 0.0f;
                for (unsigned m = col; m < row; ++m) acc = fmaf(sL[row][m], sW[m][col], acc);
                sW[row][col] = -acc;
            }
        }
    }
    __syncthreads();
    scratch[lay.w_off + ch_idx * 256 + tid] = sW[t][s];

    // Solve (I + L) U = beta * V: 64 threads, one per value column c = 0..63.
    if (tid < 64) {
        const unsigned c = tid;
        float u_col[16];
        for (unsigned row = 0; row < 16; ++row) {
            float val = sb[row] * sv[row][c];
            for (unsigned m = 0; m < row; ++m) val -= sL[row][m] * u_col[m];
            u_col[row] = val;
            scratch[lay.u_off + ch_idx * 16 * 64 + row * 64 + c] = val;
        }
    }
}

// Grid = (heads, 4), Block = 128 threads:
//   - blockIdx.y = col_tile (0..3 => 16 value columns per block => 48 blocks on TP=2, 96 on single GPU!)
//   - half = tid / 16 (0..7 => 8 slices of 16 keys each), vc = tid % 16 (col = col_tile * 16 + vc)
//   - Only 16 state floats per thread in registers (zero spilling!) and 1 barrier for all outputs in a chunk.
__global__ void __launch_bounds__(128) nemo_gdp_chunk_scan_kernel(
    const float* scratch, float* state, size_t heads, size_t steps, float* raw_out) {
    SD_KERNEL_ACQUIRE;
    const NemoGdpLayout lay(heads, steps);
    const size_t h = blockIdx.x;
    const unsigned col_tile = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned half = tid / 16;   // 0..7
    const unsigned vc = tid % 16;     // 0..15
    const unsigned col = col_tile * 16 + vc;
    const unsigned key_base = half * 16;
    const size_t n_virt = steps * nemo_gdp_r;

    float mem[16];
    float* h_state = state + h * nemo_gdp_d * nemo_gdp_v;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        mem[i] = h_state[(key_base + i) * nemo_gdp_v + col];
    }

    __shared__ float sK[16][128], sQ[16][128];
    __shared__ float sPart[8][16][16];
    __shared__ float sP[16][16], sC[16][16], sW[16][16], sB[16][16];
    __shared__ float sg[16], se[16], s_ghi, s_glo;

    for (size_t chunk = 0; chunk < lay.chunks; ++chunk) {
        const size_t ch_idx = chunk * heads + h;
        const float* k_in = scratch + lay.k_off + ch_idx * 16 * 128;
        const float* q_in = scratch + lay.q_off + ch_idx * 16 * 128;
        const float* u_in = scratch + lay.u_off + ch_idx * 16 * 64;
        const float* w_in = scratch + lay.w_off + ch_idx * 256;
        const float* b_in = scratch + lay.b_off + ch_idx * 256;

        for (unsigned i = tid; i < 16 * 128; i += 128) {
            sK[i / 128][i % 128] = k_in[i];
            sQ[i / 128][i % 128] = q_in[i];
        }
        for (unsigned i = tid; i < 256; i += 128) {
            sW[i / 16][i % 16] = w_in[i];
            sB[i / 16][i % 16] = b_in[i];
        }
        if (tid < 16) {
            sg[tid] = scratch[lay.g_off + ch_idx * 16 + tid];
            se[tid] = scratch[lay.e_off + ch_idx * 16 + tid];
        }
        if (tid == 0) {
            s_ghi = scratch[lay.ge_off + ch_idx * 2 + 0];
            s_glo = scratch[lay.ge_off + ch_idx * 2 + 1];
        }
        __syncthreads();

        // 1. P[s, col] = K[s] . S[:, col] across 8 halves of 16 keys each.
        // Keep the outer loop un-unrolled so LLVM does not hoist all 256 sK loads into VGPRs (eliminates 400B spill).
        #pragma unroll 1
        for (unsigned s = 0; s < 16; ++s) {
            float acc = 0.0f;
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i) acc = fmaf(mem[i], sK[s][key_base + i], acc);
            sPart[half][s][vc] = acc;
        }
        __syncthreads();

        // Reduce 8 halves into sP[s][vc] (128 threads: 16 rows * 8 -> or half==0 over 16 rows; 256 elems = 2/thread!).
        for (unsigned idx = tid; idx < 256; idx += 128) {
            const unsigned s = idx / 16, c = idx % 16;
            sP[s][c] = (sPart[0][s][c] + sPart[1][s][c]) + (sPart[2][s][c] + sPart[3][s][c])
                     + (sPart[4][s][c] + sPart[5][s][c]) + (sPart[6][s][c] + sPart[7][s][c]);
        }
        __syncthreads();

        // 2. C[s, col] = U[s, col] - sum_{m <= s} W[s, m] * P[m, col] (16 threads in half == 0).
        if (half == 0) {
            #pragma unroll
            for (unsigned s = 0; s < 16; ++s) {
                float acc = u_in[s * 64 + col];
                for (unsigned m = 0; m <= s; ++m) acc -= sW[s][m] * sP[m][vc];
                sC[s][vc] = acc;
            }
        }
        // 3a. Compute Q[s] . S[:, col] for all output substeps (u % 3 == 2) in one batch!
        for (unsigned s = 0; s < 16; ++s) {
            const size_t u = chunk * 16 + s;
            if (u >= n_virt || (u % 3) != 2) continue;
            float sq_part = 0.0f;
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i) sq_part = fmaf(mem[i], sQ[s][key_base + i], sq_part);
            sPart[half][s][vc] = sq_part;
        }
        __syncthreads();

        // 3b. Finalize all outputs in this chunk (16 threads in half == 0).
        if (half == 0) {
            for (unsigned s = 0; s < 16; ++s) {
                const size_t u = chunk * 16 + s;
                if (u >= n_virt || (u % 3) != 2) continue;
                const float qdot = (sPart[0][s][vc] + sPart[1][s][vc]) + (sPart[2][s][vc] + sPart[3][s][vc])
                                 + (sPart[4][s][vc] + sPart[5][s][vc]) + (sPart[6][s][vc] + sPart[7][s][vc]);
                float out_val = sg[s] * qdot;
                for (unsigned m = 0; m <= s; ++m) out_val = fmaf(sB[s][m], sC[m][vc], out_val);
                const size_t tok = u / 3;
                raw_out[(tok * heads + h) * nemo_gdp_v + col] = out_val;
            }
        }

        // 4. State update: S = g_end * S + sum_s (e[s] * K[s]) (x) C[s]
        const float ghi = s_ghi, glo = s_glo;
        #pragma unroll 1
        for (unsigned i = 0; i < 16; ++i) {
            float delta = 0.0f;
            #pragma unroll 4
            for (unsigned s = 0; s < 16; ++s) {
                delta = fmaf(se[s] * sK[s][key_base + i], sC[s][vc], delta);
            }
            mem[i] = fmaf(ghi, mem[i], fmaf(glo, mem[i], delta));
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        h_state[(key_base + i) * nemo_gdp_v + col] = mem[i];
    }
}

// Prefill GDP output post-processing: rms_norm(out * silu(gate), 64, rms_eps) * ssm_norm[h*64+col].
// Grid = (steps * heads), Block = 64 threads.
__global__ void __launch_bounds__(64) nemo_gdp_post_kernel(
    const float* raw_out, const float* gate, const float* ssm_norm,
    size_t heads, float rms_eps, float* output) {
    SD_KERNEL_ACQUIRE;
    const size_t block = blockIdx.x;
    const size_t h = block % heads;
    const unsigned col = threadIdx.x;
    const size_t idx = block * nemo_gdp_v + col;
    const float gated = raw_out[idx] * nemo_silu(gate[idx]);
    __shared__ float red[64];
    red[col] = gated * gated;
    __syncthreads();
    for (unsigned stride = 32; stride; stride /= 2) {
        if (col < stride) red[col] += red[col + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / float(nemo_gdp_v) + rms_eps);
    output[idx] = gated * inv * ssm_norm[h * nemo_gdp_v + col];
}

// ============================================================================
// 5. MQA KV + Indexer K Append & NoPE Dense/Sparse MQA Attention
// ============================================================================

__global__ void __launch_bounds__(256) nemo_kv_append_kernel(
    const float* k, const float* v, const float* idx_k,
    const int32_t* positions, size_t rows, size_t kv_dim, size_t idx_dim,
    __half* k_cache, __half* v_cache, uint16_t* idx_k_cache, size_t cache_rows) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.y;
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int32_t pos = positions[row];
    if (pos < 0 || size_t(pos) >= cache_rows) return;
    if (col < kv_dim) {
        k_cache[size_t(pos) * kv_dim + col] = __float2half_rn(k[row * kv_dim + col]);
        v_cache[size_t(pos) * kv_dim + col] = __float2half_rn(v[row * kv_dim + col]);
    }
    if (idx_k && idx_k_cache && col < idx_dim) {
        idx_k_cache[size_t(pos) * idx_dim + col] = nemo_float_to_bf16(idx_k[row * idx_dim + col]);
    }
}

// MQA Attention (1 KV head shared across all `heads` Q heads, head_dim = 256, NoPE, FP16 KV):
// Split-K kernel: Grid = (splits, heads, rows), Block = 256 threads (1 thread per dim = 0..255).
// When splits == 1, writes directly to `out`; when splits > 1, writes partial (m, l, acc[256]) to
// scratch and a tiny combine kernel finishes it.
// Supports both dense causal (selected == nullptr) and sparse top_k (selected != nullptr).
__global__ void __launch_bounds__(256) nemo_mqa_split_kernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const int32_t* positions, const int32_t* selected, size_t top_k,
    size_t heads, size_t dim, float scale, size_t splits,
    float* partial_out, float* partial_ml, float* out) {
    SD_KERNEL_ACQUIRE;
    const size_t split = blockIdx.x;
    const size_t head = blockIdx.y;
    const size_t row = blockIdx.z;
    const unsigned d = threadIdx.x; // 0..255 (dim == 256)
    const int32_t pos = positions[row];
    const size_t total = selected ? top_k : size_t(pos + 1);
    const size_t per_split = (total + splits - 1) / splits;
    const size_t begin = split * per_split;
    const size_t end = min(total, begin + per_split);

    const float qv = (d < dim) ? (q[(row * heads + head) * dim + d] * scale) : 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    __shared__ float red[8];

    const int32_t* row_sel = selected ? (selected + row * top_k) : nullptr;
    for (size_t idx = begin; idx < end; ++idx) {
        const int32_t kpos = row_sel ? row_sel[idx] : int32_t(idx);
        if (kpos < 0 || kpos > pos) continue;
        const float kv = (d < dim) ? __half2float(k_cache[size_t(kpos) * dim + d]) : 0.0f;
        const float dot = nemo_block_sum_256(qv * kv, red);
        const float vv = (d < dim) ? __half2float(v_cache[size_t(kpos) * dim + d]) : 0.0f;
        const float new_m = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float p = expf(dot - new_m);
        l = l * alpha + p;
        acc = acc * alpha + p * vv;
        m = new_m;
    }

    if (splits == 1) {
        if (d < dim) out[(row * heads + head) * dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
    } else {
        const size_t slot = (row * heads + head) * splits + split;
        if (d < dim) partial_out[slot * dim + d] = acc;
        if (d == 0) {
            partial_ml[slot * 2 + 0] = m;
            partial_ml[slot * 2 + 1] = l;
        }
    }
}

// Shared-KV MQA decode kernel: reads FP16 K/V ONCE across all `heads` (<= MAX_H) Q heads!
// Grid = (splits, rows), Block = 256 threads (dim == 256).
template<int MAX_H>
__global__ void __launch_bounds__(256) nemo_mqa_shared_kv_kernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const int32_t* positions, const int32_t* selected, size_t top_k,
    size_t heads, size_t dim, float scale, size_t splits,
    float* partial_out, float* partial_ml, float* out) {
    SD_KERNEL_ACQUIRE;
    const size_t split = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned d = threadIdx.x; // 0..255
    const unsigned lane = d % 32, wave = d / 32;
    const int32_t pos = positions[row];
    const size_t total = selected ? top_k : size_t(pos + 1);
    const size_t per_split = (total + splits - 1) / splits;
    const size_t begin = split * per_split;
    const size_t end = min(total, begin + per_split);

    float qv[MAX_H], m[MAX_H], l[MAX_H], acc[MAX_H];
    #pragma unroll
    for (int h = 0; h < MAX_H; ++h) {
        qv[h] = (size_t(h) < heads && d < dim) ? (q[(row * heads + h) * dim + d] * scale) : 0.0f;
        m[h] = -INFINITY;
        l[h] = 0.0f;
        acc[h] = 0.0f;
    }

    __shared__ float red[MAX_H][8];
    __shared__ float dot_s[MAX_H];

    const int32_t* row_sel = selected ? (selected + row * top_k) : nullptr;
    for (size_t idx = begin; idx < end; ++idx) {
        const int32_t kpos = row_sel ? row_sel[idx] : int32_t(idx);
        if (kpos < 0 || kpos > pos) continue;
        const float kv = (d < dim) ? __half2float(k_cache[size_t(kpos) * dim + d]) : 0.0f;
        const float vv = (d < dim) ? __half2float(v_cache[size_t(kpos) * dim + d]) : 0.0f;
        #pragma unroll
        for (int h = 0; h < MAX_H; ++h) {
            if (size_t(h) < heads) {
                float p = qv[h] * kv;
                for (unsigned off = 16; off; off /= 2) p += __shfl_xor(p, off, 32);
                if (lane == 0) red[h][wave] = p;
            }
        }
        __syncthreads();
        if (d < heads) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += red[d][w];
            dot_s[d] = s;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < MAX_H; ++h) {
            if (size_t(h) < heads) {
                const float dot = dot_s[h];
                const float new_m = fmaxf(m[h], dot);
                const float alpha = (m[h] == -INFINITY) ? 0.0f : expf(m[h] - new_m);
                const float p = expf(dot - new_m);
                l[h] = l[h] * alpha + p;
                acc[h] = acc[h] * alpha + p * vv;
                m[h] = new_m;
            }
        }
    }

    if (splits == 1) {
        if (d < dim) {
            #pragma unroll
            for (int h = 0; h < MAX_H; ++h) {
                if (size_t(h) < heads) {
                    out[(row * heads + h) * dim + d] = (l[h] > 0.0f) ? (acc[h] / l[h]) : 0.0f;
                }
            }
        }
    } else {
        #pragma unroll
        for (int h = 0; h < MAX_H; ++h) {
            if (size_t(h) < heads) {
                const size_t slot = (row * heads + h) * splits + split;
                if (d < dim) partial_out[slot * dim + d] = acc[h];
                if (d == 0) {
                    partial_ml[slot * 2 + 0] = m[h];
                    partial_ml[slot * 2 + 1] = l[h];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) nemo_mqa_combine_kernel(
    const float* partial_out, const float* partial_ml,
    size_t heads, size_t dim, size_t splits, float* out) {
    SD_KERNEL_ACQUIRE;
    const size_t head = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned d = threadIdx.x;
    if (d >= dim) return;
    const size_t base = (row * heads + head) * splits;
    float m = -INFINITY;
    for (size_t s = 0; s < splits; ++s) m = fmaxf(m, partial_ml[(base + s) * 2 + 0]);
    float l = 0.0f, acc = 0.0f;
    for (size_t s = 0; s < splits; ++s) {
        const float ms = partial_ml[(base + s) * 2 + 0];
        const float ls = partial_ml[(base + s) * 2 + 1];
        if (ls > 0.0f) {
            const float scale = expf(ms - m);
            l += ls * scale;
            acc = fmaf(partial_out[(base + s) * dim + d], scale, acc);
        }
    }
    out[(row * heads + head) * dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

#if defined(__HIPCC__)
// RDNA4 FP16 WMMA prefill MQA attention (dim == 256, heads <= 16, 1 KV head, dense causal or sparse top_k).
// Grid = (rows), Block = 128 (4 waves). Each wave strides 16-key tiles independently with zero barriers in the KV loop;
// total LDS is ~15.4 KiB (4 WG/CU occupancy) vs scalar 1-KV-at-a-time 2-barriers/token.
__global__ void __launch_bounds__(128) nemo_mqa_prefill_wmma_rdna4_kernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const int32_t* positions, const int32_t* selected, size_t top_k,
    size_t heads, float scale, float* out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    SD_KERNEL_ACQUIRE;
    constexpr unsigned W = 4;
    constexpr unsigned Q_STRIDE = 264;
    constexpr unsigned V_STRIDE = 24;
    const size_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned half = lane >> 4;
    const unsigned n = lane & 15u;

    const int32_t pos = positions[row];
    const size_t total = selected ? top_k : size_t(pos + 1);
    const int32_t* row_sel = selected ? (selected + row * top_k) : nullptr;

    __shared__ __align__(16) uint32_t shared_q_merge[16 * Q_STRIDE / 2]; // 8,448 B (Q FP16 -> merge F32)
    __shared__ __align__(16) _Float16 v_tile[W][32 * V_STRIDE + 32];     // 6,400 B (wave-private V^T)
    __shared__ float sm[W][16];
    __shared__ float sl[W][16];
    __shared__ float s_m_all[16];
    __shared__ float s_inv_l[16];

    _Float16* sq = reinterpret_cast<_Float16*>(shared_q_merge);
    {
        typedef _Float16 half4 __attribute__((ext_vector_type(4)));
        const float4* src = reinterpret_cast<const float4*>(q + row * heads * 256);
        for (unsigned i = tid; i < 16 * 64; i += 128) {
            const unsigned h = i >> 6;
            const unsigned c4 = i & 63u;
            const float4 x = (h < heads) ? src[i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
            *reinterpret_cast<half4*>(sq + h * Q_STRIDE + c4 * 4) =
                half4{_Float16(x.x), _Float16(x.y), _Float16(x.z), _Float16(x.w)};
        }
    }
    __syncthreads();

    const _Float16* q_row = sq + n * Q_STRIDE + 8 * half;
    _Float16* tile = v_tile[wave];
    nemo_float8 sums[16] = {};
    float maximum = -INFINITY;
    float total_l = 0.0f;
    const float scale_log2 = scale * 1.4426950408889634f;

    for (size_t k0 = size_t(wave) * 16; k0 < total; k0 += size_t(W) * 16) {
        const size_t slot = k0 + n;
        const int32_t kpos = (slot < total) ? (row_sel ? row_sel[slot] : int32_t(slot)) : -1;
        const bool live = (kpos >= 0 && kpos <= pos);
        const uint32_t mask = __builtin_amdgcn_ballot_w32(live);
        if (!mask) continue;

        const __half* k_ptr = live ? (k_cache + size_t(kpos) * 256) : nullptr;
        nemo_float8 score = {};
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            nemo_half8 ka = {};
            if (live) {
                const uint4 raw = *reinterpret_cast<const uint4*>(k_ptr + j * 16 + half * 8);
                memcpy(&ka, &raw, 16);
            }
            const nemo_half8 qb = *reinterpret_cast<const nemo_half8*>(q_row + j * 16);
            score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka, qb, score);
        }

        float p[8];
        float highest = -INFINITY;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const bool valid = ((mask >> (8 * half + i)) & 1u) != 0u;
            p[i] = valid ? (score[i] * scale_log2) : -INFINITY;
            highest = fmaxf(highest, p[i]);
        }
        highest = fmaxf(highest, __shfl_xor(highest, 16, 32));
        const float updated = fmaxf(maximum, highest);
        const float offset = (updated == -INFINITY) ? 0.0f : updated;
        float sum_p = 0.0f;
        nemo_half8 prob;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float w = (p[i] == -INFINITY) ? 0.0f : exp2f(p[i] - offset);
            sum_p += w;
            prob[i] = _Float16(w);
        }
        sum_p += __shfl_xor(sum_p, 16, 32);
        const float rescale = (maximum == -INFINITY) ? 0.0f : exp2f(maximum - offset);
        total_l = total_l * rescale + sum_p;
        maximum = updated;
        if (rescale != 1.0f) {
            #pragma unroll
            for (unsigned dt = 0; dt < 16; ++dt) sums[dt] *= rescale;
        }

        const __half* v_ptr = live ? (v_cache + size_t(kpos) * 256) : nullptr;
        #pragma unroll
        for (unsigned b = 0; b < 8; ++b) {
            uint4 r0 = {}, r1 = {};
            if (live) {
                const __half* vp = v_ptr + b * 32 + half * 16;
                r0 = *reinterpret_cast<const uint4*>(vp);
                r1 = *reinterpret_cast<const uint4*>(vp + 8);
            }
            _Float16 vv[16];
            memcpy(vv, &r0, 16);
            memcpy(vv + 8, &r1, 16);
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i) {
                const unsigned dr = half * 16 + i;
                tile[dr * V_STRIDE + (dr >> 4) * 16 + n] = vv[i];
            }
            const nemo_half8 va0 = *reinterpret_cast<const nemo_half8*>(tile + n * V_STRIDE + 8 * half);
            const nemo_half8 va1 = *reinterpret_cast<const nemo_half8*>(tile + (16 + n) * V_STRIDE + 16 + 8 * half);
            sums[2 * b + 0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va0, prob, sums[2 * b + 0]);
            sums[2 * b + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va1, prob, sums[2 * b + 1]);
        }
    }

    if (half == 0) {
        sm[wave][n] = maximum;
        sl[wave][n] = total_l;
    }
    __syncthreads();

    if (tid < 16) {
        float m_all = -INFINITY;
        #pragma unroll
        for (unsigned w = 0; w < W; ++w) m_all = fmaxf(m_all, sm[w][tid]);
        float l_all = 0.0f;
        if (m_all != -INFINITY) {
            #pragma unroll
            for (unsigned w = 0; w < W; ++w) {
                if (sl[w][tid] > 0.0f) l_all += sl[w][tid] * exp2f(sm[w][tid] - m_all);
            }
        }
        s_m_all[tid] = m_all;
        s_inv_l[tid] = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    const float w_scale = (total_l > 0.0f && s_m_all[n] != -INFINITY)
        ? (exp2f(maximum - s_m_all[n]) * s_inv_l[n])
        : 0.0f;
    // Reuse shared_q_merge as float merge_o[4][16][32] (8,192 B <= 8,448 B): 2 dim tiles (32 dims) per sync!
    float* merge_o = reinterpret_cast<float*>(shared_q_merge);
    for (unsigned b = 0; b < 8; ++b) {
        float* dst_w = merge_o + (wave * 16 + n) * 32;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            dst_w[0 + 8 * half + i] = sums[2 * b + 0][i] * w_scale;
            dst_w[16 + 8 * half + i] = sums[2 * b + 1][i] * w_scale;
        }
        __syncthreads();
        for (unsigned idx = tid; idx < heads * 32; idx += 128) {
            const unsigned h = idx >> 5;
            const unsigned d32 = idx & 31u;
            const float v = (merge_o[(0 * 16 + h) * 32 + d32] + merge_o[(1 * 16 + h) * 32 + d32])
                          + (merge_o[(2 * 16 + h) * 32 + d32] + merge_o[(3 * 16 + h) * 32 + d32]);
            out[(row * heads + h) * 256 + b * 32 + d32] = v;
        }
        if (b < 7) __syncthreads();
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)positions; (void)selected;
    (void)top_k; (void)heads; (void)scale; (void)out;
#endif
}
#endif

// ============================================================================
// 6. 2-Role Routed MoE (MXFP4 fast path + generic GGML fallback)
// ============================================================================

// Fast MXFP4 (kind 39) dot product of one 32-element block (17 bytes) against x[0..31].
__device__ __forceinline__ float nemo_mxfp4_block_dot(const uint8_t* b, const float* x) {
    const unsigned e = b[0];
    const float scale = __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned byte = b[1 + i];
        const int lo = table16_s8(0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu, byte & 15u);
        const int hi = table16_s8(0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu, byte >> 4);
        acc = fmaf(float(lo), x[i], acc);
        acc = fmaf(float(hi), x[i + 16], acc);
    }
    return acc * scale;
}

template<int kind>
__device__ __forceinline__ float nemo_row_dot_generic(const uint8_t* row_ptr, size_t cols, const float* x, unsigned sub, unsigned lanes) {
    float sum = 0.0f;
    for (size_t c = sub; c < cols; c += lanes) sum = fmaf(weight<kind>(row_ptr, c), x[c], sum);
    return sum;
}

__device__ __forceinline__ float nemo_row_dot_dispatch(const uint8_t* row_ptr, int kind, size_t cols, const float* x, unsigned sub, unsigned lanes) {
    if (kind == 39 && (cols % 32 == 0)) {
        const size_t blocks = cols / 32;
        float sum = 0.0f;
        for (size_t blk = sub; blk < blocks; blk += lanes) {
            sum += nemo_mxfp4_block_dot(row_ptr + blk * 17, x + blk * 32);
        }
        return sum;
    }
    #define SD_NEMO_DOT(fmt) case fmt: return nemo_row_dot_generic<fmt>(row_ptr, cols, x, sub, lanes);
    switch (kind) {
        SD_FORMATS(SD_NEMO_DOT)
        default: return 0.0f;
    }
    #undef SD_NEMO_DOT
}

constexpr size_t nemo_inline_routes = 64;

struct NemoInlineBases {
    uint64_t ptrs[nemo_inline_routes];
    bool use_inline;
};

__device__ __forceinline__ uint64_t nemo_route_base(
    const NemoInlineBases& inl, const uint64_t* table, uint64_t table_count,
    const int32_t* ids, size_t route_idx) {
    if (inl.use_inline) return inl.ptrs[route_idx];
    const int32_t id = ids[route_idx];
    if (id < 0 || uint64_t(id) >= table_count) return 0;
    return table[id];
}

// Stage 1 (decode / few rows): up [ffn_rows, hidden] -> clamped_relu2(clamp).
// Grid = (ceil(ffn_rows / rows_per_block), rows * top_k), Block = 256 threads (8 warps).
// 8 lanes per row => 4 rows per warp => 32 rows per block.
__global__ void __launch_bounds__(256) nemo_moe_up_kernel(
    NemoInlineBases inl, const uint64_t* table, uint64_t table_count, const int32_t* ids,
    uint64_t up_offset, int up_kind, size_t up_row_bytes,
    size_t hidden, size_t ffn, size_t ffn_first, size_t ffn_rows,
    size_t top_k, const float* input, size_t input_stride, float clamp, float* product) {
    SD_KERNEL_ACQUIRE;
    const size_t route_idx = blockIdx.y;
    const uint64_t base = nemo_route_base(inl, table, table_count, ids, route_idx);
    if (!base) return;
    const size_t token = route_idx / top_k;
    const float* x = input + token * input_stride;

    extern __shared__ float sx[];
    for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) sx[c] = x[c];
    __syncthreads();

    constexpr unsigned LANES = 8;
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const unsigned sub = lane % LANES;
    const size_t local_row = size_t(blockIdx.x) * 32 + wave * 4 + (lane / LANES);
    if (local_row >= ffn_rows) return;

    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + up_offset + local_row * up_row_bytes;
    float acc = nemo_row_dot_dispatch(row_ptr, up_kind, hidden, sx, sub, LANES);
    for (unsigned off = LANES / 2; off; off /= 2) acc += __shfl_xor(acc, off, 32);
    if (sub == 0) {
        product[route_idx * ffn + ffn_first + local_row] = nemo_clamped_relu2_val(acc, clamp);
    }
}

// Stage 2 (decode / few rows): down [hidden_rows, ffn] * route_weight, summed over top_k in exact slot order!
// Grid = (ceil(hidden_rows / 16), rows), Block = 256 threads (8 warps, 16 lanes per row => 16 rows/block).
__global__ void __launch_bounds__(256) nemo_moe_down_kernel(
    NemoInlineBases inl, const uint64_t* table, uint64_t table_count, const int32_t* ids,
    uint64_t down_offset, int down_kind, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    size_t top_k, const float* product, const float* weights,
    int accumulate, float* out, size_t out_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t token = blockIdx.y;
    constexpr unsigned LANES = 16;
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const unsigned sub = lane % LANES;
    const size_t local_row = size_t(blockIdx.x) * 16 + wave * 2 + (lane / LANES);

    extern __shared__ float sp[];
    float total = 0.0f;
    for (size_t k = 0; k < top_k; ++k) {
        const size_t route_idx = token * top_k + k;
        const uint64_t base = nemo_route_base(inl, table, table_count, ids, route_idx);
        if (!base) continue;
        const float* p = product + route_idx * ffn;
        for (size_t c = threadIdx.x; c < ffn; c += blockDim.x) sp[c] = p[c];
        __syncthreads();
        if (local_row < hidden_rows) {
            const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + down_offset + local_row * down_row_bytes;
            float acc = nemo_row_dot_dispatch(row_ptr, down_kind, ffn, sp, sub, LANES);
            for (unsigned off = LANES / 2; off; off /= 2) acc += __shfl_xor(acc, off, 32);
            if (sub == 0) {
                const float w = weights ? weights[route_idx] : 1.0f;
                total = fmaf(acc, w, total);
            }
        }
        __syncthreads();
    }
    if (local_row < hidden_rows && sub == 0) {
        float* dst = out + token * out_stride + hidden_first + local_row;
        if (accumulate) *dst += total;
        else *dst = total;
    }
}

// Grouped prefill Stage 1: each block takes one (expert, row-tile) and processes routes in tiles of
// up to 8 tokens in registers so MXFP4 weights are read ONCE per 8 tokens!
// Grid = (ceil(ffn_rows / 32), num_experts), Block = 256 threads (8 lanes/row => 32 rows/block).
constexpr unsigned nemo_group_tile = 8;

__global__ void __launch_bounds__(256) nemo_moe_grouped_up_kernel(
    const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
    uint64_t up_offset, int up_kind, size_t up_row_bytes,
    size_t hidden, size_t ffn, size_t ffn_first, size_t ffn_rows,
    const int32_t* route_tokens, const float* input, size_t input_stride,
    float clamp, float* product) {
    SD_KERNEL_ACQUIRE;
    const size_t e = blockIdx.y;
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e], count = counts[e];
    if (!base || count == 0) return;

    constexpr unsigned LANES = 8;
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const unsigned sub = lane % LANES;
    const size_t local_row = size_t(blockIdx.x) * 32 + wave * 4 + (lane / LANES);
    const uint8_t* row_ptr = (local_row < ffn_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + up_offset + local_row * up_row_bytes)
        : nullptr;

    extern __shared__ float sx[]; // nemo_group_tile * hidden floats
    for (uint32_t offset = 0; offset < count; offset += nemo_group_tile) {
        const unsigned tile = min(nemo_group_tile, count - offset);
        for (unsigned m = 0; m < tile; ++m) {
            const float* src = input + size_t(route_tokens[first + offset + m]) * input_stride;
            float* dst = sx + size_t(m) * hidden;
            for (size_t c = threadIdx.x; c < hidden; c += blockDim.x) dst[c] = src[c];
        }
        __syncthreads();

        if (row_ptr) {
            float acc[nemo_group_tile] = {};
            if (up_kind == 39 && (hidden % 32 == 0)) {
                const size_t blocks = hidden / 32;
                for (size_t blk = sub; blk < blocks; blk += LANES) {
                    const uint8_t* b = row_ptr + blk * 17;
                    const unsigned exp_byte = b[0];
                    const float scale = __uint_as_float(exp_byte < 2 ? (0x00200000u << exp_byte) : ((exp_byte - 1) << 23));
                    int w_lo[16], w_hi[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const unsigned byte = b[1 + i];
                        w_lo[i] = table16_s8(0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu, byte & 15u);
                        w_hi[i] = table16_s8(0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu, byte >> 4);
                    }
                    for (unsigned m = 0; m < tile; ++m) {
                        const float* xm = sx + size_t(m) * hidden + blk * 32;
                        float partial = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            partial = fmaf(float(w_lo[i]), xm[i], partial);
                            partial = fmaf(float(w_hi[i]), xm[i + 16], partial);
                        }
                        acc[m] += partial * scale;
                    }
                }
            } else {
                for (unsigned m = 0; m < tile; ++m) {
                    acc[m] = nemo_row_dot_dispatch(row_ptr, up_kind, hidden, sx + size_t(m) * hidden, sub, LANES);
                }
            }
            for (unsigned m = 0; m < tile; ++m) {
                float v = acc[m];
                for (unsigned off = LANES / 2; off; off /= 2) v += __shfl_xor(v, off, 32);
                if (sub == 0) {
                    product[size_t(first + offset + m) * ffn + ffn_first + local_row] = nemo_clamped_relu2_val(v, clamp);
                }
            }
        }
        __syncthreads();
    }
}

// Grouped prefill Stage 2: each block takes one (expert, hidden-row-tile) and processes routes in tiles
// of up to 4 tokens (4 * 4096 * 4B = 64 KB? Use tile = 2 => 32 KB LDS!) and atomicAdds weighted results to out.
constexpr unsigned nemo_down_tile = 2;

__global__ void __launch_bounds__(256) nemo_moe_grouped_down_kernel(
    const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
    uint64_t down_offset, int down_kind, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    const int32_t* route_tokens, const float* route_weights,
    const float* product, float* out, size_t out_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t e = blockIdx.y;
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e], count = counts[e];
    if (!base || count == 0) return;

    constexpr unsigned LANES = 16;
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const unsigned sub = lane % LANES;
    const size_t local_row = size_t(blockIdx.x) * 16 + wave * 2 + (lane / LANES);
    const uint8_t* row_ptr = (local_row < hidden_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + down_offset + local_row * down_row_bytes)
        : nullptr;

    extern __shared__ float sp[]; // nemo_down_tile * ffn floats
    for (uint32_t offset = 0; offset < count; offset += nemo_down_tile) {
        const unsigned tile = min(nemo_down_tile, count - offset);
        for (unsigned m = 0; m < tile; ++m) {
            const float* src = product + size_t(first + offset + m) * ffn;
            float* dst = sp + size_t(m) * ffn;
            for (size_t c = threadIdx.x; c < ffn; c += blockDim.x) dst[c] = src[c];
        }
        __syncthreads();

        if (row_ptr) {
            float acc[nemo_down_tile] = {};
            if (down_kind == 39 && (ffn % 32 == 0)) {
                const size_t blocks = ffn / 32;
                for (size_t blk = sub; blk < blocks; blk += LANES) {
                    const uint8_t* b = row_ptr + blk * 17;
                    const unsigned exp_byte = b[0];
                    const float scale = __uint_as_float(exp_byte < 2 ? (0x00200000u << exp_byte) : ((exp_byte - 1) << 23));
                    int w_lo[16], w_hi[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const unsigned byte = b[1 + i];
                        w_lo[i] = table16_s8(0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu, byte & 15u);
                        w_hi[i] = table16_s8(0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu, byte >> 4);
                    }
                    for (unsigned m = 0; m < tile; ++m) {
                        const float* pm = sp + size_t(m) * ffn + blk * 32;
                        float partial = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            partial = fmaf(float(w_lo[i]), pm[i], partial);
                            partial = fmaf(float(w_hi[i]), pm[i + 16], partial);
                        }
                        acc[m] += partial * scale;
                    }
                }
            } else {
                for (unsigned m = 0; m < tile; ++m) {
                    acc[m] = nemo_row_dot_dispatch(row_ptr, down_kind, ffn, sp + size_t(m) * ffn, sub, LANES);
                }
            }
            for (unsigned m = 0; m < tile; ++m) {
                float v = acc[m];
                for (unsigned off = LANES / 2; off; off /= 2) v += __shfl_xor(v, off, 32);
                if (sub == 0) {
                    const size_t g = first + offset + m;
                    const float w = route_weights ? route_weights[g] : 1.0f;
                    const size_t tok = size_t(route_tokens[g]);
                    atomicAdd(out + tok * out_stride + hidden_first + local_row, v * w);
                }
            }
        }
        __syncthreads();
    }
}

// Fast Q8_1 DP4A decode Stage 1 (MXFP4 kind 39): stages x[hidden] as Q8_1 once (864 B for 768).
__global__ void __launch_bounds__(256) nemo_moe_up_q8_kernel(
    NemoInlineBases inl, const uint64_t* table, uint64_t table_count, const int32_t* ids,
    uint64_t up_offset, size_t up_row_bytes,
    size_t hidden, size_t ffn, size_t ffn_first, size_t ffn_rows,
    size_t top_k, const float* input, size_t input_stride, float clamp, float* product) {
    SD_KERNEL_ACQUIRE;
    const size_t route_idx = blockIdx.y;
    const uint64_t base = nemo_route_base(inl, table, table_count, ids, route_idx);
    if (!base) return;
    const size_t token = route_idx / top_k;
    const float* x = input + token * input_stride;

    extern __shared__ __align__(16) uint32_t lds[];
    const size_t groups = hidden / 32;
    uint32_t* xq = lds;
    float* xd = reinterpret_cast<float*>(lds + groups * 8);
    nemo_q8_stage(xq, xd, x, groups);
    __syncthreads();

    constexpr unsigned LANES = 8;
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const unsigned sub = lane % LANES;
    const size_t local_row = size_t(blockIdx.x) * 32 + wave * 4 + (lane / LANES);
    if (local_row >= ffn_rows) return;

    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + up_offset + local_row * up_row_bytes;
    float acc = 0.0f;
    for (size_t blk = sub; blk < groups; blk += LANES) {
        acc += nemo_mxfp4_q8_block_dot(row_ptr + blk * 17, xq + blk * 8, xd[blk]);
    }
    for (unsigned off = LANES / 2; off; off /= 2) acc += __shfl_xor(acc, off, 32);
    if (sub == 0) {
        product[route_idx * ffn + ffn_first + local_row] = nemo_clamped_relu2_val(acc, clamp);
    }
}

// Fast Q8_1 DP4A decode Stage 2 (MXFP4 kind 39):
// Block = 128 (4 warps, 32 lanes/row => 4 rows/block => 192 blocks for hidden=768, full GPU occupancy!).
// Stages K_CHUNK = 4 experts at a time in Q8_1 LDS (9 KB on TP=2, 18 KB on single GPU).
constexpr unsigned nemo_down_k_chunk = 4;

__global__ void __launch_bounds__(128) nemo_moe_down_q8_kernel(
    NemoInlineBases inl, const uint64_t* table, uint64_t table_count, const int32_t* ids,
    uint64_t down_offset, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    size_t top_k, const float* product, const float* weights,
    int accumulate, float* out, size_t out_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t token = blockIdx.y;
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const size_t local_row = size_t(blockIdx.x) * 4 + wave;

    const size_t groups = ffn / 32;
    const size_t vec_words = groups * 9; // 8 uint32 xq + 1 float xd per group
    extern __shared__ __align__(16) uint32_t lds[];

    float total = 0.0f;
    for (size_t k0 = 0; k0 < top_k; k0 += nemo_down_k_chunk) {
        const size_t chunk = min(size_t(nemo_down_k_chunk), top_k - k0);
        // Stage `chunk` product vectors into Q8_1 LDS in parallel across all 128 threads.
        const size_t total_g = chunk * groups;
        for (size_t idx = threadIdx.x; idx < total_g; idx += blockDim.x) {
            const size_t c = idx / groups;
            const size_t g = idx % groups;
            const size_t route_idx = token * top_k + k0 + c;
            uint32_t* xq = lds + c * vec_words;
            float* xd = reinterpret_cast<float*>(xq + groups * 8);
            nemo_q8_group(product + route_idx * ffn + g * 32, xq + g * 8, xd + g);
        }
        __syncthreads();

        if (local_row < hidden_rows) {
            for (size_t c = 0; c < chunk; ++c) {
                const size_t route_idx = token * top_k + k0 + c;
                const uint64_t base = nemo_route_base(inl, table, table_count, ids, route_idx);
                if (!base) continue;
                const uint32_t* xq = lds + c * vec_words;
                const float* xd = reinterpret_cast<const float*>(xq + groups * 8);
                const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + down_offset + local_row * down_row_bytes;
                float acc = 0.0f;
                for (size_t blk = lane; blk < groups; blk += 32) {
                    acc += nemo_mxfp4_q8_block_dot(row_ptr + blk * 17, xq + blk * 8, xd[blk]);
                }
                for (unsigned off = 16; off; off /= 2) acc += __shfl_xor(acc, off, 32);
                if (lane == 0) {
                    const float w = weights ? weights[route_idx] : 1.0f;
                    total = fmaf(acc, w, total);
                }
            }
        }
        __syncthreads();
    }
    if (local_row < hidden_rows && lane == 0) {
        float* dst = out + token * out_stride + hidden_first + local_row;
        if (accumulate) *dst += total;
        else *dst = total;
    }
}

// Pre-quantize input rows [rows, hidden] into L2-resident Q8_1 stage once before nemo_moe_up_q8_fused_kernel.
__global__ void __launch_bounds__(256) nemo_moe_quant_input_q8_kernel(
    const float* __restrict__ input, size_t input_stride, size_t hidden, size_t rows,
    size_t xin_stride_words, uint32_t* __restrict__ xin_stage) {
    SD_KERNEL_ACQUIRE;
    const size_t groups = hidden / 32;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * groups) return;
    const size_t r = idx / groups;
    const size_t g = idx % groups;
    uint32_t* xq = xin_stage + r * xin_stride_words;
    float* xd = reinterpret_cast<float*>(xq + groups * 8);
    nemo_q8_group(input + r * input_stride + g * 32, xq + g * 8, xd + g);
}

// Fused Stage 1 (MXFP4 kind 39): reads pre-quantized input from L2 stage (0 input-quantize LDS),
// computes 32 clamped-ReLU^2 outputs per block (= 1 exact Q8_1 group), and writes Q8_1 product
// directly into L2-resident prod_stage so Stage 2 needs zero quantization, zero LDS, and zero barriers.
__global__ void __launch_bounds__(256) nemo_moe_up_q8_fused_kernel(
    NemoInlineBases inl, const uint64_t* table, uint64_t table_count, const int32_t* ids,
    uint64_t up_offset, size_t up_row_bytes,
    size_t hidden, size_t ffn, size_t top_k,
    const uint32_t* __restrict__ xin_stage, size_t xin_stride_words,
    float clamp, uint32_t* __restrict__ prod_stage) {
    SD_KERNEL_ACQUIRE;
    const size_t route_idx = blockIdx.y;
    const uint64_t base = nemo_route_base(inl, table, table_count, ids, route_idx);
    const size_t out_groups = ffn / 32;
    const size_t prod_stride_words = out_groups * 9;
    uint32_t* prod_xq = prod_stage + route_idx * prod_stride_words;
    float* prod_xd = reinterpret_cast<float*>(prod_xq + out_groups * 8);

    const unsigned lane = threadIdx.x & 31u;
    const unsigned wave = threadIdx.x >> 5;
    if (!base) {
        if (wave == 0u) {
            if (lane < 8u) prod_xq[size_t(blockIdx.x) * 8 + size_t(lane)] = 0u;
            if (lane == 0u) prod_xd[blockIdx.x] = 0.0f;
        }
        return;
    }

    const size_t token = route_idx / top_k;
    const size_t groups = hidden / 32;
    const uint32_t* xq = xin_stage + token * xin_stride_words;
    const float* xd = reinterpret_cast<const float*>(xq + groups * 8);

    constexpr unsigned LANES = 8;
    const unsigned sub = lane & 7u;
    const unsigned local32 = wave * 4u + (lane >> 3);
    const size_t local_row = size_t(blockIdx.x) * 32 + size_t(local32);

    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + up_offset + local_row * up_row_bytes;
    float acc = 0.0f;
    for (size_t blk = sub; blk < groups; blk += LANES) {
        acc += nemo_mxfp4_q8_block_dot(row_ptr + blk * 17, xq + blk * 8, xd[blk]);
    }
    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 1, 32);

    __shared__ float s_out[32];
    if (sub == 0u) {
        s_out[local32] = nemo_clamped_relu2_val(acc, clamp);
    }
    __syncthreads();

    if (wave == 0u) {
        const float v = s_out[lane];
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint32_t b0 = uint32_t(int(rintf(v * inv)) & 255);
        const uint32_t b1 = __shfl_xor(b0, 1, 32);
        const uint32_t b2 = __shfl_xor(b0, 2, 32);
        const uint32_t b3 = __shfl_xor(b1, 2, 32);
        if ((lane & 3u) == 0u) {
            prod_xq[size_t(blockIdx.x) * 8 + size_t(lane >> 2)] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0u) {
            prod_xd[blockIdx.x] = amax / 127.0f;
        }
    }
}

// Zero-LDS, zero-barrier Stage 2 (MXFP4 kind 39): reads pre-quantized Q8_1 product directly from L2 stage.
// Identical 32-lane reduction tree and Q8_1 quantization to nemo_moe_down_q8_kernel (0-ULP bit-exact).
__global__ void __launch_bounds__(128) nemo_moe_down_q8_l2_kernel(
    NemoInlineBases inl, const uint64_t* table, uint64_t table_count, const int32_t* ids,
    uint64_t down_offset, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    size_t top_k, const uint32_t* __restrict__ prod_stage, const float* weights,
    int accumulate, float* out, size_t out_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t token = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wave = threadIdx.x >> 5;
    const size_t local_row = size_t(blockIdx.x) * 4 + size_t(wave);
    if (local_row >= hidden_rows) return;

    const size_t groups = ffn / 32;
    const size_t vec_words = groups * 9;
    float total = 0.0f;
    for (size_t k = 0; k < top_k; ++k) {
        const size_t route_idx = token * top_k + k;
        const uint64_t base = nemo_route_base(inl, table, table_count, ids, route_idx);
        if (!base) continue;
        const uint32_t* xq = prod_stage + route_idx * vec_words;
        const float* xd = reinterpret_cast<const float*>(xq + groups * 8);
        const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + down_offset + local_row * down_row_bytes;
        float acc = 0.0f;
        for (size_t blk = lane; blk < groups; blk += 32) {
            acc += nemo_mxfp4_q8_block_dot(row_ptr + blk * 17, xq + blk * 8, xd[blk]);
        }
        for (unsigned off = 16; off; off >>= 1) acc += __shfl_xor(acc, off, 32);
        if (lane == 0u) {
            const float w = weights ? weights[route_idx] : 1.0f;
            total = fmaf(acc, w, total);
        }
    }
    if (lane == 0u) {
        float* dst = out + token * out_stride + hidden_first + local_row;
        if (accumulate) *dst += total;
        else *dst = total;
    }
}

// Fast Q8_1 DP4A grouped prefill Stage 1 (MXFP4 kind 39): tiles 32 tokens in Q8_1 LDS (27.6 KB for 768).
constexpr unsigned nemo_gup_q8_tile = 32;

__global__ void __launch_bounds__(256) nemo_moe_grouped_up_q8_kernel(
    const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
    uint64_t up_offset, size_t up_row_bytes,
    size_t hidden, size_t ffn, size_t ffn_first, size_t ffn_rows,
    const int32_t* route_tokens, const float* input, size_t input_stride,
    float clamp, float* product) {
    SD_KERNEL_ACQUIRE;
    const size_t e = blockIdx.y;
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e], count = counts[e];
    if (!base || count == 0) return;

    constexpr unsigned LANES = 8;
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const unsigned sub = lane % LANES;
    const size_t local_row = size_t(blockIdx.x) * 32 + wave * 4 + (lane / LANES);
    const uint8_t* row_ptr = (local_row < ffn_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + up_offset + local_row * up_row_bytes)
        : nullptr;

    const size_t groups = hidden / 32;
    const size_t vec_words = groups * 9;
    extern __shared__ __align__(16) uint32_t lds[];

    for (uint32_t offset = 0; offset < count; offset += nemo_gup_q8_tile) {
        const unsigned tile = min(nemo_gup_q8_tile, count - offset);
        const size_t total_g = size_t(tile) * groups;
        for (size_t idx = threadIdx.x; idx < total_g; idx += blockDim.x) {
            const size_t m = idx / groups;
            const size_t g = idx % groups;
            const float* src = input + size_t(route_tokens[first + offset + m]) * input_stride;
            uint32_t* xq = lds + m * vec_words;
            float* xd = reinterpret_cast<float*>(xq + groups * 8);
            nemo_q8_group(src + g * 32, xq + g * 8, xd + g);
        }
        __syncthreads();

        if (row_ptr) {
            float acc[nemo_gup_q8_tile] = {};
            for (size_t blk = sub; blk < groups; blk += LANES) {
                const uint8_t* b = row_ptr + blk * 17;
                const uint32_t exp_byte = b[0];
                const float d = __uint_as_float(exp_byte < 2 ? (0x00200000u << exp_byte) : ((exp_byte - 1) << 23));
                uint32_t q[4], lo[4], hi[4];
                nemo_mxfp4_load_words(b + 1, q);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lo[i] = nemo_fp4_signed(q[i] & 0x0F0F0F0Fu);
                    hi[i] = nemo_fp4_signed((q[i] >> 4) & 0x0F0F0F0Fu);
                }
                for (unsigned m = 0; m < tile; ++m) {
                    const uint32_t* xq = lds + m * vec_words + blk * 8;
                    const float xd = reinterpret_cast<const float*>(lds + m * vec_words + groups * 8)[blk];
                    int sum = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum = nemo_dot_s8s8(lo[i], xq[i], sum);
                        sum = nemo_dot_s8s8(hi[i], xq[4 + i], sum);
                    }
                    acc[m] += (d * xd) * float(sum);
                }
            }
            for (unsigned m = 0; m < tile; ++m) {
                float v = acc[m];
                for (unsigned off = LANES / 2; off; off /= 2) v += __shfl_xor(v, off, 32);
                if (sub == 0) {
                    product[size_t(first + offset + m) * ffn + ffn_first + local_row] = nemo_clamped_relu2_val(v, clamp);
                }
            }
        }
        __syncthreads();
    }
}

// Fast Q8_1 DP4A grouped prefill Stage 2 (MXFP4 kind 39): tiles TILE (4 or 8) tokens in Q8_1 LDS (18.4 KB).
template<unsigned TILE>
__global__ void __launch_bounds__(256) nemo_moe_grouped_down_q8_kernel(
    const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
    uint64_t down_offset, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    const int32_t* route_tokens, const float* route_weights,
    const float* product, float* out, size_t out_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t e = blockIdx.y;
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e], count = counts[e];
    if (!base || count == 0) return;

    constexpr unsigned LANES = 16;
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const unsigned sub = lane % LANES;
    const size_t local_row = size_t(blockIdx.x) * 16 + wave * 2 + (lane / LANES);
    const uint8_t* row_ptr = (local_row < hidden_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + down_offset + local_row * down_row_bytes)
        : nullptr;

    const size_t groups = ffn / 32;
    const size_t vec_words = groups * 9;
    extern __shared__ __align__(16) uint32_t lds[];

    for (uint32_t offset = 0; offset < count; offset += TILE) {
        const unsigned tile = min(TILE, count - offset);
        const size_t total_g = size_t(tile) * groups;
        for (size_t idx = threadIdx.x; idx < total_g; idx += blockDim.x) {
            const size_t m = idx / groups;
            const size_t g = idx % groups;
            const float* src = product + size_t(first + offset + m) * ffn;
            uint32_t* xq = lds + m * vec_words;
            float* xd = reinterpret_cast<float*>(xq + groups * 8);
            nemo_q8_group(src + g * 32, xq + g * 8, xd + g);
        }
        __syncthreads();

        if (row_ptr) {
            float acc[TILE] = {};
            for (size_t blk = sub; blk < groups; blk += LANES) {
                const uint8_t* b = row_ptr + blk * 17;
                const uint32_t exp_byte = b[0];
                const float d = __uint_as_float(exp_byte < 2 ? (0x00200000u << exp_byte) : ((exp_byte - 1) << 23));
                uint32_t q[4], lo[4], hi[4];
                nemo_mxfp4_load_words(b + 1, q);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lo[i] = nemo_fp4_signed(q[i] & 0x0F0F0F0Fu);
                    hi[i] = nemo_fp4_signed((q[i] >> 4) & 0x0F0F0F0Fu);
                }
                for (unsigned m = 0; m < tile; ++m) {
                    const uint32_t* xq = lds + m * vec_words + blk * 8;
                    const float xd = reinterpret_cast<const float*>(lds + m * vec_words + groups * 8)[blk];
                    int sum = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum = nemo_dot_s8s8(lo[i], xq[i], sum);
                        sum = nemo_dot_s8s8(hi[i], xq[4 + i], sum);
                    }
                    acc[m] += (d * xd) * float(sum);
                }
            }
            for (unsigned m = 0; m < tile; ++m) {
                float v = acc[m];
                for (unsigned off = LANES / 2; off; off /= 2) v += __shfl_xor(v, off, 32);
                if (sub == 0) {
                    const size_t g = first + offset + m;
                    const float w = route_weights ? route_weights[g] : 1.0f;
                    const size_t tok = size_t(route_tokens[g]);
                    atomicAdd(out + tok * out_stride + hidden_first + local_row, v * w);
                }
            }
        }
        __syncthreads();
    }
}

#if defined(__HIPCC__)
// Decode 8 signed E2M1 MXFP4 nibbles (in 2 uint32 words of low nibbles) into FP16 WMMA B operand.
// Fast packed-FP16 path when exponent `e` is in normal FP16 range [114..139] (exact power of 2!).
__device__ __forceinline__ void nemo_mxfp4_decode8_fp16(
    uint32_t q0, uint32_t q1, uint32_t exp_byte, nemo_half8& out) {
    const uint32_t s0 = nemo_fp4_signed(q0) ^ 0x80808080u;
    const uint32_t s1 = nemo_fp4_signed(q1) ^ 0x80808080u;
    uint32_t dst[4];
    if (exp_byte >= 114u && exp_byte <= 139u) {
        const uint32_t h16 = (exp_byte - 113u) << 10;
        const uint32_t scale = h16 | (h16 << 16);
        constexpr uint32_t bias = 0xE480E480u; // -1152.0f16
        dst[0] = nemo_hmul(nemo_hadd(nemo_byte_pair(s0, 0), bias), scale);
        dst[1] = nemo_hmul(nemo_hadd(nemo_byte_pair(s0, 1), bias), scale);
        dst[2] = nemo_hmul(nemo_hadd(nemo_byte_pair(s1, 0), bias), scale);
        dst[3] = nemo_hmul(nemo_hadd(nemo_byte_pair(s1, 1), bias), scale);
    } else {
        const float sc = __uint_as_float(exp_byte < 2u ? (0x00200000u << exp_byte) : ((exp_byte - 1u) << 23));
        const uint32_t ws[2] = {s0, s1};
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            const float f0 = (float(int((ws[w] >> 0) & 255u) - 128)) * sc;
            const float f1 = (float(int((ws[w] >> 8) & 255u) - 128)) * sc;
            const float f2 = (float(int((ws[w] >> 16) & 255u) - 128)) * sc;
            const float f3 = (float(int((ws[w] >> 24) & 255u) - 128)) * sc;
            const nemo_half2 p0 = {_Float16(f0), _Float16(f1)};
            const nemo_half2 p1 = {_Float16(f2), _Float16(f3)};
            dst[2 * w + 0] = __builtin_bit_cast(uint32_t, p0);
            dst[2 * w + 1] = __builtin_bit_cast(uint32_t, p1);
        }
    }
    memcpy(&out, dst, 16);
}

// RDNA4 FP16 WMMA grouped prefill Stage 1 (MXFP4 kind 39):
// Grid = (ceil(ffn_rows / 64), num_experts), Block = 128 (4 waves x 16 rows = 64 rows/block).
// Tiles 32 tokens per weight pass in 4.6 KiB LDS (high occupancy, 1x 17B weight load per 64 K-elems!).
__global__ void __launch_bounds__(128) nemo_moe_grouped_up_wmma_rdna4_kernel(
    const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
    uint64_t up_offset, size_t up_row_bytes,
    size_t hidden, size_t ffn, size_t ffn_first, size_t ffn_rows,
    const int32_t* route_tokens, const float* input, size_t input_stride,
    float clamp, float* product) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    SD_KERNEL_ACQUIRE;
    const size_t e = blockIdx.y;
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e], count = counts[e];
    if (!base || count == 0) return;

    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned half = lane >> 4;
    const unsigned n = lane & 15u;
    const size_t local_row = size_t(blockIdx.x) * 64 + size_t(wave) * 16 + n;
    const uint8_t* row_ptr = (local_row < ffn_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + up_offset + local_row * up_row_bytes)
        : nullptr;

    constexpr unsigned TM = 32;
    constexpr unsigned BK = 64;
    constexpr unsigned LDS_K = 72;
    __shared__ __align__(16) _Float16 sx[TM][LDS_K]; // 4,608 B
    __shared__ int32_t s_tok[TM];

    const size_t k_steps = hidden / BK;
    for (uint32_t offset = 0; offset < count; offset += TM) {
        const unsigned tile = min(TM, count - offset);
        const bool two_m = tile > 16;
        if (tid < tile) s_tok[tid] = route_tokens[first + offset + tid];
        __syncthreads();

        nemo_float8 acc0 = {};
        nemo_float8 acc1 = {};
        for (size_t ks = 0; ks < k_steps; ++ks) {
            const size_t k_base = ks * BK;
            const unsigned total_q = tile * 16;
            for (unsigned i = tid; i < total_q; i += 128) {
                const unsigned m = i >> 4;
                const unsigned c4 = i & 15u;
                const float4 x = *reinterpret_cast<const float4*>(input + size_t(s_tok[m]) * input_stride + k_base + c4 * 4);
                typedef _Float16 half4 __attribute__((ext_vector_type(4)));
                *reinterpret_cast<half4*>(&sx[m][c4 * 4]) =
                    half4{_Float16(x.x), _Float16(x.y), _Float16(x.z), _Float16(x.w)};
            }
            __syncthreads();

            const uint8_t* blk = row_ptr ? (row_ptr + (2 * ks + half) * 17) : nullptr;
            const uint32_t exp_byte = blk ? blk[0] : 0u;
            uint32_t q[4] = {};
            if (blk) nemo_mxfp4_load_words(blk + 1, q);
            const unsigned a_col_base = half * 32;
            #pragma unroll
            for (unsigned p = 0; p < 4; ++p) {
                nemo_half8 b = {};
                if (blk) {
                    const uint32_t q0 = (p < 2) ? (q[2 * p + 0] & 0x0F0F0F0Fu) : ((q[2 * (p - 2) + 0] >> 4) & 0x0F0F0F0Fu);
                    const uint32_t q1 = (p < 2) ? (q[2 * p + 1] & 0x0F0F0F0Fu) : ((q[2 * (p - 2) + 1] >> 4) & 0x0F0F0F0Fu);
                    nemo_mxfp4_decode8_fp16(q0, q1, exp_byte, b);
                }
                const nemo_half8 a0 = (n < tile) ? *reinterpret_cast<const nemo_half8*>(&sx[n][a_col_base + p * 8]) : nemo_half8{};
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc0);
                if (two_m) {
                    const nemo_half8 a1 = (16 + n < tile) ? *reinterpret_cast<const nemo_half8*>(&sx[16 + n][a_col_base + p * 8]) : nemo_half8{};
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc1);
                }
            }
            __syncthreads();
        }

        if (row_ptr) {
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned m0 = 8 * half + i;
                if (m0 < tile) {
                    product[size_t(first + offset + m0) * ffn + ffn_first + local_row] =
                        nemo_clamped_relu2_val(acc0[i], clamp);
                }
                if (two_m) {
                    const unsigned m1 = 16 + 8 * half + i;
                    if (m1 < tile) {
                        product[size_t(first + offset + m1) * ffn + ffn_first + local_row] =
                            nemo_clamped_relu2_val(acc1[i], clamp);
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)bases; (void)firsts; (void)counts; (void)up_offset; (void)up_row_bytes;
    (void)hidden; (void)ffn; (void)ffn_first; (void)ffn_rows; (void)route_tokens;
    (void)input; (void)input_stride; (void)clamp; (void)product;
#endif
}

// RDNA4 FP16 WMMA grouped prefill Stage 2 (MXFP4 kind 39):
// Grid = (ceil(hidden_rows / 64), num_experts), Block = 128 (4 waves x 16 rows = 64 rows/block).
// Tiles 32 tokens per weight pass in 4.6 KiB LDS (8x less weight traffic vs scalar TILE=4!).
__global__ void __launch_bounds__(128) nemo_moe_grouped_down_wmma_rdna4_kernel(
    const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
    uint64_t down_offset, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    const int32_t* route_tokens, const float* route_weights,
    const float* product, float* out, size_t out_stride) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    SD_KERNEL_ACQUIRE;
    const size_t e = blockIdx.y;
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e], count = counts[e];
    if (!base || count == 0) return;

    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned half = lane >> 4;
    const unsigned n = lane & 15u;
    const size_t local_row = size_t(blockIdx.x) * 64 + size_t(wave) * 16 + n;
    const uint8_t* row_ptr = (local_row < hidden_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + down_offset + local_row * down_row_bytes)
        : nullptr;

    constexpr unsigned TM = 32;
    constexpr unsigned BK = 64;
    constexpr unsigned LDS_K = 72;
    __shared__ __align__(16) _Float16 sp[TM][LDS_K]; // 4,608 B
    __shared__ int32_t s_tok[TM];
    __shared__ float s_w[TM];

    const size_t k_steps = ffn / BK;
    for (uint32_t offset = 0; offset < count; offset += TM) {
        const unsigned tile = min(TM, count - offset);
        const bool two_m = tile > 16;
        if (tid < tile) {
            s_tok[tid] = route_tokens[first + offset + tid];
            s_w[tid] = route_weights ? route_weights[first + offset + tid] : 1.0f;
        }
        __syncthreads();

        nemo_float8 acc0 = {};
        nemo_float8 acc1 = {};
        for (size_t ks = 0; ks < k_steps; ++ks) {
            const size_t k_base = ks * BK;
            const unsigned total_q = tile * 16;
            for (unsigned i = tid; i < total_q; i += 128) {
                const unsigned m = i >> 4;
                const unsigned c4 = i & 15u;
                const float4 x = *reinterpret_cast<const float4*>(product + size_t(first + offset + m) * ffn + k_base + c4 * 4);
                typedef _Float16 half4 __attribute__((ext_vector_type(4)));
                *reinterpret_cast<half4*>(&sp[m][c4 * 4]) =
                    half4{_Float16(x.x), _Float16(x.y), _Float16(x.z), _Float16(x.w)};
            }
            __syncthreads();

            const uint8_t* blk = row_ptr ? (row_ptr + (2 * ks + half) * 17) : nullptr;
            const uint32_t exp_byte = blk ? blk[0] : 0u;
            uint32_t q[4] = {};
            if (blk) nemo_mxfp4_load_words(blk + 1, q);
            const unsigned a_col_base = half * 32;
            #pragma unroll
            for (unsigned p = 0; p < 4; ++p) {
                nemo_half8 b = {};
                if (blk) {
                    const uint32_t q0 = (p < 2) ? (q[2 * p + 0] & 0x0F0F0F0Fu) : ((q[2 * (p - 2) + 0] >> 4) & 0x0F0F0F0Fu);
                    const uint32_t q1 = (p < 2) ? (q[2 * p + 1] & 0x0F0F0F0Fu) : ((q[2 * (p - 2) + 1] >> 4) & 0x0F0F0F0Fu);
                    nemo_mxfp4_decode8_fp16(q0, q1, exp_byte, b);
                }
                const nemo_half8 a0 = (n < tile) ? *reinterpret_cast<const nemo_half8*>(&sp[n][a_col_base + p * 8]) : nemo_half8{};
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc0);
                if (two_m) {
                    const nemo_half8 a1 = (16 + n < tile) ? *reinterpret_cast<const nemo_half8*>(&sp[16 + n][a_col_base + p * 8]) : nemo_half8{};
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc1);
                }
            }
            __syncthreads();
        }

        if (row_ptr) {
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned m0 = 8 * half + i;
                if (m0 < tile) {
                    atomicAdd(out + size_t(s_tok[m0]) * out_stride + hidden_first + local_row, acc0[i] * s_w[m0]);
                }
                if (two_m) {
                    const unsigned m1 = 16 + 8 * half + i;
                    if (m1 < tile) {
                        atomicAdd(out + size_t(s_tok[m1]) * out_stride + hidden_first + local_row, acc1[i] * s_w[m1]);
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)bases; (void)firsts; (void)counts; (void)down_offset; (void)down_row_bytes;
    (void)hidden_first; (void)hidden_rows; (void)ffn; (void)route_tokens;
    (void)route_weights; (void)product; (void)out; (void)out_stride;
#endif
}
#endif

} // namespace
} // namespace sdgpu

extern "C" {

using namespace sdgpu;

int sd_op_nemo_hc_read(void* handle, const float* streams, uint64_t rows, uint64_t width,
                       const float* w0, const float* norm0, float* out0,
                       const float* w1, const float* norm1, float* out1, float eps) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        op_span(d, streams, checked_floats({rows, 3, width}), "nemo_hc_read streams");
        op_span(d, w0, 12, "nemo_hc_read w0");
        op_span(d, norm0, checked_floats({width}), "nemo_hc_read norm0");
        op_span(d, out0, checked_floats({rows, width}), "nemo_hc_read out0");
        if (w1 || norm1 || out1) {
            if (!w1 || !norm1 || !out1) throw std::runtime_error("nemo_hc_read: partial second branch");
            op_span(d, w1, 12, "nemo_hc_read w1");
            op_span(d, norm1, checked_floats({width}), "nemo_hc_read norm1");
            op_span(d, out1, checked_floats({rows, width}), "nemo_hc_read out1");
        }
        nemo_hc_read_kernel<<<checked_dim(rows, INT32_MAX), 256, 0, d.stream>>>(
            streams, size_t(width), w0, norm0, out0, w1, norm1, out1, eps);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_hc_write(void* handle, float* streams, uint64_t rows, uint64_t width,
                        const float* mix, const float* w, const float* update) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        op_span(d, streams, checked_floats({rows, 3, width}), "nemo_hc_write streams");
        op_span(d, mix, 36, "nemo_hc_write mix");
        op_span(d, w, 12, "nemo_hc_write w");
        op_span(d, update, checked_floats({rows, width}), "nemo_hc_write update");
        const size_t total = checked_product({rows, width});
        nemo_hc_write_kernel<<<checked_blocks(total), 256, 0, d.stream>>>(
            streams, size_t(rows), size_t(width), mix, w, update);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_layernorm(void* handle, const float* input, const float* weight, const float* bias,
                         uint64_t rows, uint64_t width, float eps, float* output) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        op_span(d, input, checked_floats({rows, width}), "nemo_layernorm input");
        if (weight) op_span(d, weight, checked_floats({width}), "nemo_layernorm weight");
        if (bias) op_span(d, bias, checked_floats({width}), "nemo_layernorm bias");
        op_span(d, output, checked_floats({rows, width}), "nemo_layernorm output");
        nemo_layernorm_kernel<<<checked_dim(rows, INT32_MAX), 256, 0, d.stream>>>(
            input, weight, bias, size_t(width), eps, output);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_clamped_relu2(void* handle, const float* input, uint64_t count, float clamp, float* output) {
    try {
        auto& d = device(handle);
        if (!count) return 0;
        op_span(d, input, checked_floats({count}), "nemo_clamped_relu2 input");
        op_span(d, output, checked_floats({count}), "nemo_clamped_relu2 output");
        nemo_clamped_relu2_kernel<<<checked_blocks(size_t(count)), 256, 0, d.stream>>>(
            input, size_t(count), clamp, output);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

uint64_t sd_nemo_gdp_scratch_bytes(uint64_t heads, uint64_t steps) {
    if (!heads || !steps) return 0;
    const NemoGdpLayout lay{size_t(heads), size_t(steps)};
    // Extra raw_out buffer [steps, heads, 64] at the end of scratch for prefill post-norm.
    return uint64_t(lay.total + size_t(steps) * size_t(heads) * nemo_gdp_v) * sizeof(float);
}

int sd_op_nemo_gdp(void* handle, float* qkv, float* conv_history, const float* conv_taps,
                   const float* gate, const float* alpha, const float* beta,
                   const float* dt_bias, const float* ssm_a, const float* ssm_norm,
                   float* state, uint64_t heads, uint64_t steps,
                   float decay_min, float l2_eps, float rms_eps,
                   float* scratch, uint64_t scratch_bytes, float* output) {
    try {
        auto& d = device(handle);
        if (!steps || !heads) return 0;
        const uint64_t channels = heads * (nemo_gdp_d + nemo_gdp_r * (nemo_gdp_d + nemo_gdp_v));
        op_span(d, qkv, checked_floats({steps, channels}), "nemo_gdp qkv");
        op_span(d, conv_history, checked_floats({3, channels}), "nemo_gdp conv_history");
        op_span(d, conv_taps, checked_floats({channels, 4}), "nemo_gdp conv_taps");
        op_span(d, gate, checked_floats({steps, heads, nemo_gdp_v}), "nemo_gdp gate");
        op_span(d, alpha, checked_floats({steps, heads}), "nemo_gdp alpha");
        op_span(d, beta, checked_floats({steps, nemo_gdp_r, heads}), "nemo_gdp beta");
        op_span(d, dt_bias, checked_floats({heads}), "nemo_gdp dt_bias");
        op_span(d, ssm_a, checked_floats({heads}), "nemo_gdp ssm_a");
        op_span(d, ssm_norm, checked_floats({heads, nemo_gdp_v}), "nemo_gdp ssm_norm");
        op_span(d, state, checked_floats({heads, nemo_gdp_d, nemo_gdp_v}), "nemo_gdp state");
        op_span(d, output, checked_floats({steps, heads, nemo_gdp_v}), "nemo_gdp output");

        if (steps <= 8) {
            nemo_gdp_decode_kernel<<<checked_dim(heads), 128, 0, d.stream>>>(
                qkv, conv_history, conv_taps, gate, alpha, beta, dt_bias, ssm_a, ssm_norm,
                state, size_t(heads), size_t(steps), decay_min, l2_eps, rms_eps, output);
            check(hipGetLastError());
            return 0;
        }

        const uint64_t need = sd_nemo_gdp_scratch_bytes(heads, steps);
        if (!scratch || scratch_bytes < need) {
            throw std::runtime_error("nemo_gdp: scratch buffer too small for prefill");
        }
        op_span(d, scratch, size_t(need), "nemo_gdp scratch");
        const NemoGdpLayout lay{size_t(heads), size_t(steps)};
        float* raw_out = scratch + lay.total;

        nemo_gdp_conv_prefill_kernel<<<checked_blocks(size_t(channels)), 256, 0, d.stream>>>(
            qkv, conv_history, conv_taps, size_t(channels), size_t(steps));
        check(hipGetLastError());

        const dim3 prep_grid(checked_dim(lay.chunks, INT32_MAX), checked_dim(heads));
        nemo_gdp_chunk_prep_kernel<<<prep_grid, 256, 0, d.stream>>>(
            qkv, alpha, beta, dt_bias, ssm_a, size_t(heads), size_t(steps), decay_min, l2_eps, scratch);
        check(hipGetLastError());

        const dim3 scan_grid(checked_dim(heads), 4);
        nemo_gdp_chunk_scan_kernel<<<scan_grid, 128, 0, d.stream>>>(
            scratch, state, size_t(heads), size_t(steps), raw_out);
        check(hipGetLastError());

        nemo_gdp_post_kernel<<<checked_dim(steps * heads, INT32_MAX), 64, 0, d.stream>>>(
            raw_out, gate, ssm_norm, size_t(heads), rms_eps, output);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_kv_append(void* handle, const float* k, const float* v, const float* idx_k,
                         const int32_t* positions, uint64_t rows, uint64_t kv_dim, uint64_t idx_dim,
                         void* k_cache, void* v_cache, void* idx_k_cache, uint64_t cache_rows) {
    try {
        auto& d = device(handle);
        if (!rows || !kv_dim) return 0;
        op_span(d, k, checked_floats({rows, kv_dim}), "nemo_kv_append k");
        op_span(d, v, checked_floats({rows, kv_dim}), "nemo_kv_append v");
        op_span(d, positions, checked_floats({rows}), "nemo_kv_append positions");
        if (!k_cache || !v_cache) throw std::runtime_error("nemo_kv_append: null KV cache");
        if (idx_k) {
            op_span(d, idx_k, checked_floats({rows, idx_dim}), "nemo_kv_append idx_k");
            if (!idx_k_cache) throw std::runtime_error("nemo_kv_append: null idx_k_cache");
        }
        const uint64_t cols = std::max(kv_dim, idx_k ? idx_dim : uint64_t(0));
        const dim3 grid(checked_blocks(size_t(cols)), checked_dim(rows));
        nemo_kv_append_kernel<<<grid, 256, 0, d.stream>>>(
            k, v, idx_k, positions, size_t(rows), size_t(kv_dim), size_t(idx_dim),
            static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
            static_cast<uint16_t*>(idx_k_cache), size_t(cache_rows));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_mqa_attention(void* handle, const float* q, const void* k_cache, const void* v_cache,
                             uint64_t cache_rows, const int32_t* positions,
                             const int32_t* selected, uint64_t top_k,
                             uint64_t rows, uint64_t heads, uint64_t dim, float scale,
                             float* scratch, uint64_t scratch_bytes, float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !heads) return 0;
        if (dim == 0 || dim > 256) throw std::runtime_error("nemo_mqa_attention: dim must be in 1..256");
        op_span(d, q, checked_floats({rows, heads, dim}), "nemo_mqa_attention q");
        op_span(d, positions, checked_floats({rows}), "nemo_mqa_attention positions");
        if (selected) op_span(d, selected, checked_floats({rows, top_k}), "nemo_mqa_attention selected");
        if (!k_cache || !v_cache || !cache_rows) throw std::runtime_error("nemo_mqa_attention: invalid KV cache");
        op_span(d, out, checked_floats({rows, heads, dim}), "nemo_mqa_attention out");

#if defined(__HIPCC__)
        if (d.rdna4 && rows > 1 && heads <= 16 && dim == 256) {
            nemo_mqa_prefill_wmma_rdna4_kernel<<<checked_dim(rows, INT32_MAX), 128, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                positions, selected, size_t(top_k), size_t(heads), scale, out);
            check(hipGetLastError());
            return 0;
        }
#endif

        // Use split-K (16 splits) for decode/small batches when scratch holds it.
        size_t splits = 1;
        if (rows <= 8 && scratch) {
            const size_t cand = 16;
            const size_t need = checked_floats({rows, heads, uint64_t(cand), dim + 2});
            if (scratch_bytes >= need) splits = cand;
        }
        float* partial_out = splits > 1 ? scratch : nullptr;
        float* partial_ml = splits > 1 ? (scratch + rows * heads * splits * dim) : nullptr;
        if (splits > 1) op_span(d, scratch, checked_floats({rows, heads, uint64_t(splits), dim + 2}), "nemo_mqa_attention scratch");

        if (heads <= 8 && dim <= 256) {
            const dim3 grid(checked_dim(splits), checked_dim(rows));
            nemo_mqa_shared_kv_kernel<8><<<grid, 256, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                positions, selected, size_t(top_k), size_t(heads), size_t(dim), scale, splits,
                partial_out, partial_ml, out);
        } else if (heads <= 16 && dim <= 256) {
            const dim3 grid(checked_dim(splits), checked_dim(rows));
            nemo_mqa_shared_kv_kernel<16><<<grid, 256, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                positions, selected, size_t(top_k), size_t(heads), size_t(dim), scale, splits,
                partial_out, partial_ml, out);
        } else {
            const dim3 grid(checked_dim(splits), checked_dim(heads), checked_dim(rows));
            nemo_mqa_split_kernel<<<grid, 256, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                positions, selected, size_t(top_k), size_t(heads), size_t(dim), scale, splits,
                partial_out, partial_ml, out);
        }
        check(hipGetLastError());

        if (splits > 1) {
            const dim3 cgrid(checked_dim(heads), checked_dim(rows));
            nemo_mqa_combine_kernel<<<cgrid, 256, 0, d.stream>>>(
                partial_out, partial_ml, size_t(heads), size_t(dim), splits, out);
            check(hipGetLastError());
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_experts_2role(void* handle, const uint64_t* bases, const uint64_t* table, uint64_t table_count,
                             const int32_t* ids, uint64_t slot_bytes, const uint64_t* offsets, const int* kinds,
                             uint64_t hidden, uint64_t ffn, uint64_t rows, uint64_t top_k,
                             const float* input, uint64_t input_stride, const float* weights, float clamp,
                             int accumulate, float* product, float* out, uint64_t out_stride,
                             const sd_nemo_moe_split* split) {
    try {
        auto& d = device(handle);
        if (!rows || !top_k) return 0;
        if (!offsets || !kinds) throw std::runtime_error("nemo_experts_2role: null offsets/kinds");
        if (!bases && (!table || !ids)) throw std::runtime_error("nemo_experts_2role: need bases or (table, ids)");
        const uint64_t ffn_first = split ? split->ffn_first : 0;
        const uint64_t ffn_rows = split ? split->ffn_rows : ffn;
        const uint64_t hidden_first = split ? split->hidden_first : 0;
        const uint64_t hidden_rows = split ? split->hidden_rows : hidden;
        const int stages = split ? split->stages : 3;
        const uint64_t in_stride = input_stride ? input_stride : hidden;
        const uint64_t o_stride = out_stride ? out_stride : hidden;

        if (iq_kind(kinds[0]) || iq_kind(kinds[1])) nemo_ensure_iq_grids(d);

        const size_t total_routes = checked_product({rows, top_k});
        NemoInlineBases inl{};
        if (bases) {
            if (total_routes > nemo_inline_routes) {
                throw std::runtime_error("nemo_experts_2role: bases mode supports at most 64 routes (use grouped for prefill)");
            }
            inl.use_inline = true;
            for (size_t i = 0; i < total_routes; ++i) inl.ptrs[i] = bases[i];
        } else {
            op_span(d, table, checked_product({table_count, sizeof(uint64_t)}), "nemo_experts_2role table");
            op_span(d, ids, checked_floats({rows, top_k}), "nemo_experts_2role ids");
        }

        // Fast fused L2 Q8_1 handoff when both MXFP4 stages run together: quantize input once,
        // emit Q8_1 product directly in Stage 1 epilogue, and run zero-LDS zero-barrier Stage 2.
        const size_t xin_groups = size_t(hidden) / 32;
        const size_t prod_groups = size_t(ffn) / 32;
        const size_t xin_stride_words = (xin_groups * 9 + 3) & ~size_t(3);
        const size_t prod_stage_words = total_routes * prod_groups * 9;
        const size_t fused_stage_bytes = (size_t(rows) * xin_stride_words + prod_stage_words) * sizeof(uint32_t);
        const bool fused_l2_q8 = (stages == 3) && kinds[0] == 39 && kinds[1] == 39
            && ffn_first == 0 && ffn_rows == ffn
            && (hidden % 32 == 0) && (ffn % 32 == 0) && (in_stride % 4 == 0)
            && (reinterpret_cast<uintptr_t>(input) % 16 == 0)
            && d.q8_stage && d.stream != d.side_stream && d.stream != d.helper_stream
            && fused_stage_bytes <= d.q8_stage_bytes;
        if (fused_l2_q8) {
            op_span(d, input, checked_floats({rows, in_stride}), "nemo_experts_2role input");
            if (weights) op_span(d, weights, checked_floats({uint64_t(total_routes)}), "nemo_experts_2role weights");
            op_span(d, out, checked_floats({rows, o_stride}), "nemo_experts_2role out");
            const size_t up_rb = matrix_row_bytes(39, size_t(hidden));
            const size_t down_rb = matrix_row_bytes(39, size_t(ffn));
            uint32_t* xin_stage = d.q8_stage;
            uint32_t* prod_stage = xin_stage + size_t(rows) * xin_stride_words;
            d.q4k_prepacked_input = nullptr;
            d.q4k_prepacked_cols = 0;

            const size_t total_xin_g = size_t(rows) * xin_groups;
            nemo_moe_quant_input_q8_kernel<<<unsigned((total_xin_g + 255) / 256), 256, 0, d.stream>>>(
                input, size_t(in_stride), size_t(hidden), size_t(rows), xin_stride_words, xin_stage);
            check(hipGetLastError());

            const dim3 up_grid{checked_dim(ffn / 32, INT32_MAX), checked_dim(total_routes)};
            nemo_moe_up_q8_fused_kernel<<<up_grid, 256, 0, d.stream>>>(
                inl, table, table_count, ids,
                offsets[0], up_rb,
                size_t(hidden), size_t(ffn), size_t(top_k),
                xin_stage, xin_stride_words, clamp, prod_stage);
            check(hipGetLastError());

            const dim3 dn_grid{checked_dim((hidden_rows + 3) / 4, INT32_MAX), checked_dim(rows)};
            nemo_moe_down_q8_l2_kernel<<<dn_grid, 128, 0, d.stream>>>(
                inl, table, table_count, ids,
                offsets[1], down_rb,
                size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                size_t(top_k), prod_stage, weights, accumulate, out, size_t(o_stride));
            check(hipGetLastError());
            (void)slot_bytes;
            return 0;
        }

        if (stages & 1) {
            op_span(d, input, checked_floats({rows, in_stride}), "nemo_experts_2role input");
            op_span(d, product, checked_floats({uint64_t(total_routes), ffn}), "nemo_experts_2role product");
            const size_t up_rb = matrix_row_bytes(kinds[0], size_t(hidden));
            const dim3 grid(checked_dim((ffn_rows + 31) / 32, INT32_MAX), checked_dim(total_routes));
            const bool use_q8 = kinds[0] == 39 && (hidden % 32 == 0) && (in_stride % 4 == 0)
                && (reinterpret_cast<uintptr_t>(input) % 16 == 0) && (size_t(hidden / 32) * 36 <= 40960);
            if (use_q8) {
                const size_t lds = size_t(hidden / 32) * 36;
                nemo_moe_up_q8_kernel<<<grid, 256, lds, d.stream>>>(
                    inl, table, table_count, ids,
                    offsets[0], up_rb,
                    size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                    size_t(top_k), input, size_t(in_stride), clamp, product);
            } else {
                const size_t lds = size_t(hidden) * sizeof(float);
                nemo_moe_up_kernel<<<grid, 256, lds, d.stream>>>(
                    inl, table, table_count, ids,
                    offsets[0], kinds[0], up_rb,
                    size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                    size_t(top_k), input, size_t(in_stride), clamp, product);
            }
            check(hipGetLastError());
        }
        if (stages & 2) {
            op_span(d, product, checked_floats({uint64_t(total_routes), ffn}), "nemo_experts_2role product");
            if (weights) op_span(d, weights, checked_floats({uint64_t(total_routes)}), "nemo_experts_2role weights");
            op_span(d, out, checked_floats({rows, o_stride}), "nemo_experts_2role out");
            const size_t down_rb = matrix_row_bytes(kinds[1], size_t(ffn));
            const size_t q8_lds = size_t(nemo_down_k_chunk) * size_t(ffn / 32) * 36;
            const bool use_q8 = kinds[1] == 39 && (ffn % 32 == 0)
                && (reinterpret_cast<uintptr_t>(product) % 16 == 0) && (q8_lds <= 40960);
            if (use_q8) {
                const dim3 grid(checked_dim((hidden_rows + 3) / 4, INT32_MAX), checked_dim(rows));
                nemo_moe_down_q8_kernel<<<grid, 128, q8_lds, d.stream>>>(
                    inl, table, table_count, ids,
                    offsets[1], down_rb,
                    size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                    size_t(top_k), product, weights, accumulate, out, size_t(o_stride));
            } else {
                const dim3 grid(checked_dim((hidden_rows + 15) / 16, INT32_MAX), checked_dim(rows));
                const size_t lds = size_t(ffn) * sizeof(float);
                nemo_moe_down_kernel<<<grid, 256, lds, d.stream>>>(
                    inl, table, table_count, ids,
                    offsets[1], kinds[1], down_rb,
                    size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                    size_t(top_k), product, weights, accumulate, out, size_t(o_stride));
            }
            check(hipGetLastError());
        }
        (void)slot_bytes;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_experts_grouped(void* handle, const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
                               uint64_t num_experts, uint64_t slot_bytes, const uint64_t* offsets, const int* kinds,
                               uint64_t hidden, uint64_t ffn, uint64_t total_routes,
                               const int32_t* route_tokens, const float* route_weights,
                               const float* input, uint64_t input_stride, float clamp,
                               float* product, float* out, uint64_t out_stride,
                               void* tables, uint64_t table_bytes,
                               const sd_nemo_moe_split* split) {
    try {
        auto& d = device(handle);
        if (!num_experts || !total_routes) return 0;
        if (!bases || !firsts || !counts || !offsets || !kinds || !tables) {
            throw std::runtime_error("nemo_experts_grouped: null descriptor");
        }
        const uint64_t ffn_first = split ? split->ffn_first : 0;
        const uint64_t ffn_rows = split ? split->ffn_rows : ffn;
        const uint64_t hidden_first = split ? split->hidden_first : 0;
        const uint64_t hidden_rows = split ? split->hidden_rows : hidden;
        const int stages = split ? split->stages : 3;
        const uint64_t in_stride = input_stride ? input_stride : hidden;
        const uint64_t o_stride = out_stride ? out_stride : hidden;

        if (iq_kind(kinds[0]) || iq_kind(kinds[1])) nemo_ensure_iq_grids(d);

        const size_t meta_bytes = checked_product({num_experts, sizeof(uint64_t) + 2 * sizeof(uint32_t)});
        if (table_bytes < meta_bytes) {
            throw std::runtime_error("nemo_experts_grouped: tables buffer too small");
        }
        op_span(d, tables, meta_bytes, "nemo_experts_grouped tables");

        nemo_upload_grouped_meta(d, tables, bases, firsts, counts, size_t(num_experts));

        const auto* d_bases = static_cast<const uint64_t*>(tables);
        const auto* d_firsts = reinterpret_cast<const uint32_t*>(d_bases + num_experts);
        const auto* d_counts = d_firsts + num_experts;

        op_span(d, route_tokens, checked_floats({total_routes}), "nemo_experts_grouped route_tokens");
        op_span(d, product, checked_floats({total_routes, ffn}), "nemo_experts_grouped product");

        if (stages & 1) {
            const size_t up_rb = matrix_row_bytes(kinds[0], size_t(hidden));
#if defined(__HIPCC__)
            const bool use_wmma = d.rdna4 && kinds[0] == 39 && (hidden % 64 == 0) && (in_stride % 4 == 0)
                && (reinterpret_cast<uintptr_t>(input) % 16 == 0);
            if (use_wmma) {
                const dim3 grid(checked_dim((ffn_rows + 63) / 64, INT32_MAX), checked_dim(num_experts));
                nemo_moe_grouped_up_wmma_rdna4_kernel<<<grid, 128, 0, d.stream>>>(
                    d_bases, d_firsts, d_counts, offsets[0], up_rb,
                    size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                    route_tokens, input, size_t(in_stride), clamp, product);
            } else
#endif
            {
                const dim3 grid(checked_dim((ffn_rows + 31) / 32, INT32_MAX), checked_dim(num_experts));
                const size_t q8_lds = size_t(nemo_gup_q8_tile) * size_t(hidden / 32) * 36;
                const bool use_q8 = kinds[0] == 39 && (hidden % 32 == 0) && (in_stride % 4 == 0)
                    && (reinterpret_cast<uintptr_t>(input) % 16 == 0) && (q8_lds <= 40960);
                if (use_q8) {
                    nemo_moe_grouped_up_q8_kernel<<<grid, 256, q8_lds, d.stream>>>(
                        d_bases, d_firsts, d_counts, offsets[0], up_rb,
                        size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                        route_tokens, input, size_t(in_stride), clamp, product);
                } else {
                    const size_t lds = size_t(nemo_group_tile) * size_t(hidden) * sizeof(float);
                    nemo_moe_grouped_up_kernel<<<grid, 256, lds, d.stream>>>(
                        d_bases, d_firsts, d_counts, offsets[0], kinds[0], up_rb,
                        size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                        route_tokens, input, size_t(in_stride), clamp, product);
                }
            }
            check(hipGetLastError());
        }
        if (stages & 2) {
            if (route_weights) op_span(d, route_weights, checked_floats({total_routes}), "nemo_experts_grouped route_weights");
            const size_t down_rb = matrix_row_bytes(kinds[1], size_t(ffn));
#if defined(__HIPCC__)
            const bool use_wmma = d.rdna4 && kinds[1] == 39 && (ffn % 64 == 0)
                && (reinterpret_cast<uintptr_t>(product) % 16 == 0);
            if (use_wmma) {
                const dim3 grid(checked_dim((hidden_rows + 63) / 64, INT32_MAX), checked_dim(num_experts));
                nemo_moe_grouped_down_wmma_rdna4_kernel<<<grid, 128, 0, d.stream>>>(
                    d_bases, d_firsts, d_counts, offsets[1], down_rb,
                    size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                    route_tokens, route_weights, product, out, size_t(o_stride));
            } else
#endif
            {
                const dim3 grid(checked_dim((hidden_rows + 15) / 16, INT32_MAX), checked_dim(num_experts));
                const size_t q8_vec_bytes = size_t(ffn / 32) * 36;
                const bool q8_ok = kinds[1] == 39 && (ffn % 32 == 0)
                    && (reinterpret_cast<uintptr_t>(product) % 16 == 0);
                if (q8_ok && q8_vec_bytes * 16 <= 40960) {
                    nemo_moe_grouped_down_q8_kernel<16><<<grid, 256, q8_vec_bytes * 16, d.stream>>>(
                        d_bases, d_firsts, d_counts, offsets[1], down_rb,
                        size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                        route_tokens, route_weights, product, out, size_t(o_stride));
                } else if (q8_ok && q8_vec_bytes * 8 <= 40960) {
                    nemo_moe_grouped_down_q8_kernel<8><<<grid, 256, q8_vec_bytes * 8, d.stream>>>(
                        d_bases, d_firsts, d_counts, offsets[1], down_rb,
                        size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                        route_tokens, route_weights, product, out, size_t(o_stride));
                } else if (q8_ok && q8_vec_bytes * 4 <= 40960) {
                    nemo_moe_grouped_down_q8_kernel<4><<<grid, 256, q8_vec_bytes * 4, d.stream>>>(
                        d_bases, d_firsts, d_counts, offsets[1], down_rb,
                        size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                        route_tokens, route_weights, product, out, size_t(o_stride));
                } else {
                    const size_t lds = size_t(nemo_down_tile) * size_t(ffn) * sizeof(float);
                    nemo_moe_grouped_down_kernel<<<grid, 256, lds, d.stream>>>(
                        d_bases, d_firsts, d_counts, offsets[1], kinds[1], down_rb,
                        size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                        route_tokens, route_weights, product, out, size_t(o_stride));
                }
            }
            check(hipGetLastError());
        }
        (void)slot_bytes;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"
