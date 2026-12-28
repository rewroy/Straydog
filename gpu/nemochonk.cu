// NemoChonk architecture GPU kernels (HIP and CUDA unified).
// Implements 3-stream scalar hyper-connections, LayerNorm with bias, clamped squared-ReLU,
// Gated DeltaProduct (r = 3, d = 128, v = 64, conv_kernel = 4), FP16 MQA + BF16 indexer KV
// append, dense/sparse NoPE MQA attention, and 2-role (up + down) routed MoE (fast MXFP4
// and generic GGML decoders).
#include "core.hpp"
#include "straydog_gpu.h"
#include <mutex>
#include <set>
#include <unordered_map>

namespace sdgpu {

#include "link_tail_common.hpp"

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
__device__ __forceinline__ void nemo_cuda_hmma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1; __trap();
#endif
}
__device__ __forceinline__ void nemo_cuda_ldsm4(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 800
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
#else
    (void)r; (void)p; __trap();
#endif
}
__device__ __forceinline__ void nemo_cuda_pack_split(float v0, float v1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = floats_to_half2_rn_sat(v0, v1);
    memcpy(&hi, &h, 4);
    const float2 back = __half22float2(h);
    const __half2 l = floats_to_half2_rn_sat(v0 - back.x, v1 - back.y);
    memcpy(&lo, &l, 4);
}
bool nemo_cuda_mma_enabled(const Device& d) {
    if (!d.mma_f16) return false;
    static const bool enabled = []() {
        const char* env = std::getenv("STRAYDOG_NEMO_MMA");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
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

void nemo_upload_grouped_meta(Device& d, void* dst, const uint64_t* bases, const uint32_t* firsts,
                              const uint32_t* counts, size_t num_experts) {
    const size_t meta_bytes = num_experts * (sizeof(uint64_t) + 2 * sizeof(uint32_t));
    if (meta_bytes > Device::NemoMetaRing::SLOT_BYTES) {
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
    auto& ring = d.nemo_meta_ring;
    if (!ring.host) {
        if (hipHostMalloc(reinterpret_cast<void**>(&ring.host), Device::NemoMetaRing::SLOTS * Device::NemoMetaRing::SLOT_BYTES, 0) != hipSuccess) {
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
        for (size_t i = 0; i < Device::NemoMetaRing::SLOTS; ++i) {
            check(hipEventCreateWithFlags(&ring.events[i], hipEventDisableTiming));
        }
    }
    const size_t slot = ring.cursor;
    ring.cursor = (ring.cursor + 1) % Device::NemoMetaRing::SLOTS;
    if (ring.armed[slot]) {
        check(hipEventSynchronize(ring.events[slot]));
    }
    uint8_t* ptr = ring.host + slot * Device::NemoMetaRing::SLOT_BYTES;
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
    const float out = shared[0];
    __syncthreads();
    return out;
}

// ============================================================================
// 1. 3-Stream Scalar Hyper-Connections (read + RMSNorm, 3x3 mix + write)
// ============================================================================

__global__ void __launch_bounds__(256) nemo_hc_read_kernel(
    const float* __restrict__ streams, size_t width,
    const float* __restrict__ w0, const float* __restrict__ norm0, float* __restrict__ out0,
    const float* __restrict__ w1, const float* __restrict__ norm1, float* __restrict__ out1, float eps) {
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
    if (width == 3072u) {
        // Explicit 3-float4 register unroll for width=3072: guarantees scr=0 (zero register spills)
        // and eliminates intermediate global write + readback of out0/out1!
        const float4* s0_4 = reinterpret_cast<const float4*>(s0);
        const float4* s1_4 = reinterpret_cast<const float4*>(s1);
        const float4* s2_4 = reinterpret_cast<const float4*>(s2);
        const size_t c0 = threadIdx.x, c1 = threadIdx.x + 256u, c2 = threadIdx.x + 512u;
        auto mix4 = [](float k0, float k1, float k2, float4 x0, float4 x1, float4 x2) -> float4 {
            return {
                k0 * x0.x + k1 * x1.x + k2 * x2.x,
                k0 * x0.y + k1 * x1.y + k2 * x2.y,
                k0 * x0.z + k1 * x1.z + k2 * x2.z,
                k0 * x0.w + k1 * x1.w + k2 * x2.w,
            };
        };
        auto ss4 = [](float4 v, float s) -> float {
            return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
        };
        const float4 x0_0 = s0_4[c0], x1_0 = s1_4[c0], x2_0 = s2_4[c0];
        const float4 x0_1 = s0_4[c1], x1_1 = s1_4[c1], x2_1 = s2_4[c1];
        const float4 x0_2 = s0_4[c2], x1_2 = s1_4[c2], x2_2 = s2_4[c2];
        const float4 u0_0 = mix4(a0, a1, a2, x0_0, x1_0, x2_0);
        const float4 u0_1 = mix4(a0, a1, a2, x0_1, x1_1, x2_1);
        const float4 u0_2 = mix4(a0, a1, a2, x0_2, x1_2, x2_2);
        sum0 = ss4(u0_2, ss4(u0_1, ss4(u0_0, 0.0f)));
        float4 u1_0 = {}, u1_1 = {}, u1_2 = {};
        if (dual) {
            u1_0 = mix4(b0, b1, b2, x0_0, x1_0, x2_0);
            u1_1 = mix4(b0, b1, b2, x0_1, x1_1, x2_1);
            u1_2 = mix4(b0, b1, b2, x0_2, x1_2, x2_2);
            sum1 = ss4(u1_2, ss4(u1_1, ss4(u1_0, 0.0f)));
        }
        const float inv0 = rsqrtf(nemo_block_sum_256(sum0, reduce0) * (1.0f / 3072.0f) + eps);
        const float inv1 = dual ? rsqrtf(nemo_block_sum_256(sum1, reduce1) * (1.0f / 3072.0f) + eps) : 0.0f;
        const float4* n0_4 = reinterpret_cast<const float4*>(norm0);
        float4* o0_4 = reinterpret_cast<float4*>(out0 + row * 3072u);
        auto scale4 = [](float4 u, float4 nw, float inv) -> float4 {
            return {u.x * inv * nw.x, u.y * inv * nw.y, u.z * inv * nw.z, u.w * inv * nw.w};
        };
        o0_4[c0] = scale4(u0_0, n0_4[c0], inv0);
        o0_4[c1] = scale4(u0_1, n0_4[c1], inv0);
        o0_4[c2] = scale4(u0_2, n0_4[c2], inv0);
        if (dual) {
            const float4* n1_4 = reinterpret_cast<const float4*>(norm1);
            float4* o1_4 = reinterpret_cast<float4*>(out1 + row * 3072u);
            o1_4[c0] = scale4(u1_0, n1_4[c0], inv1);
            o1_4[c1] = scale4(u1_1, n1_4[c1], inv1);
            o1_4[c2] = scale4(u1_2, n1_4[c2], inv1);
        }
        return;
    }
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

// Fused HC 3x3 mix + write followed immediately by 1 or 2 HC reads + RMSNorm in a SINGLE pass over `streams`!
// Explicit 3-float4 register unroll for width=3072 guarantees scr=0 (zero scratch spills!).
__global__ void __launch_bounds__(256) nemo_hc_write_read_kernel(
    float* __restrict__ streams, size_t width,
    const float* __restrict__ mix, const float* __restrict__ w_write, const float* __restrict__ update,
    const float* __restrict__ r0, const float* __restrict__ norm0, float* __restrict__ out0,
    const float* __restrict__ r1, const float* __restrict__ norm1, float* __restrict__ out1, float eps) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    float* s0 = streams + (row * 3 + 0) * width;
    float* s1 = streams + (row * 3 + 1) * width;
    float* s2 = streams + (row * 3 + 2) * width;
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    const float a0 = r0[0], a1 = r0[1], a2 = r0[2];
    const bool dual = (r1 != nullptr);
    const float b0 = dual ? r1[0] : 0.0f, b1 = dual ? r1[1] : 0.0f, b2 = dual ? r1[2] : 0.0f;

    __shared__ float reduce0[8], reduce1[8];
    float sum0 = 0.0f, sum1 = 0.0f;
    if (width == 3072u) {
        float4* s0_4 = reinterpret_cast<float4*>(s0);
        float4* s1_4 = reinterpret_cast<float4*>(s1);
        float4* s2_4 = reinterpret_cast<float4*>(s2);
        const float4* upd4 = reinterpret_cast<const float4*>(update + row * 3072u);
        const size_t c0 = threadIdx.x, c1 = threadIdx.x + 256u, c2 = threadIdx.x + 512u;
        auto wr_step = [&](size_t c, float4& u0_out, float4& u1_out) {
            const float4 x0 = s0_4[c], x1 = s1_4[c], x2 = s2_4[c], u = upd4[c];
            const float4 y0 = {
                m00 * x0.x + m01 * x1.x + m02 * x2.x + ww0 * u.x,
                m00 * x0.y + m01 * x1.y + m02 * x2.y + ww0 * u.y,
                m00 * x0.z + m01 * x1.z + m02 * x2.z + ww0 * u.z,
                m00 * x0.w + m01 * x1.w + m02 * x2.w + ww0 * u.w,
            };
            const float4 y1 = {
                m10 * x0.x + m11 * x1.x + m12 * x2.x + ww1 * u.x,
                m10 * x0.y + m11 * x1.y + m12 * x2.y + ww1 * u.y,
                m10 * x0.z + m11 * x1.z + m12 * x2.z + ww1 * u.z,
                m10 * x0.w + m11 * x1.w + m12 * x2.w + ww1 * u.w,
            };
            const float4 y2 = {
                m20 * x0.x + m21 * x1.x + m22 * x2.x + ww2 * u.x,
                m20 * x0.y + m21 * x1.y + m22 * x2.y + ww2 * u.y,
                m20 * x0.z + m21 * x1.z + m22 * x2.z + ww2 * u.z,
                m20 * x0.w + m21 * x1.w + m22 * x2.w + ww2 * u.w,
            };
            s0_4[c] = y0;
            s1_4[c] = y1;
            s2_4[c] = y2;
            u0_out = {
                a0 * y0.x + a1 * y1.x + a2 * y2.x,
                a0 * y0.y + a1 * y1.y + a2 * y2.y,
                a0 * y0.z + a1 * y1.z + a2 * y2.z,
                a0 * y0.w + a1 * y1.w + a2 * y2.w,
            };
            sum0 = fmaf(u0_out.x, u0_out.x, fmaf(u0_out.y, u0_out.y, fmaf(u0_out.z, u0_out.z, fmaf(u0_out.w, u0_out.w, sum0))));
            if (dual) {
                u1_out = {
                    b0 * y0.x + b1 * y1.x + b2 * y2.x,
                    b0 * y0.y + b1 * y1.y + b2 * y2.y,
                    b0 * y0.z + b1 * y1.z + b2 * y2.z,
                    b0 * y0.w + b1 * y1.w + b2 * y2.w,
                };
                sum1 = fmaf(u1_out.x, u1_out.x, fmaf(u1_out.y, u1_out.y, fmaf(u1_out.z, u1_out.z, fmaf(u1_out.w, u1_out.w, sum1))));
            }
        };
        float4 u0_0, u0_1, u0_2, u1_0 = {}, u1_1 = {}, u1_2 = {};
        wr_step(c0, u0_0, u1_0);
        wr_step(c1, u0_1, u1_1);
        wr_step(c2, u0_2, u1_2);
        const float inv0 = rsqrtf(nemo_block_sum_256(sum0, reduce0) * (1.0f / 3072.0f) + eps);
        const float inv1 = dual ? rsqrtf(nemo_block_sum_256(sum1, reduce1) * (1.0f / 3072.0f) + eps) : 0.0f;
        const float4* n0_4 = reinterpret_cast<const float4*>(norm0);
        float4* o0_4 = reinterpret_cast<float4*>(out0 + row * 3072u);
        auto scale4 = [](float4 u, float4 nw, float inv) -> float4 {
            return {u.x * inv * nw.x, u.y * inv * nw.y, u.z * inv * nw.z, u.w * inv * nw.w};
        };
        o0_4[c0] = scale4(u0_0, n0_4[c0], inv0);
        o0_4[c1] = scale4(u0_1, n0_4[c1], inv0);
        o0_4[c2] = scale4(u0_2, n0_4[c2], inv0);
        if (dual) {
            const float4* n1_4 = reinterpret_cast<const float4*>(norm1);
            float4* o1_4 = reinterpret_cast<float4*>(out1 + row * 3072u);
            o1_4[c0] = scale4(u1_0, n1_4[c0], inv1);
            o1_4[c1] = scale4(u1_1, n1_4[c1], inv1);
            o1_4[c2] = scale4(u1_2, n1_4[c2], inv1);
        }
        return;
    }
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float x0 = s0[c], x1 = s1[c], x2 = s2[c], u = update[row * width + c];
        const float y0 = m00 * x0 + m01 * x1 + m02 * x2 + ww0 * u;
        const float y1 = m10 * x0 + m11 * x1 + m12 * x2 + ww1 * u;
        const float y2 = m20 * x0 + m21 * x1 + m22 * x2 + ww2 * u;
        s0[c] = y0; s1[c] = y1; s2[c] = y2;
        const float u0 = a0 * y0 + a1 * y1 + a2 * y2;
        out0[row * width + c] = u0;
        sum0 = fmaf(u0, u0, sum0);
        if (dual) {
            const float u1 = b0 * y0 + b1 * y1 + b2 * y2;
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
    float* __restrict__ streams, size_t rows, size_t width,
    const float* __restrict__ mix, const float* __restrict__ w, const float* __restrict__ update) {
    SD_KERNEL_ACQUIRE;
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    if ((width & 3u) == 0u) {
        const size_t w4 = width >> 2;
        const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= rows * w4) return;
        const size_t row = idx / w4, c4 = idx % w4;
        float4* s0 = reinterpret_cast<float4*>(streams + (row * 3 + 0) * width) + c4;
        float4* s1 = reinterpret_cast<float4*>(streams + (row * 3 + 1) * width) + c4;
        float4* s2 = reinterpret_cast<float4*>(streams + (row * 3 + 2) * width) + c4;
        const float4 x0 = *s0, x1 = *s1, x2 = *s2;
        const float4 u = reinterpret_cast<const float4*>(update)[idx];
        *s0 = {
            m00 * x0.x + m01 * x1.x + m02 * x2.x + w0 * u.x,
            m00 * x0.y + m01 * x1.y + m02 * x2.y + w0 * u.y,
            m00 * x0.z + m01 * x1.z + m02 * x2.z + w0 * u.z,
            m00 * x0.w + m01 * x1.w + m02 * x2.w + w0 * u.w,
        };
        *s1 = {
            m10 * x0.x + m11 * x1.x + m12 * x2.x + w1 * u.x,
            m10 * x0.y + m11 * x1.y + m12 * x2.y + w1 * u.y,
            m10 * x0.z + m11 * x1.z + m12 * x2.z + w1 * u.z,
            m10 * x0.w + m11 * x1.w + m12 * x2.w + w1 * u.w,
        };
        *s2 = {
            m20 * x0.x + m21 * x1.x + m22 * x2.x + w2 * u.x,
            m20 * x0.y + m21 * x1.y + m22 * x2.y + w2 * u.y,
            m20 * x0.z + m21 * x1.z + m22 * x2.z + w2 * u.z,
            m20 * x0.w + m21 * x1.w + m22 * x2.w + w2 * u.w,
        };
        return;
    }
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * width) return;
    const size_t row = idx / width, c = idx % width;
    float* s0 = streams + (row * 3 + 0) * width + c;
    float* s1 = streams + (row * 3 + 1) * width + c;
    float* s2 = streams + (row * 3 + 2) * width + c;
    const float x0 = *s0, x1 = *s1, x2 = *s2, u = update[idx];
    *s0 = m00 * x0 + m01 * x1 + m02 * x2 + w0 * u;
    *s1 = m10 * x0 + m11 * x1 + m12 * x2 + w1 * u;
    *s2 = m20 * x0 + m21 * x1 + m22 * x2 + w2 * u;
}

// PartLink-fused HC write + 1 or 2 HC reads + RMSNorm: waits on peer's inbox, adds
// `u = sub_part + peer + (extra_add ? extra_add : 0)` directly in registers, releases
// the peer slot immediately after reading, and computes HC mix + write + next reads.
__global__ void __launch_bounds__(256) nemo_hc_write_read_part_kernel(
    float* __restrict__ streams, size_t rows, size_t width,
    const float* __restrict__ mix, const float* __restrict__ w_write,
    const float* __restrict__ sub_part, PartRead link, const float* __restrict__ extra_add,
    const float* __restrict__ r0, const float* __restrict__ norm0, float* __restrict__ out0,
    const float* __restrict__ r1, const float* __restrict__ norm1, float* __restrict__ out1, float eps) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= rows) return;

    __shared__ uint32_t s_sum_n;
    __shared__ float reduce0[8], reduce1[8];
    if (threadIdx.x == 0) s_sum_n = part_wait(link);
    __syncthreads();
    const uint32_t sum_n = s_sum_n;
    const float* peer_r = link.inbox + size_t(sum_n & 1) * link.capacity + row * width;

    float* s0 = streams + (row * 3 + 0) * width;
    float* s1 = streams + (row * 3 + 1) * width;
    float* s2 = streams + (row * 3 + 2) * width;
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    const float a0 = r0[0], a1 = r0[1], a2 = r0[2];
    const bool dual = (r1 != nullptr);
    const float b0 = dual ? r1[0] : 0.0f, b1 = dual ? r1[1] : 0.0f, b2 = dual ? r1[2] : 0.0f;

    float sum0 = 0.0f, sum1 = 0.0f;
    if (width == 3072u) {
        float4* s0_4 = reinterpret_cast<float4*>(s0);
        float4* s1_4 = reinterpret_cast<float4*>(s1);
        float4* s2_4 = reinterpret_cast<float4*>(s2);
        const float4* sub4 = reinterpret_cast<const float4*>(sub_part + row * 3072u);
        const float4* ext4 = extra_add ? reinterpret_cast<const float4*>(extra_add + row * 3072u) : nullptr;
        const bool peer_aligned8 = (uintptr_t(peer_r) & 7u) == 0u;
        const size_t c0 = threadIdx.x, c1 = threadIdx.x + 256u, c2 = threadIdx.x + 512u;
        auto wr_step = [&](size_t c, float4& u0_out, float4& u1_out) {
            const float4 x0 = s0_4[c], x1 = s1_4[c], x2 = s2_4[c], m = sub4[c];
            float4 t;
            if (peer_aligned8) {
                const uint64_t p0_bits = link_load64(peer_r + 4 * c);
                const uint64_t p1_bits = link_load64(peer_r + 4 * c + 2);
                float2 p0, p1;
                std::memcpy(&p0, &p0_bits, 8);
                std::memcpy(&p1, &p1_bits, 8);
                t = make_float4(p0.x, p0.y, p1.x, p1.y);
            } else {
                t = make_float4(link_load(peer_r + 4 * c), link_load(peer_r + 4 * c + 1),
                                link_load(peer_r + 4 * c + 2), link_load(peer_r + 4 * c + 3));
            }
            float4 u = make_float4(m.x + t.x, m.y + t.y, m.z + t.z, m.w + t.w);
            if (ext4) {
                const float4 e = ext4[c];
                u = make_float4(u.x + e.x, u.y + e.y, u.z + e.z, u.w + e.w);
            }
            const float4 y0 = {
                m00 * x0.x + m01 * x1.x + m02 * x2.x + ww0 * u.x,
                m00 * x0.y + m01 * x1.y + m02 * x2.y + ww0 * u.y,
                m00 * x0.z + m01 * x1.z + m02 * x2.z + ww0 * u.z,
                m00 * x0.w + m01 * x1.w + m02 * x2.w + ww0 * u.w,
            };
            const float4 y1 = {
                m10 * x0.x + m11 * x1.x + m12 * x2.x + ww1 * u.x,
                m10 * x0.y + m11 * x1.y + m12 * x2.y + ww1 * u.y,
                m10 * x0.z + m11 * x1.z + m12 * x2.z + ww1 * u.z,
                m10 * x0.w + m11 * x1.w + m12 * x2.w + ww1 * u.w,
            };
            const float4 y2 = {
                m20 * x0.x + m21 * x1.x + m22 * x2.x + ww2 * u.x,
                m20 * x0.y + m21 * x1.y + m22 * x2.y + ww2 * u.y,
                m20 * x0.z + m21 * x1.z + m22 * x2.z + ww2 * u.z,
                m20 * x0.w + m21 * x1.w + m22 * x2.w + ww2 * u.w,
            };
            s0_4[c] = y0;
            s1_4[c] = y1;
            s2_4[c] = y2;
            u0_out = {
                a0 * y0.x + a1 * y1.x + a2 * y2.x,
                a0 * y0.y + a1 * y1.y + a2 * y2.y,
                a0 * y0.z + a1 * y1.z + a2 * y2.z,
                a0 * y0.w + a1 * y1.w + a2 * y2.w,
            };
            sum0 = fmaf(u0_out.x, u0_out.x, fmaf(u0_out.y, u0_out.y, fmaf(u0_out.z, u0_out.z, fmaf(u0_out.w, u0_out.w, sum0))));
            if (dual) {
                u1_out = {
                    b0 * y0.x + b1 * y1.x + b2 * y2.x,
                    b0 * y0.y + b1 * y1.y + b2 * y2.y,
                    b0 * y0.z + b1 * y1.z + b2 * y2.z,
                    b0 * y0.w + b1 * y1.w + b2 * y2.w,
                };
                sum1 = fmaf(u1_out.x, u1_out.x, fmaf(u1_out.y, u1_out.y, fmaf(u1_out.z, u1_out.z, fmaf(u1_out.w, u1_out.w, sum1))));
            }
        };
        float4 u0_0, u0_1, u0_2, u1_0 = {}, u1_1 = {}, u1_2 = {};
        wr_step(c0, u0_0, u1_0);
        wr_step(c1, u0_1, u1_1);
        wr_step(c2, u0_2, u1_2);
        __syncthreads();
        if (threadIdx.x == 0) part_read_done(link, sum_n);
        const float inv0 = rsqrtf(nemo_block_sum_256(sum0, reduce0) * (1.0f / 3072.0f) + eps);
        const float inv1 = dual ? rsqrtf(nemo_block_sum_256(sum1, reduce1) * (1.0f / 3072.0f) + eps) : 0.0f;
        const float4* n0_4 = reinterpret_cast<const float4*>(norm0);
        float4* o0_4 = reinterpret_cast<float4*>(out0 + row * 3072u);
        auto scale4 = [](float4 u, float4 nw, float inv) -> float4 {
            return {u.x * inv * nw.x, u.y * inv * nw.y, u.z * inv * nw.z, u.w * inv * nw.w};
        };
        o0_4[c0] = scale4(u0_0, n0_4[c0], inv0);
        o0_4[c1] = scale4(u0_1, n0_4[c1], inv0);
        o0_4[c2] = scale4(u0_2, n0_4[c2], inv0);
        if (dual) {
            const float4* n1_4 = reinterpret_cast<const float4*>(norm1);
            float4* o1_4 = reinterpret_cast<float4*>(out1 + row * 3072u);
            o1_4[c0] = scale4(u1_0, n1_4[c0], inv1);
            o1_4[c1] = scale4(u1_1, n1_4[c1], inv1);
            o1_4[c2] = scale4(u1_2, n1_4[c2], inv1);
        }
        return;
    }
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float x0 = s0[c], x1 = s1[c], x2 = s2[c];
        float u = sub_part[row * width + c] + link_load(peer_r + c);
        if (extra_add) u += extra_add[row * width + c];
        const float y0 = m00 * x0 + m01 * x1 + m02 * x2 + ww0 * u;
        const float y1 = m10 * x0 + m11 * x1 + m12 * x2 + ww1 * u;
        const float y2 = m20 * x0 + m21 * x1 + m22 * x2 + ww2 * u;
        s0[c] = y0; s1[c] = y1; s2[c] = y2;
        const float u0 = a0 * y0 + a1 * y1 + a2 * y2;
        out0[row * width + c] = u0;
        sum0 = fmaf(u0, u0, sum0);
        if (dual) {
            const float u1 = b0 * y0 + b1 * y1 + b2 * y2;
            out1[row * width + c] = u1;
            sum1 = fmaf(u1, u1, sum1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) part_read_done(link, sum_n);
    const float inv0 = rsqrtf(nemo_block_sum_256(sum0, reduce0) / float(width) + eps);
    const float inv1 = dual ? rsqrtf(nemo_block_sum_256(sum1, reduce1) / float(width) + eps) : 0.0f;
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        out0[row * width + c] *= inv0 * norm0[c];
        if (dual) out1[row * width + c] *= inv1 * norm1[c];
    }
}

// PartLink-fused HC 3x3 mix + write (final layer / standalone write): 1 block per row.
__global__ void __launch_bounds__(256) nemo_hc_write_part_kernel(
    float* __restrict__ streams, size_t rows, size_t width,
    const float* __restrict__ mix, const float* __restrict__ w,
    const float* __restrict__ sub_part, PartRead link, const float* __restrict__ extra_add) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= rows) return;

    __shared__ uint32_t s_sum_n;
    if (threadIdx.x == 0) s_sum_n = part_wait(link);
    __syncthreads();
    const uint32_t sum_n = s_sum_n;
    const float* peer_r = link.inbox + size_t(sum_n & 1) * link.capacity + row * width;

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    float* s0 = streams + (row * 3 + 0) * width;
    float* s1 = streams + (row * 3 + 1) * width;
    float* s2 = streams + (row * 3 + 2) * width;

    if ((width & 3u) == 0u) {
        const size_t w4 = width >> 2;
        float4* s0_4 = reinterpret_cast<float4*>(s0);
        float4* s1_4 = reinterpret_cast<float4*>(s1);
        float4* s2_4 = reinterpret_cast<float4*>(s2);
        const float4* sub4 = reinterpret_cast<const float4*>(sub_part + row * width);
        const float4* ext4 = extra_add ? reinterpret_cast<const float4*>(extra_add + row * width) : nullptr;
        const bool peer_aligned8 = (uintptr_t(peer_r) & 7u) == 0u;
        for (size_t c = threadIdx.x; c < w4; c += blockDim.x) {
            const float4 x0 = s0_4[c], x1 = s1_4[c], x2 = s2_4[c], m = sub4[c];
            float4 t;
            if (peer_aligned8) {
                const uint64_t p0_bits = link_load64(peer_r + 4 * c);
                const uint64_t p1_bits = link_load64(peer_r + 4 * c + 2);
                float2 p0, p1;
                std::memcpy(&p0, &p0_bits, 8);
                std::memcpy(&p1, &p1_bits, 8);
                t = make_float4(p0.x, p0.y, p1.x, p1.y);
            } else {
                t = make_float4(link_load(peer_r + 4 * c), link_load(peer_r + 4 * c + 1),
                                link_load(peer_r + 4 * c + 2), link_load(peer_r + 4 * c + 3));
            }
            float4 u = make_float4(m.x + t.x, m.y + t.y, m.z + t.z, m.w + t.w);
            if (ext4) {
                const float4 e = ext4[c];
                u = make_float4(u.x + e.x, u.y + e.y, u.z + e.z, u.w + e.w);
            }
            s0_4[c] = {
                m00 * x0.x + m01 * x1.x + m02 * x2.x + w0 * u.x,
                m00 * x0.y + m01 * x1.y + m02 * x2.y + w0 * u.y,
                m00 * x0.z + m01 * x1.z + m02 * x2.z + w0 * u.z,
                m00 * x0.w + m01 * x1.w + m02 * x2.w + w0 * u.w,
            };
            s1_4[c] = {
                m10 * x0.x + m11 * x1.x + m12 * x2.x + w1 * u.x,
                m10 * x0.y + m11 * x1.y + m12 * x2.y + w1 * u.y,
                m10 * x0.z + m11 * x1.z + m12 * x2.z + w1 * u.z,
                m10 * x0.w + m11 * x1.w + m12 * x2.w + w1 * u.w,
            };
            s2_4[c] = {
                m20 * x0.x + m21 * x1.x + m22 * x2.x + w2 * u.x,
                m20 * x0.y + m21 * x1.y + m22 * x2.y + w2 * u.y,
                m20 * x0.z + m21 * x1.z + m22 * x2.z + w2 * u.z,
                m20 * x0.w + m21 * x1.w + m22 * x2.w + w2 * u.w,
            };
        }
    } else {
        for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
            const float x0 = s0[c], x1 = s1[c], x2 = s2[c];
            float u = sub_part[row * width + c] + link_load(peer_r + c);
            if (extra_add) u += extra_add[row * width + c];
            s0[c] = m00 * x0 + m01 * x1 + m02 * x2 + w0 * u;
            s1[c] = m10 * x0 + m11 * x1 + m12 * x2 + w1 * u;
            s2[c] = m20 * x0 + m21 * x1 + m22 * x2 + w2 * u;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) part_read_done(link, sum_n);
}

// PartLink-fused RMSNorm: consumes peer inbox directly (`u = part + peer`), releases slot, and outputs RMSNorm(u) * weight.
__global__ void __launch_bounds__(256) nemo_rms_norm_part_kernel(
    const float* __restrict__ part, PartRead link, const float* __restrict__ weight,
    size_t rows, size_t width, float eps, float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ uint32_t s_sum_n;
    __shared__ float reduce[8];
    if (threadIdx.x == 0) s_sum_n = part_wait(link);
    __syncthreads();
    const uint32_t sum_n = s_sum_n;
    const float* peer_r = link.inbox + size_t(sum_n & 1) * link.capacity + row * width;
    const float* part_r = part + row * width;
    float* out_r = out + row * width;

    float sum = 0.0f;
    if (width == 768u) {
        const size_t c0 = threadIdx.x, c1 = threadIdx.x + 256u, c2 = threadIdx.x + 512u;
        const float u0 = part_r[c0] + link_load(peer_r + c0);
        const float u1 = part_r[c1] + link_load(peer_r + c1);
        const float u2 = part_r[c2] + link_load(peer_r + c2);
        __syncthreads();
        if (threadIdx.x == 0) part_read_done(link, sum_n);
        sum = fmaf(u0, u0, fmaf(u1, u1, u2 * u2));
        const float inv = rsqrtf(nemo_block_sum_256(sum, reduce) * (1.0f / 768.0f) + eps);
        out_r[c0] = u0 * inv * weight[c0];
        out_r[c1] = u1 * inv * weight[c1];
        out_r[c2] = u2 * inv * weight[c2];
        return;
    }
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float u = part_r[c] + link_load(peer_r + c);
        out_r[c] = u;
        sum = fmaf(u, u, sum);
    }
    __syncthreads();
    if (threadIdx.x == 0) part_read_done(link, sum_n);
    const float inv = rsqrtf(nemo_block_sum_256(sum, reduce) / float(width) + eps);
    for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
        out_r[c] *= inv * weight[c];
    }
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
constexpr unsigned nemo_gdp_q_max = 6; // max u % 3 == 2 output rows in a 16-step chunk

// Fused single/few-token decode kernel (steps <= 8):
// Grid = (heads), Block = 256 threads (4 K-slices x 64 value cols -> 32 state floats/thread).
// Wave-shuffle L2 and RMSNorm reductions cut barriers from 52/step down to 10/step and halve VGPRs.
// When `beta == nullptr`, `alpha` holds packed [step, 4, heads] = [alpha, beta0, beta1, beta2].
struct NemoGdpBackups {
    float* state[8];
    float* conv[8];
    uint32_t count;
};

template<bool HAS_BACKUP>
__global__ void __launch_bounds__(256) nemo_gdp_decode_kernel(
    const float* qkv, float* conv_history, const float* conv_taps,
    const float* gate, const float* alpha, const float* beta,
    const float* dt_bias, const float* ssm_a, const float* ssm_norm,
    float* state, size_t heads, size_t steps,
    float decay_min, float l2_eps, float rms_eps, NemoGdpBackups backups, float* output) {
    SD_KERNEL_ACQUIRE;
    const size_t h = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned ks = tid >> 6;      // 0..3 (4 K-slices of 32 keys each)
    const unsigned col = tid & 63u;    // 0..63
    const unsigned wave = tid >> 5;    // 0..7
    const unsigned lane = tid & 31u;   // 0..31
    const unsigned key_base = ks * 32u;
    const size_t channels = heads * (nemo_gdp_d + nemo_gdp_r * (nemo_gdp_d + nemo_gdp_v));
    const size_t q_base = h * nemo_gdp_d;
    const size_t k_off = heads * nemo_gdp_d;
    const size_t v_off = heads * nemo_gdp_d * (1 + nemo_gdp_r);

    // Load 32 state floats per thread into registers (half the VGPR pressure of 128-thread version).
    float mem[32];
    float* h_state = state + h * nemo_gdp_d * nemo_gdp_v;
    #pragma unroll
    for (unsigned i = 0; i < 32; ++i) {
        mem[i] = h_state[(key_base + i) * nemo_gdp_v + col];
    }

    // Disjoint channel ownership:
    //   - tid = 0..127 owns q[h, tid] and k[r=0..2, h, tid]
    //   - tid = 0..63 (ks == 0) also owns v[r=0..2, h, col]
    const size_t ch_q = q_base + (tid & 127u);
    const size_t ch_k[3] = {
        k_off + (0 * heads + h) * nemo_gdp_d + (tid & 127u),
        k_off + (1 * heads + h) * nemo_gdp_d + (tid & 127u),
        k_off + (2 * heads + h) * nemo_gdp_d + (tid & 127u),
    };
    const size_t ch_v[3] = {
        v_off + (0 * heads + h) * nemo_gdp_v + col,
        v_off + (1 * heads + h) * nemo_gdp_v + col,
        v_off + (2 * heads + h) * nemo_gdp_v + col,
    };

    float wq[3], tq[4];
    float wk[3][3], tk[3][4];
    float wv[3][3], tv[3][4];
    if (tid < 128u) {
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
    }
    if (ks == 0u) {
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
    const float head_norm = (ks == 0u) ? ssm_norm[h * nemo_gdp_v + col] : 0.0f;

    __shared__ float sq[128], sk[3][128], sv[3][64];
    __shared__ float partial_col[4][64], corr_col[64];
    __shared__ float l2_w[4][4], rms_w[2];
    __shared__ float s_decay, s_beta[3];

    for (size_t step = 0; step < steps; ++step) {
        const float* row = qkv + step * channels;

        float cq = 0.0f;
        float ck[3] = {0.0f, 0.0f, 0.0f};
        if (tid < 128u) {
            const float xq = row[ch_q];
            cq = nemo_silu(wq[0] * tq[0] + wq[1] * tq[1] + wq[2] * tq[2] + xq * tq[3]);
            wq[0] = wq[1]; wq[1] = wq[2]; wq[2] = xq;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float xk = row[ch_k[r]];
                ck[r] = nemo_silu(wk[r][0] * tk[r][0] + wk[r][1] * tk[r][1] + wk[r][2] * tk[r][2] + xk * tk[r][3]);
                wk[r][0] = wk[r][1]; wk[r][1] = wk[r][2]; wk[r][2] = xk;
            }
            // Wave-shuffle L2 sums for q and k[0..2] across waves 0..3 simultaneously (1 barrier total!).
            float sq_w = cq * cq;
            float sk0_w = ck[0] * ck[0], sk1_w = ck[1] * ck[1], sk2_w = ck[2] * ck[2];
            #pragma unroll
            for (unsigned off = 16; off; off >>= 1) {
                sq_w += __shfl_xor(sq_w, off, 32);
                sk0_w += __shfl_xor(sk0_w, off, 32);
                sk1_w += __shfl_xor(sk1_w, off, 32);
                sk2_w += __shfl_xor(sk2_w, off, 32);
            }
            if (lane == 0u) {
                l2_w[0][wave] = sq_w;
                l2_w[1][wave] = sk0_w;
                l2_w[2][wave] = sk1_w;
                l2_w[3][wave] = sk2_w;
            }
        }
        if (ks == 0u) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float xv = row[ch_v[r]];
                sv[r][col] = nemo_silu(wv[r][0] * tv[r][0] + wv[r][1] * tv[r][1] + wv[r][2] * tv[r][2] + xv * tv[r][3]);
                wv[r][0] = wv[r][1]; wv[r][1] = wv[r][2]; wv[r][2] = xv;
            }
        }
        if (tid == 0u) {
            const float a_raw = beta ? alpha[step * heads + h] : alpha[(step * 4 + 0) * heads + h];
            float g = nemo_softplus(a_raw + head_dt) * head_a;
            if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
            s_decay = expf(g);
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float b_raw = beta ? beta[(step * 3 + r) * heads + h] : alpha[(step * 4 + 1 + r) * heads + h];
                s_beta[r] = nemo_sigmoid(b_raw);
            }
        }
        __syncthreads();

        if (tid < 128u) {
            const float q_ss = (l2_w[0][0] + l2_w[0][1]) + (l2_w[0][2] + l2_w[0][3]);
            sq[tid] = cq * (rsqrtf(q_ss + l2_eps) * (1.0f / sqrtf(float(nemo_gdp_d))));
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float k_ss = (l2_w[r + 1][0] + l2_w[r + 1][1]) + (l2_w[r + 1][2] + l2_w[r + 1][3]);
                sk[r][tid] = ck[r] * rsqrtf(k_ss + l2_eps);
            }
        }
        __syncthreads();

        // 3 Householder delta steps: r = 0 applies s_decay; r = 1, 2 apply 1.0
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float decay_r = (r == 0) ? s_decay : 1.0f;
            float pred = 0.0f;
            #pragma unroll
            for (unsigned i = 0; i < 32; ++i) {
                mem[i] *= decay_r;
                pred = fmaf(mem[i], sk[r][key_base + i], pred);
            }
            partial_col[ks][col] = pred;
            __syncthreads();
            if (ks == 0u) {
                const float total_pred = (partial_col[0][col] + partial_col[1][col]) +
                                         (partial_col[2][col] + partial_col[3][col]);
                corr_col[col] = (sv[r][col] - total_pred) * s_beta[r];
            }
            __syncthreads();
            const float corr = corr_col[col];
            #pragma unroll
            for (unsigned i = 0; i < 32; ++i) {
                mem[i] = fmaf(sk[r][key_base + i], corr, mem[i]);
            }
        }

        // State read on r = 2
        float out_part = 0.0f;
        #pragma unroll
        for (unsigned i = 0; i < 32; ++i) {
            out_part = fmaf(mem[i], sq[key_base + i], out_part);
        }
        partial_col[ks][col] = out_part;
        __syncthreads();

        // Output gate * silu(gate) BEFORE per-head RMSNorm(64, rms_eps) * ssm_norm[h*64+col]
        float gated = 0.0f;
        if (ks == 0u) {
            const float raw_out = (partial_col[0][col] + partial_col[1][col]) +
                                  (partial_col[2][col] + partial_col[3][col]);
            const size_t out_idx = (step * heads + h) * nemo_gdp_v + col;
            gated = raw_out * nemo_silu(gate[out_idx]);
            float ss = gated * gated;
            #pragma unroll
            for (unsigned off = 16; off; off >>= 1) ss += __shfl_xor(ss, off, 32);
            if (lane == 0u) rms_w[wave] = ss;
        }
        __syncthreads();
        if (ks == 0u) {
            const float inv = rsqrtf((rms_w[0] + rms_w[1]) * (1.0f / float(nemo_gdp_v)) + rms_eps);
            const size_t out_idx = (step * heads + h) * nemo_gdp_v + col;
            output[out_idx] = gated * inv * head_norm;
        }
        if constexpr (HAS_BACKUP) {
            if (step < size_t(backups.count)) {
                float* b_state = backups.state[step] + h * nemo_gdp_d * nemo_gdp_v;
                #pragma unroll
                for (unsigned i = 0; i < 32; ++i) {
                    b_state[(key_base + i) * nemo_gdp_v + col] = mem[i];
                }
                float* b_conv = backups.conv[step];
                if (tid < 128u) {
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) b_conv[j * channels + ch_q] = wq[j];
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        #pragma unroll
                        for (int j = 0; j < 3; ++j) b_conv[j * channels + ch_k[r]] = wk[r][j];
                    }
                }
                if (ks == 0u) {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        #pragma unroll
                        for (int j = 0; j < 3; ++j) b_conv[j * channels + ch_v[r]] = wv[r][j];
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write back updated state and conv_history.
    #pragma unroll
    for (unsigned i = 0; i < 32; ++i) {
        h_state[(key_base + i) * nemo_gdp_v + col] = mem[i];
    }
    if (tid < 128u) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) conv_history[j * channels + ch_q] = wq[j];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) conv_history[j * channels + ch_k[r]] = wk[r][j];
        }
    }
    if (ks == 0u) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) conv_history[j * channels + ch_v[r]] = wv[r][j];
        }
    }
}

// Single-launch batched restore of all GDP layer states + conv histories from a verify backup slot.
// `table` holds `layers * 4` device pointers: [dst_state, src_state, dst_conv, src_conv] per layer.
__global__ void __launch_bounds__(256) nemo_gdp_restore_all_kernel(
    const uint64_t* __restrict__ table, size_t layers, size_t state_float4s, size_t conv_float4s) {
    SD_KERNEL_ACQUIRE;
    const size_t blocks_per_layer = gridDim.x / layers;
    const size_t layer = blockIdx.x / blocks_per_layer;
    const size_t sub = blockIdx.x % blocks_per_layer;
    if (layer >= layers) return;
    const uint64_t* ent = table + layer * 4;
    float4* dst_st = reinterpret_cast<float4*>(ent[0]);
    const float4* src_st = reinterpret_cast<const float4*>(ent[1]);
    const size_t stride = blocks_per_layer * blockDim.x;
    for (size_t i = sub * blockDim.x + threadIdx.x; i < state_float4s; i += stride) {
        dst_st[i] = src_st[i];
    }
    float4* dst_cv = reinterpret_cast<float4*>(ent[2]);
    const float4* src_cv = reinterpret_cast<const float4*>(ent[3]);
    for (size_t i = sub * blockDim.x + threadIdx.x; i < conv_float4s; i += stride) {
        dst_cv[i] = src_cv[i];
    }
}

// ============================================================================
// 4b. TP-Sharded F32 Router (PartLink send + overlapped top-k route) & Q4 SoA Draft Head
// ============================================================================

// High-occupancy 2-row/block (4 waves/row = 16 waves/CU on 64 CUs) F32 router shard GEMV + PartLink send.
template<int V>
__global__ void __launch_bounds__(256) nemo_router_shard_send_kernel(
    const float* __restrict__ weights, size_t rows, size_t cols,
    const float* __restrict__ input, float* __restrict__ out_part, LinkTail tail) {
    SD_KERNEL_ACQUIRE;
    const unsigned wave = threadIdx.x >> 5;   // 0..7
    const unsigned lane = threadIdx.x & 31u;  // 0..31
    const unsigned r_sub = wave >> 2;         // 0 or 1 (2 rows per block)
    const unsigned k_wave = wave & 3u;        // 0..3 (4 waves split K per row)
    const unsigned k_tid = k_wave * 32u + lane; // 0..127
    const size_t row = size_t(blockIdx.x) * 2u + size_t(r_sub);
    const size_t units = cols >> 2;
    __shared__ float s_w[V][2][4];

    if (row < rows) {
        const float4* w4 = reinterpret_cast<const float4*>(weights + row * cols);
        float acc[V];
        #pragma unroll
        for (int v = 0; v < V; ++v) acc[v] = 0.0f;
        for (size_t u = size_t(k_tid); u < units; u += 128u) {
            const float4 w0 = w4[u];
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float4 a0 = reinterpret_cast<const float4*>(input + size_t(v) * cols)[u];
                acc[v] = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w0.z, a0.z, fmaf(w0.w, a0.w, acc[v]))));
            }
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            float sum = acc[v];
            #pragma unroll
            for (unsigned off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
            if (lane == 0u) s_w[v][r_sub][k_wave] = sum;
        }
    } else if (lane == 0u) {
        #pragma unroll
        for (int v = 0; v < V; ++v) s_w[v][r_sub][k_wave] = 0.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const size_t base_row = size_t(blockIdx.x) * 2u;
        const bool has1 = (base_row + 1u < rows);
        float* peer_base = link_tail_slot(tail);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float y0 = (s_w[v][0][0] + s_w[v][0][1]) + (s_w[v][0][2] + s_w[v][0][3]);
            const float y1 = (s_w[v][1][0] + s_w[v][1][1]) + (s_w[v][1][2] + s_w[v][1][3]);
            out_part[size_t(v) * rows + base_row] = y0;
            if (has1) out_part[size_t(v) * rows + base_row + 1u] = y1;
            float* peer_slot = peer_base + size_t(v) * rows + base_row;
            if (has1 && (uintptr_t(peer_slot) & 7u) == 0u) {
                const uint64_t packed = uint64_t(__float_as_uint(y0)) | (uint64_t(__float_as_uint(y1)) << 32);
                link_send64(peer_slot, packed);
            } else {
                link_send(peer_slot, y0);
                if (has1) link_send(peer_slot + 1, y1);
            }
        }
    }
    link_tail(tail);
}

__device__ __forceinline__ void nemo_route_take(float& value, int32_t& index, float cand_val, int32_t cand_idx) {
    if (cand_val > value || (cand_val == value && cand_idx < index)) {
        value = cand_val;
        index = cand_idx;
    }
}

__global__ void __launch_bounds__(256) nemo_route_part_kernel(
    const float* __restrict__ my_part, PartRead link, int part_idx,
    const float* __restrict__ bias, size_t rows, size_t share, size_t k,
    int gating, int normalize, float scale,
    int32_t* __restrict__ ids, float* __restrict__ weights) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const size_t experts = share * 2u;

    __shared__ uint32_t s_sum_n;
    __shared__ float scores[512], biased[512];
    __shared__ int32_t picked[64];
    __shared__ float picked_s[64];
    if (threadIdx.x == 0u) s_sum_n = part_wait(link);
    __syncthreads();
    const uint32_t sum_n = s_sum_n;
    const float* peer_r = link.inbox + size_t(sum_n & 1) * link.capacity + row * share;
    const float* my_r = my_part + row * share;
    const size_t my_off = part_idx ? share : 0u;
    const size_t peer_off = part_idx ? 0u : share;

    for (size_t e = threadIdx.x; e < share; e += blockDim.x) {
        const float x_m = my_r[e];
        const float x_p = link_load(peer_r + e);
        const float sm = (gating == 1) ? (1.0f / (1.0f + expf(-x_m))) : (gating == 2 ? sqrtf(x_m > 20.0f ? x_m : log1pf(expf(x_m))) : x_m);
        const float sp = (gating == 1) ? (1.0f / (1.0f + expf(-x_p))) : (gating == 2 ? sqrtf(x_p > 20.0f ? x_p : log1pf(expf(x_p))) : x_p);
        scores[my_off + e] = sm;
        scores[peer_off + e] = sp;
        biased[my_off + e] = sm + (bias ? bias[my_off + e] : 0.0f);
        biased[peer_off + e] = sp + (bias ? bias[peer_off + e] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x == 0u) part_read_done(link, sum_n);

    const unsigned wave = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    if (wave != 0u) return;

    constexpr int WAVE_PICKS = 16;
    float b[WAVE_PICKS];
    #pragma unroll
    for (int m = 0; m < WAVE_PICKS; ++m) {
        const size_t e = size_t(lane) + 32u * size_t(m);
        b[m] = e < experts ? biased[e] : -INFINITY;
    }
    for (size_t slot = 0; slot < k; ++slot) {
        float value = -INFINITY;
        int32_t index = -1;
        #pragma unroll
        for (int m = 0; m < WAVE_PICKS; ++m) {
            const int32_t cand = int32_t(lane + 32 * m);
            if (b[m] > value || (b[m] == value && cand < index)) {
                value = b[m];
                index = cand;
            }
        }
        #pragma unroll
        for (unsigned off = 16; off; off >>= 1) {
            const float ov = __shfl_xor(value, off, 32);
            const int32_t oi = __shfl_xor(index, off, 32);
            nemo_route_take(value, index, ov, oi);
        }
        #pragma unroll
        for (int m = 0; m < WAVE_PICKS; ++m) {
            if (index == int32_t(lane + 32 * m)) b[m] = -INFINITY;
        }
        if (lane == 0u) {
            picked[slot] = index;
            picked_s[slot] = scores[index];
        }
    }
    float sum = 0.0f;
    if (lane == 0u) {
        for (size_t slot = 0; slot < k; ++slot) sum += picked_s[slot];
    }
    sum = __shfl(sum, 0, 32);
    const float inv = (normalize && k > 1) ? (scale / (sum + 1e-20f)) : scale;
    int32_t* out_ids = ids + row * k;
    float* out_w = weights + row * k;
    for (size_t slot = lane; slot < k; slot += 32u) {
        out_ids[slot] = picked[slot];
        out_w[slot] = picked_s[slot] * inv;
    }
}

// 16-row SoA Q4_0 shadow matrix (576 B per 16x64 unit: 64 B FP16 scale pairs + 512 B biased-8 nibbles).
// Used exclusively for MTP speculative drafting (`lm_head`), verified losslessly by the full Q8_0 trunk.
constexpr size_t NEMO_Q4_SOA_UNIT_BYTES = 576u;
constexpr size_t NEMO_Q8_SOA_UNIT_BYTES = 1088u;

__global__ void __launch_bounds__(32) nemo_q8_soa_to_q4_soa_kernel(
    const uint8_t* __restrict__ q8_soa, uint8_t* __restrict__ q4_soa, size_t total_units) {
    const size_t unit_idx = size_t(blockIdx.x);
    if (unit_idx >= total_units) return;
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;

    const uint8_t* src = q8_soa + unit_idx * NEMO_Q8_SOA_UNIT_BYTES;
    uint8_t* dst = q4_soa + unit_idx * NEMO_Q4_SOA_UNIT_BYTES;

    const uint32_t dp = *reinterpret_cast<const uint32_t*>(src + size_t(r) * 4);
    const uint16_t d8_bits = uint16_t(half ? (dp >> 16) : (dp & 0xffffu));
    const float d8 = __half2float(__ushort_as_half(d8_bits));

    const uint4 q0 = *reinterpret_cast<const uint4*>(src + 64 + size_t(lane) * 16);
    const uint4 q1 = *reinterpret_cast<const uint4*>(src + 576 + size_t(lane) * 16);
    uint8_t w0[16], w1[16];
    std::memcpy(w0, &q0, 16);
    std::memcpy(w1, &q1, 16);

    int amax = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int a0 = abs(int(int8_t(w0[i])));
        const int a1 = abs(int(int8_t(w1[i])));
        amax = max(amax, max(a0, a1));
    }
    const float d4 = d8 * (float(amax) * (1.0f / 7.0f));
    const float inv = (amax > 0) ? (7.0f / float(amax)) : 0.0f;

    uint8_t packed[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int lo = int(rintf(float(int8_t(w0[i])) * inv));
        int hi = int(rintf(float(int8_t(w1[i])) * inv));
        lo = max(-8, min(7, lo)) + 8;
        hi = max(-8, min(7, hi)) + 8;
        packed[i] = uint8_t((lo & 0xF) | ((hi & 0xF) << 4));
    }
    uint4 out_nib;
    std::memcpy(&out_nib, packed, 16);
    *reinterpret_cast<uint4*>(dst + 64 + size_t(lane) * 16) = out_nib;

    const uint32_t d4_this = uint32_t(__half_as_ushort(float_to_half_sat(d4)));
    const uint32_t d4_other = __shfl_xor(d4_this, 16, 32);
    if (half == 0u) {
        reinterpret_cast<uint32_t*>(dst)[r] = d4_this | (d4_other << 16);
    }
}

__global__ void __launch_bounds__(128) nemo_q4_soa_gemv1_kernel(
    const uint8_t* __restrict__ q4_soa, uint32_t total_tiles, size_t units,
    const float* __restrict__ input, float* __restrict__ output) {
    SD_KERNEL_ACQUIRE;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const size_t groups = units * 2u;
    extern __shared__ __align__(16) uint32_t lds[];
    uint32_t* s_xq = lds;
    float* s_xd = reinterpret_cast<float*>(s_xq + groups * 8u);
    int32_t* s_xsum = reinterpret_cast<int32_t*>(s_xd + groups);

    for (size_t g = threadIdx.x; g < groups; g += blockDim.x) {
        const float* src = input + g * 32u;
        float4 v[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = *reinterpret_cast<const float4*>(src + 4 * i);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        }
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t words[8];
        int32_t gsum = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int b0 = int(rintf(v[i].x * inv));
            const int b1 = int(rintf(v[i].y * inv));
            const int b2 = int(rintf(v[i].z * inv));
            const int b3 = int(rintf(v[i].w * inv));
            gsum += b0 + b1 + b2 + b3;
            words[i] = uint32_t(b0 & 255) | (uint32_t(b1 & 255) << 8) | (uint32_t(b2 & 255) << 16) | (uint32_t(b3 & 255) << 24);
        }
        uint4* dst = reinterpret_cast<uint4*>(s_xq + g * 8u);
        dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
        dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
        s_xd[g] = amax * (1.0f / 127.0f);
        s_xsum[g] = gsum;
    }
    __syncthreads();

    const unsigned wave = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const uint32_t tile = blockIdx.x * 4u + wave;
    if (tile >= total_tiles) return;

    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const size_t row = size_t(tile) * 16u + size_t(r);
    const uint8_t* tb = q4_soa + (size_t(tile) * units) * NEMO_Q4_SOA_UNIT_BYTES;
    float acc = 0.0f;
    for (size_t u = 0; u < units; ++u) {
        const uint8_t* utb = tb + u * NEMO_Q4_SOA_UNIT_BYTES;
        const uint32_t dp = *reinterpret_cast<const uint32_t*>(utb + size_t(r) * 4u);
        const uint4 nib = *reinterpret_cast<const uint4*>(utb + 64u + size_t(lane) * 16u);
        const float dw = __half2float(__ushort_as_half(uint16_t(half ? (dp >> 16) : (dp & 0xffffu))));
        const size_t g = 2u * u + size_t(half);
        const uint4* xp = reinterpret_cast<const uint4*>(s_xq + g * 8u);
        const uint4 x0 = xp[0];
        const uint4 x1 = xp[1];
        int dot = __builtin_amdgcn_sudot4(false, int(nib.x & 0x0F0F0F0Fu), true, int(x0.x), 0, false);
        dot = __builtin_amdgcn_sudot4(false, int(nib.y & 0x0F0F0F0Fu), true, int(x0.y), dot, false);
        dot = __builtin_amdgcn_sudot4(false, int(nib.z & 0x0F0F0F0Fu), true, int(x0.z), dot, false);
        dot = __builtin_amdgcn_sudot4(false, int(nib.w & 0x0F0F0F0Fu), true, int(x0.w), dot, false);
        dot = __builtin_amdgcn_sudot4(false, int((nib.x >> 4) & 0x0F0F0F0Fu), true, int(x1.x), dot, false);
        dot = __builtin_amdgcn_sudot4(false, int((nib.y >> 4) & 0x0F0F0F0Fu), true, int(x1.y), dot, false);
        dot = __builtin_amdgcn_sudot4(false, int((nib.z >> 4) & 0x0F0F0F0Fu), true, int(x1.z), dot, false);
        dot = __builtin_amdgcn_sudot4(false, int((nib.w >> 4) & 0x0F0F0F0Fu), true, int(x1.w), dot, false);
        acc = fmaf(dw * s_xd[g], float(dot - 8 * s_xsum[g]), acc);
    }
    const float total = acc + __shfl_xor(acc, 16, 32);
    if (half == 0u) output[row] = total;
#else
    (void)q4_soa; (void)total_tiles; (void)units; (void)input; (void)output;
#endif
}

// Prefill conv1d(kernel=4) + SiLU in place over channels (16,896).
// 2D-parallel over (channels, step_tiles) using the unused scratch buffer to stash 3-step tile halos
// so all tiles compute independently with 0-ULP bit-exact parity and 0 extra VRAM.
constexpr size_t nemo_gdp_conv_tile = 64;

__global__ void __launch_bounds__(256) nemo_gdp_conv_save_halo_kernel(
    const float* __restrict__ qkv, const float* __restrict__ history,
    float* __restrict__ halo, size_t channels, size_t steps, size_t tiles) {
    SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tile = blockIdx.y;
    if (c >= channels || tile > tiles) return;
    // tile 0..tiles-1: 3-step prefix immediately before tile * STEP_TILE;
    // tile == tiles: last 3 raw input steps (written into conv_history after conv completes).
    const size_t base = (tile == tiles) ? steps : (tile * nemo_gdp_conv_tile);
    float* dst = halo + tile * 3 * channels;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const ptrdiff_t s = ptrdiff_t(base) - 3 + j;
        dst[size_t(j) * channels + c] = (s < 0)
            ? history[size_t(s + 3) * channels + c]
            : qkv[size_t(s) * channels + c];
    }
}

__global__ void __launch_bounds__(256) nemo_gdp_conv_prefill_2d_kernel(
    float* __restrict__ qkv, float* __restrict__ history, const float* __restrict__ taps,
    const float* __restrict__ halo, size_t channels, size_t steps, size_t tiles) {
    SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tile = blockIdx.y;
    if (c >= channels || tile >= tiles) return;
    const float* h_in = halo + tile * 3 * channels;
    float w0 = h_in[0 * channels + c];
    float w1 = h_in[1 * channels + c];
    float w2 = h_in[2 * channels + c];
    const float4 tv = *reinterpret_cast<const float4*>(taps + c * 4);
    const size_t s0 = tile * nemo_gdp_conv_tile;
    const size_t s1 = min(steps, s0 + nemo_gdp_conv_tile);
    for (size_t s = s0; s < s1; ++s) {
        const float x = qkv[s * channels + c];
        const float sum = w0 * tv.x + w1 * tv.y + w2 * tv.z + x * tv.w;
        w0 = w1; w1 = w2; w2 = x;
        qkv[s * channels + c] = nemo_silu(sum);
    }
    if (tile == tiles - 1) {
        const float* h_end = halo + tiles * 3 * channels;
        history[0 * channels + c] = h_end[0 * channels + c];
        history[1 * channels + c] = h_end[1 * channels + c];
        history[2 * channels + c] = h_end[2 * channels + c];
    }
}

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
// Packs only the <= 6 output rows (u % 3 == 2) for Q, B, and g_out (cuts scratch size 26% vs full 16 rows).
struct NemoGdpLayout {
    size_t chunks;
    size_t k_off, q_off, u_off, w_off, b_off, g_off, e_off, ge_off, total;
    __host__ __device__ NemoGdpLayout(size_t heads, size_t steps) {
        const size_t n_virt = steps * nemo_gdp_r;
        chunks = (n_virt + nemo_gdp_ct - 1) / nemo_gdp_ct;
        const size_t ch = chunks * heads;
        k_off = 0;
        q_off = k_off + ch * nemo_gdp_ct * nemo_gdp_d;
        u_off = q_off + ch * nemo_gdp_q_max * nemo_gdp_d;
        w_off = u_off + ch * nemo_gdp_ct * nemo_gdp_v;
        b_off = w_off + ch * nemo_gdp_ct * nemo_gdp_ct;
        g_off = b_off + ch * nemo_gdp_q_max * nemo_gdp_ct;
        e_off = g_off + ch * nemo_gdp_q_max;
        ge_off = e_off + ch * nemo_gdp_ct;
        total = ge_off + ch * 2;
    }
};

// Scalar F32 fallback chunk_prep (CUDA / non-RDNA4) for CT = 16 with packed 6-row Q.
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
    const unsigned wave = tid / 32, lane = tid % 32;
    const unsigned q_first = (2u + 3u - unsigned((chunk * 16) % 3)) % 3u;

    __shared__ float sk[16][132], sq[6][132], sv[16][68];
    __shared__ float sf[16], sb[16], sg[16], se[16];
    __shared__ float sL[16][17], sW[16][17], sB[6][17];

    float* k_out = scratch + lay.k_off + ch_idx * 16 * 128;
    float* q_out = scratch + lay.q_off + ch_idx * 6 * 128;

    for (unsigned s = wave; s < 16; s += 8) {
        const size_t u = chunk * 16 + s;
        float kv[4] = {0, 0, 0, 0};
        if (u < n_virt) {
            const size_t tok = u / 3, r = u % 3;
            const float* row = qkv + tok * channels + k_base_ch + (r * heads + h) * nemo_gdp_d;
            #pragma unroll
            for (int m = 0; m < 4; ++m) kv[m] = row[lane + 32 * m];
        }
        float k_ss = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
        for (unsigned off = 16; off; off /= 2) k_ss += __shfl_xor(k_ss, off, 32);
        const float k_inv = (u < n_virt) ? rsqrtf(k_ss + l2_eps) : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float val = kv[m] * k_inv;
            sk[s][lane + 32 * m] = val;
            k_out[s * 128 + lane + 32 * m] = val;
        }
    }

    if (wave < 6u) {
        const unsigned qi = wave;
        const unsigned s = q_first + 3 * qi;
        const size_t u = chunk * 16 + s;
        const bool valid = (s < 16) && (u < n_virt);
        float qv[4] = {0, 0, 0, 0};
        if (valid) {
            const size_t tok = u / 3;
            const float* row = qkv + tok * channels + h * nemo_gdp_d;
            #pragma unroll
            for (int m = 0; m < 4; ++m) qv[m] = row[lane + 32 * m];
        }
        float q_ss = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3];
        for (unsigned off = 16; off; off /= 2) q_ss += __shfl_xor(q_ss, off, 32);
        const float q_inv = valid ? (rsqrtf(q_ss + l2_eps) * (1.0f / sqrtf(float(nemo_gdp_d)))) : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float val = qv[m] * q_inv;
            sq[qi][lane + 32 * m] = val;
            q_out[qi * 128 + lane + 32 * m] = val;
        }
    }

    for (unsigned i = tid; i < 16 * 64; i += 256) {
        const unsigned s = i >> 6, c = i & 63u;
        const size_t u = chunk * 16 + s;
        if (u < n_virt) {
            const size_t tok = u / 3, r = u % 3;
            sv[s][c] = qkv[tok * channels + v_base_ch + (r * heads + h) * nemo_gdp_v + c];
        } else {
            sv[s][c] = 0.0f;
        }
    }

    if (tid < 16u) {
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

    if (tid == 0u) {
        double g = 1.0;
        for (int t = 0; t < 16; ++t) {
            g *= double(sf[t]);
            sg[t] = float(g);
        }
        for (unsigned qi = 0; qi < 6; ++qi) {
            const unsigned s = q_first + 3 * qi;
            scratch[lay.g_off + ch_idx * 6 + qi] = (s < 16) ? sg[s] : 0.0f;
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

    const unsigned t = tid >> 4, s = tid & 15u;
    if (s < t) {
        double r_ts = 1.0;
        for (unsigned j = s + 1; j <= t; ++j) r_ts *= double(sf[j]);
        float gk = 0.0f;
        #pragma unroll 8
        for (unsigned d = 0; d < 128; ++d) gk = fmaf(sk[s][d], sk[t][d], gk);
        sL[t][s] = sb[t] * float(r_ts) * gk;
    } else {
        sL[t][s] = 0.0f;
    }
    if (tid < 6 * 16) {
        const unsigned qi = tid >> 4, sc = tid & 15u;
        const unsigned tr = q_first + 3 * qi;
        float val = 0.0f;
        if (tr < 16 && sc <= tr) {
            double r_ts = 1.0;
            for (unsigned j = sc + 1; j <= tr; ++j) r_ts *= double(sf[j]);
            float gq = 0.0f;
            #pragma unroll 8
            for (unsigned d = 0; d < 128; ++d) gq = fmaf(sk[sc][d], sq[qi][d], gq);
            val = float(r_ts) * gq;
        }
        sB[qi][sc] = val;
        scratch[lay.b_off + ch_idx * 6 * 16 + tid] = val;
    }
    __syncthreads();

    if (tid < 64u) {
        const unsigned c = tid;
        float u_col[16];
        for (unsigned row = 0; row < 16; ++row) {
            float val = sb[row] * sv[row][c];
            for (unsigned m = 0; m < row; ++m) val -= sL[row][m] * u_col[m];
            u_col[row] = val;
            scratch[lay.u_off + ch_idx * 16 * 64 + row * 64 + c] = val;
        }
    } else if (tid < 80u) {
        const unsigned col = tid - 64u;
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
}

#if defined(__HIPCC__)
// RDNA4 8-wave WMMA chunk_prep for CT = 16: splits K=128 across 4 waves for K@K^T + 4 waves for Q@K^T
// (only 6 WMMAs/wave, 100% 8-wave utilization!) while keeping fast 16-row triangular solves!
__global__ void __launch_bounds__(256) nemo_gdp_chunk_prep_wmma_rdna4_kernel(
    const float* __restrict__ qkv, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    size_t heads, size_t steps, float decay_min, float l2_eps, float* __restrict__ scratch) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    SD_KERNEL_ACQUIRE;
    const NemoGdpLayout lay(heads, steps);
    const size_t chunk = blockIdx.x, h = blockIdx.y;
    const size_t ch_idx = chunk * heads + h;
    const size_t n_virt = steps * nemo_gdp_r;
    const size_t channels = heads * (nemo_gdp_d + nemo_gdp_r * (nemo_gdp_d + nemo_gdp_v));
    const size_t k_base_ch = heads * nemo_gdp_d;
    const size_t v_base_ch = heads * nemo_gdp_d * (1 + nemo_gdp_r);
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5, lane = tid & 31u;
    const unsigned half = lane >> 4, idx = lane & 15u;
    const unsigned q_first = (2u + 3u - unsigned((chunk * 16) % 3)) % 3u;

    constexpr unsigned LD = 136;
    __shared__ union {
        struct {
            __align__(16) _Float16 sk_hi[16][LD];
            __align__(16) _Float16 sk_lo[16][LD];
            __align__(16) _Float16 sq_hi[16][LD];
            __align__(16) _Float16 sq_lo[16][LD];
        } g; // 17,408 B
        struct {
            float sv[16][68];
            float sW[16][17];
        } solve; // 5,440 B
    } u;
    __shared__ float sPart[8][16][17]; // 8,704 B (waves 0..3 = K@K^T, waves 4..7 = Q@K^T)
    __shared__ float sL[16][17];
    __shared__ float sf[16], sb[16], sg[16], se[16];

    float* k_out = scratch + lay.k_off + ch_idx * 16 * 128;
    float* q_out = scratch + lay.q_off + ch_idx * 6 * 128;

    for (unsigned s = wave; s < 16; s += 8) {
        const size_t uv = chunk * 16 + s;
        float kv[4] = {0, 0, 0, 0};
        if (uv < n_virt) {
            const size_t tok = uv / 3, r = uv % 3;
            const float* row = qkv + tok * channels + k_base_ch + (r * heads + h) * nemo_gdp_d;
            #pragma unroll
            for (int m = 0; m < 4; ++m) kv[m] = row[lane + 32 * m];
        }
        float k_ss = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
        for (unsigned off = 16; off; off /= 2) k_ss += __shfl_xor(k_ss, off, 32);
        const float k_inv = (uv < n_virt) ? rsqrtf(k_ss + l2_eps) : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned d = lane + 32 * m;
            const float val = kv[m] * k_inv;
            k_out[s * 128 + d] = val;
            const _Float16 hi = _Float16(val);
            u.g.sk_hi[s][d] = hi;
            u.g.sk_lo[s][d] = _Float16(val - float(hi));
        }
    }

    for (unsigned qi = wave; qi < 16; qi += 8) {
        const unsigned s = q_first + 3 * qi;
        const size_t uv = chunk * 16 + s;
        const bool valid = (qi < 6u) && (s < 16u) && (uv < n_virt);
        float qv[4] = {0, 0, 0, 0};
        if (valid) {
            const size_t tok = uv / 3;
            const float* row = qkv + tok * channels + h * nemo_gdp_d;
            #pragma unroll
            for (int m = 0; m < 4; ++m) qv[m] = row[lane + 32 * m];
        }
        float q_ss = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3];
        for (unsigned off = 16; off; off /= 2) q_ss += __shfl_xor(q_ss, off, 32);
        const float q_inv = valid ? (rsqrtf(q_ss + l2_eps) * (1.0f / sqrtf(float(nemo_gdp_d)))) : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned d = lane + 32 * m;
            const float val = qv[m] * q_inv;
            if (qi < 6u) q_out[qi * 128 + d] = val;
            const _Float16 hi = _Float16(val);
            u.g.sq_hi[qi][d] = hi;
            u.g.sq_lo[qi][d] = _Float16(val - float(hi));
        }
    }

    if (tid < 16u) {
        const size_t uv = chunk * 16 + tid;
        float f = 1.0f, b = 0.0f;
        if (uv < n_virt) {
            const size_t tok = uv / 3, r = uv % 3;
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

    // All 8 waves run 6 WMMAs each in parallel: waves 0..3 => K@K^T, waves 4..7 => Q_out@K^T!
    {
        const bool is_q = (wave >= 4u);
        const unsigned k_slice = (wave & 3u) * 32u;
        nemo_float8 acc = {};
        #pragma unroll
        for (unsigned kt = 0; kt < 2; ++kt) {
            const unsigned kcol = k_slice + kt * 16u + half * 8u;
            const nemo_half8 a_hi = *reinterpret_cast<const nemo_half8*>(is_q ? &u.g.sq_hi[idx][kcol] : &u.g.sk_hi[idx][kcol]);
            const nemo_half8 a_lo = *reinterpret_cast<const nemo_half8*>(is_q ? &u.g.sq_lo[idx][kcol] : &u.g.sk_lo[idx][kcol]);
            const nemo_half8 b_hi = *reinterpret_cast<const nemo_half8*>(&u.g.sk_hi[idx][kcol]);
            const nemo_half8 b_lo = *reinterpret_cast<const nemo_half8*>(&u.g.sk_lo[idx][kcol]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_hi, b_hi, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_hi, b_lo, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_lo, b_hi, acc);
        }
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) sPart[wave][half * 8 + i][idx] = acc[i];
    }
    __syncthreads();

    if (tid == 0u) {
        double g = 1.0;
        for (int t = 0; t < 16; ++t) {
            g *= double(sf[t]);
            sg[t] = float(g);
        }
        for (unsigned qi = 0; qi < 6; ++qi) {
            const unsigned s = q_first + 3 * qi;
            scratch[lay.g_off + ch_idx * 6 + qi] = (s < 16) ? sg[s] : 0.0f;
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

    // Reduce 4 waves for sL[16][16] and sB[6][16], and load V[16][64] into u.solve.sv in parallel!
    const unsigned t = tid >> 4, s = tid & 15u;
    if (s < t) {
        double r_ts = 1.0;
        for (unsigned j = s + 1; j <= t; ++j) r_ts *= double(sf[j]);
        const float gk = (sPart[0][t][s] + sPart[1][t][s]) + (sPart[2][t][s] + sPart[3][t][s]);
        sL[t][s] = sb[t] * float(r_ts) * gk;
    } else {
        sL[t][s] = 0.0f;
    }
    if (tid < 6u * 16u) {
        const unsigned qi = tid >> 4, sc = tid & 15u;
        const unsigned tr = q_first + 3 * qi;
        float val = 0.0f;
        if (tr < 16 && sc <= tr) {
            double r_ts = 1.0;
            for (unsigned j = sc + 1; j <= tr; ++j) r_ts *= double(sf[j]);
            const float gq = (sPart[4][qi][sc] + sPart[5][qi][sc]) + (sPart[6][qi][sc] + sPart[7][qi][sc]);
            val = float(r_ts) * gq;
        }
        scratch[lay.b_off + ch_idx * 6 * 16 + tid] = val;
    }
    for (unsigned i = tid; i < 16 * 64; i += 256) {
        const unsigned sr = i >> 6, c = i & 63u;
        const size_t uv = chunk * 16 + sr;
        if (uv < n_virt) {
            const size_t tok = uv / 3, r = uv % 3;
            u.solve.sv[sr][c] = qkv[tok * channels + v_base_ch + (r * heads + h) * nemo_gdp_v + c];
        } else {
            u.solve.sv[sr][c] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < 64u) {
        const unsigned c = tid;
        float u_col[16];
        for (unsigned row = 0; row < 16; ++row) {
            float val = sb[row] * u.solve.sv[row][c];
            for (unsigned m = 0; m < row; ++m) val -= sL[row][m] * u_col[m];
            u_col[row] = val;
            scratch[lay.u_off + ch_idx * 16 * 64 + row * 64 + c] = val;
        }
    } else if (tid < 80u) {
        const unsigned col = tid - 64u;
        for (unsigned row = 0; row < 16; ++row) {
            if (row < col) {
                u.solve.sW[row][col] = 0.0f;
            } else if (row == col) {
                u.solve.sW[row][col] = sb[row] * sg[row];
            } else {
                float acc = 0.0f;
                for (unsigned m = col; m < row; ++m) acc = fmaf(sL[row][m], u.solve.sW[m][col], acc);
                u.solve.sW[row][col] = -acc;
            }
        }
    }
    __syncthreads();
    scratch[lay.w_off + ch_idx * 256 + tid] = u.solve.sW[t][s];
#else
    (void)qkv; (void)alpha; (void)beta; (void)dt_bias; (void)ssm_a;
    (void)heads; (void)steps; (void)decay_min; (void)l2_eps; (void)scratch;
#endif
}

// RDNA4 8-wave WMMA chunked GDP scan for CT = 16 (grid = (heads, 4 col_tiles of 16), Block = 256).
// 8 waves x 16 K-rows = 128 K-rows (only 1 tile of S per wave => 2x lower VGPRs & 2x latency hiding!),
// packs <= 6 Q rows, prefetches U, uses 128-bit ds_load_b128 from sK_T, and keeps full 3-term FP16 (~1e-6) precision!
__global__ void __launch_bounds__(256) nemo_gdp_chunk_scan_wmma_rdna4_kernel(
    const float* __restrict__ scratch, float* __restrict__ state,
    size_t heads, size_t steps, float* __restrict__ raw_out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    SD_KERNEL_ACQUIRE;
    const NemoGdpLayout lay(heads, steps);
    const size_t h = blockIdx.x;
    const unsigned col_tile = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;   // 0..7 (16 key rows per wave = 1 WMMA tile!)
    const unsigned lane = tid & 31u;
    const unsigned half = lane >> 4;
    const unsigned idx = lane & 15u;
    const unsigned col = col_tile * 16 + idx;
    const size_t n_virt = steps * nemo_gdp_r;

    nemo_float8 S;
    float* h_state = state + h * nemo_gdp_d * nemo_gdp_v;
    const unsigned k0 = wave * 16u + half * 8u;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        S[i] = h_state[(k0 + i) * nemo_gdp_v + col];
    }

    constexpr unsigned LD = 136;
    __shared__ __align__(16) _Float16 sK_hi[16][LD];    // 4,352 B
    __shared__ __align__(16) _Float16 sK_lo[16][LD];    // 4,352 B
    __shared__ __align__(16) _Float16 sK_T_hi[128][24]; // 6,144 B
    __shared__ __align__(16) _Float16 sK_T_lo[128][24]; // 6,144 B
    __shared__ __align__(16) _Float16 sQ_hi[16][LD];    // 4,352 B
    __shared__ __align__(16) _Float16 sQ_lo[16][LD];    // 4,352 B
    __shared__ float sPartP[8][16][17];                 // 8,704 B
    __shared__ float sPartQ[8][16][17];                 // 8,704 B
    __shared__ float sP[16][17], sW[16][17], sC[16][17];
    __shared__ float sB[6][17];
    __shared__ __align__(16) _Float16 sC_hi[16][24];
    __shared__ __align__(16) _Float16 sC_lo[16][24];
    __shared__ float sg_out[6], se[16], s_ghi, s_glo;

    typedef _Float16 half4 __attribute__((ext_vector_type(4)));
    for (unsigned i = tid; i < 10 * 32; i += 256) {
        const unsigned r = 6 + (i >> 5), d4 = (i & 31u) * 4;
        *reinterpret_cast<half4*>(&sQ_hi[r][d4]) = half4{};
        *reinterpret_cast<half4*>(&sQ_lo[r][d4]) = half4{};
    }

    for (size_t chunk = 0; chunk < lay.chunks; ++chunk) {
        const size_t ch_idx = chunk * heads + h;
        const unsigned q_first = (2u + 3u - unsigned((chunk * 16) % 3)) % 3u;
        const float4* k_in4 = reinterpret_cast<const float4*>(scratch + lay.k_off + ch_idx * 16 * 128);
        const float4* q_in4 = reinterpret_cast<const float4*>(scratch + lay.q_off + ch_idx * 6 * 128);
        const float* u_in = scratch + lay.u_off + ch_idx * 16 * 64;
        const float* w_in = scratch + lay.w_off + ch_idx * 256;
        const float* b_in = scratch + lay.b_off + ch_idx * 6 * 16;

        // Prefetch this thread's single U value (256 threads = 16 x 16 = 1 elem/thread!) across WMMA!
        const float u_reg = u_in[(tid >> 4) * 64 + col_tile * 16 + (tid & 15u)];

        #pragma unroll 1
        for (unsigned i = tid; i < 512; i += 256) {
            const unsigned s = i >> 5, d4 = (i & 31u) * 4;
            const float4 kv = k_in4[i];
            const half4 kh = {_Float16(kv.x), _Float16(kv.y), _Float16(kv.z), _Float16(kv.w)};
            const half4 kl = {
                _Float16(kv.x - float(kh[0])), _Float16(kv.y - float(kh[1])),
                _Float16(kv.z - float(kh[2])), _Float16(kv.w - float(kh[3]))
            };
            *reinterpret_cast<half4*>(&sK_hi[s][d4]) = kh;
            *reinterpret_cast<half4*>(&sK_lo[s][d4]) = kl;
            sK_T_hi[d4 + 0][s] = kh[0]; sK_T_hi[d4 + 1][s] = kh[1];
            sK_T_hi[d4 + 2][s] = kh[2]; sK_T_hi[d4 + 3][s] = kh[3];
            sK_T_lo[d4 + 0][s] = kl[0]; sK_T_lo[d4 + 1][s] = kl[1];
            sK_T_lo[d4 + 2][s] = kl[2]; sK_T_lo[d4 + 3][s] = kl[3];
        }
        if (tid < 6u * 32u) {
            const unsigned r = tid >> 5, d4 = (tid & 31u) * 4;
            const float4 qv = q_in4[tid];
            const half4 qh = {_Float16(qv.x), _Float16(qv.y), _Float16(qv.z), _Float16(qv.w)};
            const half4 ql = {
                _Float16(qv.x - float(qh[0])), _Float16(qv.y - float(qh[1])),
                _Float16(qv.z - float(qh[2])), _Float16(qv.w - float(qh[3]))
            };
            *reinterpret_cast<half4*>(&sQ_hi[r][d4]) = qh;
            *reinterpret_cast<half4*>(&sQ_lo[r][d4]) = ql;
        }
        sW[tid >> 4][tid & 15u] = w_in[tid];
        if (tid < 6u * 16u) sB[tid >> 4][tid & 15u] = b_in[tid];
        if (tid < 16u) se[tid] = scratch[lay.e_off + ch_idx * 16 + tid];
        if (tid < 6u) sg_out[tid] = scratch[lay.g_off + ch_idx * 6 + tid];
        if (tid == 0u) {
            s_ghi = scratch[lay.ge_off + ch_idx * 2 + 0];
            s_glo = scratch[lay.ge_off + ch_idx * 2 + 1];
        }

        nemo_half8 s_hi, s_lo;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const _Float16 hi = _Float16(S[i]);
            s_hi[i] = hi;
            s_lo[i] = _Float16(S[i] - float(hi));
        }
        __syncthreads();

        const unsigned kcol = wave * 16u + half * 8u;
        const nemo_half8 ka_hi = *reinterpret_cast<const nemo_half8*>(&sK_hi[idx][kcol]);
        const nemo_half8 ka_lo = *reinterpret_cast<const nemo_half8*>(&sK_lo[idx][kcol]);
        nemo_float8 p_acc = {};
        p_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka_hi, s_hi, p_acc);
        p_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka_hi, s_lo, p_acc);
        p_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka_lo, s_hi, p_acc);

        const nemo_half8 qa_hi = *reinterpret_cast<const nemo_half8*>(&sQ_hi[idx][kcol]);
        const nemo_half8 qa_lo = *reinterpret_cast<const nemo_half8*>(&sQ_lo[idx][kcol]);
        nemo_float8 q_acc = {};
        q_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa_hi, s_hi, q_acc);
        q_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa_hi, s_lo, q_acc);
        q_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa_lo, s_hi, q_acc);

        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            sPartP[wave][half * 8 + i][idx] = p_acc[i];
            sPartQ[wave][half * 8 + i][idx] = q_acc[i];
        }
        __syncthreads();

        // Reduce 8 waves into sP[16][16] (256 threads = 1 elem/thread!).
        {
            const unsigned s = tid >> 4, c = tid & 15u;
            sP[s][c] = ((sPartP[0][s][c] + sPartP[1][s][c]) + (sPartP[2][s][c] + sPartP[3][s][c]))
                     + ((sPartP[4][s][c] + sPartP[5][s][c]) + (sPartP[6][s][c] + sPartP[7][s][c]));
        }
        __syncthreads();

        // Step 2: C = U - W @ P (256 threads = 1 elem/thread!).
        {
            const unsigned s = tid >> 4, vc = tid & 15u;
            float acc = u_reg;
            for (unsigned m = 0; m <= s; ++m) acc -= sW[s][m] * sP[m][vc];
            sC[s][vc] = acc;
            const float ec = se[s] * acc;
            const _Float16 eh = _Float16(ec);
            sC_hi[vc][s] = eh;
            sC_lo[vc][s] = _Float16(ec - float(eh));
        }
        __syncthreads();

        // Step 3b: <= 6 output rows in parallel!
        if (tid < 6u * 16u) {
            const unsigned qi = tid >> 4, vc = tid & 15u;
            const unsigned s = q_first + 3 * qi;
            const size_t uv = chunk * 16 + s;
            if (s < 16 && uv < n_virt) {
                const float qdot = ((sPartQ[0][qi][vc] + sPartQ[1][qi][vc]) + (sPartQ[2][qi][vc] + sPartQ[3][qi][vc]))
                                 + ((sPartQ[4][qi][vc] + sPartQ[5][qi][vc]) + (sPartQ[6][qi][vc] + sPartQ[7][qi][vc]));
                float out_val = sg_out[qi] * qdot;
                for (unsigned m = 0; m <= s; ++m) out_val = fmaf(sB[qi][m], sC[m][vc], out_val);
                const size_t tok = uv / 3;
                raw_out[(tok * heads + h) * nemo_gdp_v + col_tile * 16 + vc] = out_val;
            }
        }

        // Step 4: S = g_end * S + K^T @ (e * C) (1 WMMA tile per wave, 128-bit ds_load_b128!).
        const float ghi = s_ghi, glo = s_glo;
        const nemo_half8 b_hi = *reinterpret_cast<const nemo_half8*>(&sC_hi[idx][half * 8]);
        const nemo_half8 b_lo = *reinterpret_cast<const nemo_half8*>(&sC_lo[idx][half * 8]);
        const unsigned d_idx = wave * 16u + idx;
        const nemo_half8 a_hi = *reinterpret_cast<const nemo_half8*>(&sK_T_hi[d_idx][half * 8]);
        const nemo_half8 a_lo = *reinterpret_cast<const nemo_half8*>(&sK_T_lo[d_idx][half * 8]);
        nemo_float8 delta = {};
        delta = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_hi, b_hi, delta);
        delta = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_hi, b_lo, delta);
        delta = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_lo, b_hi, delta);
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            S[i] = fmaf(ghi, S[i], fmaf(glo, S[i], delta[i]));
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        h_state[(k0 + i) * nemo_gdp_v + col] = S[i];
    }
#else
    (void)scratch; (void)state; (void)heads; (void)steps; (void)raw_out;
#endif
}
#else
// CUDA sm_80+ 8-warp Tensor Core (mma.sync.aligned.m16n8k16) chunk_prep for CT = 16 with
// 3-term FP16 split (hi*hi + hi*lo + lo*hi) preserving ~1e-6 F32 accuracy (< 1e-4 test gate).
__global__ void __launch_bounds__(256) nemo_gdp_chunk_prep_mma_cuda_kernel(
    const float* __restrict__ qkv, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    size_t heads, size_t steps, float decay_min, float l2_eps, float* __restrict__ scratch) {
#if __CUDA_ARCH__ >= 800
    SD_KERNEL_ACQUIRE;
    const NemoGdpLayout lay(heads, steps);
    const size_t chunk = blockIdx.x, h = blockIdx.y;
    const size_t ch_idx = chunk * heads + h;
    const size_t n_virt = steps * nemo_gdp_r;
    const size_t channels = heads * (nemo_gdp_d + nemo_gdp_r * (nemo_gdp_d + nemo_gdp_v));
    const size_t k_base_ch = heads * nemo_gdp_d;
    const size_t v_base_ch = heads * nemo_gdp_d * (1 + nemo_gdp_r);
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, tig = lane & 3u;
    const unsigned q_first = (2u + 3u - unsigned((chunk * 16) % 3)) % 3u;

    constexpr unsigned LD = 136;
    __shared__ union {
        struct {
            __align__(16) __half sk_hi[16][LD];
            __align__(16) __half sk_lo[16][LD];
            __align__(16) __half sq_hi[16][LD];
            __align__(16) __half sq_lo[16][LD];
        } g; // 17,408 B
        struct {
            float sv[16][68];
            float sW[16][17];
        } solve; // 5,440 B
    } u;
    __shared__ float sPart[8][16][17]; // 8,704 B
    __shared__ float sL[16][17];
    __shared__ float sf[16], sb[16], sg[16], se[16];

    float* k_out = scratch + lay.k_off + ch_idx * 16 * 128;
    float* q_out = scratch + lay.q_off + ch_idx * 6 * 128;

    for (unsigned s = wave; s < 16; s += 8) {
        const size_t uv = chunk * 16 + s;
        float kv[4] = {0, 0, 0, 0};
        if (uv < n_virt) {
            const size_t tok = uv / 3, r = uv % 3;
            const float* row = qkv + tok * channels + k_base_ch + (r * heads + h) * nemo_gdp_d;
            #pragma unroll
            for (int m = 0; m < 4; ++m) kv[m] = row[lane + 32 * m];
        }
        float k_ss = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
        for (unsigned off = 16; off; off /= 2) k_ss += __shfl_xor_sync(0xFFFFFFFFu, k_ss, off);
        const float k_inv = (uv < n_virt) ? rsqrtf(k_ss + l2_eps) : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned d = lane + 32 * m;
            const float val = kv[m] * k_inv;
            k_out[s * 128 + d] = val;
            const __half hi = float_to_half_rn_sat(val);
            u.g.sk_hi[s][d] = hi;
            u.g.sk_lo[s][d] = float_to_half_rn_sat(val - __half2float(hi));
        }
    }

    for (unsigned qi = wave; qi < 16; qi += 8) {
        const unsigned s = q_first + 3 * qi;
        const size_t uv = chunk * 16 + s;
        const bool valid = (qi < 6u) && (s < 16u) && (uv < n_virt);
        float qv[4] = {0, 0, 0, 0};
        if (valid) {
            const size_t tok = uv / 3;
            const float* row = qkv + tok * channels + h * nemo_gdp_d;
            #pragma unroll
            for (int m = 0; m < 4; ++m) qv[m] = row[lane + 32 * m];
        }
        float q_ss = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3];
        for (unsigned off = 16; off; off /= 2) q_ss += __shfl_xor_sync(0xFFFFFFFFu, q_ss, off);
        const float q_inv = valid ? (rsqrtf(q_ss + l2_eps) * (1.0f / sqrtf(float(nemo_gdp_d)))) : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned d = lane + 32 * m;
            const float val = qv[m] * q_inv;
            if (qi < 6u) q_out[qi * 128 + d] = val;
            const __half hi = float_to_half_rn_sat(val);
            u.g.sq_hi[qi][d] = hi;
            u.g.sq_lo[qi][d] = float_to_half_rn_sat(val - __half2float(hi));
        }
    }

    if (tid < 16u) {
        const size_t uv = chunk * 16 + tid;
        float f = 1.0f, b = 0.0f;
        if (uv < n_virt) {
            const size_t tok = uv / 3, r = uv % 3;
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

    // All 8 warps run 3-term mma.sync in parallel: warps 0..3 => K@K^T, warps 4..7 => Q_out@K^T.
    {
        const bool is_q = (wave >= 4u);
        const unsigned k_slice = (wave & 3u) * 32u;
        float acc_lo[4] = {}, acc_hi[4] = {};
        const unsigned a_row = lane & 15u, a_col_off = (lane >> 4) * 8u;
        const unsigned b_row = (lane >> 4) * 8u + (lane & 7u), b_col_off = ((lane >> 3) & 1u) * 8u;
        #pragma unroll
        for (unsigned kt = 0; kt < 2; ++kt) {
            const unsigned k0 = k_slice + kt * 16u;
            uint32_t a_hi[4], a_lo[4], b_hi[4], b_lo[4];
            nemo_cuda_ldsm4(a_hi, is_q ? &u.g.sq_hi[a_row][k0 + a_col_off] : &u.g.sk_hi[a_row][k0 + a_col_off]);
            nemo_cuda_ldsm4(a_lo, is_q ? &u.g.sq_lo[a_row][k0 + a_col_off] : &u.g.sk_lo[a_row][k0 + a_col_off]);
            nemo_cuda_ldsm4(b_hi, &u.g.sk_hi[b_row][k0 + b_col_off]);
            nemo_cuda_ldsm4(b_lo, &u.g.sk_lo[b_row][k0 + b_col_off]);
            nemo_cuda_hmma(acc_lo, a_hi, b_hi[0], b_hi[1]);
            nemo_cuda_hmma(acc_lo, a_hi, b_lo[0], b_lo[1]);
            nemo_cuda_hmma(acc_lo, a_lo, b_hi[0], b_hi[1]);
            nemo_cuda_hmma(acc_hi, a_hi, b_hi[2], b_hi[3]);
            nemo_cuda_hmma(acc_hi, a_hi, b_lo[2], b_lo[3]);
            nemo_cuda_hmma(acc_hi, a_lo, b_hi[2], b_hi[3]);
        }
        sPart[wave][gid    ][2u * tig + 0u] = acc_lo[0];
        sPart[wave][gid    ][2u * tig + 1u] = acc_lo[1];
        sPart[wave][gid + 8][2u * tig + 0u] = acc_lo[2];
        sPart[wave][gid + 8][2u * tig + 1u] = acc_lo[3];
        sPart[wave][gid    ][8u + 2u * tig + 0u] = acc_hi[0];
        sPart[wave][gid    ][8u + 2u * tig + 1u] = acc_hi[1];
        sPart[wave][gid + 8][8u + 2u * tig + 0u] = acc_hi[2];
        sPart[wave][gid + 8][8u + 2u * tig + 1u] = acc_hi[3];
    }
    __syncthreads();

    if (tid == 0u) {
        double g = 1.0;
        for (int t = 0; t < 16; ++t) {
            g *= double(sf[t]);
            sg[t] = float(g);
        }
        for (unsigned qi = 0; qi < 6; ++qi) {
            const unsigned s = q_first + 3 * qi;
            scratch[lay.g_off + ch_idx * 6 + qi] = (s < 16) ? sg[s] : 0.0f;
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

    const unsigned t = tid >> 4, s = tid & 15u;
    if (s < t) {
        double r_ts = 1.0;
        for (unsigned j = s + 1; j <= t; ++j) r_ts *= double(sf[j]);
        const float gk = (sPart[0][t][s] + sPart[1][t][s]) + (sPart[2][t][s] + sPart[3][t][s]);
        sL[t][s] = sb[t] * float(r_ts) * gk;
    } else {
        sL[t][s] = 0.0f;
    }
    if (tid < 6u * 16u) {
        const unsigned qi = tid >> 4, sc = tid & 15u;
        const unsigned tr = q_first + 3 * qi;
        float val = 0.0f;
        if (tr < 16 && sc <= tr) {
            double r_ts = 1.0;
            for (unsigned j = sc + 1; j <= tr; ++j) r_ts *= double(sf[j]);
            const float gq = (sPart[4][qi][sc] + sPart[5][qi][sc]) + (sPart[6][qi][sc] + sPart[7][qi][sc]);
            val = float(r_ts) * gq;
        }
        scratch[lay.b_off + ch_idx * 6 * 16 + tid] = val;
    }
    for (unsigned i = tid; i < 16 * 64; i += 256) {
        const unsigned sr = i >> 6, c = i & 63u;
        const size_t uv = chunk * 16 + sr;
        if (uv < n_virt) {
            const size_t tok = uv / 3, r = uv % 3;
            u.solve.sv[sr][c] = qkv[tok * channels + v_base_ch + (r * heads + h) * nemo_gdp_v + c];
        } else {
            u.solve.sv[sr][c] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < 64u) {
        const unsigned c = tid;
        float u_col[16];
        for (unsigned row = 0; row < 16; ++row) {
            float val = sb[row] * u.solve.sv[row][c];
            for (unsigned m = 0; m < row; ++m) val -= sL[row][m] * u_col[m];
            u_col[row] = val;
            scratch[lay.u_off + ch_idx * 16 * 64 + row * 64 + c] = val;
        }
    } else if (tid < 80u) {
        const unsigned col = tid - 64u;
        for (unsigned row = 0; row < 16; ++row) {
            if (row < col) {
                u.solve.sW[row][col] = 0.0f;
            } else if (row == col) {
                u.solve.sW[row][col] = sb[row] * sg[row];
            } else {
                float acc = 0.0f;
                for (unsigned m = col; m < row; ++m) acc = fmaf(sL[row][m], u.solve.sW[m][col], acc);
                u.solve.sW[row][col] = -acc;
            }
        }
    }
    __syncthreads();
    scratch[lay.w_off + ch_idx * 256 + tid] = u.solve.sW[t][s];
#else
    (void)qkv; (void)alpha; (void)beta; (void)dt_bias; (void)ssm_a;
    (void)heads; (void)steps; (void)decay_min; (void)l2_eps; (void)scratch;
    __trap();
#endif
}

// CUDA sm_80+ 8-warp Tensor Core chunked GDP scan for CT = 16 (grid = (heads, 4 col_tiles of 16), Block = 256).
// Holds S transposed (`S_T[16 cols x 16 keys]`) in two m16n8 fragments so Step 1 packs `S_T` directly into
// mma.sync A with zero shuffles/smem and Step 4 accumulates `(e*C)^T @ K` straight back into `S_T` (~41.6 KiB smem).
__global__ void __launch_bounds__(256) nemo_gdp_chunk_scan_mma_cuda_kernel(
    const float* __restrict__ scratch, float* __restrict__ state,
    size_t heads, size_t steps, float* __restrict__ raw_out) {
#if __CUDA_ARCH__ >= 800
    SD_KERNEL_ACQUIRE;
    const NemoGdpLayout lay(heads, steps);
    const size_t h = blockIdx.x;
    const unsigned col_tile = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tig = lane & 3u;
    const size_t n_virt = steps * nemo_gdp_r;

    float* h_state = state + h * nemo_gdp_d * nemo_gdp_v;
    const unsigned k_base = wave * 16u;
    const unsigned c_base = col_tile * 16u;
    float sT_lo[4], sT_hi[4];
    sT_lo[0] = h_state[(k_base + 2u * tig + 0u) * nemo_gdp_v + c_base + gid];
    sT_lo[1] = h_state[(k_base + 2u * tig + 1u) * nemo_gdp_v + c_base + gid];
    sT_lo[2] = h_state[(k_base + 2u * tig + 0u) * nemo_gdp_v + c_base + gid + 8u];
    sT_lo[3] = h_state[(k_base + 2u * tig + 1u) * nemo_gdp_v + c_base + gid + 8u];
    sT_hi[0] = h_state[(k_base + 8u + 2u * tig + 0u) * nemo_gdp_v + c_base + gid];
    sT_hi[1] = h_state[(k_base + 8u + 2u * tig + 1u) * nemo_gdp_v + c_base + gid];
    sT_hi[2] = h_state[(k_base + 8u + 2u * tig + 0u) * nemo_gdp_v + c_base + gid + 8u];
    sT_hi[3] = h_state[(k_base + 8u + 2u * tig + 1u) * nemo_gdp_v + c_base + gid + 8u];

    constexpr unsigned LD = 136;
    __shared__ __align__(16) __half sK_hi[16][LD];      // 4,352 B
    __shared__ __align__(16) __half sK_lo[16][LD];      // 4,352 B
    __shared__ __align__(16) __half sK_T_hi[128][24];   // 6,144 B
    __shared__ __align__(16) __half sK_T_lo[128][24];   // 6,144 B
    __shared__ __align__(16) __half sQ_hi[8][LD];       // 2,176 B (rows 0..5 live, 6..7 zeroed)
    __shared__ __align__(16) __half sQ_lo[8][LD];       // 2,176 B
    __shared__ float sPartP[8][16][17];                 // 8,704 B
    __shared__ float sPartQ[8][6][17];                  // 3,264 B
    __shared__ float sP[16][17], sW[16][17], sC[16][17];// 3,264 B
    __shared__ float sB[6][17];                         //   408 B
    __shared__ __align__(16) __half sC_hi[16][24];      //   768 B
    __shared__ __align__(16) __half sC_lo[16][24];      //   768 B
    __shared__ float sg_out[6], se[16], s_ghi, s_glo;   //    96 B -> total ~42.6 KiB (< 48 KiB)

    // Zero rows 6..7 of sQ_hi/lo once (only rows 0..5 are written per chunk).
    for (unsigned i = tid; i < 2 * 32; i += 256) {
        const unsigned r = 6u + (i >> 5), d4 = (i & 31u) * 4u;
        *reinterpret_cast<uint2*>(&sQ_hi[r][d4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sQ_lo[r][d4]) = make_uint2(0u, 0u);
    }

    const unsigned b_row = (lane >> 4) * 8u + (lane & 7u), b_col_off = ((lane >> 3) & 1u) * 8u;
    const unsigned qb_row = lane & 7u, qb_col_off = ((lane >> 3) & 1u) * 8u;
    const unsigned a_row = lane & 15u, a_col_off = (lane >> 4) * 8u;

    for (size_t chunk = 0; chunk < lay.chunks; ++chunk) {
        const size_t ch_idx = chunk * heads + h;
        const unsigned q_first = (2u + 3u - unsigned((chunk * 16) % 3)) % 3u;
        const float4* k_in4 = reinterpret_cast<const float4*>(scratch + lay.k_off + ch_idx * 16 * 128);
        const float4* q_in4 = reinterpret_cast<const float4*>(scratch + lay.q_off + ch_idx * 6 * 128);
        const float* u_in = scratch + lay.u_off + ch_idx * 16 * 64;
        const float* w_in = scratch + lay.w_off + ch_idx * 256;
        const float* b_in = scratch + lay.b_off + ch_idx * 6 * 16;

        const float u_reg = u_in[(tid >> 4) * 64 + c_base + (tid & 15u)];

        for (unsigned i = tid; i < 512; i += 256) {
            const unsigned s = i >> 5, d4 = (i & 31u) * 4u;
            const float4 kv = k_in4[i];
            uint32_t kh01, kl01, kh23, kl23;
            nemo_cuda_pack_split(kv.x, kv.y, kh01, kl01);
            nemo_cuda_pack_split(kv.z, kv.w, kh23, kl23);
            *reinterpret_cast<uint2*>(&sK_hi[s][d4]) = make_uint2(kh01, kh23);
            *reinterpret_cast<uint2*>(&sK_lo[s][d4]) = make_uint2(kl01, kl23);
            __half kh[4], kl[4];
            memcpy(kh, &kh01, 4); memcpy(kh + 2, &kh23, 4);
            memcpy(kl, &kl01, 4); memcpy(kl + 2, &kl23, 4);
            sK_T_hi[d4 + 0][s] = kh[0]; sK_T_hi[d4 + 1][s] = kh[1];
            sK_T_hi[d4 + 2][s] = kh[2]; sK_T_hi[d4 + 3][s] = kh[3];
            sK_T_lo[d4 + 0][s] = kl[0]; sK_T_lo[d4 + 1][s] = kl[1];
            sK_T_lo[d4 + 2][s] = kl[2]; sK_T_lo[d4 + 3][s] = kl[3];
        }
        if (tid < 6u * 32u) {
            const unsigned r = tid >> 5, d4 = (tid & 31u) * 4u;
            const float4 qv = q_in4[tid];
            uint32_t qh01, ql01, qh23, ql23;
            nemo_cuda_pack_split(qv.x, qv.y, qh01, ql01);
            nemo_cuda_pack_split(qv.z, qv.w, qh23, ql23);
            *reinterpret_cast<uint2*>(&sQ_hi[r][d4]) = make_uint2(qh01, qh23);
            *reinterpret_cast<uint2*>(&sQ_lo[r][d4]) = make_uint2(ql01, ql23);
        }
        sW[tid >> 4][tid & 15u] = w_in[tid];
        if (tid < 6u * 16u) sB[tid >> 4][tid & 15u] = b_in[tid];
        if (tid < 16u) se[tid] = scratch[lay.e_off + ch_idx * 16 + tid];
        if (tid < 6u) sg_out[tid] = scratch[lay.g_off + ch_idx * 6 + tid];
        if (tid == 0u) {
            s_ghi = scratch[lay.ge_off + ch_idx * 2 + 0];
            s_glo = scratch[lay.ge_off + ch_idx * 2 + 1];
        }

        uint32_t sa_hi[4], sa_lo[4];
        nemo_cuda_pack_split(sT_lo[0], sT_lo[1], sa_hi[0], sa_lo[0]);
        nemo_cuda_pack_split(sT_lo[2], sT_lo[3], sa_hi[1], sa_lo[1]);
        nemo_cuda_pack_split(sT_hi[0], sT_hi[1], sa_hi[2], sa_lo[2]);
        nemo_cuda_pack_split(sT_hi[2], sT_hi[3], sa_hi[3], sa_lo[3]);
        __syncthreads();

        // Step 1a: P^T = S_T @ K^T (16 cols x 16 tokens).
        uint32_t kb_hi[4], kb_lo[4];
        nemo_cuda_ldsm4(kb_hi, &sK_hi[b_row][k_base + b_col_off]);
        nemo_cuda_ldsm4(kb_lo, &sK_lo[b_row][k_base + b_col_off]);
        float pT_lo[4] = {}, pT_hi[4] = {};
        nemo_cuda_hmma(pT_lo, sa_hi, kb_hi[0], kb_hi[1]);
        nemo_cuda_hmma(pT_lo, sa_hi, kb_lo[0], kb_lo[1]);
        nemo_cuda_hmma(pT_lo, sa_lo, kb_hi[0], kb_hi[1]);
        nemo_cuda_hmma(pT_hi, sa_hi, kb_hi[2], kb_hi[3]);
        nemo_cuda_hmma(pT_hi, sa_hi, kb_lo[2], kb_lo[3]);
        nemo_cuda_hmma(pT_hi, sa_lo, kb_hi[2], kb_hi[3]);

        // Step 1b: Q_out^T = S_T @ Q^T (only <= 6 Q tokens -> single N=0..7 tile!).
        uint32_t qb_hi[4], qb_lo[4];
        nemo_cuda_ldsm4(qb_hi, &sQ_hi[qb_row][k_base + qb_col_off]);
        nemo_cuda_ldsm4(qb_lo, &sQ_lo[qb_row][k_base + qb_col_off]);
        float qT_lo[4] = {};
        nemo_cuda_hmma(qT_lo, sa_hi, qb_hi[0], qb_hi[1]);
        nemo_cuda_hmma(qT_lo, sa_hi, qb_lo[0], qb_lo[1]);
        nemo_cuda_hmma(qT_lo, sa_lo, qb_hi[0], qb_hi[1]);

        sPartP[wave][2u * tig + 0u][gid     ] = pT_lo[0];
        sPartP[wave][2u * tig + 1u][gid     ] = pT_lo[1];
        sPartP[wave][2u * tig + 0u][gid + 8u] = pT_lo[2];
        sPartP[wave][2u * tig + 1u][gid + 8u] = pT_lo[3];
        sPartP[wave][8u + 2u * tig + 0u][gid     ] = pT_hi[0];
        sPartP[wave][8u + 2u * tig + 1u][gid     ] = pT_hi[1];
        sPartP[wave][8u + 2u * tig + 0u][gid + 8u] = pT_hi[2];
        sPartP[wave][8u + 2u * tig + 1u][gid + 8u] = pT_hi[3];
        if (2u * tig < 6u) {
            sPartQ[wave][2u * tig + 0u][gid     ] = qT_lo[0];
            sPartQ[wave][2u * tig + 1u][gid     ] = qT_lo[1];
            sPartQ[wave][2u * tig + 0u][gid + 8u] = qT_lo[2];
            sPartQ[wave][2u * tig + 1u][gid + 8u] = qT_lo[3];
        }
        __syncthreads();

        {
            const unsigned s = tid >> 4, c = tid & 15u;
            sP[s][c] = ((sPartP[0][s][c] + sPartP[1][s][c]) + (sPartP[2][s][c] + sPartP[3][s][c]))
                     + ((sPartP[4][s][c] + sPartP[5][s][c]) + (sPartP[6][s][c] + sPartP[7][s][c]));
        }
        __syncthreads();

        {
            const unsigned s = tid >> 4, vc = tid & 15u;
            float acc = u_reg;
            for (unsigned m = 0; m <= s; ++m) acc -= sW[s][m] * sP[m][vc];
            sC[s][vc] = acc;
            const float ec = se[s] * acc;
            const __half eh = float_to_half_rn_sat(ec);
            sC_hi[vc][s] = eh;
            sC_lo[vc][s] = float_to_half_rn_sat(ec - __half2float(eh));
        }
        __syncthreads();

        if (tid < 6u * 16u) {
            const unsigned qi = tid >> 4, vc = tid & 15u;
            const unsigned s = q_first + 3 * qi;
            const size_t uv = chunk * 16 + s;
            if (s < 16 && uv < n_virt) {
                const float qdot = ((sPartQ[0][qi][vc] + sPartQ[1][qi][vc]) + (sPartQ[2][qi][vc] + sPartQ[3][qi][vc]))
                                 + ((sPartQ[4][qi][vc] + sPartQ[5][qi][vc]) + (sPartQ[6][qi][vc] + sPartQ[7][qi][vc]));
                float out_val = sg_out[qi] * qdot;
                for (unsigned m = 0; m <= s; ++m) out_val = fmaf(sB[qi][m], sC[m][vc], out_val);
                const size_t tok = uv / 3;
                raw_out[(tok * heads + h) * nemo_gdp_v + c_base + vc] = out_val;
            }
        }

        // Step 4: S_T = g_end * S_T + (e*C)^T @ K (16 cols x 16 keys).
        const float ghi = s_ghi, glo = s_glo;
        uint32_t ca_hi[4], ca_lo[4], kt_hi[4], kt_lo[4];
        nemo_cuda_ldsm4(ca_hi, &sC_hi[a_row][a_col_off]);
        nemo_cuda_ldsm4(ca_lo, &sC_lo[a_row][a_col_off]);
        nemo_cuda_ldsm4(kt_hi, &sK_T_hi[k_base + b_row][b_col_off]);
        nemo_cuda_ldsm4(kt_lo, &sK_T_lo[k_base + b_row][b_col_off]);
        float d_lo[4] = {}, d_hi[4] = {};
        nemo_cuda_hmma(d_lo, ca_hi, kt_hi[0], kt_hi[1]);
        nemo_cuda_hmma(d_lo, ca_hi, kt_lo[0], kt_lo[1]);
        nemo_cuda_hmma(d_lo, ca_lo, kt_hi[0], kt_hi[1]);
        nemo_cuda_hmma(d_hi, ca_hi, kt_hi[2], kt_hi[3]);
        nemo_cuda_hmma(d_hi, ca_hi, kt_lo[2], kt_lo[3]);
        nemo_cuda_hmma(d_hi, ca_lo, kt_hi[2], kt_hi[3]);
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            sT_lo[i] = fmaf(ghi, sT_lo[i], fmaf(glo, sT_lo[i], d_lo[i]));
            sT_hi[i] = fmaf(ghi, sT_hi[i], fmaf(glo, sT_hi[i], d_hi[i]));
        }
        __syncthreads();
    }

    h_state[(k_base + 2u * tig + 0u) * nemo_gdp_v + c_base + gid] = sT_lo[0];
    h_state[(k_base + 2u * tig + 1u) * nemo_gdp_v + c_base + gid] = sT_lo[1];
    h_state[(k_base + 2u * tig + 0u) * nemo_gdp_v + c_base + gid + 8u] = sT_lo[2];
    h_state[(k_base + 2u * tig + 1u) * nemo_gdp_v + c_base + gid + 8u] = sT_lo[3];
    h_state[(k_base + 8u + 2u * tig + 0u) * nemo_gdp_v + c_base + gid] = sT_hi[0];
    h_state[(k_base + 8u + 2u * tig + 1u) * nemo_gdp_v + c_base + gid] = sT_hi[1];
    h_state[(k_base + 8u + 2u * tig + 0u) * nemo_gdp_v + c_base + gid + 8u] = sT_hi[2];
    h_state[(k_base + 8u + 2u * tig + 1u) * nemo_gdp_v + c_base + gid + 8u] = sT_hi[3];
#else
    (void)scratch; (void)state; (void)heads; (void)steps; (void)raw_out;
    __trap();
#endif
}
#endif

// Scalar F32 fallback chunk_scan (CUDA / non-RDNA4) for CT = 16 with packed 6-row Q.
__global__ void __launch_bounds__(128) nemo_gdp_chunk_scan_kernel(
    const float* scratch, float* state, size_t heads, size_t steps, float* raw_out) {
    SD_KERNEL_ACQUIRE;
    const NemoGdpLayout lay(heads, steps);
    const size_t h = blockIdx.x;
    const unsigned col_tile = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned half = tid / 16;
    const unsigned vc = tid % 16;
    const unsigned col = col_tile * 16 + vc;
    const unsigned key_base = half * 16;
    const size_t n_virt = steps * nemo_gdp_r;

    float mem[16];
    float* h_state = state + h * nemo_gdp_d * nemo_gdp_v;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) mem[i] = h_state[(key_base + i) * nemo_gdp_v + col];

    __shared__ float sK[16][128], sQ[6][128];
    __shared__ float sPart[8][16][16];
    __shared__ float sP[16][16], sC[16][16], sW[16][16], sB[6][16];
    __shared__ float sg_out[6], se[16], s_ghi, s_glo;

    for (size_t chunk = 0; chunk < lay.chunks; ++chunk) {
        const size_t ch_idx = chunk * heads + h;
        const unsigned q_first = (2u + 3u - unsigned((chunk * 16) % 3)) % 3u;
        const float* k_in = scratch + lay.k_off + ch_idx * 16 * 128;
        const float* q_in = scratch + lay.q_off + ch_idx * 6 * 128;
        const float* u_in = scratch + lay.u_off + ch_idx * 16 * 64;
        const float* w_in = scratch + lay.w_off + ch_idx * 256;
        const float* b_in = scratch + lay.b_off + ch_idx * 6 * 16;

        for (unsigned i = tid; i < 16 * 128; i += 128) sK[i >> 7][i & 127u] = k_in[i];
        for (unsigned i = tid; i < 6 * 128; i += 128) sQ[i >> 7][i & 127u] = q_in[i];
        for (unsigned i = tid; i < 256; i += 128) sW[i >> 4][i & 15u] = w_in[i];
        if (tid < 6u * 16u) sB[tid >> 4][tid & 15u] = b_in[tid];
        if (tid < 16u) se[tid] = scratch[lay.e_off + ch_idx * 16 + tid];
        if (tid < 6u) sg_out[tid] = scratch[lay.g_off + ch_idx * 6 + tid];
        if (tid == 0u) {
            s_ghi = scratch[lay.ge_off + ch_idx * 2 + 0];
            s_glo = scratch[lay.ge_off + ch_idx * 2 + 1];
        }
        __syncthreads();

        #pragma unroll 1
        for (unsigned s = 0; s < 16; ++s) {
            float acc = 0.0f;
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i) acc = fmaf(mem[i], sK[s][key_base + i], acc);
            sPart[half][s][vc] = acc;
        }
        __syncthreads();

        for (unsigned idx = tid; idx < 256; idx += 128) {
            const unsigned s = idx >> 4, c = idx & 15u;
            sP[s][c] = (sPart[0][s][c] + sPart[1][s][c]) + (sPart[2][s][c] + sPart[3][s][c])
                     + (sPart[4][s][c] + sPart[5][s][c]) + (sPart[6][s][c] + sPart[7][s][c]);
        }
        __syncthreads();

        for (unsigned idx = tid; idx < 256; idx += 128) {
            const unsigned s = idx >> 4, c = idx & 15u;
            float acc = u_in[s * 64 + col_tile * 16 + c];
            for (unsigned m = 0; m <= s; ++m) acc -= sW[s][m] * sP[m][c];
            sC[s][c] = acc;
        }
        #pragma unroll 1
        for (unsigned qi = 0; qi < 6; ++qi) {
            const unsigned s = q_first + 3 * qi;
            if (s >= 16 || chunk * 16 + s >= n_virt) continue;
            float sq_part = 0.0f;
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i) sq_part = fmaf(mem[i], sQ[qi][key_base + i], sq_part);
            sPart[half][qi][vc] = sq_part;
        }
        __syncthreads();

        if (tid < 6u * 16u) {
            const unsigned qi = tid >> 4, c = tid & 15u;
            const unsigned s = q_first + 3 * qi;
            const size_t uv = chunk * 16 + s;
            if (s < 16 && uv < n_virt) {
                const float qdot = (sPart[0][qi][c] + sPart[1][qi][c]) + (sPart[2][qi][c] + sPart[3][qi][c])
                                 + (sPart[4][qi][c] + sPart[5][qi][c]) + (sPart[6][qi][c] + sPart[7][qi][c]);
                float out_val = sg_out[qi] * qdot;
                for (unsigned m = 0; m <= s; ++m) out_val = fmaf(sB[qi][m], sC[m][c], out_val);
                const size_t tok = uv / 3;
                raw_out[(tok * heads + h) * nemo_gdp_v + col_tile * 16 + c] = out_val;
            }
        }

        const float ghi = s_ghi, glo = s_glo;
        #pragma unroll 1
        for (unsigned i = 0; i < 16; ++i) {
            float delta = 0.0f;
            #pragma unroll 4
            for (unsigned s = 0; s < 16; ++s) delta = fmaf(se[s] * sK[s][key_base + i], sC[s][vc], delta);
            mem[i] = fmaf(ghi, mem[i], fmaf(glo, mem[i], delta));
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) h_state[(key_base + i) * nemo_gdp_v + col] = mem[i];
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
        k_cache[size_t(pos) * kv_dim + col] = float_to_half_rn_sat(k[row * kv_dim + col]);
        v_cache[size_t(pos) * kv_dim + col] = float_to_half_rn_sat(v[row * kv_dim + col]);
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

// Zero-barrier 1-wave-per-head-group MQA decode kernel for dim == 256:
// Each lane owns 8 contiguous dims (1x 128-bit uint4 load for K and 1x uint4 for V -> 100% coalesced + L1-shared
// across all waves of the CU). Intra-wave __shfl_xor dot product eliminates all __syncthreads() in the KV loop!
template<int HPW>
__global__ void __launch_bounds__(256) nemo_mqa_shared_kv_fast_kernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ selected, size_t top_k,
    size_t heads, float scale, size_t splits,
    float* __restrict__ partial_out, float* __restrict__ partial_ml, float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t split = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned wave = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned d0 = lane * 8u;
    const int32_t pos = positions[row];
    const size_t total = selected ? top_k : size_t(pos + 1);
    const size_t per_split = (total + splits - 1) / splits;
    const size_t begin = split * per_split;
    const size_t end = min(total, begin + per_split);

    float qv[HPW][8], acc[HPW][8];
    float m[HPW], l[HPW];
    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const size_t h = size_t(wave) * size_t(HPW) + size_t(hi);
        if (h < heads) {
            const float* qp = q + (row * heads + h) * 256u + d0;
            const float4 q0 = *reinterpret_cast<const float4*>(qp);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
            qv[hi][0] = q0.x * scale; qv[hi][1] = q0.y * scale; qv[hi][2] = q0.z * scale; qv[hi][3] = q0.w * scale;
            qv[hi][4] = q1.x * scale; qv[hi][5] = q1.y * scale; qv[hi][6] = q1.z * scale; qv[hi][7] = q1.w * scale;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) qv[hi][j] = 0.0f;
        }
        m[hi] = -INFINITY;
        l[hi] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[hi][j] = 0.0f;
    }

    const int32_t* row_sel = selected ? (selected + row * top_k) : nullptr;
    for (size_t idx = begin; idx < end; ++idx) {
        const int32_t kpos = row_sel ? row_sel[idx] : int32_t(idx);
        if (kpos < 0 || kpos > pos) continue;
        const uint4 kr = *reinterpret_cast<const uint4*>(k_cache + size_t(kpos) * 256u + d0);
        const uint4 vr = *reinterpret_cast<const uint4*>(v_cache + size_t(kpos) * 256u + d0);
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&kr.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&kr.y);
        const __half2 kh2 = *reinterpret_cast<const __half2*>(&kr.z);
        const __half2 kh3 = *reinterpret_cast<const __half2*>(&kr.w);
        const float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1), kf2 = __half22float2(kh2), kf3 = __half22float2(kh3);
        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vr.x);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vr.y);
        const __half2 vh2 = *reinterpret_cast<const __half2*>(&vr.z);
        const __half2 vh3 = *reinterpret_cast<const __half2*>(&vr.w);
        const float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1), vf2 = __half22float2(vh2), vf3 = __half22float2(vh3);

        float dots[HPW];
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const size_t h = size_t(wave) * size_t(HPW) + size_t(hi);
            dots[hi] = (h < heads)
                ? fmaf(qv[hi][0], kf0.x, fmaf(qv[hi][1], kf0.y,
                  fmaf(qv[hi][2], kf1.x, fmaf(qv[hi][3], kf1.y,
                  fmaf(qv[hi][4], kf2.x, fmaf(qv[hi][5], kf2.y,
                  fmaf(qv[hi][6], kf3.x, qv[hi][7] * kf3.y)))))))
                : 0.0f;
        }
        wave_sums(dots);
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const size_t h = size_t(wave) * size_t(HPW) + size_t(hi);
            if (h < heads) {
                const float dot = dots[hi];
                const float new_m = fmaxf(m[hi], dot);
                const float alpha = (m[hi] == -INFINITY) ? 0.0f : expf(m[hi] - new_m);
                const float p = expf(dot - new_m);
                l[hi] = l[hi] * alpha + p;
                acc[hi][0] = fmaf(p, vf0.x, acc[hi][0] * alpha);
                acc[hi][1] = fmaf(p, vf0.y, acc[hi][1] * alpha);
                acc[hi][2] = fmaf(p, vf1.x, acc[hi][2] * alpha);
                acc[hi][3] = fmaf(p, vf1.y, acc[hi][3] * alpha);
                acc[hi][4] = fmaf(p, vf2.x, acc[hi][4] * alpha);
                acc[hi][5] = fmaf(p, vf2.y, acc[hi][5] * alpha);
                acc[hi][6] = fmaf(p, vf3.x, acc[hi][6] * alpha);
                acc[hi][7] = fmaf(p, vf3.y, acc[hi][7] * alpha);
                m[hi] = new_m;
            }
        }
    }

    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const size_t h = size_t(wave) * size_t(HPW) + size_t(hi);
        if (h < heads) {
            if (splits == 1) {
                const float inv = (l[hi] > 0.0f) ? (1.0f / l[hi]) : 0.0f;
                float* dst = out + (row * heads + h) * 256u + d0;
                *reinterpret_cast<float4*>(dst) = make_float4(acc[hi][0] * inv, acc[hi][1] * inv, acc[hi][2] * inv, acc[hi][3] * inv);
                *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[hi][4] * inv, acc[hi][5] * inv, acc[hi][6] * inv, acc[hi][7] * inv);
            } else {
                const size_t slot = (row * heads + h) * splits + split;
                float* dst = partial_out + slot * 256u + d0;
                *reinterpret_cast<float4*>(dst) = make_float4(acc[hi][0], acc[hi][1], acc[hi][2], acc[hi][3]);
                *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[hi][4], acc[hi][5], acc[hi][6], acc[hi][7]);
                if (lane == 0u) {
                    partial_ml[slot * 2 + 0] = m[hi];
                    partial_ml[slot * 2 + 1] = l[hi];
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
                half4{float_to_f16_sat(x.x), float_to_f16_sat(x.y), float_to_f16_sat(x.z), float_to_f16_sat(x.w)};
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
#else
// CUDA sm_80+ FP16 Tensor Core (mma.sync.aligned.m16n8k16) prefill MQA attention (dim == 256, heads <= 16).
// Grid = (rows), Block = 128 (4 warps). Zero __syncthreads() in KV loop, ~14.8 KiB smem.
__global__ void __launch_bounds__(128) nemo_mqa_prefill_mma_cuda_kernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ selected, size_t top_k,
    size_t heads, float scale, float* __restrict__ out) {
#if __CUDA_ARCH__ >= 800
    SD_KERNEL_ACQUIRE;
    constexpr unsigned W = 4;
    constexpr unsigned Q_STRIDE = 264;
    constexpr unsigned V_STRIDE = 24;
    const size_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tig = lane & 3u;

    const int32_t pos = positions[row];
    const size_t total = selected ? top_k : size_t(pos + 1);
    const int32_t* row_sel = selected ? (selected + row * top_k) : nullptr;

    __shared__ __align__(16) uint32_t shared_q_merge[16 * Q_STRIDE / 2]; // 8,448 B (Q FP16 -> merge F32)
    __shared__ __align__(16) __half v_tile[W][32][V_STRIDE];             // 6,144 B (wave-private V^T)
    __shared__ float sm[W][16];
    __shared__ float sl[W][16];
    __shared__ float s_m_all[16];
    __shared__ float s_inv_l[16];

    __half* sq = reinterpret_cast<__half*>(shared_q_merge);
    {
        const float4* src = reinterpret_cast<const float4*>(q + row * heads * 256);
        for (unsigned i = tid; i < 16 * 64; i += 128) {
            const unsigned h = i >> 6;
            const unsigned c4 = i & 63u;
            const float4 x = (h < heads) ? src[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const __half2 h01 = floats_to_half2_rn_sat(x.x, x.y);
            const __half2 h23 = floats_to_half2_rn_sat(x.z, x.w);
            uint2 packed;
            memcpy(&packed.x, &h01, 4);
            memcpy(&packed.y, &h23, 4);
            *reinterpret_cast<uint2*>(sq + h * Q_STRIDE + c4 * 4) = packed;
        }
    }
    __syncthreads();

    const unsigned qa_row = lane & 15u, qa_col_off = (lane >> 4) * 8u;
    const unsigned vb_row = (lane >> 4) * 8u + (lane & 7u), vb_col_off = ((lane >> 3) & 1u) * 8u;
    __half (*tile)[V_STRIDE] = v_tile[wave];
    float o[32][4] = {};
    float max0 = -INFINITY, l0 = 0.0f;
    float max1 = -INFINITY, l1 = 0.0f;
    const float scale_log2 = scale * 1.4426950408889634f;

    for (size_t k0 = size_t(wave) * 16; k0 < total; k0 += size_t(W) * 16) {
        const size_t slot16 = k0 + (lane & 15u);
        const int32_t kpos16 = (slot16 < total) ? (row_sel ? row_sel[slot16] : int32_t(slot16)) : -1;
        const bool live16 = (kpos16 >= 0 && kpos16 <= pos);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, (lane < 16u) && live16);
        if (!mask) continue;

        const int32_t kpos_lo = __shfl_sync(0xFFFFFFFFu, kpos16, gid);
        const int32_t kpos_hi = __shfl_sync(0xFFFFFFFFu, kpos16, 8u + gid);
        const bool live_lo = ((mask >> gid) & 1u) != 0u;
        const bool live_hi = ((mask >> (8u + gid)) & 1u) != 0u;

        const __half* kptr_lo = live_lo ? (k_cache + size_t(kpos_lo) * 256) : nullptr;
        const __half* kptr_hi = live_hi ? (k_cache + size_t(kpos_hi) * 256) : nullptr;
        float s_lo[4] = {}, s_hi[4] = {};
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned d0 = j * 16u;
            uint32_t qa[4];
            nemo_cuda_ldsm4(qa, sq + qa_row * Q_STRIDE + d0 + qa_col_off);
            const uint32_t b0 = live_lo ? *reinterpret_cast<const uint32_t*>(kptr_lo + d0 + 2u * tig) : 0u;
            const uint32_t b1 = live_lo ? *reinterpret_cast<const uint32_t*>(kptr_lo + d0 + 2u * tig + 8u) : 0u;
            const uint32_t b2 = live_hi ? *reinterpret_cast<const uint32_t*>(kptr_hi + d0 + 2u * tig) : 0u;
            const uint32_t b3 = live_hi ? *reinterpret_cast<const uint32_t*>(kptr_hi + d0 + 2u * tig + 8u) : 0u;
            nemo_cuda_hmma(s_lo, qa, b0, b1);
            nemo_cuda_hmma(s_hi, qa, b2, b3);
        }

        const bool v0 = ((mask >> (2u * tig + 0u)) & 1u) != 0u;
        const bool v1 = ((mask >> (2u * tig + 1u)) & 1u) != 0u;
        const bool v2 = ((mask >> (8u + 2u * tig + 0u)) & 1u) != 0u;
        const bool v3 = ((mask >> (8u + 2u * tig + 1u)) & 1u) != 0u;

        // Head h0 = gid
        const float p0_0 = v0 ? (s_lo[0] * scale_log2) : -INFINITY;
        const float p0_1 = v1 ? (s_lo[1] * scale_log2) : -INFINITY;
        const float p0_2 = v2 ? (s_hi[0] * scale_log2) : -INFINITY;
        const float p0_3 = v3 ? (s_hi[1] * scale_log2) : -INFINITY;
        float hi0 = fmaxf(fmaxf(p0_0, p0_1), fmaxf(p0_2, p0_3));
        hi0 = fmaxf(hi0, __shfl_xor_sync(0xFFFFFFFFu, hi0, 1));
        hi0 = fmaxf(hi0, __shfl_xor_sync(0xFFFFFFFFu, hi0, 2));
        const float upd0 = fmaxf(max0, hi0);
        const float off0 = (upd0 == -INFINITY) ? 0.0f : upd0;
        const float w0_0 = (p0_0 == -INFINITY) ? 0.0f : exp2f(p0_0 - off0);
        const float w0_1 = (p0_1 == -INFINITY) ? 0.0f : exp2f(p0_1 - off0);
        const float w0_2 = (p0_2 == -INFINITY) ? 0.0f : exp2f(p0_2 - off0);
        const float w0_3 = (p0_3 == -INFINITY) ? 0.0f : exp2f(p0_3 - off0);
        float sum0 = (w0_0 + w0_1) + (w0_2 + w0_3);
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
        const float res0 = (max0 == -INFINITY) ? 0.0f : exp2f(max0 - off0);
        l0 = l0 * res0 + sum0;
        max0 = upd0;

        // Head h1 = gid + 8
        const float p1_0 = v0 ? (s_lo[2] * scale_log2) : -INFINITY;
        const float p1_1 = v1 ? (s_lo[3] * scale_log2) : -INFINITY;
        const float p1_2 = v2 ? (s_hi[2] * scale_log2) : -INFINITY;
        const float p1_3 = v3 ? (s_hi[3] * scale_log2) : -INFINITY;
        float hi1 = fmaxf(fmaxf(p1_0, p1_1), fmaxf(p1_2, p1_3));
        hi1 = fmaxf(hi1, __shfl_xor_sync(0xFFFFFFFFu, hi1, 1));
        hi1 = fmaxf(hi1, __shfl_xor_sync(0xFFFFFFFFu, hi1, 2));
        const float upd1 = fmaxf(max1, hi1);
        const float off1 = (upd1 == -INFINITY) ? 0.0f : upd1;
        const float w1_0 = (p1_0 == -INFINITY) ? 0.0f : exp2f(p1_0 - off1);
        const float w1_1 = (p1_1 == -INFINITY) ? 0.0f : exp2f(p1_1 - off1);
        const float w1_2 = (p1_2 == -INFINITY) ? 0.0f : exp2f(p1_2 - off1);
        const float w1_3 = (p1_3 == -INFINITY) ? 0.0f : exp2f(p1_3 - off1);
        float sum1 = (w1_0 + w1_1) + (w1_2 + w1_3);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
        const float res1 = (max1 == -INFINITY) ? 0.0f : exp2f(max1 - off1);
        l1 = l1 * res1 + sum1;
        max1 = upd1;

        if (res0 != 1.0f || res1 != 1.0f) {
            #pragma unroll
            for (unsigned dt = 0; dt < 32; ++dt) {
                o[dt][0] *= res0; o[dt][1] *= res0;
                o[dt][2] *= res1; o[dt][3] *= res1;
            }
        }

        // Pack probabilities directly into mma.sync A fragment (zero smem, zero shuffles!).
        uint32_t prob_a[4];
        const __half2 pa0 = floats_to_half2_rn_sat(w0_0, w0_1);
        const __half2 pa1 = floats_to_half2_rn_sat(w1_0, w1_1);
        const __half2 pa2 = floats_to_half2_rn_sat(w0_2, w0_3);
        const __half2 pa3 = floats_to_half2_rn_sat(w1_2, w1_3);
        memcpy(&prob_a[0], &pa0, 4);
        memcpy(&prob_a[1], &pa1, 4);
        memcpy(&prob_a[2], &pa2, 4);
        memcpy(&prob_a[3], &pa3, 4);

        const __half* vptr_lo = live_lo ? (v_cache + size_t(kpos_lo) * 256) : nullptr;
        const __half* vptr_hi = live_hi ? (v_cache + size_t(kpos_hi) * 256) : nullptr;
        #pragma unroll
        for (unsigned b = 0; b < 8; ++b) {
            const unsigned d0 = b * 32u + tig * 8u;
            uint4 r_lo = live_lo ? *reinterpret_cast<const uint4*>(vptr_lo + d0) : make_uint4(0u, 0u, 0u, 0u);
            uint4 r_hi = live_hi ? *reinterpret_cast<const uint4*>(vptr_hi + d0) : make_uint4(0u, 0u, 0u, 0u);
            __half v_lo[8], v_hi[8];
            memcpy(v_lo, &r_lo, 16);
            memcpy(v_hi, &r_hi, 16);
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                tile[tig * 8u + i][gid     ] = v_lo[i];
                tile[tig * 8u + i][gid + 8u] = v_hi[i];
            }
            __syncwarp();
            uint32_t vb0[4], vb1[4];
            nemo_cuda_ldsm4(vb0, &tile[vb_row][vb_col_off]);
            nemo_cuda_ldsm4(vb1, &tile[16u + vb_row][vb_col_off]);
            nemo_cuda_hmma(o[4u * b + 0u], prob_a, vb0[0], vb0[1]);
            nemo_cuda_hmma(o[4u * b + 1u], prob_a, vb0[2], vb0[3]);
            nemo_cuda_hmma(o[4u * b + 2u], prob_a, vb1[0], vb1[1]);
            nemo_cuda_hmma(o[4u * b + 3u], prob_a, vb1[2], vb1[3]);
            __syncwarp();
        }
    }

    if (tig == 0u) {
        sm[wave][gid     ] = max0; sl[wave][gid     ] = l0;
        sm[wave][gid + 8u] = max1; sl[wave][gid + 8u] = l1;
    }
    __syncthreads();

    if (tid < 16u) {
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

    const float w_scale0 = (l0 > 0.0f && s_m_all[gid] != -INFINITY)
        ? (exp2f(max0 - s_m_all[gid]) * s_inv_l[gid]) : 0.0f;
    const float w_scale1 = (l1 > 0.0f && s_m_all[gid + 8u] != -INFINITY)
        ? (exp2f(max1 - s_m_all[gid + 8u]) * s_inv_l[gid + 8u]) : 0.0f;
    float* merge_o = reinterpret_cast<float*>(shared_q_merge);
    for (unsigned b = 0; b < 8; ++b) {
        float* dst0 = merge_o + (wave * 16u + gid) * 32u;
        float* dst1 = merge_o + (wave * 16u + gid + 8u) * 32u;
        #pragma unroll
        for (unsigned q = 0; q < 4; ++q) {
            dst0[8u * q + 2u * tig + 0u] = o[4u * b + q][0] * w_scale0;
            dst0[8u * q + 2u * tig + 1u] = o[4u * b + q][1] * w_scale0;
            dst1[8u * q + 2u * tig + 0u] = o[4u * b + q][2] * w_scale1;
            dst1[8u * q + 2u * tig + 1u] = o[4u * b + q][3] * w_scale1;
        }
        __syncthreads();
        for (unsigned idx = tid; idx < heads * 32u; idx += 128u) {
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
    __trap();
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
template <bool LINKED>
__global__ void __launch_bounds__(128) nemo_moe_down_q8_l2_kernel(
    NemoInlineBases inl, const uint64_t* table, uint64_t table_count, const int32_t* ids,
    uint64_t down_offset, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    size_t top_k, const uint32_t* __restrict__ prod_stage, const float* weights,
    int accumulate, float* out, size_t out_stride, LinkTail tail) {
    SD_KERNEL_ACQUIRE;
    const size_t token = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wave = threadIdx.x >> 5;
    const size_t local_row = size_t(blockIdx.x) * 4 + size_t(wave);

    __shared__ float s_out[4];
    if (local_row < hidden_rows) {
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
            const float val = accumulate ? (*dst + total) : total;
            *dst = val;
            if constexpr (LINKED) s_out[wave] = val;
        }
    }
    if constexpr (LINKED) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            const size_t base_row = size_t(blockIdx.x) * 4;
            float* peer_slot = link_tail_slot(tail) + token * hidden_rows + base_row;
            if (base_row + 4 <= hidden_rows && (uintptr_t(peer_slot) & 7u) == 0u) {
                const uint64_t p0 = uint64_t(__float_as_uint(s_out[0])) | (uint64_t(__float_as_uint(s_out[1])) << 32);
                const uint64_t p1 = uint64_t(__float_as_uint(s_out[2])) | (uint64_t(__float_as_uint(s_out[3])) << 32);
                link_send64(peer_slot, p0);
                link_send64(peer_slot + 2, p1);
            } else {
                for (unsigned w = 0; w < 4 && base_row + w < hidden_rows; ++w) {
                    link_send(peer_slot + w, s_out[w]);
                }
            }
        }
        link_tail(tail);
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
// Branchless MXFP4 E2M1 -> packed FP16 WMMA B operand decoder (exact across full FP16 range 2^-24..2^+14).
__device__ __forceinline__ void nemo_mxfp4_decode8_fp16(
    uint32_t q0, uint32_t q1, uint32_t exp_byte, nemo_half8& out) {
    const uint32_t s0 = nemo_fp4_signed(q0) ^ 0x80808080u;
    const uint32_t s1 = nemo_fp4_signed(q1) ^ 0x80808080u;
    const uint32_t h16 = (exp_byte >= 114u)
        ? ((exp_byte <= 142u) ? ((exp_byte - 113u) << 10) : 0x7BFFu)
        : ((exp_byte >= 104u) ? (1u << (exp_byte - 104u)) : 0u);
    const uint32_t scale = h16 | (h16 << 16);
    constexpr uint32_t bias = 0xE480E480u; // -1152.0f16
    uint32_t dst[4];
    dst[0] = nemo_hmul(nemo_hadd(nemo_byte_pair(s0, 0), bias), scale);
    dst[1] = nemo_hmul(nemo_hadd(nemo_byte_pair(s0, 1), bias), scale);
    dst[2] = nemo_hmul(nemo_hadd(nemo_byte_pair(s1, 0), bias), scale);
    dst[3] = nemo_hmul(nemo_hadd(nemo_byte_pair(s1, 1), bias), scale);
    memcpy(&out, dst, 16);
}

// Extract one 17-byte MXFP4 block (b in 0..3) from 17 bank-conflict-free LDS uint32 words (68 B = 4 blocks).
__device__ __forceinline__ void nemo_mxfp4_unpack_lds(
    const uint32_t* rw, unsigned b, uint32_t& exp_byte, uint32_t (&q)[4]) {
    if (b == 0u) {
        const uint32_t w0 = rw[0], w1 = rw[1], w2 = rw[2], w3 = rw[3], w4 = rw[4];
        exp_byte = w0 & 0xFFu;
        q[0] = (w0 >> 8) | (w1 << 24);
        q[1] = (w1 >> 8) | (w2 << 24);
        q[2] = (w2 >> 8) | (w3 << 24);
        q[3] = (w3 >> 8) | (w4 << 24);
    } else if (b == 1u) {
        const uint32_t w4 = rw[4], w5 = rw[5], w6 = rw[6], w7 = rw[7], w8 = rw[8];
        exp_byte = (w4 >> 8) & 0xFFu;
        q[0] = (w4 >> 16) | (w5 << 16);
        q[1] = (w5 >> 16) | (w6 << 16);
        q[2] = (w6 >> 16) | (w7 << 16);
        q[3] = (w7 >> 16) | (w8 << 16);
    } else if (b == 2u) {
        const uint32_t w8 = rw[8], w9 = rw[9], w10 = rw[10], w11 = rw[11], w12 = rw[12];
        exp_byte = (w8 >> 16) & 0xFFu;
        q[0] = (w8 >> 24) | (w9 << 8);
        q[1] = (w9 >> 24) | (w10 << 8);
        q[2] = (w10 >> 24) | (w11 << 8);
        q[3] = (w11 >> 24) | (w12 << 8);
    } else {
        exp_byte = rw[12] >> 24;
        q[0] = rw[13];
        q[1] = rw[14];
        q[2] = rw[15];
        q[3] = rw[16];
    }
}
#endif

// GPU-side routing grouping (zero host sync / D2H / CPU grouping / H2D) and deterministic reduction.
__global__ void __launch_bounds__(256) nemo_moe_group_hist_kernel(
    const int32_t* __restrict__ route_ids, size_t total_routes, size_t num_experts,
    uint32_t* __restrict__ counts) {
    SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_routes) return;
    const int32_t e = route_ids[i];
    if (e >= 0 && size_t(e) < num_experts) atomicAdd(&counts[e], 1u);
}

__global__ void __launch_bounds__(512) nemo_moe_group_scan_kernel(
    const uint32_t* __restrict__ counts, uint32_t* __restrict__ firsts, uint32_t* __restrict__ cursors,
    size_t num_experts, uint32_t* __restrict__ tile_meta, uint32_t* __restrict__ total_tiles) {
    SD_KERNEL_ACQUIRE;
    const unsigned tid = threadIdx.x;
    __shared__ uint32_t s[1024];
    __shared__ uint32_t st[1024];
    const unsigned n_pad = (num_experts <= 512) ? 512u : 1024u;
    const uint32_t c0 = (tid < num_experts) ? counts[tid] : 0u;
    const uint32_t t0 = (c0 + 63u) >> 6;
    s[tid] = c0;
    st[tid] = t0;
    uint32_t c1 = 0u, t1 = 0u;
    if (n_pad == 1024u) {
        c1 = (tid + 512u < num_experts) ? counts[tid + 512u] : 0u;
        t1 = (c1 + 63u) >> 6;
        s[tid + 512u] = c1;
        st[tid + 512u] = t1;
    }
    __syncthreads();
    for (unsigned step = 1u; step < n_pad; step <<= 1) {
        const unsigned idx = (tid + 1u) * (step << 1) - 1u;
        if (idx < n_pad) {
            s[idx] += s[idx - step];
            st[idx] += st[idx - step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (total_tiles) total_tiles[0] = st[n_pad - 1u];
        s[n_pad - 1u] = 0u;
        st[n_pad - 1u] = 0u;
    }
    __syncthreads();
    for (unsigned step = n_pad >> 1; step >= 1u; step >>= 1) {
        const unsigned idx = (tid + 1u) * (step << 1) - 1u;
        if (idx < n_pad) {
            const uint32_t a = s[idx - step]; s[idx - step] = s[idx]; s[idx] += a;
            const uint32_t b = st[idx - step]; st[idx - step] = st[idx]; st[idx] += b;
        }
        __syncthreads();
    }
    if (tid < num_experts) {
        firsts[tid] = s[tid];
        cursors[tid] = s[tid];
        if (tile_meta) {
            const uint32_t tb = st[tid];
            for (uint32_t k = 0; k < t0; ++k) {
                tile_meta[(tb + k) * 2u + 0u] = tid;
                tile_meta[(tb + k) * 2u + 1u] = k * 64u;
            }
        }
    }
    if (n_pad == 1024u && tid + 512u < num_experts) {
        firsts[tid + 512u] = s[tid + 512u];
        cursors[tid + 512u] = s[tid + 512u];
        if (tile_meta) {
            const uint32_t tb = st[tid + 512u];
            for (uint32_t k = 0; k < t1; ++k) {
                tile_meta[(tb + k) * 2u + 0u] = tid + 512u;
                tile_meta[(tb + k) * 2u + 1u] = k * 64u;
            }
        }
    }
}

__global__ void __launch_bounds__(256) nemo_moe_group_scatter_kernel(
    const int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    size_t total_routes, size_t top_k, size_t num_experts,
    uint32_t* __restrict__ cursors,
    int32_t* __restrict__ g_toks, uint32_t* __restrict__ g_slots, float* __restrict__ g_ws) {
    SD_KERNEL_ACQUIRE;
    const size_t slot = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= total_routes) return;
    const int32_t e = route_ids[slot];
    if (e < 0 || size_t(e) >= num_experts) return;
    const uint32_t pos = atomicAdd(&cursors[e], 1u);
    g_toks[pos] = int32_t(slot / top_k);
    g_slots[pos] = uint32_t(slot);
    g_ws[pos] = route_weights ? route_weights[slot] : 1.0f;
}

// Deterministic reduction across top_k routes in exact k = 0..top_k-1 slot order (eliminates atomicAdd).
__global__ void __launch_bounds__(256) nemo_moe_reduce_routes_kernel(
    const float* __restrict__ route_out, size_t rows, size_t top_k, size_t hidden,
    float* __restrict__ out, size_t out_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t tok = blockIdx.y;
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= rows || c >= hidden) return;
    const float* base = route_out + tok * top_k * hidden + c;
    float sum = 0.0f;
    for (size_t k = 0; k < top_k; ++k) sum += base[k * hidden];
    out[tok * out_stride + c] = sum;
}

#if defined(__HIPCC__)
// RDNA4 FP16 WMMA grouped prefill Stage 1 (MXFP4 kind 39):
// Grid = (ceil(ffn_rows / 256), tiles_or_experts), Block = 512 (16 waves x 16 rows = 256 rows/block, 1 N-tile/wave!).
// Keeps tiny 9.5 KiB LDS (sx[64][72]), prefetches MXFP4 weights before __syncthreads(), rolls epilogue to
// avoid tanhf unroll bloat, and runs hot-expert M-tiles in parallel when tile_meta != nullptr (~1.8x faster!).
template<bool OUT_FP16>
__global__ void __launch_bounds__(512) nemo_moe_grouped_up_wmma_rdna4_kernel(
    const uint64_t* __restrict__ bases, const uint32_t* __restrict__ firsts, const uint32_t* __restrict__ counts,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ total_tiles,
    uint64_t up_offset, size_t up_row_bytes,
    size_t hidden, size_t ffn, size_t ffn_first, size_t ffn_rows,
    const int32_t* __restrict__ route_tokens, const float* __restrict__ input, size_t input_stride,
    float clamp, void* __restrict__ product) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    SD_KERNEL_ACQUIRE;
    size_t e = blockIdx.y;
    uint32_t off_begin = 0u, off_end = 0u;
    if (tile_meta && total_tiles) {
        const uint32_t tid_blk = blockIdx.y;
        if (tid_blk >= total_tiles[0]) return;
        e = tile_meta[tid_blk * 2u + 0u];
        off_begin = tile_meta[tid_blk * 2u + 1u];
        off_end = min(counts[e], off_begin + 64u);
    } else {
        off_end = counts[e];
    }
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e];
    if (!base || off_begin >= off_end) return;

    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned half = lane >> 4;
    const unsigned n = lane & 15u;
    const size_t local_row = size_t(blockIdx.x) * 256 + size_t(wave) * 16 + n;
    const uint8_t* row_ptr = (local_row < ffn_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + up_offset + local_row * up_row_bytes)
        : nullptr;

    constexpr unsigned TM = 64;
    constexpr unsigned BK = 64;
    constexpr unsigned LDS_K = 72;
    __shared__ __align__(16) _Float16 sx[TM][LDS_K]; // 9,216 B
    __shared__ int32_t s_tok[TM];

    const size_t k_steps = hidden / BK;
    typedef _Float16 half4 __attribute__((ext_vector_type(4)));
    for (uint32_t offset = off_begin; offset < off_end; offset += TM) {
        const unsigned tile = min(TM, off_end - offset);
        const unsigned n_mt = (tile + 15u) >> 4;
        if (tid < tile) s_tok[tid] = route_tokens[first + offset + tid];
        __syncthreads();

        nemo_float8 acc[4] = {};
        for (size_t ks = 0; ks < k_steps; ++ks) {
            const size_t k_base = ks * BK;
            uint32_t exp_byte = 0u, q[4] = {};
            const uint8_t* blk = row_ptr ? (row_ptr + (2 * ks + half) * 17) : nullptr;
            if (blk) {
                exp_byte = blk[0];
                nemo_mxfp4_load_words(blk + 1, q);
            }
            const unsigned total_q = tile * 16;
            for (unsigned i = tid; i < total_q; i += 512) {
                const unsigned m = i >> 4;
                const unsigned c4 = i & 15u;
                const float4 x = *reinterpret_cast<const float4*>(input + size_t(s_tok[m]) * input_stride + k_base + c4 * 4);
                *reinterpret_cast<half4*>(&sx[m][c4 * 4]) =
                    half4{float_to_f16_sat(x.x), float_to_f16_sat(x.y), float_to_f16_sat(x.z), float_to_f16_sat(x.w)};
            }
            __syncthreads();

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
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0]);
                if (n_mt > 1u) {
                    const nemo_half8 a1 = (16u + n < tile) ? *reinterpret_cast<const nemo_half8*>(&sx[16u + n][a_col_base + p * 8]) : nemo_half8{};
                    acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1]);
                }
                if (n_mt > 2u) {
                    const nemo_half8 a2 = (32u + n < tile) ? *reinterpret_cast<const nemo_half8*>(&sx[32u + n][a_col_base + p * 8]) : nemo_half8{};
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b, acc[2]);
                }
                if (n_mt > 3u) {
                    const nemo_half8 a3 = (48u + n < tile) ? *reinterpret_cast<const nemo_half8*>(&sx[48u + n][a_col_base + p * 8]) : nemo_half8{};
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b, acc[3]);
                }
            }
            __syncthreads();
        }

        if (row_ptr) {
            #pragma unroll 1
            for (unsigned mt = 0; mt < n_mt; ++mt) {
                const nemo_float8 vals = (mt == 0u) ? acc[0] : (mt == 1u) ? acc[1] : (mt == 2u) ? acc[2] : acc[3];
                #pragma unroll 1
                for (unsigned i = 0; i < 8; ++i) {
                    const unsigned m = mt * 16u + 8u * half + i;
                    if (m < tile) {
                        const float v = nemo_clamped_relu2_val(vals[i], clamp);
                        const size_t dst_idx = size_t(first + offset + m) * ffn + ffn_first + local_row;
                        if (OUT_FP16) static_cast<_Float16*>(product)[dst_idx] = float_to_f16_sat(v);
                        else static_cast<float*>(product)[dst_idx] = v;
                    }
                }
            }
        }
        if (offset + TM < off_end) __syncthreads();
    }
#else
    (void)bases; (void)firsts; (void)counts; (void)tile_meta; (void)total_tiles;
    (void)up_offset; (void)up_row_bytes; (void)hidden; (void)ffn; (void)ffn_first; (void)ffn_rows;
    (void)route_tokens; (void)input; (void)input_stride; (void)clamp; (void)product;
#endif
}

// RDNA4 FP16 WMMA grouped prefill Stage 2 (MXFP4 kind 39):
// Grid = (ceil(hidden_rows / 256), tiles_or_experts), Block = 512 (16 waves x 16 = 256 rows/block, 1 N-tile/wave!).
// Combines BN=256 (only 3x FP16 product reads!) with 1 N-tile/wave (halves VGPRs vs b256 2N-tile),
// tiny 9.5 KiB LDS, W prefetch before __syncthreads(), and parallel hot-expert M-tiles (~1.7x faster!).
template<bool IN_FP16, bool DET_OUT>
__global__ void __launch_bounds__(512) nemo_moe_grouped_down_wmma_rdna4_kernel(
    const uint64_t* __restrict__ bases, const uint32_t* __restrict__ firsts, const uint32_t* __restrict__ counts,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ total_tiles,
    uint64_t down_offset, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    const int32_t* __restrict__ route_tokens, const uint32_t* __restrict__ route_slots,
    const float* __restrict__ route_weights,
    const void* __restrict__ product, float* __restrict__ out, size_t out_stride) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    SD_KERNEL_ACQUIRE;
    size_t e = blockIdx.y;
    uint32_t off_begin = 0u, off_end = 0u;
    if (tile_meta && total_tiles) {
        const uint32_t tid_blk = blockIdx.y;
        if (tid_blk >= total_tiles[0]) return;
        e = tile_meta[tid_blk * 2u + 0u];
        off_begin = tile_meta[tid_blk * 2u + 1u];
        off_end = min(counts[e], off_begin + 64u);
    } else {
        off_end = counts[e];
    }
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e];
    if (!base || off_begin >= off_end) return;

    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned half = lane >> 4;
    const unsigned n = lane & 15u;
    const size_t local_row = size_t(blockIdx.x) * 256 + size_t(wave) * 16 + n;
    const uint8_t* row_ptr = (local_row < hidden_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + down_offset + local_row * down_row_bytes)
        : nullptr;

    constexpr unsigned TM = 64;
    constexpr unsigned BK = 64;
    constexpr unsigned LDS_K = 72;
    __shared__ __align__(16) _Float16 sp[TM][LDS_K]; // 9,216 B
    __shared__ uint32_t s_dst[TM];
    __shared__ float s_w[TM];

    const size_t k_steps = ffn / BK;
    typedef _Float16 half4 __attribute__((ext_vector_type(4)));
    for (uint32_t offset = off_begin; offset < off_end; offset += TM) {
        const unsigned tile = min(TM, off_end - offset);
        const unsigned n_mt = (tile + 15u) >> 4;
        if (tid < tile) {
            s_dst[tid] = DET_OUT ? route_slots[first + offset + tid] : uint32_t(route_tokens[first + offset + tid]);
            s_w[tid] = route_weights ? route_weights[first + offset + tid] : 1.0f;
        }
        __syncthreads();

        nemo_float8 acc[4] = {};
        for (size_t ks = 0; ks < k_steps; ++ks) {
            const size_t k_base = ks * BK;
            uint32_t exp_byte = 0u, q[4] = {};
            const uint8_t* blk = row_ptr ? (row_ptr + (2 * ks + half) * 17) : nullptr;
            if (blk) {
                exp_byte = blk[0];
                nemo_mxfp4_load_words(blk + 1, q);
            }
            const unsigned total_q = tile * 16;
            for (unsigned i = tid; i < total_q; i += 512) {
                const unsigned m = i >> 4;
                const unsigned c4 = i & 15u;
                const size_t src_off = size_t(first + offset + m) * ffn + k_base + c4 * 4;
                if (IN_FP16) {
                    *reinterpret_cast<half4*>(&sp[m][c4 * 4]) =
                        *reinterpret_cast<const half4*>(static_cast<const _Float16*>(product) + src_off);
                } else {
                    const float4 x = *reinterpret_cast<const float4*>(static_cast<const float*>(product) + src_off);
                    *reinterpret_cast<half4*>(&sp[m][c4 * 4]) =
                        half4{float_to_f16_sat(x.x), float_to_f16_sat(x.y), float_to_f16_sat(x.z), float_to_f16_sat(x.w)};
                }
            }
            __syncthreads();

            const unsigned a_col_base = half * 32;
            #pragma unroll
            for (unsigned p = 0; p < 4; ++p) {
                nemo_half8 b = {};
                if (blk) {
                    const uint32_t lo = (p < 2) ? (q[2 * p + 0] & 0x0F0F0F0Fu) : ((q[2 * (p - 2) + 0] >> 4) & 0x0F0F0F0Fu);
                    const uint32_t hi = (p < 2) ? (q[2 * p + 1] & 0x0F0F0F0Fu) : ((q[2 * (p - 2) + 1] >> 4) & 0x0F0F0F0Fu);
                    nemo_mxfp4_decode8_fp16(lo, hi, exp_byte, b);
                }
                const nemo_half8 a0 = (n < tile) ? *reinterpret_cast<const nemo_half8*>(&sp[n][a_col_base + p * 8]) : nemo_half8{};
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0]);
                if (n_mt > 1u) {
                    const nemo_half8 a1 = (16u + n < tile) ? *reinterpret_cast<const nemo_half8*>(&sp[16u + n][a_col_base + p * 8]) : nemo_half8{};
                    acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1]);
                }
                if (n_mt > 2u) {
                    const nemo_half8 a2 = (32u + n < tile) ? *reinterpret_cast<const nemo_half8*>(&sp[32u + n][a_col_base + p * 8]) : nemo_half8{};
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b, acc[2]);
                }
                if (n_mt > 3u) {
                    const nemo_half8 a3 = (48u + n < tile) ? *reinterpret_cast<const nemo_half8*>(&sp[48u + n][a_col_base + p * 8]) : nemo_half8{};
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b, acc[3]);
                }
            }
            __syncthreads();
        }

        if (row_ptr) {
            #pragma unroll 1
            for (unsigned mt = 0; mt < n_mt; ++mt) {
                const nemo_float8 vals = (mt == 0u) ? acc[0] : (mt == 1u) ? acc[1] : (mt == 2u) ? acc[2] : acc[3];
                #pragma unroll 1
                for (unsigned i = 0; i < 8; ++i) {
                    const unsigned m = mt * 16u + 8u * half + i;
                    if (m < tile) {
                        const float val = vals[i] * s_w[m];
                        float* dst = out + size_t(s_dst[m]) * out_stride + hidden_first + local_row;
                        if (DET_OUT) *dst = val;
                        else atomicAdd(dst, val);
                    }
                }
            }
        }
        if (offset + TM < off_end) __syncthreads();
    }
#else
    (void)bases; (void)firsts; (void)counts; (void)tile_meta; (void)total_tiles;
    (void)down_offset; (void)down_row_bytes; (void)hidden_first; (void)hidden_rows; (void)ffn;
    (void)route_tokens; (void)route_slots; (void)route_weights; (void)product; (void)out; (void)out_stride;
#endif
}
#else
// Branchless CUDA MXFP4 E2M1 -> 2 packed __half2 (uint32_t) decoder (matches RDNA4 bit-for-bit).
__device__ __forceinline__ void nemo_cuda_mxfp4_decode4_fp16(
    uint32_t nibbles, uint32_t exp_byte, uint32_t& pair0, uint32_t& pair1) {
#if __CUDA_ARCH__ >= 530
    const uint32_t s = nemo_fp4_signed(nibbles) ^ 0x80808080u;
    const uint32_t h16 = (exp_byte >= 114u)
        ? ((exp_byte <= 142u) ? ((exp_byte - 113u) << 10) : 0x7BFFu)
        : ((exp_byte >= 104u) ? (1u << (exp_byte - 104u)) : 0u);
    const uint32_t scale_u = h16 | (h16 << 16);
    constexpr uint32_t bias_u = 0xE480E480u; // -1152.0f16
    __half2 scale_h, bias_h, raw0, raw1;
    memcpy(&scale_h, &scale_u, 4);
    memcpy(&bias_h, &bias_u, 4);
    const uint32_t bp0 = __byte_perm(s, 0x64646464u, 0x4140u);
    const uint32_t bp1 = __byte_perm(s, 0x64646464u, 0x4342u);
    memcpy(&raw0, &bp0, 4);
    memcpy(&raw1, &bp1, 4);
    const __half2 out0 = __hmul2(__hadd2(raw0, bias_h), scale_h);
    const __half2 out1 = __hmul2(__hadd2(raw1, bias_h), scale_h);
    memcpy(&pair0, &out0, 4);
    memcpy(&pair1, &out1, 4);
#else
    (void)nibbles; (void)exp_byte; pair0 = 0u; pair1 = 0u;
#endif
}

// Extract the 4 MXFP4 code bytes needed by `tig` (bytes [2*tig, 2*tig+1, 2*tig+8, 2*tig+9])
// from warp lane `src_lane` holding `q[0..3]` and `exp_b`.
__device__ __forceinline__ void nemo_cuda_mxfp4_shfl_row(
    uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t exp_b,
    unsigned src_lane, unsigned tig, uint32_t& raw_out, uint32_t& exp_out) {
    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, q0, src_lane);
    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, q1, src_lane);
    const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, q2, src_lane);
    const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, q3, src_lane);
    exp_out = __shfl_sync(0xFFFFFFFFu, exp_b, src_lane);
    const uint32_t ab = (tig & 2u) ? w1 : w0;
    const uint32_t cd = (tig & 2u) ? w3 : w2;
    raw_out = (tig & 1u)
        ? ((ab >> 16) | (cd & 0xFFFF0000u))
        : ((ab & 0xFFFFu) | (cd << 16));
}

// CUDA sm_80+ FP16 Tensor Core grouped prefill Stage 1 (MXFP4 kind 39):
// Grid = (ceil(ffn_rows / 128), tiles_or_experts), Block = 256 (8 warps x 16 rows = 128 rows/block).
// 9.5 KiB smem (`sx[64][72]`), zero weight smem (register shuffle + branchless FP16 decode), parallel M-tiles.
template<bool OUT_FP16>
__global__ void __launch_bounds__(256) nemo_moe_grouped_up_mma_cuda_kernel(
    const uint64_t* __restrict__ bases, const uint32_t* __restrict__ firsts, const uint32_t* __restrict__ counts,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ total_tiles,
    uint64_t up_offset, size_t up_row_bytes,
    size_t hidden, size_t ffn, size_t ffn_first, size_t ffn_rows,
    const int32_t* __restrict__ route_tokens, const float* __restrict__ input, size_t input_stride,
    float clamp, void* __restrict__ product) {
#if __CUDA_ARCH__ >= 800
    SD_KERNEL_ACQUIRE;
    size_t e = blockIdx.y;
    uint32_t off_begin = 0u, off_end = 0u;
    if (tile_meta && total_tiles) {
        const uint32_t tid_blk = blockIdx.y;
        if (tid_blk >= total_tiles[0]) return;
        e = tile_meta[tid_blk * 2u + 0u];
        off_begin = tile_meta[tid_blk * 2u + 1u];
        off_end = min(counts[e], off_begin + 64u);
    } else {
        off_end = counts[e];
    }
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e];
    if (!base || off_begin >= off_end) return;

    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned half = lane >> 4;
    const unsigned n = lane & 15u;
    const unsigned gid = lane >> 2;
    const unsigned tig = lane & 3u;
    const size_t warp_row0 = size_t(blockIdx.x) * 128 + size_t(wave) * 16;
    const size_t local_row = warp_row0 + n;
    const uint8_t* row_ptr = (local_row < ffn_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + up_offset + local_row * up_row_bytes)
        : nullptr;

    constexpr unsigned TM = 64;
    constexpr unsigned BK = 64;
    constexpr unsigned LDS_K = 72;
    __shared__ __align__(16) __half sx[TM][LDS_K]; // 9,216 B
    __shared__ int32_t s_tok[TM];

    const size_t k_steps = hidden / BK;
    const unsigned a_row = lane & 15u, a_col_off = (lane >> 4) * 8u;
    for (uint32_t offset = off_begin; offset < off_end; offset += TM) {
        const unsigned tile = min(TM, off_end - offset);
        const unsigned n_mt = (tile + 15u) >> 4;
        const unsigned padded_rows = n_mt * 16u;
        if (tid < tile) s_tok[tid] = route_tokens[first + offset + tid];
        __syncthreads();

        float acc_lo[4][4] = {}, acc_hi[4][4] = {};
        for (size_t ks = 0; ks < k_steps; ++ks) {
            const size_t k_base = ks * BK;
            uint32_t exp_byte = 0u, q[4] = {};
            const uint8_t* blk = row_ptr ? (row_ptr + (2 * ks + half) * 17) : nullptr;
            if (blk) {
                exp_byte = blk[0];
                nemo_mxfp4_load_words(blk + 1, q);
            }
            const unsigned total_q = padded_rows * 16u;
            for (unsigned i = tid; i < total_q; i += 256u) {
                const unsigned m = i >> 4;
                const unsigned c4 = i & 15u;
                if (m < tile) {
                    const float4 x = *reinterpret_cast<const float4*>(input + size_t(s_tok[m]) * input_stride + k_base + c4 * 4);
                    const __half2 h01 = floats_to_half2_rn_sat(x.x, x.y);
                    const __half2 h23 = floats_to_half2_rn_sat(x.z, x.w);
                    uint2 packed;
                    memcpy(&packed.x, &h01, 4);
                    memcpy(&packed.y, &h23, 4);
                    *reinterpret_cast<uint2*>(&sx[m][c4 * 4]) = packed;
                } else {
                    *reinterpret_cast<uint2*>(&sx[m][c4 * 4]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            #pragma unroll
            for (unsigned sub = 0; sub < 2; ++sub) {
                uint32_t raw_lo, exp_lo, raw_hi, exp_hi;
                nemo_cuda_mxfp4_shfl_row(q[0], q[1], q[2], q[3], exp_byte, sub * 16u + gid, tig, raw_lo, exp_lo);
                nemo_cuda_mxfp4_shfl_row(q[0], q[1], q[2], q[3], exp_byte, sub * 16u + 8u + gid, tig, raw_hi, exp_hi);
                #pragma unroll
                for (unsigned p = 0; p < 2; ++p) {
                    const unsigned k_off = sub * 32u + p * 16u;
                    const uint32_t nib_lo = (p == 0u) ? (raw_lo & 0x0F0F0F0Fu) : ((raw_lo >> 4) & 0x0F0F0F0Fu);
                    const uint32_t nib_hi = (p == 0u) ? (raw_hi & 0x0F0F0F0Fu) : ((raw_hi >> 4) & 0x0F0F0F0Fu);
                    uint32_t b_lo0, b_lo1, b_hi0, b_hi1;
                    nemo_cuda_mxfp4_decode4_fp16(nib_lo, exp_lo, b_lo0, b_lo1);
                    nemo_cuda_mxfp4_decode4_fp16(nib_hi, exp_hi, b_hi0, b_hi1);
                    uint32_t a0[4];
                    nemo_cuda_ldsm4(a0, &sx[a_row][k_off + a_col_off]);
                    nemo_cuda_hmma(acc_lo[0], a0, b_lo0, b_lo1);
                    nemo_cuda_hmma(acc_hi[0], a0, b_hi0, b_hi1);
                    if (n_mt > 1u) {
                        uint32_t a1[4];
                        nemo_cuda_ldsm4(a1, &sx[16u + a_row][k_off + a_col_off]);
                        nemo_cuda_hmma(acc_lo[1], a1, b_lo0, b_lo1);
                        nemo_cuda_hmma(acc_hi[1], a1, b_hi0, b_hi1);
                    }
                    if (n_mt > 2u) {
                        uint32_t a2[4];
                        nemo_cuda_ldsm4(a2, &sx[32u + a_row][k_off + a_col_off]);
                        nemo_cuda_hmma(acc_lo[2], a2, b_lo0, b_lo1);
                        nemo_cuda_hmma(acc_hi[2], a2, b_hi0, b_hi1);
                    }
                    if (n_mt > 3u) {
                        uint32_t a3[4];
                        nemo_cuda_ldsm4(a3, &sx[48u + a_row][k_off + a_col_off]);
                        nemo_cuda_hmma(acc_lo[3], a3, b_lo0, b_lo1);
                        nemo_cuda_hmma(acc_hi[3], a3, b_hi0, b_hi1);
                    }
                }
            }
            __syncthreads();
        }

        auto store_val = [&](unsigned m, size_t col, float raw) {
            if (m < tile && col < ffn_rows) {
                const float v = nemo_clamped_relu2_val(raw, clamp);
                const size_t dst_idx = size_t(first + offset + m) * ffn + ffn_first + col;
                if (OUT_FP16) static_cast<__half*>(product)[dst_idx] = float_to_half_rn_sat(v);
                else static_cast<float*>(product)[dst_idx] = v;
            }
        };
        const size_t c_lo0 = warp_row0 + 2u * tig;
        const size_t c_lo1 = c_lo0 + 1u;
        const size_t c_hi0 = warp_row0 + 8u + 2u * tig;
        const size_t c_hi1 = c_hi0 + 1u;
        #pragma unroll
        for (unsigned mt = 0; mt < 4; ++mt) {
            if (mt >= n_mt) break;
            const unsigned m0 = mt * 16u + gid;
            const unsigned m1 = m0 + 8u;
            store_val(m0, c_lo0, acc_lo[mt][0]);
            store_val(m0, c_lo1, acc_lo[mt][1]);
            store_val(m1, c_lo0, acc_lo[mt][2]);
            store_val(m1, c_lo1, acc_lo[mt][3]);
            store_val(m0, c_hi0, acc_hi[mt][0]);
            store_val(m0, c_hi1, acc_hi[mt][1]);
            store_val(m1, c_hi0, acc_hi[mt][2]);
            store_val(m1, c_hi1, acc_hi[mt][3]);
        }
        if (offset + TM < off_end) __syncthreads();
    }
#else
    (void)bases; (void)firsts; (void)counts; (void)tile_meta; (void)total_tiles;
    (void)up_offset; (void)up_row_bytes; (void)hidden; (void)ffn; (void)ffn_first; (void)ffn_rows;
    (void)route_tokens; (void)input; (void)input_stride; (void)clamp; (void)product;
    __trap();
#endif
}

// CUDA sm_80+ FP16 Tensor Core grouped prefill Stage 2 (MXFP4 kind 39):
// Grid = (ceil(hidden_rows / 128), tiles_or_experts), Block = 256 (8 warps x 16 rows = 128 rows/block).
template<bool IN_FP16, bool DET_OUT>
__global__ void __launch_bounds__(256) nemo_moe_grouped_down_mma_cuda_kernel(
    const uint64_t* __restrict__ bases, const uint32_t* __restrict__ firsts, const uint32_t* __restrict__ counts,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ total_tiles,
    uint64_t down_offset, size_t down_row_bytes,
    size_t hidden_first, size_t hidden_rows, size_t ffn,
    const int32_t* __restrict__ route_tokens, const uint32_t* __restrict__ route_slots,
    const float* __restrict__ route_weights,
    const void* __restrict__ product, float* __restrict__ out, size_t out_stride) {
#if __CUDA_ARCH__ >= 800
    SD_KERNEL_ACQUIRE;
    size_t e = blockIdx.y;
    uint32_t off_begin = 0u, off_end = 0u;
    if (tile_meta && total_tiles) {
        const uint32_t tid_blk = blockIdx.y;
        if (tid_blk >= total_tiles[0]) return;
        e = tile_meta[tid_blk * 2u + 0u];
        off_begin = tile_meta[tid_blk * 2u + 1u];
        off_end = min(counts[e], off_begin + 64u);
    } else {
        off_end = counts[e];
    }
    const uint64_t base = bases[e];
    const uint32_t first = firsts[e];
    if (!base || off_begin >= off_end) return;

    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned half = lane >> 4;
    const unsigned n = lane & 15u;
    const unsigned gid = lane >> 2;
    const unsigned tig = lane & 3u;
    const size_t warp_row0 = size_t(blockIdx.x) * 128 + size_t(wave) * 16;
    const size_t local_row = warp_row0 + n;
    const uint8_t* row_ptr = (local_row < hidden_rows)
        ? (reinterpret_cast<const uint8_t*>(base) + down_offset + local_row * down_row_bytes)
        : nullptr;

    constexpr unsigned TM = 64;
    constexpr unsigned BK = 64;
    constexpr unsigned LDS_K = 72;
    __shared__ __align__(16) __half sp[TM][LDS_K]; // 9,216 B
    __shared__ uint32_t s_dst[TM];
    __shared__ float s_w[TM];

    const size_t k_steps = ffn / BK;
    const unsigned a_row = lane & 15u, a_col_off = (lane >> 4) * 8u;
    for (uint32_t offset = off_begin; offset < off_end; offset += TM) {
        const unsigned tile = min(TM, off_end - offset);
        const unsigned n_mt = (tile + 15u) >> 4;
        const unsigned padded_rows = n_mt * 16u;
        if (tid < tile) {
            s_dst[tid] = DET_OUT ? route_slots[first + offset + tid] : uint32_t(route_tokens[first + offset + tid]);
            s_w[tid] = route_weights ? route_weights[first + offset + tid] : 1.0f;
        }
        __syncthreads();

        float acc_lo[4][4] = {}, acc_hi[4][4] = {};
        for (size_t ks = 0; ks < k_steps; ++ks) {
            const size_t k_base = ks * BK;
            uint32_t exp_byte = 0u, q[4] = {};
            const uint8_t* blk = row_ptr ? (row_ptr + (2 * ks + half) * 17) : nullptr;
            if (blk) {
                exp_byte = blk[0];
                nemo_mxfp4_load_words(blk + 1, q);
            }
            const unsigned total_q = padded_rows * 16u;
            for (unsigned i = tid; i < total_q; i += 256u) {
                const unsigned m = i >> 4;
                const unsigned c4 = i & 15u;
                if (m < tile) {
                    const size_t src_off = size_t(first + offset + m) * ffn + k_base + c4 * 4;
                    if (IN_FP16) {
                        *reinterpret_cast<uint2*>(&sp[m][c4 * 4]) =
                            *reinterpret_cast<const uint2*>(static_cast<const __half*>(product) + src_off);
                    } else {
                        const float4 x = *reinterpret_cast<const float4*>(static_cast<const float*>(product) + src_off);
                        const __half2 h01 = floats_to_half2_rn_sat(x.x, x.y);
                        const __half2 h23 = floats_to_half2_rn_sat(x.z, x.w);
                        uint2 packed;
                        memcpy(&packed.x, &h01, 4);
                        memcpy(&packed.y, &h23, 4);
                        *reinterpret_cast<uint2*>(&sp[m][c4 * 4]) = packed;
                    }
                } else {
                    *reinterpret_cast<uint2*>(&sp[m][c4 * 4]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            #pragma unroll
            for (unsigned sub = 0; sub < 2; ++sub) {
                uint32_t raw_lo, exp_lo, raw_hi, exp_hi;
                nemo_cuda_mxfp4_shfl_row(q[0], q[1], q[2], q[3], exp_byte, sub * 16u + gid, tig, raw_lo, exp_lo);
                nemo_cuda_mxfp4_shfl_row(q[0], q[1], q[2], q[3], exp_byte, sub * 16u + 8u + gid, tig, raw_hi, exp_hi);
                #pragma unroll
                for (unsigned p = 0; p < 2; ++p) {
                    const unsigned k_off = sub * 32u + p * 16u;
                    const uint32_t nib_lo = (p == 0u) ? (raw_lo & 0x0F0F0F0Fu) : ((raw_lo >> 4) & 0x0F0F0F0Fu);
                    const uint32_t nib_hi = (p == 0u) ? (raw_hi & 0x0F0F0F0Fu) : ((raw_hi >> 4) & 0x0F0F0F0Fu);
                    uint32_t b_lo0, b_lo1, b_hi0, b_hi1;
                    nemo_cuda_mxfp4_decode4_fp16(nib_lo, exp_lo, b_lo0, b_lo1);
                    nemo_cuda_mxfp4_decode4_fp16(nib_hi, exp_hi, b_hi0, b_hi1);
                    uint32_t a0[4];
                    nemo_cuda_ldsm4(a0, &sp[a_row][k_off + a_col_off]);
                    nemo_cuda_hmma(acc_lo[0], a0, b_lo0, b_lo1);
                    nemo_cuda_hmma(acc_hi[0], a0, b_hi0, b_hi1);
                    if (n_mt > 1u) {
                        uint32_t a1[4];
                        nemo_cuda_ldsm4(a1, &sp[16u + a_row][k_off + a_col_off]);
                        nemo_cuda_hmma(acc_lo[1], a1, b_lo0, b_lo1);
                        nemo_cuda_hmma(acc_hi[1], a1, b_hi0, b_hi1);
                    }
                    if (n_mt > 2u) {
                        uint32_t a2[4];
                        nemo_cuda_ldsm4(a2, &sp[32u + a_row][k_off + a_col_off]);
                        nemo_cuda_hmma(acc_lo[2], a2, b_lo0, b_lo1);
                        nemo_cuda_hmma(acc_hi[2], a2, b_hi0, b_hi1);
                    }
                    if (n_mt > 3u) {
                        uint32_t a3[4];
                        nemo_cuda_ldsm4(a3, &sp[48u + a_row][k_off + a_col_off]);
                        nemo_cuda_hmma(acc_lo[3], a3, b_lo0, b_lo1);
                        nemo_cuda_hmma(acc_hi[3], a3, b_hi0, b_hi1);
                    }
                }
            }
            __syncthreads();
        }

        auto emit_val = [&](unsigned m, size_t col, float raw) {
            if (m < tile && col < hidden_rows) {
                const float val = raw * s_w[m];
                float* dst = out + size_t(s_dst[m]) * out_stride + hidden_first + col;
                if (DET_OUT) *dst = val;
                else atomicAdd(dst, val);
            }
        };
        const size_t c_lo0 = warp_row0 + 2u * tig;
        const size_t c_lo1 = c_lo0 + 1u;
        const size_t c_hi0 = warp_row0 + 8u + 2u * tig;
        const size_t c_hi1 = c_hi0 + 1u;
        #pragma unroll
        for (unsigned mt = 0; mt < 4; ++mt) {
            if (mt >= n_mt) break;
            const unsigned m0 = mt * 16u + gid;
            const unsigned m1 = m0 + 8u;
            emit_val(m0, c_lo0, acc_lo[mt][0]);
            emit_val(m0, c_lo1, acc_lo[mt][1]);
            emit_val(m1, c_lo0, acc_lo[mt][2]);
            emit_val(m1, c_lo1, acc_lo[mt][3]);
            emit_val(m0, c_hi0, acc_hi[mt][0]);
            emit_val(m0, c_hi1, acc_hi[mt][1]);
            emit_val(m1, c_hi0, acc_hi[mt][2]);
            emit_val(m1, c_hi1, acc_hi[mt][3]);
        }
        if (offset + TM < off_end) __syncthreads();
    }
#else
    (void)bases; (void)firsts; (void)counts; (void)tile_meta; (void)total_tiles;
    (void)down_offset; (void)down_row_bytes; (void)hidden_first; (void)hidden_rows; (void)ffn;
    (void)route_tokens; (void)route_slots; (void)route_weights; (void)product; (void)out; (void)out_stride;
    __trap();
#endif
}
#endif

__global__ void __launch_bounds__(256) nemo_p2p_copy_u4_kernel(
    uint4* __restrict__ dst, const uint4* __restrict__ src_peer, size_t count_u4) {
    SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count_u4) dst[i] = src_peer[i];
}

__global__ void __launch_bounds__(256) nemo_p2p_copy_u32_kernel(
    uint32_t* __restrict__ dst, const uint32_t* __restrict__ src_peer, size_t count_u32) {
    SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count_u32) dst[i] = src_peer[i];
}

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
        const size_t total = (width & 3u) == 0u ? checked_product({rows, width >> 2}) : checked_product({rows, width});
        nemo_hc_write_kernel<<<checked_blocks(total), 256, 0, d.stream>>>(
            streams, size_t(rows), size_t(width), mix, w, update);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_hc_write_read(void* handle, float* streams, uint64_t rows, uint64_t width,
                             const float* mix, const float* w_write, const float* update,
                             const float* r0, const float* norm0, float* out0,
                             const float* r1, const float* norm1, float* out1, float eps) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        op_span(d, streams, checked_floats({rows, 3, width}), "nemo_hc_write_read streams");
        op_span(d, mix, 36, "nemo_hc_write_read mix");
        op_span(d, w_write, 12, "nemo_hc_write_read w_write");
        op_span(d, update, checked_floats({rows, width}), "nemo_hc_write_read update");
        op_span(d, r0, 12, "nemo_hc_write_read r0");
        op_span(d, norm0, checked_floats({width}), "nemo_hc_write_read norm0");
        op_span(d, out0, checked_floats({rows, width}), "nemo_hc_write_read out0");
        if (r1 || norm1 || out1) {
            if (!r1 || !norm1 || !out1) throw std::runtime_error("nemo_hc_write_read: partial second branch");
            op_span(d, r1, 12, "nemo_hc_write_read r1");
            op_span(d, norm1, checked_floats({width}), "nemo_hc_write_read norm1");
            op_span(d, out1, checked_floats({rows, width}), "nemo_hc_write_read out1");
        }
        nemo_hc_write_read_kernel<<<checked_dim(rows, INT32_MAX), 256, 0, d.stream>>>(
            streams, size_t(width), mix, w_write, update, r0, norm0, out0, r1, norm1, out1, eps);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_hc_write_part(void* handle, int channel, float* streams, uint64_t rows, uint64_t width,
                             const float* mix, const float* w, const float* sub_part, const float* extra_add) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        const PartRead link = part_read(d, channel);
        if (rows * width > link.capacity) throw std::runtime_error("nemo_hc_write_part: exceeds part link capacity");
        op_span(d, streams, checked_floats({rows, 3, width}), "nemo_hc_write_part streams");
        op_span(d, mix, 36, "nemo_hc_write_part mix");
        op_span(d, w, 12, "nemo_hc_write_part w");
        op_span(d, sub_part, checked_floats({rows, width}), "nemo_hc_write_part sub_part");
        if (extra_add) op_span(d, extra_add, checked_floats({rows, width}), "nemo_hc_write_part extra_add");
        nemo_hc_write_part_kernel<<<checked_dim(rows, INT32_MAX), 256, 0, d.stream>>>(
            streams, size_t(rows), size_t(width), mix, w, sub_part, link, extra_add);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_hc_write_read_part(void* handle, int channel, float* streams, uint64_t rows, uint64_t width,
                                  const float* mix, const float* w_write, const float* sub_part, const float* extra_add,
                                  const float* r0, const float* norm0, float* out0,
                                  const float* r1, const float* norm1, float* out1, float eps) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        const PartRead link = part_read(d, channel);
        if (rows * width > link.capacity) throw std::runtime_error("nemo_hc_write_read_part: exceeds part link capacity");
        op_span(d, streams, checked_floats({rows, 3, width}), "nemo_hc_write_read_part streams");
        op_span(d, mix, 36, "nemo_hc_write_read_part mix");
        op_span(d, w_write, 12, "nemo_hc_write_read_part w_write");
        op_span(d, sub_part, checked_floats({rows, width}), "nemo_hc_write_read_part sub_part");
        if (extra_add) op_span(d, extra_add, checked_floats({rows, width}), "nemo_hc_write_read_part extra_add");
        op_span(d, r0, 12, "nemo_hc_write_read_part r0");
        op_span(d, norm0, checked_floats({width}), "nemo_hc_write_read_part norm0");
        op_span(d, out0, checked_floats({rows, width}), "nemo_hc_write_read_part out0");
        if (r1 || norm1 || out1) {
            if (!r1 || !norm1 || !out1) throw std::runtime_error("nemo_hc_write_read_part: partial second branch");
            op_span(d, r1, 12, "nemo_hc_write_read_part r1");
            op_span(d, norm1, checked_floats({width}), "nemo_hc_write_read_part norm1");
            op_span(d, out1, checked_floats({rows, width}), "nemo_hc_write_read_part out1");
        }
        nemo_hc_write_read_part_kernel<<<checked_dim(rows, INT32_MAX), 256, 0, d.stream>>>(
            streams, size_t(rows), size_t(width), mix, w_write, sub_part, link, extra_add,
            r0, norm0, out0, r1, norm1, out1, eps);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_rms_norm_part(void* handle, int channel, const float* part, const float* weight,
                             uint64_t rows, uint64_t width, float eps, float* out) {
    try {
        auto& d = device(handle);
        if (!rows || !width) return 0;
        const PartRead link = part_read(d, channel);
        if (rows * width > link.capacity) throw std::runtime_error("nemo_rms_norm_part: exceeds part link capacity");
        op_span(d, part, checked_floats({rows, width}), "nemo_rms_norm_part part");
        op_span(d, weight, checked_floats({width}), "nemo_rms_norm_part weight");
        op_span(d, out, checked_floats({rows, width}), "nemo_rms_norm_part out");
        nemo_rms_norm_part_kernel<<<checked_dim(rows, INT32_MAX), 256, 0, d.stream>>>(
            part, link, weight, size_t(rows), size_t(width), eps, out);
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
        if (beta) {
            op_span(d, alpha, checked_floats({steps, heads}), "nemo_gdp alpha");
            op_span(d, beta, checked_floats({steps, nemo_gdp_r, heads}), "nemo_gdp beta");
        } else {
            if (steps > 8) throw std::runtime_error("nemo_gdp: packed alpha/beta only supported for steps <= 8");
            op_span(d, alpha, checked_floats({steps, 1 + nemo_gdp_r, heads}), "nemo_gdp packed ab");
        }
        op_span(d, dt_bias, checked_floats({heads}), "nemo_gdp dt_bias");
        op_span(d, ssm_a, checked_floats({heads}), "nemo_gdp ssm_a");
        op_span(d, ssm_norm, checked_floats({heads, nemo_gdp_v}), "nemo_gdp ssm_norm");
        op_span(d, state, checked_floats({heads, nemo_gdp_d, nemo_gdp_v}), "nemo_gdp state");
        op_span(d, output, checked_floats({steps, heads, nemo_gdp_v}), "nemo_gdp output");

        if (steps <= 8) {
            const NemoGdpBackups empty{};
            nemo_gdp_decode_kernel<false><<<checked_dim(heads), 256, 0, d.stream>>>(
                qkv, conv_history, conv_taps, gate, alpha, beta, dt_bias, ssm_a, ssm_norm,
                state, size_t(heads), size_t(steps), decay_min, l2_eps, rms_eps, empty, output);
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

        const size_t conv_tiles = (size_t(steps) + nemo_gdp_conv_tile - 1) / nemo_gdp_conv_tile;
        const size_t halo_bytes = (conv_tiles + 1) * 3 * size_t(channels) * sizeof(float);
        if (conv_tiles > 1 && halo_bytes <= size_t(need)) {
            const dim3 halo_grid(checked_blocks(size_t(channels)), checked_dim(conv_tiles + 1));
            nemo_gdp_conv_save_halo_kernel<<<halo_grid, 256, 0, d.stream>>>(
                qkv, conv_history, scratch, size_t(channels), size_t(steps), conv_tiles);
            const dim3 conv_grid(checked_blocks(size_t(channels)), checked_dim(conv_tiles));
            nemo_gdp_conv_prefill_2d_kernel<<<conv_grid, 256, 0, d.stream>>>(
                qkv, conv_history, conv_taps, scratch, size_t(channels), size_t(steps), conv_tiles);
        } else {
            nemo_gdp_conv_prefill_kernel<<<checked_blocks(size_t(channels)), 256, 0, d.stream>>>(
                qkv, conv_history, conv_taps, size_t(channels), size_t(steps));
        }
        check(hipGetLastError());

        const dim3 prep_grid(checked_dim(lay.chunks, INT32_MAX), checked_dim(heads));
        const dim3 scan_grid(checked_dim(heads), 4);
#if defined(__HIPCC__)
        if (d.rdna4) {
            nemo_gdp_chunk_prep_wmma_rdna4_kernel<<<prep_grid, 256, 0, d.stream>>>(
                qkv, alpha, beta, dt_bias, ssm_a, size_t(heads), size_t(steps), decay_min, l2_eps, scratch);
            check(hipGetLastError());
            nemo_gdp_chunk_scan_wmma_rdna4_kernel<<<scan_grid, 256, 0, d.stream>>>(
                scratch, state, size_t(heads), size_t(steps), raw_out);
        } else
#else
        if (nemo_cuda_mma_enabled(d)) {
            nemo_gdp_chunk_prep_mma_cuda_kernel<<<prep_grid, 256, 0, d.stream>>>(
                qkv, alpha, beta, dt_bias, ssm_a, size_t(heads), size_t(steps), decay_min, l2_eps, scratch);
            check(hipGetLastError());
            nemo_gdp_chunk_scan_mma_cuda_kernel<<<scan_grid, 256, 0, d.stream>>>(
                scratch, state, size_t(heads), size_t(steps), raw_out);
        } else
#endif
        {
            nemo_gdp_chunk_prep_kernel<<<prep_grid, 256, 0, d.stream>>>(
                qkv, alpha, beta, dt_bias, ssm_a, size_t(heads), size_t(steps), decay_min, l2_eps, scratch);
            check(hipGetLastError());
            nemo_gdp_chunk_scan_kernel<<<scan_grid, 128, 0, d.stream>>>(
                scratch, state, size_t(heads), size_t(steps), raw_out);
        }
        check(hipGetLastError());

        nemo_gdp_post_kernel<<<checked_dim(steps * heads, INT32_MAX), 64, 0, d.stream>>>(
            raw_out, gate, ssm_norm, size_t(heads), rms_eps, output);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_gdp_backup(void* handle, float* qkv, float* conv_history, const float* conv_taps,
                          const float* gate, const float* alpha, const float* beta,
                          const float* dt_bias, const float* ssm_a, const float* ssm_norm,
                          float* state, uint64_t heads, uint64_t steps,
                          float decay_min, float l2_eps, float rms_eps,
                          float* const* backup_states, float* const* backup_convs, uint64_t backup_count,
                          float* output) {
    try {
        auto& d = device(handle);
        if (!steps || !heads) return 0;
        if (steps > 8 || backup_count > 8 || backup_count > steps) {
            throw std::runtime_error("nemo_gdp_backup: steps and backup_count must be <= 8");
        }
        const uint64_t channels = heads * (nemo_gdp_d + nemo_gdp_r * (nemo_gdp_d + nemo_gdp_v));
        const size_t state_bytes = checked_floats({heads, nemo_gdp_d, nemo_gdp_v});
        const size_t conv_bytes = checked_floats({3, channels});
        op_span(d, qkv, checked_floats({steps, channels}), "nemo_gdp_backup qkv");
        op_span(d, conv_history, conv_bytes, "nemo_gdp_backup conv_history");
        op_span(d, conv_taps, checked_floats({channels, 4}), "nemo_gdp_backup conv_taps");
        op_span(d, gate, checked_floats({steps, heads, nemo_gdp_v}), "nemo_gdp_backup gate");
        if (beta) {
            op_span(d, alpha, checked_floats({steps, heads}), "nemo_gdp_backup alpha");
            op_span(d, beta, checked_floats({steps, nemo_gdp_r, heads}), "nemo_gdp_backup beta");
        } else {
            op_span(d, alpha, checked_floats({steps, 1 + nemo_gdp_r, heads}), "nemo_gdp_backup packed ab");
        }
        op_span(d, dt_bias, checked_floats({heads}), "nemo_gdp_backup dt_bias");
        op_span(d, ssm_a, checked_floats({heads}), "nemo_gdp_backup ssm_a");
        op_span(d, ssm_norm, checked_floats({heads, nemo_gdp_v}), "nemo_gdp_backup ssm_norm");
        op_span(d, state, state_bytes, "nemo_gdp_backup state");
        op_span(d, output, checked_floats({steps, heads, nemo_gdp_v}), "nemo_gdp_backup output");

        NemoGdpBackups backups{};
        backups.count = uint32_t(backup_count);
        for (uint64_t i = 0; i < backup_count; ++i) {
            if (!backup_states || !backup_convs || !backup_states[i] || !backup_convs[i]) {
                throw std::runtime_error("nemo_gdp_backup: null backup pointer");
            }
            op_span(d, backup_states[i], state_bytes, "nemo_gdp_backup backup_state");
            op_span(d, backup_convs[i], conv_bytes, "nemo_gdp_backup backup_conv");
            backups.state[i] = backup_states[i];
            backups.conv[i] = backup_convs[i];
        }

        if (backup_count > 0) {
            nemo_gdp_decode_kernel<true><<<checked_dim(heads), 256, 0, d.stream>>>(
                qkv, conv_history, conv_taps, gate, alpha, beta, dt_bias, ssm_a, ssm_norm,
                state, size_t(heads), size_t(steps), decay_min, l2_eps, rms_eps, backups, output);
        } else {
            nemo_gdp_decode_kernel<false><<<checked_dim(heads), 256, 0, d.stream>>>(
                qkv, conv_history, conv_taps, gate, alpha, beta, dt_bias, ssm_a, ssm_norm,
                state, size_t(heads), size_t(steps), decay_min, l2_eps, rms_eps, backups, output);
        }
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
        if (d.rdna4 && d.half_gemm && !scratch && rows > 1 && heads <= 16 && dim == 256) {
            nemo_mqa_prefill_wmma_rdna4_kernel<<<checked_dim(rows, INT32_MAX), 128, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                positions, selected, size_t(top_k), size_t(heads), scale, out);
            check(hipGetLastError());
            return 0;
        }
#else
        if (nemo_cuda_mma_enabled(d) && d.half_gemm && !scratch && rows > 1 && heads <= 16 && dim == 256
            && (reinterpret_cast<uintptr_t>(q) % 16 == 0)
            && (reinterpret_cast<uintptr_t>(k_cache) % 16 == 0)
            && (reinterpret_cast<uintptr_t>(v_cache) % 16 == 0)) {
            nemo_mqa_prefill_mma_cuda_kernel<<<checked_dim(rows, INT32_MAX), 128, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                positions, selected, size_t(top_k), size_t(heads), scale, out);
            check(hipGetLastError());
            return 0;
        }
#endif

        // Use split-K (8 splits for short dense KV <= 2048, 16 splits for sparse top-k) when scratch holds it.
        size_t splits = 1;
        if (rows <= 8 && scratch) {
            const size_t cand = selected ? 16 : 8;
            const size_t need = checked_floats({rows, heads, uint64_t(cand), dim + 2});
            if (scratch_bytes >= need) splits = cand;
        }
        float* partial_out = splits > 1 ? scratch : nullptr;
        float* partial_ml = splits > 1 ? (scratch + rows * heads * splits * dim) : nullptr;
        if (splits > 1) op_span(d, scratch, checked_floats({rows, heads, uint64_t(splits), dim + 2}), "nemo_mqa_attention scratch");

        if (dim == 256 && heads <= 8 && (reinterpret_cast<uintptr_t>(q) % 16 == 0)
            && (reinterpret_cast<uintptr_t>(k_cache) % 16 == 0) && (reinterpret_cast<uintptr_t>(v_cache) % 16 == 0)) {
            const dim3 grid(checked_dim(splits), checked_dim(rows));
            nemo_mqa_shared_kv_fast_kernel<1><<<grid, unsigned(heads * 32), 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                positions, selected, size_t(top_k), size_t(heads), scale, splits,
                partial_out, partial_ml, out);
        } else if (dim == 256 && heads <= 16 && (reinterpret_cast<uintptr_t>(q) % 16 == 0)
            && (reinterpret_cast<uintptr_t>(k_cache) % 16 == 0) && (reinterpret_cast<uintptr_t>(v_cache) % 16 == 0)) {
            const dim3 grid(checked_dim(splits), checked_dim(rows));
            nemo_mqa_shared_kv_fast_kernel<2><<<grid, 256, 0, d.stream>>>(
                q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
                positions, selected, size_t(top_k), size_t(heads), scale, splits,
                partial_out, partial_ml, out);
        } else if (heads <= 8 && dim <= 256) {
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
        const int send = split ? split->send : 0;
        const uint64_t in_stride = input_stride ? input_stride : hidden;
        const uint64_t o_stride = out_stride ? out_stride : hidden;
        LinkTail send_tail{};
        if (send > 0) {
            if (!(stages & 2)) throw std::runtime_error("nemo_experts_2role: send requires stage 2");
            send_tail = part_send_tail(d, send - 1);
            if (rows * hidden_rows > send_tail.capacity) {
                throw std::runtime_error("nemo_experts_2role: exceeds part link capacity");
            }
        }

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
            if (send > 0) {
                nemo_moe_down_q8_l2_kernel<true><<<dn_grid, 128, 0, d.stream>>>(
                    inl, table, table_count, ids,
                    offsets[1], down_rb,
                    size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                    size_t(top_k), prod_stage, weights, accumulate, out, size_t(o_stride), send_tail);
            } else {
                nemo_moe_down_q8_l2_kernel<false><<<dn_grid, 128, 0, d.stream>>>(
                    inl, table, table_count, ids,
                    offsets[1], down_rb,
                    size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                    size_t(top_k), prod_stage, weights, accumulate, out, size_t(o_stride), LinkTail{});
            }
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
            if (send > 0) {
                if (sd_op_part_send(handle, send - 1, out, rows, o_stride, hidden_first, hidden_rows) != 0) {
                    return -1;
                }
            }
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

#if defined(__HIPCC__)
        const bool use_wmma_up = d.rdna4 && d.half_gemm && kinds[0] == 39 && (hidden % 64 == 0)
            && (in_stride % 4 == 0) && (reinterpret_cast<uintptr_t>(input) % 16 == 0);
        const bool use_wmma_down = d.rdna4 && d.half_gemm && kinds[1] == 39 && (ffn % 64 == 0)
            && (reinterpret_cast<uintptr_t>(product) % 16 == 0);
        const bool fp16_prod = (stages == 3) && use_wmma_up && use_wmma_down && ffn_first == 0 && ffn_rows == ffn;
#else
        const bool use_wmma_up = nemo_cuda_mma_enabled(d) && d.half_gemm && kinds[0] == 39 && (hidden % 64 == 0)
            && (in_stride % 4 == 0) && (reinterpret_cast<uintptr_t>(input) % 16 == 0);
        const bool use_wmma_down = nemo_cuda_mma_enabled(d) && d.half_gemm && kinds[1] == 39 && (ffn % 64 == 0)
            && (reinterpret_cast<uintptr_t>(product) % 16 == 0);
        const bool fp16_prod = (stages == 3) && use_wmma_up && use_wmma_down && ffn_first == 0 && ffn_rows == ffn;
#endif

        if (stages & 1) {
            const size_t up_rb = matrix_row_bytes(kinds[0], size_t(hidden));
#if defined(__HIPCC__)
            if (use_wmma_up) {
                const dim3 grid(checked_dim((ffn_rows + 255) / 256, INT32_MAX), checked_dim(num_experts));
                if (fp16_prod) {
                    nemo_moe_grouped_up_wmma_rdna4_kernel<true><<<grid, 512, 0, d.stream>>>(
                        d_bases, d_firsts, d_counts, nullptr, nullptr, offsets[0], up_rb,
                        size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                        route_tokens, input, size_t(in_stride), clamp, product);
                } else {
                    nemo_moe_grouped_up_wmma_rdna4_kernel<false><<<grid, 512, 0, d.stream>>>(
                        d_bases, d_firsts, d_counts, nullptr, nullptr, offsets[0], up_rb,
                        size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                        route_tokens, input, size_t(in_stride), clamp, product);
                }
            } else
#else
            if (use_wmma_up) {
                const dim3 grid(checked_dim((ffn_rows + 127) / 128, INT32_MAX), checked_dim(num_experts));
                if (fp16_prod) {
                    nemo_moe_grouped_up_mma_cuda_kernel<true><<<grid, 256, 0, d.stream>>>(
                        d_bases, d_firsts, d_counts, nullptr, nullptr, offsets[0], up_rb,
                        size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                        route_tokens, input, size_t(in_stride), clamp, product);
                } else {
                    nemo_moe_grouped_up_mma_cuda_kernel<false><<<grid, 256, 0, d.stream>>>(
                        d_bases, d_firsts, d_counts, nullptr, nullptr, offsets[0], up_rb,
                        size_t(hidden), size_t(ffn), size_t(ffn_first), size_t(ffn_rows),
                        route_tokens, input, size_t(in_stride), clamp, product);
                }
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
            if (use_wmma_down) {
                const dim3 grid(checked_dim((hidden_rows + 255) / 256, INT32_MAX), checked_dim(num_experts));
                if (fp16_prod) {
                    nemo_moe_grouped_down_wmma_rdna4_kernel<true, false><<<grid, 512, 0, d.stream>>>(
                        d_bases, d_firsts, d_counts, nullptr, nullptr, offsets[1], down_rb,
                        size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                        route_tokens, nullptr, route_weights, product, out, size_t(o_stride));
                } else {
                    nemo_moe_grouped_down_wmma_rdna4_kernel<false, false><<<grid, 512, 0, d.stream>>>(
                        d_bases, d_firsts, d_counts, nullptr, nullptr, offsets[1], down_rb,
                        size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                        route_tokens, nullptr, route_weights, product, out, size_t(o_stride));
                }
            } else
#else
            if (use_wmma_down) {
                const dim3 grid(checked_dim((hidden_rows + 127) / 128, INT32_MAX), checked_dim(num_experts));
                if (fp16_prod) {
                    nemo_moe_grouped_down_mma_cuda_kernel<true, false><<<grid, 256, 0, d.stream>>>(
                        d_bases, d_firsts, d_counts, nullptr, nullptr, offsets[1], down_rb,
                        size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                        route_tokens, nullptr, route_weights, product, out, size_t(o_stride));
                } else {
                    nemo_moe_grouped_down_mma_cuda_kernel<false, false><<<grid, 256, 0, d.stream>>>(
                        d_bases, d_firsts, d_counts, nullptr, nullptr, offsets[1], down_rb,
                        size_t(hidden_first), size_t(hidden_rows), size_t(ffn),
                        route_tokens, nullptr, route_weights, product, out, size_t(o_stride));
                }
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

int sd_op_nemo_experts_grouped_device(void* handle, const uint64_t* expert_table, uint64_t num_experts,
                                      uint64_t slot_bytes, const uint64_t* offsets, const int* kinds,
                                      uint64_t hidden, uint64_t ffn, uint64_t rows, uint64_t top_k,
                                      const int32_t* route_ids, const float* route_weights,
                                      const float* input, uint64_t input_stride, float clamp,
                                      float* product, float* out, uint64_t out_stride,
                                      void* tables, uint64_t table_bytes,
                                      int32_t* g_tok_slot, float* g_weights) {
    try {
        auto& d = device(handle);
        if (!num_experts || !rows || !top_k) return 0;
        if (num_experts > 1024) throw std::runtime_error("nemo_experts_grouped_device: num_experts > 1024");
        if (!expert_table || !offsets || !kinds || !route_ids || !tables || !g_tok_slot || !g_weights) {
            throw std::runtime_error("nemo_experts_grouped_device: null descriptor");
        }
        const uint64_t in_stride = input_stride ? input_stride : hidden;
        const uint64_t o_stride = out_stride ? out_stride : hidden;
        const size_t total_routes = checked_product({rows, top_k});
        if (iq_kind(kinds[0]) || iq_kind(kinds[1])) nemo_ensure_iq_grids(d);

        const size_t meta_bytes = checked_product({num_experts, 3 * sizeof(uint32_t)});
        if (table_bytes < meta_bytes) throw std::runtime_error("nemo_experts_grouped_device: tables buffer too small");
        op_span(d, expert_table, checked_product({num_experts, sizeof(uint64_t)}), "nemo_experts_grouped_device table");
        op_span(d, route_ids, checked_floats({uint64_t(total_routes)}), "nemo_experts_grouped_device route_ids");
        if (route_weights) op_span(d, route_weights, checked_floats({uint64_t(total_routes)}), "nemo_experts_grouped_device route_weights");
        op_span(d, input, checked_floats({rows, in_stride}), "nemo_experts_grouped_device input");
        op_span(d, product, checked_floats({uint64_t(total_routes), ffn}), "nemo_experts_grouped_device product");
        op_span(d, out, checked_floats({rows, o_stride}), "nemo_experts_grouped_device out");
        op_span(d, tables, meta_bytes, "nemo_experts_grouped_device tables");
        op_span(d, g_tok_slot, checked_floats({uint64_t(total_routes) * 2}), "nemo_experts_grouped_device g_tok_slot");
        op_span(d, g_weights, checked_floats({uint64_t(total_routes)}), "nemo_experts_grouped_device g_weights");

        const size_t max_tiles = size_t(num_experts) + (total_routes + 63u) / 64u;
        const size_t tile_table_bytes = meta_bytes + sizeof(uint32_t) + max_tiles * 2u * sizeof(uint32_t);
        const bool use_tile_queue = (table_bytes >= tile_table_bytes);
        auto* d_counts = static_cast<uint32_t*>(tables);
        auto* d_firsts = d_counts + num_experts;
        auto* d_cursors = d_firsts + num_experts;
        uint32_t* d_total_tiles = use_tile_queue ? (d_cursors + num_experts) : nullptr;
        uint32_t* d_tile_meta = use_tile_queue ? (d_total_tiles + 1) : nullptr;
        int32_t* g_toks = g_tok_slot;
        auto* g_slots = reinterpret_cast<uint32_t*>(g_tok_slot + total_routes);

        check(hipMemsetAsync(d_counts, 0, num_experts * sizeof(uint32_t), d.stream));
        nemo_moe_group_hist_kernel<<<checked_blocks(total_routes), 256, 0, d.stream>>>(
            route_ids, total_routes, size_t(num_experts), d_counts);
        nemo_moe_group_scan_kernel<<<1, 512, 0, d.stream>>>(
            d_counts, d_firsts, d_cursors, size_t(num_experts), d_tile_meta, d_total_tiles);
        nemo_moe_group_scatter_kernel<<<checked_blocks(total_routes), 256, 0, d.stream>>>(
            route_ids, route_weights, total_routes, size_t(top_k), size_t(num_experts),
            d_cursors, g_toks, g_slots, g_weights);
        check(hipGetLastError());

        const size_t up_rb = matrix_row_bytes(kinds[0], size_t(hidden));
        const size_t down_rb = matrix_row_bytes(kinds[1], size_t(ffn));
#if defined(__HIPCC__)
        const bool use_wmma_up = d.rdna4 && d.half_gemm && kinds[0] == 39 && (hidden % 64 == 0)
            && (in_stride % 4 == 0) && (reinterpret_cast<uintptr_t>(input) % 16 == 0);
        const bool use_wmma_down = d.rdna4 && d.half_gemm && kinds[1] == 39 && (ffn % 64 == 0)
            && (reinterpret_cast<uintptr_t>(product) % 16 == 0);
        if (use_wmma_up && use_wmma_down) {
            const size_t prod_bytes = checked_product({uint64_t(total_routes), ffn, sizeof(float)});
            const size_t half_bytes = (checked_product({uint64_t(total_routes), ffn, uint64_t(2)}) + 255u) & ~size_t(255u);
            const size_t route_out_bytes = checked_product({uint64_t(total_routes), hidden, sizeof(float)});
            const bool det_reduce = (half_bytes + route_out_bytes <= prod_bytes);
            const size_t grid_y = use_tile_queue ? max_tiles : size_t(num_experts);

            const dim3 up_grid(checked_dim((ffn + 255) / 256, INT32_MAX), checked_dim(grid_y));
            nemo_moe_grouped_up_wmma_rdna4_kernel<true><<<up_grid, 512, 0, d.stream>>>(
                expert_table, d_firsts, d_counts, d_tile_meta, d_total_tiles, offsets[0], up_rb,
                size_t(hidden), size_t(ffn), 0, size_t(ffn),
                g_toks, input, size_t(in_stride), clamp, product);

            const dim3 dn_grid(checked_dim((hidden + 255) / 256, INT32_MAX), checked_dim(grid_y));
            if (det_reduce) {
                float* route_out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(product) + half_bytes);
                nemo_moe_grouped_down_wmma_rdna4_kernel<true, true><<<dn_grid, 512, 0, d.stream>>>(
                    expert_table, d_firsts, d_counts, d_tile_meta, d_total_tiles, offsets[1], down_rb,
                    0, size_t(hidden), size_t(ffn),
                    g_toks, g_slots, g_weights, product, route_out, size_t(hidden));
                const dim3 red_grid(checked_blocks(size_t(hidden)), checked_dim(rows));
                nemo_moe_reduce_routes_kernel<<<red_grid, 256, 0, d.stream>>>(
                    route_out, size_t(rows), size_t(top_k), size_t(hidden), out, size_t(o_stride));
            } else {
                check(hipMemsetAsync(out, 0, checked_floats({rows, o_stride}), d.stream));
                nemo_moe_grouped_down_wmma_rdna4_kernel<true, false><<<dn_grid, 512, 0, d.stream>>>(
                    expert_table, d_firsts, d_counts, d_tile_meta, d_total_tiles, offsets[1], down_rb,
                    0, size_t(hidden), size_t(ffn),
                    g_toks, nullptr, g_weights, product, out, size_t(o_stride));
            }
            check(hipGetLastError());
            (void)slot_bytes;
            return 0;
        }
#else
        const bool use_wmma_up = nemo_cuda_mma_enabled(d) && d.half_gemm && kinds[0] == 39 && (hidden % 64 == 0)
            && (in_stride % 4 == 0) && (reinterpret_cast<uintptr_t>(input) % 16 == 0);
        const bool use_wmma_down = nemo_cuda_mma_enabled(d) && d.half_gemm && kinds[1] == 39 && (ffn % 64 == 0)
            && (reinterpret_cast<uintptr_t>(product) % 16 == 0);
        if (use_wmma_up && use_wmma_down) {
            const size_t prod_bytes = checked_product({uint64_t(total_routes), ffn, sizeof(float)});
            const size_t half_bytes = (checked_product({uint64_t(total_routes), ffn, uint64_t(2)}) + 255u) & ~size_t(255u);
            const size_t route_out_bytes = checked_product({uint64_t(total_routes), hidden, sizeof(float)});
            const bool det_reduce = (half_bytes + route_out_bytes <= prod_bytes);
            const size_t grid_y = use_tile_queue ? max_tiles : size_t(num_experts);

            const dim3 up_grid(checked_dim((ffn + 127) / 128, INT32_MAX), checked_dim(grid_y));
            nemo_moe_grouped_up_mma_cuda_kernel<true><<<up_grid, 256, 0, d.stream>>>(
                expert_table, d_firsts, d_counts, d_tile_meta, d_total_tiles, offsets[0], up_rb,
                size_t(hidden), size_t(ffn), 0, size_t(ffn),
                g_toks, input, size_t(in_stride), clamp, product);

            const dim3 dn_grid(checked_dim((hidden + 127) / 128, INT32_MAX), checked_dim(grid_y));
            if (det_reduce) {
                float* route_out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(product) + half_bytes);
                nemo_moe_grouped_down_mma_cuda_kernel<true, true><<<dn_grid, 256, 0, d.stream>>>(
                    expert_table, d_firsts, d_counts, d_tile_meta, d_total_tiles, offsets[1], down_rb,
                    0, size_t(hidden), size_t(ffn),
                    g_toks, g_slots, g_weights, product, route_out, size_t(hidden));
                const dim3 red_grid(checked_blocks(size_t(hidden)), checked_dim(rows));
                nemo_moe_reduce_routes_kernel<<<red_grid, 256, 0, d.stream>>>(
                    route_out, size_t(rows), size_t(top_k), size_t(hidden), out, size_t(o_stride));
            } else {
                check(hipMemsetAsync(out, 0, checked_floats({rows, o_stride}), d.stream));
                nemo_moe_grouped_down_mma_cuda_kernel<true, false><<<dn_grid, 256, 0, d.stream>>>(
                    expert_table, d_firsts, d_counts, d_tile_meta, d_total_tiles, offsets[1], down_rb,
                    0, size_t(hidden), size_t(ffn),
                    g_toks, nullptr, g_weights, product, out, size_t(o_stride));
            }
            check(hipGetLastError());
            (void)slot_bytes;
            return 0;
        }
#endif
        // Non-RDNA4 / CUDA / non-MXFP4 path: zero out + Q8/generic grouped kernels directly from device tables.
        check(hipMemsetAsync(out, 0, checked_floats({rows, o_stride}), d.stream));
        {
            const dim3 grid(checked_dim((ffn + 31) / 32, INT32_MAX), checked_dim(num_experts));
            const size_t q8_lds = size_t(nemo_gup_q8_tile) * size_t(hidden / 32) * 36;
            const bool use_q8 = kinds[0] == 39 && (hidden % 32 == 0) && (in_stride % 4 == 0)
                && (reinterpret_cast<uintptr_t>(input) % 16 == 0) && (q8_lds <= 40960);
            if (use_q8) {
                nemo_moe_grouped_up_q8_kernel<<<grid, 256, q8_lds, d.stream>>>(
                    expert_table, d_firsts, d_counts, offsets[0], up_rb,
                    size_t(hidden), size_t(ffn), 0, size_t(ffn),
                    g_toks, input, size_t(in_stride), clamp, product);
            } else {
                const size_t lds = size_t(nemo_group_tile) * size_t(hidden) * sizeof(float);
                nemo_moe_grouped_up_kernel<<<grid, 256, lds, d.stream>>>(
                    expert_table, d_firsts, d_counts, offsets[0], kinds[0], up_rb,
                    size_t(hidden), size_t(ffn), 0, size_t(ffn),
                    g_toks, input, size_t(in_stride), clamp, product);
            }
            check(hipGetLastError());
        }
        {
            const dim3 grid(checked_dim((hidden + 15) / 16, INT32_MAX), checked_dim(num_experts));
            const size_t q8_vec_bytes = size_t(ffn / 32) * 36;
            const bool q8_ok = kinds[1] == 39 && (ffn % 32 == 0)
                && (reinterpret_cast<uintptr_t>(product) % 16 == 0);
            if (q8_ok && q8_vec_bytes * 16 <= 40960) {
                nemo_moe_grouped_down_q8_kernel<16><<<grid, 256, q8_vec_bytes * 16, d.stream>>>(
                    expert_table, d_firsts, d_counts, offsets[1], down_rb,
                    0, size_t(hidden), size_t(ffn),
                    g_toks, g_weights, product, out, size_t(o_stride));
            } else if (q8_ok && q8_vec_bytes * 8 <= 40960) {
                nemo_moe_grouped_down_q8_kernel<8><<<grid, 256, q8_vec_bytes * 8, d.stream>>>(
                    expert_table, d_firsts, d_counts, offsets[1], down_rb,
                    0, size_t(hidden), size_t(ffn),
                    g_toks, g_weights, product, out, size_t(o_stride));
            } else if (q8_ok && q8_vec_bytes * 4 <= 40960) {
                nemo_moe_grouped_down_q8_kernel<4><<<grid, 256, q8_vec_bytes * 4, d.stream>>>(
                    expert_table, d_firsts, d_counts, offsets[1], down_rb,
                    0, size_t(hidden), size_t(ffn),
                    g_toks, g_weights, product, out, size_t(o_stride));
            } else {
                const size_t lds = size_t(nemo_down_tile) * size_t(ffn) * sizeof(float);
                nemo_moe_grouped_down_kernel<<<grid, 256, lds, d.stream>>>(
                    expert_table, d_firsts, d_counts, offsets[1], kinds[1], down_rb,
                    0, size_t(hidden), size_t(ffn),
                    g_toks, g_weights, product, out, size_t(o_stride));
            }
            check(hipGetLastError());
        }
        (void)slot_bytes;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Bidirectional simultaneous P2P exchange of two disjoint halves between two peer GPUs:
//   GPU 0 reads [first_bytes .. first_bytes + second_bytes) from GPU 1 into buf0 + first_bytes;
//   GPU 1 reads [0 .. first_bytes) from GPU 0 into buf1 (full 25.5 GB/s bidirectional P2P!).
int sd_op_nemo_exchange_halves(void* h0, void* h1, void* buf0, void* buf1,
                               uint64_t first_bytes, uint64_t second_bytes) {
    try {
        Device& d0 = device(h0);
        Device& d1 = device(h1);
        if (&d0 == &d1) throw std::runtime_error("nemo_exchange_halves requires two distinct devices");
        const size_t total = size_t(first_bytes) + size_t(second_bytes);
        if (!total) return 0;
        op_span(d0, buf0, total, "nemo_exchange_halves buf0");
        op_span(d1, buf1, total, "nemo_exchange_halves buf1");
        // Ensure peer access both ways once per device pair (cached under mutex).
        const bool peer_ok = ensure_peer_pair(d0.ordinal, d1.ordinal, false);
        on_device(d0.ordinal, [&]() { check(hipEventRecord(d0.handoff, d0.stream)); });
        on_device(d1.ordinal, [&]() { check(hipEventRecord(d1.handoff, d1.stream)); });
        auto launch_copy = [&](Device& dst_d, Device& src_d, uint8_t* dst, const uint8_t* src, size_t bytes) {
            if (!bytes) return;
            on_device(dst_d.ordinal, [&]() {
                check(hipStreamWaitEvent(dst_d.stream, src_d.handoff, 0));
                if (peer_ok && (bytes & 15u) == 0u && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u
                    && (reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
                    const size_t n4 = bytes >> 4;
                    nemo_p2p_copy_u4_kernel<<<checked_blocks(n4), 256, 0, dst_d.stream>>>(
                        reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src), n4);
                } else if (peer_ok && (bytes & 3u) == 0u && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0u
                    && (reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
                    const size_t n1 = bytes >> 2;
                    nemo_p2p_copy_u32_kernel<<<checked_blocks(n1), 256, 0, dst_d.stream>>>(
                        reinterpret_cast<uint32_t*>(dst), reinterpret_cast<const uint32_t*>(src), n1);
                } else {
                    check(hipMemcpyPeerAsync(dst, dst_d.ordinal, src, src_d.ordinal, bytes, dst_d.stream));
                }
                check(hipGetLastError());
            });
        };
        auto* b0 = static_cast<uint8_t*>(buf0);
        auto* b1 = static_cast<uint8_t*>(buf1);
        // Both GPUs read their peer's half simultaneously!
        launch_copy(d0, d1, b0 + first_bytes, b1 + first_bytes, size_t(second_bytes));
        launch_copy(d1, d0, b1, b0, size_t(first_bytes));
        // Ensure neither device overwrites its source half before its peer's read completes.
        on_device(d0.ordinal, [&]() { check(hipEventRecord(d0.handoff, d0.stream)); });
        on_device(d1.ordinal, [&]() { check(hipEventRecord(d1.handoff, d1.stream)); });
        on_device(d0.ordinal, [&]() { check(hipStreamWaitEvent(d0.stream, d1.handoff, 0)); });
        on_device(d1.ordinal, [&]() { check(hipStreamWaitEvent(d1.stream, d0.handoff, 0)); });
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_gdp_restore_all(void* handle, const uint64_t* table, uint64_t layers,
                               uint64_t state_bytes, uint64_t conv_bytes) {
    try {
        auto& d = device(handle);
        if (!layers) return 0;
        if ((state_bytes & 15u) != 0u || (conv_bytes & 15u) != 0u) {
            throw std::runtime_error("nemo_gdp_restore_all: byte sizes must be 16-byte aligned");
        }
        op_span(d, table, checked_product({layers, 4 * sizeof(uint64_t)}), "nemo_gdp_restore_all table");
        const size_t blocks = size_t(layers) * 16u;
        nemo_gdp_restore_all_kernel<<<checked_dim(blocks, INT32_MAX), 256, 0, d.stream>>>(
            table, size_t(layers), size_t(state_bytes >> 4), size_t(conv_bytes >> 4));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_router_shard_send(void* handle, int channel, const float* weights,
                                 uint64_t rows, uint64_t cols, const float* input,
                                 uint64_t steps, float* out_part) {
    try {
        auto& d = device(handle);
        if (!rows || !cols || !steps || steps > 6 || (cols & 3u) != 0u) {
            throw std::runtime_error("nemo_router_shard_send: invalid shape");
        }
        const LinkTail tail = part_send_tail(d, channel);
        if (steps * rows > tail.capacity) throw std::runtime_error("nemo_router_shard_send: exceeds part link capacity");
        op_span(d, weights, checked_floats({rows, cols}), "nemo_router_shard_send weights");
        op_span(d, input, checked_floats({steps, cols}), "nemo_router_shard_send input");
        op_span(d, out_part, checked_floats({steps, rows}), "nemo_router_shard_send out_part");
        const unsigned blocks = unsigned((rows + 1u) / 2u);
        #define SD_NEMO_RTR(NV) nemo_router_shard_send_kernel<NV><<<blocks, 256, 0, d.stream>>>(weights, size_t(rows), size_t(cols), input, out_part, tail)
        switch (steps) {
            case 1: SD_NEMO_RTR(1); break;
            case 2: SD_NEMO_RTR(2); break;
            case 3: SD_NEMO_RTR(3); break;
            case 4: SD_NEMO_RTR(4); break;
            case 5: SD_NEMO_RTR(5); break;
            default: SD_NEMO_RTR(6); break;
        }
        #undef SD_NEMO_RTR
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_route_part(void* handle, int channel, int part_idx, const float* my_part,
                          const float* bias, uint64_t rows, uint64_t share, uint64_t k,
                          int gating, int normalize, float scale,
                          int32_t* ids, float* route_weights) {
    try {
        auto& d = device(handle);
        if (!rows || !share || !k || share * 2 > 512 || k > 64) {
            throw std::runtime_error("nemo_route_part: invalid shape");
        }
        const PartRead link = part_read(d, channel);
        if (rows * share > link.capacity) throw std::runtime_error("nemo_route_part: exceeds part link capacity");
        op_span(d, my_part, checked_floats({rows, share}), "nemo_route_part my_part");
        if (bias) op_span(d, bias, checked_floats({share * 2}), "nemo_route_part bias");
        op_span(d, ids, checked_floats({rows, k}), "nemo_route_part ids");
        op_span(d, route_weights, checked_floats({rows, k}), "nemo_route_part weights");
        nemo_route_part_kernel<<<checked_dim(rows, INT32_MAX), 256, 0, d.stream>>>(
            my_part, link, part_idx ? 1 : 0, bias, size_t(rows), size_t(share), size_t(k),
            gating, normalize, scale, ids, route_weights);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_q8_soa_to_q4_soa(void* handle, const void* q8_soa, void* q4_soa,
                                uint64_t rows, uint64_t cols) {
    try {
        auto& d = device(handle);
        if (!d.rdna4 || !rows || !cols || (rows % 16) != 0 || (cols % 64) != 0) {
            throw std::runtime_error("nemo_q8_soa_to_q4_soa: requires RDNA4 and 16x64-aligned shape");
        }
        const size_t total_units = (size_t(rows) / 16u) * (size_t(cols) / 64u);
        op_span(d, q8_soa, total_units * NEMO_Q8_SOA_UNIT_BYTES, "nemo_q8_soa_to_q4_soa src");
        op_span(d, q4_soa, total_units * NEMO_Q4_SOA_UNIT_BYTES, "nemo_q8_soa_to_q4_soa dst");
        nemo_q8_soa_to_q4_soa_kernel<<<checked_dim(total_units, INT32_MAX), 32, 0, d.stream>>>(
            static_cast<const uint8_t*>(q8_soa), static_cast<uint8_t*>(q4_soa), total_units);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"

namespace sdgpu {
namespace {

// ============================================================================
// 11. Pixtral-style 2D Interleaved-Frequency RoPE + FP16 Head-Major Pack (Vision)
// ============================================================================

__global__ void __launch_bounds__(256) nemo_vision_rope_pack_kernel(
    const float* __restrict__ src,
    size_t chunk_rows,
    size_t row_offset,
    size_t total_rows,
    size_t patch_w,
    size_t heads,
    size_t head_dim,
    float theta,
    int mode,
    __half* __restrict__ dst) {
    SD_KERNEL_ACQUIRE;
    const size_t pairs = head_dim / 2;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= chunk_rows * heads * pairs) return;
    const size_t pair = idx % pairs;
    const size_t head = (idx / pairs) % heads;
    const size_t r = idx / (pairs * heads);
    const size_t row = row_offset + r;
    const size_t width = heads * head_dim;
    const size_t in_at = r * width + head * head_dim + 2 * pair;
    const size_t out_at = (head * total_rows + row) * head_dim + 2 * pair;

    const float a = src[in_at];
    const float b = src[in_at + 1];
    if (mode == 2) {
        dst[out_at] = float_to_half_sat(a);
        dst[out_at + 1] = float_to_half_sat(b);
        return;
    }

    const size_t half_pairs = pairs / 2;
    const bool is_w = pair >= half_pairs;
    const size_t p_idx = is_w ? (pair - half_pairs) : pair;
    const size_t pos = is_w ? (row % patch_w) : (row / patch_w);
    const double inv_freq = 1.0 / pow(double(theta), double(2 * (2 * p_idx + (is_w ? 1 : 0))) / double(head_dim));
    const double angle = double(pos) * inv_freq;
    double ds, dc;
    sincos(angle, &ds, &dc);
    const float s = float(ds), c = float(dc);
    const float scale = (mode == 0) ? rsqrtf(float(head_dim)) : 1.0f;
    dst[out_at] = float_to_half_sat((a * c - b * s) * scale);
    dst[out_at + 1] = float_to_half_sat((b * c + a * s) * scale);
}

#include "vision_common.hpp"

__global__ void __launch_bounds__(256) nemo_vision_gelu_kernel(
    const float* __restrict__ x,
    size_t count,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = x[i];
    // Tanh-approximation GELU matching standard Pixtral/Mistral multimodal projector.
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    out[i] = 0.5f * v * (1.0f + tanhf(inner));
}

} // namespace
} // namespace sdgpu

extern "C" {

using namespace sdgpu;

int sd_op_nemo_q4_soa_gemv1(void* handle, const void* q4_soa, uint64_t rows, uint64_t cols,
                            const float* input, float* output) {
    try {
        auto& d = device(handle);
        if (!d.rdna4 || !rows || !cols || (rows % 16) != 0 || (cols % 64) != 0) {
            throw std::runtime_error("nemo_q4_soa_gemv1: requires RDNA4 and 16x64-aligned shape");
        }
        const size_t tiles = size_t(rows) / 16u;
        const size_t units = size_t(cols) / 64u;
        const size_t groups = units * 2u;
        const size_t lds = groups * (8u * sizeof(uint32_t) + sizeof(float) + sizeof(int32_t));
        if (lds > 32768u) throw std::runtime_error("nemo_q4_soa_gemv1: cols too large for LDS");
        op_span(d, q4_soa, tiles * units * NEMO_Q4_SOA_UNIT_BYTES, "nemo_q4_soa_gemv1 weights");
        op_span(d, input, checked_floats({cols}), "nemo_q4_soa_gemv1 input");
        op_span(d, output, checked_floats({rows}), "nemo_q4_soa_gemv1 output");
        const unsigned blocks = unsigned((tiles + 3u) / 4u);
        nemo_q4_soa_gemv1_kernel<<<blocks, 128, lds, d.stream>>>(
            static_cast<const uint8_t*>(q4_soa), uint32_t(tiles), units, input, output);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_vision_rope_pack(void* handle, const float* src, uint64_t chunk_rows,
                                uint64_t row_offset, uint64_t total_rows, uint64_t patch_w,
                                uint64_t heads, uint64_t head_dim, float theta, int mode,
                                void* dst_half) {
    try {
        auto& d = device(handle);
        if (!chunk_rows || !total_rows || !patch_w || !heads || !head_dim) return 0;
        if (head_dim % 4 != 0) throw std::runtime_error("nemo_vision_rope_pack: head_dim must be a multiple of 4");
        if (row_offset + chunk_rows > total_rows) throw std::runtime_error("nemo_vision_rope_pack: chunk exceeds total_rows");
        if (mode < 0 || mode > 2) throw std::runtime_error("nemo_vision_rope_pack: mode must be 0 (Q), 1 (K), or 2 (V)");
        const uint64_t width = heads * head_dim;
        op_span(d, src, checked_floats({chunk_rows, width}), "nemo_vision_rope_pack src");
        op_span(d, dst_half, checked_product({total_rows, width, uint64_t(2)}), "nemo_vision_rope_pack dst");
        const size_t total = size_t(chunk_rows) * size_t(heads) * size_t(head_dim / 2);
        const unsigned grid = unsigned((total + 255) / 256);
        nemo_vision_rope_pack_kernel<<<grid, 256, 0, d.stream>>>(
            src, size_t(chunk_rows), size_t(row_offset), size_t(total_rows), size_t(patch_w),
            size_t(heads), size_t(head_dim), theta, mode, static_cast<__half*>(dst_half));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_vision_attn_slice(void* handle, const void* q, const void* k, const void* v,
                                 uint64_t q_offset, uint64_t q_rows, uint64_t total_rows,
                                 uint64_t heads, uint64_t head_dim,
                                 void* scratch, uint64_t scratch_bytes, float* out) {
    try {
        auto& d = device(handle);
        if (!q_rows || !total_rows || !heads || !head_dim) return 0;
        if (q_offset + q_rows > total_rows) throw std::runtime_error("nemo_vision_attn_slice: slice exceeds total_rows");
        if (!d.blas) throw std::runtime_error("nemo_vision_attn_slice requires BLAS handle");
        const size_t half_bytes = checked_product({total_rows, heads, head_dim, uint64_t(2)});
        op_span(d, q, half_bytes, "nemo_vision_attn_slice q");
        op_span(d, k, half_bytes, "nemo_vision_attn_slice k");
        op_span(d, v, half_bytes, "nemo_vision_attn_slice v");
        op_span(d, scratch, size_t(scratch_bytes), "nemo_vision_attn_slice scratch");
        op_span(d, out, checked_floats({q_rows, heads, head_dim}), "nemo_vision_attn_slice out");

        const auto* qh = reinterpret_cast<const __half*>(q);
        const auto* kh = reinterpret_cast<const __half*>(k);
        const auto* vh = reinterpret_cast<const __half*>(v);
        const size_t len = size_t(total_rows);
        const size_t head_stride = len * size_t(head_dim);
        if (size_t(q_offset) > len || size_t(q_rows) > len - size_t(q_offset)) {
            throw std::runtime_error("nemo_vision_attn_slice invalid slice");
        }
        sd_vision_attn_window(
            d, qh, kh, vh, head_stride, 0, len, size_t(q_offset), size_t(q_rows), 0,
            size_t(heads), size_t(head_dim), scratch, size_t(scratch_bytes), out, "nemo_vision_attn_slice");
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_nemo_vision_gelu(void* handle, const float* x, uint64_t count, float* out) {
    try {
        auto& d = device(handle);
        if (!count) return 0;
        const size_t bytes = checked_floats({count});
        op_span(d, x, bytes, "nemo_vision_gelu x");
        op_span(d, out, bytes, "nemo_vision_gelu out");
        nemo_vision_gelu_kernel<<<unsigned((size_t(count) + 255) / 256), 256, 0, d.stream>>>(
            x, size_t(count), out);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

} // extern "C"
