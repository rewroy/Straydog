// Independently authored CPU expert engine for partially resident models. Routed
// Q2_0 experts that are not in GPU memory are evaluated here, directly from the
// authenticated read-only model mapping, in F32: every value is scale*(code-1)
// times an F32 activation with F32 accumulation (no activation quantization).
// Kernels are selected at run time: AVX-512F, AVX2+FMA, or portable scalar.
#include "straydog_gpu.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <array>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <condition_variable>
#include <deque>
#include <mutex>
#if defined(__linux__)
#include <fstream>
#include <map>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include "cpu_read_ahead.hpp"
#elif defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SD_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define SD_TARGET(x)
#define SD_INLINE __forceinline
// MSVC has no scalar F16C conversion; the packed one converts the same half exactly.
#define SD_HALF_TO_FLOAT(bits) _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(bits))))
#else
#define SD_TARGET(x) __attribute__((target(x)))
#define SD_INLINE inline __attribute__((always_inline))
#define SD_HALF_TO_FLOAT(bits) _cvtsh_ss(bits)
#endif
#endif

#include "cpu_workers.hpp"

namespace {
thread_local std::string cpu_error;

float half_value(uint16_t bits) {
    const uint32_t sign = uint32_t(bits >> 15) << 31, exponent = (bits >> 10) & 31, mantissa = bits & 1023;
    uint32_t value;
    if (exponent == 0) {
        if (!mantissa) value = sign;
        else {
            int shift = 0; uint32_t m = mantissa;
            while (!(m & 1024)) { m <<= 1; ++shift; }
            value = sign | uint32_t(113 - shift) << 23 | (m & 1023) << 13;
        }
    } else if (exponent == 31) value = sign | 0x7F800000u | mantissa << 13;
    else value = sign | (exponent + 112) << 23 | mantissa << 13;
    float result; std::memcpy(&result, &value, 4);
    return result;
}

// One Q2_0 row: blocks of 64 values (FP16 scale + 16 bytes of two-bit codes).
float row_scalar(const uint8_t* row, const float* x, size_t blocks) {
    float total = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t* block = row + 18 * b;
        uint16_t bits; std::memcpy(&bits, block, 2);
        float sum = 0;
        for (size_t i = 0; i < 64; ++i) sum += float(int((block[2 + i / 4] >> ((i % 4) * 2)) & 3) - 1) * x[64 * b + i];
        total += half_value(bits) * sum;
    }
    return total;
}

#ifdef SD_X86
SD_TARGET("avx2,fma,f16c")
float row_avx2(const uint8_t* row, const float* x, size_t blocks) {
    const __m256 table = _mm256_setr_ps(-1, 0, 1, 2, 0, 0, 0, 0);
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14), three = _mm256_set1_epi32(3);
    __m256 total = _mm256_setzero_ps();
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t* block = row + 18 * b;
        uint16_t bits; std::memcpy(&bits, block, 2);
        uint16_t codes[8]; std::memcpy(codes, block + 2, 16);
        const float* values = x + 64 * b;
        __m256 sum = _mm256_setzero_ps();
        for (int q = 0; q < 8; ++q) {
            const __m256i index = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(codes[q]), shifts), three);
            sum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(table, index), _mm256_loadu_ps(values + 8 * q), sum);
        }
        total = _mm256_fmadd_ps(_mm256_set1_ps(SD_HALF_TO_FLOAT(bits)), sum, total);
    }
    __m128 low = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    low = _mm_add_ps(low, _mm_movehl_ps(low, low));
    low = _mm_add_ss(low, _mm_shuffle_ps(low, low, 1));
    return _mm_cvtss_f32(low);
}

// AVX-512: each code byte zero-extends to a 32-bit lane; immediate shifts expose its
// four codes in turn and vpermilps maps the low two bits to codes-1 within each
// 128-bit lane (no cross-lane shuffles). Vector m of a block holds values 4i+m, so
// activations are passed in that order (permute_lanes). Products are exact and
// accumulate in F32.
SD_TARGET("avx512f,f16c")
float row_avx512(const uint8_t* row, const float* x, size_t blocks) {
    const __m512 table = _mm512_setr_ps(-1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2);
    __m512 total = _mm512_setzero_ps();
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t* block = row + 18 * b;
        uint16_t bits; std::memcpy(&bits, block, 2);
        const __m512i codes = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2)));
        const float* values = x + 64 * b;
        __m512 sum = _mm512_mul_ps(_mm512_permutevar_ps(table, codes), _mm512_loadu_ps(values));
        sum = _mm512_fmadd_ps(_mm512_permutevar_ps(table, _mm512_srli_epi32(codes, 2)), _mm512_loadu_ps(values + 16), sum);
        sum = _mm512_fmadd_ps(_mm512_permutevar_ps(table, _mm512_srli_epi32(codes, 4)), _mm512_loadu_ps(values + 32), sum);
        sum = _mm512_fmadd_ps(_mm512_permutevar_ps(table, _mm512_srli_epi32(codes, 6)), _mm512_loadu_ps(values + 48), sum);
        // Convert one scale, then broadcast its exact F32 value; converting sixteen
        // replicated halves spends wide-conversion throughput on identical values.
        total = _mm512_fmadd_ps(_mm512_set1_ps(SD_HALF_TO_FLOAT(bits)), sum, total);
    }
    return _mm512_reduce_add_ps(total);
}

// A name it does not know is false, so a misspelt feature never picks a kernel the CPU cannot run.
bool cpu_has(const char* feature) {
#if defined(_MSC_VER) && !defined(__clang__)
    int info[4];
    __cpuidex(info, 7, 0);
    const bool f = info[1] & (1 << 16), bw = info[1] & (1 << 30), avx2 = info[1] & (1 << 5);
    __cpuid(info, 1);
    const bool fma = info[2] & (1 << 12), f16c = info[2] & (1 << 29), osxsave = info[2] & (1 << 27);
    const unsigned long long xcr0 = osxsave ? _xgetbv(0) : 0;
    const bool ymm = (xcr0 & 6) == 6, zmm = (xcr0 & 0xE6) == 0xE6;
    if (!std::strcmp(feature, "avx512")) return f && bw && f16c && zmm;
    if (!std::strcmp(feature, "avx512vbmi")) { int leaf[4]; __cpuidex(leaf, 7, 0); return (leaf[2] & (1 << 1)) && zmm; }
    if (!std::strcmp(feature, "gfni")) { int leaf[4]; __cpuidex(leaf, 7, 0); return (leaf[2] & (1 << 8)) && zmm; }
    if (!std::strcmp(feature, "avx512vnni")) { int leaf[4]; __cpuidex(leaf, 7, 0); return (leaf[2] & (1 << 11)) && zmm; }
    if (!std::strcmp(feature, "avxvnni")) { int leaf[4]; __cpuidex(leaf, 7, 1); return (leaf[0] & (1 << 4)) && avx2 && ymm; }
    if (!std::strcmp(feature, "avx2")) return avx2 && fma && f16c && ymm;
    return false;
#else
    __builtin_cpu_init();
    if (!std::strcmp(feature, "avx512")) return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("f16c");
    if (!std::strcmp(feature, "avx512vbmi")) return __builtin_cpu_supports("avx512vbmi");
    if (!std::strcmp(feature, "gfni")) return __builtin_cpu_supports("gfni");
    if (!std::strcmp(feature, "avx512vnni")) return __builtin_cpu_supports("avx512vnni");
    if (!std::strcmp(feature, "avxvnni")) return __builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("avx2");
    if (!std::strcmp(feature, "avx2")) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    return false;
#endif
}
#endif

using RowKernel = float (*)(const uint8_t*, const float*, size_t);

// Other expert formats decode one block to F32 (every value exact: a scale times
// small integers) and accumulate value*activation with fused multiply-adds in 16
// lanes, reduced 8/4/2/1 apart; the scalar, AVX2 and AVX-512 paths agree bitwise.
// IQ1/IQ2/IQ3 grids are gguf's reference tables (one byte per value, sd_iq_tables);
// IQ1 rows store value + 1 (-1, 0, 1 as 0, 1, 2).
std::mutex iq_mutex;
std::vector<uint8_t> iq_tables[6];   // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S/IQ1_M
constexpr size_t iq_table_bytes[6] = {256 * 8, 512 * 8, 1024 * 8, 256 * 4, 512 * 4, 2048 * 8};
int iq_index(int kind) {
    return kind == 16 ? 0 : kind == 17 ? 1 : kind == 22 ? 2 : kind == 18 ? 3 : kind == 21 ? 4 : kind == 29 || kind == 19 ? 5 : -1;
}
const uint8_t* iq_table(int kind) {
    const int index = iq_index(kind);
    if (index < 0 || iq_tables[index].empty()) throw std::runtime_error("IQ grid tables were not provided");
    return iq_tables[index].data();
}
// The same grids as F32 values for the fused row kernels (IQ1: value - 1, as decoded).
// Aligned to a cache line: a 32-byte entry of a table at 16 mod 32 straddles lines every other time.
std::vector<float> iq_float_storage[6];
const float* iq_floats[6];
const float* iq_float(int kind) {
    const int index = iq_index(kind);
    if (index < 0 || !iq_floats[index]) throw std::runtime_error("IQ grid tables were not provided");
    return iq_floats[index];
}
constexpr int iq4_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// MXFP4: doubled E2M1 values; the E8M0 block scale is halved to match, 2^(e - 128).
constexpr int fp4_values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
float e8m0_half(uint8_t e) {
    const uint32_t bits = e < 2 ? 0x00200000u << e : uint32_t(e - 1) << 23;
    float value; std::memcpy(&value, &bits, 4);
    return value;
}
// NVFP4: doubled E2M1 values; each 16 values' UE4M3 scale is halved to match: (1 + m/8) 2^(e - 8), or m 2^-10 below e = 1
// (0 and 0x7F, a NaN, read as zero, as the GGUF's reference decoder reads them).
// (a table of the 256 bytes, made when the library loads: the row kernels read a scale every 16 values)
const std::array<float, 256> ue4m3_halves = [] {
    std::array<float, 256> values{};
    for (unsigned byte = 0; byte < 256; ++byte) {
        const unsigned e = (byte >> 3) & 15, m = byte & 7;
        values[byte] = byte == 0 || byte == 0x7F ? 0.0f : e ? std::ldexp(1.0f + float(m) / 8.0f, int(e) - 8) : float(m) * 0.0009765625f;
    }
    return values;
}();
inline float ue4m3_half(uint8_t x) { return ue4m3_halves[x]; }
unsigned iq_signs(unsigned bits) {
    unsigned parity = bits;
    parity ^= parity >> 4; parity ^= parity >> 2; parity ^= parity >> 1;
    return bits | ((parity & 1u) << 7);
}
// The same as a table (the fused kernels; parity per group would cost more than the lookup).
struct SignTable {
    uint8_t value[128];
    constexpr SignTable() : value() {
        for (unsigned bits = 0; bits < 128; ++bits) {
            unsigned parity = bits ^ (bits >> 4); parity ^= parity >> 2; parity ^= parity >> 1;
            value[bits] = uint8_t(bits | ((parity & 1u) << 7));
        }
    }
};
constexpr SignTable sign_table;
unsigned iq_signs_table(unsigned bits) { return sign_table.value[bits & 127]; }
// IQ1_M delta, +-1/8 by bit 3, without a branch (real data mixes both signs).
float iq1_delta(unsigned nibble) {
    const uint32_t bits = 0x3E000000u | (uint32_t(nibble & 8) << 28);
    float value; std::memcpy(&value, &bits, 4);
    return value;
}
uint32_t load32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
float half_at(const uint8_t* p) { uint16_t bits; std::memcpy(&bits, p, 2); return half_value(bits); }
float iq_sign(unsigned signs, unsigned j) { return (signs >> j) & 1 ? -1.0f : 1.0f; }

void decode_q8_0(const uint8_t* b, float* out) {
    const float d = half_at(b);
    for (int i = 0; i < 32; ++i) out[i] = d * float(int8_t(b[2 + i]));
}
// BF16, taken 32 values (64 bytes) at a time: each the high half of an F32.
void decode_bf16(const uint8_t* b, float* out) {
    for (int i = 0; i < 32; ++i) {
        const uint32_t bits = uint32_t(b[2 * i] | b[2 * i + 1] << 8) << 16;
        std::memcpy(out + i, &bits, 4);
    }
}
// Q5_0: the scale, 32 high bits (bit i of value i), then 16 bytes of low nibbles (values i and i + 16); values minus 16.
// (Unsloth's Qwen3.8 UD-IQ2_XS keeps one layer's down experts in it.)
void decode_q5_0(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint32_t high = load32(b + 2);
    for (int i = 0; i < 16; ++i) {
        out[i] = d * float(int((b[6 + i] & 15) | ((high >> i) & 1) << 4) - 16);
        out[i + 16] = d * float(int((b[6 + i] >> 4) | ((high >> (i + 16)) & 1) << 4) - 16);
    }
}
void decode_iq4_nl(const uint8_t* b, float* out) {
    const float d = half_at(b);
    for (int i = 0; i < 16; ++i) { out[i] = d * float(iq4_values[b[2 + i] & 15]); out[i + 16] = d * float(iq4_values[b[2 + i] >> 4]); }
}
void decode_iq4_xs(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const unsigned high = unsigned(b[2]) | unsigned(b[3]) << 8;
    for (int g = 0; g < 8; ++g) {
        const int scale = int(((b[4 + g / 2] >> (4 * (g % 2))) & 15) | (((high >> (2 * g)) & 3) << 4)) - 32;
        const float dl = d * float(scale);
        for (int j = 0; j < 16; ++j) {
            out[32 * g + j] = dl * float(iq4_values[b[8 + 16 * g + j] & 15]);
            out[32 * g + j + 16] = dl * float(iq4_values[b[8 + 16 * g + j] >> 4]);
        }
    }
}
void decode_iq2_xxs(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(16);
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux = load32(b + 2 + 8 * ib + 4);
        const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* g = grid + 8 * b[2 + 8 * ib + l];
            const unsigned signs = iq_signs((aux >> (7 * l)) & 127);
            for (int j = 0; j < 8; ++j) out[32 * ib + 8 * l + j] = db * float(g[j]) * iq_sign(signs, j);
        }
    }
}
void decode_iq2_xs(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(17);
    for (int ib = 0; ib < 8; ++ib)
        for (int l = 0; l < 4; ++l) {
            const unsigned q = unsigned(b[2 + 2 * (4 * ib + l)]) | unsigned(b[3 + 2 * (4 * ib + l)]) << 8;
            const float db = d * (0.5f + float((b[66 + ib] >> (4 * (l / 2))) & 15)) * 0.25f;
            const uint8_t* g = grid + 8 * (q & 511);
            for (int j = 0; j < 8; ++j) out[32 * ib + 8 * l + j] = db * float(g[j]) * iq_sign(iq_signs(q >> 9), j);
        }
}
void decode_iq2_s(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(22);
    for (int ib = 0; ib < 8; ++ib)
        for (int l = 0; l < 4; ++l) {
            const unsigned index = b[2 + 4 * ib + l] | ((unsigned(b[66 + ib]) << (8 - 2 * l)) & 0x300);
            const float db = d * (0.5f + float((b[74 + ib] >> (4 * (l / 2))) & 15)) * 0.25f;
            const uint8_t* g = grid + 8 * index;
            for (int j = 0; j < 8; ++j) out[32 * ib + 8 * l + j] = db * float(g[j]) * iq_sign(b[34 + 4 * ib + l], j);
        }
}
void decode_iq3_xxs(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(18);
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux = load32(b + 66 + 4 * ib);
        const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const unsigned signs = iq_signs((aux >> (7 * l)) & 127);
            for (int j = 0; j < 8; ++j)
                out[32 * ib + 8 * l + j] = db * float(grid[4 * b[2 + 8 * ib + 2 * l + j / 4] + j % 4]) * iq_sign(signs, j);
        }
    }
}
// IQ1_M (56 bytes): qs[32], qh[16], then four sub-scale words whose top nibbles hold the FP16 scale.
float iq1m_scale(const uint8_t* b, uint16_t (&words)[4]) {
    std::memcpy(words, b + 48, 8);
    return half_value(uint16_t((words[0] >> 12) | ((words[1] >> 8) & 0xf0) | ((words[2] >> 4) & 0xf00) | (words[3] & 0xf000)));
}
float iq1m_group_scale(float d, const uint16_t (&words)[4], int ib, int half) {
    return d * float(2 * ((words[ib / 2] >> (6 * (ib % 2) + 3 * half)) & 7) + 1);
}
void decode_iq1_m(const uint8_t* b, float* out) {
    uint16_t words[4];
    const float d = iq1m_scale(b, words);
    const uint8_t* grid = iq_table(29);
    for (int ib = 0; ib < 8; ++ib)
        for (int l = 0; l < 4; ++l) {
            const unsigned high = b[32 + 2 * ib + l / 2] >> (4 * (l % 2));
            const float dl = iq1m_group_scale(d, words, ib, l / 2), delta = iq1_delta(high);
            const uint8_t* g = grid + 8 * (b[4 * ib + l] | ((high & 7) << 8));
            for (int j = 0; j < 8; ++j) out[32 * ib + 8 * l + j] = dl * (float(g[j]) - 1.0f + delta);
        }
}
// IQ1_S (50 bytes): d, qs[32], then per 32 values a 16-bit word of four 3-bit grid-row high parts,
// a 3-bit scale and the delta's sign.
void decode_iq1_s(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(19);
    for (int ib = 0; ib < 8; ++ib) {
        const unsigned qh = unsigned(b[34 + 2 * ib]) | unsigned(b[35 + 2 * ib]) << 8;
        const float dl = d * float(2 * ((qh >> 12) & 7) + 1), delta = qh & 0x8000 ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* g = grid + 8 * (b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8));
            for (int j = 0; j < 8; ++j) out[32 * ib + 8 * l + j] = dl * (float(g[j]) - 1.0f + delta);
        }
    }
}
// Q2_K (84 bytes): scales[16] qs[64] d dmin; group g of 16 values has scale byte g (scale and minimum
// nibbles) and two bits at shift 2 * ((g / 2) % 4) of code bytes 32 * (g / 8) + 16 * (g % 2) ..
void decode_q2_k(const uint8_t* b, float* out) {
    const float d = half_at(b + 80), minimum = half_at(b + 82);
    for (int g = 0; g < 16; ++g) {
        const float dl = d * float(b[g] & 15), ml = minimum * float(b[g] >> 4);
        const uint8_t* codes = b + 16 + 32 * (g / 8) + 16 * (g % 2);
        for (int l = 0; l < 16; ++l) out[16 * g + l] = dl * float((codes[l] >> (2 * ((g / 2) % 4))) & 3) - ml;
    }
}
// Q4_K (144 bytes) and Q5_K (176): d, dmin, 12 bytes of six-bit scales and minimums (the reference's get_scale_min_k4), Q5_K's 32 bytes
// of fifth bits, then 128 bytes of nibbles: group g of 32 values takes the low (even g) or high nibbles of bytes 32 * (g / 2) .., and
// bit g of each fifth-bit byte. A value is d * scale * code - dmin * minimum, as gemv_common.hpp's GemvK45 reads the same block.
template<bool fifth>
void decode_k45(const uint8_t* b, float* out) {
    const float d = half_at(b), minimum = half_at(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* codes = b + (fifth ? 48 : 16);
    for (int g = 0; g < 8; ++g) {
        const unsigned scale = g < 4 ? scales[g] & 63 : (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4);
        const unsigned low = g < 4 ? scales[g + 4] & 63 : (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4);
        const float dl = d * float(scale), ml = minimum * float(low);
        for (int l = 0; l < 32; ++l) {
            unsigned code = (codes[32 * (g / 2) + l] >> (4 * (g % 2))) & 15;
            if (fifth) code |= ((b[16 + l] >> g) & 1) << 4;
            out[32 * g + l] = dl * float(code) - ml;
        }
    }
}
void decode_q4_k(const uint8_t* b, float* out) { decode_k45<false>(b, out); }
void decode_q5_k(const uint8_t* b, float* out) { decode_k45<true>(b, out); }
// Q6_K (210 bytes): ql[128] qh[64] scales[16] (signed) d: sixteen groups of 16 six-bit values minus 32. In each 128-value half, quarter j
// takes nibble j / 2 of ql bytes 32 * (j % 2) .. and two bits of qh at shift 2j, as GemvFormat<14> reads it.
void decode_q6_k(const uint8_t* b, float* out) {
    const float d = half_at(b + 208);
    for (int g = 0; g < 16; ++g) {
        const int half = g / 8, quarter = (g / 2) % 4, side = g % 2;
        const float scale = float(int8_t(b[192 + g]));
        const uint8_t* low = b + 64 * half + 32 * (quarter % 2) + 16 * side;
        const uint8_t* high = b + 128 + 32 * half + 16 * side;
        for (int l = 0; l < 16; ++l) {
            const int code = int(((low[l] >> (4 * (quarter / 2))) & 15) | (((high[l] >> (2 * quarter)) & 3) << 4));
            out[16 * g + l] = d * scale * float(code - 32);
        }
    }
}
// MXFP4 (17 bytes): an E8M0 exponent, then 16 bytes of E2M1 codes (low nibbles values 0-15).
void decode_mxfp4(const uint8_t* b, float* out) {
    const float scale = e8m0_half(b[0]);
    for (int j = 0; j < 16; ++j) {
        out[j] = float(fp4_values[b[1 + j] & 15]) * scale;
        out[j + 16] = float(fp4_values[b[1 + j] >> 4]) * scale;
    }
}
// NVFP4 (36 bytes, 64 values): four UE4M3 scales, then 32 bytes of E2M1 codes, 8 a group of 16 values: value j of a group the low
// nibble of its byte j, value j + 8 that byte's high nibble.
void decode_nvfp4(const uint8_t* b, float* out) {
    for (int s = 0; s < 4; ++s) {
        const float scale = ue4m3_half(b[s]);
        for (int j = 0; j < 8; ++j) {
            out[16 * s + j] = float(fp4_values[b[4 + 8 * s + j] & 15]) * scale;
            out[16 * s + j + 8] = float(fp4_values[b[4 + 8 * s + j] >> 4]) * scale;
        }
    }
}
void decode_iq3_s(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(21);
    for (int ib = 0; ib < 8; ++ib) {
        const float db = d * float(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 15));
        for (int l = 0; l < 4; ++l)
            for (int j = 0; j < 8; ++j) {
                const unsigned high = unsigned(j / 4);
                const unsigned index = b[2 + 8 * ib + 2 * l + high] | ((unsigned(b[66 + ib]) << (8 - 2 * l - high)) & 256);
                out[32 * ib + 8 * l + j] = db * float(grid[4 * index + j % 4]) * iq_sign(b[74 + 4 * ib + l], j);
            }
    }
}
#ifdef SD_X86
// AVX-512 block decoders producing the same values bit for bit: grid rows are
// gathered and widened, scaled by the same F32 factor, and signs flip the sign bit
// (as the scalar multiplication by -1 does, zeros included).
SD_TARGET("avx512f,avx2")
inline void store_scaled(float* out, __m128i bytes, float scale, uint32_t signs) {
    __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)), _mm512_set1_ps(scale));
    const __m512i bits = _mm512_castps_si512(v);
    v = _mm512_castsi512_ps(_mm512_mask_xor_epi32(bits, __mmask16(signs), bits, _mm512_set1_epi32(int(0x80000000u))));
    _mm512_storeu_ps(out, v);
}
SD_TARGET("avx512f,avx2")
void decode_iq3_s_avx512(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const int* grid = reinterpret_cast<const int*>(iq_table(21));
    for (int ib = 0; ib < 8; ++ib) {
        const float db = d * float(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 15));
        alignas(32) int32_t index[8];
        for (int t = 0; t < 8; ++t) index[t] = int32_t(b[2 + 8 * ib + t] | ((unsigned(b[66 + ib]) << (8 - t)) & 256));
        const __m256i g = _mm256_i32gather_epi32(grid, _mm256_load_si256(reinterpret_cast<const __m256i*>(index)), 4);
        const uint32_t signs = load32(b + 74 + 4 * ib);
        store_scaled(out + 32 * ib, _mm256_castsi256_si128(g), db, signs & 0xffff);
        store_scaled(out + 32 * ib + 16, _mm256_extracti128_si256(g, 1), db, signs >> 16);
    }
}
SD_TARGET("avx512f,avx2")
void decode_iq3_xxs_avx512(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const int* grid = reinterpret_cast<const int*>(iq_table(18));
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux = load32(b + 66 + 4 * ib);
        const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        alignas(32) int32_t index[8];
        for (int t = 0; t < 8; ++t) index[t] = b[2 + 8 * ib + t];
        const __m256i g = _mm256_i32gather_epi32(grid, _mm256_load_si256(reinterpret_cast<const __m256i*>(index)), 4);
        uint32_t signs = 0;
        for (int l = 0; l < 4; ++l) signs |= iq_signs((aux >> (7 * l)) & 127) << (8 * l);
        store_scaled(out + 32 * ib, _mm256_castsi256_si128(g), db, signs & 0xffff);
        store_scaled(out + 32 * ib + 16, _mm256_extracti128_si256(g, 1), db, signs >> 16);
    }
}
// IQ2: four eight-byte grid rows per 32 values; scales may differ between halves.
SD_TARGET("avx512f,avx2")
void store_iq2(float* out, const uint8_t* grid, const int32_t (&index)[4], float first, float second, uint32_t signs) {
    const __m256i g = _mm256_i32gather_epi64(reinterpret_cast<const long long*>(grid),
                                             _mm_loadu_si128(reinterpret_cast<const __m128i*>(index)), 8);
    store_scaled(out, _mm256_castsi256_si128(g), first, signs & 0xffff);
    store_scaled(out + 16, _mm256_extracti128_si256(g, 1), second, signs >> 16);
}
SD_TARGET("avx512f,avx2")
void decode_iq2_xxs_avx512(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(16);
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux = load32(b + 2 + 8 * ib + 4);
        const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        int32_t index[4];
        uint32_t signs = 0;
        for (int l = 0; l < 4; ++l) { index[l] = b[2 + 8 * ib + l]; signs |= iq_signs((aux >> (7 * l)) & 127) << (8 * l); }
        store_iq2(out + 32 * ib, grid, index, db, db, signs);
    }
}
SD_TARGET("avx512f,avx2")
void decode_iq2_xs_avx512(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(17);
    for (int ib = 0; ib < 8; ++ib) {
        int32_t index[4];
        uint32_t signs = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned q = unsigned(b[2 + 2 * (4 * ib + l)]) | unsigned(b[3 + 2 * (4 * ib + l)]) << 8;
            index[l] = int32_t(q & 511); signs |= iq_signs(q >> 9) << (8 * l);
        }
        const float first = d * (0.5f + float(b[66 + ib] & 15)) * 0.25f, second = d * (0.5f + float(b[66 + ib] >> 4)) * 0.25f;
        store_iq2(out + 32 * ib, grid, index, first, second, signs);
    }
}
SD_TARGET("avx512f,avx2")
void decode_iq2_s_avx512(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* grid = iq_table(22);
    for (int ib = 0; ib < 8; ++ib) {
        int32_t index[4];
        for (int l = 0; l < 4; ++l) index[l] = int32_t(b[2 + 4 * ib + l] | ((unsigned(b[66 + ib]) << (8 - 2 * l)) & 0x300));
        const float first = d * (0.5f + float(b[74 + ib] & 15)) * 0.25f, second = d * (0.5f + float(b[74 + ib] >> 4)) * 0.25f;
        store_iq2(out + 32 * ib, grid, index, first, second, load32(b + 34 + 4 * ib));
    }
}
// IQ1_M: sixteen values (two grid rows) of one group scale, each row with its own delta.
SD_TARGET("avx512f,avx2")
inline void store_iq1(float* out, __m128i bytes, float scale, float first, float second) {
    const __m512 g = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)), _mm512_set1_ps(1.0f));
    const __m512 delta = _mm512_mask_blend_ps(__mmask16(0xff00), _mm512_set1_ps(first), _mm512_set1_ps(second));
    _mm512_storeu_ps(out, _mm512_mul_ps(_mm512_set1_ps(scale), _mm512_add_ps(g, delta)));
}
SD_TARGET("avx512f,avx2")
void decode_iq1_m_avx512(const uint8_t* b, float* out) {
    uint16_t words[4];
    const float d = iq1m_scale(b, words);
    const uint8_t* grid = iq_table(29);
    for (int ib = 0; ib < 8; ++ib) {
        int32_t index[4];
        float delta[4];
        for (int l = 0; l < 4; ++l) {
            const unsigned high = b[32 + 2 * ib + l / 2] >> (4 * (l % 2));
            index[l] = int32_t(b[4 * ib + l] | ((high & 7) << 8));
            delta[l] = iq1_delta(high);
        }
        const __m256i g = _mm256_i32gather_epi64(reinterpret_cast<const long long*>(grid),
                                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(index)), 8);
        store_iq1(out + 32 * ib, _mm256_castsi256_si128(g), iq1m_group_scale(d, words, ib, 0), delta[0], delta[1]);
        store_iq1(out + 32 * ib + 16, _mm256_extracti128_si256(g, 1), iq1m_group_scale(d, words, ib, 1), delta[2], delta[3]);
    }
}
// IQ4: sixteen nonlinear values looked up in one register.
SD_TARGET("avx512f,avx2")
inline void store_iq4(float* out, __m128i bytes, int shift, float scale) {
    const __m512 table = _mm512_setr_ps(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m512i codes = _mm512_and_si512(_mm512_srli_epi32(_mm512_cvtepu8_epi32(bytes), unsigned(shift)), _mm512_set1_epi32(15));
    _mm512_storeu_ps(out, _mm512_mul_ps(_mm512_set1_ps(scale), _mm512_permutexvar_ps(codes, table)));
}
SD_TARGET("avx512f,avx2")
void decode_iq4_nl_avx512(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 2));
    store_iq4(out, bytes, 0, d); store_iq4(out + 16, bytes, 4, d);
}
SD_TARGET("avx512f,avx2")
void decode_iq4_xs_avx512(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const unsigned high = unsigned(b[2]) | unsigned(b[3]) << 8;
    for (int g = 0; g < 8; ++g) {
        const int scale = int(((b[4 + g / 2] >> (4 * (g % 2))) & 15) | (((high >> (2 * g)) & 3) << 4)) - 32;
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 + 16 * g));
        const float dl = d * float(scale);
        store_iq4(out + 32 * g, bytes, 0, dl); store_iq4(out + 32 * g + 16, bytes, 4, dl);
    }
}
SD_TARGET("avx512f,avx2")
void decode_q8_0_avx512(const uint8_t* b, float* out) {
    const __m512 d = _mm512_set1_ps(half_at(b));
    for (int i = 0; i < 2; ++i) {
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 2 + 16 * i));
        _mm512_storeu_ps(out + 16 * i, _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q))));
    }
}
#endif
float reduce16(float (&acc)[16]) {
    for (int width = 8; width; width /= 2)
        for (int k = 0; k < width; ++k) acc[k] += acc[k + width];
    return acc[0];
}
// count rows of one bank (stride bytes apart) against x; level 2 = AVX-512, 1 = AVX2.
using RowsKernel = void (*)(int level, const uint8_t* row, size_t stride, size_t count, const float* x, size_t cols,
                            float* out);
using RowsPairKernel = void (*)(int level, const uint8_t* row, size_t stride, size_t count, const float* x0, const float* x1,
                                size_t cols, float* out0, float* out1);
#ifdef SD_X86
#include "cpu_rows.hpp"
#endif
#include "cpu_int8.hpp"
// out[i] += weight * values[i], a product then a sum: the same bits at every width.
void add_weighted(int level, float* out, const float* values, float weight, size_t count) {
#ifdef SD_X86
    if (level == 2) { add_weighted512(out, values, weight, count); return; }
#endif
    (void)level;
    for (size_t i = 0; i < count; ++i) out[i] += weight * values[i];
}
struct CpuFormat {
    size_t values, bytes;
    void (*decode)(const uint8_t*, float*);
    void (*wide)(const uint8_t*, float*);
    RowsKernel rows;            // fused multi-row kernel (x86), else null
    RowsPairKernel rows_pair;   // fused two-route F32 kernel (x86), else null
};
CpuFormat cpu_format(int kind) {
#ifdef SD_X86
    #define SD_WIDE(name) name##_avx512
    #define SD_ROWS(kind) block_rows<kind>
    #define SD_KPAIR(kind) kblock_rows_pair<kind>
#else
    #define SD_WIDE(name) name
    #define SD_ROWS(kind) nullptr
    #define SD_KPAIR(kind) nullptr
#endif
    switch (kind) {
        case 8: return {32, 34, decode_q8_0, SD_WIDE(decode_q8_0), SD_ROWS(8), nullptr};
        case 30: return {32, 64, decode_bf16, decode_bf16, nullptr, nullptr};
        case 20: return {32, 18, decode_iq4_nl, SD_WIDE(decode_iq4_nl), SD_ROWS(20), nullptr};
        case 23: return {256, 136, decode_iq4_xs, SD_WIDE(decode_iq4_xs), SD_ROWS(23), nullptr};
        case 16: return {256, 66, decode_iq2_xxs, SD_WIDE(decode_iq2_xxs), SD_ROWS(16), nullptr};
        case 17: return {256, 74, decode_iq2_xs, SD_WIDE(decode_iq2_xs), SD_ROWS(17), nullptr};
        case 22: return {256, 82, decode_iq2_s, SD_WIDE(decode_iq2_s), SD_ROWS(22), nullptr};
        case 18: return {256, 98, decode_iq3_xxs, SD_WIDE(decode_iq3_xxs), SD_ROWS(18), nullptr};
        case 21: return {256, 110, decode_iq3_s, SD_WIDE(decode_iq3_s), SD_ROWS(21), nullptr};
        case 29: return {256, 56, decode_iq1_m, SD_WIDE(decode_iq1_m), SD_ROWS(29), nullptr};
        // No wide decoders: their fused row kernels take the AVX paths.
        case 19: return {256, 50, decode_iq1_s, decode_iq1_s, SD_ROWS(19), nullptr};
        case 10: return {256, 84, decode_q2_k, decode_q2_k, SD_ROWS(10), nullptr};
        case 39: return {32, 17, decode_mxfp4, decode_mxfp4, SD_ROWS(39), nullptr};
        case 40: return {64, 36, decode_nvfp4, decode_nvfp4, SD_ROWS(40), nullptr};
        case 6: return {32, 22, decode_q5_0, decode_q5_0, SD_ROWS(6), nullptr};
        // The K-quants (Qwen4's UD-Q4_K_XL experts): the same decoder at every width.
        case 12: return {256, 144, decode_q4_k, decode_q4_k, SD_ROWS(12), SD_KPAIR(12)};
        case 13: return {256, 176, decode_q5_k, decode_q5_k, SD_ROWS(13), SD_KPAIR(13)};
        case 14: return {256, 210, decode_q6_k, decode_q6_k, SD_ROWS(14), SD_KPAIR(14)};
    }
    #undef SD_WIDE
    #undef SD_ROWS
    #undef SD_KPAIR
    throw std::runtime_error("unsupported Straydog CPU expert format");
}
float decoded_scalar(const CpuFormat& f, const uint8_t* row, const float* x, size_t cols) {
    float w[256], acc[16] = {};
    for (size_t b = 0; b < cols / f.values; ++b) {
        f.decode(row + b * f.bytes, w);
        for (size_t i = 0; i < f.values; i += 16)
            for (int k = 0; k < 16; ++k) acc[k] = std::fma(w[i + k], x[b * f.values + i + k], acc[k]);
    }
    return reduce16(acc);
}
#ifdef SD_X86
SD_TARGET("avx2,fma")
float decoded_avx2(const CpuFormat& f, const uint8_t* row, const float* x, size_t cols) {
    alignas(32) float w[256], acc[16];
    __m256 low = _mm256_setzero_ps(), high = _mm256_setzero_ps();
    for (size_t b = 0; b < cols / f.values; ++b) {
        f.decode(row + b * f.bytes, w);
        for (size_t i = 0; i < f.values; i += 16) {
            low = _mm256_fmadd_ps(_mm256_load_ps(w + i), _mm256_loadu_ps(x + b * f.values + i), low);
            high = _mm256_fmadd_ps(_mm256_load_ps(w + i + 8), _mm256_loadu_ps(x + b * f.values + i + 8), high);
        }
    }
    _mm256_store_ps(acc, low); _mm256_store_ps(acc + 8, high);
    return reduce16(acc);
}
SD_TARGET("avx512f")
float decoded_avx512(const CpuFormat& f, const uint8_t* row, const float* x, size_t cols) {
    alignas(64) float w[256], acc[16];
    __m512 sum = _mm512_setzero_ps();
    for (size_t b = 0; b < cols / f.values; ++b) {
        f.wide(row + b * f.bytes, w);
        for (size_t i = 0; i < f.values; i += 16)
            sum = _mm512_fmadd_ps(_mm512_load_ps(w + i), _mm512_loadu_ps(x + b * f.values + i), sum);
    }
    _mm512_store_ps(acc, sum);
    return reduce16(acc);
}
#endif
using DecodedKernel = float (*)(const CpuFormat&, const uint8_t*, const float*, size_t);

// Activation order for row_avx512: within each 64-value block, position 16m+i holds value 4i+m.
size_t lane_position(size_t index) {
    const size_t within = index % 64;
    return index - within + 16 * (within % 4) + within / 4;
}

// Hardware threads grouped by physical core (Linux sysfs, within the process
// affinity at load; Windows processor-core records, per processor group), ordered by
// their lowest CPU: one worker per core by default. On Windows each worker is bound to
// one core's siblings; elsewhere threads float.
#if defined(__linux__) || defined(_WIN32)
using sd_cpu::physical_cores;
#endif
using sd_cpu::Workers;

struct Engine {
    std::unique_ptr<Workers> workers;
    RowKernel kernel = row_scalar;
    DecodedKernel decoded = decoded_scalar;
    int level = 0;        // fused row kernels: 2 = AVX-512, 1 = AVX2, 0 = none (decoded rows)
    bool lanes = false;   // the Q2_0 kernel takes activations in lane_position order
    const char* isa = "scalar";
    // Activations rounded to 8-bit integers and integer dot products for the formats that have them (cpu_int8.hpp).
    bool int8 = false;   // on where int_level is 1 or 2, unless STRAYDOG_CPU_INT8=0
    int int_level = 0;   // the integer kernels: 2 = AVX-512 with VBMI, 1 = AVX2, 0 = scalar
    std::vector<Q8K> x_int;
    std::vector<Q8S> products_int;
    std::vector<Q8K> products_int_k;
    std::vector<float> gate_up, products, x_lanes, down_rows;
    // The engine's scratch and its pool serve one call at a time: two GPUs' threads (a prompt read through both at once) take turns.
    std::mutex call_lock;
    // A call's routes: each one's row and distinct expert, the distinct experts' first routes, and their routes grouped by expert.
    std::vector<uint32_t> route_row, route_expert, distinct, members_first, members, members_fill;
    uint64_t calls = 0, experts = 0, projection_ns = 0, product_ns = 0, down_ns = 0;
    // Windows: the runtime's flag, nonzero while the machine pages (sd_cpu_paging), and the read-ahead hints taken and left because it did not.
    const std::atomic<uint8_t>* paging = nullptr;
    uint64_t read_aheads = 0, read_aheads_skipped = 0;
#if defined(_WIN32)
    // The mapped files a gather reads (sd_cpu_gather_file), each with a handle for concurrent reads.
    struct MappedFile { const uint8_t* base; uint64_t bytes; HANDLE file; };
    std::vector<MappedFile> files;
    // Copy from the mapping, by streaming stores, instead of reading the file (sd_cpu_gather_mapped): where the banks' pages may stay in the
    // working set, which the runtime decides.
    std::atomic<bool> gather_mapped{false};
    // The read-ahead hints' own thread (sd_cpu_read_ahead): PrefetchVirtualMemory costs its caller about 230 us even when every page is
    // in memory, and asked by the thread that runs the layer it held up decode by up to 5 ms a token (Qwen3.8 UD-IQ1_M on an RTX 5070 Ti
    // at 9.5 GiB, the pages in memory: 45.8 tok/s with the hints, 60.3 without, the same page faults a token either way). Here it holds up
    // no layer: a cold page is still asked for in one request, and what is in memory costs a spare core's time. Hints for layers long
    // done are worth nothing, so a queue that falls behind drops its oldest.
    struct ReadAhead {
        static constexpr size_t MOST_QUEUED = 8;
        std::mutex lock;
        std::condition_variable wake;
        std::deque<std::vector<WIN32_MEMORY_RANGE_ENTRY>> queued;
        bool stopping = false;
        std::thread thread{[this] { run(); }};
        void push(std::vector<WIN32_MEMORY_RANGE_ENTRY>&& entries) {
            {
                std::lock_guard<std::mutex> held(lock);
                if (queued.size() >= MOST_QUEUED) queued.pop_front();
                queued.push_back(std::move(entries));
            }
            wake.notify_one();
        }
        void run() {
            for (;;) {
                std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
                {
                    std::unique_lock<std::mutex> held(lock);
                    wake.wait(held, [this] { return stopping || !queued.empty(); });
                    if (stopping) return;
                    entries = std::move(queued.front());
                    queued.pop_front();
                }
                PrefetchVirtualMemory(GetCurrentProcess(), ULONG_PTR(entries.size()), entries.data(), 0);
            }
        }
        ~ReadAhead() {
            { std::lock_guard<std::mutex> held(lock); stopping = true; }
            wake.notify_one();
            thread.join();
        }
    };
    std::unique_ptr<ReadAhead> read_ahead;   // with the paging flag (sd_cpu_paging)
    ~Engine() {
        read_ahead.reset();   // (no hint is asked for once the engine goes)
        for (const MappedFile& mapped : files) CloseHandle(mapped.file);
    }
#endif
};
#if defined(_WIN32)
// `bytes` of a mapped file at `source` by a read of the file into `target`; false, with nothing to rely on in `target`, if that is not to be.
bool read_mapped(const Engine& engine, uint8_t* target, const uint8_t* source, uint64_t bytes) {
    struct Event {
        HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Event() { if (handle) CloseHandle(handle); }
    };
    thread_local Event event;
    for (const Engine::MappedFile& mapped : engine.files) {
        if (source < mapped.base || bytes > mapped.bytes || uint64_t(source - mapped.base) > mapped.bytes - bytes) continue;
        const uint64_t offset = uint64_t(source - mapped.base);
        OVERLAPPED overlapped{};
        overlapped.Offset = DWORD(offset); overlapped.OffsetHigh = DWORD(offset >> 32);
        overlapped.hEvent = event.handle;
        DWORD done = 0;
        if (!event.handle || bytes > MAXDWORD) return false;
        // (a read the cache finished at once gives its count here; only a pending one is waited for)
        if (ReadFile(mapped.file, target, DWORD(bytes), &done, &overlapped)) return done == bytes;
        if (GetLastError() != ERROR_IO_PENDING) return false;
        return GetOverlappedResult(mapped.file, &overlapped, &done, TRUE) && done == bytes;
    }
    return false;
}
#endif
// A copy into page-locked memory that the GPU then reads by DMA, written by streaming stores past the caches: a copy through them makes the
// memory read each line of the target before it writes it, four passes a byte with the DMA's read where these take three (RTX 5070 Ti PC,
// 8 threads in 64 KiB units from a mapped file's pages in the working set, the DMA moving what was copied: 13.2 GB/s by memcpy, 18.7 by these).
// The target's unaligned head and tail go by memcpy; a fence at the end orders the stores before what follows.
#if defined(__x86_64__) || defined(_M_X64)
SD_TARGET("avx512f")
void stream_lines_avx512(uint8_t* to, const uint8_t* from, size_t lines) {
    for (size_t line = 0; line < lines; ++line)
        _mm512_stream_si512(reinterpret_cast<__m512i*>(to + line * 64), _mm512_loadu_si512(from + line * 64));
}
SD_TARGET("avx2")
void stream_lines_avx2(uint8_t* to, const uint8_t* from, size_t lines) {
    for (size_t line = 0; line < lines; ++line) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(to + line * 64), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + line * 64)));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(to + line * 64 + 32), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + line * 64 + 32)));
    }
}
#endif
void stream_copy(uint8_t* to, const uint8_t* from, size_t bytes) {
#if defined(__x86_64__) || defined(_M_X64)
    static const int level = cpu_has("avx512") ? 2 : cpu_has("avx2") ? 1 : 0;
    const size_t head = std::min(bytes, size_t((64 - (reinterpret_cast<uintptr_t>(to) & 63)) & 63)), lines = (bytes - head) / 64;
    if (level && lines) {
        std::memcpy(to, from, head);
        if (level == 2) stream_lines_avx512(to + head, from + head, lines);
        else stream_lines_avx2(to + head, from + head, lines);
        const size_t done = head + lines * 64;
        std::memcpy(to + done, from + done, bytes - done);
        _mm_sfence();
        return;
    }
#endif
    std::memcpy(to, from, bytes);
}

uint64_t elapsed_ns(std::chrono::steady_clock::time_point since) {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - since).count());
}

float silu(float x) {
    const float e = std::exp(-std::fabs(x));
    return x * (x >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e));
}
#ifdef SD_X86
// Vectorized SiLU(g) * u on 16-wide AVX-512F using Cody-Waite range reduction + degree-6 polynomial for exp(-|g|) (< 2 ULP).
SD_TARGET("avx512f")
void silu_mul_avx512(const float* g, const float* u, float* out, size_t n) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 min_z = _mm512_set1_ps(-87.33654475f);
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187045e-6f);
    const __m512 c2 = _mm512_set1_ps(0.5f);
    const __m512 c3 = _mm512_set1_ps(0.16666667f);
    const __m512 c4 = _mm512_set1_ps(0.041666668f);
    const __m512 c5 = _mm512_set1_ps(0.008333334f);
    const __m512 c6 = _mm512_set1_ps(0.0013888889f);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(g + i);
        const __m512 uv = _mm512_loadu_ps(u + i);
        const __m512 neg_abs = _mm512_sub_ps(zero, _mm512_abs_ps(x));
        const __m512 z = _mm512_max_ps(neg_abs, min_z);
        const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(z, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512 r = _mm512_fnmadd_ps(k, ln2_lo, _mm512_fnmadd_ps(k, ln2_hi, z));
        __m512 p = _mm512_fmadd_ps(r, c6, c5);
        p = _mm512_fmadd_ps(r, p, c4);
        p = _mm512_fmadd_ps(r, p, c3);
        p = _mm512_fmadd_ps(r, p, c2);
        p = _mm512_fmadd_ps(r, p, one);
        p = _mm512_fmadd_ps(r, p, one);
        const __m512 e = _mm512_mask_mov_ps(zero, _mm512_cmp_ps_mask(neg_abs, min_z, _CMP_GT_OQ), _mm512_scalef_ps(p, k));
        const __m512 num = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, zero, _CMP_GE_OQ), e, one);
        const __m512 s = _mm512_mul_ps(x, _mm512_div_ps(num, _mm512_add_ps(one, e)));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(s, uv));
    }
    for (; i < n; ++i) out[i] = silu(g[i]) * u[i];
}
#endif
inline void silu_mul_slice(int level, const float* g, const float* u, float* out, size_t n) {
#ifdef SD_X86
    if (level == 2) { silu_mul_avx512(g, u, out, n); return; }
#endif
    (void)level;
    for (size_t i = 0; i < n; ++i) out[i] = silu(g[i]) * u[i];
}
// Round-to-nearest-even FP32 -> FP16 bits (finite inputs).
uint16_t half_bits(float value) {
    uint32_t x; std::memcpy(&x, &value, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exponent = int((x >> 23) & 255) - 127 + 15;
    uint32_t mantissa = x & 0x7FFFFFu;
    if (exponent >= 31) return uint16_t(sign | 0x7C00u);
    if (exponent <= 0) {
        if (exponent < -10) return uint16_t(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - exponent;
        uint32_t half = mantissa >> shift;
        const uint32_t rest = mantissa & ((1u << shift) - 1), midpoint = 1u << (shift - 1);
        if (rest > midpoint || (rest == midpoint && (half & 1))) ++half;
        return uint16_t(sign | half);
    }
    uint32_t half = (uint32_t(exponent) << 10) | (mantissa >> 13);
    const uint32_t rest = mantissa & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (half & 1))) ++half;
    return uint16_t(sign | half);
}

// Deterministic Q2_0 encoding of BF16 values (used for Straydog's own MTP drafter
// experts): each 64-value block keeps the FP16 scale with the least squared error
// among 66 candidates +-amax*f/2, f in [0.2, 1], codes clamp(rint(w/s), -1, 2) + 1.
void quantize_q2_0_blocks(const uint16_t* input, size_t first, size_t last, uint8_t* output) {
    for (size_t block = first; block < last; ++block) {
        float w[64], amax = 0;
        for (int i = 0; i < 64; ++i) {
            const uint32_t bits = uint32_t(input[block * 64 + i]) << 16;
            std::memcpy(&w[i], &bits, 4);
            amax = std::max(amax, std::fabs(w[i]));
        }
        float best = INFINITY; uint16_t best_scale = 0; int8_t best_codes[64] = {};
        for (int step = 0; step <= 32 && amax > 0; ++step) {
            const float fraction = 0.2f + 0.8f * float(step) / 32.0f;
            for (int sign = 1; sign >= -1; sign -= 2) {
                const uint16_t bits = half_bits(float(sign) * amax * fraction / 2.0f);
                const float scale = half_value(bits);
                if (scale == 0) continue;
                float error = 0; int8_t codes[64];
                for (int i = 0; i < 64; ++i) {
                    const float code = std::min(2.0f, std::max(-1.0f, std::nearbyint(w[i] / scale)));
                    codes[i] = int8_t(code);
                    const float delta = code * scale - w[i];
                    error += delta * delta;
                }
                if (error < best) { best = error; best_scale = bits; std::memcpy(best_codes, codes, 64); }
            }
        }
        uint8_t* out = output + block * 18;
        std::memcpy(out, &best_scale, 2);
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = 0;
            for (int j = 0; j < 4; ++j) byte |= uint8_t((best_codes[4 * i + j] + 1) & 3) << (2 * j);
            out[2 + i] = byte;
        }
    }
}

}  // namespace

extern "C" {
const char* sd_cpu_error() { return cpu_error.c_str(); }

}  // extern "C"

// The threads sd_cpu_experts_create takes for 0: one a physical core (the core enumeration allocates, and may throw).
static uint32_t default_threads() {
    uint32_t threads = 0;
#if defined(__linux__) || defined(_WIN32)
    threads = uint32_t(physical_cores().size());
#endif
    return threads ? threads : std::max(1u, std::thread::hardware_concurrency() / 2);
}

extern "C" {
// The same, into `threads`: 0 and the error in sd_cpu_error, or -1 (nothing crosses this boundary as an exception).
int sd_cpu_default_threads(uint32_t* threads) {
    try {
        if (!threads) throw std::runtime_error("invalid Straydog CPU thread count output");
        *threads = default_threads();
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}

void* sd_cpu_experts_create(uint32_t threads, uint32_t first_core) {
    try {
        if (!threads) threads = default_threads();
        if (threads > 256) throw std::runtime_error("invalid Straydog CPU expert thread count");
        auto engine = std::make_unique<Engine>();
#ifdef SD_X86
        // (STRAYDOG_CPU_AVX512=0: the kernels of a CPU without AVX-512, to measure them on one with it)
        const char* wide = std::getenv("STRAYDOG_CPU_AVX512");
        const bool avx512 = cpu_has("avx512") && !(wide && wide[0] == '0');
        if (avx512) {
            engine->kernel = row_avx512; engine->decoded = decoded_avx512; engine->lanes = true; engine->isa = "avx512-f32";
            engine->level = 2;
        } else if (cpu_has("avx2")) {
            engine->kernel = row_avx2; engine->decoded = decoded_avx2; engine->isa = "avx2-fma"; engine->level = 1;
        }
        if (avx512 && cpu_has("avx512vbmi")) engine->int_level = 2;
        else if (cpu_has("avx2")) engine->int_level = 1;
#endif
        // The integer path where its wide kernels run (they are faster than the F32 ones there; its scalar kernels are the reference, not a
        // path). STRAYDOG_CPU_INT8=0 keeps the F32 path (a comparison's other side).
        const char* int8 = std::getenv("STRAYDOG_CPU_INT8");
        engine->int8 = engine->int_level >= 1 && !(int8 && int8[0] == '0');
        if (engine->int8) {
            if (engine->int_level >= 2) engine->isa = cpu_has("avx512vnni") ? "avx512-vnni-int8" : "avx512-int8";
            else engine->isa = cpu_has("avxvnni") ? "avx2-vnni-int8" : "avx2-int8";
        }
        engine->workers = std::make_unique<Workers>(threads, first_core);
        return engine.release();
    } catch (const std::exception& e) { cpu_error = e.what(); return nullptr; }
}

void sd_cpu_experts_destroy(void* handle) { delete static_cast<Engine*>(handle); }

const char* sd_cpu_experts_isa(void* handle) { return handle ? static_cast<Engine*>(handle)->isa : ""; }

// The gguf reference grids of IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, one byte per
// value. Set before GPU devices are created (each device uploads them); a repeated
// call must pass identical tables.
int sd_iq_tables(const uint8_t* iq2_xxs, const uint8_t* iq2_xs, const uint8_t* iq2_s, const uint8_t* iq3_xxs,
                 const uint8_t* iq3_s, const uint8_t* iq1_s) {
    try {
        const uint8_t* tables[6] = {iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s};
        std::lock_guard<std::mutex> lock(iq_mutex);
        for (int i = 0; i < 6; ++i) {
            if (!tables[i]) throw std::runtime_error("invalid IQ grid table");
            if (!iq_tables[i].empty() && !std::equal(iq_tables[i].begin(), iq_tables[i].end(), tables[i]))
                throw std::runtime_error("IQ grid tables cannot change");
        }
        for (int i = 0; i < 6; ++i) {
            iq_tables[i].assign(tables[i], tables[i] + iq_table_bytes[i]);
            if (iq_floats[i]) continue;
            iq_float_storage[i].resize(iq_table_bytes[i] + 16);
            float* grid = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(iq_float_storage[i].data()) + 63) & ~uintptr_t(63));
            for (size_t j = 0; j < iq_table_bytes[i]; ++j) grid[j] = float(tables[i][j]) - (i == 5 ? 1.0f : 0.0f);
            iq_floats[i] = grid;
        }
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
// Decode one block of `kind` with the portable (wide=0) or the selected wide decoder;
// both must produce identical values.
int sd_cpu_decode(int kind, int wide, const uint8_t* block, float* out) {
    try {
        if (!block || !out) throw std::runtime_error("invalid Straydog CPU decode request");
        const CpuFormat format = cpu_format(kind);
#ifdef SD_X86
        if (wide && !cpu_has("avx512")) throw std::runtime_error("AVX-512 is not available");
#endif
        (wide ? format.wide : format.decode)(block, out);
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
// Test hook: count rows (stride bytes apart) of one format against x through the integer path (x rounded as the engine rounds it):
// the scalar kernels at level 0, AVX2 (with AVX-VNNI where available) at 1, AVX-512 (with VBMI) at 2, AVX-512 without GFNI/VNNI at 3,
// and plain AVX2 without AVX-VNNI at 4. An error for a format without integer kernels or a level not here.
int sd_cpu_rows_int8(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* x, uint64_t cols, float* out) {
    try {
        if (!row || !x || !out || !count || !cols) throw std::runtime_error("invalid Straydog integer rows");
#ifdef SD_X86
        if (level < 0 || level > 4 || ((level == 2 || level == 3) && !(cpu_has("avx512") && cpu_has("avx512vbmi"))) ||
            ((level == 1 || level == 4) && !cpu_has("avx2")))
            throw std::runtime_error("no such integer kernels here");
#endif
        if (GateKernel gate = gate_int_kernel(kind, level)) {
            if (cols % 256) throw std::runtime_error("invalid Straydog integer rows");
            std::vector<Q8K> q(cols / 256);
            quantize_k(level)(x, cols / 256, q.data());
            gate(row, stride, count, q.data(), cols / 256, out);
            return 0;
        }
        if (DownKernel down = down_int_kernel(kind, level)) {
            if (cols % 64) throw std::runtime_error("invalid Straydog integer rows");
            std::vector<Q8S> q(cols / 64);
            quantize_s(level)(x, cols / 64, q.data());
            down(row, stride, count, q.data(), cols / 64, out);
            return 0;
        }
        throw std::runtime_error("no integer kernel for this Straydog CPU expert format");
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
// Test hook: sd_cpu_rows_int8 for two routes of one expert at once, x0 and x1 (the engine's pair kernels): 1 where the format has none at
// this level (nothing is written).
int sd_cpu_rows_int8_pair(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* x0, const float* x1,
                          uint64_t cols, float* out0, float* out1) {
    try {
        if (!row || !x0 || !x1 || !out0 || !out1 || !count || !cols || cols % 64) throw std::runtime_error("invalid Straydog integer rows");
#ifdef SD_X86
        if (level < 0 || level > 4 || ((level == 2 || level == 3) && !(cpu_has("avx512") && cpu_has("avx512vbmi"))) ||
            ((level == 1 || level == 4) && !cpu_has("avx2")))
            throw std::runtime_error("no such integer kernels here");
#endif
        if (const DownPairKernel down = down_pair_kernel(kind, level)) {
            std::vector<Q8S> q0(cols / 64), q1(cols / 64);
            quantize_s(level)(x0, cols / 64, q0.data());
            quantize_s(level)(x1, cols / 64, q1.data());
            down(row, stride, count, q0.data(), q1.data(), cols / 64, out0, out1);
            return 0;
        }
        const GatePairKernel pair = gate_pair_kernel(kind, level);
        if (!pair) return 1;
        if (cols % 256) throw std::runtime_error("invalid Straydog integer rows");
        std::vector<Q8K> q0(cols / 256), q1(cols / 256);
        quantize_k(level)(x0, cols / 256, q0.data());
        quantize_k(level)(x1, cols / 256, q1.data());
        pair(row, stride, count, q0.data(), q1.data(), cols / 256, out0, out1);
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
// Test hook: sd_cpu_rows_int8 for 3 or 4 routes of one expert at once (the engine's triple/quad kernels): 1 where the format has none at
// this level (nothing is written).
int sd_cpu_rows_int8_multi(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* const* xs,
                           uint32_t routes, uint64_t cols, float* const* outs) {
    try {
        if (!row || !xs || !outs || !count || (routes != 3 && routes != 4) || !cols || (cols % 256))
            throw std::runtime_error("invalid Straydog integer multi rows");
        const CpuFormat fmt = cpu_format(kind);
        if (!fmt.values || (cols % fmt.values) || stride < (cols / fmt.values) * fmt.bytes)
            throw std::runtime_error("invalid Straydog integer multi rows stride");
        for (uint32_t i = 0; i < routes; ++i) {
            if (!xs[i] || !outs[i]) throw std::runtime_error("invalid Straydog integer multi rows pointer");
        }
#ifdef SD_X86
        if (level < 0 || level > 4 || ((level == 2 || level == 3) && !(cpu_has("avx512") && cpu_has("avx512vbmi"))) ||
            ((level == 1 || level == 4) && !cpu_has("avx2")))
            throw std::runtime_error("no such integer kernels here");
#endif
        const GateMultiKernel multi = routes == 4 ? gate_quad_kernel(kind, level) : gate_triple_kernel(kind, level);
        if (!multi) return 1;
        const size_t blocks = size_t(cols / 256);
        std::vector<Q8K> qbuf(size_t(routes) * blocks);
        const Q8K* qptrs[4] = {};
        const QuantizeK quantize = quantize_k(level);
        for (uint32_t i = 0; i < routes; ++i) {
            quantize(xs[i], blocks, qbuf.data() + size_t(i) * blocks);
            qptrs[i] = qbuf.data() + size_t(i) * blocks;
        }
        multi(row, stride, count, qptrs, blocks, outs);
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
#ifdef SD_X86
SD_TARGET("avx2,fma")
float row_bf16_avx2(const uint8_t* row, const float* x, size_t cols) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (size_t c = 0; c < cols; c += 16) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 2 * c));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 2 * c + 16));
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + c), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + c + 8), acc1);
    }
    const __m256 sum = _mm256_add_ps(acc0, acc1);
    const __m128 hi = _mm256_extractf128_ps(sum, 1);
    const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(sum), hi);
    const __m128 s1 = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    const __m128 s2 = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
    return _mm_cvtss_f32(s2);
}
#endif
// Test hook: count rows (stride bytes apart) of one format against x, through the fused
// kernel at level (2 = AVX-512, 1 = AVX2) or the per-row decoded scalar path (0).
int sd_cpu_rows(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* x, uint64_t cols,
                float* out) {
    try {
        if (!row || !x || !out || !count || !cols) throw std::runtime_error("invalid Straydog CPU rows request");
        // (Q2_0: its own row kernels; the AVX-512 one reads its activations in lane order, so both wider levels take AVX2's)
        if (kind == 42) {
            if (cols % 64 || stride < cols / 64 * 18) throw std::runtime_error("invalid Straydog CPU rows shape");
            for (uint32_t i = 0; i < count; ++i) {
                const uint8_t* r = row + i * stride;
#ifdef SD_X86
                if (level >= 1 && cpu_has("avx2")) { out[i] = row_avx2(r, x, size_t(cols / 64)); continue; }
#endif
                if (level != 0) throw std::runtime_error("this CPU lacks that instruction set");
                out[i] = row_scalar(r, x, size_t(cols / 64));
            }
            return 0;
        }
        const CpuFormat format = cpu_format(kind);
        if (cols % format.values || stride < cols / format.values * format.bytes)
            throw std::runtime_error("invalid Straydog CPU rows shape");
#ifdef SD_X86
        if (kind == 30 && level >= 1 && (cols % 16 == 0) && cpu_has("avx2")) {
            for (uint32_t i = 0; i < count; ++i) out[i] = row_bf16_avx2(row + i * stride, x, size_t(cols));
            return 0;
        }
#endif
        if (level == 0 || !format.rows) {
            for (uint32_t i = 0; i < count; ++i) out[i] = decoded_scalar(format, row + i * stride, x, size_t(cols));
            return 0;
        }
#ifdef SD_X86
        if ((level == 2 && cpu_has("avx512")) || (level == 1 && cpu_has("avx2"))) {
            format.rows(level, row, size_t(stride), count, x, size_t(cols), out);
            return 0;
        }
#endif
        throw std::runtime_error("this CPU lacks that instruction set");
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
// Test hook: sd_cpu_rows for two routes of one expert at once (x0 and x1); 1 where the format has no F32 pair kernel.
int sd_cpu_rows_pair(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* x0, const float* x1,
                     uint64_t cols, float* out0, float* out1) {
    try {
        if (!row || !x0 || !x1 || !out0 || !out1 || !count || !cols) throw std::runtime_error("invalid Straydog CPU rows request");
        const CpuFormat format = cpu_format(kind);
        if (cols % format.values || stride < cols / format.values * format.bytes)
            throw std::runtime_error("invalid Straydog CPU rows shape");
        if (level == 0 || !format.rows_pair) return 1;
#ifdef SD_X86
        if ((level == 2 && cpu_has("avx512")) || (level == 1 && cpu_has("avx2"))) {
            format.rows_pair(level, row, size_t(stride), count, x0, x1, size_t(cols), out0, out1);
            return 0;
        }
#endif
        throw std::runtime_error("this CPU lacks that instruction set");
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
const uint8_t* sd_iq_grid(int kind, size_t* bytes) {
    std::lock_guard<std::mutex> lock(iq_mutex);
    const int index = iq_index(kind);
    if (index < 0 || iq_tables[index].empty()) { if (bytes) *bytes = 0; return nullptr; }
    if (bytes) *bytes = iq_table_bytes[index];
    return iq_tables[index].data();
}

int sd_quantize_q2_0(const uint16_t* input, uint64_t count, uint8_t* output) {
    try {
        if (!input || !output || !count || count % 64) throw std::runtime_error("invalid Q2_0 quantization request");
        const size_t blocks = size_t(count / 64);
        const size_t threads = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), (blocks + 4095) / 4096));
        std::vector<std::thread> pool;
        for (size_t t = 0; t < threads; ++t)
            pool.emplace_back(quantize_q2_0_blocks, input, blocks * t / threads, blocks * (t + 1) / threads, output);
        for (auto& thread : pool) thread.join();
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}

// calls, experts, projection_ns, product_ns, down_ns, read_aheads, read_aheads_skipped
int sd_cpu_experts_stats(void* handle, uint64_t* values) {
    if (!handle || !values) { cpu_error = "invalid Straydog CPU expert statistics"; return -1; }
    const auto* engine = static_cast<Engine*>(handle);
    values[0] = engine->calls; values[1] = engine->experts; values[2] = engine->projection_ns;
    values[3] = engine->product_ns; values[4] = engine->down_ns;
    values[5] = engine->read_aheads; values[6] = engine->read_aheads_skipped;
    return 0;
}

// out_r[hidden] = sum_i weights[i] * down_i(silu(gate_i x_r) * up_i x_r) over row r's routes, for `rows` rows (a verification's
// tokens: counts[r] routes each, the rows' routes one after another in gate, up, down and weights), of expert slices of kinds[0..2]
// (gate, up, down): Q2_0 or a format with a block decoder (cpu_format), at any hidden and inter that are whole blocks. Each row's
// sum is what a call of its own makes (the same kernels on the same rows, the routes added in their order). An expert that rows
// share is worked by one worker for all of them at once, so its weights come from memory once, and the phases hand over once a
// pass rather than once a row.
namespace {
// sd_cpu_experts_run_rows; `timed`: the engine's phase timers and counts take the call (decode's; a prompt batch's are not).
int run_rows(void* handle, const int* kinds, uint32_t rows, const uint32_t* counts, const uint8_t* const* gate, const uint8_t* const* up,
             const uint8_t* const* down, const float* weights, uint64_t hidden, uint64_t inter, const float* const* xs, float* const* outs,
             bool timed) {
    try {
        auto* engine = static_cast<Engine*>(handle);
        if (!engine || !kinds || !rows || rows > 65536 || !counts || !gate || !up || !down || !weights || !xs || !outs || !hidden ||
            !inter || hidden > 65536 || inter > 65536)
            throw std::runtime_error("invalid Straydog CPU expert request");
        std::lock_guard<std::mutex> turn(engine->call_lock);
        size_t count = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            if (counts[r] > 64 || !xs[r] || !outs[r]) throw std::runtime_error("invalid Straydog CPU expert request");
            count += counts[r];
        }
        for (size_t i = 0; i < count; ++i)
            if (!gate[i] || !up[i] || !down[i] || !std::isfinite(weights[i]))
                throw std::runtime_error("invalid Straydog CPU expert operand");
        if (!count) {
            for (uint32_t r = 0; r < rows; ++r) std::fill(outs[r], outs[r] + hidden, 0.0f);
            return 0;
        }
        // Each route's row, and the distinct experts (one gate slice each) with the routes that take each, in order (members of
        // expert u: route_of[first[u]] .. route_of[first[u + 1] - 1]).
        std::vector<uint32_t>& row_of = engine->route_row;
        std::vector<uint32_t>& expert_of = engine->route_expert;
        std::vector<uint32_t>& distinct = engine->distinct;
        std::vector<uint32_t>& first = engine->members_first;
        std::vector<uint32_t>& route_of = engine->members;
        row_of.resize(count); expert_of.resize(count); route_of.resize(count); distinct.clear();
        for (uint32_t r = 0, i = 0; r < rows; ++r)
            for (uint32_t k = 0; k < counts[r]; ++k) row_of[i++] = r;
        for (size_t i = 0; i < count; ++i) {
            // (a prompt batch's routes come expert by expert: the last expert first)
            size_t u = !distinct.empty() && gate[distinct.back()] == gate[i] ? distinct.size() - 1 : 0;
            while (u < distinct.size() && gate[distinct[u]] != gate[i]) ++u;
            if (u == distinct.size()) distinct.push_back(uint32_t(i));
            expert_of[i] = uint32_t(u);
        }
        const size_t experts = distinct.size();
        first.assign(experts + 1, 0);
        for (size_t i = 0; i < count; ++i) ++first[expert_of[i] + 1];
        for (size_t u = 0; u < experts; ++u) first[u + 1] += first[u];
        {
            std::vector<uint32_t>& fill = engine->members_fill;
            fill.assign(first.begin(), first.end() - 1);
            for (size_t i = 0; i < count; ++i) route_of[fill[expert_of[i]]++] = uint32_t(i);
        }
        // Per role: the Q2_0 kernel (possibly lane-ordered activations) or a block decoder.
        CpuFormat formats[3]{};
        size_t bytes[3];
        for (int role = 0; role < 3; ++role) {
            const size_t cols = role == 2 ? inter : hidden;
            if (kinds[role] == 42) {
                if (cols % 64) throw std::runtime_error("invalid Straydog CPU expert shape");
                bytes[role] = cols / 64 * 18;
            } else {
                formats[role] = cpu_format(kinds[role]);
                if (cols % formats[role].values) throw std::runtime_error("invalid Straydog CPU expert shape");
                bytes[role] = cols / formats[role].values * formats[role].bytes;
            }
        }
        engine->gate_up.resize(count * 2 * inter);
        engine->products.resize(count * inter);
        float* gate_up = engine->gate_up.data();
        float* products = engine->products.data();
        const RowKernel kernel = engine->kernel;
        const DecodedKernel decoded = engine->decoded;
        const bool lanes = engine->lanes;
        // Each row's activations as the kernels take them: lane-ordered for Q2_0's F32 kernel.
        const bool lane_ordered = lanes && (kinds[0] == 42 || kinds[1] == 42);
        if (lane_ordered) {
            engine->x_lanes.resize(size_t(rows) * hidden);
            for (uint32_t r = 0; r < rows; ++r)
                for (size_t i = 0; i < hidden; ++i) engine->x_lanes[r * hidden + lane_position(i)] = xs[r][i];
        }
        auto lane_input = [&](uint32_t r) { return lane_ordered ? engine->x_lanes.data() + r * hidden : xs[r]; };
        // The integer path where its formats allow: gate and up against x in 256-value blocks, down against each expert's products
        // in 64-value blocks.
        GateKernel gate_int[2] = {};
        GatePairKernel gate_pair[2] = {};
        GateMultiKernel gate_triple[2] = {};
        GateMultiKernel gate_quad[2] = {};
        DownKernel down_int = nullptr;
        DownPairKernel down_pair = nullptr;
        GateKernel down_int_k = nullptr;
        GatePairKernel down_pair_k = nullptr;
        GateMultiKernel down_triple_k = nullptr;
        GateMultiKernel down_quad_k = nullptr;
        if (engine->int8) {
            if (hidden % 256 == 0)
                for (int role = 0; role < 2; ++role) {
                    gate_int[role] = gate_int_kernel(kinds[role], engine->int_level);
                    gate_pair[role] = gate_pair_kernel(kinds[role], engine->int_level);
                    gate_triple[role] = gate_triple_kernel(kinds[role], engine->int_level);
                    gate_quad[role] = gate_quad_kernel(kinds[role], engine->int_level);
                }
            if (inter % 64 == 0) {
                down_int = down_int_kernel(kinds[2], engine->int_level);
                down_pair = down_pair_kernel(kinds[2], engine->int_level);
            }
            if (!down_int && inter % 256 == 0) {
                down_int_k = gate_int_kernel(kinds[2], engine->int_level);
                down_pair_k = gate_pair_kernel(kinds[2], engine->int_level);
                down_triple_k = gate_triple_kernel(kinds[2], engine->int_level);
                down_quad_k = gate_quad_kernel(kinds[2], engine->int_level);
            }
        }
        if (gate_int[0] || gate_int[1]) {
            engine->x_int.resize(size_t(rows) * (hidden / 256));
            for (uint32_t r = 0; r < rows; ++r) quantize_k(engine->int_level)(xs[r], hidden / 256, engine->x_int.data() + r * (hidden / 256));
        }
        auto project = [&](int role, const uint8_t* row, const float* natural, const float* ordered, size_t cols) {
            return kinds[role] == 42 ? kernel(row, ordered, cols / 64) : decoded(formats[role], row, natural, cols);
        };
        // Consecutive rows of one bank go to the fused kernel together (same values and order).
        const int level = engine->level;
        auto project_rows = [&](int role, const uint8_t* row, size_t count, const float* natural, const float* ordered, const Q8K* x_int,
                                size_t cols, float* out) {
            if (role < 2 && gate_int[role]) {
                gate_int[role](row, bytes[role], count, x_int, cols / 256, out);
                return;
            }
#ifdef SD_X86
            if (kinds[role] == 42 && level) {
                (lanes ? q2_rows : q2_rows_avx2)(row, bytes[role], count, ordered, cols / 64, out);
                return;
            }
#endif
            if (kinds[role] != 42 && level && formats[role].rows) {
                formats[role].rows(level, row, bytes[role], count, natural, cols, out);
                return;
            }
            for (size_t i = 0; i < count; ++i) out[i] = project(role, row + i * bytes[role], natural, ordered, cols);
        };
        auto phase = std::chrono::steady_clock::now();
        // (a block of one expert's gate or up rows, for every route that takes it, one route after another: the rows' bytes are read
        // from memory once)
        engine->workers->run_blocks(experts * 2 * inter, 32, [&](size_t begin, size_t last) {
            for (size_t row = begin; row < last;) {
                const size_t u = row / (2 * inter), local = row % (2 * inter);
                const int role = local < inter ? 0 : 1;
                const size_t end = std::min(last, u * 2 * inter + size_t(role + 1) * inter);
                const uint8_t* bank = (role == 0 ? gate : up)[distinct[u]] + (local % inter) * bytes[role];
                for (uint32_t m = first[u]; m < first[u + 1];) {
                    const uint32_t i = route_of[m], r = row_of[i];
                    const Q8K* x_int = gate_int[0] || gate_int[1] ? engine->x_int.data() + r * (hidden / 256) : nullptr;
                    if (gate_quad[role] && m + 3 < first[u + 1]) {
                        const uint32_t i1 = route_of[m + 1], i2 = route_of[m + 2], i3 = route_of[m + 3];
                        const Q8K* qx[4] = {
                            x_int,
                            engine->x_int.data() + row_of[i1] * (hidden / 256),
                            engine->x_int.data() + row_of[i2] * (hidden / 256),
                            engine->x_int.data() + row_of[i3] * (hidden / 256),
                        };
                        float* dst[4] = {
                            gate_up + i * 2 * inter + local,
                            gate_up + i1 * 2 * inter + local,
                            gate_up + i2 * 2 * inter + local,
                            gate_up + i3 * 2 * inter + local,
                        };
                        gate_quad[role](bank, bytes[role], end - row, qx, hidden / 256, dst);
                        m += 4;
                        continue;
                    }
                    if (gate_triple[role] && m + 2 < first[u + 1]) {
                        const uint32_t i1 = route_of[m + 1], i2 = route_of[m + 2];
                        const Q8K* qx[3] = {
                            x_int,
                            engine->x_int.data() + row_of[i1] * (hidden / 256),
                            engine->x_int.data() + row_of[i2] * (hidden / 256),
                        };
                        float* dst[3] = {
                            gate_up + i * 2 * inter + local,
                            gate_up + i1 * 2 * inter + local,
                            gate_up + i2 * 2 * inter + local,
                        };
                        gate_triple[role](bank, bytes[role], end - row, qx, hidden / 256, dst);
                        m += 3;
                        continue;
                    }
                    if (gate_pair[role] && m + 1 < first[u + 1]) {
                        const uint32_t next = route_of[m + 1];
                        gate_pair[role](bank, bytes[role], end - row, x_int, engine->x_int.data() + row_of[next] * (hidden / 256), hidden / 256,
                                        gate_up + i * 2 * inter + local, gate_up + next * 2 * inter + local);
                        m += 2;
                        continue;
                    }
                    if (!gate_int[role] && kinds[role] != 42 && level && formats[role].rows_pair && m + 1 < first[u + 1]) {
                        const uint32_t next = route_of[m + 1];
                        formats[role].rows_pair(level, bank, bytes[role], end - row, xs[r], xs[row_of[next]], hidden,
                                                gate_up + i * 2 * inter + local, gate_up + next * 2 * inter + local);
                        m += 2;
                        continue;
                    }
                    project_rows(role, bank, end - row, xs[r], lane_input(r), x_int, hidden, gate_up + i * 2 * inter + local);
                    ++m;
                }
                row = end;
            }
        });
        if (timed) engine->projection_ns += elapsed_ns(phase);
        phase = std::chrono::steady_clock::now();
        const size_t product_count = count * inter;
        const bool ordered = lanes && kinds[2] == 42 && !down_int;   // inter is then a multiple of 64
        if (down_int) {
            // (the integer down takes each 64 products rounded as they are made: they are not kept in F32)
            engine->products_int.resize(count * (inter / 64));
            Q8S* quantized = engine->products_int.data();
            const QuantizeS quantize = quantize_s(engine->int_level);
            const size_t total_blocks = product_count / 64;
            auto run_block_range = [&](size_t begin, size_t last) {
                alignas(64) float values[64];
                for (size_t block = begin; block < last; ++block) {
                    const float* g = gate_up + (block * 64 / inter) * 2 * inter + (block * 64) % inter;
                    silu_mul_slice(level, g, g + inter, values, 64);
                    quantize(values, 1, quantized + block);
                }
            };
            // Avoid an 8-core barrier for decode-sized route counts (AVX-512 SIMD SiLU: up to 16 routes * 8 blocks; AVX2 scalar exp: 2 routes).
            const size_t inline_limit = level == 2 ? 128 : 16;
            if (total_blocks <= inline_limit) run_block_range(0, total_blocks);
            else engine->workers->run_blocks(total_blocks, 2, run_block_range);
        } else if (down_int_k) {
            engine->products_int_k.resize(count * (inter / 256));
            Q8K* quantized = engine->products_int_k.data();
            const QuantizeK quantize = quantize_k(engine->int_level);
            const size_t total_blocks = product_count / 256;
            auto run_block_range = [&](size_t begin, size_t last) {
                alignas(64) float values[256];
                for (size_t block = begin; block < last; ++block) {
                    const float* g = gate_up + (block * 256 / inter) * 2 * inter + (block * 256) % inter;
                    silu_mul_slice(level, g, g + inter, values, 256);
                    quantize(values, 1, quantized + block);
                }
            };
            // Avoid an 8-core barrier for decode-sized route counts (AVX-512 SIMD SiLU: up to 16 routes * 2 blocks; AVX2 scalar exp: 2 routes).
            const size_t inline_limit = level == 2 ? 32 : 4;
            if (total_blocks <= inline_limit) run_block_range(0, total_blocks);
            else engine->workers->run_blocks(total_blocks, 1, run_block_range);
        } else {
            engine->workers->run_blocks(product_count, 128, [&](size_t begin, size_t last) {
                for (size_t i = begin; i < last; ++i) {
                    const size_t route = i / inter, j = i % inter;
                    const float value = silu(gate_up[route * 2 * inter + j]) * gate_up[route * 2 * inter + inter + j];
                    products[ordered ? lane_position(i) : i] = value;
                }
            });
        }
        if (timed) engine->product_ns += elapsed_ns(phase);
        phase = std::chrono::steady_clock::now();
        const bool use_tile = count <= 64;
        if (!use_tile) engine->down_rows.resize(count * hidden);
        float* down_rows = use_tile ? nullptr : engine->down_rows.data();
        engine->workers->run_blocks(hidden, 32, [&](size_t begin, size_t last) {
            alignas(64) float tile[64 * 128];
            const size_t span = last - begin;
            const bool tiled = use_tile && count * span <= 64 * 128;
            auto dst_of = [&](size_t i) -> float* { return tiled ? tile + i * span : down_rows + i * hidden + begin; };
            for (size_t u = 0; u < experts; ++u) {
                const uint8_t* bank = down[distinct[u]] + begin * bytes[2];
                for (uint32_t m = first[u]; m < first[u + 1]; ++m) {
                    const uint32_t i = route_of[m];
                    if (down_pair && m + 1 < first[u + 1]) {
                        const uint32_t next = route_of[++m];
                        down_pair(bank, bytes[2], span, engine->products_int.data() + i * (inter / 64),
                                  engine->products_int.data() + next * (inter / 64), inter / 64, dst_of(i), dst_of(next));
                        continue;
                    }
                    if (down_int) {
                        down_int(bank, bytes[2], span, engine->products_int.data() + i * (inter / 64), inter / 64, dst_of(i));
                        continue;
                    }
                    if (down_quad_k && m + 3 < first[u + 1]) {
                        const uint32_t i1 = route_of[m + 1], i2 = route_of[m + 2], i3 = route_of[m + 3];
                        const Q8K* qx[4] = {
                            engine->products_int_k.data() + i * (inter / 256),
                            engine->products_int_k.data() + i1 * (inter / 256),
                            engine->products_int_k.data() + i2 * (inter / 256),
                            engine->products_int_k.data() + i3 * (inter / 256),
                        };
                        float* dst[4] = {dst_of(i), dst_of(i1), dst_of(i2), dst_of(i3)};
                        down_quad_k(bank, bytes[2], span, qx, inter / 256, dst);
                        m += 3;
                        continue;
                    }
                    if (down_triple_k && m + 2 < first[u + 1]) {
                        const uint32_t i1 = route_of[m + 1], i2 = route_of[m + 2];
                        const Q8K* qx[3] = {
                            engine->products_int_k.data() + i * (inter / 256),
                            engine->products_int_k.data() + i1 * (inter / 256),
                            engine->products_int_k.data() + i2 * (inter / 256),
                        };
                        float* dst[3] = {dst_of(i), dst_of(i1), dst_of(i2)};
                        down_triple_k(bank, bytes[2], span, qx, inter / 256, dst);
                        m += 2;
                        continue;
                    }
                    if (down_pair_k && m + 1 < first[u + 1]) {
                        const uint32_t next = route_of[++m];
                        down_pair_k(bank, bytes[2], span, engine->products_int_k.data() + i * (inter / 256),
                                    engine->products_int_k.data() + next * (inter / 256), inter / 256, dst_of(i), dst_of(next));
                        continue;
                    }
                    if (down_int_k) {
                        down_int_k(bank, bytes[2], span, engine->products_int_k.data() + i * (inter / 256), inter / 256, dst_of(i));
                        continue;
                    }
                    if (kinds[2] != 42 && level && formats[2].rows_pair && m + 1 < first[u + 1]) {
                        const uint32_t next = route_of[++m];
                        formats[2].rows_pair(level, bank, bytes[2], span, products + i * inter, products + next * inter, inter,
                                             dst_of(i), dst_of(next));
                        continue;
                    }
                    const float* p = products + i * inter;
                    project_rows(2, bank, span, p, p, nullptr, inter, dst_of(i));
                }
            }
            // (each row's sum in its routes' order, as a loop over its routes would make it)
            for (uint32_t r = 0, i = 0; r < rows; ++r) {
                float* out = outs[r];
                std::fill(out + begin, out + last, 0.0f);
                for (uint32_t k = 0; k < counts[r]; ++k, ++i) add_weighted(level, out + begin, dst_of(i), weights[i], span);
            }
        });
        if (timed) {
            engine->down_ns += elapsed_ns(phase);
            ++engine->calls; engine->experts += count;
        }
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
}  // namespace

int sd_cpu_experts_run_rows(void* handle, const int* kinds, uint32_t rows, const uint32_t* counts, const uint8_t* const* gate,
                            const uint8_t* const* up, const uint8_t* const* down, const float* weights, uint64_t hidden,
                            uint64_t inter, const float* const* xs, float* const* outs) {
    return run_rows(handle, kinds, rows, counts, gate, up, down, weights, hidden, inter, xs, outs, true);
}
#ifdef SD_X86
SD_TARGET("avx512f")
static void stream_copy_avx512(void* dst_v, const void* src_v, size_t n) {
    uint8_t* dst = static_cast<uint8_t*>(dst_v);
    const uint8_t* src = static_cast<const uint8_t*>(src_v);
    const size_t head = (64 - (reinterpret_cast<uintptr_t>(dst) & 63)) & 63;
    if (head && head < n) {
        std::memcpy(dst, src, head);
        dst += head; src += head; n -= head;
    }
    if ((reinterpret_cast<uintptr_t>(dst) & 63) == 0) {
        while (n >= 256) {
            const __m512i v0 = _mm512_loadu_si512(src);
            const __m512i v1 = _mm512_loadu_si512(src + 64);
            const __m512i v2 = _mm512_loadu_si512(src + 128);
            const __m512i v3 = _mm512_loadu_si512(src + 192);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 64), v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 128), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 192), v3);
            dst += 256; src += 256; n -= 256;
        }
        while (n >= 64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), _mm512_loadu_si512(src));
            dst += 64; src += 64; n -= 64;
        }
        _mm_sfence();
    }
    if (n) std::memcpy(dst, src, n);
}
SD_TARGET("avx2")
static void stream_copy_avx2(void* dst_v, const void* src_v, size_t n) {
    uint8_t* dst = static_cast<uint8_t*>(dst_v);
    const uint8_t* src = static_cast<const uint8_t*>(src_v);
    const size_t head = (32 - (reinterpret_cast<uintptr_t>(dst) & 31)) & 31;
    if (head && head < n) {
        std::memcpy(dst, src, head);
        dst += head; src += head; n -= head;
    }
    if ((reinterpret_cast<uintptr_t>(dst) & 31) == 0) {
        while (n >= 128) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 64));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 96));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 64), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 96), v3);
            dst += 128; src += 128; n -= 128;
        }
        while (n >= 32) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
            dst += 32; src += 32; n -= 32;
        }
        _mm_sfence();
    }
    if (n) std::memcpy(dst, src, n);
}
#endif
extern "C" void sd_cpu_stream_copy(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
#ifdef SD_X86
    static void (*const fn)(void*, const void*, size_t) = []() -> void (*)(void*, const void*, size_t) {
        if (cpu_has("avx512")) return stream_copy_avx512;
        if (cpu_has("avx2")) return stream_copy_avx2;
        return nullptr;
    }();
    if (fn) { fn(dst, src, bytes); return; }
#endif
    std::memcpy(dst, src, bytes);
}
int sd_cpu_experts_run_prompt(void* handle, const int* kinds, uint32_t rows, const uint32_t* counts, const uint8_t* const* gate,
                              const uint8_t* const* up, const uint8_t* const* down, const float* weights, uint64_t hidden,
                              uint64_t inter, const float* const* xs, float* const* outs) {
    return run_rows(handle, kinds, rows, counts, gate, up, down, weights, hidden, inter, xs, outs, false);
}

// out[hidden] = sum_i weights[i] * down_i(silu(gate_i x) * up_i x): one row's routes (sd_cpu_experts_run_rows of one row).
int sd_cpu_experts_run(void* handle, const int* kinds, const uint8_t* const* gate, const uint8_t* const* up,
                       const uint8_t* const* down, const float* weights, uint32_t count, uint64_t hidden, uint64_t inter,
                       const float* x, float* out) {
    if (!count) { cpu_error = "invalid Straydog CPU expert request"; return -1; }
    return sd_cpu_experts_run_rows(handle, kinds, 1, &count, gate, up, down, weights, hidden, inter, &x, &out);
}

// `flag` is a byte that outlives the engine, nonzero while the machine pages (the runtime keeps it): on Windows the read-ahead hint below is
// taken only then, and never without a flag. Linux does not read it.
int sd_cpu_paging(void* handle, const uint8_t* flag) {
    static_assert(std::atomic<uint8_t>::is_always_lock_free && sizeof(std::atomic<uint8_t>) == 1, "the flag is a plain byte");
    try {
        auto* engine = static_cast<Engine*>(handle);
        if (!engine) { cpu_error = "invalid Straydog CPU paging flag"; return -1; }
        engine->paging = reinterpret_cast<const std::atomic<uint8_t>*>(flag);
#if defined(_WIN32)
        // (the hints' thread: an allocation or a thread the system refuses is this call's error, not an exception across the boundary)
        if (!engine->read_ahead) engine->read_ahead = std::make_unique<Engine::ReadAhead>();
#endif
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}

// Nonzero while the host paging observer reports active paging or low available memory.
int sd_cpu_is_paging(void* handle) {
    auto* engine = static_cast<Engine*>(handle);
    return engine && engine->paging && engine->paging->load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

// Ask for the pages of `count` byte ranges (on Linux on every worker), before a layer's experts read them: with less host memory than
// the banks some are out, and the rows' faults read them a little at a time, each holding up every thread. Hints only.
int sd_cpu_read_ahead(void* handle, const uint8_t* const* ranges, const uint64_t* bytes, uint32_t count) {
    try {
        auto* engine = static_cast<Engine*>(handle);
        if (!engine || !ranges || !bytes) throw std::runtime_error("invalid Straydog CPU read-ahead request");
        std::lock_guard<std::mutex> turn(engine->call_lock);
#if defined(__linux__)
        // Round each range's chunk count up separately: a chunk never drops the start of the next range.
        const sd_cpu::ReadAheadRanges chunks(bytes, count);
        engine->workers->run_blocks(chunks.size(), 1, [&](size_t first, size_t last) {
            for (size_t at = first; at < last; ++at) {
                const auto chunk = chunks.at(at);
                const uintptr_t begin = uintptr_t(ranges[chunk.range] + chunk.offset), page = begin & ~uintptr_t(4095);
                madvise(reinterpret_cast<void*>(page), size_t(begin - page + chunk.bytes), MADV_WILLNEED);
            }
        });
#elif defined(_WIN32)
        // Only while the machine pages (host.rs PAGING, one load): with the pages in memory a request for them costs its thread 113 to
        // 230 us a layer, which the hints' own thread pays (Engine::ReadAhead).
        if (!engine->paging || !engine->paging->load(std::memory_order_relaxed) || !engine->read_ahead) { ++engine->read_aheads_skipped; return 0; }
        ++engine->read_aheads;
        // One request for the whole range of each expert's bank slice, queued by the hints' thread: left to the rows' faults, a cold page is
        // read a cluster at a time (46 KB on average), each read holding up the worker that took it. Pages in memory stay what they
        // were (soft faults). Qwen3.8 UD-IQ1_M partially resident on an RTX 5070 Ti with 61.6 GiB, 30 of them free: a 1024-token
        // request read from the drive in 100K reads of 46 KB before, in 20K of 200 KB after.
        std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
        entries.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const uintptr_t begin = uintptr_t(ranges[i]) & ~uintptr_t(4095), end = (uintptr_t(ranges[i]) + bytes[i] + 4095) & ~uintptr_t(4095);
            entries.push_back({reinterpret_cast<void*>(begin), SIZE_T(end - begin)});
        }
        if (!entries.empty()) engine->read_ahead->push(std::move(entries));
#endif
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}

// The mapping of `bytes` at `base` is of this open file: a gather reads it rather than touch the mapping (Windows; elsewhere nothing).
// The reads are of the file the mapping is of, through a handle made from the caller's, so what they give is what the mapping would.
int sd_cpu_gather_file(void* handle, const uint8_t* base, uint64_t bytes, void* file) {
    try {
        auto* engine = static_cast<Engine*>(handle);
        if (!engine || !base || !bytes || !file) throw std::runtime_error("invalid Straydog CPU gather file");
#if defined(_WIN32)
        // (random access: the cache reads what a gather asks for and no further, where its read-ahead would bring in the next experts' bytes, which
        // the gather's ranges of absent experts skip)
        HANDLE reads = ReOpenFile(static_cast<HANDLE>(file), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
        // (no handle: the gather copies from the mapping)
        if (reads != INVALID_HANDLE_VALUE) engine->files.push_back({base, bytes, reads});
#endif
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}

// Whether a gather copies from the mapping by streaming stores (`on`) or reads the file where it can (sd_cpu_gather_file): Windows only.
int sd_cpu_gather_mapped(void* handle, int on) {
    auto* engine = static_cast<Engine*>(handle);
    if (!engine) { cpu_error = "invalid Straydog CPU gather mode"; return -1; }
#if defined(_WIN32)
    engine->gather_mapped.store(on != 0, std::memory_order_relaxed);
#else
    (void)on;
#endif
    return 0;
}

// `bytes` from `source` to `target` by streaming stores (stream_copy), on the calling thread.
int sd_stream_copy(uint8_t* target, const uint8_t* source, uint64_t bytes) {
    if ((!target || !source) && bytes) { cpu_error = "invalid Straydog streaming copy"; return -1; }
    stream_copy(target, source, size_t(bytes));
    return 0;
}

// Copy `count` byte ranges (sources[i] -> targets[i], bytes[i]) on every worker: prefill gathers
// absent experts from the read-only model mapping into page-locked staging this way, so cold
// pages fault in concurrently and resident ones copy at memory bandwidth. Bytes only.
// On Windows a read of the file takes the place of the copy where it can: a fault on the mapping joins a working set kept under what the
// machine has free. IQ3_XXS at --vram 8.5 on 62 GiB, a 15K-token prompt: 21M faults, 8 GB/s, the working set at its limit and available
// memory down to 1.6-2.4 GiB; read, 700 faults, 11 GB/s, the pages left in the standby list and 8.4 GiB available, first token 41 -> 36 s.
// (Unbuffered reads go to the drive for pages that are in memory: 1.3 GB/s.)
int sd_cpu_gather(void* handle, const uint8_t* const* sources, uint8_t* const* targets, const uint64_t* bytes,
                  uint32_t count) {
    try {
        auto* engine = static_cast<Engine*>(handle);
        if (!engine || !sources || !targets || !bytes || count > 4096)
            throw std::runtime_error("invalid Straydog CPU gather request");
        std::lock_guard<std::mutex> turn(engine->call_lock);
        uint64_t total = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (!sources[i] || !targets[i]) throw std::runtime_error("invalid Straydog CPU gather range");
            total += bytes[i];
        }
        if (!total) return 0;
        // 64 KiB units of the concatenated ranges, claimed by the workers as they free up.
        constexpr uint64_t unit = 64 * 1024;
        engine->workers->run_blocks(size_t((total + unit - 1) / unit), 4, [&](size_t first_unit, size_t last_unit) {
            const uint64_t first = first_unit * unit, last = std::min(total, uint64_t(last_unit) * unit);
            uint64_t offset = 0;
            for (uint32_t i = 0; i < count && offset < last; offset += bytes[i], ++i) {
                const uint64_t begin = std::max(first, offset), end = std::min(last, offset + bytes[i]);
                if (begin >= end) continue;
#if defined(_WIN32)
                if (engine->gather_mapped.load(std::memory_order_relaxed)) {
                    stream_copy(targets[i] + (begin - offset), sources[i] + (begin - offset), size_t(end - begin));
                    continue;
                }
                if (read_mapped(*engine, targets[i] + (begin - offset), sources[i] + (begin - offset), end - begin)) continue;
#endif
                std::memcpy(targets[i] + (begin - offset), sources[i] + (begin - offset), size_t(end - begin));
            }
        });
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}
} // extern "C"

// ---- Inkling-2-Mini partial-residency CPU engine: spinning physical-core workers + AVX-512 VNNI NVFP4/Q8_0 ----
namespace {

struct alignas(64) InkQ8Block {
    int8_t q[64];
    int32_t bias[16];
    float d[4];
};

#ifdef SD_X86
SD_TARGET("avx512f,avx512bw,avx512vnni,avx2,f16c")
inline void ink_quantize_sub16_avx512(const float* src, int8_t* dst, float& scale_out, int32_t& bias_out, int32_t bias_mul) {
    const __m512 v = _mm512_loadu_ps(src);
    const float amax = _mm512_reduce_max_ps(_mm512_abs_ps(v));
    if (amax == 0.0f || !std::isfinite(amax)) {
        _mm_store_si128(reinterpret_cast<__m128i*>(dst), _mm_setzero_si128());
        scale_out = 0.0f;
        bias_out = 0;
        return;
    }
    const float inv = 127.0f / amax;
    const __m512i q32 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v, _mm512_set1_ps(inv))),
                                                          _mm512_set1_epi32(-127)),
                                         _mm512_set1_epi32(127));
    _mm_store_si128(reinterpret_cast<__m128i*>(dst), _mm512_cvtepi32_epi8(q32));
    scale_out = amax / 127.0f;
    bias_out = bias_mul * _mm512_reduce_add_epi32(q32);
}

// Quantize `blocks` 64-value blocks of `x` into InkQ8Block.
// For NVFP4 (nvfp4=true): sub-blocks are stored in [sub0, sub2, sub1, sub3] order to match
// _mm256_unpacklo/hi_epi64 on the 32 nibble bytes without an extra cross-lane permute in the hot loop.
SD_TARGET("avx512f,avx512bw,avx512vnni,avx2,f16c")
void ink_quantize_q8_avx512(const float* x, size_t blocks, InkQ8Block* out, bool nvfp4) {
    const int32_t bias_mul = nvfp4 ? -12 : -128;
    const int order[4] = {0, nvfp4 ? 2 : 1, nvfp4 ? 1 : 2, 3};
    for (size_t b = 0; b < blocks; ++b) {
        InkQ8Block& dst = out[b];
        _mm512_store_si512(dst.bias, _mm512_setzero_si512());
        for (int slot = 0; slot < 4; ++slot) {
            const int s = order[slot];
            ink_quantize_sub16_avx512(x + 64 * b + 16 * s, dst.q + 16 * slot, dst.d[slot], dst.bias[4 * slot], bias_mul);
        }
    }
}

// Unpack one 36-byte NVFP4 block's 32 nibble bytes into 64 shifted uint8_t weights (e2m1 + 12) in [sub0, sub2, sub1, sub3] order.
SD_TARGET("avx512f,avx512bw,avx512vnni,avx2,f16c")
SD_INLINE __m512i ink_nvfp4_weights_u8(const uint8_t* block, __m512i lut, __m256i mask15) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 4));
    const __m256i lo = _mm256_and_si256(raw, mask15);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask15);
    const __m256i p02 = _mm256_unpacklo_epi64(lo, hi);
    const __m256i p13 = _mm256_unpackhi_epi64(lo, hi);
    const __m512i nibbles = _mm512_inserti64x4(_mm512_castsi256_si512(p02), p13, 1);
    return _mm512_shuffle_epi8(lut, nibbles);
}

SD_TARGET("avx512f,avx512bw,avx512vnni,avx2,f16c")
SD_INLINE __m512 ink_nvfp4_scales16(const uint8_t* block, __m128 dx, __m512i spread4) {
    const __m128 sw = _mm_set_ps(ue4m3_half(block[3]), ue4m3_half(block[1]), ue4m3_half(block[2]), ue4m3_half(block[0]));
    return _mm512_permutexvar_ps(spread4, _mm512_castps128_ps512(_mm_mul_ps(sw, dx)));
}

template<int N>
SD_TARGET("avx512f,avx512bw,avx512vnni,avx2,f16c")
void ink_nvfp4_rows_vnni(const uint8_t* row, size_t stride, const InkQ8Block* q, size_t blocks, float* out, float scale) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i mask15 = _mm256_set1_epi8(0x0F);
    const __m512i spread4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const uint8_t* r0 = row;
    const uint8_t* r1 = row + stride;
    const uint8_t* r2 = row + 2 * stride;
    const uint8_t* r3 = row + 3 * stride;
    for (size_t b = 0; b < blocks; ++b) {
        if (b + 2 < blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + (b + 2) * 36), _MM_HINT_T0);
            if constexpr (N > 1) _mm_prefetch(reinterpret_cast<const char*>(r1 + (b + 2) * 36), _MM_HINT_T0);
            if constexpr (N > 2) _mm_prefetch(reinterpret_cast<const char*>(r2 + (b + 2) * 36), _MM_HINT_T0);
            if constexpr (N > 3) _mm_prefetch(reinterpret_cast<const char*>(r3 + (b + 2) * 36), _MM_HINT_T0);
        }
        const __m512i qx = _mm512_load_si512(q[b].q);
        const __m512i bias = _mm512_load_si512(q[b].bias);
        const __m128 dx = _mm_load_ps(q[b].d);
        {
            const uint8_t* p = r0 + b * 36;
            const __m512i w = ink_nvfp4_weights_u8(p, lut, mask15);
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, w, qx)), ink_nvfp4_scales16(p, dx, spread4), acc0);
        }
        if constexpr (N > 1) {
            const uint8_t* p = r1 + b * 36;
            const __m512i w = ink_nvfp4_weights_u8(p, lut, mask15);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, w, qx)), ink_nvfp4_scales16(p, dx, spread4), acc1);
        }
        if constexpr (N > 2) {
            const uint8_t* p = r2 + b * 36;
            const __m512i w = ink_nvfp4_weights_u8(p, lut, mask15);
            acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, w, qx)), ink_nvfp4_scales16(p, dx, spread4), acc2);
        }
        if constexpr (N > 3) {
            const uint8_t* p = r3 + b * 36;
            const __m512i w = ink_nvfp4_weights_u8(p, lut, mask15);
            acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, w, qx)), ink_nvfp4_scales16(p, dx, spread4), acc3);
        }
    }
    out[0] = _mm512_reduce_add_ps(acc0) * scale;
    if constexpr (N > 1) out[1] = _mm512_reduce_add_ps(acc1) * scale;
    if constexpr (N > 2) out[2] = _mm512_reduce_add_ps(acc2) * scale;
    if constexpr (N > 3) out[3] = _mm512_reduce_add_ps(acc3) * scale;
}

// Two 34-byte Q8_0 blocks (64 values) per step: signed int8 weights XOR 0x80 -> uint8 [0..255], exact with -128*sum(qx) bias.
SD_TARGET("avx512f,avx512bw,avx512vnni,avx2,f16c")
SD_INLINE __m512i ink_q8_0_weights_u8(const uint8_t* pair68, __m512i flip) {
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pair68 + 2));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pair68 + 36));
    return _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), flip);
}

SD_TARGET("avx512f,avx512bw,avx512vnni,avx2,f16c")
SD_INLINE __m512 ink_q8_0_scales16(const uint8_t* pair68, __m128 dx, __m512i spread4) {
    uint16_t b0, b1;
    std::memcpy(&b0, pair68, 2);
    std::memcpy(&b1, pair68 + 34, 2);
    const float d0 = SD_HALF_TO_FLOAT(b0), d1 = SD_HALF_TO_FLOAT(b1);
    const __m128 sw = _mm_set_ps(d1, d1, d0, d0);
    return _mm512_permutexvar_ps(spread4, _mm512_castps128_ps512(_mm_mul_ps(sw, dx)));
}

template<int N>
SD_TARGET("avx512f,avx512bw,avx512vnni,avx2,f16c")
void ink_q8_0_rows_vnni(const uint8_t* row, size_t stride, const InkQ8Block* q, size_t blocks, float* out, float scale) {
    const __m512i flip = _mm512_set1_epi8(char(0x80));
    const __m512i spread4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const uint8_t* r0 = row;
    const uint8_t* r1 = row + stride;
    const uint8_t* r2 = row + 2 * stride;
    const uint8_t* r3 = row + 3 * stride;
    for (size_t b = 0; b < blocks; ++b) {
        if (b + 2 < blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + (b + 2) * 68), _MM_HINT_T0);
            if constexpr (N > 1) _mm_prefetch(reinterpret_cast<const char*>(r1 + (b + 2) * 68), _MM_HINT_T0);
            if constexpr (N > 2) _mm_prefetch(reinterpret_cast<const char*>(r2 + (b + 2) * 68), _MM_HINT_T0);
            if constexpr (N > 3) _mm_prefetch(reinterpret_cast<const char*>(r3 + (b + 2) * 68), _MM_HINT_T0);
        }
        const __m512i qx = _mm512_load_si512(q[b].q);
        const __m512i bias = _mm512_load_si512(q[b].bias);
        const __m128 dx = _mm_load_ps(q[b].d);
        {
            const uint8_t* p = r0 + b * 68;
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, ink_q8_0_weights_u8(p, flip), qx)),
                                   ink_q8_0_scales16(p, dx, spread4), acc0);
        }
        if constexpr (N > 1) {
            const uint8_t* p = r1 + b * 68;
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, ink_q8_0_weights_u8(p, flip), qx)),
                                   ink_q8_0_scales16(p, dx, spread4), acc1);
        }
        if constexpr (N > 2) {
            const uint8_t* p = r2 + b * 68;
            acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, ink_q8_0_weights_u8(p, flip), qx)),
                                   ink_q8_0_scales16(p, dx, spread4), acc2);
        }
        if constexpr (N > 3) {
            const uint8_t* p = r3 + b * 68;
            acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, ink_q8_0_weights_u8(p, flip), qx)),
                                   ink_q8_0_scales16(p, dx, spread4), acc3);
        }
    }
    out[0] = _mm512_reduce_add_ps(acc0) * scale;
    if constexpr (N > 1) out[1] = _mm512_reduce_add_ps(acc1) * scale;
    if constexpr (N > 2) out[2] = _mm512_reduce_add_ps(acc2) * scale;
    if constexpr (N > 3) out[3] = _mm512_reduce_add_ps(acc3) * scale;
}

void ink_run_vnni_rows(int kind, const uint8_t* row, size_t stride, size_t count, const InkQ8Block* q, size_t blocks, float* out, float scale) {
    size_t r = 0;
    if (kind == 40) {
        for (; r + 4 <= count; r += 4) ink_nvfp4_rows_vnni<4>(row + r * stride, stride, q, blocks, out + r, scale);
        switch (count - r) {
            case 3: ink_nvfp4_rows_vnni<3>(row + r * stride, stride, q, blocks, out + r, scale); break;
            case 2: ink_nvfp4_rows_vnni<2>(row + r * stride, stride, q, blocks, out + r, scale); break;
            case 1: ink_nvfp4_rows_vnni<1>(row + r * stride, stride, q, blocks, out + r, scale); break;
            default: break;
        }
    } else {
        for (; r + 4 <= count; r += 4) ink_q8_0_rows_vnni<4>(row + r * stride, stride, q, blocks, out + r, scale);
        switch (count - r) {
            case 3: ink_q8_0_rows_vnni<3>(row + r * stride, stride, q, blocks, out + r, scale); break;
            case 2: ink_q8_0_rows_vnni<2>(row + r * stride, stride, q, blocks, out + r, scale); break;
            case 1: ink_q8_0_rows_vnni<1>(row + r * stride, stride, q, blocks, out + r, scale); break;
            default: break;
        }
    }
}
#endif

struct InkCpuEngine {
    std::unique_ptr<sd_cpu::Workers> workers;
    bool has_vnni = false;
    int f32_level = 0;
    std::vector<float> gate_up;
    std::vector<float> act;
    std::vector<InkQ8Block> q_in;
    std::vector<InkQ8Block> q_act;
};

} // namespace

extern "C" {

void* sd_ink_cpu_create(uint64_t threads) {
    try {
        auto eng = std::make_unique<InkCpuEngine>();
        size_t count = size_t(threads);
        if (!count) count = std::max<size_t>(1, std::thread::hardware_concurrency() / 2);
        eng->workers = std::make_unique<sd_cpu::Workers>(count);
#ifdef SD_X86
        eng->has_vnni = cpu_has("avx512") && cpu_has("avx512vnni") && cpu_has("avx2");
        eng->f32_level = cpu_has("avx512") ? 2 : cpu_has("avx2") ? 1 : 0;
#endif
        return eng.release();
    } catch (const std::exception& e) { cpu_error = e.what(); return nullptr; }
}

void sd_ink_cpu_destroy(void* handle) {
    delete static_cast<InkCpuEngine*>(handle);
}

int sd_ink_cpu_layer(void* handle, int up_kind, int down_kind, const uint8_t* gate_up_host, const uint8_t* down_host,
                     const float* gate_up_scale, const float* down_scale, uint64_t hidden, uint64_t ffn,
                     uint64_t up_row_bytes, uint64_t down_row_bytes, float situ_beta, float situ_linear_beta,
                     uint32_t count, const int32_t* ids, const int32_t* slots, const float* x_in, float* out_base,
                     int down_scaled) {
    try {
        if (!count) return 0;
        auto& eng = *static_cast<InkCpuEngine*>(handle);
        const size_t H = size_t(hidden), F = size_t(ffn);
        if (eng.gate_up.size() < size_t(count) * 2 * F) eng.gate_up.resize(size_t(count) * 2 * F);
        if (eng.act.size() < size_t(count) * F) eng.act.resize(size_t(count) * F);

        const bool up_vnni = eng.has_vnni && (up_kind == 40 || up_kind == 8) && (H % 64 == 0);
        const bool down_vnni = eng.has_vnni && (down_kind == 40 || down_kind == 8) && (F % 64 == 0);
        const size_t h_blocks = H / 64, f_blocks = F / 64;

#ifdef SD_X86
        if (up_vnni) {
            if (eng.q_in.size() < h_blocks) eng.q_in.resize(h_blocks);
            ink_quantize_q8_avx512(x_in, h_blocks, eng.q_in.data(), up_kind == 40);
        }
        if (down_vnni) {
            if (eng.q_act.size() < size_t(count) * f_blocks) eng.q_act.resize(size_t(count) * f_blocks);
        }
#endif
        constexpr size_t chunk = 64;
        const size_t up_chunks = (2 * F + chunk - 1) / chunk;
        const size_t down_chunks = (H + chunk - 1) / chunk;

        // 1. Gate + Up projections across all missing experts
        eng.workers->run_blocks(size_t(count) * up_chunks, 1, [&](size_t first_job, size_t last_job) {
            for (size_t job = first_job; job < last_job; ++job) {
                const size_t i = job / up_chunks, first = (job % up_chunks) * chunk;
                const size_t rows = std::min(chunk, 2 * F - first);
                const uint8_t* w = gate_up_host + (size_t(ids[i]) * 2 * F + first) * size_t(up_row_bytes);
                float* dst = eng.gate_up.data() + i * 2 * F + first;
#ifdef SD_X86
                if (up_vnni) {
                    const float up_s = gate_up_scale ? gate_up_scale[ids[i]] : 1.0f;
                    ink_run_vnni_rows(up_kind, w, size_t(up_row_bytes), rows, eng.q_in.data(), h_blocks, dst, up_s);
                    continue;
                }
#endif
                if (sd_cpu_rows(up_kind, eng.f32_level, w, up_row_bytes, uint32_t(rows), x_in, hidden, dst) != 0)
                    throw std::runtime_error(cpu_error);
                if (gate_up_scale) {
                    const float up_s = gate_up_scale[ids[i]];
                    for (size_t r = 0; r < rows; ++r) dst[r] *= up_s;
                }
            }
        });

        // 2. Parallel SITU activation + optional Q8 quantization of act[i] per missing expert
        eng.workers->run_blocks(size_t(count), 1, [&](size_t first_i, size_t last_i) {
            for (size_t i = first_i; i < last_i; ++i) {
                const float* g_row = eng.gate_up.data() + i * 2 * F;
                const float* u_row = g_row + F;
                float* a_row = eng.act.data() + i * F;
                for (size_t c = 0; c < F; ++c) {
                    const float g = g_row[c], u = u_row[c];
                    const float a = situ_beta * std::tanh(g / situ_beta) / (1.0f + std::exp(-g));
                    a_row[c] = a * (situ_linear_beta > 0.0f ? situ_linear_beta * std::tanh(u / situ_linear_beta) : u);
                }
#ifdef SD_X86
                if (down_vnni) ink_quantize_q8_avx512(a_row, f_blocks, eng.q_act.data() + i * f_blocks, down_kind == 40);
#endif
            }
        });

        // 3. Down projections + fused down_scale across all missing experts
        eng.workers->run_blocks(size_t(count) * down_chunks, 1, [&](size_t first_job, size_t last_job) {
            for (size_t job = first_job; job < last_job; ++job) {
                const size_t i = job / down_chunks, first = (job % down_chunks) * chunk;
                const size_t rows = std::min(chunk, H - first);
                const uint8_t* w = down_host + (size_t(ids[i]) * H + first) * size_t(down_row_bytes);
                float* dst = out_base + size_t(slots[i]) * H + first;
                const float ds = (down_scaled && down_scale) ? down_scale[ids[i]] : 1.0f;
#ifdef SD_X86
                if (down_vnni) {
                    ink_run_vnni_rows(down_kind, w, size_t(down_row_bytes), rows, eng.q_act.data() + i * f_blocks, f_blocks, dst, ds);
                    continue;
                }
#endif
                if (sd_cpu_rows(down_kind, eng.f32_level, w, down_row_bytes, uint32_t(rows), eng.act.data() + i * F, ffn, dst) != 0)
                    throw std::runtime_error(cpu_error);
                if (ds != 1.0f) for (size_t r = 0; r < rows; ++r) dst[r] *= ds;
            }
        });
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}

// Parallel host-to-pinned copy of `count` ranges using the InkCpuEngine's worker pool (for partial-residency prefill staging).
int sd_ink_cpu_copy(void* handle, const uint8_t* const* sources, uint8_t* const* targets, const uint64_t* bytes, uint32_t count) {
    try {
        if (!count) return 0;
        auto& eng = *static_cast<InkCpuEngine*>(handle);
        uint64_t total = 0;
        for (uint32_t i = 0; i < count; ++i) total += bytes[i];
        if (!total) return 0;
        constexpr uint64_t unit = 64 * 1024;
        eng.workers->run_blocks(size_t((total + unit - 1) / unit), 4, [&](size_t first_unit, size_t last_unit) {
            const uint64_t first = first_unit * unit, last = std::min(total, uint64_t(last_unit) * unit);
            uint64_t offset = 0;
            for (uint32_t i = 0; i < count && offset < last; offset += bytes[i], ++i) {
                const uint64_t begin = std::max(first, offset), end = std::min(last, offset + bytes[i]);
                if (begin >= end) continue;
                std::memcpy(targets[i] + (begin - offset), sources[i] + (begin - offset), size_t(end - begin));
            }
        });
        return 0;
    } catch (const std::exception& e) { cpu_error = e.what(); return -1; }
}

} // extern "C"
