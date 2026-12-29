// Integer CPU expert path (included by cpu_experts.cpp): activations rounded to 8-bit integers once a call, weights taken as the small
// integers the block formats store, products summed exactly in integers, and one F32 scale applied a block: the arithmetic of
// llama.cpp's CPU dot products, independently written.
//
// gate and up (rows of `hidden` values, 256-value blocks) take x in Q8K blocks (one scale a 256 values); down (rows of `inter` values,
// Q2_0's 64-value blocks) takes each expert's products in Q8S blocks (one scale a 64). Sixteen integer lanes: lane j of a 64-value chunk
// sums its values 4j..4j+3 (times their integer group scales) across a block's chunks; each block then adds float(lane) times the
// block's F32 scale to the lane's F32 accumulator with one fused multiply-add, and a row ends with reduce16. The scalar kernels compute
// the same lanes, so every width gives the same bits (the integer sums are exact).

struct Q8K {
    float d;
    alignas(64) int8_t q[256];
    alignas(32) int16_t bsums[16];  // sum of each 16-value chunk q[16*c .. 16*c+15]
};
struct Q8S {
    float d;
    alignas(64) int8_t q[64];       // value 4k + m at 16m + k (the order of Q2_0's codes, two bits at a time)
    alignas(64) int32_t lanes[16];  // each lane's sum of q (Q2_0's codes are value + 1)
};

// The scale and integers of one block: d = amax / 127, q = round(x / d) (ties to even), zeros for a block of zeros.
inline float q8_block(const float* x, size_t n, int8_t* q, size_t (*place)(size_t)) {
    float amax = 0;
    for (size_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    if (amax == 0 || !std::isfinite(amax)) {
        for (size_t i = 0; i < n; ++i) q[place(i)] = 0;
        return 0;
    }
    const float inverse = 127.0f / amax;
    for (size_t i = 0; i < n; ++i) q[place(i)] = int8_t(std::clamp(int(std::nearbyint(x[i] * inverse)), -127, 127));
    return amax / 127.0f;
}
inline size_t natural_place(size_t i) { return i; }
inline size_t q2_place(size_t i) { return 16 * (i % 4) + i / 4; }

void quantize_q8k(const float* x, size_t blocks, Q8K* out) {
    for (size_t b = 0; b < blocks; ++b) {
        out[b].d = q8_block(x + 256 * b, 256, out[b].q, natural_place);
        for (int c = 0; c < 16; ++c) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) sum += out[b].q[16 * c + j];
            out[b].bsums[c] = int16_t(sum);
        }
    }
}
void quantize_q8s(const float* x, size_t blocks, Q8S* out) {
    for (size_t b = 0; b < blocks; ++b) {
        out[b].d = q8_block(x + 64 * b, 64, out[b].q, q2_place);
        for (int j = 0; j < 16; ++j) out[b].lanes[j] = out[b].q[4 * j] + out[b].q[4 * j + 1] + out[b].q[4 * j + 2] + out[b].q[4 * j + 3];
    }
}

#ifdef SD_X86
// The same rounding with AVX-512: the same maximum, the same F32 products, and conversion by the current rounding mode (to nearest even,
// as std::nearbyint): the same integers.
SD_TARGET("avx512f,avx512bw,avx512vbmi")
inline __m512i q8_rounded(const float* x, float& d) {
    // (64 values: four vectors)
    __m512 v[4], most = _mm512_setzero_ps();
    for (int k = 0; k < 4; ++k) { v[k] = _mm512_loadu_ps(x + 16 * k); most = _mm512_max_ps(most, _mm512_abs_ps(v[k])); }
    const float amax = _mm512_reduce_max_ps(most);
    if (amax == 0 || !std::isfinite(amax)) { d = 0; return _mm512_setzero_si512(); }
    const __m512 inverse = _mm512_set1_ps(127.0f / amax);
    d = amax / 127.0f;
    __m128i bytes[4];
    for (int k = 0; k < 4; ++k) {
        const __m512i value = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v[k], inverse)), _mm512_set1_epi32(-127)), _mm512_set1_epi32(127));
        bytes[k] = _mm512_cvtepi32_epi8(value);
    }
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(bytes[1], bytes[0])), _mm256_set_m128i(bytes[3], bytes[2]), 1);
}
// 256-value blocks: the amax of all 256 first.
SD_TARGET("avx512f,avx512bw,avx512vbmi")
void quantize_q8k_avx512(const float* x, size_t blocks, Q8K* out) {
    for (size_t b = 0; b < blocks; ++b) {
        const float* block = x + 256 * b;
        __m512 most = _mm512_setzero_ps();
        for (int k = 0; k < 16; ++k) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_loadu_ps(block + 16 * k)));
        const float amax = _mm512_reduce_max_ps(most);
        if (amax == 0 || !std::isfinite(amax)) { out[b].d = 0; std::memset(out[b].q, 0, 256); std::memset(out[b].bsums, 0, sizeof(out[b].bsums)); continue; }
        const __m512 inverse = _mm512_set1_ps(127.0f / amax);
        out[b].d = amax / 127.0f;
        for (int k = 0; k < 16; ++k) {
            const __m512i value = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(block + 16 * k), inverse)),
                                                                    _mm512_set1_epi32(-127)), _mm512_set1_epi32(127));
            _mm_store_si128(reinterpret_cast<__m128i*>(out[b].q + 16 * k), _mm512_cvtepi32_epi8(value));
            out[b].bsums[k] = int16_t(_mm512_reduce_add_epi32(value));
        }
    }
}
// 64-value blocks in q2_place order, with their lane sums.
alignas(64) constexpr uint8_t q2_order[64] = {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61,
                                              2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63};
SD_TARGET("avx512f,avx512bw,avx512vbmi")
void quantize_q8s_avx512(const float* x, size_t blocks, Q8S* out) {
    for (size_t b = 0; b < blocks; ++b) {
        float d;
        const __m512i q = _mm512_permutexvar_epi8(_mm512_load_si512(q2_order), q8_rounded(x + 64 * b, d));
        out[b].d = d;
        _mm512_store_si512(out[b].q, q);
        _mm512_store_si512(out[b].lanes, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_set1_epi8(1), q), _mm512_set1_epi16(1)));
    }
}
// The same rounding with AVX2 (the same maximum, products and conversion): 32 values rounded, clamped and packed in their order.
SD_TARGET("avx2,fma,f16c")
inline __m256i q8_pack32(const float* x, __m256 inverse) {
    const __m256i low = _mm256_set1_epi32(-127), high = _mm256_set1_epi32(127);
    __m256i v[4];
    for (int k = 0; k < 4; ++k) v[k] = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8 * k), inverse)), low), high);
    // (the packs work within each 128 bits: dwords a0-3 b0-3 c0-3 d0-3 | a4-7 b4-7 c4-7 d4-7, put back in order)
    const __m256i bytes = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
    return _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}
SD_TARGET("avx2,fma,f16c")
inline float amax256(const float* x, size_t n) {
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 most = _mm256_setzero_ps();
    for (size_t i = 0; i < n; i += 8) most = _mm256_max_ps(most, _mm256_and_ps(_mm256_loadu_ps(x + i), magnitude));
    alignas(32) float lane[8];
    _mm256_store_ps(lane, most);
    float amax = 0;
    for (int i = 0; i < 8; ++i) amax = std::max(amax, lane[i]);
    return amax;
}
SD_TARGET("avx2,fma,f16c")
void quantize_q8k_avx2(const float* x, size_t blocks, Q8K* out) {
    for (size_t b = 0; b < blocks; ++b) {
        const float* block = x + 256 * b;
        const float amax = amax256(block, 256);
        if (amax == 0 || !std::isfinite(amax)) { out[b].d = 0; std::memset(out[b].q, 0, 256); std::memset(out[b].bsums, 0, sizeof(out[b].bsums)); continue; }
        const __m256 inverse = _mm256_set1_ps(127.0f / amax);
        const __m256i ones8 = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1);
        out[b].d = amax / 127.0f;
        for (int k = 0; k < 8; ++k) {
            const __m256i packed = q8_pack32(block + 32 * k, inverse);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[b].q + 32 * k), packed);
            const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, packed), ones16);
            const __m128i lo = _mm256_castsi256_si128(s32), hi = _mm256_extracti128_si256(s32, 1);
            const __m128i p0 = _mm_hadd_epi32(lo, hi);
            const __m128i p1 = _mm_hadd_epi32(p0, p0);
            out[b].bsums[2 * k] = int16_t(_mm_cvtsi128_si32(p1));
            out[b].bsums[2 * k + 1] = int16_t(_mm_extract_epi32(p1, 1));
        }
    }
}
SD_TARGET("avx2,fma,f16c")
void quantize_q8s_avx2(const float* x, size_t blocks, Q8S* out) {
    const __m256i ones8 = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1);
    for (size_t b = 0; b < blocks; ++b) {
        const float* block = x + 64 * b;
        const float amax = amax256(block, 64);
        alignas(32) int8_t natural[64] = {};
        if (amax == 0 || !std::isfinite(amax)) out[b].d = 0;
        else {
            const __m256 inverse = _mm256_set1_ps(127.0f / amax);
            out[b].d = amax / 127.0f;
            _mm256_store_si256(reinterpret_cast<__m256i*>(natural), q8_pack32(block, inverse));
            _mm256_store_si256(reinterpret_cast<__m256i*>(natural + 32), q8_pack32(block + 32, inverse));
        }
        for (int p = 0; p < 64; ++p) out[b].q[p] = natural[q2_order[p]];
        for (int h = 0; h < 2; ++h) {
            const __m256i q = _mm256_load_si256(reinterpret_cast<const __m256i*>(out[b].q + 32 * h));
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[b].lanes + 8 * h), _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, q), ones16));
        }
    }
}
#endif
using QuantizeK = void (*)(const float*, size_t, Q8K*);
using QuantizeS = void (*)(const float*, size_t, Q8S*);
inline QuantizeK quantize_k(int level) {
#ifdef SD_X86
    if (level == 2 || level == 3) return quantize_q8k_avx512;
    if (level == 1 || level == 4) return quantize_q8k_avx2;
#endif
    (void)level;
    return quantize_q8k;
}
inline QuantizeS quantize_s(int level) {
#ifdef SD_X86
    if (level == 2 || level == 3) return quantize_q8s_avx512;
    if (level == 1 || level == 4) return quantize_q8s_avx2;
#endif
    (void)level;
    return quantize_q8s;
}

// --- scalar kernels: the reference the wide ones must equal ---

// IQ2_XXS: a group of 32 values (ib) has a scale nibble ls; a value is d * (2 ls + 1) / 8 * grid * sign.
void iq2_xxs_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    const uint8_t* grid = iq_table(16);
    for (size_t r = 0; r < count; ++r) {
        float acc[16] = {};
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* block = row + r * stride + 66 * b;
            int32_t lane[16] = {};
            for (int v = 0; v < 256; ++v) {
                const int ib = v / 32, l = (v % 32) / 8, j = v % 8;
                const uint32_t aux = load32(block + 2 + 8 * ib + 4);
                const unsigned signs = iq_signs((aux >> (7 * l)) & 127);
                const int value = x[b].q[v];
                lane[(v % 64) / 4] += int32_t(2 * (aux >> 28) + 1) * int(grid[8 * block[2 + 8 * ib + l] + j]) * ((signs >> j) & 1 ? -value : value);
            }
            const float scale = half_at(block) * x[b].d * 0.125f;
            for (int k = 0; k < 16; ++k) acc[k] = std::fma(float(lane[k]), scale, acc[k]);
        }
        out[r] = reduce16(acc);
    }
}
// IQ2_S: 16 values share a scale nibble; ten-bit grid indices, a sign byte a grid row.
void iq2_s_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    const uint8_t* grid = iq_table(22);
    for (size_t r = 0; r < count; ++r) {
        float acc[16] = {};
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* block = row + r * stride + 82 * b;
            int32_t lane[16] = {};
            for (int v = 0; v < 256; ++v) {
                const int ib = v / 32, l = (v % 32) / 8, j = v % 8, half = (v % 32) / 16;
                const unsigned index = block[2 + 4 * ib + l] | ((unsigned(block[66 + ib]) << (8 - 2 * l)) & 0x300);
                const unsigned signs = block[34 + 4 * ib + l];
                const int value = x[b].q[v];
                lane[(v % 64) / 4] += int32_t(2 * ((block[74 + ib] >> (4 * half)) & 15) + 1) * int(grid[8 * index + j]) * ((signs >> j) & 1 ? -value : value);
            }
            const float scale = half_at(block) * x[b].d * 0.125f;
            for (int k = 0; k < 16; ++k) acc[k] = std::fma(float(lane[k]), scale, acc[k]);
        }
        out[r] = reduce16(acc);
    }
}
// IQ2_XS: 74 bytes per 256 values (d, 32x uint16: 9-bit grid index + 7-bit signs, 8 bytes of 4-bit group scales).
void iq2_xs_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    const uint8_t* grid = iq_table(17);
    for (size_t r = 0; r < count; ++r) {
        float acc[16] = {};
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* block = row + r * stride + 74 * b;
            int32_t lane[16] = {};
            for (int v = 0; v < 256; ++v) {
                const int g = v / 8, j = v % 8, ib = v / 32, half = (v % 32) / 16;
                uint16_t q;
                std::memcpy(&q, block + 2 + 2 * g, 2);
                const unsigned index = q & 511u;
                const unsigned signs = iq_signs((q >> 9) & 127u);
                const int value = x[b].q[v];
                lane[(v % 64) / 4] += int32_t(2 * ((block[66 + ib] >> (4 * half)) & 15) + 1) * int(grid[8 * index + j]) * ((signs >> j) & 1 ? -value : value);
            }
            const float scale = half_at(block) * (x[b].d * 0.125f);
            for (int k = 0; k < 16; ++k) acc[k] = std::fma(float(lane[k]), scale, acc[k]);
        }
        out[r] = reduce16(acc);
    }
}
// IQ3_XXS: 98 bytes per 256 values (d, 64x 8-bit 4-value grid indices, 8x uint32 aux: four 7-bit signs + 4-bit scale).
void iq3_xxs_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    const uint8_t* grid = iq_table(18);
    for (size_t r = 0; r < count; ++r) {
        float acc[16] = {};
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* block = row + r * stride + 98 * b;
            int32_t lane[16] = {};
            for (int v = 0; v < 256; ++v) {
                const int ib = v / 32, l = (v % 32) / 8, j = v % 8;
                const uint32_t aux = load32(block + 66 + 4 * ib);
                const unsigned signs = iq_signs((aux >> (7 * l)) & 127u);
                const unsigned gval = grid[4 * block[2 + 8 * ib + 2 * l + j / 4] + j % 4];
                const int value = x[b].q[v];
                lane[(v % 64) / 4] += int32_t(2 * (aux >> 28) + 1) * int(gval) * ((signs >> j) & 1 ? -value : value);
            }
            const float scale = half_at(block) * (x[b].d * 0.25f);
            for (int k = 0; k < 16; ++k) acc[k] = std::fma(float(lane[k]), scale, acc[k]);
        }
        out[r] = reduce16(acc);
    }
}
// IQ4_NL: eight 18-byte blocks (32 values each, 144 bytes per 256 values); |iq4_values[n]| <= 127 so pair sums fit int16 without saturation.
void iq4_nl_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    for (size_t r = 0; r < count; ++r) {
        float acc[16] = {};
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* base = row + r * stride + 144 * b;
            const float xd = x[b].d;
            for (int c = 0; c < 4; ++c) {
                const uint8_t* blk0 = base + 36 * c;
                const uint8_t* blk1 = blk0 + 18;
                int32_t lane[16] = {};
                const int8_t* q = x[b].q + 64 * c;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte0 = blk0[2 + j];
                    lane[j / 4] += int32_t(iq4_values[byte0 & 15]) * int32_t(q[j]);
                    lane[4 + j / 4] += int32_t(iq4_values[byte0 >> 4]) * int32_t(q[16 + j]);
                    const uint8_t byte1 = blk1[2 + j];
                    lane[8 + j / 4] += int32_t(iq4_values[byte1 & 15]) * int32_t(q[32 + j]);
                    lane[12 + j / 4] += int32_t(iq4_values[byte1 >> 4]) * int32_t(q[48 + j]);
                }
                const float s0 = half_at(blk0) * xd, s1 = half_at(blk1) * xd;
                for (int k = 0; k < 8; ++k) acc[k] = std::fma(float(lane[k]), s0, acc[k]);
                for (int k = 8; k < 16; ++k) acc[k] = std::fma(float(lane[k]), s1, acc[k]);
            }
        }
        out[r] = reduce16(acc);
    }
}
// Q2_0: 64 values of an FP16 scale and two-bit codes, the value scale * (code - 1); the activations in q2_place order.
void q2_0_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8S* x, size_t blocks, float* out) {
    for (size_t r = 0; r < count; ++r) {
        float acc[16] = {};
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* block = row + r * stride + 18 * b;
            int32_t lane[16] = {};
            for (int position = 0; position < 64; ++position) {
                const int m = position / 16, k = position % 16;
                lane[position / 4] += int32_t((block[2 + k] >> (2 * m)) & 3) * x[b].q[position];
            }
            const float scale = half_at(block) * x[b].d;
            for (int k = 0; k < 16; ++k) acc[k] = std::fma(float(lane[k] - x[b].lanes[k]), scale, acc[k]);
        }
        out[r] = reduce16(acc);
    }
}
// Q4_K / Q5_K (256 values, eight 32-value groups with 6-bit scales/mins): 16 exact int32 lanes per block (four values per lane,
// summed across four 64-value chunks) times d * x.d, minus the exact integer min term times dmin * x.d.
template<int kind>
void k45_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    constexpr size_t bytes = kind == 13 ? 176 : 144;
    for (size_t r = 0; r < count; ++r) {
        float acc[16] = {};
        float min_acc = 0;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = row + r * stride + bytes * b;
            uint8_t sc[8], mn[8];
            for (int g = 0; g < 4; ++g) {
                sc[g] = blk[4 + g] & 63;
                mn[g] = blk[8 + g] & 63;
            }
            for (int g = 4; g < 8; ++g) {
                sc[g] = uint8_t((blk[8 + g] & 15) | ((blk[g] >> 6) << 4));
                mn[g] = uint8_t((blk[8 + g] >> 4) | ((blk[4 + g] >> 6) << 4));
            }
            int32_t lane[16] = {};
            const uint8_t* qs = blk + (kind == 13 ? 48 : 16);
            const uint8_t* qh = blk + 16;
            for (int p = 0; p < 4; ++p) {
                const uint8_t* c = qs + 32 * p;
                const int8_t* qx = x[b].q + 64 * p;
                for (int l = 0; l < 32; ++l) {
                    int w0 = c[l] & 15;
                    int w1 = c[l] >> 4;
                    if constexpr (kind == 13) {
                        w0 |= ((qh[l] >> (2 * p)) & 1) << 4;
                        w1 |= ((qh[l] >> (2 * p + 1)) & 1) << 4;
                    }
                    lane[l / 4] += int32_t(sc[2 * p]) * (w0 * int32_t(qx[l]));
                    lane[8 + l / 4] += int32_t(sc[2 * p + 1]) * (w1 * int32_t(qx[32 + l]));
                }
            }
            int32_t min_sum = 0;
            for (int g = 0; g < 8; ++g) min_sum += int32_t(mn[g]) * (int32_t(x[b].bsums[2 * g]) + int32_t(x[b].bsums[2 * g + 1]));
            const float scale = half_at(blk) * x[b].d;
            const float min_scale = half_at(blk + 2) * x[b].d;
            for (int k = 0; k < 16; ++k) acc[k] = std::fma(float(lane[k]), scale, acc[k]);
            min_acc += float(min_sum) * min_scale;
        }
        out[r] = reduce16(acc) - min_acc;
    }
}
void q4_k_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    k45_int_scalar<12>(row, stride, count, x, blocks, out);
}
void q5_k_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    k45_int_scalar<13>(row, stride, count, x, blocks, out);
}
// Q6_K (256 values, sixteen 16-value groups with signed int8 scales and 6-bit codes minus 32).
void q6_k_int_scalar(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    for (size_t r = 0; r < count; ++r) {
        float acc[16] = {};
        float min_acc = 0;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = row + r * stride + 210 * b;
            int32_t lane[16] = {};
            for (int h = 0; h < 2; ++h) {
                const uint8_t* low = blk + 64 * h;
                const uint8_t* high = blk + 128 + 32 * h;
                const int8_t* qx = x[b].q + 128 * h;
                for (int q = 0; q < 4; ++q) {
                    const uint8_t* lo = low + 32 * (q % 2);
                    const int lshift = 4 * (q / 2);
                    const int hshift = 2 * q;
                    for (int l = 0; l < 32; ++l) {
                        const int g = 8 * h + 2 * q + l / 16;
                        const int sc = int(int8_t(blk[192 + g]));
                        const int w = int(((lo[l] >> lshift) & 15) | (((high[l] >> hshift) & 3) << 4));
                        const int pos = 32 * (q % 2) + l;
                        lane[pos / 4] += sc * (w * int32_t(qx[32 * q + l]));
                    }
                }
            }
            int32_t sub_sum = 0;
            for (int g = 0; g < 16; ++g) sub_sum += int32_t(int8_t(blk[192 + g])) * int32_t(x[b].bsums[g]);
            sub_sum *= 32;
            const float scale = half_at(blk + 208) * x[b].d;
            for (int k = 0; k < 16; ++k) acc[k] = std::fma(float(lane[k]), scale, acc[k]);
            min_acc += float(sub_sum) * scale;
        }
        out[r] = reduce16(acc) - min_acc;
    }
}

#ifdef SD_X86
// --- AVX-512 (F, BW, VBMI) kernels, up to four rows at a time sharing the activations ---

// A block's F16 scale by the F16C instruction (half_at's portable conversion branches: twice the time of Q2_0's whole down on Zen 5).
SD_TARGET("f16c")
inline float half_f16c(const uint8_t* p) { uint16_t bits; std::memcpy(&bits, p, 2); return SD_HALF_TO_FLOAT(bits); }
inline uint64_t grid_row(const uint8_t* grid, unsigned offset) { uint64_t row; std::memcpy(&row, grid + offset, 8); return row; }
// The eight grid rows at these byte offsets, as 64 bytes.
SD_TARGET("avx512f,avx512bw,avx2")
inline __m512i grid64(const uint8_t* grid, const uint16_t* offset) {
    const __m128i a = _mm_set_epi64x(int64_t(grid_row(grid, offset[1])), int64_t(grid_row(grid, offset[0])));
    const __m128i b = _mm_set_epi64x(int64_t(grid_row(grid, offset[3])), int64_t(grid_row(grid, offset[2])));
    const __m128i c = _mm_set_epi64x(int64_t(grid_row(grid, offset[5])), int64_t(grid_row(grid, offset[4])));
    const __m128i d = _mm_set_epi64x(int64_t(grid_row(grid, offset[7])), int64_t(grid_row(grid, offset[6])));
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(b, a)), _mm256_set_m128i(d, c), 1);
}
// Word orders as tables (there is no _mm512_setr_epi16): a group's scale twice, and the chunk's four groups a 128 bits each.
alignas(64) constexpr int16_t scale_pairs[32] = {0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29,
                                                 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29};
alignas(64) constexpr int16_t chunk_groups[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
    {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
    {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15}};
// The IQ2_XXS block's index bytes as zero-extended words: one VBMI permute with the odd bytes masked to zero.
alignas(64) constexpr uint8_t index_words[64] = {0, 0, 1, 0, 2, 0, 3, 0, 8, 0, 9, 0, 10, 0, 11, 0, 16, 0, 17, 0, 18, 0, 19, 0, 24, 0, 25, 0, 26, 0, 27, 0,
                                                 32, 0, 33, 0, 34, 0, 35, 0, 40, 0, 41, 0, 42, 0, 43, 0, 48, 0, 49, 0, 50, 0, 51, 0, 56, 0, 57, 0, 58, 0, 59, 0};
// A block's integer work for one row, prepared at once with vector code: its 32 grid rows' byte offsets, sign bytes (one a grid row) and
// 16 group scales (2 ls + 1, a 16-value group each).
struct IntPrepared {
    alignas(64) uint16_t offset[32];
    alignas(64) uint16_t code[32];     // IQ2_XXS: each grid row as eight 2-bit codes (iq2_xxs_codes)
    alignas(64) uint8_t sign[32];
    alignas(64) int16_t scale[32];
    const uint8_t* signs;
};
// IQ2_XXS's grid rows hold only 8, 25 and 43: a row is eight 2-bit codes (0, 1, 2), and the 256 rows' codes (512 bytes) fit in eight
// registers, so a block's 32 rows are looked up there, not in memory. Null if the grid is not of those values.
const uint16_t* iq2_xxs_codes() {
    static const std::vector<uint16_t> codes = [] {
        const uint8_t* grid = iq_table(16);
        std::vector<uint16_t> out(256);
        for (int row = 0; row < 256; ++row)
            for (int j = 0; j < 8; ++j) {
                const uint8_t value = grid[8 * row + j];
                if (value != 8 && value != 25 && value != 43) return std::vector<uint16_t>();
                out[row] |= uint16_t((value == 8 ? 0 : value == 25 ? 1 : 2) << (2 * j));
            }
        return out;
    }();
    return codes.empty() ? nullptr : codes.data();
}
struct CodeTable { __m512i part[8]; };
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2")
inline __m512i codes_of(const CodeTable& table, __m512i index) {
    const __m512i r0 = _mm512_permutex2var_epi16(table.part[0], index, table.part[1]), r1 = _mm512_permutex2var_epi16(table.part[2], index, table.part[3]);
    const __m512i r2 = _mm512_permutex2var_epi16(table.part[4], index, table.part[5]), r3 = _mm512_permutex2var_epi16(table.part[6], index, table.part[7]);
    const __mmask32 bit6 = _mm512_test_epi16_mask(index, _mm512_set1_epi16(64)), bit7 = _mm512_test_epi16_mask(index, _mm512_set1_epi16(128));
    return _mm512_mask_mov_epi16(_mm512_mask_mov_epi16(r0, bit6, r1), bit7, _mm512_mask_mov_epi16(r2, bit6, r3));
}
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2")
inline void prepare_iq2_xxs(const uint8_t* block, IntPrepared& p, __m512i low, __m512i high, const CodeTable* table) {
    // Bytes 2..66: per 32-value group four index bytes, then its aux word (four 7-bit sign fields and the scale nibble).
    const __m512i words = _mm512_loadu_si512(block + 2);
    const __m512i index = _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, _mm512_load_si512(index_words), words);
    const __m256i aux = _mm512_castsi512_si256(_mm512_permutexvar_epi32(_mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0), words));
    if (table) _mm512_store_si512(p.code, codes_of(*table, index));
    else _mm512_store_si512(p.offset, _mm512_slli_epi16(index, 3));
    // (the 128-entry sign table, seven bits and their parity, is in two registers: one VBMI lookup takes all 32 fields)
    _mm256_store_si256(reinterpret_cast<__m256i*>(p.sign),
                       _mm512_castsi512_si256(_mm512_permutex2var_epi8(low, _mm512_castsi256_si512(aux_fields(aux)), high)));
    // (each group's scale for both of its 16-value halves)
    const __m512i scale = _mm512_cvtepu32_epi64(_mm256_add_epi32(_mm256_slli_epi32(_mm256_srli_epi32(aux, 28), 1), _mm256_set1_epi32(1)));
    const __m512i doubled = _mm512_or_si512(scale, _mm512_slli_epi64(scale, 16));
    _mm512_store_si512(p.scale, _mm512_permutexvar_epi16(_mm512_load_si512(scale_pairs), doubled));
    p.signs = p.sign;
}
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2")
inline void prepare_iq2_xs(const uint8_t* b, IntPrepared& p, __m512i low, __m512i high) {
    const __m512i q = _mm512_loadu_si512(b + 2);
    _mm512_store_si512(p.offset, _mm512_slli_epi16(_mm512_and_si512(q, _mm512_set1_epi16(511)), 3));
    const __m256i fields = _mm512_cvtepi16_epi8(_mm512_srli_epi16(q, 9));
    _mm256_store_si256(reinterpret_cast<__m256i*>(p.sign),
                       _mm512_castsi512_si256(_mm512_permutex2var_epi8(low, _mm512_castsi256_si512(fields), high)));
    const __m256i nibbles = _mm256_cvtepu8_epi16(nibbles16(b + 66));
    const __m256i sc = _mm256_add_epi16(_mm256_slli_epi16(nibbles, 1), _mm256_set1_epi16(1));
    // Full 64-byte zero-extended store prevents 32B->64B store-to-load forwarding stalls in chunk_weights.
    _mm512_store_si512(p.scale, _mm512_zextsi256_si512(sc));
    p.signs = p.sign;
}
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2")
inline void prepare_iq2_s(const uint8_t* b, IntPrepared& p) {
    // Word g takes qh[g / 4] in both bytes; shifting by 2 (g % 4) brings its two bits to bits 8 and 9 (as the F32 kernels do).
    const __m512i qh = _mm512_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 66)));
    const __m512i spread = _mm512_setr_epi32(0x00000000, 0x00000000, 0x01010101, 0x01010101, 0x02020202, 0x02020202, 0x03030303, 0x03030303,
                                             0x04040404, 0x04040404, 0x05050505, 0x05050505, 0x06060606, 0x06060606, 0x07070707, 0x07070707);
    const __m512i high = _mm512_srlv_epi16(_mm512_shuffle_epi8(qh, spread), _mm512_set1_epi64(0x0006000400020000));
    const __m512i index = _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2))),
                                          _mm512_and_si512(high, _mm512_set1_epi16(0x300)));
    _mm512_store_si512(p.offset, _mm512_slli_epi16(index, 3));
    const __m256i nibbles = _mm256_cvtepu8_epi16(nibbles16(b + 74));
    const __m256i sc = _mm256_add_epi16(_mm256_slli_epi16(nibbles, 1), _mm256_set1_epi16(1));
    // Full 64-byte zero-extended store prevents 32B->64B store-to-load forwarding stalls in chunk_weights.
    _mm512_store_si512(p.scale, _mm512_zextsi256_si512(sc));
    p.signs = b + 34;
}
// One 64-value chunk c of a prepared row against x's chunk q: its sixteen lanes added to `lanes`. With VNNI, vpdpwssd takes the
// scaled pair sums and the add in one instruction (the same integers: |weight times q| <= 43 * 127, a pair under 2^15).
// What of a chunk does not depend on x: its 64 weights (unsigned), the scales of its groups and its sign bits (put on x, not the weights).
// Two routes of one expert make these once (iq2_int_rows512_pair) and take them against both their x.
struct ChunkWeights { __m512i weights, scales; __mmask64 signs; };
// (forced inline, as the three below: MSVC left a struct of vectors returned by value to a call through memory, and the IQ2 gate and up of
// one route took 440 us in place of 86 on a Ryzen 7 9700X)
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2")
SD_INLINE ChunkWeights chunk_weights(const uint8_t* grid, bool coded, const IntPrepared& p, unsigned c) {
    uint64_t signs; std::memcpy(&signs, p.signs + 8 * c, 8);
    __m512i weights;
    if (coded) {
        // (a row's code in each 64 bits; multishift takes its bits 2j.. into byte j, and the byte's two low bits name 8, 25 or 43)
        const __m512i rows = _mm512_cvtepu16_epi64(_mm_load_si128(reinterpret_cast<const __m128i*>(p.code + 8 * c)));
        const __m512i fields = _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0E0C0A0806040200), rows), _mm512_set1_epi8(3));
        weights = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), fields);
    } else weights = grid64(grid, p.offset + 8 * c);
    // (each 128 bits: sixteen values of one group: the chunk's groups 4c .. 4c + 3)
    const __m512i scales = _mm512_permutexvar_epi16(_mm512_load_si512(chunk_groups[c]), _mm512_load_si512(p.scale));
    return {weights, scales, __mmask64(signs)};
}
// A chunk's weights against x's chunk q: its sixteen lanes added to `lanes`.
template<bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,avx512vnni")
SD_INLINE __m512i chunk_dot(const ChunkWeights& w, __m512i q, __m512i lanes) {
    const __m512i signed_q = _mm512_mask_sub_epi8(q, w.signs, _mm512_setzero_si512(), q);
    const __m512i pairs = _mm512_maddubs_epi16(w.weights, signed_q);
    if constexpr (vnni) return _mm512_dpwssd_epi32(lanes, pairs, w.scales);
    else return _mm512_add_epi32(lanes, _mm512_madd_epi16(pairs, w.scales));
}
template<bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,avx512vnni")
SD_INLINE __m512i chunk_lanes(const uint8_t* grid, bool coded, const IntPrepared& p, unsigned c, __m512i q, __m512i lanes) {
    return chunk_dot<vnni>(chunk_weights(grid, coded, p, c), q, lanes);
}
// A block's integer lanes times its F32 scale, added to the row's F32 lanes.
SD_TARGET("avx512f,avx512bw,avx2")
inline __m512 scaled_lanes(__m512i lanes, float scale, __m512 acc) { return _mm512_fmadd_ps(_mm512_cvtepi32_ps(lanes), _mm512_set1_ps(scale), acc); }
template<int kind, int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq2_int_rows512(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    constexpr size_t bytes = kind == 16 ? 66 : kind == 17 ? 74 : 82;
    const uint8_t* grid = iq_table(kind);
    const __m512i low = _mm512_loadu_si512(sign_table.value), high = _mm512_loadu_si512(sign_table.value + 64);
    const uint16_t* codes = kind == 16 ? iq2_xxs_codes() : nullptr;
    CodeTable table;
    if (codes) for (int k = 0; k < 8; ++k) table.part[k] = _mm512_loadu_si512(codes + 32 * k);
    // (the accumulators are separate locals, not arrays: GCC kept an array of them in memory, four 512-bit stores every block, and
    // cl.exe does the same: rows512)
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    IntPrepared prepared[N];
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<bytes, N>(row, stride, b);
        for (int r = 0; r < N; ++r) {
            const uint8_t* block = row + size_t(r) * stride + b * bytes;
            if constexpr (kind == 16) prepare_iq2_xxs(block, prepared[r], low, high, codes ? &table : nullptr);
            else if constexpr (kind == 17) prepare_iq2_xs(block, prepared[r], low, high);
            else prepare_iq2_s(block, prepared[r]);
        }
        __m512i lanes0 = _mm512_setzero_si512(), lanes1 = lanes0, lanes2 = lanes0, lanes3 = lanes0;
        for (unsigned c = 0; c < 4; ++c) {
            const __m512i q = _mm512_load_si512(x[b].q + 64 * c);
            lanes0 = chunk_lanes<vnni>(grid, codes != nullptr, prepared[0], c, q, lanes0);
            if constexpr (N > 1) lanes1 = chunk_lanes<vnni>(grid, codes != nullptr, prepared[1], c, q, lanes1);
            if constexpr (N > 2) lanes2 = chunk_lanes<vnni>(grid, codes != nullptr, prepared[2], c, q, lanes2);
            if constexpr (N > 3) lanes3 = chunk_lanes<vnni>(grid, codes != nullptr, prepared[3], c, q, lanes3);
        }
        const float d = x[b].d * 0.125f;
        const uint8_t* block = row + b * bytes;
        acc0 = scaled_lanes(lanes0, half_f16c(block) * d, acc0);
        if constexpr (N > 1) acc1 = scaled_lanes(lanes1, half_f16c(block + stride) * d, acc1);
        if constexpr (N > 2) acc2 = scaled_lanes(lanes2, half_f16c(block + 2 * stride) * d, acc2);
        if constexpr (N > 3) acc3 = scaled_lanes(lanes3, half_f16c(block + 3 * stride) * d, acc3);
    }
    out[0] = total512(acc0);
    if constexpr (N > 1) out[1] = total512(acc1);
    if constexpr (N > 2) out[2] = total512(acc2);
    if constexpr (N > 3) out[3] = total512(acc3);
}
// iq2_int_rows512 of up to two rows for two routes of one expert (x0 and x1): each block's rows are prepared and each chunk's weights made
// once, then taken against both. Each route's sums are those iq2_int_rows512 makes of it, bit for bit (the same integers, added in the same
// order). The weights' decoding is most of a route's integer work: a core ran it compute-bound (a 7500F, 148 us a route hot against 159 cold).
template<int kind, int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq2_int_rows512_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    static_assert(N == 1 || N == 2);
    constexpr size_t bytes = kind == 16 ? 66 : kind == 17 ? 74 : 82;
    const uint8_t* grid = iq_table(kind);
    const __m512i low = _mm512_loadu_si512(sign_table.value), high = _mm512_loadu_si512(sign_table.value + 64);
    const uint16_t* codes = kind == 16 ? iq2_xxs_codes() : nullptr;
    CodeTable table;
    if (codes) for (int k = 0; k < 8; ++k) table.part[k] = _mm512_loadu_si512(codes + 32 * k);
    // (separate locals, as iq2_int_rows512 keeps them: route 0's rows a and b, route 1's)
    __m512 acc0a = _mm512_setzero_ps(), acc0b = acc0a, acc1a = acc0a, acc1b = acc0a;
    IntPrepared prepared[N];
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<bytes, N>(row, stride, b);
        for (int r = 0; r < N; ++r) {
            const uint8_t* block = row + size_t(r) * stride + b * bytes;
            if constexpr (kind == 16) prepare_iq2_xxs(block, prepared[r], low, high, codes ? &table : nullptr);
            else if constexpr (kind == 17) prepare_iq2_xs(block, prepared[r], low, high);
            else prepare_iq2_s(block, prepared[r]);
        }
        __m512i lanes0a = _mm512_setzero_si512(), lanes0b = lanes0a, lanes1a = lanes0a, lanes1b = lanes0a;
        for (unsigned c = 0; c < 4; ++c) {
            const __m512i q0 = _mm512_load_si512(x0[b].q + 64 * c), q1 = _mm512_load_si512(x1[b].q + 64 * c);
            const ChunkWeights wa = chunk_weights(grid, codes != nullptr, prepared[0], c);
            lanes0a = chunk_dot<vnni>(wa, q0, lanes0a);
            lanes1a = chunk_dot<vnni>(wa, q1, lanes1a);
            if constexpr (N > 1) {
                const ChunkWeights wb = chunk_weights(grid, codes != nullptr, prepared[1], c);
                lanes0b = chunk_dot<vnni>(wb, q0, lanes0b);
                lanes1b = chunk_dot<vnni>(wb, q1, lanes1b);
            }
        }
        const float d0 = x0[b].d * 0.125f, d1 = x1[b].d * 0.125f;
        const uint8_t* block = row + b * bytes;
        const float ha = half_f16c(block);
        acc0a = scaled_lanes(lanes0a, ha * d0, acc0a);
        acc1a = scaled_lanes(lanes1a, ha * d1, acc1a);
        if constexpr (N > 1) {
            const float hb = half_f16c(block + stride);
            acc0b = scaled_lanes(lanes0b, hb * d0, acc0b);
            acc1b = scaled_lanes(lanes1b, hb * d1, acc1b);
        }
    }
    out0[0] = total512(acc0a);
    out1[0] = total512(acc1a);
    if constexpr (N > 1) { out0[1] = total512(acc0b); out1[1] = total512(acc1b); }
}
// One row of IQ2_XXS / IQ2_XS / IQ2_S prepared and unpacked ONCE against R (3 or 4) shared routes (AVX-512).
// Bit-identical (0-ULP) to iq2_int_rows512: same chunk_dot order and same `half * (x.d * 0.125f)` scale grouping.
template<int kind, int R, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq2_int_multi512(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    constexpr size_t bytes = kind == 16 ? 66 : kind == 17 ? 74 : 82;
    const uint8_t* grid = iq_table(kind);
    const __m512i low = _mm512_loadu_si512(sign_table.value), high = _mm512_loadu_si512(sign_table.value + 64);
    const uint16_t* codes = kind == 16 ? iq2_xxs_codes() : nullptr;
    CodeTable table;
    if (codes) for (int k = 0; k < 8; ++k) table.part[k] = _mm512_loadu_si512(codes + 32 * k);
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        IntPrepared prepared;
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<bytes, 1>(rp, stride, b);
            const uint8_t* block = rp + b * bytes;
            if constexpr (kind == 16) prepare_iq2_xxs(block, prepared, low, high, codes ? &table : nullptr);
            else if constexpr (kind == 17) prepare_iq2_xs(block, prepared, low, high);
            else prepare_iq2_s(block, prepared);
            __m512i l0 = _mm512_setzero_si512(), l1 = l0, l2 = l0, l3 = l0;
            for (unsigned c = 0; c < 4; ++c) {
                const ChunkWeights w = chunk_weights(grid, codes != nullptr, prepared, c);
                l0 = chunk_dot<vnni>(w, _mm512_load_si512(x0[b].q + 64 * c), l0);
                l1 = chunk_dot<vnni>(w, _mm512_load_si512(x1[b].q + 64 * c), l1);
                l2 = chunk_dot<vnni>(w, _mm512_load_si512(x2[b].q + 64 * c), l2);
                if constexpr (R == 4) l3 = chunk_dot<vnni>(w, _mm512_load_si512(x3[b].q + 64 * c), l3);
            }
            const float h = half_f16c(block);
            a0 = scaled_lanes(l0, h * (x0[b].d * 0.125f), a0);
            a1 = scaled_lanes(l1, h * (x1[b].d * 0.125f), a1);
            a2 = scaled_lanes(l2, h * (x2[b].d * 0.125f), a2);
            if constexpr (R == 4) a3 = scaled_lanes(l3, h * (x3[b].d * 0.125f), a3);
        }
        outs[0][r] = total512(a0);
        outs[1][r] = total512(a1);
        outs[2][r] = total512(a2);
        if constexpr (R == 4) outs[3][r] = total512(a3);
    }
}
// Q2_0's 2-bit codes, each 128 bits m = 0..3 taking bits 2m and 2m + 1 of the block's 16 code bytes: a 16-bit variable shift and a
// mask, or (GFNI) one affine transform whose matrix in each 64 bits moves those two bits down (3 uops on Intel against 1).
template<bool gfni>
SD_TARGET("avx512f,avx512bw,gfni")
inline __m512i q2_int_codes(const uint8_t* block) {
    const __m512i bytes = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2)));
    if constexpr (gfni) {
        // (row 7 - i of a byte's matrix picks its output bit i: bit 0 <- bit 2m, bit 1 <- bit 2m + 1)
        const __m512i matrix = _mm512_setr_epi64(0x0102000000000000, 0x0102000000000000, 0x0408000000000000, 0x0408000000000000,
                                                 0x1020000000000000, 0x1020000000000000, 0x4080000000000000, 0x4080000000000000);
        return _mm512_gf2p8affine_epi64_epi8(bytes, matrix, 0);
    } else {
        const __m512i shifts = _mm512_setr_epi64(0, 0, 0x0002000200020002, 0x0002000200020002, 0x0004000400040004, 0x0004000400040004,
                                                 0x0006000600060006, 0x0006000600060006);
        return _mm512_and_si512(_mm512_srlv_epi16(bytes, shifts), _mm512_set1_epi8(3));
    }
}
// (with VNNI one vpdpbusd per row: the codes times q added to minus the bias, the same integers)
template<int N, bool gfni, bool vnni>
SD_TARGET("avx512f,avx512bw,avx2,f16c,gfni,avx512vnni")
void q2_0_int_rows512(const uint8_t* row, size_t stride, const Q8S* x, size_t blocks, float* out) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<18, N>(row, stride, b);
        const __m512i q = _mm512_load_si512(x[b].q);
        const __m512i bias = _mm512_load_si512(x[b].lanes);
        const __m512i minus = _mm512_sub_epi32(_mm512_setzero_si512(), bias);
        const uint8_t* block = row + 18 * b;
#define SD_Q2_LANES(r) (vnni ? _mm512_dpbusd_epi32(minus, q2_int_codes<gfni>(block + (r) * stride), q) \
                             : _mm512_sub_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(q2_int_codes<gfni>(block + (r) * stride), q), ones), bias))
#define SD_Q2_INT(r, acc) acc = scaled_lanes(SD_Q2_LANES(r), half_f16c(block + (r) * stride) * x[b].d, acc);
        SD_Q2_INT(0, acc0)
        if constexpr (N > 1) { SD_Q2_INT(1, acc1) }
        if constexpr (N > 2) { SD_Q2_INT(2, acc2) }
        if constexpr (N > 3) { SD_Q2_INT(3, acc3) }
#undef SD_Q2_INT
#undef SD_Q2_LANES
    }
    out[0] = total512(acc0);
    if constexpr (N > 1) out[1] = total512(acc1);
    if constexpr (N > 2) out[2] = total512(acc2);
    if constexpr (N > 3) out[3] = total512(acc3);
}
// q2_0_int_rows512 for two routes of one expert (x0 and x1, each route's products): each block's codes and scale made once and taken
// against both, each route's sums bit for bit those of the route alone.
template<int N, bool gfni, bool vnni>
SD_TARGET("avx512f,avx512bw,avx2,f16c,gfni,avx512vnni")
void q2_0_int_rows512_pair(const uint8_t* row, size_t stride, const Q8S* x0, const Q8S* x1, size_t blocks, float* out0, float* out1) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<18, N>(row, stride, b);
        const __m512i q0 = _mm512_load_si512(x0[b].q), q1 = _mm512_load_si512(x1[b].q);
        const __m512i bias0 = _mm512_load_si512(x0[b].lanes), bias1 = _mm512_load_si512(x1[b].lanes);
        const __m512i minus0 = _mm512_sub_epi32(_mm512_setzero_si512(), bias0), minus1 = _mm512_sub_epi32(_mm512_setzero_si512(), bias1);
        const uint8_t* block = row + 18 * b;
#define SD_Q2_PAIR_LANES(codes, q, minus, bias) (vnni ? _mm512_dpbusd_epi32(minus, codes, q) \
                             : _mm512_sub_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(codes, q), ones), bias))
#define SD_Q2_PAIR(r, acc0, acc1) { \
            const __m512i codes = q2_int_codes<gfni>(block + (r) * stride); \
            const float h = half_f16c(block + (r) * stride); \
            acc0 = scaled_lanes(SD_Q2_PAIR_LANES(codes, q0, minus0, bias0), h * x0[b].d, acc0); \
            acc1 = scaled_lanes(SD_Q2_PAIR_LANES(codes, q1, minus1, bias1), h * x1[b].d, acc1); }
        SD_Q2_PAIR(0, a0, b0)
        if constexpr (N > 1) SD_Q2_PAIR(1, a1, b1)
        if constexpr (N > 2) SD_Q2_PAIR(2, a2, b2)
        if constexpr (N > 3) SD_Q2_PAIR(3, a3, b3)
#undef SD_Q2_PAIR
#undef SD_Q2_PAIR_LANES
    }
    out0[0] = total512(a0); out1[0] = total512(b0);
    if constexpr (N > 1) { out0[1] = total512(a1); out1[1] = total512(b1); }
    if constexpr (N > 2) { out0[2] = total512(a2); out1[2] = total512(b2); }
    if constexpr (N > 3) { out0[3] = total512(a3); out1[3] = total512(b3); }
}
// --- AVX2 kernels: the AVX-512 kernels' sixteen lanes as two 256-bit halves (lanes 0-7 and 8-15), the same integers and the same F32
// operations in the same order, so the same bits. For CPUs without AVX-512 (Intel's 12th to 14th generation, Zen 3 and before) ---

// Four grid rows' eight bytes each, as 32 bytes.
SD_TARGET("avx2,fma,f16c")
inline __m256i grid32(const uint8_t* grid, const uint16_t* offset) {
    return _mm256_set_epi64x(int64_t(grid_row(grid, offset[3])), int64_t(grid_row(grid, offset[2])), int64_t(grid_row(grid, offset[1])),
                             int64_t(grid_row(grid, offset[0])));
}
// IQ2_XXS's 7-bit sign fields as eight bytes each, 0xFF where the value is negative (sign_table's bit for bit, its parity bit too).
struct SignMasks {
    uint64_t value[128];
    constexpr SignMasks() : value() {
        for (unsigned bits = 0; bits < 128; ++bits) {
            unsigned parity = bits ^ (bits >> 4); parity ^= parity >> 2; parity ^= parity >> 1;
            const unsigned signs = bits | ((parity & 1u) << 7);
            for (unsigned j = 0; j < 8; ++j) if (signs >> j & 1) value[bits] |= uint64_t(0xFF) << (8 * j);
        }
    }
};
constexpr SignMasks sign_masks;
// IQ2_XXS's group g (32 values) read straight from its block against x's 32 values: the four grid rows its index bytes name, the
// signs of its four 7-bit fields, its one scale; eight of the AVX-512 kernels' lanes (no prepared block in between).
// What of a 32-value group does not depend on x: its four grid rows, the masks of its negative values and its scales. Two routes of one
// expert make it once (iq2_int_rows256_pair).
struct GroupWeights256 { __m256i weights, negative, scales; };
// A group's weights against x's 32 values: eight lanes added to `lanes`.
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE __m256i group_dot256(const GroupWeights256& w, __m256i q, __m256i lanes) {
    const __m256i signed_q = _mm256_sub_epi8(_mm256_xor_si256(q, w.negative), w.negative);
    const __m256i pairs = _mm256_maddubs_epi16(w.weights, signed_q);
    if constexpr (vnni) return _mm256_dpwssd_avx_epi32(lanes, pairs, w.scales);
    else return _mm256_add_epi32(lanes, _mm256_madd_epi16(pairs, w.scales));
}
SD_TARGET("avx2,fma,f16c")
SD_INLINE GroupWeights256 iq2_xxs_weights256(const uint8_t* grid, const uint8_t* block, unsigned g) {
    const uint8_t* group = block + 2 + 8 * g;
    const uint32_t aux = load32(group + 4);
    const __m256i weights = _mm256_set_epi64x(int64_t(grid_row(grid, 8u * group[3])), int64_t(grid_row(grid, 8u * group[2])),
                                              int64_t(grid_row(grid, 8u * group[1])), int64_t(grid_row(grid, 8u * group[0])));
    const __m256i negative = _mm256_set_epi64x(int64_t(sign_masks.value[(aux >> 21) & 127]), int64_t(sign_masks.value[(aux >> 14) & 127]),
                                               int64_t(sign_masks.value[(aux >> 7) & 127]), int64_t(sign_masks.value[aux & 127]));
    return {weights, negative, _mm256_set1_epi16(int16_t(2 * (aux >> 28) + 1))};
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE __m256i iq2_xxs_group256(const uint8_t* grid, const uint8_t* block, unsigned g, __m256i q, __m256i lanes) {
    return group_dot256<vnni>(iq2_xxs_weights256(grid, block, g), q, lanes);
}
// A sign byte as eight bytes, 0xFF where its bit is set (IQ2_S's sign bytes).
struct ByteMasks {
    uint64_t value[256];
    constexpr ByteMasks() : value() {
        for (unsigned bits = 0; bits < 256; ++bits)
            for (unsigned j = 0; j < 8; ++j) if (bits >> j & 1) value[bits] |= uint64_t(0xFF) << (8 * j);
    }
};
constexpr ByteMasks byte_masks;
// IQ2_S's group g (32 values) read straight from its block: four ten-bit grid indices (a byte each and two bits of qh[g]), four
// sign bytes, the scale nibbles of its two 16-value halves; eight of the AVX-512 kernels' lanes.
SD_TARGET("avx2,fma,f16c")
SD_INLINE GroupWeights256 iq2_s_weights256(const uint8_t* grid, const uint8_t* block, unsigned g) {
    const uint8_t* qs = block + 2 + 4 * g;
    const unsigned high = block[66 + g];
    auto row = [&](unsigned l) { return int64_t(grid_row(grid, 8u * (qs[l] | ((high << (8 - 2 * l)) & 0x300)))); };
    const __m256i weights = _mm256_set_epi64x(row(3), row(2), row(1), row(0));
    const uint8_t* signs = block + 34 + 4 * g;
    const __m256i negative = _mm256_set_epi64x(int64_t(byte_masks.value[signs[3]]), int64_t(byte_masks.value[signs[2]]),
                                               int64_t(byte_masks.value[signs[1]]), int64_t(byte_masks.value[signs[0]]));
    const unsigned nibbles = block[74 + g];
    const __m256i scales = _mm256_set_m128i(_mm_set1_epi16(int16_t(2 * (nibbles >> 4) + 1)), _mm_set1_epi16(int16_t(2 * (nibbles & 15) + 1)));
    return {weights, negative, scales};
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE __m256i iq2_s_group256(const uint8_t* grid, const uint8_t* block, unsigned g, __m256i q, __m256i lanes) {
    return group_dot256<vnni>(iq2_s_weights256(grid, block, g), q, lanes);
}
// IQ2_XS's group g (32 values): four 16-bit words (9-bit grid index + 7-bit signs) and two 4-bit scale nibbles at offset 66 + g.
SD_TARGET("avx2,fma,f16c")
SD_INLINE GroupWeights256 iq2_xs_weights256(const uint8_t* grid, const uint8_t* block, unsigned g) {
    uint16_t qs[4];
    std::memcpy(qs, block + 2 + 8 * g, 8);
    const __m256i weights = _mm256_set_epi64x(int64_t(grid_row(grid, 8u * (qs[3] & 511u))), int64_t(grid_row(grid, 8u * (qs[2] & 511u))),
                                              int64_t(grid_row(grid, 8u * (qs[1] & 511u))), int64_t(grid_row(grid, 8u * (qs[0] & 511u))));
    const __m256i negative = _mm256_set_epi64x(int64_t(sign_masks.value[qs[3] >> 9]), int64_t(sign_masks.value[qs[2] >> 9]),
                                               int64_t(sign_masks.value[qs[1] >> 9]), int64_t(sign_masks.value[qs[0] >> 9]));
    const unsigned nibbles = block[66 + g];
    const __m256i scales = _mm256_set_m128i(_mm_set1_epi16(int16_t(2 * (nibbles >> 4) + 1)), _mm_set1_epi16(int16_t(2 * (nibbles & 15) + 1)));
    return {weights, negative, scales};
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE __m256i iq2_xs_group256(const uint8_t* grid, const uint8_t* block, unsigned g, __m256i q, __m256i lanes) {
    return group_dot256<vnni>(iq2_xs_weights256(grid, block, g), q, lanes);
}
// (vnni: AVX-VNNI's vpdpwssd and vpdpbusd, Intel's 12th generation on and Zen 5, as the AVX-512 kernels use VNNI)
template<int kind, int N, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq2_int_rows256(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    constexpr size_t bytes = kind == 16 ? 66 : kind == 17 ? 74 : 82;
    const uint8_t* grid = iq_table(kind);
    __m256 low0 = _mm256_setzero_ps(), low1 = low0, low2 = low0, low3 = low0, high0 = low0, high1 = low0, high2 = low0, high3 = low0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<bytes, N>(row, stride, b);
        __m256i l0 = _mm256_setzero_si256(), l1 = l0, l2 = l0, l3 = l0, h0 = l0, h1 = l0, h2 = l0, h3 = l0;
        for (unsigned c = 0; c < 4; ++c) {
            const __m256i ql = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].q + 64 * c));
            const __m256i qh = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].q + 64 * c + 32));
#define SD_IQ2_HALVES(r, l, h) \
            if constexpr (kind == 16) { \
                l = iq2_xxs_group256<vnni>(grid, row + (r) * stride + b * bytes, 2 * c, ql, l); \
                h = iq2_xxs_group256<vnni>(grid, row + (r) * stride + b * bytes, 2 * c + 1, qh, h); \
            } else if constexpr (kind == 17) { \
                l = iq2_xs_group256<vnni>(grid, row + (r) * stride + b * bytes, 2 * c, ql, l); \
                h = iq2_xs_group256<vnni>(grid, row + (r) * stride + b * bytes, 2 * c + 1, qh, h); \
            } else { \
                l = iq2_s_group256<vnni>(grid, row + (r) * stride + b * bytes, 2 * c, ql, l); \
                h = iq2_s_group256<vnni>(grid, row + (r) * stride + b * bytes, 2 * c + 1, qh, h); \
            }
            SD_IQ2_HALVES(0, l0, h0)
            if constexpr (N > 1) { SD_IQ2_HALVES(1, l1, h1) }
            if constexpr (N > 2) { SD_IQ2_HALVES(2, l2, h2) }
            if constexpr (N > 3) { SD_IQ2_HALVES(3, l3, h3) }
#undef SD_IQ2_HALVES
        }
        const float d = x[b].d * 0.125f;
        const uint8_t* block = row + b * bytes;
#define SD_IQ2_SCALE(r, l, h, low, high) { \
            const __m256 scale = _mm256_set1_ps(half_f16c(block + (r) * stride) * d); \
            low = _mm256_fmadd_ps(_mm256_cvtepi32_ps(l), scale, low); high = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h), scale, high); }
        SD_IQ2_SCALE(0, l0, h0, low0, high0)
        if constexpr (N > 1) SD_IQ2_SCALE(1, l1, h1, low1, high1)
        if constexpr (N > 2) SD_IQ2_SCALE(2, l2, h2, low2, high2)
        if constexpr (N > 3) SD_IQ2_SCALE(3, l3, h3, low3, high3)
#undef SD_IQ2_SCALE
    }
    out[0] = total256(low0, high0);
    if constexpr (N > 1) out[1] = total256(low1, high1);
    if constexpr (N > 2) out[2] = total256(low2, high2);
    if constexpr (N > 3) out[3] = total256(low3, high3);
}
// iq2_int_rows256 of one row for two routes of one expert (x0 and x1): each group's grid rows, sign masks and scales made once and taken
// against both, each route's sums bit for bit those of the route alone. (One row: sixteen YMM registers hold two routes' lanes and sums.)
template<int kind, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq2_int_rows256_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    constexpr size_t bytes = kind == 16 ? 66 : kind == 17 ? 74 : 82;
    const uint8_t* grid = iq_table(kind);
    __m256 low0 = _mm256_setzero_ps(), high0 = low0, low1 = low0, high1 = low0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<bytes, 1>(row, stride, b);
        const uint8_t* block = row + b * bytes;
        __m256i l0 = _mm256_setzero_si256(), h0 = l0, l1 = l0, h1 = l0;
        for (unsigned c = 0; c < 4; ++c) {
            const GroupWeights256 wl = kind == 16 ? iq2_xxs_weights256(grid, block, 2 * c)
                                     : kind == 17 ? iq2_xs_weights256(grid, block, 2 * c)
                                                  : iq2_s_weights256(grid, block, 2 * c);
            l0 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c)), l0);
            l1 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c)), l1);
            const GroupWeights256 wh = kind == 16 ? iq2_xxs_weights256(grid, block, 2 * c + 1)
                                     : kind == 17 ? iq2_xs_weights256(grid, block, 2 * c + 1)
                                                  : iq2_s_weights256(grid, block, 2 * c + 1);
            h0 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c + 32)), h0);
            h1 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c + 32)), h1);
        }
        const float half = half_f16c(block);
        const __m256 scale0 = _mm256_set1_ps(half * (x0[b].d * 0.125f)), scale1 = _mm256_set1_ps(half * (x1[b].d * 0.125f));
        low0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(l0), scale0, low0); high0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h0), scale0, high0);
        low1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(l1), scale1, low1); high1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h1), scale1, high1);
    }
    out0[0] = total256(low0, high0);
    out1[0] = total256(low1, high1);
}
// One row of IQ2_XXS / IQ2_XS / IQ2_S unpacked ONCE against R (3 or 4) shared routes (AVX2 / AVX-VNNI).
// Keeps 16 F32 lanes per route in L1-hot aligned stack (updated once per 256-value block) for 0-ULP parity with single-route.
template<int kind, int R, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq2_int_multi256(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    constexpr size_t bytes = kind == 16 ? 66 : kind == 17 ? 74 : 82;
    const uint8_t* grid = iq_table(kind);
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        alignas(32) float alo[R][8] = {};
        alignas(32) float ahi[R][8] = {};
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<bytes, 1>(rp, stride, b);
            const uint8_t* block = rp + b * bytes;
            __m256i l0 = _mm256_setzero_si256(), h0 = l0, l1 = l0, h1 = l0, l2 = l0, h2 = l0, l3 = l0, h3 = l0;
            for (unsigned c = 0; c < 4; ++c) {
                const GroupWeights256 wl = kind == 16 ? iq2_xxs_weights256(grid, block, 2 * c)
                                         : kind == 17 ? iq2_xs_weights256(grid, block, 2 * c)
                                                      : iq2_s_weights256(grid, block, 2 * c);
                l0 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c)), l0);
                l1 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c)), l1);
                l2 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x2[b].q + 64 * c)), l2);
                if constexpr (R == 4) l3 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x3[b].q + 64 * c)), l3);
                const GroupWeights256 wh = kind == 16 ? iq2_xxs_weights256(grid, block, 2 * c + 1)
                                         : kind == 17 ? iq2_xs_weights256(grid, block, 2 * c + 1)
                                                      : iq2_s_weights256(grid, block, 2 * c + 1);
                h0 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c + 32)), h0);
                h1 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c + 32)), h1);
                h2 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x2[b].q + 64 * c + 32)), h2);
                if constexpr (R == 4) h3 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x3[b].q + 64 * c + 32)), h3);
            }
            const float half = half_f16c(block);
#define SD_IQ2_ACC256(j, lv, hv, xj) { \
                const __m256 sc = _mm256_set1_ps(half * ((xj)[b].d * 0.125f)); \
                _mm256_store_ps(alo[j], _mm256_fmadd_ps(_mm256_cvtepi32_ps(lv), sc, _mm256_load_ps(alo[j]))); \
                _mm256_store_ps(ahi[j], _mm256_fmadd_ps(_mm256_cvtepi32_ps(hv), sc, _mm256_load_ps(ahi[j]))); }
            SD_IQ2_ACC256(0, l0, h0, x0)
            SD_IQ2_ACC256(1, l1, h1, x1)
            SD_IQ2_ACC256(2, l2, h2, x2)
            if constexpr (R == 4) SD_IQ2_ACC256(3, l3, h3, x3)
#undef SD_IQ2_ACC256
        }
        outs[0][r] = total256(_mm256_load_ps(alo[0]), _mm256_load_ps(ahi[0]));
        outs[1][r] = total256(_mm256_load_ps(alo[1]), _mm256_load_ps(ahi[1]));
        outs[2][r] = total256(_mm256_load_ps(alo[2]), _mm256_load_ps(ahi[2]));
        if constexpr (R == 4) outs[3][r] = total256(_mm256_load_ps(alo[3]), _mm256_load_ps(ahi[3]));
    }
}
// Q2_0's down: the 16 code bytes in both 128-bit halves, each 128 bits m taking bits 2m and 2m + 1 (a 32-bit shift: what crosses a
// byte lands above the two bits kept).
template<int N, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void q2_0_int_rows256(const uint8_t* row, size_t stride, const Q8S* x, size_t blocks, float* out) {
    const __m256i shift_low = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2), shift_high = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    const __m256i three = _mm256_set1_epi8(3), ones = _mm256_set1_epi16(1);
    __m256 low0 = _mm256_setzero_ps(), low1 = low0, low2 = low0, low3 = low0, high0 = low0, high1 = low0, high2 = low0, high3 = low0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<18, N>(row, stride, b);
        const __m256i ql = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].q));
        const __m256i qh = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].q + 32));
        const __m256i bias_low = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].lanes));
        const __m256i bias_high = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].lanes + 8));
        const __m256i minus_low = _mm256_sub_epi32(_mm256_setzero_si256(), bias_low), minus_high = _mm256_sub_epi32(_mm256_setzero_si256(), bias_high);
        const uint8_t* block = row + 18 * b;
#define SD_Q2_INT256(r, low, high) { \
            const uint8_t* at = block + (r) * stride; \
            const __m256i codes = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at + 2))); \
            const __m256i cl = _mm256_and_si256(_mm256_srlv_epi32(codes, shift_low), three), ch = _mm256_and_si256(_mm256_srlv_epi32(codes, shift_high), three); \
            const __m256 scale = _mm256_set1_ps(half_f16c(at) * x[b].d); \
            const __m256i lanes_low = vnni ? _mm256_dpbusd_avx_epi32(minus_low, cl, ql) : _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(cl, ql), ones), bias_low); \
            const __m256i lanes_high = vnni ? _mm256_dpbusd_avx_epi32(minus_high, ch, qh) : _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ch, qh), ones), bias_high); \
            low = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes_low), scale, low); \
            high = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes_high), scale, high); }
        SD_Q2_INT256(0, low0, high0)
        if constexpr (N > 1) SD_Q2_INT256(1, low1, high1)
        if constexpr (N > 2) SD_Q2_INT256(2, low2, high2)
        if constexpr (N > 3) SD_Q2_INT256(3, low3, high3)
#undef SD_Q2_INT256
    }
    out[0] = total256(low0, high0);
    if constexpr (N > 1) out[1] = total256(low1, high1);
    if constexpr (N > 2) out[2] = total256(low2, high2);
    if constexpr (N > 3) out[3] = total256(low3, high3);
}
// `count` rows four at a time, then the rest.
template<typename Rows>
inline void by_fours(const uint8_t* row, size_t stride, size_t count, float* out, Rows rows) {
    size_t r = 0;
    for (; r + 4 <= count; r += 4) rows(std::integral_constant<int, 4>{}, row + r * stride, out + r);
    switch (count - r) {
        case 3: rows(std::integral_constant<int, 3>{}, row + r * stride, out + r); break;
        case 2: rows(std::integral_constant<int, 2>{}, row + r * stride, out + r); break;
        case 1: rows(std::integral_constant<int, 1>{}, row + r * stride, out + r); break;
        default: break;
    }
}
void iq2_xxs_int_avx512(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows512<16, decltype(n)::value, false>(rows, stride, x, blocks, o); });
}
void iq2_xs_int_avx512(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows512<17, decltype(n)::value, false>(rows, stride, x, blocks, o); });
}
void iq2_s_int_avx512(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows512<22, decltype(n)::value, false>(rows, stride, x, blocks, o); });
}
void iq2_xxs_int_vnni(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows512<16, decltype(n)::value, true>(rows, stride, x, blocks, o); });
}
void iq2_xs_int_vnni(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows512<17, decltype(n)::value, true>(rows, stride, x, blocks, o); });
}
void iq2_s_int_vnni(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows512<22, decltype(n)::value, true>(rows, stride, x, blocks, o); });
}
// Two routes of one expert, rows two at a time (iq2_int_rows512_pair).
template<int kind, bool vnni>
void iq2_int_pair512(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    size_t r = 0;
    for (; r + 2 <= count; r += 2) iq2_int_rows512_pair<kind, 2, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
    if (r < count) iq2_int_rows512_pair<kind, 1, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}
// Two routes of one expert, AVX2: a row at a time (iq2_int_rows256_pair).
template<int kind, bool vnni>
void iq2_int_pair256(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    for (size_t r = 0; r < count; ++r) iq2_int_rows256_pair<kind, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}
// Two routes of one expert's down rows, four rows at a time (q2_0_int_rows512_pair).
template<bool gfni, bool vnni>
void q2_0_int_pair512(const uint8_t* row, size_t stride, size_t count, const Q8S* x0, const Q8S* x1, size_t blocks, float* out0, float* out1) {
    size_t r = 0;
    for (; r + 4 <= count; r += 4) q2_0_int_rows512_pair<4, gfni, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
    switch (count - r) {
        case 3: q2_0_int_rows512_pair<3, gfni, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r); break;
        case 2: q2_0_int_rows512_pair<2, gfni, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r); break;
        case 1: q2_0_int_rows512_pair<1, gfni, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r); break;
        default: break;
    }
}
void q2_0_int_avx512(const uint8_t* row, size_t stride, size_t count, const Q8S* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { q2_0_int_rows512<decltype(n)::value, false, false>(rows, stride, x, blocks, o); });
}
void q2_0_int_gfni(const uint8_t* row, size_t stride, size_t count, const Q8S* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { q2_0_int_rows512<decltype(n)::value, true, false>(rows, stride, x, blocks, o); });
}
void q2_0_int_gfni_vnni(const uint8_t* row, size_t stride, size_t count, const Q8S* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { q2_0_int_rows512<decltype(n)::value, true, true>(rows, stride, x, blocks, o); });
}
void iq2_xxs_int_avx2(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows256<16, decltype(n)::value, false>(rows, stride, x, blocks, o); });
}
void iq2_xs_int_avx2(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows256<17, decltype(n)::value, false>(rows, stride, x, blocks, o); });
}
void iq2_s_int_avx2(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows256<22, decltype(n)::value, false>(rows, stride, x, blocks, o); });
}
void q2_0_int_avx2(const uint8_t* row, size_t stride, size_t count, const Q8S* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { q2_0_int_rows256<decltype(n)::value, false>(rows, stride, x, blocks, o); });
}
void iq2_xxs_int_avxvnni(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows256<16, decltype(n)::value, true>(rows, stride, x, blocks, o); });
}
void iq2_xs_int_avxvnni(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows256<17, decltype(n)::value, true>(rows, stride, x, blocks, o); });
}
void iq2_s_int_avxvnni(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq2_int_rows256<22, decltype(n)::value, true>(rows, stride, x, blocks, o); });
}
void q2_0_int_avxvnni(const uint8_t* row, size_t stride, size_t count, const Q8S* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { q2_0_int_rows256<decltype(n)::value, true>(rows, stride, x, blocks, o); });
}

// --- K-quant (Q4_K / Q5_K / Q6_K) Q8K integer kernels (AVX-512 / AVX-512-VNNI and AVX2 / AVX-VNNI) ---

// 64 unsigned bytes in [0..63] against 64 signed bytes in [-127..127] -> 16 exact int32 lanes (2 * 63 * 127 = 16002 < 2^15).
template<bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
SD_INLINE __m512i dot64_u8s8(__m512i u, __m512i s) {
    if constexpr (vnni) return _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, s);
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, s), _mm512_set1_epi16(1));
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE __m256i dot32_u8s8(__m256i u, __m256i s) {
    if constexpr (vnni) return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
}
// Unpack Q4_K / Q5_K 12-byte scales/mins header at p into 16 bytes (sc[0..7], mn[0..7]).
SD_TARGET("avx2")
SD_INLINE __m128i k45_scales16(const uint8_t* p) {
    const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i a = _mm_shuffle_epi8(pk, _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11));
    const __m128i b = _mm_shuffle_epi8(pk, _mm_setr_epi8(-128, -128, -128, -128, 0, 1, 2, 3, -128, -128, -128, -128, 4, 5, 6, 7));
    const __m128i lo = _mm_and_si128(a, _mm_setr_epi8(63, 63, 63, 63, 15, 15, 15, 15, 63, 63, 63, 63, 0, 0, 0, 0));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(a, 4), _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 15, 15, 15, 15));
    return _mm_or_si128(_mm_or_si128(lo, hi), _mm_and_si128(_mm_srli_epi16(b, 2), _mm_set1_epi8(0x30)));
}
// Pairwise sums of Q8K's 16 bsums into 8 int16 group sums (groups of 32 values for Q4_K / Q5_K).
SD_TARGET("avx2")
SD_INLINE __m128i q8k_bsums8(const Q8K& x) {
    return _mm_hadd_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(x.bsums)),
                          _mm_load_si128(reinterpret_cast<const __m128i*>(x.bsums + 8)));
}
SD_TARGET("avx2")
SD_INLINE int32_t k45_min_dot(__m128i sc_mn, __m128i bs8) {
    const __m128i prod = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_srli_si128(sc_mn, 8)), bs8);
    const __m128i s2 = _mm_add_epi32(prod, _mm_srli_si128(prod, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_srli_si128(s2, 4)));
}
SD_TARGET("avx2")
SD_INLINE int32_t q6k_sub_dot(const uint8_t* scales16, const int16_t* bsums) {
    const __m256i sc = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(scales16)));
    const __m256i bs = _mm256_load_si256(reinterpret_cast<const __m256i*>(bsums));
    const __m256i prod = _mm256_madd_epi16(sc, bs);
    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
    const __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_srli_si128(s2, 4))) * 32;
}
// Unpack one 64-value chunk p (0..3) of Q4_K / Q5_K into 64 unsigned bytes in [0..31].
template<int kind>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
SD_INLINE __m512i k45_unpack64(const uint8_t* qs, __m256i qh, unsigned p) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * p));
    __m256i lo = _mm256_and_si256(raw, m0f);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
    if constexpr (kind == 13) {
        const __m256i m10 = _mm256_set1_epi8(0x10);
        const __m256i blo = p == 0 ? _mm256_slli_epi16(qh, 4) : p == 1 ? _mm256_slli_epi16(qh, 2) : p == 2 ? qh : _mm256_srli_epi16(qh, 2);
        const __m256i bhi = p == 0 ? _mm256_slli_epi16(qh, 3) : p == 1 ? _mm256_slli_epi16(qh, 1) : p == 2 ? _mm256_srli_epi16(qh, 1) : _mm256_srli_epi16(qh, 3);
        lo = _mm256_or_si256(lo, _mm256_and_si256(blo, m10));
        hi = _mm256_or_si256(hi, _mm256_and_si256(bhi, m10));
    }
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
// One block of Q4_K / Q5_K for one row against x's four 64-byte chunks (AVX-512).
template<int kind, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
SD_INLINE void k45_block512(const uint8_t* blk, __m512i qx0, __m512i qx1, __m512i qx2, __m512i qx3,
                            __m128i bs8, float xd, __m512& acc, float& min_acc) {
    const __m128i sc_mn = k45_scales16(blk + 4);
    min_acc += float(k45_min_dot(sc_mn, bs8)) * (half_f16c(blk + 2) * xd);
    const uint8_t* qs = blk + (kind == 13 ? 48 : 16);
    const __m256i qh = kind == 13 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16)) : _mm256_setzero_si256();
    const __m512i sc16 = _mm512_cvtepu8_epi32(sc_mn);
    const __m512i s0 = _mm512_permutexvar_epi32(_mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1), sc16);
    const __m512i s1 = _mm512_permutexvar_epi32(_mm512_setr_epi32(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3), sc16);
    const __m512i s2 = _mm512_permutexvar_epi32(_mm512_setr_epi32(4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5), sc16);
    const __m512i s3 = _mm512_permutexvar_epi32(_mm512_setr_epi32(6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7), sc16);
    __m512i sumi = _mm512_mullo_epi32(dot64_u8s8<vnni>(k45_unpack64<kind>(qs, qh, 0), qx0), s0);
    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dot64_u8s8<vnni>(k45_unpack64<kind>(qs, qh, 1), qx1), s1));
    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dot64_u8s8<vnni>(k45_unpack64<kind>(qs, qh, 2), qx2), s2));
    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dot64_u8s8<vnni>(k45_unpack64<kind>(qs, qh, 3), qx3), s3));
    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumi), _mm512_set1_ps(half_f16c(blk) * xd), acc);
}
// One block of Q4_K / Q5_K unpacked ONCE against two routes x0 and x1 (AVX-512).
template<int kind, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
SD_INLINE void k45_block512_2x(const uint8_t* blk,
                               __m512i a0, __m512i a1, __m512i a2, __m512i a3, __m128i bsa, float xda,
                               __m512i b0, __m512i b1, __m512i b2, __m512i b3, __m128i bsb, float xdb,
                               __m512& accA, float& minA, __m512& accB, float& minB) {
    const __m128i sc_mn = k45_scales16(blk + 4);
    const float dmin = half_f16c(blk + 2), d = half_f16c(blk);
    minA += float(k45_min_dot(sc_mn, bsa)) * (dmin * xda);
    minB += float(k45_min_dot(sc_mn, bsb)) * (dmin * xdb);
    const uint8_t* qs = blk + (kind == 13 ? 48 : 16);
    const __m256i qh = kind == 13 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16)) : _mm256_setzero_si256();
    const __m512i sc16 = _mm512_cvtepu8_epi32(sc_mn);
    const __m512i s0 = _mm512_permutexvar_epi32(_mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1), sc16);
    const __m512i s1 = _mm512_permutexvar_epi32(_mm512_setr_epi32(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3), sc16);
    const __m512i s2 = _mm512_permutexvar_epi32(_mm512_setr_epi32(4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5), sc16);
    const __m512i s3 = _mm512_permutexvar_epi32(_mm512_setr_epi32(6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7), sc16);
    const __m512i w0 = k45_unpack64<kind>(qs, qh, 0);
    __m512i sumA = _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, a0), s0);
    __m512i sumB = _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, b0), s0);
    const __m512i w1 = k45_unpack64<kind>(qs, qh, 1);
    sumA = _mm512_add_epi32(sumA, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, a1), s1));
    sumB = _mm512_add_epi32(sumB, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, b1), s1));
    const __m512i w2 = k45_unpack64<kind>(qs, qh, 2);
    sumA = _mm512_add_epi32(sumA, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, a2), s2));
    sumB = _mm512_add_epi32(sumB, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, b2), s2));
    const __m512i w3 = k45_unpack64<kind>(qs, qh, 3);
    sumA = _mm512_add_epi32(sumA, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, a3), s3));
    sumB = _mm512_add_epi32(sumB, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, b3), s3));
    accA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumA), _mm512_set1_ps(d * xda), accA);
    accB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumB), _mm512_set1_ps(d * xdb), accB);
}
// One row of Q4_K / Q5_K unpacked ONCE against R (3 or 4) shared routes (AVX-512). Bit-identical to k45_int_rows512.
template<int kind, int R, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void k45_int_multi512(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    constexpr size_t bytes = kind == 13 ? 176 : 144;
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    const __m512i p0 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m512i p1 = _mm512_setr_epi32(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m512i p2 = _mm512_setr_epi32(4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5);
    const __m512i p3 = _mm512_setr_epi32(6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7);
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<bytes, 1>(rp, stride, b);
            const uint8_t* blk = rp + b * bytes;
            const __m128i sc_mn = k45_scales16(blk + 4);
            const float d = half_f16c(blk), dmin = half_f16c(blk + 2);
            m0 += float(k45_min_dot(sc_mn, q8k_bsums8(x0[b]))) * (dmin * x0[b].d);
            m1 += float(k45_min_dot(sc_mn, q8k_bsums8(x1[b]))) * (dmin * x1[b].d);
            m2 += float(k45_min_dot(sc_mn, q8k_bsums8(x2[b]))) * (dmin * x2[b].d);
            if constexpr (R == 4) m3 += float(k45_min_dot(sc_mn, q8k_bsums8(x3[b]))) * (dmin * x3[b].d);
            const uint8_t* qs = blk + (kind == 13 ? 48 : 16);
            const __m256i qh = kind == 13 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16)) : _mm256_setzero_si256();
            const __m512i sc16 = _mm512_cvtepu8_epi32(sc_mn);
            __m512i s0 = _mm512_permutexvar_epi32(p0, sc16);
            __m512i w = k45_unpack64<kind>(qs, qh, 0);
            __m512i sum0 = _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x0[b].q)), s0);
            __m512i sum1 = _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x1[b].q)), s0);
            __m512i sum2 = _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x2[b].q)), s0);
            __m512i sum3 = R == 4 ? _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x3[b].q)), s0) : _mm512_setzero_si512();
            __m512i s1 = _mm512_permutexvar_epi32(p1, sc16);
            w = k45_unpack64<kind>(qs, qh, 1);
            sum0 = _mm512_add_epi32(sum0, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x0[b].q + 64)), s1));
            sum1 = _mm512_add_epi32(sum1, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x1[b].q + 64)), s1));
            sum2 = _mm512_add_epi32(sum2, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x2[b].q + 64)), s1));
            if constexpr (R == 4) sum3 = _mm512_add_epi32(sum3, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x3[b].q + 64)), s1));
            __m512i s2 = _mm512_permutexvar_epi32(p2, sc16);
            w = k45_unpack64<kind>(qs, qh, 2);
            sum0 = _mm512_add_epi32(sum0, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x0[b].q + 128)), s2));
            sum1 = _mm512_add_epi32(sum1, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x1[b].q + 128)), s2));
            sum2 = _mm512_add_epi32(sum2, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x2[b].q + 128)), s2));
            if constexpr (R == 4) sum3 = _mm512_add_epi32(sum3, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x3[b].q + 128)), s2));
            __m512i s3 = _mm512_permutexvar_epi32(p3, sc16);
            w = k45_unpack64<kind>(qs, qh, 3);
            sum0 = _mm512_add_epi32(sum0, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x0[b].q + 192)), s3));
            sum1 = _mm512_add_epi32(sum1, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x1[b].q + 192)), s3));
            sum2 = _mm512_add_epi32(sum2, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x2[b].q + 192)), s3));
            if constexpr (R == 4) sum3 = _mm512_add_epi32(sum3, _mm512_mullo_epi32(dot64_u8s8<vnni>(w, _mm512_load_si512(x3[b].q + 192)), s3));
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum0), _mm512_set1_ps(d * x0[b].d), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum1), _mm512_set1_ps(d * x1[b].d), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum2), _mm512_set1_ps(d * x2[b].d), a2);
            if constexpr (R == 4) a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum3), _mm512_set1_ps(d * x3[b].d), a3);
        }
        outs[0][r] = total512(a0) - m0;
        outs[1][r] = total512(a1) - m1;
        outs[2][r] = total512(a2) - m2;
        if constexpr (R == 4) outs[3][r] = total512(a3) - m3;
    }
}
template<int kind, int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void k45_int_rows512(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    constexpr size_t bytes = kind == 13 ? 176 : 144;
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    float min0 = 0, min1 = 0, min2 = 0, min3 = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<bytes, N>(row, stride, b);
        const __m512i qx0 = _mm512_load_si512(x[b].q), qx1 = _mm512_load_si512(x[b].q + 64);
        const __m512i qx2 = _mm512_load_si512(x[b].q + 128), qx3 = _mm512_load_si512(x[b].q + 192);
        const __m128i bs8 = q8k_bsums8(x[b]);
        const float xd = x[b].d;
        const uint8_t* at = row + b * bytes;
        k45_block512<kind, vnni>(at, qx0, qx1, qx2, qx3, bs8, xd, acc0, min0);
        if constexpr (N > 1) k45_block512<kind, vnni>(at + stride, qx0, qx1, qx2, qx3, bs8, xd, acc1, min1);
        if constexpr (N > 2) k45_block512<kind, vnni>(at + 2 * stride, qx0, qx1, qx2, qx3, bs8, xd, acc2, min2);
        if constexpr (N > 3) k45_block512<kind, vnni>(at + 3 * stride, qx0, qx1, qx2, qx3, bs8, xd, acc3, min3);
    }
    out[0] = total512(acc0) - min0;
    if constexpr (N > 1) out[1] = total512(acc1) - min1;
    if constexpr (N > 2) out[2] = total512(acc2) - min2;
    if constexpr (N > 3) out[3] = total512(acc3) - min3;
}
template<int kind, int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void k45_int_rows512_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    constexpr size_t bytes = kind == 13 ? 176 : 144;
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, b0 = a0, b1 = a0;
    float ma0 = 0, ma1 = 0, mb0 = 0, mb1 = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<bytes, N>(row, stride, b);
        const __m512i qa0 = _mm512_load_si512(x0[b].q), qa1 = _mm512_load_si512(x0[b].q + 64);
        const __m512i qa2 = _mm512_load_si512(x0[b].q + 128), qa3 = _mm512_load_si512(x0[b].q + 192);
        const __m512i qb0 = _mm512_load_si512(x1[b].q), qb1 = _mm512_load_si512(x1[b].q + 64);
        const __m512i qb2 = _mm512_load_si512(x1[b].q + 128), qb3 = _mm512_load_si512(x1[b].q + 192);
        const __m128i bsa = q8k_bsums8(x0[b]), bsb = q8k_bsums8(x1[b]);
        const float xda = x0[b].d, xdb = x1[b].d;
        const uint8_t* at = row + b * bytes;
        k45_block512_2x<kind, vnni>(at, qa0, qa1, qa2, qa3, bsa, xda, qb0, qb1, qb2, qb3, bsb, xdb, a0, ma0, b0, mb0);
        if constexpr (N > 1)
            k45_block512_2x<kind, vnni>(at + stride, qa0, qa1, qa2, qa3, bsa, xda, qb0, qb1, qb2, qb3, bsb, xdb, a1, ma1, b1, mb1);
    }
    out0[0] = total512(a0) - ma0; out1[0] = total512(b0) - mb0;
    if constexpr (N > 1) { out0[1] = total512(a1) - ma1; out1[1] = total512(b1) - mb1; }
}
// Q6_K AVX-512 block helpers: unpack one 128-value half h (0 or 1) into two 64-byte vectors (w_lo, w_hi).
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
SD_INLINE void q6k_unpack_half(const uint8_t* blk, unsigned h, __m512i& w0, __m512i& w1) {
    const __m256i m0f = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * h));
    const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * h + 32));
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 128 + 32 * h));
    const __m256i q0 = _mm256_or_si256(_mm256_and_si256(l0, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30));
    const __m256i q1 = _mm256_or_si256(_mm256_and_si256(l1, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
    const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m0f), _mm256_and_si256(qh, m30));
    const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
    w0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    w1 = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
}
template<bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
SD_INLINE void q6k_block512(const uint8_t* blk, __m512i qx0, __m512i qx1, __m512i qx2, __m512i qx3,
                            const int16_t* bsums, float xd, __m512& acc, float& min_acc) {
    const float scale = half_f16c(blk + 208) * xd;
    min_acc += float(q6k_sub_dot(blk + 192, bsums)) * scale;
    const __m512i sc16 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192)));
    const __m512i s0 = _mm512_permutexvar_epi32(_mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3), sc16);
    const __m512i s1 = _mm512_permutexvar_epi32(_mm512_setr_epi32(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7), sc16);
    const __m512i s2 = _mm512_permutexvar_epi32(_mm512_setr_epi32(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11), sc16);
    const __m512i s3 = _mm512_permutexvar_epi32(_mm512_setr_epi32(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15), sc16);
    __m512i w0, w1, w2, w3;
    q6k_unpack_half(blk, 0, w0, w1);
    q6k_unpack_half(blk, 1, w2, w3);
    __m512i sumi = _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, qx0), s0);
    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, qx1), s1));
    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, qx2), s2));
    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, qx3), s3));
    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumi), _mm512_set1_ps(scale), acc);
}
template<bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
SD_INLINE void q6k_block512_2x(const uint8_t* blk,
                               __m512i a0, __m512i a1, __m512i a2, __m512i a3, const int16_t* bsa, float xda,
                               __m512i b0, __m512i b1, __m512i b2, __m512i b3, const int16_t* bsb, float xdb,
                               __m512& accA, float& minA, __m512& accB, float& minB) {
    const float d = half_f16c(blk + 208), sa = d * xda, sb = d * xdb;
    minA += float(q6k_sub_dot(blk + 192, bsa)) * sa;
    minB += float(q6k_sub_dot(blk + 192, bsb)) * sb;
    const __m512i sc16 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192)));
    const __m512i s0 = _mm512_permutexvar_epi32(_mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3), sc16);
    const __m512i s1 = _mm512_permutexvar_epi32(_mm512_setr_epi32(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7), sc16);
    const __m512i s2 = _mm512_permutexvar_epi32(_mm512_setr_epi32(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11), sc16);
    const __m512i s3 = _mm512_permutexvar_epi32(_mm512_setr_epi32(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15), sc16);
    __m512i w0, w1, w2, w3;
    q6k_unpack_half(blk, 0, w0, w1);
    __m512i sumA = _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, a0), s0);
    __m512i sumB = _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, b0), s0);
    sumA = _mm512_add_epi32(sumA, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, a1), s1));
    sumB = _mm512_add_epi32(sumB, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, b1), s1));
    q6k_unpack_half(blk, 1, w2, w3);
    sumA = _mm512_add_epi32(sumA, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, a2), s2));
    sumB = _mm512_add_epi32(sumB, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, b2), s2));
    sumA = _mm512_add_epi32(sumA, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, a3), s3));
    sumB = _mm512_add_epi32(sumB, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, b3), s3));
    accA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumA), _mm512_set1_ps(sa), accA);
    accB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumB), _mm512_set1_ps(sb), accB);
}
template<int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void q6_k_int_rows512(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    float min0 = 0, min1 = 0, min2 = 0, min3 = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<210, N>(row, stride, b);
        const __m512i qx0 = _mm512_load_si512(x[b].q), qx1 = _mm512_load_si512(x[b].q + 64);
        const __m512i qx2 = _mm512_load_si512(x[b].q + 128), qx3 = _mm512_load_si512(x[b].q + 192);
        const float xd = x[b].d;
        const uint8_t* at = row + b * 210;
        q6k_block512<vnni>(at, qx0, qx1, qx2, qx3, x[b].bsums, xd, acc0, min0);
        if constexpr (N > 1) q6k_block512<vnni>(at + stride, qx0, qx1, qx2, qx3, x[b].bsums, xd, acc1, min1);
        if constexpr (N > 2) q6k_block512<vnni>(at + 2 * stride, qx0, qx1, qx2, qx3, x[b].bsums, xd, acc2, min2);
        if constexpr (N > 3) q6k_block512<vnni>(at + 3 * stride, qx0, qx1, qx2, qx3, x[b].bsums, xd, acc3, min3);
    }
    out[0] = total512(acc0) - min0;
    if constexpr (N > 1) out[1] = total512(acc1) - min1;
    if constexpr (N > 2) out[2] = total512(acc2) - min2;
    if constexpr (N > 3) out[3] = total512(acc3) - min3;
}
template<int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void q6_k_int_rows512_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, b0 = a0, b1 = a0;
    float ma0 = 0, ma1 = 0, mb0 = 0, mb1 = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<210, N>(row, stride, b);
        const __m512i qa0 = _mm512_load_si512(x0[b].q), qa1 = _mm512_load_si512(x0[b].q + 64);
        const __m512i qa2 = _mm512_load_si512(x0[b].q + 128), qa3 = _mm512_load_si512(x0[b].q + 192);
        const __m512i qb0 = _mm512_load_si512(x1[b].q), qb1 = _mm512_load_si512(x1[b].q + 64);
        const __m512i qb2 = _mm512_load_si512(x1[b].q + 128), qb3 = _mm512_load_si512(x1[b].q + 192);
        const float xda = x0[b].d, xdb = x1[b].d;
        const uint8_t* at = row + b * 210;
        q6k_block512_2x<vnni>(at, qa0, qa1, qa2, qa3, x0[b].bsums, xda, qb0, qb1, qb2, qb3, x1[b].bsums, xdb, a0, ma0, b0, mb0);
        if constexpr (N > 1)
            q6k_block512_2x<vnni>(at + stride, qa0, qa1, qa2, qa3, x0[b].bsums, xda, qb0, qb1, qb2, qb3, x1[b].bsums, xdb, a1, ma1, b1, mb1);
    }
    out0[0] = total512(a0) - ma0; out1[0] = total512(b0) - mb0;
    if constexpr (N > 1) { out0[1] = total512(a1) - ma1; out1[1] = total512(b1) - mb1; }
}
// One row of Q6_K unpacked ONCE against R (3 or 4) shared routes (AVX-512). Bit-identical to q6_k_int_rows512.
template<int R, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void q6_k_int_multi512(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    const __m512i p0 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i p1 = _mm512_setr_epi32(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m512i p2 = _mm512_setr_epi32(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m512i p3 = _mm512_setr_epi32(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<210, 1>(rp, stride, b);
            const uint8_t* blk = rp + b * 210;
            const float d = half_f16c(blk + 208);
            const float sc0 = d * x0[b].d, sc1 = d * x1[b].d, sc2 = d * x2[b].d;
            const float sc3 = R == 4 ? d * x3[b].d : 0.0f;
            m0 += float(q6k_sub_dot(blk + 192, x0[b].bsums)) * sc0;
            m1 += float(q6k_sub_dot(blk + 192, x1[b].bsums)) * sc1;
            m2 += float(q6k_sub_dot(blk + 192, x2[b].bsums)) * sc2;
            if constexpr (R == 4) m3 += float(q6k_sub_dot(blk + 192, x3[b].bsums)) * sc3;
            const __m512i sc16 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192)));
            __m512i w0, w1, w2, w3;
            q6k_unpack_half(blk, 0, w0, w1);
            const __m512i s0 = _mm512_permutexvar_epi32(p0, sc16);
            __m512i sum0 = _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, _mm512_load_si512(x0[b].q)), s0);
            __m512i sum1 = _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, _mm512_load_si512(x1[b].q)), s0);
            __m512i sum2 = _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, _mm512_load_si512(x2[b].q)), s0);
            __m512i sum3 = R == 4 ? _mm512_mullo_epi32(dot64_u8s8<vnni>(w0, _mm512_load_si512(x3[b].q)), s0) : _mm512_setzero_si512();
            const __m512i s1 = _mm512_permutexvar_epi32(p1, sc16);
            sum0 = _mm512_add_epi32(sum0, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, _mm512_load_si512(x0[b].q + 64)), s1));
            sum1 = _mm512_add_epi32(sum1, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, _mm512_load_si512(x1[b].q + 64)), s1));
            sum2 = _mm512_add_epi32(sum2, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, _mm512_load_si512(x2[b].q + 64)), s1));
            if constexpr (R == 4) sum3 = _mm512_add_epi32(sum3, _mm512_mullo_epi32(dot64_u8s8<vnni>(w1, _mm512_load_si512(x3[b].q + 64)), s1));
            q6k_unpack_half(blk, 1, w2, w3);
            const __m512i s2 = _mm512_permutexvar_epi32(p2, sc16);
            sum0 = _mm512_add_epi32(sum0, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, _mm512_load_si512(x0[b].q + 128)), s2));
            sum1 = _mm512_add_epi32(sum1, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, _mm512_load_si512(x1[b].q + 128)), s2));
            sum2 = _mm512_add_epi32(sum2, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, _mm512_load_si512(x2[b].q + 128)), s2));
            if constexpr (R == 4) sum3 = _mm512_add_epi32(sum3, _mm512_mullo_epi32(dot64_u8s8<vnni>(w2, _mm512_load_si512(x3[b].q + 128)), s2));
            const __m512i s3 = _mm512_permutexvar_epi32(p3, sc16);
            sum0 = _mm512_add_epi32(sum0, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, _mm512_load_si512(x0[b].q + 192)), s3));
            sum1 = _mm512_add_epi32(sum1, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, _mm512_load_si512(x1[b].q + 192)), s3));
            sum2 = _mm512_add_epi32(sum2, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, _mm512_load_si512(x2[b].q + 192)), s3));
            if constexpr (R == 4) sum3 = _mm512_add_epi32(sum3, _mm512_mullo_epi32(dot64_u8s8<vnni>(w3, _mm512_load_si512(x3[b].q + 192)), s3));
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum0), _mm512_set1_ps(sc0), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum1), _mm512_set1_ps(sc1), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum2), _mm512_set1_ps(sc2), a2);
            if constexpr (R == 4) a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum3), _mm512_set1_ps(sc3), a3);
        }
        outs[0][r] = total512(a0) - m0;
        outs[1][r] = total512(a1) - m1;
        outs[2][r] = total512(a2) - m2;
        if constexpr (R == 4) outs[3][r] = total512(a3) - m3;
    }
}
// AVX2 / AVX-VNNI K-quant Q8K kernels (8 low lanes + 8 high lanes, bit-identical to scalar and AVX-512).
template<int kind>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE void k45_unpack32x2(const uint8_t* qs, __m256i qh, unsigned p, __m256i& lo, __m256i& hi) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * p));
    lo = _mm256_and_si256(raw, m0f);
    hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
    if constexpr (kind == 13) {
        const __m256i m10 = _mm256_set1_epi8(0x10);
        const __m256i blo = p == 0 ? _mm256_slli_epi16(qh, 4) : p == 1 ? _mm256_slli_epi16(qh, 2) : p == 2 ? qh : _mm256_srli_epi16(qh, 2);
        const __m256i bhi = p == 0 ? _mm256_slli_epi16(qh, 3) : p == 1 ? _mm256_slli_epi16(qh, 1) : p == 2 ? _mm256_srli_epi16(qh, 1) : _mm256_srli_epi16(qh, 3);
        lo = _mm256_or_si256(lo, _mm256_and_si256(blo, m10));
        hi = _mm256_or_si256(hi, _mm256_and_si256(bhi, m10));
    }
}
template<int kind, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE void k45_block256(const uint8_t* blk, const Q8K& x, __m128i bs8, __m256& lo_acc, __m256& hi_acc, float& min_acc) {
    const __m128i sc_mn = k45_scales16(blk + 4);
    min_acc += float(k45_min_dot(sc_mn, bs8)) * (half_f16c(blk + 2) * x.d);
    alignas(16) uint8_t sc[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(sc), sc_mn);
    const uint8_t* qs = blk + (kind == 13 ? 48 : 16);
    const __m256i qh = kind == 13 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16)) : _mm256_setzero_si256();
    __m256i sl = _mm256_setzero_si256(), sh = sl;
    for (unsigned p = 0; p < 4; ++p) {
        __m256i wl, wh;
        k45_unpack32x2<kind>(qs, qh, p, wl, wh);
        const __m256i ql = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q + 64 * p));
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q + 64 * p + 32));
        sl = _mm256_add_epi32(sl, _mm256_mullo_epi32(dot32_u8s8<vnni>(wl, ql), _mm256_set1_epi32(sc[2 * p])));
        sh = _mm256_add_epi32(sh, _mm256_mullo_epi32(dot32_u8s8<vnni>(wh, qhi), _mm256_set1_epi32(sc[2 * p + 1])));
    }
    const __m256 scale = _mm256_set1_ps(half_f16c(blk) * x.d);
    lo_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sl), scale, lo_acc);
    hi_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sh), scale, hi_acc);
}
template<int kind, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE void k45_block256_2x(const uint8_t* blk, const Q8K& x0, __m128i bsa, const Q8K& x1, __m128i bsb,
                               __m256& loA, __m256& hiA, float& minA, __m256& loB, __m256& hiB, float& minB) {
    const __m128i sc_mn = k45_scales16(blk + 4);
    const float d = half_f16c(blk), dmin = half_f16c(blk + 2);
    minA += float(k45_min_dot(sc_mn, bsa)) * (dmin * x0.d);
    minB += float(k45_min_dot(sc_mn, bsb)) * (dmin * x1.d);
    alignas(16) uint8_t sc[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(sc), sc_mn);
    const uint8_t* qs = blk + (kind == 13 ? 48 : 16);
    const __m256i qh = kind == 13 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16)) : _mm256_setzero_si256();
    __m256i slA = _mm256_setzero_si256(), shA = slA, slB = slA, shB = slA;
    for (unsigned p = 0; p < 4; ++p) {
        __m256i wl, wh;
        k45_unpack32x2<kind>(qs, qh, p, wl, wh);
        const __m256i s0 = _mm256_set1_epi32(sc[2 * p]), s1 = _mm256_set1_epi32(sc[2 * p + 1]);
        slA = _mm256_add_epi32(slA, _mm256_mullo_epi32(dot32_u8s8<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0.q + 64 * p))), s0));
        shA = _mm256_add_epi32(shA, _mm256_mullo_epi32(dot32_u8s8<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0.q + 64 * p + 32))), s1));
        slB = _mm256_add_epi32(slB, _mm256_mullo_epi32(dot32_u8s8<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1.q + 64 * p))), s0));
        shB = _mm256_add_epi32(shB, _mm256_mullo_epi32(dot32_u8s8<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1.q + 64 * p + 32))), s1));
    }
    const __m256 sa = _mm256_set1_ps(d * x0.d), sb = _mm256_set1_ps(d * x1.d);
    loA = _mm256_fmadd_ps(_mm256_cvtepi32_ps(slA), sa, loA);
    hiA = _mm256_fmadd_ps(_mm256_cvtepi32_ps(shA), sa, hiA);
    loB = _mm256_fmadd_ps(_mm256_cvtepi32_ps(slB), sb, loB);
    hiB = _mm256_fmadd_ps(_mm256_cvtepi32_ps(shB), sb, hiB);
}
template<int kind, int N, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void k45_int_rows256(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    constexpr size_t bytes = kind == 13 ? 176 : 144;
    __m256 lo0 = _mm256_setzero_ps(), hi0 = lo0, lo1 = lo0, hi1 = lo0;
    float min0 = 0, min1 = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<bytes, N>(row, stride, b);
        const __m128i bs8 = q8k_bsums8(x[b]);
        const uint8_t* at = row + b * bytes;
        k45_block256<kind, vnni>(at, x[b], bs8, lo0, hi0, min0);
        if constexpr (N > 1) k45_block256<kind, vnni>(at + stride, x[b], bs8, lo1, hi1, min1);
    }
    out[0] = total256(lo0, hi0) - min0;
    if constexpr (N > 1) out[1] = total256(lo1, hi1) - min1;
}
template<int kind, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void k45_int_rows256_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    constexpr size_t bytes = kind == 13 ? 176 : 144;
    __m256 loA = _mm256_setzero_ps(), hiA = loA, loB = loA, hiB = loA;
    float minA = 0, minB = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<bytes, 1>(row, stride, b);
        k45_block256_2x<kind, vnni>(row + b * bytes, x0[b], q8k_bsums8(x0[b]), x1[b], q8k_bsums8(x1[b]), loA, hiA, minA, loB, hiB, minB);
    }
    out0[0] = total256(loA, hiA) - minA;
    out1[0] = total256(loB, hiB) - minB;
}
template<int kind, int R, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void k45_int_multi256(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    constexpr size_t bytes = kind == 13 ? 176 : 144;
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        alignas(32) float alo[R][8] = {};
        alignas(32) float ahi[R][8] = {};
        float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<bytes, 1>(rp, stride, b);
            const uint8_t* blk = rp + b * bytes;
            const __m128i sc_mn = k45_scales16(blk + 4);
            const float d = half_f16c(blk), dmin = half_f16c(blk + 2);
            m0 += float(k45_min_dot(sc_mn, q8k_bsums8(x0[b]))) * (dmin * x0[b].d);
            m1 += float(k45_min_dot(sc_mn, q8k_bsums8(x1[b]))) * (dmin * x1[b].d);
            m2 += float(k45_min_dot(sc_mn, q8k_bsums8(x2[b]))) * (dmin * x2[b].d);
            if constexpr (R == 4) m3 += float(k45_min_dot(sc_mn, q8k_bsums8(x3[b]))) * (dmin * x3[b].d);
            alignas(16) uint8_t sc[16];
            _mm_store_si128(reinterpret_cast<__m128i*>(sc), sc_mn);
            const uint8_t* qs = blk + (kind == 13 ? 48 : 16);
            const __m256i qh = kind == 13 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16)) : _mm256_setzero_si256();
            __m256i sl0 = _mm256_setzero_si256(), sh0 = sl0, sl1 = sl0, sh1 = sl0, sl2 = sl0, sh2 = sl0, sl3 = sl0, sh3 = sl0;
            for (unsigned p = 0; p < 4; ++p) {
                __m256i wl, wh;
                k45_unpack32x2<kind>(qs, qh, p, wl, wh);
                const __m256i s0 = _mm256_set1_epi32(sc[2 * p]), s1 = _mm256_set1_epi32(sc[2 * p + 1]);
                sl0 = _mm256_add_epi32(sl0, _mm256_mullo_epi32(dot32_u8s8<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * p))), s0));
                sh0 = _mm256_add_epi32(sh0, _mm256_mullo_epi32(dot32_u8s8<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * p + 32))), s1));
                sl1 = _mm256_add_epi32(sl1, _mm256_mullo_epi32(dot32_u8s8<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * p))), s0));
                sh1 = _mm256_add_epi32(sh1, _mm256_mullo_epi32(dot32_u8s8<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * p + 32))), s1));
                sl2 = _mm256_add_epi32(sl2, _mm256_mullo_epi32(dot32_u8s8<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x2[b].q + 64 * p))), s0));
                sh2 = _mm256_add_epi32(sh2, _mm256_mullo_epi32(dot32_u8s8<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x2[b].q + 64 * p + 32))), s1));
                if constexpr (R == 4) {
                    sl3 = _mm256_add_epi32(sl3, _mm256_mullo_epi32(dot32_u8s8<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x3[b].q + 64 * p))), s0));
                    sh3 = _mm256_add_epi32(sh3, _mm256_mullo_epi32(dot32_u8s8<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x3[b].q + 64 * p + 32))), s1));
                }
            }
#define SD_K45_ACC256(j, lv, hv, xj) { \
                const __m256 scv = _mm256_set1_ps(d * (xj)[b].d); \
                _mm256_store_ps(alo[j], _mm256_fmadd_ps(_mm256_cvtepi32_ps(lv), scv, _mm256_load_ps(alo[j]))); \
                _mm256_store_ps(ahi[j], _mm256_fmadd_ps(_mm256_cvtepi32_ps(hv), scv, _mm256_load_ps(ahi[j]))); }
            SD_K45_ACC256(0, sl0, sh0, x0)
            SD_K45_ACC256(1, sl1, sh1, x1)
            SD_K45_ACC256(2, sl2, sh2, x2)
            if constexpr (R == 4) SD_K45_ACC256(3, sl3, sh3, x3)
#undef SD_K45_ACC256
        }
        outs[0][r] = total256(_mm256_load_ps(alo[0]), _mm256_load_ps(ahi[0])) - m0;
        outs[1][r] = total256(_mm256_load_ps(alo[1]), _mm256_load_ps(ahi[1])) - m1;
        outs[2][r] = total256(_mm256_load_ps(alo[2]), _mm256_load_ps(ahi[2])) - m2;
        if constexpr (R == 4) outs[3][r] = total256(_mm256_load_ps(alo[3]), _mm256_load_ps(ahi[3])) - m3;
    }
}
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE __m256i q6k_pair_scale256(int8_t s0, int8_t s1) {
    return _mm256_set_m128i(_mm_set1_epi32(int32_t(s1)), _mm_set1_epi32(int32_t(s0)));
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE void q6k_block256(const uint8_t* blk, const Q8K& x, __m256& lo_acc, __m256& hi_acc, float& min_acc) {
    const float scale = half_f16c(blk + 208) * x.d;
    min_acc += float(q6k_sub_dot(blk + 192, x.bsums)) * scale;
    const __m256i m0f = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    __m256i sl = _mm256_setzero_si256(), sh = sl;
    for (unsigned h = 0; h < 2; ++h) {
        const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * h));
        const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * h + 32));
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 128 + 32 * h));
        const __m256i w0 = _mm256_or_si256(_mm256_and_si256(l0, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30));
        const __m256i w1 = _mm256_or_si256(_mm256_and_si256(l1, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
        const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m0f), _mm256_and_si256(qh, m30));
        const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h);
        const int8_t* qx = x.q + 128 * h;
        sl = _mm256_add_epi32(sl, _mm256_mullo_epi32(dot32_u8s8<vnni>(w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx))), q6k_pair_scale256(sc[0], sc[1])));
        sh = _mm256_add_epi32(sh, _mm256_mullo_epi32(dot32_u8s8<vnni>(w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + 32))), q6k_pair_scale256(sc[2], sc[3])));
        sl = _mm256_add_epi32(sl, _mm256_mullo_epi32(dot32_u8s8<vnni>(w2, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + 64))), q6k_pair_scale256(sc[4], sc[5])));
        sh = _mm256_add_epi32(sh, _mm256_mullo_epi32(dot32_u8s8<vnni>(w3, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + 96))), q6k_pair_scale256(sc[6], sc[7])));
    }
    const __m256 sv = _mm256_set1_ps(scale);
    lo_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sl), sv, lo_acc);
    hi_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sh), sv, hi_acc);
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE void q6k_block256_2x(const uint8_t* blk, const Q8K& x0, const Q8K& x1,
                               __m256& loA, __m256& hiA, float& minA, __m256& loB, __m256& hiB, float& minB) {
    const float d = half_f16c(blk + 208), sa = d * x0.d, sb = d * x1.d;
    minA += float(q6k_sub_dot(blk + 192, x0.bsums)) * sa;
    minB += float(q6k_sub_dot(blk + 192, x1.bsums)) * sb;
    const __m256i m0f = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    __m256i slA = _mm256_setzero_si256(), shA = slA, slB = slA, shB = slA;
    for (unsigned h = 0; h < 2; ++h) {
        const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * h));
        const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * h + 32));
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 128 + 32 * h));
        const __m256i w0 = _mm256_or_si256(_mm256_and_si256(l0, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30));
        const __m256i w1 = _mm256_or_si256(_mm256_and_si256(l1, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
        const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m0f), _mm256_and_si256(qh, m30));
        const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h);
        const __m256i s0 = q6k_pair_scale256(sc[0], sc[1]), s1 = q6k_pair_scale256(sc[2], sc[3]);
        const __m256i s2 = q6k_pair_scale256(sc[4], sc[5]), s3 = q6k_pair_scale256(sc[6], sc[7]);
        const int8_t* qa = x0.q + 128 * h;
        const int8_t* qb = x1.q + 128 * h;
        slA = _mm256_add_epi32(slA, _mm256_mullo_epi32(dot32_u8s8<vnni>(w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qa))), s0));
        shA = _mm256_add_epi32(shA, _mm256_mullo_epi32(dot32_u8s8<vnni>(w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qa + 32))), s1));
        slA = _mm256_add_epi32(slA, _mm256_mullo_epi32(dot32_u8s8<vnni>(w2, _mm256_load_si256(reinterpret_cast<const __m256i*>(qa + 64))), s2));
        shA = _mm256_add_epi32(shA, _mm256_mullo_epi32(dot32_u8s8<vnni>(w3, _mm256_load_si256(reinterpret_cast<const __m256i*>(qa + 96))), s3));
        slB = _mm256_add_epi32(slB, _mm256_mullo_epi32(dot32_u8s8<vnni>(w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb))), s0));
        shB = _mm256_add_epi32(shB, _mm256_mullo_epi32(dot32_u8s8<vnni>(w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb + 32))), s1));
        slB = _mm256_add_epi32(slB, _mm256_mullo_epi32(dot32_u8s8<vnni>(w2, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb + 64))), s2));
        shB = _mm256_add_epi32(shB, _mm256_mullo_epi32(dot32_u8s8<vnni>(w3, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb + 96))), s3));
    }
    const __m256 sva = _mm256_set1_ps(sa), svb = _mm256_set1_ps(sb);
    loA = _mm256_fmadd_ps(_mm256_cvtepi32_ps(slA), sva, loA);
    hiA = _mm256_fmadd_ps(_mm256_cvtepi32_ps(shA), sva, hiA);
    loB = _mm256_fmadd_ps(_mm256_cvtepi32_ps(slB), svb, loB);
    hiB = _mm256_fmadd_ps(_mm256_cvtepi32_ps(shB), svb, hiB);
}
template<int N, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void q6_k_int_rows256(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    __m256 lo0 = _mm256_setzero_ps(), hi0 = lo0, lo1 = lo0, hi1 = lo0;
    float min0 = 0, min1 = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<210, N>(row, stride, b);
        const uint8_t* at = row + b * 210;
        q6k_block256<vnni>(at, x[b], lo0, hi0, min0);
        if constexpr (N > 1) q6k_block256<vnni>(at + stride, x[b], lo1, hi1, min1);
    }
    out[0] = total256(lo0, hi0) - min0;
    if constexpr (N > 1) out[1] = total256(lo1, hi1) - min1;
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void q6_k_int_rows256_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    __m256 loA = _mm256_setzero_ps(), hiA = loA, loB = loA, hiB = loA;
    float minA = 0, minB = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<210, 1>(row, stride, b);
        q6k_block256_2x<vnni>(row + b * 210, x0[b], x1[b], loA, hiA, minA, loB, hiB, minB);
    }
    out0[0] = total256(loA, hiA) - minA;
    out1[0] = total256(loB, hiB) - minB;
}
template<int R, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void q6_k_int_multi256(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    const __m256i m0f = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        alignas(32) float alo[R][8] = {};
        alignas(32) float ahi[R][8] = {};
        float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<210, 1>(rp, stride, b);
            const uint8_t* blk = rp + b * 210;
            const float d = half_f16c(blk + 208);
            const float sc0 = d * x0[b].d, sc1 = d * x1[b].d, sc2 = d * x2[b].d;
            const float sc3 = R == 4 ? d * x3[b].d : 0.0f;
            m0 += float(q6k_sub_dot(blk + 192, x0[b].bsums)) * sc0;
            m1 += float(q6k_sub_dot(blk + 192, x1[b].bsums)) * sc1;
            m2 += float(q6k_sub_dot(blk + 192, x2[b].bsums)) * sc2;
            if constexpr (R == 4) m3 += float(q6k_sub_dot(blk + 192, x3[b].bsums)) * sc3;
            __m256i sl0 = _mm256_setzero_si256(), sh0 = sl0, sl1 = sl0, sh1 = sl0, sl2 = sl0, sh2 = sl0, sl3 = sl0, sh3 = sl0;
            for (unsigned h = 0; h < 2; ++h) {
                const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * h));
                const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * h + 32));
                const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 128 + 32 * h));
                const __m256i w0 = _mm256_or_si256(_mm256_and_si256(l0, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30));
                const __m256i w1 = _mm256_or_si256(_mm256_and_si256(l1, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
                const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m0f), _mm256_and_si256(qh, m30));
                const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h);
                const __m256i s0 = q6k_pair_scale256(sc[0], sc[1]), s1 = q6k_pair_scale256(sc[2], sc[3]);
                const __m256i s2 = q6k_pair_scale256(sc[4], sc[5]), s3 = q6k_pair_scale256(sc[6], sc[7]);
#define SD_Q6K_HALF256(sl, sh, qbase) { \
                    const int8_t* qx = (qbase) + 128 * h; \
                    sl = _mm256_add_epi32(sl, _mm256_mullo_epi32(dot32_u8s8<vnni>(w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx))), s0)); \
                    sh = _mm256_add_epi32(sh, _mm256_mullo_epi32(dot32_u8s8<vnni>(w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + 32))), s1)); \
                    sl = _mm256_add_epi32(sl, _mm256_mullo_epi32(dot32_u8s8<vnni>(w2, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + 64))), s2)); \
                    sh = _mm256_add_epi32(sh, _mm256_mullo_epi32(dot32_u8s8<vnni>(w3, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + 96))), s3)); }
                SD_Q6K_HALF256(sl0, sh0, x0[b].q)
                SD_Q6K_HALF256(sl1, sh1, x1[b].q)
                SD_Q6K_HALF256(sl2, sh2, x2[b].q)
                if constexpr (R == 4) SD_Q6K_HALF256(sl3, sh3, x3[b].q)
#undef SD_Q6K_HALF256
            }
#define SD_Q6K_ACC256(j, lv, hv, scval) { \
                const __m256 sv = _mm256_set1_ps(scval); \
                _mm256_store_ps(alo[j], _mm256_fmadd_ps(_mm256_cvtepi32_ps(lv), sv, _mm256_load_ps(alo[j]))); \
                _mm256_store_ps(ahi[j], _mm256_fmadd_ps(_mm256_cvtepi32_ps(hv), sv, _mm256_load_ps(ahi[j]))); }
            SD_Q6K_ACC256(0, sl0, sh0, sc0)
            SD_Q6K_ACC256(1, sl1, sh1, sc1)
            SD_Q6K_ACC256(2, sl2, sh2, sc2)
            if constexpr (R == 4) SD_Q6K_ACC256(3, sl3, sh3, sc3)
#undef SD_Q6K_ACC256
        }
        outs[0][r] = total256(_mm256_load_ps(alo[0]), _mm256_load_ps(ahi[0])) - m0;
        outs[1][r] = total256(_mm256_load_ps(alo[1]), _mm256_load_ps(ahi[1])) - m1;
        outs[2][r] = total256(_mm256_load_ps(alo[2]), _mm256_load_ps(ahi[2])) - m2;
        if constexpr (R == 4) outs[3][r] = total256(_mm256_load_ps(alo[3]), _mm256_load_ps(ahi[3])) - m3;
    }
}
template<int kind, bool vnni>
void k45_int_avx512(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { k45_int_rows512<kind, decltype(n)::value, vnni>(rows, stride, x, blocks, o); });
}
template<int kind, bool vnni>
void k45_int_pair512(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    size_t r = 0;
    for (; r + 2 <= count; r += 2) k45_int_rows512_pair<kind, 2, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
    if (r < count) k45_int_rows512_pair<kind, 1, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}
template<bool vnni>
void q6_k_int_avx512(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { q6_k_int_rows512<decltype(n)::value, vnni>(rows, stride, x, blocks, o); });
}
template<bool vnni>
void q6_k_int_pair512(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    size_t r = 0;
    for (; r + 2 <= count; r += 2) q6_k_int_rows512_pair<2, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
    if (r < count) q6_k_int_rows512_pair<1, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}
template<int kind, bool vnni>
void k45_int_avx2(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    size_t r = 0;
    for (; r + 2 <= count; r += 2) k45_int_rows256<kind, 2, vnni>(row + r * stride, stride, x, blocks, out + r);
    if (r < count) k45_int_rows256<kind, 1, vnni>(row + r * stride, stride, x, blocks, out + r);
}
template<int kind, bool vnni>
void k45_int_pair256(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    for (size_t r = 0; r < count; ++r) k45_int_rows256_pair<kind, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}
template<bool vnni>
void q6_k_int_avx2(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    size_t r = 0;
    for (; r + 2 <= count; r += 2) q6_k_int_rows256<2, vnni>(row + r * stride, stride, x, blocks, out + r);
    if (r < count) q6_k_int_rows256<1, vnni>(row + r * stride, stride, x, blocks, out + r);
}
template<bool vnni>
void q6_k_int_pair256(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    for (size_t r = 0; r < count; ++r) q6_k_int_rows256_pair<vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}

// --- IQ3_XXS (kind 18, 98 bytes / 256 values) Q8K integer kernels (AVX-512 / AVX2, VNNI and non-VNNI) ---

inline uint32_t grid4_row(const uint8_t* grid, uint8_t index) {
    uint32_t row;
    std::memcpy(&row, grid + 4u * unsigned(index), 4);
    return row;
}
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2")
SD_INLINE ChunkWeights iq3_xxs_chunk512(const uint8_t* grid, const uint8_t* block, unsigned c) {
    const uint8_t* qs = block + 2 + 16 * c;
    const __m128i a = _mm_set_epi32(int(grid4_row(grid, qs[3])), int(grid4_row(grid, qs[2])), int(grid4_row(grid, qs[1])), int(grid4_row(grid, qs[0])));
    const __m128i b = _mm_set_epi32(int(grid4_row(grid, qs[7])), int(grid4_row(grid, qs[6])), int(grid4_row(grid, qs[5])), int(grid4_row(grid, qs[4])));
    const __m128i c0 = _mm_set_epi32(int(grid4_row(grid, qs[11])), int(grid4_row(grid, qs[10])), int(grid4_row(grid, qs[9])), int(grid4_row(grid, qs[8])));
    const __m128i d0 = _mm_set_epi32(int(grid4_row(grid, qs[15])), int(grid4_row(grid, qs[14])), int(grid4_row(grid, qs[13])), int(grid4_row(grid, qs[12])));
    const __m512i weights = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(b, a)), _mm256_set_m128i(d0, c0), 1);
    const uint32_t aux0 = load32(block + 66 + 8 * c), aux1 = load32(block + 66 + 8 * c + 4);
    const uint64_t signs =
        uint64_t(sign_table.value[aux0 & 127u])
        | (uint64_t(sign_table.value[(aux0 >> 7) & 127u]) << 8)
        | (uint64_t(sign_table.value[(aux0 >> 14) & 127u]) << 16)
        | (uint64_t(sign_table.value[(aux0 >> 21) & 127u]) << 24)
        | (uint64_t(sign_table.value[aux1 & 127u]) << 32)
        | (uint64_t(sign_table.value[(aux1 >> 7) & 127u]) << 40)
        | (uint64_t(sign_table.value[(aux1 >> 14) & 127u]) << 48)
        | (uint64_t(sign_table.value[(aux1 >> 21) & 127u]) << 56);
    const __m256i s0 = _mm256_set1_epi16(int16_t(2 * (aux0 >> 28) + 1));
    const __m256i s1 = _mm256_set1_epi16(int16_t(2 * (aux1 >> 28) + 1));
    const __m512i scales = _mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1);
    return {weights, scales, __mmask64(signs)};
}
template<int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq3_xxs_int_rows512(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    const uint8_t* grid = iq_table(18);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<98, N>(row, stride, b);
        const uint8_t* block = row + b * 98;
        __m512i lanes0 = _mm512_setzero_si512(), lanes1 = lanes0, lanes2 = lanes0, lanes3 = lanes0;
        for (unsigned c = 0; c < 4; ++c) {
            const __m512i q = _mm512_load_si512(x[b].q + 64 * c);
            lanes0 = chunk_dot<vnni>(iq3_xxs_chunk512(grid, block, c), q, lanes0);
            if constexpr (N > 1) lanes1 = chunk_dot<vnni>(iq3_xxs_chunk512(grid, block + stride, c), q, lanes1);
            if constexpr (N > 2) lanes2 = chunk_dot<vnni>(iq3_xxs_chunk512(grid, block + 2 * stride, c), q, lanes2);
            if constexpr (N > 3) lanes3 = chunk_dot<vnni>(iq3_xxs_chunk512(grid, block + 3 * stride, c), q, lanes3);
        }
        const float d = x[b].d * 0.25f;
        acc0 = scaled_lanes(lanes0, half_f16c(block) * d, acc0);
        if constexpr (N > 1) acc1 = scaled_lanes(lanes1, half_f16c(block + stride) * d, acc1);
        if constexpr (N > 2) acc2 = scaled_lanes(lanes2, half_f16c(block + 2 * stride) * d, acc2);
        if constexpr (N > 3) acc3 = scaled_lanes(lanes3, half_f16c(block + 3 * stride) * d, acc3);
    }
    out[0] = total512(acc0);
    if constexpr (N > 1) out[1] = total512(acc1);
    if constexpr (N > 2) out[2] = total512(acc2);
    if constexpr (N > 3) out[3] = total512(acc3);
}
template<int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq3_xxs_int_rows512_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    static_assert(N == 1 || N == 2);
    const uint8_t* grid = iq_table(18);
    __m512 acc0a = _mm512_setzero_ps(), acc0b = acc0a, acc1a = acc0a, acc1b = acc0a;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<98, N>(row, stride, b);
        const uint8_t* block = row + b * 98;
        __m512i lanes0a = _mm512_setzero_si512(), lanes0b = lanes0a, lanes1a = lanes0a, lanes1b = lanes0a;
        for (unsigned c = 0; c < 4; ++c) {
            const __m512i q0 = _mm512_load_si512(x0[b].q + 64 * c), q1 = _mm512_load_si512(x1[b].q + 64 * c);
            const ChunkWeights wa = iq3_xxs_chunk512(grid, block, c);
            lanes0a = chunk_dot<vnni>(wa, q0, lanes0a);
            lanes1a = chunk_dot<vnni>(wa, q1, lanes1a);
            if constexpr (N > 1) {
                const ChunkWeights wb = iq3_xxs_chunk512(grid, block + stride, c);
                lanes0b = chunk_dot<vnni>(wb, q0, lanes0b);
                lanes1b = chunk_dot<vnni>(wb, q1, lanes1b);
            }
        }
        const float d0 = x0[b].d * 0.25f, d1 = x1[b].d * 0.25f;
        const float ha = half_f16c(block);
        acc0a = scaled_lanes(lanes0a, ha * d0, acc0a);
        acc1a = scaled_lanes(lanes1a, ha * d1, acc1a);
        if constexpr (N > 1) {
            const float hb = half_f16c(block + stride);
            acc0b = scaled_lanes(lanes0b, hb * d0, acc0b);
            acc1b = scaled_lanes(lanes1b, hb * d1, acc1b);
        }
    }
    out0[0] = total512(acc0a);
    out1[0] = total512(acc1a);
    if constexpr (N > 1) { out0[1] = total512(acc0b); out1[1] = total512(acc1b); }
}
template<int R, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq3_xxs_int_multi512(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    const uint8_t* grid = iq_table(18);
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<98, 1>(rp, stride, b);
            const uint8_t* block = rp + b * 98;
            __m512i l0 = _mm512_setzero_si512(), l1 = l0, l2 = l0, l3 = l0;
            for (unsigned c = 0; c < 4; ++c) {
                const ChunkWeights w = iq3_xxs_chunk512(grid, block, c);
                l0 = chunk_dot<vnni>(w, _mm512_load_si512(x0[b].q + 64 * c), l0);
                l1 = chunk_dot<vnni>(w, _mm512_load_si512(x1[b].q + 64 * c), l1);
                l2 = chunk_dot<vnni>(w, _mm512_load_si512(x2[b].q + 64 * c), l2);
                if constexpr (R == 4) l3 = chunk_dot<vnni>(w, _mm512_load_si512(x3[b].q + 64 * c), l3);
            }
            const float h = half_f16c(block);
            a0 = scaled_lanes(l0, h * (x0[b].d * 0.25f), a0);
            a1 = scaled_lanes(l1, h * (x1[b].d * 0.25f), a1);
            a2 = scaled_lanes(l2, h * (x2[b].d * 0.25f), a2);
            if constexpr (R == 4) a3 = scaled_lanes(l3, h * (x3[b].d * 0.25f), a3);
        }
        outs[0][r] = total512(a0);
        outs[1][r] = total512(a1);
        outs[2][r] = total512(a2);
        if constexpr (R == 4) outs[3][r] = total512(a3);
    }
}
SD_TARGET("avx2,fma,f16c")
SD_INLINE GroupWeights256 iq3_xxs_weights256(const uint8_t* grid, const uint8_t* block, unsigned g) {
    const uint8_t* qs = block + 2 + 8 * g;
    const __m256i weights = _mm256_set_epi32(
        int(grid4_row(grid, qs[7])), int(grid4_row(grid, qs[6])), int(grid4_row(grid, qs[5])), int(grid4_row(grid, qs[4])),
        int(grid4_row(grid, qs[3])), int(grid4_row(grid, qs[2])), int(grid4_row(grid, qs[1])), int(grid4_row(grid, qs[0])));
    const uint32_t aux = load32(block + 66 + 4 * g);
    const __m256i negative = _mm256_set_epi64x(int64_t(sign_masks.value[(aux >> 21) & 127]), int64_t(sign_masks.value[(aux >> 14) & 127]),
                                               int64_t(sign_masks.value[(aux >> 7) & 127]), int64_t(sign_masks.value[aux & 127]));
    return {weights, negative, _mm256_set1_epi16(int16_t(2 * (aux >> 28) + 1))};
}
template<int N, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq3_xxs_int_rows256(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    const uint8_t* grid = iq_table(18);
    __m256 low0 = _mm256_setzero_ps(), low1 = low0, low2 = low0, low3 = low0, high0 = low0, high1 = low0, high2 = low0, high3 = low0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<98, N>(row, stride, b);
        const uint8_t* block = row + b * 98;
        __m256i l0 = _mm256_setzero_si256(), l1 = l0, l2 = l0, l3 = l0, h0 = l0, h1 = l0, h2 = l0, h3 = l0;
        for (unsigned c = 0; c < 4; ++c) {
            const __m256i ql = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].q + 64 * c));
            const __m256i qh = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].q + 64 * c + 32));
            l0 = group_dot256<vnni>(iq3_xxs_weights256(grid, block, 2 * c), ql, l0);
            h0 = group_dot256<vnni>(iq3_xxs_weights256(grid, block, 2 * c + 1), qh, h0);
            if constexpr (N > 1) {
                l1 = group_dot256<vnni>(iq3_xxs_weights256(grid, block + stride, 2 * c), ql, l1);
                h1 = group_dot256<vnni>(iq3_xxs_weights256(grid, block + stride, 2 * c + 1), qh, h1);
            }
            if constexpr (N > 2) {
                l2 = group_dot256<vnni>(iq3_xxs_weights256(grid, block + 2 * stride, 2 * c), ql, l2);
                h2 = group_dot256<vnni>(iq3_xxs_weights256(grid, block + 2 * stride, 2 * c + 1), qh, h2);
            }
            if constexpr (N > 3) {
                l3 = group_dot256<vnni>(iq3_xxs_weights256(grid, block + 3 * stride, 2 * c), ql, l3);
                h3 = group_dot256<vnni>(iq3_xxs_weights256(grid, block + 3 * stride, 2 * c + 1), qh, h3);
            }
        }
        const float d = x[b].d * 0.25f;
#define SD_IQ3_SCALE(r, l, h, low, high) { \
            const __m256 scale = _mm256_set1_ps(half_f16c(block + (r) * stride) * d); \
            low = _mm256_fmadd_ps(_mm256_cvtepi32_ps(l), scale, low); high = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h), scale, high); }
        SD_IQ3_SCALE(0, l0, h0, low0, high0)
        if constexpr (N > 1) SD_IQ3_SCALE(1, l1, h1, low1, high1)
        if constexpr (N > 2) SD_IQ3_SCALE(2, l2, h2, low2, high2)
        if constexpr (N > 3) SD_IQ3_SCALE(3, l3, h3, low3, high3)
#undef SD_IQ3_SCALE
    }
    out[0] = total256(low0, high0);
    if constexpr (N > 1) out[1] = total256(low1, high1);
    if constexpr (N > 2) out[2] = total256(low2, high2);
    if constexpr (N > 3) out[3] = total256(low3, high3);
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq3_xxs_int_rows256_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    const uint8_t* grid = iq_table(18);
    __m256 low0 = _mm256_setzero_ps(), high0 = low0, low1 = low0, high1 = low0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<98, 1>(row, stride, b);
        const uint8_t* block = row + b * 98;
        __m256i l0 = _mm256_setzero_si256(), h0 = l0, l1 = l0, h1 = l0;
        for (unsigned c = 0; c < 4; ++c) {
            const GroupWeights256 wl = iq3_xxs_weights256(grid, block, 2 * c);
            l0 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c)), l0);
            l1 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c)), l1);
            const GroupWeights256 wh = iq3_xxs_weights256(grid, block, 2 * c + 1);
            h0 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c + 32)), h0);
            h1 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c + 32)), h1);
        }
        const float half = half_f16c(block);
        const __m256 scale0 = _mm256_set1_ps(half * (x0[b].d * 0.25f)), scale1 = _mm256_set1_ps(half * (x1[b].d * 0.25f));
        low0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(l0), scale0, low0); high0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h0), scale0, high0);
        low1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(l1), scale1, low1); high1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h1), scale1, high1);
    }
    out0[0] = total256(low0, high0);
    out1[0] = total256(low1, high1);
}
template<int R, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq3_xxs_int_multi256(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    const uint8_t* grid = iq_table(18);
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        alignas(32) float alo[R][8] = {};
        alignas(32) float ahi[R][8] = {};
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<98, 1>(rp, stride, b);
            const uint8_t* block = rp + b * 98;
            __m256i l0 = _mm256_setzero_si256(), h0 = l0, l1 = l0, h1 = l0, l2 = l0, h2 = l0, l3 = l0, h3 = l0;
            for (unsigned c = 0; c < 4; ++c) {
                const GroupWeights256 wl = iq3_xxs_weights256(grid, block, 2 * c);
                l0 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c)), l0);
                l1 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c)), l1);
                l2 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x2[b].q + 64 * c)), l2);
                if constexpr (R == 4) l3 = group_dot256<vnni>(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(x3[b].q + 64 * c)), l3);
                const GroupWeights256 wh = iq3_xxs_weights256(grid, block, 2 * c + 1);
                h0 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c + 32)), h0);
                h1 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c + 32)), h1);
                h2 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x2[b].q + 64 * c + 32)), h2);
                if constexpr (R == 4) h3 = group_dot256<vnni>(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(x3[b].q + 64 * c + 32)), h3);
            }
            const float half = half_f16c(block);
#define SD_IQ3_ACC256(j, lv, hv, xj) { \
                const __m256 sc = _mm256_set1_ps(half * ((xj)[b].d * 0.25f)); \
                _mm256_store_ps(alo[j], _mm256_fmadd_ps(_mm256_cvtepi32_ps(lv), sc, _mm256_load_ps(alo[j]))); \
                _mm256_store_ps(ahi[j], _mm256_fmadd_ps(_mm256_cvtepi32_ps(hv), sc, _mm256_load_ps(ahi[j]))); }
            SD_IQ3_ACC256(0, l0, h0, x0)
            SD_IQ3_ACC256(1, l1, h1, x1)
            SD_IQ3_ACC256(2, l2, h2, x2)
            if constexpr (R == 4) SD_IQ3_ACC256(3, l3, h3, x3)
#undef SD_IQ3_ACC256
        }
        outs[0][r] = total256(_mm256_load_ps(alo[0]), _mm256_load_ps(ahi[0]));
        outs[1][r] = total256(_mm256_load_ps(alo[1]), _mm256_load_ps(ahi[1]));
        outs[2][r] = total256(_mm256_load_ps(alo[2]), _mm256_load_ps(ahi[2]));
        if constexpr (R == 4) outs[3][r] = total256(_mm256_load_ps(alo[3]), _mm256_load_ps(ahi[3]));
    }
}
template<bool vnni>
void iq3_xxs_int_avx512(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq3_xxs_int_rows512<decltype(n)::value, vnni>(rows, stride, x, blocks, o); });
}
template<bool vnni>
void iq3_xxs_int_pair512(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    size_t r = 0;
    for (; r + 2 <= count; r += 2) iq3_xxs_int_rows512_pair<2, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
    if (r < count) iq3_xxs_int_rows512_pair<1, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}
template<bool vnni>
void iq3_xxs_int_avx2(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq3_xxs_int_rows256<decltype(n)::value, vnni>(rows, stride, x, blocks, o); });
}
template<bool vnni>
void iq3_xxs_int_pair256(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    for (size_t r = 0; r < count; ++r) iq3_xxs_int_rows256_pair<vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}

// --- IQ4_NL (kind 20, eight 18-byte blocks = 144 bytes / 256 values) Q8K integer kernels ---
// |iq4_values[n]| <= 127 and negative iff n < 8 (bit 3 == 0): 2 * 127 * 127 = 32258 < 32767 so maddubs_epi16 never saturates.

SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2")
SD_INLINE void iq4_nl_unpack64(const uint8_t* blk0, const uint8_t* blk1, __m512i lut, __m512i& abs_w, __mmask64& neg) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 2));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 2));
    const __m256i n0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b0, 4), m0f), _mm_and_si128(b0, m0f));
    const __m256i n1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b1, 4), m0f), _mm_and_si128(b1, m0f));
    const __m512i nibbles = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
    abs_w = _mm512_shuffle_epi8(lut, nibbles);
    neg = _mm512_testn_epi8_mask(nibbles, _mm512_set1_epi8(8));
}
template<bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
SD_INLINE __m512i iq4_nl_dot64(__m512i abs_w, __mmask64 neg, __m512i q) {
    const __m512i sq = _mm512_mask_sub_epi8(q, neg, _mm512_setzero_si512(), q);
    return dot64_u8s8<vnni>(abs_w, sq);
}
SD_TARGET("avx512f,avx2")
SD_INLINE __m512 iq4_nl_scales512(float s0, float s1) {
    return _mm512_mask_blend_ps(__mmask16(0xFF00), _mm512_set1_ps(s0), _mm512_set1_ps(s1));
}
template<int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq4_nl_int_rows512(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113));
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<144, N>(row, stride, b);
        const uint8_t* base = row + b * 144;
        const float xd = x[b].d;
        for (unsigned c = 0; c < 4; ++c) {
            const __m512i q = _mm512_load_si512(x[b].q + 64 * c);
#define SD_IQ4_ROW512(r, acc) { \
                const uint8_t* p0 = base + (r) * stride + 36 * c; \
                const uint8_t* p1 = p0 + 18; \
                __m512i aw; __mmask64 ng; \
                iq4_nl_unpack64(p0, p1, lut, aw, ng); \
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw, ng, q)), \
                                      iq4_nl_scales512(half_f16c(p0) * xd, half_f16c(p1) * xd), acc); }
            SD_IQ4_ROW512(0, acc0)
            if constexpr (N > 1) SD_IQ4_ROW512(1, acc1)
            if constexpr (N > 2) SD_IQ4_ROW512(2, acc2)
            if constexpr (N > 3) SD_IQ4_ROW512(3, acc3)
#undef SD_IQ4_ROW512
        }
    }
    out[0] = total512(acc0);
    if constexpr (N > 1) out[1] = total512(acc1);
    if constexpr (N > 2) out[2] = total512(acc2);
    if constexpr (N > 3) out[3] = total512(acc3);
}
template<int N, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq4_nl_int_rows512_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    static_assert(N == 1 || N == 2);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113));
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, b0 = a0, b1 = a0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<144, N>(row, stride, b);
        const uint8_t* base = row + b * 144;
        const float xd0 = x0[b].d, xd1 = x1[b].d;
        for (unsigned c = 0; c < 4; ++c) {
            const __m512i q0 = _mm512_load_si512(x0[b].q + 64 * c), q1 = _mm512_load_si512(x1[b].q + 64 * c);
            const uint8_t* p0 = base + 36 * c;
            const uint8_t* p1 = p0 + 18;
            __m512i aw0; __mmask64 ng0;
            iq4_nl_unpack64(p0, p1, lut, aw0, ng0);
            const float d00 = half_f16c(p0), d01 = half_f16c(p1);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw0, ng0, q0)), iq4_nl_scales512(d00 * xd0, d01 * xd0), a0);
            b0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw0, ng0, q1)), iq4_nl_scales512(d00 * xd1, d01 * xd1), b0);
            if constexpr (N > 1) {
                const uint8_t* r0 = p0 + stride;
                const uint8_t* r1 = p1 + stride;
                __m512i aw1; __mmask64 ng1;
                iq4_nl_unpack64(r0, r1, lut, aw1, ng1);
                const float d10 = half_f16c(r0), d11 = half_f16c(r1);
                a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw1, ng1, q0)), iq4_nl_scales512(d10 * xd0, d11 * xd0), a1);
                b1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw1, ng1, q1)), iq4_nl_scales512(d10 * xd1, d11 * xd1), b1);
            }
        }
    }
    out0[0] = total512(a0);
    out1[0] = total512(b0);
    if constexpr (N > 1) { out0[1] = total512(a1); out1[1] = total512(b1); }
}
template<int R, bool vnni>
SD_TARGET("avx512f,avx512bw,avx512vbmi,avx2,f16c,avx512vnni")
void iq4_nl_int_multi512(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113));
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<144, 1>(rp, stride, b);
            const uint8_t* base = rp + b * 144;
            const float xd0 = x0[b].d, xd1 = x1[b].d, xd2 = x2[b].d;
            const float xd3 = R == 4 ? x3[b].d : 0.0f;
            for (unsigned c = 0; c < 4; ++c) {
                const uint8_t* p0 = base + 36 * c;
                const uint8_t* p1 = p0 + 18;
                __m512i aw; __mmask64 ng;
                iq4_nl_unpack64(p0, p1, lut, aw, ng);
                const float d0 = half_f16c(p0), d1 = half_f16c(p1);
                a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw, ng, _mm512_load_si512(x0[b].q + 64 * c))), iq4_nl_scales512(d0 * xd0, d1 * xd0), a0);
                a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw, ng, _mm512_load_si512(x1[b].q + 64 * c))), iq4_nl_scales512(d0 * xd1, d1 * xd1), a1);
                a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw, ng, _mm512_load_si512(x2[b].q + 64 * c))), iq4_nl_scales512(d0 * xd2, d1 * xd2), a2);
                if constexpr (R == 4)
                    a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iq4_nl_dot64<vnni>(aw, ng, _mm512_load_si512(x3[b].q + 64 * c))), iq4_nl_scales512(d0 * xd3, d1 * xd3), a3);
            }
        }
        outs[0][r] = total512(a0);
        outs[1][r] = total512(a1);
        outs[2][r] = total512(a2);
        if constexpr (R == 4) outs[3][r] = total512(a3);
    }
}
SD_TARGET("avx2,fma,f16c")
SD_INLINE void iq4_nl_unpack32(const uint8_t* blk, __m256i lut, __m256i& abs_w, __m256i& neg) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    const __m256i nibbles = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
    abs_w = _mm256_shuffle_epi8(lut, nibbles);
    neg = _mm256_cmpgt_epi8(_mm256_set1_epi8(8), nibbles);
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
SD_INLINE __m256i iq4_nl_dot32(__m256i abs_w, __m256i neg, __m256i q) {
    const __m256i sq = _mm256_sub_epi8(_mm256_xor_si256(q, neg), neg);
    return dot32_u8s8<vnni>(abs_w, sq);
}
template<int N, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq4_nl_int_rows256(const uint8_t* row, size_t stride, const Q8K* x, size_t blocks, float* out) {
    static_assert(N == 1 || N == 2);
    const __m128i lut128 = _mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    __m256 lo0 = _mm256_setzero_ps(), hi0 = lo0, lo1 = lo0, hi1 = lo0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<144, N>(row, stride, b);
        const uint8_t* base = row + b * 144;
        const float xd = x[b].d;
        for (unsigned c = 0; c < 4; ++c) {
            const __m256i ql = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].q + 64 * c));
            const __m256i qh = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].q + 64 * c + 32));
#define SD_IQ4_ROW256(r, lo, hi) { \
                const uint8_t* p0 = base + (r) * stride + 36 * c; \
                const uint8_t* p1 = p0 + 18; \
                __m256i aw0, ng0, aw1, ng1; \
                iq4_nl_unpack32(p0, lut, aw0, ng0); \
                iq4_nl_unpack32(p1, lut, aw1, ng1); \
                lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw0, ng0, ql)), _mm256_set1_ps(half_f16c(p0) * xd), lo); \
                hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw1, ng1, qh)), _mm256_set1_ps(half_f16c(p1) * xd), hi); }
            SD_IQ4_ROW256(0, lo0, hi0)
            if constexpr (N > 1) SD_IQ4_ROW256(1, lo1, hi1)
#undef SD_IQ4_ROW256
        }
    }
    out[0] = total256(lo0, hi0);
    if constexpr (N > 1) out[1] = total256(lo1, hi1);
}
template<bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq4_nl_int_rows256_pair(const uint8_t* row, size_t stride, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    const __m128i lut128 = _mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    __m256 lo0 = _mm256_setzero_ps(), hi0 = lo0, lo1 = lo0, hi1 = lo0;
    for (size_t b = 0; b < blocks; ++b) {
        prefetch_next<144, 1>(row, stride, b);
        const uint8_t* base = row + b * 144;
        const float xd0 = x0[b].d, xd1 = x1[b].d;
        for (unsigned c = 0; c < 4; ++c) {
            const uint8_t* p0 = base + 36 * c;
            const uint8_t* p1 = p0 + 18;
            __m256i aw0, ng0, aw1, ng1;
            iq4_nl_unpack32(p0, lut, aw0, ng0);
            iq4_nl_unpack32(p1, lut, aw1, ng1);
            const float d0 = half_f16c(p0), d1 = half_f16c(p1);
            lo0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw0, ng0, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c)))), _mm256_set1_ps(d0 * xd0), lo0);
            hi0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw1, ng1, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c + 32)))), _mm256_set1_ps(d1 * xd0), hi0);
            lo1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw0, ng0, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c)))), _mm256_set1_ps(d0 * xd1), lo1);
            hi1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw1, ng1, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c + 32)))), _mm256_set1_ps(d1 * xd1), hi1);
        }
    }
    out0[0] = total256(lo0, hi0);
    out1[0] = total256(lo1, hi1);
}
template<int R, bool vnni>
SD_TARGET("avx2,fma,f16c,avxvnni")
void iq4_nl_int_multi256(const uint8_t* row, size_t stride, size_t count, const Q8K* const* xs, size_t blocks, float* const* outs) {
    static_assert(R == 3 || R == 4);
    const Q8K* x0 = xs[0], *x1 = xs[1], *x2 = xs[2];
    const Q8K* x3 = R == 4 ? xs[3] : xs[2];
    const __m128i lut128 = _mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    for (size_t r = 0; r < count; ++r) {
        const uint8_t* rp = row + r * stride;
        if (r + 1 < count) _mm_prefetch(reinterpret_cast<const char*>(rp + stride), _MM_HINT_T0);
        __m256 lo0 = _mm256_setzero_ps(), hi0 = lo0, lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
        for (size_t b = 0; b < blocks; ++b) {
            prefetch_next<144, 1>(rp, stride, b);
            const uint8_t* base = rp + b * 144;
            const float xd0 = x0[b].d, xd1 = x1[b].d, xd2 = x2[b].d;
            const float xd3 = R == 4 ? x3[b].d : 0.0f;
            for (unsigned c = 0; c < 4; ++c) {
                const uint8_t* p0 = base + 36 * c;
                __m256i aw, ng;
                iq4_nl_unpack32(p0, lut, aw, ng);
                const float d0 = half_f16c(p0);
                lo0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw, ng, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c)))), _mm256_set1_ps(d0 * xd0), lo0);
                lo1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw, ng, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c)))), _mm256_set1_ps(d0 * xd1), lo1);
                lo2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw, ng, _mm256_load_si256(reinterpret_cast<const __m256i*>(x2[b].q + 64 * c)))), _mm256_set1_ps(d0 * xd2), lo2);
                if constexpr (R == 4)
                    lo3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw, ng, _mm256_load_si256(reinterpret_cast<const __m256i*>(x3[b].q + 64 * c)))), _mm256_set1_ps(d0 * xd3), lo3);
                const uint8_t* p1 = p0 + 18;
                iq4_nl_unpack32(p1, lut, aw, ng);
                const float d1 = half_f16c(p1);
                hi0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw, ng, _mm256_load_si256(reinterpret_cast<const __m256i*>(x0[b].q + 64 * c + 32)))), _mm256_set1_ps(d1 * xd0), hi0);
                hi1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw, ng, _mm256_load_si256(reinterpret_cast<const __m256i*>(x1[b].q + 64 * c + 32)))), _mm256_set1_ps(d1 * xd1), hi1);
                hi2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw, ng, _mm256_load_si256(reinterpret_cast<const __m256i*>(x2[b].q + 64 * c + 32)))), _mm256_set1_ps(d1 * xd2), hi2);
                if constexpr (R == 4)
                    hi3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iq4_nl_dot32<vnni>(aw, ng, _mm256_load_si256(reinterpret_cast<const __m256i*>(x3[b].q + 64 * c + 32)))), _mm256_set1_ps(d1 * xd3), hi3);
            }
        }
        outs[0][r] = total256(lo0, hi0);
        outs[1][r] = total256(lo1, hi1);
        outs[2][r] = total256(lo2, hi2);
        if constexpr (R == 4) outs[3][r] = total256(lo3, hi3);
    }
}
template<bool vnni>
void iq4_nl_int_avx512(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    by_fours(row, stride, count, out, [&](auto n, const uint8_t* rows, float* o) { iq4_nl_int_rows512<decltype(n)::value, vnni>(rows, stride, x, blocks, o); });
}
template<bool vnni>
void iq4_nl_int_pair512(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    size_t r = 0;
    for (; r + 2 <= count; r += 2) iq4_nl_int_rows512_pair<2, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
    if (r < count) iq4_nl_int_rows512_pair<1, vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}
template<bool vnni>
void iq4_nl_int_avx2(const uint8_t* row, size_t stride, size_t count, const Q8K* x, size_t blocks, float* out) {
    size_t r = 0;
    for (; r + 2 <= count; r += 2) iq4_nl_int_rows256<2, vnni>(row + r * stride, stride, x, blocks, out + r);
    if (r < count) iq4_nl_int_rows256<1, vnni>(row + r * stride, stride, x, blocks, out + r);
}
template<bool vnni>
void iq4_nl_int_pair256(const uint8_t* row, size_t stride, size_t count, const Q8K* x0, const Q8K* x1, size_t blocks, float* out0, float* out1) {
    for (size_t r = 0; r < count; ++r) iq4_nl_int_rows256_pair<vnni>(row + r * stride, stride, x0, x1, blocks, out0 + r, out1 + r);
}
#endif

// The integer row kernels of `kind` at `level` (2: AVX-512 with VBMI, and GFNI and VNNI where the CPU has them; 3: the same without
// GFNI or VNNI, for the tests; 1: AVX2, with AVX-VNNI where the CPU has it; else the scalar reference), or null where the format has
// none.
using GateKernel = void (*)(const uint8_t*, size_t, size_t, const Q8K*, size_t, float*);
using DownKernel = void (*)(const uint8_t*, size_t, size_t, const Q8S*, size_t, float*);
// Two routes of one expert at once (rows, stride, count, x0, x1, blocks, out0, out1): AVX-512 and AVX2, null for the scalar reference
// (the routes then take GateKernel one after the other, as before).
using GatePairKernel = void (*)(const uint8_t*, size_t, size_t, const Q8K*, const Q8K*, size_t, float*, float*);
using GateMultiKernel = void (*)(const uint8_t*, size_t, size_t, const Q8K* const*, size_t, float* const*);
GateMultiKernel gate_triple_kernel(int kind, int level) {
#ifdef SD_X86
    if (level == 2 || level == 3) {
        static const bool vnni = cpu_has("avx512vnni");
        const bool use = level == 2 && vnni;
        if (kind == 12) return use ? k45_int_multi512<12, 3, true> : k45_int_multi512<12, 3, false>;
        if (kind == 13) return use ? k45_int_multi512<13, 3, true> : k45_int_multi512<13, 3, false>;
        if (kind == 14) return use ? q6_k_int_multi512<3, true> : q6_k_int_multi512<3, false>;
        if (kind == 16) return use ? iq2_int_multi512<16, 3, true> : iq2_int_multi512<16, 3, false>;
        if (kind == 17) return use ? iq2_int_multi512<17, 3, true> : iq2_int_multi512<17, 3, false>;
        if (kind == 18) return use ? iq3_xxs_int_multi512<3, true> : iq3_xxs_int_multi512<3, false>;
        if (kind == 20) return use ? iq4_nl_int_multi512<3, true> : iq4_nl_int_multi512<3, false>;
        if (kind == 22) return use ? iq2_int_multi512<22, 3, true> : iq2_int_multi512<22, 3, false>;
    }
    if (level == 1 || level == 4) {
        static const bool vnni = cpu_has("avxvnni");
        const bool use = level == 1 && vnni;
        if (kind == 12) return use ? k45_int_multi256<12, 3, true> : k45_int_multi256<12, 3, false>;
        if (kind == 13) return use ? k45_int_multi256<13, 3, true> : k45_int_multi256<13, 3, false>;
        if (kind == 14) return use ? q6_k_int_multi256<3, true> : q6_k_int_multi256<3, false>;
        if (kind == 16) return use ? iq2_int_multi256<16, 3, true> : iq2_int_multi256<16, 3, false>;
        if (kind == 17) return use ? iq2_int_multi256<17, 3, true> : iq2_int_multi256<17, 3, false>;
        if (kind == 18) return use ? iq3_xxs_int_multi256<3, true> : iq3_xxs_int_multi256<3, false>;
        if (kind == 20) return use ? iq4_nl_int_multi256<3, true> : iq4_nl_int_multi256<3, false>;
        if (kind == 22) return use ? iq2_int_multi256<22, 3, true> : iq2_int_multi256<22, 3, false>;
    }
#endif
    (void)kind; (void)level;
    return nullptr;
}
GateMultiKernel gate_quad_kernel(int kind, int level) {
#ifdef SD_X86
    if (level == 2 || level == 3) {
        static const bool vnni = cpu_has("avx512vnni");
        const bool use = level == 2 && vnni;
        if (kind == 12) return use ? k45_int_multi512<12, 4, true> : k45_int_multi512<12, 4, false>;
        if (kind == 13) return use ? k45_int_multi512<13, 4, true> : k45_int_multi512<13, 4, false>;
        if (kind == 14) return use ? q6_k_int_multi512<4, true> : q6_k_int_multi512<4, false>;
        if (kind == 16) return use ? iq2_int_multi512<16, 4, true> : iq2_int_multi512<16, 4, false>;
        if (kind == 17) return use ? iq2_int_multi512<17, 4, true> : iq2_int_multi512<17, 4, false>;
        if (kind == 18) return use ? iq3_xxs_int_multi512<4, true> : iq3_xxs_int_multi512<4, false>;
        if (kind == 20) return use ? iq4_nl_int_multi512<4, true> : iq4_nl_int_multi512<4, false>;
        if (kind == 22) return use ? iq2_int_multi512<22, 4, true> : iq2_int_multi512<22, 4, false>;
    }
    if (level == 1 || level == 4) {
        static const bool vnni = cpu_has("avxvnni");
        const bool use = level == 1 && vnni;
        if (kind == 12) return use ? k45_int_multi256<12, 4, true> : k45_int_multi256<12, 4, false>;
        if (kind == 13) return use ? k45_int_multi256<13, 4, true> : k45_int_multi256<13, 4, false>;
        if (kind == 14) return use ? q6_k_int_multi256<4, true> : q6_k_int_multi256<4, false>;
        if (kind == 16) return use ? iq2_int_multi256<16, 4, true> : iq2_int_multi256<16, 4, false>;
        if (kind == 17) return use ? iq2_int_multi256<17, 4, true> : iq2_int_multi256<17, 4, false>;
        if (kind == 18) return use ? iq3_xxs_int_multi256<4, true> : iq3_xxs_int_multi256<4, false>;
        if (kind == 20) return use ? iq4_nl_int_multi256<4, true> : iq4_nl_int_multi256<4, false>;
        if (kind == 22) return use ? iq2_int_multi256<22, 4, true> : iq2_int_multi256<22, 4, false>;
    }
#endif
    (void)kind; (void)level;
    return nullptr;
}
GatePairKernel gate_pair_kernel(int kind, int level) {
#ifdef SD_X86
    if (level == 2 || level == 3) {
        static const bool vnni = cpu_has("avx512vnni");
        const bool use = level == 2 && vnni;
        if (kind == 12) return use ? k45_int_pair512<12, true> : k45_int_pair512<12, false>;
        if (kind == 13) return use ? k45_int_pair512<13, true> : k45_int_pair512<13, false>;
        if (kind == 14) return use ? q6_k_int_pair512<true> : q6_k_int_pair512<false>;
        if (kind == 16) return use ? iq2_int_pair512<16, true> : iq2_int_pair512<16, false>;
        if (kind == 17) return use ? iq2_int_pair512<17, true> : iq2_int_pair512<17, false>;
        if (kind == 18) return use ? iq3_xxs_int_pair512<true> : iq3_xxs_int_pair512<false>;
        if (kind == 20) return use ? iq4_nl_int_pair512<true> : iq4_nl_int_pair512<false>;
        if (kind == 22) return use ? iq2_int_pair512<22, true> : iq2_int_pair512<22, false>;
    }
    if (level == 1 || level == 4) {
        static const bool vnni = cpu_has("avxvnni");
        const bool use = level == 1 && vnni;
        if (kind == 12) return use ? k45_int_pair256<12, true> : k45_int_pair256<12, false>;
        if (kind == 13) return use ? k45_int_pair256<13, true> : k45_int_pair256<13, false>;
        if (kind == 14) return use ? q6_k_int_pair256<true> : q6_k_int_pair256<false>;
        if (kind == 16) return use ? iq2_int_pair256<16, true> : iq2_int_pair256<16, false>;
        if (kind == 17) return use ? iq2_int_pair256<17, true> : iq2_int_pair256<17, false>;
        if (kind == 18) return use ? iq3_xxs_int_pair256<true> : iq3_xxs_int_pair256<false>;
        if (kind == 20) return use ? iq4_nl_int_pair256<true> : iq4_nl_int_pair256<false>;
        if (kind == 22) return use ? iq2_int_pair256<22, true> : iq2_int_pair256<22, false>;
    }
#endif
    (void)kind; (void)level;
    return nullptr;
}
GateKernel gate_int_kernel(int kind, int level) {
#ifdef SD_X86
    if (level == 2 || level == 3) {
        static const bool vnni = cpu_has("avx512vnni");
        const bool use = level == 2 && vnni;
        if (kind == 12) return use ? k45_int_avx512<12, true> : k45_int_avx512<12, false>;
        if (kind == 13) return use ? k45_int_avx512<13, true> : k45_int_avx512<13, false>;
        if (kind == 14) return use ? q6_k_int_avx512<true> : q6_k_int_avx512<false>;
        if (kind == 16) return use ? iq2_xxs_int_vnni : iq2_xxs_int_avx512;
        if (kind == 17) return use ? iq2_xs_int_vnni : iq2_xs_int_avx512;
        if (kind == 18) return use ? iq3_xxs_int_avx512<true> : iq3_xxs_int_avx512<false>;
        if (kind == 20) return use ? iq4_nl_int_avx512<true> : iq4_nl_int_avx512<false>;
        if (kind == 22) return use ? iq2_s_int_vnni : iq2_s_int_avx512;
    }
    if (level == 1 || level == 4) {
        static const bool vnni = cpu_has("avxvnni");
        const bool use = level == 1 && vnni;
        if (kind == 12) return use ? k45_int_avx2<12, true> : k45_int_avx2<12, false>;
        if (kind == 13) return use ? k45_int_avx2<13, true> : k45_int_avx2<13, false>;
        if (kind == 14) return use ? q6_k_int_avx2<true> : q6_k_int_avx2<false>;
        if (kind == 16) return use ? iq2_xxs_int_avxvnni : iq2_xxs_int_avx2;
        if (kind == 17) return use ? iq2_xs_int_avxvnni : iq2_xs_int_avx2;
        if (kind == 18) return use ? iq3_xxs_int_avx2<true> : iq3_xxs_int_avx2<false>;
        if (kind == 20) return use ? iq4_nl_int_avx2<true> : iq4_nl_int_avx2<false>;
        if (kind == 22) return use ? iq2_s_int_avxvnni : iq2_s_int_avx2;
    }
#endif
    (void)level;
    if (kind == 12) return q4_k_int_scalar;
    if (kind == 13) return q5_k_int_scalar;
    if (kind == 14) return q6_k_int_scalar;
    if (kind == 16) return iq2_xxs_int_scalar;
    if (kind == 17) return iq2_xs_int_scalar;
    if (kind == 18) return iq3_xxs_int_scalar;
    if (kind == 20) return iq4_nl_int_scalar;
    if (kind == 22) return iq2_s_int_scalar;
    return nullptr;
}
// Two routes of one expert's down at once: AVX-512 only, null elsewhere.
using DownPairKernel = void (*)(const uint8_t*, size_t, size_t, const Q8S*, const Q8S*, size_t, float*, float*);
DownPairKernel down_pair_kernel(int kind, int level) {
#ifdef SD_X86
    if ((level == 2 || level == 3) && kind == 42) {
        static const bool gfni = cpu_has("gfni"), vnni = cpu_has("avx512vnni");
        if (level == 2 && gfni) return vnni ? q2_0_int_pair512<true, true> : q2_0_int_pair512<true, false>;
        return q2_0_int_pair512<false, false>;
    }
#endif
    (void)kind; (void)level;
    return nullptr;
}
DownKernel down_int_kernel(int kind, int level) {
#ifdef SD_X86
    if ((level == 2 || level == 3) && kind == 42) {
        static const bool gfni = cpu_has("gfni"), vnni = cpu_has("avx512vnni");
        if (level == 2 && gfni) return vnni ? q2_0_int_gfni_vnni : q2_0_int_gfni;
        return q2_0_int_avx512;
    }
    if ((level == 1 || level == 4) && kind == 42) {
        static const bool vnni = cpu_has("avxvnni");
        return (level == 1 && vnni) ? q2_0_int_avxvnni : q2_0_int_avx2;
    }
#endif
    (void)level;
    return kind == 42 ? q2_0_int_scalar : nullptr;
}
