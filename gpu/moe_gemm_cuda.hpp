// Independently authored CUDA grouped expert GEMM for prefill (tensor cores, sm_70+): the
// counterpart of the RDNA4 kernels in moe_gemm.hpp with the same contract. Routed rows are
// grouped by expert, the host launches exactly the needed 64-row tiles, packed weights are
// decoded exactly to F32 and rounded to FP16 (exact for Q2_0's scale*(code-1)), activations
// are rounded to FP16 and products accumulate in F32, as in the explicit FP16 GEMM mode.
// CUDA subdivides Q2 tiles into 32-row blocks; the generic/IQ geometry remains
// 64 rows with K=32. Gate and up share a tile and form SiLU(gate)*up in F32.
// K panels remain ascending 16-value WMMA steps in both specializations.
constexpr int moe_block_m = 64;
constexpr int moe_cuda_m = 32;
constexpr int moe_cuda_k = 64;

// The input is reused by all ten routes and column tiles. Convert it once in
// the existing MoE workspace, rather than once per expert/column/K tile.
__global__ void moe_input_half(size_t values, const float* input, __half* output) {
    const size_t index = (size_t(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (index >= values) return;   // values = steps * hidden, always divisible by four
    const float4 v = reinterpret_cast<const float4*>(input)[index / 4];
    reinterpret_cast<__half2*>(output)[index / 2] = floats_to_half2_rn_sat(v.x, v.y);
    reinterpret_cast<__half2*>(output)[index / 2 + 1] = floats_to_half2_rn_sat(v.z, v.w);
}

// Each lane transfers eight aligned half values. On Ampere+ this can proceed
// while that lane decodes its weights, without staging activations in registers.
__device__ __forceinline__ void moe_copy8(__half* dst, const __half* src, const __half* fallback) {
#if __CUDA_ARCH__ >= 800
    const unsigned address = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(address), "l"(src ? src : fallback), "r"(src ? 16 : 0) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    uint4 v = {};
    if (src) v = *reinterpret_cast<const uint4*>(src);
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}
// Sixteen bytes to shared memory, the first `bytes` (0 to 16) of them from `src` and the rest zero (a chunk of a window that reaches past the end of
// a matrix); both addresses 16-byte aligned. The copies are committed together by moe_copy_commit.
__device__ __forceinline__ void moe_copy16(void* dst, const void* src, unsigned bytes) {
#if __CUDA_ARCH__ >= 800
    const unsigned address = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(src), "r"(bytes) : "memory");
#else
    uint4 v = {};
    if (bytes == 16) v = *reinterpret_cast<const uint4*>(src);
    else for (unsigned i = 0; i < bytes; ++i) reinterpret_cast<uint8_t*>(&v)[i] = reinterpret_cast<const uint8_t*>(src)[i];
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void moe_copy_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void moe_copy_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

// Sixteen consecutive values from column k0 (a multiple of 16) of row `row`, as weight<kind> decodes them.
__device__ __forceinline__ void moe_values16(const Matrix& m, size_t row, size_t k0, float (&values)[16]) {
    const uint8_t* data = m.data + row * m.row_bytes;
    if (iq_kind(m.kind)) {
        const uint8_t* block = data + (k0 / 256) * iq_block_bytes(m.kind);
        const unsigned ib = unsigned(k0 % 256) / 32, l = unsigned(k0 % 32) / 8;
        float first[8], second[8];
        #define SD_IQ(format) case format: \
            iq_decode8<format>(block, ib, l, first); iq_decode8<format>(block, ib, l + 1, second); break;
        switch (m.kind) { SD_IQ(16) SD_IQ(17) SD_IQ(18) SD_IQ(19) SD_IQ(21) SD_IQ(22) SD_IQ(29) }
        #undef SD_IQ
        for (int i = 0; i < 8; ++i) { values[i] = first[i]; values[8 + i] = second[i]; }
        return;
    }
    #define SD_DECODE(format) case format: \
        for (int i = 0; i < 16; ++i) values[i] = weight<format>(data, k0 + i); break;
    switch (m.kind) {
        SD_FORMATS(SD_DECODE)
        default: for (int i = 0; i < 16; ++i) values[i] = 0;
    }
    #undef SD_DECODE
}

// Sixteen bytes at `p` as four little-endian words, in the widest loads its alignment allows: one 16-byte load (a Q4_K or Q5_K block's
// codes: its rows and blocks are multiples of 16 bytes), four 4-byte or eight 2-byte ones (Q6_K's 210-byte blocks start at every even
// address, every other one at a multiple of 4), bytes at an odd address.
__device__ __forceinline__ void moe_bytes16(const uint8_t* p, uint32_t (&words)[4]) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(p);
    if ((at & 15) == 0) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        words[0] = v.x; words[1] = v.y; words[2] = v.z; words[3] = v.w;
    } else if ((at & 3) == 0) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
        #pragma unroll
        for (int i = 0; i < 4; ++i) words[i] = w[i];
    } else if ((at & 1) == 0) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
        #pragma unroll
        for (int i = 0; i < 4; ++i) words[i] = uint32_t(h[2 * i]) | (uint32_t(h[2 * i + 1]) << 16);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            words[i] = uint32_t(p[4 * i]) | (uint32_t(p[4 * i + 1]) << 8) | (uint32_t(p[4 * i + 2]) << 16) | (uint32_t(p[4 * i + 3]) << 24);
    }
}

// moe_values16 for a format known when compiling (one of moe_cuda_gate_mode's): the IQ formats decode
// their two eight-value groups as iq_decode8 does, IQ4_NL reads its block's scale once and takes the
// sixteen nibbles of one half of the block (k0 is a multiple of 16), the K-quants read their group's
// header once and their code bytes sixteen at a time, and the rest go through weight<Format>. The values
// are the ones moe_values16 forms, without its switch on the kind for every sixteen.
template<int Format>
__device__ __forceinline__ void moe_values16_of(const uint8_t* data, size_t k0, float (&values)[16]) {
    if constexpr (Format == 16 || Format == 17 || Format == 18 || Format == 19 || Format == 21 || Format == 22 || Format == 29) {
        const uint8_t* block = data + (k0 / 256) * iq_block_bytes(Format);
        const unsigned ib = unsigned(k0 % 256) / 32, l = unsigned(k0 % 32) / 8;
        float first[8], second[8];
        iq_decode8<Format>(block, ib, l, first);
        iq_decode8<Format>(block, ib, l + 1, second);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { values[i] = first[i]; values[8 + i] = second[i]; }
    } else if constexpr (Format == 20) {
        // IQ4_NL: 18-byte blocks (2-byte aligned); moe_bytes16 loads 16 code bytes safely across alignment,
        // and gemv_iq4() ^ 0x80808080u maps four nibbles at once branchlessly (0-ULP bit-identical).
        const uint8_t* b = data + (k0 / 32) * 18;
        const float d = half_at(b);
        const unsigned shift = unsigned(k0 % 32) / 16 * 4;
        uint32_t codes[4];
        moe_bytes16(b + 2, codes);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t bytes = gemv_iq4((codes[w] >> shift) & 0x0F0F0F0Fu) ^ 0x80808080u;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                values[4 * w + j] = d * float(int(int8_t((bytes >> (8 * j)) & 0xFFu)));
        }
    } else if constexpr (Format == 23) {
        // IQ4_XS: 136-byte block of eight 32-value groups; branchless 4-byte vectorized gemv_iq4() ^ 0x80808080u (0-ULP).
        const uint8_t* b = data + (k0 / 256) * 136;
        const unsigned group = unsigned(k0 % 256) / 32, shift = unsigned(k0 % 32) / 16 * 4;
        const unsigned head = unsigned(b[2]) | (unsigned(b[3]) << 8);
        const int scale = int(((b[4 + group / 2] >> ((group % 2) * 4)) & 15) | (((head >> (2 * group)) & 3) << 4)) - 32;
        const float step = half_at(b) * scale;
        uint32_t codes[4];
        moe_bytes16(b + 8 + group * 16, codes);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t bytes = gemv_iq4((codes[w] >> shift) & 0x0F0F0F0Fu) ^ 0x80808080u;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                values[4 * w + j] = step * float(int(int8_t((bytes >> (8 * j)) & 0xFFu)));
        }
    } else if constexpr (Format == 8) {
        // Q8_0 (a shared expert's matrices): a 34-byte block of 32 values, its FP16 scale read once for the sixteen, each value
        // half_at(b) * int(byte) as weight<8> forms it.
        const uint8_t* b = data + (k0 / 32) * 34;
        const float d = half_at(b);
        const int8_t* q = reinterpret_cast<const int8_t*>(b + 2) + k0 % 32;
        #pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = d * int(q[i]);
    } else if constexpr (Format == 12 || Format == 13) {
        // Q4_K, Q5_K (Qwen4-35B-A3B's routed experts): the sixteen values lie in one 32-value group, whose scale and minimum are formed
        // once, and their code bytes (Q5_K's fifth bits too) come in one 16-byte load, where weight<Format> read the block's header and
        // a code byte for every value; each value is weight<Format>'s expression, d * scale * code - dmin * minimum.
        const uint8_t* b = data + (k0 / 256) * (Format == 13 ? 176 : 144);
        const unsigned i = unsigned(k0 % 256), group = i / 32, shift = (group % 2) * 4;
        const uint8_t* scales = b + 4;
        const unsigned scale = group < 4 ? scales[group] & 63 : (scales[8 + group - 4] & 15) | ((scales[group - 4] >> 2) & 48);
        const unsigned minimum = group < 4 ? scales[4 + group] & 63 : (scales[8 + group - 4] >> 4) | ((scales[group] >> 2) & 48);
        const float d = half_at(b), dmin = half_at(b + 2);
        uint32_t codes[4], fifth[4] = {};
        moe_bytes16(b + (Format == 13 ? 48 : 16) + (group / 2) * 32 + i % 32, codes);
        if constexpr (Format == 13) moe_bytes16(b + 16 + i % 32, fifth);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            unsigned code = (codes[j / 4] >> (8 * (j % 4) + shift)) & 15;
            if constexpr (Format == 13) code |= ((fifth[j / 4] >> (8 * (j % 4) + group)) & 1) << 4;
            values[j] = d * scale * code - dmin * minimum;
        }
    } else if constexpr (Format == 14) {
        // Q6_K: the sixteen values share their low and high code bytes' shifts and one scale; the bytes come sixteen at a time and the
        // scale and d once, each value weight<14>'s expression, d * scale * (code - 32).
        const uint8_t* b = data + (k0 / 256) * 210;
        const unsigned i = unsigned(k0 % 256), low_shift = (i % 128 / 64) * 4, high_shift = (i / 32 % 4) * 2;
        uint32_t low[4], high[4];
        moe_bytes16(b + (i / 128) * 64 + i % 64, low);
        moe_bytes16(b + 128 + (i / 128) * 32 + i % 32, high);
        const int scale = reinterpret_cast<const int8_t*>(b + 192)[i / 16];
        const float d = half_at(b + 208);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned l = (low[j / 4] >> (8 * (j % 4) + low_shift)) & 15;
            const unsigned h = (high[j / 4] >> (8 * (j % 4) + high_shift)) & 3;
            values[j] = d * scale * (int(l | (h << 4)) - 32);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = weight<Format>(data, k0 + i);
    }
}

// The kernels' decode for a weight format: 42 (Q2_0) its own path, a format with a compiled decode
// (moe_values16_of) itself, any other 0 (moe_values16's switch). Q8_0 and Q5_0 are compiled too: a shared
// expert's three matrices are Q8_0 in a UD-IQ2_XS bundle (and one layer's routed down Q5_0), and moe_values16's
// switch for every sixteen of their weights held a 32,768-token prompt's shared gate/up to 0.90 s on an RTX 5070 Ti.
__host__ __device__ constexpr int moe_cuda_mode(int kind) {
    return kind == 42 || kind == 6 || kind == 8 || kind == 16 || kind == 17 || kind == 18 || kind == 19 || kind == 20 || kind == 21
        || kind == 22 || kind == 23 || kind == 29 ? kind : 0;
}

// The decode a gate or up matrix is compiled for: moe_cuda_mode's, and the K-quants Q4_K, Q5_K and Q6_K that a shared expert's matrices come in
// (the pair of a layer's gate and up may differ: moe_gate_up_mma<gate, up>), whose weights weight<Format> forms as the generic decode does.
__host__ __device__ constexpr int moe_cuda_gate_mode(int kind) {
    return kind == 12 || kind == 13 || kind == 14 ? kind : moe_cuda_mode(kind);
}

// The IQ2 grids a gate/up block stages in LDS (moe_stage_grid16): IQ2_S's 1,024 rows, IQ2_XXS's 256. A grid value is 8, 25 or 43
// (formats::iq_grid), so a row's eight values are eight 2-bit codes in 16 bits: 2 KiB for IQ2_S, where FP16 values took 16 KiB and
// halved the blocks an SM holds.
template<int Mode> constexpr int moe_grid_rows = Mode == 22 ? 1024 : Mode == 16 ? 256 : 0;

__device__ __forceinline__ uint32_t moe_h2_bits(__half2 value) { union { __half2 h; uint32_t u; } pair = {value}; return pair.u; }
__device__ __forceinline__ __half2 moe_bits_h2(uint32_t value) { union { uint32_t u; __half2 h; } pair = {value}; return pair.h; }
__device__ __forceinline__ uint32_t moe_h_bits(float value) { return __half_as_ushort(__float2half_rn(value)); }

// Stage the grid's codes and the pair products; false (in every thread) if a value is not one of the three, and the block decodes as before.
template<int Mode>
__device__ __forceinline__ bool moe_stage_grid16(uint16_t* table, uint32_t* pairs, int* odd) {
    if constexpr (moe_grid_rows<Mode> > 0) {
        if (threadIdx.x == 0) *odd = 0;
        // (the 256 pairs: scale nibble s, two codes; c = 1 + 2s and each of the two values c * g / 8, exact in FP16)
        {
            const unsigned s = threadIdx.x / 16, low = threadIdx.x & 3, high = (threadIdx.x >> 2) & 3;
            const float c = float(1 + 2 * s) * 0.125f, g[4] = {8.0f, 25.0f, 43.0f, 0.0f};
            pairs[threadIdx.x] = moe_h_bits(c * g[low]) | moe_h_bits(c * g[high]) << 16;
        }
        __syncthreads();
        const uint2* grid = reinterpret_cast<const uint2*>(Mode == 22 ? iq_grid2s : iq_grid2xxs);
        for (int r = threadIdx.x; r < moe_grid_rows<Mode>; r += 256) {
            const uint2 bytes = grid[r];
            unsigned codes = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned value = ((j < 4 ? bytes.x : bytes.y) >> (8 * (j % 4))) & 255;
                const unsigned code = value == 8 ? 0 : value == 25 ? 1 : value == 43 ? 2 : 3;
                if (code == 3) *odd = 1;
                codes |= code << (2 * j);
            }
            table[r] = uint16_t(codes);
        }
        __syncthreads();
        return *odd == 0;
    } else {
        return false;
    }
}


// Sixteen IQ2_S or IQ2_XXS values in packed FP16 from the staged codes (as HIP's MoeUnit forms them): a value is d * c * g * sign
// with c = 1 + 2 * the block's scale nibble and g a grid value, so c * g / 8 (at most 31 * 43 / 8) is exact in FP16 and d * (c * g / 8)
// is the one rounding of the exact product, the value iq_decode8's F32 product rounds to; the sign is set on c * g / 8 (positive)
// before that symmetric rounding. Two values' codes and the block's scale nibble select their two products c * g / 8 from the staged
// pairs (k0 a multiple of 16: groups l and l + 1 of one 32-value block, l even, one nibble).
template<int Mode>
__device__ __forceinline__ void moe_grid16(const uint8_t* data, size_t k0, const uint16_t* table, const uint32_t* pairs, uint32_t (&words)[8]) {
    const uint8_t* block = data + (k0 / 256) * iq_block_bytes(Mode);
    const unsigned ib = unsigned(k0 % 256) / 32, l = unsigned(k0 % 32) / 8;
    const uint32_t d = uint32_t(block[0]) | uint32_t(block[1]) << 8;
    const __half2 d2 = moe_bits_h2(d | d << 16);
    unsigned nibble, index[2], signs[2];
    if constexpr (Mode == 22) {
        const unsigned qh = block[66 + ib];
        nibble = (block[74 + ib] >> (4 * (l / 2))) & 15;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            index[h] = block[2 + 4 * ib + l + h] | ((qh << (8 - 2 * (l + h))) & 0x300);
            signs[h] = block[34 + 4 * ib + l + h];
        }
    } else {
        const uint32_t aux = iq_u32(block + 2 + 8 * ib + 4);
        nibble = aux >> 28;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            index[h] = block[2 + 8 * ib + l + h];
            signs[h] = iq_signs((aux >> (7 * (l + h))) & 127);
        }
    }
    const uint32_t* scaled = pairs + 16 * nibble;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned codes = table[index[h]];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t sign = ((signs[h] >> (2 * q)) & 1u) << 15 | ((signs[h] >> (2 * q + 1)) & 1u) << 31;
            words[4 * h + q] = moe_h2_bits(__hmul2(moe_bits_h2(scaled[(codes >> (4 * q)) & 15] | sign), d2));
        }
    }
}

// The fields of a 32-value unit that a thread needs for its sixteen values (groups l0 and l0 + 1 of the unit, l0 even), as the layouts hold them.
// A native block and an SoA unit hold the same bytes in different places, and moe_form16 forms the values from either:
//   q      the codes of the two groups: IQ2_XXS and IQ2_S, a byte a group (the unit's four codes shifted down by 8 l0, and masked to 16 bits);
//          IQ3_XXS and IQ3_S, 16 bits a group (the unit's word of groups 0 and 1, or of 2 and 3);
//   signs  IQ2_XXS and IQ3_XXS, the unit's whole word (seven sign bits a group, the scale in the top nibble); IQ2_S and IQ3_S, a byte a group
//          (the unit's four shifted down by 8 l0, masked to 16 bits);
//   high   IQ2_S and IQ3_S, the unit's high-bits byte; scale: IQ2_S the unit's byte of two nibbles, IQ3_S its nibble; d: the block's scale (FP16).
struct MoeLane16 {
    uint32_t q, signs;
    unsigned high, scale;
    uint32_t d;
};

// Sixteen consecutive values of a lane's fields as packed FP16 pairs, for a format known when compiling (16, 18, 21 or 22). Each value is formed
// as expert_soa_weight<Mode> and weight<Mode> form it, db * g * sign in F32, then rounded to FP16 by __floats2half2_rn: the same FP16 values from
// either layout. The grid rows are read a row at a time (a uint2 or a uint32), where a byte at a time was a load a value. IQ2_S with its grid staged
// (`table`, `pairs`: moe_stage_grid16) forms them as moe_grid16 does, which are the same values (c * g / 8 is exact in FP16, and so is the product
// d * c * g / 8 in F32 that the scalar form rounds once, as the FP16 product does).
template<int Mode>
__device__ __forceinline__ void moe_form16(const MoeLane16& f, unsigned l0, uint32_t (&words)[8], const uint16_t* table, const uint32_t* pairs) {
    static_assert(Mode == 16 || Mode == 18 || Mode == 21 || Mode == 22);
    if constexpr (Mode == 22) {
        if (table) {
            const unsigned nibble = (f.scale >> (4 * (l0 / 2))) & 15;
            const __half2 d2 = moe_bits_h2(f.d | f.d << 16);
            const uint32_t* scaled = pairs + 16 * nibble;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned l = l0 + h;
                const unsigned codes = table[((f.q >> (8 * h)) & 255) | ((f.high << (8 - 2 * l)) & 0x300)];
                const unsigned signs = (f.signs >> (8 * h)) & 255;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t sign = ((signs >> (2 * q)) & 1u) << 15 | ((signs >> (2 * q + 1)) & 1u) << 31;
                    words[4 * h + q] = moe_h2_bits(__hmul2(moe_bits_h2(scaled[(codes >> (4 * q)) & 15] | sign), d2));
                }
            }
            return;
        }
    }
    const float d = __half2float(__ushort_as_half(uint16_t(f.d)));
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned l = l0 + h;
        float db;
        uint8_t g[8];
        unsigned signs;
        if constexpr (Mode == 16) {
            db = d * (0.5f + float(f.signs >> 28)) * 0.25f;
            const uint2 grid = reinterpret_cast<const uint2*>(iq_grid2xxs)[(f.q >> (8 * h)) & 255];
            #pragma unroll
            for (int j = 0; j < 8; ++j) g[j] = uint8_t((j < 4 ? grid.x : grid.y) >> (8 * (j % 4)));
            signs = iq_signs((f.signs >> (7 * l)) & 127);
        } else if constexpr (Mode == 22) {
            db = d * (0.5f + float((f.scale >> (4 * (l / 2))) & 15)) * 0.25f;
            const uint2 grid = reinterpret_cast<const uint2*>(iq_grid2s)[((f.q >> (8 * h)) & 255) | ((f.high << (8 - 2 * l)) & 0x300)];
            #pragma unroll
            for (int j = 0; j < 8; ++j) g[j] = uint8_t((j < 4 ? grid.x : grid.y) >> (8 * (j % 4)));
            signs = (f.signs >> (8 * h)) & 255;
        } else {
            const uint32_t pair = f.q >> (16 * h);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned index = (pair >> (8 * half)) & 255;
                if constexpr (Mode == 21) index |= (f.high << (8 - 2 * l - half)) & 256;
                const uint32_t grid = reinterpret_cast<const uint32_t*>(Mode == 18 ? iq_grid3xxs : iq_grid3s)[index];
                #pragma unroll
                for (int j = 0; j < 4; ++j) g[4 * half + j] = uint8_t(grid >> (8 * j));
            }
            if constexpr (Mode == 18) {
                db = d * (0.5f + float(f.signs >> 28)) * 0.5f;
                signs = iq_signs((f.signs >> (7 * l)) & 127);
            } else {
                db = d * float(1 + 2 * f.scale);
                signs = (f.signs >> (8 * h)) & 255;
            }
        }
        float values[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) values[j] = db * float(g[j]) * (((signs >> j) & 1) ? -1.0f : 1.0f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) words[4 * h + i] = moe_h2_bits(__floats2half2_rn(values[2 * i], values[2 * i + 1]));
    }
}

// Sixteen consecutive values from column k0 (a multiple of 16) of a row in the SoA layout (expert_soa.hpp): the unit's fields are read once
// (expert_soa_fields), where sixteen calls of expert_soa_weight switched on the kind and read them again for every value.
template<int Mode>
__device__ __forceinline__ void moe_soa16(const Matrix& m, size_t row, size_t k0, uint32_t (&words)[8], const uint16_t* table, const uint32_t* pairs) {
    static_assert(Mode == 16 || Mode == 18 || Mode == 21 || Mode == 22);
    const ExpertSoaFields s = expert_soa_fields<Mode>(m, row, k0 / 32);
    const unsigned l0 = unsigned(k0 % 32) / 8;
    MoeLane16 f;
    f.d = s.d; f.high = s.high; f.scale = s.scale;
    if constexpr (Mode == 18 || Mode == 21) f.q = l0 < 2 ? s.q0 : s.q1; else f.q = (s.q0 >> (8 * l0)) & 0xffff;
    if constexpr (Mode == 21 || Mode == 22) f.signs = (s.signs >> (8 * l0)) & 0xffff; else f.signs = s.signs;
    moe_form16<Mode>(f, l0, words, table, pairs);
}

// A 32-bit word at an even address: one load where the address is a multiple of four, and two 16-bit loads where it is not (a block of 66, 82, 98
// or 110 bytes starts at any even address, and the fields in it are at even offsets).
__device__ __forceinline__ uint32_t moe_word_at(const uint8_t* p) {
    if (reinterpret_cast<uintptr_t>(p) & 2)
        return uint32_t(*reinterpret_cast<const uint16_t*>(p)) | uint32_t(*reinterpret_cast<const uint16_t*>(p + 2)) << 16;
    return *reinterpret_cast<const uint32_t*>(p);
}

// Sixteen consecutive values from column k0 (a multiple of 16) of a row in the native layout (`data`: the row's first byte), for 16, 18, 21 or 22:
// the unit's fields are read once, a thread's share of them (see MoeLane16) in the widest loads that the offsets allow (the blocks' fields are at
// even offsets: a 16-bit load or moe_word_at), where iq_decode8 read a byte at a time (iq_u32 four of them) with a row's blocks 660 to 1100 bytes
// from the next row's. The values are moe_form16's.
template<int Mode>
__device__ __forceinline__ void moe_native16_block(const uint8_t* block, size_t k0, uint32_t (&words)[8], const uint16_t* table, const uint32_t* pairs) {
    static_assert(Mode == 16 || Mode == 18 || Mode == 21 || Mode == 22);
    const unsigned ib = unsigned(k0 % 256) / 32, l0 = unsigned(k0 % 32) / 8;
    MoeLane16 f{};
    f.d = *reinterpret_cast<const uint16_t*>(block);
    if constexpr (Mode == 16) {
        f.q = *reinterpret_cast<const uint16_t*>(block + 2 + 8 * ib + l0);
        f.signs = moe_word_at(block + 6 + 8 * ib);
    } else if constexpr (Mode == 22) {
        f.q = *reinterpret_cast<const uint16_t*>(block + 2 + 4 * ib + l0);
        f.signs = *reinterpret_cast<const uint16_t*>(block + 34 + 4 * ib + l0);
        f.high = block[66 + ib];
        f.scale = block[74 + ib];
    } else if constexpr (Mode == 18) {
        f.q = moe_word_at(block + 2 + 8 * ib + 4 * (l0 / 2));
        f.signs = moe_word_at(block + 66 + 4 * ib);
    } else {
        f.q = moe_word_at(block + 2 + 8 * ib + 4 * (l0 / 2));
        f.signs = *reinterpret_cast<const uint16_t*>(block + 74 + 4 * ib + l0);
        f.high = block[66 + ib];
        f.scale = (block[106 + ib / 2] >> (4 * (ib % 2))) & 15;
    }
    moe_form16<Mode>(f, l0, words, table, pairs);
}
// moe_native16_block of the row's block that column k0 is in.
template<int Mode>
__device__ __forceinline__ void moe_native16(const uint8_t* data, size_t k0, uint32_t (&words)[8], const uint16_t* table, const uint32_t* pairs) {
    moe_native16_block<Mode>(data + (k0 / 256) * iq_block_bytes(Mode), k0, words, table, pairs);
}

// A Q2_0 quarter has one scale and four consecutive code bytes. Read it once,
// rather than reloading the scale and a code byte for each scalar weight. The
// two u16 reads are aligned even when an 18-byte block starts at address 2 mod 4.
// Keep the F32 multiply then FP16 rounding contract, including subnormal scales.
// `table`: the block's staged grid codes (moe_stage_grid16) for IQ2_S and IQ2_XXS, or none.
// Unit-level 16-element Marlin-K16 (layout == 3) decoder for CUDA FP16 prefill (moe_store16):
// loads the row's header and 2 coalesced uint4 slices once per 16 values (0-ULP identical to kquant_k16_weight).
template<int Kind>
__device__ __forceinline__ void moe_k16_decode16_kind(const Matrix& m, size_t row, size_t k0, uint32_t (&words)[8]) {
    static_assert(Kind == 12 || Kind == 13 || Kind == 14);
    const size_t units = m.cols / 256u;
    const size_t tile = row / K16_TILE_ROWS;
    const unsigned r = unsigned(row & 15u);
    const size_t u = k0 / 256u;
    const unsigned col_in_u = unsigned(k0 & 255u);
    const uint8_t* tb = m.data + (tile * units + u) * kquant_k16_unit_bytes(Kind);
    if constexpr (Kind == 12 || Kind == 13) {
        const uint4 head = *reinterpret_cast<const uint4*>(tb + size_t(r) * 16u);
        const unsigned grp = col_in_u >> 5;
        const unsigned pair = grp >> 1;
        const unsigned odd = grp & 1u;
        const unsigned shift = 4u * odd;
        const unsigned half16 = (col_in_u >> 4) & 1u;
        uint32_t scales, mins;
        gemv_pair_scale_min(int(pair), head.y, head.z, head.w, scales, mins);
        const float ds = gemv_half(head.x) * float(odd ? (scales >> 8) : (scales & 255u));
        const float dm = gemv_half(head.x >> 16) * float(odd ? (mins >> 8) : (mins & 255u));
        constexpr size_t qs_off = (Kind == 13) ? 768u : 256u;
        const uint8_t* qsl = tb + qs_off + size_t(pair) * 512u;
        const uint4 qa = *reinterpret_cast<const uint4*>(qsl + size_t(r) * 16u);
        const uint4 qb = *reinterpret_cast<const uint4*>(qsl + size_t(16u + r) * 16u);
        const uint32_t qw[4] = {half16 ? qa.y : qa.x, half16 ? qa.w : qa.z, half16 ? qb.y : qb.x, half16 ? qb.w : qb.z};
        uint32_t hw[4] = {0u, 0u, 0u, 0u};
        if constexpr (Kind == 13) {
            const uint4 ha = *reinterpret_cast<const uint4*>(tb + 256u + size_t(r) * 16u);
            const uint4 hb = *reinterpret_cast<const uint4*>(tb + 256u + size_t(16u + r) * 16u);
            hw[0] = half16 ? ha.y : ha.x; hw[1] = half16 ? ha.w : ha.z;
            hw[2] = half16 ? hb.y : hb.x; hw[3] = half16 ? hb.w : hb.z;
        }
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t cw = qw[w], hword = hw[w];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int b0 = 2 * p, b1 = 2 * p + 1;
                unsigned c0 = (cw >> (8 * b0 + int(shift))) & 15u;
                unsigned c1 = (cw >> (8 * b1 + int(shift))) & 15u;
                if constexpr (Kind == 13) {
                    c0 |= ((hword >> (8 * b0 + int(grp))) & 1u) << 4;
                    c1 |= ((hword >> (8 * b1 + int(grp))) & 1u) << 4;
                }
                union { __half2 h; uint32_t u; } pr = {__floats2half2_rn(ds * float(c0) - dm, ds * float(c1) - dm)};
                words[2 * w + p] = pr.u;
            }
        }
    } else {
        const unsigned H = col_in_u >> 7;
        const unsigned rem = col_in_u & 127u;
        const unsigned k = rem >> 5;
        const unsigned qtr = k & 1u;
        const unsigned lsh = 4u * (k >> 1);
        const unsigned hsh = 2u * k;
        const unsigned half16 = (rem >> 4) & 1u;
        const float d = gemv_half(*reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(r) * 2u));
        const int sc = int(reinterpret_cast<const int8_t*>(tb + 3072u + size_t(H * 16u + r) * 8u)[rem >> 4]);
        const float ds = d * float(sc);
        const uint8_t* lsl = tb + size_t(H * 2u + qtr) * 512u;
        const uint8_t* hsl = tb + 2048u + size_t(H) * 512u;
        const uint4 la = *reinterpret_cast<const uint4*>(lsl + size_t(r) * 16u);
        const uint4 lb = *reinterpret_cast<const uint4*>(lsl + size_t(16u + r) * 16u);
        const uint4 ha = *reinterpret_cast<const uint4*>(hsl + size_t(r) * 16u);
        const uint4 hb = *reinterpret_cast<const uint4*>(hsl + size_t(16u + r) * 16u);
        const uint32_t lw[4] = {half16 ? la.y : la.x, half16 ? la.w : la.z, half16 ? lb.y : lb.x, half16 ? lb.w : lb.z};
        const uint32_t hw[4] = {half16 ? ha.y : ha.x, half16 ? ha.w : ha.z, half16 ? hb.y : hb.x, half16 ? hb.w : hb.z};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t lword = lw[w], hword = hw[w];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int b0 = 2 * p, b1 = 2 * p + 1;
                const int q0 = int(((lword >> (8 * b0 + int(lsh))) & 15u) | (((hword >> (8 * b0 + int(hsh))) & 3u) << 4)) - 32;
                const int q1 = int(((lword >> (8 * b1 + int(lsh))) & 15u) | (((hword >> (8 * b1 + int(hsh))) & 3u) << 4)) - 32;
                union { __half2 h; uint32_t u; } pr = {__floats2half2_rn(ds * float(q0), ds * float(q1))};
                words[2 * w + p] = pr.u;
            }
        }
    }
}

template<int Mode, bool allow_soa = false>
__device__ __forceinline__ void moe_store16(const Matrix& m, size_t row, size_t k0, __half* out, const uint16_t* table = nullptr,
                                            const uint32_t* pairs = nullptr) {
    uint32_t words[8];
    if constexpr (allow_soa) {
        if (m.layout == MATRIX_LAYOUT_LATTICE_SOA) {
            if constexpr (Mode == 16 || Mode == 18 || Mode == 21 || Mode == 22) {
                moe_soa16<Mode>(m, row, k0, words, table, pairs);
            } else {
                float values[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) values[i] = expert_soa_weight(m, row, k0 + i);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    union { __half2 h; uint32_t u; } pair = {__floats2half2_rn(values[2 * i], values[2 * i + 1])};
                    words[i] = pair.u;
                }
            }
            reinterpret_cast<uint4*>(out)[0] = make_uint4(words[0], words[1], words[2], words[3]);
            reinterpret_cast<uint4*>(out)[1] = make_uint4(words[4], words[5], words[6], words[7]);
            return;
        }
        if (m.layout == MATRIX_LAYOUT_KQUANT_K16) {
            if constexpr (Mode == 12 || Mode == 13 || Mode == 14) {
                moe_k16_decode16_kind<Mode>(m, row, k0, words);
            } else {
                if (m.kind == 12) moe_k16_decode16_kind<12>(m, row, k0, words);
                else if (m.kind == 13) moe_k16_decode16_kind<13>(m, row, k0, words);
                else if (m.kind == 14) moe_k16_decode16_kind<14>(m, row, k0, words);
                else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) words[i] = 0u;
                }
            }
            reinterpret_cast<uint4*>(out)[0] = make_uint4(words[0], words[1], words[2], words[3]);
            reinterpret_cast<uint4*>(out)[1] = make_uint4(words[4], words[5], words[6], words[7]);
            return;
        }
    }
    if constexpr (allow_soa && (Mode == 18 || Mode == 21 || Mode == 22)) {
        // (the gate and up banks of the prompt batches: the native layout's unit read once, not a byte at a time)
        moe_native16<Mode>(m.data + row * m.row_bytes, k0, words, table, pairs);
        reinterpret_cast<uint4*>(out)[0] = make_uint4(words[0], words[1], words[2], words[3]);
        reinterpret_cast<uint4*>(out)[1] = make_uint4(words[4], words[5], words[6], words[7]);
        return;
    }
    if constexpr (moe_grid_rows<Mode> > 0) {
        if (table) {
            moe_grid16<Mode>(m.data + row * m.row_bytes, k0, table, pairs, words);
            reinterpret_cast<uint4*>(out)[0] = make_uint4(words[0], words[1], words[2], words[3]);
            reinterpret_cast<uint4*>(out)[1] = make_uint4(words[4], words[5], words[6], words[7]);
            return;
        }
    }
    if constexpr (Mode == 42) {
        const uint8_t* block = m.data + row * m.row_bytes + (k0 / 64) * 18;
        const auto* codes = reinterpret_cast<const uint16_t*>(block + 2 + (k0 % 64) / 4);
        const uint32_t packed = uint32_t(codes[0]) | (uint32_t(codes[1]) << 16);
        const float scale = half_at(block);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = scale * float(int((packed >> (4 * i)) & 3) - 1);
            const float b = scale * float(int((packed >> (4 * i + 2)) & 3) - 1);
            union { __half2 h; uint32_t u; } pair = {__floats2half2_rn(a, b)};
            words[i] = pair.u;
        }
    } else {
        float values[16];
        if constexpr (Mode == 0) moe_values16(m, row, k0, values);
        else moe_values16_of<Mode>(m.data + row * m.row_bytes, k0, values);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            union { __half2 h; uint32_t u; } pair = {__floats2half2_rn(values[2 * i], values[2 * i + 1])};
            words[i] = pair.u;
        }
    }
    // Four adjacent half pairs per store. Scalar stores from the four lanes
    // decoding a row otherwise contend for the same banks across rows.
    reinterpret_cast<uint4*>(out)[0] = make_uint4(words[0], words[1], words[2], words[3]);
    reinterpret_cast<uint4*>(out)[1] = make_uint4(words[4], words[5], words[6], words[7]);
}

// Tests (sd_test_expert_expand): a matrix to FP16 as the prompt batches' expert GEMMs decode it, sixteen values a thread.
template<int Mode>
__global__ void moe_test_expand(Matrix m, __half* out) {
    const size_t units = m.rows * (m.cols / 16);
    for (size_t unit = size_t(blockIdx.x) * blockDim.x + threadIdx.x; unit < units; unit += size_t(gridDim.x) * blockDim.x) {
        const size_t row = unit / (m.cols / 16), k0 = unit % (m.cols / 16) * 16;
        moe_store16<Mode>(m, row, k0, out + row * m.cols + k0);
    }
}

// One block: 32 (Q2) or 64 (generic) routed rows x 64 gate/up product columns. Mode: moe_cuda_gate_mode of
// gate's format, UpMode of up's (the same unless a shared expert's two differ; 0: the decode that switches on the kind).
// Stage: the native layout's super-blocks are staged in shared memory (see Staging below); a launch that has no group in the native layout
// takes the kernel without it, which holds fewer registers and a smaller block (the engine's resident_moe.hpp picks it).
// Q: the Qwen model (core.hpp): a routed row's token is route / top_k (a shared row's route - steps * top_k), K runs over its hidden
// width, a grouped row's product is ffn halves.
template<class Q, int Mode, int UpMode = Mode, bool allow_soa = false, bool Stage = false>
__global__ void __launch_bounds__(256) moe_gate_up_mma(const MoeGroup* groups, const MoeTile* tiles,
                                                       const int32_t* positions, size_t steps,
                                                       const __half* input, __half* product, const unsigned* tile_count = nullptr) {
    using namespace nvcuda;
    if (tile_count && blockIdx.y >= *tile_count) return;   // (a launch over the most tiles there can be, the device having built the list)
    constexpr bool Q2 = Mode == 42;
    constexpr int M = Q2 ? moe_cuda_m : moe_block_m, LOAD_K = Q2 ? 64 : 32;
    constexpr int K = Q2 ? moe_cuda_k : 32, L = K + 8, WARPS_N = Q2 ? 4 : 2, FRAGMENTS_N = 4 / WARPS_N;
    const MoeTile base = tiles[blockIdx.y];
    const MoeTile tile = {base.group, base.first + blockIdx.z * M};
    const MoeGroup& group = groups[tile.group];
    const size_t first = group.first, count = group.count;
    if (tile.first >= count) return;
    const int t = threadIdx.x, warp = t / 32, wm = warp / WARPS_N, wn = warp % WARPS_N;
    const size_t j0 = size_t(blockIdx.x) * 64;
    // (IQ2_S and IQ2_XXS: the grid's codes and the pair products, read by every row this block decodes in the K steps, and so beside
    // their activations and weights, under the output that is written after them: 18.4 KB a block, five to an SM's 100 KB. After w,
    // so that x and w keep the 32-byte alignment of every format's wide copies and fragment loads)
    // (IQ2_S, IQ3_XXS and IQ3_S in the native layout: the block's 128 weight rows' super-blocks of 256 columns, copied whole into `native` by 16-byte
    // cp.async over each row's window, aligned down to 16 bytes, so that a warp's sixteen rows are not sixteen cache lines a field; a slot is the
    // window's chunks, padded to an odd number of 16 bytes so that rows a slot apart fall in eight banks, not one. 29.7 KB of shared memory in all
    // for IQ3_XXS, 32.8 KB IQ2_S and 33.8 KB IQ3_S)
    constexpr bool Staging = Stage && allow_soa && UpMode == Mode && (Mode == 18 || Mode == 21 || Mode == 22);
    constexpr int NB = int(iq_block_bytes(Mode)), CHUNKS = (NB + 14 + 15) / 16, SLOT = (CHUNKS % 2 ? CHUNKS : CHUNKS + 1) * 16;
    __shared__ SD_ALIGN(32) union {
        struct { __half x[M * L]; __half w[128 * L]; uint8_t native[Staging ? 128 * SLOT : 16];
                 uint16_t grid[moe_grid_rows<Mode> > 0 ? moe_grid_rows<Mode> : 1];
                 uint32_t pairs[moe_grid_rows<Mode> > 0 ? 256 : 1]; } in;
        float out[M * 68];
    } lds;
    __shared__ int odd;
    const bool staged = moe_stage_grid16<Mode>(lds.in.grid, lds.in.pairs, &odd);
    // (a block stages only banks in the native layout whose rows start at 16-byte multiples: the windows then never start before a matrix)
    bool natstage = false;
    if constexpr (Staging)
        natstage = group.weights[0].layout == 0 && group.weights[1].layout == 0 &&
                   ((reinterpret_cast<uintptr_t>(group.weights[0].data) | reinterpret_cast<uintptr_t>(group.weights[1].data)) & 15) == 0;
    const int arow = t / (LOAD_K / 8), acol = (t % (LOAD_K / 8)) * 8;
    const int brow = t / (LOAD_K / 16), bunit = t % (LOAD_K / 16);
    const __half* source = nullptr;
    if (tile.first + arow < count) {
        const size_t route = size_t(positions[first + tile.first + arow]);
        const size_t token = route < steps * Q::top_k ? route / Q::top_k : route - steps * Q::top_k;
        source = input + token * Q::hidden + acol;
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> gate[FRAGMENTS_N], up[FRAGMENTS_N];
    for (int n = 0; n < FRAGMENTS_N; ++n) { wmma::fill_fragment(gate[n], 0.0f); wmma::fill_fragment(up[n], 0.0f); }
    // A warp whose sixteen rows are all past the group's routes decodes its share and keeps the barriers, but has no product to form:
    // in the layer-ordered prefill a tile holds 10 to 20 of an expert's routes, so two or three of its four row groups are empty.
    const bool rows = tile.first + size_t(wm) * 16 < count;
    for (size_t k = 0; k < Q::hidden; k += K) {
        if constexpr (Staging) {
            if (natstage && k % 256 == 0) {
                // (the last step of the super-block before ended with a barrier: nothing reads the slots now)
                const size_t blk = k / 256;
                for (int i = t; i < 128 * CHUNKS; i += 256) {
                    const int srow = i / CHUNKS, c = i % CHUNKS;
                    const Matrix& wmat = group.weights[srow / 64];
                    const uint8_t* at = wmat.data + (j0 + srow % 64) * wmat.row_bytes + blk * NB;
                    const uint8_t* window = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(at) & ~uintptr_t(15)) + 16 * c;
                    const ptrdiff_t left = wmat.data + wmat.rows * wmat.row_bytes - window;
                    const unsigned bytes = left <= 0 ? 0u : left >= 16 ? 16u : unsigned(left);
                    moe_copy16(&lds.in.native[srow * SLOT + 16 * c], bytes ? window : wmat.data, bytes);
                }
                moe_copy_commit();
                moe_copy_wait();
                __syncthreads();
            }
        }
        #pragma unroll
        for (int chunk = 0; chunk < K; chunk += LOAD_K) {
            moe_copy8(&lds.in.x[arow * L + chunk + acol], source ? source + k + chunk : nullptr, input);
            #pragma unroll
            for (int row = brow; row < 128; row += 256 / (LOAD_K / 16)) {
                if constexpr (Staging) {
                    if (natstage) {
                        // (decoded from the staged super-block: the row's window starts at its slot, the block `off` bytes in)
                        const Matrix& wmat = group.weights[row / 64];
                        const uint8_t* at = wmat.data + (j0 + row % 64) * wmat.row_bytes + (k / 256) * NB;
                        uint32_t words[8];
                        moe_native16_block<Mode>(&lds.in.native[row * SLOT + (reinterpret_cast<uintptr_t>(at) & 15)], k + chunk + bunit * 16, words,
                                                 staged ? lds.in.grid : nullptr, lds.in.pairs);
                        __half* out = &lds.in.w[row * L + chunk + bunit * 16];
                        reinterpret_cast<uint4*>(out)[0] = make_uint4(words[0], words[1], words[2], words[3]);
                        reinterpret_cast<uint4*>(out)[1] = make_uint4(words[4], words[5], words[6], words[7]);
                        continue;
                    }
                }
                // (a warp's rows are all gate's or all up's: 64 rows a half of the block's 128)
                if (UpMode == Mode || row < 64)
                    moe_store16<Mode, allow_soa>(group.weights[row / 64], j0 + row % 64, k + chunk + bunit * 16,
                                    &lds.in.w[row * L + chunk + bunit * 16], staged ? lds.in.grid : nullptr, lds.in.pairs);
                else
                    moe_store16<UpMode, allow_soa>(group.weights[1], j0 + row - 64, k + chunk + bunit * 16, &lds.in.w[row * L + chunk + bunit * 16]);
            }
        }
        moe_copy_wait();
        __syncthreads();
        if (rows) {
        #pragma unroll
        for (int panel = 0; panel < K; panel += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> x;
            wmma::load_matrix_sync(x, &lds.in.x[wm * 16 * L + panel], L);
            #pragma unroll
            for (int n = 0; n < FRAGMENTS_N; ++n) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bg, bu;
                wmma::load_matrix_sync(bg, &lds.in.w[((wn * FRAGMENTS_N + n) * 16) * L + panel], L);
                wmma::load_matrix_sync(bu, &lds.in.w[(64 + (wn * FRAGMENTS_N + n) * 16) * L + panel], L);
                wmma::mma_sync(gate[n], x, bg, gate[n]);
                wmma::mma_sync(up[n], x, bu, up[n]);
            }
        }
        }
        __syncthreads();
    }
    // Same-type accumulator fragments map elements identically: form SiLU(gate)*up in place.
    #pragma unroll
    for (int n = 0; n < FRAGMENTS_N; ++n) {
        for (int i = 0; i < gate[n].num_elements; ++i) {
            const float g = gate[n].x[i];
            gate[n].x[i] = g * hc_sigmoid(g) * up[n].x[i];
        }
        wmma::store_matrix_sync(&lds.out[wm * 16 * 68 + (wn * FRAGMENTS_N + n) * 16], gate[n], 68, wmma::mem_row_major);
    }
    __syncthreads();
    for (int index = t; index < M * 64; index += 256) {
        const size_t row = tile.first + index / 64;
        if (row < count) product[(first + row) * Q::ffn + j0 + index % 64] = float_to_half_sat(lds.out[(index / 64) * 68 + index % 64]);
    }
}

// One block: 32 (Q2) or 64 (generic) product rows x 128 columns; scatter to routes. Mode: moe_cuda_mode
// of down's format. Q: the Qwen model (a product row of ffn halves, an output row of hidden floats).
template<class Q, int Mode>
__global__ void __launch_bounds__(256) moe_down_mma(const MoeGroup* groups, const MoeTile* tiles,
                                                    const int32_t* positions, const __half* product, float* outputs,
                                                    const unsigned* tile_count = nullptr) {
    using namespace nvcuda;
    if (tile_count && blockIdx.y >= *tile_count) return;
    constexpr bool Q2 = Mode == 42;
    constexpr int M = Q2 ? moe_cuda_m : moe_block_m, LOAD_K = Q2 ? 64 : 32;
    constexpr int K = Q2 ? moe_cuda_k : 32, L = K + 8, WARPS_N = Q2 ? 4 : 2, FRAGMENTS_N = 8 / WARPS_N;
    const MoeTile base = tiles[blockIdx.y];
    const MoeTile tile = {base.group, base.first + blockIdx.z * M};
    const MoeGroup& group = groups[tile.group];
    const size_t first = group.first, count = group.count;
    if (tile.first >= count) return;
    const Matrix down = group.weights[2];
    const int t = threadIdx.x, warp = t / 32, wm = warp / WARPS_N, wn = warp % WARPS_N;
    const size_t n0 = size_t(blockIdx.x) * 128;
    __shared__ SD_ALIGN(32) union {
        struct { __half x[M * L]; __half w[128 * L]; } in;
        float out[M * 132];
    } lds;
    const int arow = t / (LOAD_K / 8), acol = (t % (LOAD_K / 8)) * 8;
    const int brow = t / (LOAD_K / 16), bunit = t % (LOAD_K / 16);
    const __half* source = tile.first + arow < count ? product + (first + tile.first + arow) * Q::ffn + acol : nullptr;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sum[FRAGMENTS_N];
    for (int n = 0; n < FRAGMENTS_N; ++n) wmma::fill_fragment(sum[n], 0.0f);
    // (as in moe_gate_up_mma: a warp of rows past the group's routes forms no product)
    const bool rows = tile.first + size_t(wm) * 16 < count;
    for (size_t k = 0; k < Q::ffn; k += K) {
        #pragma unroll
        for (int chunk = 0; chunk < K; chunk += LOAD_K) {
            moe_copy8(&lds.in.x[arow * L + chunk + acol], source ? source + k + chunk : nullptr, product);
            #pragma unroll
            for (int row = brow; row < 128; row += 256 / (LOAD_K / 16))
                moe_store16<Mode, true>(down, n0 + row, k + chunk + bunit * 16, &lds.in.w[row * L + chunk + bunit * 16]);
        }
        moe_copy_wait();
        __syncthreads();
        if (rows) {
        #pragma unroll
        for (int panel = 0; panel < K; panel += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> x;
            wmma::load_matrix_sync(x, &lds.in.x[wm * 16 * L + panel], L);
            #pragma unroll
            for (int n = 0; n < FRAGMENTS_N; ++n) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> w;
                wmma::load_matrix_sync(w, &lds.in.w[((wn * FRAGMENTS_N + n) * 16) * L + panel], L);
                wmma::mma_sync(sum[n], x, w, sum[n]);
            }
        }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < FRAGMENTS_N; ++n)
        wmma::store_matrix_sync(&lds.out[wm * 16 * 132 + (wn * FRAGMENTS_N + n) * 16], sum[n], 132, wmma::mem_row_major);
    __syncthreads();
    for (int index = t; index < M * 128; index += 256) {
        const size_t row = tile.first + index / 128;
        if (row < count) outputs[size_t(positions[first + row]) * Q::hidden + n0 + index % 128] = lds.out[(index / 128) * 132 + index % 128];
    }
}

// The gate/up and down GEMMs of moe_gate_up_mma and moe_down_mma (not Q2's 32-row blocks, nor the gate/up that stages the native layout's
// super-blocks) in two stages: a K step's activations come in by cp.async and its weights are decoded into the other half of shared memory
// while the step before is multiplied, one barrier a step where there were two and the decode beside the products where it waited for them.
// The products by mma.sync m16n8k16 on fragments ldmatrix reads, FP16 operands and F32 sums: the panels of 16 in the same ascending order as
// the wmma kernels' (whose 16 x 16 x 16 step is two of these), so the same sums. From sm_80 (cp.async; the resident launch takes these where
// the device has mma_f16, STRAYDOG_MOE_PIPE=0 keeps the wmma kernels).
__device__ __forceinline__ void moe_ldsm4(uint32_t (&r)[4], const __half* p) {
#if __CUDA_ARCH__ >= 800
    const unsigned at = unsigned(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
#endif
}
__device__ __forceinline__ void moe_hmma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// One block: 64 routed rows x 64 gate/up product columns, as moe_gate_up_mma's generic geometry (K steps of 32). A warp takes 16 rows and
// 32 columns of gate and of up: four m16n8 tiles of each.
template<class Q, int Mode, int UpMode = Mode, bool allow_soa = false>
__global__ void __launch_bounds__(256) moe_gate_up_pipe(const MoeGroup* groups, const MoeTile* tiles, const int32_t* positions, size_t steps,
                                                        const __half* input, __half* product, const unsigned* tile_count = nullptr) {
#if __CUDA_ARCH__ >= 800
    if (tile_count && blockIdx.y >= *tile_count) return;
    constexpr int M = moe_block_m, K = 32, L = K + 8;
    const MoeTile tile = tiles[blockIdx.y];
    const MoeGroup& group = groups[tile.group];
    const size_t first = group.first, count = group.count;
    if (tile.first >= count) return;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, wm = warp / 2, wn = warp % 2, gid = lane / 4, tig = lane % 4;
    const size_t j0 = size_t(blockIdx.x) * 64;
    __shared__ SD_ALIGN(32) union {
        struct { __half x[2][M * L]; __half w[2][128 * L];
                 uint16_t grid[moe_grid_rows<Mode> > 0 ? moe_grid_rows<Mode> : 1];
                 uint32_t pairs[moe_grid_rows<Mode> > 0 ? 256 : 1]; } in;
        float out[M * 68];
    } lds;
    __shared__ int odd;
    const bool staged = moe_stage_grid16<Mode>(lds.in.grid, lds.in.pairs, &odd);
    const int arow = t / 4, acol = (t % 4) * 8, brow = t / 2, bunit = t % 2;
    const __half* source = nullptr;
    if (tile.first + arow < count) {
        const size_t route = size_t(positions[first + tile.first + arow]);
        const size_t token = route < steps * Q::top_k ? route / Q::top_k : route - steps * Q::top_k;
        source = input + token * Q::hidden + acol;
    }
    auto copy = [&](size_t k, int b) { moe_copy8(&lds.in.x[b][arow * L + acol], source ? source + k : nullptr, input); };
    auto decode = [&](size_t k, int b) {
        // (a warp's rows are all gate's or all up's: 64 rows a half of the block's 128)
        __half* out = &lds.in.w[b][brow * L + bunit * 16];
        if (UpMode == Mode || brow < 64)
            moe_store16<Mode, allow_soa>(group.weights[brow / 64], j0 + brow % 64, k + bunit * 16, out, staged ? lds.in.grid : nullptr, lds.in.pairs);
        else
            moe_store16<UpMode, allow_soa>(group.weights[1], j0 + brow - 64, k + bunit * 16, out);
    };
    float gate[4][4] = {}, up[4][4] = {};
    // (as in moe_gate_up_mma: a warp of rows past the group's routes forms no product)
    const bool rows = tile.first + size_t(wm) * 16 < count;
    copy(0, 0);
    decode(0, 0);
    moe_copy_wait();
    __syncthreads();
    for (size_t k = 0; k < Q::hidden; k += K) {
        const int b = int(k / K) & 1;
        const bool next = k + K < Q::hidden;
        if (next) copy(k + K, b ^ 1);
        if (rows) {
            #pragma unroll
            for (int panel = 0; panel < K; panel += 16) {
                uint32_t a[4];
                moe_ldsm4(a, &lds.in.x[b][(wm * 16 + lane % 16) * L + panel + (lane / 16) * 8]);
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int n = wn * 32 + pair * 16 + (lane / 16) * 8 + lane % 8, kk = panel + ((lane / 8) % 2) * 8;
                    uint32_t g[4], u[4];
                    moe_ldsm4(g, &lds.in.w[b][n * L + kk]);
                    moe_ldsm4(u, &lds.in.w[b][(64 + n) * L + kk]);
                    moe_hmma(gate[2 * pair], a, g[0], g[1]);
                    moe_hmma(gate[2 * pair + 1], a, g[2], g[3]);
                    moe_hmma(up[2 * pair], a, u[0], u[1]);
                    moe_hmma(up[2 * pair + 1], a, u[2], u[3]);
                }
            }
        }
        if (next) decode(k + K, b ^ 1);
        moe_copy_wait();
        __syncthreads();   // (the next step's half is whole; this step's half is no longer read, and the step after decodes into it)
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = gate[nt][i];
            lds.out[(wm * 16 + gid + 8 * (i >> 1)) * 68 + wn * 32 + nt * 8 + 2 * tig + (i & 1)] = g * hc_sigmoid(g) * up[nt][i];
        }
    __syncthreads();
    for (int index = t; index < M * 64; index += 256) {
        const size_t row = tile.first + index / 64;
        if (row < count) product[(first + row) * Q::ffn + j0 + index % 64] = float_to_half_sat(lds.out[(index / 64) * 68 + index % 64]);
    }
#endif
}

// One block: 64 product rows x 128 down columns, scattered to the routes, as moe_down_mma's generic geometry. A warp takes 16 rows and 64
// columns: eight m16n8 tiles.
template<class Q, int Mode>
__global__ void __launch_bounds__(256) moe_down_pipe(const MoeGroup* groups, const MoeTile* tiles, const int32_t* positions, const __half* product,
                                                     float* outputs, const unsigned* tile_count = nullptr) {
#if __CUDA_ARCH__ >= 800
    if (tile_count && blockIdx.y >= *tile_count) return;
    constexpr int M = moe_block_m, K = 32, L = K + 8;
    const MoeTile tile = tiles[blockIdx.y];
    const MoeGroup& group = groups[tile.group];
    const size_t first = group.first, count = group.count;
    if (tile.first >= count) return;
    const Matrix down = group.weights[2];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, wm = warp / 2, wn = warp % 2, gid = lane / 4, tig = lane % 4;
    const size_t n0 = size_t(blockIdx.x) * 128;
    __shared__ SD_ALIGN(32) union {
        struct { __half x[2][M * L]; __half w[2][128 * L]; } in;
        float out[M * 132];
    } lds;
    const int arow = t / 4, acol = (t % 4) * 8, brow = t / 2, bunit = t % 2;
    const __half* source = tile.first + arow < count ? product + (first + tile.first + arow) * Q::ffn + acol : nullptr;
    auto copy = [&](size_t k, int b) { moe_copy8(&lds.in.x[b][arow * L + acol], source ? source + k : nullptr, product); };
    auto decode = [&](size_t k, int b) { moe_store16<Mode, true>(down, n0 + brow, k + bunit * 16, &lds.in.w[b][brow * L + bunit * 16]); };
    float sum[8][4] = {};
    const bool rows = tile.first + size_t(wm) * 16 < count;
    copy(0, 0);
    decode(0, 0);
    moe_copy_wait();
    __syncthreads();
    for (size_t k = 0; k < Q::ffn; k += K) {
        const int b = int(k / K) & 1;
        const bool next = k + K < Q::ffn;
        if (next) copy(k + K, b ^ 1);
        if (rows) {
            #pragma unroll
            for (int panel = 0; panel < K; panel += 16) {
                uint32_t a[4];
                moe_ldsm4(a, &lds.in.x[b][(wm * 16 + lane % 16) * L + panel + (lane / 16) * 8]);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int n = wn * 64 + pair * 16 + (lane / 16) * 8 + lane % 8, kk = panel + ((lane / 8) % 2) * 8;
                    uint32_t w[4];
                    moe_ldsm4(w, &lds.in.w[b][n * L + kk]);
                    moe_hmma(sum[2 * pair], a, w[0], w[1]);
                    moe_hmma(sum[2 * pair + 1], a, w[2], w[3]);
                }
            }
        }
        if (next) decode(k + K, b ^ 1);
        moe_copy_wait();
        __syncthreads();
    }
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            lds.out[(wm * 16 + gid + 8 * (i >> 1)) * 132 + wn * 64 + nt * 8 + 2 * tig + (i & 1)] = sum[nt][i];
    __syncthreads();
    for (int index = t; index < M * 128; index += 256) {
        const size_t row = tile.first + index / 128;
        if (row < count) outputs[size_t(positions[first + row]) * Q::hidden + n0 + index % 128] = lds.out[(index / 128) * 132 + index % 128];
    }
#endif
}
