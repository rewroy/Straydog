#pragma once
// Marlin-K16 16-row SoA layout for K-quants Q4_K (12), Q5_K (13), and Q6_K (14).
// Shared across all GPU translation units (kernels.cpp, gemv_a.cu, gemv_b.cu, gemv_wmma.cu, moe.cu, muse_glimmer.cu).
//
// Properties:
// - 0 bytes extra VRAM (16 * block_bytes per 16-row x 256-col tile-unit):
//     Q4_K (12): 16 * 144 = 2,304 B (18 x 128 B)
//     Q5_K (13): 16 * 176 = 2,816 B (22 x 128 B)
//     Q6_K (14): 16 * 210 = 3,360 B (210 x 16 B, eliminates 2B misalignment & all realign shifts)
// - K16-Interleaved 32-byte bijection across lane = half * 16 + r (half in {0,1}, r in 0..15):
//     Source 32B as 8 uint32 words w[0..7]:
//       half = 0 (lane = r     ): uint4 { w[0], w[4], w[1], w[5] }  // bytes 0..3, 16..19, 4..7, 20..23
//       half = 1 (lane = 16 + r): uint4 { w[2], w[6], w[3], w[7] }  // bytes 8..11, 24..27, 12..15, 28..31
// - Exact 16-row slice invariance: any 16-row-aligned slice (row_offset % 16 == 0, rows % 16 == 0)
//   at base + row_offset * row_bytes is itself a valid Marlin-K16 matrix.
// - Separate Matrix::layout = MATRIX_LAYOUT_KQUANT_K16 (3) so existing lattice IQ SoA (1) and
//   DFlash2 Q8_0 16-row SoA (2) never collide.

namespace sdgpu {

enum MatrixLayout : uint32_t {
    MATRIX_LAYOUT_NATIVE      = 0u,
    MATRIX_LAYOUT_LATTICE_SOA = 1u,
    MATRIX_LAYOUT_Q8_SOA16    = 2u,
    MATRIX_LAYOUT_KQUANT_K16  = 3u,
};

constexpr size_t K16_TILE_ROWS      = 16;
constexpr size_t Q4K_K16_UNIT_BYTES = 16 * 144; // 2,304 B
constexpr size_t Q5K_K16_UNIT_BYTES = 16 * 176; // 2,816 B
constexpr size_t Q6K_K16_UNIT_BYTES = 16 * 210; // 3,360 B

__host__ __device__ constexpr bool kquant_k16_kind(int kind) {
    return kind == 12 || kind == 13 || kind == 14;
}

__host__ __device__ constexpr size_t kquant_k16_block_bytes(int kind) {
    return kind == 12 ? 144u : (kind == 13 ? 176u : 210u);
}

__host__ __device__ constexpr size_t kquant_k16_unit_bytes(int kind) {
    return K16_TILE_ROWS * kquant_k16_block_bytes(kind);
}

// MoE K-quant Marlin-K16 eligibility: strictly limited to role/kind pairs covered across all V bands.
//   role < 2 (gate/up): Q4_K (12) and Q5_K (13) only
//   role == 2 (down)  : Q5_K (13) and Q6_K (14) only
inline bool expert_kquant_k16_eligible(int kind, size_t role, size_t rows, size_t cols) {
    const bool ok_kind = (role < 2) ? (kind == 12 || kind == 13) : (role == 2 && (kind == 13 || kind == 14));
    return ok_kind && rows >= K16_TILE_ROWS && (rows % K16_TILE_ROWS) == 0 && cols >= 256 && (cols % 256) == 0;
}

inline bool dense_kquant_k16_eligible(int kind, size_t rows, size_t cols) {
    return kquant_k16_kind(kind) && rows >= K16_TILE_ROWS && (rows % K16_TILE_ROWS) == 0 && cols >= 256 && (cols % 256) == 0;
}

// Inverse lookup of byte `j` (0..31) for row `r` (0..15) inside a 512-byte K16-interleaved slice.
__device__ __forceinline__ uint8_t k16_slice_byte(const uint8_t* slice512, unsigned r, unsigned j) {
    const unsigned half = (j >> 3) & 1u;
    const unsigned lane = (half << 4) | r;
    const unsigned word = ((j >> 4) & 1u) | (((j >> 2) & 1u) << 1);
    return slice512[lane * 16u + word * 4u + (j & 3u)];
}

// Exact scalar F32 reference decoder for a Marlin-K16 matrix (0-ULP identical to native weight<kind>).
template<int kind>
__device__ __forceinline__ float kquant_k16_weight(const uint8_t* data, size_t cols, size_t row, size_t col) {
    static_assert(kind == 12 || kind == 13 || kind == 14);
    const size_t units = cols / 256;
    const size_t tile = row / K16_TILE_ROWS;
    const unsigned r = unsigned(row % K16_TILE_ROWS);
    const size_t u = col / 256;
    const unsigned i = unsigned(col % 256);
    const uint8_t* tb = data + (tile * units + u) * kquant_k16_unit_bytes(kind);
    if constexpr (kind == 12 || kind == 13) {
        const uint8_t* head = tb + size_t(r) * 16;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(head)));
        const float dmin = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(head + 2)));
        const uint8_t* sc = head + 4;
        const unsigned group = i / 32u;
        const unsigned scale = group < 4u ? (sc[group] & 63u)
                                          : ((sc[8u + group - 4u] & 15u) | ((sc[group - 4u] >> 2) & 48u));
        const unsigned minimum = group < 4u ? (sc[4u + group] & 63u)
                                            : ((sc[8u + group - 4u] >> 4) | ((sc[group] >> 2) & 48u));
        const unsigned pair = group / 2u;
        const unsigned shift = (group & 1u) * 4u;
        const unsigned j = i & 31u;
        const size_t qs_off = (kind == 13) ? 768u : 256u;
        const uint8_t qb = k16_slice_byte(tb + qs_off + size_t(pair) * 512u, r, j);
        unsigned code = (qb >> shift) & 15u;
        if constexpr (kind == 13) {
            const uint8_t hb = k16_slice_byte(tb + 256u, r, j);
            code |= ((hb >> group) & 1u) << 4;
        }
        return d * float(scale) * float(code) - dmin * float(minimum);
    } else {
        const unsigned half_blk = i / 128u; // 0 or 1
        const unsigned rem = i & 127u;
        const unsigned qtr = (rem & 63u) / 32u; // 0 or 1
        const unsigned j = rem & 31u;
        const unsigned ql_shift = (rem / 64u) * 4u;
        const unsigned qh_shift = (rem / 32u) * 2u;
        const uint8_t lb = k16_slice_byte(tb + size_t(half_blk * 2u + qtr) * 512u, r, j);
        const uint8_t hb = k16_slice_byte(tb + 2048u + size_t(half_blk) * 512u, r, j);
        const int8_t sc = reinterpret_cast<const int8_t*>(tb + 3072u + size_t(half_blk * 16u + r) * 8u)[rem / 16u];
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(r) * 2u)));
        const int q = int(((lb >> ql_shift) & 15u) | (((hb >> qh_shift) & 3u) << 4)) - 32;
        return d * float(int(sc)) * float(q);
    }
}

__device__ __forceinline__ float kquant_k16_weight_dyn(int kind, const uint8_t* data, size_t cols, size_t row, size_t col) {
    if (kind == 12) return kquant_k16_weight<12>(data, cols, row, col);
    if (kind == 13) return kquant_k16_weight<13>(data, cols, row, col);
    if (kind == 14) return kquant_k16_weight<14>(data, cols, row, col);
    return 0.0f;
}

inline const std::unordered_map<const uint8_t*, Device::Q4kSoaMeta>* kquant_k16_map_const(const Device& d, int kind) {
    if (kind == 12) return &d.q4k_k16_soa;
    if (kind == 13) return &d.q5k_k16_soa;
    if (kind == 14) return &d.q6k_k16_soa;
    return nullptr;
}

inline std::unordered_map<const uint8_t*, Device::Q4kSoaMeta>* kquant_k16_map_mut(Device& d, int kind) {
    if (kind == 12) return &d.q4k_k16_soa;
    if (kind == 13) return &d.q5k_k16_soa;
    if (kind == 14) return &d.q6k_k16_soa;
    return nullptr;
}

inline bool kquant_k16_is_soa_exact(const Device& d, int kind, const uint8_t* ptr, size_t rows, size_t cols) {
    const auto* mp = kquant_k16_map_const(d, kind);
    if (!mp || !ptr || mp->empty()) return false;
    const auto it = mp->find(ptr);
    return it != mp->end() && it->second.rows == rows && it->second.cols == cols;
}

inline bool kquant_k16_ptr_in_soa(const Device& d, int kind, const uint8_t* ptr) {
    const auto* mp = kquant_k16_map_const(d, kind);
    if (!mp || !ptr || mp->empty()) return false;
    if (mp->find(ptr) != mp->end()) return true;
    const size_t bb = kquant_k16_block_bytes(kind);
    for (const auto& kv : *mp) {
        const uint8_t* base = kv.first;
        const size_t total = kv.second.rows * ((kv.second.cols / 256) * bb);
        if (ptr >= base && size_t(ptr - base) < total) return true;
    }
    return false;
}

inline bool kquant_k16_is_soa_range(const Device& d, int kind, const uint8_t* ptr, size_t rows, size_t cols) {
    const auto* mp = kquant_k16_map_const(d, kind);
    if (!mp || !ptr || mp->empty() || !rows || (rows % K16_TILE_ROWS) != 0 || !cols || (cols % 256) != 0) {
        return false;
    }
    const auto exact = mp->find(ptr);
    if (exact != mp->end()) {
        return exact->second.cols == cols && rows <= exact->second.rows;
    }
    const size_t rb = (cols / 256) * kquant_k16_block_bytes(kind);
    const size_t tile_bytes = K16_TILE_ROWS * rb;
    const size_t need_bytes = rows * rb;
    for (const auto& kv : *mp) {
        if (kv.second.cols != cols) continue;
        const uint8_t* base = kv.first;
        const size_t total = kv.second.rows * rb;
        if (ptr >= base && size_t(ptr - base) < total) {
            const size_t off = size_t(ptr - base);
            return (off % tile_bytes) == 0 && need_bytes <= total - off;
        }
    }
    return false;
}

inline bool q4k_ptr_in_soa(const Device& d, const uint8_t* ptr) {
    if (!ptr || d.q4k_soa.empty()) return false;
    if (d.q4k_soa.find(ptr) != d.q4k_soa.end()) return true;
    for (const auto& kv : d.q4k_soa) {
        const uint8_t* base = kv.first;
        const size_t total = kv.second.rows * ((kv.second.cols / 256) * 144);
        if (ptr >= base && size_t(ptr - base) < total) return true;
    }
    return false;
}

inline bool dense_ptr_in_any_k16_soa(const Device& d, const uint8_t* ptr) {
    return kquant_k16_ptr_in_soa(d, 12, ptr)
        || kquant_k16_ptr_in_soa(d, 13, ptr)
        || kquant_k16_ptr_in_soa(d, 14, ptr);
}

inline bool soa_range_overlaps_map(const std::unordered_map<const uint8_t*, Device::Q4kSoaMeta>& mp,
                                   size_t block_elems, size_t block_bytes,
                                   const uint8_t* ptr, size_t bytes) {
    if (!ptr || !bytes || mp.empty()) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t a1 = a0 + bytes;
    for (const auto& kv : mp) {
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(kv.first);
        const size_t total = kv.second.rows * ((kv.second.cols / block_elems) * block_bytes);
        const uintptr_t b1 = b0 + total;
        if (a0 < b1 && b0 < a1) return true;
    }
    return false;
}

inline bool f16_ptr_in_soa(const Device& d, const uint8_t* ptr) {
    if (!ptr || d.f16_soa.empty()) return false;
    if (d.f16_soa.find(ptr) != d.f16_soa.end()) return true;
    for (const auto& kv : d.f16_soa) {
        const uint8_t* base = kv.first;
        const size_t total = kv.second.rows * kv.second.cols * 2u;
        if (ptr >= base && size_t(ptr - base) < total) return true;
    }
    return false;
}

inline bool dense_k16_enabled() {
    const char* env = std::getenv("STRAYDOG_DENSE_K16");
    return !(env && env[0] == '0' && env[1] == '\0');
}

inline bool soa_range_overlaps_any(const Device& d, const uint8_t* ptr, size_t bytes) {
    if (soa_range_overlaps_map(d.q8_soa, 32, 34, ptr, bytes)
        || soa_range_overlaps_map(d.q4k_soa, 256, 144, ptr, bytes)
        || soa_range_overlaps_map(d.f16_soa, 1, 2, ptr, bytes)
        || soa_range_overlaps_map(d.q4k_k16_soa, 256, 144, ptr, bytes)
        || soa_range_overlaps_map(d.q5k_k16_soa, 256, 176, ptr, bytes)
        || soa_range_overlaps_map(d.q6k_k16_soa, 256, 210, ptr, bytes)) {
        return true;
    }
    if (ptr && bytes && !d.expert_layouts.empty()) {
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr), p1 = p0 + bytes;
        for (const auto& kv : d.expert_layouts) {
            if (!kv.second.layout && !kv.second.packing) continue;
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(kv.first);
            const size_t total = kv.second.count * kv.second.rows * matrix_row_bytes(kv.second.kind, kv.second.cols);
            const uintptr_t b1 = b0 + total;
            if (p0 < b1 && b0 < p1) return true;
        }
    }
    return false;
}

inline void soa_erase_maps(Device& d, const uint8_t* ptr) {
    if (!ptr) return;
    d.q4k_soa.erase(ptr);
    d.q8_soa.erase(ptr);
    d.q4k_k16_soa.erase(ptr);
    d.q5k_k16_soa.erase(ptr);
    d.q6k_k16_soa.erase(ptr);
}

inline void soa_erase_all(Device& d, const uint8_t* ptr) {
    if (!ptr) return;
    soa_erase_maps(d, ptr);
    d.q8_no_repack.erase(ptr);
}

inline void soa_mark_no_repack(Device& d, int kind, const void* ptr) {
    if (!ptr) return;
    if (kind == 8 || kquant_k16_kind(kind)) {
        d.q8_no_repack.insert(static_cast<const uint8_t*>(ptr));
    }
}

void kquant_k16_pack_launch(const uint8_t* src, uint8_t* dst, int kind, size_t rows, size_t cols, hipStream_t stream);
bool kquant_k16_repack_dense(Device& d, const uint8_t* ptr, int kind, size_t rows, size_t cols);
bool kquant_k16_can_repack(const Device& d, const uint8_t* ptr, int kind, size_t rows, size_t cols, size_t min_rows = 16);
bool kquant_k16_maybe_repack(Device& d, const uint8_t* ptr, int kind, size_t rows, size_t cols, size_t min_rows = 16);
void launch_expand_kquant_k16_soa(const Matrix& item, float* output, hipStream_t stream, bool half);

} // namespace sdgpu
