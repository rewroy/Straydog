#pragma once
// Shared 16-row SoA Q4_K layout helpers across translation units (kernels.cpp, muse_glimmer.cu).
//
// Byte layout for a Q4_K matrix with `rows % 16 == 0` and `cols % 256 == 0` (exact same byte size
// as native row-major Q4_K: 0 bytes extra VRAM, 16 * 144 = 2,304 = 18 * 128 bytes per tile-superblock):
//   units = cols / 256
//   tile  = row / 16, r = row % 16, u = 0 .. units - 1
//   base  = data + (tile * units + u) * 2304
//   [0 .. 255]    : head[r] (16 B native {d, dmin, scales[12]} for row r = 0..15)
//   [256 .. 2303] : for i = 0..3, for half = 0..1, for r = 0..15:
//                   16 B native qs chunk (b + 16 + half * 64 + i * 16) at base + 256 + i * 512 + (half * 16 + r) * 16
//
// Because each 16-row tile occupies exactly `16 * row_bytes` contiguous bytes, any 16-row-aligned
// slice `(row_offset % 16 == 0, slice_rows % 16 == 0)` at `base + row_offset * row_bytes` is itself
// a valid 16-row SoA Q4_K matrix.

namespace sdgpu {

constexpr size_t Q4K_SOA_TILE_ROWS = 16;
constexpr size_t Q4K_SOA_UNIT_BYTES = 16 * 144; // 2,304 B = 18 x 128 B cachelines

inline bool q4k_is_soa_exact(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!ptr || d.q4k_soa.empty()) return false;
    const auto it = d.q4k_soa.find(ptr);
    return it != d.q4k_soa.end() && it->second.rows == rows && it->second.cols == cols;
}

inline bool q4k_is_soa_range(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!ptr || d.q4k_soa.empty() || !rows || (rows % Q4K_SOA_TILE_ROWS) != 0 || !cols || (cols % 256) != 0) {
        return false;
    }
    const auto exact = d.q4k_soa.find(ptr);
    if (exact != d.q4k_soa.end()) {
        return exact->second.cols == cols && rows <= exact->second.rows;
    }
    const size_t rb = (cols / 256) * 144;
    const size_t tile_bytes = Q4K_SOA_TILE_ROWS * rb;
    const size_t need_bytes = rows * rb;
    for (const auto& kv : d.q4k_soa) {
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

void launch_expand_q4k_soa(const Matrix& item, float* output, hipStream_t stream, bool half);

} // namespace sdgpu
