#pragma once
// Shared 16-row SoA Q4_K and Q8_0 layout helpers across translation units
// (kernels.cpp, gemv_a.cu, muse_glimmer.cu).
//
// Q4_K byte layout (`rows % 16 == 0`, `cols % 256 == 0`, 0 bytes extra VRAM):
//   units = cols / 256, tile = row / 16, r = row % 16, u = 0 .. units - 1
//   base  = data + (tile * units + u) * 2304
//   [0 .. 255]    : head[r] (16 B native {d, dmin, scales[12]} for row r = 0..15)
//   [256 .. 2303] : for i = 0..3, for half = 0..1, for r = 0..15:
//                   16 B native qs chunk at base + 256 + i * 512 + (half * 16 + r) * 16
//
// Q8_0 byte layout (`rows % 16 == 0`, `cols % 256 == 0`, 0 bytes extra VRAM):
//   units = cols / 64 (2 blocks of 32 = 64 cols = 68 B/row), tile = row / 16, r = row % 16
//   base  = data + (tile * units + u) * 1088
//   [0 .. 63]     : d_pair[r] = uint32_t(d0) | (uint32_t(d1) << 16) for row r = 0..15
//   [64 .. 575]   : qs_lo[lane] (16 B: block + 2..17) for lane = half * 16 + r
//   [576 .. 1087] : qs_hi[lane] (16 B: block + 18..33) for lane = half * 16 + r
//
// Because each 16-row tile occupies exactly `16 * row_bytes` contiguous bytes, any 16-row-aligned
// slice `(row_offset % 16 == 0, slice_rows % 16 == 0)` at `base + row_offset * row_bytes` is itself
// a valid 16-row SoA matrix.

namespace sdgpu {

constexpr size_t Q4K_SOA_TILE_ROWS = 16;
constexpr size_t Q4K_SOA_UNIT_BYTES = 16 * 144; // 2,304 B = 18 x 128 B cachelines
constexpr size_t Q8_SOA_TILE_ROWS = 16;
constexpr size_t Q8_SOA_UNIT_BYTES = 16 * 68;   // 1,088 B = 68 x 16 B (100% 16B aligned)
constexpr size_t F16_SOA_TILE_ROWS = 16;
constexpr size_t F16_SOA_UNIT_BYTES = 16 * 128; // 2,048 B = 16 x 128 B cachelines

inline bool f16_is_soa_exact(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!ptr || d.f16_soa.empty()) return false;
    const auto it = d.f16_soa.find(ptr);
    return it != d.f16_soa.end() && it->second.rows == rows && it->second.cols == cols;
}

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

inline bool q8_is_soa_exact(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!ptr || d.q8_soa.empty()) return false;
    const auto it = d.q8_soa.find(ptr);
    return it != d.q8_soa.end() && it->second.rows == rows && it->second.cols == cols;
}

inline bool q8_ptr_in_soa(const Device& d, const uint8_t* ptr) {
    if (!ptr || d.q8_soa.empty()) return false;
    if (d.q8_soa.find(ptr) != d.q8_soa.end()) return true;
    for (const auto& kv : d.q8_soa) {
        const uint8_t* base = kv.first;
        const size_t total = kv.second.rows * ((kv.second.cols / 32) * 34);
        if (ptr >= base && size_t(ptr - base) < total) return true;
    }
    return false;
}

inline bool q8_is_soa_range(const Device& d, const uint8_t* ptr, size_t rows, size_t cols) {
    if (!ptr || d.q8_soa.empty() || !rows || (rows % Q8_SOA_TILE_ROWS) != 0 || !cols || (cols % 256) != 0) {
        return false;
    }
    const auto exact = d.q8_soa.find(ptr);
    if (exact != d.q8_soa.end()) {
        return exact->second.cols == cols && rows <= exact->second.rows;
    }
    const size_t rb = (cols / 32) * 34;
    const size_t tile_bytes = Q8_SOA_TILE_ROWS * rb;
    const size_t need_bytes = rows * rb;
    for (const auto& kv : d.q8_soa) {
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

inline void soa_invalidate_graphs(Device& d) {
    if (d.graphs.empty() && d.e2_graphs.empty()) return;
    // Synchronize the stream first so direct-replayed or in-flight graph executables are never destroyed while active.
    if (d.stream) check(hipStreamSynchronize(d.stream));
    for (auto& entry : d.graphs) {
        if (entry.second.executable) check(hipGraphExecDestroy(entry.second.executable));
        if (entry.second.graph) check(hipGraphDestroy(entry.second.graph));
    }
    d.graphs.clear();
    for (auto& entry : d.e2_graphs) {
        if (entry.second.executable) check(hipGraphExecDestroy(entry.second.executable));
        if (entry.second.graph) check(hipGraphDestroy(entry.second.graph));
    }
    d.e2_graphs.clear();
    d.e2_graph_lru.clear();
    d.e2_graph_lru_pos.clear();
}

void launch_expand_q4k_soa(const Matrix& item, float* output, hipStream_t stream, bool half);
void launch_expand_q8_soa(const Matrix& item, float* output, hipStream_t stream, bool half);
void expand_device(const Device& d, const Matrix& item, float* output, hipStream_t stream, bool half);

bool q8_can_repack_soa(const Device& d, const uint8_t* ptr, size_t rows, size_t cols);
bool q8_maybe_repack_soa(Device& d, const uint8_t* ptr, size_t rows, size_t cols);
bool q8_maybe_repack_soa_min(Device& d, const uint8_t* ptr, size_t rows, size_t cols, size_t min_rows);

} // namespace sdgpu

#include "kquant_marlin_soa_common.hpp"
