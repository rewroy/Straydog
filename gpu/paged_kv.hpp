#pragma once
// Shared 256-token Paged KV pool (`SlotLayout::SharedPaged`) for `qwen4exp` full-resident VRAM-KV.
//
// Layout per GPU (allocated once at startup via `sd_paged_kv_create`, fixed pointers for graph capture):
//   kv_pool        : kv_t   [qsa_layers][total_pages][kv_planes][256][kv_row]
//   index_pool     : float  [qsa_layers][total_pages][128][64]   (64 4-token blocks/page, exact fit)
//   page_table_dev : int32  [max_slots][max_pages_per_slot]      (-1 = unallocated sentinel)
//   history_dev    : float  [max_slots][qsa_layers][16 * 128]    (per-slot 4-token rolling history)
//   oob_flag_dev   : uint32 [1]                                  (latched to 1 if any phys < 0)

namespace sdgpu {

void* allocate(Device& value, uint64_t bytes);

constexpr uint32_t paged_kv_page_tokens = 256u;
constexpr uint32_t paged_kv_page_shift = 8u;
constexpr uint32_t paged_kv_page_mask = 255u;
constexpr uint32_t paged_kv_index_per_page = 64u;
constexpr uint32_t paged_kv_index_shift = 6u;
constexpr uint32_t paged_kv_index_mask = 63u;
// Pad each physical Indexer page by +64 floats (+256 B = 1 memory channel stride, 33,024 B/page)
// so consecutive physical pages spread evenly across all 16 GDDR6 channels/L2 slices instead of
// colliding on channel 0 at 32 KiB (0x8000) multiples during parallel block-score scans.
constexpr uint32_t paged_kv_index_page_floats = 128u * paged_kv_index_per_page + 64u;
constexpr uint32_t paged_kv_history_rows = 16u;

__device__ __forceinline__ const kv_t* paged_kv_row_const(
    const kv_t* state, size_t context, unsigned kv_row, size_t plane, size_t pos, const PagedKvDesc& p) {
    if (!p.page_table) return state + (plane * context + pos) * kv_row;
    const uint32_t lp = uint32_t(pos >> paged_kv_page_shift);
    int32_t phys = lp < p.max_pages ? p.page_table[lp] : -1;
    if (phys < 0) {
        if (p.oob_flag) atomicOr(p.oob_flag, 1u << 0);
        phys = 0;
    }
    const size_t off = (((size_t(p.layer_idx) * size_t(p.total_pages) + size_t(phys)) * size_t(p.kv_planes) + plane)
                        * size_t(paged_kv_page_tokens) + (pos & size_t(paged_kv_page_mask))) * size_t(kv_row);
    return state + off;
}

__device__ __forceinline__ kv_t* paged_kv_row_mut(
    kv_t* state, size_t context, unsigned kv_row, size_t plane, size_t pos, const PagedKvDesc& p) {
    return const_cast<kv_t*>(paged_kv_row_const(state, context, kv_row, plane, pos, p));
}

// Returns pointer to column 0 of logical Indexer block `blk` and sets `col_stride` (`pool` continuous, `64` paged),
// so inner 128-column FMA loops execute identical `base[col * col_stride]` with zero branches.
__device__ __forceinline__ const float* paged_idx_col0_const(
    const float* blocks, size_t pool, size_t blk, const PagedKvDesc& p, size_t& col_stride) {
    if (!p.page_table) {
        col_stride = pool;
        return blocks + blk;
    }
    const uint32_t lp = uint32_t(blk >> paged_kv_index_shift);
    int32_t phys = lp < p.max_pages ? p.page_table[lp] : -1;
    if (phys < 0) {
        if (p.oob_flag) atomicOr(p.oob_flag, 1u << 1);
        phys = 0;
    }
    col_stride = size_t(paged_kv_index_per_page);
    return blocks + (size_t(p.layer_idx) * size_t(p.total_pages) + size_t(phys)) * size_t(paged_kv_index_page_floats)
                  + (blk & size_t(paged_kv_index_mask));
}

__device__ __forceinline__ float* paged_idx_col0_mut(
    float* blocks, size_t pool, size_t blk, const PagedKvDesc& p, size_t& col_stride) {
    return const_cast<float*>(paged_idx_col0_const(blocks, pool, blk, p, col_stride));
}

inline PagedKvDesc paged_kv_desc_for(const Device& d, uint32_t qsa_layer_idx, size_t slot) {
    if (!d.paged_kv.active) return PagedKvDesc{};
    if (qsa_layer_idx >= d.paged_kv.qsa_layers || slot >= d.paged_kv.max_slots)
        throw std::runtime_error("Paged KV layer or slot out of range");
    return PagedKvDesc{
        d.paged_kv.page_table_dev + slot * size_t(d.paged_kv.max_pages_per_slot),
        d.paged_kv.oob_flag_dev,
        qsa_layer_idx,
        d.paged_kv.total_pages,
        d.paged_kv.kv_planes,
        d.paged_kv.max_pages_per_slot,
    };
}

inline float* paged_kv_history_for(const Device& d, uint32_t qsa_layer_idx, size_t slot,
                                   float* continuous_blocks, size_t pool) {
    if (!d.paged_kv.active) return continuous_blocks + pool * 128;
    return d.paged_kv.history_dev
         + (slot * size_t(d.paged_kv.qsa_layers) + size_t(qsa_layer_idx)) * size_t(paged_kv_history_rows * 128u);
}

// Stream-ordered D2D Copy-on-Write kernel: copies prefix `[0 .. prefix_tokens)` K/V rows and
// `[0 .. prefix_tokens / 4)` Indexer blocks across all `qsa_layers` from `src_phys` to `dst_phys`.
__global__ void __launch_bounds__(256) paged_kv_cow_copy_kernel(
    kv_t* kv_pool, float* index_pool, uint32_t total_pages, uint32_t kv_planes, unsigned kv_row,
    uint32_t src_phys, uint32_t dst_phys, uint32_t prefix_tokens) {
    SD_KERNEL_ACQUIRE;
    const size_t layer = blockIdx.y;
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t kv_row_u32 = size_t(kv_row) / 4u;
    const size_t kv_total_u32 = size_t(kv_planes) * size_t(prefix_tokens) * kv_row_u32;
    const size_t layer_kv_base = layer * size_t(total_pages) * size_t(kv_planes) * size_t(paged_kv_page_tokens) * size_t(kv_row);
    const uint32_t* src_kv = reinterpret_cast<const uint32_t*>(kv_pool + layer_kv_base + size_t(src_phys) * size_t(kv_planes) * size_t(paged_kv_page_tokens) * size_t(kv_row));
    uint32_t* dst_kv = reinterpret_cast<uint32_t*>(kv_pool + layer_kv_base + size_t(dst_phys) * size_t(kv_planes) * size_t(paged_kv_page_tokens) * size_t(kv_row));
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = t; i < kv_total_u32; i += stride) {
        const size_t row_words = size_t(prefix_tokens) * kv_row_u32;
        const size_t plane = i / row_words;
        const size_t rem = i % row_words;
        const size_t plane_off = plane * size_t(paged_kv_page_tokens) * kv_row_u32 + rem;
        dst_kv[plane_off] = src_kv[plane_off];
    }
    const uint32_t prefix_blocks = prefix_tokens / 4u;
    const size_t idx_total = size_t(128u) * size_t(prefix_blocks);
    const size_t layer_idx_base = layer * size_t(total_pages) * size_t(paged_kv_index_page_floats);
    const float* src_idx = index_pool + layer_idx_base + size_t(src_phys) * size_t(paged_kv_index_page_floats);
    float* dst_idx = index_pool + layer_idx_base + size_t(dst_phys) * size_t(paged_kv_index_page_floats);
    for (size_t i = t; i < idx_total; i += stride) {
        const size_t col = i / size_t(prefix_blocks);
        const size_t boff = i % size_t(prefix_blocks);
        dst_idx[col * size_t(paged_kv_index_per_page) + boff] = src_idx[col * size_t(paged_kv_index_per_page) + boff];
    }
}

inline void clear_e2_graphs(Device& d);

inline void paged_kv_destroy_inner(Device& d) {
    d.e2_static_dirty = true;
    clear_e2_graphs(d);
    if (!d.paged_kv.active && !d.paged_kv.kv_pool) return;
    if (d.stream) check(hipStreamSynchronize(d.stream));
    auto free_tracked = [&](void*& ptr) {
        if (!ptr) return;
        auto found = d.allocations.find(ptr);
        if (found != d.allocations.end()) {
            d.used -= found->second + allocation_tail;
            d.allocations.erase(found);
        }
        check(hipFree(ptr));
        ptr = nullptr;
    };
    void* p = d.paged_kv.kv_pool; free_tracked(p); d.paged_kv.kv_pool = nullptr;
    p = d.paged_kv.index_pool; free_tracked(p); d.paged_kv.index_pool = nullptr;
    p = d.paged_kv.page_table_dev; free_tracked(p); d.paged_kv.page_table_dev = nullptr;
    p = d.paged_kv.history_dev; free_tracked(p); d.paged_kv.history_dev = nullptr;
    p = d.paged_kv.oob_flag_dev; free_tracked(p); d.paged_kv.oob_flag_dev = nullptr;
    d.paged_kv = PagedKvPool{};
    d.decoder.clear();
}

inline void paged_kv_create_inner(Device& d, uint32_t qsa_layers, uint32_t total_pages,
                                  uint32_t max_slots, uint32_t max_pages_per_slot, uint32_t kv_planes) {
    if (d.paged_kv.active) throw std::runtime_error("Straydog Paged KV pool is already created");
    if (!qsa_layers || !total_pages || !max_slots || !max_pages_per_slot || (kv_planes != 2 && kv_planes != 4))
        throw std::runtime_error("invalid Straydog Paged KV geometry");
    if (!d.host_states.empty() || d.kv_stage)
        throw std::runtime_error("Straydog Paged KV requires full-resident VRAM-KV without host staging");

    const size_t kv_bytes = size_t(qsa_layers) * size_t(total_pages) * size_t(kv_planes)
                          * size_t(paged_kv_page_tokens) * size_t(d.kv_row);
    const size_t idx_bytes = size_t(qsa_layers) * size_t(total_pages) * size_t(paged_kv_index_page_floats) * sizeof(float);
    const size_t pt_bytes = size_t(max_slots) * size_t(max_pages_per_slot) * sizeof(int32_t);
    const size_t hist_bytes = size_t(max_slots) * size_t(qsa_layers) * size_t(paged_kv_history_rows * 128u) * sizeof(float);
    const size_t oob_bytes = sizeof(uint32_t);

    try {
        d.paged_kv.kv_pool = static_cast<kv_t*>(allocate(d, kv_bytes));
        d.paged_kv.index_pool = static_cast<float*>(allocate(d, idx_bytes));
        d.paged_kv.page_table_dev = static_cast<int32_t*>(allocate(d, pt_bytes));
        d.paged_kv.history_dev = static_cast<float*>(allocate(d, hist_bytes));
        d.paged_kv.oob_flag_dev = static_cast<uint32_t*>(allocate(d, oob_bytes));
        // Initialize page tables to -1 (UNALLOCATED_PAGE), history and OOB flag to 0.
        check(hipMemsetAsync(d.paged_kv.page_table_dev, 0xFF, pt_bytes, d.stream));
        check(hipMemsetAsync(d.paged_kv.history_dev, 0, hist_bytes, d.stream));
        check(hipMemsetAsync(d.paged_kv.oob_flag_dev, 0, oob_bytes, d.stream));
        check(hipStreamSynchronize(d.stream));
        d.paged_kv.qsa_layers = qsa_layers;
        d.paged_kv.total_pages = total_pages;
        d.paged_kv.max_slots = max_slots;
        d.paged_kv.max_pages_per_slot = max_pages_per_slot;
        d.paged_kv.kv_planes = kv_planes;
        d.paged_kv.active_slot = 0;
        d.paged_kv.active = true;
    } catch (...) {
        paged_kv_destroy_inner(d);
        throw;
    }
}

} // namespace sdgpu
