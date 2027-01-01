// DFlash2 block-diffusion speculative drafters (HIP / CUDA): Qwen3.8-Flash-Next's and Qwen4-35B-A3B's (core.hpp's DFlash2Shape).
//
// Five dense Qwen3 layers (Qwen3.8's: hidden 2560, intermediate 7680, 32 Q heads / 8 KV heads, RoPE theta=1e4, non-causal;
// Qwen4's: hidden 2048, intermediate 6144, 16 Q heads / 2 KV heads, RoPE theta=1e7, causal; both head_dim 128, QK-Norm,
// sliding_window=2048) with 2-tap grouped dynamic causal convolutions (group_size=16) before and after both Attention
// and MLP. Target features are the 4-stream averages after five target layers (Qwen3.8's [5, 15, 25, 35, 45], Qwen4's
// [19, 23, 27, 31, 35]) concatenated along the hidden dimension (5 * hidden -> fc -> hidden_norm -> hidden). The constants
// below are Qwen3.8's, the larger: they size the scratch for both.
//
// Only committed target_hidden K/V rows enter the 2048-position FP16 sliding KV ring;
// noise-block K/V (block_size <= 8) is ephemeral and discarded after each draft pass.
// Shared lm_head projection reads the trailing (block_size - 1) normalized hidden rows
// directly on device (no target HyperConnection mix) and returns top-K pairs for the
// host-side CandidateSelector (zero VRAM for the 254 MB BF16 codebooks).

namespace sdgpu {

constexpr size_t dflash2_layers = 5;
constexpr size_t dflash2_hidden = 2560;
constexpr size_t dflash2_inter = 7680;
constexpr size_t dflash2_q_heads = 32;
constexpr size_t dflash2_kv_heads = 8;
constexpr size_t dflash2_head_dim = 128;
constexpr size_t dflash2_q_dim = dflash2_q_heads * dflash2_head_dim;   // 4096
constexpr size_t dflash2_kv_dim = dflash2_kv_heads * dflash2_head_dim; // 1024
constexpr size_t dflash2_feat_dim = 5 * dflash2_hidden;                // 12800
constexpr size_t dflash2_conv_proj = 640;                              // 2 * 2 * 160
constexpr size_t dflash2_window = 2048;
constexpr size_t dflash2_block_max = 64;
constexpr size_t dflash2_selector_rank = 256;
constexpr size_t dflash2_ingest_chunk = 64;
constexpr size_t dflash2_batch_max_slots = 8;
constexpr size_t dflash2_batch_max_rows = dflash2_block_max;
constexpr size_t dflash2_batch_max_pairs = 36; // max sum_i ceil(b_i / 2) for <= 8 slots, sum b_i <= 64

struct DFlash2BatchSlotDesc {
    const __half* k_ring;
    const __half* v_ring;
    uint64_t start_pos;
    uint64_t eff_begin;
    uint64_t eff_end;
    uint32_t row_off;
    uint32_t block_size;
};

struct DFlash2BatchMeta {
    DFlash2BatchSlotDesc slots[dflash2_batch_max_slots];
    uint32_t row_to_slot[dflash2_batch_max_rows];
    uint32_t row_local_t[dflash2_batch_max_rows];
    uint32_t gamma_src_row[dflash2_batch_max_rows];
    uint32_t pair_slot[dflash2_batch_max_pairs];
    uint32_t pair_local_row0[dflash2_batch_max_pairs];
    uint32_t num_slots;
    uint32_t total_rows;
    uint32_t total_gamma;
    uint32_t total_pairs;
};
static_assert(sizeof(DFlash2BatchMeta) <= 512 * sizeof(float), "DFlash2BatchMeta must fit in 512 floats (2048 bytes)");

struct DFlash2IngestSlotDesc {
    __half* k_ring;
    __half* v_ring;
    uint64_t base_pos;
};

struct DFlash2IngestMeta {
    DFlash2IngestSlotDesc slots[dflash2_batch_max_slots];
    uint32_t src_row[dflash2_block_max];
    uint32_t row_to_slot[dflash2_block_max];
    uint32_t row_local_t[dflash2_block_max];
    uint32_t total_rows;
};
static_assert(sizeof(DFlash2IngestMeta) <= 512 * sizeof(float), "DFlash2IngestMeta must fit in 512 floats (2048 bytes)");

__global__ void __launch_bounds__(256) dflash2_gather_tap_f32_kernel(
    const float* __restrict__ src, float* __restrict__ dst, const DFlash2IngestMeta* __restrict__ meta, size_t feat) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    if (c >= feat || row >= size_t(meta->total_rows)) return;
    dst[row * feat + c] = src[size_t(meta->src_row[row]) * feat + c];
}

// ---- Target-layer 4-stream average tap kernels ----

// (`width`: the target's hidden width; a row holds its four streams)
__global__ void __launch_bounds__(256) dflash2_tap_mean_f32_kernel(
    const float* hidden, float* dst, size_t dst_stride, size_t width) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    const float* h = hidden + row * 4 * width;
    dst[row * dst_stride + c] = 0.25f * ((h[c] + h[width + c]) + (h[2 * width + c] + h[3 * width + c]));
}

__global__ void __launch_bounds__(256) dflash2_tap_mean_fp16_kernel(
    const float* hidden, __half* dst, size_t dst_stride, size_t width) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    const float* h = hidden + row * 4 * width;
    const float avg = 0.25f * ((h[c] + h[width + c]) + (h[2 * width + c] + h[3 * width + c]));
    dst[row * dst_stride + c] = float_to_half_rn_sat(avg);
}

__global__ void __launch_bounds__(256) dflash2_tap_copy_f32_kernel(const float* src, size_t src_stride, float* dst, size_t dst_stride) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    dst[row * dst_stride + c] = src[row * src_stride + c];
}

__global__ void __launch_bounds__(256) dflash2_tap_copy_fp16_kernel(const float* src, size_t src_stride, __half* dst, size_t dst_stride) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    dst[row * dst_stride + c] = float_to_half_rn_sat(src[row * src_stride + c]);
}

// A drafter fed the next layer's attention input (DFlash2Shape::next_input): `layer`'s mixed rows (`stride` floats apart), taken at the start
// of `layer`, are the feature of the tapped layer before it.
void dflash2_tap_input_verify(Device& d, size_t layer, const float* mixed, size_t stride, size_t first_row, size_t rows) {
    if (!d.dflash_tap || !d.dflash_shape || !d.dflash_shape->next_input || !rows || layer == 0) return;
    const int slot = dflash2_tap_slot(d, layer - 1);
    if (slot < 0) return;
    if (first_row + rows > qwen_verify_max) throw std::runtime_error("DFlash2 verify tap out of range");
    const DFlash2Shape& sh = *d.dflash_shape;
    dflash2_tap_copy_f32_kernel<<<dim3(unsigned(sh.hidden / 256), unsigned(rows)), 256, 0, d.stream>>>(
        mixed, stride, d.dflash_tap + first_row * sh.feat() + size_t(slot) * sh.hidden, sh.feat());
    check(hipGetLastError());
}

// The prompt's rows of the same (a prompt batch's mixed rows are `hidden` floats apart).
void dflash2_tap_input_prefill(Device& d, size_t layer, const float* mixed, size_t position, size_t first_row, size_t rows) {
    if (!d.dflash_prefill_tap || !d.dflash_tap_count || !d.dflash_shape || !d.dflash_shape->next_input || !rows || layer == 0) return;
    const int slot = dflash2_tap_slot(d, layer - 1);
    if (slot < 0) return;
    const DFlash2Shape& sh = *d.dflash_shape;
    const size_t row_pos_lo = position + first_row;
    const size_t row_pos_hi = row_pos_lo + rows;
    const size_t tap_hi = d.dflash_tap_begin + d.dflash_tap_count;
    const size_t lo = std::max(row_pos_lo, d.dflash_tap_begin);
    const size_t hi = std::min(row_pos_hi, tap_hi);
    if (lo >= hi) return;
    const size_t count = hi - lo;
    const size_t src_row = lo - position;
    const size_t dst_row = lo - d.dflash_tap_begin;
    dflash2_tap_copy_fp16_kernel<<<dim3(unsigned(sh.hidden / 256), unsigned(count)), 256, 0, d.stream>>>(
        mixed + src_row * sh.hidden, sh.hidden, d.dflash_prefill_tap + dst_row * sh.feat() + size_t(slot) * sh.hidden, sh.feat());
    check(hipGetLastError());
}

void dflash2_tap_verify(Device& d, size_t layer, const float* hidden, size_t first_row, size_t rows) {
    if (!d.dflash_tap || !rows || (d.dflash_shape && d.dflash_shape->next_input)) return;
    const int slot = dflash2_tap_slot(d, layer);
    if (slot < 0) return;
    if (first_row + rows > qwen_verify_max) throw std::runtime_error("DFlash2 verify tap out of range");
    const DFlash2Shape& sh = *d.dflash_shape;
    dflash2_tap_mean_f32_kernel<<<dim3(unsigned(sh.hidden / 256), unsigned(rows)), 256, 0, d.stream>>>(
        hidden, d.dflash_tap + first_row * sh.feat() + size_t(slot) * sh.hidden, sh.feat(), sh.hidden);
    check(hipGetLastError());
}

void dflash2_tap_prefill(Device& d, size_t layer, const float* hidden, size_t position, size_t first_row, size_t rows) {
    if (!d.dflash_prefill_tap || !d.dflash_tap_count || !rows || (d.dflash_shape && d.dflash_shape->next_input)) return;
    const int slot = dflash2_tap_slot(d, layer);
    if (slot < 0) return;
    const DFlash2Shape& sh = *d.dflash_shape;
    const size_t row_pos_lo = position + first_row;
    const size_t row_pos_hi = row_pos_lo + rows;
    const size_t tap_hi = d.dflash_tap_begin + d.dflash_tap_count;
    const size_t lo = std::max(row_pos_lo, d.dflash_tap_begin);
    const size_t hi = std::min(row_pos_hi, tap_hi);
    if (lo >= hi) return;
    const size_t count = hi - lo;
    const size_t src_row = lo - position;
    const size_t dst_row = lo - d.dflash_tap_begin;
    dflash2_tap_mean_fp16_kernel<<<dim3(unsigned(sh.hidden / 256), unsigned(count)), 256, 0, d.stream>>>(
        hidden + src_row * 4 * sh.hidden,
        d.dflash_prefill_tap + dst_row * sh.feat() + size_t(slot) * sh.hidden,
        sh.feat(), sh.hidden);
    check(hipGetLastError());
}

// Phase 4C: per-slot DFlash2 tap windows during `prefill_span_multi` / `prefill_span_parts_multi`.
void dflash2_tap_input_prefill_multi(Device& d, size_t layer, const float* mixed, size_t own_first, size_t own_count,
                                     const sd_prefill_slot* slots, size_t num_slots) {
    if (!d.dflash_prefill_tap || !d.dflash_shape || !d.dflash_shape->next_input || !own_count || layer == 0) return;
    const int tap_slot = dflash2_tap_slot(d, layer - 1);
    if (tap_slot < 0) return;
    const DFlash2Shape& sh = *d.dflash_shape;
    const size_t own_hi = own_first + own_count;
    for (size_t s = 0; s < num_slots; ++s) {
        const size_t tap_rows = size_t(slots[s].tap_rows);
        if (!tap_rows) continue;
        const size_t tap_src_lo = size_t(slots[s].row_off) + size_t(slots[s].rows) - tap_rows;
        const size_t tap_src_hi = tap_src_lo + tap_rows;
        const size_t lo = std::max(own_first, tap_src_lo);
        const size_t hi = std::min(own_hi, tap_src_hi);
        if (lo >= hi) continue;
        const size_t count = hi - lo;
        const size_t dst_row = size_t(slots[s].tap_off) + (lo - tap_src_lo);
        dflash2_tap_copy_fp16_kernel<<<dim3(unsigned(sh.hidden / 256), unsigned(count)), 256, 0, d.stream>>>(
            mixed + lo * sh.hidden, sh.hidden,
            d.dflash_prefill_tap + dst_row * sh.feat() + size_t(tap_slot) * sh.hidden, sh.feat());
    }
    check(hipGetLastError());
}

void dflash2_tap_prefill_multi(Device& d, size_t layer, const float* hidden, size_t own_first, size_t own_count,
                               const sd_prefill_slot* slots, size_t num_slots) {
    if (!d.dflash_prefill_tap || !d.dflash_shape || d.dflash_shape->next_input || !own_count) return;
    const int tap_slot = dflash2_tap_slot(d, layer);
    if (tap_slot < 0) return;
    const DFlash2Shape& sh = *d.dflash_shape;
    const size_t own_hi = own_first + own_count;
    for (size_t s = 0; s < num_slots; ++s) {
        const size_t tap_rows = size_t(slots[s].tap_rows);
        if (!tap_rows) continue;
        const size_t tap_src_lo = size_t(slots[s].row_off) + size_t(slots[s].rows) - tap_rows;
        const size_t tap_src_hi = tap_src_lo + tap_rows;
        const size_t lo = std::max(own_first, tap_src_lo);
        const size_t hi = std::min(own_hi, tap_src_hi);
        if (lo >= hi) continue;
        const size_t count = hi - lo;
        const size_t dst_row = size_t(slots[s].tap_off) + (lo - tap_src_lo);
        dflash2_tap_mean_fp16_kernel<<<dim3(unsigned(sh.hidden / 256), unsigned(count)), 256, 0, d.stream>>>(
            hidden + lo * 4 * sh.hidden,
            d.dflash_prefill_tap + dst_row * sh.feat() + size_t(tap_slot) * sh.hidden,
            sh.feat(), sh.hidden);
    }
    check(hipGetLastError());
}

// ---- Core DFlash2 compute kernels ----

__global__ void __launch_bounds__(256) dflash2_fp16_to_f32_kernel(const __half* src, float* dst, size_t count) { SD_KERNEL_ACQUIRE;
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < count; i += size_t(gridDim.x) * 256)
        dst[i] = __half2float(src[i]);
}

// Warp-collaborative Q8_0 quantization of one 32-element group held 1 float per lane (bit-identical to gemv_q8_group).
// Must be called by a full active 32-lane warp where lane = threadIdx.x & 31 holds element `lane` of group `g`.
__device__ __forceinline__ void dflash2_warp_store_q8(
    float val, unsigned lane, size_t v, size_t g, size_t vectors, size_t groups,
    uint32_t* xq, float* xd) {
    float top = fabsf(val);
    top = fmaxf(top, __shfl_xor(top, 16, 32));
    top = fmaxf(top, __shfl_xor(top, 8, 32));
    top = fmaxf(top, __shfl_xor(top, 4, 32));
    top = fmaxf(top, __shfl_xor(top, 2, 32));
    top = fmaxf(top, __shfl_xor(top, 1, 32));
    const float inverse = top > 0.0f ? 127.0f / top : 0.0f;
    const uint32_t b = uint32_t(int(rintf(val * inverse)) & 255);
    const uint32_t b1 = __shfl_down(b, 1, 32);
    const uint32_t b2 = __shfl_down(b, 2, 32);
    const uint32_t b3 = __shfl_down(b, 3, 32);
    const uint32_t word = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t w0 = word;
    const uint32_t w1 = __shfl_down(word, 4, 32);
    const uint32_t w2 = __shfl_down(word, 8, 32);
    const uint32_t w3 = __shfl_down(word, 12, 32);
#if defined(__HIPCC__)
    if (!xd) {
        // Unified 16-row q8_soa stage layout (matches q8_soa.hpp):
        // vectors <= 8: stride_words = (groups * 9 + 3) & ~3; xq_v = xq + v * stride_words; xd_v = xq_v + groups * 8.
        // vectors > 8:  16-vector M-tiles, tile_words = groups * 144; xq[(g*16+vl)*8], xd[g*16+vl].
        if (vectors <= 8) {
            const size_t stride_words = (groups * 9 + 3) & ~size_t(3);
            uint32_t* xq_v = xq + v * stride_words;
            if (lane == 0) {
                reinterpret_cast<uint4*>(xq_v + g * 8)[0] = make_uint4(w0, w1, w2, w3);
                reinterpret_cast<float*>(xq_v + groups * 8)[g] = top / 127.0f;
            } else if (lane == 16) {
                reinterpret_cast<uint4*>(xq_v + g * 8)[1] = make_uint4(w0, w1, w2, w3);
            }
        } else {
            const size_t tile_words = groups * 144u;
            const size_t mt = v >> 4;
            const size_t vl = v & 15u;
            uint32_t* stage_mt = xq + mt * tile_words;
            uint32_t* xq_dst = stage_mt + (g * 16u + vl) * 8u;
            if (lane == 0) {
                reinterpret_cast<uint4*>(xq_dst)[0] = make_uint4(w0, w1, w2, w3);
                reinterpret_cast<float*>(stage_mt + groups * 128u)[g * 16u + vl] = top / 127.0f;
            } else if (lane == 16) {
                reinterpret_cast<uint4*>(xq_dst)[1] = make_uint4(w0, w1, w2, w3);
            }
            const size_t padded_v = (vectors + 15u) & ~size_t(15u);
            const size_t pv = vectors + v;
            if (pv < padded_v) {
                const size_t pmt = pv >> 4;
                const size_t pvl = pv & 15u;
                uint32_t* pstage = xq + pmt * tile_words;
                uint32_t* pxq = pstage + (g * 16u + pvl) * 8u;
                if (lane == 0) {
                    reinterpret_cast<uint4*>(pxq)[0] = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<float*>(pstage + groups * 128u)[g * 16u + pvl] = 0.0f;
                } else if (lane == 16) {
                    reinterpret_cast<uint4*>(pxq)[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        return;
    }
#endif
    const size_t gs = g / 16;
    const size_t sub = g % 16;
    const size_t slot = (gs * vectors + v) * 16 + sub;
    if (lane == 0) {
        reinterpret_cast<uint4*>(xq)[slot] = make_uint4(w0, w1, w2, w3);
        xd[slot] = top / 127.0f;
    } else if (lane == 16) {
        reinterpret_cast<uint4*>(xq)[vectors * groups + slot] = make_uint4(w0, w1, w2, w3);
    }
}

__global__ void __launch_bounds__(256) dflash2_rmsnorm_kernel(
    const float* x, const float* weight, size_t width, float* out,
    uint32_t* q8_xq = nullptr, float* q8_xd = nullptr, size_t q8_row_offset = 0, size_t q8_vectors = 0) { SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const float* in = x + row * width;
    float* dst = out + row * width;
    float sq = 0.0f;
    for (size_t i = threadIdx.x; i < width; i += 256) {
        const float v = in[i];
        sq = fmaf(v, v, sq);
    }
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    sq = wave_reduce_add<32>(sq);
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    const float total = ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]))
                      + ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
    const float inv = 1.0f / sqrtf(total / float(width) + 1e-6f);
    const size_t groups = width / 32;
    const bool do_q8 = q8_xq != nullptr && row >= q8_row_offset;
    for (size_t base = 0; base < width; base += 256) {
        const size_t i = base + threadIdx.x;
        const float val = in[i] * inv * weight[i];
        dst[i] = val;
        if (do_q8) {
            dflash2_warp_store_q8(val, lane, row - q8_row_offset, (base >> 5) + warp, q8_vectors, groups, q8_xq, q8_xd);
        }
    }
}

// Final RMSNorm for E2 multi-slot batch: gathers only non-anchor rows (`meta->gamma_src_row[blockIdx.x]`),
// writes packed normalized vectors to `out + blockIdx.x * width`, and optionally quantizes into Q8_0 staging.
__global__ void __launch_bounds__(256) dflash2_rmsnorm_batch_pack_kernel(
    const float* x, const float* weight, const DFlash2BatchMeta* meta, size_t width, float* out,
    uint32_t* q8_xq = nullptr, float* q8_xd = nullptr, size_t q8_vectors = 0) { SD_KERNEL_ACQUIRE;
    const size_t dst_row = blockIdx.x;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const size_t groups = width / 32;
    float* dst = out + dst_row * width;
    if (dst_row >= size_t(meta->total_gamma)) {
        for (size_t base = 0; base < width; base += 256) {
            const size_t i = base + threadIdx.x;
            dst[i] = 0.0f;
            if (q8_xq) {
                dflash2_warp_store_q8(0.0f, lane, dst_row, (base >> 5) + warp, q8_vectors, groups, q8_xq, q8_xd);
            }
        }
        return;
    }
    const size_t src_row = size_t(meta->gamma_src_row[dst_row]);
    const float* in = x + src_row * width;
    float sq = 0.0f;
    for (size_t i = threadIdx.x; i < width; i += 256) {
        const float v = in[i];
        sq = fmaf(v, v, sq);
    }
    sq = wave_reduce_add<32>(sq);
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    const float total = ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]))
                      + ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
    const float inv = 1.0f / sqrtf(total / float(width) + 1e-6f);
    for (size_t base = 0; base < width; base += 256) {
        const size_t i = base + threadIdx.x;
        const float val = in[i] * inv * weight[i];
        dst[i] = val;
        if (q8_xq) {
            dflash2_warp_store_q8(val, lane, dst_row, (base >> 5) + warp, q8_vectors, groups, q8_xq, q8_xd);
        }
    }
}

// (`width`: the drafter's hidden width; `groups`: its conv groups, width / 16)
__global__ void __launch_bounds__(256) dflash2_conv_kernel(
    const float* x, const float* dyn, const float* base_kernel, int stage, float* out, size_t width, size_t groups,
    uint32_t* q8_xq = nullptr, float* q8_xd = nullptr, size_t q8_vectors = 0) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    const size_t g = c / 16;
    const size_t base_stage = size_t(stage) * 2 * width;
    const size_t dyn_stage = (t * 2 + size_t(stage)) * 2 * groups;
    const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
    float val = w0 * x[t * width + c];
    if (t > 0) {
        const float w1 = base_kernel[base_stage + width + c] + dyn[dyn_stage + groups + g];
        val = fmaf(w1, x[(t - 1) * width + c], val);
    }
    if (out) out[t * width + c] = val;
    if (q8_xq) {
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        dflash2_warp_store_q8(val, lane, t, size_t(blockIdx.x) * 8 + warp, q8_vectors, width / 32, q8_xq, q8_xd);
    }
}

// Fused post-branch dynamic causal conv (stage=1) + residual add into `hidden`.
__global__ void __launch_bounds__(256) dflash2_conv_add_kernel(
    const float* x, const float* dyn, const float* base_kernel, float* hidden, size_t width, size_t groups) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    const size_t g = c / 16;
    const size_t base_stage = 2 * width;
    const size_t dyn_stage = (t * 2 + 1) * 2 * groups;
    const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
    float val = w0 * x[t * width + c];
    if (t > 0) {
        const float w1 = base_kernel[base_stage + width + c] + dyn[dyn_stage + groups + g];
        val = fmaf(w1, x[(t - 1) * width + c], val);
    }
    hidden[t * width + c] += val;
}

// Slot-isolated 2-tap dynamic causal conv for E2 multi-slot batch (never reads across slot boundaries).
__global__ void __launch_bounds__(256) dflash2_conv_batch_kernel(
    const float* x, const float* dyn, const float* base_kernel, const DFlash2BatchMeta* meta,
    int stage, float* out, size_t width, size_t groups,
    uint32_t* q8_xq = nullptr, float* q8_xd = nullptr, size_t q8_vectors = 0) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    if (t >= size_t(meta->total_rows)) {
        if (out) out[t * width + c] = 0.0f;
        if (q8_xq) {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            dflash2_warp_store_q8(0.0f, lane, t, size_t(blockIdx.x) * 8 + warp, q8_vectors, width / 32, q8_xq, q8_xd);
        }
        return;
    }
    const uint32_t local_t = meta->row_local_t[t];
    const size_t g = c / 16;
    const size_t base_stage = size_t(stage) * 2 * width;
    const size_t dyn_stage = (t * 2 + size_t(stage)) * 2 * groups;
    const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
    float val = w0 * x[t * width + c];
    if (local_t > 0) {
        const float w1 = base_kernel[base_stage + width + c] + dyn[dyn_stage + groups + g];
        val = fmaf(w1, x[(t - 1) * width + c], val);
    }
    if (out) out[t * width + c] = val;
    if (q8_xq) {
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        dflash2_warp_store_q8(val, lane, t, size_t(blockIdx.x) * 8 + warp, q8_vectors, width / 32, q8_xq, q8_xd);
    }
}

// Slot-isolated post-branch dynamic causal conv (stage=1) + residual add into `hidden`.
__global__ void __launch_bounds__(256) dflash2_conv_add_batch_kernel(
    const float* x, const float* dyn, const float* base_kernel, const DFlash2BatchMeta* meta,
    float* hidden, size_t width, size_t groups) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    if (t >= size_t(meta->total_rows)) return;
    const uint32_t local_t = meta->row_local_t[t];
    const size_t g = c / 16;
    const size_t base_stage = 2 * width;
    const size_t dyn_stage = (t * 2 + 1) * 2 * groups;
    const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
    float val = w0 * x[t * width + c];
    if (local_t > 0) {
        const float w1 = base_kernel[base_stage + width + c] + dyn[dyn_stage + groups + g];
        val = fmaf(w1, x[(t - 1) * width + c], val);
    }
    hidden[t * width + c] += val;
}

#if defined(__HIPCC__)
// Fused TP=2 All-Reduce (SumLink) + 2-tap dynamic causal conv (stage=1) + residual add into `hidden`.
// Single block of width / 4 threads (1 float4/thread across the hidden width: 640 for 2560, 512 for 2048; looping
// t = 0..block_size-1, block_size <= 8).
// Deterministic addition order (part 0: own+theirs, part 1: theirs+own) keeps `hidden` bit-identical on both GPUs.
__global__ void __launch_bounds__(640) dflash2_sum_conv_add_kernel(
    const float* branch_out, const float* dyn, const float* base_kernel, float* hidden,
    uint32_t block_size, uint32_t part,
    uint32_t* state, uint32_t* peer_flag, float* peer_inbox, const float* inbox,
    size_t capacity, uint64_t timeout, size_t width, size_t groups) { SD_KERNEL_ACQUIRE;
    __shared__ uint32_t sent;
    const uint32_t col4 = threadIdx.x;
    const uint32_t col = col4 * 4u;
    const uint32_t g = col / 16u;
    if (!threadIdx.x) sent = state[0] + 1;
    __syncthreads();
    const uint32_t next = sent;
    const size_t slot = size_t(next & 1u) * capacity;
    for (uint32_t t = 0; t < block_size; ++t) {
        const size_t idx = size_t(t) * width + col;
        const float4 own_v = *reinterpret_cast<const float4*>(branch_out + idx);
        uint64_t lo, hi;
        memcpy(&lo, &own_v.x, 8);
        memcpy(&hi, &own_v.z, 8);
        link_send64(peer_inbox + slot + idx, lo);
        link_send64(peer_inbox + slot + idx + 2, hi);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (!threadIdx.x) {
        state[0] = next;
        __threadfence_system();
        peer_store(peer_flag, next);
        const uint64_t start = peer_clock();
        while (int32_t(peer_flag_load(state + 1) - next) < 0) {
            if (peer_clock() - start > timeout) { state[2] = next; break; }
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    const size_t base_stage = 2 * width;
    const float4 bw0 = *reinterpret_cast<const float4*>(base_kernel + base_stage + col);
    const float4 bw1 = *reinterpret_cast<const float4*>(base_kernel + base_stage + width + col);
    float4 prev = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t t = 0; t < block_size; ++t) {
        const size_t idx = size_t(t) * width + col;
        const float4 own_v = *reinterpret_cast<const float4*>(branch_out + idx);
        const uint64_t rlo = link_load64(inbox + slot + idx);
        const uint64_t rhi = link_load64(inbox + slot + idx + 2);
        float4 theirs;
        memcpy(&theirs.x, &rlo, 8);
        memcpy(&theirs.z, &rhi, 8);
        const float4 cur = part == 0
            ? make_float4(own_v.x + theirs.x, own_v.y + theirs.y, own_v.z + theirs.z, own_v.w + theirs.w)
            : make_float4(theirs.x + own_v.x, theirs.y + own_v.y, theirs.z + own_v.z, theirs.w + own_v.w);
        const size_t dyn_stage = (size_t(t) * 2 + 1) * 2 * groups;
        const float d0 = dyn[dyn_stage + g];
        float4 val = make_float4(
            (bw0.x + d0) * cur.x, (bw0.y + d0) * cur.y, (bw0.z + d0) * cur.z, (bw0.w + d0) * cur.w);
        if (t > 0) {
            const float d1 = dyn[dyn_stage + groups + g];
            val.x = fmaf(bw1.x + d1, prev.x, val.x);
            val.y = fmaf(bw1.y + d1, prev.y, val.y);
            val.z = fmaf(bw1.z + d1, prev.z, val.z);
            val.w = fmaf(bw1.w + d1, prev.w, val.w);
        }
        float4* dst = reinterpret_cast<float4*>(hidden + idx);
        float4 h = *dst;
        h.x += val.x; h.y += val.y; h.z += val.z; h.w += val.w;
        *dst = h;
        prev = cur;
    }
}

// Slot-isolated TP=2 All-Reduce (SumLink) + 2-tap dynamic causal conv (stage=1) + residual add for E2 batch.
// Fixed-grid graph safe: reads live `meta->total_rows` inside the kernel for both send and receive loops while
// unconditionally executing the single SumLink barrier across all threads.
// Multi-block 1-row/block TP=2 AllReduce + 2-tap causal conv + residual add for DFlash2 batch (`gridDim.x = b_pad <= 64`).
// Spreads all `total_rows` across CUs in parallel with exact 0-ULP parity vs serial 1-block execution.
__global__ void __launch_bounds__(640) dflash2_sum_conv_add_batch_kernel(
    const float* branch_out, const float* dyn, const float* base_kernel, const DFlash2BatchMeta* meta,
    float* hidden, uint32_t max_rows, uint32_t part,
    uint32_t* state, uint32_t* peer_flag, float* peer_inbox, const float* inbox,
    size_t capacity, uint64_t timeout, size_t width, size_t groups) { SD_KERNEL_ACQUIRE;
    __shared__ uint32_t sent;
    const uint32_t col4 = threadIdx.x;
    const uint32_t col = col4 * 4u;
    const uint32_t g = col / 16u;
    const uint32_t total_rows = meta->total_rows < max_rows ? meta->total_rows : max_rows;
    if (!threadIdx.x) sent = state[0] + 1;
    __syncthreads();
    const uint32_t next = sent;
    const size_t slot = size_t(next & 1u) * capacity;
    for (uint32_t t = blockIdx.x; t < total_rows; t += gridDim.x) {
        const size_t idx = size_t(t) * width + col;
        const float4 own_v = *reinterpret_cast<const float4*>(branch_out + idx);
        uint64_t lo, hi;
        memcpy(&lo, &own_v.x, 8);
        memcpy(&hi, &own_v.z, 8);
        link_send64(peer_inbox + slot + idx, lo);
        link_send64(peer_inbox + slot + idx + 2, hi);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (!threadIdx.x) {
        if (gridDim.x > 1u) {
            if (atomicAdd(state + 3, 1u) == gridDim.x - 1u) {
                state[3] = 0;
                state[0] = next;
                __threadfence_system();
                peer_store(peer_flag, next);
            }
        } else {
            state[0] = next;
            __threadfence_system();
            peer_store(peer_flag, next);
        }
        const uint64_t start = peer_clock();
        while (int32_t(peer_flag_load(state + 1) - next) < 0) {
            if (peer_clock() - start > timeout) { state[2] = next; break; }
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    const size_t base_stage = 2 * width;
    const float4 bw0 = *reinterpret_cast<const float4*>(base_kernel + base_stage + col);
    const float4 bw1 = *reinterpret_cast<const float4*>(base_kernel + base_stage + width + col);
    for (uint32_t t = blockIdx.x; t < total_rows; t += gridDim.x) {
        const size_t idx = size_t(t) * width + col;
        const float4 own_v = *reinterpret_cast<const float4*>(branch_out + idx);
        const uint64_t rlo = link_load64(inbox + slot + idx);
        const uint64_t rhi = link_load64(inbox + slot + idx + 2);
        float4 theirs;
        memcpy(&theirs.x, &rlo, 8);
        memcpy(&theirs.z, &rhi, 8);
        const float4 cur = part == 0
            ? make_float4(own_v.x + theirs.x, own_v.y + theirs.y, own_v.z + theirs.z, own_v.w + theirs.w)
            : make_float4(theirs.x + own_v.x, theirs.y + own_v.y, theirs.z + own_v.z, theirs.w + own_v.w);
        const size_t dyn_stage = (size_t(t) * 2 + 1) * 2 * groups;
        const float d0 = dyn[dyn_stage + g];
        float4 val = make_float4(
            (bw0.x + d0) * cur.x, (bw0.y + d0) * cur.y, (bw0.z + d0) * cur.z, (bw0.w + d0) * cur.w);
        if (meta->row_local_t[t] > 0) {
            const size_t pidx = size_t(t - 1u) * width + col;
            const float4 p_own = *reinterpret_cast<const float4*>(branch_out + pidx);
            const uint64_t plo = link_load64(inbox + slot + pidx);
            const uint64_t phi = link_load64(inbox + slot + pidx + 2);
            float4 p_theirs;
            memcpy(&p_theirs.x, &plo, 8);
            memcpy(&p_theirs.z, &phi, 8);
            const float4 prev = part == 0
                ? make_float4(p_own.x + p_theirs.x, p_own.y + p_theirs.y, p_own.z + p_theirs.z, p_own.w + p_theirs.w)
                : make_float4(p_theirs.x + p_own.x, p_theirs.y + p_own.y, p_theirs.z + p_own.z, p_theirs.w + p_own.w);
            const float d1 = dyn[dyn_stage + groups + g];
            val.x = fmaf(bw1.x + d1, prev.x, val.x);
            val.y = fmaf(bw1.y + d1, prev.y, val.y);
            val.z = fmaf(bw1.z + d1, prev.z, val.z);
            val.w = fmaf(bw1.w + d1, prev.w, val.w);
        }
        float4* dst = reinterpret_cast<float4*>(hidden + idx);
        float4 h = *dst;
        h.x += val.x; h.y += val.y; h.z += val.z; h.w += val.w;
        *dst = h;
    }
}
#endif

// Pre-quantize V input vectors (each `cols` floats, cols % 512 == 0) into compact global Q8_0 staging:
// xq_lo / xq_hi laid out as uint4[(gs * V + v) * 16 + sub] and xd as float[(gs * V + v) * 16 + sub],
// where g = gs * 16 + sub. Every 16-lane half-warp loads contiguous 256-byte uint4 lines with zero stride waste.
__global__ void __launch_bounds__(256) dflash2_quantize_q8_kernel(
    const float* input, uint32_t* xq, float* xd, size_t vectors, size_t cols) { SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const size_t total = vectors * groups;
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const size_t v = idx / groups;
    const size_t g = idx % groups;
    const size_t gs = g / 16;
    const size_t sub = g % 16;
    uint32_t words[8];
    float scale = 0.0f;
    gemv_q8_group(input + v * cols + g * 32, words, &scale, nullptr);
    const size_t slot = (gs * vectors + v) * 16 + sub;
    uint4* xq_lo = reinterpret_cast<uint4*>(xq);
    uint4* xq_hi = xq_lo + vectors * groups;
    xq_lo[slot] = make_uint4(words[0], words[1], words[2], words[3]);
    xq_hi[slot] = make_uint4(words[4], words[5], words[6], words[7]);
    xd[slot] = scale;
}

#if defined(__HIPCC__)
// Pre-quantize V input vectors directly into the unified 16-row q8_soa stage layout (matches q8_soa.hpp):
// vectors <= 8 -> per-vector stride_words; vectors > 8 -> 16-vector M-tiles with trailing padding rows zeroed.
__global__ void __launch_bounds__(256) dflash2_quantize_q8_soa16_kernel(
    const float* __restrict__ input, uint32_t* __restrict__ stage, size_t vectors, size_t cols) { SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (vectors <= 8) {
        if (idx >= vectors * groups) return;
        const size_t v = idx / groups;
        const size_t g = idx % groups;
        const size_t stride_words = (groups * 9 + 3) & ~size_t(3);
        uint32_t* xq_v = stage + v * stride_words;
        float* xd_v = reinterpret_cast<float*>(xq_v + groups * 8);
        gemv_q8_group(input + v * cols + g * 32, xq_v + g * 8, xd_v + g, nullptr);
        return;
    }
    const size_t m_tiles = (vectors + 15) / 16;
    const size_t tile_items = size_t(16) * groups;
    if (idx >= m_tiles * tile_items) return;
    const size_t mt = idx / tile_items;
    const size_t rem = idx - mt * tile_items;
    const size_t g = rem / 16;
    const size_t vl = rem % 16;
    const size_t v = mt * 16 + vl;
    uint32_t* stage_mt = stage + mt * (groups * 144u);
    uint32_t* xq = stage_mt + (g * 16 + vl) * 8;
    float* xd = reinterpret_cast<float*>(stage_mt + groups * 128u) + g * 16 + vl;
    if (v < vectors) {
        gemv_q8_group(input + v * cols + g * 32, xq, xd, nullptr);
    } else {
        uint4* dst = reinterpret_cast<uint4*>(xq);
        dst[0] = make_uint4(0u, 0u, 0u, 0u);
        dst[1] = make_uint4(0u, 0u, 0u, 0u);
        *xd = 0.0f;
    }
}

// Expand 16-row SoA Q8_0 tiles (`m.layout == 2`, matching q8_soa.hpp) into dense FP16/FP32 rows for prefill GEMM.
template<bool Half>
__global__ void __launch_bounds__(32) dflash2_expand_q8_soa16_kernel(
    const uint8_t* __restrict__ src, void* __restrict__ dst, size_t units) { SD_KERNEL_ACQUIRE;
    const size_t blk = size_t(blockIdx.x);
    const size_t tile = blk / units;
    const size_t u = blk % units;
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;
    const uint8_t* utb = src + (tile * units + u) * Q8_SOA_UNIT_BYTES;
    const uint32_t dp = *reinterpret_cast<const uint32_t*>(utb + size_t(r) * 4);
    const float scale = gemv_half(half ? (dp >> 16) : (dp & 0xffffu));
    const uint4 qa = *reinterpret_cast<const uint4*>(utb + 64 + size_t(lane) * 16);
    const uint4 qb = *reinterpret_cast<const uint4*>(utb + 576 + size_t(lane) * 16);
    const uint32_t words[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const size_t dst_row = tile * Q8_SOA_TILE_ROWS + size_t(r);
    const size_t g = 2 * u + size_t(half);
    const size_t dst_off = dst_row * (units * 64) + g * 32;
    if constexpr (Half) {
        __half2* out = reinterpret_cast<__half2*>(static_cast<__half*>(dst) + dst_off);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = words[i];
            const float f0 = float(int8_t(w & 255u)) * scale;
            const float f1 = float(int8_t((w >> 8) & 255u)) * scale;
            const float f2 = float(int8_t((w >> 16) & 255u)) * scale;
            const float f3 = float(int8_t((w >> 24) & 255u)) * scale;
            out[i * 2 + 0] = floats_to_half2_rn_sat(f0, f1);
            out[i * 2 + 1] = floats_to_half2_rn_sat(f2, f3);
        }
    } else {
        float4* out = reinterpret_cast<float4*>(static_cast<float*>(dst) + dst_off);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = words[i];
            out[i] = make_float4(
                float(int8_t(w & 255u)) * scale,
                float(int8_t((w >> 8) & 255u)) * scale,
                float(int8_t((w >> 16) & 255u)) * scale,
                float(int8_t((w >> 24) & 255u)) * scale);
        }
    }
}
#endif

// Zero-LDS, zero-barrier Q8_0 GEMV for DFlash2 (V = 1..=8 vectors).
// 16 lanes/row (exact divisor of every DFlash2 group count: 80, 128, 240, 400 -> zero tail waste),
// 2 rows per 16-lane half-warp (4 rows per 32-thread warp), 128 threads/block (16 rows/block).
// Flat scalar fields (no fixed-size arrays) so nvcc keeps the parameter struct in constant memory without an 88-byte per-thread local stack copy.
struct DFlash2Q8List {
    const uint8_t* data0;
    const uint8_t* data1;
    const uint8_t* data2;
    size_t rows0;
    size_t rows1;
    size_t rows2;
    size_t off0;
    size_t off1;
    size_t off2;
    size_t row_bytes;
    unsigned count;
};

__device__ __forceinline__ void dflash2_load_q8_block(const uint8_t* block, float& scale, uint32_t q[8]) {
    scale = gemv_half(*reinterpret_cast<const uint16_t*>(block));
#if defined(__HIPCC__)
    const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(block + 2);
    const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(block + 18);
    q[0] = q0[0]; q[1] = q0[1]; q[2] = q0[2]; q[3] = q0[3];
    q[4] = q1[0]; q[5] = q1[1]; q[6] = q1[2]; q[7] = q1[3];
#else
    const uintptr_t addr = reinterpret_cast<uintptr_t>(block);
    if ((addr & 2u) != 0) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(block + 2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = p[i];
    } else {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(block);
        uint32_t w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = p[i];
        const uint32_t tail = uint32_t(*reinterpret_cast<const uint16_t*>(block + 32));
        #pragma unroll
        for (int i = 0; i < 7; ++i) q[i] = gemv_realign(w[i], w[i + 1], 2);
        q[7] = gemv_realign(w[7], tail, 2);
    }
#endif
}

// Repack native Q8_0 rows (multiple of 4 rows, cols % 512 == 0) into 1088-byte warp-tiled SoA tiles
// (same exact byte count -> zero extra VRAM). Each 1088-byte tile holds 32 lanes' q_lo[32] (uint4),
// q_hi[32] (uint4), and d[32] (uint16_t) for 100% coalesced 128-bit loads with zero shifts.
__global__ void __launch_bounds__(32) dflash2_repack_q8_tile_kernel(
    const uint8_t* src, uint8_t* dst, size_t groups) { SD_KERNEL_ACQUIRE;
    const size_t g_steps = groups / 16;
    const size_t tile_idx = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const size_t rq = tile_idx / (g_steps * 2);
    const size_t rem = tile_idx % (g_steps * 2);
    const size_t gs = rem / 2;
    const size_t k = rem & 1;
    const unsigned hw = lane / 16;
    const unsigned sub = lane % 16;
    const size_t local_row = rq * 4 + hw * 2 + k;
    const size_t g = gs * 16 + sub;
    const uint8_t* blk = src + local_row * (groups * 34) + g * 34;
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk);
    float dummy = 0.0f;
    uint32_t q[8];
    dflash2_load_q8_block(blk, dummy, q);
    uint8_t* out = dst + tile_idx * 1088;
    reinterpret_cast<uint4*>(out)[lane] = make_uint4(q[0], q[1], q[2], q[3]);
    reinterpret_cast<uint4*>(out + 512)[lane] = make_uint4(q[4], q[5], q[6], q[7]);
    reinterpret_cast<uint16_t*>(out + 1024)[lane] = d_bits;
}

// Expand 1088-byte warp-tiled SoA Q8_0 tiles back into dense FP16/FP32 rows for prefill GEMM.
template<bool Half>
__global__ void __launch_bounds__(32) dflash2_expand_q8_soa_kernel(
    const uint8_t* src, void* dst, size_t groups) { SD_KERNEL_ACQUIRE;
    const size_t g_steps = groups / 16;
    const size_t tile_idx = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const size_t rq = tile_idx / (g_steps * 2);
    const size_t rem = tile_idx % (g_steps * 2);
    const size_t gs = rem / 2;
    const size_t k = rem & 1;
    const unsigned hw = lane / 16;
    const unsigned sub = lane % 16;
    const size_t local_row = rq * 4 + hw * 2 + k;
    const size_t g = gs * 16 + sub;
    const uint8_t* tile = src + tile_idx * 1088;
    const uint4 qa = reinterpret_cast<const uint4*>(tile)[lane];
    const uint4 qb = reinterpret_cast<const uint4*>(tile + 512)[lane];
    const float scale = gemv_half(reinterpret_cast<const uint16_t*>(tile + 1024)[lane]);
    const uint32_t words[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const size_t dst_off = local_row * (groups * 32) + g * 32;
    if constexpr (Half) {
        __half2* out = reinterpret_cast<__half2*>(static_cast<__half*>(dst) + dst_off);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = words[i];
            const float f0 = float(int8_t(w & 255u)) * scale;
            const float f1 = float(int8_t((w >> 8) & 255u)) * scale;
            const float f2 = float(int8_t((w >> 16) & 255u)) * scale;
            const float f3 = float(int8_t((w >> 24) & 255u)) * scale;
            out[i * 2 + 0] = floats_to_half2_rn_sat(f0, f1);
            out[i * 2 + 1] = floats_to_half2_rn_sat(f2, f3);
        }
    } else {
        float4* out = reinterpret_cast<float4*>(static_cast<float*>(dst) + dst_off);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = words[i];
            out[i] = make_float4(
                float(int8_t(w & 255u)) * scale,
                float(int8_t((w >> 8) & 255u)) * scale,
                float(int8_t((w >> 16) & 255u)) * scale,
                float(int8_t((w >> 24) & 255u)) * scale);
        }
    }
}

template<int V>
__global__ void __launch_bounds__(64) dflash2_q8_soa_gemv_kernel(
    DFlash2Q8List list, const uint32_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ output, size_t cols, size_t output_stride,
    size_t stage_vectors, size_t first_vector) {
    SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const size_t g_steps = groups / 16;
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned hw = lane / 16;
    const unsigned sub = lane % 16;
    size_t rq = size_t(blockIdx.x) * 2 + warp;
    const uint8_t* tile_base = nullptr;
    size_t out_row0 = 0;
    const size_t m0 = list.rows0 / 4;
    const size_t m1 = list.rows1 / 4;
    const size_t m2 = list.rows2 / 4;
    if (list.count > 0 && rq < m0) {
        tile_base = list.data0 + rq * (g_steps * 2 * 1088);
        out_row0 = list.off0 + rq * 4 + hw * 2;
    } else if (list.count > 1 && rq - m0 < m1) {
        const size_t r = rq - m0;
        tile_base = list.data1 + r * (g_steps * 2 * 1088);
        out_row0 = list.off1 + r * 4 + hw * 2;
    } else if (list.count > 2 && rq - m0 - m1 < m2) {
        const size_t r = rq - m0 - m1;
        tile_base = list.data2 + r * (g_steps * 2 * 1088);
        out_row0 = list.off2 + r * 4 + hw * 2;
    }
    if (!tile_base) return;
    const size_t out_row1 = out_row0 + 1;

    float sum0[V], sum1[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) { sum0[v] = 0.0f; sum1[v] = 0.0f; }

    const uint4* xq_lo = reinterpret_cast<const uint4*>(xq);
    const uint4* xq_hi = xq_lo + stage_vectors * groups;

    for (size_t gs = 0; gs < g_steps; ++gs) {
        const uint8_t* tile0 = tile_base + (gs * 2) * 1088;
        const uint8_t* tile1 = tile0 + 1088;
        const uint4 q0a = reinterpret_cast<const uint4*>(tile0)[lane];
        const uint4 q0b = reinterpret_cast<const uint4*>(tile0 + 512)[lane];
        const float d0 = gemv_half(reinterpret_cast<const uint16_t*>(tile0 + 1024)[lane]);
        const uint4 q1a = reinterpret_cast<const uint4*>(tile1)[lane];
        const uint4 q1b = reinterpret_cast<const uint4*>(tile1 + 512)[lane];
        const float d1 = gemv_half(reinterpret_cast<const uint16_t*>(tile1 + 1024)[lane]);

        const size_t gs_base = gs * stage_vectors * 16 + sub;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const size_t slot = gs_base + (first_vector + size_t(v)) * 16;
            const uint4 xa = xq_lo[slot];
            const uint4 xb = xq_hi[slot];
            const float xvd = xd[slot];
            int s0 = 0, s1 = 0;
            s0 = gemv_dot_s8s8(q0a.x, xa.x, s0); s1 = gemv_dot_s8s8(q1a.x, xa.x, s1);
            s0 = gemv_dot_s8s8(q0a.y, xa.y, s0); s1 = gemv_dot_s8s8(q1a.y, xa.y, s1);
            s0 = gemv_dot_s8s8(q0a.z, xa.z, s0); s1 = gemv_dot_s8s8(q1a.z, xa.z, s1);
            s0 = gemv_dot_s8s8(q0a.w, xa.w, s0); s1 = gemv_dot_s8s8(q1a.w, xa.w, s1);
            s0 = gemv_dot_s8s8(q0b.x, xb.x, s0); s1 = gemv_dot_s8s8(q1b.x, xb.x, s1);
            s0 = gemv_dot_s8s8(q0b.y, xb.y, s0); s1 = gemv_dot_s8s8(q1b.y, xb.y, s1);
            s0 = gemv_dot_s8s8(q0b.z, xb.z, s0); s1 = gemv_dot_s8s8(q1b.z, xb.z, s1);
            s0 = gemv_dot_s8s8(q0b.w, xb.w, s0); s1 = gemv_dot_s8s8(q1b.w, xb.w, s1);
            sum0[v] = fmaf(d0 * xvd, float(s0), sum0[v]);
            sum1[v] = fmaf(d1 * xvd, float(s1), sum1[v]);
        }
    }

    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const size_t out_v = first_vector + size_t(v);
        float t0 = sum0[v];
        t0 += __shfl_xor(t0, 8, 32);
        t0 += __shfl_xor(t0, 4, 32);
        t0 += __shfl_xor(t0, 2, 32);
        t0 += __shfl_xor(t0, 1, 32);
        if (sub == 0) output[out_v * output_stride + out_row0] = t0;
        float t1 = sum1[v];
        t1 += __shfl_xor(t1, 8, 32);
        t1 += __shfl_xor(t1, 4, 32);
        t1 += __shfl_xor(t1, 2, 32);
        t1 += __shfl_xor(t1, 1, 32);
        if (sub == 0) output[out_v * output_stride + out_row1] = t1;
    }
}

// Wide tiled SoA Q8_0 GEMV for 9..=64 vectors: 4 waves/WG (128 threads = 16 rows/WG, 0 B LDS)
// tiled across blockIdx.y (8 vectors per y-tile), 0 B spill, 0-ULP identical to `dflash2_q8_soa_gemv_kernel`.
__global__ void __launch_bounds__(128) dflash2_q8_soa_gemv_wide_kernel(
    DFlash2Q8List list, const uint32_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ output, size_t cols, size_t output_stride, size_t stage_vectors) {
    SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const size_t g_steps = groups / 16;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned hw = lane >> 4;
    const unsigned sub = lane & 15u;
    const size_t rq = size_t(blockIdx.x) * 4u + warp;
    const size_t v0 = size_t(blockIdx.y) * 8u;
    if (v0 >= stage_vectors) return;
    const uint8_t* tile_base = nullptr;
    size_t out_row0 = 0;
    const size_t m0 = list.rows0 / 4;
    const size_t m1 = list.rows1 / 4;
    const size_t m2 = list.rows2 / 4;
    if (list.count > 0 && rq < m0) {
        tile_base = list.data0 + rq * (g_steps * 2 * 1088);
        out_row0 = list.off0 + rq * 4 + hw * 2;
    } else if (list.count > 1 && rq - m0 < m1) {
        const size_t r = rq - m0;
        tile_base = list.data1 + r * (g_steps * 2 * 1088);
        out_row0 = list.off1 + r * 4 + hw * 2;
    } else if (list.count > 2 && rq - m0 - m1 < m2) {
        const size_t r = rq - m0 - m1;
        tile_base = list.data2 + r * (g_steps * 2 * 1088);
        out_row0 = list.off2 + r * 4 + hw * 2;
    }
    if (!tile_base) return;
    const size_t out_row1 = out_row0 + 1;
    const size_t v_rem = stage_vectors - v0;
    const int v_cnt = v_rem < 8 ? int(v_rem) : 8;

    float sum0[8], sum1[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) { sum0[v] = 0.0f; sum1[v] = 0.0f; }

    const uint4* xq_lo = reinterpret_cast<const uint4*>(xq);
    const uint4* xq_hi = xq_lo + stage_vectors * groups;

    for (size_t gs = 0; gs < g_steps; ++gs) {
        const uint8_t* tile0 = tile_base + (gs * 2) * 1088;
        const uint8_t* tile1 = tile0 + 1088;
        const uint4 q0a = reinterpret_cast<const uint4*>(tile0)[lane];
        const uint4 q0b = reinterpret_cast<const uint4*>(tile0 + 512)[lane];
        const float d0 = gemv_half(reinterpret_cast<const uint16_t*>(tile0 + 1024)[lane]);
        const uint4 q1a = reinterpret_cast<const uint4*>(tile1)[lane];
        const uint4 q1b = reinterpret_cast<const uint4*>(tile1 + 512)[lane];
        const float d1 = gemv_half(reinterpret_cast<const uint16_t*>(tile1 + 1024)[lane]);

        const size_t gs_base = gs * stage_vectors * 16 + sub;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            if (v < v_cnt) {
                const size_t slot = gs_base + (v0 + size_t(v)) * 16;
                const uint4 xa = xq_lo[slot];
                const uint4 xb = xq_hi[slot];
                const float xvd = xd[slot];
                int s0 = 0, s1 = 0;
                s0 = gemv_dot_s8s8(q0a.x, xa.x, s0); s1 = gemv_dot_s8s8(q1a.x, xa.x, s1);
                s0 = gemv_dot_s8s8(q0a.y, xa.y, s0); s1 = gemv_dot_s8s8(q1a.y, xa.y, s1);
                s0 = gemv_dot_s8s8(q0a.z, xa.z, s0); s1 = gemv_dot_s8s8(q1a.z, xa.z, s1);
                s0 = gemv_dot_s8s8(q0a.w, xa.w, s0); s1 = gemv_dot_s8s8(q1a.w, xa.w, s1);
                s0 = gemv_dot_s8s8(q0b.x, xb.x, s0); s1 = gemv_dot_s8s8(q1b.x, xb.x, s1);
                s0 = gemv_dot_s8s8(q0b.y, xb.y, s0); s1 = gemv_dot_s8s8(q1b.y, xb.y, s1);
                s0 = gemv_dot_s8s8(q0b.z, xb.z, s0); s1 = gemv_dot_s8s8(q1b.z, xb.z, s1);
                s0 = gemv_dot_s8s8(q0b.w, xb.w, s0); s1 = gemv_dot_s8s8(q1b.w, xb.w, s1);
                sum0[v] = fmaf(d0 * xvd, float(s0), sum0[v]);
                sum1[v] = fmaf(d1 * xvd, float(s1), sum1[v]);
            }
        }
    }

    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        if (v < v_cnt) {
            const size_t out_v = v0 + size_t(v);
            float t0 = sum0[v];
            t0 += __shfl_xor(t0, 8, 32);
            t0 += __shfl_xor(t0, 4, 32);
            t0 += __shfl_xor(t0, 2, 32);
            t0 += __shfl_xor(t0, 1, 32);
            if (sub == 0) output[out_v * output_stride + out_row0] = t0;
            float t1 = sum1[v];
            t1 += __shfl_xor(t1, 8, 32);
            t1 += __shfl_xor(t1, 4, 32);
            t1 += __shfl_xor(t1, 2, 32);
            t1 += __shfl_xor(t1, 1, 32);
            if (sub == 0) output[out_v * output_stride + out_row1] = t1;
        }
    }
}

template<int V>
__global__ void __launch_bounds__(128) dflash2_q8_gemv_kernel(
    DFlash2Q8List list, const uint32_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ output, size_t cols, size_t output_stride,
    size_t stage_vectors, size_t first_vector) {
    SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const unsigned half_warp = threadIdx.x / 16;
    const unsigned lane = threadIdx.x % 16;
    const size_t base_r = (size_t(blockIdx.x) * 8 + half_warp) * 2;

    auto resolve_row = [&](size_t r_idx, const uint8_t*& ptr, size_t& out_r) {
        if (list.count > 0 && r_idx < list.rows0) {
            ptr = list.data0 + r_idx * list.row_bytes;
            out_r = list.off0 + r_idx;
        } else if (list.count > 1 && r_idx - list.rows0 < list.rows1) {
            const size_t r = r_idx - list.rows0;
            ptr = list.data1 + r * list.row_bytes;
            out_r = list.off1 + r;
        } else if (list.count > 2 && r_idx - list.rows0 - list.rows1 < list.rows2) {
            const size_t r = r_idx - list.rows0 - list.rows1;
            ptr = list.data2 + r * list.row_bytes;
            out_r = list.off2 + r;
        }
    };
    const uint8_t *row_ptr0 = nullptr, *row_ptr1 = nullptr;
    size_t out_row0 = 0, out_row1 = 0;
    resolve_row(base_r, row_ptr0, out_row0);
    resolve_row(base_r + 1, row_ptr1, out_row1);
    if (!row_ptr0) return;
    const bool has1 = row_ptr1 != nullptr;

    float sum0[V], sum1[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) { sum0[v] = 0.0f; sum1[v] = 0.0f; }

    const uint4* xq_lo = reinterpret_cast<const uint4*>(xq);
    const uint4* xq_hi = xq_lo + stage_vectors * groups;
    const size_t g_steps = groups / 16;
    for (size_t gs = 0; gs < g_steps; ++gs) {
        const size_t g = gs * 16 + lane;
        float d0 = 0.0f, d1 = 0.0f;
        uint32_t q0[8], q1[8];
        dflash2_load_q8_block(row_ptr0 + g * 34, d0, q0);
        if (has1) dflash2_load_q8_block(row_ptr1 + g * 34, d1, q1);

        const size_t gs_base = gs * stage_vectors * 16 + lane;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const size_t slot = gs_base + (first_vector + size_t(v)) * 16;
            const uint4 xa = xq_lo[slot];
            const uint4 xb = xq_hi[slot];
            const float xv_d = xd[slot];
            int s0 = 0, s1 = 0;
            s0 = gemv_dot_s8s8(q0[0], xa.x, s0);
            s0 = gemv_dot_s8s8(q0[1], xa.y, s0);
            s0 = gemv_dot_s8s8(q0[2], xa.z, s0);
            s0 = gemv_dot_s8s8(q0[3], xa.w, s0);
            s0 = gemv_dot_s8s8(q0[4], xb.x, s0);
            s0 = gemv_dot_s8s8(q0[5], xb.y, s0);
            s0 = gemv_dot_s8s8(q0[6], xb.z, s0);
            s0 = gemv_dot_s8s8(q0[7], xb.w, s0);
            sum0[v] = fmaf(d0 * xv_d, float(s0), sum0[v]);
            if (has1) {
                s1 = gemv_dot_s8s8(q1[0], xa.x, s1);
                s1 = gemv_dot_s8s8(q1[1], xa.y, s1);
                s1 = gemv_dot_s8s8(q1[2], xa.z, s1);
                s1 = gemv_dot_s8s8(q1[3], xa.w, s1);
                s1 = gemv_dot_s8s8(q1[4], xb.x, s1);
                s1 = gemv_dot_s8s8(q1[5], xb.y, s1);
                s1 = gemv_dot_s8s8(q1[6], xb.z, s1);
                s1 = gemv_dot_s8s8(q1[7], xb.w, s1);
                sum1[v] = fmaf(d1 * xv_d, float(s1), sum1[v]);
            }
        }
    }

    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const size_t out_v = first_vector + size_t(v);
        float t0 = sum0[v];
        t0 += __shfl_xor(t0, 8, 32);
        t0 += __shfl_xor(t0, 4, 32);
        t0 += __shfl_xor(t0, 2, 32);
        t0 += __shfl_xor(t0, 1, 32);
        if (lane == 0) output[out_v * output_stride + out_row0] = t0;
        if (has1) {
            float t1 = sum1[v];
            t1 += __shfl_xor(t1, 8, 32);
            t1 += __shfl_xor(t1, 4, 32);
            t1 += __shfl_xor(t1, 2, 32);
            t1 += __shfl_xor(t1, 1, 32);
            if (lane == 0) output[out_v * output_stride + out_row1] = t1;
        }
    }
}

inline bool dflash2_use_soa16(const Device& d, const Matrix* matrices, size_t count) {
#if defined(__HIPCC__)
    if (!d.rdna4 || !d.q8_wide || !count) return false;
    for (size_t i = 0; i < count; ++i) {
        if (matrices[i].kind != 8 || matrices[i].layout != 2 ||
            (matrices[i].rows % Q8_SOA_TILE_ROWS) != 0 || (matrices[i].cols % 256) != 0) {
            return false;
        }
    }
    return true;
#else
    (void)d; (void)matrices; (void)count;
    return false;
#endif
}

void dflash2_repack_matrix_inplace(Device& d, Matrix& m, void* scratch, size_t scratch_bytes) {
    if (m.kind != 8 || m.layout != 0) return;
#if defined(__HIPCC__)
    if (d.rdna4 && (m.rows % Q8_SOA_TILE_ROWS) == 0 && (m.cols % 256) == 0) {
        if (q8_repack_soa_16row(d, const_cast<uint8_t*>(m.data), m.rows, m.cols, scratch, scratch_bytes)) {
            m.layout = 2;
            return;
        }
    }
#endif
    if ((m.rows % 4) != 0 || (m.cols % 512) != 0) return;
    const size_t groups = m.cols / 32;
    const size_t g_steps = groups / 16;
    const size_t quad_bytes = g_steps * 2 * 1088; // == 4 * groups * 34
    const size_t total_quads = m.rows / 4;
    const size_t chunk_quads = std::max<size_t>(1, scratch_bytes / quad_bytes);
    uint8_t* dst_tmp = static_cast<uint8_t*>(scratch);
    uint8_t* data = const_cast<uint8_t*>(m.data);
    for (size_t done = 0; done < total_quads; done += chunk_quads) {
        const size_t nq = std::min(chunk_quads, total_quads - done);
        const size_t off = done * quad_bytes;
        const size_t bytes = nq * quad_bytes;
        dflash2_repack_q8_tile_kernel<<<unsigned(nq * g_steps * 2), 32, 0, d.stream>>>(data + off, dst_tmp, groups);
        check(hipMemcpyAsync(data + off, dst_tmp, bytes, hipMemcpyDeviceToDevice, d.stream));
    }
    check(hipGetLastError());
    m.layout = 1;
}

void dflash2_maybe_repack(Device& d, DFlash2State& s) {
    if (!d.q8_wide || s.weights_repacked) return;
    const auto alloc = d.allocations.find(s.scratch);
    if (alloc == d.allocations.end() || alloc->second < 256 * 1024) return;
    const size_t scratch_bytes = alloc->second;
    dflash2_repack_matrix_inplace(d, s.fc, s.scratch, scratch_bytes);
    for (size_t l = 0; l < dflash2_layers; ++l) {
        auto& ly = s.layers[l];
        dflash2_repack_matrix_inplace(d, ly.attn_kproj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.q_proj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.k_proj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.v_proj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.o_proj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.ffn_kproj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.gate_proj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.up_proj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.down_proj, s.scratch, scratch_bytes);
    }
    dflash2_repack_matrix_inplace(d, s.hidden_proj, s.scratch, scratch_bytes);
    s.weights_repacked = true;
}

void dflash2_project(Device& d, const Matrix* matrices, size_t count, const float* input, float* output,
                     size_t vectors, size_t cols, size_t output_stride, uint32_t* q8_xq, float* q8_xd,
                     bool skip_quantize = false) {
    for (size_t i = 0; i < count; ++i) {
        if (matrices[i].layout == MATRIX_LAYOUT_KQUANT_K16 || dense_ptr_in_any_k16_soa(d, matrices[i].data)) {
            throw std::runtime_error("DFlash2 does not support Marlin-K16 layout (layout=3)");
        }
    }
#if defined(__HIPCC__)
    if (q8_xq && count >= 1 && count <= 3 && vectors >= 1 && vectors <= dflash2_block_max &&
        (cols % 256 == 0) && (skip_quantize || (reinterpret_cast<uintptr_t>(input) % 16 == 0)) &&
        dflash2_use_soa16(d, matrices, count)) {
        bool geom_ok = true;
        for (size_t i = 0; i < count; ++i) {
            if (matrices[i].cols != cols || matrices[i].input_offset != 0) {
                geom_ok = false;
                break;
            }
        }
        if (geom_ok) {
            if (!skip_quantize) {
                const size_t groups = cols / 32;
                const size_t total_items = (vectors <= 8) ? (vectors * groups) : (((vectors + 15) / 16) * size_t(16) * groups);
                dflash2_quantize_q8_soa16_kernel<<<unsigned((total_items + 255) / 256), 256, 0, d.stream>>>(
                    input, q8_xq, vectors, cols);
                check(hipGetLastError());
            }
            FixedGemv fg{};
            fg.count = unsigned(count);
            fg.input_stride = cols;
            fg.output_stride = output_stride;
            for (size_t i = 0; i < count; ++i) {
                fg.items[i].matrix = matrices[i];
            }
            q8_soa_gemv_prestaged(d, fg, vectors, q8_xq, output);
            return;
        }
    }
#endif
    bool all_q8 = d.q8_wide && q8_xq && q8_xd && count >= 1 && count <= 3 && vectors >= 1 && vectors <= dflash2_block_max &&
                  (cols % 512 == 0) && (skip_quantize || (reinterpret_cast<uintptr_t>(input) % 16 == 0));
    for (size_t i = 0; i < count; ++i) {
        if (matrices[i].layout == 2) {
            throw std::runtime_error("DFlash2 16-row SoA matrix (layout=2) requires RDNA4 prestaged Q8 SoA path");
        }
    }
    DFlash2Q8List list{};
    size_t total_rows = 0;
    bool all_soa = true;
    if (all_q8) {
        list.count = unsigned(count);
        list.row_bytes = matrices[0].row_bytes;
        for (size_t i = 0; i < count; ++i) {
            if (matrices[i].kind != 8 || matrices[i].cols != cols || matrices[i].input_offset != 0) {
                all_q8 = false;
                break;
            }
            all_soa &= (matrices[i].layout == 1) && ((matrices[i].rows % 4) == 0);
            if (i == 0) {
                list.data0 = matrices[0].data; list.rows0 = matrices[0].rows; list.off0 = matrices[0].output_offset;
            } else if (i == 1) {
                list.data1 = matrices[1].data; list.rows1 = matrices[1].rows; list.off1 = matrices[1].output_offset;
            } else {
                list.data2 = matrices[2].data; list.rows2 = matrices[2].rows; list.off2 = matrices[2].output_offset;
            }
            total_rows += matrices[i].rows;
        }
    }
    if (!all_q8) {
        gemv_qwen(d, matrices, count, input, output, vectors, cols, output_stride);
        return;
    }
    if (!skip_quantize) {
        const size_t total_groups = vectors * (cols / 32);
        dflash2_quantize_q8_kernel<<<unsigned((total_groups + 255) / 256), 256, 0, d.stream>>>(input, q8_xq, q8_xd, vectors, cols);
    }
    auto launch_q8_chunk = [&](size_t chunk_v, size_t first_v) {
        if (all_soa) {
            const unsigned blocks = unsigned((total_rows + 7) / 8);
            switch (chunk_v) {
                case 1: dflash2_q8_soa_gemv_kernel<1><<<blocks, 64, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 2: dflash2_q8_soa_gemv_kernel<2><<<blocks, 64, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 3: dflash2_q8_soa_gemv_kernel<3><<<blocks, 64, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 4: dflash2_q8_soa_gemv_kernel<4><<<blocks, 64, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 5: dflash2_q8_soa_gemv_kernel<5><<<blocks, 64, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 6: dflash2_q8_soa_gemv_kernel<6><<<blocks, 64, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 7: dflash2_q8_soa_gemv_kernel<7><<<blocks, 64, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 8: dflash2_q8_soa_gemv_kernel<8><<<blocks, 64, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                default: throw std::runtime_error("invalid DFlash2 Q8 SoA chunk");
            }
        } else {
            const unsigned blocks = unsigned((total_rows + 15) / 16);
            switch (chunk_v) {
                case 1: dflash2_q8_gemv_kernel<1><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 2: dflash2_q8_gemv_kernel<2><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 3: dflash2_q8_gemv_kernel<3><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 4: dflash2_q8_gemv_kernel<4><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 5: dflash2_q8_gemv_kernel<5><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 6: dflash2_q8_gemv_kernel<6><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 7: dflash2_q8_gemv_kernel<7><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                case 8: dflash2_q8_gemv_kernel<8><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors, first_v); break;
                default: throw std::runtime_error("invalid DFlash2 Q8 chunk");
            }
        }
    };
    if (vectors <= 8) {
        launch_q8_chunk(vectors, 0);
    } else if (all_soa) {
        const unsigned blocks = unsigned((total_rows + 15) / 16);
        const unsigned v_tiles = unsigned((vectors + 7) / 8);
        dflash2_q8_soa_gemv_wide_kernel<<<dim3(blocks, v_tiles), 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride, vectors);
    } else {
        for (size_t off = 0; off < vectors; off += 8) {
            launch_q8_chunk(std::min<size_t>(8, vectors - off), off);
        }
    }
    check(hipGetLastError());
}

// Precomputed inv_freq[j] / (2*pi) for head_dim=128, theta=10000: pow(10000.0, -2j/128) / (2*pi).
// Avoids slow FP64 pow()/sin()/cos() on RDNA4 while keeping full positional precision for any context length.
__device__ __constant__ double dflash2_rope_inv_freq_turns[64] = {
    1.59154943091895346e-01, 1.37822502603982849e-01, 1.19349370211248862e-01, 1.03352296618434064e-01,
    8.94994016088910133e-02, 7.75032887553740585e-02, 6.71150830052272551e-02, 5.81192674418762462e-02,
    5.03292121044870353e-02, 4.35833021053073297e-02, 3.77415847174197711e-02, 3.26828658723569976e-02,
    2.83021958306233987e-02, 2.45086918620698521e-02, 2.12236527647776604e-02, 1.83789261056796667e-02,
    1.59154943091895339e-02, 1.37822502603982839e-02, 1.19349370211248862e-02, 1.03352296618434061e-02,
    8.94994016088910237e-03, 7.75032887553740550e-03, 6.71150830052272534e-03, 5.81192674418762410e-03,
    5.03292121044870370e-03, 4.35833021053073314e-03, 3.77415847174197719e-03, 3.26828658723569932e-03,
    2.83021958306233987e-03, 2.45086918620698521e-03, 2.12236527647776622e-03, 1.83789261056796667e-03,
    1.59154943091895356e-03, 1.37822502603982878e-03, 1.19349370211248849e-03, 1.03352296618434048e-03,
    8.94994016088910237e-04, 7.75032887553740507e-04, 6.71150830052272599e-04, 5.81192674418762388e-04,
    5.03292121044870326e-04, 4.35833021053073292e-04, 3.77415847174197741e-04, 3.26828658723569922e-04,
    2.83021958306233954e-04, 2.45086918620698543e-04, 2.12236527647776605e-04, 1.83789261056796662e-04,
    1.59154943091895351e-04, 1.37822502603982856e-04, 1.19349370211248862e-04, 1.03352296618434061e-04,
    8.94994016088910182e-05, 7.75032887553740561e-05, 6.71150830052272545e-05, 5.81192674418762388e-05,
    5.03292121044870354e-05, 4.35833021053073225e-05, 3.77415847174197768e-05, 3.26828658723569989e-05,
    2.83021958306233961e-05, 2.45086918620698523e-05, 2.12236527647776592e-05, 1.83789261056796682e-05,
};

// The same for theta=1e7 (Qwen4's drafter): pow(1e7, -2j/128) / (2*pi).
__device__ __constant__ double dflash2_rope_inv_freq_turns_1e7[64] = {
    1.59154943091895346e-01, 1.23721487149281856e-01, 9.61767575989878054e-02, 7.47644480792045707e-02,
    5.81192674418762392e-02, 4.51798860924096241e-02, 3.51212635184104532e-02, 2.73020420770131549e-02,
    2.12236527647776604e-02, 1.64985254732686638e-02, 1.28253767534227073e-02, 9.96999938774813591e-03,
    7.75032887553740550e-03, 6.02483464069259247e-03, 4.68349576264562133e-03, 3.64078582515219148e-03,
    2.83021958306233987e-03, 2.20011373176963107e-03, 1.71029147762584519e-03, 1.32952078622173577e-03,
    1.03352296618434048e-03, 8.03424611860359102e-04, 6.24554197693404762e-04, 4.85506592775687988e-04,
    3.77415847174197687e-04, 2.93389881451163381e-04, 2.28071034066034463e-04, 1.77294446293331759e-04,
    1.37822502603982856e-04, 1.07138393904328890e-04, 8.32856408171724918e-05, 6.47433446922971253e-05,
    5.03292121044870354e-05, 3.91241694894983234e-05, 3.04137611982708567e-05, 2.36425943935687292e-05,
    1.83789261056796682e-05, 1.42871344478979008e-05, 1.11063187021156066e-05, 8.63366377371158032e-06,
    6.71150830052272528e-06, 5.21729185298364294e-06, 4.05574023905914825e-06, 3.15279063357683486e-06,
    2.45086918620698514e-06, 1.90521999904707704e-06, 1.48105140217075146e-06, 1.15131756803364741e-06,
    8.94994016088910195e-07, 6.95737050380479048e-07, 5.40841653207257824e-07, 4.20431388099849427e-07,
    3.26828658723569926e-07, 2.54065170171546513e-07, 1.97501378693023945e-07, 1.53530665219902488e-07,
    1.19349370211248863e-07, 9.27780267832463110e-08, 7.21223935958522206e-08, 5.60654266785325536e-08,
    4.35833021053073290e-08, 3.38801349589979306e-08, 2.63372321368952322e-08, 2.04736432565032194e-08,
};

// (`rope`: 0 theta=1e4, 1 theta=1e7; DFlash2Shape::rope)
__device__ __forceinline__ void dflash2_rope_sincos(size_t pos, unsigned j, float& c, float& s, int rope = 0) {
    const double turns = double(pos) * (rope ? dflash2_rope_inv_freq_turns_1e7[j] : dflash2_rope_inv_freq_turns[j]);
    const float rad = float((turns - floor(turns)) * 6.2831853071795864769);
    __sincosf(rad, &s, &c);
}

// QK-Norm (RMSNorm over 128 dims, no +1) + full head_dim=128 RoPE (`rope`'s theta, rotate_half split at 64).
// Operates in-place on strided rows (e.g. packed QKV stride q_dim + 2*kv_dim). Reads base_pos from params[0] for graph capture.
__global__ void __launch_bounds__(128) dflash2_qk_norm_rope_kernel(
    float* qkv, size_t row_stride, const float* q_norm, const float* k_norm, const uint64_t* params,
    size_t q_heads = dflash2_q_heads, int rope = 0) { SD_KERNEL_ACQUIRE;
    const size_t base_pos = size_t(params[0]);
    const size_t head = blockIdx.x; // 0..q_heads-1: Q heads, q_heads..q_heads+kv_heads-1: K heads
    const size_t row = blockIdx.y;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const bool is_k = head >= q_heads;
    const size_t local_head = is_k ? head - q_heads : head;
    const size_t offset = is_k ? q_dim + local_head * dflash2_head_dim : local_head * dflash2_head_dim;
    float* vec = qkv + row * row_stride + offset;
    const float* norm = is_k ? k_norm : q_norm;
    const float v = vec[t];
    const float sq = wave_reduce_add<32>(v * v);
    __shared__ float warp_sums[4], normed[128];
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    const float total = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
    const float inv = 1.0f / sqrtf(total / 128.0f + 1e-6f);
    normed[t] = v * inv * norm[t];
    __syncthreads();
    const unsigned j = t & 63u;
    float cs, sn;
    dflash2_rope_sincos(base_pos + row, j, cs, sn, rope);
    vec[t] = t < 64u ? fmaf(normed[j], cs, -normed[j + 64u] * sn)
                     : fmaf(normed[j + 64u], cs, normed[j] * sn);
}

// Per-slot QK-Norm + RoPE for E2 multi-slot batch (`pos = meta->slots[s_idx].start_pos + local_t`).
__global__ void __launch_bounds__(128) dflash2_qk_norm_rope_batch_kernel(
    float* qkv, size_t row_stride, const float* q_norm, const float* k_norm, const DFlash2BatchMeta* meta,
    size_t q_heads = dflash2_q_heads, int rope = 0) { SD_KERNEL_ACQUIRE;
    const size_t head = blockIdx.x;
    const size_t row = blockIdx.y;
    if (row >= size_t(meta->total_rows)) return;
    const uint32_t s_idx = meta->row_to_slot[row];
    const uint32_t local_t = meta->row_local_t[row];
    const size_t pos = size_t(meta->slots[s_idx].start_pos) + size_t(local_t);
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const bool is_k = head >= q_heads;
    const size_t local_head = is_k ? head - q_heads : head;
    const size_t offset = is_k ? q_dim + local_head * dflash2_head_dim : local_head * dflash2_head_dim;
    float* vec = qkv + row * row_stride + offset;
    const float* norm = is_k ? k_norm : q_norm;
    const float v = vec[t];
    const float sq = wave_reduce_add<32>(v * v);
    __shared__ float warp_sums[4], normed[128];
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    const float total = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
    const float inv = 1.0f / sqrtf(total / 128.0f + 1e-6f);
    normed[t] = v * inv * norm[t];
    __syncthreads();
    const unsigned j = t & 63u;
    float cs, sn;
    dflash2_rope_sincos(pos, j, cs, sn, rope);
    vec[t] = t < 64u ? fmaf(normed[j], cs, -normed[j + 64u] * sn)
                     : fmaf(normed[j + 64u], cs, normed[j] * sn);
}

// Ingest K/V into the 2048-position FP16 sliding ring: K gets RMSNorm(128) + RoPE, V is written as FP16.
// Grid: dim3(kv_heads, rows), Block: 128.
__global__ void __launch_bounds__(128) dflash2_kv_ring_write_kernel(
    const float* k_src, size_t k_stride, const float* v_src, size_t v_stride,
    const float* k_norm, size_t base_pos, __half* k_ring, __half* v_ring,
    size_t kv_dim = dflash2_kv_dim, int rope = 0) { SD_KERNEL_ACQUIRE;
    const size_t head = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    const size_t pos = base_pos + row;
    const size_t slot = pos % dflash2_window;
    const float* kv_k = k_src + row * k_stride + head * dflash2_head_dim;
    const float* kv_v = v_src + row * v_stride + head * dflash2_head_dim;
    const float vk = kv_k[t];
    const float sq = wave_reduce_add<32>(vk * vk);
    __shared__ float warp_sums[4], normed[128];
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    const float total = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
    const float inv = 1.0f / sqrtf(total / 128.0f + 1e-6f);
    normed[t] = vk * inv * k_norm[t];
    __syncthreads();
    const unsigned j = t & 63u;
    float cs, sn;
    dflash2_rope_sincos(pos, j, cs, sn, rope);
    const float k_rot = t < 64u ? fmaf(normed[j], cs, -normed[j + 64u] * sn)
                                : fmaf(normed[j + 64u], cs, normed[j] * sn);
    k_ring[slot * kv_dim + head * dflash2_head_dim + t] = float_to_half_rn_sat(k_rot);
    v_ring[slot * kv_dim + head * dflash2_head_dim + t] = float_to_half_rn_sat(kv_v[t]);
}

// Batched multi-slot K/V ring scatter for E2 verify commit: reads per-row slot & position from `meta`.
__global__ void __launch_bounds__(128) dflash2_kv_ring_write_batch_kernel(
    const float* k_src, size_t k_stride, const float* v_src, size_t v_stride,
    const float* k_norm, const DFlash2IngestMeta* meta, size_t layer_off,
    size_t kv_dim, int rope) { SD_KERNEL_ACQUIRE;
    const size_t head = blockIdx.x;
    const size_t row = blockIdx.y;
    if (row >= size_t(meta->total_rows)) return;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    const uint32_t s_idx = meta->row_to_slot[row];
    const DFlash2IngestSlotDesc sd = meta->slots[s_idx];
    const size_t pos = size_t(sd.base_pos) + size_t(meta->row_local_t[row]);
    const size_t slot = pos % dflash2_window;
    const float* kv_k = k_src + row * k_stride + head * dflash2_head_dim;
    const float* kv_v = v_src + row * v_stride + head * dflash2_head_dim;
    const float vk = kv_k[t];
    const float sq = wave_reduce_add<32>(vk * vk);
    __shared__ float warp_sums[4], normed[128];
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    const float total = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
    const float inv = 1.0f / sqrtf(total / 128.0f + 1e-6f);
    normed[t] = vk * inv * k_norm[t];
    __syncthreads();
    const unsigned j = t & 63u;
    float cs, sn;
    dflash2_rope_sincos(pos, j, cs, sn, rope);
    const float k_rot = t < 64u ? fmaf(normed[j], cs, -normed[j + 64u] * sn)
                                : fmaf(normed[j + 64u], cs, normed[j] * sn);
    sd.k_ring[layer_off + slot * kv_dim + head * dflash2_head_dim + t] = float_to_half_rn_sat(k_rot);
    sd.v_ring[layer_off + slot * kv_dim + head * dflash2_head_dim + t] = float_to_half_rn_sat(kv_v[t]);
}

__device__ __forceinline__ void dflash2_attn_accum(
    float score, float v0, float v1, float v2, float v3,
    float& m, float& l, float& o0, float& o1, float& o2, float& o3) {
    if (score > m) {
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - score);
        l = fmaf(l, alpha, 1.0f);
        o0 = fmaf(o0, alpha, v0);
        o1 = fmaf(o1, alpha, v1);
        o2 = fmaf(o2, alpha, v2);
        o3 = fmaf(o3, alpha, v3);
        m = score;
    } else {
        const float p = __expf(score - m);
        l += p;
        o0 = fmaf(p, v0, o0);
        o1 = fmaf(p, v1, o1);
        o2 = fmaf(p, v2, o2);
        o3 = fmaf(p, v3, o3);
    }
}

// Sliding-window GQA attention (head_dim=128, sliding_window=2048): non-causal (Qwen3.8's 32 Q / 8 KV) or causal within the
// block (Qwen4's 16 Q / 2 KV: a row sees the block's rows up to its own).
// Reads committed K/V from FP16 ring [ring_begin, ring_end) and ephemeral noise K/V from qkv [start_pos, start_pos + steps).
// Reads {start_pos, ring_begin, ring_end} from params[0..3] so the full 5-layer denoiser can be graph-captured.
// Grid: dim3(q_heads / 2, (steps + 1) / 2), Block: 256 (8 warps of 32 lanes; each block handles 2 Q heads x 2 draft rows = 4 queries
// sharing every FP16 KV ring read, halving KV bandwidth and block-reduction work with zero stack spill).
// Optionally quantizes output directly into Q8_0 staging (q8_xq/q8_xd) for o_proj and skips F32 global output when out == nullptr.
__global__ void __launch_bounds__(256) dflash2_sliding_attention_kernel(
    const float* qkv, size_t qkv_stride, const __half* k_ring, const __half* v_ring,
    const uint64_t* params, size_t steps, float* out,
    uint32_t* q8_xq = nullptr, float* q8_xd = nullptr,
    size_t q_heads = dflash2_q_heads, size_t kv_heads = dflash2_kv_heads, bool causal = false) { SD_KERNEL_ACQUIRE;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const size_t kv_dim = kv_heads * dflash2_head_dim;
    const size_t start_pos = size_t(params[0]);
    const size_t ring_begin = size_t(params[1]);
    const size_t ring_end = size_t(params[2]);
    // (a KV head's Q heads, in pairs: Qwen3.8's 4 a KV head, two blocks; Qwen4's 8, four)
    const size_t q_per_kv = q_heads / kv_heads;
    const size_t pairs = q_per_kv / 2;
    const size_t kv_head = blockIdx.x / pairs;
    const size_t q_pair = blockIdx.x % pairs;
    const size_t q_head0 = kv_head * q_per_kv + q_pair * 2;
    const size_t row0 = size_t(blockIdx.y) * 2;
    const size_t row1 = row0 + 1 < steps ? row0 + 1 : steps - 1;
    const size_t q_pos0 = start_pos + row0;
    const size_t q_pos1 = start_pos + row1;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned d0 = lane * 4;
    const float* q_base0 = qkv + row0 * qkv_stride + q_head0 * dflash2_head_dim + d0;
    const float* q_base1 = qkv + row1 * qkv_stride + q_head0 * dflash2_head_dim + d0;
    float4 qv[4];
    qv[0] = *reinterpret_cast<const float4*>(q_base0);
    qv[1] = *reinterpret_cast<const float4*>(q_base0 + dflash2_head_dim);
    qv[2] = *reinterpret_cast<const float4*>(q_base1);
    qv[3] = *reinterpret_cast<const float4*>(q_base1 + dflash2_head_dim);
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    // Exact sliding window: |q_pos - k_pos| < 2048 -> k_pos in [min_k, q_pos + 2048); causal: k_pos <= q_pos.
    const size_t min_k0 = q_pos0 >= dflash2_window ? q_pos0 - dflash2_window + 1 : 0;
    const size_t min_k1 = q_pos1 >= dflash2_window ? q_pos1 - dflash2_window + 1 : 0;
    const size_t max_k0 = causal ? q_pos0 + 1 : q_pos0 + dflash2_window;
    const size_t max_k1 = causal ? q_pos1 + 1 : q_pos1 + dflash2_window;
    const size_t valid_begin = ring_begin > min_k0 ? ring_begin : min_k0;
    const size_t valid_end = ring_end < max_k1 ? ring_end : max_k1;
    const size_t ctx_count = valid_end > valid_begin ? valid_end - valid_begin : 0;

    float m[4], l[4], o0[4], o1[4], o2[4], o3[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        m[q] = -INFINITY; l[q] = 0.0f;
        o0[q] = 0.0f; o1[q] = 0.0f; o2[q] = 0.0f; o3[q] = 0.0f;
    }

    // 1) Committed FP16 sliding KV ring (4x query reuse per KV read: 2 Q heads x 2 draft rows, 8 warps/block).
    const size_t head_off = kv_head * dflash2_head_dim + d0;
    for (size_t idx = warp; idx < ctx_count; idx += 8) {
        const size_t k_pos = valid_begin + idx;
        const size_t slot = k_pos & (dflash2_window - 1);
        const size_t off = slot * kv_dim + head_off;
        const uint2 kh = *reinterpret_cast<const uint2*>(k_ring + off);
        const uint2 vh = *reinterpret_cast<const uint2*>(v_ring + off);
        __half2 kh0, kh1, vh0, vh1;
        memcpy(&kh0, &kh.x, 4); memcpy(&kh1, &kh.y, 4);
        memcpy(&vh0, &vh.x, 4); memcpy(&vh1, &vh.y, 4);
        const float k0 = __low2float(kh0), k1 = __high2float(kh0), k2 = __low2float(kh1), k3 = __high2float(kh1);
        const float v0 = __low2float(vh0), v1 = __high2float(vh0), v2 = __low2float(vh1), v3 = __high2float(vh1);
        float d_acc[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d_acc[q] = fmaf(qv[q].x, k0, fmaf(qv[q].y, k1, fmaf(qv[q].z, k2, qv[q].w * k3)));
        }
        wave_sums(d_acc);
        if (k_pos >= min_k0 && k_pos < max_k0) {
            dflash2_attn_accum(d_acc[0] * scale, v0, v1, v2, v3, m[0], l[0], o0[0], o1[0], o2[0], o3[0]);
            dflash2_attn_accum(d_acc[1] * scale, v0, v1, v2, v3, m[1], l[1], o0[1], o1[1], o2[1], o3[1]);
        }
        if (k_pos >= min_k1 && k_pos < max_k1) {
            dflash2_attn_accum(d_acc[2] * scale, v0, v1, v2, v3, m[2], l[2], o0[2], o1[2], o2[2], o3[2]);
            dflash2_attn_accum(d_acc[3] * scale, v0, v1, v2, v3, m[3], l[3], o0[3], o1[3], o2[3], o3[3]);
        }
    }

    // 2) Ephemeral noise-block K/V (steps <= 8 -> at most 1 iteration across 8 warps; causal: rows up to q_row).
    const size_t noise_end = causal ? row1 + 1 : steps;
    for (size_t n_row = warp; n_row < noise_end; n_row += 8) {
        const float* base = qkv + n_row * qkv_stride + q_dim + head_off;
        const float4 kv = *reinterpret_cast<const float4*>(base);
        const float4 vv = *reinterpret_cast<const float4*>(base + kv_dim);
        float d_acc[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d_acc[q] = fmaf(qv[q].x, kv.x, fmaf(qv[q].y, kv.y, fmaf(qv[q].z, kv.z, qv[q].w * kv.w)));
        }
        wave_sums(d_acc);
        if (!causal || n_row <= row0) {
            dflash2_attn_accum(d_acc[0] * scale, vv.x, vv.y, vv.z, vv.w, m[0], l[0], o0[0], o1[0], o2[0], o3[0]);
            dflash2_attn_accum(d_acc[1] * scale, vv.x, vv.y, vv.z, vv.w, m[1], l[1], o0[1], o1[1], o2[1], o3[1]);
        }
        if (!causal || n_row <= row1) {
            dflash2_attn_accum(d_acc[2] * scale, vv.x, vv.y, vv.z, vv.w, m[2], l[2], o0[2], o1[2], o2[2], o3[2]);
            dflash2_attn_accum(d_acc[3] * scale, vv.x, vv.y, vv.z, vv.w, m[3], l[3], o0[3], o1[3], o2[3], o3[3]);
        }
    }

    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float so[8][128];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const size_t q_row = (q < 2) ? row0 : (row0 + 1);
        const size_t q_head = q_head0 + size_t(q & 1);
        if (q_row < steps) {
            if (lane == 0) { sm[warp] = m[q]; sl[warp] = l[q]; }
            so[warp][d0 + 0] = o0[q];
            so[warp][d0 + 1] = o1[q];
            so[warp][d0 + 2] = o2[q];
            so[warp][d0 + 3] = o3[q];
            __syncthreads();
            if (threadIdx.x < 128) {
                const unsigned dim = threadIdx.x;
                float m_all = -INFINITY;
                #pragma unroll
                for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, sm[w]);
                float l_all = 0.0f, acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (sm[w] != -INFINITY) {
                        const float sw = __expf(sm[w] - m_all);
                        l_all = fmaf(sl[w], sw, l_all);
                        acc = fmaf(so[w][dim], sw, acc);
                    }
                }
                const float out_val = l_all > 0.0f ? acc / l_all : 0.0f;
                if (out) out[(q_row * q_heads + q_head) * dflash2_head_dim + dim] = out_val;
                if (q8_xq) {
                    dflash2_warp_store_q8(out_val, dim & 31u, q_row, q_head * 4 + (dim >> 5),
                                          steps, q_dim / 32, q8_xq, q8_xd);
                }
            }
            if (q < 3) __syncthreads();
        }
    }
}

constexpr size_t dflash2_attn_splits = 4;
static_assert(dflash2_attn_splits * dflash2_block_max * dflash2_q_heads * (dflash2_head_dim + 2) <=
                  dflash2_block_max * 3 * dflash2_inter,
              "DFlash2 Split-K=4 attention partials must fit inside idle gate_up + mlp_prod scratch");

// Split-K=4 Pass 1: divides the 2048-position sliding KV ring across 4 Z-blocks (32 warps total per query quad),
// giving 128 blocks on TP=2 (256 on TP=1) to saturate every CU/SM. Split 0 also processes the <= 8 ephemeral
// noise-block K/V rows. Writes unnormalized (O_part, m_part, l_part) into idle gate_up+mlp_prod scratch.
__global__ void __launch_bounds__(256) dflash2_sliding_attention_splitk_kernel(
    const float* qkv, size_t qkv_stride, const __half* k_ring, const __half* v_ring,
    const uint64_t* params, size_t steps,
    float* sp_o, float* sp_m, float* sp_l,
    size_t q_heads = dflash2_q_heads, size_t kv_heads = dflash2_kv_heads, bool causal = false) { SD_KERNEL_ACQUIRE;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const size_t kv_dim = kv_heads * dflash2_head_dim;
    const size_t start_pos = size_t(params[0]);
    const size_t ring_begin = size_t(params[1]);
    const size_t ring_end = size_t(params[2]);
    const size_t q_per_kv = q_heads / kv_heads;
    const size_t pairs = q_per_kv / 2;
    const size_t kv_head = blockIdx.x / pairs;
    const size_t q_pair = blockIdx.x % pairs;
    const size_t q_head0 = kv_head * q_per_kv + q_pair * 2;
    const size_t row0 = size_t(blockIdx.y) * 2;
    const size_t row1 = row0 + 1 < steps ? row0 + 1 : steps - 1;
    const size_t q_pos0 = start_pos + row0;
    const size_t q_pos1 = start_pos + row1;
    const unsigned split = blockIdx.z;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned d0 = lane * 4;
    const float* q_base0 = qkv + row0 * qkv_stride + q_head0 * dflash2_head_dim + d0;
    const float* q_base1 = qkv + row1 * qkv_stride + q_head0 * dflash2_head_dim + d0;
    float4 qv[4];
    qv[0] = *reinterpret_cast<const float4*>(q_base0);
    qv[1] = *reinterpret_cast<const float4*>(q_base0 + dflash2_head_dim);
    qv[2] = *reinterpret_cast<const float4*>(q_base1);
    qv[3] = *reinterpret_cast<const float4*>(q_base1 + dflash2_head_dim);
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const size_t min_k0 = q_pos0 >= dflash2_window ? q_pos0 - dflash2_window + 1 : 0;
    const size_t min_k1 = q_pos1 >= dflash2_window ? q_pos1 - dflash2_window + 1 : 0;
    const size_t max_k0 = causal ? q_pos0 + 1 : q_pos0 + dflash2_window;
    const size_t max_k1 = causal ? q_pos1 + 1 : q_pos1 + dflash2_window;
    const size_t valid_begin = ring_begin > min_k0 ? ring_begin : min_k0;
    const size_t valid_end = ring_end < max_k1 ? ring_end : max_k1;
    const size_t ctx_count = valid_end > valid_begin ? valid_end - valid_begin : 0;

    float m[4], l[4], o0[4], o1[4], o2[4], o3[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        m[q] = -INFINITY; l[q] = 0.0f;
        o0[q] = 0.0f; o1[q] = 0.0f; o2[q] = 0.0f; o3[q] = 0.0f;
    }

    const size_t head_off = kv_head * dflash2_head_dim + d0;
    for (size_t idx = size_t(split) * 8 + warp; idx < ctx_count; idx += dflash2_attn_splits * 8) {
        const size_t k_pos = valid_begin + idx;
        const size_t slot = k_pos & (dflash2_window - 1);
        const size_t off = slot * kv_dim + head_off;
        const uint2 kh = *reinterpret_cast<const uint2*>(k_ring + off);
        const uint2 vh = *reinterpret_cast<const uint2*>(v_ring + off);
        __half2 kh0, kh1, vh0, vh1;
        memcpy(&kh0, &kh.x, 4); memcpy(&kh1, &kh.y, 4);
        memcpy(&vh0, &vh.x, 4); memcpy(&vh1, &vh.y, 4);
        const float k0 = __low2float(kh0), k1 = __high2float(kh0), k2 = __low2float(kh1), k3 = __high2float(kh1);
        const float v0 = __low2float(vh0), v1 = __high2float(vh0), v2 = __low2float(vh1), v3 = __high2float(vh1);
        float d_acc[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d_acc[q] = fmaf(qv[q].x, k0, fmaf(qv[q].y, k1, fmaf(qv[q].z, k2, qv[q].w * k3)));
        }
        wave_sums(d_acc);
        if (k_pos >= min_k0 && k_pos < max_k0) {
            dflash2_attn_accum(d_acc[0] * scale, v0, v1, v2, v3, m[0], l[0], o0[0], o1[0], o2[0], o3[0]);
            dflash2_attn_accum(d_acc[1] * scale, v0, v1, v2, v3, m[1], l[1], o0[1], o1[1], o2[1], o3[1]);
        }
        if (k_pos >= min_k1 && k_pos < max_k1) {
            dflash2_attn_accum(d_acc[2] * scale, v0, v1, v2, v3, m[2], l[2], o0[2], o1[2], o2[2], o3[2]);
            dflash2_attn_accum(d_acc[3] * scale, v0, v1, v2, v3, m[3], l[3], o0[3], o1[3], o2[3], o3[3]);
        }
    }

    if (split == 0) {
        const size_t noise_end = causal ? row1 + 1 : steps;
        for (size_t n_row = warp; n_row < noise_end; n_row += 8) {
            const float* base = qkv + n_row * qkv_stride + q_dim + head_off;
            const float4 kv = *reinterpret_cast<const float4*>(base);
            const float4 vv = *reinterpret_cast<const float4*>(base + kv_dim);
            float d_acc[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                d_acc[q] = fmaf(qv[q].x, kv.x, fmaf(qv[q].y, kv.y, fmaf(qv[q].z, kv.z, qv[q].w * kv.w)));
            }
            wave_sums(d_acc);
            if (!causal || n_row <= row0) {
                dflash2_attn_accum(d_acc[0] * scale, vv.x, vv.y, vv.z, vv.w, m[0], l[0], o0[0], o1[0], o2[0], o3[0]);
                dflash2_attn_accum(d_acc[1] * scale, vv.x, vv.y, vv.z, vv.w, m[1], l[1], o0[1], o1[1], o2[1], o3[1]);
            }
            if (!causal || n_row <= row1) {
                dflash2_attn_accum(d_acc[2] * scale, vv.x, vv.y, vv.z, vv.w, m[2], l[2], o0[2], o1[2], o2[2], o3[2]);
                dflash2_attn_accum(d_acc[3] * scale, vv.x, vv.y, vv.z, vv.w, m[3], l[3], o0[3], o1[3], o2[3], o3[3]);
            }
        }
    }

    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float so[8][128];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const size_t q_row = (q < 2) ? row0 : (row0 + 1);
        const size_t q_head = q_head0 + size_t(q & 1);
        if (q_row < steps) {
            if (lane == 0) { sm[warp] = m[q]; sl[warp] = l[q]; }
            so[warp][d0 + 0] = o0[q];
            so[warp][d0 + 1] = o1[q];
            so[warp][d0 + 2] = o2[q];
            so[warp][d0 + 3] = o3[q];
            __syncthreads();
            if (threadIdx.x < 128) {
                const unsigned dim = threadIdx.x;
                float m_all = -INFINITY;
                #pragma unroll
                for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, sm[w]);
                float l_all = 0.0f, acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (sm[w] != -INFINITY) {
                        const float sw = __expf(sm[w] - m_all);
                        l_all = fmaf(sl[w], sw, l_all);
                        acc = fmaf(so[w][dim], sw, acc);
                    }
                }
                const size_t dst = (size_t(split) * steps + q_row) * q_heads + q_head;
                sp_o[dst * dflash2_head_dim + dim] = acc;
                if (dim == 0) {
                    sp_m[dst] = m_all;
                    sp_l[dst] = l_all;
                }
            }
            if (q < 3) __syncthreads();
        }
    }
}

// Split-K=4 Pass 2: merges the 4 split partials per (q_row, q_head) and optionally quantizes directly into Q8_0 staging.
// Grid: dim3(q_heads, steps), Block: 128 (4 warps of 32 lanes = 1 thread per head dim).
__global__ void __launch_bounds__(128) dflash2_sliding_attention_reduce_kernel(
    const float* sp_o, const float* sp_m, const float* sp_l,
    size_t steps, size_t q_heads, float* out,
    uint32_t* q8_xq = nullptr, float* q8_xd = nullptr,
    const DFlash2BatchMeta* meta = nullptr) { SD_KERNEL_ACQUIRE;
    const size_t q_head = blockIdx.x;
    const size_t q_row = blockIdx.y;
    const unsigned dim = threadIdx.x;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const size_t stride = steps * q_heads;
    const size_t base = q_row * q_heads + q_head;
    if (meta && q_row >= size_t(meta->total_rows)) {
        if (out) out[base * dflash2_head_dim + dim] = 0.0f;
        if (q8_xq) {
            dflash2_warp_store_q8(0.0f, dim & 31u, q_row, q_head * 4 + (dim >> 5),
                                  steps, q_dim / 32, q8_xq, q8_xd);
        }
        return;
    }
    float mk[dflash2_attn_splits], lk[dflash2_attn_splits];
    float m_all = -INFINITY;
    #pragma unroll
    for (size_t s = 0; s < dflash2_attn_splits; ++s) {
        const size_t slot = s * stride + base;
        mk[s] = sp_m[slot];
        lk[s] = sp_l[slot];
        m_all = fmaxf(m_all, mk[s]);
    }
    float l_all = 0.0f, acc = 0.0f;
    #pragma unroll
    for (size_t s = 0; s < dflash2_attn_splits; ++s) {
        if (mk[s] != -INFINITY) {
            const float sw = __expf(mk[s] - m_all);
            l_all = fmaf(lk[s], sw, l_all);
            acc = fmaf(sp_o[(s * stride + base) * dflash2_head_dim + dim], sw, acc);
        }
    }
    const float out_val = l_all > 0.0f ? acc / l_all : 0.0f;
    if (out) out[base * dflash2_head_dim + dim] = out_val;
    if (q8_xq) {
        dflash2_warp_store_q8(out_val, dim & 31u, q_row, q_head * 4 + (dim >> 5),
                              steps, q_dim / 32, q8_xq, q8_xd);
    }
}

// Slot-isolated sliding-window GQA attention (non-split-K fallback) for E2 multi-slot batch.
// Grid: dim3(q_heads / 2, total_pairs), Block: 256. Each block handles 2 Q heads x up to 2 rows within ONE slot.
__global__ void __launch_bounds__(256) dflash2_sliding_attention_batch_kernel(
    const float* qkv, size_t qkv_stride, const DFlash2BatchMeta* meta, size_t layer_off,
    size_t total_rows, float* out, uint32_t* q8_xq = nullptr, float* q8_xd = nullptr,
    size_t q_heads = dflash2_q_heads, size_t kv_heads = dflash2_kv_heads, bool causal = false) { SD_KERNEL_ACQUIRE;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const size_t kv_dim = kv_heads * dflash2_head_dim;
    const size_t pair_idx = blockIdx.y;
    if (pair_idx >= size_t(meta->total_pairs)) return;
    const uint32_t s_idx = meta->pair_slot[pair_idx];
    const size_t local_row0 = size_t(meta->pair_local_row0[pair_idx]);
    const DFlash2BatchSlotDesc sd = meta->slots[s_idx];
    const size_t local_row1 = local_row0 + 1 < size_t(sd.block_size) ? local_row0 + 1 : local_row0;
    const size_t row0 = size_t(sd.row_off) + local_row0;
    const size_t row1 = size_t(sd.row_off) + local_row1;
    const size_t q_pos0 = size_t(sd.start_pos) + local_row0;
    const size_t q_pos1 = size_t(sd.start_pos) + local_row1;
    const __half* k_ring = sd.k_ring + layer_off;
    const __half* v_ring = sd.v_ring + layer_off;
    const size_t ring_begin = size_t(sd.eff_begin);
    const size_t ring_end = size_t(sd.eff_end);

    const size_t q_per_kv = q_heads / kv_heads;
    const size_t pairs = q_per_kv / 2;
    const size_t kv_head = blockIdx.x / pairs;
    const size_t q_pair = blockIdx.x % pairs;
    const size_t q_head0 = kv_head * q_per_kv + q_pair * 2;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned d0 = lane * 4;
    const float* q_base0 = qkv + row0 * qkv_stride + q_head0 * dflash2_head_dim + d0;
    const float* q_base1 = qkv + row1 * qkv_stride + q_head0 * dflash2_head_dim + d0;
    float4 qv[4];
    qv[0] = *reinterpret_cast<const float4*>(q_base0);
    qv[1] = *reinterpret_cast<const float4*>(q_base0 + dflash2_head_dim);
    qv[2] = *reinterpret_cast<const float4*>(q_base1);
    qv[3] = *reinterpret_cast<const float4*>(q_base1 + dflash2_head_dim);
    const float scale = 0.08838834764831845f;
    const size_t min_k0 = q_pos0 >= dflash2_window ? q_pos0 - dflash2_window + 1 : 0;
    const size_t min_k1 = q_pos1 >= dflash2_window ? q_pos1 - dflash2_window + 1 : 0;
    const size_t max_k0 = causal ? q_pos0 + 1 : q_pos0 + dflash2_window;
    const size_t max_k1 = causal ? q_pos1 + 1 : q_pos1 + dflash2_window;
    const size_t valid_begin = ring_begin > min_k0 ? ring_begin : min_k0;
    const size_t valid_end = ring_end < max_k1 ? ring_end : max_k1;
    const size_t ctx_count = valid_end > valid_begin ? valid_end - valid_begin : 0;

    float m[4], l[4], o0[4], o1[4], o2[4], o3[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        m[q] = -INFINITY; l[q] = 0.0f;
        o0[q] = 0.0f; o1[q] = 0.0f; o2[q] = 0.0f; o3[q] = 0.0f;
    }

    const size_t head_off = kv_head * dflash2_head_dim + d0;
    for (size_t idx = warp; idx < ctx_count; idx += 8) {
        const size_t k_pos = valid_begin + idx;
        const size_t slot = k_pos & (dflash2_window - 1);
        const size_t off = slot * kv_dim + head_off;
        const uint2 kh = *reinterpret_cast<const uint2*>(k_ring + off);
        const uint2 vh = *reinterpret_cast<const uint2*>(v_ring + off);
        __half2 kh0, kh1, vh0, vh1;
        memcpy(&kh0, &kh.x, 4); memcpy(&kh1, &kh.y, 4);
        memcpy(&vh0, &vh.x, 4); memcpy(&vh1, &vh.y, 4);
        const float k0 = __low2float(kh0), k1 = __high2float(kh0), k2 = __low2float(kh1), k3 = __high2float(kh1);
        const float v0 = __low2float(vh0), v1 = __high2float(vh0), v2 = __low2float(vh1), v3 = __high2float(vh1);
        float d_acc[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d_acc[q] = fmaf(qv[q].x, k0, fmaf(qv[q].y, k1, fmaf(qv[q].z, k2, qv[q].w * k3)));
        }
        wave_sums(d_acc);
        if (k_pos >= min_k0 && k_pos < max_k0) {
            dflash2_attn_accum(d_acc[0] * scale, v0, v1, v2, v3, m[0], l[0], o0[0], o1[0], o2[0], o3[0]);
            dflash2_attn_accum(d_acc[1] * scale, v0, v1, v2, v3, m[1], l[1], o0[1], o1[1], o2[1], o3[1]);
        }
        if (k_pos >= min_k1 && k_pos < max_k1) {
            dflash2_attn_accum(d_acc[2] * scale, v0, v1, v2, v3, m[2], l[2], o0[2], o1[2], o2[2], o3[2]);
            dflash2_attn_accum(d_acc[3] * scale, v0, v1, v2, v3, m[3], l[3], o0[3], o1[3], o2[3], o3[3]);
        }
    }

    const size_t noise_end = causal ? local_row1 + 1 : size_t(sd.block_size);
    for (size_t n_local = warp; n_local < noise_end; n_local += 8) {
        const size_t n_row = size_t(sd.row_off) + n_local;
        const float* base = qkv + n_row * qkv_stride + q_dim + head_off;
        const float4 kv = *reinterpret_cast<const float4*>(base);
        const float4 vv = *reinterpret_cast<const float4*>(base + kv_dim);
        float d_acc[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d_acc[q] = fmaf(qv[q].x, kv.x, fmaf(qv[q].y, kv.y, fmaf(qv[q].z, kv.z, qv[q].w * kv.w)));
        }
        wave_sums(d_acc);
        if (!causal || n_local <= local_row0) {
            dflash2_attn_accum(d_acc[0] * scale, vv.x, vv.y, vv.z, vv.w, m[0], l[0], o0[0], o1[0], o2[0], o3[0]);
            dflash2_attn_accum(d_acc[1] * scale, vv.x, vv.y, vv.z, vv.w, m[1], l[1], o0[1], o1[1], o2[1], o3[1]);
        }
        if (!causal || n_local <= local_row1) {
            dflash2_attn_accum(d_acc[2] * scale, vv.x, vv.y, vv.z, vv.w, m[2], l[2], o0[2], o1[2], o2[2], o3[2]);
            dflash2_attn_accum(d_acc[3] * scale, vv.x, vv.y, vv.z, vv.w, m[3], l[3], o0[3], o1[3], o2[3], o3[3]);
        }
    }

    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float so[8][128];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const size_t local_q_row = (q < 2) ? local_row0 : (local_row0 + 1);
        const size_t q_head = q_head0 + size_t(q & 1);
        if (local_q_row < size_t(sd.block_size)) {
            const size_t q_row = size_t(sd.row_off) + local_q_row;
            if (lane == 0) { sm[warp] = m[q]; sl[warp] = l[q]; }
            so[warp][d0 + 0] = o0[q];
            so[warp][d0 + 1] = o1[q];
            so[warp][d0 + 2] = o2[q];
            so[warp][d0 + 3] = o3[q];
            __syncthreads();
            if (threadIdx.x < 128) {
                const unsigned dim = threadIdx.x;
                float m_all = -INFINITY;
                #pragma unroll
                for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, sm[w]);
                float l_all = 0.0f, acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (sm[w] != -INFINITY) {
                        const float sw = __expf(sm[w] - m_all);
                        l_all = fmaf(sl[w], sw, l_all);
                        acc = fmaf(so[w][dim], sw, acc);
                    }
                }
                const float out_val = l_all > 0.0f ? acc / l_all : 0.0f;
                if (out) out[(q_row * q_heads + q_head) * dflash2_head_dim + dim] = out_val;
                if (q8_xq) {
                    dflash2_warp_store_q8(out_val, dim & 31u, q_row, q_head * 4 + (dim >> 5),
                                          total_rows, q_dim / 32, q8_xq, q8_xd);
                }
            }
            if (q < 3) __syncthreads();
        }
    }
}

// Slot-isolated Split-K=4 Pass 1 for E2 multi-slot batch.
// Grid: dim3(q_heads / 2, total_pairs, dflash2_attn_splits), Block: 256.
// Reduces via existing `dflash2_sliding_attention_reduce_kernel(..., total_rows, ...)`.
__global__ void __launch_bounds__(256) dflash2_sliding_attention_batch_splitk_kernel(
    const float* qkv, size_t qkv_stride, const DFlash2BatchMeta* meta, size_t layer_off,
    size_t total_rows, float* sp_o, float* sp_m, float* sp_l,
    size_t q_heads = dflash2_q_heads, size_t kv_heads = dflash2_kv_heads, bool causal = false) { SD_KERNEL_ACQUIRE;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const size_t kv_dim = kv_heads * dflash2_head_dim;
    const size_t pair_idx = blockIdx.y;
    if (pair_idx >= size_t(meta->total_pairs)) return;
    const uint32_t s_idx = meta->pair_slot[pair_idx];
    const size_t local_row0 = size_t(meta->pair_local_row0[pair_idx]);
    const DFlash2BatchSlotDesc sd = meta->slots[s_idx];
    const size_t local_row1 = local_row0 + 1 < size_t(sd.block_size) ? local_row0 + 1 : local_row0;
    const size_t row0 = size_t(sd.row_off) + local_row0;
    const size_t row1 = size_t(sd.row_off) + local_row1;
    const size_t q_pos0 = size_t(sd.start_pos) + local_row0;
    const size_t q_pos1 = size_t(sd.start_pos) + local_row1;
    const __half* k_ring = sd.k_ring + layer_off;
    const __half* v_ring = sd.v_ring + layer_off;
    const size_t ring_begin = size_t(sd.eff_begin);
    const size_t ring_end = size_t(sd.eff_end);

    const size_t q_per_kv = q_heads / kv_heads;
    const size_t pairs = q_per_kv / 2;
    const size_t kv_head = blockIdx.x / pairs;
    const size_t q_pair = blockIdx.x % pairs;
    const size_t q_head0 = kv_head * q_per_kv + q_pair * 2;
    const unsigned split = blockIdx.z;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned d0 = lane * 4;
    const float* q_base0 = qkv + row0 * qkv_stride + q_head0 * dflash2_head_dim + d0;
    const float* q_base1 = qkv + row1 * qkv_stride + q_head0 * dflash2_head_dim + d0;
    float4 qv[4];
    qv[0] = *reinterpret_cast<const float4*>(q_base0);
    qv[1] = *reinterpret_cast<const float4*>(q_base0 + dflash2_head_dim);
    qv[2] = *reinterpret_cast<const float4*>(q_base1);
    qv[3] = *reinterpret_cast<const float4*>(q_base1 + dflash2_head_dim);
    const float scale = 0.08838834764831845f;
    const size_t min_k0 = q_pos0 >= dflash2_window ? q_pos0 - dflash2_window + 1 : 0;
    const size_t min_k1 = q_pos1 >= dflash2_window ? q_pos1 - dflash2_window + 1 : 0;
    const size_t max_k0 = causal ? q_pos0 + 1 : q_pos0 + dflash2_window;
    const size_t max_k1 = causal ? q_pos1 + 1 : q_pos1 + dflash2_window;
    const size_t valid_begin = ring_begin > min_k0 ? ring_begin : min_k0;
    const size_t valid_end = ring_end < max_k1 ? ring_end : max_k1;
    const size_t ctx_count = valid_end > valid_begin ? valid_end - valid_begin : 0;

    float m[4], l[4], o0[4], o1[4], o2[4], o3[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        m[q] = -INFINITY; l[q] = 0.0f;
        o0[q] = 0.0f; o1[q] = 0.0f; o2[q] = 0.0f; o3[q] = 0.0f;
    }

    const size_t head_off = kv_head * dflash2_head_dim + d0;
    for (size_t idx = size_t(split) * 8 + warp; idx < ctx_count; idx += dflash2_attn_splits * 8) {
        const size_t k_pos = valid_begin + idx;
        const size_t slot = k_pos & (dflash2_window - 1);
        const size_t off = slot * kv_dim + head_off;
        const uint2 kh = *reinterpret_cast<const uint2*>(k_ring + off);
        const uint2 vh = *reinterpret_cast<const uint2*>(v_ring + off);
        __half2 kh0, kh1, vh0, vh1;
        memcpy(&kh0, &kh.x, 4); memcpy(&kh1, &kh.y, 4);
        memcpy(&vh0, &vh.x, 4); memcpy(&vh1, &vh.y, 4);
        const float k0 = __low2float(kh0), k1 = __high2float(kh0), k2 = __low2float(kh1), k3 = __high2float(kh1);
        const float v0 = __low2float(vh0), v1 = __high2float(vh0), v2 = __low2float(vh1), v3 = __high2float(vh1);
        float d_acc[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d_acc[q] = fmaf(qv[q].x, k0, fmaf(qv[q].y, k1, fmaf(qv[q].z, k2, qv[q].w * k3)));
        }
        wave_sums(d_acc);
        if (k_pos >= min_k0 && k_pos < max_k0) {
            dflash2_attn_accum(d_acc[0] * scale, v0, v1, v2, v3, m[0], l[0], o0[0], o1[0], o2[0], o3[0]);
            dflash2_attn_accum(d_acc[1] * scale, v0, v1, v2, v3, m[1], l[1], o0[1], o1[1], o2[1], o3[1]);
        }
        if (k_pos >= min_k1 && k_pos < max_k1) {
            dflash2_attn_accum(d_acc[2] * scale, v0, v1, v2, v3, m[2], l[2], o0[2], o1[2], o2[2], o3[2]);
            dflash2_attn_accum(d_acc[3] * scale, v0, v1, v2, v3, m[3], l[3], o0[3], o1[3], o2[3], o3[3]);
        }
    }

    if (split == 0) {
        const size_t noise_end = causal ? local_row1 + 1 : size_t(sd.block_size);
        for (size_t n_local = warp; n_local < noise_end; n_local += 8) {
            const size_t n_row = size_t(sd.row_off) + n_local;
            const float* base = qkv + n_row * qkv_stride + q_dim + head_off;
            const float4 kv = *reinterpret_cast<const float4*>(base);
            const float4 vv = *reinterpret_cast<const float4*>(base + kv_dim);
            float d_acc[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                d_acc[q] = fmaf(qv[q].x, kv.x, fmaf(qv[q].y, kv.y, fmaf(qv[q].z, kv.z, qv[q].w * kv.w)));
            }
            wave_sums(d_acc);
            if (!causal || n_local <= local_row0) {
                dflash2_attn_accum(d_acc[0] * scale, vv.x, vv.y, vv.z, vv.w, m[0], l[0], o0[0], o1[0], o2[0], o3[0]);
                dflash2_attn_accum(d_acc[1] * scale, vv.x, vv.y, vv.z, vv.w, m[1], l[1], o0[1], o1[1], o2[1], o3[1]);
            }
            if (!causal || n_local <= local_row1) {
                dflash2_attn_accum(d_acc[2] * scale, vv.x, vv.y, vv.z, vv.w, m[2], l[2], o0[2], o1[2], o2[2], o3[2]);
                dflash2_attn_accum(d_acc[3] * scale, vv.x, vv.y, vv.z, vv.w, m[3], l[3], o0[3], o1[3], o2[3], o3[3]);
            }
        }
    }

    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float so[8][128];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const size_t local_q_row = (q < 2) ? local_row0 : (local_row0 + 1);
        const size_t q_head = q_head0 + size_t(q & 1);
        if (local_q_row < size_t(sd.block_size)) {
            const size_t q_row = size_t(sd.row_off) + local_q_row;
            if (lane == 0) { sm[warp] = m[q]; sl[warp] = l[q]; }
            so[warp][d0 + 0] = o0[q];
            so[warp][d0 + 1] = o1[q];
            so[warp][d0 + 2] = o2[q];
            so[warp][d0 + 3] = o3[q];
            __syncthreads();
            if (threadIdx.x < 128) {
                const unsigned dim = threadIdx.x;
                float m_all = -INFINITY;
                #pragma unroll
                for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, sm[w]);
                float l_all = 0.0f, acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (sm[w] != -INFINITY) {
                        const float sw = __expf(sm[w] - m_all);
                        l_all = fmaf(sl[w], sw, l_all);
                        acc = fmaf(so[w][dim], sw, acc);
                    }
                }
                const size_t dst = (size_t(split) * total_rows + q_row) * q_heads + q_head;
                sp_o[dst * dflash2_head_dim + dim] = acc;
                if (dim == 0) {
                    sp_m[dst] = m_all;
                    sp_l[dst] = l_all;
                }
            }
            if (q < 3) __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) dflash2_swiglu_kernel(
    const float* gate_up, size_t steps, float* out,
    uint32_t* q8_xq = nullptr, float* q8_xd = nullptr,
    size_t inter = dflash2_inter) { SD_KERNEL_ACQUIRE;
    const size_t col = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    if (col >= inter || row >= steps) return;
    const float g = gate_up[row * (2 * inter) + col];
    const float u = gate_up[row * (2 * inter) + inter + col];
    const float val = (g / (1.0f + expf(-g))) * u;
    if (out) out[row * inter + col] = val;
    if (q8_xq) {
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        dflash2_warp_store_q8(val, lane, row, size_t(blockIdx.x) * 8 + warp, steps, inter / 32, q8_xq, q8_xd);
    }
}

__global__ void __launch_bounds__(256) dflash2_add_kernel(float* dst, const float* src, size_t count) { SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

__global__ void __launch_bounds__(64) dflash2_extra_tokens_kernel(
    float* ranked, uint32_t steps, uint32_t rows, const int32_t* extra_tokens, uint32_t extra_count, unsigned top) { SD_KERNEL_ACQUIRE;
    const uint32_t row = blockIdx.x;
    if (row >= steps || threadIdx.x >= top) return;
    uint32_t* at = reinterpret_cast<uint32_t*>(ranked + size_t(row) * 2 * top + top) + threadIdx.x;
    if (*at >= rows && *at - rows < extra_count) *at = uint32_t(extra_tokens[*at - rows]);
}

// ---- Host orchestration helpers ----

Matrix dflash2_check_matrix(Device& d, const void* ptr, int kind, size_t rows, size_t cols, const char* name) {
    if (!ptr) throw std::runtime_error(std::string("missing DFlash2 weight: ") + name);
    const size_t rb = matrix_row_bytes(kind, cols);
    auto found = d.allocations.find(const_cast<void*>(ptr));
    if (found == d.allocations.end() || found->second != rows * rb)
        throw std::runtime_error(std::string("invalid DFlash2 matrix allocation: ") + name);
    return {static_cast<const uint8_t*>(ptr), rb, rows, cols, 0, 0, 0, kind};
}

const float* dflash2_check_f32(Device& d, const void* ptr, size_t floats, const char* name) {
    if (!ptr) throw std::runtime_error(std::string("missing DFlash2 vector: ") + name);
    auto found = d.allocations.find(const_cast<void*>(ptr));
    if (found == d.allocations.end() || found->second != floats * 4)
        throw std::runtime_error(std::string("invalid DFlash2 vector allocation: ") + name);
    return static_cast<const float*>(ptr);
}

constexpr size_t dflash2_draft_scratch_floats =
    dflash2_block_max * (dflash2_hidden * 4 + dflash2_conv_proj + dflash2_q_dim * 2 + dflash2_kv_dim * 2 +
                         dflash2_inter * 3 + dflash2_selector_rank + (dflash2_inter / 32) * 9) + 64;
constexpr size_t dflash2_ingest_scratch_floats =
    dflash2_block_max * dflash2_hidden + // preserve draft_hidden region at start
    dflash2_ingest_chunk * (dflash2_feat_dim + dflash2_feat_dim / 2 + dflash2_hidden + dflash2_hidden / 2 + dflash2_kv_dim * 2) +
    dflash2_block_max * (dflash2_feat_dim / 4 + dflash2_feat_dim / 32);
constexpr size_t dflash2_batch_scratch_floats = dflash2_draft_scratch_floats + 512;

void dflash2_create(Device& d, const sd_dflash2_weights& w, size_t parts = 1, size_t part = 0) {
    const DFlash2Shape* shape = dflash2_shape_of(d.qwen_model);
    if (!shape) throw std::runtime_error("the DFlash2 drafters are Qwen3.8-Flash-Next's and Qwen4-35B-A3B's");
    const DFlash2Shape& sh = *shape;
    if ((parts != 1 && parts != 2) || part >= parts)
        throw std::runtime_error("invalid DFlash2 tensor-parallel part");
#if !defined(__HIPCC__)
    if (parts == 2) throw std::runtime_error("DFlash2 TP=2 requires HIP/RDNA4");
#endif
    if (parts == 2 && !d.sums.peer)
        throw std::runtime_error("DFlash2 TP=2 requires linked SumLink peer");
    const size_t q_heads = sh.q_heads / parts;
    const size_t kv_heads = sh.kv_heads / parts;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const size_t kv_dim = kv_heads * dflash2_head_dim;
    const size_t hidden = sh.hidden;
    // Split the MLP intermediate in two multiples of 512 for 1088B SoA Q8_0: Qwen3.8's 7680 as 4096 + 3584, Qwen4's 6144 as 3072 + 3072.
    const size_t inter = parts == 1 ? sh.inter : (part == 0 ? sh.tp_inter0 : sh.inter - sh.tp_inter0);
    auto state = std::make_unique<DFlash2State>();
    state->shape = shape;
    state->parts = parts;
    state->part = part;
    state->q_heads = q_heads;
    state->kv_heads = kv_heads;
    state->inter = inter;
    state->fc = dflash2_check_matrix(d, w.fc, w.fc_kind, hidden, sh.feat(), "fc");
    state->hidden_norm = dflash2_check_f32(d, w.hidden_norm, hidden, "hidden_norm");
    state->norm = dflash2_check_f32(d, w.norm, hidden, "norm");
    state->hidden_proj = dflash2_check_matrix(d, w.hidden_proj, w.hidden_proj_kind, dflash2_selector_rank, hidden, "hidden_proj");
    for (size_t l = 0; l < dflash2_layers; ++l) {
        const auto& src = w.layers[l];
        auto& dst = state->layers[l];
        dst.attn_norm = dflash2_check_f32(d, src.attn_norm, hidden, "attn_norm");
        dst.attn_base = dflash2_check_f32(d, src.attn_base, 2 * 2 * hidden, "attn_base");
        dst.attn_kproj = dflash2_check_matrix(d, src.attn_kproj, src.attn_kproj_kind, sh.conv_proj(), hidden, "attn_kproj");
        dst.q_proj = dflash2_check_matrix(d, src.q_proj, src.q_proj_kind, q_dim, hidden, "q_proj");
        dst.k_proj = dflash2_check_matrix(d, src.k_proj, src.k_proj_kind, kv_dim, hidden, "k_proj");
        dst.v_proj = dflash2_check_matrix(d, src.v_proj, src.v_proj_kind, kv_dim, hidden, "v_proj");
        dst.o_proj = dflash2_check_matrix(d, src.o_proj, src.o_proj_kind, hidden, q_dim, "o_proj");
        dst.q_norm = dflash2_check_f32(d, src.q_norm, dflash2_head_dim, "q_norm");
        dst.k_norm = dflash2_check_f32(d, src.k_norm, dflash2_head_dim, "k_norm");
        dst.ffn_norm = dflash2_check_f32(d, src.ffn_norm, hidden, "ffn_norm");
        dst.ffn_base = dflash2_check_f32(d, src.ffn_base, 2 * 2 * hidden, "ffn_base");
        dst.ffn_kproj = dflash2_check_matrix(d, src.ffn_kproj, src.ffn_kproj_kind, sh.conv_proj(), hidden, "ffn_kproj");
        dst.gate_proj = dflash2_check_matrix(d, src.gate_proj, src.gate_proj_kind, inter, hidden, "gate_proj");
        dst.up_proj = dflash2_check_matrix(d, src.up_proj, src.up_proj_kind, inter, hidden, "up_proj");
        dst.down_proj = dflash2_check_matrix(d, src.down_proj, src.down_proj_kind, hidden, inter, "down_proj");
    }
    const size_t ring_bytes = dflash2_layers * dflash2_window * kv_dim * sizeof(__half);
    const size_t scratch_floats = std::max(dflash2_batch_scratch_floats, dflash2_ingest_scratch_floats);
    if (d.dflash2 && d.dflash2->kv_heads == kv_heads) {
        // Reuse existing ring & scratch if re-creating on the same device with matching KV width.
        state->k_ring = d.dflash2->k_ring;
        state->v_ring = d.dflash2->v_ring;
        state->scratch = d.dflash2->scratch;
    } else {
        state->k_ring = static_cast<__half*>(allocate(d, ring_bytes));
        state->v_ring = static_cast<__half*>(allocate(d, ring_bytes));
        state->scratch = static_cast<float*>(allocate(d, scratch_floats * sizeof(float)));
    }
    state->draft_hidden = state->scratch + hidden;
    state->draft_h_proj = state->scratch + dflash2_block_max * (dflash2_hidden * 4 + dflash2_conv_proj + dflash2_q_dim * 2 + dflash2_kv_dim * 2 + dflash2_inter * 3);
    state->active_draft_hidden = state->draft_hidden;
    state->active_draft_h_proj = state->draft_h_proj;
    state->ring_begin = 0;
    state->ring_end = 0;
    d.dflash2 = std::move(state);
}

void dflash2_ingest_batch_project(Device& d, const Matrix& m, size_t steps, const float* in_f32, const __half* in_half,
                                  float* output, uint32_t* q8_xq, float* q8_xd) {
    if (m.layout == MATRIX_LAYOUT_KQUANT_K16 || dense_ptr_in_any_k16_soa(d, m.data)) {
        throw std::runtime_error("DFlash2 ingest does not support Marlin-K16 layout (layout=3)");
    }
    if (m.layout != 1 && m.layout != 2) {
        batch_project(d, m, steps, in_f32, in_half, output);
        return;
    }
    if (d.blas && steps >= d.gemm_min_batch && m.rows * m.cols <= gemm_elements) {
        const size_t groups = m.cols / 32;
        const float alpha = 1.0f, beta = 0.0f;
        if (d.half_gemm) {
            __half* weights = reinterpret_cast<__half*>(d.expanded);
#if defined(__HIPCC__)
            if (m.layout == 2) {
                const size_t units = m.cols / 64;
                const unsigned tiles = unsigned((m.rows / Q8_SOA_TILE_ROWS) * units);
                dflash2_expand_q8_soa16_kernel<true><<<tiles, 32, 0, d.stream>>>(m.data, weights, units);
            } else
#endif
            {
                const unsigned tiles = unsigned((m.rows / 4) * (groups / 16) * 2);
                dflash2_expand_q8_soa_kernel<true><<<tiles, 32, 0, d.stream>>>(m.data, weights, groups);
            }
            check(hipGetLastError());
            blas_check(hipblasGemmEx(d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m.rows), int(steps), int(m.cols), &alpha,
                weights, HIP_R_16F, int(m.cols), in_half, HIP_R_16F, int(m.cols), &beta,
                output, HIP_R_32F, int(m.rows), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        } else {
#if defined(__HIPCC__)
            if (m.layout == 2) {
                const size_t units = m.cols / 64;
                const unsigned tiles = unsigned((m.rows / Q8_SOA_TILE_ROWS) * units);
                dflash2_expand_q8_soa16_kernel<false><<<tiles, 32, 0, d.stream>>>(m.data, d.expanded, units);
            } else
#endif
            {
                const unsigned tiles = unsigned((m.rows / 4) * (groups / 16) * 2);
                dflash2_expand_q8_soa_kernel<false><<<tiles, 32, 0, d.stream>>>(m.data, d.expanded, groups);
            }
            check(hipGetLastError());
            blas_check(hipblasSgemm(d.blas_f32, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m.rows), int(steps), int(m.cols), &alpha,
                d.expanded, int(m.cols), in_f32, int(m.cols), &beta, output, int(m.rows)));
        }
        ++d.gemm_calls;
        d.gemm_vectors += steps;
        return;
    }
    for (size_t first = 0; first < steps; first += dflash2_block_max) {
        const size_t slice = std::min(dflash2_block_max, steps - first);
        dflash2_project(d, &m, 1, in_f32 + first * m.cols, output + first * m.rows, slice, m.cols, m.rows, q8_xq, q8_xd);
    }
}

void dflash2_ingest(Device& d, int source_kind, const void* host_tap, size_t base_pos, size_t rows, size_t verify_row_off = 0) {
    if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
    if (!rows) return;
    if (source_kind == 0 && (!d.dflash_tap || verify_row_off + rows > qwen_verify_max))
        throw std::runtime_error("invalid DFlash2 verify tap ingest");
    if (source_kind == 1 && (!d.dflash_prefill_tap || verify_row_off + rows > d.dflash_prefill_cap))
        throw std::runtime_error("invalid DFlash2 prefill tap ingest");
    if (source_kind == 2 && (!host_tap || rows > dflash2_window))
        throw std::runtime_error("invalid DFlash2 host tap ingest");
    if (source_kind < 0 || source_kind > 2)
        throw std::runtime_error("invalid DFlash2 ingest source");

    DFlash2State& s = *d.dflash2;
    const DFlash2Shape& sh = *s.shape;
    const size_t hidden = sh.hidden, feat = sh.feat();
    dflash2_maybe_repack(d, s);
    float* work = s.scratch + dflash2_block_max * dflash2_hidden;
    float* tap_f32 = work;
    __half* tap_half = reinterpret_cast<__half*>(tap_f32 + dflash2_ingest_chunk * dflash2_feat_dim);
    float* target_h = reinterpret_cast<float*>(tap_half + dflash2_ingest_chunk * dflash2_feat_dim);
    __half* target_half = reinterpret_cast<__half*>(target_h + dflash2_ingest_chunk * dflash2_hidden);
    float* kv_tmp = reinterpret_cast<float*>(target_half + dflash2_ingest_chunk * dflash2_hidden);

    if (rows <= dflash2_block_max) {
        uint32_t* q8_xq = reinterpret_cast<uint32_t*>(kv_tmp + dflash2_block_max * 2 * dflash2_kv_dim);
        float* q8_xd = reinterpret_cast<float*>(q8_xq + dflash2_block_max * (dflash2_feat_dim / 4));
        const float* tap_ptr = nullptr;
        if (source_kind == 0) {
            tap_ptr = d.dflash_tap + verify_row_off * feat;
        } else if (source_kind == 1) {
            const size_t n = rows * feat;
            dflash2_fp16_to_f32_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 4096)), 256, 0, d.stream>>>(
                d.dflash_prefill_tap + verify_row_off * feat, tap_f32, n);
            tap_ptr = tap_f32;
        } else {
            upload(d, tap_f32, host_tap, rows * feat * sizeof(float));
            tap_ptr = tap_f32;
        }
        dflash2_project(d, &s.fc, 1, tap_ptr, target_h, rows, feat, hidden, q8_xq, q8_xd);
        bool all_kv_q8 = d.q8_wide;
        bool all_kv_soa16 = d.q8_wide;
        for (size_t l = 0; l < dflash2_layers; ++l) {
            all_kv_q8 &= (s.layers[l].k_proj.kind == 8 && s.layers[l].v_proj.kind == 8);
            const Matrix kv_chk[2] = {s.layers[l].k_proj, s.layers[l].v_proj};
            all_kv_soa16 &= dflash2_use_soa16(d, kv_chk, 2);
        }
        dflash2_rmsnorm_kernel<<<unsigned(rows), 256, 0, d.stream>>>(
            target_h, s.hidden_norm, hidden, target_h,
            all_kv_q8 ? q8_xq : nullptr, (all_kv_q8 && !all_kv_soa16) ? q8_xd : nullptr, 0, rows);
        const size_t kv_heads = s.kv_heads;
        const size_t kv_dim = kv_heads * dflash2_head_dim;
        for (size_t l = 0; l < dflash2_layers; ++l) {
            Matrix kv[2] = {s.layers[l].k_proj, s.layers[l].v_proj};
            kv[1].output_offset = kv_dim;
            dflash2_project(d, kv, 2, target_h, kv_tmp, rows, hidden, 2 * kv_dim, q8_xq, q8_xd, all_kv_q8);
            const size_t layer_off = l * dflash2_window * kv_dim;
            dflash2_kv_ring_write_kernel<<<dim3(unsigned(kv_heads), unsigned(rows)), 128, 0, d.stream>>>(
                kv_tmp, 2 * kv_dim, kv_tmp + kv_dim, 2 * kv_dim,
                s.layers[l].k_norm, base_pos, s.k_ring + layer_off, s.v_ring + layer_off, kv_dim, sh.rope);
        }
    } else {
        const size_t kv_heads = s.kv_heads;
        const size_t kv_dim = kv_heads * dflash2_head_dim;
        uint32_t* q8_xq = reinterpret_cast<uint32_t*>(tap_half);
        float* q8_xd = reinterpret_cast<float*>(q8_xq + dflash2_block_max * (dflash2_feat_dim / 4));
        for (size_t done = 0; done < rows; done += dflash2_ingest_chunk) {
            const size_t chunk = std::min(dflash2_ingest_chunk, rows - done);
            const bool use_half = batch_half(d, chunk);
            const float* in_f32 = tap_f32;
            const __half* in_half = tap_half;
            if (source_kind == 1) {
                const __half* src = d.dflash_prefill_tap + (verify_row_off + done) * feat;
                if (use_half) {
                    in_half = src;
                } else {
                    const size_t n = chunk * feat;
                    dflash2_fp16_to_f32_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 4096)), 256, 0, d.stream>>>(src, tap_f32, n);
                }
            } else {
                const auto* src = static_cast<const float*>(host_tap) + done * feat;
                upload(d, tap_f32, src, chunk * feat * sizeof(float));
                if (use_half) batch_cast(d, tap_f32, tap_half, chunk * feat);
            }
            dflash2_ingest_batch_project(d, s.fc, chunk, in_f32, in_half, target_h, q8_xq, q8_xd);
            dflash2_rmsnorm_kernel<<<unsigned(chunk), 256, 0, d.stream>>>(target_h, s.hidden_norm, hidden, target_h);
            if (use_half) batch_cast(d, target_h, target_half, chunk * hidden);
            float* k_tmp = kv_tmp;
            float* v_tmp = kv_tmp + chunk * kv_dim;
            for (size_t l = 0; l < dflash2_layers; ++l) {
                dflash2_ingest_batch_project(d, s.layers[l].k_proj, chunk, target_h, target_half, k_tmp, q8_xq, q8_xd);
                dflash2_ingest_batch_project(d, s.layers[l].v_proj, chunk, target_h, target_half, v_tmp, q8_xq, q8_xd);
                const size_t layer_off = l * dflash2_window * kv_dim;
                dflash2_kv_ring_write_kernel<<<dim3(unsigned(kv_heads), unsigned(chunk)), 128, 0, d.stream>>>(
                    k_tmp, kv_dim, v_tmp, kv_dim,
                    s.layers[l].k_norm, base_pos + done, s.k_ring + layer_off, s.v_ring + layer_off, kv_dim, sh.rope);
            }
        }
    }
    check(hipGetLastError());

    // Update valid ring position range [ring_begin, ring_end).
    if (s.ring_begin == s.ring_end || base_pos > s.ring_end) {
        s.ring_begin = base_pos;
        s.ring_end = base_pos + rows;
    } else {
        s.ring_begin = std::min(s.ring_begin, base_pos);
        s.ring_end = base_pos + rows;
    }
    if (s.ring_end > s.ring_begin + dflash2_window) s.ring_begin = s.ring_end - dflash2_window;
}

// Single batched DFlash2 verify-tap ingest across 1..=8 committed E2 slots (reads `fc` and 5x `k/v` weights ONCE).
void dflash2_ingest_verify_batch(Device& d, const sd_dflash2_ingest_slot* slots, size_t num_slots) {
    if (!num_slots) return;
    if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
    if (!d.dflash_tap || !slots || num_slots > dflash2_batch_max_slots)
        throw std::runtime_error("invalid DFlash2 batch verify ingest");
    DFlash2State& s = *d.dflash2;
    const DFlash2Shape& sh = *s.shape;
    const size_t hidden = sh.hidden, feat = sh.feat();
    if (d.active_vram_slot < d.dflash2_slots.size()) {
        d.dflash2_slots[d.active_vram_slot].ring_begin = s.ring_begin;
        d.dflash2_slots[d.active_vram_slot].ring_end = s.ring_end;
    }

    DFlash2IngestMeta host_meta{};
    size_t active_slots = 0;
    size_t total_rows = 0;
    uint64_t seen_slots = 0;
    for (size_t i = 0; i < num_slots; ++i) {
        const size_t slot = size_t(slots[i].slot);
        const size_t row_off = size_t(slots[i].row_off);
        const size_t rows = size_t(slots[i].rows);
        if (!rows) continue;
        if (slot >= d.dflash2_slots.size() || !d.dflash2_slots[slot].k_ring || !d.dflash2_slots[slot].v_ring)
            throw std::runtime_error("invalid DFlash2 batch ingest VRAM slot");
        if (slot < 64) {
            const uint64_t bit = uint64_t(1) << slot;
            if ((seen_slots & bit) != 0) throw std::runtime_error("duplicate slot in DFlash2 batch verify ingest");
            seen_slots |= bit;
        }
        if (row_off + rows > qwen_verify_max || total_rows + rows > dflash2_block_max)
            throw std::runtime_error("invalid DFlash2 batch verify ingest row range");
        host_meta.slots[active_slots] = {d.dflash2_slots[slot].k_ring, d.dflash2_slots[slot].v_ring, slots[i].base_pos};
        for (size_t r = 0; r < rows; ++r) {
            host_meta.src_row[total_rows + r] = uint32_t(row_off + r);
            host_meta.row_to_slot[total_rows + r] = uint32_t(active_slots);
            host_meta.row_local_t[total_rows + r] = uint32_t(r);
        }
        total_rows += rows;
        ++active_slots;
    }
    if (!total_rows) return;
    host_meta.total_rows = uint32_t(total_rows);

    dflash2_maybe_repack(d, s);
    float* work = s.scratch + dflash2_block_max * dflash2_hidden;
    float* tap_f32 = work;
    __half* tap_half = reinterpret_cast<__half*>(tap_f32 + dflash2_ingest_chunk * dflash2_feat_dim);
    float* target_h = reinterpret_cast<float*>(tap_half + dflash2_ingest_chunk * dflash2_feat_dim);
    __half* target_half = reinterpret_cast<__half*>(target_h + dflash2_ingest_chunk * dflash2_hidden);
    float* kv_tmp = reinterpret_cast<float*>(target_half + dflash2_ingest_chunk * dflash2_hidden);
    uint32_t* q8_xq = reinterpret_cast<uint32_t*>(kv_tmp + dflash2_block_max * 2 * dflash2_kv_dim);
    float* q8_xd = reinterpret_cast<float*>(q8_xq + dflash2_block_max * (dflash2_feat_dim / 4));
    // `tap_half` is unused in the <=64-row F32 verify-tap path (409,600 floats available vs <=512 floats needed).
    DFlash2IngestMeta* meta = reinterpret_cast<DFlash2IngestMeta*>(tap_half);
    upload(d, meta, &host_meta, sizeof(host_meta));

    const float* tap_ptr = nullptr;
    if (active_slots == 1) {
        tap_ptr = d.dflash_tap + size_t(host_meta.src_row[0]) * feat;
    } else {
        dflash2_gather_tap_f32_kernel<<<dim3(unsigned((feat + 255) / 256), unsigned(total_rows)), 256, 0, d.stream>>>(
            d.dflash_tap, tap_f32, meta, feat);
        tap_ptr = tap_f32;
    }
    dflash2_project(d, &s.fc, 1, tap_ptr, target_h, total_rows, feat, hidden, q8_xq, q8_xd);
    bool all_kv_q8 = d.q8_wide;
    bool all_kv_soa16 = d.q8_wide;
    for (size_t l = 0; l < dflash2_layers; ++l) {
        all_kv_q8 &= (s.layers[l].k_proj.kind == 8 && s.layers[l].v_proj.kind == 8);
        const Matrix kv_chk[2] = {s.layers[l].k_proj, s.layers[l].v_proj};
        all_kv_soa16 &= dflash2_use_soa16(d, kv_chk, 2);
    }
    dflash2_rmsnorm_kernel<<<unsigned(total_rows), 256, 0, d.stream>>>(
        target_h, s.hidden_norm, hidden, target_h,
        all_kv_q8 ? q8_xq : nullptr, (all_kv_q8 && !all_kv_soa16) ? q8_xd : nullptr, 0, total_rows);
    const size_t kv_heads = s.kv_heads;
    const size_t kv_dim = kv_heads * dflash2_head_dim;
    for (size_t l = 0; l < dflash2_layers; ++l) {
        Matrix kv[2] = {s.layers[l].k_proj, s.layers[l].v_proj};
        kv[1].output_offset = kv_dim;
        dflash2_project(d, kv, 2, target_h, kv_tmp, total_rows, hidden, 2 * kv_dim, q8_xq, q8_xd, all_kv_q8);
        const size_t layer_off = l * dflash2_window * kv_dim;
        dflash2_kv_ring_write_batch_kernel<<<dim3(unsigned(kv_heads), unsigned(total_rows)), 128, 0, d.stream>>>(
            kv_tmp, 2 * kv_dim, kv_tmp + kv_dim, 2 * kv_dim,
            s.layers[l].k_norm, meta, layer_off, kv_dim, sh.rope);
    }
    check(hipGetLastError());

    for (size_t i = 0; i < num_slots; ++i) {
        const size_t rows = size_t(slots[i].rows);
        if (!rows) continue;
        const size_t slot = size_t(slots[i].slot);
        const size_t base_pos = size_t(slots[i].base_pos);
        auto& target = d.dflash2_slots[slot];
        if (target.ring_begin == target.ring_end || base_pos > target.ring_end) {
            target.ring_begin = base_pos;
            target.ring_end = base_pos + rows;
        } else {
            target.ring_begin = std::min(target.ring_begin, base_pos);
            target.ring_end = base_pos + rows;
        }
        if (target.ring_end > target.ring_begin + dflash2_window)
            target.ring_begin = target.ring_end - dflash2_window;
    }
    if (d.active_vram_slot < d.dflash2_slots.size()) {
        s.ring_begin = d.dflash2_slots[d.active_vram_slot].ring_begin;
        s.ring_end = d.dflash2_slots[d.active_vram_slot].ring_end;
    }
}

void dflash2_draft(Device& d, size_t start_pos, size_t block_size, const float* noise_embeddings,
                   float* hidden_proj_out, float* hidden_out) {
    if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
    if (block_size < 2 || block_size > dflash2_block_max || !noise_embeddings)
        throw std::runtime_error("invalid DFlash2 draft parameters");
    DFlash2State& s = *d.dflash2;
    const DFlash2Shape& sh = *s.shape;
    const size_t width = sh.hidden, groups = sh.groups(), conv_proj = sh.conv_proj();
    dflash2_maybe_repack(d, s);
    const size_t gamma = block_size - 1;
    // Scratch layout for draft pass (regions sized by the larger, Qwen3.8's, constants; rows `width` apart):
    float* hidden = s.scratch;                              // [block_size, width]
    float* normed = hidden + dflash2_block_max * dflash2_hidden;
    float* conv_buf = normed + dflash2_block_max * dflash2_hidden;
    float* branch_out = conv_buf + dflash2_block_max * dflash2_hidden;
    float* dyn = branch_out + dflash2_block_max * dflash2_hidden;
    float* qkv = dyn + dflash2_block_max * dflash2_conv_proj; // [block_size, 6144]
    float* attn_out = qkv + dflash2_block_max * (dflash2_q_dim + 2 * dflash2_kv_dim);
    float* gate_up = attn_out + dflash2_block_max * dflash2_q_dim;
    float* mlp_prod = gate_up + dflash2_block_max * (2 * dflash2_inter);
    float* h_proj = s.draft_h_proj;
    uint64_t* params = reinterpret_cast<uint64_t*>(h_proj + dflash2_block_max * dflash2_selector_rank);
    uint32_t* q8_xq = reinterpret_cast<uint32_t*>(params + 8);
    float* q8_xd = reinterpret_cast<float*>(q8_xq + dflash2_block_max * (dflash2_inter / 4));

    // Clamp effective ring_end to start_pos in case ring holds future positions after a reset/rollback.
    const uint64_t eff_end = std::min(s.ring_end, start_pos);
    const uint64_t eff_begin = std::min(s.ring_begin, eff_end);
    const uint64_t host_params[3] = {uint64_t(start_pos), eff_begin, eff_end};
    upload(d, hidden, noise_embeddings, block_size * width * sizeof(float));
    upload(d, params, host_params, sizeof(host_params));

    const size_t q_heads = s.q_heads;
    const size_t kv_heads = s.kv_heads;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const size_t kv_dim = kv_heads * dflash2_head_dim;
    const size_t inter = s.inter;
    const size_t qkv_stride = q_dim + 2 * kv_dim;
    void* const deps[6] = {
        s.k_ring, s.v_ring, s.scratch, const_cast<float*>(s.norm),
        const_cast<uint8_t*>(s.hidden_proj.data), const_cast<uint8_t*>(s.layers[0].q_proj.data),
    };
    const size_t variant = (block_size << 2) | (size_t(d.q8_wide) << 1) | size_t(s.parts == 2);
    s.active_draft_hidden = s.draft_hidden;
    s.active_draft_h_proj = s.draft_h_proj;
    run_graph(d, "dflash2_draft", deps, 6, variant, [&]() {
        for (size_t l = 0; l < dflash2_layers; ++l) {
            const auto& ly = s.layers[l];
            // ---- Attention block ----
            const bool q8_ak = d.q8_wide && ly.attn_kproj.kind == 8;
            const bool soa16_ak = dflash2_use_soa16(d, &ly.attn_kproj, 1);
            dflash2_rmsnorm_kernel<<<unsigned(block_size), 256, 0, d.stream>>>(
                hidden, ly.attn_norm, width, normed,
                q8_ak ? q8_xq : nullptr, (q8_ak && !soa16_ak) ? q8_xd : nullptr, 0, block_size);
            dflash2_project(d, &ly.attn_kproj, 1, normed, dyn, block_size, width, conv_proj, q8_xq, q8_xd, q8_ak);

            Matrix qkv_m[3] = {ly.q_proj, ly.k_proj, ly.v_proj};
            qkv_m[1].output_offset = q_dim;
            qkv_m[2].output_offset = q_dim + kv_dim;
            const bool q8_qkv = d.q8_wide && ly.q_proj.kind == 8 && ly.k_proj.kind == 8 && ly.v_proj.kind == 8;
            const bool soa16_qkv = dflash2_use_soa16(d, qkv_m, 3);
            dflash2_conv_kernel<<<dim3(unsigned(width / 256), unsigned(block_size)), 256, 0, d.stream>>>(
                normed, dyn, ly.attn_base, 0, q8_qkv ? nullptr : conv_buf, width, groups,
                q8_qkv ? q8_xq : nullptr, (q8_qkv && !soa16_qkv) ? q8_xd : nullptr, block_size);

            dflash2_project(d, qkv_m, 3, conv_buf, qkv, block_size, width, qkv_stride, q8_xq, q8_xd, q8_qkv);

            dflash2_qk_norm_rope_kernel<<<dim3(unsigned(q_heads + kv_heads), unsigned(block_size)), 128, 0, d.stream>>>(
                qkv, qkv_stride, ly.q_norm, ly.k_norm, params, q_heads, sh.rope);

            const bool q8_o = d.q8_wide && ly.o_proj.kind == 8;
            const bool soa16_o = dflash2_use_soa16(d, &ly.o_proj, 1);
            const size_t layer_off = l * dflash2_window * kv_dim;
            const size_t sp_stride = dflash2_attn_splits * block_size * q_heads;
            const size_t sp_floats = sp_stride * (dflash2_head_dim + 2);
            if (sp_floats <= dflash2_block_max * 3 * dflash2_inter) {
                float* sp_o = gate_up;
                float* sp_m = sp_o + sp_stride * dflash2_head_dim;
                float* sp_l = sp_m + sp_stride;
                dflash2_sliding_attention_splitk_kernel<<<dim3(unsigned(q_heads / 2), unsigned((block_size + 1) / 2), unsigned(dflash2_attn_splits)), 256, 0, d.stream>>>(
                    qkv, qkv_stride, s.k_ring + layer_off, s.v_ring + layer_off,
                    params, block_size, sp_o, sp_m, sp_l, q_heads, kv_heads, sh.causal);
                dflash2_sliding_attention_reduce_kernel<<<dim3(unsigned(q_heads), unsigned(block_size)), 128, 0, d.stream>>>(
                    sp_o, sp_m, sp_l, block_size, q_heads,
                    q8_o ? nullptr : attn_out, q8_o ? q8_xq : nullptr, (q8_o && !soa16_o) ? q8_xd : nullptr);
            } else {
                dflash2_sliding_attention_kernel<<<dim3(unsigned(q_heads / 2), unsigned((block_size + 1) / 2)), 256, 0, d.stream>>>(
                    qkv, qkv_stride, s.k_ring + layer_off, s.v_ring + layer_off,
                    params, block_size, q8_o ? nullptr : attn_out,
                    q8_o ? q8_xq : nullptr, (q8_o && !soa16_o) ? q8_xd : nullptr, q_heads, kv_heads, sh.causal);
            }

            dflash2_project(d, &ly.o_proj, 1, attn_out, branch_out, block_size, q_dim, width, q8_xq, q8_xd, q8_o);
#if defined(__HIPCC__)
            if (s.parts == 2) {
                dflash2_sum_conv_add_kernel<<<1, unsigned(width / 4), 0, d.stream>>>(
                    branch_out, dyn, ly.attn_base, hidden, uint32_t(block_size), uint32_t(s.part),
                    d.sums.state, d.sums.peer_flag, d.sums.peer_inbox, d.sums.inbox, d.sums.capacity, d.await_timeout, width, groups);
            } else
#endif
            {
                dflash2_conv_add_kernel<<<dim3(unsigned(width / 256), unsigned(block_size)), 256, 0, d.stream>>>(branch_out, dyn, ly.attn_base, hidden, width, groups);
            }

            // ---- MLP block ----
            const bool q8_fk = d.q8_wide && ly.ffn_kproj.kind == 8;
            const bool soa16_fk = dflash2_use_soa16(d, &ly.ffn_kproj, 1);
            dflash2_rmsnorm_kernel<<<unsigned(block_size), 256, 0, d.stream>>>(
                hidden, ly.ffn_norm, width, normed,
                q8_fk ? q8_xq : nullptr, (q8_fk && !soa16_fk) ? q8_xd : nullptr, 0, block_size);
            dflash2_project(d, &ly.ffn_kproj, 1, normed, dyn, block_size, width, conv_proj, q8_xq, q8_xd, q8_fk);

            Matrix gu_m[2] = {ly.gate_proj, ly.up_proj};
            gu_m[1].output_offset = inter;
            const bool q8_gu = d.q8_wide && ly.gate_proj.kind == 8 && ly.up_proj.kind == 8;
            const bool soa16_gu = dflash2_use_soa16(d, gu_m, 2);
            dflash2_conv_kernel<<<dim3(unsigned(width / 256), unsigned(block_size)), 256, 0, d.stream>>>(
                normed, dyn, ly.ffn_base, 0, q8_gu ? nullptr : conv_buf, width, groups,
                q8_gu ? q8_xq : nullptr, (q8_gu && !soa16_gu) ? q8_xd : nullptr, block_size);

            dflash2_project(d, gu_m, 2, conv_buf, gate_up, block_size, width, 2 * inter, q8_xq, q8_xd, q8_gu);

            const bool q8_down = d.q8_wide && ly.down_proj.kind == 8;
            const bool soa16_down = dflash2_use_soa16(d, &ly.down_proj, 1);
            dflash2_swiglu_kernel<<<dim3(unsigned((inter + 255) / 256), unsigned(block_size)), 256, 0, d.stream>>>(
                gate_up, block_size, q8_down ? nullptr : mlp_prod,
                q8_down ? q8_xq : nullptr, (q8_down && !soa16_down) ? q8_xd : nullptr, inter);
            dflash2_project(d, &ly.down_proj, 1, mlp_prod, branch_out, block_size, inter, width, q8_xq, q8_xd, q8_down);
#if defined(__HIPCC__)
            if (s.parts == 2) {
                dflash2_sum_conv_add_kernel<<<1, unsigned(width / 4), 0, d.stream>>>(
                    branch_out, dyn, ly.ffn_base, hidden, uint32_t(block_size), uint32_t(s.part),
                    d.sums.state, d.sums.peer_flag, d.sums.peer_inbox, d.sums.inbox, d.sums.capacity, d.await_timeout, width, groups);
            } else
#endif
            {
                dflash2_conv_add_kernel<<<dim3(unsigned(width / 256), unsigned(block_size)), 256, 0, d.stream>>>(branch_out, dyn, ly.ffn_base, hidden, width, groups);
            }
        }

        // Final RMSNorm; trailing gamma rows sit at hidden + width == s.draft_hidden.
        const bool run_hp = !(s.parts == 2 && s.part == 0);
        const bool q8_hp = run_hp && d.q8_wide && s.hidden_proj.kind == 8;
        const bool soa16_hp = dflash2_use_soa16(d, &s.hidden_proj, 1);
        dflash2_rmsnorm_kernel<<<unsigned(block_size), 256, 0, d.stream>>>(
            hidden, s.norm, width, hidden,
            q8_hp ? q8_xq : nullptr, (q8_hp && !soa16_hp) ? q8_xd : nullptr, 1, gamma);
        if (run_hp) {
            dflash2_project(d, &s.hidden_proj, 1, s.draft_hidden, h_proj, gamma, width, dflash2_selector_rank, q8_xq, q8_xd, q8_hp);
        }
        check(hipGetLastError());
    });

    if (hidden_proj_out || hidden_out) {
        Piece pieces[2];
        size_t count = 0;
        if (hidden_proj_out) pieces[count++] = {hidden_proj_out, h_proj, gamma * dflash2_selector_rank * sizeof(float)};
        if (hidden_out) pieces[count++] = {hidden_out, s.draft_hidden, gamma * width * sizeof(float)};
        download_pieces(d, pieces, count);
    }
}

void dflash2_validate_batch(Device& d, const sd_dflash2_batch_slot* slots, size_t num_slots) {
    if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
    if (!slots || num_slots < 2 || num_slots > dflash2_batch_max_slots)
        throw std::runtime_error("invalid DFlash2 batch slot count");
    if (d.dflash2_slots.empty())
        throw std::runtime_error("DFlash2 VRAM slots are not configured");
    size_t total_rows = 0;
    size_t total_pairs = 0;
    for (size_t i = 0; i < num_slots; ++i) {
        const size_t slot = size_t(slots[i].slot);
        if (slot >= d.dflash2_slots.size() || !d.dflash2_slots[slot].k_ring || !d.dflash2_slots[slot].v_ring)
            throw std::runtime_error("invalid DFlash2 batch VRAM slot");
        const size_t bs = size_t(slots[i].block_size);
        if (bs < 2 || bs > dflash2_batch_max_rows)
            throw std::runtime_error("invalid DFlash2 batch block_size");
        total_rows += bs;
        total_pairs += (bs + 1) / 2;
    }
    if (total_rows > dflash2_batch_max_rows)
        throw std::runtime_error("DFlash2 batch total_rows exceeds 64");
    if (total_pairs > dflash2_batch_max_pairs)
        throw std::runtime_error("DFlash2 batch total_pairs exceeds 36");
    const size_t total_gamma = total_rows - num_slots;
    if (total_gamma == 0 || total_gamma >= qwen_verify_max)
        throw std::runtime_error("invalid DFlash2 batch gamma count");
    const size_t b_pad = e2_pad_bucket(total_rows);
    if (d.dflash2->parts == 2) {
        if (!d.sums.peer || b_pad * d.dflash2->shape->hidden > d.sums.capacity)
            throw std::runtime_error("DFlash2 batch exceeds SumLink capacity");
    }
}

void dflash2_draft_batch(Device& d, const sd_dflash2_batch_slot* slots, size_t num_slots,
                         const float* noise_embeddings, float* hidden_proj_out, float* hidden_out) {
    dflash2_validate_batch(d, slots, num_slots);
    if (!noise_embeddings) throw std::runtime_error("missing DFlash2 batch noise embeddings");
    DFlash2State& s = *d.dflash2;
    const DFlash2Shape& sh = *s.shape;
    const size_t width = sh.hidden, groups = sh.groups(), conv_proj = sh.conv_proj();
    dflash2_maybe_repack(d, s);

    // Sync active VRAM slot's ring bounds before building per-slot descriptors (same convention as dflash2_ingest_verify_slot).
    if (d.active_vram_slot < d.dflash2_slots.size()) {
        d.dflash2_slots[d.active_vram_slot].ring_begin = s.ring_begin;
        d.dflash2_slots[d.active_vram_slot].ring_end = s.ring_end;
    }

    DFlash2BatchMeta host_meta{};
    host_meta.num_slots = uint32_t(num_slots);
    size_t total_rows = 0;
    size_t total_gamma = 0;
    size_t total_pairs = 0;
    for (size_t i = 0; i < num_slots; ++i) {
        const size_t slot = size_t(slots[i].slot);
        const size_t start_pos = size_t(slots[i].start_pos);
        const size_t bs = size_t(slots[i].block_size);
        const auto& ds = d.dflash2_slots[slot];
        const uint64_t eff_end = uint64_t(std::min(ds.ring_end, start_pos));
        const uint64_t eff_begin = uint64_t(std::min(ds.ring_begin, size_t(eff_end)));
        host_meta.slots[i] = {ds.k_ring, ds.v_ring, uint64_t(start_pos), eff_begin, eff_end, uint32_t(total_rows), uint32_t(bs)};
        for (size_t local_t = 0; local_t < bs; ++local_t) {
            const size_t r = total_rows + local_t;
            host_meta.row_to_slot[r] = uint32_t(i);
            host_meta.row_local_t[r] = uint32_t(local_t);
            if (local_t > 0) {
                host_meta.gamma_src_row[total_gamma++] = uint32_t(r);
            }
        }
        for (size_t p = 0; p < bs; p += 2) {
            host_meta.pair_slot[total_pairs] = uint32_t(i);
            host_meta.pair_local_row0[total_pairs] = uint32_t(p);
            ++total_pairs;
        }
        total_rows += bs;
    }
    host_meta.total_rows = uint32_t(total_rows);
    host_meta.total_gamma = uint32_t(total_gamma);
    host_meta.total_pairs = uint32_t(total_pairs);
    const size_t b_pad = e2_pad_bucket(total_rows);

    // Scratch layout (64-row draft regions + 512-float DFlash2BatchMeta at tail).
    float* hidden = s.scratch;
    float* normed = hidden + dflash2_block_max * dflash2_hidden;
    float* conv_buf = normed + dflash2_block_max * dflash2_hidden;
    float* branch_out = conv_buf + dflash2_block_max * dflash2_hidden;
    float* dyn = branch_out + dflash2_block_max * dflash2_hidden;
    float* qkv = dyn + dflash2_block_max * dflash2_conv_proj;
    float* attn_out = qkv + dflash2_block_max * (dflash2_q_dim + 2 * dflash2_kv_dim);
    float* gate_up = attn_out + dflash2_block_max * dflash2_q_dim;
    float* mlp_prod = gate_up + dflash2_block_max * (2 * dflash2_inter);
    float* h_proj = s.draft_h_proj;
    uint64_t* params = reinterpret_cast<uint64_t*>(h_proj + dflash2_block_max * dflash2_selector_rank);
    uint32_t* q8_xq = reinterpret_cast<uint32_t*>(params + 8);
    float* q8_xd = reinterpret_cast<float*>(q8_xq + dflash2_block_max * (dflash2_inter / 4));
    DFlash2BatchMeta* meta = reinterpret_cast<DFlash2BatchMeta*>(q8_xd + dflash2_block_max * (dflash2_inter / 32));

    upload(d, hidden, noise_embeddings, total_rows * width * sizeof(float));
    if (b_pad > total_rows) {
        check(hipMemsetAsync(hidden + total_rows * width, 0, (b_pad - total_rows) * width * sizeof(float), d.stream));
    }
    upload(d, meta, &host_meta, sizeof(host_meta));

    const size_t q_heads = s.q_heads;
    const size_t kv_heads = s.kv_heads;
    const size_t q_dim = q_heads * dflash2_head_dim;
    const size_t kv_dim = kv_heads * dflash2_head_dim;
    const size_t inter = s.inter;
    const size_t qkv_stride = q_dim + 2 * kv_dim;

    // Fixed-grid 6-bucket graphs (`B_pad in {8,16,24,32,48,64}`): all dynamic slot/row/pair/gamma
    // bounds are read from device `meta` uploaded prior to graph replay (<= 6 cached graphs total).
    void* const deps[4] = {
        s.scratch, const_cast<float*>(s.norm),
        const_cast<uint8_t*>(s.hidden_proj.data), const_cast<uint8_t*>(s.layers[0].q_proj.data),
    };
    const size_t variant = b_pad
                         | (size_t(d.q8_wide) << 7)
                         | (size_t(s.parts == 2) << 8)
                         | (size_t(1) << 9);

    // Update active pointers outside run_graph so graph replays always point dflash2_head at packed normed / h_proj.
    s.active_draft_hidden = normed;
    s.active_draft_h_proj = h_proj;

    run_graph(d, "dflash2_draft_batch", deps, 4, variant, [&]() {
        for (size_t l = 0; l < dflash2_layers; ++l) {
            const auto& ly = s.layers[l];
            // ---- Attention block ----
            const bool q8_ak = d.q8_wide && ly.attn_kproj.kind == 8;
            const bool soa16_ak = dflash2_use_soa16(d, &ly.attn_kproj, 1);
            dflash2_rmsnorm_kernel<<<unsigned(b_pad), 256, 0, d.stream>>>(
                hidden, ly.attn_norm, width, normed,
                q8_ak ? q8_xq : nullptr, (q8_ak && !soa16_ak) ? q8_xd : nullptr, 0, b_pad);
            dflash2_project(d, &ly.attn_kproj, 1, normed, dyn, b_pad, width, conv_proj, q8_xq, q8_xd, q8_ak);

            Matrix qkv_m[3] = {ly.q_proj, ly.k_proj, ly.v_proj};
            qkv_m[1].output_offset = q_dim;
            qkv_m[2].output_offset = q_dim + kv_dim;
            const bool q8_qkv = d.q8_wide && ly.q_proj.kind == 8 && ly.k_proj.kind == 8 && ly.v_proj.kind == 8;
            const bool soa16_qkv = dflash2_use_soa16(d, qkv_m, 3);
            dflash2_conv_batch_kernel<<<dim3(unsigned(width / 256), unsigned(b_pad)), 256, 0, d.stream>>>(
                normed, dyn, ly.attn_base, meta, 0, q8_qkv ? nullptr : conv_buf, width, groups,
                q8_qkv ? q8_xq : nullptr, (q8_qkv && !soa16_qkv) ? q8_xd : nullptr, b_pad);

            dflash2_project(d, qkv_m, 3, conv_buf, qkv, b_pad, width, qkv_stride, q8_xq, q8_xd, q8_qkv);

            dflash2_qk_norm_rope_batch_kernel<<<dim3(unsigned(q_heads + kv_heads), unsigned(b_pad)), 128, 0, d.stream>>>(
                qkv, qkv_stride, ly.q_norm, ly.k_norm, meta, q_heads, sh.rope);

            const bool q8_o = d.q8_wide && ly.o_proj.kind == 8;
            const bool soa16_o = dflash2_use_soa16(d, &ly.o_proj, 1);
            const size_t layer_off = l * dflash2_window * kv_dim;
            const size_t sp_stride = dflash2_attn_splits * b_pad * q_heads;
            const size_t sp_floats = sp_stride * (dflash2_head_dim + 2);
            if (sp_floats <= dflash2_block_max * 3 * dflash2_inter) {
                float* sp_o = gate_up;
                float* sp_m = sp_o + sp_stride * dflash2_head_dim;
                float* sp_l = sp_m + sp_stride;
                dflash2_sliding_attention_batch_splitk_kernel<<<dim3(unsigned(q_heads / 2), unsigned(dflash2_batch_max_pairs), unsigned(dflash2_attn_splits)), 256, 0, d.stream>>>(
                    qkv, qkv_stride, meta, layer_off, b_pad, sp_o, sp_m, sp_l, q_heads, kv_heads, sh.causal);
                dflash2_sliding_attention_reduce_kernel<<<dim3(unsigned(q_heads), unsigned(b_pad)), 128, 0, d.stream>>>(
                    sp_o, sp_m, sp_l, b_pad, q_heads,
                    q8_o ? nullptr : attn_out, q8_o ? q8_xq : nullptr, (q8_o && !soa16_o) ? q8_xd : nullptr, meta);
            } else {
                dflash2_sliding_attention_batch_kernel<<<dim3(unsigned(q_heads / 2), unsigned(dflash2_batch_max_pairs)), 256, 0, d.stream>>>(
                    qkv, qkv_stride, meta, layer_off, b_pad, q8_o ? nullptr : attn_out,
                    q8_o ? q8_xq : nullptr, (q8_o && !soa16_o) ? q8_xd : nullptr, q_heads, kv_heads, sh.causal);
            }

            dflash2_project(d, &ly.o_proj, 1, attn_out, branch_out, b_pad, q_dim, width, q8_xq, q8_xd, q8_o);
#if defined(__HIPCC__)
            if (s.parts == 2) {
                const unsigned sum_threads = unsigned(width / 4);
                const unsigned max_coop = std::max<unsigned>(1u, cooperative_allreduce_max_blocks(d, sum_threads));
                const unsigned sum_grid = std::min<unsigned>(unsigned(b_pad), max_coop);
                dflash2_sum_conv_add_batch_kernel<<<sum_grid, sum_threads, 0, d.stream>>>(
                    branch_out, dyn, ly.attn_base, meta, hidden, uint32_t(b_pad), uint32_t(s.part),
                    d.sums.state, d.sums.peer_flag, d.sums.peer_inbox, d.sums.inbox, d.sums.capacity, d.await_timeout, width, groups);
            } else
#endif
            {
                dflash2_conv_add_batch_kernel<<<dim3(unsigned(width / 256), unsigned(b_pad)), 256, 0, d.stream>>>(
                    branch_out, dyn, ly.attn_base, meta, hidden, width, groups);
            }

            // ---- MLP block ----
            const bool q8_fk = d.q8_wide && ly.ffn_kproj.kind == 8;
            const bool soa16_fk = dflash2_use_soa16(d, &ly.ffn_kproj, 1);
            dflash2_rmsnorm_kernel<<<unsigned(b_pad), 256, 0, d.stream>>>(
                hidden, ly.ffn_norm, width, normed,
                q8_fk ? q8_xq : nullptr, (q8_fk && !soa16_fk) ? q8_xd : nullptr, 0, b_pad);
            dflash2_project(d, &ly.ffn_kproj, 1, normed, dyn, b_pad, width, conv_proj, q8_xq, q8_xd, q8_fk);

            Matrix gu_m[2] = {ly.gate_proj, ly.up_proj};
            gu_m[1].output_offset = inter;
            const bool q8_gu = d.q8_wide && ly.gate_proj.kind == 8 && ly.up_proj.kind == 8;
            const bool soa16_gu = dflash2_use_soa16(d, gu_m, 2);
            dflash2_conv_batch_kernel<<<dim3(unsigned(width / 256), unsigned(b_pad)), 256, 0, d.stream>>>(
                normed, dyn, ly.ffn_base, meta, 0, q8_gu ? nullptr : conv_buf, width, groups,
                q8_gu ? q8_xq : nullptr, (q8_gu && !soa16_gu) ? q8_xd : nullptr, b_pad);

            dflash2_project(d, gu_m, 2, conv_buf, gate_up, b_pad, width, 2 * inter, q8_xq, q8_xd, q8_gu);

            const bool q8_down = d.q8_wide && ly.down_proj.kind == 8;
            const bool soa16_down = dflash2_use_soa16(d, &ly.down_proj, 1);
            dflash2_swiglu_kernel<<<dim3(unsigned((inter + 255) / 256), unsigned(b_pad)), 256, 0, d.stream>>>(
                gate_up, b_pad, q8_down ? nullptr : mlp_prod,
                q8_down ? q8_xq : nullptr, (q8_down && !soa16_down) ? q8_xd : nullptr, inter);
            dflash2_project(d, &ly.down_proj, 1, mlp_prod, branch_out, b_pad, inter, width, q8_xq, q8_xd, q8_down);
#if defined(__HIPCC__)
            if (s.parts == 2) {
                const unsigned sum_threads = unsigned(width / 4);
                const unsigned max_coop = std::max<unsigned>(1u, cooperative_allreduce_max_blocks(d, sum_threads));
                const unsigned sum_grid = std::min<unsigned>(unsigned(b_pad), max_coop);
                dflash2_sum_conv_add_batch_kernel<<<sum_grid, sum_threads, 0, d.stream>>>(
                    branch_out, dyn, ly.ffn_base, meta, hidden, uint32_t(b_pad), uint32_t(s.part),
                    d.sums.state, d.sums.peer_flag, d.sums.peer_inbox, d.sums.inbox, d.sums.capacity, d.await_timeout, width, groups);
            } else
#endif
            {
                dflash2_conv_add_batch_kernel<<<dim3(unsigned(width / 256), unsigned(b_pad)), 256, 0, d.stream>>>(
                    branch_out, dyn, ly.ffn_base, meta, hidden, width, groups);
            }
        }

        // Final RMSNorm + pack non-anchor rows into `normed` (always executed on both TP=2 parts so
        // split lm_head reads valid `active_draft_hidden` on peer GPU 0 as well as head GPU 1).
        const bool run_hp = !(s.parts == 2 && s.part == 0);
        const bool q8_hp = run_hp && d.q8_wide && s.hidden_proj.kind == 8;
        const bool soa16_hp = dflash2_use_soa16(d, &s.hidden_proj, 1);
        dflash2_rmsnorm_batch_pack_kernel<<<unsigned(b_pad), 256, 0, d.stream>>>(
            hidden, s.norm, meta, width, normed,
            q8_hp ? q8_xq : nullptr, (q8_hp && !soa16_hp) ? q8_xd : nullptr, b_pad);
        if (run_hp) {
            dflash2_project(d, &s.hidden_proj, 1, normed, h_proj, b_pad, width, dflash2_selector_rank, q8_xq, q8_xd, q8_hp);
        }
        check(hipGetLastError());
    });

    if (hidden_proj_out || hidden_out) {
        Piece pieces[2];
        size_t count = 0;
        if (hidden_proj_out) pieces[count++] = {hidden_proj_out, h_proj, total_gamma * dflash2_selector_rank * sizeof(float)};
        if (hidden_out) pieces[count++] = {hidden_out, normed, total_gamma * width * sizeof(float)};
        download_pieces(d, pieces, count);
    }
}

// Shared target lm_head on the `rows` (1..=7) normalized hidden vectors in `s.active_draft_hidden`
// (skipping target HyperConnection), returning top `top_count` (logit, token_id) pairs per row.
// When `hidden_proj_out != nullptr`, also downloads `s.active_draft_h_proj` in the same host sync.
// Lifetime contract: after `dflash2_draft_batch`, `s.active_draft_hidden` aliases `normed` inside
// `s.scratch` (which the next `dflash2_draft`/`dflash2_ingest` overwrites), so callers MUST invoke
// `dflash2_head` immediately after `dflash2_draft_batch` (enforced by `Group::dflash2_draft_and_head_batch`).
void dflash2_head_slice(Device& d, const void* head_weight, int head_kind, size_t vocabulary,
                        size_t split, void* peer_head, size_t row_off, size_t rows, unsigned top_count,
                        float* best_out, float* hidden_proj_out) {
    const size_t width = d.dflash2->shape->hidden;
    const size_t row_bytes = matrix_row_bytes(head_kind, width);
    const float* hidden = d.dflash2->active_draft_hidden + row_off * width;
    const float* h_proj = d.dflash2->active_draft_h_proj + row_off * dflash2_selector_rank;
    if (!split) {
        const bool reduced = d.draft_rows && d.draft_rows < vocabulary;
        const size_t read_vocab = reduced ? d.draft_rows : vocabulary;
        const size_t extra_count = reduced ? d.draft_extra_count : 0;
#if !defined(__HIPCC__)
        const size_t extra_read = extra_count && d.draft_extra_capacity >= extra_count
            ? std::min(d.draft_extra_capacity, ((extra_count + 1023) / 1024) * 1024)
            : extra_count;
#else
        const size_t extra_read = extra_count;
#endif
        const uint8_t* extras = reduced ? d.draft_extras : nullptr;
        const int32_t* extra_tokens = reduced ? d.draft_extra_tokens : nullptr;
        const size_t read = read_vocab + extra_read;
        if (rows * read > d.output_capacity) {
            const size_t step = d.output_capacity / read;
            if (!step) throw std::runtime_error("DFlash2 head exceeds device scratch capacity");
            for (size_t off = 0; off < rows; off += step) {
                const size_t chunk = std::min(step, rows - off);
                dflash2_head_slice(d, head_weight, head_kind, vocabulary, split, peer_head,
                                   row_off + off, chunk, top_count,
                                   best_out + off * 2 * top_count,
                                   hidden_proj_out ? hidden_proj_out + off * dflash2_selector_rank : nullptr);
            }
            return;
        }
        if (qwen_head_top_floats > d.input_capacity || extra_read > 0x7fffu)
            throw std::runtime_error("DFlash2 head exceeds device scratch capacity");
        const Matrix own[2] = {
            {static_cast<const uint8_t*>(head_weight), row_bytes, read_vocab, width, 0, 0, 0, head_kind},
            {extras, row_bytes, extra_read, width, 0, read_vocab, 0, head_kind},
        };
        auto launches = [&]() {
            gemv_qwen(d, own, extra_read ? 2 : 1, hidden, d.output, rows, width, read);
            apply_head_lora(d, hidden, width, d.output, read, rows, width, 0, read_vocab, extra_read, extra_tokens);
#if !defined(__HIPCC__)
            if (extra_read) {
                head_mask_unused<<<unsigned((extra_read + 255) / 256), 256, 0, d.stream>>>(
                    d.output, rows, read, read_vocab, extra_tokens, extra_read);
            }
#endif
            row_top(d, d.output, rows, read, read, top_count, d.input + qwen_verify_max * 2 * head_top_max, d.input);
            if (extra_read) {
                dflash2_extra_tokens_kernel<<<unsigned(rows), 64, 0, d.stream>>>(
                    d.input, uint32_t(rows), uint32_t(read_vocab), extra_tokens, uint32_t(extra_read), top_count);
            }
            check(hipGetLastError());
        };
        void* deps[9] = {const_cast<void*>(head_weight), const_cast<uint8_t*>(extras), const_cast<int32_t*>(extra_tokens),
                         const_cast<float*>(hidden), d.input, d.output, d.head_lora.a, d.head_lora.b, d.head_lora.t};
        static_assert(qwen_verify_max < 128 && (size_t(head_top_max) << 7) < output_head_extras_at,
                      "dflash2-head variant bit fields must not collide");
        const size_t variant = rows + (size_t(top_count) << 7) + output_head_extras_at * extra_read + (read_vocab << 32);
        if (extra_read) output_head_forget(d, variant, "dflash2-head");
        run_small_graph(d, "dflash2-head", deps, 9, variant, launches);
        if (hidden_proj_out) {
            Piece pieces[2] = {
                {best_out, d.input, rows * 2 * top_count * sizeof(float)},
                {hidden_proj_out, h_proj, rows * dflash2_selector_rank * sizeof(float)},
            };
            download_pieces(d, pieces, 2);
        } else {
            download(d, best_out, d.input, rows * 2 * top_count * sizeof(float));
        }
        if (d.dflash2->parts == 2 && d.sums.peer) {
            head_on_device(d.sums.peer->ordinal, [&]() { check(hipStreamSynchronize(d.sums.peer->stream)); });
            qwen_sums_settle(d);
        }
        return;
    }

    // 2-GPU split head (same layout & draft_vocabulary support as output_head_split / draft_head).
    Device* peer = d.link.peer;
    if (!peer || split >= vocabulary || !peer_head)
        throw std::runtime_error("invalid DFlash2 split head");
    auto lower = peer->allocations.find(peer_head);
    if (lower == peer->allocations.end() || lower->second != split * row_bytes)
        throw std::runtime_error("invalid DFlash2 peer head allocation");

    HeadRows rows_of{split, split, vocabulary, 0, nullptr, nullptr};
    if (d.draft_rows && d.draft_rows < vocabulary) {
        size_t low = std::min({split, (d.draft_rows + d.draft_extra_count) / 2, d.draft_rows - 1});
        const bool head_q8_soa = head_kind == 8 && (
            q8_ptr_in_soa(d, static_cast<const uint8_t*>(head_weight)) ||
            q8_ptr_in_soa(*peer, static_cast<const uint8_t*>(peer_head)));
        const bool head_k16_soa = kquant_k16_kind(head_kind) && (
            kquant_k16_ptr_in_soa(d, head_kind, static_cast<const uint8_t*>(head_weight)) ||
            kquant_k16_ptr_in_soa(*peer, head_kind, static_cast<const uint8_t*>(peer_head)));
        const bool head_soa = head_q8_soa || head_k16_soa;
        if (head_soa) {
            if (d.draft_rows < 2 * Q8_SOA_TILE_ROWS || (d.draft_rows % Q8_SOA_TILE_ROWS) != 0 || split < Q8_SOA_TILE_ROWS) {
                throw std::runtime_error("SoA split DFlash2 head requires 16-row-aligned draft_rows");
            }
            const size_t max_low = std::min(split & ~size_t(Q8_SOA_TILE_ROWS - 1), d.draft_rows - Q8_SOA_TILE_ROWS);
            low = std::clamp<size_t>(low & ~size_t(Q8_SOA_TILE_ROWS - 1), Q8_SOA_TILE_ROWS, max_low);
            if ((low % Q8_SOA_TILE_ROWS) != 0 || ((d.draft_rows - low) % Q8_SOA_TILE_ROWS) != 0) {
                throw std::runtime_error("SoA split DFlash2 head alignment invariant violated");
            }
        }
        rows_of = {low, low, d.draft_rows, d.draft_extra_count, d.draft_extras, d.draft_extra_tokens};
    }
    const size_t low_rows = rows_of.low;
    const size_t high_rows = rows_of.end - rows_of.first;
    const size_t own_rows = high_rows + rows_of.extra_count;
    if (d.head_lora.rank != peer->head_lora.rank)
        throw std::runtime_error("DFlash2 split head LoRA mismatch between devices");
    if (d.head_lora.rank && (d.head_lora.hidden != width || peer->head_lora.hidden != width ||
                             d.head_lora.b_stride != vocabulary || peer->head_lora.b_stride < low_rows))
        throw std::runtime_error("invalid DFlash2 split head LoRA layout");

    const bool tp2_local = d.dflash2->parts == 2 && peer->dflash2 && peer->dflash2->parts == 2;
    if (rows * own_rows > d.output_capacity || rows * low_rows > peer->output_capacity ||
        (!tp2_local && rows > peer->link.rows)) {
        size_t step = std::min(d.output_capacity / own_rows, peer->output_capacity / low_rows);
        if (!tp2_local) step = std::min(step, peer->link.rows);
        if (!step) throw std::runtime_error("DFlash2 split head exceeds scratch capacity");
        for (size_t off = 0; off < rows; off += step) {
            const size_t chunk = std::min(step, rows - off);
            dflash2_head_slice(d, head_weight, head_kind, vocabulary, split, peer_head,
                               row_off + off, chunk, top_count,
                               best_out + off * 2 * top_count,
                               hidden_proj_out ? hidden_proj_out + off * dflash2_selector_rank : nullptr);
        }
        return;
    }
    if (2 * qwen_head_top_floats > d.input_capacity ||
        qwen_head_top_floats + (peer->link.direct ? 0 : rows * width) > peer->input_capacity ||
        head_peer_payload_off + rows * 2 * top_count > d.link.rows * width ||
        (!tp2_local && rows * width > peer->link.rows * width))
        throw std::runtime_error("DFlash2 split head exceeds scratch capacity");

    const bool sums = tp2_local && d.sums.peer == peer && peer->sums.peer == &d;
    if (!tp2_local) {
        peer_send(d, hidden, rows, width, width, 0);
        flush_launches(d);
    }
    const Matrix own[2] = {
        {static_cast<const uint8_t*>(head_weight) + rows_of.first * row_bytes, row_bytes, high_rows, width, 0, 0, 0, head_kind},
        {rows_of.extras, row_bytes, rows_of.extra_count, width, 0, high_rows, 0, head_kind},
    };
    float* ranked = d.input;
    float* merged = ranked + qwen_head_top_floats;
    gemv_qwen(d, own, rows_of.extra_count ? 2 : 1, hidden, d.output, rows, width, own_rows);
    apply_head_lora(d, hidden, width, d.output, own_rows, rows, width, rows_of.first, high_rows, rows_of.extra_count, rows_of.extra_tokens);
    row_top(d, d.output, rows, own_rows, own_rows, top_count, ranked + qwen_verify_max * 2 * head_top_max, ranked);
    check(hipGetLastError());
    flush_launches(d);

    float* received = peer_partials(d.link);
    head_on_device(peer->ordinal, [&]() {
        Device& h = *peer;
        const Matrix low{static_cast<const uint8_t*>(peer_head), row_bytes, low_rows, width, 0, 0, 0, head_kind};
        float* ranked_p = h.input;
        const float* mixed_rows = nullptr;
        if (tp2_local) {
            mixed_rows = h.dflash2->active_draft_hidden + row_off * width;
        } else {
            peer_receive_rows(h);
            mixed_rows = peer_inputs(h.link);
            if (!h.link.direct) {
                float* local = ranked_p + qwen_head_top_floats;
                peer_copy<<<unsigned((rows * width + 255) / 256), 256, 0, h.stream>>>(local, mixed_rows, rows, width, width);
                mixed_rows = local;
            }
        }
        gemv_qwen(h, &low, 1, mixed_rows, h.output, rows, width, low_rows);
        apply_head_lora(h, mixed_rows, width, h.output, low_rows, rows, width, 0, low_rows);
        row_top(h, h.output, rows, low_rows, low_rows, top_count, ranked_p + qwen_verify_max * 2 * head_top_max, ranked_p);
        peer_copy<<<1, 256, 0, h.stream>>>(peer_remote_partials(h.link) + head_peer_payload_off, ranked_p, 1, rows * 2 * top_count, 0);
        peer_signal_peer(h, sums);
        check(hipGetLastError());
        flush_launches(h);
    });
    peer_receive(d, sums);
    head_top_merge<<<unsigned(rows), 32, 0, d.stream>>>(
        ranked, received + head_peer_payload_off, uint32_t(rows_of.first), uint32_t(high_rows), rows_of.extra_tokens, top_count, merged);
    check(hipGetLastError());

    uint32_t counters[2][8] = {};
    uint8_t* peer_counters = nullptr;
    head_on_device(peer->ordinal, [&]() {
        peer_counters = io_slot(*peer, 32);
        check(hipMemcpyAsync(peer_counters, peer->link.counters, 32, hipMemcpyDeviceToHost, peer->stream));
    });
    Piece pieces[3] = {
        {counters[0], d.link.counters, 32},
        {best_out, merged, rows * 2 * top_count * sizeof(float)},
        {hidden_proj_out, h_proj, rows * dflash2_selector_rank * sizeof(float)},
    };
    download_pieces(d, pieces, hidden_proj_out ? 3 : 2);
    check(hipStreamSynchronize(d.helper_stream));
    head_on_device(peer->ordinal, [&]() {
        check(hipStreamSynchronize(peer->stream));
        check(hipStreamSynchronize(peer->helper_stream));
        std::memcpy(counters[1], peer_counters, 32);
    });
    peer->io_used = 0;
    const bool check_sums = (sums && (counters[0][peer_partial_counters + 3] || counters[1][peer_partial_counters + 3])) ||
                            (tp2_local && !sums);
    if (check_sums) {
        std::exception_ptr sums_err;
        try { qwen_sums_settle(d); } catch (...) { sums_err = std::current_exception(); }
        peer_counters_check(d, counters);
        if (sums_err) std::rethrow_exception(sums_err);
    } else {
        peer_counters_check(d, counters);
    }
}

void dflash2_head(Device& d, const void* head_weight, int head_kind, size_t vocabulary,
                  size_t split, void* peer_head, size_t rows, unsigned top_count, float* best_out, float* hidden_proj_out) {
    if (!d.dflash2 || !head_weight || !vocabulary || !rows || rows >= qwen_verify_max ||
        !top_count || top_count > head_top_max || !best_out)
        throw std::runtime_error("invalid DFlash2 output head");
    const size_t width = d.dflash2->shape->hidden;
    const size_t row_bytes = matrix_row_bytes(head_kind, width);
    auto found = d.allocations.find(const_cast<void*>(head_weight));
    if (found == d.allocations.end() || found->second != vocabulary * row_bytes)
        throw std::runtime_error("invalid DFlash2 head weight allocation");
    dflash2_head_slice(d, head_weight, head_kind, vocabulary, split, peer_head, 0, rows, top_count, best_out, hidden_proj_out);
}

void dflash2_copy_tap(Device& dst, Device& src, int prefill, size_t dst_row, size_t src_row, size_t rows, uint32_t slot_mask) {
    if (!rows || !slot_mask) return;
    if (&dst == &src && dst_row == src_row) return;
    if (!src.dflash_shape || src.dflash_shape != dst.dflash_shape) throw std::runtime_error("invalid DFlash2 tap copy: the taps differ");
    const size_t width = src.dflash_shape->hidden, feat = src.dflash_shape->feat();
    if (prefill) {
        if (!dst.dflash_prefill_tap || !src.dflash_prefill_tap ||
            dst_row + rows > dst.dflash_prefill_cap || src_row + rows > src.dflash_prefill_cap)
            throw std::runtime_error("invalid DFlash2 prefill tap copy");
        if ((slot_mask & 0x1fu) == 0x1fu) {
            const size_t bytes = rows * feat * sizeof(__half);
            std::vector<uint8_t> buf(bytes);
            on_device(src.ordinal, [&]() {
                download(src, buf.data(), src.dflash_prefill_tap + src_row * feat, bytes);
            });
            on_device(dst.ordinal, [&]() {
                upload(dst, dst.dflash_prefill_tap + dst_row * feat, buf.data(), bytes);
                check(hipStreamSynchronize(dst.stream));
            });
            return;
        }
        const size_t row_bytes = feat * sizeof(__half);
        std::vector<uint8_t> sbuf(rows * row_bytes), dbuf(rows * row_bytes);
        on_device(src.ordinal, [&]() {
            download(src, sbuf.data(), src.dflash_prefill_tap + src_row * feat, rows * row_bytes);
        });
        on_device(dst.ordinal, [&]() {
            download(dst, dbuf.data(), dst.dflash_prefill_tap + dst_row * feat, rows * row_bytes);
        });
        const size_t slot_bytes = width * sizeof(__half);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t slot = 0; slot < 5; ++slot) {
                if (slot_mask & (1u << slot)) {
                    std::memcpy(dbuf.data() + r * row_bytes + slot * slot_bytes,
                                sbuf.data() + r * row_bytes + slot * slot_bytes, slot_bytes);
                }
            }
        }
        on_device(dst.ordinal, [&]() {
            upload(dst, dst.dflash_prefill_tap + dst_row * feat, dbuf.data(), rows * row_bytes);
            check(hipStreamSynchronize(dst.stream));
        });
    } else {
        if (!dst.dflash_tap || !src.dflash_tap || dst_row + rows > qwen_verify_max || src_row + rows > qwen_verify_max)
            throw std::runtime_error("invalid DFlash2 verify tap copy");
        const size_t row_bytes = feat * sizeof(float);
        std::vector<uint8_t> sbuf(rows * row_bytes), dbuf(rows * row_bytes);
        on_device(src.ordinal, [&]() {
            download(src, sbuf.data(), src.dflash_tap + src_row * feat, rows * row_bytes);
        });
        on_device(dst.ordinal, [&]() {
            download(dst, dbuf.data(), dst.dflash_tap + dst_row * feat, rows * row_bytes);
        });
        const size_t slot_bytes = width * sizeof(float);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t slot = 0; slot < 5; ++slot) {
                if (slot_mask & (1u << slot)) {
                    std::memcpy(dbuf.data() + r * row_bytes + slot * slot_bytes,
                                sbuf.data() + r * row_bytes + slot * slot_bytes, slot_bytes);
                }
            }
        }
        on_device(dst.ordinal, [&]() {
            upload(dst, dst.dflash_tap + dst_row * feat, dbuf.data(), rows * row_bytes);
            check(hipStreamSynchronize(dst.stream));
        });
    }
}

} // namespace sdgpu

extern "C" {

int sd_dflash2_enable_tap(void* handle, uint64_t prefill_rows) {
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        const sdgpu::DFlash2Shape* shape = sdgpu::dflash2_shape_of(d.qwen_model);
        if (!shape) throw std::runtime_error("the DFlash2 drafters are Qwen3.8-Flash-Next's and Qwen4-35B-A3B's");
        if (prefill_rows > sdgpu::dflash2_window) throw std::runtime_error("invalid DFlash2 prefill tap rows");
        if (d.dflash_shape && d.dflash_shape != shape) throw std::runtime_error("the DFlash2 taps were made for another model");
        d.dflash_shape = shape;
        for (size_t slot = 0; slot < 5; ++slot) d.dflash_layers[slot] = shape->layers[slot];
        if (!d.dflash_tap) {
            d.dflash_tap = static_cast<float*>(sdgpu::allocate(d, sdgpu::qwen_verify_max * shape->feat() * sizeof(float)));
        }
        if (prefill_rows && prefill_rows > d.dflash_prefill_cap) {
            d.dflash_prefill_tap = static_cast<__half*>(sdgpu::allocate(d, size_t(prefill_rows) * shape->feat() * sizeof(__half)));
            d.dflash_prefill_cap = size_t(prefill_rows);
        }
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_arm_prefill(void* handle, uint64_t tap_begin, uint64_t tap_count) {
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        if (tap_count && (!d.dflash_prefill_tap || tap_count > d.dflash_prefill_cap))
            throw std::runtime_error("DFlash2 prefill tap exceeds allocated capacity");
        d.dflash_tap_begin = size_t(tap_begin);
        d.dflash_tap_count = size_t(tap_count);
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_copy_tap(void* dst_handle, void* src_handle, int prefill, uint64_t dst_row, uint64_t src_row,
                        uint64_t rows, uint32_t slot_mask) {
    try {
        sdgpu::dflash2_copy_tap(sdgpu::device(dst_handle), sdgpu::device(src_handle), prefill,
                                size_t(dst_row), size_t(src_row), size_t(rows), slot_mask);
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_create(void* handle, const sd_dflash2_weights* weights) {
    try {
        if (!weights) throw std::runtime_error("null DFlash2 weights");
        sdgpu::dflash2_create(sdgpu::device(handle), *weights);
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_create_part(void* handle, const sd_dflash2_weights* weights, uint64_t parts, uint64_t part) {
    try {
        if (!weights) throw std::runtime_error("null DFlash2 weights");
        sdgpu::dflash2_create(sdgpu::device(handle), *weights, size_t(parts), size_t(part));
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_reset(void* handle, uint64_t floor_pos) {
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
        constexpr uint64_t rewind_flag = uint64_t(1) << 63;
        if (floor_pos & rewind_flag) {
            const size_t pos = size_t(floor_pos & ~rewind_flag);
            if (pos >= d.dflash2->ring_begin && pos <= d.dflash2->ring_end) {
                d.dflash2->ring_end = pos;
                return 0;
            }
            d.dflash2->ring_begin = pos;
            d.dflash2->ring_end = pos;
            return 0;
        }
        d.dflash2->ring_begin = size_t(floor_pos);
        d.dflash2->ring_end = size_t(floor_pos);
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_ingest(void* handle, int source_kind, const void* host_tap, uint64_t base_pos, uint64_t rows) {
    try {
        sdgpu::dflash2_ingest(sdgpu::device(handle), source_kind, host_tap, size_t(base_pos), size_t(rows));
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_ingest_verify_slot(void* handle, uint64_t slot, uint64_t row_off, uint64_t base_pos, uint64_t rows) {
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
        if (!rows) return 0;
        if (slot >= d.dflash2_slots.size()) throw std::runtime_error("invalid DFlash2 VRAM slot");
        sdgpu::DFlash2State& s = *d.dflash2;
        if (d.active_vram_slot < d.dflash2_slots.size()) {
            d.dflash2_slots[d.active_vram_slot].ring_begin = s.ring_begin;
            d.dflash2_slots[d.active_vram_slot].ring_end = s.ring_end;
        }
        auto& target = d.dflash2_slots[size_t(slot)];
        const size_t prev_slot = d.active_vram_slot;
        s.k_ring = target.k_ring;
        s.v_ring = target.v_ring;
        s.ring_begin = target.ring_begin;
        s.ring_end = target.ring_end;
        struct RestoreGuard {
            sdgpu::Device& dev;
            sdgpu::DFlash2State& st;
            size_t slot_idx;
            size_t prev_idx;
            ~RestoreGuard() {
                dev.dflash2_slots[slot_idx].ring_begin = st.ring_begin;
                dev.dflash2_slots[slot_idx].ring_end = st.ring_end;
                if (prev_idx < dev.dflash2_slots.size()) {
                    const auto& p = dev.dflash2_slots[prev_idx];
                    st.k_ring = p.k_ring;
                    st.v_ring = p.v_ring;
                    st.ring_begin = p.ring_begin;
                    st.ring_end = p.ring_end;
                }
            }
        } guard{d, s, size_t(slot), prev_slot};
        sdgpu::dflash2_ingest(d, 0, nullptr, size_t(base_pos), size_t(rows), size_t(row_off));
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_ingest_verify_batch(void* handle, const sd_dflash2_ingest_slot* slots, uint64_t num_slots) {
    try {
        sdgpu::dflash2_ingest_verify_batch(sdgpu::device(handle), slots, size_t(num_slots));
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_ingest_prefill_slot(void* handle, uint64_t slot, uint64_t tap_off, uint64_t base_pos, uint64_t rows) {
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
        if (!rows) return 0;
        if (slot >= d.dflash2_slots.size()) throw std::runtime_error("invalid DFlash2 VRAM slot");
        sdgpu::DFlash2State& s = *d.dflash2;
        if (d.active_vram_slot < d.dflash2_slots.size()) {
            d.dflash2_slots[d.active_vram_slot].ring_begin = s.ring_begin;
            d.dflash2_slots[d.active_vram_slot].ring_end = s.ring_end;
        }
        auto& target = d.dflash2_slots[size_t(slot)];
        const size_t prev_slot = d.active_vram_slot;
        s.k_ring = target.k_ring;
        s.v_ring = target.v_ring;
        s.ring_begin = target.ring_begin;
        s.ring_end = target.ring_end;
        struct RestoreGuard {
            sdgpu::Device& dev;
            sdgpu::DFlash2State& st;
            size_t slot_idx;
            size_t prev_idx;
            ~RestoreGuard() {
                dev.dflash2_slots[slot_idx].ring_begin = st.ring_begin;
                dev.dflash2_slots[slot_idx].ring_end = st.ring_end;
                if (prev_idx < dev.dflash2_slots.size()) {
                    const auto& p = dev.dflash2_slots[prev_idx];
                    st.k_ring = p.k_ring;
                    st.v_ring = p.v_ring;
                    st.ring_begin = p.ring_begin;
                    st.ring_end = p.ring_end;
                }
            }
        } guard{d, s, size_t(slot), prev_slot};
        sdgpu::dflash2_ingest(d, 1, nullptr, size_t(base_pos), size_t(rows), size_t(tap_off));
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_draft(void* handle, uint64_t start_pos, uint64_t block_size, const float* noise_embeddings,
                     float* hidden_proj_out, float* hidden_out) {
    try {
        sdgpu::dflash2_draft(sdgpu::device(handle), size_t(start_pos), size_t(block_size),
                             noise_embeddings, hidden_proj_out, hidden_out);
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_validate_batch(void* handle, const sd_dflash2_batch_slot* slots, uint64_t num_slots) {
    try {
        sdgpu::dflash2_validate_batch(sdgpu::device(handle), slots, size_t(num_slots));
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_draft_batch(void* handle, const sd_dflash2_batch_slot* slots, uint64_t num_slots,
                           const float* noise_embeddings, float* hidden_proj_out, float* hidden_out) {
    try {
        sdgpu::dflash2_draft_batch(sdgpu::device(handle), slots, size_t(num_slots),
                                   noise_embeddings, hidden_proj_out, hidden_out);
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_head(void* handle, const void* head_weight, int head_kind, uint64_t vocabulary, uint64_t split,
                    void* peer_head, uint64_t rows, unsigned int top_count, float* best_out, float* hidden_proj_out) {
    try {
        sdgpu::dflash2_head(sdgpu::device(handle), head_weight, head_kind, size_t(vocabulary),
                            size_t(split), peer_head, size_t(rows), top_count, best_out, hidden_proj_out);
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_ring_info(void* handle, uint64_t* ring_begin, uint64_t* ring_end, uint64_t* bytes_out) {
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
        const auto& s = *d.dflash2;
        const size_t end = s.ring_end;
        const size_t begin = end > s.ring_begin + sdgpu::dflash2_window ? end - sdgpu::dflash2_window : std::min(s.ring_begin, end);
        const size_t count = end - begin;
        const size_t row_bytes = s.kv_heads * sdgpu::dflash2_head_dim * sizeof(__half);
        const size_t total = sdgpu::dflash2_layers * 2 * count * row_bytes;
        if (ring_begin) *ring_begin = uint64_t(begin);
        if (ring_end) *ring_end = uint64_t(end);
        if (bytes_out) *bytes_out = uint64_t(total);
        return 0;
    } catch (const std::exception& e) { sdgpu::last_error = e.what(); return -1; }
}

int sd_dflash2_save_ring(void* handle, void* dst, uint64_t bytes, uint64_t* ring_begin, uint64_t* ring_end) {
    sdgpu::Device* d_ptr = nullptr;
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        d_ptr = &d;
        if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
        const auto& s = *d.dflash2;
        const size_t end = s.ring_end;
        const size_t begin = end > s.ring_begin + sdgpu::dflash2_window ? end - sdgpu::dflash2_window : std::min(s.ring_begin, end);
        const size_t count = end - begin;
        const size_t kv_dim = s.kv_heads * sdgpu::dflash2_head_dim;
        const size_t row_bytes = kv_dim * sizeof(__half);
        const size_t need = sdgpu::dflash2_layers * 2 * count * row_bytes;
        if (bytes != need || (need && !dst)) throw std::runtime_error("invalid DFlash2 ring save buffer");
        if (need) {
            const size_t first_slot = begin % sdgpu::dflash2_window;
            const size_t chunk1 = std::min(count, sdgpu::dflash2_window - first_slot);
            const size_t chunk2 = count - chunk1;
            uint8_t* out = static_cast<uint8_t*>(dst);
            for (size_t l = 0; l < sdgpu::dflash2_layers; ++l) {
                const size_t layer_off = l * sdgpu::dflash2_window * kv_dim;
                for (const __half* ring : {s.k_ring, s.v_ring}) {
                    const __half* base = ring + layer_off;
                    sdgpu::check(hipMemcpyAsync(out, base + first_slot * kv_dim, chunk1 * row_bytes, hipMemcpyDeviceToHost, d.stream));
                    out += chunk1 * row_bytes;
                    if (chunk2) {
                        sdgpu::check(hipMemcpyAsync(out, base, chunk2 * row_bytes, hipMemcpyDeviceToHost, d.stream));
                        out += chunk2 * row_bytes;
                    }
                }
            }
            sdgpu::check(hipStreamSynchronize(d.stream));
        }
        if (ring_begin) *ring_begin = uint64_t(begin);
        if (ring_end) *ring_end = uint64_t(end);
        return 0;
    } catch (const std::exception& e) {
        if (d_ptr) (void)hipStreamSynchronize(d_ptr->stream);
        sdgpu::last_error = e.what();
        return -1;
    }
}

int sd_dflash2_restore_ring(void* handle, const void* src, uint64_t bytes, uint64_t ring_begin, uint64_t ring_end) {
    sdgpu::Device* d_ptr = nullptr;
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        d_ptr = &d;
        if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
        auto& s = *d.dflash2;
        if (ring_begin > ring_end || ring_end - ring_begin > sdgpu::dflash2_window)
            throw std::runtime_error("invalid DFlash2 ring bounds");
        const size_t count = size_t(ring_end - ring_begin);
        const size_t kv_dim = s.kv_heads * sdgpu::dflash2_head_dim;
        const size_t row_bytes = kv_dim * sizeof(__half);
        const size_t need = sdgpu::dflash2_layers * 2 * count * row_bytes;
        if (bytes != need || (need && !src)) throw std::runtime_error("invalid DFlash2 ring restore buffer");
        // Invalidate existing ring bounds before touching device memory so any partial copy failure
        // leaves the ring safely empty instead of pointing at corrupted data.
        s.ring_begin = 0;
        s.ring_end = 0;
        if (need) {
            const size_t first_slot = size_t(ring_begin) % sdgpu::dflash2_window;
            const size_t chunk1 = std::min(count, sdgpu::dflash2_window - first_slot);
            const size_t chunk2 = count - chunk1;
            const uint8_t* in = static_cast<const uint8_t*>(src);
            for (size_t l = 0; l < sdgpu::dflash2_layers; ++l) {
                const size_t layer_off = l * sdgpu::dflash2_window * kv_dim;
                for (__half* ring : {s.k_ring, s.v_ring}) {
                    __half* base = ring + layer_off;
                    sdgpu::check(hipMemcpyAsync(base + first_slot * kv_dim, in, chunk1 * row_bytes, hipMemcpyHostToDevice, d.stream));
                    in += chunk1 * row_bytes;
                    if (chunk2) {
                        sdgpu::check(hipMemcpyAsync(base, in, chunk2 * row_bytes, hipMemcpyHostToDevice, d.stream));
                        in += chunk2 * row_bytes;
                    }
                }
            }
            sdgpu::check(hipStreamSynchronize(d.stream));
        }
        s.ring_begin = size_t(ring_begin);
        s.ring_end = size_t(ring_end);
        return 0;
    } catch (const std::exception& e) {
        if (d_ptr) (void)hipStreamSynchronize(d_ptr->stream);
        sdgpu::last_error = e.what();
        return -1;
    }
}

} // extern "C"
