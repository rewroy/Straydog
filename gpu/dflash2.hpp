// Qwen3.8-Flash-Next DFlash2 block-diffusion speculative drafter (HIP / CUDA).
//
// Five dense Qwen3 layers (hidden 2560, intermediate 7680, 32 Q heads / 8 KV heads,
// head_dim 128, QK-Norm, RoPE theta=10000, non-causal sliding_window=2048) with 2-tap
// grouped dynamic causal convolutions (group_size=16) before and after both Attention
// and MLP. Target features are the 4-stream averages after target layers [5, 15, 25, 35, 45]
// concatenated along the hidden dimension (12800 -> fc -> hidden_norm -> 2560).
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
constexpr size_t dflash2_block_max = 8;
constexpr size_t dflash2_selector_rank = 256;
constexpr size_t dflash2_ingest_chunk = 64;

// ---- Target-layer 4-stream average tap kernels ----

__global__ void __launch_bounds__(256) dflash2_tap_mean_f32_kernel(
    const float* hidden, float* dst, size_t dst_stride) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    const float* h = hidden + row * 10240;
    dst[row * dst_stride + c] = 0.25f * ((h[c] + h[2560 + c]) + (h[5120 + c] + h[7680 + c]));
}

__global__ void __launch_bounds__(256) dflash2_tap_mean_fp16_kernel(
    const float* hidden, __half* dst, size_t dst_stride) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    const float* h = hidden + row * 10240;
    const float avg = 0.25f * ((h[c] + h[2560 + c]) + (h[5120 + c] + h[7680 + c]));
    dst[row * dst_stride + c] = __float2half_rn(avg);
}

void dflash2_tap_verify(Device& d, size_t layer, const float* hidden, size_t first_row, size_t rows) {
    if (!d.dflash_tap || !rows) return;
    const int slot = dflash2_tap_slot(layer);
    if (slot < 0) return;
    if (first_row + rows > verify_max) throw std::runtime_error("DFlash2 verify tap out of range");
    dflash2_tap_mean_f32_kernel<<<dim3(10, unsigned(rows)), 256, 0, d.stream>>>(
        hidden, d.dflash_tap + first_row * dflash2_feat_dim + size_t(slot) * dflash2_hidden, dflash2_feat_dim);
    check(hipGetLastError());
}

void dflash2_tap_prefill(Device& d, size_t layer, const float* hidden, size_t position, size_t first_row, size_t rows) {
    if (!d.dflash_prefill_tap || !d.dflash_tap_count || !rows) return;
    const int slot = dflash2_tap_slot(layer);
    if (slot < 0) return;
    const size_t row_pos_lo = position + first_row;
    const size_t row_pos_hi = row_pos_lo + rows;
    const size_t tap_hi = d.dflash_tap_begin + d.dflash_tap_count;
    const size_t lo = std::max(row_pos_lo, d.dflash_tap_begin);
    const size_t hi = std::min(row_pos_hi, tap_hi);
    if (lo >= hi) return;
    const size_t count = hi - lo;
    const size_t src_row = lo - position;
    const size_t dst_row = lo - d.dflash_tap_begin;
    dflash2_tap_mean_fp16_kernel<<<dim3(10, unsigned(count)), 256, 0, d.stream>>>(
        hidden + src_row * 10240,
        d.dflash_prefill_tap + dst_row * dflash2_feat_dim + size_t(slot) * dflash2_hidden,
        dflash2_feat_dim);
    check(hipGetLastError());
}

// ---- Core DFlash2 compute kernels ----

__global__ void __launch_bounds__(256) dflash2_fp16_to_f32_kernel(const __half* src, float* dst, size_t count) {
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < count; i += size_t(gridDim.x) * 256)
        dst[i] = __half2float(src[i]);
}

__global__ void __launch_bounds__(256) dflash2_rmsnorm_kernel(
    const float* x, const float* weight, size_t width, float* out) { SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const float* in = x + row * width;
    float* dst = out + row * width;
    float sq = 0.0f;
    for (size_t i = threadIdx.x; i < width; i += 256) {
        const float v = in[i];
        sq = fmaf(v, v, sq);
    }
    __shared__ float sums[256];
    sums[threadIdx.x] = sq;
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) sums[threadIdx.x] += sums[threadIdx.x + offset];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sums[0] / float(width) + 1e-6f);
    for (size_t i = threadIdx.x; i < width; i += 256) dst[i] = in[i] * inv * weight[i];
}

__global__ void __launch_bounds__(256) dflash2_conv_kernel(
    const float* x, const float* dyn, const float* base_kernel, int stage, float* out) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    const size_t g = c / 16;
    const size_t base_stage = size_t(stage) * 2 * dflash2_hidden;
    const size_t dyn_stage = (t * 2 + size_t(stage)) * 2 * 160;
    const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
    float val = w0 * x[t * dflash2_hidden + c];
    if (t > 0) {
        const float w1 = base_kernel[base_stage + dflash2_hidden + c] + dyn[dyn_stage + 160 + g];
        val = fmaf(w1, x[(t - 1) * dflash2_hidden + c], val);
    }
    out[t * dflash2_hidden + c] = val;
}

// Fused post-branch dynamic causal conv (stage=1) + residual add into `hidden`.
__global__ void __launch_bounds__(256) dflash2_conv_add_kernel(
    const float* x, const float* dyn, const float* base_kernel, float* hidden) { SD_KERNEL_ACQUIRE;
    const size_t c = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    const size_t g = c / 16;
    constexpr size_t base_stage = 2 * dflash2_hidden;
    const size_t dyn_stage = (t * 2 + 1) * 2 * 160;
    const float w0 = base_kernel[base_stage + c] + dyn[dyn_stage + g];
    float val = w0 * x[t * dflash2_hidden + c];
    if (t > 0) {
        const float w1 = base_kernel[base_stage + dflash2_hidden + c] + dyn[dyn_stage + 160 + g];
        val = fmaf(w1, x[(t - 1) * dflash2_hidden + c], val);
    }
    hidden[t * dflash2_hidden + c] += val;
}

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

// Zero-LDS, zero-barrier Q8_0 GEMV for DFlash2 (V = 1..=8 vectors).
// 16 lanes/row (exact divisor of every DFlash2 group count: 80, 128, 240, 400 -> zero tail waste),
// 2 rows per 16-lane half-warp (4 rows per 32-thread warp), 128 threads/block (16 rows/block).
struct DFlash2Q8List {
    const uint8_t* data[3];
    size_t rows[3];
    size_t output_offset[3];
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

template<int V>
__global__ void __launch_bounds__(128) dflash2_q8_soa_gemv_kernel(
    DFlash2Q8List list, const uint32_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ output, size_t cols, size_t output_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const size_t g_steps = groups / 16;
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned hw = lane / 16;
    const unsigned sub = lane % 16;
    size_t rq = size_t(blockIdx.x) * 4 + warp;
    const uint8_t* tile_base = nullptr;
    size_t out_row0 = 0;
    for (unsigned i = 0; i < list.count; ++i) {
        const size_t m_rqs = list.rows[i] / 4;
        if (rq < m_rqs) {
            tile_base = list.data[i] + rq * (g_steps * 2 * 1088);
            out_row0 = list.output_offset[i] + rq * 4 + hw * 2;
            break;
        }
        rq -= m_rqs;
    }
    if (!tile_base) return;
    const size_t out_row1 = out_row0 + 1;

    float sum0[V], sum1[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) { sum0[v] = 0.0f; sum1[v] = 0.0f; }

    const uint4* xq_lo = reinterpret_cast<const uint4*>(xq);
    const uint4* xq_hi = xq_lo + size_t(V) * groups;

    for (size_t gs = 0; gs < g_steps; ++gs) {
        const uint8_t* tile0 = tile_base + (gs * 2) * 1088;
        const uint8_t* tile1 = tile0 + 1088;
        const uint4 q0a = reinterpret_cast<const uint4*>(tile0)[lane];
        const uint4 q0b = reinterpret_cast<const uint4*>(tile0 + 512)[lane];
        const float d0 = gemv_half(reinterpret_cast<const uint16_t*>(tile0 + 1024)[lane]);
        const uint4 q1a = reinterpret_cast<const uint4*>(tile1)[lane];
        const uint4 q1b = reinterpret_cast<const uint4*>(tile1 + 512)[lane];
        const float d1 = gemv_half(reinterpret_cast<const uint16_t*>(tile1 + 1024)[lane]);

        const size_t gs_base = gs * size_t(V) * 16 + sub;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const size_t slot = gs_base + size_t(v) * 16;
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
        float t0 = sum0[v];
        t0 += __shfl_xor(t0, 8, 32);
        t0 += __shfl_xor(t0, 4, 32);
        t0 += __shfl_xor(t0, 2, 32);
        t0 += __shfl_xor(t0, 1, 32);
        if (sub == 0) output[size_t(v) * output_stride + out_row0] = t0;
        float t1 = sum1[v];
        t1 += __shfl_xor(t1, 8, 32);
        t1 += __shfl_xor(t1, 4, 32);
        t1 += __shfl_xor(t1, 2, 32);
        t1 += __shfl_xor(t1, 1, 32);
        if (sub == 0) output[size_t(v) * output_stride + out_row1] = t1;
    }
}

template<int V>
__global__ void __launch_bounds__(128) dflash2_q8_gemv_kernel(
    DFlash2Q8List list, const uint32_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ output, size_t cols, size_t output_stride) {
    SD_KERNEL_ACQUIRE;
    const size_t groups = cols / 32;
    const unsigned half_warp = threadIdx.x / 16;
    const unsigned lane = threadIdx.x % 16;
    const size_t base_r = (size_t(blockIdx.x) * 8 + half_warp) * 2;

    const uint8_t* row_ptr[2] = {nullptr, nullptr};
    size_t out_row[2] = {0, 0};
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        size_t r_idx = base_r + size_t(k);
        for (unsigned i = 0; i < list.count; ++i) {
            if (r_idx < list.rows[i]) {
                row_ptr[k] = list.data[i] + r_idx * list.row_bytes;
                out_row[k] = list.output_offset[i] + r_idx;
                break;
            }
            r_idx -= list.rows[i];
        }
    }
    if (!row_ptr[0]) return;
    const bool has1 = row_ptr[1] != nullptr;

    float sum0[V], sum1[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) { sum0[v] = 0.0f; sum1[v] = 0.0f; }

    const uint4* xq_lo = reinterpret_cast<const uint4*>(xq);
    const uint4* xq_hi = xq_lo + size_t(V) * groups;
    const size_t g_steps = groups / 16;
    for (size_t gs = 0; gs < g_steps; ++gs) {
        const size_t g = gs * 16 + lane;
        float d0 = 0.0f, d1 = 0.0f;
        uint32_t q0[8], q1[8];
        dflash2_load_q8_block(row_ptr[0] + g * 34, d0, q0);
        if (has1) dflash2_load_q8_block(row_ptr[1] + g * 34, d1, q1);

        const size_t gs_base = gs * size_t(V) * 16 + lane;
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const size_t slot = gs_base + size_t(v) * 16;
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
        float t0 = sum0[v];
        t0 += __shfl_xor(t0, 8, 32);
        t0 += __shfl_xor(t0, 4, 32);
        t0 += __shfl_xor(t0, 2, 32);
        t0 += __shfl_xor(t0, 1, 32);
        if (lane == 0) output[size_t(v) * output_stride + out_row[0]] = t0;
        if (has1) {
            float t1 = sum1[v];
            t1 += __shfl_xor(t1, 8, 32);
            t1 += __shfl_xor(t1, 4, 32);
            t1 += __shfl_xor(t1, 2, 32);
            t1 += __shfl_xor(t1, 1, 32);
            if (lane == 0) output[size_t(v) * output_stride + out_row[1]] = t1;
        }
    }
}

void dflash2_repack_matrix_inplace(Device& d, Matrix& m, void* scratch, size_t scratch_bytes) {
    if (m.kind != 8 || m.layout != 0 || (m.rows % 4) != 0 || (m.cols % 512) != 0) return;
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
    for (size_t l = 0; l < dflash2_layers; ++l) {
        auto& ly = s.layers[l];
        dflash2_repack_matrix_inplace(d, ly.attn_kproj, s.scratch, scratch_bytes);
        dflash2_repack_matrix_inplace(d, ly.q_proj, s.scratch, scratch_bytes);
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
    bool all_q8 = d.q8_wide && q8_xq && q8_xd && count >= 1 && count <= 3 && vectors >= 1 && vectors <= dflash2_block_max &&
                  (cols % 512 == 0) && (reinterpret_cast<uintptr_t>(input) % 16 == 0);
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
            list.data[i] = matrices[i].data;
            list.rows[i] = matrices[i].rows;
            list.output_offset[i] = matrices[i].output_offset;
            total_rows += matrices[i].rows;
        }
    }
    if (!all_q8) {
        gemv(d, matrices, count, input, output, vectors, cols, output_stride);
        return;
    }
    if (!skip_quantize) {
        const size_t total_groups = vectors * (cols / 32);
        dflash2_quantize_q8_kernel<<<unsigned((total_groups + 255) / 256), 256, 0, d.stream>>>(input, q8_xq, q8_xd, vectors, cols);
    }
    const unsigned blocks = unsigned((total_rows + 15) / 16);
    if (all_soa) {
        switch (vectors) {
            case 1: dflash2_q8_soa_gemv_kernel<1><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 2: dflash2_q8_soa_gemv_kernel<2><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 3: dflash2_q8_soa_gemv_kernel<3><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 4: dflash2_q8_soa_gemv_kernel<4><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 5: dflash2_q8_soa_gemv_kernel<5><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 6: dflash2_q8_soa_gemv_kernel<6><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 7: dflash2_q8_soa_gemv_kernel<7><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 8: dflash2_q8_soa_gemv_kernel<8><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            default: gemv(d, matrices, count, input, output, vectors, cols, output_stride); return;
        }
    } else {
        switch (vectors) {
            case 1: dflash2_q8_gemv_kernel<1><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 2: dflash2_q8_gemv_kernel<2><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 3: dflash2_q8_gemv_kernel<3><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 4: dflash2_q8_gemv_kernel<4><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 5: dflash2_q8_gemv_kernel<5><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 6: dflash2_q8_gemv_kernel<6><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 7: dflash2_q8_gemv_kernel<7><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            case 8: dflash2_q8_gemv_kernel<8><<<blocks, 128, 0, d.stream>>>(list, q8_xq, q8_xd, output, cols, output_stride); break;
            default: gemv(d, matrices, count, input, output, vectors, cols, output_stride); return;
        }
    }
    check(hipGetLastError());
}

__device__ __forceinline__ void dflash2_rope_sincos(size_t pos, unsigned j, float& c, float& s) {
    const double inv_freq = pow(10000.0, -double(2 * j) / 128.0);
    const double angle = double(pos) * inv_freq;
    c = float(cos(angle));
    s = float(sin(angle));
}

// QK-Norm (RMSNorm over 128 dims, no +1) + full head_dim=128 RoPE (theta=10000, rotate_half split at 64).
// Operates in-place on strided rows (e.g. packed QKV stride 6144). Reads base_pos from params[0] for graph capture.
__global__ void __launch_bounds__(128) dflash2_qk_norm_rope_kernel(
    float* qkv, size_t row_stride, const float* q_norm, const float* k_norm, const uint64_t* params) { SD_KERNEL_ACQUIRE;
    const size_t base_pos = size_t(params[0]);
    const size_t head = blockIdx.x; // 0..31: Q heads, 32..39: K heads
    const size_t row = blockIdx.y;
    const unsigned t = threadIdx.x;
    const bool is_k = head >= dflash2_q_heads;
    const size_t local_head = is_k ? head - dflash2_q_heads : head;
    const size_t offset = is_k ? dflash2_q_dim + local_head * dflash2_head_dim : local_head * dflash2_head_dim;
    float* vec = qkv + row * row_stride + offset;
    const float* norm = is_k ? k_norm : q_norm;
    const float v = vec[t];
    __shared__ float sq[128], normed[128];
    sq[t] = v * v;
    __syncthreads();
    for (unsigned s = 64; s; s /= 2) {
        if (t < s) sq[t] += sq[t + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sq[0] / 128.0f + 1e-6f);
    normed[t] = v * inv * norm[t];
    __syncthreads();
    const unsigned j = t & 63u;
    float cs, sn;
    dflash2_rope_sincos(base_pos + row, j, cs, sn);
    vec[t] = t < 64u ? fmaf(normed[j], cs, -normed[j + 64u] * sn)
                     : fmaf(normed[j + 64u], cs, normed[j] * sn);
}

// Ingest K/V into the 2048-position FP16 sliding ring: K gets RMSNorm(128) + RoPE, V is written as FP16.
// Grid: dim3(dflash2_kv_heads, rows), Block: 128.
__global__ void __launch_bounds__(128) dflash2_kv_ring_write_kernel(
    const float* k_src, size_t k_stride, const float* v_src, size_t v_stride,
    const float* k_norm, size_t base_pos, __half* k_ring, __half* v_ring) { SD_KERNEL_ACQUIRE;
    const size_t head = blockIdx.x;
    const size_t row = blockIdx.y;
    const unsigned t = threadIdx.x;
    const size_t pos = base_pos + row;
    const size_t slot = pos % dflash2_window;
    const float* kv_k = k_src + row * k_stride + head * dflash2_head_dim;
    const float* kv_v = v_src + row * v_stride + head * dflash2_head_dim;
    const float vk = kv_k[t];
    __shared__ float sq[128], normed[128];
    sq[t] = vk * vk;
    __syncthreads();
    for (unsigned s = 64; s; s /= 2) {
        if (t < s) sq[t] += sq[t + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sq[0] / 128.0f + 1e-6f);
    normed[t] = vk * inv * k_norm[t];
    __syncthreads();
    const unsigned j = t & 63u;
    float cs, sn;
    dflash2_rope_sincos(pos, j, cs, sn);
    const float k_rot = t < 64u ? fmaf(normed[j], cs, -normed[j + 64u] * sn)
                                : fmaf(normed[j + 64u], cs, normed[j] * sn);
    k_ring[slot * dflash2_kv_dim + head * dflash2_head_dim + t] = __float2half_rn(k_rot);
    v_ring[slot * dflash2_kv_dim + head * dflash2_head_dim + t] = __float2half_rn(kv_v[t]);
}

// Non-causal sliding-window GQA attention (32 Q / 8 KV, head_dim=128, sliding_window=2048).
// Reads committed K/V from FP16 ring [ring_begin, ring_end) and ephemeral noise K/V from qkv [start_pos, start_pos + steps).
// Reads {start_pos, ring_begin, ring_end} from params[0..3] so the full 5-layer denoiser can be graph-captured.
// Grid: dim3(32, steps), Block: 256 (8 warps of 32 lanes; each lane holds 4 head dims).
__global__ void __launch_bounds__(256) dflash2_sliding_attention_kernel(
    const float* qkv, size_t qkv_stride, const __half* k_ring, const __half* v_ring,
    const uint64_t* params, size_t steps, float* out) { SD_KERNEL_ACQUIRE;
    const size_t start_pos = size_t(params[0]);
    const size_t ring_begin = size_t(params[1]);
    const size_t ring_end = size_t(params[2]);
    const size_t q_head = blockIdx.x;
    const size_t q_row = blockIdx.y;
    const size_t kv_head = q_head / 4;
    const size_t q_pos = start_pos + q_row;
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned d0 = lane * 4;
    const float* q_ptr = qkv + q_row * qkv_stride + q_head * dflash2_head_dim + d0;
    const float4 qv = *reinterpret_cast<const float4*>(q_ptr);
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const size_t ctx_count = ring_end > ring_begin ? ring_end - ring_begin : 0;
    const size_t total = ctx_count + steps;
    float m = -INFINITY, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (size_t idx = warp; idx < total; idx += 8) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (idx < ctx_count) {
            const size_t k_pos = ring_begin + idx;
            // Exact non-causal sliding window: |q_pos - k_pos| < 2048.
            if (q_pos >= k_pos + dflash2_window || k_pos >= q_pos + dflash2_window) continue;
            const size_t slot = k_pos % dflash2_window;
            const size_t off = slot * dflash2_kv_dim + kv_head * dflash2_head_dim + d0;
            const uint2 kh = *reinterpret_cast<const uint2*>(k_ring + off);
            const uint2 vh = *reinterpret_cast<const uint2*>(v_ring + off);
            __half2 kh0, kh1, vh0, vh1;
            memcpy(&kh0, &kh.x, 4); memcpy(&kh1, &kh.y, 4);
            memcpy(&vh0, &vh.x, 4); memcpy(&vh1, &vh.y, 4);
            k0 = __low2float(kh0); k1 = __high2float(kh0); k2 = __low2float(kh1); k3 = __high2float(kh1);
            v0 = __low2float(vh0); v1 = __high2float(vh0); v2 = __low2float(vh1); v3 = __high2float(vh1);
        } else {
            const size_t n_row = idx - ctx_count;
            const float* base = qkv + n_row * qkv_stride + dflash2_q_dim + kv_head * dflash2_head_dim + d0;
            const float4 kv = *reinterpret_cast<const float4*>(base);
            const float4 vv = *reinterpret_cast<const float4*>(base + dflash2_kv_dim);
            k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
            v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
        }
        float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
        for (unsigned offset = 16; offset; offset /= 2) dot += __shfl_xor(dot, offset, 32);
        const float score = dot * scale;
        if (m == -INFINITY) {
            m = score;
            l = 1.0f;
            o0 = v0; o1 = v1; o2 = v2; o3 = v3;
        } else {
            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p = expf(score - m_new);
            l = fmaf(l, alpha, p);
            o0 = fmaf(o0, alpha, p * v0);
            o1 = fmaf(o1, alpha, p * v1);
            o2 = fmaf(o2, alpha, p * v2);
            o3 = fmaf(o3, alpha, p * v3);
            m = m_new;
        }
    }
    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float so[8][128];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    so[warp][d0 + 0] = o0;
    so[warp][d0 + 1] = o1;
    so[warp][d0 + 2] = o2;
    so[warp][d0 + 3] = o3;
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
                const float sw = expf(sm[w] - m_all);
                l_all = fmaf(sl[w], sw, l_all);
                acc = fmaf(so[w][dim], sw, acc);
            }
        }
        out[(q_row * dflash2_q_heads + q_head) * dflash2_head_dim + dim] = l_all > 0.0f ? acc / l_all : 0.0f;
    }
}

__global__ void __launch_bounds__(256) dflash2_swiglu_kernel(const float* gate_up, size_t steps, float* out) { SD_KERNEL_ACQUIRE;
    const size_t col = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    if (col >= dflash2_inter || row >= steps) return;
    const float g = gate_up[row * (2 * dflash2_inter) + col];
    const float u = gate_up[row * (2 * dflash2_inter) + dflash2_inter + col];
    out[row * dflash2_inter + col] = (g / (1.0f + expf(-g))) * u;
}

__global__ void __launch_bounds__(256) dflash2_add_kernel(float* dst, const float* src, size_t count) { SD_KERNEL_ACQUIRE;
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

__global__ void __launch_bounds__(64) dflash2_extra_tokens_kernel(
    float* ranked, uint32_t steps, uint32_t rows, const int32_t* extra_tokens, uint32_t extra_count, unsigned top) {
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
                         dflash2_inter * 3 + dflash2_selector_rank + (dflash2_inter / 32) * 9) + 16;
constexpr size_t dflash2_ingest_scratch_floats =
    dflash2_block_max * dflash2_hidden + // preserve draft_hidden region at start
    dflash2_ingest_chunk * (dflash2_feat_dim + dflash2_feat_dim / 2 + dflash2_hidden + dflash2_hidden / 2 + dflash2_kv_dim * 2);

void dflash2_create(Device& d, const sd_dflash2_weights& w) {
    auto state = std::make_unique<DFlash2State>();
    state->fc = dflash2_check_matrix(d, w.fc, w.fc_kind, dflash2_hidden, dflash2_feat_dim, "fc");
    state->hidden_norm = dflash2_check_f32(d, w.hidden_norm, dflash2_hidden, "hidden_norm");
    state->norm = dflash2_check_f32(d, w.norm, dflash2_hidden, "norm");
    state->hidden_proj = dflash2_check_matrix(d, w.hidden_proj, w.hidden_proj_kind, dflash2_selector_rank, dflash2_hidden, "hidden_proj");
    for (size_t l = 0; l < dflash2_layers; ++l) {
        const auto& src = w.layers[l];
        auto& dst = state->layers[l];
        dst.attn_norm = dflash2_check_f32(d, src.attn_norm, dflash2_hidden, "attn_norm");
        dst.attn_base = dflash2_check_f32(d, src.attn_base, 2 * 2 * dflash2_hidden, "attn_base");
        dst.attn_kproj = dflash2_check_matrix(d, src.attn_kproj, src.attn_kproj_kind, dflash2_conv_proj, dflash2_hidden, "attn_kproj");
        dst.q_proj = dflash2_check_matrix(d, src.q_proj, src.q_proj_kind, dflash2_q_dim, dflash2_hidden, "q_proj");
        dst.k_proj = dflash2_check_matrix(d, src.k_proj, src.k_proj_kind, dflash2_kv_dim, dflash2_hidden, "k_proj");
        dst.v_proj = dflash2_check_matrix(d, src.v_proj, src.v_proj_kind, dflash2_kv_dim, dflash2_hidden, "v_proj");
        dst.o_proj = dflash2_check_matrix(d, src.o_proj, src.o_proj_kind, dflash2_hidden, dflash2_q_dim, "o_proj");
        dst.q_norm = dflash2_check_f32(d, src.q_norm, dflash2_head_dim, "q_norm");
        dst.k_norm = dflash2_check_f32(d, src.k_norm, dflash2_head_dim, "k_norm");
        dst.ffn_norm = dflash2_check_f32(d, src.ffn_norm, dflash2_hidden, "ffn_norm");
        dst.ffn_base = dflash2_check_f32(d, src.ffn_base, 2 * 2 * dflash2_hidden, "ffn_base");
        dst.ffn_kproj = dflash2_check_matrix(d, src.ffn_kproj, src.ffn_kproj_kind, dflash2_conv_proj, dflash2_hidden, "ffn_kproj");
        dst.gate_proj = dflash2_check_matrix(d, src.gate_proj, src.gate_proj_kind, dflash2_inter, dflash2_hidden, "gate_proj");
        dst.up_proj = dflash2_check_matrix(d, src.up_proj, src.up_proj_kind, dflash2_inter, dflash2_hidden, "up_proj");
        dst.down_proj = dflash2_check_matrix(d, src.down_proj, src.down_proj_kind, dflash2_hidden, dflash2_inter, "down_proj");
    }
    const size_t ring_bytes = dflash2_layers * dflash2_window * dflash2_kv_dim * sizeof(__half);
    const size_t scratch_floats = std::max(dflash2_draft_scratch_floats, dflash2_ingest_scratch_floats);
    if (d.dflash2) {
        // Reuse existing ring & scratch if re-creating on the same device.
        state->k_ring = d.dflash2->k_ring;
        state->v_ring = d.dflash2->v_ring;
        state->scratch = d.dflash2->scratch;
    } else {
        state->k_ring = static_cast<__half*>(allocate(d, ring_bytes));
        state->v_ring = static_cast<__half*>(allocate(d, ring_bytes));
        state->scratch = static_cast<float*>(allocate(d, scratch_floats * sizeof(float)));
    }
    state->draft_hidden = state->scratch + dflash2_hidden;
    state->draft_h_proj = state->scratch + dflash2_block_max * (dflash2_hidden * 4 + dflash2_conv_proj + dflash2_q_dim * 2 + dflash2_kv_dim * 2 + dflash2_inter * 3);
    state->ring_begin = 0;
    state->ring_end = 0;
    d.dflash2 = std::move(state);
}

void dflash2_ingest(Device& d, int source_kind, const void* host_tap, size_t base_pos, size_t rows) {
    if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
    if (!rows) return;
    if (source_kind == 0 && (!d.dflash_tap || rows > verify_max))
        throw std::runtime_error("invalid DFlash2 verify tap ingest");
    if (source_kind == 1 && (!d.dflash_prefill_tap || rows > d.dflash_prefill_cap))
        throw std::runtime_error("invalid DFlash2 prefill tap ingest");
    if (source_kind == 2 && (!host_tap || rows > dflash2_window))
        throw std::runtime_error("invalid DFlash2 host tap ingest");
    if (source_kind < 0 || source_kind > 2)
        throw std::runtime_error("invalid DFlash2 ingest source");

    DFlash2State& s = *d.dflash2;
    float* work = s.scratch + dflash2_block_max * dflash2_hidden;
    float* tap_f32 = work;
    __half* tap_half = reinterpret_cast<__half*>(tap_f32 + dflash2_ingest_chunk * dflash2_feat_dim);
    float* target_h = reinterpret_cast<float*>(tap_half + dflash2_ingest_chunk * dflash2_feat_dim);
    __half* target_half = reinterpret_cast<__half*>(target_h + dflash2_ingest_chunk * dflash2_hidden);
    float* kv_tmp = reinterpret_cast<float*>(target_half + dflash2_ingest_chunk * dflash2_hidden);

    if (rows <= dflash2_block_max) {
        const float* tap_ptr = nullptr;
        if (source_kind == 0) {
            tap_ptr = d.dflash_tap;
        } else if (source_kind == 1) {
            const size_t n = rows * dflash2_feat_dim;
            dflash2_fp16_to_f32_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 4096)), 256, 0, d.stream>>>(
                d.dflash_prefill_tap, tap_f32, n);
            tap_ptr = tap_f32;
        } else {
            upload(d, tap_f32, host_tap, rows * dflash2_feat_dim * sizeof(float));
            tap_ptr = tap_f32;
        }
        gemv(d, &s.fc, 1, tap_ptr, target_h, rows, dflash2_feat_dim, dflash2_hidden);
        dflash2_rmsnorm_kernel<<<unsigned(rows), 256, 0, d.stream>>>(target_h, s.hidden_norm, dflash2_hidden, target_h);
        for (size_t l = 0; l < dflash2_layers; ++l) {
            Matrix kv[2] = {s.layers[l].k_proj, s.layers[l].v_proj};
            kv[1].output_offset = dflash2_kv_dim;
            gemv(d, kv, 2, target_h, kv_tmp, rows, dflash2_hidden, 2 * dflash2_kv_dim);
            const size_t layer_off = l * dflash2_window * dflash2_kv_dim;
            dflash2_kv_ring_write_kernel<<<dim3(dflash2_kv_heads, unsigned(rows)), 128, 0, d.stream>>>(
                kv_tmp, 2 * dflash2_kv_dim, kv_tmp + dflash2_kv_dim, 2 * dflash2_kv_dim,
                s.layers[l].k_norm, base_pos, s.k_ring + layer_off, s.v_ring + layer_off);
        }
    } else {
        for (size_t done = 0; done < rows; done += dflash2_ingest_chunk) {
            const size_t chunk = std::min(dflash2_ingest_chunk, rows - done);
            const bool use_half = batch_half(d, chunk);
            const float* in_f32 = tap_f32;
            const __half* in_half = tap_half;
            if (source_kind == 1) {
                const __half* src = d.dflash_prefill_tap + done * dflash2_feat_dim;
                if (use_half) {
                    in_half = src;
                } else {
                    const size_t n = chunk * dflash2_feat_dim;
                    dflash2_fp16_to_f32_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 4096)), 256, 0, d.stream>>>(src, tap_f32, n);
                }
            } else {
                const auto* src = static_cast<const float*>(host_tap) + done * dflash2_feat_dim;
                upload(d, tap_f32, src, chunk * dflash2_feat_dim * sizeof(float));
                if (use_half) batch_cast(d, tap_f32, tap_half, chunk * dflash2_feat_dim);
            }
            batch_project(d, s.fc, chunk, in_f32, in_half, target_h);
            dflash2_rmsnorm_kernel<<<unsigned(chunk), 256, 0, d.stream>>>(target_h, s.hidden_norm, dflash2_hidden, target_h);
            if (use_half) batch_cast(d, target_h, target_half, chunk * dflash2_hidden);
            float* k_tmp = kv_tmp;
            float* v_tmp = kv_tmp + chunk * dflash2_kv_dim;
            for (size_t l = 0; l < dflash2_layers; ++l) {
                batch_project(d, s.layers[l].k_proj, chunk, target_h, target_half, k_tmp);
                batch_project(d, s.layers[l].v_proj, chunk, target_h, target_half, v_tmp);
                const size_t layer_off = l * dflash2_window * dflash2_kv_dim;
                dflash2_kv_ring_write_kernel<<<dim3(dflash2_kv_heads, unsigned(chunk)), 128, 0, d.stream>>>(
                    k_tmp, dflash2_kv_dim, v_tmp, dflash2_kv_dim,
                    s.layers[l].k_norm, base_pos + done, s.k_ring + layer_off, s.v_ring + layer_off);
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

void dflash2_draft(Device& d, size_t start_pos, size_t block_size, const float* noise_embeddings,
                   float* hidden_proj_out, float* hidden_out) {
    if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
    if (block_size < 2 || block_size > dflash2_block_max || !noise_embeddings)
        throw std::runtime_error("invalid DFlash2 draft parameters");
    DFlash2State& s = *d.dflash2;
    dflash2_maybe_repack(d, s);
    const size_t gamma = block_size - 1;
    // Scratch layout for draft pass:
    float* hidden = s.scratch;                              // [block_size, 2560]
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
    upload(d, hidden, noise_embeddings, block_size * dflash2_hidden * sizeof(float));
    upload(d, params, host_params, sizeof(host_params));

    constexpr size_t qkv_stride = dflash2_q_dim + 2 * dflash2_kv_dim; // 6144
    void* const deps[6] = {
        s.k_ring, s.v_ring, s.scratch, const_cast<float*>(s.norm),
        const_cast<uint8_t*>(s.hidden_proj.data), const_cast<uint8_t*>(s.layers[0].q_proj.data),
    };
    const size_t variant = (block_size << 1) | size_t(d.q8_wide);
    run_graph(d, "dflash2_draft", deps, 6, variant, [&]() {
        for (size_t l = 0; l < dflash2_layers; ++l) {
            const auto& ly = s.layers[l];
            // ---- Attention block ----
            dflash2_rmsnorm_kernel<<<unsigned(block_size), 256, 0, d.stream>>>(hidden, ly.attn_norm, dflash2_hidden, normed);
            dflash2_project(d, &ly.attn_kproj, 1, normed, dyn, block_size, dflash2_hidden, dflash2_conv_proj, q8_xq, q8_xd);
            dflash2_conv_kernel<<<dim3(10, unsigned(block_size)), 256, 0, d.stream>>>(normed, dyn, ly.attn_base, 0, conv_buf);

            if (ly.q_proj.layout == 1) {
                dflash2_project(d, &ly.q_proj, 1, conv_buf, qkv, block_size, dflash2_hidden, qkv_stride, q8_xq, q8_xd, false);
                Matrix kv_m[2] = {ly.k_proj, ly.v_proj};
                kv_m[0].output_offset = dflash2_q_dim;
                kv_m[1].output_offset = dflash2_q_dim + dflash2_kv_dim;
                dflash2_project(d, kv_m, 2, conv_buf, qkv, block_size, dflash2_hidden, qkv_stride, q8_xq, q8_xd, true);
            } else {
                Matrix qkv_m[3] = {ly.q_proj, ly.k_proj, ly.v_proj};
                qkv_m[1].output_offset = dflash2_q_dim;
                qkv_m[2].output_offset = dflash2_q_dim + dflash2_kv_dim;
                dflash2_project(d, qkv_m, 3, conv_buf, qkv, block_size, dflash2_hidden, qkv_stride, q8_xq, q8_xd, false);
            }

            dflash2_qk_norm_rope_kernel<<<dim3(dflash2_q_heads + dflash2_kv_heads, unsigned(block_size)), 128, 0, d.stream>>>(
                qkv, qkv_stride, ly.q_norm, ly.k_norm, params);

            const size_t layer_off = l * dflash2_window * dflash2_kv_dim;
            dflash2_sliding_attention_kernel<<<dim3(dflash2_q_heads, unsigned(block_size)), 256, 0, d.stream>>>(
                qkv, qkv_stride, s.k_ring + layer_off, s.v_ring + layer_off,
                params, block_size, attn_out);

            dflash2_project(d, &ly.o_proj, 1, attn_out, branch_out, block_size, dflash2_q_dim, dflash2_hidden, q8_xq, q8_xd);
            dflash2_conv_add_kernel<<<dim3(10, unsigned(block_size)), 256, 0, d.stream>>>(branch_out, dyn, ly.attn_base, hidden);

            // ---- MLP block ----
            dflash2_rmsnorm_kernel<<<unsigned(block_size), 256, 0, d.stream>>>(hidden, ly.ffn_norm, dflash2_hidden, normed);
            dflash2_project(d, &ly.ffn_kproj, 1, normed, dyn, block_size, dflash2_hidden, dflash2_conv_proj, q8_xq, q8_xd);
            dflash2_conv_kernel<<<dim3(10, unsigned(block_size)), 256, 0, d.stream>>>(normed, dyn, ly.ffn_base, 0, conv_buf);

            Matrix gu_m[2] = {ly.gate_proj, ly.up_proj};
            gu_m[1].output_offset = dflash2_inter;
            dflash2_project(d, gu_m, 2, conv_buf, gate_up, block_size, dflash2_hidden, 2 * dflash2_inter, q8_xq, q8_xd);
            dflash2_swiglu_kernel<<<dim3(unsigned((dflash2_inter + 255) / 256), unsigned(block_size)), 256, 0, d.stream>>>(
                gate_up, block_size, mlp_prod);
            dflash2_project(d, &ly.down_proj, 1, mlp_prod, branch_out, block_size, dflash2_inter, dflash2_hidden, q8_xq, q8_xd);
            dflash2_conv_add_kernel<<<dim3(10, unsigned(block_size)), 256, 0, d.stream>>>(branch_out, dyn, ly.ffn_base, hidden);
        }

        // Final RMSNorm; trailing gamma rows sit at hidden + 2560 == s.draft_hidden.
        dflash2_rmsnorm_kernel<<<unsigned(block_size), 256, 0, d.stream>>>(hidden, s.norm, dflash2_hidden, hidden);
        dflash2_project(d, &s.hidden_proj, 1, s.draft_hidden, h_proj, gamma, dflash2_hidden, dflash2_selector_rank, q8_xq, q8_xd);
        check(hipGetLastError());
    });

    if (hidden_proj_out || hidden_out) {
        Piece pieces[2];
        size_t count = 0;
        if (hidden_proj_out) pieces[count++] = {hidden_proj_out, h_proj, gamma * dflash2_selector_rank * sizeof(float)};
        if (hidden_out) pieces[count++] = {hidden_out, s.draft_hidden, gamma * dflash2_hidden * sizeof(float)};
        download_pieces(d, pieces, count);
    }
}

// Shared target lm_head on the trailing `rows` (1..=7) normalized hidden vectors in s.draft_hidden
// (2560-dim, skipping target HyperConnection), returning top `top_count` (logit, token_id) pairs per row.
// When `hidden_proj_out != nullptr`, also downloads `s.draft_h_proj` in the same host sync.
void dflash2_head(Device& d, const void* head_weight, int head_kind, size_t vocabulary,
                  size_t split, void* peer_head, size_t rows, unsigned top_count, float* best_out, float* hidden_proj_out) {
    if (!d.dflash2 || !head_weight || !vocabulary || !rows || rows >= verify_max ||
        !top_count || top_count > head_top_max || !best_out)
        throw std::runtime_error("invalid DFlash2 output head");
    const size_t row_bytes = matrix_row_bytes(head_kind, dflash2_hidden);
    auto found = d.allocations.find(const_cast<void*>(head_weight));
    if (found == d.allocations.end() || found->second != vocabulary * row_bytes)
        throw std::runtime_error("invalid DFlash2 head weight allocation");

    const float* hidden = d.dflash2->draft_hidden;
    if (!split) {
        const bool reduced = d.draft_rows && d.draft_rows < vocabulary;
        const size_t read_vocab = reduced ? d.draft_rows : vocabulary;
        const size_t extra_count = reduced ? d.draft_extra_count : 0;
        const uint8_t* extras = reduced ? d.draft_extras : nullptr;
        const int32_t* extra_tokens = reduced ? d.draft_extra_tokens : nullptr;
        const size_t read = read_vocab + extra_count;
        if (rows * read > d.output_capacity || head_top_floats > d.input_capacity)
            throw std::runtime_error("DFlash2 head exceeds device scratch capacity");
        const Matrix own[2] = {
            {static_cast<const uint8_t*>(head_weight), row_bytes, read_vocab, dflash2_hidden, 0, 0, 0, head_kind},
            {extras, row_bytes, extra_count, dflash2_hidden, 0, read_vocab, 0, head_kind},
        };
        gemv(d, own, extra_count ? 2 : 1, hidden, d.output, rows, dflash2_hidden, read);
        row_top(d, d.output, rows, read, read, top_count, d.input + verify_max * 2 * head_top_max, d.input);
        if (extra_count) {
            dflash2_extra_tokens_kernel<<<unsigned(rows), 64, 0, d.stream>>>(
                d.input, uint32_t(rows), uint32_t(read_vocab), extra_tokens, uint32_t(extra_count), top_count);
        }
        check(hipGetLastError());
        if (hidden_proj_out) {
            Piece pieces[2] = {
                {best_out, d.input, rows * 2 * top_count * sizeof(float)},
                {hidden_proj_out, d.dflash2->draft_h_proj, rows * dflash2_selector_rank * sizeof(float)},
            };
            download_pieces(d, pieces, 2);
        } else {
            download(d, best_out, d.input, rows * 2 * top_count * sizeof(float));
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
        const size_t low = std::min({split, (d.draft_rows + d.draft_extra_count) / 2, d.draft_rows - 1});
        rows_of = {low, low, d.draft_rows, d.draft_extra_count, d.draft_extras, d.draft_extra_tokens};
    }
    const size_t low_rows = rows_of.low;
    const size_t high_rows = rows_of.end - rows_of.first;
    const size_t own_rows = high_rows + rows_of.extra_count;
    if (rows * own_rows > d.output_capacity || rows * low_rows > peer->output_capacity ||
        2 * head_top_floats > d.input_capacity ||
        head_top_floats + (peer->link.direct ? 0 : rows * dflash2_hidden) > peer->input_capacity ||
        64 + rows * 2 * top_count > d.link.rows * dflash2_hidden ||
        rows * dflash2_hidden > peer->link.rows * dflash2_hidden)
        throw std::runtime_error("DFlash2 split head exceeds scratch capacity");

    peer_send(d, hidden, rows, dflash2_hidden, dflash2_hidden, 0);
    flush_launches(d);
    float* received = peer_partials(d.link);
    head_on_device(peer->ordinal, [&]() {
        Device& h = *peer;
        const Matrix low{static_cast<const uint8_t*>(peer_head), row_bytes, low_rows, dflash2_hidden, 0, 0, 0, head_kind};
        float* ranked = h.input;
        peer_receive_rows(h);
        const float* mixed_rows = peer_inputs(h.link);
        if (!h.link.direct) {
            float* local = ranked + head_top_floats;
            peer_copy<<<unsigned((rows * dflash2_hidden + 255) / 256), 256, 0, h.stream>>>(local, mixed_rows, rows, dflash2_hidden, dflash2_hidden);
            mixed_rows = local;
        }
        gemv(h, &low, 1, mixed_rows, h.output, rows, dflash2_hidden, low_rows);
        row_top(h, h.output, rows, low_rows, low_rows, top_count, ranked + verify_max * 2 * head_top_max, ranked);
        peer_copy<<<1, 256, 0, h.stream>>>(peer_remote_partials(h.link) + 64, ranked, 1, rows * 2 * top_count, 0);
        peer_signal_peer(h);
        check(hipGetLastError());
        flush_launches(h);
    });
    const Matrix own[2] = {
        {static_cast<const uint8_t*>(head_weight) + rows_of.first * row_bytes, row_bytes, high_rows, dflash2_hidden, 0, 0, 0, head_kind},
        {rows_of.extras, row_bytes, rows_of.extra_count, dflash2_hidden, 0, high_rows, 0, head_kind},
    };
    gemv(d, own, rows_of.extra_count ? 2 : 1, hidden, d.output, rows, dflash2_hidden, own_rows);
    float* ranked = d.input;
    float* merged = ranked + head_top_floats;
    row_top(d, d.output, rows, own_rows, own_rows, top_count, ranked + verify_max * 2 * head_top_max, ranked);
    peer_receive(d);
    head_top_merge<<<unsigned(rows), 32, 0, d.stream>>>(
        ranked, received + 64, uint32_t(rows_of.first), uint32_t(high_rows), rows_of.extra_tokens, top_count, merged);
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
        {hidden_proj_out, d.dflash2->draft_h_proj, rows * dflash2_selector_rank * sizeof(float)},
    };
    download_pieces(d, pieces, hidden_proj_out ? 3 : 2);
    check(hipStreamSynchronize(d.helper_stream));
    head_on_device(peer->ordinal, [&]() {
        check(hipStreamSynchronize(peer->stream));
        check(hipStreamSynchronize(peer->helper_stream));
        std::memcpy(counters[1], peer_counters, 32);
    });
    peer->io_used = 0;
    peer_counters_check(d, counters);
}

void dflash2_copy_tap(Device& dst, Device& src, int prefill, size_t dst_row, size_t src_row, size_t rows, uint32_t slot_mask) {
    if (!rows || !slot_mask) return;
    if (&dst == &src && dst_row == src_row) return;
    if (prefill) {
        if (!dst.dflash_prefill_tap || !src.dflash_prefill_tap ||
            dst_row + rows > dst.dflash_prefill_cap || src_row + rows > src.dflash_prefill_cap)
            throw std::runtime_error("invalid DFlash2 prefill tap copy");
        if ((slot_mask & 0x1fu) == 0x1fu) {
            const size_t bytes = rows * dflash2_feat_dim * sizeof(__half);
            std::vector<uint8_t> buf(bytes);
            on_device(src.ordinal, [&]() {
                download(src, buf.data(), src.dflash_prefill_tap + src_row * dflash2_feat_dim, bytes);
            });
            on_device(dst.ordinal, [&]() {
                upload(dst, dst.dflash_prefill_tap + dst_row * dflash2_feat_dim, buf.data(), bytes);
                check(hipStreamSynchronize(dst.stream));
            });
            return;
        }
        const size_t row_bytes = dflash2_feat_dim * sizeof(__half);
        std::vector<uint8_t> sbuf(rows * row_bytes), dbuf(rows * row_bytes);
        on_device(src.ordinal, [&]() {
            download(src, sbuf.data(), src.dflash_prefill_tap + src_row * dflash2_feat_dim, rows * row_bytes);
        });
        on_device(dst.ordinal, [&]() {
            download(dst, dbuf.data(), dst.dflash_prefill_tap + dst_row * dflash2_feat_dim, rows * row_bytes);
        });
        const size_t slot_bytes = dflash2_hidden * sizeof(__half);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t slot = 0; slot < 5; ++slot) {
                if (slot_mask & (1u << slot)) {
                    std::memcpy(dbuf.data() + r * row_bytes + slot * slot_bytes,
                                sbuf.data() + r * row_bytes + slot * slot_bytes, slot_bytes);
                }
            }
        }
        on_device(dst.ordinal, [&]() {
            upload(dst, dst.dflash_prefill_tap + dst_row * dflash2_feat_dim, dbuf.data(), rows * row_bytes);
            check(hipStreamSynchronize(dst.stream));
        });
    } else {
        if (!dst.dflash_tap || !src.dflash_tap || dst_row + rows > verify_max || src_row + rows > verify_max)
            throw std::runtime_error("invalid DFlash2 verify tap copy");
        const size_t row_bytes = dflash2_feat_dim * sizeof(float);
        std::vector<uint8_t> sbuf(rows * row_bytes), dbuf(rows * row_bytes);
        on_device(src.ordinal, [&]() {
            download(src, sbuf.data(), src.dflash_tap + src_row * dflash2_feat_dim, rows * row_bytes);
        });
        on_device(dst.ordinal, [&]() {
            download(dst, dbuf.data(), dst.dflash_tap + dst_row * dflash2_feat_dim, rows * row_bytes);
        });
        const size_t slot_bytes = dflash2_hidden * sizeof(float);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t slot = 0; slot < 5; ++slot) {
                if (slot_mask & (1u << slot)) {
                    std::memcpy(dbuf.data() + r * row_bytes + slot * slot_bytes,
                                sbuf.data() + r * row_bytes + slot * slot_bytes, slot_bytes);
                }
            }
        }
        on_device(dst.ordinal, [&]() {
            upload(dst, dst.dflash_tap + dst_row * dflash2_feat_dim, dbuf.data(), rows * row_bytes);
            check(hipStreamSynchronize(dst.stream));
        });
    }
}

} // namespace sdgpu

extern "C" {

int sd_dflash2_enable_tap(void* handle, uint64_t prefill_rows) {
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        if (prefill_rows > sdgpu::dflash2_window) throw std::runtime_error("invalid DFlash2 prefill tap rows");
        if (!d.dflash_tap) {
            d.dflash_tap = static_cast<float*>(sdgpu::allocate(d, sdgpu::verify_max * sdgpu::dflash2_feat_dim * sizeof(float)));
        }
        if (prefill_rows && prefill_rows > d.dflash_prefill_cap) {
            d.dflash_prefill_tap = static_cast<__half*>(sdgpu::allocate(d, size_t(prefill_rows) * sdgpu::dflash2_feat_dim * sizeof(__half)));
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

int sd_dflash2_reset(void* handle, uint64_t floor_pos) {
    try {
        sdgpu::Device& d = sdgpu::device(handle);
        if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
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

int sd_dflash2_draft(void* handle, uint64_t start_pos, uint64_t block_size, const float* noise_embeddings,
                     float* hidden_proj_out, float* hidden_out) {
    try {
        sdgpu::dflash2_draft(sdgpu::device(handle), size_t(start_pos), size_t(block_size),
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

} // extern "C"
