// Inkling-2-Mini's vision tower on the device and its merger (the reference: transformers' Inkling2VisionModel). The caller embeds
// nothing itself: it gives the patches' pixels (FP16, each patch's 20x20x3 values in (row, column, channel) order, the patches of a
// 2x2 block one after another, the blocks in reading order), each row's interpolated position embedding (a class row first, whose
// embedding is the class token's), and each row's rope angles; it uploads each block's weights (FP16 products, F32 vectors) before
// the block runs. FP16 products with F32 sums (vision.hpp's GEMMs), the residual stream F32, as the Qwen and DeepSeek towers.
//
// Embedding: x[1..] += pixels . patch^T (no bias), then x = LayerNorm(x) (pre_layernorm). Per block: x += scale1 * (out(attention(
// rope(qkv(norm1(x))))) + out_bias), x += scale2 * (down(gelu(up(norm2(x)) + up_bias)) + down_bias), the norms LayerNorm with weight
// and bias (eps 1e-5), GELU with erf. Attention is full over an image's rows, 16 heads of 64: each head's values turned in pairs
// (2i, 2i + 1) by the row's angle i, q scaled by 1/8. The merger: the patch rows (the class row left out), each run of four (a 2x2
// block) one row of 4096, through mm.1, GELU (erf) and mm.2 to the text model's 2304; no norm, no biases.

constexpr size_t ink_vision_width = 1024, ink_vision_heads = 16, ink_vision_dim = 64, ink_vision_ffn = 4096;
constexpr size_t ink_vision_pairs = ink_vision_dim / 2;
constexpr size_t ink_vision_patch_values = 20 * 20 * 3;
constexpr size_t ink_vision_merged = ink_vision_width * 4, ink_vision_middle = 4096, ink_vision_row = 2304;
constexpr float ink_vision_eps = 1e-5f;
// Rows a product of the projections or the FFN takes at a time, and tokens the merger's.
constexpr size_t ink_vision_chunk = 2048, ink_vision_merge_tokens = 1024;
// Bytes of attention scores a launch holds at most where the attention is not vision_flash (the probabilities take half as much
// again): a quarter of the DeepSeek tower's, for the room a 16 GB card's budget leaves.
constexpr size_t ink_vision_score_bytes = size_t(32) << 20;

// LayerNorm of each row of x (F32) with weight and bias, in place.
__global__ void ink_vision_layer_norm_f32(float* x, const float* weight, const float* bias, size_t width, float eps) {
    float* row = x + size_t(blockIdx.x) * width;
    __shared__ float partial[256];
    float sum = 0;
    for (size_t i = threadIdx.x; i < width; i += blockDim.x) sum += row[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float mean = partial[0] / float(width);
    __syncthreads();
    float squares = 0;
    for (size_t i = threadIdx.x; i < width; i += blockDim.x) squares += (row[i] - mean) * (row[i] - mean);
    partial[threadIdx.x] = squares;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / float(width) + eps);
    for (size_t i = threadIdx.x; i < width; i += blockDim.x) row[i] = (row[i] - mean) * scale * weight[i] + bias[i];
}

// q, k and v of each head ([heads][rows][dim], FP16) for rows first..first+count from their projection ([count][3][heads][dim], F32)
// and its bias: q and k turned pair by pair (value 2i against 2i + 1, by the row's angle i), q scaled by 1/8.
__global__ void ink_vision_rope_split(const float* qkv, const float* bias, const float* cosines, const float* sines, size_t first,
                                      size_t count, size_t rows, __half* q, __half* k, __half* v) {
    constexpr size_t heads = ink_vision_heads, dim = ink_vision_dim, pairs = ink_vision_pairs, width = ink_vision_width;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count * heads * pairs) return;
    const size_t pair = i % pairs, head = (i / pairs) % heads, local = i / (pairs * heads), row = first + local;
    const float* in = qkv + local * 3 * width;
    const size_t at = head * dim + 2 * pair;
    const float c = cosines[row * pairs + pair], s = sines[row * pairs + pair];
    const size_t out = (head * rows + row) * dim + 2 * pair;
    for (int part = 0; part < 2; ++part) {
        const float a = in[part * width + at] + bias[part * width + at];
        const float b = in[part * width + at + 1] + bias[part * width + at + 1];
        const float scale = part == 0 ? 0.125f : 1.0f;
        __half* target = part == 0 ? q : k;
        target[out] = float_to_half_sat((a * c - b * s) * scale);
        target[out + 1] = float_to_half_sat((b * c + a * s) * scale);
    }
    v[out] = float_to_half_sat(in[2 * width + at] + bias[2 * width + at]);
    v[out + 1] = float_to_half_sat(in[2 * width + at + 1] + bias[2 * width + at + 1]);
}

// x += scale * (y + bias), each column its own scale and bias (a branch's output into the residual stream).
__global__ void ink_vision_scaled_add(float* x, const float* y, const float* bias, const float* scale, size_t rows, size_t width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const size_t column = i % width;
    x[i] += scale[column] * (y[i] + bias[column]);
}

// F32 values into FP16.
__global__ void ink_vision_half(const float* x, size_t count, __half* out) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = float_to_half_sat(x[i]);
}

// GELU (erf) of each value, into FP16.
__global__ void ink_vision_gelu(const float* x, size_t count, __half* out) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float value = x[i];
    out[i] = float_to_half_sat(0.5f * value * (1.0f + erff(value * 0.70710678118654752f)));
}

// A block's activations in its scratch: the normed input (where the attention's output goes once q, k and v are made from it), q, k
// and v stay; one region (`phase`) holds in turn a run of rows' projections to q, k and v, a run of rows' attention scores and
// probabilities, a run of rows' output product, the FFN's rows, and a run of the merger's tokens.
struct InkVisionScratch {
    size_t query_rows = 0, bytes = 0;
    size_t normed = 0, q = 0, k = 0, v = 0, attended = 0, phase = 0;
    size_t probs = 0, middle = 0, branch = 0;
};

static InkVisionScratch ink_vision_scratch(size_t n) {
    constexpr size_t width = ink_vision_width, heads = ink_vision_heads, ffn = ink_vision_ffn, chunk = ink_vision_chunk;
    auto align = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
    InkVisionScratch s;
    s.query_rows = std::max<size_t>(1, std::min(n, ink_vision_score_bytes / (heads * n * 4)));
    const size_t rows = std::min(n, chunk);
    size_t at = 0;
    auto take = [&](size_t bytes) { const size_t start = at; at += align(bytes); return start; };
    s.normed = take(n * width * 2);
    s.attended = s.normed;
    s.q = take(n * width * 2);
    s.k = take(n * width * 2);
    s.v = take(n * width * 2);
    s.probs = align(heads * s.query_rows * n * 4);
    s.middle = align(rows * ffn * 4);
    s.branch = s.middle + align(rows * ffn * 2);
    const size_t tokens = std::min((n - 1) / 4, ink_vision_merge_tokens);
    const size_t phase = std::max({rows * 3 * width * 4, s.probs + heads * s.query_rows * n * 2, s.branch + rows * width * 4,
                                   align(tokens * ink_vision_middle * 4) + tokens * ink_vision_middle * 2});
    s.phase = take(phase);
    s.bytes = at;
    return s;
}

static void ink_vision_embed(Device& d, const void* patch, const __half* pixels, size_t patches, const float* norm, const float* norm_bias,
                             float* x) {
    if (!d.blas) throw std::runtime_error("the vision encoder needs the device's GEMM handle");
    if (!patches || patches % 4) throw std::runtime_error("invalid Straydog Inkling vision patches");
    const size_t n = patches + 1;
    op_span(d, pixels, patches * ink_vision_patch_values * 2, "image patches");
    op_span(d, x, n * ink_vision_width * 4, "the vision encoder's rows");
    // (row 0 is the class token's; the patches' rows hold their position embeddings already)
    vision_gemm(d, patch, ink_vision_width, ink_vision_patch_values, pixels, patches, x + ink_vision_width, false, 1);
    ink_vision_layer_norm_f32<<<unsigned(n), 256, 0, d.stream>>>(x, norm, norm_bias, ink_vision_width, ink_vision_eps);
    check(hipGetLastError());
}

static void ink_vision_block(Device& d, const sd_ink_vision_layer& w, float* x, const float* cosines, const float* sines, size_t n,
                             uint8_t* scratch, size_t scratch_bytes) {
    if (!d.blas) throw std::runtime_error("the vision encoder needs the device's GEMM handle");
    if (n < 5 || (n - 1) % 4) throw std::runtime_error("invalid Straydog Inkling vision rows");
    constexpr size_t width = ink_vision_width, heads = ink_vision_heads, dim = ink_vision_dim, ffn = ink_vision_ffn;
    const InkVisionScratch s = ink_vision_scratch(n);
    if (s.bytes > scratch_bytes) throw std::runtime_error("the vision encoder's scratch is too small");
    op_span(d, scratch, s.bytes, "the vision encoder's scratch");
    op_span(d, x, n * width * 4, "the vision encoder's rows");
    op_span(d, cosines, n * ink_vision_pairs * 4, "the vision encoder's angles");
    op_span(d, sines, n * ink_vision_pairs * 4, "the vision encoder's angles");
    auto f32 = [&](size_t offset) { return reinterpret_cast<float*>(scratch + offset); };
    auto f16 = [&](size_t offset) { return reinterpret_cast<__half*>(scratch + offset); };
    qwen_vision_layer_norm<<<unsigned(n), 256, 0, d.stream>>>(x, static_cast<const float*>(w.norm1), static_cast<const float*>(w.norm1_bias),
        width, ink_vision_eps, f16(s.normed));
    for (size_t first = 0; first < n; first += ink_vision_chunk) {
        const size_t rows = std::min(ink_vision_chunk, n - first);
        vision_gemm(d, w.qkv, 3 * width, width, f16(s.normed) + first * width, rows, f32(s.phase), false, 0);
        ink_vision_rope_split<<<op_blocks(rows * heads * ink_vision_pairs), 256, 0, d.stream>>>(f32(s.phase),
            static_cast<const float*>(w.qkv_bias), cosines, sines, first, rows, n, f16(s.q), f16(s.k), f16(s.v));
    }
#if defined(__HIPCC__)
    if (vision_flash_on(d, dim)) {
        vision_flash<<<dim3(unsigned((n + 63) / 64), unsigned(heads)), 128, 0, d.stream>>>(f16(s.q), f16(s.k), f16(s.v), n, width, f16(s.attended));
    } else
#endif
    {
        float* scores = f32(s.phase);
        __half* probs = f16(s.phase + s.probs);
        for (size_t first = 0; first < n; first += s.query_rows) {
            const size_t rows = std::min(s.query_rows, n - first);
            const float alpha = 1, zero = 0;
            // scores[h][row][key] = q[h][first + row] . k[h][key]
            blas_check(hipblasGemmStridedBatchedEx(d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(n), int(rows), int(dim), &alpha,
                f16(s.k), HIP_R_16F, int(dim), (long long)(n * dim), f16(s.q) + first * dim, HIP_R_16F, int(dim), (long long)(n * dim),
                &zero, scores, HIP_R_32F, int(n), (long long)(s.query_rows * n), int(heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            vision_softmax_rows(d, scores, rows, heads, n, s.query_rows, probs);
            // attended[first + row][h * dim ..] = probs[h][row] . v[h]
            blas_check(hipblasGemmStridedBatchedEx(d.blas, HIPBLAS_OP_N, HIPBLAS_OP_N, int(dim), int(rows), int(n), &alpha,
                f16(s.v), HIP_R_16F, int(dim), (long long)(n * dim), probs, HIP_R_16F, int(n), (long long)(s.query_rows * n),
                &zero, f16(s.attended) + first * width, HIP_R_16F, int(width), (long long)dim, int(heads), HIPBLAS_COMPUTE_32F,
                HIPBLAS_GEMM_DEFAULT));
        }
    }
    for (size_t first = 0; first < n; first += ink_vision_chunk) {
        const size_t rows = std::min(ink_vision_chunk, n - first);
        vision_gemm(d, w.out, width, width, f16(s.attended) + first * width, rows, f32(s.phase), false, 0);
        ink_vision_scaled_add<<<op_blocks(rows * width), 256, 0, d.stream>>>(x + first * width, f32(s.phase),
            static_cast<const float*>(w.out_bias), static_cast<const float*>(w.scale1), rows, width);
    }
    qwen_vision_layer_norm<<<unsigned(n), 256, 0, d.stream>>>(x, static_cast<const float*>(w.norm2), static_cast<const float*>(w.norm2_bias),
        width, ink_vision_eps, f16(s.normed));
    for (size_t first = 0; first < n; first += ink_vision_chunk) {
        const size_t rows = std::min(ink_vision_chunk, n - first);
        vision_gemm(d, w.up, ffn, width, f16(s.normed) + first * width, rows, f32(s.phase), false, 0);
        vision_gelu<<<op_blocks(rows * ffn), 256, 0, d.stream>>>(f32(s.phase), static_cast<const float*>(w.up_bias), rows, ffn,
            f16(s.phase + s.middle));
        vision_gemm(d, w.down, width, ffn, f16(s.phase + s.middle), rows, f32(s.phase + s.branch), false, 0);
        ink_vision_scaled_add<<<op_blocks(rows * width), 256, 0, d.stream>>>(x + first * width, f32(s.phase + s.branch),
            static_cast<const float*>(w.down_bias), static_cast<const float*>(w.scale2), rows, width);
    }
    check(hipGetLastError());
}

static void ink_vision_merge(Device& d, const float* x, const void* up, const void* down, size_t patches, uint8_t* scratch, size_t scratch_bytes,
                             float* out) {
    if (!d.blas) throw std::runtime_error("the vision encoder needs the device's GEMM handle");
    if (!patches || patches % 4) throw std::runtime_error("invalid Straydog Inkling vision patches");
    const size_t n = patches + 1, tokens = patches / 4;
    const InkVisionScratch s = ink_vision_scratch(n);
    if (s.bytes > scratch_bytes) throw std::runtime_error("the vision encoder's scratch is too small");
    op_span(d, scratch, s.bytes, "the vision encoder's scratch");
    op_span(d, x, n * ink_vision_width * 4, "the vision encoder's rows");
    op_span(d, out, tokens * ink_vision_row * 4, "image rows");
    auto align = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
    __half* merged = reinterpret_cast<__half*>(scratch + s.normed);
    float* middle = reinterpret_cast<float*>(scratch + s.phase);
    __half* middle_half = reinterpret_cast<__half*>(scratch + s.phase + align(std::min(tokens, ink_vision_merge_tokens) * ink_vision_middle * 4));
    // (the class row left out: four patch rows of a block are one row of the merger's input)
    ink_vision_half<<<op_blocks(patches * ink_vision_width), 256, 0, d.stream>>>(x + ink_vision_width, patches * ink_vision_width, merged);
    for (size_t first = 0; first < tokens; first += ink_vision_merge_tokens) {
        const size_t count = std::min(ink_vision_merge_tokens, tokens - first);
        vision_gemm(d, up, ink_vision_middle, ink_vision_merged, merged + first * ink_vision_merged, count, middle, false, 0);
        ink_vision_gelu<<<op_blocks(count * ink_vision_middle), 256, 0, d.stream>>>(middle, count * ink_vision_middle, middle_half);
        vision_gemm(d, down, ink_vision_row, ink_vision_middle, middle_half, count, out + first * ink_vision_row, false, 0);
    }
    check(hipGetLastError());
}

int sd_ink_vision_scratch_bytes(uint64_t patches, uint64_t* bytes) {
    try {
        if (!bytes || !patches || patches % 4) throw std::runtime_error("invalid Straydog Inkling vision patches");
        *bytes = ink_vision_scratch(size_t(patches) + 1).bytes;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_vision_embed(void* handle, const void* patch, const void* pixels, uint64_t patches, const float* norm, const float* norm_bias,
                        float* x) {
    try {
        auto& value = device(handle);
        if (!patch || !norm || !norm_bias) throw std::runtime_error("no vision embedding");
        ink_vision_embed(value, patch, static_cast<const __half*>(pixels), size_t(patches), norm, norm_bias, x);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_vision_block(void* handle, const sd_ink_vision_layer* layer, float* x, const float* cosines, const float* sines, uint64_t rows,
                        void* scratch, uint64_t scratch_bytes) {
    try {
        auto& value = device(handle);
        if (!layer) throw std::runtime_error("no vision block");
        ink_vision_block(value, *layer, x, cosines, sines, size_t(rows), static_cast<uint8_t*>(scratch), size_t(scratch_bytes));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ink_vision_merge(void* handle, const float* x, const void* up, const void* down, uint64_t patches, void* scratch, uint64_t scratch_bytes,
                        float* out) {
    try {
        auto& value = device(handle);
        if (!up || !down) throw std::runtime_error("no vision merger");
        ink_vision_merge(value, x, up, down, size_t(patches), static_cast<uint8_t*>(scratch), size_t(scratch_bytes), out);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
