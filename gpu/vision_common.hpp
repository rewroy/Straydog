#pragma once
// Shared Vision Transformer attention helpers (softmax-to-FP16, head-major transpose-out, and
// chunked strided-batched FP16 BLAS attention window) used by Muse-Glimmer and NemoChonk vision encoders.
// Included inside `namespace sdgpu { namespace {` (internal linkage per translation unit).

__global__ void __launch_bounds__(256) sd_vision_softmax_half_kernel(
    const float* __restrict__ scores,
    size_t total_rows,
    size_t cols,
    __half* __restrict__ probs) {
    SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    if (row >= total_rows) return;
    const float* sr = scores + row * cols;
    __half* pr = probs + row * cols;
    __shared__ float smem[256];
    float m = -INFINITY;
    for (size_t c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, sr[c]);
    smem[threadIdx.x] = m;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    const float row_max = smem[0];
    __syncthreads();
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += 256) sum += expf(sr[c] - row_max);
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.0f / smem[0];
    for (size_t c = threadIdx.x; c < cols; c += 256) {
        pr[c] = __float2half(expf(sr[c] - row_max) * inv);
    }
}

__global__ void __launch_bounds__(256) sd_vision_transpose_out_kernel(
    const float* __restrict__ head_out,
    size_t heads,
    size_t m,
    size_t head_dim,
    size_t row_offset,
    float* __restrict__ out) {
    SD_KERNEL_ACQUIRE;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= heads * m * head_dim) return;
    const size_t d = idx % head_dim;
    const size_t r = (idx / head_dim) % m;
    const size_t h = idx / (m * head_dim);
    out[((row_offset + r) * heads + h) * head_dim + d] = head_out[idx];
}

// Execute chunked strided-batched FP16 vision attention for queries `q_start .. q_start + q_rows`
// attending over keys/values `kv_off .. kv_off + kv_len`, writing transposed `[out_row_offset.., heads, head_dim]`
// into `out`. Reuses `scores` scratch for the second GEMM output.
inline void sd_vision_attn_window(
    Device& d,
    const __half* qh,
    const __half* kh,
    const __half* vh,
    size_t head_stride,
    size_t kv_off,
    size_t kv_len,
    size_t q_start,
    size_t q_rows,
    size_t out_row_offset,
    size_t heads,
    size_t head_dim,
    void* scratch,
    size_t scratch_bytes,
    float* out,
    const char* label) {
    if (scratch_bytes <= 256) throw std::runtime_error(std::string(label) + " scratch too small");
    const size_t per_q_scores = heads * std::max(kv_len, head_dim) * 4;
    const size_t per_q_probs = heads * kv_len * 2;
    const size_t q_chunk = std::min(q_rows, (scratch_bytes - 256) / (per_q_scores + per_q_probs));
    if (q_chunk == 0) throw std::runtime_error(std::string(label) + " scratch too small");
    const size_t scores_bytes = ((heads * q_chunk * std::max(kv_len, head_dim) * 4 + 255) / 256) * 256;
    float* scores = reinterpret_cast<float*>(scratch);
    __half* probs = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(scratch) + scores_bytes);
    const float alpha = 1.0f, beta = 0.0f;

    for (size_t local_q = 0; local_q < q_rows; local_q += q_chunk) {
        const size_t m = std::min(q_chunk, q_rows - local_q);
        // S[h, m, kv_len] = Q[h, q_start + local_q..+m, d] @ K[h, kv_off..+kv_len, d]^T
        blas_check(hipblasGemmStridedBatchedEx(
            d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            int(kv_len), int(m), int(head_dim), &alpha,
            kh + kv_off * head_dim, HIP_R_16F, int(head_dim), (long long)head_stride,
            qh + (q_start + local_q) * head_dim, HIP_R_16F, int(head_dim), (long long)head_stride,
            &beta, scores, HIP_R_32F, int(kv_len), (long long)(m * kv_len),
            int(heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

        sd_vision_softmax_half_kernel<<<checked_dim(heads * m), 256, 0, d.stream>>>(
            scores, heads * m, kv_len, probs);
        check(hipGetLastError());

        // O_tmp[h, m, d] = P[h, m, kv_len] @ V[h, kv_off..+kv_len, d] (reusing `scores` buffer)
        blas_check(hipblasGemmStridedBatchedEx(
            d.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
            int(head_dim), int(m), int(kv_len), &alpha,
            vh + kv_off * head_dim, HIP_R_16F, int(head_dim), (long long)head_stride,
            probs, HIP_R_16F, int(kv_len), (long long)(m * kv_len),
            &beta, scores, HIP_R_32F, int(head_dim), (long long)(m * head_dim),
            int(heads), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

        const size_t total = heads * m * head_dim;
        sd_vision_transpose_out_kernel<<<unsigned((total + 255) / 256), 256, 0, d.stream>>>(
            scores, heads, m, head_dim, out_row_offset + local_q, out);
        check(hipGetLastError());
    }
}
