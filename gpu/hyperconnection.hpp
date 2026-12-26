#include "hyperconnection_common.hpp"
// Independently authored fused HyperConnection execution. Included in the GPU TU.

// A block a stream of a token: its hidden values (M::hidden) RMS-normalized and scaled by the stream's norm.
template<class M>
__global__ void hc_normalize(const float* input, const float* norm, float* output) {
    constexpr size_t H = M::hidden;
    const size_t base = size_t(blockIdx.x) * H;
    __shared__ float sum[256];
    float total = 0;
    for (size_t col = threadIdx.x; col < H; col += 256) {
        const float x = input[base + col]; total += x * x;
    }
    sum[threadIdx.x] = total;
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (threadIdx.x < stride) sum[threadIdx.x] += sum[threadIdx.x + stride];
        __syncthreads();
    }
    const float denominator = sqrtf(sum[0] / float(H) + 1e-6f);
    for (size_t col = threadIdx.x; col < H; col += 256)
        output[base + col] = input[base + col] / denominator * norm[(base + col) % (4 * H)];
}

__global__ void hc_activate_low(float* low, size_t count) {
    const size_t index = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (index < count) {
        const float value = low[index] / 4.0f;
        low[index] = value * hc_sigmoid(value);
    }
}

template<class M>
__global__ void hc_finish(const float* normalized, const float* up, const float* injection,
                          size_t steps, bool inject, float* output) {
    constexpr size_t H = M::hidden;
    const size_t index = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (index >= steps * H) return;
    const size_t token = index / H, col = index % H;
    float sum = 0;
    for (size_t stream = 0; stream < 4; ++stream) {
        const size_t source = token * 4 * H + stream * H + col;
        sum += hc_sigmoid(up[source]) * normalized[source];
    }
    output[index] = sum / 4.0f;
    if (inject && col < 4)
        output[steps * H + token * 4 + col] = 2.0f * hc_sigmoid(injection[token * 4 + col] / 4.0f);
}

// A prompt batch's HyperConnection in FP16 projections (hc_prefill): hc_normalize's values go to the projections as halves,
// and each row stream's denominator is kept for hc_finish_hidden, which computes the values again from the rows rather than
// reading them back as floats (the same arithmetic: the mixed rows are bit for bit hc_finish's).
// A float as the F32 value it is: a product rounded to FP16 right after would otherwise become one fused rounding
// (v_fma_mixlo_f16), not hc_normalize's store and cast_half's (rare values would differ by one FP16 step).
__device__ __forceinline__ float hc_f32(float value) {
#if defined(__HIPCC__)
    asm volatile("" : "+v"(value));
#endif
    return value;
}
// (the squares' sums as explicit FMAs, as hc_normalize's compile to, so a fused kernel's sums can match them)
template<class M>
__global__ void hc_normalize_half(const float* input, const float* norm, __half* output, float* denominators) {
    constexpr size_t H = M::hidden;
    const size_t base = size_t(blockIdx.x) * H;
    __shared__ float sum[256];
    float total = 0;
    for (size_t col = threadIdx.x; col < H; col += 256) {
        const float x = input[base + col]; total = fmaf(x, x, total);
    }
    sum[threadIdx.x] = total;
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (threadIdx.x < stride) sum[threadIdx.x] += sum[threadIdx.x + stride];
        __syncthreads();
    }
    const float denominator = sqrtf(sum[0] / float(H) + 1e-6f);
    if (threadIdx.x == 0) denominators[blockIdx.x] = denominator;
    for (size_t col = threadIdx.x; col < H; col += 256)
        output[base + col] = float_to_half_sat(hc_f32(input[base + col] / denominator * norm[(base + col) % (4 * H)]));
}
// decoder_batch_residual's update of one token's one stream (a block of 256 threads, the stream's hidden values) and hc_normalize_half of the updated
// values, in one kernel (CUDA, FP16 projections): the same expressions in the same order, so the stored hidden values, the denominators and the
// halves are those of the two kernels, and the updated values are read once.
template<class M>
__global__ void hc_residual_normalize_half(float* hidden, const float* mixed, const float* branch, size_t steps, const float* norm, __half* output,
                                           float* denominators) {
    constexpr size_t H = M::hidden;
    constexpr unsigned per_thread = unsigned(H / 256);
    static_assert(H % 256 == 0, "a stream's values are whole rounds of the block");
    const size_t token = blockIdx.x / 4, stream = blockIdx.x % 4, base = size_t(blockIdx.x) * H;
    __shared__ float sum[256];
    float values[per_thread], total = 0;
    const float factor = mixed[steps * H + token * 4 + stream];
    #pragma unroll
    for (unsigned j = 0; j < per_thread; ++j) {
        const size_t col = threadIdx.x + 256 * j;
        float x = hidden[base + col];
        x += factor * branch[token * H + col];
        hidden[base + col] = x;
        values[j] = x;
        total = fmaf(x, x, total);
    }
    sum[threadIdx.x] = total;
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (threadIdx.x < stride) sum[threadIdx.x] += sum[threadIdx.x + stride];
        __syncthreads();
    }
    const float denominator = sqrtf(sum[0] / float(H) + 1e-6f);
    if (threadIdx.x == 0) denominators[blockIdx.x] = denominator;
    #pragma unroll
    for (unsigned j = 0; j < per_thread; ++j) {
        const size_t col = threadIdx.x + 256 * j;
        output[base + col] = float_to_half_sat(hc_f32(values[j] / denominator * norm[(base + col) % (4 * H)]));
    }
}
template<class M>
__global__ void hc_finish_hidden(const float* input, const float* norm, const float* denominators, const float* up,
                                 const float* injection, size_t steps, float* output) {
    constexpr size_t H = M::hidden;
    const size_t index = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (index >= steps * H) return;
    const size_t token = index / H, col = index % H;
    float sum = 0;
    for (size_t stream = 0; stream < 4; ++stream) {
        const size_t source = token * 4 * H + stream * H + col;
        const float normalized = input[source] / denominators[token * 4 + stream] * norm[stream * H + col];
        sum += hc_sigmoid(up[source]) * normalized;
    }
    output[index] = sum / 4.0f;
    if (col < 4) output[steps * H + token * 4 + col] = 2.0f * hc_sigmoid(injection[token * 4 + col] / 4.0f);
}

void hc_project(Device& d, const Matrix& matrix, size_t steps, const float* input, float* output,
                Matrix* descriptors) {
    if (d.blas && steps >= d.gemm_min_batch) {
        const float alpha = 1, beta = 0;
        if (d.half_gemm) {
            const size_t count = steps * matrix.cols;
            cast_half<<<unsigned((count+255)/256),256,0,d.stream>>>(input, d.half_input, count);
            expand_device(d, matrix, d.expanded, d.stream, true);
            blas_check(hipblasGemmEx(d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                int(matrix.rows), int(steps), int(matrix.cols), &alpha,
                d.expanded, HIP_R_16F, int(matrix.cols), d.half_input, HIP_R_16F, int(matrix.cols), &beta,
                output, HIP_R_32F, int(matrix.rows), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        } else {
            const float* weights = reinterpret_cast<const float*>(matrix.data);
            if (matrix.kind != 0) { expand_device(d, matrix, d.expanded, d.stream, false); weights = d.expanded; }
            blas_check(hipblasSgemm(d.blas_f32, HIPBLAS_OP_T, HIPBLAS_OP_N,
                int(matrix.rows), int(steps), int(matrix.cols), &alpha, weights, int(matrix.cols),
                input, int(matrix.cols), &beta, output, int(matrix.rows)));
        }
        ++d.gemm_calls; d.gemm_vectors += steps;
    } else {
        Matrix tokens[gemv_fixed_items];
        for (size_t first = 0; first < steps; first += gemv_fixed_items) {
            const size_t count = std::min(gemv_fixed_items, steps - first);
            for (size_t i = 0; i < count; ++i) {
                tokens[i] = matrix;
                tokens[i].input_offset = (first + i) * matrix.cols;
                tokens[i].output_offset = (first + i) * matrix.rows;
            }
            gemv(d, tokens, count, input, output);
        }
        return;
    }
    check(hipGetLastError());
}

// A HyperConnection of `steps` tokens of a Qwen model (M): input rows of 4 x hidden, output rows of hidden mixed values (and 4
// injection gates after all the rows, inject).
template<class M>
void hyperconnection(Device& d, void* const* pointers, const int* kinds, size_t steps, bool inject,
                      const float* input, float* output, bool device_io=false) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden, R = M::hc_rank;
    static_assert(hc_decode_scratch<M> <= 2048, "a token's mixed row sits after the HyperConnection's decode scratch");
    if (!pointers || !kinds || !input || !output || !steps || steps > 1024 || !d.half_input ||
        steps * (S + R + 4) > d.input_capacity || steps * S > d.output_capacity ||
        steps * (H + 4) > d.input_capacity / 2)
        throw std::runtime_error("invalid Straydog HyperConnection workspace");
    const size_t rows[4] = {1,R,S,4}, cols[4] = {S,S,R,S};
    Matrix matrices[4]{};
    for (size_t i = 0; i < (inject ? 4 : 3); ++i) {
        if ((i == 0 && kinds[i] != 0) || (kinds[i] != 0 && kinds[i] != 1 && kinds[i] != 30 && !(kinds[i] == 8 && (i == 1 || i == 2))))
            throw std::runtime_error("invalid Straydog HyperConnection weight type");
        const size_t bytes = matrix_row_bytes(kinds[i], cols[i]);
        auto found = d.allocations.find(pointers[i]);
        if (found == d.allocations.end() || found->second != rows[i] * bytes)
            throw std::runtime_error("invalid Straydog HyperConnection weight size");
        matrices[i] = {static_cast<const uint8_t*>(pointers[i]),bytes,rows[i],cols[i],0,0,0,kinds[i]};
    }
    if (steps==1) {
        const float* x=input;
        if (!device_io) {
            upload(d,d.input,input,S*4);
            x=d.input;
        }
        float* target=device_io ? output : d.output+2048;
        auto submit=[&]() { hc_decode<M>(d,matrices,inject,x,d.output,target); };
        if (device_io) submit(); else run_graph(d,"hc",pointers,inject ? 4 : 3,size_t(inject),submit);
        check(hipGetLastError());
        if (!device_io) download(d,output,target,(inject ? H + 4 : H)*4);
        return;
    }
    // Reuse already-budgeted workspaces. Normalized rows remain in output until
    // finish; low/injection/up occupy disjoint slices of input. Descriptor host
    // buffers remain alive until the final stream synchronization.
    Matrix descriptors[3][max_batch]{};
    if (device_io) check(hipMemcpyAsync(d.input, input, steps * S * 4, hipMemcpyDeviceToDevice, d.stream));
    else upload(d, d.input, input, steps * S * 4);
    hc_normalize<M><<<unsigned(steps*4),256,0,d.stream>>>(d.input, static_cast<const float*>(pointers[0]), d.output);
    float* low = d.input;
    float* injection = low + steps * R;
    float* up = injection + steps * 4;
    hc_project(d, matrices[1], steps, d.output, low, descriptors[0]);
    if (inject) hc_project(d, matrices[3], steps, d.output, injection, descriptors[1]);
    hc_activate_low<<<unsigned((steps*R+255)/256),256,0,d.stream>>>(low, steps*R);
    hc_project(d, matrices[2], steps, low, up, descriptors[2]);
    float* compact = reinterpret_cast<float*>(d.half_input);
    hc_finish<M><<<unsigned((steps*H+255)/256),256,0,d.stream>>>(d.output, up, injection, steps, inject, compact);
    check(hipGetLastError());
    if (device_io) check(hipMemcpyAsync(output, compact, steps * (inject ? H + 4 : H) * 4, hipMemcpyDeviceToDevice, d.stream));
    else download(d, output, compact, steps * (inject ? H + 4 : H) * 4);
}
