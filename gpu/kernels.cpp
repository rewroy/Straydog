// Straydog's independent, correctness-first GPU matrix/vector backend.
// HIP and CUDA are selected computational dependencies, not inference engines.
// Q2_0 format: FP16 scale + 16 packed bytes, 64 LSB-first two-bit values,
// decoded as scale * (code - 1).
//
// The backend is four translation units: this one (the ops, the layers' attention and DeltaNet, the hybrid slots, the decoder spans and the
// extern "C" API), gemv_a.cu and gemv_b.cu (gemv.hpp's kernels, its formats divided between them) and moe.cu (the experts). core.hpp holds what
// they share; each header that two of them read has a *_common.hpp part with the types, the device functions and the declarations of the other
// unit's functions. A kernel is defined in one unit alone, and the dispatch here launches the others' through the launch_* functions.
#include "core.hpp"
#include "q4k_soa_common.hpp"
#include "paged_kv.hpp"

namespace sdgpu {
template<int kind, typename Output>
__global__ void expand_matrix(const uint8_t* data, size_t row_bytes, size_t rows, size_t cols, Output* output) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < rows * cols) output[index] = weight<kind>(data + (index / cols) * row_bytes, index % cols);
}
// expand_matrix's values with the row from the grid (rows within its height), so no 64-bit index is divided by the row's width for each
// value: the same weight<kind> of the same row and column, bit for bit.
template<int kind, typename Output>
__global__ void expand_matrix_rows(const uint8_t* data, size_t row_bytes, size_t cols, Output* output) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col < cols) output[row * cols + col] = weight<kind>(data + row * row_bytes, col);
}
// expand_matrix_rows to FP16 eight values a thread, stored at once (16 bytes): a store of two bytes a thread held the row-wise kernel at
// 175-200 us for a 5,120 x 4,096 matrix of FP16, BF16, Q4_K or Q5_K on an R9700. The same weight<kind> of each row and column.
template<int kind>
__global__ void expand_matrix_eights(const uint8_t* data, size_t row_bytes, size_t eights, __half* output) {
    const size_t eight = size_t(blockIdx.x) * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (eight >= eights) return;
    const uint8_t* source = data + row * row_bytes;
    uint32_t packed[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half low = weight<kind>(source, eight * 8 + 2 * i), high = weight<kind>(source, eight * 8 + 2 * i + 1);
        packed[i] = uint32_t(__half_as_ushort(low)) | uint32_t(__half_as_ushort(high)) << 16;
    }
    reinterpret_cast<uint4*>(output + (row * eights + eight) * 8)[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

// Q8_0 rows to FP16 a block of 32 values a thread (34 bytes in, four 16-byte stores out), the row from the grid and no division by the
// width: expand_matrix<8, __half>'s values bit for bit (the same F32 product of the block's scale and the int8, the same conversion to
// FP16). expand_matrix's thread a value, its row and column divided out of a 64-bit index, moved a 20-million-value matrix in 192 us on
// an R9700 (~330 GB/s of its ~640).
__global__ void expand_q8_half(const uint8_t* data, size_t row_bytes, size_t blocks, __half* output) {
    const size_t block = size_t(blockIdx.x) * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (block >= blocks) return;
    const uint8_t* b = data + row * row_bytes + block * 34;
    const float scale = half_at(b);
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(b + 2);
    uint32_t packed[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint16_t pair = pairs[i];
        const __half low = scale * int(int8_t(pair & 0xff)), high = scale * int(int8_t(pair >> 8));
        packed[i] = uint32_t(__half_as_ushort(low)) | uint32_t(__half_as_ushort(high)) << 16;
    }
    uint4* out = reinterpret_cast<uint4*>(output + (row * blocks + block) * 32);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = make_uint4(packed[4 * i], packed[4 * i + 1], packed[4 * i + 2], packed[4 * i + 3]);
}

// Q6_K rows to FP16 a scale group of 16 values a thread (its 16 low and 16 high bytes, its scale; two 16-byte stores out), the row from
// the grid: expand_matrix<14, __half>'s values bit for bit ((d x scale) x (code - 32) in F32, the same conversion to FP16).
__global__ void expand_q6k_half(const uint8_t* data, size_t row_bytes, size_t groups, __half* output) {
    const size_t group = size_t(blockIdx.x) * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (group >= groups) return;
    const uint8_t* b = data + row * row_bytes + (group / 16) * 210;
    const unsigned first = unsigned(group % 16) * 16;
    const float d = half_at(b + 208);
    const int scale = reinterpret_cast<const int8_t*>(b + 192)[first / 16];
    const uint8_t* low = b + (first / 128) * 64 + first % 64;
    const uint8_t* high = b + 128 + (first / 128) * 32 + first % 32;
    const unsigned low_shift = (first % 128 / 64) * 4, high_shift = (first / 32 % 4) * 2;
    uint32_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t halves[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned j = 2 * i + h;
            const unsigned code = ((low[j] >> low_shift) & 15) | (((high[j] >> high_shift) & 3) << 4);
            const __half value = d * scale * (int(code) - 32);
            halves[h] = __half_as_ushort(value);
        }
        packed[i] = halves[0] | halves[1] << 16;
    }
    uint4* out = reinterpret_cast<uint4*>(output + (row * groups + group) * 16);
    out[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    out[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

// `fast`: a matrix expand_q8_half or expand_q6k_half takes goes through it (FP16 output, Q8_0 or Q6_K, whole blocks, rows within a
// grid's height, aligned).
void expand_with(const Matrix& item, float* output, hipStream_t stream, bool half, bool fast) {
    if (fast && half && item.kind == 8 && item.cols % 32 == 0 && item.rows && item.rows <= 65535 && item.row_bytes % 2 == 0
        && reinterpret_cast<uintptr_t>(item.data) % 2 == 0 && reinterpret_cast<uintptr_t>(output) % 16 == 0) {
        const size_t blocks = item.cols / 32;
        expand_q8_half<<<dim3(unsigned((blocks + 127) / 128), unsigned(item.rows)), 128, 0, stream>>>(item.data, item.row_bytes, blocks,
                                                                                                    reinterpret_cast<__half*>(output));
        check(hipGetLastError());
        return;
    }
    if (fast && half && item.kind == 14 && item.cols % 256 == 0 && item.rows && item.rows <= 65535 && item.row_bytes % 2 == 0
        && reinterpret_cast<uintptr_t>(item.data) % 2 == 0 && reinterpret_cast<uintptr_t>(output) % 16 == 0) {
        const size_t groups = item.cols / 16;
        expand_q6k_half<<<dim3(unsigned((groups + 127) / 128), unsigned(item.rows)), 128, 0, stream>>>(item.data, item.row_bytes, groups,
                                                                                                     reinterpret_cast<__half*>(output));
        check(hipGetLastError());
        return;
    }
    if (fast && half && item.rows && item.rows <= 65535 && item.cols % 8 == 0 && reinterpret_cast<uintptr_t>(output) % 16 == 0) {
        const size_t eights = item.cols / 8;
        const dim3 grid(unsigned((eights + 127) / 128), unsigned(item.rows));
        #define SD_EXPAND_EIGHTS(format) case format: \
            expand_matrix_eights<format><<<grid,128,0,stream>>>(item.data,item.row_bytes,eights,reinterpret_cast<__half*>(output)); break;
        switch (item.kind) {
            SD_FORMATS(SD_EXPAND_EIGHTS)
            default: throw std::runtime_error("unsupported Straydog GEMM format");
        }
        #undef SD_EXPAND_EIGHTS
        check(hipGetLastError());
        return;
    }
    if (fast && item.rows && item.rows <= 65535) {
        const dim3 grid(unsigned((item.cols + 255) / 256), unsigned(item.rows));
        #define SD_EXPAND_ROWS(format) case format: \
            if (half) expand_matrix_rows<format,__half><<<grid,256,0,stream>>>(item.data,item.row_bytes,item.cols,reinterpret_cast<__half*>(output)); \
            else expand_matrix_rows<format,float><<<grid,256,0,stream>>>(item.data,item.row_bytes,item.cols,output); break;
        switch (item.kind) {
            SD_FORMATS(SD_EXPAND_ROWS)
            default: throw std::runtime_error("unsupported Straydog GEMM format");
        }
        #undef SD_EXPAND_ROWS
        check(hipGetLastError());
        return;
    }
    const unsigned blocks = unsigned((item.rows * item.cols + 255) / 256);
    #define SD_EXPAND(format) case format: \
        if (half) expand_matrix<format,__half><<<blocks,256,0,stream>>>(item.data,item.row_bytes,item.rows,item.cols,reinterpret_cast<__half*>(output)); \
        else expand_matrix<format,float><<<blocks,256,0,stream>>>(item.data,item.row_bytes,item.rows,item.cols,output); break;
    switch (item.kind) {
        SD_FORMATS(SD_EXPAND)
        default: throw std::runtime_error("unsupported Straydog GEMM format");
    }
    #undef SD_EXPAND
    check(hipGetLastError());
}
// Q4_K 16-row SoA -> row-major FP16/F32 expansion: 1 wave (32 lanes) per (unit, 16-row tile),
// 100% coalesced weight reads, 0-ULP bit-exact with row-major weight<12>.
template<typename Output>
__global__ void __launch_bounds__(32) expand_q4k_soa_kernel(
    const uint8_t* __restrict__ data,
    size_t units,
    size_t cols,
    Output* __restrict__ output) {
    const size_t u = size_t(blockIdx.x);
    const size_t tile = size_t(blockIdx.y);
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;

    const uint8_t* tb = data + (tile * units + u) * Q4K_SOA_UNIT_BYTES;
    const uint4 head = *reinterpret_cast<const uint4*>(tb + size_t(r) * 16);
    const float d = half_at(reinterpret_cast<const uint8_t*>(&head.x));
    const float dmin = half_at(reinterpret_cast<const uint8_t*>(&head.x) + 2);
    const uint32_t sc_pack = half ? ((head.w & 0x0f0f0f0fu) | ((head.y >> 2) & 0x30303030u))
                                  : (head.y & 0x3f3f3f3fu);
    const uint32_t mn_pack = half ? (((head.w >> 4) & 0x0f0f0f0fu) | ((head.z >> 2) & 0x30303030u))
                                  : (head.z & 0x3f3f3f3fu);

    const size_t row = tile * Q4K_SOA_TILE_ROWS + size_t(r);
    Output* out_base = output + row * cols + u * 256 + size_t(half) * 128;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint4 q0 = *reinterpret_cast<const uint4*>(tb + 256 + size_t(2 * p) * 512 + size_t(lane) * 16);
        const uint4 q1 = *reinterpret_cast<const uint4*>(tb + 256 + size_t(2 * p + 1) * 512 + size_t(lane) * 16);
        const float ds0 = d * float((sc_pack >> (16 * p)) & 255u);
        const float dm0 = dmin * float((mn_pack >> (16 * p)) & 255u);
        const float ds1 = d * float((sc_pack >> (16 * p + 8)) & 255u);
        const float dm1 = dmin * float((mn_pack >> (16 * p + 8)) & 255u);
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        Output* dst_lo = out_base + size_t(p) * 64;
        Output* dst_hi = dst_lo + 32;
        if constexpr (std::is_same_v<Output, __half>) {
            uint32_t plo[16], phi[16];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = words[w];
                const __half l0 = ds0 * float(v & 15u) - dm0;
                const __half l1 = ds0 * float((v >> 8) & 15u) - dm0;
                const __half l2 = ds0 * float((v >> 16) & 15u) - dm0;
                const __half l3 = ds0 * float((v >> 24) & 15u) - dm0;
                plo[2 * w] = uint32_t(__half_as_ushort(l0)) | (uint32_t(__half_as_ushort(l1)) << 16);
                plo[2 * w + 1] = uint32_t(__half_as_ushort(l2)) | (uint32_t(__half_as_ushort(l3)) << 16);

                const __half h0 = ds1 * float((v >> 4) & 15u) - dm1;
                const __half h1 = ds1 * float((v >> 12) & 15u) - dm1;
                const __half h2 = ds1 * float((v >> 20) & 15u) - dm1;
                const __half h3 = ds1 * float((v >> 28) & 15u) - dm1;
                phi[2 * w] = uint32_t(__half_as_ushort(h0)) | (uint32_t(__half_as_ushort(h1)) << 16);
                phi[2 * w + 1] = uint32_t(__half_as_ushort(h2)) | (uint32_t(__half_as_ushort(h3)) << 16);
            }
            uint4* out_lo = reinterpret_cast<uint4*>(dst_lo);
            uint4* out_hi = reinterpret_cast<uint4*>(dst_hi);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                out_lo[k] = make_uint4(plo[4 * k], plo[4 * k + 1], plo[4 * k + 2], plo[4 * k + 3]);
                out_hi[k] = make_uint4(phi[4 * k], phi[4 * k + 1], phi[4 * k + 2], phi[4 * k + 3]);
            }
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = words[w];
                dst_lo[4 * w]     = ds0 * float(v & 15u) - dm0;
                dst_lo[4 * w + 1] = ds0 * float((v >> 8) & 15u) - dm0;
                dst_lo[4 * w + 2] = ds0 * float((v >> 16) & 15u) - dm0;
                dst_lo[4 * w + 3] = ds0 * float((v >> 24) & 15u) - dm0;

                dst_hi[4 * w]     = ds1 * float((v >> 4) & 15u) - dm1;
                dst_hi[4 * w + 1] = ds1 * float((v >> 12) & 15u) - dm1;
                dst_hi[4 * w + 2] = ds1 * float((v >> 20) & 15u) - dm1;
                dst_hi[4 * w + 3] = ds1 * float((v >> 28) & 15u) - dm1;
            }
        }
    }
}

void launch_expand_q4k_soa(const Matrix& item, float* output, hipStream_t stream, bool half) {
    const size_t units = item.cols / 256;
    const size_t tiles = item.rows / Q4K_SOA_TILE_ROWS;
    const dim3 grid{unsigned(units), unsigned(tiles)};
    if (half) {
        expand_q4k_soa_kernel<__half><<<grid, 32, 0, stream>>>(
            item.data, units, item.cols, reinterpret_cast<__half*>(output));
    } else {
        expand_q4k_soa_kernel<float><<<grid, 32, 0, stream>>>(
            item.data, units, item.cols, output);
    }
    check(hipGetLastError());
}

// Q8_0 16-row SoA -> row-major FP16/F32 expansion: 1 wave (32 lanes) per (unit=64 cols, 16-row tile),
// 100% coalesced 16-byte aligned weight reads, 0-ULP bit-exact with expand_q8_half and weight<8>.
template<typename Output>
__global__ void __launch_bounds__(32) expand_q8_soa_kernel(
    const uint8_t* __restrict__ data,
    size_t units,
    size_t cols,
    Output* __restrict__ output) {
    const size_t u = size_t(blockIdx.x);
    const size_t tile = size_t(blockIdx.y);
    const unsigned lane = threadIdx.x;
    const unsigned r = lane & 15u;
    const unsigned half = lane >> 4;

    const uint8_t* tb = data + (tile * units + u) * Q8_SOA_UNIT_BYTES;
    const uint32_t d_pair = reinterpret_cast<const uint32_t*>(tb)[r];
    const uint16_t d_bits = uint16_t(half ? (d_pair >> 16) : (d_pair & 0xffffu));
    const float scale = half_at(reinterpret_cast<const uint8_t*>(&d_bits));
    const uint4 q0 = *reinterpret_cast<const uint4*>(tb + 64 + size_t(lane) * 16);
    const uint4 q1 = *reinterpret_cast<const uint4*>(tb + 576 + size_t(lane) * 16);
    const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

    const size_t row = tile * Q8_SOA_TILE_ROWS + size_t(r);
    Output* dst = output + row * cols + u * 64 + size_t(half) * 32;
    if constexpr (std::is_same_v<Output, __half>) {
        uint32_t packed[16];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = words[w];
            const __half a0 = scale * int(int8_t(v & 0xffu));
            const __half a1 = scale * int(int8_t((v >> 8) & 0xffu));
            const __half a2 = scale * int(int8_t((v >> 16) & 0xffu));
            const __half a3 = scale * int(int8_t((v >> 24) & 0xffu));
            packed[2 * w] = uint32_t(__half_as_ushort(a0)) | (uint32_t(__half_as_ushort(a1)) << 16);
            packed[2 * w + 1] = uint32_t(__half_as_ushort(a2)) | (uint32_t(__half_as_ushort(a3)) << 16);
        }
        uint4* out = reinterpret_cast<uint4*>(dst);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[k] = make_uint4(packed[4 * k], packed[4 * k + 1], packed[4 * k + 2], packed[4 * k + 3]);
        }
    } else {
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = words[w];
            dst[4 * w]     = scale * int(int8_t(v & 0xffu));
            dst[4 * w + 1] = scale * int(int8_t((v >> 8) & 0xffu));
            dst[4 * w + 2] = scale * int(int8_t((v >> 16) & 0xffu));
            dst[4 * w + 3] = scale * int(int8_t((v >> 24) & 0xffu));
        }
    }
}

void launch_expand_q8_soa(const Matrix& item, float* output, hipStream_t stream, bool half) {
    const size_t units = item.cols / 64;
    const size_t tiles = item.rows / Q8_SOA_TILE_ROWS;
    const dim3 grid{unsigned(units), unsigned(tiles)};
    if (half) {
        expand_q8_soa_kernel<__half><<<grid, 32, 0, stream>>>(
            item.data, units, item.cols, reinterpret_cast<__half*>(output));
    } else {
        expand_q8_soa_kernel<float><<<grid, 32, 0, stream>>>(
            item.data, units, item.cols, output);
    }
    check(hipGetLastError());
}

// Q8_0 and Q6_K expand a block a thread; other formats to FP16 eight values a thread and F32 a value a thread.
void expand(const Matrix& item, float* output, hipStream_t stream, bool half) {
    expand_with(item, output, stream, half, true);
}

void expand_device(const Device& d, const Matrix& item, float* output, hipStream_t stream, bool half) {
    if (item.kind == 12 && q4k_is_soa_range(d, item.data, item.rows, item.cols)) {
        launch_expand_q4k_soa(item, output, stream, half);
    } else if (item.kind == 8 && q8_is_soa_range(d, item.data, item.rows, item.cols)) {
        launch_expand_q8_soa(item, output, stream, half);
    } else if (kquant_k16_kind(item.kind) && kquant_k16_is_soa_range(d, item.kind, item.data, item.rows, item.cols)) {
        launch_expand_kquant_k16_soa(item, output, stream, half);
    } else if (q4k_ptr_in_soa(d, item.data)) {
        throw std::runtime_error("Q4_K SoA matrix cannot fall back to row-major expand");
    } else if (q8_ptr_in_soa(d, item.data)) {
        throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major expand");
    } else if (dense_ptr_in_any_k16_soa(d, item.data)) {
        throw std::runtime_error("Marlin-K16 SoA matrix cannot fall back to row-major expand");
    } else {
        expand(item, output, stream, half);
    }
}

__global__ void cast_half(const float* input, __half* output, size_t count) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = float_to_half_sat(input[index]);
}

// A K/V row's values as they are read: FP16, or Q8_0's int8 times its block's scale. `kv_row`: the row's bytes, its format.
__device__ __forceinline__ float kv_scale(const kv_t* row, size_t column) {
    return __half2float(reinterpret_cast<const __half*>(row + 256)[column / 32]);
}
__device__ __forceinline__ float kv_load(const kv_t* row, size_t column, unsigned kv_row) {
    if (kv_row == kv_row_q8) return float(reinterpret_cast<const int8_t*>(row)[column]) * kv_scale(row, column);
    return __half2float(reinterpret_cast<const __half*>(row)[column]);
}
// Four values from `column` (a multiple of four, so in one block) as FP16, eight bytes as the WMMA prefill stages them.
__device__ __forceinline__ uint2 kv_half4(const kv_t* row, size_t column, unsigned kv_row) {
    if (kv_row != kv_row_q8) return *reinterpret_cast<const uint2*>(row + column * 2);
    const uint32_t word = *reinterpret_cast<const uint32_t*>(row + column);
    const float scale = kv_scale(row, column);
    uint32_t halves[4];
    #pragma unroll
    for (unsigned b = 0; b < 4; ++b) halves[b] = __half_as_ushort(float_to_half_rn_sat(float(int8_t(word >> (8 * b))) * scale));
    return uint2{halves[0] | halves[1] << 16, halves[2] | halves[3] << 16};
}
// A value to store. Q8_0 takes its block's scale from the largest magnitude of the block's 32 values, which the 32 lanes of a warp
// hold (lane = column % 32): every lane of the warp encodes together. The scale is rounded to FP16 first and the value divided by
// that, so what is read back is what the int8 meant (its error at most half a scale).
struct KvValue { float value; __half scale; int q; };
__device__ __forceinline__ KvValue kv_encode(float value, unsigned kv_row) {
    KvValue out{value, __float2half_rn(0.0f), 0};
    if (kv_row != kv_row_q8) return out;
    float top = fabsf(value);
    for (unsigned offset = 16; offset; offset /= 2) top = fmaxf(top, __shfl_xor(top, offset, 32));
    out.scale = float_to_half_rn_sat(top / 127.0f);
    const float scale = __half2float(out.scale);
    const int q = scale > 0.0f ? __float2int_rn(value / scale) : 0;
    out.q = q > 127 ? 127 : q < -127 ? -127 : q;
    return out;
}
__device__ __forceinline__ void kv_put(kv_t* row, size_t column, const KvValue& value, unsigned kv_row) {
    if (kv_row != kv_row_q8) { reinterpret_cast<__half*>(row)[column] = float_to_half_rn_sat(value.value); return; }
    reinterpret_cast<int8_t*>(row)[column] = int8_t(value.q);
    if (column % 32 == 0) reinterpret_cast<__half*>(row + 256)[column / 32] = value.scale;
}

// values (optional) holds the rows' values instead of the packed input. A layer's K/V is
// 2 * H::kv planes of `context` rows (H: the layer's or its part's heads, QwenHeads<M, P>): each K/V head's keys, then each one's values.
// (a warp's 32 threads are one block of a row: whole warps return, `steps * width` being a multiple of 256)
template<class H>
__global__ void write_attention_kv(unsigned kv_row, kv_t* state, size_t context, size_t base, size_t steps, const float* input,
                                   const uint32_t* position=nullptr, const float* values=nullptr,
                                   kv_t* mirror=nullptr, size_t mirror_rows=0, PagedKvDesc paged={}) { SD_KERNEL_ACQUIRE;
    constexpr size_t K = H::kv, width = K * 256;
    if (position) base=*position;
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= steps * width) return;
    const size_t step = index / width, head = (index % width) / 256, column = index % 256;
    const size_t keys_start = steps * H::query * 256;
    const KvValue key = kv_encode(input[keys_start + index], kv_row);
    const KvValue value = kv_encode(values ? values[index] : input[keys_start + steps * width + index], kv_row);
    kv_put(paged_kv_row_mut(state, context, kv_row, head, base + step, paged), column, key, kv_row);
    kv_put(paged_kv_row_mut(state, context, kv_row, K + head, base + step, paged), column, value, kv_row);
    if (mirror_rows) {
        const size_t slot=unsigned(base+step)%unsigned(mirror_rows);
        kv_put(mirror+(head*mirror_rows+slot)*kv_row,column,key,kv_row);
        kv_put(mirror+((K+head)*mirror_rows+slot)*kv_row,column,value,kv_row);
    }
}

__global__ void delta_register_sequence(float* state, size_t heads, size_t steps,
                                         const float* packed, float* output) {
    const size_t head = blockIdx.x, col = threadIdx.x, elements = steps * heads * 128;
    float memory[128];
    #pragma unroll
    for (unsigned key = 0; key < 128; ++key) memory[key] = state[(head * 128 + key) * 128 + col];
    __shared__ float query[128], keys[128];
    for (size_t step = 0; step < steps; ++step) {
        const size_t offset = (step * heads + head) * 128;
        query[col] = packed[offset + col]; keys[col] = packed[elements + offset + col];
        __syncthreads();
        const float factor = packed[3 * elements + step * heads + head];
        const float beta = packed[3 * elements + steps * heads + step * heads + head];
        float prediction = 0;
        #pragma unroll
        for (unsigned key = 0; key < 128; ++key) prediction += (memory[key] * factor) * keys[key];
        const float correction = (packed[2 * elements + offset + col] - prediction) * beta;
        float result = 0;
        #pragma unroll
        for (unsigned key = 0; key < 128; ++key) {
            memory[key] = memory[key] * factor + keys[key] * correction;
            result += memory[key] * query[key];
        }
        output[offset + col] = result;
        __syncthreads();
    }
    #pragma unroll
    for (unsigned key = 0; key < 128; ++key) state[(head * 128 + key) * 128 + col] = memory[key];
}

#if !defined(__HIPCC__)
// delta_register_sequence with the next token's inputs fetched a token ahead (three buffers of the shared inputs, one barrier a token, where the
// scan above has two and waits on its global loads each token) and the next token's prediction formed in the loop that updates the state,
// beside the result's sum, the two sums being independent chains. The same expressions on the same values in the same orders: its outputs and
// state are the scan's bit for bit (checked on random inputs of 4096 tokens: 25 M outputs, none differing), 1.5x faster on an RTX 4090
// (4096 tokens, 48 heads: 6.17 -> 4.09 ms).
__global__ void delta_register_sequence_ahead(float* state, size_t heads, size_t steps, const float* packed, float* output) {
    const size_t head = blockIdx.x, col = threadIdx.x, elements = steps * heads * 128;
    float memory[128];
    #pragma unroll
    for (unsigned key = 0; key < 128; ++key) memory[key] = state[(head * 128 + key) * 128 + col];
    __shared__ float query[3][128], keys[3][128];
    float value, factor, beta;
    {
        const size_t offset = head * 128;
        query[0][col] = packed[offset + col]; keys[0][col] = packed[elements + offset + col];
        value = packed[2 * elements + offset + col];
        factor = packed[3 * elements + head];
        beta = packed[3 * elements + steps * heads + head];
    }
    __syncthreads();
    float prediction = 0;
    #pragma unroll
    for (unsigned key = 0; key < 128; ++key) prediction += (memory[key] * factor) * keys[0][key];
    for (size_t step = 0; step < steps; ++step) {
        const unsigned now = step % 3, next = (step + 1) % 3;
        const bool more = step + 1 < steps;
        float next_value = 0, next_factor = 0, next_beta = 0;
        if (more) {
            const size_t offset = ((step + 1) * heads + head) * 128;
            query[next][col] = packed[offset + col]; keys[next][col] = packed[elements + offset + col];
            next_value = packed[2 * elements + offset + col];
            next_factor = packed[3 * elements + (step + 1) * heads + head];
            next_beta = packed[3 * elements + steps * heads + (step + 1) * heads + head];
        }
        const float correction = (value - prediction) * beta;
        __syncthreads();
        float result = 0, following = 0;
        #pragma unroll
        for (unsigned key = 0; key < 128; ++key) {
            memory[key] = memory[key] * factor + keys[now][key] * correction;
            result += memory[key] * query[now][key];
            following += (memory[key] * next_factor) * keys[next][key];
        }
        output[(step * heads + head) * 128 + col] = result;
        prediction = following; value = next_value; factor = next_factor; beta = next_beta;
    }
    #pragma unroll
    for (unsigned key = 0; key < 128; ++key) state[(head * 128 + key) * 128 + col] = memory[key];
}
#endif

// The delta rule's scan over a chunk's tokens, each column of a head's state split across eight lanes (16 of its 128 keys each).
// The columns are independent, so a block takes 32 of them and a head spreads over four blocks (Qwen3.8's 24 or 48 heads: 96 or 192 blocks,
// where one block a head kept 24 or 48 CUs busy); each block stages 16 tokens' q, k, v, decay and beta in LDS while it loads the
// next 16 (one barrier per 16 tokens, not two per token). The sums are explicit FMAs in the order the one-block-a-head scan
// compiled to: its outputs and state bit for bit, 1.9x faster on an R9700 (24 heads, 512 tokens: 0.446 -> 0.236 ms).
constexpr unsigned delta_columns = 32, delta_staged = 16;
template<class H, unsigned COLS, unsigned T, unsigned QK, unsigned V>
__device__ __forceinline__ void delta_stage_load(const float* packed, size_t steps, size_t elements, size_t heads, size_t head,
                                                 size_t first_col, size_t base, float (&q)[QK], float (&k)[QK], float (&v)[V],
                                                 float& decay, float& beta) {
    constexpr unsigned threads = COLS * 8;
    #pragma unroll
    for (unsigned j = 0; j < QK; ++j) {
        const unsigned e = threadIdx.x + j * threads, t = e / 128;
        if (e < T * 128 && base + t < steps) {
            const size_t at = ((base + t) * heads + head) * 128 + e % 128;
            q[j] = packed[at]; k[j] = packed[elements + at];
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < V; ++j) {
        const unsigned e = threadIdx.x + j * threads, t = e / COLS;
        if (e < T * COLS && base + t < steps) v[j] = packed[2 * elements + ((base + t) * heads + head) * 128 + first_col + e % COLS];
    }
    if (threadIdx.x < T && base + threadIdx.x < steps) {
        decay = packed[3 * elements + (base + threadIdx.x) * heads + head];
        beta = packed[3 * elements + steps * heads + (base + threadIdx.x) * heads + head];
    }
}
// H: the layer's or its part's DeltaNet heads (QwenHeads<M, P>): a block group for each value head.
template<class H>
__global__ void __launch_bounds__(delta_columns * 8) delta_split_sequence(float* state, size_t steps, const float* packed, float* output) {
    constexpr size_t heads = H::value, groups = 128 / delta_columns;
    constexpr unsigned COLS = delta_columns, T = delta_staged, threads = COLS * 8;
    constexpr unsigned QK = (T * 128 + threads - 1) / threads, V = (T * COLS + threads - 1) / threads;
    const size_t head = blockIdx.x / groups, first_col = (blockIdx.x % groups) * COLS, col = first_col + threadIdx.x / 8;
    const size_t split = threadIdx.x % 8, elements = steps * heads * 128;
    float memory[16];
    #pragma unroll
    for (size_t i = 0; i < 16; ++i) memory[i] = state[(head * 128 + split + i * 8) * 128 + col];
    __shared__ float sq[2][T][128], sk[2][T][128], sv[2][T][COLS], sd[2][T], sb[2][T];
    float q[QK], k[QK], v[V], decay = 0, beta = 0;
    auto stage = [&](unsigned b) {
        #pragma unroll
        for (unsigned j = 0; j < QK; ++j) {
            const unsigned e = threadIdx.x + j * threads;
            if (e < T * 128) { sq[b][e / 128][e % 128] = q[j]; sk[b][e / 128][e % 128] = k[j]; }
        }
        #pragma unroll
        for (unsigned j = 0; j < V; ++j) {
            const unsigned e = threadIdx.x + j * threads;
            if (e < T * COLS) sv[b][e / COLS][e % COLS] = v[j];
        }
        if (threadIdx.x < T) { sd[b][threadIdx.x] = decay; sb[b][threadIdx.x] = beta; }
    };
    delta_stage_load<H, COLS, T>(packed, steps, elements, heads, head, first_col, 0, q, k, v, decay, beta);
    stage(0);
    __syncthreads();
    for (size_t base = 0, round = 0; base < steps; base += T, ++round) {
        const unsigned b = round & 1;
        if (base + T < steps) delta_stage_load<H, COLS, T>(packed, steps, elements, heads, head, first_col, base + T, q, k, v, decay, beta);
        const size_t count = steps - base < T ? steps - base : T;
        for (size_t t = 0; t < count; ++t) {
            const float factor = sd[b][t], scale = sb[b][t];
            float decayed[16], prediction = 0;
            #pragma unroll
            for (size_t i = 0; i < 16; ++i) { decayed[i] = memory[i] * factor; prediction = fmaf(decayed[i], sk[b][t][split + i * 8], prediction); }
            for (unsigned lanes = 1; lanes < 8; lanes *= 2) prediction += __shfl_xor(prediction, lanes, 8);
            const float correction = (sv[b][t][threadIdx.x / 8] - prediction) * scale;
            float result = 0;
            #pragma unroll
            for (size_t i = 0; i < 16; ++i) {
                memory[i] = fmaf(sk[b][t][split + i * 8], correction, decayed[i]);
                result = fmaf(memory[i], sq[b][t][split + i * 8], result);
            }
            for (unsigned lanes = 1; lanes < 8; lanes *= 2) result += __shfl_xor(result, lanes, 8);
            if (split == 0) output[((base + t) * heads + head) * 128 + col] = result;
        }
        if (base + T < steps) stage(b ^ 1);
        __syncthreads();
    }
    #pragma unroll
    for (size_t i = 0; i < 16; ++i) state[(head * 128 + split + i * 8) * 128 + col] = memory[i];
}
// delta_split_sequence's grid: four blocks a head.
template<class H>
inline unsigned delta_split_blocks() { return unsigned(H::value * (128 / delta_columns)); }


#include "phase_profile.hpp"
#include "host_io.hpp"
#include "peer.hpp"
#include "link_tail.hpp"
#include "gemv.hpp"
#include "expert_soa.hpp"
#include "resident_soa.hpp"
#include "graph_cache.hpp"
#include "hc_decode.hpp"
#include "hyperconnection.hpp"
#include "hc_fused.hpp"
#include "gated_delta.hpp"
#include "gated_delta_chunk.hpp"
#include "ple.hpp"
#include "grouped_gemm_common.hpp"
#include "mixture_of_experts_common.hpp"
#include "sparse_attention_compute.hpp"
#include "qsa_prompt_attention.hpp"
#include "kv_stage.hpp"
#include "sparse_attention.hpp"
void expert_cache_quiesce(Device& d);
#include "hybrid_slots.hpp"
#include "resident_moe_common.hpp"
#include "resident_expert_q8_common.hpp"
#include "experts_common.hpp"
#include "hybrid_moe.hpp"
#include "qsa_decode.hpp"
#include "prefill_batch.hpp"
#include "decoder_span.hpp"
#include "verify_span.hpp"
#include "ops.hpp"
#include "ds_attention_wmma.hpp"
#include "transfer.hpp"

// Cache relocation owns these devices at a request boundary. Drain every reader,
// including asynchronous peer/stage work, without resetting healthy handshakes.
void expert_cache_quiesce(Device& d) {
    std::string failure;
    auto attempt=[&](auto&& work) {
        try { work(); }
        catch (const std::exception& error) { if (failure.empty()) failure=error.what(); }
    };
    Device* peer=d.link.peer;
    if (peer && (peer==&d || peer->link.peer!=&d)) throw std::runtime_error("invalid expert-cache peer ownership");
    Device* sides[2]={&d,peer};
    for (Device* side : sides) if (side)
        attempt([&]() { head_on_device(side->ordinal,[&]() { flush_launches(*side); }); });
    for (Device* side : sides) if (side) attempt([&]() {
        head_on_device(side->ordinal,[&]() {
            if (side->copier) attempt([&]() { side->copier->wait(); });
            attempt([&]() { hybrid_settle(*side,true); });
            attempt([&]() { check(hipStreamSynchronize(side->stream)); });
            for (hipStream_t stream : {side->copy_stream,side->kv_stream,side->helper_stream,side->side_stream,
                                      side->send_stream,side->stage_stream,side->rows_stream, side->sum_stream})
                if (stream) attempt([&]() { check(hipStreamSynchronize(stream)); });
            if (side->transfers) for (auto stream : side->transfers->streams)
                if (stream) attempt([&]() { check(hipStreamSynchronize(stream)); });
        });
    });
    check(hipSetDevice(d.ordinal));
    if (!failure.empty()) throw std::runtime_error(failure);
}

// Retained mode must distinguish allocation refusal from an asynchronous GPU
// failure. In particular, memset after malloc is not an allocation refusal.
void* expert_cache_kv_allocate(Device& d,size_t bytes) {
    if (d.slots.untracked_kv) throw std::runtime_error("unreleased retained K/V allocation");
    const size_t total=checked_sum({uint64_t(bytes),allocation_tail});
    d.retained_kv_allocations.reserve(d.retained_kv_allocations.size()+1);
    uint8_t* pointer=expert_cache_allocate(d,total,d.slots.untracked_kv_reserve);
    vram_tag(pointer,"K/V (retained beside the expert slots)");
    d.slots.untracked_kv=pointer; d.slots.untracked_kv_bytes=total;
    bool tracked=false;
    try {
        tracked=d.allocations.emplace(pointer,bytes).second;
        if (!tracked) throw std::runtime_error("duplicate retained K/V allocation");
        d.retained_kv_allocations.push_back(pointer);
        d.slots.untracked_kv=nullptr; d.slots.untracked_kv_bytes=0; d.slots.untracked_kv_reserve=0;
        check(hipMemsetAsync(pointer+bytes,0,allocation_tail,d.stream));
        return pointer;
    } catch (...) {
        auto original=std::current_exception();
        if (tracked) {
            retained_tracked_free(d,pointer,total); d.allocations.erase(pointer);
        } else {
            expert_cache_free(d,d.slots.untracked_kv,d.slots.untracked_kv_bytes,d.slots.untracked_kv_reserve);
        }
        std::rethrow_exception(original);
    }
}

// HybridAwait has already published every launched graph's missing CPU result.
// A successful drain makes the interrupted pass disposable and aligns the next export.
int recover_hybrid_wait(void* handle) {
    try {
        auto& d = device(handle);
        d.unlocked_prelaunch_ready = false;
        d.unlocked_prelaunch_cooldown = 64;
        // What held the host up in the pass the GPU gave up waiting for (Device::span_call_ns): a call, its CPU experts or an export, against
        // the GPU's wait of ~1 s under a kernel run-time limit. Until this, a timeout said only that it happened (an RTX 4060 PC, five a day).
        {
            char layer[24] = "none";
            if (d.span_layer != SIZE_MAX) std::snprintf(layer, sizeof(layer), "%zu", d.span_layer);
            std::fprintf(stderr, "Straydog GPU wait timed out on GPU %d: in the pass, the host last took layer %s's export; its longest call %.1f ms (%s), "
                                 "its longest CPU experts of a unit %.1f ms, its longest wait for an export %.1f ms\n",
                         d.ordinal, layer, d.span_call_ns / 1e6, d.span_call, d.span_cpu_ns / 1e6, d.span_export_ns / 1e6);
        }
        check(hipStreamSynchronize(d.stream));
        hybrid_settle(d, true);
        check(hipStreamSynchronize(d.stream));
        for (hipStream_t stream : {d.copy_stream, d.kv_stream, d.helper_stream, d.side_stream, d.send_stream, d.stage_stream, d.rows_stream, d.sum_stream})
            if (stream) check(hipStreamSynchronize(stream));
        if (d.transfers)
            for (hipStream_t stream : d.transfers->streams)
                if (stream) check(hipStreamSynchronize(stream));
        auto* counters = reinterpret_cast<volatile uint32_t*>(d.exchange + hybrid_sequence_slot);
        std::atomic_thread_fence(std::memory_order_acquire);
#if !defined(__HIPCC__)
        // CUDA's awaits live in device memory and restart at zero for each span.
        // Reset them only after every use of the interrupted pass has drained.
        check(hipMemsetAsync(hybrid_awaited(d), 0, sizeof(uint32_t), d.stream));
#endif
        check(hipMemsetAsync(d.flags + hybrid_await_device_failed, 0, sizeof(uint32_t), d.stream));
        check(hipStreamSynchronize(d.stream));
#if defined(__HIPCC__)
        counters[hybrid_published_slot] = counters[hybrid_awaited_slot];
#else
        counters[hybrid_published_slot] = 0;
#endif
        d.hybrid_sequence = counters[0];
        counters[hybrid_await_failed_slot] = 0;
        std::atomic_thread_fence(std::memory_order_release);
        last_error = "the GPU wait timed out; the interrupted pass was discarded";
    } catch (const std::exception& error) {
        last_error = error.what();
    }
    return -1;
}

// Error paths own every side they drain. Attempt the other streams/devices even if
// one fails; the first cleanup failure takes precedence over the initiating error.
std::string drain_drafting(Device& d, bool shared_head) {
    std::string failure;
    auto attempt = [&](auto&& work) {
        try { work(); }
        catch (const std::exception& error) { if (failure.empty()) failure = error.what(); }
        catch (...) { if (failure.empty()) failure = "unknown drafting drain failure"; }
    };
    Device* peer = shared_head ? d.link.peer : nullptr;
    const bool pair = peer && peer != &d && peer->link.peer == &d && d.link.counters && peer->link.counters
                   && d.link.flag && peer->link.flag;
    if (shared_head && !pair) failure = "drafting cleanup requires a mutual peer pair";
    Device* sides[2] = {&d, pair ? peer : nullptr};
    for (Device* side : sides) if (side) {
        attempt([&]() { check(side->head_timing_error); });
        attempt([&]() { head_on_device(side->ordinal, [&]() { flush_launches(*side); }); });
    }
    for (Device* side : sides) if (side) {
        attempt([&]() {
            head_on_device(side->ordinal, [&]() {
                attempt([&]() { check(hipStreamSynchronize(side->stream)); });
                attempt([&]() { hybrid_settle(*side, true); });
                attempt([&]() { check(hipStreamSynchronize(side->stream)); });
                for (hipStream_t stream : {side->copy_stream, side->kv_stream, side->helper_stream, side->side_stream,
                                          side->send_stream, side->stage_stream, side->rows_stream, side->sum_stream})
                    if (stream) attempt([&]() { check(hipStreamSynchronize(stream)); });
                if (side->transfers)
                    for (hipStream_t stream : side->transfers->streams)
                        if (stream) attempt([&]() { check(hipStreamSynchronize(stream)); });
            });
        });
    }
    // A partial send/receive must not leave the next head consuming an old message.
    // Both devices are quiescent and exclusively held before either link is reset.
    if (shared_head && pair && failure.empty()) {
        for (Device* side : sides) {
            attempt([&]() {
                head_on_device(side->ordinal, [&]() {
                    attempt([&]() { check(hipMemsetAsync(side->link.counters, 0, 8 * sizeof(uint32_t), side->stream)); });
                    if (side->link.direct)
                        attempt([&]() { check(hipMemsetAsync(side->link.flag, 0, (peer_partial_flag + 1) * sizeof(uint32_t), side->stream)); });
                    else
                        for (size_t slot : {size_t(0), peer_partial_flag}) host_store_release(side->link.flag + slot, 0);
                    attempt([&]() { check(hipStreamSynchronize(side->stream)); });
                });
            });
        }
    }
    if (failure.empty()) for (Device* side : sides) if (side) side->io_used = 0;
    return failure;
}

int drafting_failure(Device* active, bool shared_head, const std::exception& error) {
    const std::string original = error.what();
    const std::string cleanup_error = active ? drain_drafting(*active, shared_head) : std::string{};
    last_error = cleanup_error.empty() ? original : "Straydog drafting cleanup failed: " + cleanup_error;
    return -1;
}

// The attention rope table: forward[row, pair], then the inverse at the same stride, one allocation
// for the pass. Publishing consumes an arm from sd_attention_turns_arm.
struct AttentionTurnsView {
    double2* forward = nullptr;
    double2* inverse = nullptr;
    bool publish = false;
};

void attention_turns_free(Device& value) {
    if (!value.attention_turns) return;
    auto found = value.allocations.find(value.attention_turns);
    if (found == value.allocations.end()) throw std::runtime_error("the attention rope table is not an allocation");
    if (value.stream) check(hipStreamSynchronize(value.stream));
    check(hipFree(value.attention_turns));
    value.used -= found->second + allocation_tail;
    value.allocations.erase(found);
    value.attention_turns = nullptr;
    value.attention_turns_bytes = 0;
    value.attention_turns_rows = 0;
    value.attention_turns_pairs = 0;
    value.attention_turns_armed = 0;
    value.attention_turns_ready = false;
}

void attention_turns_reserve(Device& value, size_t rows, size_t pairs) {
    if (!rows || !pairs) return;
    if (pairs > 64) throw std::runtime_error("invalid Straydog attention rope");
    if (value.attention_turns && value.attention_turns_pairs == pairs && value.attention_turns_rows >= rows) return;
    if (value.op_recording) throw std::runtime_error("an attention rope table cannot be allocated while a graph is recorded");
    if (value.attention_turns && !value.graphs.empty())
        throw std::runtime_error("an attention rope table cannot grow after a graph was recorded");
    if (value.attention_turns) attention_turns_free(value);
    const size_t bytes = rows * pairs * sizeof(double2) * 2;
    value.attention_turns = static_cast<double2*>(allocate(value, bytes));
    value.attention_turns_bytes = bytes;
    value.attention_turns_rows = rows;
    value.attention_turns_pairs = pairs;
    value.attention_turns_armed = 0;
    value.attention_turns_ready = false;
}

AttentionTurnsView attention_turns_for_rope(Device& value, size_t rows, size_t pairs) {
    if (!value.attention_turns_armed) return {};
    const size_t armed = value.attention_turns_armed;
    value.attention_turns_armed = 0;
    if (armed != rows || !pairs || pairs != value.attention_turns_pairs || !value.attention_turns || value.attention_turns_rows < rows)
        return {};
    AttentionTurnsView view;
    view.forward = value.attention_turns;
    view.inverse = view.forward + value.attention_turns_rows * value.attention_turns_pairs;
    view.publish = true;
    return view;
}

void attention_turns_mark_ready(Device& value, size_t rows, size_t pairs) {
    value.attention_turns_ready = true;
    value.attention_turns_ready_rows = rows;
    value.attention_turns_ready_pairs = pairs;
}
} // namespace sdgpu
using namespace sdgpu;

// input null: the rows of layer `layer`'s workspace (the last span's), handed back in `rows`.
template<class M>
const float* head_source(Device& d,const float* input,uint64_t layer) {
    if (input) return nullptr;
    auto found=d.decoder.find(size_t(layer));
    if (found==d.decoder.end()) throw std::runtime_error("invalid Straydog output head rows");
    return verify_layout<M>(found->second.workspace).hidden;
}

// A function that throws keeps C++ linkage: outside this block, or in extern "C++" within it.
// MSVC (/EHsc) takes a C function for one that never throws, and drops the catch around its call.
// The Qwen entries below run the device's model's code (Device::qwen_model, sd_qwen_model): with_qwen_model hands them its sizes as M.
extern "C" {
int sd_ple(void* handle,void* const* pointers,const int* kinds,void* history,uint64_t steps,
            const float* embeddings,const float* hidden,float* output) {
    try {
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) { ple<decltype(m)>(d,pointers,kinds,history,size_t(steps),embeddings,hidden,output); });
        return 0;
    }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_decoder_layer(void* handle,uint64_t layer,uint64_t context,void* const* pointers,const int* kinds,
                      uint64_t count,void* const* states,void* workspace,void* moe) {
    try {
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            register_decoder_layer<decltype(m)>(d,size_t(layer),size_t(context),pointers,kinds,size_t(count),states,workspace,moe);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_decode_span(void* handle,uint64_t begin,uint64_t end,uint64_t position,const float* input,float* output) {
    try {
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) { decode_span<decltype(m)>(d,size_t(begin),size_t(end),size_t(position),input,output); });
        return 0;
    }
    catch (const HybridWaitTimeout&) { return recover_hybrid_wait(handle); }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Makes the stop flag count while this entry's span runs (and no longer).
struct AbortScope {
    Device& d;
    explicit AbortScope(Device& device) : d(device) { d.abortable=true; }
    ~AbortScope() { d.abortable=false; }
};
int sd_verify_span(void* handle,uint64_t begin,uint64_t end,uint64_t position,uint64_t steps,
                   const float* input,float* output) {
    try {
        Device& d=device(handle); d.span_drain_error=hipSuccess;
        AbortScope scope(d);
        with_qwen_model(d.qwen_model,[&](auto m) {
            verify_span<decltype(m)>(d,size_t(begin),size_t(end),size_t(position),size_t(steps),input,output);
        });
        return 0;
    }
    catch (const SpanAborted& e) {
        // The graphs launched ahead have ticked their exports by now (the unwinding drained the stream): the host's count follows them.
        Device& d=*static_cast<Device*>(handle);
        if (d.span_drain_error!=hipSuccess) { last_error=hipGetErrorString(d.span_drain_error); return -1; }
        const hipError_t drained=hipStreamSynchronize(d.stream);
        if (drained!=hipSuccess) { last_error=hipGetErrorString(drained); return -1; }
        if (d.exchange) d.hybrid_sequence=*reinterpret_cast<volatile uint32_t*>(d.exchange+hybrid_sequence_slot);
        last_error=e.what(); return -1;
    }
    catch (const HybridWaitTimeout&) { return recover_hybrid_wait(handle); }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_verify_reserve(void* handle) {
    try { Device& d=device(handle); with_qwen_model(d.qwen_model,[&](auto m) { verify_reserve(d); }); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_verify_commit(void* handle,uint64_t begin,uint64_t end,uint64_t kept) {
    try {
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) { verify_commit(d,size_t(begin),size_t(end),size_t(kept)); });
        return 0;
    }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// sd_verify_commit that replays the kept rows even where every row was kept (a pipelined pass given up behind the one committed).
int sd_verify_commit_forced(void* handle,uint64_t begin,uint64_t end,uint64_t kept) {
    try {
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) { verify_commit(d,size_t(begin),size_t(end),size_t(kept),true); });
        return 0;
    }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Pipelined verification, CUDA's partially resident layers (flags: bit 0 a second window of snapshots, made when the verification
// buffers are (sd_verify_reserve); bit 1 the expert slots left as they are, no swaps at the end of a span).
int sd_pipeline_setup(void* handle,uint64_t flags) {
    try {
        Device& d=device(handle);
#if defined(__HIPCC__)
        if (flags&1) throw std::runtime_error("pipelined verification is not available on this build");
#else
        d.pipelined=(flags&1)!=0;
#endif
        d.frozen_slots=(flags&2)!=0;
        d.pipelined_chain=(flags&4)!=0;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The expert slots held as they are (1: no swaps at the end of a span) or let swap again (0).
int sd_freeze_slots(void* handle,uint64_t frozen) {
    try { device(handle).frozen_slots=frozen!=0; return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The window of the pass about to run or be committed on this device (0 or 1).
int sd_set_window(void* handle,uint64_t window) {
    try { set_window(device(handle),size_t(window)); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Begin a front with a fresh generation for both of its verification spans.
int sd_verify_window_begin(void* handle,uint64_t window,uint64_t position,uint64_t rows,uint64_t* epoch) {
    try {
        Device& d=device(handle);
        if (!epoch) throw std::runtime_error("invalid verification front generation");
        if (!rows) {
            d.front_active=false; d.front_epoch[0]=d.front_epoch[1]=0; d.usage_epoch=0; *epoch=0;
            return 0;
        }
        if (!d.pipelined || rows>hybrid_rows || d.front_generation==UINT64_MAX)
            throw std::runtime_error("invalid verification front generation");
        set_window(d,size_t(window));
        d.front_active=true;
        d.front_epoch[d.window]=++d.front_generation;
        d.front_position[d.window]=size_t(position); d.front_rows[d.window]=size_t(rows);
        for (auto& entry:d.decoder) entry.second.verified=0;
        *epoch=d.front_epoch[d.window];
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// 0: recovered and the touched mask returned; 1: proof absent and the states untouched.
int sd_verify_window_restore(void* handle,uint64_t begin,uint64_t end,uint64_t epoch,uint64_t position,uint64_t rows,uint64_t* touched) {
    try {
        Device& d=device(handle);
        return with_qwen_model(d.qwen_model,[&](auto m) {
            return verify_window_restore<decltype(m)>(d,size_t(begin),size_t(end),epoch,size_t(position),size_t(rows),touched);
        });
    }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// restore 0: note what the layers' routes have observed so far (before a speculative pass); 1: put it back (the pass was given up).
int sd_hybrid_usage(void* handle,uint64_t restore) {
    try {
        Device& d=device(handle);
        if (!restore) {
            d.usage_epoch=d.front_epoch[d.window];
            d.usage_marks.clear();
            for (auto& item : d.resident) {
                ResidentMoe& plan=*item.second;
                if (!plan.hybrid) continue;
                d.usage_marks[&plan]={plan.usage,plan.usage_fast,plan.usage_slow,plan.usage_slow_weight,plan.usage_decoded,
                                      plan.routed_gpu,plan.routed_host,plan.host_read,plan.host_token};
            }
            d.mark_tokens=d.hybrid_tokens; d.mark_balanced=d.hybrid_verify_balanced; d.mark_position=d.hybrid_position;
            return 0;
        }
        for (auto& item : d.usage_marks) {
            ResidentMoe& plan=*item.first;
            plan.usage=item.second.usage; plan.usage_fast=item.second.usage_fast; plan.usage_slow=item.second.usage_slow;
            plan.usage_slow_weight=item.second.usage_slow_weight; plan.usage_decoded=item.second.usage_decoded;
            plan.routed_gpu=item.second.routed_gpu; plan.routed_host=item.second.routed_host;
            plan.host_read=item.second.host_read; plan.host_token=item.second.host_token;
        }
        d.hybrid_tokens=d.mark_tokens; d.hybrid_verify_balanced=d.mark_balanced; d.hybrid_position=d.mark_position;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The stop flag of this device's running span, with a reference of its own for the caller (null: none): raise it (sd_abort_flag_set, from
// another thread) and the span stops at its next layer, lower it and the next span runs. No device call; release the reference when done.
void* sd_abort_flag(void* handle) {
    if (!handle) return nullptr;
    AbortFlag* flag=static_cast<Device*>(handle)->abort_flag;
    abort_flag_retain(flag);
    return flag;
}
void sd_abort_flag_retain(void* flag) { if (flag) abort_flag_retain(static_cast<AbortFlag*>(flag)); }
void sd_abort_flag_release(void* flag) { abort_flag_release(static_cast<AbortFlag*>(flag)); }
void sd_abort_flag_set(void* flag,uint64_t raised) { if (flag) static_cast<AbortFlag*>(flag)->raised.store(raised!=0,std::memory_order_release); }
int sd_output_head(void* handle,void* const* pointers,const int* kinds,uint64_t steps,uint64_t vocabulary,
                   const float* input,int32_t* tokens,float* logits,float* confidence,uint64_t top,float* best,uint64_t layer,
                   float* rows) {
    try {
        if (!pointers || !kinds || top > head_top_max || (!input && !rows)) throw std::runtime_error("invalid Straydog output head");
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            output_head<M>(d,pointers,kinds,size_t(steps),size_t(vocabulary),input,tokens,logits,confidence,head_source<M>(d,input,layer),
                           unsigned(top),best,input ? nullptr : rows);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_output_head_z(void* handle,void* const* pointers,const int* kinds,uint64_t steps,uint64_t vocabulary,
                     const float* input,int32_t* tokens,uint64_t top,float* best,float inv_temp,float* z_out,
                     uint64_t layer,float* rows) {
    try {
        if (!pointers || !kinds || !top || top > head_top_max || !best || !z_out || (!input && !rows))
            throw std::runtime_error("invalid Straydog output head");
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            output_head<M>(d,pointers,kinds,size_t(steps),size_t(vocabulary),input,tokens,nullptr,nullptr,head_source<M>(d,input,layer),
                           unsigned(top),best,input ? nullptr : rows,0,false,nullptr,0,nullptr,inv_temp,z_out);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The head with rows [0, split) evaluated by the linked peer from its copy `peer_head`.
int sd_output_head_split(void* handle,void* const* pointers,const int* kinds,uint64_t steps,uint64_t vocabulary,
                         uint64_t split,void* peer_head,const float* input,int32_t* tokens,float* logits,
                         float* confidence,uint64_t top,float* best,uint64_t layer,float* rows,void* const* peer_hc) {
    try {
        if (!pointers || !kinds || top > head_top_max || (!input && !rows)) throw std::runtime_error("invalid Straydog output head");
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            // (a layer in parts: the other device's part of the layer holds the same rows, which its own HyperConnection mixes)
            const float* peer_rows=nullptr;
            if (peer_hc && !input && d.link.peer) {
                auto own=d.decoder.find(size_t(layer));
                auto other=d.link.peer->decoder.find(size_t(layer));
                if (own!=d.decoder.end() && other!=d.link.peer->decoder.end() && own->second.parts==2 && other->second.parts==2 &&
                    own->second.verified==steps && other->second.verified==steps)
                    peer_rows=verify_layout<M>(other->second.workspace).hidden;
            }
            output_head_split<M>(d,pointers,kinds,size_t(steps),size_t(vocabulary),size_t(split),peer_head,input,
                                 tokens,logits,confidence,head_source<M>(d,input,layer),unsigned(top),best,input ? nullptr : rows,
                                 HeadRows{},false,peer_rows ? peer_hc : nullptr,peer_rows);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_output_head_split_z(void* handle,void* const* pointers,const int* kinds,uint64_t steps,uint64_t vocabulary,
                           uint64_t split,void* peer_head,const float* input,int32_t* tokens,
                           uint64_t top,float* best,float inv_temp,float* z_out,uint64_t layer,float* rows,void* const* peer_hc) {
    try {
        if (!pointers || !kinds || !top || top > head_top_max || !best || !z_out || (!input && !rows))
            throw std::runtime_error("invalid Straydog output head");
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            const float* peer_rows=nullptr;
            if (peer_hc && !input && d.link.peer) {
                auto own=d.decoder.find(size_t(layer));
                auto other=d.link.peer->decoder.find(size_t(layer));
                if (own!=d.decoder.end() && other!=d.link.peer->decoder.end() && own->second.parts==2 && other->second.parts==2 &&
                    own->second.verified==steps && other->second.verified==steps)
                    peer_rows=verify_layout<M>(other->second.workspace).hidden;
            }
            output_head_split<M>(d,pointers,kinds,size_t(steps),size_t(vocabulary),size_t(split),peer_head,input,
                                 tokens,nullptr,nullptr,head_source<M>(d,input,layer),unsigned(top),best,input ? nullptr : rows,
                                 HeadRows{},false,peer_rows ? peer_hc : nullptr,peer_rows,inv_temp,z_out);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// One decode row's head (verify_span.hpp: decode_head): the four head operands, the row of 4 x hidden, the vocabulary's logits.
int sd_decode_head(void* handle,void* const* pointers,const int* kinds,uint64_t vocabulary,const float* input,float* logits) {
    try {
        if (!pointers || !kinds) throw std::runtime_error("invalid Straydog decode head");
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) { decode_head<decltype(m)>(d,pointers,kinds,size_t(vocabulary),input,logits); });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_mtp_prologue(void* handle,void* const* pointers,const int* kinds,uint64_t steps,
                    const float* embeddings,const float* hidden,float* output) {
    try {
        if (!pointers || !kinds) throw std::runtime_error("invalid MTP prologue");
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) { mtp_prologue(d,pointers,kinds,size_t(steps),embeddings,hidden,output); });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The MTP layer's prologue over `steps` rows (as sd_mtp_prologue), then the layer `layer` on its rows (as sd_prefill_span with no
// input and no rows out): the prologue's rows go into the layer's workspace on the device, not to the host and back.
int sd_mtp_prologue_span(void* handle,void* const* pointers,const int* kinds,uint64_t steps,const float* embeddings,
                         const float* hidden,uint64_t layer,uint64_t position) {
    try {
        if (!pointers || !kinds || !embeddings || !hidden) throw std::runtime_error("invalid MTP prologue");
        Device& d=device(handle);
        const auto found=d.decoder.find(size_t(layer));
        if (found==d.decoder.end() || steps<2 || steps>found->second.capacity) throw std::runtime_error("invalid MTP prologue span");
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            constexpr size_t H=M::hidden, S=4*M::hidden;
            mtp_prologue_check<M>(d,pointers,kinds,size_t(steps));
            upload(d,mtp_prologue_embeddings(d),embeddings,size_t(steps)*H*4);
            upload(d,mtp_prologue_hidden<M>(d,size_t(steps)),hidden,size_t(steps)*S*4);
            mtp_prologue_device<M>(d,pointers,kinds,size_t(steps));
            check(hipMemcpyAsync(found->second.workspace,mtp_prologue_hidden<M>(d,size_t(steps)),size_t(steps)*S*4,
                                 hipMemcpyDeviceToDevice,d.stream));
            prefill_span<M>(d,size_t(layer),size_t(layer)+1,size_t(position),size_t(steps),nullptr,nullptr,0);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Layers [begin, end) queued with nothing waited for: their rows stay in the workspace for sd_ple_front.
// input null: the rows are in the span's workspace already (the layers before it, or sd_prefill_handoff, left them there).
int sd_verify_queue(void* handle,uint64_t begin,uint64_t end,uint64_t position,uint64_t steps,const float* input) {
    try {
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            // A partially resident first layer: its hybrid handshake runs here and ends in a wait; the rows stay in the workspace.
            auto first=d.decoder.find(size_t(begin));
            if (begin<end && first!=d.decoder.end() && d.resident.find(first->second.moe)->second->hybrid) {
                hybrid_verify_span<M>(d,size_t(begin),size_t(end),size_t(position),size_t(steps),input,nullptr,
                                      input ? nullptr : verify_layout<M>(first->second.workspace).hidden);
                return;
            }
            bool parts=false;
            verify_span_queue<M>(d,size_t(begin),size_t(end),size_t(position),size_t(steps),input,nullptr,parts);
        });
        return 0;
    } catch (const HybridWaitTimeout&) { return recover_hybrid_wait(handle); }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_ple_front(void* handle,void* const* pointers,const int* kinds,void* history,void* snapshot,void* kept,uint64_t layer,
                 uint64_t steps,const float* embeddings,float* first,float* hidden) {
    try {
        if (!pointers || !kinds || !embeddings) throw std::runtime_error("invalid PLE rows");
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            ple_front(d,pointers,kinds,history,snapshot,kept,size_t(layer),size_t(steps),embeddings,first,hidden);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_ple_replay(void* handle,void* const* pointers,const int* kinds,void* history,void* snapshot,void* kept,uint64_t steps,
                  const float* embeddings) {
    try {
        Device& d=device(handle);
        const size_t vmax = qwen_verify_max;
        if (!pointers || !kinds || !embeddings || !steps || steps > vmax) throw std::runtime_error("invalid PLE replay");
        with_qwen_model(d.qwen_model,[&](auto m) { ple_replay(d,pointers,kinds,history,snapshot,kept,size_t(steps),embeddings); });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}

int sd_qwen_register_slot(void* handle, uint64_t slot, uint64_t layer, void* s0, void* s1, void* s2, void* snapshot) {
    try {
        Device& d = device(handle);
        auto found = d.decoder.find(size_t(layer));
        if (found == d.decoder.end()) throw std::runtime_error("unknown Straydog decoder layer for VRAM slot");
        DecoderLayer& plan = found->second;
        if (plan.slot_states.empty()) {
            DecoderSlotState s0_state{};
            for (int i = 0; i < 3; ++i) s0_state.states[i] = plan.states[i];
            s0_state.snapshot = plan.snapshot;
            s0_state.paged_slot = 0;
            plan.slot_states.push_back(s0_state);
        }
        if (size_t(slot) >= plan.slot_states.size()) plan.slot_states.resize(size_t(slot) + 1);
        DecoderSlotState st{};
        st.states[0] = s0;
        st.states[1] = s1;
        st.states[2] = s2;
        st.snapshot = static_cast<float*>(snapshot);
        st.paged_slot = size_t(slot);
        plan.slot_states[size_t(slot)] = st;
        d.e2_static_dirty = true;
        clear_e2_graphs(d);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_qwen_register_ple_slot(void* handle, uint64_t slot, void* history, void* snapshot) {
    try {
        Device& d = device(handle);
        if (size_t(slot) >= d.ple_slots.size()) d.ple_slots.resize(size_t(slot) + 1);
        d.ple_slots[size_t(slot)] = {history, snapshot};
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_qwen_register_dflash2_slot(void* handle, uint64_t slot, void* k_ring, void* v_ring) {
    try {
        Device& d = device(handle);
        if (!d.dflash2) throw std::runtime_error("DFlash2 is not initialized on this device");
        if (d.dflash2_slots.empty()) {
            d.dflash2_slots.push_back({d.dflash2->k_ring, d.dflash2->v_ring, d.dflash2->ring_begin, d.dflash2->ring_end});
        }
        if (size_t(slot) >= d.dflash2_slots.size()) d.dflash2_slots.resize(size_t(slot) + 1);
        d.dflash2_slots[size_t(slot)] = {static_cast<__half*>(k_ring), static_cast<__half*>(v_ring), 0, 0};
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_qwen_select_slot(void* handle, uint64_t slot) {
    try {
        Device& d = device(handle);
        const size_t target = size_t(slot);
        for (auto& entry : d.decoder) {
            DecoderLayer& plan = entry.second;
            if (plan.slot_states.empty()) continue;
            if (target >= plan.slot_states.size()) throw std::runtime_error("invalid Straydog VRAM slot");
            const DecoderSlotState& next = plan.slot_states[target];
            for (int i = 0; i < 3; ++i) {
                void* old_ptr = plan.states[i];
                void* new_ptr = next.states[i];
                if (old_ptr != new_ptr) {
                    if (old_ptr) {
                        for (void*& dep : plan.dependencies) {
                            if (dep == old_ptr) dep = new_ptr;
                        }
                    }
                    plan.states[i] = new_ptr;
                }
            }
            plan.snapshot = next.snapshot;
            plan.active_paged_slot = next.paged_slot;
            if (d.paged_kv.active && !decoder_linear(d, plan.index) && plan.dependencies.size() >= 2) {
                const size_t n = plan.dependencies.size();
                plan.dependencies[n - 2] = d.paged_kv.page_table_dev + next.paged_slot * size_t(d.paged_kv.max_pages_per_slot);
                plan.dependencies[n - 1] = d.paged_kv.history_dev
                    + (next.paged_slot * size_t(d.paged_kv.qsa_layers) + size_t(plan.paged_qsa_layer)) * size_t(paged_kv_history_rows * 128u);
            }
        }
        if (d.paged_kv.active) {
            if (target >= d.paged_kv.max_slots) throw std::runtime_error("invalid Straydog Paged KV slot");
            d.paged_kv.active_slot = target;
        }
        if (d.dflash2 && !d.dflash2_slots.empty()) {
            if (target >= d.dflash2_slots.size()) throw std::runtime_error("invalid Straydog DFlash2 VRAM slot");
            if (d.active_vram_slot < d.dflash2_slots.size()) {
                d.dflash2_slots[d.active_vram_slot].ring_begin = d.dflash2->ring_begin;
                d.dflash2_slots[d.active_vram_slot].ring_end = d.dflash2->ring_end;
            }
            const auto& ds = d.dflash2_slots[target];
            d.dflash2->k_ring = ds.k_ring;
            d.dflash2->v_ring = ds.v_ring;
            d.dflash2->ring_begin = ds.ring_begin;
            d.dflash2->ring_end = ds.ring_end;
        }
        d.active_vram_slot = target;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_qwen_reset_dflash2_slot(void* handle, uint64_t slot) {
    try {
        Device& d = device(handle);
        const size_t idx = size_t(slot);
        if (idx < d.dflash2_slots.size()) {
            d.dflash2_slots[idx].ring_begin = 0;
            d.dflash2_slots[idx].ring_end = 0;
        }
        if (d.dflash2 && idx == d.active_vram_slot) {
            d.dflash2->ring_begin = 0;
            d.dflash2->ring_end = 0;
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_qwen_clear_vram_slots(void* handle) {
    try {
        Device& d = device(handle);
        if (d.active_vram_slot != 0) {
            (void)sd_qwen_select_slot(handle, 0);
        }
        for (auto& entry : d.decoder) {
            entry.second.slot_states.clear();
            entry.second.active_paged_slot = 0;
            if (d.paged_kv.active && !decoder_linear(d, entry.second.index) && entry.second.dependencies.size() >= 2) {
                const size_t n = entry.second.dependencies.size();
                entry.second.dependencies[n - 2] = d.paged_kv.page_table_dev;
                entry.second.dependencies[n - 1] = d.paged_kv.history_dev
                    + size_t(entry.second.paged_qsa_layer) * size_t(paged_kv_history_rows * 128u);
            }
        }
        if (d.paged_kv.active) d.paged_kv.active_slot = 0;
        d.ple_slots.clear();
        d.dflash2_slots.clear();
        d.active_vram_slot = 0;
        d.batch_pending_mask = 0;
        d.batch_pending_slots.clear();
        d.batch_graph_seen.clear();
        d.batch_graph_registered.clear();
        d.gdn_batch_replays.clear();
        d.e2_static_dirty = true;
        clear_e2_graphs(d);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_verify_batch_queue(void* handle, uint64_t begin, uint64_t end, const sd_batch_slot* slots, uint64_t num_slots,
                          const float* input) {
    try {
        Device& d = device(handle);
        with_qwen_model(d.qwen_model, [&](auto m) {
            verify_batch_queue<decltype(m)>(d, size_t(begin), size_t(end), slots, size_t(num_slots), input);
        });
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ple_front_batch(void* handle, void* const* pointers, const int* kinds, const sd_batch_slot* slots, uint64_t num_slots,
                       void* kept, uint64_t layer, const float* embeddings) {
    try {
        Device& d = device(handle);
        ple_front_batch(d, pointers, kinds, slots, size_t(num_slots), kept, size_t(layer), embeddings);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_ple_replay_batch(void* handle, void* const* pointers, const int* kinds, uint64_t slot, uint64_t row_off,
                        uint64_t kept_rows, void* kept, const float* embeddings) {
    try {
        Device& d = device(handle);
        ple_replay_batch(d, pointers, kinds, size_t(slot), size_t(row_off), size_t(kept_rows), kept, embeddings);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_verify_batch_commit(void* handle, uint64_t begin, uint64_t end, uint64_t slot, uint64_t row_off,
                           uint64_t rows_fed, uint64_t kept) {
    try {
        Device& d = device(handle);
        verify_batch_commit(d, size_t(begin), size_t(end), size_t(slot), size_t(row_off), size_t(rows_fed), size_t(kept));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_verify_batch_commit_many(void* handle, uint64_t begin, uint64_t end, const sd_verify_commit_slot* slots,
                                uint64_t num_slots) {
    try {
        Device& d = device(handle);
        verify_batch_commit_many(d, size_t(begin), size_t(end), slots, size_t(num_slots));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_verify_batch_abort(void* handle, uint64_t begin, uint64_t end, uint64_t slot) {
    try {
        Device& d = device(handle);
        verify_batch_abort(d, size_t(begin), size_t(end), size_t(slot));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
__global__ void draft_gather_rows(const uint8_t* head, size_t row_bytes, const int32_t* tokens, uint8_t* rows) {
    const uint8_t* from = head + size_t(tokens[blockIdx.x]) * row_bytes;
    uint8_t* to = rows + size_t(blockIdx.x) * row_bytes;
    for (size_t i = threadIdx.x; i < row_bytes; i += blockDim.x) to[i] = from[i];
}
// Inverse-repack gather of individual rows from a 16-row SoA Q8_0 head into native row-major Q8_0 rows.
__global__ void draft_gather_rows_q8_soa(const uint8_t* __restrict__ head, size_t cols, const int32_t* __restrict__ tokens,
                                         uint8_t* __restrict__ rows) {
    const size_t units = cols / 64;
    const size_t row_bytes = units * 68;
    const size_t tok = size_t(tokens[blockIdx.x]);
    const size_t tile = tok / Q8_SOA_TILE_ROWS;
    const size_t r = tok % Q8_SOA_TILE_ROWS;
    uint8_t* dst_row = rows + size_t(blockIdx.x) * row_bytes;
    for (size_t u = threadIdx.x; u < units; u += blockDim.x) {
        const uint8_t* utb = head + (tile * units + u) * Q8_SOA_UNIT_BYTES;
        const uint32_t dp = *reinterpret_cast<const uint32_t*>(utb + r * 4);
        uint8_t* b0 = dst_row + u * 68;
        uint8_t* b1 = b0 + 34;
        const uint16_t d0 = uint16_t(dp & 0xffffu);
        const uint16_t d1 = uint16_t(dp >> 16);
        *reinterpret_cast<uint16_t*>(b0) = d0;
        *reinterpret_cast<uint16_t*>(b1) = d1;
        const uint4 q0_lo = *reinterpret_cast<const uint4*>(utb + 64 + r * 16);
        const uint4 q0_hi = *reinterpret_cast<const uint4*>(utb + 576 + r * 16);
        const uint4 q1_lo = *reinterpret_cast<const uint4*>(utb + 64 + (16 + r) * 16);
        const uint4 q1_hi = *reinterpret_cast<const uint4*>(utb + 576 + (16 + r) * 16);
        const auto store16 = [](uint8_t* dst, uint4 v) {
            uint16_t* p = reinterpret_cast<uint16_t*>(dst);
            p[0] = uint16_t(v.x); p[1] = uint16_t(v.x >> 16);
            p[2] = uint16_t(v.y); p[3] = uint16_t(v.y >> 16);
            p[4] = uint16_t(v.z); p[5] = uint16_t(v.z >> 16);
            p[6] = uint16_t(v.w); p[7] = uint16_t(v.w >> 16);
        };
        store16(b0 + 2, q0_lo);
        store16(b0 + 18, q0_hi);
        store16(b1 + 2, q1_lo);
        store16(b1 + 18, q1_hi);
    }
}

// Gather native row-major Q6_K rows (210B per 256-col super-block) from a Marlin-K16 16-row SoA head
// into `dst` (inverse of kquant_repack_marlin_k16_kernel<14>, 0-ULP bit-exact).
__global__ void draft_gather_rows_q6k_k16_soa(const uint8_t* __restrict__ head, size_t cols,
                                              const int32_t* __restrict__ tokens, uint8_t* __restrict__ dst) {
    const size_t i = size_t(blockIdx.x);
    const size_t row = size_t(tokens[i]);
    const size_t units = cols / 256u;
    const size_t tile = row / K16_TILE_ROWS;
    const unsigned r = unsigned(row % K16_TILE_ROWS);
    const size_t row_bytes = units * 210u;
    auto store16_u32 = [](uint8_t* p, uint32_t w) {
        uint16_t* h = reinterpret_cast<uint16_t*>(p);
        h[0] = uint16_t(w);
        h[1] = uint16_t(w >> 16);
    };
    auto unpack_slice32 = [&](const uint8_t* slice512, uint8_t* dst32) {
        const uint4 a = *reinterpret_cast<const uint4*>(slice512 + size_t(r) * 16u);
        const uint4 b = *reinterpret_cast<const uint4*>(slice512 + size_t(16u + r) * 16u);
        store16_u32(dst32 + 0u, a.x);
        store16_u32(dst32 + 4u, a.z);
        store16_u32(dst32 + 8u, b.x);
        store16_u32(dst32 + 12u, b.z);
        store16_u32(dst32 + 16u, a.y);
        store16_u32(dst32 + 20u, a.w);
        store16_u32(dst32 + 24u, b.y);
        store16_u32(dst32 + 28u, b.w);
    };
    for (size_t u = threadIdx.x; u < units; u += blockDim.x) {
        const uint8_t* tb = head + (tile * units + u) * Q6K_K16_UNIT_BYTES;
        uint8_t* sb = dst + i * row_bytes + u * 210u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) unpack_slice32(tb + size_t(s) * 512u, sb + size_t(s) * 32u);
        #pragma unroll
        for (int h = 0; h < 2; ++h) unpack_slice32(tb + 2048u + size_t(h) * 512u, sb + 128u + size_t(h) * 32u);
        const uint2 sc0 = *reinterpret_cast<const uint2*>(tb + 3072u + size_t(r) * 8u);
        const uint2 sc1 = *reinterpret_cast<const uint2*>(tb + 3072u + size_t(16u + r) * 8u);
        store16_u32(sb + 192u, sc0.x);
        store16_u32(sb + 196u, sc0.y);
        store16_u32(sb + 200u, sc1.x);
        store16_u32(sb + 204u, sc1.y);
        *reinterpret_cast<uint16_t*>(sb + 208u) = *reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(r) * 2u);
    }
}
// A draft's vocabulary (draft_step with the head split, docs/DESIGN.md §8): the head's rows [0, rows) (of the model's hidden width) and
// those of `count` more tokens (each at least `rows`), after the ones before unless `reset`. Its space (draft_vocabulary_capacity rows) is
// taken by the first call. rows 0: drafts read the whole head.
#if defined(__HIPCC__)
constexpr size_t draft_vocabulary_capacity = 16384;
#else
constexpr size_t draft_vocabulary_capacity = 24576;
#endif
int sd_draft_vocabulary(void* handle, void* head, int kind, uint64_t vocabulary, uint64_t rows, const int32_t* tokens,
                        uint64_t count, int reset) {
    try {
        Device& d = device(handle);
        const size_t hidden = with_qwen_model(d.qwen_model, [](auto m) { return decltype(m)::hidden; });
        const size_t row_bytes = matrix_row_bytes(kind, hidden);
        auto found = d.allocations.find(head);
        if (found == d.allocations.end() || found->second != vocabulary * row_bytes || rows > vocabulary || (count && !tokens) ||
            (d.draft_extras && d.draft_extra_row_bytes != row_bytes))
            throw std::runtime_error("invalid Straydog draft vocabulary");
        // Validate SoA compatibility BEFORE mutating d.draft_rows / d.draft_extra_count or allocating extras.
        const auto* head_bytes = static_cast<const uint8_t*>(head);
        const bool head_q8_soa = (kind == 8 && q8_ptr_in_soa(d, head_bytes));
        const bool head_q6k_k16 = (kind == 14 && kquant_k16_ptr_in_soa(d, 14, head_bytes));
        if (head_q8_soa) {
            if (!q8_is_soa_range(d, head_bytes, size_t(vocabulary), hidden)) {
                throw std::runtime_error("Q8_0 SoA draft vocabulary head requires exact SoA range");
            }
        } else if (head_q6k_k16) {
            if (!kquant_k16_is_soa_range(d, 14, head_bytes, size_t(vocabulary), hidden)) {
                throw std::runtime_error("Q6_K Marlin-K16 SoA draft vocabulary head requires exact SoA range");
            }
        } else if (dense_ptr_in_any_k16_soa(d, head_bytes)) {
            throw std::runtime_error("Marlin-K16 SoA draft vocabulary head gather only supports Q6_K");
        } else if (q8_ptr_in_soa(d, head_bytes) || q4k_ptr_in_soa(d, head_bytes)) {
            throw std::runtime_error("SoA draft vocabulary head format mismatch");
        }
        for (uint64_t i = 0; i < count; ++i)
            if (uint64_t(tokens[i]) < rows || uint64_t(tokens[i]) >= vocabulary) throw std::runtime_error("invalid Straydog draft token");
        const size_t base_count = reset ? 0 : d.draft_extra_count;
        const size_t cap = d.draft_extras ? d.draft_extra_capacity : (rows ? draft_vocabulary_capacity : 0);
        if (count && (!rows || base_count + count > cap))
            throw std::runtime_error("the Straydog draft vocabulary is full");
        bool fresh_alloc = false;
        if (rows && !d.draft_extras) {
            const size_t bytes = draft_vocabulary_capacity * (row_bytes + 4);
            if (bytes > budget_available(d)) throw std::runtime_error("the Straydog draft vocabulary exceeds the VRAM budget");
            uint8_t* tmp_extras = nullptr;
            int32_t* tmp_tokens = nullptr;
            try {
                check(hipMalloc(reinterpret_cast<void**>(&tmp_extras), draft_vocabulary_capacity * row_bytes));
                check(hipMalloc(reinterpret_cast<void**>(&tmp_tokens), draft_vocabulary_capacity * 4));
                check(hipMemset(tmp_extras, 0, draft_vocabulary_capacity * row_bytes));
                check(hipMemset(tmp_tokens, 0xff, draft_vocabulary_capacity * 4));
            } catch (...) {
                if (tmp_tokens) cleanup(hipFree(tmp_tokens));
                if (tmp_extras) cleanup(hipFree(tmp_extras));
                throw;
            }
            d.draft_extras = tmp_extras;
            d.draft_extra_tokens = tmp_tokens;
            d.used += bytes;
            d.draft_extra_capacity = draft_vocabulary_capacity; d.draft_extra_row_bytes = row_bytes;
            fresh_alloc = true;
        }
        // Commit state only after validation and allocation succeed so budget OOM leaves `d.draft_rows` intact.
        d.draft_rows = size_t(rows);
        d.draft_extra_count = base_count;
        if (reset && d.draft_extra_tokens && !fresh_alloc) {
            check(hipMemsetAsync(d.draft_extra_tokens, 0xff, d.draft_extra_capacity * 4, d.stream));
        }
        if (!count) return 0;
        upload(d, d.draft_extra_tokens + d.draft_extra_count, tokens, size_t(count) * 4);
        if (head_q8_soa) {
            draft_gather_rows_q8_soa<<<unsigned(count), 64, 0, d.stream>>>(
                head_bytes, hidden, d.draft_extra_tokens + d.draft_extra_count,
                d.draft_extras + d.draft_extra_count * row_bytes);
        } else if (head_q6k_k16) {
            draft_gather_rows_q6k_k16_soa<<<unsigned(count), 64, 0, d.stream>>>(
                head_bytes, hidden, d.draft_extra_tokens + d.draft_extra_count,
                d.draft_extras + d.draft_extra_count * row_bytes);
        } else {
            draft_gather_rows<<<unsigned(count), 256, 0, d.stream>>>(head_bytes, row_bytes,
                                                                      d.draft_extra_tokens + d.draft_extra_count,
                                                                      d.draft_extras + d.draft_extra_count * row_bytes);
        }
        check(hipGetLastError());
        d.draft_extra_count += size_t(count);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// One drafting step (see draft_step): `head` null stops after the MTP layer, `split` 0 evaluates the whole head here.
int sd_draft_step(void* handle,void* const* mtp,const int* mtp_kinds,uint64_t layer,uint64_t position,uint64_t steps,
                  const float* embeddings,const float* hidden,uint64_t previous,void* const* head,const int* head_kinds,
                  uint64_t vocabulary,uint64_t split,void* peer_head,int32_t* token,float* confidence,uint64_t top,float* best) {
    Device* active = nullptr;
    try {
        Device& d = device(handle); active = &d;
        if (!mtp || !mtp_kinds) throw std::runtime_error("invalid drafting step");
        with_qwen_model(d.qwen_model,[&](auto m) {
            draft_step(d,mtp,mtp_kinds,size_t(layer),size_t(position),size_t(steps),embeddings,hidden,
                                    size_t(previous),head,head_kinds,size_t(vocabulary),size_t(split),peer_head,token,confidence,unsigned(top),best);
        });
        return 0;
    } catch (const HybridWaitTimeout&) { return recover_hybrid_wait(handle); }
    catch (const std::exception& e) { return drafting_failure(active, split != 0, e); }
}
// Rows [first, first + count) of the rows `layer`'s last drafting step left in its workspace, to the host (the drafter's own hidden states, 4 x hidden
// floats a row); the range must lie within the rows that step wrote (the layer's `verified` count).
int sd_draft_rows(void* handle,uint64_t layer,uint64_t first,uint64_t count,float* out) {
    try {
        Device& d=device(handle);
        auto found=d.decoder.find(size_t(layer));
        const size_t vmax = qwen_verify_max;
        // (only rows the layer's last step wrote: `verified` is that step's row count)
        if (!out || found==d.decoder.end() || !count || first>vmax || count>vmax-first || first+count>found->second.verified)
            throw std::runtime_error("invalid drafting rows");
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            constexpr size_t S=4*M::hidden;
            download(d,out,verify_layout<M>(found->second.workspace).hidden+size_t(first)*S,size_t(count)*S*4);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_draft_queue(void* handle,void* const* mtp,const int* mtp_kinds,uint64_t layer,uint64_t position,uint64_t steps,
                   const float* embeddings,const float* hidden,uint64_t previous) {
    Device* active = nullptr;
    try {
        Device& d = device(handle); active = &d;
        if (!mtp || !mtp_kinds) throw std::runtime_error("invalid drafting step");
        bool parts=false;
        with_qwen_model(d.qwen_model,[&](auto m) {
            draft_queue<decltype(m)>(d,mtp,mtp_kinds,size_t(layer),size_t(position),size_t(steps),embeddings,hidden,size_t(previous),parts);
        });
        if (parts) throw std::runtime_error("a queued drafting step needs a layer in parts");
        return 0;
    } catch (const HybridWaitTimeout&) { return recover_hybrid_wait(handle); }
    catch (const std::exception& e) { return drafting_failure(active, false, e); }
}
int sd_draft_drain(void* handle) {
    try {
        const std::string failure = drain_drafting(device(handle), false);
        if (!failure.empty()) throw std::runtime_error("Straydog drafting cleanup failed: " + failure);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_draft_head(void* handle,void* const* head,const int* head_kinds,uint64_t layer,uint64_t row,uint64_t vocabulary,
                  uint64_t split,void* peer_head,int32_t* token,float* confidence,uint64_t top,float* best,void* const* peer_hc) {
    Device* active = nullptr;
    try {
        Device& d=device(handle); active = &d;
        auto found=d.decoder.find(size_t(layer));
        const size_t vmax = qwen_verify_max;
        if (found==d.decoder.end() || row>=vmax || found->second.verified<=row)
            throw std::runtime_error("invalid drafting head row");
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            // (a layer in parts: the other device's part of the layer holds the same rows, which its own HyperConnection mixes)
            const float* peer_last=nullptr;
            if (peer_hc && split && d.link.peer) {
                auto other=d.link.peer->decoder.find(size_t(layer));
                if (other!=d.link.peer->decoder.end() && other->second.parts==2 && found->second.parts==2 && other->second.verified==found->second.verified)
                    peer_last=verify_layout<M>(other->second.workspace).hidden+size_t(row)*4*M::hidden;
            }
            draft_head(d,head,head_kinds,size_t(vocabulary),size_t(split),peer_head,
                          verify_layout<M>(found->second.workspace).hidden+size_t(row)*4*M::hidden,false,token,confidence,unsigned(top),best,
                          peer_hc,peer_last);
        });
        return 0;
    } catch (const std::exception& e) { return drafting_failure(active, split != 0, e); }
}
// A deferred prompt's MTP pairs stay on the MTP layer's device (sd_mtp_keep, sd_mtp_embed,
// sd_mtp_prompt_kept): nothing waits on the host between the prompt's batches.
float* mtp_allocation(Device& d,void* base,size_t floats) {
    auto found=d.allocations.find(base);
    if (!base || found==d.allocations.end() || found->second<floats*4) throw std::runtime_error("invalid MTP prompt buffer");
    return static_cast<float*>(base);
}
// Row 0 of `rows` becomes the pair row before the batch: row `previous` of the last batch kept
// there (0: none), or `host` when given; rows 1..steps receive the batch's rows from the
// workspace of `layer`.
int sd_mtp_keep(void* handle,uint64_t layer,uint64_t steps,void* rows,uint64_t previous,const float* host) {
    try {
        Device& d=device(handle);
        auto found=d.decoder.find(size_t(layer));
        if (found==d.decoder.end() || !steps || steps>found->second.capacity) throw std::runtime_error("invalid MTP rows");
        // (a row: the four streams of the model's hidden values)
        const size_t S=with_qwen_model(d.qwen_model,[](auto m) { return 4*decltype(m)::hidden; });
        float* kept=mtp_allocation(d,rows,(std::max(size_t(steps),size_t(previous))+1)*S);
        if (host) upload(d,kept,host,S*4);
        else if (previous)
            check(hipMemcpyAsync(kept,kept+size_t(previous)*S,S*4,hipMemcpyDeviceToDevice,d.stream));
        check(hipMemcpyAsync(kept+S,found->second.workspace,size_t(steps)*S*4,hipMemcpyDeviceToDevice,d.stream));
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The buffers sd_row_staging_prefetch pinned become the three stagings' (each given its two, at the size they were pinned at), where nothing was
// staged yet; freed where a staging has buffers already.
void adopt_staging_prefetch(Device& d) {
    if (!d.staging_prefetch.joinable()) return;
    d.staging_prefetch.join();
    RowStaging* stagings[3] = {&d.mtp_rows, &d.prefill_rows, &d.ple_rows};
    for (int k = 0; k < 3; ++k) {
        RowStaging& staging = *stagings[k];
        float** ready = d.staging_ready[k];
        const bool free_to_take = d.staging_ready_floats && ready[0] && ready[1] && !staging.floats && !staging.host[0] && !staging.host[1];
        for (int i = 0; i < 2; ++i) {
            if (free_to_take) {
                if (!staging.staged[i]) check(hipEventCreateWithFlags(&staging.staged[i], hipEventDisableTiming));
                staging.host[i] = ready[i];
            } else if (ready[i]) cleanup(hipHostFree(ready[i]));
            ready[i] = nullptr;
        }
        if (free_to_take) staging.floats = d.staging_ready_floats;
    }
}
// `count` embedding rows into `target`, staged without waiting for the device's stream.
// `floats` rows from the host into `device` on the stream, through one of `staging`'s two page-locked buffers: the host waits only
// for that buffer's copy before (two batches back), never for the stream. Pinned at the size first asked, grown when asked more;
// a machine short of memory copies straight from the caller's memory, which the driver stages.
void stage_rows(Device& d, RowStaging& staging, float* device, const float* host, size_t floats) {
    adopt_staging_prefetch(d);
    if (floats > staging.floats && (!staging.refused || floats < staging.refused)) {
        for (int i = 0; i < 2; ++i) {
            if (!staging.staged[i]) check(hipEventCreateWithFlags(&staging.staged[i], hipEventDisableTiming));
            check(hipEventSynchronize(staging.staged[i]));
            if (staging.host[i]) { check(hipHostFree(staging.host[i])); staging.host[i] = nullptr; }
        }
        staging.floats = 0;
        bool pinned = true;
        for (int i = 0; i < 2 && pinned; ++i)
            pinned = host_allocate(reinterpret_cast<void**>(&staging.host[i]), floats * 4, hipHostMallocDefault) == hipSuccess;
        if (pinned) staging.floats = floats;
        else {
            (void)hipGetLastError();
            for (int i = 0; i < 2; ++i) if (staging.host[i]) { cleanup(hipHostFree(staging.host[i])); staging.host[i] = nullptr; }
            staging.refused = floats;
        }
    }
    if (floats > staging.floats) {
        check(hipMemcpyAsync(device, host, floats * 4, hipMemcpyHostToDevice, d.stream));
        return;
    }
    const unsigned slot = staging.turn++ % 2;
    check(hipEventSynchronize(staging.staged[slot]));
    StagingCopier::instance().copy(reinterpret_cast<uint8_t*>(staging.host[slot]), reinterpret_cast<const uint8_t*>(host), floats * 4);
    check(hipMemcpyAsync(device, staging.host[slot], floats * 4, hipMemcpyHostToDevice, d.stream));
    check(hipEventRecord(staging.staged[slot], d.stream));
}
int sd_mtp_embed(void* handle,const float* embeddings,uint64_t count,void* target) {
    try {
        Device& d=device(handle);
        if (!embeddings || !count) throw std::runtime_error("invalid MTP embeddings");
        const size_t H=with_qwen_model(d.qwen_model,[](auto m) { return decltype(m)::hidden; });
        float* device_rows=mtp_allocation(d,target,size_t(count)*H);
        stage_rows(d,d.mtp_rows,device_rows,embeddings,size_t(count)*H);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// sd_mtp_embed's rows as the token table holds them, expanded on the device (stage_table_rows, prefill_abi.hpp).
void stage_table_rows(Device& d, RowStaging& staging, float* target, const uint8_t* raw, size_t rows, size_t row_bytes, size_t width, int kind);
int sd_mtp_embed_table(void* handle,const uint8_t* rows,uint64_t row_bytes,int kind,uint64_t count,void* target) {
    try {
        Device& d=device(handle);
        if (!rows || !count) throw std::runtime_error("invalid MTP embeddings");
        const size_t H=with_qwen_model(d.qwen_model,[](auto m) { return decltype(m)::hidden; });
        float* device_rows=mtp_allocation(d,target,size_t(count)*H);
        stage_table_rows(d,d.mtp_rows,device_rows,rows,size_t(count),size_t(row_bytes),H,kind);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// `count` pairs: kept rows from `row`, embeddings from `offset` (see sd_mtp_keep, sd_mtp_embed).
int sd_mtp_prompt_kept(void* handle,void* const* pointers,const int* kinds,void* rows,uint64_t row,void* embeddings,
                       uint64_t offset,uint64_t count,uint64_t position,uint64_t layer) {
    try {
        if (!pointers || !kinds || !count) throw std::runtime_error("invalid MTP prompt rows");
        Device& d=device(handle);
        return with_qwen_model(d.qwen_model,[&](auto m) -> int {
        using M=decltype(m);
        constexpr size_t H=M::hidden, S=4*M::hidden;   // an embedding row; a kept row (the four streams)
        const float* kept=mtp_allocation(d,rows,size_t(row+count)*S)+size_t(row)*S;
        const float* embedded=mtp_allocation(d,embeddings,size_t(offset+count)*H)+size_t(offset)*H;
        {
            // A pass of more rows than the prologue's scratch holds (512 of its rows in the input area, Qwen3.8's of 25,600 floats): the prologue
            // runs over pieces, each piece's rows into the layer's workspace at their place, and the layer takes the pass's rows at once, one pass's
            // fixed costs (the CPU's routes, the streamed experts, the host's reads) for all of them.
            constexpr size_t piece=512;
            auto wide=d.decoder.find(size_t(layer));
            if (count>piece && !(wide!=d.decoder.end() && wide->second.parts!=2 && count<=wide->second.capacity)) {
                // (a layer that cannot take the pass whole, in parts or a workspace of fewer rows: the pass in passes of 512)
                for (uint64_t at=0;at<count;at+=piece)
                    if (sd_mtp_prompt_kept(handle,pointers,kinds,rows,row+at,embeddings,offset+at,std::min<uint64_t>(piece,count-at),position+at,layer)) return -1;
                return 0;
            }
            if (count>piece) {
                for (size_t at=0;at<size_t(count);at+=piece) {
                    const size_t n=std::min(piece,size_t(count)-at);
                    mtp_prologue_check<M>(d,pointers,kinds,n);
                    float* part=mtp_prologue_hidden<M>(d,n);
                    check(hipMemcpyAsync(part,kept+at*S,n*S*4,hipMemcpyDeviceToDevice,d.stream));
                    check(hipMemcpyAsync(mtp_prologue_embeddings(d),embedded+at*H,n*H*4,hipMemcpyDeviceToDevice,d.stream));
                    mtp_prologue_device<M>(d,pointers,kinds,n);
                    check(hipMemcpyAsync(wide->second.workspace+at*S,part,n*S*4,hipMemcpyDeviceToDevice,d.stream));
                }
                prefill_span<M>(d,size_t(layer),size_t(layer)+1,size_t(position),size_t(count),nullptr,nullptr,0);
                return 0;
            }
        }
        mtp_prologue_check<M>(d,pointers,kinds,size_t(count));
        float* hidden=mtp_prologue_hidden<M>(d,size_t(count));
        phase(d,"pro_begin");
        check(hipMemcpyAsync(hidden,kept,size_t(count)*S*4,hipMemcpyDeviceToDevice,d.stream));
        check(hipMemcpyAsync(mtp_prologue_embeddings(d),embedded,size_t(count)*H*4,hipMemcpyDeviceToDevice,d.stream));
        phase(d,"pro_copy");
        mtp_prologue_device<M>(d,pointers,kinds,size_t(count));
        auto target=d.decoder.find(size_t(layer));
        // (a layer in parts: its rows into the workspace at the pairs' offset, the host running the layer on both devices once
        // over the batch's pairs)
        if (target!=d.decoder.end() && target->second.parts==2) {
            if (offset+count>target->second.capacity) throw std::runtime_error("MTP prompt rows have no compatible MTP layer");
            check(hipMemcpyAsync(target->second.workspace+size_t(offset)*S,hidden,size_t(count)*S*4,hipMemcpyDeviceToDevice,
                                 d.stream));
            return 0;
        }
        if (count==1) {
            std::vector<float> one(S),output(S);
            download(d,one.data(),hidden,S*4);
            verify_span<M>(d,size_t(layer),size_t(layer)+1,size_t(position),1,one.data(),output.data());
            return 0;
        }
        if (target==d.decoder.end() || count>target->second.capacity)
            throw std::runtime_error("MTP prompt rows have no compatible MTP layer");
        check(hipMemcpyAsync(target->second.workspace,hidden,size_t(count)*S*4,hipMemcpyDeviceToDevice,d.stream));
        prefill_span<M>(d,size_t(layer),size_t(layer)+1,size_t(position),size_t(count),nullptr,nullptr,0);
        return 0;
        });
    } catch (const HybridWaitTimeout&) { return recover_hybrid_wait(handle); }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_mtp_prompt_rows(void* handle,void* const* pointers,const int* kinds,void* stash,uint64_t stash_layer,
                       uint64_t first,uint64_t count,const float* previous,const float* embeddings,
                       uint64_t position,uint64_t layer) {
    try {
        if (!pointers || !kinds || !embeddings || !count || (previous && count<1))
            throw std::runtime_error("invalid MTP prompt rows");
        const size_t stashed=size_t(count)-(previous ? 1 : 0);
        Device& s=device(stash);
        auto source=s.decoder.find(size_t(stash_layer));
        if (source==s.decoder.end() || first+stashed>source->second.capacity)
            throw std::runtime_error("MTP prompt rows have no compatible stash");
        const float* rows=source->second.workspace;
        // The rows reached the stash on its own stream (sd_prefill_handoff): wait for them there.
        check(hipStreamSynchronize(s.stream));
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            using M=decltype(m);
            constexpr size_t H=M::hidden, S=4*M::hidden;   // an embedding row; a hidden row (the four streams)
            mtp_prologue_check<M>(d,pointers,kinds,size_t(count));
            float* hidden=mtp_prologue_hidden<M>(d,size_t(count));
            if (previous) upload(d,hidden,previous,S*4);
            if (stashed) check(hipMemcpyPeerAsync(hidden+(size_t(count)-stashed)*S,d.ordinal,rows+size_t(first)*S,
                                                  s.ordinal,stashed*S*4,d.stream));
            upload(d,mtp_prologue_embeddings(d),embeddings,size_t(count)*H*4);
            mtp_prologue_device<M>(d,pointers,kinds,size_t(count));
            if (count==1) {
                // One pair goes through the MTP layer as a verification row, as a host row would.
                std::vector<float> row(S),output(S);
                download(d,row.data(),hidden,S*4);
                verify_span<M>(d,size_t(layer),size_t(layer)+1,size_t(position),1,row.data(),output.data());
                return;
            }
            auto target=d.decoder.find(size_t(layer));
            if (target==d.decoder.end() || count>target->second.capacity)
                throw std::runtime_error("MTP prompt rows have no compatible MTP layer");
            check(hipMemcpyAsync(target->second.workspace,hidden,size_t(count)*S*4,hipMemcpyDeviceToDevice,d.stream));
            prefill_span<M>(d,size_t(layer),size_t(layer)+1,size_t(position),size_t(count),nullptr,nullptr,0);
        });
        return 0;
    } catch (const HybridWaitTimeout&) { return recover_hybrid_wait(handle); }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_ple_rows(void* handle,void* const* pointers,const int* kinds,void* history,uint64_t steps,
                const float* embeddings,const float* hidden,float* output) {
    try {
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) { ple<decltype(m)>(d,pointers,kinds,history,size_t(steps),embeddings,hidden,output,nullptr,true); });
        return 0;
    }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Copy one owned allocation onto another of the same size (state snapshots).
int sd_copy_allocation(void* handle,void* target,const void* source) {
    try {
        auto& d=device(handle);
        auto t=d.allocations.find(target), s=d.allocations.find(const_cast<void*>(source));
        if (t==d.allocations.end() || s==d.allocations.end() || t->second!=s->second || target==source)
            throw std::runtime_error("invalid Straydog state copy");
        kv_invalidate_write(d,target,0);
        check(hipMemcpyAsync(target,source,t->second,hipMemcpyDeviceToDevice,d.stream));
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_paged_kv_create(void* handle, uint32_t qsa_layers, uint32_t total_pages,
                       uint32_t max_slots, uint32_t max_pages_per_slot, uint32_t kv_planes,
                       void** kv_pool_out, void** index_pool_out) {
    try {
        if (!kv_pool_out || !index_pool_out) throw std::runtime_error("invalid Straydog Paged KV output pointers");
        Device& d = device(handle);
        paged_kv_create_inner(d, qsa_layers, total_pages, max_slots, max_pages_per_slot, kv_planes);
        *kv_pool_out = d.paged_kv.kv_pool;
        *index_pool_out = d.paged_kv.index_pool;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_paged_kv_destroy(void* handle) {
    try {
        Device& d = device(handle);
        paged_kv_destroy_inner(d);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_paged_kv_set_table(void* handle, uint64_t slot, uint64_t first_page, uint64_t count,
                          const int32_t* phys_pages) {
    try {
        Device& d = device(handle);
        if (!d.paged_kv.active) throw std::runtime_error("Straydog Paged KV pool is not active");
        if (slot >= d.paged_kv.max_slots || first_page > d.paged_kv.max_pages_per_slot ||
            count > d.paged_kv.max_pages_per_slot - first_page)
            throw std::runtime_error("Straydog Paged KV table range out of bounds");
        if (count == 0) return 0;
        if (!phys_pages) throw std::runtime_error("invalid Straydog Paged KV table host pointer");
        for (uint64_t i = 0; i < count; ++i) {
            if (phys_pages[i] < -1 || (phys_pages[i] >= 0 && uint32_t(phys_pages[i]) >= d.paged_kv.total_pages))
                throw std::runtime_error("Straydog Paged KV physical page index out of bounds");
        }
        int32_t* dst = d.paged_kv.page_table_dev + size_t(slot) * size_t(d.paged_kv.max_pages_per_slot) + size_t(first_page);
        upload(d, dst, phys_pages, size_t(count) * sizeof(int32_t));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_paged_kv_cow_copy(void* handle, uint32_t src_phys, uint32_t dst_phys, uint32_t prefix_tokens) {
    try {
        Device& d = device(handle);
        if (!d.paged_kv.active) throw std::runtime_error("Straydog Paged KV pool is not active");
        if (src_phys >= d.paged_kv.total_pages || dst_phys >= d.paged_kv.total_pages || src_phys == dst_phys ||
            prefix_tokens > paged_kv_page_tokens)
            throw std::runtime_error("invalid Straydog Paged KV CoW copy arguments");
        if (prefix_tokens == 0) return 0;
        const size_t kv_u32 = size_t(d.paged_kv.kv_planes) * size_t(prefix_tokens) * (size_t(d.kv_row) / 4u);
        const uint32_t grid_x = uint32_t(std::min<size_t>(64u, std::max<size_t>(1u, (kv_u32 + 255u) / 256u)));
        paged_kv_cow_copy_kernel<<<dim3(grid_x, d.paged_kv.qsa_layers), 256, 0, d.stream>>>(
            d.paged_kv.kv_pool, d.paged_kv.index_pool, d.paged_kv.total_pages, d.paged_kv.kv_planes, d.kv_row,
            src_phys, dst_phys, prefix_tokens);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_paged_kv_copy_pages(void* handle, uint32_t qsa_layer_idx, const int32_t* phys_pages,
                           uint64_t page_count, void* host_kv, float* host_idx, int to_device) {
    try {
        Device& d = device(handle);
        if (!d.paged_kv.active) throw std::runtime_error("Straydog Paged KV pool is not active");
        if (qsa_layer_idx >= d.paged_kv.qsa_layers) throw std::runtime_error("Straydog Paged KV layer out of bounds");
        if (page_count == 0) return 0;
        if (!phys_pages || (!host_kv && !host_idx)) throw std::runtime_error("invalid Straydog Paged KV copy arguments");
        const size_t kv_page_bytes = size_t(d.paged_kv.kv_planes) * size_t(paged_kv_page_tokens) * size_t(d.kv_row);
        const size_t idx_page_floats = size_t(128u * paged_kv_index_per_page);
        const size_t idx_page_stride = size_t(paged_kv_index_page_floats);
        const size_t idx_page_bytes = idx_page_floats * sizeof(float);
        const size_t layer_kv_base = size_t(qsa_layer_idx) * size_t(d.paged_kv.total_pages) * kv_page_bytes;
        const size_t layer_idx_base = size_t(qsa_layer_idx) * size_t(d.paged_kv.total_pages) * idx_page_stride;
        auto* host_kv_bytes = static_cast<uint8_t*>(host_kv);
        for (uint64_t i = 0; i < page_count; ++i) {
            const int32_t phys = phys_pages[i];
            if (phys < 0 || uint32_t(phys) >= d.paged_kv.total_pages)
                throw std::runtime_error("Straydog Paged KV physical page out of bounds");
            if (host_kv_bytes) {
                kv_t* dev_kv = d.paged_kv.kv_pool + layer_kv_base + size_t(phys) * kv_page_bytes;
                uint8_t* h_kv = host_kv_bytes + size_t(i) * kv_page_bytes;
                if (to_device) check(hipMemcpyAsync(dev_kv, h_kv, kv_page_bytes, hipMemcpyHostToDevice, d.stream));
                else check(hipMemcpyAsync(h_kv, dev_kv, kv_page_bytes, hipMemcpyDeviceToHost, d.stream));
            }
            if (host_idx) {
                float* dev_idx = d.paged_kv.index_pool + layer_idx_base + size_t(phys) * idx_page_stride;
                float* h_idx = host_idx + size_t(i) * idx_page_floats;
                if (to_device) check(hipMemcpyAsync(dev_idx, h_idx, idx_page_bytes, hipMemcpyHostToDevice, d.stream));
                else check(hipMemcpyAsync(h_idx, dev_idx, idx_page_bytes, hipMemcpyDeviceToHost, d.stream));
            }
        }
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_paged_kv_copy_history(void* handle, uint64_t slot, uint32_t qsa_layer_idx,
                             float* host_hist, int to_device) {
    try {
        Device& d = device(handle);
        if (!d.paged_kv.active) throw std::runtime_error("Straydog Paged KV pool is not active");
        if (slot >= d.paged_kv.max_slots || qsa_layer_idx >= d.paged_kv.qsa_layers || !host_hist)
            throw std::runtime_error("invalid Straydog Paged KV history copy arguments");
        const size_t elems = size_t(paged_kv_history_rows * 128u);
        const size_t bytes = elems * sizeof(float);
        float* dev_hist = d.paged_kv.history_dev + (size_t(slot) * size_t(d.paged_kv.qsa_layers) + size_t(qsa_layer_idx)) * elems;
        if (to_device) check(hipMemcpyAsync(dev_hist, host_hist, bytes, hipMemcpyHostToDevice, d.stream));
        else check(hipMemcpyAsync(host_hist, dev_hist, bytes, hipMemcpyDeviceToHost, d.stream));
        check(hipStreamSynchronize(d.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_paged_kv_oob_check(void* handle, uint32_t* out_flag) {
    try {
        Device& d = device(handle);
        if (!d.paged_kv.active || !out_flag) throw std::runtime_error("invalid Straydog Paged KV OOB check");
        check(hipMemcpyAsync(out_flag, d.paged_kv.oob_flag_dev, sizeof(uint32_t), hipMemcpyDeviceToHost, d.stream));
        check(hipStreamSynchronize(d.stream));
        if (*out_flag != 0) {
            check(hipMemsetAsync(d.paged_kv.oob_flag_dev, 0, sizeof(uint32_t), d.stream));
            check(hipStreamSynchronize(d.stream));
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

#include "prefill_abi.hpp"
#include "hybrid_abi.hpp"
#include "bench_resident.hpp"
#include "device_abi.hpp"
#include "ops_abi.hpp"
} // extern C
#include "token_mixing.hpp"
#include "device_link.hpp"
#include "qwen_parts.hpp"
#include "gemv_fused.hpp"
#include "dspark.hpp"
#include "dspark_inject.hpp"
#include "host_exchange.hpp"
#include "vision.hpp"
#include "qwen_vision.hpp"
#include "inkling_vision.hpp"
#include "dspark_attention.hpp"
#include "dflash2.hpp"
#include "inkling2.hpp"
#include "inkling_dspark.hpp"
