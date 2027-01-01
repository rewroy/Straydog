#include "gemv_common.hpp"

// Host-side unit geometry: values per lane unit and required weight alignment.
size_t gemv_unit(int kind, size_t& alignment) {
    switch (kind) {
        case 0: alignment = 16; return 4;
        case 1: case 30: alignment = 16; return 8;
        case 42: alignment = 2; return 64;
        case 39: alignment = 1; return 32;
        case 10: alignment = 4; return 128;
        case 12: case 13: alignment = 16; return 64;
        case 23: alignment = 8; return 64;
        case 11: case 14: alignment = 2; return 128;
        case 6: case 8: case 20: case 16: case 17: case 18: case 19: case 21: case 22: case 29: alignment = 2; return 32;
    }
    alignment = 0; return 0;
}
// Lanes per row: a lane takes at most 768 values (a few long-running lanes keep
// more loads in flight than many short ones), at least two lanes share a row so
// loads stay contiguous, and lanes widen until `concurrent` such matrices fill
// 512 waves. A call site passes a fixed concurrency, so a matrix's reduction tree
// -- and with it the result -- does not depend on the batch or on what else shares
// the launch. Measured on RDNA4 decode shapes; units need not divide evenly.
unsigned gemv_lanes(const Matrix& m, const float* input, size_t concurrent) {
    size_t alignment = 0;
    const size_t unit = gemv_unit(m.kind, alignment);
    const uintptr_t data = reinterpret_cast<uintptr_t>(m.data);
    if (!unit || m.cols % unit || data % alignment || m.row_bytes % alignment ||
        reinterpret_cast<uintptr_t>(input + m.input_offset) % 16)
        return 0;
    const size_t units = m.cols / unit;
    unsigned lanes = 2;
    while (lanes < 32 && units > lanes * std::max<size_t>(768 / unit, 1)) lanes *= 2;
    while (lanes < 32 && m.rows * concurrent * lanes < 512 * 32) lanes *= 2;
    return lanes;
}
// A Qwen model's DeltaNet or attention output projection (hidden rows of the value or query width: Qwen3.8 2560 x 6144, Qwen4 2048 x
// 4096), which gemv_decode_shared's kernels take with their input cached in LDS (gemv_shared_cols at most).
inline bool gemv_output_projection(const Matrix& m) {
    return (m.rows == Qwen38::hidden && m.cols == QwenLayer<Qwen38>::values) || (m.rows == Qwen4::hidden && m.cols == QwenLayer<Qwen4>::values);
}
size_t gemv_waves(const Matrix& m, unsigned lanes) {
    const size_t rows = lanes ? 32 / lanes : 1;
    return (m.rows + rows - 1) / rows;
}
// The lanes of a matrix on the Q8 decode kernels (gemv_q8_input): gemv_lanes', but a Q5_K row of 16 to 31 units (1024 to 1984 values;
// DeepSeek-V4.1's q_b, 20 units) takes a lane a unit, a row a wave. Over two lanes a wave's loads fan out to sixteen rows and each
// lane walks ten units in turn: 16384 x 1280 takes 29.2 us there, 27.2 on 32 lanes (the rows of 64 units, wo_a and wo_b, stream
// faster on eight: 32 cost them a microsecond). Decided by the matrix and the device alone, as gemv_lanes is, so a row's sum is
// the same whatever shares its launch.
unsigned gemv_q8_lanes(const Device& d, const Matrix& m, unsigned lanes) {
#if !defined(__HIPCC__)
    // CUDA: twice the lanes of the F32 kernels' plan (the same function of the matrix, so a row's sum is the same whatever shares its launch). A
    // row of the Q8 kernels has little to compute and each lane's units are a chain of dependent loads: half as many a lane, and twice the waves
    // to fill the SMs (Qwen3.8's 2560 x 6144 projections: 80 blocks of eight waves, an SM short of one each, become 160), took the dense front from
    // 45 to 40 microseconds on an RTX 5070 Ti, a floor of 38.
    if (lanes && d.q8_wide && (m.kind == 8 || m.kind == 12 || m.kind == 13 || m.kind == 14 || m.kind == 23) && m.cols % 256 == 0) lanes = std::min(32u, 2 * lanes);
#endif
    if (lanes && d.q8_decode && m.cols >= 1024 && m.cols < 2048 && m.cols % 256 == 0) {
        if (m.kind == 13) return 32;
        if (m.kind == 8) return 8;
    }
    return lanes;
}
#if !defined(__HIPCC__)
// Which of gemv_mixed_shared's lists this is: 0 none, 1 compact, 2 Q3_K. Multiple tall projections amortize staging. Keep QSA,
// router and Q2-only mixes on their original path: measured staging regressions.
int gemv_mixed_shared_list(const FixedGemv& list, bool uniform) {
    if (uniform || list.count < 3) return 0;
    bool supported = true, compact = true, q3 = false;
    unsigned tall = 0;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& matrix = list.items[i].matrix;
        bool fast = false;
        #define SD_ALIGNED(format) case format: fast = true; break;
        switch (matrix.kind) { SD_FAST_FORMATS(SD_ALIGNED) }
        #undef SD_ALIGNED
        supported &= fast && list.items[i].lanes != 0 && matrix.cols == 2560;
        compact &= matrix.kind == 12 || matrix.kind == 23 || matrix.kind == 30;
        tall += matrix.rows >= 6144;
        q3 |= matrix.kind == 11 && matrix.rows >= 6144;
    }
    return !supported || tall < 2 ? 0 : compact ? 1 : q3 ? 2 : 0;
}
#endif
// Whether a list of `vectors` takes the Q8 kernels: one kind they take, every matrix the same input
// (offset and width: staged once), 16-byte aligned vectors; its LDS bytes, else 0.
size_t gemv_q8_input(const Device& d, const FixedGemv& list, const float* input, size_t vectors, bool* per_block = nullptr) {
    const Matrix& first = list.items[0].matrix;
    const size_t bytes = vectors * gemv_q8_vector_words(first.cols, first.kind) * 4;
    const bool taken = (d.q8_decode && gemv_q8_kind_taken(first.kind)) || (d.q8_wide && gemv_q8_wide_kind(first.kind));
    if (!taken || !list.count || first.cols % 256 || bytes > gemv_q8_lds_limit ||
        reinterpret_cast<uintptr_t>(input + first.input_offset) % 16 || (vectors > 1 && list.input_stride % 4))
        return 0;
    bool diff_input = false;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (!list.items[i].lanes || m.kind != first.kind || m.cols != first.cols) return 0;
        if (m.input_offset != first.input_offset) {
            if (!per_block || reinterpret_cast<uintptr_t>(input + m.input_offset) % 16) return 0;
            diff_input = true;
        }
    }
    if (per_block) *per_block = diff_input;
    return bytes;
}
// Whether a uniform, shared-input list can stage its V quantized vectors once in d.q8_stage (L2-resident, 0 LDS).
size_t gemv_q8_global_bytes(const Device& d, const FixedGemv& list, const float* input, size_t vectors) {
    if (!d.q8_stage || !list.count || d.stream == d.side_stream || d.stream == d.helper_stream) return 0;
    const Matrix& first = list.items[0].matrix;
    const bool taken = (d.q8_decode && gemv_q8_kind_taken(first.kind)) || (d.q8_wide && gemv_q8_wide_kind(first.kind));
    if (!taken || first.cols % 256 || reinterpret_cast<uintptr_t>(input + first.input_offset) % 16 ||
        (vectors > 1 && list.input_stride % 4))
        return 0;
    const size_t stride = first.cols / 4 + first.cols / 32 * (gemv_q8_needs_sum(first.kind) ? 2 : 1);
    const size_t stage_vecs = vectors > 8 ? ((vectors + 15) / 16) * 16 : vectors;
    const size_t bytes = stage_vecs * stride * 4;
    if (bytes > d.q8_stage_bytes) return 0;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (!list.items[i].lanes || m.kind != first.kind || m.cols != first.cols || m.input_offset != first.input_offset) return 0;
    }
    return bytes;
}
// Bitwise-exact lanes-wave INT8 WMMA path for 5..=64 vectors over Q8 formats (gemv_q8_wmma.hpp).
bool gemv_q8_wmma_try(Device& d, const FixedGemv& list, const float* input, size_t vectors,
                      float* output, const LinkTail* tail) {
    if (!d.q8_wmma || vectors < 5 || vectors > 64 || !d.q8_stage || !list.count ||
        d.stream == d.side_stream || d.stream == d.helper_stream || (tail && list.count != 1))
        return false;
    const Matrix& first = list.items[0].matrix;
    const bool taken = (d.q8_decode && gemv_q8_kind_taken(first.kind)) || (d.q8_wide && gemv_q8_wide_kind(first.kind));
    if (!taken || first.cols % 256 || reinterpret_cast<uintptr_t>(input + first.input_offset) % 16 ||
        (vectors > 1 && list.input_stride % 4))
        return false;
    const size_t stride = first.cols / 4 + first.cols / 32 * (gemv_q8_needs_sum(first.kind) ? 2 : 1);
    const size_t m_tiles = (vectors + 15) / 16;
    if (m_tiles * size_t(16) * stride * 4 > d.q8_stage_bytes) return false;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        const unsigned l = list.items[i].lanes;
        if ((l != 2u && l != 4u && l != 8u && l != 16u && l != 32u) ||
            m.kind != first.kind || m.cols != first.cols || m.input_offset != first.input_offset)
            return false;
    }
    #define SD_Q8_WMMA(format) launch_gemv_q8_wmma<format>(d.stream, list, input, vectors, d.q8_stage, output, tail);
    switch (first.kind) {
        case 13: SD_Q8_WMMA(13) break;
        case 12: SD_Q8_WMMA(12) break;
        case 14: SD_Q8_WMMA(14) break;
        case 23: SD_Q8_WMMA(23) break;
        default: SD_Q8_WMMA(8) break;
    }
    #undef SD_Q8_WMMA
    check(hipGetLastError());
    return true;
}
// The Q8 kernel for V vectors through a list's matrices of a kind it takes (with a tail: one vector
// through one matrix); false (nothing launched) otherwise. (A list's waves: its last item's first
// wave and waves.)
template<int V>
bool gemv_q8_launch(Device& d, const FixedGemv& list_in, const float* input, float* output, const LinkTail* tail) {
    if (list_in.count) {
        bool has_q8_soa = false;
        bool has_k16_soa = false;
        for (unsigned i = 0; i < list_in.count; ++i) {
            const Matrix& m = list_in.items[i].matrix;
            if (dense_ptr_in_any_k16_soa(d, m.data)) {
                has_k16_soa = true;
            }
            if (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, m.data)) {
                throw std::runtime_error("Q4_K SoA matrix cannot fall back to row-major Q8 GEMV");
            }
            if (!d.q8_soa.empty() && q8_ptr_in_soa(d, m.data)) {
                has_q8_soa = true;
            }
        }
        if (has_k16_soa && has_q8_soa) {
            throw std::runtime_error("mixed Q8_0 SoA and Marlin-K16 SoA matrices in single Q8 GEMV launch");
        }
        if (has_k16_soa) {
            if (kquant_k16_gemv_try(d, list_in, input, size_t(V), output, tail)) {
                return true;
            }
            throw std::runtime_error("Marlin-K16 SoA matrix cannot fall back to row-major Q8 GEMV");
        }
        if (has_q8_soa) {
            if ((d.q8_decode || d.q8_wide) && list_in.items[0].matrix.kind == 8 &&
                q8_gemv_soa_try(d, list_in, input, size_t(V), output, tail)) {
                return true;
            }
            throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major Q8 GEMV");
        }
    }
    if constexpr (V >= 5) {
        if (gemv_q8_wmma_try(d, list_in, input, size_t(V), output, tail)) return true;
    }
    bool diff_input = false;
    const size_t lds = gemv_q8_input(d, list_in, input, V, tail ? nullptr : &diff_input);
    // Prefer K-tiled L2-staged Q8 GEMV when LDS overflows, when wide V >= 2 exceeds 24 KiB LDS,
    // or when fused PartLink send is requested for V >= 2 (eliminates separate part_send_kernel).
    const bool use_global = (lds == 0 || (V >= 2 && (lds > 24576 || tail != nullptr)))
        && gemv_q8_global_bytes(d, list_in, input, V) > 0;
    if (use_global) {
        const GemvItem& last = list_in.items[list_in.count - 1];
        const size_t waves = last.first_wave + gemv_waves(last.matrix, last.lanes);
        const unsigned blocks = unsigned((waves + 7) / 8);
        #define SD_Q8_GLOBAL(format) launch_gemv_q8_global_kind<format, V>(blocks, d.stream, list_in, input, d.q8_stage, output, tail);
        switch (list_in.items[0].matrix.kind) {
            case 13: SD_Q8_GLOBAL(13) break;
            case 12: SD_Q8_GLOBAL(12) break;
            case 14: SD_Q8_GLOBAL(14) break;
            case 23: SD_Q8_GLOBAL(23) break;
            default: SD_Q8_GLOBAL(8) break;
        }
        #undef SD_Q8_GLOBAL
        check(hipGetLastError());
        return true;
    }
    if (!lds || (tail && (V != 1 || list_in.count != 1))) return false;
    FixedGemv list = list_in;
    size_t waves = 0;
    if (diff_input) {
        for (unsigned i = 0; i < list.count; ++i) {
            list.items[i].first_wave = uint32_t(waves);
            waves += (gemv_waves(list.items[i].matrix, list.items[i].lanes) + 7) / 8 * 8;
        }
    } else {
        const GemvItem& last = list.items[list.count - 1];
        waves = last.first_wave + gemv_waves(last.matrix, last.lanes);
    }
    const unsigned blocks = unsigned((waves + 7) / 8);
#if defined(__HIPCC__)
    // A Q5_K row of one unit a lane (q_b: 16384 rows of 20 units) takes four rows to a wave (eight for three or four vectors) when that leaves every CU
    // four blocks or more
    constexpr size_t rows_per_wave = V >= 3 ? 8 : 4;
    bool lone = V <= 4 && !tail && !diff_input && list.items[0].matrix.kind == 13 && list.items[0].matrix.cols / 64 <= 32 && waves >= 8 * rows_per_wave * 4 * d.compute_units;
    for (unsigned i = 0; i < list.count; ++i) lone &= list.items[i].lanes == 32;
    if constexpr (V <= 4) {
        if (lone) {
            launch_gemv_q8_rows_wave<V, rows_per_wave>(unsigned((waves + 8 * rows_per_wave - 1) / (8 * rows_per_wave)), lds, d.stream, list, input, output);
            check(hipGetLastError());
            return true;
        }
    }
#endif
    // (past four vectors, no tail)
    #define SD_Q8_LAUNCH(format) \
        if constexpr (V <= 4) { if (tail) launch_gemv_q8_kind<format, V, true>(blocks, lds, d.stream, list, input, output, *tail); \
            else launch_gemv_q8_kind<format, V, false>(blocks, lds, d.stream, list, input, output, LinkTail{}); } \
        else launch_gemv_q8_kind<format, V, false>(blocks, lds, d.stream, list, input, output, LinkTail{});
    switch (list.items[0].matrix.kind) {
        case 13: SD_Q8_LAUNCH(13) break;
        case 12: SD_Q8_LAUNCH(12) break;
        case 14: SD_Q8_LAUNCH(14) break;
        case 23: SD_Q8_LAUNCH(23) break;
        default: SD_Q8_LAUNCH(8) break;
    }
    #undef SD_Q8_LAUNCH
    check(hipGetLastError());
    return true;
}
// gemv_q8_mixed for a list it takes (its waves padded to whole blocks); false (nothing launched) otherwise.
// Its LDS bytes for `vectors`, else 0. With `decode`, a list of Device::q8_decode's kinds alone (no BF16 rows), on such a device.
size_t gemv_q8_mixed_input(const Device& d, const FixedGemv& list, const float* input, size_t vectors, bool decode = false) {
    if (!(decode ? d.q8_decode : d.q8_wide) || !list.count || (vectors > 1 && list.input_stride % 4)) return 0;
    bool wide = false, has_bf16 = false;
    size_t words = 0;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        // Never feed already-repacked 16-row SoA matrices into the row-major mixed kernel (HIP and CUDA common);
        // gemv() splits non-uniform lists by kind/layout or fails closed on unsupported SoA pointers.
        if ((!d.q8_soa.empty() && q8_ptr_in_soa(d, m.data)) ||
            dense_ptr_in_any_k16_soa(d, m.data) ||
            (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, m.data))) {
            return 0;
        }
        // (decode: not Q8_0, whose F32 rows, a value's decode a byte, took 35.7 / 36.5 us for wo_a's one and two rows against 37.4 / 38.7 here;
        //  Q6_K's took 38.2 / 55.6 against 32.6 / 34.9: 4 x 1024 x 4096 on an R9700, 2026-11-20)
        if (!list.items[i].lanes || (decode ? !gemv_q8_kind_taken(m.kind) : (!gemv_q8_wide_kind(m.kind) && m.kind != 30))) return 0;
        if (m.kind != 30) {
            if (m.cols % 256 || reinterpret_cast<uintptr_t>(input + m.input_offset) % 16) return 0;
            words = std::max(words, gemv_q8_vector_words(m.cols, m.kind));
            wide = true;
        } else {
            has_bf16 = true;
        }
    }
    const size_t lds = vectors * words * 4;
    // When INT8 WMMA is enabled for 5..16 vectors, split mixed lists (e.g. Qwen3.8 QSA Q6_K + BF16)
    // so Q6_K/Q8_0/Q4_K/Q5_K/IQ4_XS run on gemv_q8_wmma while BF16 runs on the wide BF16 kernel.
    if (vectors >= 5 && d.q8_stage && (d.q8_wmma || (!has_bf16 && lds > 32768))) return 0;
    return wide && lds <= gemv_q8_lds_limit ? lds : 0;
}
template<int V>
bool gemv_q8_mixed_launch(Device& d, const FixedGemv& list, const float* input, float* output, bool decode = false) {
    const size_t lds = gemv_q8_mixed_input(d, list, input, V, decode);
    if (!lds) return false;
    FixedGemv padded = list;
    size_t waves = 0;
    for (unsigned i = 0; i < list.count; ++i) {
        padded.items[i].first_wave = uint32_t(waves);
        waves += (gemv_waves(list.items[i].matrix, list.items[i].lanes) + 7) / 8 * 8;
    }
    launch_gemv_q8_mixed<V>(unsigned(waves / 8), lds, d.stream, padded, input, output);
    check(hipGetLastError());
    return true;
}
bool gemv_shared_input_launch(Device& d, const FixedGemv& list, const float* input, float* output);   // gemv_fused.hpp
template<int V>
void gemv_launch(Device& d, const FixedGemv& list, unsigned blocks, bool uniform, const float* input, float* output) {
    bool any_soa_q8 = false, any_soa_k16 = false;
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (!d.q8_soa.empty() && q8_ptr_in_soa(d, m.data)) any_soa_q8 = true;
        if (dense_ptr_in_any_k16_soa(d, m.data)) any_soa_k16 = true;
    }
    // (the wide kinds and any active SoA matrices take the Q8 kernels ahead of the F32 kernels' special shapes)
    if ((d.q8_wide || ((any_soa_q8 || any_soa_k16) && d.q8_decode)) &&
        ((uniform && gemv_q8_launch<V>(d, list, input, output, nullptr)) ||
         (!any_soa_q8 && !any_soa_k16 && gemv_q8_mixed_launch<V>(d, list, input, output)))) return;
    // Fail closed before any F32 / shared-input / mixed-shared kernel reads an unsupported SoA buffer.
    for (unsigned i = 0; i < list.count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (dense_ptr_in_any_k16_soa(d, m.data) || (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, m.data))) {
            throw std::runtime_error("SoA matrix cannot fall back to row-major F32/shared GEMV");
        }
        if (!d.q8_soa.empty() && q8_ptr_in_soa(d, m.data)) {
            throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major F32/shared GEMV");
        }
    }
#if !defined(__HIPCC__)
    if constexpr (V <= 2) {
        const int mixed = gemv_mixed_shared_list(list, uniform);
        // (two vectors: the compact lists, RTX 5070 Ti, Qwen3.8's 16480-row DeltaNet projection: 94 us to 82)
        if (mixed == 1 || (V == 1 && mixed == 2)) {
            FixedGemv padded = list;
            size_t waves = 0;
            for (unsigned i = 0; i < list.count; ++i) {
                padded.items[i].first_wave = uint32_t(waves);
                waves += (gemv_waves(list.items[i].matrix, list.items[i].lanes) + 3) / 4 * 4;
            }
            if (mixed == 1) launch_gemv_mixed_shared<true, V>(unsigned(waves / 4), d.stream, padded, input, output);
            else if constexpr (V == 1) launch_gemv_mixed_shared<false, 1>(unsigned(waves / 4), d.stream, padded, input, output);
            return;
        }
    }
    if constexpr (V == 1) {
        const GemvItem& item = list.items[0];
        if (uniform && list.count == 1 && gemv_output_projection(item.matrix)) {
            const unsigned shared_blocks = unsigned((gemv_waves(item.matrix, item.lanes) + 3) / 4);
            #define SD_SHARED(format) case format: launch_gemv_decode_shared<format>(shared_blocks, d.stream, item.matrix, item.lanes, input, output, list.residual); return;
            switch (item.matrix.kind) {
                SD_FAST_FORMATS(SD_SHARED)
                default: break;   // other kinds take the generic launch below
            }
            #undef SD_SHARED
        }
    }
#endif
#if defined(__HIPCC__)
    if constexpr (V == 1) {
        const GemvItem& item = list.items[0];
        if (d.rdna4 && uniform && item.matrix.kind == 30 && gemv_shared_input_launch(d, list, input, output)) return;
        if (d.rdna4 && uniform && list.count == 1 && gemv_output_projection(item.matrix)) {
            const unsigned shared_blocks = unsigned((gemv_waves(item.matrix, item.lanes) + 7) / 8);
            // Other packed formats lost in alternating RDNA4 measurements.
            #define SD_RDNA4_SHARED(format) case format: launch_gemv_decode_shared_rdna4<format>(shared_blocks, d.stream, item.matrix, item.lanes, input, output, list.residual); return;
            switch (item.matrix.kind) {
                SD_RDNA4_SHARED(11)
                SD_RDNA4_SHARED(14)
                default: break;
            }
            #undef SD_RDNA4_SHARED
        }
    }
    if (uniform && gemv_q8_launch<V>(d, list, input, output, nullptr)) return;
    // A list of one Q8 decode kind but Q8_0 whose matrices read different inputs (DeepSeek-V4.1's wo_a: a device's four groups, each its
    // own 4096 of the attention's output) took the F32 kernel, which gemv_q8_kind's one staged input cannot replace: gemv_q8_mixed stages
    // each block's own matrix's input. A row's sum is gemv_q8_kind's (the same staging, lanes and dots), whatever shares the launch.
    if (uniform && gemv_q8_mixed_launch<V>(d, list, input, output, true)) return;
    for (unsigned i = 0; i < list.count; ++i) {
        if (!d.q8_soa.empty() && q8_ptr_in_soa(d, list.items[i].matrix.data)) {
            throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major F32 GEMV");
        }
    }
#endif
    const unsigned threads = blocks < 2u * d.compute_units ? 64 : 256;
    blocks *= 256 / threads; // same logical waves, rows, lanes and reduction tree
    #define SD_UNIFORM(format) case format: launch_gemv_fixed_kind<format, V>(blocks, threads, d.stream, list, input, output); break;
    if (uniform) {
        switch (list.items[0].matrix.kind) {
            SD_FAST_FORMATS(SD_UNIFORM)
            default: launch_gemv_fixed<V>(blocks, threads, d.stream, list, input, output);
        }
    } else launch_gemv_fixed<V>(blocks, threads, d.stream, list, input, output);
    #undef SD_UNIFORM
}
// Five to eight vectors: the Q8 kernels, and the BF16 kernel a router's list takes; false (nothing launched) otherwise.
template<int V>
bool gemv_launch_wide(Device& d, const FixedGemv& list, bool uniform, const float* input, float* output) {
    if (d.q8_wide && ((uniform && gemv_q8_launch<V>(d, list, input, output, nullptr)) || gemv_q8_mixed_launch<V>(d, list, input, output))) return true;
#if defined(__HIPCC__)
    // A decode device's kinds (Q6_K, Q5_K, Q8_0, etc.), as gemv_launch takes them for <= 4 vectors:
    // weights read once for a 5..6-row verify pass, each vector bitwise identical to 1 vector alone.
    if (uniform && (gemv_q8_launch<V>(d, list, input, output, nullptr) || gemv_q8_mixed_launch<V>(d, list, input, output, true))) return true;
    if (d.rdna4 && uniform && list.items[0].matrix.kind == 30) {
        const GemvItem& last = list.items[list.count - 1];
        const unsigned blocks = unsigned((last.first_wave + gemv_waves(last.matrix, last.lanes) + 7) / 8);
        launch_gemv_fixed_kind<30, V>(blocks, 256, d.stream, list, input, output);
        check(hipGetLastError());
        return true;
    }
#endif
    (void)d; (void)list; (void)uniform; (void)input; (void)output;
    return false;
}
// One vector through one matrix into `output`, this device's part of `tail`'s linked sum, in one
// launch: gemv()'s rows, lanes and dots (min_lanes as given it) on the kernel it would take,
// gemv_fixed_kind; false (nothing launched) where it would take another.
bool gemv_linked_launch(Device& d, const Matrix& matrix, const float* input, float* output, const LinkTail& tail, unsigned min_lanes) {
    unsigned lanes = gemv_lanes(matrix, input);
    size_t alignment = 0;
    if (lanes == 2 && min_lanes > 2 && matrix.cols / gemv_unit(matrix.kind, alignment) >= 32) lanes = std::min(32u, min_lanes);
    lanes = gemv_q8_lanes(d, matrix, lanes);
    // (BF16 rows may read their input from shared memory, and a Qwen output projection has kernels of its own)
#if defined(__HIPCC__)
    if (!lanes || matrix.kind == 30 || (gemv_output_projection(matrix) && matrix.kind != 8)) return false;
#else
    if (!lanes || matrix.kind == 30 || gemv_output_projection(matrix)) return false;
#endif
    FixedGemv list{};
    list.items[0] = {matrix, 0, lanes};
    list.count = 1;
    const unsigned blocks = unsigned((gemv_waves(matrix, lanes) + 7) / 8);
#if defined(__HIPCC__)
    if (gemv_q8_launch<1>(d, list, input, output, &tail)) return true;
#else
    // (CUDA's Q8 kernels have no linked form: gemv() runs the matrix on them, as it would here, and the sum is its own launch)
    if (d.q8_wide && gemv_q8_input(d, list, input, 1)) return false;
    if ((d.q8_wide || d.q8_decode) && (
            (!d.q8_soa.empty() && q8_ptr_in_soa(d, matrix.data) && matrix.kind == 8 &&
             q8_is_soa_range(d, matrix.data, matrix.rows, matrix.cols)) ||
            (dense_ptr_in_any_k16_soa(d, matrix.data) && kquant_k16_kind(matrix.kind) &&
             kquant_k16_is_soa_range(d, matrix.kind, matrix.data, matrix.rows, matrix.cols))))
        return false;
#endif
    if ((!d.q8_soa.empty() && q8_ptr_in_soa(d, matrix.data)) ||
        dense_ptr_in_any_k16_soa(d, matrix.data) ||
        (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, matrix.data))) {
        throw std::runtime_error("SoA matrix cannot fall back to row-major linked GEMV");
    }
    #define SD_LINKED(format) case format: launch_gemv_linked_kind<format>(blocks, d.stream, list, input, output, tail); return true;
    switch (matrix.kind) {
        SD_FAST_FORMATS(SD_LINKED)
    }
    #undef SD_LINKED
    return false;
}
// Whether a single matrix qualifies for 1-read wide Q8 dispatch (SoA, WMMA <= 64, or scalar global_wide <= 16).
bool gemv_q8_wide_item_ok(const Device& d, const Matrix& m, const float* input, size_t vectors,
                          size_t input_stride, size_t output_stride, unsigned min_lanes) {
    if (!d.q8_stage || vectors <= size_t(gemv_wide_vectors) || vectors > 64 ||
        !input_stride || (input_stride % 4) != 0 || d.stream == d.side_stream || d.stream == d.helper_stream)
        return false;
    unsigned lanes = gemv_lanes(m, input);
    size_t alignment = 0;
    if (lanes == 2 && min_lanes > 2 && m.cols / gemv_unit(m.kind, alignment) >= 32)
        lanes = std::min(32u, min_lanes);
    lanes = gemv_q8_lanes(d, m, lanes);
    if (!lanes) return false;
    if (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, m.data)) {
        return false;
    }
    if (dense_ptr_in_any_k16_soa(d, m.data)) {
#if defined(__HIPCC__)
        if (!d.rdna4) return false;
#endif
        if (!((d.q8_decode || d.q8_wide) && kquant_k16_kind(m.kind) &&
              kquant_k16_is_soa_range(d, m.kind, m.data, m.rows, m.cols) &&
              (reinterpret_cast<uintptr_t>(input + m.input_offset) % 16) == 0 &&
              (lanes == 2u || lanes == 4u || lanes == 8u || lanes == 16u || lanes == 32u))) {
            return false;
        }
        const size_t stride = m.cols / 4 + (m.cols / 32) * (gemv_q8_needs_sum(m.kind) ? 2 : 1);
        const size_t m_tiles = (vectors + 15) / 16;
        return (d.q8_wmma && m_tiles * size_t(16) * stride * 4 <= d.q8_stage_bytes) ||
               ((m.cols / 32) * (gemv_q8_needs_sum(m.kind) ? 10u : 9u) * 4u * 4u <= d.q8_stage_bytes);
    }
    if (!d.q8_soa.empty() && q8_ptr_in_soa(d, m.data)) {
#if defined(__HIPCC__)
        if (!(d.rdna4 && (d.q8_decode || d.q8_wide) && m.kind == 8 && m.rows && (m.rows % Q8_SOA_TILE_ROWS) == 0 &&
              m.cols && (m.cols % 256) == 0 && (reinterpret_cast<uintptr_t>(input + m.input_offset) % 16) == 0)) {
            return false;
        }
        const size_t groups = m.cols / 32;
        const size_t stride_words = (groups * 9 + 3) & ~size_t(3);
        const size_t padded_vectors = ((vectors + 15) / 16) * size_t(16);
        return padded_vectors * stride_words * sizeof(uint32_t) <= d.q8_stage_bytes &&
               q8_is_soa_range(d, m.data, m.rows, m.cols);
#else
        if (!(d.cuda_q8_soa_enabled && (d.q8_decode || d.q8_wide) && m.kind == 8 &&
              q8_is_soa_range(d, m.data, m.rows, m.cols) &&
              (reinterpret_cast<uintptr_t>(input + m.input_offset) % 16) == 0 &&
              (lanes == 2u || lanes == 4u || lanes == 8u || lanes == 16u || lanes == 32u))) {
            return false;
        }
        const size_t stride = m.cols / 4 + m.cols / 32;
        const size_t m_tiles = (vectors + 15) / 16;
        return (d.q8_wmma && m_tiles * size_t(16) * stride * 4 <= d.q8_stage_bytes) ||
               ((m.cols / 32) * 9u * 4u * 4u <= d.q8_stage_bytes);
#endif
    }
    FixedGemv one{};
    one.items[0] = {m, 0, lanes};
    one.count = 1;
    one.input_stride = uint32_t(input_stride);
    one.output_stride = uint32_t(output_stride);
    const size_t bytes = gemv_q8_global_bytes(d, one, input, vectors);
    if (bytes == 0) return false;
    if (d.q8_wmma && (lanes == 2u || lanes == 4u || lanes == 8u || lanes == 16u || lanes == 32u)) return true;
    return vectors <= 16;
}

// Launch up to 24 independent row ranges in one dispatch, for up to 64 vectors (past 8, 1-read wide SoA/WMMA).
bool gemv_q8_wide_try(Device& d, const Matrix* matrices, size_t count, const float* input, float* output,
                      size_t vectors, size_t input_stride, size_t output_stride, const LinkTail* tail,
                      unsigned min_lanes, const GemvResidual& residual) {
    if (!count || count > gemv_fixed_items || vectors <= size_t(gemv_wide_vectors) || vectors > 64 ||
        !input_stride || (input_stride % 4) != 0 || input_stride > UINT32_MAX || output_stride > UINT32_MAX) {
        return false;
    }
    auto item_tag = [&](const Matrix& m) -> int {
        if (!d.q8_soa.empty() && q8_ptr_in_soa(d, m.data)) return m.kind + 1024;
        if (dense_ptr_in_any_k16_soa(d, m.data)) return m.kind + 2048;
        if (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, m.data)) return m.kind + 3072;
        return m.kind;
    };
    const int tag0 = item_tag(matrices[0]);
    bool uniform = true;
    for (size_t i = 1; i < count; ++i) {
        uniform &= item_tag(matrices[i]) == tag0;
    }
    if (!uniform) {
        if (tail || residual.hidden) return false;
        // Pre-check that every matrix qualifies before launching any subgroup.
        for (size_t i = 0; i < count; ++i) {
            if (!gemv_q8_wide_item_ok(d, matrices[i], input, vectors, input_stride, output_stride, min_lanes))
                return false;
        }
        bool done[gemv_fixed_items]{};
        for (size_t i = 0; i < count; ++i) {
            if (done[i]) continue;
            const int ti = item_tag(matrices[i]);
            Matrix group[gemv_fixed_items];
            size_t size = 0;
            for (size_t j = i; j < count; ++j) {
                if (!done[j] && item_tag(matrices[j]) == ti) {
                    group[size++] = matrices[j];
                    done[j] = true;
                }
            }
            if (!gemv_q8_wide_try(d, group, size, input, output, vectors, input_stride, output_stride, nullptr, min_lanes, residual)) {
                return false;
            }
        }
        return true;
    }
    FixedGemv list{};
    size_t waves = 0;
    for (size_t i = 0; i < count; ++i) {
        unsigned lanes = gemv_lanes(matrices[i], input);
        size_t alignment = 0;
        if (lanes == 2 && min_lanes > 2 && matrices[i].cols / gemv_unit(matrices[i].kind, alignment) >= 32)
            lanes = std::min(32u, min_lanes);
        lanes = gemv_q8_lanes(d, matrices[i], lanes);
        if (!lanes) {
            if (!d.q8_soa.empty() && q8_ptr_in_soa(d, matrices[i].data))
                throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major wide GEMV");
            if (dense_ptr_in_any_k16_soa(d, matrices[i].data))
                throw std::runtime_error("Marlin-K16 SoA matrix cannot fall back to row-major wide GEMV");
            if (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, matrices[i].data))
                throw std::runtime_error("Q4_K SoA matrix cannot fall back to row-major wide GEMV");
            return false;
        }
        list.items[i] = {matrices[i], uint32_t(waves), lanes};
        waves += gemv_waves(matrices[i], lanes);
    }
    list.count = uint32_t(count);
    list.input_stride = uint32_t(input_stride);
    list.output_stride = uint32_t(output_stride);
    list.residual = residual;
    bool any_q8_soa = false;
    bool any_k16_soa = false;
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* ptr = list.items[i].matrix.data;
        if (dense_ptr_in_any_k16_soa(d, ptr)) any_k16_soa = true;
        if (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, ptr))
            throw std::runtime_error("Q4_K SoA matrix cannot fall back to row-major wide GEMV");
        if (!d.q8_soa.empty() && q8_ptr_in_soa(d, ptr)) any_q8_soa = true;
    }
    if (any_k16_soa) {
        if (kquant_k16_gemv_try(d, list, input, vectors, output, tail)) {
            return true;
        }
        throw std::runtime_error("Marlin-K16 SoA matrix cannot fall back to row-major wide GEMV");
    }
    if (any_q8_soa) {
        if ((d.q8_decode || d.q8_wide) && list.items[0].matrix.kind == 8 &&
            q8_gemv_soa_try(d, list, input, vectors, output, tail)) {
            return true;
        }
        throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major wide GEMV");
    }
    if (gemv_q8_wmma_try(d, list, input, vectors, output, tail)) return true;
    if (vectors > 16 || gemv_q8_global_bytes(d, list, input, vectors) == 0) return false;
    const unsigned blocks = unsigned((waves + 7) / 8);
    #define SD_Q8_WIDE(format) launch_gemv_q8_global_wide<format>(blocks, d.stream, list, input, vectors, d.q8_stage, output, tail);
    switch (list.items[0].matrix.kind) {
        case 13: SD_Q8_WIDE(13) break;
        case 12: SD_Q8_WIDE(12) break;
        case 14: SD_Q8_WIDE(14) break;
        case 23: SD_Q8_WIDE(23) break;
        default: SD_Q8_WIDE(8) break;
    }
    #undef SD_Q8_WIDE
    check(hipGetLastError());
    return true;
}

bool gemv_linked_launch_multi(Device& d, const Matrix& matrix, const float* input, size_t steps, float* output,
                              const LinkTail& tail, unsigned min_lanes) {
    if (!steps || steps > 64) return false;
    if (steps == 1) return gemv_linked_launch(d, matrix, input, output, tail, min_lanes);
    // For SoA matrices, verify single-launch linked capability upfront so unsupported multi-chunk
    // cases (e.g. STRAYDOG_Q8_WMMA=0 at steps>=5, or side/helper stream LDS chunking) cleanly return
    // false for sd_op_linear_send's op_linear + part_send fallback instead of throwing.
    const bool is_k16 = dense_ptr_in_any_k16_soa(d, matrix.data);
    const bool is_q8 = !d.q8_soa.empty() && q8_ptr_in_soa(d, matrix.data);
    if (is_k16 || is_q8) {
        if (is_k16 && !(kquant_k16_kind(matrix.kind) && kquant_k16_is_soa_range(d, matrix.kind, matrix.data, matrix.rows, matrix.cols))) {
            throw std::runtime_error("Marlin-K16 SoA matrix cannot fall back to row-major linked GEMV");
        }
        if (is_q8 && !(matrix.kind == 8 && q8_is_soa_range(d, matrix.data, matrix.rows, matrix.cols))) {
            throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major linked GEMV");
        }
#if defined(__HIPCC__)
        if (is_k16) {
            const size_t wmma_stride = matrix.cols / 4u + (matrix.cols / 32u) * (gemv_q8_needs_sum(matrix.kind) ? 2u : 1u);
            const bool can_wmma = steps >= 5u && d.q8_wmma && d.q8_stage &&
                                  d.stream != d.side_stream && d.stream != d.helper_stream &&
                                  (((steps + 15u) / 16u) * size_t(16u) * wmma_stride * 4u <= d.q8_stage_bytes);
            if (!can_wmma) {
                const size_t groups = matrix.cols / 32u;
                const size_t stride_words = ((groups * (gemv_q8_needs_sum(matrix.kind) ? 10u : 9u)) + 3u) & ~size_t(3u);
                const bool can_glb = d.q8_stage && d.stream != d.side_stream && d.stream != d.helper_stream;
                const size_t max_chunk = can_glb ? 4u : std::max<size_t>(1u, std::min<size_t>(4u, (24u * 1024u) / (stride_words * 4u)));
                if (steps > max_chunk) return false;
            }
        }
#else
        const size_t wmma_stride = matrix.cols / 4u + (matrix.cols / 32u) * (gemv_q8_needs_sum(matrix.kind) ? 2u : 1u);
        const bool can_wmma = steps >= 5u && d.q8_wmma && d.q8_stage &&
                              d.stream != d.side_stream && d.stream != d.helper_stream &&
                              (((steps + 15u) / 16u) * size_t(16u) * wmma_stride * 4u <= d.q8_stage_bytes);
        if (!can_wmma) {
            const size_t groups = matrix.cols / 32u;
            const size_t stride_words = ((groups * (gemv_q8_needs_sum(matrix.kind) ? 10u : 9u)) + 3u) & ~size_t(3u);
            const bool can_glb = d.q8_stage && d.stream != d.side_stream && d.stream != d.helper_stream;
            const size_t max_chunk = can_glb ? 4u : std::max<size_t>(1u, std::min<size_t>(4u, (24u * 1024u) / (stride_words * 4u)));
            if (steps > max_chunk) return false;
        }
#endif
    }
    if (steps > size_t(gemv_wide_vectors)) {
        return gemv_q8_wide_try(d, &matrix, 1, input, output, steps, matrix.cols, matrix.rows, &tail, min_lanes);
    }
    unsigned lanes = gemv_lanes(matrix, input);
    size_t alignment = 0;
    if (lanes == 2 && min_lanes > 2 && matrix.cols / gemv_unit(matrix.kind, alignment) >= 32)
        lanes = std::min(32u, min_lanes);
    lanes = gemv_q8_lanes(d, matrix, lanes);
    if (!lanes || matrix.kind == 30) return false;
    FixedGemv list{};
    list.items[0] = {matrix, 0, lanes};
    list.count = 1;
    list.input_stride = uint32_t(matrix.cols);
    list.output_stride = uint32_t(matrix.rows);
    switch (steps) {
        case 2: return gemv_q8_launch<2>(d, list, input, output, &tail);
        case 3: return gemv_q8_launch<3>(d, list, input, output, &tail);
        case 4: return gemv_q8_launch<4>(d, list, input, output, &tail);
        case 5: return gemv_q8_launch<5>(d, list, input, output, &tail);
        case 6: return gemv_q8_launch<6>(d, list, input, output, &tail);
        case 7: return gemv_q8_launch<7>(d, list, input, output, &tail);
        case 8: return gemv_q8_launch<8>(d, list, input, output, &tail);
        default: return false;
    }
}

void gemv(Device& d, const Matrix* matrices, size_t count, const float* input, float* output,
          size_t vectors, size_t input_stride, size_t output_stride, const GemvResidual& residual,
          unsigned min_lanes) {
    if (!count || count > gemv_fixed_items || !vectors || vectors > size_t(gemv_wide_vectors) ||
        (vectors > 1 && (input_stride % 4 || !input_stride ||
                         input_stride > UINT32_MAX || output_stride > UINT32_MAX)) ||
        (residual.hidden && (count != 1 || (matrices[0].rows != Qwen38::hidden && matrices[0].rows != Qwen4::hidden) || !residual.mix)))
        throw std::runtime_error("invalid Straydog GEMV launch");
    FixedGemv list{};
    size_t waves = 0;
    for (size_t i = 0; i < count; ++i) {
        unsigned lanes = gemv_lanes(matrices[i], input);
        size_t alignment = 0;
        if (lanes == 2 && min_lanes > 2 && matrices[i].cols / gemv_unit(matrices[i].kind, alignment) >= 32)
            lanes = std::min(32u, min_lanes);
        lanes = gemv_q8_lanes(d, matrices[i], lanes);
        list.items[i] = {matrices[i], uint32_t(waves), lanes};
        waves += gemv_waves(matrices[i], lanes);
    }
    list.count = uint32_t(count); list.input_stride = uint32_t(input_stride); list.output_stride = uint32_t(output_stride);
    list.residual = residual;
    bool uniform = true;
    for (size_t i = 0; i < count; ++i)
        uniform &= list.items[i].lanes != 0 && list.items[i].matrix.kind == list.items[0].matrix.kind;
    bool any_q8_soa = false;
    bool any_k16_soa = false;
    int layout_tags[gemv_fixed_items]{};
    bool mixed_layouts = false;
    for (size_t i = 0; i < count; ++i) {
        const Matrix& m = list.items[i].matrix;
        if (dense_ptr_in_any_k16_soa(d, m.data)) {
            const bool k16_dev_ok =
#if defined(__HIPCC__)
                d.rdna4 && (d.q8_decode || d.q8_wide);
#else
                (d.q8_decode || d.q8_wide);
#endif
            if (!k16_dev_ok || !kquant_k16_kind(m.kind) || list.items[i].lanes == 0 ||
                !kquant_k16_is_soa_range(d, m.kind, m.data, m.rows, m.cols)) {
                throw std::runtime_error("Marlin-K16 SoA matrix cannot fall back to row-major GEMV");
            }
            any_k16_soa = true;
            layout_tags[i] = 2;
        } else if (!d.q4k_soa.empty() && q4k_ptr_in_soa(d, m.data)) {
            throw std::runtime_error("Q4_K SoA matrix cannot fall back to row-major GEMV");
        } else if (!d.q8_soa.empty() && q8_ptr_in_soa(d, m.data)) {
            const bool q8_dev_ok =
#if defined(__HIPCC__)
                d.rdna4 && (d.q8_decode || d.q8_wide);
#else
                d.cuda_q8_soa_enabled && (d.q8_decode || d.q8_wide);
#endif
            if (!q8_dev_ok || m.kind != 8 || list.items[i].lanes == 0 || !q8_is_soa_range(d, m.data, m.rows, m.cols)) {
                throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major GEMV");
            }
            any_q8_soa = true;
            layout_tags[i] = 1;
        }
        if (i > 0 && layout_tags[i] != layout_tags[0]) mixed_layouts = true;
    }
    const bool any_soa = any_q8_soa || any_k16_soa;
    if (uniform && mixed_layouts && count > 1 && !residual.hidden) {
        bool done_l[gemv_fixed_items]{};
        for (size_t i = 0; i < count; ++i) {
            if (done_l[i]) continue;
            Matrix grp[gemv_fixed_items];
            size_t n = 0;
            for (size_t j = i; j < count; ++j) {
                if (!done_l[j] && layout_tags[j] == layout_tags[i]) {
                    grp[n++] = matrices[j];
                    done_l[j] = true;
                }
            }
            gemv(d, grp, n, input, output, vectors, input_stride, output_stride, residual, min_lanes);
        }
        return;
    }
#if defined(__HIPCC__)
    const bool mixed_q8 = !uniform && !any_soa && gemv_q8_mixed_input(d, list, input, vectors);
#else
    // (or it goes whole to gemv_mixed_shared, or to the mixed Q8 kernel)
    const bool mixed_q8 = !any_soa && ((!uniform && gemv_q8_mixed_input(d, list, input, vectors)) ||
                          (vectors == 2 && gemv_mixed_shared_list(list, uniform) == 1));
#endif
    // (with the wide Q8 kernels, a list they cannot take whole is split for one vector too: a row then
    // takes the kernel of its kind whatever shares its launch, as a verification's rows do)
    if (!uniform && (vectors > 1 || d.q8_wide || any_soa) && !mixed_q8) {
        // The generic multi-vector kernel spills; one launch per (kind, layout) runs the same dots.
        bool aligned = true;
        for (size_t i = 0; i < count; ++i) aligned &= list.items[i].lanes != 0;
        if (aligned) {
            bool done[gemv_fixed_items]{};
            for (size_t i = 0; i < count; ++i) {
                if (done[i]) continue;
                Matrix group[gemv_fixed_items];
                size_t size = 0;
                for (size_t j = i; j < count; ++j)
                    if (!done[j] && matrices[j].kind == matrices[i].kind && layout_tags[j] == layout_tags[i]) {
                        group[size++] = matrices[j];
                        done[j] = true;
                    }
                gemv(d, group, size, input, output, vectors, input_stride, output_stride, {}, min_lanes);
            }
            return;
        }
    }
    const unsigned blocks = unsigned((waves + 7) / 8);
    switch (vectors) {
        case 1: gemv_launch<1>(d, list, blocks, uniform, input, output); break;
        case 2: gemv_launch<2>(d, list, blocks, uniform, input, output); break;
        case 3: gemv_launch<3>(d, list, blocks, uniform, input, output); break;
        case 4: gemv_launch<4>(d, list, blocks, uniform, input, output); break;
        default: {
            // Past four vectors, the kernels that share their weights' reads for them; other lists in two launches.
            const bool joined = (vectors == 5 ? gemv_launch_wide<5>(d, list, uniform, input, output) :
                                                       vectors == 6 ? gemv_launch_wide<6>(d, list, uniform, input, output) :
                                                       vectors == 7 ? gemv_launch_wide<7>(d, list, uniform, input, output) :
                                                                      gemv_launch_wide<8>(d, list, uniform, input, output));
            if (joined) break;
            const size_t first = size_t(gemv_max_vectors);
            gemv(d, matrices, count, input, output, first, input_stride, output_stride, residual, min_lanes);
            GemvResidual rest = residual;
            if (rest.hidden) { rest.hidden += first * rest.hidden_stride; rest.mix += first * rest.mix_stride; }
            if (rest.gate) rest.gate += first;
            Matrix next_mats[gemv_fixed_items];
            for (size_t i = 0; i < count; ++i) {
                next_mats[i] = matrices[i];
                if (!output_stride) next_mats[i].output_offset += first * matrices[i].rows;
            }
            gemv(d, next_mats, count, input + first * input_stride,
                 (output && output_stride) ? output + first * output_stride : output, vectors - first, input_stride,
                 output_stride, rest, min_lanes);
            return;
        }
    }
    check(hipGetLastError());
}

// Qwen4 multi-row GEMV supporting up to 64 vectors (`qwen_verify_max`):
// - `vectors <= 8`: dispatches directly to `gemv()`.
// - `9..=64`: attempts 1-read wide Q8 SoA/WMMA (including `GemvResidual`); for mixed-kind lists
//   without residual (e.g. DeltaNet QKV/Gate Q8 + tiny BF16 beta/alpha), splits the Q8 subset
//   into 1-read wide dispatch and runs only the non-Q8 subset through the 8-row chunk loop.
void gemv_qwen(Device& d, const Matrix* matrices, size_t count, const float* input, float* output,
               size_t vectors, size_t input_stride, size_t output_stride,
               const GemvResidual& residual, unsigned min_lanes) {
    if (vectors <= size_t(gemv_wide_vectors)) {
        gemv(d, matrices, count, input, output, vectors, input_stride, output_stride, residual, min_lanes);
        return;
    }
    if (vectors > 64 || !input_stride || !count || count > gemv_fixed_items)
        throw std::runtime_error("invalid Straydog Qwen GEMV launch");
    auto run_chunks = [&](const Matrix* mats, size_t n) {
        for (size_t off = 0; off < vectors; off += size_t(gemv_wide_vectors)) {
            const size_t chunk = std::min<size_t>(size_t(gemv_wide_vectors), vectors - off);
            GemvResidual res_off = residual;
            if (res_off.hidden) {
                res_off.hidden += off * res_off.hidden_stride;
                res_off.mix += off * res_off.mix_stride;
            }
            if (res_off.gate) res_off.gate += off;
            Matrix next_mats[gemv_fixed_items];
            for (size_t i = 0; i < n; ++i) {
                next_mats[i] = mats[i];
                if (!output_stride) next_mats[i].output_offset += off * mats[i].rows;
            }
            gemv(d, next_mats, n, input + off * input_stride,
                 (output && output_stride) ? output + off * output_stride : output,
                 chunk, input_stride, output_stride, res_off, min_lanes);
        }
    };
    if (gemv_q8_wide_try(d, matrices, count, input, output, vectors, input_stride, output_stride, nullptr, min_lanes, residual)) {
        return;
    }
    if (!residual.hidden && count > 1) {
        Matrix q8_mats[gemv_fixed_items], other_mats[gemv_fixed_items];
        size_t q8_n = 0, other_n = 0;
        for (size_t i = 0; i < count; ++i) {
            if (gemv_q8_wide_item_ok(d, matrices[i], input, vectors, input_stride, output_stride, min_lanes))
                q8_mats[q8_n++] = matrices[i];
            else
                other_mats[other_n++] = matrices[i];
        }
        if (q8_n > 0 && other_n > 0 &&
            gemv_q8_wide_try(d, q8_mats, q8_n, input, output, vectors, input_stride, output_stride, nullptr, min_lanes)) {
            run_chunks(other_mats, other_n);
            return;
        }
    }
    run_chunks(matrices, count);
}
