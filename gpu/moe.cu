// The experts: the kernels of a layer's routed and shared experts and the host code that runs them, in one translation unit (moe_gemm_cuda.hpp,
// experts.hpp, resident_moe.hpp, resident_expert_q8.hpp, with the grouped GEMM's and the mixture's kernels they launch). kernels.cpp calls it through the
// declarations of the *_common.hpp headers, which also hold the types and device functions the two units share. A kernel is defined here and nowhere
// else; the launches the other units make of these kernels are the functions at the end.
#include "core.hpp"
#include "q4k_soa_common.hpp"
namespace sdgpu {
#include "phase_profile_common.hpp"
#include "host_io_common.hpp"
#include "peer_common.hpp"
#include "link_tail_common.hpp"
#include "gemv_common.hpp"
#include "expert_soa_common.hpp"
#include "resident_soa_common.hpp"
#include "graph_cache_common.hpp"
#include "hyperconnection_common.hpp"
#include "grouped_gemm_common.hpp"
#include "hybrid_slots_common.hpp"
// (ops.hpp's check of a range against the device's allocations)
void op_span(Device& d, const void* pointer, size_t bytes, const char* what);
#include "grouped_gemm.hpp"
#include "mixture_of_experts_common.hpp"
#include "mixture_of_experts.hpp"
#include "moe_gemm.hpp"
#if !defined(__HIPCC__)
#include "moe_gemm_cuda.hpp"
#endif
#include "resident_moe.hpp"
#include "experts.hpp"

SD_IQ_GRIDS_UPLOAD(iq_grids_upload_moe)
void launch_moe_product(int model, unsigned blocks, hipStream_t stream, const float* gate_up, size_t routes, float* product) {
    with_qwen_model(model, [&](auto m) { moe_product<decltype(m)><<<blocks, 256, 0, stream>>>(gate_up, routes, product); });
}
void launch_resident_route(int model, unsigned blocks, hipStream_t stream, const float* scores, const float* mix, size_t experts, int32_t* selected,
                           float* probabilities, size_t row_stride, size_t mix_stride, const float* router_bias, const uint8_t* active_mask) {
    with_qwen_model(model, [&](auto m) {
        resident_route<decltype(m)><<<blocks, 256, 0, stream>>>(scores, mix, experts, selected, probabilities, row_stride, mix_stride,
                                                                nullptr, 0, nullptr, router_bias, active_mask);
    });
}
const void* resident_expert_gemv_function(int model) {
    return with_qwen_model(model, [](auto m) { return reinterpret_cast<const void*>(&resident_expert_gemv<decltype(m)>); });
}
const void* resident_expert_gemv_kind_22_function(int model) {
    return with_qwen_model(model, [](auto m) { return reinterpret_cast<const void*>(&resident_expert_gemv_kind<decltype(m), 22>); });
}
// The entries resident_moe_common.hpp declares for a model, compiled for each Qwen model.
#define SD_MOE_ENTRIES(M) \
    template void resident_expert_launch<M>(Device&, const ResidentMoe&, const MoeGroup*, const int32_t*, bool, const float*, float*, size_t, size_t, \
                                            size_t, bool, const uint8_t*, uint64_t, const int32_t*, unsigned); \
    template TokenMoe token_moe<M>(Device&, void*, size_t); \
    template void moe_tokens_experts<M>(Device&, const TokenMoe&, size_t, const float*, size_t, const E2BatchMeta*); \
    template void moe_tokens<M>(Device&, void*, size_t, const float*, size_t, float*, const E2BatchMeta*); \
    template StepMoe step_moe<M>(Device&, void*, size_t); \
    template void moe_steps_route<M>(Device&, const StepMoe&, size_t, const float*); \
    template void moe_steps_compute<M>(Device&, const StepMoe&, size_t, const float*); \
    template void resident_moe<M>(Device&, void*, size_t, const float*, float*, bool); \
    template void resident_moe_parts<M>(Device&, void*, size_t, size_t, const float*, float*);
SD_MOE_ENTRIES(Qwen38)
SD_MOE_ENTRIES(Qwen4)
#if !defined(__HIPCC__)
#define SD_MOE_CUDA_ENTRIES(M) \
    template bool resident_expert_kq8_fused_takes<M>(const Device&, const ResidentMoe&, const float*, size_t, size_t, bool, const uint8_t*, uint64_t, unsigned); \
    template bool resident_expert_kq8_fused_launch<M>(Device&, const ResidentMoe&, const MoeGroup*, const int32_t*, const float*, float*, size_t, size_t, \
                                                      size_t, bool, const uint8_t*, uint64_t, const int32_t*, unsigned); \
    template bool resident_expert_down_kq8_takes<M>(const Device&, const ResidentMoe&, const float*, size_t, size_t, const uint8_t*, uint64_t, unsigned); \
    template bool resident_expert_down_kq8_launch<M>(Device&, const ResidentMoe&, const MoeGroup*, const int32_t*, const float*, float*, size_t, size_t, \
                                                     size_t, const uint8_t*, uint64_t, const int32_t*, unsigned);
SD_MOE_CUDA_ENTRIES(Qwen38)
SD_MOE_CUDA_ENTRIES(Qwen4)
#undef SD_MOE_CUDA_ENTRIES
#endif
#undef SD_MOE_ENTRIES
} // namespace sdgpu
using namespace sdgpu;
#include "moe_prefill.hpp"

// A function that throws keeps C++ linkage: outside this block, or in extern "C++" within it.
// MSVC (/EHsc) takes a C function for one that never throws, and drops the catch around its call.
extern "C" {

// ---- A wave of experts in slots through the RDNA4 grouped WMMA kernels (DeepSeek's prefill) ----
// Expert i's slot at bases[i] holds gate and up (ffn_share rows of `width` each, gate_bytes apart)
// then down (hidden_share rows of `ffn`); its routes are the grouped rows firsts[i]..+counts[i].
// The weights decode straight into FP16 WMMA fragments: none is expanded into VRAM first.
#if defined(__HIPCC__)
// The wave's group and tile lists, uploaded into `tables` (stream-ordered); the tiles' count, and
// the grouped rows the wave covers (`rows_out`). Every slot is checked against its allocation;
// the experts' grouped rows follow one another from 0, without gaps or overlaps.
static unsigned slot_moe_tables(Device& d, const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
                                uint64_t experts, uint64_t gate_bytes, const int* kinds, uint64_t width, uint64_t ffn_share,
                                uint64_t ffn, uint64_t hidden_share, void* tables, uint64_t table_bytes, MoeGroup*& groups,
                                MoeTile*& tiles, size_t& rows_out) {
    if (!bases || !firsts || !counts || !kinds || !experts || experts > 4096 || !tables || !width || !ffn_share || !ffn ||
        !hidden_share || ffn_share > ffn)
        throw std::runtime_error("invalid Straydog slot experts");
    const size_t gate_rows = matrix_row_bytes(kinds[0], size_t(width)), up_rows = matrix_row_bytes(kinds[1], size_t(width));
    const size_t down_bytes = size_t(hidden_share) * matrix_row_bytes(kinds[2], size_t(ffn));
    if (gate_bytes < size_t(ffn_share) * std::max(gate_rows, up_rows)) throw std::runtime_error("Straydog slot expert roles overlap");
    std::vector<MoeGroup> list(experts);
    std::vector<MoeTile> tile_list;
    size_t next = 0;
    for (size_t i = 0; i < experts; ++i) {
        const auto* base = reinterpret_cast<const uint8_t*>(bases[i]);
        if (!base || firsts[i] != next || !counts[i]) throw std::runtime_error("invalid Straydog slot expert routes");
        next += counts[i];
        op_span(d, base, size_t(2 * gate_bytes) + down_bytes, "a slot expert");
        if (soa_range_overlaps_any(d, base, size_t(2 * gate_bytes) + down_bytes))
            throw std::runtime_error("SoA-repacked buffer cannot be used in slot_moe_tables");
        list[i].weights[0] = {base, matrix_row_bytes(kinds[0], size_t(width)), size_t(ffn_share), size_t(width), 0, 0, 0, kinds[0]};
        list[i].weights[1] = {base + gate_bytes, matrix_row_bytes(kinds[1], size_t(width)), size_t(ffn_share), size_t(width), 0, 0, 0,
                              kinds[1]};
        list[i].weights[2] = {base + 2 * gate_bytes, matrix_row_bytes(kinds[2], size_t(ffn)), size_t(hidden_share), size_t(ffn), 0, 0,
                              0, kinds[2]};
        list[i].first = firsts[i];
        list[i].count = counts[i];
        list[i].half = 1;
        for (uint32_t row = 0; row < counts[i]; row += moe_block_m) tile_list.push_back({uint32_t(i), row});
    }
    rows_out = next;
    const size_t group_bytes = (experts * sizeof(MoeGroup) + 255) & ~size_t(255);
    if (group_bytes + tile_list.size() * sizeof(MoeTile) > table_bytes) throw std::runtime_error("Straydog slot expert tables overflow");
    op_span(d, tables, size_t(table_bytes), "slot expert tables");
    groups = static_cast<MoeGroup*>(tables);
    tiles = reinterpret_cast<MoeTile*>(static_cast<uint8_t*>(tables) + group_bytes);
    upload(d, groups, list.data(), experts * sizeof(MoeGroup));
    if (!tile_list.empty()) upload(d, tiles, tile_list.data(), tile_list.size() * sizeof(MoeTile));
    return unsigned(tile_list.size());
}

#endif

int sd_slot_moe_supported(void* handle, const int* kinds, uint64_t width, uint64_t ffn_share, uint64_t ffn, uint64_t hidden_share) {
    try {
#if defined(__HIPCC__)
        const auto& value = device(handle);
        const MoeShape gate{uint32_t(width), uint32_t(ffn_share), 1}, down{uint32_t(hidden_share), uint32_t(ffn), 1};
        return value.rdna4 && kinds && moe_shape_fits(gate) && moe_shape_fits(down) && moe_gate_up_unit(kinds[0], kinds[1], gate) &&
               moe_down_unit(kinds[2], down) ? 1 : 0;
#else
        (void)handle; (void)kinds; (void)width; (void)ffn_share; (void)ffn; (void)hidden_share;
        return 0;
#endif
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_slot_moe_gate_up(void* handle, const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts, uint64_t experts,
                           uint64_t gate_bytes, const int* kinds, uint64_t width, uint64_t ffn_share, uint64_t ffn,
                           uint64_t hidden_share, const int32_t* rows, uint64_t steps, const void* input, float clamp,
                           const float* weights, void* product, void* tables, uint64_t table_bytes) {
    SD_OP_BEGIN
#if defined(__HIPCC__)
    const MoeShape shape{uint32_t(width), uint32_t(ffn_share), 1};
    const int unit = moe_gate_up_unit(kinds ? kinds[0] : 0, kinds ? kinds[1] : 0, shape);
    if (!value.rdna4 || !moe_shape_fits(shape) || !unit || !rows || !input || !product || !steps)
        throw std::runtime_error("invalid Straydog slot expert gate/up");
    op_span(value, input, size_t(steps * width) * 2, "slot expert inputs");
    MoeGroup* groups = nullptr;
    MoeTile* tiles = nullptr;
    size_t grouped = 0;
    const unsigned count = slot_moe_tables(value, bases, firsts, counts, experts, gate_bytes, kinds, width, ffn_share, ffn, hidden_share,
                                           tables, table_bytes, groups, tiles, grouped);
    // (each route's row of the input is the kernel's to bound: device data, as op_gather's rows)
    op_span(value, rows, grouped * 4, "slot expert routes");
    if (weights) op_span(value, weights, grouped * 4, "slot expert route weights");
    op_span(value, product, grouped * size_t(ffn_share) * 2, "slot expert products");
    if (count) {
        #define SD_GATE_UP(format) case format: moe_gate_up_wmma<format, true, 0, 0, 0, true><<<dim3(shape.ffn / (64 * moe_wave_n), count), 256, 0, \
            value.stream>>>(groups, tiles, rows, size_t(steps), shape, static_cast<const _Float16*>(input), static_cast<_Float16*>(product), \
            nullptr, 0, false, nullptr, clamp, weights); break;
        switch (unit) { SD_MOE_UNITS(SD_GATE_UP) }
        #undef SD_GATE_UP
    }
#else
    (void)value; (void)bases; (void)firsts; (void)counts; (void)experts; (void)gate_bytes; (void)kinds; (void)width; (void)ffn_share;
    (void)ffn; (void)hidden_share; (void)rows; (void)steps; (void)input; (void)clamp; (void)weights; (void)product; (void)tables;
    (void)table_bytes;
    throw std::runtime_error("the grouped expert GEMM is RDNA4's");
#endif
    SD_OP_END
}

int sd_op_slot_moe_down(void* handle, const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts, uint64_t experts,
                        uint64_t gate_bytes, const int* kinds, uint64_t width, uint64_t ffn_share, uint64_t ffn, uint64_t hidden_share,
                        const void* product, float* outputs, uint64_t out_stride, void* tables, uint64_t table_bytes) {
    SD_OP_BEGIN
#if defined(__HIPCC__)
    const MoeShape shape{uint32_t(hidden_share), uint32_t(ffn), 1};
    const int unit = moe_down_unit(kinds ? kinds[2] : 0, shape);
    if (!value.rdna4 || !moe_shape_fits(shape) || !unit || !product || !outputs || out_stride < hidden_share)
        throw std::runtime_error("invalid Straydog slot expert down");
    MoeGroup* groups = nullptr;
    MoeTile* tiles = nullptr;
    size_t grouped = 0;
    const unsigned count = slot_moe_tables(value, bases, firsts, counts, experts, gate_bytes, kinds, width, ffn_share, ffn, hidden_share,
                                           tables, table_bytes, groups, tiles, grouped);
    op_span(value, product, grouped * size_t(ffn) * 2, "slot expert products");
    op_span(value, outputs, ((grouped - 1) * size_t(out_stride) + size_t(hidden_share)) * 4, "slot expert outputs");
    if (count) {
        #define SD_DOWN(format) case format: moe_down_wmma<format><<<dim3(shape.hidden / (128 * moe_wave_n), count), 256, 0, \
            value.stream>>>(groups, tiles, nullptr, shape, static_cast<const _Float16*>(product), outputs, nullptr, 0, false, \
            size_t(out_stride)); break;
        switch (unit) { SD_MOE_UNITS(SD_DOWN) }
        #undef SD_DOWN
    }
#else
    (void)value; (void)bases; (void)firsts; (void)counts; (void)experts; (void)gate_bytes; (void)kinds; (void)width; (void)ffn_share;
    (void)ffn; (void)hidden_share; (void)product; (void)outputs; (void)out_stride; (void)tables; (void)table_bytes;
    throw std::runtime_error("the grouped expert GEMM is RDNA4's");
#endif
    SD_OP_END
}


int sd_op_half_values(void* handle, const float* input, uint64_t values, void* output) {
    SD_OP_BEGIN
#if defined(__HIPCC__)
    if (!input || !output || !values || values % 4) throw std::runtime_error("invalid Straydog half conversion");
    op_span(value, input, size_t(values) * 4, "values to round");
    op_span(value, output, size_t(values) * 2, "rounded values");
    moe_input_half<<<unsigned((values / 4 + 255) / 256), 256, 0, value.stream>>>(size_t(values), input, static_cast<_Float16*>(output));
#else
    (void)value; (void)input; (void)values; (void)output;
    throw std::runtime_error("FP16 rounding is RDNA4's here");
#endif
    SD_OP_END
}

// Tests: `rows` x `cols` of `weights` (Q8_0, Q4_K, Q5_K or Q6_K) to FP16 into `output` as a prompt batch's expert GEMMs decode them,
// sixteen values a thread (moe_store16; CUDA); waited for.
int sd_test_expert_expand(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, void* output) {
    SD_OP_BEGIN
#if defined(__HIPCC__)
    (void)value; (void)weights; (void)kind; (void)rows; (void)cols; (void)output;
    throw std::runtime_error("the expert GEMMs' sixteen-value decode is CUDA's");
#else
    if (!weights || !output || !rows || !cols || cols % 16 || (kind != 8 && kind != 12 && kind != 13 && kind != 14))
        throw std::runtime_error("invalid expert expansion test");
    const Matrix matrix{static_cast<const uint8_t*>(weights), matrix_row_bytes(kind, size_t(cols)), size_t(rows), size_t(cols), 0, 0, 0, kind};
    if (soa_range_overlaps_any(value, matrix.data, size_t(rows) * matrix.row_bytes))
        throw std::runtime_error("SoA-repacked buffer cannot be passed to sd_test_expert_expand");
    const unsigned blocks = unsigned(std::min<uint64_t>((rows * cols / 16 + 255) / 256, 4096));
    __half* out = static_cast<__half*>(output);
    switch (kind) {
        case 8: moe_test_expand<8><<<blocks, 256, 0, value.stream>>>(matrix, out); break;
        case 12: moe_test_expand<12><<<blocks, 256, 0, value.stream>>>(matrix, out); break;
        case 13: moe_test_expand<13><<<blocks, 256, 0, value.stream>>>(matrix, out); break;
        default: moe_test_expand<14><<<blocks, 256, 0, value.stream>>>(matrix, out); break;
    }
    check(hipGetLastError());
    check(hipStreamSynchronize(value.stream));
#endif
    SD_OP_END
}

extern "C++" {
__global__ void test_expert_soa_weight_k16_kernel(Matrix m, __half* out) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = m.rows * m.cols;
    if (idx < total) {
        out[idx] = __float2half_rn(expert_soa_weight(m, idx / m.cols, idx % m.cols));
    }
}
#if !defined(__HIPCC__)
__global__ void test_moe_store16_k16_kernel(Matrix m, __half* out) {
    const size_t units = m.rows * (m.cols / 16);
    for (size_t u = size_t(blockIdx.x) * blockDim.x + threadIdx.x; u < units; u += size_t(gridDim.x) * blockDim.x) {
        const size_t row = u / (m.cols / 16), k0 = (u % (m.cols / 16)) * 16;
        moe_store16<0, true>(m, row, k0, out + row * m.cols + k0);
    }
}
#endif
} // extern "C++"

// Tests (Phase 2-1): verify all host-side MoE layout==3 fail-closed guards (expert_q8_taken,
// resident_check_no_k16, resident_gate_up_q8_*, and CUDA resident_expert_kq8_fused_* / down_kq8_*)
// and decode k16_weights via expert_soa_weight(layout=3) into out_soa_f16 (plus CUDA moe_store16<0, true>
// into distinct out_store16_f16 when non-null) for independent 0-ULP comparisons.
int sd_test_kquant_k16_moe_guards(void* handle, const void* k16_weights, int kind, uint64_t rows, uint64_t cols,
                                  void* out_soa_f16, void* out_store16_f16) {
    SD_OP_BEGIN
    if (!k16_weights || !out_soa_f16 || !kquant_k16_kind(kind) || !rows || (rows % K16_TILE_ROWS) != 0 || !cols || (cols % 256) != 0)
        throw std::runtime_error("invalid K16 MoE guard test parameters");
    const auto* wptr = static_cast<const uint8_t*>(k16_weights);
    if (!kquant_k16_is_soa_range(value, kind, wptr, size_t(rows), size_t(cols)))
        throw std::runtime_error("k16_weights is not a registered Marlin-K16 SoA matrix");

    const size_t rb = matrix_row_bytes(kind, size_t(cols));
    Matrix mk16{wptr, rb, size_t(rows), size_t(cols), 0, 0, 0, kind, MATRIX_LAYOUT_KQUANT_K16};
    if (expert_q8_taken(mk16, mk16))
        throw std::runtime_error("expert_q8_taken must reject Marlin-K16 (layout=3)");

    // Construct a synthetic Qwen4 ResidentMoe with layout==3 to exercise all MoE host guards.
    ResidentMoe plan{};
    plan.experts = 1;
    plan.shared = false;
    plan.weights.resize(3);
    const size_t gu_rb = matrix_row_bytes(kind, Qwen4::hidden);
    const size_t dn_rb = matrix_row_bytes(kind, Qwen4::ffn);
    plan.weights[0] = Matrix{wptr, gu_rb, Qwen4::ffn, Qwen4::hidden, 0, 0, 0, kind, MATRIX_LAYOUT_KQUANT_K16};
    plan.weights[1] = Matrix{wptr, gu_rb, Qwen4::ffn, Qwen4::hidden, 0, 0, 0, kind, MATRIX_LAYOUT_KQUANT_K16};
    plan.weights[2] = Matrix{wptr, dn_rb, Qwen4::hidden, Qwen4::ffn, 0, 0, 0, kind, MATRIX_LAYOUT_KQUANT_K16};

    auto expect_throw = [&](auto fn, const char* what) {
        bool threw = false;
        try { fn(); } catch (const std::runtime_error&) { threw = true; }
        if (!threw) throw std::runtime_error(std::string("expected fail-closed throw in ") + what);
    };

    expect_throw([&]() { resident_check_no_k16(plan, true, false, "test_gu"); }, "resident_check_no_k16(gate_up)");
    expect_throw([&]() { resident_check_no_k16(plan, false, true, "test_dn"); }, "resident_check_no_k16(down)");

    // Verify resident_validate_k16 fail-closed throws (ineligible kinds, shared K16, mixed K16/native, hybrid K16).
    if (!expert_kquant_k16_eligible(kind, 0, Qwen4::ffn, Qwen4::hidden)) {
        expect_throw([&]() { (void)resident_validate_k16(plan, true, false, "test_val_gu"); }, "resident_validate_k16(ineligible gu)");
    }
    if (!expert_kquant_k16_eligible(kind, 2, Qwen4::hidden, Qwen4::ffn)) {
        expect_throw([&]() { (void)resident_validate_k16(plan, false, true, "test_val_dn"); }, "resident_validate_k16(ineligible dn)");
    }
    {
        ResidentMoe sh_p = plan;
        sh_p.shared = true;
        sh_p.weights.resize(6);
        sh_p.weights[0].layout = sh_p.weights[1].layout = sh_p.weights[2].layout = MATRIX_LAYOUT_NATIVE;
        sh_p.weights[3] = plan.weights[0]; sh_p.weights[4] = plan.weights[1]; sh_p.weights[5] = plan.weights[2];
        expect_throw([&]() { (void)resident_validate_k16(sh_p, true, false, "test_val_sh_gu"); }, "resident_validate_k16(shared gu)");
        expect_throw([&]() { (void)resident_validate_k16(sh_p, false, true, "test_val_sh_dn"); }, "resident_validate_k16(shared dn)");
    }
    {
        ResidentMoe mix_p = plan;
        mix_p.weights[1].layout = MATRIX_LAYOUT_NATIVE;
        expect_throw([&]() { (void)resident_validate_k16(mix_p, true, false, "test_val_mix"); }, "resident_validate_k16(unpaired gu)");
    }
    {
        ResidentMoe hyb_p = plan;
        hyb_p.hybrid = true;
        expect_throw([&]() { (void)resident_validate_k16(hyb_p, true, false, "test_val_hyb_gu"); }, "resident_validate_k16(hybrid gu)");
        expect_throw([&]() { (void)resident_validate_k16(hyb_p, false, true, "test_val_hyb_dn"); }, "resident_validate_k16(hybrid dn)");
    }
#if defined(__HIPCC__)
    // Verify HIP moe_expert_launch fail-closed throws on unsupported K16 combinations.
    {
        const MoeShape sh{uint32_t(Qwen4::hidden), uint32_t(Qwen4::ffn), uint32_t(Qwen4::top_k)};
        const MoeKinds rk{kind, kind, kind}, ck{8, 8, 8};
        if (!expert_kquant_k16_eligible(kind, 0, sh.ffn, sh.hidden)) {
            expect_throw([&]() {
                moe_expert_launch(value.stream, rk, ck, nullptr, nullptr, nullptr, 1, sh, nullptr, nullptr, nullptr, nullptr, 1, 0,
                                  MoeLayouts{MATRIX_LAYOUT_KQUANT_K16, MATRIX_LAYOUT_KQUANT_K16, 0});
            }, "moe_expert_launch(ineligible gu K16)");
        }
        if (!expert_kquant_k16_eligible(kind, 2, sh.hidden, sh.ffn)) {
            expect_throw([&]() {
                moe_expert_launch(value.stream, rk, ck, nullptr, nullptr, nullptr, 1, sh, nullptr, nullptr, nullptr, nullptr, 1, 0,
                                  MoeLayouts{0, 0, MATRIX_LAYOUT_KQUANT_K16});
            }, "moe_expert_launch(ineligible dn K16)");
        }
        expect_throw([&]() {
            moe_expert_launch(value.stream, rk, ck, nullptr, nullptr, nullptr, 1, sh, nullptr, nullptr, nullptr, nullptr, 1, 0,
                              MoeLayouts{MATRIX_LAYOUT_KQUANT_K16, 0, 0});
        }, "moe_expert_launch(unpaired gu K16)");
        expect_throw([&]() {
            moe_expert_launch(value.stream, rk, ck, nullptr, nullptr, nullptr, 1, sh, nullptr, nullptr, nullptr, nullptr, 2, 1,
                              MoeLayouts{0, 0, 0}, MoeLayouts{MATRIX_LAYOUT_KQUANT_K16, MATRIX_LAYOUT_KQUANT_K16, 0});
        }, "moe_expert_launch(shared K16)");
    }
#endif
    const float* aligned_dummy_in = reinterpret_cast<const float*>(uintptr_t(256));
    if (resident_gate_up_q8_takes<Qwen4>(value, plan, aligned_dummy_in, 1, Qwen4::hidden))
        throw std::runtime_error("resident_gate_up_q8_takes must return false on layout=3");
    expect_throw([&]() {
        resident_gate_up_q8_launch<Qwen4>(value, plan, nullptr, nullptr, ExpertGemv{}, aligned_dummy_in, nullptr, 1, Qwen4::hidden, 0);
    }, "resident_gate_up_q8_launch");
#if !defined(__HIPCC__)
    // Phase 2-2: CUDA fused K-quant kernels accept eligible routed K16 (gate/up: 12/13, down: 13/14),
    // and must fail closed on ineligible kinds (Q6_K gate/up, Q4_K down), shared K16, and mixed layouts.
    if (!expert_kquant_k16_eligible(kind, 0, Qwen4::ffn, Qwen4::hidden)) {
        if (resident_expert_kq8_fused_takes<Qwen4>(value, plan, aligned_dummy_in, 1, Qwen4::hidden, false, nullptr, 0, 0))
            throw std::runtime_error("resident_expert_kq8_fused_takes must reject ineligible K16 gate/up kind");
        expect_throw([&]() {
            resident_expert_kq8_fused_launch<Qwen4>(value, plan, nullptr, nullptr, aligned_dummy_in, nullptr, 1, Qwen4::hidden, 0, false, nullptr, 0, nullptr, 0);
        }, "resident_expert_kq8_fused_launch(ineligible kind)");
    }
    if (!expert_kquant_k16_eligible(kind, 2, Qwen4::hidden, Qwen4::ffn)) {
        if (resident_expert_down_kq8_takes<Qwen4>(value, plan, aligned_dummy_in, 1, (Qwen4::top_k + 1) * Qwen4::ffn, nullptr, 0, 0))
            throw std::runtime_error("resident_expert_down_kq8_takes must reject ineligible K16 down kind");
        expect_throw([&]() {
            resident_expert_down_kq8_launch<Qwen4>(value, plan, nullptr, nullptr, aligned_dummy_in, nullptr, 1, (Qwen4::top_k + 1) * Qwen4::ffn, 0, nullptr, 0, nullptr, 0);
        }, "resident_expert_down_kq8_launch(ineligible kind)");
    }
    // Shared expert K16 must always be rejected on both gate/up and down.
    ResidentMoe shared_k16_plan = plan;
    shared_k16_plan.shared = true;
    shared_k16_plan.weights.resize(6);
    shared_k16_plan.weights[0].layout = MATRIX_LAYOUT_NATIVE;
    shared_k16_plan.weights[1].layout = MATRIX_LAYOUT_NATIVE;
    shared_k16_plan.weights[2].layout = MATRIX_LAYOUT_NATIVE;
    shared_k16_plan.weights[3] = plan.weights[0];
    shared_k16_plan.weights[4] = plan.weights[1];
    shared_k16_plan.weights[5] = plan.weights[2];
    if (resident_expert_kq8_fused_takes<Qwen4>(value, shared_k16_plan, aligned_dummy_in, 1, Qwen4::hidden, false, nullptr, 0, 0))
        throw std::runtime_error("resident_expert_kq8_fused_takes must reject shared K16");
    expect_throw([&]() {
        resident_expert_kq8_fused_launch<Qwen4>(value, shared_k16_plan, nullptr, nullptr, aligned_dummy_in, nullptr, 1, Qwen4::hidden, 0, false, nullptr, 0, nullptr, 0);
    }, "resident_expert_kq8_fused_launch(shared K16)");
    if (resident_expert_down_kq8_takes<Qwen4>(value, shared_k16_plan, aligned_dummy_in, 1, (Qwen4::top_k + 1) * Qwen4::ffn, nullptr, 0, 0))
        throw std::runtime_error("resident_expert_down_kq8_takes must reject shared K16");
    expect_throw([&]() {
        resident_expert_down_kq8_launch<Qwen4>(value, shared_k16_plan, nullptr, nullptr, aligned_dummy_in, nullptr, 1, (Qwen4::top_k + 1) * Qwen4::ffn, 0, nullptr, 0, nullptr, 0);
    }, "resident_expert_down_kq8_launch(shared K16)");
    // Mixed gate (K16) + up (native) must fail closed.
    ResidentMoe mixed_plan = plan;
    mixed_plan.weights[1].layout = MATRIX_LAYOUT_NATIVE;
    expect_throw([&]() {
        resident_expert_kq8_fused_launch<Qwen4>(value, mixed_plan, nullptr, nullptr, aligned_dummy_in, nullptr, 1, Qwen4::hidden, 0, false, nullptr, 0, nullptr, 0);
    }, "resident_expert_kq8_fused_launch(mixed K16/native)");
#endif

    // Verify expert_soa_weight(layout=3) -> kquant_k16_weight_dyn (and CUDA moe_store16<0, true> into separate output) on GPU.
    const size_t total = size_t(rows) * size_t(cols);
    test_expert_soa_weight_k16_kernel<<<unsigned((total + 255) / 256), 256, 0, value.stream>>>(mk16, static_cast<__half*>(out_soa_f16));
    check(hipGetLastError());
#if !defined(__HIPCC__)
    if (out_store16_f16) {
        const unsigned mblocks = unsigned(std::min<size_t>((total / 16 + 255) / 256, 4096));
        test_moe_store16_k16_kernel<<<mblocks, 256, 0, value.stream>>>(mk16, static_cast<__half*>(out_store16_f16));
        check(hipGetLastError());
    }
#else
    (void)out_store16_f16;
#endif
    check(hipStreamSynchronize(value.stream));
    SD_OP_END
}

int sd_expert_repack_bytes(void* handle, uint64_t* bytes_out) {
    SD_OP_BEGIN
    if (!bytes_out) throw std::runtime_error("invalid sd_expert_repack_bytes output pointer");
    *bytes_out = value.expert_repack_bytes;
    SD_OP_END
}

int sd_test_resident_moe_tokens(void* handle, void* plan, uint64_t tokens, const float* input_dev, uint64_t input_stride, float* hidden_dev) {
    SD_OP_BEGIN
    if (!plan || !tokens || !input_dev || !hidden_dev) throw std::runtime_error("invalid sd_test_resident_moe_tokens parameters");
    const size_t H = with_qwen_model(value.qwen_model, [](auto m) { return size_t(decltype(m)::hidden); });
    const size_t eff_stride = input_stride ? size_t(input_stride) : (H + 4u);
    op_span(value, input_dev, size_t(tokens) * eff_stride * sizeof(float), "moe tokens input");
    op_span(value, hidden_dev, size_t(tokens) * 4u * H * sizeof(float), "moe tokens hidden");
    moe_tokens(value, plan, size_t(tokens), input_dev, eff_stride, hidden_dev, nullptr);
    check(hipStreamSynchronize(value.stream));
    SD_OP_END
}

int sd_test_resident_moe_step(void* handle, void* plan, uint64_t steps, const float* input_host, float* output_host) {
    SD_OP_BEGIN
    if (!plan || !steps || !input_host || !output_host) throw std::runtime_error("invalid sd_test_resident_moe_step parameters");
    resident_moe(value, plan, size_t(steps), input_host, output_host, false);
    SD_OP_END
}
} // extern C
