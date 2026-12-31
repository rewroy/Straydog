// Bitwise-exact lanes-wave INT8 WMMA GEMV kernels for wide speculative verification (5..16 vectors),
// compiled as its own translation unit in parallel with gemv_a.cu and gemv_b.cu so existing scalar
// Q8 decode kernels keep their exact register allocation and compile time stays flat.
#include "core.hpp"
#include "q4k_soa_common.hpp"
namespace sdgpu {
#include "gemv_common.hpp"
#include "gemv_q8_wmma.hpp"

template void launch_gemv_q8_wmma<8>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
template void launch_gemv_q8_wmma<12>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
template void launch_gemv_q8_wmma<13>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
template void launch_gemv_q8_wmma<14>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
template void launch_gemv_q8_wmma<23>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);

template void launch_gemv_q8_wmma_soa<12, int(MATRIX_LAYOUT_KQUANT_K16)>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*, bool);
template void launch_gemv_q8_wmma_soa<13, int(MATRIX_LAYOUT_KQUANT_K16)>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*, bool);
template void launch_gemv_q8_wmma_soa<14, int(MATRIX_LAYOUT_KQUANT_K16)>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*, bool);
#if !defined(__HIPCC__)
template void launch_gemv_q8_wmma_soa<8, int(MATRIX_LAYOUT_Q8_SOA16)>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*, bool);
#endif
} // namespace sdgpu
