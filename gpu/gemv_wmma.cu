// Bitwise-exact lanes-wave INT8 WMMA GEMV kernels for wide speculative verification (5..16 vectors),
// compiled as its own translation unit in parallel with gemv_a.cu and gemv_b.cu so existing scalar
// Q8 decode kernels keep their exact register allocation and compile time stays flat.
#include "core.hpp"
namespace sdgpu {
#include "gemv_common.hpp"
#include "gemv_q8_wmma.hpp"

template void launch_gemv_q8_wmma<8>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
template void launch_gemv_q8_wmma<12>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
template void launch_gemv_q8_wmma<13>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
template void launch_gemv_q8_wmma<14>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
template void launch_gemv_q8_wmma<23>(hipStream_t, const FixedGemv&, const float*, size_t, uint32_t*, float*, const LinkTail*);
} // namespace sdgpu
