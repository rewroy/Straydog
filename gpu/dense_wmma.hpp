#pragma once
// Direct FP16 / quantized FP16 WMMA / Tensor-Core dense linear helpers for small-batch DFlash2
// passes (1 <= steps <= 16) across F16 (1), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), and IQ4_XS (23).
// Eliminates scratch weight expansion and F16 weight bloat on RDNA4 (gfx1200/gfx1201) and CUDA (sm_80+).
// Included inside namespace sdgpu; implemented in muse_glimmer.cu.

inline bool dense_q_wmma_supported_kind(int kind) {
    return kind == 1 || kind == 8 || kind == 12 || kind == 13 || kind == 14 || kind == 23;
}

inline size_t dense_q_wmma_col_align(int kind) {
    return (kind == 1 || kind == 8) ? 64 : 256;
}
