#pragma once
// Direct quantized FP16 WMMA / Tensor-Core dense linear for small-batch passes (1 <= steps <= 16)
// across Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), and IQ4_XS (23).
// Eliminates scratch weight expansion and F16 weight bloat for DFlash2 (block_size = 16) and wide
// speculative verify (DFlash2 8..15) on RDNA4 (gfx1200/gfx1201) and CUDA (sm_80+).
// Included inside namespace sdgpu; implemented in muse_glimmer.cu so kernels.cpp stays fast to compile.

inline bool dense_q_wmma_supported_kind(int kind) {
    return kind == 8 || kind == 12 || kind == 13 || kind == 14 || kind == 23;
}

inline size_t dense_q_wmma_min_steps() {
    static const size_t cached = []() -> size_t {
        const char* env = std::getenv("STRAYDOG_WMMA_MIN_STEPS");
        if (env && *env) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 2 && v <= 16) return size_t(v);
        }
        return 9;
    }();
    return cached;
}

bool launch_dense_q_wmma(Device& d, const Matrix& m, const float* input, size_t input_stride,
                         size_t steps, float* output, size_t output_stride,
                         const LinkTail* tail = nullptr);
