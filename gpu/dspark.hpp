// DSpark head orchestration over the existing BF16 GEMV, add and row argmax.
namespace sdgpu {
__global__ void dspark_features(const float* hidden, const void* w1, bool w1_q8, const int32_t* tokens,
                                size_t slot, size_t vocabulary, size_t rank, size_t width,
                                uint32_t anchor, const int32_t* anchor_at, float* features) { SD_KERNEL_ACQUIRE;
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col < width) features[col] = hidden[slot * width + col];
    else if (col < width + rank) {
        const int32_t previous = slot ? tokens[slot - 1] : anchor_at ? anchor_at[0] : int32_t(anchor);
        // Non-finite logits can give argmax -1. Never use it as a table index.
        const size_t at = col - width;
        if (previous < 0 || size_t(previous) >= vocabulary) features[col] = 0.0f;
        else if (w1_q8) {   // the row's 34-byte blocks of 32: an FP16 scale and 32 signed bytes
            const uint8_t* block = static_cast<const uint8_t*>(w1) + size_t(previous) * (rank / 32 * 34) + at / 32 * 34;
            features[col] = __half2float(*reinterpret_cast<const __half*>(block)) * float(int8_t(block[2 + at % 32]));
        } else features[col] = __uint_as_float(uint32_t(static_cast<const uint16_t*>(w1)[size_t(previous) * rank + at]) << 16);
    }
}
// Fused body-logit addition + chunked argmax (replaces dspark_add_kernel + row_argmax_chunks, saving a full-vocab pass).
__global__ void dspark_add_argmax_chunks(const float* body, const float* tail, size_t split, size_t count, float* out,
                                         float* best_values, uint32_t* best_indices) { SD_KERNEL_ACQUIRE;
    const size_t per = (count + argmax_chunks - 1) / argmax_chunks, first = blockIdx.x * per, last = std::min(count, first + per);
    float best = -INFINITY; uint32_t index = UINT32_MAX;
    for (size_t i = first + threadIdx.x; i < last; i += blockDim.x) {
        const float val = out[i] + (i < split ? body[i] : tail[i - split]);
        out[i] = val;
        if (val > best || (val == best && uint32_t(i) < index)) { best = val; index = uint32_t(i); }
    }
    __shared__ float shared_values[256]; __shared__ uint32_t shared_indices[256];
    argmax_reduce(best, index, shared_values, shared_indices);
    if (threadIdx.x == 0) { best_values[blockIdx.x] = best; best_indices[blockIdx.x] = index; }
}
// Fused body-logit addition + chunked Gumbel-max sampling (with optional online softmax max/sum for draw probability).
__global__ void dspark_add_sample_chunks(const float* body, const float* tail, size_t split, size_t count, float* out,
                                         const uint32_t* sample_at, uint32_t salt, float* best_values, uint32_t* best_indices,
                                         float* chunk_max, float* chunk_sum) { SD_KERNEL_ACQUIRE;
    const float inv_t = __uint_as_float(sample_at[0]);
    const uint64_t seed = uint64_t(sample_at[1]) | uint64_t(sample_at[2]) << 32;
    const size_t per = (count + argmax_chunks - 1) / argmax_chunks, first = blockIdx.x * per, last = std::min(count, first + per);
    float best = -INFINITY; uint32_t index = UINT32_MAX;
    float lmax = -INFINITY, lsum = 0.0f;
    for (size_t i = first + threadIdx.x; i < last; i += blockDim.x) {
        const float val = out[i] + (i < split ? body[i] : tail[i - split]);
        out[i] = val;
        const float scaled = val * inv_t;
        const float g = inv_t != 0.0f ? scaled + gumbel_noise(seed, salt, i) : val;
        if (g > best || (g == best && uint32_t(i) < index)) { best = g; index = uint32_t(i); }
        if (chunk_max) {
            if (scaled > lmax) { lsum = lsum * expf(lmax - scaled) + 1.0f; lmax = scaled; }
            else if (isfinite(scaled)) { lsum += expf(scaled - lmax); }
        }
    }
    __shared__ float shared_values[256]; __shared__ uint32_t shared_indices[256];
    argmax_reduce(best, index, shared_values, shared_indices);
    if (threadIdx.x == 0) { best_values[blockIdx.x] = best; best_indices[blockIdx.x] = index; }
    if (!chunk_max) return;
    __syncthreads();
    shared_values[threadIdx.x] = lmax;
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) shared_values[threadIdx.x] = fmaxf(shared_values[threadIdx.x], shared_values[threadIdx.x + offset]);
        __syncthreads();
    }
    const float bmax = shared_values[0];
    __syncthreads();
    shared_values[threadIdx.x] = (lmax == -INFINITY || !isfinite(bmax)) ? 0.0f : lsum * expf(lmax - bmax);
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) shared_values[threadIdx.x] += shared_values[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) { chunk_max[blockIdx.x] = bmax; chunk_sum[blockIdx.x] = shared_values[0]; }
}
__global__ void dspark_sample_prob_finish(const float* out, size_t count, const uint32_t* sample_at,
                                          const float* best_values, const uint32_t* best_indices,
                                          const float* chunk_max, const float* chunk_sum,
                                          int32_t* token_out, float* prob_out) { SD_KERNEL_ACQUIRE;
    float best = -INFINITY; uint32_t index = UINT32_MAX;
    float cmax = -INFINITY, csum = 0.0f;
    if (threadIdx.x < argmax_chunks) {
        best = best_values[threadIdx.x]; index = best_indices[threadIdx.x];
        cmax = chunk_max[threadIdx.x]; csum = chunk_sum[threadIdx.x];
    }
    __shared__ float shared_values[256]; __shared__ uint32_t shared_indices[256];
    argmax_reduce(best, index, shared_values, shared_indices);
    const int32_t chosen = int32_t(index);
    __syncthreads();
    shared_values[threadIdx.x] = cmax;
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) shared_values[threadIdx.x] = fmaxf(shared_values[threadIdx.x], shared_values[threadIdx.x + offset]);
        __syncthreads();
    }
    const float gmax = shared_values[0];
    __syncthreads();
    shared_values[threadIdx.x] = (cmax == -INFINITY || !isfinite(gmax)) ? 0.0f : csum * expf(cmax - gmax);
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) shared_values[threadIdx.x] += shared_values[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        token_out[0] = chosen;
        const float gsum = shared_values[0];
        const float inv_t = __uint_as_float(sample_at[0]);
        const float p = (chosen >= 0 && size_t(chosen) < count && isfinite(gsum) && gsum > 0.0f)
            ? expf(out[chosen] * inv_t - gmax) / gsum : 0.0f;
        prob_out[0] = isfinite(p) ? p : 0.0f;
    }
}
__global__ void dspark_finish(const int32_t* tokens, float* confidences, size_t slots, size_t vocabulary,
                              float threshold, size_t minimum, uint32_t* count) { SD_KERNEL_ACQUIRE;
    if (threadIdx.x != 0) return;
    uint32_t kept = 0;
    bool live = true;
    for (size_t i = 0; i < slots; ++i) {
        const float confidence = 1.0f / (1.0f + expf(-confidences[i]));
        confidences[i] = confidence;
        live = live && tokens[i] >= 0 && size_t(tokens[i]) < vocabulary && isfinite(confidence) && confidence >= threshold;
        if (live) ++kept;
    }
    *count = kept >= minimum ? kept : 0;
}
} // namespace sdgpu

int sd_op_dspark_head(void* handle, const float* body, const float* body_tail, uint64_t tail_first, const float* hidden,
                      const void* w1, const void* w2, const float* conf, uint64_t slots, uint64_t vocabulary, uint64_t rank,
                      uint64_t width, uint32_t anchor, const int32_t* anchor_at, const uint32_t* sample_at, float threshold, uint64_t minimum, float* logits,
                      int32_t* tokens, float* confidences, uint32_t* count, float* probabilities, float* scratch, uint64_t scratch_bytes) {
    SD_OP_BEGIN
    if (!slots || slots > 5 || !vocabulary || vocabulary > INT32_MAX || !rank || !width ||
        anchor >= vocabulary || !std::isfinite(threshold) || threshold < 0 || threshold > 1 ||
        (body_tail && (!tail_first || tail_first >= vocabulary)) || (probabilities && !sample_at))
        throw std::runtime_error("invalid DSpark head shape, anchor or prefix limits");
    const size_t features = checked_sum({width, rank});
    const size_t feature_bytes = checked_floats({features});
    // every slot's features, kept apart so that the confidences are formed together after the chain
    const size_t partial_offset = checked_sum({checked_product({feature_bytes, slots}), 15}) & ~size_t(15);
    const size_t needed = checked_sum({partial_offset, 2 * argmax_chunks * 4});
    if (scratch_bytes < needed) throw std::runtime_error("DSpark head scratch is too small");
    const unsigned feature_blocks = checked_blocks(features);
    op_span(value, body, checked_floats({slots, vocabulary}), "DSpark body logits");
    if (body_tail) op_span(value, body_tail, checked_floats({slots, vocabulary - tail_first}), "DSpark body logits' tail");
    op_span(value, hidden, checked_floats({slots, width}), "DSpark collapsed hidden");
    // (W1 and W2 are Q8_0 where their address's bit 0 is set: 34 bytes a block of 32, rank a multiple of 32; else BF16)
    const bool w1_q8 = reinterpret_cast<uintptr_t>(w1) & 1u;
    w1 = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(w1) & ~uintptr_t(1));
    if (w1_q8 && rank % 32) throw std::runtime_error("DSpark's Q8_0 W1 needs a rank in blocks of 32");
    if (w1_q8) op_span(value, w1, checked_product({vocabulary, rank / 32, 34}), "DSpark Q8_0 W1");
    else op_span(value, w1, checked_product({vocabulary, rank, 2}), "DSpark BF16 W1");
    const bool w2_q8 = reinterpret_cast<uintptr_t>(w2) & 1u;
    w2 = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(w2) & ~uintptr_t(1));
    if (w2_q8 && rank % 32) throw std::runtime_error("DSpark's Q8_0 W2 needs a rank in blocks of 32");
    if (w2_q8) op_span(value, w2, checked_product({vocabulary, rank / 32, 34}), "DSpark Q8_0 W2");
    else op_span(value, w2, checked_product({vocabulary, rank, 2}), "DSpark BF16 W2");
    op_span(value, conf, feature_bytes, "DSpark confidence projection");
    op_span(value, logits, checked_floats({slots, vocabulary}), "DSpark corrected logits");
    op_span(value, tokens, checked_floats({slots}), "DSpark draft tokens");
    op_span(value, confidences, checked_floats({slots}), "DSpark confidence output");
    op_span(value, count, 4, "DSpark prefix length");
    op_span(value, scratch, needed, "DSpark scratch");
    if (anchor_at) op_span(value, anchor_at, 4, "DSpark anchor token");
    if (sample_at) op_span(value, sample_at, 16, "DSpark sampling parameters");
    if (probabilities) op_span(value, probabilities, checked_floats({slots}), "DSpark draw probabilities");
    auto* partial = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + partial_offset);
    auto* partial_indices = reinterpret_cast<uint32_t*>(partial + argmax_chunks);
    const bool fused_prob = probabilities && scratch_bytes >= checked_sum({partial_offset, 4 * argmax_chunks * 4});
    float* chunk_max = fused_prob ? partial + 2 * argmax_chunks : nullptr;
    float* chunk_sum = fused_prob ? partial + 3 * argmax_chunks : nullptr;
    const size_t tail_split = body_tail ? size_t(tail_first) : size_t(vocabulary);
    for (size_t slot = 0; slot < slots; ++slot) {
        float* feature = scratch + slot * features;
        float* slot_logits = logits + slot * vocabulary;
        const float* slot_body = body + slot * vocabulary;
        const float* slot_tail = body_tail ? body_tail + slot * (vocabulary - tail_first) : nullptr;
        dspark_features<<<feature_blocks, 256, 0, value.stream>>>(hidden, w1, w1_q8, tokens,
            slot, size_t(vocabulary), size_t(rank), size_t(width), anchor, anchor_at, feature);
        op_linear(value, static_cast<const uint8_t*>(w2), w2_q8 ? 8 : 30, size_t(vocabulary), size_t(rank), 0,
                  feature + width, 0, 1, slot_logits, 0, nullptr, 0);
        if (sample_at) {
            dspark_add_sample_chunks<<<argmax_chunks, 256, 0, value.stream>>>(slot_body, slot_tail, tail_split,
                size_t(vocabulary), slot_logits, sample_at, uint32_t(slot), partial, partial_indices, chunk_max, chunk_sum);
            if (fused_prob) {
                dspark_sample_prob_finish<<<1, 256, 0, value.stream>>>(slot_logits, size_t(vocabulary), sample_at,
                    partial, partial_indices, chunk_max, chunk_sum, tokens + slot, probabilities + slot);
            } else {
                row_argmax_finish<<<1, 256, 0, value.stream>>>(partial, partial_indices, tokens + slot);
                if (probabilities) row_draw_probability(value, slot_logits, size_t(vocabulary), tokens + slot, sample_at, partial, probabilities + slot);
            }
        } else {
            dspark_add_argmax_chunks<<<argmax_chunks, 256, 0, value.stream>>>(slot_body, slot_tail, tail_split,
                size_t(vocabulary), slot_logits, partial, partial_indices);
            row_argmax_finish<<<1, 256, 0, value.stream>>>(partial, partial_indices, tokens + slot);
        }
    }
    for (size_t first = 0; first < slots; first += size_t(gemv_max_vectors)) {
        const size_t steps = std::min(slots - first, size_t(gemv_max_vectors));
        op_linear(value, reinterpret_cast<const uint8_t*>(conf), 0, 1, features, 0, scratch + first * features, features, steps,
                  confidences + first, 1, nullptr, 0);
    }
    dspark_finish<<<1, 32, 0, value.stream>>>(tokens, confidences, size_t(slots), size_t(vocabulary), threshold, size_t(minimum), count);
    SD_OP_END
}
