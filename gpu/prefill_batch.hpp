// Logical-batch prefill for fully resident layers. Dense projections run once over
// every row of the span's batch, so each packed weight is expanded once per layer;
// causal convolution, recurrence, selection and attention still advance in bounded
// physical chunks. The idle MoE workspace of the device provides the row scratch.

// A checkpoint taken inside a prompt batch (Device::capture, sd_capture_at): the batch's row it is taken after, if it falls inside the
// `steps` rows of this call (0: none), and the copy of a recurrent state to its place in the checkpoint's buffer once the row loop that
// carries it has ended a piece at that row (none for a state the checkpoint does not hold).
inline size_t capture_row(const Device& d, size_t steps) {
    return d.capture.buffer && d.capture.row < steps ? d.capture.row : 0;
}
// (CUDA builds: the state's words are written into the buffer through its device address by a kernel on the device's stream, not copied
// there. A copy on the device's stream waits on a copy engine for the compute queued before it, and a layer-order pass's bank copies,
// issued on the copy stream while that compute ran, waited behind it: a 35,910-token prompt with its turn's checkpoint in the pass, served
// at --vram 12 on an RTX 5070 Ti PC, left the GPU without its next layer's bank 17-84 ms at the start of every layer after a DeltaNet
// layer, 1.8 s, where a prompt whose checkpoint ended its pass waited 1 ms a layer. Written by the kernel, that prompt took 13.9-14.2 s
// where it took 16.2-16.8 s, its bank loads waiting 0.10-0.11 s for the staging where they waited 4.0-4.6 s)
__global__ void capture_words_kernel(const uint32_t* from, uint32_t* to, size_t words) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x) to[i] = from[i];
}
inline void capture_state_into(Device& d, uint8_t* buffer, uint8_t* view, const void* state, size_t* done) {
    const auto found = d.capture.offsets.find(state);
    if (!buffer || found == d.capture.offsets.end()) return;
    const size_t bytes = d.allocations.find(const_cast<void*>(state))->second;
    if (view && bytes > 0 && bytes % 4 == 0 && found->second % 4 == 0) {
        const size_t words = bytes / 4;
        const unsigned blocks = unsigned(std::min<size_t>((words + 255) / 256, 1024));
        capture_words_kernel<<<blocks, 256, 0, d.stream>>>(static_cast<const uint32_t*>(state),
                                                         reinterpret_cast<uint32_t*>(view + found->second), words);
        check(hipGetLastError());
    } else {
        check(hipMemcpyAsync(buffer + found->second, state, bytes, hipMemcpyDeviceToHost, d.stream));
    }
    if (done) ++(*done);
}
inline void capture_state(Device& d, const void* state) {
    capture_state_into(d, d.capture.buffer, d.capture.view, state, &d.capture.done);
}

// Contiguous-row projection. In FP16 mode `half` must already hold the inputs. `kept` (FP16 mode): the matrix's expansion is in (or goes into) this
// part of d.expanded, not at its start, and stays there for the next call over other rows of the same matrix (`expand_again` false: it is there already).
void batch_project(Device& d, const Matrix& m, size_t steps, const float* input, const __half* half, float* output,
                   __half* kept = nullptr, bool expand_again = true) {
    if (d.blas && steps >= d.gemm_min_batch && m.rows * m.cols <= gemm_elements) {
        const float alpha = 1, beta = 0;
        if (d.half_gemm) {
            __half* weights = kept ? kept : reinterpret_cast<__half*>(d.expanded);
            if (expand_again) expand_device(d, m, reinterpret_cast<float*>(weights), d.stream, true);
            blas_check(hipblasGemmEx(d.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m.rows), int(steps), int(m.cols), &alpha,
                weights, HIP_R_16F, int(m.cols), half, HIP_R_16F, int(m.cols), &beta,
                output, HIP_R_32F, int(m.rows), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        } else {
            const float* weights = reinterpret_cast<const float*>(m.data);
            if (m.kind != 0) { expand_device(d, m, d.expanded, d.stream, false); weights = d.expanded; }
            blas_check(hipblasSgemm(d.blas_f32, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m.rows), int(steps), int(m.cols), &alpha,
                weights, int(m.cols), input, int(m.cols), &beta, output, int(m.rows)));
        }
        ++d.gemm_calls; d.gemm_vectors += steps;
        return;
    }
    Matrix tokens[gemv_fixed_items];
    for (size_t first = 0; first < steps; first += gemv_fixed_items) {
        const size_t count = std::min(gemv_fixed_items, steps - first);
        for (size_t i = 0; i < count; ++i) {
            tokens[i] = m;
            tokens[i].input_offset = (first + i) * m.cols;
            tokens[i].output_offset = (first + i) * m.rows;
        }
        gemv(d, tokens, count, input, output);
    }
}
bool batch_half(const Device& d, size_t steps) { return d.blas && d.half_gemm && steps >= d.gemm_min_batch; }
void batch_cast(Device& d, const float* input, __half* half, size_t count) {
    cast_half<<<unsigned((count + 255) / 256), 256, 0, d.stream>>>(input, half, count);
    check(hipGetLastError());
}
Matrix batch_matrix(void* const* pointers, const int* kinds, size_t index, size_t rows, size_t cols) {
    return {static_cast<const uint8_t*>(pointers[index]), matrix_row_bytes(kinds[index], cols), rows, cols, 0, 0, 0, kinds[index]};
}

// Scratch a row (a model's, M): normalized 4 x hidden + half 2 x hidden + low hc_rank + injection 4 + up 4 x hidden floats, each a region of
// the batch's rows. hc_batch_floats is Qwen3.8's, the largest model's: the bound a batch's row scratch is sized by (batch_scratch_row).
template<class M> constexpr size_t hc_batch_floats_of() { return 4 * M::hidden + 2 * M::hidden + (M::hc_rank + 4) + 4 * M::hidden; }
constexpr size_t hc_batch_floats = 10240 + 5120 + 324 + 10240;
static_assert(hc_batch_floats_of<Qwen38>() == hc_batch_floats && hc_batch_floats_of<Qwen4>() <= hc_batch_floats,
              "every model's HyperConnection scratch rows fit Qwen3.8's");
// Where hc_prefill's FP16 path keeps a batch's halves in its scratch; the row streams' denominators are at its start, where the
// F32 path's normalized floats are.
template<class M>
inline __half* hc_scratch_half(float* scratch, size_t steps) { return reinterpret_cast<__half*>(scratch + steps * 4 * M::hidden); }
// `prenormalized`: the halves and denominators are in the scratch already (a scatter's residual update normalized the rows,
// qwen_scatter_residual_normalize); with FP16 projections only.
template<class M>
void hc_prefill(Device& d, void* const* pointers, const int* kinds, size_t steps, const float* hidden, float* mixed, float* scratch,
                bool prenormalized = false) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden, R = M::hc_rank;
    const Matrix down = batch_matrix(pointers, kinds, 1, R, S), up = batch_matrix(pointers, kinds, 2, S, R);
    const Matrix inject = batch_matrix(pointers, kinds, 3, 4, S);
    float* normalized = scratch;
    __half* half = hc_scratch_half<M>(scratch, steps);
    float* low = normalized + steps * (S + 2 * H);
    float* injection = low + steps * R;
    float* projected = injection + steps * 4;
    const bool cast = batch_half(d, steps);
    if (cast) {
        // (the values as halves only, for the projections; the denominators where the floats would have been)
        const float* norm = static_cast<const float*>(pointers[0]);
        float* denominators = normalized;
        if (!prenormalized) hc_normalize_half<M><<<unsigned(steps * 4), 256, 0, d.stream>>>(hidden, norm, half, denominators);
        phase(d, "hc_norm");
        batch_project(d, down, steps, nullptr, half, low);
        batch_project(d, inject, steps, nullptr, half, injection);
        hc_activate_low<<<unsigned((steps * R + 255) / 256), 256, 0, d.stream>>>(low, steps * R);
        batch_cast(d, low, half, steps * R);
        phase(d, "hc_down");
        // The up projection and the finish in one kernel (hc_fused.hpp: RDNA4 on a long read, CUDA from sm_80), the F32 projection never written.
        if (hc_fused_enabled(d)) {
            expand_device(d, up, d.expanded, d.stream, true);
            hc_up_finish_launch<M>(d, reinterpret_cast<const __half*>(d.expanded), half, hidden, norm, denominators, injection, steps, mixed);
            ++d.gemm_calls; d.gemm_vectors += steps;
            phase(d, "hc_up_finish");
            return;
        }
        batch_project(d, up, steps, low, half, projected);
        phase(d, "hc_up");
        hc_finish_hidden<M><<<unsigned((steps * H + 255) / 256), 256, 0, d.stream>>>(hidden, norm, denominators, projected, injection,
                                                                                     steps, mixed);
        phase(d, "hc_finish");
        check(hipGetLastError());
        return;
    }
    hc_normalize<M><<<unsigned(steps * 4), 256, 0, d.stream>>>(hidden, static_cast<const float*>(pointers[0]), normalized);
    if (cast) batch_cast(d, normalized, half, steps * S);
    batch_project(d, down, steps, normalized, half, low);
    batch_project(d, inject, steps, normalized, half, injection);
    hc_activate_low<<<unsigned((steps * R + 255) / 256), 256, 0, d.stream>>>(low, steps * R);
    if (cast) batch_cast(d, low, half, steps * R);
    batch_project(d, up, steps, low, half, projected);
    // The finish writes the decoder's mixed layout: rows of hidden values, then four injections per row.
    hc_finish<M><<<unsigned((steps * H + 255) / 256), 256, 0, d.stream>>>(normalized, projected, injection, steps, true, mixed);
    check(hipGetLastError());
}

// Scratch a row: qkv (channels) + gate + beta and alpha (a value each a value head) + post (gate) + the halves of the larger of a row's
// inputs and its post floats (gdn_batch_floats_of below, a part's fewer); Qwen3.8's whole layer, the largest, is the bound:
// qkv 10240 + gate 6144 + beta 48 + alpha 48 + post 6144 + half 3072.
constexpr size_t gdn_batch_floats = 10240 + 6144 + 96 + 6144 + 3072;
// A layer in parts whose input rows are not all here yet (the other device's are on the way): the rows that are (first[0], count[0]) go through
// the big projections, qkv and gate, as a batch of their own; `between` brings in the rest (first[1], count[1]), which then do the same.
struct GdnSplit { size_t first[2], count[2]; std::function<void()> between; };
// Where gdn_prefill keeps its input rows' halves in `scratch` (after qkv, gate, beta, alpha and post): a gather that rounds the rows to FP16 as
// they come may leave them there (qwen_gather_mixed's `halves`), and gdn_prefill takes them as they are (`halves_ready`).
template<class H>
__half* gdn_input_halves(float* scratch, size_t steps) {
    return reinterpret_cast<__half*>(scratch + steps * (H::channels + H::gate + 2 * H::value + H::gate));
}
template<class H>
void gdn_prefill(Device& d, void* const* pointers, const int* kinds, void* conv, void* recurrent, size_t steps,
                 size_t chunk, const float* mixed, float* branch, float* scratch, const GdnSplit* split = nullptr,
                 bool halves_ready = false) {
    constexpr size_t W = H::hidden;
    const Matrix qkv_weights = batch_matrix(pointers, kinds, 0, H::channels, W), gate_weights = batch_matrix(pointers, kinds, 1, H::gate, W);
    const Matrix beta_weights = batch_matrix(pointers, kinds, 2, H::value, W), alpha_weights = batch_matrix(pointers, kinds, 3, H::value, W);
    const Matrix output_weights = batch_matrix(pointers, kinds, 4, W, H::gate);
    float* qkv = scratch;
    float* gate = qkv + steps * H::channels;
    float* beta = gate + steps * H::gate;
    float* alpha = beta + steps * H::value;
    float* post = alpha + steps * H::value;
    auto* half = reinterpret_cast<__half*>(post + steps * H::gate);
    if (half != gdn_input_halves<H>(scratch, steps)) throw std::runtime_error("gdn_input_halves is not gdn_prefill's layout");
    const bool cast = batch_half(d, steps);
    if (split && cast) {
        // (the same FP16 products over a row range as over the batch, the bits of each row: checked for the ranges the caller gives)
        // (each matrix expanded once, the two expansions side by side in d.expanded: nothing else uses it until the second range's products)
        __half* qkv_kept = reinterpret_cast<__half*>(d.expanded);
        __half* gate_kept = qkv_kept + H::channels * W;
        if ((H::channels + H::gate) * W * 2 > d.expanded_bytes) throw std::runtime_error("expansions exceed the GEMM workspace");
        for (size_t turn = 0; turn < 2; ++turn) {
            if (turn) split->between();
            const size_t first = split->first[turn], count = split->count[turn];
            if (!halves_ready) batch_cast(d, mixed + first * W, half + first * W, count * W);
            batch_project(d, qkv_weights, count, mixed + first * W, half + first * W, qkv + first * H::channels, qkv_kept, turn == 0);
            batch_project(d, gate_weights, count, mixed + first * W, half + first * W, gate + first * H::gate, gate_kept, turn == 0);
        }
    } else {
        if (split) split->between();
        if (cast && !halves_ready) batch_cast(d, mixed, half, steps * W);
        batch_project(d, qkv_weights, steps, mixed, half, qkv);
        batch_project(d, gate_weights, steps, mixed, half, gate);
    }
    batch_project(d, beta_weights, steps, mixed, half, beta);
    batch_project(d, alpha_weights, steps, mixed, half, alpha);
    phase(d, "gdn_proj_in");
    // (a checkpoint taken inside the batch: its row ends a chunk, as a batch that ended there would, and the states after that chunk are
    // the checkpoint's; the increment copies them, also after a chunk the paths below `continue` from)
    const size_t at = capture_row(d, steps);
    auto captured = [&](size_t done) {
        if (at && done == at) { capture_state(d, conv); capture_state(d, recurrent); }
    };
    for (size_t first = 0, count = 0; first < steps; first += count, captured(first)) {
        count = std::min(chunk, steps - first);
        if (at > first && at < first + count) count = at - first;
        float* rows = qkv + first * H::channels;
#if defined(__HIPCC__)
        // A long read's chunk goes through the chunked scan (gated_delta_chunk.hpp): its first kernel convolves, normalizes and packs, its
        // second scans and moves the convolution's history on.
        if (d.gdn_chunked && count > 1 && GdnChunkLayout<H>(count).total <= d.input_capacity) {
            // (the scan's form, read once a Device: FP16 operands, or with STRAYDOG_GDN_SCAN=fp32 the bf16 pieces that carry about F32's bits)
            if (d.gdn_scan_form < 0) d.gdn_scan_form = gdn_scan_form_named(std::getenv("STRAYDOG_GDN_SCAN")) == 0 ? 0 : 1;
            const bool half = d.gdn_scan_form == 1;
            gdn_chunk_prep<H><<<dim3(unsigned((count + gdn_chunk_tokens - 1) / gdn_chunk_tokens), unsigned(H::key)), gdn_chunk_prep_threads<H>, 0, d.stream>>>(rows,
                static_cast<const float*>(conv), static_cast<const float*>(pointers[5]), beta + first * H::value, alpha + first * H::value,
                static_cast<const float*>(pointers[6]), static_cast<const float*>(pointers[7]), count, d.input, half);
            if (half)
                gdn_chunk_scan<H, true><<<unsigned(H::key * 8), gdn_chunk_scan_threads, 0, d.stream>>>(static_cast<float*>(recurrent), count, d.input,
                    rows, static_cast<float*>(conv));
            else
                gdn_chunk_scan<H, false><<<unsigned(H::key * 8), gdn_chunk_scan_threads, 0, d.stream>>>(static_cast<float*>(recurrent), count, d.input,
                    rows, static_cast<float*>(conv));
            gdn_post_rows<<<unsigned(count * H::value), 128, 0, d.stream>>>(rows, gate + first * H::gate, static_cast<const float*>(pointers[8]),
                post + first * H::gate);
            continue;
        }
#else
        // (CUDA: the same chunks of 16 tokens, the scan on the tensor cores with FP16 operands from sm_80, else in F32 FMAs: gdn_chunk_scan_cuda)
        if (d.gdn_chunked && count > 1 && GdnChunkLayout<H>(count).total <= d.input_capacity) {
            gdn_chunk_prep<H><<<dim3(unsigned((count + gdn_chunk_tokens - 1) / gdn_chunk_tokens), unsigned(H::key)), gdn_chunk_prep_threads<H>, 0, d.stream>>>(rows,
                static_cast<const float*>(conv), static_cast<const float*>(pointers[5]), beta + first * H::value, alpha + first * H::value,
                static_cast<const float*>(pointers[6]), static_cast<const float*>(pointers[7]), count, d.input);
            phase(d, "gdn_prep");
            gdn_chunk_scan_cuda<H>(d, static_cast<float*>(recurrent), count, d.input, rows, static_cast<float*>(conv));
            phase(d, "gdn_scan");
            gdn_post<<<unsigned(count * H::value), 128, 0, d.stream>>>(rows, gate + first * H::gate, static_cast<const float*>(pointers[8]),
                post + first * H::gate);
            phase(d, "gdn_post");
            continue;
        }
#endif
        // (the runs' edges in the packed values' scratch, d.input, before the chunk's values are packed there)
        const unsigned columns = unsigned((H::channels + 255) / 256), runs = unsigned((count + gdn_conv_run - 1) / gdn_conv_run);
        gdn_conv_edges<H><<<columns, 256, 0, d.stream>>>(rows, static_cast<float*>(conv), count, d.input);
        gdn_conv_runs<H><<<dim3(columns, runs), 256, 0, d.stream>>>(rows, d.input, static_cast<const float*>(pointers[5]), count);
        gdn_normalize_qk<H><<<unsigned(count * H::key), 128, 0, d.stream>>>(rows, count, d.input);
        gdn_pack_values<H><<<unsigned((count * H::gate + 255) / 256), 256, 0, d.stream>>>(rows, beta + first * H::value,
            alpha + first * H::value, static_cast<const float*>(pointers[6]), static_cast<const float*>(pointers[7]), count, d.input);
        phase(d, "gdn_prep");
        // Every qkv row of this chunk is packed before the recurrence overwrites the chunk's rows.
        if (d.rdna4 && count > 1)
            delta_split_sequence<H><<<delta_split_blocks<H>(), delta_columns * 8, 0, d.stream>>>(static_cast<float*>(recurrent), count, d.input, rows);
#if !defined(__HIPCC__)
        else if (count > 1)
            delta_register_sequence_ahead<<<unsigned(H::value), 128, 0, d.stream>>>(static_cast<float*>(recurrent), H::value, count, d.input, rows);
#endif
        else delta_register_sequence<<<unsigned(H::value), 128, 0, d.stream>>>(static_cast<float*>(recurrent), H::value, count, d.input, rows);
        phase(d, "gdn_scan");
        gdn_post<<<unsigned(count * H::value), 128, 0, d.stream>>>(rows, gate + first * H::gate, static_cast<const float*>(pointers[8]),
            post + first * H::gate);
        phase(d, "gdn_post");
    }
    if (cast) batch_cast(d, post, half, steps * H::gate);
    batch_project(d, output_weights, steps, post, half, branch);
    phase(d, "gdn_proj_out");
    check(hipGetLastError());
}

// qsa_attention for a batch whose host K/V is past the stage: tokens [0, steps) of the selections in d.input
// attend over their blocks' union copied into the stage (qsa_gather_union), as many tokens at a time as
// the stage holds the union of. `places` and `blocks`: scratch of (base + steps + 3) / 4 + 1 words each.
template<class H>
void qsa_attention_gathered(Device& d, void* state, size_t context, size_t base, size_t steps, size_t selected, float* output,
                            uint32_t* places, uint32_t* blocks) {
    const size_t end = (base + steps - 1) / 4 + 1, planes = kv_planes_of(d, state), capacity = kv_stage_capacity(d, state);
    kv_stage_overwritten(d);
    for (size_t first = 0; first < steps;) {
        size_t count = steps - first, total = 0;
        for (;;) {
            check(hipMemsetAsync(places, 0, end * 4, d.stream));
            qsa_mark_selection<H><<<unsigned(count), 256, 0, d.stream>>>(d.input, steps, selected, first, places);
            qsa_place_union<<<1, 1024, 0, d.stream>>>(places, end, blocks);
            total = kv_union_count(d, places + end);
            if (total * 4 <= capacity || count == 1) break;
            count = (count + 1) / 2;
        }
        if (total * 4 <= capacity) {
            qsa_gather_union<<<unsigned(total), 256, 0, d.stream>>>(d.kv_row, static_cast<const kv_t*>(state), context, planes, blocks,
                                                                     kv_stage_rows(d), capacity);
            qsa_renumber_selection<H><<<unsigned(count), 256, 0, d.stream>>>(d.input, steps, selected, first, places);
            qsa_flash_launch<H>(d, dim3(unsigned(count), unsigned(H::kv)), kv_stage_rows(d), capacity, base, steps, selected, d.input, output, first);
        } else   // (a stage too small for one token's selection)
            qsa_flash_launch<H>(d, dim3(1, unsigned(H::kv)), static_cast<const kv_t*>(state), context, base, steps, selected, d.input, output, first);
        first += count;
    }
}

// This device's flag in the other's raised and the other's waited for (qwen_parts.hpp: device_link.hpp comes after this file).
void qsa_share_signal(Device& d);

// Scratch a row: q/gate (2 x query width) + k/v (a K/V width each) + index-q 512 + index-k 128 + attended (query width) + the halves of the larger
// of a row's inputs and its attended values (qsa_batch_floats_of below, a part's fewer); Qwen3.8's whole layer, the largest, is the bound:
// q/gate 12288 + k/v/index-q 1536 + index-k 128 + attended 6144 + half 3072.
constexpr size_t qsa_batch_floats = 12288 + 1536 + 128 + 6144 + 3072;
// (the workspace of a resident MoE plan holds the rows' scratch of a batch's stages, sized by batch_scratch_row a row in kernels.cpp and Backend::state_plan)
static_assert(std::max({hc_batch_floats, gdn_batch_floats, qsa_batch_floats}) <= batch_scratch_row, "a batch's row scratch outgrew batch_scratch_row");
// A part's (QwenHeads<M, P>) scratch a row of the batch: gdn_prefill's and qsa_prefill's layouts for the heads it holds, its HyperConnections' over half the rows.
// A layer in parts checks its batch against these (prefill_layer_part); the workspace is sized by part_scratch_row a row.
template<class H> constexpr size_t gdn_batch_floats_of() {
    return H::channels + H::gate + 2 * H::value + H::gate + (std::max<size_t>(H::hidden, H::gate) + 1) / 2;
}
template<class H> constexpr size_t qsa_batch_floats_of() {
    constexpr size_t Q = H::query * 256, K = H::kv * 256;
    return 2 * Q + 2 * K + 512 + 128 + Q + (std::max<size_t>(H::hidden, Q) + 1) / 2;
}
static_assert(gdn_batch_floats_of<QwenLayer<Qwen38>>() == gdn_batch_floats && qsa_batch_floats_of<QwenLayer<Qwen38>>() == qsa_batch_floats,
              "the part's scratch rows are the layouts' of gdn_prefill and qsa_prefill");
// (every model's layouts fit the bounds the workspaces are sized by: Qwen3.8's)
template<class M> constexpr bool batch_floats_fit() {
    return std::max({hc_batch_floats_of<M>(), gdn_batch_floats_of<QwenLayer<M>>(), qsa_batch_floats_of<QwenLayer<M>>()}) <= batch_scratch_row &&
           std::max({(hc_batch_floats_of<M>() + 1) / 2, gdn_batch_floats_of<QwenHeads<M, 2>>(), qsa_batch_floats_of<QwenHeads<M, 2>>()}) <= part_scratch_row;
}
static_assert(batch_floats_fit<Qwen38>() && batch_floats_fit<Qwen4>(), "a batch's or a part's row scratch outgrew batch_scratch_row or part_scratch_row");
// `part` (a part's prefill, QwenHeads<2>): which of the two devices this is, when the pair share the indexer (qsa_mark_send): each
// span of more than one chunk has its chunks scored and selected by one device in turn, and the selected blocks go to the other
// through the sum link's inbox, so each makes the whole span's marks. The other's selections are waited for by the device's stream,
// after its own chunks (a part's host must not wait inside a layer). From qsa_prompt_from (per_token) there are no marks: a device attends
// its own chunks in the loop, from the selection it made (and sends its blocks), keeps the other chunks' normalized queries in the place of
// their attended values, and after the wait attends those from the blocks it received (qsa_prompt_received).
// Where qsa_prefill keeps its input rows' halves in `scratch` (after qgate, key, value, iq, ik and attended), as gdn_input_halves.
template<class H>
__half* qsa_input_halves(float* scratch, size_t steps) {
    constexpr size_t Q = H::query * 256, K = H::kv * 256;
    return reinterpret_cast<__half*>(scratch + steps * (2 * Q + 2 * K + 512 + 128 + Q));
}
template<class H>
void qsa_prefill(Device& d, void* const* pointers, const int* kinds, void* kv_state, void* index_state, void* scores,
                 size_t context, size_t base, size_t steps, const float* mixed, float* branch, float* scratch, int part = -1,
                 bool halves_ready = false, PagedKvDesc paged = {}, float* history_override = nullptr) {
    constexpr size_t Q = H::query * 256, K = H::kv * 256, W = H::hidden;   // a row's attended values (and query rows), its keys, its inputs
    const size_t rows[6] = {2 * Q, K, K, 512, 128, W}, cols[6] = {W, W, W, W, W, Q};
    Matrix matrices[6];
    for (size_t i = 0; i < 6; ++i) matrices[i] = batch_matrix(pointers, kinds, i, rows[i], cols[i]);
    float* qgate = scratch;
    float* key = qgate + steps * 2 * Q;
    float* value = key + steps * K;
    float* iq = value + steps * K;
    float* ik = iq + steps * 512;
    float* attended = ik + steps * 128;
    auto* half = reinterpret_cast<__half*>(attended + steps * Q);
    if (half != qsa_input_halves<H>(scratch, steps)) throw std::runtime_error("qsa_input_halves is not qsa_prefill's layout");
    float* targets[5] = {qgate, key, value, iq, ik};
    const bool cast = batch_half(d, steps);
    if (cast && !halves_ready) batch_cast(d, mixed, half, steps * W);
    for (size_t i = 0; i < 5; ++i) batch_project(d, matrices[i], steps, mixed, half, targets[i]);
    phase(d, "qsa_proj_in");
    const size_t pool = context / 4 + 1;
    float* blocks = static_cast<float*>(index_state);
    float* history = history_override ? history_override : blocks + pool * 128;
    // In FP16 mode RDNA4 attends each span of up to 2048 rows at once (qsa_flash_wmma), with the
    // span's queries in FP16 where the projections' FP16 inputs were and the block marks and
    // unions in the decode attention scratch.
    const bool batched = d.rdna4 && d.half_gemm && d.attention_scores && steps > 1;
    // (both devices must take the same exchanges: the decision is the pair's, from what both hold)
    const Device* peer = d.sums.peer;
    const bool sharing = H::parts == 2 && part >= 0 && batched && peer && peer->rdna4 && peer->half_gemm && peer->attention_scores &&
                         context <= 262144 && d.sums.capacity % 8 == 0 && d.sums.capacity == peer->sums.capacity;
    // (the interval indexer's F32 keys and norms, which the attention scratch holds for this layer's chunks in a row: the blocks a chunk's call
    // found complete, as of the last call of this one)
    size_t iv_valid = 0;
    for (size_t span = 0; span < steps; span += 2048) {
        const size_t span_rows = std::min<size_t>(2048, steps - span), groups = (span_rows + qsa_group - 1) / qsa_group;
        // (a row's blocks as 16 bits in a slot of the inbox: a thousand bytes against the hidden values of a row of the sums)
        const size_t chunks = (span_rows + 255) / 256;
        const bool shared = sharing && chunks > 1 && span_rows * qsa_share_blocks * 2 <= d.sums.capacity * 4;
        const size_t stride = (base + span + span_rows) / 4 + 1;
        auto* marks = reinterpret_cast<uint32_t*>(d.attention_scores);
        uint32_t* union_blocks = marks + groups * stride;
        uint32_t* union_masks = union_blocks + groups * qsa_group_capacity;
        uint32_t* union_counts = union_masks + groups * qsa_group_capacity;
        const KvView kv = kv_for_prefill(d, kv_state, context, base + span, span_rows);
        // (the union of a gathered batch: its blocks' places and the blocks in place order, after the marks. The host waits for the
        // union's size, which a part must not: its exchanges wait for the other part's layer, queued after this one returns.)
        const bool gathered = H::parts == 1 && kv_gathers(d, kv, kv_state, span_rows);
        if (paged.page_table && (gathered || kv.staged || kv.mirror))
            throw std::runtime_error("Paged KV cannot be combined with host KV staging or mirrors");
        // (past qsa_prompt_from each token attends its own selection (qsa_prompt_attention): no marks, no unions)
        const bool per_token = batched && !gathered && (kv.staged || !d.host_states.count(kv_state)) && base + span >= qsa_prompt_from;
        uint32_t* places = batched ? union_counts + groups : marks;
        uint32_t* placed = places + stride + 1;
        if ((batched ? groups * (stride + 2 * qsa_group_capacity) + groups : 0) + (gathered ? 2 * (stride + 1) : 0) > attention_score_bytes / 4)
            throw std::runtime_error("QSA prefill marks exceed the attention scratch");
        if (batched && !per_token) check(hipMemsetAsync(marks, 0, groups * stride * 4, d.stream));
        for (size_t first = span; first < span + span_rows; first += 256) {
            const size_t count = std::min<size_t>(256, span + span_rows - first), position = base + first;
            const size_t selected = std::min(position + count, size_t(2052));
            // (a chunk the other device selects: its normalized index queries and the selection are not this device's to make)
            const bool own = !shared || (first - span) / 256 % 2 == size_t(part);
            float* chunk_q = qgate + first * 2 * Q;
            float* chunk_iq = iq + first * 512;
            float* chunk_ik = ik + first * 128;
            // (a batch of a sequence with images has its rope positions from the table: sd_rope_rows)
            const uint32_t* axes = d.rope_count ? d.rope_rows + (position - d.rope_first) * 3 : nullptr;
            // (a chunk the other device selects, past qsa_prompt_from, keeps its normalized queries in its attended values' place until the
            // other's blocks have come: write_attention_kv reads the keys and values only)
            float* queries = per_token && !own ? attended + first * Q : d.input;
            if (axes) qsa_normalize_axes<<<unsigned(count * H::query), 256, 0, d.stream>>>(chunk_q, static_cast<const float*>(pointers[6]), H::query, 256,
                512, axes, queries);
            else qsa_normalize<<<unsigned(count * H::query), 256, 0, d.stream>>>(chunk_q, static_cast<const float*>(pointers[6]), H::query, 256,
                512, position, queries);
            if (axes) qsa_normalize_axes<<<unsigned(count * H::kv), 256, 0, d.stream>>>(key + first * K, static_cast<const float*>(pointers[7]), H::kv,
                256, 256, axes, d.input + count * Q);
            else qsa_normalize<<<unsigned(count * H::kv), 256, 0, d.stream>>>(key + first * K, static_cast<const float*>(pointers[7]), H::kv,
                256, 256, position, d.input + count * Q);
            check(hipMemcpyAsync(d.input + count * (Q + K), value + first * K, count * K * 4, hipMemcpyDeviceToDevice, d.stream));
            if (own && axes) qsa_normalize_axes<<<unsigned(count * 4), 128, 0, d.stream>>>(chunk_iq, static_cast<const float*>(pointers[8]), 4, 128, 128, axes, chunk_iq);
            else if (own) qsa_normalize<<<unsigned(count * 4), 128, 0, d.stream>>>(chunk_iq, static_cast<const float*>(pointers[8]), 4, 128, 128, position, chunk_iq);
            const size_t completed = (position + count) / 4 - position / 4;
            if (completed && axes)
                qsa_pool_axes<<<unsigned(completed), 128, 0, d.stream>>>(chunk_ik, history, static_cast<const float*>(pointers[9]), pool, position,
                    d.rope_rows, d.rope_first, blocks, paged);
            else if (completed)
                qsa_pool<<<unsigned(completed), 128, 0, d.stream>>>(chunk_ik, history, static_cast<const float*>(pointers[9]), pool, position, blocks, paged);
            qsa_save_history<<<unsigned((std::min(count, qsa_history) * 128 + 255) / 256), 256, 0, d.stream>>>(chunk_ik, position, count, history);
            phase(d, "qsa_prep");
            if (own) qsa_index_chunk<H>(d, chunk_iq, blocks, pool, position, count, selected, static_cast<float*>(scores), d.input, per_token, &iv_valid, paged);
            phase(d, "qsa_index");
            write_attention_kv<H><<<unsigned((count * K + 255) / 256), 256, 0, d.stream>>>(d.kv_row, kv.kv, kv.capacity, position, count, d.input,
                nullptr, nullptr, kv.mirror, kv.mirror_rows, paged);
            phase(d, "qsa_kv");
            if (per_token) {
                if (own) {
                    if (shared)
                        qsa_send_blocks<H><<<unsigned(count), 128, 0, d.stream>>>(d.input, count, selected, first - span,
                            reinterpret_cast<uint16_t*>(d.sums.peer_inbox), d.sums.state, d.sums.capacity * 2);
                    qsa_prompt_chunk<H>(d, kv.kv, kv.capacity, position, count, selected, d.input, attended + first * Q, paged);
                }
            } else if (batched) {
                cast_half<<<unsigned((count * Q + 255) / 256), 256, 0, d.stream>>>(d.input, half + first * Q, count * Q);
                if (!shared)
                    qsa_mark_blocks<H><<<unsigned(count), 256, 0, d.stream>>>(d.input, count, selected, first - span, stride, marks);
                else if (own)
                    qsa_mark_send<H><<<unsigned(count), 128, 0, d.stream>>>(d.input, count, selected, position, first - span, stride, marks,
                        reinterpret_cast<uint16_t*>(d.sums.peer_inbox), d.sums.state, d.sums.capacity * 2);
            } else if (gathered) qsa_attention_gathered<H>(d, kv_state, context, position, count, selected, attended + first * Q, places, placed);
            else qsa_attention<H>(d, kv.kv, kv.capacity, position, count, selected, d.input, attended + first * Q, nullptr, kv.mirror,
                                  kv.mirror_rows, paged);
            phase(d, "qsa_attn");
        }
        if (shared) {
            // The other's chunks' selections: its stores are done before its flag, which this device's stream waits for.
            qsa_share_signal(d);
            const size_t theirs = size_t(1 - part), turns = chunks > theirs ? (chunks - theirs + 1) / 2 : 0;
            if (per_token)
                qsa_prompt_received<H>(d, kv.kv, kv.capacity, base + span, span_rows, theirs, turns, attended + span * Q,
                    reinterpret_cast<const uint16_t*>(d.sums.inbox), d.sums.state, d.sums.capacity * 2, paged);
            else
                qsa_mark_received<<<dim3(256, unsigned(turns)), 128, 0, d.stream>>>(base + span, theirs, span_rows, stride, marks,
                    reinterpret_cast<const uint16_t*>(d.sums.inbox), d.sums.state, d.sums.capacity * 2);
        }
#if defined(__HIPCC__)
        if (batched && !per_token) {
            // (qsa_flash_wmma's block: a wave pair for each 16 of its query rows, the group's tokens' query heads that read one K/V head, so
            // four threads a row: Qwen3.8's 16 x 48)
            constexpr unsigned qsa_flash_threads = qsa_flash_wmma_threads<H>;
            qsa_union_blocks<H><<<unsigned(groups), 256, 0, d.stream>>>(marks, stride, base + span, span_rows, union_blocks, union_masks, union_counts);
            if (gathered) {
                // As many groups at a time as the stage holds the union of (qsa_attention_gathered).
                const size_t end = (base + span + span_rows - 1) / 4 + 1, capacity = kv_stage_capacity(d, kv_state);
                kv_stage_overwritten(d);
                for (size_t first = 0; first < groups;) {
                    size_t count = groups - first, total = 0;
                    for (;;) {
                        qsa_union_of_groups<<<unsigned((end + 255) / 256), 256, 0, d.stream>>>(marks, stride, first, first + count, end, places);
                        qsa_place_union<<<1, 1024, 0, d.stream>>>(places, end, placed);
                        total = kv_union_count(d, places + end);
                        if (total * 4 <= capacity || count == 1) break;
                        count = (count + 1) / 2;
                    }
                    const bool fits = total * 4 <= capacity;
                    if (fits)
                        qsa_gather_union<<<unsigned(total), 256, 0, d.stream>>>(d.kv_row, static_cast<const kv_t*>(kv_state), context,
                                                                                 kv_planes_of(d, kv_state), placed, kv_stage_rows(d), capacity);
                    qsa_flash_wmma<H><<<dim3(unsigned(count), unsigned(H::kv)), qsa_flash_threads, 0, d.stream>>>(
                        d.kv_row, fits ? kv_stage_rows(d) : kv.kv, fits ? capacity : kv.capacity, base + span, span_rows, half + span * Q, union_blocks,
                        union_masks, union_counts, attended + span * Q, fits ? places : nullptr, unsigned(first));
                    first += count;
                }
            } else
                qsa_flash_wmma<H><<<dim3(unsigned(groups), unsigned(H::kv)), qsa_flash_threads, 0, d.stream>>>(d.kv_row, kv.kv, kv.capacity,
                    base + span, span_rows, half + span * Q, union_blocks, union_masks, union_counts, attended + span * Q, nullptr, 0, paged);
        }
#endif
        kv_after_prefill(d, kv, kv_state, context, base + span, span_rows);
    }
    qsa_gate<<<unsigned((steps * Q + 255) / 256), 256, 0, d.stream>>>(attended, qgate, steps * Q);
    if (cast) batch_cast(d, attended, half, steps * Q);
    batch_project(d, matrices[5], steps, attended, half, branch);
    phase(d, "qsa_proj_out");
    check(hipGetLastError());
}

// Phase 4C: 3-stage split multi-slot DeltaNet prefill:
//   Stage A: shared FP16 input projections (`qkv`, `gate`, `beta`, `alpha`) across `total_steps` rows (1 weight read).
//   Stage B: per-slot `[row_off .. row_off + slot_rows)` causal conv + recurrence updating each slot's own states.
//   Stage C: shared FP16 output projection (`post -> branch`) across `total_steps` rows (1 weight read).
template<class H>
void gdn_prefill_multi(Device& d, const DecoderLayer& plan, const sd_prefill_slot* slots, size_t num_slots,
                       size_t total_steps, size_t chunk, const float* mixed, float* branch, float* scratch,
                       bool halves_ready = false) {
    constexpr size_t W = H::hidden;
    void* const* pointers = plan.pointers.data() + 4;
    const int* kinds = plan.kinds.data() + 4;
    const Matrix qkv_weights = batch_matrix(pointers, kinds, 0, H::channels, W), gate_weights = batch_matrix(pointers, kinds, 1, H::gate, W);
    const Matrix beta_weights = batch_matrix(pointers, kinds, 2, H::value, W), alpha_weights = batch_matrix(pointers, kinds, 3, H::value, W);
    const Matrix output_weights = batch_matrix(pointers, kinds, 4, W, H::gate);
    float* qkv = scratch;
    float* gate = qkv + total_steps * H::channels;
    float* beta = gate + total_steps * H::gate;
    float* alpha = beta + total_steps * H::value;
    float* post = alpha + total_steps * H::value;
    auto* half = reinterpret_cast<__half*>(post + total_steps * H::gate);
    if (half != gdn_input_halves<H>(scratch, total_steps))
        throw std::runtime_error("gdn_input_halves mismatch in gdn_prefill_multi");
    const bool cast = batch_half(d, total_steps);
    if (cast && !halves_ready) batch_cast(d, mixed, half, total_steps * W);
    batch_project(d, qkv_weights, total_steps, mixed, half, qkv);
    batch_project(d, gate_weights, total_steps, mixed, half, gate);
    batch_project(d, beta_weights, total_steps, mixed, half, beta);
    batch_project(d, alpha_weights, total_steps, mixed, half, alpha);
    phase(d, "gdn_proj_in");

    for (size_t s = 0; s < num_slots; ++s) {
        const DecoderSlotState& st = plan.slot_states[slots[s].slot];
        void* conv = st.states[0];
        void* recurrent = st.states[1];
        const size_t off = size_t(slots[s].row_off);
        const size_t slot_rows = size_t(slots[s].rows);
        for (size_t first = 0, count = 0; first < slot_rows; first += count) {
            count = std::min(chunk, slot_rows - first);
            const size_t row_base = off + first;
            float* rows = qkv + row_base * H::channels;
#if defined(__HIPCC__)
            if (d.gdn_chunked && count > 1 && GdnChunkLayout<H>(count).total <= d.input_capacity) {
                if (d.gdn_scan_form < 0) d.gdn_scan_form = gdn_scan_form_named(std::getenv("STRAYDOG_GDN_SCAN")) == 0 ? 0 : 1;
                const bool use_half_scan = d.gdn_scan_form == 1;
                gdn_chunk_prep<H><<<dim3(unsigned((count + gdn_chunk_tokens - 1) / gdn_chunk_tokens), unsigned(H::key)), gdn_chunk_prep_threads<H>, 0, d.stream>>>(
                    rows, static_cast<const float*>(conv), static_cast<const float*>(pointers[5]),
                    beta + row_base * H::value, alpha + row_base * H::value,
                    static_cast<const float*>(pointers[6]), static_cast<const float*>(pointers[7]),
                    count, d.input, use_half_scan);
                if (use_half_scan)
                    gdn_chunk_scan<H, true><<<unsigned(H::key * 8), gdn_chunk_scan_threads, 0, d.stream>>>(
                        static_cast<float*>(recurrent), count, d.input, rows, static_cast<float*>(conv));
                else
                    gdn_chunk_scan<H, false><<<unsigned(H::key * 8), gdn_chunk_scan_threads, 0, d.stream>>>(
                        static_cast<float*>(recurrent), count, d.input, rows, static_cast<float*>(conv));
                gdn_post_rows<<<unsigned(count * H::value), 128, 0, d.stream>>>(
                    rows, gate + row_base * H::gate, static_cast<const float*>(pointers[8]),
                    post + row_base * H::gate);
                continue;
            }
#else
            if (d.gdn_chunked && count > 1 && GdnChunkLayout<H>(count).total <= d.input_capacity) {
                gdn_chunk_prep<H><<<dim3(unsigned((count + gdn_chunk_tokens - 1) / gdn_chunk_tokens), unsigned(H::key)), gdn_chunk_prep_threads<H>, 0, d.stream>>>(
                    rows, static_cast<const float*>(conv), static_cast<const float*>(pointers[5]),
                    beta + row_base * H::value, alpha + row_base * H::value,
                    static_cast<const float*>(pointers[6]), static_cast<const float*>(pointers[7]),
                    count, d.input);
                gdn_chunk_scan_cuda<H>(d, static_cast<float*>(recurrent), count, d.input, rows, static_cast<float*>(conv));
                gdn_post<<<unsigned(count * H::value), 128, 0, d.stream>>>(
                    rows, gate + row_base * H::gate, static_cast<const float*>(pointers[8]),
                    post + row_base * H::gate);
                continue;
            }
#endif
            const unsigned columns = unsigned((H::channels + 255) / 256), runs = unsigned((count + gdn_conv_run - 1) / gdn_conv_run);
            gdn_conv_edges<H><<<columns, 256, 0, d.stream>>>(rows, static_cast<float*>(conv), count, d.input);
            gdn_conv_runs<H><<<dim3(columns, runs), 256, 0, d.stream>>>(rows, d.input, static_cast<const float*>(pointers[5]), count);
            gdn_normalize_qk<H><<<unsigned(count * H::key), 128, 0, d.stream>>>(rows, count, d.input);
            gdn_pack_values<H><<<unsigned((count * H::gate + 255) / 256), 256, 0, d.stream>>>(
                rows, beta + row_base * H::value, alpha + row_base * H::value,
                static_cast<const float*>(pointers[6]), static_cast<const float*>(pointers[7]), count, d.input);
            if (d.rdna4 && count > 1)
                delta_split_sequence<H><<<delta_split_blocks<H>(), delta_columns * 8, 0, d.stream>>>(
                    static_cast<float*>(recurrent), count, d.input, rows);
#if !defined(__HIPCC__)
            else if (count > 1)
                delta_register_sequence_ahead<<<unsigned(H::value), 128, 0, d.stream>>>(
                    static_cast<float*>(recurrent), H::value, count, d.input, rows);
#endif
            else
                delta_register_sequence<<<unsigned(H::value), 128, 0, d.stream>>>(
                    static_cast<float*>(recurrent), H::value, count, d.input, rows);
            gdn_post<<<unsigned(count * H::value), 128, 0, d.stream>>>(
                rows, gate + row_base * H::gate, static_cast<const float*>(pointers[8]),
                post + row_base * H::gate);
        }
    }
    if (cast) batch_cast(d, post, half, total_steps * H::gate);
    batch_project(d, output_weights, total_steps, post, half, branch);
    phase(d, "gdn_proj_out");
    check(hipGetLastError());
}

// Phase 4C: 3-stage split multi-slot QSA prefill:
//   Stage A: shared FP16 input projections (`qgate`, `key`, `value`, `iq`, `ik`) across `total_steps` rows (1 weight read).
//   Stage B: per-slot `[row_off .. row_off + slot_rows)` normalization, KV/indexer writes & Paged attention.
//   Stage C: shared `qsa_gate` + FP16 output projection (`o_proj`) across `total_steps` rows (1 weight read).
template<class H>
void qsa_prefill_multi(Device& d, const DecoderLayer& plan, const sd_prefill_slot* slots, size_t num_slots,
                       size_t total_steps, const float* mixed, float* branch, float* scratch, int part = -1,
                       bool halves_ready = false) {
    constexpr size_t Q = H::query * 256, K = H::kv * 256, W = H::hidden;
    void* const* pointers = plan.pointers.data() + 4;
    const int* kinds = plan.kinds.data() + 4;
    const size_t rows[6] = {2 * Q, K, K, 512, 128, W}, cols[6] = {W, W, W, W, W, Q};
    Matrix matrices[6];
    for (size_t i = 0; i < 6; ++i) matrices[i] = batch_matrix(pointers, kinds, i, rows[i], cols[i]);
    float* qgate = scratch;
    float* key = qgate + total_steps * 2 * Q;
    float* value = key + total_steps * K;
    float* iq = value + total_steps * K;
    float* ik = iq + total_steps * 512;
    float* attended = ik + total_steps * 128;
    auto* half = reinterpret_cast<__half*>(attended + total_steps * Q);
    if (half != qsa_input_halves<H>(scratch, total_steps))
        throw std::runtime_error("qsa_input_halves mismatch in qsa_prefill_multi");
    float* targets[5] = {qgate, key, value, iq, ik};
    const bool cast = batch_half(d, total_steps);
    if (cast && !halves_ready) batch_cast(d, mixed, half, total_steps * W);
    for (size_t i = 0; i < 5; ++i) batch_project(d, matrices[i], total_steps, mixed, half, targets[i]);
    phase(d, "qsa_proj_in");

    const size_t context = plan.context;
    const size_t pool = context / 4 + 1;
    const Device* peer = d.sums.peer;

    for (size_t s = 0; s < num_slots; ++s) {
        const DecoderSlotState& st = plan.slot_states[slots[s].slot];
        void* kv_state = st.states[0];
        void* index_state = st.states[1];
        void* scores = st.states[2];
        const size_t off = size_t(slots[s].row_off);
        const size_t slot_rows = size_t(slots[s].rows);
        const size_t base = size_t(slots[s].position);
        const PagedKvDesc paged = paged_kv_desc_for(d, plan.paged_qsa_layer, st.paged_slot);
        float* blocks = static_cast<float*>(index_state);
        float* history_ov = paged_kv_history_for(d, plan.paged_qsa_layer, st.paged_slot, blocks, pool);
        float* history = history_ov ? history_ov : blocks + pool * 128;

        const bool batched = d.rdna4 && d.half_gemm && d.attention_scores && slot_rows > 1;
        const bool sharing = H::parts == 2 && part >= 0 && batched && peer && peer->rdna4 && peer->half_gemm && peer->attention_scores &&
                             context <= 262144 && d.sums.capacity % 8 == 0 && d.sums.capacity == peer->sums.capacity;
        size_t iv_valid = 0;
        for (size_t span = 0; span < slot_rows; span += 2048) {
            const size_t span_rows = std::min<size_t>(2048, slot_rows - span);
            const size_t groups = (span_rows + qsa_group - 1) / qsa_group;
            const size_t chunks = (span_rows + 255) / 256;
            const bool shared = sharing && chunks > 1 && span_rows * qsa_share_blocks * 2 <= d.sums.capacity * 4;
            const size_t stride = (base + span + span_rows) / 4 + 1;
            auto* marks = reinterpret_cast<uint32_t*>(d.attention_scores);
            uint32_t* union_blocks = marks + groups * stride;
            uint32_t* union_masks = union_blocks + groups * qsa_group_capacity;
            uint32_t* union_counts = union_masks + groups * qsa_group_capacity;
            const KvView kv = kv_for_prefill(d, kv_state, context, base + span, span_rows);
            if (paged.page_table && (kv.staged || kv.mirror))
                throw std::runtime_error("Paged KV cannot be combined with host KV staging or mirrors");
            const bool per_token = batched && (kv.staged || !d.host_states.count(kv_state)) && base + span >= qsa_prompt_from;
            if (batched && groups * (stride + 2 * qsa_group_capacity) + groups > attention_score_bytes / 4)
                throw std::runtime_error("QSA multi-slot prefill marks exceed the attention scratch");
            if (batched && !per_token) check(hipMemsetAsync(marks, 0, groups * stride * 4, d.stream));
            for (size_t first = span; first < span + span_rows; first += 256) {
                const size_t count = std::min<size_t>(256, span + span_rows - first);
                const size_t position = base + first;
                const size_t selected = std::min(position + count, size_t(2052));
                const bool own = !shared || (first - span) / 256 % 2 == size_t(part);
                const size_t rbase = off + first;
                float* chunk_q = qgate + rbase * 2 * Q;
                float* chunk_iq = iq + rbase * 512;
                float* chunk_ik = ik + rbase * 128;
                float* queries = per_token && !own ? attended + rbase * Q : d.input;
                qsa_normalize<<<unsigned(count * H::query), 256, 0, d.stream>>>(
                    chunk_q, static_cast<const float*>(pointers[6]), H::query, 256, 512, position, queries);
                qsa_normalize<<<unsigned(count * H::kv), 256, 0, d.stream>>>(
                    key + rbase * K, static_cast<const float*>(pointers[7]), H::kv, 256, 256, position, d.input + count * Q);
                check(hipMemcpyAsync(d.input + count * (Q + K), value + rbase * K, count * K * 4, hipMemcpyDeviceToDevice, d.stream));
                if (own) qsa_normalize<<<unsigned(count * 4), 128, 0, d.stream>>>(
                    chunk_iq, static_cast<const float*>(pointers[8]), 4, 128, 128, position, chunk_iq);
                const size_t completed = (position + count) / 4 - position / 4;
                if (completed)
                    qsa_pool<<<unsigned(completed), 128, 0, d.stream>>>(
                        chunk_ik, history, static_cast<const float*>(pointers[9]), pool, position, blocks, paged);
                qsa_save_history<<<unsigned((std::min(count, qsa_history) * 128 + 255) / 256), 256, 0, d.stream>>>(
                    chunk_ik, position, count, history);
                if (own) qsa_index_chunk<H>(d, chunk_iq, blocks, pool, position, count, selected,
                                            static_cast<float*>(scores), d.input, per_token, &iv_valid, paged);
                write_attention_kv<H><<<unsigned((count * K + 255) / 256), 256, 0, d.stream>>>(
                    d.kv_row, kv.kv, kv.capacity, position, count, d.input, nullptr, nullptr, kv.mirror, kv.mirror_rows, paged);
                if (per_token) {
                    if (own) {
                        if (shared)
                            qsa_send_blocks<H><<<unsigned(count), 128, 0, d.stream>>>(
                                d.input, count, selected, first - span,
                                reinterpret_cast<uint16_t*>(d.sums.peer_inbox), d.sums.state, d.sums.capacity * 2);
                        qsa_prompt_chunk<H>(d, kv.kv, kv.capacity, position, count, selected, d.input, attended + rbase * Q, paged);
                    }
                } else if (batched) {
                    cast_half<<<unsigned((count * Q + 255) / 256), 256, 0, d.stream>>>(d.input, half + rbase * Q, count * Q);
                    if (!shared)
                        qsa_mark_blocks<H><<<unsigned(count), 256, 0, d.stream>>>(d.input, count, selected, first - span, stride, marks);
                    else if (own)
                        qsa_mark_send<H><<<unsigned(count), 128, 0, d.stream>>>(
                            d.input, count, selected, position, first - span, stride, marks,
                            reinterpret_cast<uint16_t*>(d.sums.peer_inbox), d.sums.state, d.sums.capacity * 2);
                } else {
                    qsa_attention<H>(d, kv.kv, kv.capacity, position, count, selected, d.input, attended + rbase * Q,
                                     nullptr, kv.mirror, kv.mirror_rows, paged);
                }
            }
            if (shared) {
                qsa_share_signal(d);
                const size_t theirs = size_t(1 - part), turns = chunks > theirs ? (chunks - theirs + 1) / 2 : 0;
                if (per_token)
                    qsa_prompt_received<H>(d, kv.kv, kv.capacity, base + span, span_rows, theirs, turns, attended + (off + span) * Q,
                                           reinterpret_cast<const uint16_t*>(d.sums.inbox), d.sums.state, d.sums.capacity * 2, paged);
                else
                    qsa_mark_received<<<dim3(256, unsigned(turns)), 128, 0, d.stream>>>(
                        base + span, theirs, span_rows, stride, marks,
                        reinterpret_cast<const uint16_t*>(d.sums.inbox), d.sums.state, d.sums.capacity * 2);
            }
#if defined(__HIPCC__)
            if (batched && !per_token) {
                constexpr unsigned qsa_flash_threads = qsa_flash_wmma_threads<H>;
                qsa_union_blocks<H><<<unsigned(groups), 256, 0, d.stream>>>(marks, stride, base + span, span_rows, union_blocks, union_masks, union_counts);
                qsa_flash_wmma<H><<<dim3(unsigned(groups), unsigned(H::kv)), qsa_flash_threads, 0, d.stream>>>(
                    d.kv_row, kv.kv, kv.capacity, base + span, span_rows, half + (off + span) * Q, union_blocks,
                    union_masks, union_counts, attended + (off + span) * Q, nullptr, 0, paged);
            }
#endif
            kv_after_prefill(d, kv, kv_state, context, base + span, span_rows);
        }
    }
    qsa_gate<<<unsigned((total_steps * Q + 255) / 256), 256, 0, d.stream>>>(attended, qgate, total_steps * Q);
    if (cast) batch_cast(d, attended, half, total_steps * Q);
    batch_project(d, matrices[5], total_steps, attended, half, branch);
    phase(d, "qsa_proj_out");
    check(hipGetLastError());
}
