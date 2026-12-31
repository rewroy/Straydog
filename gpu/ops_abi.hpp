// Generic buffer ops, graph capture, multi-GPU reduction, and routed expert C ABI (included by kernels.cpp inside extern "C").
// ---- Ops over device buffers (ops.hpp) ----

int sd_gemm_check_start(void* handle) {
    try {
        auto& value = device(handle);
        if (value.gemm_checks || value.op_recording || !value.graphs.empty())
            throw std::runtime_error("GEMM checks must start once before graphs");
        value.gemm_checks = static_cast<uint64_t*>(allocate(value, 8 * sizeof(uint64_t)));
        check(hipMemsetAsync(value.gemm_checks, 0, 8 * sizeof(uint64_t), value.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_gemm_check_read(void* handle, uint64_t* counters, uint64_t count) {
    try {
        auto& value = device(handle);
        if (!value.gemm_checks || !counters || count != 8)
            throw std::runtime_error("GEMM checks need an enabled device and eight output counters");
        download(value, counters, value.gemm_checks, 8 * sizeof(uint64_t));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

void* sd_buffer(void* handle, uint64_t bytes) {
    try {
        auto& value = device(handle);
        const size_t available=budget_available(value);
        if (!bytes || bytes > available || allocation_tail > available - bytes)
            throw std::runtime_error(budget_exceeded(value, bytes));
        void* pointer = nullptr;
        check(hipMalloc(&pointer, size_t(bytes) + allocation_tail));
        try { value.allocations.emplace(pointer, size_t(bytes)); }
        catch (...) { cleanup(hipFree(pointer)); throw; }
        value.used += size_t(bytes) + allocation_tail;
        check(hipMemsetAsync(pointer, 0, size_t(bytes) + allocation_tail, value.stream));
        // Uploads use another stream. Return only after the zeros land, or a late memset wipes them.
        check(hipStreamSynchronize(value.stream));
        return pointer;
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

int sd_buffer_write(void* handle, void* buffer, uint64_t offset, const void* data, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (!data || offset > UINT64_MAX - bytes) throw std::runtime_error("invalid Straydog buffer write");
        op_span(value, static_cast<uint8_t*>(buffer) + offset, size_t(bytes), "a written buffer");
        written(value, buffer);
        upload(value, static_cast<uint8_t*>(buffer) + offset, data, size_t(bytes));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_buffer_read(void* handle, const void* buffer, uint64_t offset, void* output, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (!output || offset > UINT64_MAX - bytes) throw std::runtime_error("invalid Straydog buffer read");
        op_span(value, static_cast<const uint8_t*>(buffer) + offset, size_t(bytes), "a read buffer");
        download(value, output, static_cast<const uint8_t*>(buffer) + offset, size_t(bytes));
        if (!value.retired_graphs.empty()) {
            for (auto& g : value.retired_graphs) {
                if (g.executable) cleanup(hipGraphExecDestroy(g.executable));
                if (g.graph) cleanup(hipGraphDestroy(g.graph));
            }
            value.retired_graphs.clear();
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// An asynchronous read of up to readback_capacity bytes: the copy is queued behind the work queued so
// far and lands in page-locked memory; finish waits for that copy alone (work queued after the start
// keeps the device busy meanwhile) and returns the bytes. One read is outstanding at a time.
constexpr size_t readback_capacity = size_t(8) << 20;
int sd_buffer_read_start(void* handle, const void* buffer, uint64_t offset, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (!bytes || bytes > readback_capacity || offset > UINT64_MAX - bytes) throw std::runtime_error("invalid Straydog read");
        op_span(value, static_cast<const uint8_t*>(buffer) + offset, size_t(bytes), "a read buffer");
        if (!value.readback) {
            if (host_allocate(reinterpret_cast<void**>(&value.readback), readback_capacity, hipHostMallocDefault) != hipSuccess) {
                // (a machine short of memory: a pageable buffer, which a copy to it fills before it returns)
                (void)hipGetLastError();
                value.readback_pageable.resize(readback_capacity);
                value.readback = value.readback_pageable.data();
                value.readback_pinned = false;
            }
            check(hipEventCreateWithFlags(&value.readback_done, hipEventDisableTiming));
        }
        check(hipMemcpyAsync(value.readback, static_cast<const uint8_t*>(buffer) + offset, size_t(bytes), hipMemcpyDeviceToHost,
                             value.stream));
        check(hipEventRecord(value.readback_done, value.stream));
        value.readback_bytes = size_t(bytes);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_buffer_read_finish(void* handle, void* output, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (!output || !value.readback_bytes || bytes != value.readback_bytes) throw std::runtime_error("no such Straydog read");
        check(hipEventSynchronize(value.readback_done));
        std::memcpy(output, value.readback, size_t(bytes));
        value.readback_bytes = 0;
        if (!value.retired_graphs.empty()) {
            for (auto& g : value.retired_graphs) {
                if (g.executable) cleanup(hipGraphExecDestroy(g.executable));
                if (g.graph) cleanup(hipGraphDestroy(g.graph));
            }
            value.retired_graphs.clear();
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// A copy between two devices' allocations, after the work queued on the source: the target's later
// work waits for the bytes and the source's for the copy (which may overwrite them). Peer access is
// enabled at the first copy between two devices that have it.
int sd_buffer_copy_peer(void* to, void* target, void* from, const void* source, uint64_t bytes) {
    try {
        Device& a = device(from);
        if (!bytes) throw std::runtime_error("invalid Straydog copy");
        op_span(a, source, size_t(bytes), "a copied buffer");
        Device& b = device(to);
        op_span(b, target, size_t(bytes), "a copy target");
        if (&a == &b) {
            check(hipMemcpyAsync(target, source, size_t(bytes), hipMemcpyDeviceToDevice, b.stream));
            return 0;
        }
        (void)ensure_peer_pair(a.ordinal, b.ordinal, false);
        on_device(a.ordinal, [&]() { check(hipEventRecord(a.handoff, a.stream)); });
        on_device(b.ordinal, [&]() {
            check(hipStreamWaitEvent(b.stream, a.handoff, 0));
            check(hipMemcpyPeerAsync(target, b.ordinal, source, a.ordinal, size_t(bytes), b.stream));
            check(hipEventRecord(b.handoff, b.stream));
        });
        on_device(a.ordinal, [&]() { check(hipStreamWaitEvent(a.stream, b.handoff, 0)); });
#if !defined(__HIPCC__)
        on_device(a.ordinal, [&]() { flush_if_not_capturing(a); });
        on_device(b.ordinal, [&]() { flush_if_not_capturing(b); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

static int op_linear_checked(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, uint64_t first_row,
                             const float* input, uint64_t input_stride, uint64_t steps, float* output, uint64_t output_stride,
                             float* scratch, uint64_t scratch_bytes, int precision) {
    try {
        auto& value = device(handle);
        input_stride = input_stride ? input_stride : cols;
        output_stride = output_stride ? output_stride : rows;
        if (!rows || !cols || !steps || input_stride < cols || output_stride < rows)
            throw std::runtime_error("invalid Straydog linear shape");
        const size_t row_bytes = matrix_row_bytes(kind, cols);
        op_span(value, weights, size_t(first_row + rows) * row_bytes, "a weight matrix");
        op_span(value, input, size_t((steps - 1) * input_stride + cols) * 4, "a linear input");
        op_span(value, output, size_t((steps - 1) * output_stride + rows) * 4, "a linear output");
        const uint64_t gemv_limit = (value.q8_wide && gemv_q8_wide_kind(kind)) ? uint64_t(gemv_wide_vectors) : uint64_t(gemv_verify_vectors);
        const uint8_t* w_ptr = static_cast<const uint8_t*>(weights) + first_row * row_bytes;
        const bool is_soa_no_gemv =
            (kind == 12 && q4k_is_soa_range(value, w_ptr, size_t(rows), size_t(cols))) ||
            (kquant_k16_kind(kind) && !(value.q8_decode || value.q8_wide) &&
             kquant_k16_is_soa_range(value, kind, w_ptr, size_t(rows), size_t(cols))) ||
            (kind == 8 && !(value.q8_decode || value.q8_wide) && q8_is_soa_range(value, w_ptr, size_t(rows), size_t(cols)));
        if (steps > gemv_limit || is_soa_no_gemv) op_span(value, scratch, size_t(scratch_bytes), "a linear scratch");
        op_linear(value, static_cast<const uint8_t*>(weights), kind, size_t(rows), size_t(cols), size_t(first_row), input,
                  size_t(input_stride), size_t(steps), output, size_t(output_stride), scratch, size_t(scratch_bytes), precision);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_linear_gemm_half(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, uint64_t first_row,
                           const void* input, uint64_t steps, float* output, uint64_t output_stride, float* scratch, uint64_t scratch_bytes) {
    try {
        auto& value = device(handle);
        output_stride = output_stride ? output_stride : rows;
        if (!rows || !cols || steps <= uint64_t(gemv_max_vectors) || output_stride < rows || !value.blas)
            throw std::runtime_error("invalid Straydog FP16 linear shape");
        const size_t row_bytes = matrix_row_bytes(kind, cols);
        op_span(value, weights, size_t(first_row + rows) * row_bytes, "a weight matrix");
        op_span(value, input, size_t(steps * cols) * 2, "an FP16 linear input");
        op_span(value, output, size_t((steps - 1) * output_stride + rows) * 4, "a linear output");
        op_span(value, scratch, size_t(scratch_bytes), "a linear scratch");
        const Matrix matrix{static_cast<const uint8_t*>(weights) + first_row * row_bytes, row_bytes, size_t(rows), size_t(cols), 0, 0, 0, kind};
        // (the pieces sd_op_linear_gemm's would be, its rounded input at the scratch's end: the same GEMMs)
        const size_t input_bytes = (size_t(steps * cols) * 2 + 255) & ~size_t(255);
        if (scratch_bytes <= input_bytes) throw std::runtime_error("Straydog op: GEMM scratch holds no row");
        op_linear_half(value, matrix, static_cast<const __half*>(input), size_t(steps), output, size_t(output_stride), scratch,
                       size_t(scratch_bytes) - input_bytes);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_half_rows(void* handle, const float* input, uint64_t stride, uint64_t cols, uint64_t steps, void* output) {
    try {
        auto& value = device(handle);
        if (!input || !output || !cols || !steps || stride < cols) throw std::runtime_error("invalid Straydog half rows");
        op_span(value, input, size_t((steps - 1) * stride + cols) * 4, "rows to round");
        op_span(value, output, size_t(steps * cols) * 2, "rounded rows");
        launch_half_rows(value.stream, input, size_t(stride), size_t(cols), size_t(steps), static_cast<__half*>(output));
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_linear(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, uint64_t first_row,
                 const float* input, uint64_t input_stride, uint64_t steps, float* output, uint64_t output_stride,
                 float* scratch, uint64_t scratch_bytes) {
    return op_linear_checked(handle, weights, kind, rows, cols, first_row, input, input_stride, steps, output, output_stride,
                             scratch, scratch_bytes, -1);
}

int sd_op_linear_gemm(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, uint64_t first_row,
                      const float* input, uint64_t input_stride, uint64_t steps, float* output, uint64_t output_stride,
                      float* scratch, uint64_t scratch_bytes, int half_precision) {
    if (half_precision != 0 && half_precision != 1) {
        last_error = "Straydog linear GEMM precision must be 0 (F32) or 1 (FP16)";
        return -1;
    }
    return op_linear_checked(handle, weights, kind, rows, cols, first_row, input, input_stride, steps, output, output_stride,
                             scratch, scratch_bytes, half_precision);
}

int sd_repack_q8_soa(void* handle, const void* weights, uint64_t rows, uint64_t cols) {
    try {
        auto& value = device(handle);
        if (!weights || !rows || !cols) return 0;
        const size_t row_bytes = matrix_row_bytes(8, cols);
        op_span(value, weights, checked_product({rows, row_bytes}), "a Q8_0 weight matrix");
        return q8_maybe_repack_soa_min(value, static_cast<const uint8_t*>(weights), size_t(rows), size_t(cols), 16) ? 1 : 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_repack_kquant_soa(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols) {
    try {
        auto& value = device(handle);
        if (!weights || !rows || !cols || !kquant_k16_kind(kind)) return 0;
        const size_t row_bytes = matrix_row_bytes(kind, cols);
        op_span(value, weights, checked_product({rows, row_bytes}), "a K-quant weight matrix");
        return kquant_k16_maybe_repack(value, static_cast<const uint8_t*>(weights), kind, size_t(rows), size_t(cols), 16) ? 1 : 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Fused Q8_0 SoA linear + clamped ReLU^2 activation for decode/verify rows (returns 0 if handled, 1 if fallback needed).
int sd_op_linear_relu2(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols,
                       const float* input, uint64_t input_stride, uint64_t steps,
                       float* output, uint64_t output_stride, float clamp) {
    try {
        auto& value = device(handle);
        if (kind != 8 || !rows || !cols || !steps || steps > 16 || clamp <= 0.0f) return 1;
        const size_t in_stride = input_stride ? size_t(input_stride) : size_t(cols);
        const size_t out_stride = output_stride ? size_t(output_stride) : size_t(rows);
        if (in_stride < size_t(cols) || out_stride < size_t(rows)) {
            throw std::runtime_error("invalid Straydog linear_relu2 stride");
        }
        const size_t row_bytes = matrix_row_bytes(kind, cols);
        op_span(value, weights, checked_product({rows, row_bytes}), "a linear_relu2 weight matrix");
        op_span(value, input, checked_floats({steps, uint64_t(in_stride)}), "a linear_relu2 input");
        op_span(value, output, checked_floats({steps, uint64_t(out_stride)}), "a linear_relu2 output");
        FixedGemv list{};
        list.count = 1;
        list.input_stride = uint32_t(in_stride);
        list.output_stride = uint32_t(out_stride);
        list.items[0].matrix = Matrix{static_cast<const uint8_t*>(weights), row_bytes, size_t(rows), size_t(cols), 0, 0, 0, kind, 0};
        unsigned lanes = gemv_lanes(list.items[0].matrix, input);
        size_t align_tmp = 0;
        if (lanes == 2 && op_lanes > 2 && cols / gemv_unit(kind, align_tmp) >= 32) lanes = std::min(32u, op_lanes);
        list.items[0].lanes = gemv_q8_lanes(value, list.items[0].matrix, lanes);
        if (q8_gemv_soa_try(value, list, input, size_t(steps), output, nullptr, clamp)) {
            return 0;
        }
        return 1;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// ---- Graphs of ops (kept in Device::graphs under "op" and the caller's key) ----

extern "C++" {
static std::string op_graph_key(uint64_t key) {
    std::string name("op");
    name.append(reinterpret_cast<const char*>(&key), sizeof(key));
    return name;
}
} // extern "C++"

int sd_graph_begin(void* handle) {
    try {
        auto& value = device(handle);
        if (value.op_recording) throw std::runtime_error("a Straydog graph is already being recorded");
        // (made here, not by the route's launch: a capture takes no allocation)
        if (!value.route_counter) {
            value.route_counter = static_cast<unsigned*>(allocate(value, 4));
            check(hipMemset(value.route_counter, 0, 4));
        }
        check(hipStreamBeginCapture(value.stream, hipStreamCaptureModeThreadLocal));
        value.op_recording = true;
        value.q4k_prepacked_input = nullptr;
        value.q4k_prepacked_cols = 0;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_graph_end(void* handle, uint64_t key, int keep) {
    try {
        auto& value = device(handle);
        if (!value.op_recording) throw std::runtime_error("no Straydog graph is being recorded");
        value.op_recording = false;
        value.q4k_prepacked_input = nullptr;
        value.q4k_prepacked_cols = 0;
        CachedGraph made{};
        check(hipStreamEndCapture(value.stream, &made.graph));
        if (!keep) {
            cleanup(hipGraphDestroy(made.graph));
            return 0;
        }
        const hipError_t instantiated = hipGraphInstantiate(&made.executable, made.graph, nullptr, nullptr, 0);
        if (instantiated != hipSuccess) {
            cleanup(hipGraphDestroy(made.graph));
            check(instantiated);
        }
        auto& slot = value.graphs[op_graph_key(key)];
        // Defer destroying replaced graphs until the next completed readback sync: another TP GPU's
        // stream on this thread may still be inside `hipStreamBeginCapture(ThreadLocal)` when GPU 0
        // finishes `sd_graph_end`, where calling `hipStreamSynchronize` fails with error 900.
        if (slot.executable || slot.graph) {
            value.retired_graphs.push_back(std::move(slot));
        }
        slot = std::move(made);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_graph_run(void* handle, uint64_t key) {
    try {
        auto& value = device(handle);
        const auto found = value.graphs.find(op_graph_key(key));
        if (found == value.graphs.end()) return 1;
        graph_launch(value, found->second);
        ++value.graph_replays;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_devices_flush(void* const* handles, uint64_t devices) {
    try {
#if !defined(__HIPCC__)
        if (!handles || !devices || devices > 8) throw std::runtime_error("invalid Straydog devices");
        for (size_t i = 0; i < devices; ++i) {
            Device& d = device(handles[i]);
            on_device(d.ordinal, [&]() { flush_launches(d); });
        }
#else
        (void)handles;
        (void)devices;
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_linears(void* handle, const sd_linear* items, uint64_t count, uint64_t steps, uint64_t input_stride,
                  uint64_t output_stride, float* scratch, uint64_t scratch_bytes) {
    try {
        auto& value = device(handle);
        if (!items || !count || count > gemv_fixed_items || !steps) throw std::runtime_error("invalid Straydog linears");
        Matrix matrices[gemv_fixed_items];
        const float* input = nullptr;
        float* output = nullptr;
        bool shared = true;
        for (size_t i = 0; i < count; ++i) {
            const sd_linear& item = items[i];
            const size_t in_stride = input_stride ? input_stride : item.cols, out_stride = output_stride ? output_stride : item.rows;
            if (!item.rows || !item.cols || in_stride < item.cols || out_stride < item.rows || uintptr_t(item.input) % 4 ||
                uintptr_t(item.output) % 4)
                throw std::runtime_error("invalid Straydog linear shape");
            const size_t row_bytes = matrix_row_bytes(item.kind, item.cols);
            op_span(value, item.weights, size_t(item.first_row + item.rows) * row_bytes, "a weight matrix");
            op_span(value, item.input, ((steps - 1) * in_stride + item.cols) * 4, "a linear input");
            op_span(value, item.output, ((steps - 1) * out_stride + item.rows) * 4, "a linear output");
            matrices[i] = {static_cast<const uint8_t*>(item.weights) + item.first_row * row_bytes, row_bytes, size_t(item.rows),
                           size_t(item.cols), 0, 0, 0, item.kind};
            input = !input || item.input < input ? item.input : input;
            output = !output || item.output < output ? item.output : output;
            shared &= steps == 1 || input_stride != 0;
        }
        bool all_q8_wide = true;
        bool any_soa_no_gemv = false;
        for (size_t i = 0; i < count; ++i) {
            all_q8_wide &= gemv_q8_wide_kind(items[i].kind);
            if ((matrices[i].kind == 12 && q4k_is_soa_range(value, matrices[i].data, matrices[i].rows, matrices[i].cols)) ||
                (kquant_k16_kind(matrices[i].kind) && !(value.q8_decode || value.q8_wide) &&
                 kquant_k16_is_soa_range(value, matrices[i].kind, matrices[i].data, matrices[i].rows, matrices[i].cols)) ||
                (matrices[i].kind == 8 && !(value.q8_decode || value.q8_wide) && q8_is_soa_range(value, matrices[i].data, matrices[i].rows, matrices[i].cols))) {
                any_soa_no_gemv = true;
            }
        }
        const bool q8_fast = value.q8_wide && all_q8_wide;
        const uint64_t gemv_limit = q8_fast ? uint64_t(gemv_wide_vectors) : uint64_t(gemv_verify_vectors);
        if (!any_soa_no_gemv && steps <= gemv_limit && shared) {
            // One launch: every item addressed from the lowest input and output.
            for (size_t i = 0; i < count; ++i) {
                matrices[i].input_offset = size_t(items[i].input - input);
                matrices[i].output_offset = size_t(items[i].output - output);
            }
            gemv(value, matrices, size_t(count), input, output, size_t(steps), size_t(input_stride), size_t(output_stride), {},
                 op_lanes);
        } else if (!any_soa_no_gemv && steps <= 16 && shared && q8_fast) {
            for (size_t i = 0; i < count; ++i) {
                matrices[i].input_offset = size_t(items[i].input - input);
                matrices[i].output_offset = size_t(items[i].output - output);
            }
            if (!gemv_q8_wide_try(value, matrices, size_t(count), input, output, size_t(steps),
                                  size_t(input_stride), size_t(output_stride), nullptr, op_lanes)) {
                for (size_t i = 0; i < count; ++i) {
                    const size_t in_stride = input_stride ? size_t(input_stride) : size_t(items[i].cols);
                    const size_t out_stride = output_stride ? size_t(output_stride) : size_t(items[i].rows);
                    op_linear(value, static_cast<const uint8_t*>(items[i].weights), items[i].kind, size_t(items[i].rows),
                              size_t(items[i].cols), size_t(items[i].first_row), items[i].input, in_stride, size_t(steps),
                              items[i].output, out_stride, scratch, size_t(scratch_bytes));
                }
            }
        } else if (steps > gemv_limit || any_soa_no_gemv) {
            op_span(value, scratch, size_t(scratch_bytes), "a linear scratch");
            // Several half GEMMs of one row range used to round those rows once per matrix. Round once
            // when every item reads the same rows (same pointer, width and stride); each product is then
            // the half GEMM op_linear would run on that cast.
            const size_t stride0 = input_stride ? size_t(input_stride) : size_t(items[0].cols);
            bool one_input = value.half_gemm;
            for (size_t i = 0; one_input && i < count; ++i) {
                const size_t stride = input_stride ? size_t(input_stride) : size_t(items[i].cols);
                one_input = items[i].input == items[0].input && items[i].cols == items[0].cols && stride == stride0;
            }
            if (one_input) {
                if (!value.blas) throw std::runtime_error("Straydog op: GEMM needs a BLAS handle");
                const StagedHalfInput half = stage_half_gemm_input(value, items[0].input, stride0, size_t(items[0].cols),
                                                                   size_t(steps), scratch, size_t(scratch_bytes));
                for (size_t i = 0; i < count; ++i)
                    op_linear_half(value, matrices[i], half.rows, size_t(steps), items[i].output,
                                   output_stride ? size_t(output_stride) : size_t(items[i].rows), scratch, half.scratch_bytes);
            } else {
                for (size_t i = 0; i < count; ++i)
                    op_linear(value, static_cast<const uint8_t*>(items[i].weights), items[i].kind, size_t(items[i].rows),
                              size_t(items[i].cols), size_t(items[i].first_row), items[i].input,
                              size_t(input_stride ? input_stride : items[i].cols), size_t(steps), items[i].output,
                              size_t(output_stride ? output_stride : items[i].rows), scratch, size_t(scratch_bytes));
            }
        } else {
            for (size_t i = 0; i < count; ++i)
                op_linear(value, static_cast<const uint8_t*>(items[i].weights), items[i].kind, size_t(items[i].rows),
                          size_t(items[i].cols), size_t(items[i].first_row), items[i].input,
                          size_t(input_stride ? input_stride : items[i].cols), size_t(steps), items[i].output,
                          size_t(output_stride ? output_stride : items[i].rows), scratch, size_t(scratch_bytes));
        }
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_rms_norm(void* handle, const float* input, const float* weight, uint64_t rows, uint64_t width, float eps,
                   float* output) {
    try {
        auto& value = device(handle);
        if (!rows || !width) throw std::runtime_error("invalid Straydog norm shape");
        op_span(value, input, size_t(rows * width) * 4, "a norm input");
        op_span(value, weight, size_t(width) * 4, "a norm weight");
        op_span(value, output, size_t(rows * width) * 4, "a norm output");
        op_rms_norm_kernel<<<unsigned(rows), 256, 0, value.stream>>>(input, weight, size_t(width), eps, output);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_norm_rope(void* handle, const float* input, const float* weight, uint64_t rows, uint64_t width, float eps,
                   uint64_t rope_dims, const int32_t* positions, const float* frequencies, const int32_t* out_rows, float* out,
                   uint64_t out_count) {
    try {
        auto& value = device(handle);
        if (!rows || !width || rope_dims % 2 || rope_dims > width || (!out_rows && out_count < rows))
            throw std::runtime_error("invalid Straydog norm shape");
        op_span(value, input, size_t(rows * width) * 4, "a norm input");
        op_span(value, weight, size_t(width) * 4, "a norm weight");
        if (rope_dims) {
            op_span(value, positions, size_t(rows) * 4, "rope positions");
            op_span(value, frequencies, size_t(rope_dims / 2) * 4, "rope frequencies");
        }
        op_span(value, out, size_t(out_count * width) * 4, "a norm output");
        if (out_rows) {
            op_span(value, out_rows, size_t(rows) * 4, "output rows");
            if (out == input) throw std::runtime_error("a scattered norm cannot run in place");
        }
        const AttentionTurnsView turns = attention_turns_for_rope(value, size_t(rows), size_t(rope_dims / 2));
        op_norm_rope_kernel<<<unsigned(rows), 256, 0, value.stream>>>(input, weight, size_t(width), eps, size_t(rope_dims / 2),
                                                                     positions, frequencies, out_rows, out, turns.forward, turns.inverse);
        check(hipGetLastError());
        if (turns.publish) attention_turns_mark_ready(value, size_t(rows), size_t(rope_dims / 2));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_rope(void* handle, float* x, uint64_t rows, uint64_t vectors, uint64_t width, uint64_t rope_dims,
               const int32_t* positions, const float* frequencies, int inverse) {
    try {
        auto& value = device(handle);
        if (!rows || !vectors || !rope_dims || rope_dims % 2 || rope_dims > width) throw std::runtime_error("invalid Straydog rope shape");
        op_span(value, x, size_t(rows * vectors * width) * 4, "a rotated buffer");
        op_span(value, positions, size_t(rows) * 4, "rope positions");
        op_span(value, frequencies, size_t(rope_dims / 2) * 4, "rope frequencies");
        const size_t count = size_t(rows * vectors * (rope_dims / 2));
        op_rope_kernel<<<unsigned((count + 255) / 256), 256, 0, value.stream>>>(x, count, size_t(vectors), size_t(width),
                                                                               size_t(rope_dims / 2), positions, frequencies, inverse);
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

static unsigned op_blocks(size_t count) { return unsigned((count + 255) / 256); }

int sd_op_hc_coefficients(void* handle, const float* mixes, const float* stream, uint64_t rows, uint64_t hc, uint64_t width,
                          const float* base, const float* scale, uint64_t iterations, float eps, float norm_eps,
                          float* pre, float* post, float* comb) {
    SD_OP_BEGIN
    if (!rows || !hc || hc > 8 || !width) throw std::runtime_error("invalid Straydog hyper-connection shape");
    const size_t mix = size_t((2 + hc) * hc);
    op_span(value, mixes, size_t(rows) * mix * 4, "hyper-connection mixes");
    op_span(value, stream, size_t(rows * hc * width) * 4, "a stream");
    op_span(value, base, mix * 4, "hyper-connection base");
    op_span(value, scale, 12, "hyper-connection scale");
    op_span(value, pre, size_t(rows * hc) * 4, "pre coefficients");
    op_span(value, post, size_t(rows * hc) * 4, "post coefficients");
    op_span(value, comb, size_t(rows * hc * hc) * 4, "combination coefficients");
    op_hc_coefficients_kernel<<<unsigned(rows), 256, 0, value.stream>>>(mixes, stream, size_t(hc), size_t(width), base, scale,
                                                                     size_t(iterations), eps, norm_eps, pre, post, comb);
    SD_OP_END
}

int sd_op_hc_collapse(void* handle, const float* stream, const float* pre, uint64_t rows, uint64_t hc, uint64_t width, float* out) {
    SD_OP_BEGIN
    op_span(value, stream, size_t(rows * hc * width) * 4, "a stream");
    op_span(value, pre, size_t(rows * hc) * 4, "pre coefficients");
    op_span(value, out, size_t(rows * width) * 4, "a collapsed output");
    op_hc_collapse_kernel<<<op_blocks(size_t(rows * width)), 256, 0, value.stream>>>(stream, pre, size_t(rows), size_t(hc), size_t(width), out);
    SD_OP_END
}

int sd_op_hc_mean(void* handle, const float* stream, uint64_t rows, uint64_t hc, uint64_t width, uint64_t skip, float* out,
                  uint64_t stride, uint64_t offset) {
    SD_OP_BEGIN
    if (!rows || !hc || !width || skip >= rows || offset + width > stride) throw std::runtime_error("invalid Straydog hc mean");
    op_span(value, stream, size_t(rows * hc * width) * 4, "a stream");
    op_span(value, out, size_t(((rows - skip - 1) * stride + offset + width)) * 4, "hc means");
    op_hc_mean_kernel<<<op_blocks(size_t(rows * width)), 256, 0, value.stream>>>(stream, size_t(rows), size_t(hc), size_t(width),
                                                                                  size_t(skip), out, size_t(stride), size_t(offset));
    SD_OP_END
}

int sd_op_hc_expand(void* handle, const float* x, const float* residual, const float* post, const float* comb, uint64_t rows,
                    uint64_t hc, uint64_t width, float* out) {
    SD_OP_BEGIN
    op_span(value, x, size_t(rows * width) * 4, "a sublayer output");
    op_span(value, residual, size_t(rows * hc * width) * 4, "a residual stream");
    op_span(value, post, size_t(rows * hc) * 4, "post coefficients");
    op_span(value, comb, size_t(rows * hc * hc) * 4, "combination coefficients");
    op_span(value, out, size_t(rows * hc * width) * 4, "an expanded stream");
    if (out == residual) throw std::runtime_error("Straydog hyper-connection expansion cannot run in place");
    op_hc_expand_kernel<<<op_blocks(size_t(rows * hc * width)), 256, 0, value.stream>>>(x, residual, post, comb, size_t(rows),
                                                                                    size_t(hc), size_t(width), out);
    SD_OP_END
}

// sd_op_hc_step; with `channel` (0 or 1, else -1), x is this device's part of a part link's sum.
static int hc_step_op(void* handle, int channel, const float* x, const float* residual, const float* post_in, const float* comb_in,
                      float* stream, const float* fn, const float* base, const float* scale, uint64_t iterations, float eps,
                      float norm_eps, const float* collapse, const float* norm_weight, uint64_t rows, uint64_t hc, uint64_t width,
                      float* workspace, uint64_t workspace_bytes, float* pre, float* post, float* comb, float* out) {
    SD_OP_BEGIN
    // (rows, hc and width bounded so that no size below wraps)
    if (!rows || rows > 65535 || !hc || hc > 8 || !width || width > (uint64_t(1) << 24) || (x && stream == residual) ||
        (channel >= 0 && !x))
        throw std::runtime_error("invalid Straydog hyper-connection step");
    const PartRead link = channel >= 0 ? part_read(value, channel) : PartRead{};
    if (channel >= 0 && width > link.capacity / rows) throw std::runtime_error("a linked hyper-connection step exceeds its inbox");
    const size_t mix = size_t((2 + hc) * hc), flat = size_t(rows * hc * width);
    op_span(value, stream, flat * 4, "a stream");
    if (x) {
        op_span(value, x, size_t(rows * width) * 4, "a sublayer output");
        op_span(value, residual, flat * 4, "a residual stream");
        op_span(value, post_in, size_t(rows * hc) * 4, "post coefficients");
        op_span(value, comb_in, size_t(rows * hc * hc) * 4, "combination coefficients");
    }
    if (fn) {
        // (BF16 weights: tagged, as state rows are)
        if (state_bf16(fn)) op_span(value, state_halves(fn), mix * size_t(hc * width) * 2, "hyper-connection weights");
        else op_span(value, fn, mix * size_t(hc * width) * 4, "hyper-connection weights");
        op_span(value, base, mix * 4, "hyper-connection base");
        op_span(value, scale, 12, "hyper-connection scale");
        op_span(value, pre, size_t(rows * hc) * 4, "pre coefficients");
        op_span(value, post, size_t(rows * hc) * 4, "post coefficients");
        op_span(value, comb, size_t(rows * hc * hc) * 4, "combination coefficients");
    }
    op_span(value, collapse, size_t(rows * hc) * 4, "collapse coefficients");
    op_span(value, norm_weight, size_t(width) * 4, "a norm weight");
    op_span(value, out, size_t(rows * width) * 4, "a collapsed output");
    // The counters lead the workspace, so the same rows keep the same counters whatever the batch.
    const size_t capacity = size_t(workspace_bytes / 4) / hc_step_row_values(size_t(hc), size_t(width));
    if (capacity < rows) throw std::runtime_error("Straydog hyper-connection step workspace too small");
    op_span(value, workspace, size_t(workspace_bytes), "a hyper-connection workspace");
    auto* counters = reinterpret_cast<unsigned*>(workspace);
    const dim3 grid(unsigned((width + hc_step_columns - 1) / hc_step_columns), unsigned(rows));
    // (a long pass's rows take the weights once a block of rows: op_hc_step_rows_kernel's values are op_hc_step_kernel's)
    if (x && fn && channel < 0 && rows >= 32) {
        const size_t blocks = grid.x;
        float* const partial = workspace + capacity;
        const dim3 rows_grid(grid.x, unsigned((size_t(rows) + op_hc_step_rows - 1) / op_hc_step_rows)), finish_grid(1, unsigned(rows));
        #define SD_HC_STEP_ROWS(n) case n: \
            op_hc_step_rows_kernel<n><<<rows_grid, hc_step_threads, 0, value.stream>>>(x, residual, post_in, comb_in, stream, fn, collapse, size_t(rows), \
                size_t(width), partial, out); \
            check(hipGetLastError()); \
            op_hc_step_finish_kernel<n><<<finish_grid, hc_step_threads, 0, value.stream>>>(blocks, size_t(width), fn, base, scale, size_t(iterations), eps, norm_eps, \
                norm_weight, partial, pre, post, comb, out); break;
        switch (hc) { SD_HC_STEP_ROWS(1) SD_HC_STEP_ROWS(2) SD_HC_STEP_ROWS(3) SD_HC_STEP_ROWS(4) SD_HC_STEP_ROWS(5) SD_HC_STEP_ROWS(6) SD_HC_STEP_ROWS(7) SD_HC_STEP_ROWS(8) }
        #undef SD_HC_STEP_ROWS
        check(hipGetLastError());
        return 0;
    }
    #define SD_HC_STEP(n) case n: op_hc_step_kernel<n><<<grid, hc_step_threads, 0, value.stream>>>(x, residual, post_in, comb_in, stream, fn, \
        base, scale, size_t(iterations), eps, norm_eps, collapse, norm_weight, size_t(width), counters, workspace + capacity, pre, \
        post, comb, out, link); break;
    switch (hc) { SD_HC_STEP(1) SD_HC_STEP(2) SD_HC_STEP(3) SD_HC_STEP(4) SD_HC_STEP(5) SD_HC_STEP(6) SD_HC_STEP(7) SD_HC_STEP(8) }
    #undef SD_HC_STEP
    SD_OP_END
}

int sd_op_hc_step(void* handle, const float* x, const float* residual, const float* post_in, const float* comb_in, float* stream,
                  const float* fn, const float* base, const float* scale, uint64_t iterations, float eps, float norm_eps,
                  const float* collapse, const float* norm_weight, uint64_t rows, uint64_t hc, uint64_t width, float* workspace,
                  uint64_t workspace_bytes, float* pre, float* post, float* comb, float* out) {
    return hc_step_op(handle, -1, x, residual, post_in, comb_in, stream, fn, base, scale, iterations, eps, norm_eps, collapse,
                      norm_weight, rows, hc, width, workspace, workspace_bytes, pre, post, comb, out);
}

int sd_op_hc_step_linked(void* handle, int channel, const float* part, const float* residual, const float* post_in,
                         const float* comb_in, float* stream, const float* fn, const float* base, const float* scale,
                         uint64_t iterations, float eps, float norm_eps, const float* collapse, const float* norm_weight, uint64_t rows,
                         uint64_t hc, uint64_t width, float* workspace, uint64_t workspace_bytes, float* pre, float* post, float* comb,
                         float* out) {
    if (channel < 0) {
        last_error = "invalid Straydog part link channel";
        return -1;
    }
    return hc_step_op(handle, channel, part, residual, post_in, comb_in, stream, fn, base, scale, iterations, eps, norm_eps, collapse,
                      norm_weight, rows, hc, width, workspace, workspace_bytes, pre, post, comb, out);
}

int sd_op_engram_gate(void* handle, float* stream, const float* kv, const float* weight, uint64_t rows, uint64_t hc,
                      uint64_t width, float eps) {
    SD_OP_BEGIN
    op_span(value, stream, size_t(rows * hc * width) * 4, "a stream");
    op_span(value, kv, size_t(rows * (hc + 1) * width) * 4, "Engram keys and values");
    op_span(value, weight, size_t(hc * width) * 4, "an Engram gate weight");
    op_engram_gate_kernel<<<unsigned(rows * hc), 256, 0, value.stream>>>(stream, kv, weight, size_t(hc), size_t(width), eps);
    SD_OP_END
}

int sd_op_route(void* handle, const float* logits, const float* bias, uint64_t rows, uint64_t experts, uint64_t k, int gating,
                int normalize, float scale, int32_t* ids, float* weights) {
    SD_OP_BEGIN
    if (!rows || !experts || !k || k > 64 || k > experts || gating < 0 || gating > 2 || experts * 8 > 48 * 1024)
        throw std::runtime_error("invalid Straydog route shape");
    op_span(value, logits, size_t(rows * experts) * 4, "router logits");
    if (bias) op_span(value, bias, size_t(experts) * 4, "a router bias");
    op_span(value, ids, size_t(rows * k) * 4, "routed experts");
    op_span(value, weights, size_t(rows * k) * 4, "routing weights");
    if (experts == 256 && gating == 0 && !bias && scale == 1.0f && k <= 64)
        op_route_softmax256_kernel<<<unsigned(rows), 32, 0, value.stream>>>(logits, size_t(k), normalize, ids, weights);
    else
        op_route_kernel<<<unsigned(rows), 256, size_t(experts) * 8, value.stream>>>(logits, bias, size_t(experts), size_t(k), gating,
                                                                                  normalize, scale, ids, weights);
    SD_OP_END
}

// The routes a route mailbox holds at most.
constexpr size_t route_mailbox_ids = 1024;

static int linear_route(void* handle, const void* weights, int kind, uint64_t experts, uint64_t cols, const float* input, uint64_t steps,
                        float* logits, const float* bias, uint64_t k, int gating, int normalize, float scale, int32_t* ids,
                        float* route_weights, float* scratch, uint64_t scratch_bytes, bool publish) {
    try {
        auto& value = device(handle);
        // (the softmax router of 256 experts has a one-wave route kernel of its own)
        const bool fused = (kind == 0 || kind == 1 || kind == 30) && steps >= 1 && steps <= uint64_t(gemv_verify_vectors) && !(experts == 256 && gating == 0 && !bias && scale == 1.0f);
        if (publish && (!fused || !value.route_mailbox || steps * k > route_mailbox_ids))
            throw std::runtime_error("Straydog routes are published by the fused router alone, into a cleared mailbox");
        if (!fused) {
            if (sd_op_linear(handle, weights, kind, experts, cols, 0, input, 0, steps, logits, 0, scratch, scratch_bytes)) return -1;
            return sd_op_route(handle, logits, bias, steps, experts, k, gating, normalize, scale, ids, route_weights);
        }
        if (!experts || !cols || !k || k > 64 || k > experts || gating < 0 || gating > 2 || experts * 8 > 48 * 1024)
            throw std::runtime_error("invalid Straydog router shape");
        const size_t row_bytes = matrix_row_bytes(kind, cols);
        op_span(value, weights, size_t(experts) * row_bytes, "a router matrix");
        op_span(value, input, size_t(steps * cols) * 4, "a router input");
        op_span(value, logits, size_t(steps * experts) * 4, "router logits");
        if (bias) op_span(value, bias, size_t(experts) * 4, "a router bias");
        op_span(value, ids, size_t(steps * k) * 4, "routed experts");
        op_span(value, route_weights, size_t(steps * k) * 4, "routing weights");
        if (!value.route_counter) {
            value.route_counter = static_cast<unsigned*>(allocate(value, 4));
            check(hipMemsetAsync(value.route_counter, 0, 4, value.stream));
        }
        const Matrix matrix{static_cast<const uint8_t*>(weights), row_bytes, size_t(experts), size_t(cols), 0, 0, 0, kind};
        RouteTail tail{bias, size_t(experts), size_t(k), gating, normalize, scale, ids, route_weights, value.route_counter, nullptr, nullptr};
        if (publish) {
            check(hipHostGetDevicePointer(reinterpret_cast<void**>(&tail.flag), value.route_mailbox, 0));
            tail.published = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(tail.flag) + 64);
        }
        // (strides in values, as op_linear passes them: a contiguous input and output)
        if (!gemv_route_launch(value, matrix, input, logits, size_t(steps), steps > 1 ? size_t(cols) : 0, steps > 1 ? size_t(experts) : 0,
                               tail, op_lanes)) {
            if (publish) throw std::runtime_error("Straydog routes are published by the fused router alone");
            if (sd_op_linear(handle, weights, kind, experts, cols, 0, input, 0, steps, logits, 0, scratch, scratch_bytes)) return -1;
            return sd_op_route(handle, logits, bias, steps, experts, k, gating, normalize, scale, ids, route_weights);
        }
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_linear_route(void* handle, const void* weights, int kind, uint64_t experts, uint64_t cols, const float* input, uint64_t steps,
                       float* logits, const float* bias, uint64_t k, int gating, int normalize, float scale, int32_t* ids,
                       float* route_weights, float* scratch, uint64_t scratch_bytes) {
    return linear_route(handle, weights, kind, experts, cols, input, steps, logits, bias, k, gating, normalize, scale, ids, route_weights,
                        scratch, scratch_bytes, false);
}

int sd_op_linear_route_published(void* handle, const void* weights, int kind, uint64_t experts, uint64_t cols, const float* input,
                                 uint64_t steps, float* logits, const float* bias, uint64_t k, int gating, int normalize, float scale,
                                 int32_t* ids, float* route_weights, float* scratch, uint64_t scratch_bytes) {
    return linear_route(handle, weights, kind, experts, cols, input, steps, logits, bias, k, gating, normalize, scale, ids, route_weights,
                        scratch, scratch_bytes, true);
}

int sd_route_mailbox_clear(void* handle) {
    try {
        auto& value = device(handle);
        if (!value.route_mailbox)   // (made here, outside any graph being recorded)
            check(hipHostMalloc(reinterpret_cast<void**>(&value.route_mailbox), 64 + route_mailbox_ids * 4,
                                hipHostMallocCoherent | hipHostMallocMapped));
        host_store_release(reinterpret_cast<unsigned*>(value.route_mailbox), 0u);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_route_mailbox_wait(void* handle, int32_t* out, uint64_t count) {
    try {
        auto& value = device(handle);
        if (!value.route_mailbox || !out || !count || count > route_mailbox_ids) throw std::runtime_error("no Straydog route mailbox");
        const auto* flag = reinterpret_cast<const unsigned*>(value.route_mailbox);
        const auto started = std::chrono::steady_clock::now();
        for (unsigned spins = 1; host_load_acquire(flag) != 1u; ++spins) {
            host_pause();
            if (spins % 4096 == 0) {
                // A stream that failed never raises the flag: its error instead of a wait without end.
                const hipError_t state = hipStreamQuery(value.stream);
                if (state != hipSuccess && state != hipErrorNotReady) check(state);
                if (std::chrono::steady_clock::now() - started > std::chrono::seconds(60))
                    throw std::runtime_error("Straydog routes never arrived (60 s)");
            }
        }
        std::memcpy(out, value.route_mailbox + 64, size_t(count) * 4);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_zero(void* handle, void* pointer, uint64_t bytes) {
    SD_OP_BEGIN
    op_span(value, pointer, size_t(bytes), "a zeroed range");
    check(hipMemsetAsync(pointer, 0, size_t(bytes), value.stream));
    SD_OP_END
}

int sd_op_swiglu(void* handle, const float* gate, const float* up, uint64_t rows, uint64_t width, float clamp,
                 const float* row_weights, float* out) {
    SD_OP_BEGIN
    op_span(value, gate, size_t(rows * width) * 4, "a gate projection");
    op_span(value, up, size_t(rows * width) * 4, "an up projection");
    if (row_weights) op_span(value, row_weights, size_t(rows) * 4, "row weights");
    op_span(value, out, size_t(rows * width) * 4, "a SwiGLU output");
    op_swiglu_kernel<<<op_blocks(size_t(rows * width)), 256, 0, value.stream>>>(gate, up, size_t(rows), size_t(width), clamp,
                                                                             row_weights, out);
    SD_OP_END
}

int sd_op_gather(void* handle, const float* x, uint64_t x_rows, const int32_t* rows, uint64_t count, uint64_t width, float* out) {
    SD_OP_BEGIN
    op_span(value, x, size_t(x_rows * width) * 4, "gathered rows");
    op_span(value, rows, size_t(count) * 4, "row indices");
    op_span(value, out, size_t(count * width) * 4, "a gather output");
    op_gather_kernel<<<op_blocks(size_t(count * width)), 256, 0, value.stream>>>(x, rows, size_t(count), size_t(width), out);
    SD_OP_END
}

int sd_op_scatter(void* handle, const float* x, const int32_t* rows, uint64_t count, uint64_t width, float* out,
                  uint64_t out_rows) {
    SD_OP_BEGIN
    op_span(value, x, size_t(count * width) * 4, "written rows");
    op_span(value, rows, size_t(count) * 4, "row indices");
    op_span(value, out, size_t(out_rows * width) * 4, "a scatter output");
    op_scatter_kernel<<<op_blocks(size_t(count * width)), 256, 0, value.stream>>>(x, rows, size_t(count), size_t(width), out);
    SD_OP_END
}

int sd_op_scatter_add(void* handle, const float* x, const int32_t* rows, uint64_t count, uint64_t width, float* out,
                      uint64_t out_rows) {
    SD_OP_BEGIN
    op_span(value, x, size_t(count * width) * 4, "added rows");
    op_span(value, rows, size_t(count) * 4, "row indices");
    op_span(value, out, size_t(out_rows * width) * 4, "a scatter output");
    op_scatter_add_kernel<<<op_blocks(size_t(count * width)), 256, 0, value.stream>>>(x, rows, size_t(count), size_t(width), out);
    SD_OP_END
}

int sd_op_scatter_rows(void* handle, const float* x, uint64_t x_rows, const int32_t* offsets, const int32_t* table, uint64_t table_values,
                       uint64_t rows, uint64_t cols, uint64_t stride, float* out) {
    SD_OP_BEGIN
    if (!x || !x_rows || !offsets || !table || !table_values || !rows || !cols || cols > stride) throw std::runtime_error("invalid Straydog row scatter");
    op_span(value, x, size_t((x_rows - 1) * stride + cols) * 4, "added rows");
    op_span(value, offsets, size_t(rows + 1) * 4, "row offsets");
    op_span(value, table, size_t(table_values) * 4, "routes by row");
    op_span(value, out, size_t((rows - 1) * stride + cols) * 4, "a scatter output");
    if (offsets < table || offsets + rows + 1 > table + table_values) throw std::runtime_error("row offsets outside their table");
    launch_scatter_rows(value.stream, x, size_t(x_rows), offsets, table, size_t(table_values),
                        size_t(rows), size_t(cols), size_t(stride), out);
    SD_OP_END
}

int sd_op_repeat_rows(void* handle, const float* input, uint64_t rows, uint64_t copies, uint64_t width, float* output) {
    SD_OP_BEGIN
    if (!input || !output || !rows || !copies || !width) throw std::runtime_error("invalid Straydog row repeat");
    op_span(value, input, size_t(rows * width) * 4, "rows to repeat");
    op_span(value, output, size_t(rows * copies * width) * 4, "repeated rows");
    op_repeat_rows_kernel<<<op_blocks(size_t(rows * width)), 256, 0, value.stream>>>(input, size_t(rows), size_t(copies), size_t(width), output);
    SD_OP_END
}


int sd_attention_turns_reserve(void* handle, uint64_t rows, uint64_t rope_dims) {
    try {
        if (rope_dims > 128 || rope_dims % 2) throw std::runtime_error("invalid Straydog attention rope");
        attention_turns_reserve(device(handle), size_t(rows), size_t(rope_dims / 2));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_attention_turns_arm(void* handle, uint64_t rows) {
    try {
        auto& value = device(handle);
        value.attention_turns_armed = size_t(rows);
        value.attention_turns_ready = false;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// `values` values of DeepSeek-V4.1's state from `p`: BF16 when tagged (state_tag), else F32.
static void op_state_span(Device& value, const float* p, size_t values, const char* what) {
    if (state_bf16(p)) op_span(value, state_halves(p), values * 2, what);
    else op_span(value, p, values * 4, what);
}

int sd_op_sparse_attention(void* handle, const float* q, const float* raw, uint64_t raw_rows, const int32_t* positions,
                           uint64_t window, const float* compressed, uint64_t compressed_rows, const int32_t* selected,
                           uint64_t selections, const float* sinks, uint64_t rows, uint64_t heads, uint64_t dim,
                           float scale, uint64_t rope_dims, const float* frequencies, float* scratch, uint64_t scratch_bytes,
                           float* out) {
    SD_OP_BEGIN
    const size_t shared = size_t(dim + window + selections) * 4;
    if (!rows || rows > 65535 || !heads || !dim || !window || rope_dims % 2 || rope_dims > dim || rope_dims > 128)
        throw std::runtime_error("invalid Straydog attention shape");
    if (rope_dims) op_span(value, frequencies, size_t(rope_dims / 2) * 4, "rope frequencies");
    op_span(value, q, size_t(rows * heads * dim) * 4, "attention queries");
    op_span(value, raw, size_t(raw_rows * dim) * 4, "window rows");
    op_span(value, positions, size_t(rows) * 4, "query positions");
    if (selections) {
        op_state_span(value, compressed, size_t(compressed_rows * dim), "compressed rows");
        op_span(value, selected, size_t(rows * selections) * 4, "selected rows");
    }
    op_span(value, sinks, size_t(heads) * 4, "attention sinks");
    op_span(value, out, size_t(rows * heads * dim) * 4, "an attention output");
    // Tiled: scores (rows x heads x the most keys a row has), then per head and block of keys its max and sum.
    const size_t stride = size_t(window + selections), chunks = (stride + attention_keys - 1) / attention_keys;
    const size_t score_bytes = size_t(rows * heads) * stride * 4, need = score_bytes + size_t(rows * heads) * chunks * 8;
    // The weighted sums split into shares of at least 128 keys, when the scratch holds their sums.
    size_t shares = std::min<size_t>(4, (stride + 127) / 128);
    const size_t share_bytes = size_t(rows * heads) * (shares * dim + 1) * 4;
    if (shares > 1 && scratch_bytes < need + share_bytes) shares = 1;
    const size_t share_keys = (stride + shares * attention_keys - 1) / (shares * attention_keys) * attention_keys;
#if defined(__HIPCC__)
    // An FP16 prompt pass or half_decode pass on RDNA4: both products through WMMA, every head of a row in one block
    // (ds_attention_wmma.hpp). Decode/verify rows (1..6) split the KV span into up to 4 shares to saturate every CU.
    const size_t wmma_chunks = (stride + ds_attention_chunk - 1) / ds_attention_chunk;
    const size_t wmma_need = score_bytes + size_t(rows * heads) * wmma_chunks * 8;
    const bool wmma_prefill = value.rdna4 && value.half_gemm && rows > uint64_t(gemv_verify_vectors);
    // For verify passes, 4-kernel WMMA split-K pays off from rows >= 4 with long sparse KV spans (rows 1..3 keep the 2-kernel exact F32 P@V).
    const bool wmma_decode = value.rdna4 && value.half_decode && rows >= 4 && rows <= uint64_t(gemv_verify_vectors) && stride >= 1024;
    if ((wmma_prefill || wmma_decode) && dim % 64 == 0 && (heads == 32 || heads == 64) && scratch &&
        scratch_bytes >= wmma_need && stride * sizeof(float*) <= 32 * 1024) {
        const size_t queries_at = (wmma_need + 255) / 256 * 256, query_bytes = size_t(rows * heads * dim) * 2;
        const size_t wmma_shares = wmma_decode ? std::min<size_t>(4, (stride + 255) / 256) : 1;
        const size_t wmma_share_keys = ((stride + wmma_shares * ds_attention_chunk - 1) / (wmma_shares * ds_attention_chunk)) * ds_attention_chunk;
        const size_t sums_at = (queries_at + query_bytes + 255) / 256 * 256;
        const size_t wmma_share_bytes = wmma_shares > 1 ? size_t(rows * wmma_shares * heads * dim) * 4 : 0;
        const bool can_split = wmma_shares == 1 || (scratch_bytes >= sums_at + wmma_share_bytes &&
            wmma_share_keys * sizeof(float*) <= 32 * 1024 && (value.attention_tiles || !value.op_recording));
        if (wmma_prefill || (wmma_decode && can_split && scratch_bytes >= queries_at + query_bytes)) {
            constexpr size_t tile_capacity = 16384;
            if (wmma_shares > 1 && !value.attention_tiles) {
                value.attention_tiles = static_cast<unsigned*>(allocate(value, tile_capacity * 4));
                check(hipMemsetAsync(value.attention_tiles, 0, tile_capacity * 4, value.stream));
            }
            op_span(value, scratch, wmma_need, "attention scratch");
            float* scores = scratch;
            auto* partial = reinterpret_cast<float2*>(reinterpret_cast<uint8_t*>(scratch) + score_bytes);
            const size_t pairs = size_t(rope_dims / 2);
            double2* forward = nullptr;
            double2* inverse = nullptr;
            if (pairs) {
                attention_turns_reserve(value, size_t(rows), pairs);
                forward = value.attention_turns;
                inverse = forward + value.attention_turns_rows * pairs;
                const bool filled = value.attention_turns_ready && value.attention_turns_ready_rows == size_t(rows) &&
                                    value.attention_turns_ready_pairs == pairs;
                value.attention_turns_ready = false;
                if (!filled)
                    op_attention_turns_kernel<<<unsigned(rows), 64, 0, value.stream>>>(positions, frequencies, pairs, forward, inverse);
            } else {
                value.attention_turns_ready = false;
            }
            const dim3 score_grid{unsigned(wmma_chunks), unsigned(rows)};
            const dim3 out_grid{unsigned(dim / 64), unsigned(rows)};
            const size_t keys_bytes = size_t(stride) * sizeof(float*);
            if (scratch_bytes >= queries_at + query_bytes) {
                op_span(value, scratch, wmma_shares > 1 ? sums_at + wmma_share_bytes : queries_at + query_bytes, "attention scratch");
                auto* queries = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(scratch) + queries_at);
                float* wmma_sums = wmma_shares > 1 ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + sums_at) : nullptr;
                ds_attention_query_rows<<<unsigned(rows), 256, 0, value.stream>>>(q, size_t(heads), size_t(dim), pairs, forward, queries);
                check(hipGetLastError());
                #define SD_DS_ATTENTION_PREPARED(HM) \
                    ds_attention_scores_wmma<HM, true, 1><<<score_grid, 128, 0, value.stream>>>(q, raw, size_t(raw_rows), positions, \
                        size_t(window), compressed, selected, size_t(selections), size_t(heads), size_t(dim), scale, pairs, forward, stride, \
                        scores, partial, queries); \
                    check(hipGetLastError()); \
                    ds_attention_weights_wmma<HM><<<dim3(wmma_decode ? HM * 4 : 1, unsigned(rows)), 256, 0, value.stream>>>(scores, partial, wmma_chunks, positions, size_t(window), \
                        size_t(selections), sinks, size_t(heads), stride); \
                    check(hipGetLastError()); \
                    if (wmma_shares > 1) \
                        ds_attention_output_wmma_split<HM, 1><<<dim3(unsigned(dim / 64), unsigned(rows * wmma_shares)), 128, wmma_share_keys * sizeof(float*), value.stream>>>( \
                            scores, partial, wmma_chunks, raw, size_t(raw_rows), positions, size_t(window), compressed, selected, size_t(selections), \
                            size_t(heads), size_t(dim), pairs, inverse, stride, wmma_shares, wmma_share_keys, wmma_sums, value.attention_tiles, out); \
                    else \
                        ds_attention_output_wmma<HM, 1><<<out_grid, 128, keys_bytes, value.stream>>>(scores, partial, wmma_chunks, raw, \
                            size_t(raw_rows), positions, size_t(window), compressed, selected, size_t(selections), size_t(heads), size_t(dim), pairs, \
                            inverse, stride, out);
                if (heads == 32) { SD_DS_ATTENTION_PREPARED(2) } else { SD_DS_ATTENTION_PREPARED(4) }
                #undef SD_DS_ATTENTION_PREPARED
                check(hipGetLastError());
                return 0;
            }
            #define SD_DS_ATTENTION(HM) \
                ds_attention_scores_wmma<HM><<<score_grid, 128, 0, value.stream>>>(q, raw, size_t(raw_rows), positions, size_t(window), \
                    compressed, selected, size_t(selections), size_t(heads), size_t(dim), scale, pairs, forward, stride, scores, partial); \
                check(hipGetLastError()); \
                ds_attention_weights_wmma<HM><<<dim3(1, unsigned(rows)), 256, 0, value.stream>>>(scores, partial, wmma_chunks, positions, size_t(window), \
                    size_t(selections), sinks, size_t(heads), stride); \
                check(hipGetLastError()); \
                ds_attention_output_wmma<HM><<<out_grid, 128, keys_bytes, value.stream>>>(scores, partial, wmma_chunks, raw, size_t(raw_rows), \
                    positions, size_t(window), compressed, selected, size_t(selections), size_t(heads), size_t(dim), pairs, inverse, \
                    stride, out);
            if (heads == 32) { SD_DS_ATTENTION(2) } else { SD_DS_ATTENTION(4) }
            #undef SD_DS_ATTENTION
            check(hipGetLastError());
            return 0;
        }
    }
#endif
    if (dim % 64 == 0 && scratch && scratch_bytes >= need && share_keys * sizeof(float*) <= 32 * 1024 && rows * shares <= 65535) {
        op_span(value, scratch, need, "attention scratch");
        float* scores = scratch;
        auto* partial = reinterpret_cast<float2*>(reinterpret_cast<uint8_t*>(scratch) + score_bytes);
        const size_t pairs = size_t(rope_dims / 2);
        double2* forward = nullptr;
        double2* inverse = nullptr;
        if (pairs) {
            attention_turns_reserve(value, size_t(rows), pairs);
            forward = value.attention_turns;
            inverse = forward + value.attention_turns_rows * pairs;
            const bool filled = value.attention_turns_ready && value.attention_turns_ready_rows == size_t(rows) &&
                                value.attention_turns_ready_pairs == pairs;
            value.attention_turns_ready = false;
            if (!filled)
                op_attention_turns_kernel<<<unsigned(rows), 64, 0, value.stream>>>(positions, frequencies, pairs, forward, inverse);
        } else {
            value.attention_turns_ready = false;
        }
        // (FP16 decode: the scores through WMMA, at 512 dims: a wave each 64 of them)
        const dim3 score_grid{unsigned(chunks), unsigned(rows), unsigned((heads + attention_heads - 1) / attention_heads)};
#if defined(__HIPCC__)
        if (value.rdna4 && value.half_decode && dim == 512)
            op_attention_scores_half_kernel<<<score_grid, 256, 0, value.stream>>>(
                q, raw, size_t(raw_rows), positions, size_t(window), compressed, selected, size_t(selections), size_t(heads),
                size_t(dim), scale, pairs, forward, stride, scores, partial);
        else
#endif
        op_attention_scores_kernel<<<score_grid, 256, 0, value.stream>>>(
            q, raw, size_t(raw_rows), positions, size_t(window), compressed, selected, size_t(selections), size_t(heads),
            size_t(dim), scale, pairs, forward, stride, scores, partial);
        check(hipGetLastError());
        float* sums = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + need);
        float* denominators = sums + size_t(rows * heads) * shares * dim;
        if (shares > 1) op_span(value, sums, share_bytes, "attention scratch");
        const dim3 grid(unsigned(dim / 64), unsigned((heads + attention_out_heads - 1) / attention_out_heads), unsigned(rows * shares));
        // The shares' sums finish in the output kernel's last share of each tile, with counters for
        // up to this many tiles; beyond, in a kernel of their own.
        constexpr size_t tile_capacity = 16384;
        const size_t tiles = size_t(grid.x) * grid.y * size_t(rows);
        if (shares > 1 && tiles <= tile_capacity && !value.attention_tiles) {
            value.attention_tiles = static_cast<unsigned*>(allocate(value, tile_capacity * 4));
            check(hipMemsetAsync(value.attention_tiles, 0, tile_capacity * 4, value.stream));
        }
        unsigned* counters = shares > 1 && tiles <= tile_capacity ? value.attention_tiles : nullptr;
        op_attention_output_kernel<<<grid, 128, share_keys * sizeof(float*), value.stream>>>(
            scores, partial, chunks, raw, size_t(raw_rows), positions, size_t(window), compressed, selected, size_t(selections),
            sinks, size_t(heads), size_t(dim), pairs, inverse, stride, shares, share_keys, sums, denominators,
            out, counters);
        if (shares > 1 && !counters) {
            check(hipGetLastError());
            op_attention_combine_kernel<<<op_blocks(size_t(rows * heads * dim / 4)), 256, 0, value.stream>>>(
                sums, denominators, size_t(rows), shares, size_t(heads), size_t(dim), pairs, inverse, out);
        }
    } else {
        if (shared > 60 * 1024 || rope_dims) throw std::runtime_error("invalid Straydog attention shape");
        op_sparse_attention_kernel<<<unsigned(rows * heads), 256, shared, value.stream>>>(q, raw, size_t(raw_rows), positions,
            size_t(window), compressed, selected, size_t(selections), sinks, size_t(heads), size_t(dim), scale, out);
    }
    SD_OP_END
}

int sd_op_compress(void* handle, const float* kv, const float* gate, uint64_t groups, uint64_t ratio, uint64_t dim, float* out) {
    SD_OP_BEGIN
    op_span(value, kv, size_t(groups * ratio * dim) * 4, "rows to compress");
    if (gate) op_span(value, gate, size_t(groups * ratio * dim) * 4, "a compression gate");
    op_span(value, out, size_t(groups * dim) * 4, "compressed rows");
    op_compress_kernel<<<op_blocks(size_t(groups * dim)), 256, 0, value.stream>>>(kv, gate, size_t(groups), size_t(ratio), size_t(dim), out);
    SD_OP_END
}

int sd_op_index_scores(void* handle, const float* q, const float* keys, const float* weights, const int32_t* visible,
                       uint64_t rows, uint64_t groups, uint64_t heads, uint64_t dim, float scale, float* scores) {
    SD_OP_BEGIN
    op_span(value, q, size_t(rows * heads * dim) * 4, "index queries");
    op_state_span(value, keys, size_t(groups * dim), "index keys");
    op_span(value, weights, size_t(rows * heads) * 4, "index weights");
    op_span(value, visible, size_t(rows) * 4, "visible counts");
    op_span(value, scores, size_t(rows * groups) * 4, "index scores");
    if (heads > 64) throw std::runtime_error("invalid Straydog index shape");
    op_index_scores_kernel<<<dim3(unsigned((groups + 31) / 32), unsigned(rows)), 256, 0, value.stream>>>(q, keys, weights, visible,
        size_t(groups), size_t(heads), size_t(dim), scale, scores);
    SD_OP_END
}

extern "C++" {
// sd_op_index_select's counters: a row's score blocks done (the first index_row_capacity, each zeroed by its
// row's last block), then sd_op_index_select_proj's four (op_index_select_proj_kernel), then from
// index_bins_at the bins of index_bin_rows rows' keys (op_index_select_kernel's, each zeroed by its row's
// last block).
constexpr size_t index_row_capacity = 65536, index_bins_at = index_row_capacity + 8, index_bin_rows = 4;
static unsigned* index_counters(Device& value) {
    constexpr size_t words = index_bins_at + index_bin_rows * top_k_bins;
    if (!value.index_rows) {
        value.index_rows = static_cast<unsigned*>(allocate(value, words * 4));
        check(hipMemsetAsync(value.index_rows, 0, words * 4, value.stream));
    }
    return value.index_rows;
}
#if defined(__HIPCC__)
// Room for ds_index_query_rows's FP16 queries of ds_index_query_capacity rows at most heads (64) of 128 columns: 4 MiB, once.
static _Float16* ds_index_queries(Device& value) {
    if (!value.index_queries) value.index_queries = allocate(value, ds_index_query_capacity * 64 * 128 * 2);
    return static_cast<_Float16*>(value.index_queries);
}
#endif
// The decode and verify passes' index scores through WMMA (index_select_block's half): with FP16 decode
// (half_decode, which the engine sets with the prompt pass's FP16 products: its GEMM policy turns them off for
// a pass of a few rows) or those products, on RDNA4, at its shape.
static bool index_half(const Device& value, uint64_t heads, uint64_t dim) {
    return value.rdna4 && (value.half_decode || value.half_gemm) && heads <= 32 && dim == 128;
}
// A few rows' bins (decode and verify passes), else none.
static unsigned* index_bins(Device& value, uint64_t rows) {
    return rows <= index_bin_rows ? index_counters(value) + index_bins_at : nullptr;
}
// A row's candidate groups (index_candidate's): blocks slots of block groups, or every group without them.
static uint64_t index_scored(const int32_t* candidates, uint64_t rows, uint64_t groups, uint64_t blocks, uint64_t block, Device& value) {
    if (!candidates) return groups;
    if (!blocks || !block || blocks > (uint64_t(1) << 20) || block > 4096) throw std::runtime_error("invalid Straydog index candidates");
    op_span(value, candidates, checked_floats({rows, blocks}), "index candidates");
    return blocks * block;
}
} // extern "C++"

int sd_op_index_candidates(void* handle, const float* scores, const int32_t* visible, uint64_t rows, uint64_t groups, uint64_t blocks,
                           uint64_t block, int32_t* out, float* scratch, uint64_t scratch_bytes) {
    SD_OP_BEGIN
    if (!rows || rows > 65535 || !groups || groups > (uint64_t(1) << 31) || !blocks || blocks > (uint64_t(1) << 20) || !block ||
        block > 4096)
        throw std::runtime_error("invalid Straydog index candidates");
    const uint64_t count = (groups + block - 1) / block;
    op_span(value, scores, checked_floats({rows, groups}), "index scores");
    op_span(value, visible, checked_floats({rows}), "visible counts");
    op_span(value, out, checked_floats({rows, blocks}), "index candidates");
    if (checked_floats({rows, count}) > scratch_bytes) throw std::runtime_error("Straydog index candidates need more scratch");
    op_span(value, scratch, checked_floats({rows, count}), "index candidates' scratch");
    // (each block's top by a thread of many blocks, then each row's top blocks: one block a row reading one value each)
    op_index_block_tops_kernel<<<dim3(unsigned((count + 255) / 256), unsigned(rows)), 256, 0, value.stream>>>(scores, visible, size_t(groups),
        size_t(block), size_t(count), scratch);
    check(hipGetLastError());
    op_top_k_kernel<<<unsigned(rows), 256, 0, value.stream>>>(scratch, size_t(count), size_t(blocks), out);
    SD_OP_END
}

int sd_op_index_select(void* handle, const float* q, const float* keys, const float* weights, const int32_t* visible,
                       uint64_t rows, uint64_t groups, uint64_t heads, uint64_t dim, float scale, uint64_t rope_dims,
                       const int32_t* positions, const float* frequencies, float* scores, uint64_t k, int32_t* out,
                       const int32_t* candidates, uint64_t blocks, uint64_t block) {
    SD_OP_BEGIN
    if (!rows || rows > 65535 || !groups || groups > (uint64_t(1) << 31) || !heads || heads > 64 || !dim || !k ||
        k > (uint64_t(1) << 31) || rope_dims % 2 || rope_dims > dim || rope_dims > 128)
        throw std::runtime_error("invalid Straydog index shape");
    const uint64_t scored = index_scored(candidates, rows, groups, blocks, block, value);
    op_span(value, q, checked_floats({rows, heads, dim}), "index queries");
    op_state_span(value, keys, checked_product({groups, dim}), "index keys");
    op_span(value, weights, checked_floats({rows, heads}), "index weights");
    op_span(value, visible, checked_floats({rows}), "visible counts");
    op_span(value, positions, checked_floats({rows}), "query positions");
    if (rope_dims) op_span(value, frequencies, checked_floats({rope_dims / 2}), "rope frequencies");
    op_span(value, scores, checked_floats({rows, std::max(groups, scored)}), "index scores");
    op_span(value, out, checked_floats({rows, k}), "top-k indices");
#if defined(__HIPCC__)
    // An FP16 prompt pass on RDNA4: the scores through WMMA (ds_index_scores_wmma_rows), every index head
    // of 32 rows and 256 groups a block, then each row's top groups. Decode and verify passes keep the kernel below.
    if (value.rdna4 && value.half_gemm && rows > uint64_t(gemv_verify_vectors) && dim == 128 && (heads == 4 || heads == 32 || heads == 64)) {
        // The queries FP16 and rotated once a row (ds_index_query_rows), then the scores, ds_index_query_capacity rows at a time.
        _Float16* queries = ds_index_queries(value);
        for (uint64_t first = 0; first < rows; first += ds_index_query_capacity) {
            const uint64_t count = std::min<uint64_t>(ds_index_query_capacity, rows - first);
            const float* chunk_q = q + first * heads * dim;
            if (heads == 4) {
                const dim3 grid{unsigned((groups + ds_index_wide_groups - 1) / ds_index_wide_groups),
                                unsigned((count + ds_index_h4_rows - 1) / ds_index_h4_rows)};
                ds_index_query_rows<4, 128><<<unsigned(count), 256, 0, value.stream>>>(chunk_q, size_t(heads), size_t(rope_dims / 2),
                                                                                       positions + first, frequencies, queries);
                ds_index_scores_wmma_rows_h4<128><<<grid, 256, 0, value.stream>>>(queries, keys, weights + first * heads, visible + first,
                                                                                  size_t(count), size_t(groups), scale,
                                                                                  scores + first * groups);
            } else if (heads == 32) {
                const dim3 grid{unsigned((groups + ds_index_wide_groups - 1) / ds_index_wide_groups), unsigned((count + ds_index_rows - 1) / ds_index_rows)};
                ds_index_query_rows<32, 128><<<unsigned(count), 256, 0, value.stream>>>(chunk_q, size_t(heads), size_t(rope_dims / 2),
                                                                                       positions + first, frequencies, queries);
                ds_index_scores_wmma_rows<2, 128><<<grid, 256, 0, value.stream>>>(queries, keys, weights + first * heads, visible + first,
                                                                               size_t(count), size_t(groups), size_t(heads), scale,
                                                                               scores + first * groups);
            } else {
                const dim3 grid{unsigned((groups + ds_index_wide_groups - 1) / ds_index_wide_groups), unsigned((count + ds_index_rows - 1) / ds_index_rows)};
                ds_index_query_rows<64, 128><<<unsigned(count), 256, 0, value.stream>>>(chunk_q, size_t(heads), size_t(rope_dims / 2),
                                                                                       positions + first, frequencies, queries);
                ds_index_scores_wmma_rows<4, 128><<<grid, 256, 0, value.stream>>>(queries, keys, weights + first * heads, visible + first,
                                                                               size_t(count), size_t(groups), size_t(heads), scale,
                                                                               scores + first * groups);
            }
            check(hipGetLastError());
        }
        // (every group scored, the top k over the candidates)
        if (candidates)
            op_top_k_candidates_kernel<<<unsigned(rows), 256, 0, value.stream>>>(scores, size_t(groups), candidates, size_t(blocks),
                                                                                 size_t(block), size_t(k), out);
        else
            op_top_k_kernel<<<unsigned(rows), 256, 0, value.stream>>>(scores, size_t(groups), size_t(k), out);
        check(hipGetLastError());
        return 0;
    }
#endif
    (heads <= 32 ? op_index_select_kernel<32> : op_index_select_kernel<64>)<<<dim3(unsigned((scored + index_block_groups - 1) / index_block_groups),
        unsigned(rows)), 256, 0, value.stream>>>(q, keys, weights, visible, size_t(groups), size_t(heads), size_t(dim), scale,
        size_t(rope_dims / 2), positions, frequencies, scores, size_t(k), out, index_counters(value), index_bins(value, rows), candidates,
        size_t(blocks), size_t(block), index_half(value, heads, dim));
    SD_OP_END
}

int sd_op_index_select_proj(void* handle, const void* proj_weights, int proj_kind, uint64_t proj_cols, const float* x,
                            const float* q, const float* keys, float* weights, const int32_t* visible, uint64_t groups,
                            uint64_t heads, uint64_t dim, float scale, uint64_t rope_dims, const int32_t* positions,
                            const float* frequencies, float* scores, uint64_t k, int32_t* out, const int32_t* candidates,
                            uint64_t blocks, uint64_t block) {
    SD_OP_BEGIN
    if (!proj_weights || !proj_cols || proj_cols > 8192 || !groups || groups > (uint64_t(1) << 31) || !heads || heads > 64 || !dim ||
        !k || k > (uint64_t(1) << 31) || rope_dims % 2 || rope_dims > dim || rope_dims > 128)
        throw std::runtime_error("invalid Straydog index shape");
    const size_t row_bytes = matrix_row_bytes(proj_kind, size_t(proj_cols));
    op_span(value, proj_weights, checked_product({heads, row_bytes}), "a weight matrix");
    op_span(value, x, checked_floats({proj_cols}), "a linear input");
    op_span(value, q, checked_floats({heads, dim}), "index queries");
    op_state_span(value, keys, checked_product({groups, dim}), "index keys");
    op_span(value, weights, checked_floats({heads}), "index weights");
    op_span(value, visible, 4, "visible counts");
    op_span(value, positions, 4, "query positions");
    if (rope_dims) op_span(value, frequencies, checked_floats({rope_dims / 2}), "rope frequencies");
    const uint64_t scored = index_scored(candidates, 1, groups, blocks, block, value);
    op_span(value, scores, checked_floats({scored}), "index scores");
    op_span(value, out, checked_floats({k}), "top-k indices");
    // The projection as sd_op_linear runs it for one vector (gemv: its lanes, widened to op_lanes), in the
    // scores' launch where that is gemv_fixed_kind<30, 1> (BF16 rows too few for the shared-input launch).
    const Matrix matrix{static_cast<const uint8_t*>(proj_weights), row_bytes, size_t(heads), size_t(proj_cols), 0, 0, 0, proj_kind};
    unsigned lanes = gemv_lanes(matrix, x);
    size_t alignment = 0;
    if (lanes == 2 && op_lanes > 2 && matrix.cols / gemv_unit(matrix.kind, alignment) >= 32) lanes = std::min(32u, op_lanes);
    const size_t waves = lanes ? gemv_waves(matrix, lanes) : 0;
    if (proj_kind == 30 && lanes && waves * (32 / lanes) < 2048) {
        FixedGemv list{};
        list.items[0] = {matrix, 0, lanes};
        list.count = 1;
        const unsigned proj_blocks = unsigned((waves + 7) / 8), chunks = unsigned((scored + index_block_groups - 1) / index_block_groups);
        (heads <= 32 ? op_index_select_proj_kernel<30, 32> : op_index_select_proj_kernel<30, 64>)<<<proj_blocks + chunks, 256, 0,
            value.stream>>>(list, x, proj_blocks, q, keys, weights, visible,
            size_t(groups), size_t(heads), size_t(dim), scale, size_t(rope_dims / 2), positions, frequencies, scores, size_t(k), out,
            index_counters(value) + index_row_capacity, index_bins(value, 1), candidates, size_t(blocks), size_t(block),
            index_half(value, heads, dim));
        check(hipGetLastError());
        return 0;
    }
    gemv(value, &matrix, 1, x, weights, 1, 0, 0, {}, op_lanes);
    (heads <= 32 ? op_index_select_kernel<32> : op_index_select_kernel<64>)<<<dim3(unsigned((scored + index_block_groups - 1) / index_block_groups),
        1), 256, 0, value.stream>>>(q, keys, weights, visible, size_t(groups), size_t(heads), size_t(dim), scale, size_t(rope_dims / 2),
        positions, frequencies, scores, size_t(k), out, index_counters(value), index_bins(value, 1), candidates, size_t(blocks),
        size_t(block), index_half(value, heads, dim));
    SD_OP_END
}

int sd_op_top_k(void* handle, const float* scores, uint64_t rows, uint64_t groups, uint64_t k, int32_t* out) {
    SD_OP_BEGIN
    if (!rows || !groups || !k || groups > (size_t(1) << 31) || k > (size_t(1) << 31)) throw std::runtime_error("invalid Straydog top-k shape");
    op_span(value, scores, size_t(rows * groups) * 4, "scores");
    op_span(value, out, size_t(rows * k) * 4, "top-k indices");
    op_top_k_kernel<<<unsigned(rows), 256, 0, value.stream>>>(scores, size_t(groups), size_t(k), out);
    SD_OP_END
}

// out = the sum of every device's part, in device order (so every device adds the same values the
// same way), the other devices' parts read over the peer link at system scope (never a stale line).
constexpr size_t sum_devices_max = 8;
struct DeviceParts { const float* parts[sum_devices_max]; };
__global__ void sum_devices_kernel(DeviceParts list, unsigned devices, size_t count, float* out) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float sum = link_load(list.parts[0] + index);
    // (the devices at constant indices, the loop unrolled to its most, as exchange_export_kernel's parts: no copy of the argument in the stack)
    #pragma unroll
    for (unsigned d = 1; d < sum_devices_max; ++d)
        if (d < devices) sum += link_load(list.parts[d] + index);
    out[index] = sum;
}

extern "C++" {
// Peer access, once per pair (a device without it cannot take part).
static void link_peers(const std::vector<Device*>& list) {
    for (Device* a : list)
        for (Device* b : list) {
            if (a == b) continue;
            ensure_peer_access(a->ordinal, b->ordinal, true, "Straydog devices without peer access cannot sum their parts");
        }
}
} // extern "C++"

int sd_op_sum_devices(void* const* handles, float* const* outs, const float* const* parts, uint64_t devices, uint64_t count) {
    try {
        if (!handles || !outs || !parts || devices < 1 || devices > sum_devices_max || !count)
            throw std::runtime_error("invalid Straydog device sum");
        std::vector<Device*> list;
        DeviceParts all{};
        for (size_t i = 0; i < devices; ++i) {
            Device& d = device(handles[i]);
            for (Device* other : list) if (other == &d) throw std::runtime_error("a device twice in a Straydog device sum");
            op_span(d, parts[i], size_t(count) * 4, "a device's part");
            op_span(d, outs[i], size_t(count) * 4, "a device's sum");
            for (size_t j = 0; j < devices; ++j)
                if (static_cast<const void*>(outs[i]) == static_cast<const void*>(parts[j]))
                    throw std::runtime_error("a device sum cannot overwrite a part");
            list.push_back(&d);
            all.parts[i] = parts[i];
        }
        // Two devices with a sum link and a sum that fits it: over the link, on the devices (device_link.hpp). No host event, so a graph
        // can record it, and no read over the bus of the other's part.
        if (devices == 2 && list[0]->sums.peer == list[1] && size_t(count) <= list[0]->sums.capacity) {
            for (size_t i = 0; i < 2; ++i)
                on_device(list[i]->ordinal, [&]() {
                    if (sd_op_link_sum(handles[i], parts[i], count, outs[i], 0)) throw std::runtime_error(last_error);
                });
            // Either link sum may wait for the other device's flag.
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
            return 0;
        }
        link_peers(list);
        // Every part's end is marked before any device waits, so no device waits for another's sum.
        for (Device* d : list)
            on_device(d->ordinal, [&]() {
                if (!d->parts_ready) check(hipEventCreateWithFlags(&d->parts_ready, hipEventDisableTiming));
                check(hipEventRecord(d->parts_ready, d->stream));
            });
        // A consumer's stream waits for each peer's parts_ready event below.
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        for (size_t i = 0; i < devices; ++i)
            on_device(list[i]->ordinal, [&]() {
                for (size_t j = 0; j < devices; ++j)
                    if (j != i) check(hipStreamWaitEvent(list[i]->stream, list[j]->parts_ready, 0));
                sum_devices_kernel<<<unsigned((count + 255) / 256), 256, 0, list[i]->stream>>>(all, unsigned(devices), size_t(count),
                                                                                             outs[i]);
                check(hipGetLastError());
                if (!list[i]->parts_read) check(hipEventCreateWithFlags(&list[i]->parts_read, hipEventDisableTiming));
                check(hipEventRecord(list[i]->parts_read, list[i]->stream));
            });
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

struct DeviceHalfParts { const __half* parts[sum_devices_max]; };
__global__ void sum_to_half_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t count) {
    const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = i4 * 4;
    if (base + 4 <= count && (uintptr_t(src + base) & 15u) == 0 && (uintptr_t(dst + base) & 7u) == 0) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        uint2 packed;
        const __half2 h0 = floats_to_half2_rn_sat(v.x, v.y);
        const __half2 h1 = floats_to_half2_rn_sat(v.z, v.w);
        std::memcpy(&packed.x, &h0, 4);
        std::memcpy(&packed.y, &h1, 4);
        *reinterpret_cast<uint2*>(dst + base) = packed;
    } else {
        for (size_t j = base; j < count && j < base + 4; ++j) dst[j] = float_to_half_rn_sat(src[j]);
    }
}

__global__ void sum_devices_half_kernel(DeviceHalfParts list, unsigned devices, size_t count, float* __restrict__ out) {
    const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = i4 * 4;
    if (base >= count) return;
    if (base + 4 <= count && (uintptr_t(out + base) & 15u) == 0) {
        bool parts_aligned = true;
        #pragma unroll
        for (unsigned d = 0; d < sum_devices_max; ++d) {
            if (d < devices && (uintptr_t(list.parts[d] + base) & 7u) != 0) parts_aligned = false;
        }
        if (parts_aligned) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (unsigned d = 0; d < sum_devices_max; ++d) {
                if (d < devices) {
                    const uint64_t raw = link_load64(list.parts[d] + base);
                    uint32_t lo = uint32_t(raw), hi = uint32_t(raw >> 32);
                    __half2 h0, h1;
                    std::memcpy(&h0, &lo, 4);
                    std::memcpy(&h1, &hi, 4);
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
                }
            }
            *reinterpret_cast<float4*>(out + base) = make_float4(s0, s1, s2, s3);
            return;
        }
    }
    {
        for (size_t j = base; j < count && j < base + 4; ++j) {
            float sum = 0.0f;
            for (unsigned d = 0; d < devices; ++d) {
                const uint16_t bits = *reinterpret_cast<const volatile uint16_t*>(list.parts[d] + j);
                __half h;
                std::memcpy(&h, &bits, 2);
                sum += __half2float(h);
            }
            out[j] = sum;
        }
    }
}

int sd_op_sum_devices_half(void* const* handles, float* const* outs, const float* const* parts, void* const* halves,
                           uint64_t devices, uint64_t count) {
    try {
        if (!handles || !outs || !parts || !halves || devices < 1 || devices > sum_devices_max || !count)
            throw std::runtime_error("invalid Straydog half device sum");
        std::vector<Device*> list;
        DeviceHalfParts all{};
        for (size_t i = 0; i < devices; ++i) {
            Device& d = device(handles[i]);
            for (Device* other : list) if (other == &d) throw std::runtime_error("a device twice in a Straydog half device sum");
            op_span(d, parts[i], size_t(count) * 4, "a device's part");
            op_span(d, outs[i], size_t(count) * 4, "a device's sum");
            op_span(d, halves[i], size_t(count) * 2, "a device's half part");
            list.push_back(&d);
            all.parts[i] = static_cast<const __half*>(halves[i]);
        }
        link_peers(list);
        const unsigned blocks = unsigned(((count + 3) / 4 + 255) / 256);
        for (size_t i = 0; i < devices; ++i) {
            on_device(list[i]->ordinal, [&]() {
                sum_to_half_kernel<<<blocks, 256, 0, list[i]->stream>>>(parts[i], static_cast<__half*>(halves[i]), size_t(count));
                check(hipGetLastError());
                if (!list[i]->parts_ready) check(hipEventCreateWithFlags(&list[i]->parts_ready, hipEventDisableTiming));
                check(hipEventRecord(list[i]->parts_ready, list[i]->stream));
            });
        }
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        for (size_t i = 0; i < devices; ++i) {
            on_device(list[i]->ordinal, [&]() {
                for (size_t j = 0; j < devices; ++j)
                    if (j != i) check(hipStreamWaitEvent(list[i]->stream, list[j]->parts_ready, 0));
                sum_devices_half_kernel<<<blocks, 256, 0, list[i]->stream>>>(all, unsigned(devices), size_t(count), outs[i]);
                check(hipGetLastError());
                if (!list[i]->parts_read) check(hipEventCreateWithFlags(&list[i]->parts_read, hipEventDisableTiming));
                check(hipEventRecord(list[i]->parts_read, list[i]->stream));
            });
        }
        // Ensure every device's subsequent work waits until peers finish reading its `halves[i]` buffer
        // (so callers may safely pass reusable scratch buffers as `halves`).
        for (size_t i = 0; i < devices; ++i) {
            on_device(list[i]->ordinal, [&]() {
                for (size_t j = 0; j < devices; ++j)
                    if (j != i) check(hipStreamWaitEvent(list[i]->stream, list[j]->parts_read, 0));
            });
        }
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// sd_op_sum_devices in two halves, for a prompt pass's batches: the other device's part comes over on a copy engine while the
// device computes on, and the sum is then of local values. (sd_op_sum_devices's kernel read the other's part over PCIe on the
// device's stream: 234 us of each batch of 256 rows on each R9700, 0.64 s of a 16,384-row pass's 10.1 s of kernels, 2026-11-21.)
// Start: on each device's sum stream, behind the work queued so far on both devices, the other's `count` values of its part into
// the device's inbox. Finish: each device's stream waits for both copies (its inbox's, and the other's read of its part), then adds
// the parts in device order with sd_op_sum_devices's kernel: the same bits. A start is finished before the next start; an inbox
// is not touched between the two.
int sd_op_sum_devices_start(void* const* handles, const float* const* parts, float* const* inboxes, uint64_t devices, uint64_t count) {
    try {
        if (!handles || !parts || !inboxes || devices != 2 || !count) throw std::runtime_error("invalid Straydog device sum start");
        Device* list[2] = {&device(handles[0]), &device(handles[1])};
        if (list[0] == list[1]) throw std::runtime_error("a device twice in a Straydog device sum");
        for (size_t i = 0; i < 2; ++i) {
            op_span(*list[i], parts[i], size_t(count) * 4, "a device's part");
            op_span(*list[i], inboxes[i], size_t(count) * 4, "a device's inbox");
        }
        link_peers(std::vector<Device*>{list[0], list[1]});
        for (Device* d : list)
            on_device(d->ordinal, [&]() {
                if (!d->sum_stream) {
                    check(hipStreamCreateWithFlags(&d->sum_stream, hipStreamNonBlocking));
                    check(hipEventCreateWithFlags(&d->sum_queued, hipEventDisableTiming));
                    check(hipEventCreateWithFlags(&d->sum_copied, hipEventDisableTiming));
                }
                check(hipEventRecord(d->sum_queued, d->stream));
            });
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        for (size_t i = 0; i < 2; ++i)
            on_device(list[i]->ordinal, [&]() {
                Device& d = *list[i];
                const size_t j = 1 - i;
                // (its own queued work: the inbox's last reader, the previous finish, is on the device's stream)
                check(hipStreamWaitEvent(d.sum_stream, d.sum_queued, 0));
                check(hipStreamWaitEvent(d.sum_stream, list[j]->sum_queued, 0));
                check(hipMemcpyPeerAsync(inboxes[i], d.ordinal, parts[j], list[j]->ordinal, size_t(count) * 4, d.sum_stream));
                check(hipEventRecord(d.sum_copied, d.sum_stream));
            });
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_op_sum_devices_finish(void* const* handles, float* const* outs, const float* const* parts, const float* const* inboxes,
                             uint64_t devices, uint64_t count) {
    try {
        if (!handles || !outs || !parts || !inboxes || devices != 2 || !count) throw std::runtime_error("invalid Straydog device sum finish");
        Device* list[2] = {&device(handles[0]), &device(handles[1])};
        if (list[0] == list[1] || !list[0]->sum_copied || !list[1]->sum_copied)
            throw std::runtime_error("a Straydog device sum finished without its start");
        for (size_t i = 0; i < 2; ++i) {
            op_span(*list[i], parts[i], size_t(count) * 4, "a device's part");
            op_span(*list[i], inboxes[i], size_t(count) * 4, "a device's inbox");
            op_span(*list[i], outs[i], size_t(count) * 4, "a device's sum");
            if (static_cast<const void*>(outs[i]) == static_cast<const void*>(parts[i]) ||
                static_cast<const void*>(outs[i]) == static_cast<const void*>(inboxes[i]))
                throw std::runtime_error("a device sum cannot overwrite a part");
        }
        for (size_t i = 0; i < 2; ++i)
            on_device(list[i]->ordinal, [&]() {
                Device& d = *list[i];
                // (the other's copy read this device's part: the part's rows may be written again after this)
                check(hipStreamWaitEvent(d.stream, list[0]->sum_copied, 0));
                check(hipStreamWaitEvent(d.stream, list[1]->sum_copied, 0));
                DeviceParts all{};
                all.parts[i] = parts[i];
                all.parts[1 - i] = inboxes[i];
                sum_devices_kernel<<<unsigned((count + 255) / 256), 256, 0, d.stream>>>(all, 2u, size_t(count), outs[i]);
                check(hipGetLastError());
            });
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Every device's later work waits until each other device's last sd_op_sum_devices has read its
// part: before a device writes a summed part's buffer again (another device's sum reads it there).
int sd_devices_settle(void* const* handles, uint64_t devices) {
    try {
        if (!handles || devices < 1 || devices > sum_devices_max) throw std::runtime_error("invalid Straydog devices");
        std::vector<Device*> list;
        for (size_t i = 0; i < devices; ++i) list.push_back(&device(handles[i]));
        for (Device* d : list)
            on_device(d->ordinal, [&]() {
                for (Device* other : list)
                    if (other != d && other->parts_read) check(hipStreamWaitEvent(d->stream, other->parts_read, 0));
            });
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Every device's `out` (rows of `full` FP16 values) = each device's `part` (rows of its `share` columns,
// FP16) at that device's columns `firsts[d]`.., the other devices' read over the peer link at system
// scope as sd_op_sum_devices reads them; their bits copied, nothing summed (the columns are disjoint).
struct DeviceHalves { const uint32_t* parts[sum_devices_max]; uint64_t firsts[sum_devices_max]; };
__global__ void gather_columns_kernel(DeviceHalves list, unsigned devices, unsigned self, size_t rows, size_t share, size_t full, uint32_t* out) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x, pairs = full / 2;
    if (index >= rows * pairs) return;
    const size_t row = index / pairs, column = (index % pairs) * 2;
    const uint32_t* part = nullptr;
    uint64_t first = 0;
    unsigned owner = 0;
    bool found = false;
    #pragma unroll
    for (unsigned d = 0; d < sum_devices_max; ++d) {
        const bool take = !found && d < devices && column >= list.firsts[d] && column < list.firsts[d] + share;
        part = take ? list.parts[d] : part;
        first = take ? list.firsts[d] : first;
        owner = take ? d : owner;
        found |= take;
    }
    if (!found) { out[index] = 0; return; }
    const uint32_t* at = part + (row * share + column - first) / 2;
    if (owner == self) { out[index] = *at; return; }
#if defined(__HIPCC__)
    out[index] = __hip_atomic_load(at, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    out[index] = *static_cast<const volatile uint32_t*>(at);
#endif
}
// 16-byte vectorized gather_columns (8 FP16 values/thread) when share, full, firsts are multiples of 8:
// local device uses cached 128-bit load, peer uses 64-bit system-scope loads (halves PCIe TLP overhead).
__global__ void gather_columns_vec4_kernel(DeviceHalves list, unsigned devices, unsigned self, size_t rows, size_t share, size_t full, uint4* out) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x, chunks = full / 8;
    if (index >= rows * chunks) return;
    const size_t row = index / chunks, column = (index % chunks) * 8;
    const uint32_t* part = nullptr;
    uint64_t first = 0;
    unsigned owner = 0;
    bool found = false;
    #pragma unroll
    for (unsigned d = 0; d < sum_devices_max; ++d) {
        const bool take = !found && d < devices && column >= list.firsts[d] && column < list.firsts[d] + share;
        part = take ? list.parts[d] : part;
        first = take ? list.firsts[d] : first;
        owner = take ? d : owner;
        found |= take;
    }
    if (!found) { out[index] = make_uint4(0, 0, 0, 0); return; }
    const uint32_t* at = part + (row * share + column - first) / 2;
    if (owner == self) { out[index] = *reinterpret_cast<const uint4*>(at); return; }
#if defined(__HIPCC__)
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(at);
    const uint64_t lo = __hip_atomic_load(p64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    out[index] = make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
#else
    const volatile uint32_t* p32 = static_cast<const volatile uint32_t*>(at);
    out[index] = make_uint4(p32[0], p32[1], p32[2], p32[3]);
#endif
}

int sd_op_gather_columns(void* const* handles, void* const* outs, const void* const* parts, const uint64_t* firsts, uint64_t devices,
                         uint64_t rows, uint64_t share, uint64_t full) {
    try {
        if (!handles || !outs || !parts || !firsts || devices < 1 || devices > sum_devices_max || !rows || !share || share % 2 ||
            full % 2 || share > full)
            throw std::runtime_error("invalid Straydog column gather");
        std::vector<Device*> list;
        DeviceHalves all{};
        for (size_t i = 0; i < devices; ++i) {
            Device& d = device(handles[i]);
            for (Device* other : list) if (other == &d) throw std::runtime_error("a device twice in a Straydog column gather");
            if (firsts[i] % 2 || firsts[i] + share > full) throw std::runtime_error("invalid Straydog column gather");
            for (size_t j = 0; j < i; ++j)
                if (firsts[i] < firsts[j] + share && firsts[j] < firsts[i] + share)
                    throw std::runtime_error("a Straydog column gather's shares overlap");
            op_span(d, parts[i], size_t(rows * share) * 2, "a device's columns");
            op_span(d, outs[i], size_t(rows * full) * 2, "a device's gathered rows");
            for (size_t j = 0; j < devices; ++j)
                if (outs[i] == parts[j]) throw std::runtime_error("a column gather cannot overwrite a part");
            list.push_back(&d);
            all.parts[i] = static_cast<const uint32_t*>(parts[i]);
            all.firsts[i] = firsts[i];
        }
        // (the devices have peer access already: a sum of theirs set it up, as every pass of several
        // devices sums its attention's parts before its experts')
        for (Device* d : list)
            on_device(d->ordinal, [&]() {
                if (!d->parts_ready) check(hipEventCreateWithFlags(&d->parts_ready, hipEventDisableTiming));
                check(hipEventRecord(d->parts_ready, d->stream));
            });
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        for (size_t i = 0; i < devices; ++i)
            on_device(list[i]->ordinal, [&]() {
                for (size_t j = 0; j < devices; ++j)
                    if (j != i) check(hipStreamWaitEvent(list[i]->stream, list[j]->parts_ready, 0));
                bool vec4 = (share % 8 == 0) && (full % 8 == 0) && (reinterpret_cast<uintptr_t>(outs[i]) % 16 == 0);
                for (size_t d = 0; vec4 && d < devices; ++d)
                    vec4 = (firsts[d] % 8 == 0) && (reinterpret_cast<uintptr_t>(parts[d]) % 16 == 0);
                if (vec4) {
                    gather_columns_vec4_kernel<<<unsigned((rows * full / 8 + 255) / 256), 256, 0, list[i]->stream>>>(
                        all, unsigned(devices), unsigned(i), size_t(rows), size_t(share), size_t(full), static_cast<uint4*>(outs[i]));
                } else {
                    gather_columns_kernel<<<unsigned((rows * full / 2 + 255) / 256), 256, 0, list[i]->stream>>>(
                        all, unsigned(devices), unsigned(i), size_t(rows), size_t(share), size_t(full), static_cast<uint32_t*>(outs[i]));
                }
                check(hipGetLastError());
                if (!list[i]->parts_read) check(hipEventCreateWithFlags(&list[i]->parts_read, hipEventDisableTiming));
                check(hipEventRecord(list[i]->parts_read, list[i]->stream));
            });
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Every device's `out` (rows of `full` F32 values) = at each device's columns firsts[d].. (`share` of
// them) that device's `part` (rows of `full` values, its other columns unread), the others' read over
// the peer link at system scope as sd_op_sum_devices reads them: the devices' disjoint columns of one
// result. The sum of parts whose other columns are zero, bit for bit but for a zero's sign, with only
// the others' columns over the bus (the sum read every part whole, half of it zeros with two devices).
struct DeviceColumns { const float* parts[sum_devices_max]; uint64_t firsts[sum_devices_max]; };
__global__ void gather_owned_kernel(DeviceColumns list, unsigned devices, unsigned self, size_t count, size_t share, size_t full,
                                    float* out) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const size_t column = index % full;
    const float* part = nullptr;
    unsigned owner = 0;
    bool found = false;
    #pragma unroll
    for (unsigned d = 0; d < sum_devices_max; ++d) {
        const bool take = !found && d < devices && column - list.firsts[d] < share;
        part = take ? list.parts[d] : part;
        owner = take ? d : owner;
        found |= take;
    }
    if (!found) { out[index] = 0; return; }
    out[index] = owner == self ? part[index] : link_load(part + index);
}
__global__ void gather_owned_vec4_kernel(DeviceColumns list, unsigned devices, unsigned self, size_t quads, size_t share, size_t full,
                                         uint4* out) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= quads) return;
    const size_t column = (index % (full / 4)) * 4;
    const float* part = nullptr;
    unsigned owner = 0;
    bool found = false;
    #pragma unroll
    for (unsigned d = 0; d < sum_devices_max; ++d) {
        const bool take = !found && d < devices && column - list.firsts[d] < share;
        part = take ? list.parts[d] : part;
        owner = take ? d : owner;
        found |= take;
    }
    if (!found) { out[index] = make_uint4(0, 0, 0, 0); return; }
    const uint32_t* at = reinterpret_cast<const uint32_t*>(part) + index * 4;
    if (owner == self) { out[index] = *reinterpret_cast<const uint4*>(at); return; }
#if defined(__HIPCC__)
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(at);
    const uint64_t lo = __hip_atomic_load(p64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    out[index] = make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
#else
    const volatile uint32_t* p32 = static_cast<const volatile uint32_t*>(at);
    out[index] = make_uint4(p32[0], p32[1], p32[2], p32[3]);
#endif
}

int sd_op_link_gather_owned(void* handle, const float* part, uint64_t rows, uint64_t my_first, uint64_t peer_first,
                            uint64_t share, uint64_t full, float* out);

int sd_op_gather_owned(void* const* handles, float* const* outs, const float* const* parts, const uint64_t* firsts, uint64_t devices,
                       uint64_t rows, uint64_t share, uint64_t full) {
    try {
        if (!handles || !outs || !parts || !firsts || devices < 1 || devices > sum_devices_max || !rows || !share || share > full ||
            rows > (uint64_t(1) << 40) / full)
            throw std::runtime_error("invalid Straydog column gather");
        const size_t count = size_t(rows * full);
        std::vector<Device*> list;
        DeviceColumns all{};
        for (size_t i = 0; i < devices; ++i) {
            Device& d = device(handles[i]);
            for (Device* other : list) if (other == &d) throw std::runtime_error("a device twice in a Straydog column gather");
            if (firsts[i] + share > full) throw std::runtime_error("invalid Straydog column gather");
            for (size_t j = 0; j < i; ++j)
                if (firsts[i] < firsts[j] + share && firsts[j] < firsts[i] + share)
                    throw std::runtime_error("a Straydog column gather's shares overlap");
            op_span(d, parts[i], count * 4, "a device's part");
            op_span(d, outs[i], count * 4, "a device's gathered rows");
            for (size_t j = 0; j < devices; ++j)
                if (static_cast<const void*>(outs[i]) == static_cast<const void*>(parts[j]))
                    throw std::runtime_error("a column gather cannot overwrite a part");
            list.push_back(&d);
            all.parts[i] = parts[i];
            all.firsts[i] = firsts[i];
        }
        // Two devices with a sum link and disjoint halves covering every column: exchange only each device's
        // owned half over the link (half the PCIe traffic, no host event, no addition, graph-capturable).
        if (devices == 2 && list[0]->sums.peer == list[1] && share * 2 == full && size_t(rows * share) <= list[0]->sums.capacity) {
            for (size_t i = 0; i < 2; ++i)
                on_device(list[i]->ordinal, [&]() {
                    if (sd_op_link_gather_owned(handles[i], parts[i], rows, firsts[i], firsts[1 - i], share, full, outs[i]))
                        throw std::runtime_error(last_error);
                });
#if !defined(__HIPCC__)
            for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
            return 0;
        }
        // Fallback: what the sum link takes goes over it as a sum (no host event, so a graph can record it).
        if (devices == 2 && list[0]->sums.peer == list[1] && count <= list[0]->sums.capacity)
            return sd_op_sum_devices(handles, outs, parts, devices, rows * full);
        link_peers(list);
        for (Device* d : list)
            on_device(d->ordinal, [&]() {
                if (!d->parts_ready) check(hipEventCreateWithFlags(&d->parts_ready, hipEventDisableTiming));
                check(hipEventRecord(d->parts_ready, d->stream));
            });
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        for (size_t i = 0; i < devices; ++i)
            on_device(list[i]->ordinal, [&]() {
                for (size_t j = 0; j < devices; ++j)
                    if (j != i) check(hipStreamWaitEvent(list[i]->stream, list[j]->parts_ready, 0));
                bool vec4 = (share % 4 == 0) && (full % 4 == 0) && (reinterpret_cast<uintptr_t>(outs[i]) % 16 == 0);
                for (size_t d = 0; vec4 && d < devices; ++d)
                    vec4 = (firsts[d] % 4 == 0) && (reinterpret_cast<uintptr_t>(parts[d]) % 16 == 0);
                if (vec4) {
                    gather_owned_vec4_kernel<<<unsigned((count / 4 + 255) / 256), 256, 0, list[i]->stream>>>(
                        all, unsigned(devices), unsigned(i), count / 4, size_t(share), size_t(full), reinterpret_cast<uint4*>(outs[i]));
                } else {
                    gather_owned_kernel<<<unsigned((count + 255) / 256), 256, 0, list[i]->stream>>>(all, unsigned(devices), unsigned(i), count,
                                                                                                    size_t(share), size_t(full), outs[i]);
                }
                check(hipGetLastError());
                if (!list[i]->parts_read) check(hipEventCreateWithFlags(&list[i]->parts_read, hipEventDisableTiming));
                check(hipEventRecord(list[i]->parts_read, list[i]->stream));
            });
#if !defined(__HIPCC__)
        for (Device* d : list) on_device(d->ordinal, [&]() { flush_if_not_capturing(*d); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

constexpr size_t slot_route_capacity = 65536;
// An expert's three matrices in its slot (rows of each as `part` takes them), checked to lie inside it.
extern "C++" {
static SlotExperts slot_plan(uint64_t slot_bytes, const uint64_t* offsets, const int* kinds, uint64_t hidden, uint64_t ffn,
                             const sd_expert_split& part) {
    SlotExperts plan{};
    // (hidden and ffn bounded, the rows a split's: a matrix's bytes cannot wrap)
    if (hidden > (uint64_t(1) << 24) || ffn > (uint64_t(1) << 24) || part.hidden_rows > hidden || part.ffn_rows > ffn)
        throw std::runtime_error("invalid Straydog experts shape");
    for (int role = 0; role < 3; ++role) {
        const size_t matrix_rows = size_t(role == 2 ? part.hidden_rows : part.ffn_rows), cols = size_t(role == 2 ? ffn : hidden);
        const size_t row_bytes = matrix_row_bytes(kinds[role], cols);
        if (offsets[role] > slot_bytes || checked_product({matrix_rows, row_bytes}) > slot_bytes - offsets[role])
            throw std::runtime_error("an expert's matrices lie outside its slot");
        plan.role[role] = {reinterpret_cast<const uint8_t*>(offsets[role]), row_bytes, matrix_rows, cols, 0, 0, 0, kinds[role]};
    }
    return plan;
}
} // extern "C++"

int sd_op_experts(void* handle, const uint64_t* bases, uint64_t slot_bytes, const uint64_t* offsets, const int* kinds,
                  uint64_t hidden, uint64_t ffn, uint64_t rows, uint64_t top_k, const float* input, uint64_t input_stride,
                  const float* weights, float clamp, int accumulate, float* product, float* out, uint64_t out_stride,
                  const sd_expert_split* split) {
    SD_OP_BEGIN
    input_stride = input_stride ? input_stride : hidden;
    out_stride = out_stride ? out_stride : hidden;
    const sd_expert_split whole{0, ffn, 0, hidden, 3};
    const sd_expert_split& part = split ? *split : whole;
    if (!offsets || !kinds || !hidden || !ffn || !rows || !top_k || top_k > 64 || rows > 65535 ||
        rows * top_k > slot_route_capacity || input_stride < hidden || out_stride < hidden || !(clamp >= 0.0f) ||
        part.stages < 1 || part.stages > 3 || !part.ffn_rows || part.ffn_first > ffn - part.ffn_rows || !part.hidden_rows ||
        part.hidden_first > hidden - part.hidden_rows || (part.more && (!part.send || part.stages != 1)) ||
        (part.send_at && part.stages != 1))
        throw std::runtime_error("invalid Straydog experts shape");
    // The input's and out's floats ((rows - 1) * stride + hidden) and the product's, checked.
    const uint64_t input_floats = checked_sum({checked_product({rows - 1, input_stride}), hidden});
    const uint64_t out_floats = checked_sum({checked_product({rows - 1, out_stride}), hidden});
    const uint64_t product_floats = checked_product({rows, top_k, ffn});
    // (sending: the last stage's values also go to the other device, its flag raised after them)
    const LinkTail tail = part.send ? part_send_tail(value, part.send - 1) : LinkTail{};
    if (part.send && (part.stages == 1 ? part.send_at > tail.capacity || product_floats > tail.capacity - part.send_at
                                       : out_floats > tail.capacity))
        throw std::runtime_error("an experts part exceeds its inbox");
    SlotExperts plan = slot_plan(slot_bytes, offsets, kinds, hidden, ffn, part);
    const size_t routes = size_t(rows * top_k);
    if (!bases && (value.inline_routes_count ? value.inline_routes_count : value.slot_routes_count) != routes)
        throw std::runtime_error("no Straydog expert routes to reuse");
    bool uniform = bases != nullptr && top_k == 1;
    std::unordered_set<uint64_t> checked_bases;
    for (size_t route = 0; bases && route < routes; ++route) {
        uniform &= bases[route] == bases[0];
        if (!bases[route]) continue;   // a route another device runs
        if (bases[route] % 256) throw std::runtime_error("an expert slot is not 256-byte aligned");
        if (!checked_bases.insert(bases[route]).second) continue;
        const auto* slot_ptr = reinterpret_cast<const uint8_t*>(bases[route]);
        op_span(value, slot_ptr, size_t(slot_bytes), "an expert slot");
        if (soa_range_overlaps_any(value, slot_ptr, size_t(slot_bytes))) {
            throw std::runtime_error("SoA matrix cannot be read by sd_op_experts");
        }
        if (value.allocations.find(const_cast<uint8_t*>(slot_ptr)) != value.allocations.end()) {
            value.q8_no_repack.insert(slot_ptr);
        }
    }
    if (part.stages & 1) {
        op_span(value, input, checked_floats({input_floats}), "an expert input");
        if (weights) op_span(value, weights, size_t(rows * top_k) * 4, "route weights");
    }
    op_span(value, product, checked_floats({product_floats}), "an expert product");
    if (part.stages & 2) op_span(value, out, checked_floats({out_floats}), "an expert output");
    plan.top_k = uint32_t(top_k);
    plan.product_stride = uint32_t(ffn);
    plan.product_first = uint32_t(part.ffn_first);
    plan.out_first = uint32_t(part.hidden_first);
    plan.clamp = clamp;
    plan.accumulate = accumulate ? 1 : 0;
    if (!value.slot_routes) value.slot_routes = static_cast<uint64_t*>(allocate(value, slot_route_capacity * 8));
    // One slot for a token's only route (a shared expert) goes by value, as do a few routes (a
    // decode row's) in the launch's arguments; more routes are uploaded. Without bases, the last
    // routes passed are used again (the down stage after its gate/up).
    static_assert(sizeof(value.inline_routes) == slot_inline_routes * 8, "inline routes");
    if (uniform && bases[0]) {
        plan.uniform = bases[0];
    } else if (bases && routes <= slot_inline_routes) {
        std::copy(bases, bases + routes, value.inline_routes);
        value.inline_routes_count = routes;
    } else if (bases) {
        upload(value, value.slot_routes, bases, routes * 8);
        value.slot_routes_count = routes;
        value.inline_routes_count = 0;
    }
    if (!plan.uniform && value.inline_routes_count) {
        std::copy(value.inline_routes, value.inline_routes + value.inline_routes_count, plan.inline_bases);
        plan.inline_count = uint32_t(value.inline_routes_count);
        // (a pass of a few rows: an expert's routes together, up to gemv_verify_vectors tokens)
        if (bases && rows >= 2 && rows <= uint64_t(gemv_verify_vectors) && (part.stages & 1) && !part.send) {
            const size_t max_group = rows <= 4 ? 4 : size_t(gemv_verify_vectors);
            uint64_t taken = 0;
            for (size_t route = 0; route < routes; ++route) {
                if (!bases[route] || ((taken >> route) & 1ull)) continue;
                uint64_t list = 0xffffffffffffff00ull | uint64_t(route);
                for (size_t other = route + 1, n = 1; other < routes && n < max_group; ++other)
                    if (bases[other] == bases[route]) {
                        list = (list & ~(0xffull << (8 * n))) | (uint64_t(other) << (8 * n));
                        taken |= 1ull << other;
                        ++n;
                    }
                plan.group_routes[plan.groups++] = list;
            }
        }
    }
    if (!part.send || !slot_experts(value, plan, part.stages, value.slot_routes, size_t(rows), input, size_t(input_stride), weights,
                                    product, out, size_t(out_stride), &tail, size_t(part.send_at), part.more ? 0 : 1)) {
        slot_experts(value, plan, part.stages, value.slot_routes, size_t(rows), input, size_t(input_stride), weights, product, out,
                     size_t(out_stride));
        if (part.send)
            part_send(value, part.send - 1, out, size_t(rows), size_t(out_stride), size_t(part.hidden_first), size_t(part.hidden_rows));
    }
    SD_OP_END
}

int sd_expert_table(void* handle, uint64_t* table, const uint64_t* bases, uint64_t count, uint64_t slot_bytes) {
    SD_OP_BEGIN
    if (!bases || !count || count > (uint64_t(1) << 24) || !slot_bytes) throw std::runtime_error("invalid Straydog expert table");
    op_span(value, table, size_t(count) * 8, "an expert table");
    std::unordered_set<uint64_t> checked_tbl_bases;
    for (size_t index = 0; index < count; ++index) {
        if (!bases[index]) continue;   // no expert here: another device runs it
        if (bases[index] % 256) throw std::runtime_error("an expert slot is not 256-byte aligned");
        if (!checked_tbl_bases.insert(bases[index]).second) continue;
        const auto* slot_ptr = reinterpret_cast<const uint8_t*>(bases[index]);
        op_span(value, slot_ptr, size_t(slot_bytes), "an expert slot");
        if (soa_range_overlaps_any(value, slot_ptr, size_t(slot_bytes))) {
            throw std::runtime_error("SoA matrix cannot be registered in sd_expert_table");
        }
        if (value.allocations.find(const_cast<uint8_t*>(slot_ptr)) != value.allocations.end()) {
            value.q8_no_repack.insert(slot_ptr);
        }
    }
    upload(value, table, bases, size_t(count) * 8);
    SD_OP_END
}

int sd_op_experts_table(void* handle, const uint64_t* table, uint64_t count, const int32_t* ids, uint64_t slot_bytes,
                        const uint64_t* offsets, const int* kinds, uint64_t hidden, uint64_t ffn, uint64_t rows, uint64_t top_k,
                        const float* input, const float* weights, float clamp, int accumulate, float* product, float* out) {
    SD_OP_BEGIN
    if (!offsets || !kinds || !hidden || !ffn || !rows || !top_k || top_k > 64 || rows > 65535 || !count ||
        count > (uint64_t(1) << 24) || !(clamp >= 0.0f))
        throw std::runtime_error("invalid Straydog experts shape");
    const sd_expert_split whole{0, ffn, 0, hidden, 3};
    SlotExperts plan = slot_plan(slot_bytes, offsets, kinds, hidden, ffn, whole);
    op_span(value, table, size_t(count) * 8, "an expert table");
    op_span(value, ids, checked_floats({rows, top_k}), "expert routes");
    op_span(value, input, checked_floats({rows, hidden}), "an expert input");
    if (weights) op_span(value, weights, checked_floats({rows, top_k}), "route weights");
    op_span(value, product, checked_floats({rows, top_k, ffn}), "an expert product");
    op_span(value, out, checked_floats({rows, hidden}), "an expert output");
    plan.top_k = uint32_t(top_k);
    plan.product_stride = uint32_t(ffn);
    plan.clamp = clamp;
    plan.accumulate = accumulate ? 1 : 0;
    plan.table = table;
    plan.ids = ids;
    plan.table_count = uint32_t(count);
    slot_experts(value, plan, 3, nullptr, size_t(rows), input, size_t(hidden), weights, product, out, size_t(hidden));
    SD_OP_END
}

int sd_expert_rows(void* handle, void* const* banks, const int* kinds, uint64_t experts, uint64_t hidden, uint64_t ffn,
                   uint64_t steps, uint64_t top_k, const int32_t* selected, int path, const float* input,
                   const float* down_input, float* gate_up, float* product, float* output, double* timings) {
    try {
        expert_rows(device(handle), banks, kinds, size_t(experts), size_t(hidden), size_t(ffn), size_t(steps), size_t(top_k),
                    selected, path, input, down_input, gate_up, product, output, timings);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Tests (qsa_select_gpu.rs): `steps` rows of `pool` block scores (row t at position base + t) selected by qsa_select_rows and by the
// two launches; each one's indices and counts (steps x 2052 floats, then steps) into `reference` and `two_pass`, every float first NaN.
int sd_test_qsa_select(void* handle, const float* scores, uint64_t pool, uint64_t steps, uint64_t base, float* reference, float* two_pass) {
    try {
        auto& d = device(handle);
        using H = QwenHeads<Qwen4, 2>;
        constexpr size_t selected = 2052;
        if (!scores || !reference || !two_pass || !steps || steps > qsa_two_rows || !pool || !d.qsa_hist || (base + steps + 3) / 4 > pool)
            throw std::runtime_error("invalid selection test");
        const size_t packed = steps * H::packed + steps * selected + steps;
        float *rows = nullptr, *out = nullptr; uint32_t* position = nullptr;
        check(hipMalloc(&rows, steps * pool * 4)); check(hipMalloc(&out, 2 * packed * 4)); check(hipMalloc(&position, 4));
        check(hipMemcpy(rows, scores, steps * pool * 4, hipMemcpyHostToDevice));
        const uint32_t at = uint32_t(base);
        check(hipMemcpy(position, &at, 4, hipMemcpyHostToDevice));
        check(hipMemset(out, 0xff, 2 * packed * 4));
        qsa_select_rows<1024, H><<<unsigned(steps), 1024, 0, d.stream>>>(rows, pool, 0, steps, selected, out, position);
        qsa_select_decode<H>(d, rows, pool, steps, selected, out + packed, position);
        check(hipGetLastError());
        check(hipStreamSynchronize(d.stream));
        const size_t start = steps * H::packed, count = steps * selected + steps;
        check(hipMemcpy(reference, out + start, count * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(two_pass, out + packed + start, count * 4, hipMemcpyDeviceToHost));
        check(hipFree(rows)); check(hipFree(out)); check(hipFree(position));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
