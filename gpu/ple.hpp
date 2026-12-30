// Independent PLE arithmetic: exact n-gram rows are selected on CPU; the
// authenticated projections, gated four streams and causal convolution run here.
// A token's PLE input is a hidden-width row (M::hidden: the n-gram heads' rows side by side), its streams four of them.
template<class M>
__global__ void ple_gate(const float* hidden,const float* key,const float* value,const float* key_norm,
                          const float* query_norm,float* gated) {
    constexpr size_t H=M::hidden;
    const size_t item=blockIdx.x,token=item/4,stream=item%4,lane=threadIdx.x;
    float qsum=0,ksum=0,dot=0;
    for (size_t col=lane;col<H;col+=256) {
        const float q=hidden[item*H+col],k=key[item*H+col];
        qsum+=q*q; ksum+=k*k; dot+=(q*query_norm[stream*H+col])*(k*key_norm[stream*H+col]);
    }
    __shared__ float qs[256],ks[256],ds[256]; qs[lane]=qsum; ks[lane]=ksum; ds[lane]=dot;
    __syncthreads();
    for (unsigned offset=128;offset;offset/=2) {
        if (lane<offset) { qs[lane]+=qs[lane+offset]; ks[lane]+=ks[lane+offset]; ds[lane]+=ds[lane+offset]; }
        __syncthreads();
    }
    float score=ds[0]/(sqrtf(qs[0]/float(H)+1e-6f)*sqrtf(ks[0]/float(H)+1e-6f)*sqrtf(float(H)));
    if (score!=0) score=copysignf(sqrtf(fmaxf(fabsf(score),1e-6f)),score);
    const float gate=hc_sigmoid(score);
    for (size_t col=lane;col<H;col+=256) gated[item*H+col]=gate*value[token*H+col];
}
// The causal convolution over the four streams' columns (4 x hidden), its history the last ten rows.
template<class M>
__global__ void ple_convolve(float* hidden,const float* gated,const float* normalized,float* history,
                             const float* coefficients,size_t steps) {
    constexpr size_t S=4*M::hidden;
    const size_t col=size_t(blockIdx.x)*256+threadIdx.x;
    if (col>=S) return;
    // Offsets stay unsigned: for sm_120, ptxas (CUDA 12.8 and the driver 610 JIT) miscompiled the
    // signed form (int source=token-9+3*tap), reusing one tap's predicated address in another tap.
    for (size_t token=0;token<steps;++token) {
        float sum=0;
        for (size_t tap=0;tap<4;++tap) {
            const size_t back=9-3*tap;   // taps read 9, 6, 3 and 0 tokens back
            const float value=token<back ? history[(10+token-back)*S+col] : normalized[(token-back)*S+col];
            sum+=value*coefficients[col*4+tap];
        }
        hidden[token*S+col]+=gated[token*S+col]+sum*hc_sigmoid(sum);
    }
    for (size_t row=0;row<10;++row)
        history[row*S+col]=steps+row<10 ? history[(steps+row)*S+col] : normalized[(steps+row-10)*S+col];
}
// 0-ULP bit-exact history-only rollback for E2 partial-accept PLE replay:
// commits the first `kept_rows` cached `normalized` rows onto `snapshot` without recomputing projections/gating.
template<class M>
__global__ void __launch_bounds__(256) ple_history_commit_kernel(
    float* history, const float* snapshot, const float* normalized, size_t kept_rows) { SD_KERNEL_ACQUIRE;
    constexpr size_t S = 4 * M::hidden;
    const size_t col = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (col >= S) return;
    for (size_t row = 0; row < 10; ++row) {
        history[row * S + col] = kept_rows + row < 10
            ? snapshot[(kept_rows + row) * S + col]
            : normalized[(kept_rows + row - 10) * S + col];
    }
}
// A Qwen model's (M) PLE layer of `steps` tokens: embeddings rows of hidden values, hidden rows of four streams (4 x hidden).
// resident!=nullptr updates those device rows in place instead of copying hidden/output.
// exact (at most gemv_wide_vectors rows) projects every row with the one-row GEMV arithmetic,
// so speculative rows match token-by-token decode bitwise.
template<class M>
void ple(Device& d,void* const* pointers,const int* kinds,void* history,size_t steps,
          const float* embeddings,const float* hidden,float* output,float* resident=nullptr,bool exact=false,bool wait=true,
          bool device_embeddings=false) {
    constexpr size_t H=M::hidden,S=4*M::hidden;
    // (the output arena: the key rows, the value rows, the resident rows, the gated rows; Qwen3.8 33280 floats a token)
    if (!pointers || !kinds || (!resident && (!hidden || !output)) || !embeddings || !steps || steps>256 ||
        steps*(3*S+H)>d.output_capacity || steps*S>d.input_capacity)
        throw std::runtime_error("invalid PLE geometry");
    const size_t rows[6]={S,H,1,1,1,S},cols[6]={H,H,S,S,S,4};
    Matrix matrices[6]{};
    for (size_t i=0;i<6;++i) {
        const size_t bytes=matrix_row_bytes(kinds[i],cols[i]);
        auto found=d.allocations.find(pointers[i]);
        if (found==d.allocations.end() || found->second!=rows[i]*bytes || (i>=2 && kinds[i]!=0))
            throw std::runtime_error("invalid PLE operand");
        matrices[i]={static_cast<const uint8_t*>(pointers[i]),bytes,rows[i],cols[i],0,0,0,kinds[i]};
    }
    auto state=d.allocations.find(history);
    if (state==d.allocations.end() || state->second!=10*S*4) throw std::runtime_error("invalid PLE state");
    if (device_embeddings) check(hipMemcpyAsync(d.input,embeddings,steps*H*4,hipMemcpyDeviceToDevice,d.stream));
    else upload(d,d.input,embeddings,steps*H*4);
    float* key=d.output; float* value=key+steps*S; float* residual=resident ? resident : value+steps*H;
    float* gated=value+steps*H+steps*S;
    if (!resident) upload(d,residual,hidden,steps*S*4);
    auto launches=[&]() {
        Matrix descriptors[2][max_batch]{};
        if (exact) {
            if (steps>qwen_verify_max) throw std::runtime_error("invalid exact PLE rows");
            gemv_qwen(d,&matrices[0],1,d.input,key,steps,H,S);
            gemv_qwen(d,&matrices[1],1,d.input,value,steps,H,H);
        } else {
            hc_project(d,matrices[0],steps,d.input,key,descriptors[0]);
            hc_project(d,matrices[1],steps,d.input,value,descriptors[1]);
        }
        ple_gate<M><<<unsigned(steps*4),256,0,d.stream>>>(residual,key,value,static_cast<float*>(pointers[2]),
            static_cast<float*>(pointers[3]),gated);
        hc_normalize<M><<<unsigned(steps*4),256,0,d.stream>>>(gated,static_cast<float*>(pointers[4]),d.input);
        ple_convolve<M><<<unsigned((S+255)/256),256,0,d.stream>>>(residual,gated,d.input,static_cast<float*>(history),
            static_cast<float*>(pointers[5]),steps);
        check(hipGetLastError());
    };
#if !defined(__HIPCC__)
    if (exact && resident && !d.phase_on) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(d.stream, &capture));
        if (capture == cudaStreamCaptureStatusNone) {
            void* deps[10] = {pointers[0],pointers[1],pointers[2],pointers[3],pointers[4],pointers[5],history,residual,d.input,d.output};
            run_graph(d, "ple-exact", deps, 10, steps, launches);
        } else launches();
    } else launches();
#else
    launches();
#endif
    if (!resident) download(d,output,residual,steps*S*4);
    else if (wait) check(hipStreamSynchronize(d.stream));
}

// Multi-request batched prefill PLE: shares key/value projections, ple_gate, and hc_normalize across
// 256-row chunks (reading PLE projection weights once across participating slots) and executes
// `ple_convolve` per slot using each slot's own `d.ple_slots[slot].history`.
template<class M>
void ple_prefill_multi(Device& d, void* const* pointers, const int* kinds, const sd_prefill_slot* slots,
                       size_t num_slots, size_t total_steps, float* workspace, const float* device_embeddings) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    if (!pointers || !kinds || !slots || num_slots < 2 || !total_steps || !workspace || !device_embeddings)
        throw std::runtime_error("invalid multi-slot PLE geometry");
    const size_t rows[6] = {S, H, 1, 1, 1, S}, cols[6] = {H, H, S, S, S, 4};
    Matrix matrices[6]{};
    for (size_t i = 0; i < 6; ++i) {
        const size_t bytes = matrix_row_bytes(kinds[i], cols[i]);
        auto found = d.allocations.find(pointers[i]);
        if (found == d.allocations.end() || found->second != rows[i] * bytes || (i >= 2 && kinds[i] != 0))
            throw std::runtime_error("invalid multi-slot PLE operand");
        matrices[i] = {static_cast<const uint8_t*>(pointers[i]), bytes, rows[i], cols[i], 0, 0, 0, kinds[i]};
    }
    for (size_t s = 0; s < num_slots; ++s) {
        if (slots[s].slot >= d.ple_slots.size() || !d.ple_slots[slots[s].slot].history)
            throw std::runtime_error("multi-slot PLE slot history not registered");
        auto st = d.allocations.find(d.ple_slots[slots[s].slot].history);
        if (st == d.allocations.end() || st->second != 10 * S * 4)
            throw std::runtime_error("invalid multi-slot PLE history state");
    }
    for (size_t c_off = 0; c_off < total_steps; c_off += 256) {
        const size_t c_len = std::min<size_t>(256, total_steps - c_off);
        if (c_len * (3 * S + H) > d.output_capacity || c_len * S > d.input_capacity)
            throw std::runtime_error("multi-slot PLE chunk exceeds device arena");
        check(hipMemcpyAsync(d.input, device_embeddings + c_off * H, c_len * H * 4, hipMemcpyDeviceToDevice, d.stream));
        float* key = d.output;
        float* value = key + c_len * S;
        float* gated = value + c_len * H + c_len * S;
        float* residual = workspace + c_off * S;
        Matrix descriptors[2][max_batch]{};
        hc_project(d, matrices[0], c_len, d.input, key, descriptors[0]);
        hc_project(d, matrices[1], c_len, d.input, value, descriptors[1]);
        ple_gate<M><<<unsigned(c_len * 4), 256, 0, d.stream>>>(
            residual, key, value, static_cast<float*>(pointers[2]), static_cast<float*>(pointers[3]), gated);
        hc_normalize<M><<<unsigned(c_len * 4), 256, 0, d.stream>>>(gated, static_cast<float*>(pointers[4]), d.input);
        const size_t c_end = c_off + c_len;
        for (size_t s = 0; s < num_slots; ++s) {
            const size_t s_lo = size_t(slots[s].row_off);
            const size_t s_hi = s_lo + size_t(slots[s].rows);
            const size_t lo = std::max(c_off, s_lo);
            const size_t hi = std::min(c_end, s_hi);
            if (lo >= hi) continue;
            const size_t local = lo - c_off;
            const size_t span = hi - lo;
            void* hist = d.ple_slots[slots[s].slot].history;
            ple_convolve<M><<<unsigned((S + 255) / 256), 256, 0, d.stream>>>(
                workspace + lo * S, gated + local * S, d.input + local * S,
                static_cast<float*>(hist), static_cast<float*>(pointers[5]), span);
        }
        check(hipGetLastError());
    }
}
