// Transfer, device probe/lifecycle, memory, state/checkpoint, K/V, and matvec C ABI (included by kernels.cpp inside extern "C").
int sd_transfer(void* handle,int stream,void* pointer,uint64_t offset,void* host,uint64_t bytes) {
    try {
        auto& d=device(handle);
        if (!host || !bytes || offset>UINT64_MAX-bytes || stream<1 || stream>3)
            throw std::runtime_error("invalid Straydog transfer");
        auto* at=static_cast<uint8_t*>(pointer)+offset;
        op_span(d,at,size_t(bytes),"a transferred range");
        if (stream!=2) written(d,pointer);
        check_registered(host,size_t(bytes),stream==2);
        auto& t=transfers(d);
        if (stream==2) check(hipMemcpyAsync(host,at,size_t(bytes),hipMemcpyDeviceToHost,t.streams[1]));
        else check(hipMemcpyAsync(at,host,size_t(bytes),hipMemcpyHostToDevice,t.streams[stream==1?0:2]));
        const int kind=stream==2?1:0;   // counts: uploads (both upload streams), downloads
        ++t.copies[kind]; t.bytes[kind]+=bytes;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int64_t sd_event_record(void* handle,int stream) {
    try {
        auto& d=device(handle);
        auto& t=transfers(d);
        const hipStream_t on=transfer_stream_of(d,stream);
        t.reap();
        hipEvent_t event=nullptr;
        if (t.spare.empty()) check(hipEventCreateWithFlags(&event,hipEventDisableTiming));
        else { event=t.spare.back(); t.spare.pop_back(); }
        try { check(hipEventRecord(event,on)); }
        catch (...) { t.spare.push_back(event); throw; }
        t.pending[stream].emplace_back(t.next,event);
        return t.next++;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_event_wait(void* handle,int stream,int64_t id) {
    try {
        auto& d=device(handle);
        auto& t=transfers(d);
        const hipStream_t on=transfer_stream_of(d,stream);
        if (id<1 || id>=t.next) throw std::runtime_error("Straydog transfer: no such event");
        if (hipEvent_t* event=t.find(id)) check(hipStreamWaitEvent(on,*event,0));
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_event_done(void* handle,int64_t id,int block) {
    try {
        auto& d=device(handle);
        auto& t=transfers(d);
        if (id<1 || id>=t.next) throw std::runtime_error("Straydog transfer: no such event");
        if (block)
            if (hipEvent_t* event=t.find(id)) check(hipEventSynchronize(*event));
        t.reap();
        return t.find(id) ? 0 : 1;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_transfer_counts(void* handle,uint64_t* counts) {
    try {
        if (!counts) throw std::runtime_error("invalid transfer counters");
        auto& d=device(handle);
        auto& t=transfers(d);
        counts[0]=t.copies[0]; counts[1]=t.bytes[0]; counts[2]=t.copies[1]; counts[3]=t.bytes[1];
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_draft_vocabulary_info(void* handle,uint64_t vocabulary,uint64_t top,uint64_t* rows,uint64_t* extra_count,uint64_t* read_rows) {
    try {
        if (!vocabulary || top > head_top_max || !rows || !extra_count || !read_rows)
            throw std::runtime_error("invalid draft vocabulary query");
        Device& d = device(handle);
        *rows = d.draft_rows; *extra_count = d.draft_extra_count;
        *read_rows = draft_read_rows(d, size_t(vocabulary), unsigned(top));
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_head_timing_enable(void* handle,int enabled) {
    try {
        Device& d = device(handle);
        if (enabled && !std::getenv("DS41_PROFILE"))
            throw std::runtime_error("head timing requires explicit DS41_PROFILE");
        if (d.op_recording) throw std::runtime_error("head timing must be configured outside graph capture");
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        check(hipStreamIsCapturing(d.stream, &capture));
        if (capture != hipStreamCaptureStatusNone)
            throw std::runtime_error("head timing must be configured outside graph capture");
        check(d.head_timing_error);
        d.head_timing_enabled = enabled != 0;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_head_timing_read(void* handle,uint64_t* calls,double* milliseconds) {
    try {
        if (!calls || !milliseconds) throw std::runtime_error("invalid head timing output");
        Device& d = device(handle);
        check(d.head_timing_error);
        std::copy_n(d.head_timing_calls, 2, calls);
        std::copy_n(d.head_timing_ms, 6, milliseconds);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_set_head_lora(void* handle, const float* a_f32, const void* b_data, int b_f16,
                     uint64_t rank, uint64_t hidden, uint64_t vocab, uint64_t b_stride) {
    try {
        Device& d = device(handle);
        if (d.op_recording) throw std::runtime_error("head LoRA must be configured outside graph capture");
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        check(hipStreamIsCapturing(d.stream, &capture));
        if (capture != hipStreamCaptureStatusNone)
            throw std::runtime_error("head LoRA must be configured outside graph capture");
        auto drop_head_graphs = [&]() {
            bool synced = false;
            for (auto g = d.graphs.begin(); g != d.graphs.end();) {
                if (g->first.rfind("output-head", 0) == 0) {
                    if (!synced) { check(hipStreamSynchronize(d.stream)); synced = true; }
                    check(hipGraphExecDestroy(g->second.executable));
                    check(hipGraphDestroy(g->second.graph));
                    g = d.graphs.erase(g);
                } else {
                    ++g;
                }
            }
        };
        auto release_old = [&](void* old_a, void* old_b, void* old_t) {
            if (old_a || old_b || old_t) check(hipStreamSynchronize(d.stream));
            std::string first_err;
            for (void* ptr : {old_a, old_b, old_t}) {
                if (ptr && sd_release(handle, ptr) != 0 && first_err.empty()) first_err = last_error;
            }
            if (!first_err.empty()) throw std::runtime_error(first_err);
        };
        if (rank == 0) {
            drop_head_graphs();
            void* old_a = d.head_lora.a;
            void* old_b = d.head_lora.b;
            void* old_t = d.head_lora.t;
            d.head_lora = {};
            release_old(old_a, old_b, old_t);
            return 0;
        }
        if (rank > head_lora_rank_max || hidden == 0 || vocab == 0 || b_stride == 0 || b_stride > vocab ||
            (b_f16 != 0 && b_f16 != 1) || !a_f32 || !b_data)
            throw std::runtime_error("invalid Straydog head LoRA configuration");
        const size_t r = size_t(rank), h = size_t(hidden), v = size_t(vocab), bs = size_t(b_stride);
        if (r > SIZE_MAX / h || (r * h) > SIZE_MAX / sizeof(float) ||
            r > SIZE_MAX / bs || (r * bs) > SIZE_MAX / (b_f16 ? sizeof(__half) : sizeof(float)))
            throw std::runtime_error("Straydog head LoRA allocation overflow");
        const size_t a_bytes = r * h * sizeof(float);
        const size_t b_bytes = r * bs * (b_f16 ? sizeof(__half) : sizeof(float));
        const size_t t_bytes = qwen_verify_max * r * sizeof(float);
        // Allocate and upload the replacement before disturbing the active LoRA or cached graphs so
        // a validation/allocation/upload failure leaves the previously attached LoRA intact.
        void* dev_a = nullptr;
        void* dev_b = nullptr;
        void* dev_t = nullptr;
        try {
            dev_a = allocate(d, a_bytes);
            dev_b = allocate(d, b_bytes);
            dev_t = allocate(d, t_bytes);
            upload(d, dev_a, a_f32, a_bytes);
            upload(d, dev_b, b_data, b_bytes);
            check(hipStreamSynchronize(d.stream));
        } catch (...) {
            for (void* ptr : {dev_t, dev_b, dev_a}) {
                if (ptr) (void)sd_release(handle, ptr);
            }
            throw;
        }
        drop_head_graphs();
        void* old_a = d.head_lora.a;
        void* old_b = d.head_lora.b;
        void* old_t = d.head_lora.t;
        d.head_lora.a = static_cast<float*>(dev_a);
        d.head_lora.b = dev_b;
        d.head_lora.t = static_cast<float*>(dev_t);
        d.head_lora.rank = r;
        d.head_lora.hidden = h;
        d.head_lora.vocab = v;
        d.head_lora.b_stride = bs;
        d.head_lora.b_f16 = b_f16 != 0;
        release_old(old_a, old_b, old_t);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_execution_counts(void* handle,uint64_t* graphs,uint64_t* replays,uint64_t* resident) {
    try {
        if (!graphs || !replays || !resident) throw std::runtime_error("invalid execution counters");
        auto& d=device(handle); *graphs=d.graphs.size(); *replays=d.graph_replays; *resident=d.resident.size();
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}

int sd_hyperconnection(void* handle, void* const* pointers, const int* kinds,
                        uint64_t steps, int inject, const float* input, float* output) {
    try {
        if (inject != 0 && inject != 1) throw std::runtime_error("invalid HyperConnection injection flag");
        Device& d = device(handle);
        with_qwen_model(d.qwen_model, [&](auto m) {
            hyperconnection<decltype(m)>(d, pointers, kinds, size_t(steps), inject != 0, input, output);
        });
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

const char* sd_error() { return last_error.c_str(); }

int sd_device_count() {
    try { int count = 0; check(hipGetDeviceCount(&count)); return count; }
    catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_prime_qwen_prefill_gemm(int ordinal, uint64_t prompt_tokens) {
    try {
        if (prompt_tokens < 2 || prompt_tokens > 4096) throw std::runtime_error("invalid prefill GEMM batch");
        check(hipSetDevice(ordinal));
        struct Resources {
            hipStream_t stream = nullptr;
            hipblasHandle_t blas = nullptr;
            void* weights = nullptr;
            void* inputs = nullptr;
            void* outputs = nullptr;
            void* workspace = nullptr;
            ~Resources() {
                if (stream) (void)hipStreamSynchronize(stream);
                if (blas) (void)hipblasDestroy(blas);
                if (stream) (void)hipStreamDestroy(stream);
                for (void* allocation : {weights, inputs, outputs, workspace}) {
                    if (allocation) (void)hipFree(allocation);
                }
            }
        } prime;
        constexpr int rows = 320, width = 10240;
        const int tokens = int(prompt_tokens);
        check(hipStreamCreate(&prime.stream));
        check(hipMalloc(&prime.weights, size_t(rows) * width * 2));
        check(hipMalloc(&prime.inputs, size_t(tokens) * width * 2));
        check(hipMalloc(&prime.outputs, size_t(rows) * tokens * 4));
        check(hipMalloc(&prime.workspace, blas_workspace_bytes));
        check(hipMemset(prime.weights, 0, size_t(rows) * width * 2));
        check(hipMemset(prime.inputs, 0, size_t(tokens) * width * 2));
        blas_check(hipblasCreate(&prime.blas));
        blas_check(hipblasSetStream(prime.blas, prime.stream));
        blas_check(hipblasSetWorkspace(prime.blas, prime.workspace, blas_workspace_bytes));
        blas_check(hipblasSetMathMode(prime.blas, HIPBLAS_DEFAULT_MATH));
        const float alpha = 1, beta = 0;
        blas_check(hipblasGemmEx(prime.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, rows, tokens, width, &alpha,
            prime.weights, HIP_R_16F, width, prime.inputs, HIP_R_16F, width, &beta,
            prime.outputs, HIP_R_32F, rows, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        check(hipStreamSynchronize(prime.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

#if defined(_WIN32) && !defined(__HIPCC__)
// The memory free on the whole GPU, as NVML has it; false where NVML cannot say. CUDA's own figure on Windows leaves out most of what
// the desktop and other programs hold: RTX 5070 Ti, 14.68 GiB against NVML's 13.07, so `auto`'s margin came to 0.6 GiB, and at that
// WDDM moves memory in and out under a kernel: the GPU at 100% and 65 W, the desktop stalled, a start 170 s in its warm-up.
static bool nvml_free_bytes(const hipDeviceProp_t& prop, uint64_t& free_bytes) {
    struct Memory { unsigned long long total, free, used; };
    using Init = int (*)();
    using Handle = int (*)(const char*, void**);
    using Info = int (*)(void*, Memory*);
    static Handle handle = nullptr;
    static Info info = nullptr;
    static const bool ready = []() {
        const HMODULE library = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!library) return false;
        const auto init = reinterpret_cast<Init>(GetProcAddress(library, "nvmlInit_v2"));
        handle = reinterpret_cast<Handle>(GetProcAddress(library, "nvmlDeviceGetHandleByPciBusId_v2"));
        info = reinterpret_cast<Info>(GetProcAddress(library, "nvmlDeviceGetMemoryInfo"));
        return init && handle && info && init() == 0;
    }();
    if (!ready) return false;
    char address[32];
    std::snprintf(address, sizeof(address), "%08x:%02x:%02x.0", unsigned(prop.pciDomainID), unsigned(prop.pciBusID), unsigned(prop.pciDeviceID));
    void* device = nullptr;
    Memory memory{};
    if (handle(address, &device) != 0 || info(device, &memory) != 0) return false;
    free_bytes = memory.free;
    return true;
}

struct DxgiMemoryInfo {
    HRESULT status = DXGI_ERROR_UNSUPPORTED;
    const char* reason = "unavailable";
    UINT node = 0;
    DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
};

// Match CUDA's adapter and physical node before asking for this process's budget of `group`: LOCAL (VRAM) unless named, or NON_LOCAL
// (system memory the GPU reaches, where page-locked host memory is charged 1 to 1).
static DxgiMemoryInfo dxgi_memory_info(const hipDeviceProp_t& prop, DXGI_MEMORY_SEGMENT_GROUP group = DXGI_MEMORY_SEGMENT_GROUP_LOCAL) {
    DxgiMemoryInfo result;
    if (prop.tccDriver) { result.reason = "tcc"; return result; }
    const unsigned mask = prop.luidDeviceNodeMask;
    if (!mask || (mask & (mask - 1))) { result.reason = "node_mask"; return result; }
    if (std::all_of(prop.luid, prop.luid + sizeof(prop.luid), [](char byte) { return byte == 0; })) {
        result.reason = "luid_unavailable";
        return result;
    }
    while (!(mask & (1u << result.node))) ++result.node;
    using CreateFactory = HRESULT (WINAPI*)(REFIID, void**);
    static const CreateFactory create = []() {
        const HMODULE library = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return library ? reinterpret_cast<CreateFactory>(GetProcAddress(library, "CreateDXGIFactory1")) : nullptr;
    }();
    if (!create) { result.reason = "factory_unavailable"; return result; }
    IDXGIFactory1* factory = nullptr;
    result.status = create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory));
    if (FAILED(result.status)) { result.reason = "create_factory"; return result; }
    result.reason = "adapter_not_found";
    for (UINT index = 0; ; ++index) {
        IDXGIAdapter1* adapter = nullptr;
        result.status = factory->EnumAdapters1(index, &adapter);
        if (FAILED(result.status)) break;
        DXGI_ADAPTER_DESC1 description{};
        const HRESULT described = adapter->GetDesc1(&description);
        if (SUCCEEDED(described) && std::memcmp(&description.AdapterLuid, prop.luid, sizeof(LUID)) == 0) {
            IDXGIAdapter3* adapter3 = nullptr;
            result.status = adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3));
            result.reason = "adapter3";
            if (SUCCEEDED(result.status)) {
                result.status = adapter3->QueryVideoMemoryInfo(result.node, group, &result.memory);
                result.reason = SUCCEEDED(result.status) ? "ok" : "query_memory";
                adapter3->Release();
            }
            adapter->Release();
            break;
        }
        adapter->Release();
    }
    factory->Release();
    return result;
}
#endif
// A build holds code only for the GPU architectures it was compiled for. The device is current.
static void require_code_for(int ordinal) {
    hipFuncAttributes kernel{};
    const hipError_t probe = hipFuncGetAttributes(&kernel, reinterpret_cast<const void*>(&cast_half));
    #if !defined(__HIPCC__)
    // Only missing code names the architecture: a context faulted by an earlier illegal
    // access fails every call and is reported as such.
    if (probe != cudaErrorInvalidDeviceFunction && probe != cudaErrorNoKernelImageForDevice) check(probe);
    #endif
    if (probe != hipSuccess) {
        (void)hipGetLastError();
        hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop, ordinal));
        #if defined(__HIPCC__)
        const std::string arch = prop.gcnArchName;
        #else
        const std::string arch = "sm_" + std::to_string(prop.major * 10 + prop.minor);
        #endif
        throw std::runtime_error("this Straydog build has no GPU code for " + arch + "; build it for this GPU");
    }
}

int sd_device_info(int ordinal, char* name, size_t capacity, uint64_t* free_bytes, uint64_t* total_bytes) {
    try {
        if (!name || capacity < 2 || !free_bytes || !total_bytes) throw std::runtime_error("invalid info buffers");
        check(hipSetDevice(ordinal));
        require_code_for(ordinal);
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, ordinal));
        std::strncpy(name, prop.name, capacity - 1); name[capacity - 1] = 0;
        size_t available, total; check(hipMemGetInfo(&available, &total));
        *free_bytes = available; *total_bytes = total;
#if defined(_WIN32) && !defined(__HIPCC__)
        uint64_t measured = 0;
        if (nvml_free_bytes(prop, measured)) *free_bytes = std::min<uint64_t>(available, measured);
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_device_memory_diagnostic(int ordinal, int ready) {
    try {
#if defined(_WIN32) && !defined(__HIPCC__)
        check(hipSetDevice(ordinal));
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, ordinal));
        size_t raw_free = 0, raw_total = 0;
        const hipError_t runtime_status = hipMemGetInfo(&raw_free, &raw_total);
        char name[256]{};
        uint64_t reported_free = 0, reported_total = 0;
        const int reported_status = sd_device_info(ordinal, name, sizeof(name), &reported_free, &reported_total);
        const DxgiMemoryInfo dxgi = dxgi_memory_info(prop);
        char runtime_values[96], reported_values[96], dxgi_values[256];
        if (runtime_status == hipSuccess)
            std::snprintf(runtime_values, sizeof(runtime_values), "%llu,\"cuda_total_bytes\":%llu",
                          static_cast<unsigned long long>(raw_free), static_cast<unsigned long long>(raw_total));
        else std::strcpy(runtime_values, "null,\"cuda_total_bytes\":null");
        if (reported_status == 0)
            std::snprintf(reported_values, sizeof(reported_values), "%llu,\"device_info_total_bytes\":%llu",
                          static_cast<unsigned long long>(reported_free), static_cast<unsigned long long>(reported_total));
        else std::strcpy(reported_values, "null,\"device_info_total_bytes\":null");
        if (SUCCEEDED(dxgi.status))
            std::snprintf(dxgi_values, sizeof(dxgi_values), "%llu,\"dxgi_current_usage_bytes\":%llu,"
                          "\"dxgi_available_for_reservation_bytes\":%llu,\"dxgi_current_reservation_bytes\":%llu",
                          static_cast<unsigned long long>(dxgi.memory.Budget), static_cast<unsigned long long>(dxgi.memory.CurrentUsage),
                          static_cast<unsigned long long>(dxgi.memory.AvailableForReservation),
                          static_cast<unsigned long long>(dxgi.memory.CurrentReservation));
        else std::strcpy(dxgi_values, "null,\"dxgi_current_usage_bytes\":null,"
                         "\"dxgi_available_for_reservation_bytes\":null,\"dxgi_current_reservation_bytes\":null");
        LUID luid{};
        std::memcpy(&luid, prop.luid, sizeof(luid));
        std::fprintf(stderr, "Straydog VRAM: diagnostic {\"stage\":\"%s\",\"pid\":%lu,\"gpu\":%d,"
                     "\"cuda_status\":%d,\"cuda_free_bytes\":%s,\"device_info_status\":%d,"
                     "\"device_info_free_bytes\":%s,\"dxgi_status\":\"0x%08lx\",\"dxgi_reason\":\"%s\","
                     "\"dxgi_budget_bytes\":%s,\"luid\":\"%08lx%08lx\",\"node_mask\":%u,\"node\":%u}\n",
                     ready ? "ready" : "startup", GetCurrentProcessId(), ordinal, int(runtime_status), runtime_values,
                     reported_status, reported_values, static_cast<unsigned long>(dxgi.status), dxgi.reason, dxgi_values,
                     static_cast<unsigned long>(luid.HighPart), static_cast<unsigned long>(luid.LowPart),
                     prop.luidDeviceNodeMask, dxgi.node);
#else
        (void)ordinal; (void)ready;
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_device_headroom(int ordinal, int64_t* bytes, int* process_budget) {
    try {
        if (!bytes || !process_budget) throw std::runtime_error("invalid memory headroom buffers");
        char name[256]{};
        uint64_t free = 0, total = 0;
        if (sd_device_info(ordinal, name, sizeof(name), &free, &total) < 0) return -1;
        const uint64_t most = uint64_t(std::numeric_limits<int64_t>::max());
        *bytes = int64_t(std::min(free, most));
        *process_budget = 0;
#if defined(_WIN32) && !defined(__HIPCC__)
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, ordinal));
        const DxgiMemoryInfo dxgi = dxgi_memory_info(prop);
        if (SUCCEEDED(dxgi.status)) {
            const uint64_t budget = dxgi.memory.Budget, used = dxgi.memory.CurrentUsage;
            const int64_t headroom = budget >= used ? int64_t(std::min(budget - used, most))
                                                    : -int64_t(std::min(used - budget, most));
            *bytes = std::min(*bytes, headroom);
            *process_budget = 1;
        }
#endif
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// The system memory the GPU reaches, as Windows gives it to this process (DXGI's NON_LOCAL segment group): what the process's page-locked
// host memory takes of it now, the budget and what may be reserved. 1 where Windows says, 0 where there is no such figure (another system,
// a TCC driver, HIP), -1 on an error.
int sd_host_visible(int ordinal, uint64_t* usage, uint64_t* budget, uint64_t* reservable) {
    try {
        if (!usage || !budget || !reservable) throw std::runtime_error("invalid host visible memory buffers");
        *usage = 0; *budget = 0; *reservable = 0;
#if defined(_WIN32) && !defined(__HIPCC__)
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, ordinal));
        const DxgiMemoryInfo dxgi = dxgi_memory_info(prop, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
        if (FAILED(dxgi.status)) return 0;
        *usage = dxgi.memory.CurrentUsage; *budget = dxgi.memory.Budget; *reservable = dxgi.memory.AvailableForReservation;
        return 1;
#else
        (void)ordinal;
        return 0;
#endif
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_host_register_read_only_supported(int ordinal) {
    try {
#if defined(__HIPCC__)
        (void)ordinal;
        throw std::runtime_error("read-only host registration support query requires CUDA");
#else
        int supported=0;
        check(cudaDeviceGetAttribute(&supported,cudaDevAttrHostRegisterReadOnlySupported,ordinal));
        return supported!=0;
#endif
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}

int sd_device_pci(int ordinal, int* domain, int* bus, int* device) {
    try {
        if (!domain || !bus || !device) throw std::runtime_error("invalid PCI buffers");
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, ordinal));
        *domain = prop.pciDomainID; *bus = prop.pciBusID; *device = prop.pciDeviceID;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

void* sd_create(int ordinal, uint64_t budget) {
    try {
        auto value = std::make_unique<Device>(ordinal);
        check(hipSetDevice(ordinal));
        require_code_for(ordinal);
        size_t grid_bytes[6]{};
        const uint8_t* grids[6];
        const int grid_kinds[6] = {16, 17, 22, 18, 21, 29};
        for (size_t i = 0; i < 6; ++i) grids[i] = sd_iq_grid(grid_kinds[i], &grid_bytes[i]);
        if (grids[0]) {
            check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid2xxs), grids[0], grid_bytes[0]));
            check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid2xs), grids[1], grid_bytes[1]));
            check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid2s), grids[2], grid_bytes[2]));
            check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid3xxs), grids[3], grid_bytes[3]));
            check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid3s), grids[4], grid_bytes[4]));
            check(hipMemcpyToSymbol(HIP_SYMBOL(iq_grid1s), grids[5], grid_bytes[5]));
            iq_grids_upload_gemv_a(grids, grid_bytes);
            iq_grids_upload_gemv_b(grids, grid_bytes);
            iq_grids_upload_moe(grids, grid_bytes);
            iq_uploaded = true;
        }
        {
            hipDeviceProp_t units{}; check(hipGetDeviceProperties(&units, ordinal));
            value->compute_units = unsigned(units.multiProcessorCount);
            value->l2_bytes = size_t(units.l2CacheSize);
        }
        #if defined(__HIPCC__)
        hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop,ordinal));
        value->rdna4=std::strncmp(prop.gcnArchName,"gfx120",6)==0;
        // (in WGP mode, HIP's default on RDNA, multiProcessorCount counts workgroup processors: two CUs each)
        if (value->rdna4) value->compute_units *= 2;
        value->expert_prefill=value->rdna4;
        value->graph_capture=value->rdna4;
        if (value->rdna4) {
            int wall_clock_khz=0;
            check(hipDeviceGetAttribute(&wall_clock_khz,hipDeviceAttributeWallClockRate,ordinal));
            if (wall_clock_khz<=0) throw std::runtime_error("invalid HIP wall clock rate");
            // KFD compute queues have no kernel run-time limit.
            value->await_timeout=uint64_t(wall_clock_khz)*1000*10;   // wall_clock64 ticks in ten seconds
            value->hybrid_prelaunch=true;
        }
        #else
        hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop,ordinal));
        value->expert_prefill=prop.major>=7;
        value->mma_f16=prop.major>=8;
        // (the routed experts of a prompt batch on INT8 operands: STRAYDOG_PROMPT_Q8=0 keeps them FP16)
        { const char* q8=std::getenv("STRAYDOG_PROMPT_Q8"); value->prompt_q8=prop.major>=8 && !(q8 && q8[0]=='0' && !q8[1]); }
        value->graph_capture=true;
        value->hybrid_prelaunch=prop.major>=7;   // __nanosleep
        // (CUDA 13 no longer says whether kernels have a run-time limit: the shorter wait is the safe one)
        #if CUDART_VERSION >= 13000
        value->await_watchdog=true;
        #else
        value->await_watchdog=prop.kernelExecTimeoutEnabled!=0;
        #endif
        value->await_timeout=value->await_watchdog ? 1000000000ull : 10000000000ull;   // %globaltimer: ns
        #endif
        size_t available, total; check(hipMemGetInfo(&available, &total));
        if (budget >= 256 * 1024 * 1024) {
            value->batch_capacity = max_batch;
            value->input_capacity = max_batch * max_cols;
            value->output_capacity = max_rows * 32;
            if (budget>=2ull*1024*1024*1024) {
                value->input_capacity*=4;
                value->output_capacity*=2;
            }
        }
        const size_t workspace_bytes = (value->input_capacity + value->output_capacity) * 4
                                     + value->batch_capacity * sizeof(GemvItem);
        if (budget < workspace_bytes + 256 || budget > available || budget > SIZE_MAX)
            throw std::runtime_error("Straydog VRAM budget is unavailable");
        value->budget = size_t(budget);
        check(hipStreamCreate(&value->stream));
        // The peer's owner waits on this device's help: it runs ahead of the device's own work.
        int least = 0, greatest = 0;
        check(hipDeviceGetStreamPriorityRange(&least, &greatest));
        check(hipStreamCreateWithPriority(&value->helper_stream, hipStreamDefault, greatest));
        check(hipHostMalloc(reinterpret_cast<void**>(&value->io), io_arena_bytes, hipHostMallocDefault));
        for (auto& event : value->io_halves) check(hipEventCreateWithFlags(&event, hipEventDisableTiming));
        check(hipEventCreateWithFlags(&value->handoff, hipEventDisableTiming));
        check(hipMalloc(reinterpret_cast<void**>(&value->input), value->input_capacity * 4));
        check(hipMalloc(reinterpret_cast<void**>(&value->output), value->output_capacity * 4));
        check(hipMalloc(reinterpret_cast<void**>(&value->matrices), value->batch_capacity * sizeof(GemvItem)));
        check(hipMalloc(reinterpret_cast<void**>(&value->flags), 256));
        check(hipMemset(value->flags, 0, 256));   // (hybrid_clock sums and the hybrid wait failure latch start at zero)
        value->used = workspace_bytes + 256;
        if (budget >= 256 * 1024 * 1024) {
            check(hipMalloc(reinterpret_cast<void**>(&value->qsa_hist), qsa_two_bytes));
            value->used += qsa_two_bytes;
        }
        if (budget >= 256 * 1024 * 1024) {
            check(hipMalloc(reinterpret_cast<void**>(&value->expanded), gemm_elements * 4));
            value->expanded_bytes = gemm_elements * 4;
            check(hipMalloc(reinterpret_cast<void**>(&value->half_input), value->input_capacity * 2));
            check(hipMalloc(&value->blas_workspace, blas_workspace_bytes));
            check(hipMalloc(reinterpret_cast<void**>(&value->attention_scores), attention_score_bytes));
            value->used += gemm_elements * 4 + blas_workspace_bytes + value->input_capacity * 2 + attention_score_bytes;
            blas_check(hipblasCreate(&value->blas));
            value->blas_f32 = create_f32_blas();
            // Both handles run on the device's stream, so they share its workspace.
            for (hipblasHandle_t handle : {value->blas, value->blas_f32}) {
                blas_check(hipblasSetStream(handle, value->stream));
                blas_check(hipblasSetWorkspace(handle, value->blas_workspace, blas_workspace_bytes));
                blas_check(hipblasSetMathMode(handle, HIPBLAS_DEFAULT_MATH));
            }
        }
        // Pre-allocate route_counter and q8_stage outside stream capture so multi-GPU sd_graph_begin
        // never invokes hipMalloc while a sibling GPU stream is already capturing.
        if (budget_available(*value) >= 4 + allocation_tail) {
            value->route_counter = static_cast<unsigned*>(allocate(*value, 4));
            check(hipMemsetAsync(value->route_counter, 0, 4, value->stream));
        }
        constexpr size_t q8_stage_cap = size_t(4) << 20; // 4 MiB: holds up to 64 x 16384 Q8 vectors or 576 MoE routes
        if (budget_available(*value) >= q8_stage_cap + allocation_tail) {
            value->q8_stage = static_cast<uint32_t*>(allocate(*value, q8_stage_cap));
            value->q8_stage_bytes = q8_stage_cap;
        }
#if defined(__HIPCC__)
        constexpr size_t moe_wl_cap = 4096;
        if (budget_available(*value) >= moe_wl_cap + allocation_tail) {
            value->moe_decode_worklist = static_cast<MoeDecodeWorklist*>(allocate(*value, moe_wl_cap));
            check(hipMemsetAsync(value->moe_decode_worklist, 0, moe_wl_cap, value->stream));
        }
#endif
        constexpr size_t q4k_tile_done_cap = 8192; // 32 KiB: self-resetting split-K completion counters (up to 131,072 rows)
        if (budget_available(*value) >= q4k_tile_done_cap * sizeof(uint32_t) + allocation_tail) {
            value->q4k_tile_done = static_cast<uint32_t*>(allocate(*value, q4k_tile_done_cap * sizeof(uint32_t)));
            check(hipMemsetAsync(value->q4k_tile_done, 0, q4k_tile_done_cap * sizeof(uint32_t), value->stream));
            value->q4k_tile_done_count = q4k_tile_done_cap;
        }
        return value.release();
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

void sd_destroy(void* handle) { delete static_cast<Device*>(handle); }

// A budget raised while serving: GPU memory that other programs freed since the start, under `auto`. The expert slots take it when
// they are placed again (sd_expert_slots_release, sd_expert_slots_restore). Never below what is allocated.
int sd_set_budget(void* handle, uint64_t budget) {
    try {
        auto& value = device(handle);
        if (budget < checked_sum({uint64_t(value.used),uint64_t(value.retained_reserve)}) || budget > SIZE_MAX) throw std::runtime_error("invalid Straydog VRAM budget");
        value.budget = size_t(budget);
        value.slots.restore_cap_live=false;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_memory(void* handle, uint64_t* used, uint64_t* budget) {
    try {
        auto& value = device(handle);
        if (!used || !budget) throw std::runtime_error("invalid memory counters");
        *used = value.used; *budget = value.budget;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_memory_effective(void* handle,uint64_t* used,uint64_t* budget) {
    try {
        const auto& d=device(handle);
        if (!used || !budget) throw std::runtime_error("invalid effective memory counters");
        *used=checked_sum({uint64_t(d.used),uint64_t(d.retained_reserve)}); *budget=d.budget;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}
int sd_device_free_bytes(void* handle, uint64_t* free_bytes, uint64_t* total_bytes) {
    try {
        const auto& d = device(handle);
        if (!free_bytes || !total_bytes) throw std::runtime_error("invalid device free memory counters");
        size_t free_b = 0, total_b = 0;
#if defined(_WIN32) && !defined(__HIPCC__)
        hipDeviceProp_t prop{};
        on_device(d.ordinal, [&]() {
            check(hipGetDeviceProperties(&prop, d.ordinal));
            check(hipMemGetInfo(&free_b, &total_b));
        });
        uint64_t avail = uint64_t(free_b);
        uint64_t measured = 0;
        if (nvml_free_bytes(prop, measured)) avail = std::min<uint64_t>(avail, measured);
        const DxgiMemoryInfo dxgi = dxgi_memory_info(prop);
        if (SUCCEEDED(dxgi.status)) {
            const uint64_t dxgi_free = dxgi.memory.Budget > dxgi.memory.CurrentUsage
                ? (dxgi.memory.Budget - dxgi.memory.CurrentUsage) : 0;
            avail = std::min<uint64_t>(avail, dxgi_free);
        }
        *free_bytes = avail;
#else
        on_device(d.ordinal, [&]() { check(hipMemGetInfo(&free_b, &total_b)); });
        *free_bytes = uint64_t(free_b);
#endif
        *total_bytes = uint64_t(total_b);
        return 0;
    } catch (const std::exception& error) { last_error = error.what(); return -1; }
}

void* sd_upload(void* handle, const void* data, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (!data) throw std::runtime_error("invalid Straydog upload");
        void* pointer = allocate(value, bytes);
        upload(value, pointer, data, size_t(bytes));
        check(hipStreamSynchronize(value.stream));
        value.uploaded.emplace(static_cast<const uint8_t*>(pointer), size_t(bytes));
        return pointer;
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

int sd_expansions_at(void* handle, void* pointer, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (value.expansions) throw std::runtime_error("Straydog expansions are kept already");
        if (!pointer || !bytes) throw std::runtime_error("invalid Straydog expansion ring");
        op_span(value, pointer, size_t(bytes), "the expansion ring");
        value.expansions = static_cast<uint8_t*>(pointer);
        value.expansions_bytes = size_t(bytes);
        value.expansions_at = 0;
        value.expansions_pin = false;
        value.expanded_weights.clear();
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_expansions_forget(void* handle) {
    try {
        auto& value = device(handle);
        value.expanded_weights.clear();
        value.expansions_at = 0;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_expansions_pause(void* handle, int paused) {
    try {
        auto& value = device(handle);
        value.expansions_paused = paused != 0;
        if (value.expansions_paused) {
            value.expanded_weights.clear();
            value.expansions_at = 0;
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_expansions(void* handle, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (value.expansions) throw std::runtime_error("Straydog expansions are kept already");
        if (bytes) value.expansions = static_cast<uint8_t*>(allocate(value, bytes));
        value.expansions_bytes = size_t(bytes);
        value.expansions_at = 0;
        value.expansions_pin = true;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

void* sd_allocate(void* handle, uint64_t bytes) {
    try { return allocate(device(handle), bytes); }
    catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

int sd_label_allocation(void* handle, void* pointer, const char* label) {
    try { (void)device(handle); vram_tag(pointer, label); return 0; }
    catch (const std::exception& e) { last_error = e.what(); return -1; }
}

uint64_t sd_memory_items(void* handle, char* out, uint64_t capacity) {
    try {
        auto& d = device(handle);
        std::map<std::string, std::pair<unsigned long long, unsigned long long>> items;
        unsigned long long traced = 0, rounded = 0;
#if !defined(__HIPCC__)
        {
            std::lock_guard<std::mutex> lock(sd_traced_mutex);
            for (const auto& entry : sd_traced) {
                if (entry.second.device != d.ordinal) continue;
                auto& item = items[entry.second.what];
                item.first += entry.second.bytes;
                item.second += 1;
                traced += entry.second.bytes;
                // (what the allocations would take in whole 2 MiB pages: compared with DXGI's usage, how much the driver's rounding adds)
                const unsigned long long page = 2ull << 20;
                rounded += (entry.second.bytes + page - 1) / page * page;
            }
        }
#endif
        unsigned long long budgeted = 0;
        for (const auto& entry : d.allocations) budgeted += entry.second + allocation_tail;
        size_t free_bytes = 0, total_bytes = 0;
        check(hipSetDevice(d.ordinal));
        check(hipMemGetInfo(&free_bytes, &total_bytes));
        std::string text;
        char line[256];
        for (const auto& [what, item] : items) {
            std::snprintf(line, sizeof line, "\t%llu\t%llu\n", item.first, item.second);
            text += what;
            text += line;
        }
        std::snprintf(line, sizeof line, "#used\t%llu\n#budget\t%llu\n#retained_reserve\t%llu\n#allocate_tracked\t%llu\n#traced\t%llu\n"
                      "#device_free\t%llu\n#device_total\t%llu\n#traced_in_2mib_pages\t%llu\n",
                      static_cast<unsigned long long>(d.used), static_cast<unsigned long long>(d.budget),
                      static_cast<unsigned long long>(d.retained_reserve), budgeted, traced,
                      static_cast<unsigned long long>(free_bytes), static_cast<unsigned long long>(total_bytes), rounded);
        text += line;
#if defined(_WIN32) && !defined(__HIPCC__)
        // (what Windows gives this process of the GPU's own memory: DXGI's LOCAL segment group, whose budget the worker's VRAM budget follows)
        {
            hipDeviceProp_t prop{};
            check(hipGetDeviceProperties(&prop, d.ordinal));
            const DxgiMemoryInfo dxgi = dxgi_memory_info(prop);
            if (SUCCEEDED(dxgi.status)) {
                std::snprintf(line, sizeof line, "#dxgi_budget\t%llu\n#dxgi_usage\t%llu\n#dxgi_reservable\t%llu\n#dxgi_reserved\t%llu\n",
                              static_cast<unsigned long long>(dxgi.memory.Budget), static_cast<unsigned long long>(dxgi.memory.CurrentUsage),
                              static_cast<unsigned long long>(dxgi.memory.AvailableForReservation),
                              static_cast<unsigned long long>(dxgi.memory.CurrentReservation));
                text += line;
            }
        }
#endif
        if (out && capacity) std::memcpy(out, text.data(), std::min<size_t>(size_t(capacity), text.size()));
        return text.size();
    } catch (const std::exception& e) { last_error = e.what(); return 0; }
}

int sd_write(void* handle, void* pointer, const void* data, uint64_t bytes) {
    try {
        auto& value = device(handle);
        auto found = value.allocations.find(pointer);
        if (!data || found == value.allocations.end() || found->second != bytes)
            throw std::runtime_error("invalid Straydog write");
        written(value, pointer);
        upload(value, pointer, data, size_t(bytes));
        check(hipStreamSynchronize(value.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

void* sd_filler_create(void* handle) {
    try {
        auto filler = std::make_unique<Filler>();
        filler->device = &device(handle);
        check(hipSetDevice(filler->device->ordinal));
        check(hipEventCreateWithFlags(&filler->done, hipEventDisableTiming | hipEventBlockingSync));
        return filler.release();
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

void sd_filler_destroy(void* filler) { delete static_cast<Filler*>(filler); }

int sd_fill(void* filler, void* pointer, uint64_t offset, const void* host, uint64_t bytes) {
    try {
        if (!filler) throw std::runtime_error("invalid Straydog fill");
        auto& copier = *static_cast<Filler*>(filler);
        const auto& value = *copier.device;
        // Lookups only: fills run while nothing else changes the device's allocations.
        auto found = value.allocations.find(pointer);
        if (!host || !bytes || found == value.allocations.end() || offset > found->second ||
            bytes > found->second - offset)
            throw std::runtime_error("invalid Straydog fill");
        check(hipSetDevice(value.ordinal));
        check(hipMemcpyAsync(static_cast<uint8_t*>(pointer) + offset, host, size_t(bytes), hipMemcpyHostToDevice,
                             value.stream));
        check(hipEventRecord(copier.done, value.stream));
        check(hipEventSynchronize(copier.done));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_fill_rows(void* filler, void* pointer, uint64_t offset, uint64_t pitch, const void* host, uint64_t host_pitch, uint64_t width,
                 uint64_t height) {
    try {
        if (!filler) throw std::runtime_error("invalid Straydog fill");
        auto& copier = *static_cast<Filler*>(filler);
        const auto& value = *copier.device;
        auto found = value.allocations.find(pointer);
        if (!host || !width || !height || width > pitch || width > host_pitch || found == value.allocations.end() ||
            offset > found->second || (height - 1) * pitch + width > found->second - offset)
            throw std::runtime_error("invalid Straydog fill");
        check(hipSetDevice(value.ordinal));
        check(hipMemcpy2DAsync(static_cast<uint8_t*>(pointer) + offset, size_t(pitch), host, size_t(host_pitch), size_t(width),
                               size_t(height), hipMemcpyHostToDevice, value.stream));
        check(hipEventRecord(copier.done, value.stream));
        check(hipEventSynchronize(copier.done));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_mark_uploaded(void* handle, const void* pointer) {
    try {
        auto& value = device(handle);
        if (!pointer) throw std::runtime_error("invalid Straydog mark_uploaded");
        auto found = value.allocations.find(const_cast<void*>(pointer));
        if (found == value.allocations.end()) throw std::runtime_error("unknown Straydog allocation");
        value.uploaded[static_cast<const uint8_t*>(pointer)] = found->second;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// The device bytes sd_release would give back for `pointer` (its size and the allocation tail), without releasing it.
int sd_allocation_bytes(void* handle, const void* pointer, uint64_t* bytes) {
    try {
        auto& value = device(handle);
        if (!bytes) throw std::runtime_error("invalid allocation bytes");
        auto found = value.allocations.find(const_cast<void*>(pointer));
        if (found == value.allocations.end()) throw std::runtime_error("unknown Straydog allocation");
        *bytes = uint64_t(found->second + allocation_tail);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_release(void* handle, void* pointer) {
    try {
        auto& value = device(handle);
        auto found = value.allocations.find(pointer);
        if (found == value.allocations.end()) throw std::runtime_error("unknown Straydog allocation");
        if (pointer == value.layer_prefill_storage) throw std::runtime_error("cannot release an active layer prefill bank");
        if (pointer == value.expansions) throw std::runtime_error("cannot release active Straydog expansions");
        if (pointer == value.head_lora.a || pointer == value.head_lora.b || pointer == value.head_lora.t)
            throw std::runtime_error("cannot release an active Straydog head LoRA buffer");
        for (const auto& entry : value.resident) {
            const auto& plan=*entry.second;
            if (plan.table==pointer || plan.workspace==pointer ||
                std::find(plan.dependencies.begin(),plan.dependencies.end(),pointer)!=plan.dependencies.end())
                throw std::runtime_error("cannot release a resident Straydog dependency");
        }
        for (const auto& entry : value.decoder) {
            const auto& dependencies=entry.second.dependencies;
            if (std::find(dependencies.begin(),dependencies.end(),pointer)!=dependencies.end())
                throw std::runtime_error("cannot release a Straydog decoder dependency");
            for (const auto& st : entry.second.slot_states) {
                if (st.states[0]==pointer || st.states[1]==pointer || st.states[2]==pointer || st.snapshot==pointer)
                    throw std::runtime_error("cannot release a Straydog decoder slot state");
            }
        }
        for (const auto& ps : value.ple_slots) {
            if (ps.history==pointer || ps.snapshot==pointer)
                throw std::runtime_error("cannot release a Straydog PLE slot state");
        }
        for (const auto& ds : value.dflash2_slots) {
            if (ds.k_ring==pointer || ds.v_ring==pointer)
                throw std::runtime_error("cannot release a Straydog DFlash2 slot ring");
        }
        written(value, pointer);
        if (value.kv_prefetching && (pointer == value.kv_stage || pointer == value.kv_stage_owner)) {
            check(hipStreamSynchronize(value.kv_stream));
            value.kv_prefetching = false;
        }
        bool synced_for_graph = false;
        for (auto graph=value.graphs.begin();graph!=value.graphs.end();) {
            const auto& dependencies=graph->second.dependencies;
            if (std::find(dependencies.begin(),dependencies.end(),pointer)!=dependencies.end()) {
                if (!synced_for_graph) {
                    check(hipStreamSynchronize(value.stream));
                    synced_for_graph = true;
                }
                check(hipGraphExecDestroy(graph->second.executable));
                check(hipGraphDestroy(graph->second.graph));
                graph=value.graphs.erase(graph);
            } else ++graph;
        }
        for (const auto& entry : value.e2_graphs) {
            const auto& dependencies = entry.second.dependencies;
            if (std::find(dependencies.begin(), dependencies.end(), pointer) != dependencies.end()) {
                clear_e2_graphs(value);
                value.e2_static_dirty = true;
                break;
            }
        }
        if (value.kv_stage_owner == pointer) { value.kv_stage_owner = nullptr; value.kv_stage_valid = 0; }
        value.kv_mirrors.erase(pointer);
        if (value.kv_stage == pointer) {
            kv_clear_graphs(value);
            value.kv_stage = nullptr; value.kv_stage_floats = 0;
            value.kv_stage_owner = nullptr; value.kv_stage_valid = 0;
            value.kv_mirrors.clear(); value.kv_mirror_rows = 0;
        }
        const auto host = value.host_states.find(pointer);
        if (host != value.host_states.end()) {
            check(hipHostFree(host->second)); value.host_states.erase(host);
        } else {
            retained_tracked_free(value,pointer,found->second+allocation_tail);
        }
        value.expert_layouts.erase(static_cast<const uint8_t*>(pointer));
        value.q4k_soa.erase(static_cast<const uint8_t*>(pointer));
        value.q8_soa.erase(static_cast<const uint8_t*>(pointer));
        value.f16_soa.erase(static_cast<const uint8_t*>(pointer));
        value.f16_promoted.erase(static_cast<const uint8_t*>(pointer));
        value.q8_no_repack.erase(static_cast<const uint8_t*>(pointer));
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(pointer);
        const uintptr_t prepacked_addr = reinterpret_cast<uintptr_t>(value.q4k_prepacked_input);
        if (value.q4k_prepacked_input && prepacked_addr >= base_addr && prepacked_addr - base_addr < found->second) {
            value.q4k_prepacked_input = nullptr;
            value.q4k_prepacked_cols = 0;
        }
        value.allocations.erase(found);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Zeroed sequence state in mapped, page-locked host memory that the kernels read and write
// over the bus (the long-context K/V that does not fit the VRAM budget). It is owned like a
// device allocation but not counted in the VRAM budget.
// Page-lock and zero host states of these sizes on a thread of their own; sd_host_state then
// takes them (in any order) once the thread is done.
int sd_host_states_prefetch(void* handle, const uint64_t* sizes, uint64_t count) {
    try {
        auto& value = device(handle);
        if (!sizes || value.host_prefetch.joinable() || !value.host_ready.empty())
            throw std::runtime_error("invalid Straydog host state prefetch");
        std::vector<size_t> wanted(sizes, sizes + count);
        const int ordinal = value.ordinal;
        value.host_prefetch_error.clear();
        value.host_prefetch = std::thread([&value, wanted, ordinal]() {
            try {
                check(hipSetDevice(ordinal));
                for (size_t bytes : wanted) {
                    void* host = nullptr;
                    check(hipHostMalloc(&host, bytes + allocation_tail, hipHostMallocMapped));
                    value.host_ready.emplace_back(bytes, host);
                    std::memset(host, 0, bytes + allocation_tail);
                }
            } catch (const std::exception& e) { value.host_prefetch_error = e.what(); }
        });
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Page-lock the row stagings of batches of `floats` floats (two buffers for each of the MTP layer's, the first layer's and the PLE layer's rows) on a
// thread of their own, for the first stage_rows to take: a read of wide batches would otherwise pin them in its first batch (0.2-0.5 s, 8192 rows). Where a
// buffer is refused, none is kept, and the stagings grow when a batch asks, as they do without this.
int sd_row_staging_prefetch(void* handle, uint64_t floats) {
    try {
        auto& value = device(handle);
        if (!floats || value.staging_prefetch.joinable() || value.staging_ready_floats)
            throw std::runtime_error("invalid Straydog row staging prefetch");
        const int ordinal = value.ordinal;
        value.staging_prefetch = std::thread([&value, floats, ordinal]() {
            float* ready[3][2] = {};
            bool pinned = hipSetDevice(ordinal) == hipSuccess;
            for (auto& pair : ready)
                for (float*& host : pair)
                    pinned = pinned && host_allocate(reinterpret_cast<void**>(&host), size_t(floats) * 4, hipHostMallocDefault) == hipSuccess;
            if (!pinned) {
                (void)hipGetLastError();
                for (auto& pair : ready) for (float* host : pair) if (host) cleanup(hipHostFree(host));
                return;
            }
            std::memcpy(value.staging_ready, ready, sizeof(ready));
            value.staging_ready_floats = size_t(floats);
        });
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

void* sd_host_state(void* handle, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (!bytes) throw std::runtime_error("invalid Straydog host state");
        if (value.host_prefetch.joinable()) value.host_prefetch.join();
        if (!value.host_prefetch_error.empty()) {
            const std::string error = value.host_prefetch_error;
            value.host_prefetch_error.clear();
            throw std::runtime_error(error);
        }
        void* host = nullptr;
        auto prefetched = std::find_if(value.host_ready.begin(), value.host_ready.end(),
                                       [&](const auto& ready) { return ready.first == size_t(bytes); });
        const bool zeroed = prefetched != value.host_ready.end();   // the prefetch zeroed it
        if (zeroed) { host = prefetched->second; value.host_ready.erase(prefetched); }
        else check(hipHostMalloc(&host, size_t(bytes) + allocation_tail, hipHostMallocMapped));
        void* pointer = nullptr;
        try {
            if (!zeroed) std::memset(host, 0, size_t(bytes) + allocation_tail);
            check(hipHostGetDevicePointer(&pointer, host, 0));
            value.host_states.emplace(pointer, host);
            try { value.allocations.emplace(pointer, size_t(bytes)); }
            catch (...) { value.host_states.erase(pointer); throw; }
        } catch (...) { cleanup(hipHostFree(host)); throw; }
        return pointer;
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

// A page-locked host buffer for one conversation checkpoint, freed with the device.
void* sd_checkpoint_buffer(void* handle, uint64_t bytes) {
    try {
        auto& value = device(handle);
        if (!bytes) throw std::runtime_error("invalid Straydog checkpoint buffer");
        void* host = nullptr;
        check(hipHostMalloc(&host, size_t(bytes), hipHostMallocDefault));
        try { value.checkpoints.emplace(host, size_t(bytes)); }
        catch (...) { cleanup(hipHostFree(host)); throw; }
        return host;
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

// Copy `count` whole device state allocations into (save) or out of a checkpoint buffer, packed
// in order, with one stream synchronization. Restored states invalidate their K/V mirrors.
// The next prompt batch also leaves, after its row `row` (0 < row), the recurrent states `states` (a checkpoint's, in its order) in the
// checkpoint buffer `buffer`, where sd_checkpoint_copy would put them after a batch that ended at that row (Device::capture); a row of 0
// takes it back. The copies are queued on the stream: what reads the buffer on the host waits for the stream first.
int sd_capture_at(void* handle, uint64_t row, void* const* states, uint64_t count, void* buffer) {
    try {
        auto& value = device(handle);
        if (!row) {
            value.capture = Device::Capture{};
            return 0;
        }
        const auto found = value.checkpoints.find(buffer);
        if (found == value.checkpoints.end() || !states || !count || count > 4096)
            throw std::runtime_error("invalid Straydog capture");
        Device::Capture capture{size_t(row), static_cast<uint8_t*>(buffer), {}};
#if !defined(__HIPCC__)
        void* view = nullptr;
        if (hipHostGetDevicePointer(&view, buffer, 0) == hipSuccess) capture.view = static_cast<uint8_t*>(view);
        else (void)hipGetLastError();   // (clear the failed lookup: the states go by copies)
#endif
        size_t total = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const auto state = value.allocations.find(states[i]);
            if (state == value.allocations.end() || value.host_states.count(states[i]) || state->second > found->second - total)
                throw std::runtime_error("invalid Straydog capture state");
            capture.offsets.emplace(states[i], total);
            total += state->second;
        }
        value.capture = std::move(capture);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// A layer-order pass's capture (sd_capture_at with a row no batch reaches): `states` (a layer's recurrent states, after its chunk that
// ended at the captured position) into the capture's buffer now, behind that chunk on the stream; a state it does not take is passed by.
int sd_capture_states_now(void* handle, void* const* states, uint64_t count) {
    try {
        auto& d = device(handle);
        if (!d.capture.buffer) return 0;
        if (count && !states) throw std::runtime_error("invalid Straydog capture states");
        for (uint64_t i = 0; i < count; ++i) capture_state(d, states[i]);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// A layer-order pass's capture into a specific checkpoint buffer `buffer` (using the state layout set by sd_capture_at):
// copies `states` into `buffer` behind the chunk on the stream and returns the count of states copied (negative on error).
int sd_capture_states_into(void* handle, void* buffer, void* const* states, uint64_t count) {
    try {
        auto& d = device(handle);
        if (!d.capture.buffer) return 0;
        if (count && !states) throw std::runtime_error("invalid Straydog capture states");
        const auto found = d.checkpoints.find(buffer);
        const auto base = d.checkpoints.find(d.capture.buffer);
        if (found == d.checkpoints.end() || base == d.checkpoints.end() || found->second < base->second)
            throw std::runtime_error("invalid Straydog capture buffer");
        uint8_t* view = nullptr;
        if (buffer == d.capture.buffer) {
            view = d.capture.view;
        } else {
#if !defined(__HIPCC__)
            void* mapped = nullptr;
            if (hipHostGetDevicePointer(&mapped, buffer, 0) == hipSuccess) view = static_cast<uint8_t*>(mapped);
            else (void)hipGetLastError();
#endif
        }
        size_t copied = 0;
        for (uint64_t i = 0; i < count; ++i)
            capture_state_into(d, static_cast<uint8_t*>(buffer), view, states[i], &copied);
        return int(copied);
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// The states the capture set by sd_capture_at has copied so far: all of them once a batch's row loops passed its row (a batch read
// another way, as passes, copies none, and its capture is not to be taken).
uint64_t sd_capture_done(void* handle) {
    try { return device(handle).capture.done; } catch (...) { return 0; }
}
// Checkpoint buffer `to` holds what `from` holds: a host copy once the stream (its copies into `from` among them) is done.
int sd_checkpoint_clone(void* handle, void* from, void* to) {
    try {
        auto& value = device(handle);
        const auto source = value.checkpoints.find(from), target = value.checkpoints.find(to);
        if (source == value.checkpoints.end() || target == value.checkpoints.end() || source->second != target->second || from == to)
            throw std::runtime_error("invalid Straydog checkpoint clone");
        check(hipStreamSynchronize(value.stream));
        std::memcpy(to, from, source->second);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_checkpoint_copy(void* handle, int save, void* const* states, uint64_t count, void* buffer) {
    try {
        auto& value = device(handle);
        const auto found = value.checkpoints.find(buffer);
        if (found == value.checkpoints.end() || !states || !count || count > 4096)
            throw std::runtime_error("invalid Straydog checkpoint copy");
        size_t total = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const auto state = value.allocations.find(states[i]);
            if (state == value.allocations.end() || value.host_states.count(states[i]) ||
                state->second > found->second - total)
                throw std::runtime_error("invalid Straydog checkpoint state");
            total += state->second;
        }
        auto* host = static_cast<uint8_t*>(buffer);
        for (uint64_t i = 0; i < count; ++i) {
            const size_t bytes = value.allocations.find(states[i])->second;
            if (save) {
                check(hipMemcpyAsync(host, states[i], bytes, hipMemcpyDeviceToHost, value.stream));
            } else {
                kv_invalidate_write(value, states[i], 0);
                check(hipMemcpyAsync(states[i], host, bytes, hipMemcpyHostToDevice, value.stream));
            }
            host += bytes;
        }
        check(hipStreamSynchronize(value.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Part of a sequence state to (save) or from host memory: `height` runs of `width` floats,
// `pitch` floats apart, from float `offset` (a K/V state's positions are one run, an indexer's
// pooled blocks one run per column). A restore truncates the K/V mirrors and stage at the first
// position it rewrites (`first`).
int sd_state_copy(void* handle, void* state, uint64_t offset, uint64_t pitch, uint64_t width, uint64_t height,
                  float* host, uint64_t first, int save) {
    try {
        auto& value = device(handle);
        const auto found = value.allocations.find(state);
        if (found == value.allocations.end() || !host || !width || !height || pitch < width)
            throw std::runtime_error("invalid Straydog state copy");
        const uint64_t floats = found->second / 4;
        if (offset > floats || height - 1 > (floats - offset) / pitch || width > floats - offset - (height - 1) * pitch)
            throw std::runtime_error("Straydog state copy outside its state");
        float* base = static_cast<float*>(state) + offset;
        kv_stage_settle(value);
        // A K/V state in host memory saved to host memory is copied by the CPU, on the copier's threads: the runtime pins the pageable
        // destination for a copy it makes into it, and a conversation of 94000 positions (1.66 GB over two devices) took 0.79 s that way, 2.1 GB/s.
        // Nothing is in flight once the stream is idle, and the bytes are the same ones.
        // (RDNA4 only, where both ways below were measured: any other device keeps the runtime's copy, as it was.)
        const auto host_state = value.host_states.find(state);
        if (save && value.rdna4 && host_state != value.host_states.end() && !value.allocations.count(host)) {
            check(hipStreamSynchronize(value.stream));
            const auto* source = static_cast<const uint8_t*>(host_state->second) + offset * 4;
            auto* target = reinterpret_cast<uint8_t*>(host);
            for (uint64_t run = 0; run < height; ++run)
                StagingCopier::instance().copy(target + run * width * 4, source + run * pitch * 4, size_t(width) * 4);
            return 0;
        }
        // Device memory saved to host memory goes through the page-locked arena, as large downloads do (8-12 GB/s), a run of rows at a time, where a row
        // fits it (the indexer's blocks of 94000 positions, 0.3 GB over two devices: 0.03 s of the 0.23 s that were left with the K/V's copy alone).
        if (save && value.rdna4 && !value.allocations.count(host) && width * 4 <= io_arena_bytes) {
            const size_t row_bytes = size_t(width) * 4, rows_per_run = io_arena_bytes / row_bytes;
            check(hipStreamSynchronize(value.stream));   // (the staged uploads have landed: the whole arena is free)
            for (uint64_t run = 0; run < height; run += rows_per_run) {
                const size_t rows = size_t(std::min<uint64_t>(rows_per_run, height - run));
                check(hipMemcpy2DAsync(value.io, row_bytes, base + run * pitch, pitch * 4, row_bytes, rows, hipMemcpyDeviceToHost, value.stream));
                check(hipStreamSynchronize(value.stream));
                StagingCopier::instance().copy(reinterpret_cast<uint8_t*>(host) + run * row_bytes, value.io, rows * row_bytes);
            }
            value.io_used = 0;
            return 0;
        }
        if (!save) kv_invalidate_write(value, state, size_t(first));
        if (save)
            check(hipMemcpy2DAsync(host, width * 4, base, pitch * 4, width * 4, height, hipMemcpyDefault, value.stream));
        else
            check(hipMemcpy2DAsync(base, pitch * 4, host, width * 4, width * 4, height, hipMemcpyDefault, value.stream));
        check(hipStreamSynchronize(value.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// A decoder layer's K/V grown to `capacity` positions, wherever it is held: in mapped host memory (the planes copied by the CPU, `valid`
// positions of them) or in VRAM (a new allocation of the device, the planes' first `from` positions copied on the device and the old one
// released, so the VRAM a growth takes is the new K/V and, for the length of one layer's copy, the old). Its indexer follows at the new pitch.
static int kv_grow_layer(void* handle, uint64_t layer, uint64_t capacity, uint64_t valid, bool to_host,
                         void** state, void** index_state) {
    try {
        auto& d = device(handle);
        d.slots.retained_oom=false;
        auto found = d.decoder.find(size_t(layer));
        if (found == d.decoder.end() || decoder_linear(d, size_t(layer)) || !state || !index_state) throw std::runtime_error("invalid Straydog K/V growth");
        DecoderLayer& plan = found->second;
        const size_t from = plan.context, to = size_t(capacity);
        auto host = d.host_states.find(plan.states[0]);
        const bool on_host = host != d.host_states.end();
        const bool target_host = on_host || to_host;
        auto kv = d.allocations.find(plan.states[0]);
        auto index = d.allocations.find(plan.states[1]);
        const size_t old_pool = from / 4 + 1, pool = to / 4 + 1, history = qsa_history * 128, kv_bytes = to * 4 * d.kv_row;
        if (kv == d.allocations.end() || index == d.allocations.end() || plan.parts != 1 || to > 262144 || valid > from
            || (!to_host && to <= from) || (to_host && to < from) || (to_host && on_host && to <= from)
            || (!on_host && kv->second != from * 4 * d.kv_row))
            throw std::runtime_error("invalid Straydog K/V growth");
        check(hipStreamSynchronize(d.stream));
        if (d.kv_prefetching) { check(hipStreamSynchronize(d.kv_stream)); d.kv_prefetching = false; }
        void* grown = nullptr;
        void* pointer = nullptr;
        void* grown_index = nullptr;
        void* grown_scratch = nullptr;
        // What a growth that fails gives back: nothing is handed to a plan yet, every state stays as it was.
        const auto discard_new = [&]() {
            if (d.slots.retained_requested) {
                std::string failure;
                auto note=[&](hipError_t status) {
                    if (status!=hipSuccess && failure.empty()) failure=hipGetErrorString(status);
                    return status==hipSuccess;
                };
                if (grown && target_host && note(hipHostFree(grown))) {
                    auto owned=std::find(d.retained_host_new.begin(),d.retained_host_new.end(),grown);
                    if (owned!=d.retained_host_new.end()) d.retained_host_new.erase(owned);
                    grown=nullptr;
                }
                for (void* made : {target_host ? nullptr : grown,grown_index,grown_scratch}) {
                    auto allocation=made ? d.allocations.find(made) : d.allocations.end();
                    if (allocation==d.allocations.end()) continue;
                    try { retained_tracked_free(d,made,allocation->second+allocation_tail); d.allocations.erase(allocation); }
                    catch (const std::exception& error) { if (failure.empty()) failure=error.what(); }
                }
                if (!failure.empty()) { d.slots.retained_oom=false; throw std::runtime_error(failure); }
                return;
            }
            if (grown && target_host) cleanup(hipHostFree(grown));
            for (void* made : {target_host ? nullptr : grown, grown_index, grown_scratch}) {
                const auto allocation = made ? d.allocations.find(made) : d.allocations.end();
                if (allocation == d.allocations.end()) continue;
                d.used -= allocation->second + allocation_tail;
                cleanup(hipFree(made));
                d.allocations.erase(allocation);
            }
        };
        // VRAM the budget or the device cannot give: the request fails and the engine stays (see kv_no_vram).
        const auto vram = [&](size_t bytes) {
            if (d.slots.retained_requested) {
                try { return expert_cache_kv_allocate(d,bytes); }
                catch (const ExpertCacheOOM&) {
                    d.slots.retained_oom=true; d.slots.retained_disabled=true; d.slots.retained_why=12;
                    if (d.slots.growth) ++d.slots.retained_stats[2];
                    throw std::runtime_error(kv_no_vram);
                }
            }
            try { return allocate(d, bytes); }
            catch (const std::exception& e) {
                (void)hipGetLastError();
                std::fprintf(stderr, "Straydog: no VRAM for %zu MiB of K/V growth (%s)\n", bytes >> 20, e.what());
                throw std::runtime_error(kv_no_vram);
            }
        };
        // No memory leaves every state as it was: the request fails, the engine stays (see kv_no_memory); the engine may give page locks
        // back and ask again (Model::ensure_kv): a layer grown by an earlier call is left as it is.
        if (target_host) {
            if (d.slots.retained_requested) {
                try { d.retained_host_new.reserve(d.retained_host_new.size()+1); }
                catch (const std::bad_alloc&) { throw std::runtime_error(kv_no_memory); }
            }
            const auto status=host_allocate(&grown,kv_bytes+allocation_tail,hipHostMallocMapped);
            if (status!=hipSuccess) {
                if (d.slots.retained_requested && status!=hipErrorOutOfMemory) check(status);
                (void)hipGetLastError(); throw std::runtime_error(kv_no_memory);
            }
            if (d.slots.retained_requested) d.retained_host_new.push_back(grown);
        }
        try {
            if (target_host) {
                std::memset(grown, 0, kv_bytes + allocation_tail);
                if (on_host) {
                    for (size_t plane = 0; plane < 4; ++plane)
                        std::memcpy(static_cast<kv_t*>(grown) + plane * to * d.kv_row, static_cast<const kv_t*>(host->second) + plane * from * d.kv_row,
                                    valid * d.kv_row);
                } else if (valid) {
                    for (size_t plane = 0; plane < 4; ++plane)
                        check(hipMemcpyAsync(static_cast<kv_t*>(grown) + plane * to * d.kv_row, static_cast<const kv_t*>(plan.states[0]) + plane * from * d.kv_row,
                                             valid * d.kv_row, hipMemcpyDeviceToHost, d.stream));
                    check(hipStreamSynchronize(d.stream));
                }
                check(hipHostGetDevicePointer(&pointer, grown, 0));
            } else {
                // Every position the old K/V has, not only the `valid` ones: what a later read finds is then what it would have found in a K/V
                // that had the whole context from the start (the rows the sequence has not written are never read, whatever they hold).
                pointer = grown = vram(kv_bytes);
                check(hipMemsetAsync(grown, 0, kv_bytes, d.stream));
                for (size_t plane = 0; plane < 4; ++plane)
                    check(hipMemcpyAsync(static_cast<kv_t*>(grown) + plane * to * d.kv_row, static_cast<const kv_t*>(plan.states[0]) + plane * from * d.kv_row,
                                         from * d.kv_row, hipMemcpyDeviceToDevice, d.stream));
                check(hipStreamSynchronize(d.stream));
            }
            if (to != from) {
                // The indexer's blocks at their new pitch, then its rolling history, the rest zero. Into a new allocation on the device, as
                // one strided copy: through host memory it was two pageable copies of the whole indexer and a pass of the CPU over it, a
                // layer at a time (an RTX 5070 Ti PC, Qwen4-35B-A3B growing 57,344 -> 73,728 positions: 11 layers in 35-81 ms). In its own
                // allocation, where it already has the room, through host memory as before (the new pitch would overwrite what it reads).
                const size_t floats = pool * 128 + history, kept = std::min(old_pool, valid / 4 + 1);
                if (index->second < floats * 4) {
                    grown_index = vram(floats * 4);
                    check(hipMemsetAsync(grown_index, 0, floats * 4, d.stream));
                    if (kept) check(hipMemcpy2DAsync(grown_index, pool * 4, plan.states[1], old_pool * 4, kept * 4, 128, hipMemcpyDeviceToDevice, d.stream));
                    check(hipMemcpyAsync(static_cast<float*>(grown_index) + 128 * pool, static_cast<const float*>(plan.states[1]) + 128 * old_pool,
                                         history * 4, hipMemcpyDeviceToDevice, d.stream));
                    check(hipStreamSynchronize(d.stream));
                } else {
                    std::vector<float> before(old_pool * 128 + history), after(floats, 0.0f);
                    check(hipMemcpy(before.data(), plan.states[1], before.size() * 4, hipMemcpyDeviceToHost));
                    for (size_t column = 0; column < 128; ++column)
                        std::copy_n(before.data() + column * old_pool, kept, after.data() + column * pool);
                    std::copy_n(before.data() + 128 * old_pool, history, after.data() + 128 * pool);
                    check(hipMemcpy(plan.states[1], after.data(), after.size() * 4, hipMemcpyHostToDevice));
                }
                // The layers' one scratch, once: it holds nothing between uses.
                if (plan.states[2] && d.allocations.at(plan.states[2]) < 256 * pool * 4) grown_scratch = vram(256 * pool * 4);
            }
        } catch (const std::bad_alloc&) {
            // (the indexer's blocks go through host memory: a few tens of MB a layer; the growth is refused as when the K/V found none)
            discard_new();
            throw std::runtime_error(kv_no_memory);
        } catch (...) { discard_new(); throw; }
        // Every captured graph holds the old K/V or the old pitches.
        kv_clear_graphs(d);
        void* old_kv = plan.states[0];
        if (target_host) {
            if (on_host) {
                check(hipHostFree(host->second));
                d.host_states.erase(host); d.allocations.erase(old_kv); d.kv_mirrors.erase(old_kv);
            }
            d.host_states.emplace(pointer, grown); d.allocations.emplace(pointer, kv_bytes);
            if (d.slots.retained_requested) {
                auto owned=std::find(d.retained_host_new.begin(),d.retained_host_new.end(),grown);
                if (owned!=d.retained_host_new.end()) d.retained_host_new.erase(owned);
            }
        }
        std::replace(plan.dependencies.begin(), plan.dependencies.end(), old_kv, pointer);
        plan.states[0] = pointer; plan.context = to;
        if (!on_host && sd_release(handle, old_kv)) throw std::runtime_error(last_error);
        if (grown_index) {
            void* old_index = plan.states[1];
            std::replace(plan.dependencies.begin(), plan.dependencies.end(), old_index, grown_index);
            plan.states[1] = grown_index;
            if (sd_release(handle, old_index)) throw std::runtime_error(last_error);
        }
        if (grown_scratch) {
            void* old_scratch = plan.states[2];
            for (auto& entry : d.decoder) {
                if (entry.second.states[2] != old_scratch) continue;
                std::replace(entry.second.dependencies.begin(), entry.second.dependencies.end(), old_scratch, grown_scratch);
                entry.second.states[2] = grown_scratch;
            }
            if (sd_release(handle, old_scratch)) throw std::runtime_error(last_error);
        }
        // (a DeltaNet layer holds no positions: its context is only what spans are checked against)
        for (auto& entry : d.decoder) if (decoder_linear(d, entry.first)) entry.second.context = std::max(entry.second.context, to);
        kv_layout(d);
        *state = pointer;
        *index_state = plan.states[1];
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_kv_grow(void* handle, uint64_t layer, uint64_t capacity, uint64_t valid, void** state, void** index_state) {
    try {
        if (device(handle).paged_kv.active)
            throw std::runtime_error("sd_kv_grow is disabled in SharedPaged KV mode");
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
    return kv_grow_layer(handle, layer, capacity, valid, false, state, index_state);
}

int sd_kv_grow_to_host(void* handle, uint64_t layer, uint64_t capacity, uint64_t valid, void** state, void** index_state) {
    try {
        if (device(handle).paged_kv.active)
            throw std::runtime_error("sd_kv_grow_to_host is disabled in SharedPaged KV mode");
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
    return kv_grow_layer(handle, layer, capacity, valid, true, state, index_state);
}

// The scratch the K/V layers share, as sd_kv_grow left it.
int sd_kv_scratch(void* handle, void** scratch) {
    try {
        auto& d = device(handle);
        if (!scratch) throw std::runtime_error("invalid Straydog K/V scratch request");
        *scratch = nullptr;
        for (const auto& entry : d.decoder) if (entry.second.states[2]) *scratch = entry.second.states[2];
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// A long prompt's batches: the experts' and the decoder's workspaces of `capacity` rows in place of what they were, every plan following.
// Between requests' work: the caller has given the slots' VRAM up (release_expert_slots, restore at 0) and takes it back after.
// 1: the device refused these, and the plans have workspaces of the size they had.
int sd_prefill_buffers(void* handle, uint64_t capacity, uint64_t moe_bytes, uint64_t decoder_bytes, void** moe, void** decoder) {
    try {
        auto& d = device(handle);
        if (!capacity || capacity > 4096 || !moe_bytes || !decoder_bytes || !moe || !decoder) throw std::runtime_error("invalid Straydog prefill buffers");
        check(hipStreamSynchronize(d.stream));
        if (d.kv_prefetching) { check(hipStreamSynchronize(d.kv_stream)); d.kv_prefetching = false; }
        kv_clear_graphs(d);
        void* old_moe = nullptr; void* old_decoder = nullptr;
        for (const auto& entry : d.resident) {
            if (!entry.second->hybrid) throw std::runtime_error("prefill buffers are for partially resident models");
            old_moe = entry.second->workspace;
        }
        for (const auto& entry : d.decoder) old_decoder = entry.second.workspace;
        if (!old_moe || !old_decoder) throw std::runtime_error("invalid Straydog prefill buffers");
        const auto forget = [](std::vector<void*>& list, void* pointer) { list.erase(std::remove(list.begin(), list.end(), pointer), list.end()); };
        for (auto& entry : d.resident) { forget(entry.second->dependencies, old_moe); entry.second->workspace = nullptr; }
        for (auto& entry : d.decoder) { forget(entry.second.dependencies, old_moe); forget(entry.second.dependencies, old_decoder); entry.second.workspace = nullptr; }
        const size_t old_capacity = d.resident.begin()->second->capacity;
        const size_t old_moe_bytes = d.allocations.at(old_moe), old_decoder_bytes = d.allocations.at(old_decoder);
        if (sd_release(handle, old_moe) || sd_release(handle, old_decoder)) throw std::runtime_error(last_error);
        void* new_moe = nullptr;
        void* new_decoder = nullptr;
        bool refused = false;
        try {
            new_moe = allocate(d, moe_bytes);
            new_decoder = allocate(d, decoder_bytes);
        } catch (const std::exception&) {
            refused = true;
            (void)hipGetLastError();
            if (new_moe && sd_release(handle, new_moe)) throw std::runtime_error(last_error);
            new_moe = allocate(d, old_moe_bytes);
            new_decoder = allocate(d, old_decoder_bytes);
            capacity = old_capacity;
        }
        for (auto& entry : d.resident) {
            entry.second->workspace = static_cast<float*>(new_moe); entry.second->capacity = size_t(capacity);
            entry.second->dependencies.push_back(new_moe);
        }
        for (auto& entry : d.decoder) {
            entry.second.workspace = static_cast<float*>(new_decoder); entry.second.capacity = size_t(capacity);
            entry.second.dependencies.push_back(new_decoder);
            entry.second.dependencies.push_back(new_moe);
        }
        *moe = new_moe; *decoder = new_decoder;
        return refused ? 1 : 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// The format of the K/V: the bytes of its rows, 512 (FP16) or 272 (Q8_0). Before any decoder layer registers.
int sd_kv_format(void* handle, uint32_t row) {
    try {
        auto& value = device(handle);
        if ((row != kv_row_f16 && row != kv_row_q8) || !value.decoder.empty() || !value.host_states.empty())
            throw std::runtime_error("invalid Straydog K/V format");
        value.kv_row = row;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Register the existing VRAM stage: one layer for prefill, all host-state prefixes for decode.
int sd_kv_stage(void* handle, void* pointer, uint64_t rows) {
    try {
        auto& value = device(handle);
        auto found = value.allocations.find(pointer);
        if (!rows || rows > (uint64_t(1) << 22) || found == value.allocations.end() || found->second != size_t(rows) * 1024 * 4 ||
            value.host_states.count(pointer))
            throw std::runtime_error("invalid Straydog K/V stage");
        if (value.kv_prefetching) { check(hipStreamSynchronize(value.kv_stream)); value.kv_prefetching = false; }
        kv_clear_graphs(value);
        value.kv_stage = static_cast<float*>(pointer); value.kv_stage_floats = size_t(rows) * 1024;
        kv_layout(value);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Mapped host K/V runs the same kernels bitwise on CUDA and on RDNA4 (HIP).
int sd_host_state_supported(void* handle) {
    try {
        (void)device(handle);
        return 1;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_gemm_options(void* handle, uint64_t minimum_batch, int half_precision) {
    try {
        auto& value = device(handle);
        if (minimum_batch < 2 || minimum_batch > max_batch + 1 || (half_precision != 0 && half_precision != 1))
            throw std::runtime_error("invalid Straydog GEMM options");
        value.gemm_min_batch = size_t(minimum_batch); value.half_gemm = half_precision != 0;
        // A matrix expanded to FP16 takes half of what it does in FP32, and the rest is a token's worth of slots on a small card. Only there:
        // DeepSeek-V4.1 turns FP16 on and off between passes, and a single op may ask for FP32 (op_linear's precision), on a larger card.
        const bool small_card = value.budget < size_t(8) << 30;
        const size_t expanded_bytes = gemm_elements * (value.half_gemm && small_card ? 2 : 4);
        if (value.expanded && value.expanded_bytes != expanded_bytes) {
            check(hipStreamSynchronize(value.stream));
            check(hipFree(value.expanded));
            value.expanded = nullptr;
            value.used -= value.expanded_bytes;
            value.expanded_bytes = 0;
            check(hipMalloc(reinterpret_cast<void**>(&value.expanded), expanded_bytes));
            value.expanded_bytes = expanded_bytes;
            value.used += expanded_bytes;
        }
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_decode_options(void* handle, int flags) {
    try {
        auto& value = device(handle);
        if (flags & ~15) throw std::runtime_error("invalid Straydog decode options");
        value.q8_decode = (flags & 1) && value.rdna4;
#if !defined(__HIPCC__)
        // CUDA SlotQ8 (__dp4a, sm_61+): dedicated flag so value.q8_decode (and gemv.hpp) stays untouched.
        value.slot_q8_cuda = (flags & 1) != 0;
#endif
#if defined(__HIPCC__)
        value.q8_wide = (flags & 4) && value.rdna4;
#else
        // (dp4a, sm_61 and later: every architecture this is built for)
        value.q8_wide = (flags & 4) != 0;
#endif
#if defined(__HIPCC__)
        value.q8_wmma = (flags & 8) && value.rdna4;
#else
        value.q8_wmma = (flags & 8) && value.mma_f16;
#endif
        value.half_decode = (flags & 2) && value.rdna4;
        expert_q8_scratch_make(value);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_prompt_options(void* handle, int flags) {
    try {
        auto& value = device(handle);
        if (flags & ~3) throw std::runtime_error("invalid Straydog prompt options");
#if defined(__HIPCC__)
        value.gdn_chunked = (flags & 1) && value.rdna4;
#else
        value.gdn_chunked = (flags & 1) != 0;   // (CUDA: gdn_chunk_scan_f32)
#endif
        value.hc_fused = (flags & 2) && value.rdna4;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_gemm_counts(void* handle, uint64_t* calls, uint64_t* vectors) {
    try {
        auto& value = device(handle);
        if (!calls || !vectors) throw std::runtime_error("invalid GEMM counters");
        *calls = value.gemm_calls; *vectors = value.gemm_vectors;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_zero(void* handle, void* pointer) {
    try {
        auto& value = device(handle);
        auto found = value.allocations.find(pointer);
        if (found == value.allocations.end()) throw std::runtime_error("unknown Straydog state allocation");
        kv_invalidate_write(value,pointer,0);
        check(hipMemsetAsync(pointer, 0, found->second, value.stream));
        check(hipStreamSynchronize(value.stream));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_download(void* handle, void* pointer, void* output, uint64_t bytes) {
    try {
        auto& value = device(handle);
        auto found = value.allocations.find(pointer);
        if (!output || found == value.allocations.end() || found->second != bytes)
            throw std::runtime_error("Straydog state readback size mismatch");
        download(value, output, pointer, size_t(bytes));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_matvec_batch(void* handle, void* const* pointers, const int* kinds,
                    const uint64_t* rows, const uint64_t* cols, uint64_t count,
                    const float* input, uint64_t input_count, float* output, uint64_t output_count) {
    try {
        auto& value = device(handle);
        if (!pointers || !kinds || !rows || !cols || !input || !output || !count || count > value.batch_capacity)
            throw std::runtime_error("invalid Straydog batch");
        Matrix descriptors[max_batch]{};
        size_t total_in = 0, total_out = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!rows[i] || !cols[i] || rows[i] > max_rows || cols[i] > max_cols)
                throw std::runtime_error("invalid Straydog matrix dimensions");
            const size_t row_bytes = matrix_row_bytes(kinds[i], cols[i]);
            auto found = value.allocations.find(pointers[i]);
            if (found == value.allocations.end() || found->second != size_t(rows[i]) * row_bytes)
                throw std::runtime_error("matrix allocation size mismatch");
            descriptors[i] = {static_cast<const uint8_t*>(pointers[i]), row_bytes,
                              size_t(rows[i]), size_t(cols[i]), total_in, total_out, total_out, kinds[i]};
            total_in += size_t(cols[i]); total_out += size_t(rows[i]);
        }
        if (total_in > value.input_capacity || total_out > value.output_capacity ||
            total_in != input_count || total_out != output_count)
            throw std::runtime_error("Straydog batch workspace exceeded");
        upload(value, value.input, input, total_in * 4);
        GemvItem fallback[max_batch]{};
        size_t fallback_count = 0, fallback_waves = 0;
        bool half_inputs_ready = false;
        for (size_t first = 0; first < count;) {
            size_t last = first + 1;
            const Matrix& item = descriptors[first];
            while (last < count && descriptors[last].data == item.data && descriptors[last].kind == item.kind
                   && descriptors[last].rows == item.rows && descriptors[last].cols == item.cols) ++last;
            const size_t members = last - first;
            if (value.blas && members >= value.gemm_min_batch && item.rows * item.cols <= gemm_elements) {
                const float alpha = 1, beta = 0;
                if (value.half_gemm) {
                    if (!half_inputs_ready) {
                        cast_half<<<unsigned((total_in+255)/256),256,0,value.stream>>>(value.input, value.half_input, total_in);
                        check(hipGetLastError()); half_inputs_ready = true;
                    }
                    expand_device(value, item, value.expanded, value.stream, true);
                    blas_check(hipblasGemmEx(value.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                        int(item.rows), int(members), int(item.cols), &alpha, value.expanded, HIP_R_16F, int(item.cols),
                        value.half_input + item.input_offset, HIP_R_16F, int(item.cols), &beta,
                        value.output + item.output_offset, HIP_R_32F, int(item.rows), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                } else {
                    const float* matrix = reinterpret_cast<const float*>(item.data);
                    if (item.kind != 0) { expand_device(value, item, value.expanded, value.stream, false); matrix = value.expanded; }
                    blas_check(hipblasSgemm(value.blas_f32, HIPBLAS_OP_T, HIPBLAS_OP_N,
                        int(item.rows), int(members), int(item.cols), &alpha, matrix, int(item.cols),
                        value.input + item.input_offset, int(item.cols), &beta,
                        value.output + item.output_offset, int(item.rows)));
                }
                ++value.gemm_calls; value.gemm_vectors += members;
            } else {
                for (size_t i = first; i < last; ++i) {
                    const unsigned lanes = gemv_lanes(descriptors[i], value.input);
                    fallback[fallback_count++] = {descriptors[i], uint32_t(fallback_waves), lanes};
                    fallback_waves += gemv_waves(descriptors[i], lanes);
                }
            }
            first = last;
        }
        if (fallback_count && value.q8_wide) {
            // (gemv()'s kernels, so a decode step's head takes the Q8 kernels as a verification's does)
            for (size_t first = 0; first < fallback_count; first += gemv_fixed_items) {
                Matrix group[gemv_fixed_items];
                const size_t size = std::min(gemv_fixed_items, fallback_count - first);
                for (size_t i = 0; i < size; ++i) group[i] = fallback[first + i].matrix;
                gemv(value, group, size, value.input, value.output);
            }
        } else if (fallback_count) {
            upload(value, value.matrices, fallback, fallback_count * sizeof(GemvItem));
            launch_gemv_list(unsigned((fallback_waves+7)/8), value.stream, value.matrices, fallback_count, value.input, value.output);
            check(hipGetLastError());
        }
        download(value, output, value.output, total_out * 4);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int sd_matvec(void* handle, void* pointer, int kind, uint64_t rows, uint64_t cols,
              const float* input, float* output) {
    return sd_matvec_batch(handle, &pointer, &kind, &rows, &cols, 1, input, cols, output, rows);
}

