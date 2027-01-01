#pragma once
// The flag accessors of peer.hpp that the device code of the other units reads (the linked sums of link_tail_common.hpp, the GEMV
// kernels): device functions only.
__device__ inline uint64_t peer_clock() {
#if defined(__HIPCC__)
    return wall_clock64();
#else
    uint64_t now; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); return now;
#endif
}
__device__ inline uint32_t peer_load(uint32_t* flag) {
#if defined(__HIPCC__)
    return __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    const uint32_t value = *static_cast<volatile uint32_t*>(flag);
    __threadfence_system();
    return value;
#endif
}
// A flag as the other device wrote it, without the acquire (peer_load's): the caller orders its later reads with a fence.
__device__ inline uint32_t peer_flag_load(uint32_t* flag) {
#if defined(__HIPCC__)
    return __hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *static_cast<volatile uint32_t*>(flag);
#endif
}
__device__ inline void peer_store(uint32_t* flag, uint32_t value) {
#if defined(__HIPCC__)
    __hip_atomic_store(flag, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    __threadfence_system();
    *static_cast<volatile uint32_t*>(flag) = value;
#endif
}


// Work queued on `stream` instead of the device's own while in scope.
struct StreamScope {
    Device& d; hipStream_t saved;
    StreamScope(Device& device, hipStream_t stream) : d(device), saved(device.stream) { d.stream = stream; }
    ~StreamScope() { d.stream = saved; }
    StreamScope(const StreamScope&) = delete;
    StreamScope& operator=(const StreamScope&) = delete;
};

// WDDM can hold a CUDA stream's queued kernels until the driver is asked about that stream.
// A peer may already be spinning on a flag those kernels will publish, so submit the producer
// promptly. HIP launches do not need this query.
inline void flush_launches(Device& d) {
#if !defined(__HIPCC__)
    const hipError_t state = hipStreamQuery(d.stream);
    if (state != hipSuccess && state != hipErrorNotReady) check(state);
#else
    (void)d;
#endif
}

// Graph capture records a peer wait for later replay; querying that stream during capture is invalid.
inline void flush_if_not_capturing(Device& d) {
#if !defined(__HIPCC__)
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(d.stream, &capture));
    if (capture == cudaStreamCaptureStatusNone) flush_launches(d);
#else
    (void)d;
#endif
}

// A row of a link's inbox areas: the widest Qwen hidden row (Qwen3.8's), the engine's layout for every model; a narrower model's row
// uses its front.
constexpr size_t peer_row_floats = Qwen38::hidden;
inline float* peer_inputs(PeerLink& link) { return link.inbox; }
inline float* peer_partials(PeerLink& link) { return link.inbox + link.rows * peer_row_floats; }
inline float* peer_remote_partials(PeerLink& link) { return link.peer_inbox + link.rows * peer_row_floats; }

// Runs work with `ordinal` as the current device, then restores the caller's.
template <class Function>
void on_device(int ordinal, Function&& work) {
    int current = 0;
    check(hipGetDevice(&current));
    if (current != ordinal) check(hipSetDevice(ordinal));
    try { work(); }
    catch (...) { if (current != ordinal) cleanup(hipSetDevice(current)); throw; }
    if (current != ordinal) check(hipSetDevice(current));
}

// Enable directed P2P peer access `from -> to` once per process.
// If `required` is true, throws `error_msg` (or a default error) when hardware P2P is unavailable
// or enablement fails; otherwise returns false on unavailability while leaving device state clean.
inline bool ensure_peer_access(int from, int to, bool required, const char* error_msg = nullptr) {
    if (from == to) return true;
    static std::mutex mu;
    static std::vector<std::pair<int, int>> enabled;
    static std::vector<std::pair<int, int>> unavailable;
    std::lock_guard<std::mutex> lock(mu);
    const std::pair<int, int> key{from, to};
    if (std::find(enabled.begin(), enabled.end(), key) != enabled.end()) return true;
    if (std::find(unavailable.begin(), unavailable.end(), key) != unavailable.end()) {
        if (required) {
            throw std::runtime_error(error_msg ? error_msg : "Straydog peer access between GPUs is unavailable");
        }
        return false;
    }
    int can = 0;
    const hipError_t qst = hipDeviceCanAccessPeer(&can, from, to);
    if (qst != hipSuccess) {
        if (required) check(qst);
        (void)hipGetLastError();
        unavailable.push_back(key);
        return false;
    }
    if (!can) {
        unavailable.push_back(key);
        if (required) {
            throw std::runtime_error(error_msg ? error_msg : "Straydog peer access between GPUs is unavailable");
        }
        return false;
    }
    bool ok = false;
    on_device(from, [&]() {
        const hipError_t st = hipDeviceEnablePeerAccess(to, 0);
        if (st == hipSuccess) {
            ok = true;
        } else if (st == hipErrorPeerAccessAlreadyEnabled) {
            (void)hipGetLastError();
            ok = true;
        } else if (required) {
            check(st);
        } else {
            (void)hipGetLastError();
        }
    });
    if (ok) enabled.push_back(key);
    else unavailable.push_back(key);
    return ok;
}

// Enable bidirectional P2P peer access between devices `a` and `b` once per process.
inline bool ensure_peer_pair(int a, int b, bool required, const char* error_msg = nullptr) {
    const bool ab = ensure_peer_access(a, b, required, error_msg);
    const bool ba = ensure_peer_access(b, a, required, error_msg);
    return ab && ba;
}

// Maximum concurrent cooperative AllReduce blocks the device can co-schedule without oversubscription.
// `threads_per_block` is the thread count per block (wave count is derived internally as `(threads + 31) / 32`).
// Falls back to 64 CUs when `d.compute_units` is unset (0). Callers decide whether to throw or cap on overflow.
inline unsigned cooperative_allreduce_max_blocks(const Device& d, unsigned threads_per_block) {
    if (threads_per_block == 0u) return 0u;
    const unsigned cu_cap = d.compute_units ? d.compute_units : 64u;
    const unsigned wgps = std::max<unsigned>(1u, cu_cap / 2u);
    const unsigned waves_per_block = (threads_per_block + 31u) / 32u;
    return wgps * (64u / waves_per_block);
}

// The peer link's transfers (peer.hpp): each queues a copy or a wait on the device's stream.
void peer_send_rows(Device& d, const float* rows, size_t count, size_t width, size_t stride);
void peer_signal_peer(Device& d, bool sums = false);
void peer_receive_rows(Device& d);
void peer_receive(Device& d, bool sums = false);
void peer_settle(Device& d);
