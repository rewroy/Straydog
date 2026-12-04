// Two GPUs on the same layers. A device writes rows into its peer's
// inbox, then raises the peer's flag; the peer waits for the flag before reading.
// Two channels, each with its own flag and counters: rows go owner -> helper on the
// first, partial sums helper -> owner on the second, so a device that is owner of one
// batch and helper of another at the same time keeps the two message streams apart.
// Each side counts the messages it sent and received in its own memory, so graph
// replays need no host reset: message n raises the flag to n, and its reader waits
// for n. The flag and inbox live in the receiving device's VRAM when the devices
// have peer access, else in page-locked host memory both devices map.
#include "peer_common.hpp"
// rows x width floats into the peer's inbox (from rows `stride` floats apart, to rows `pitch` apart; 0: `width`, the rows one after another).
__global__ void peer_copy(float* to, const float* from, size_t rows, size_t width, size_t stride, size_t pitch = 0) {
    if (!pitch) pitch = width;
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < rows * width; i += size_t(gridDim.x) * 256)
        to[(i / width) * pitch + i % width] = from[(i / width) * stride + i % width];
}
// Raises the peer's flag once everything this device wrote before it is visible to the peer:
// the system-scope release here publishes the writes of the earlier kernels in the stream,
// so producers need no fence of their own (a fence per thread writes the cache back per wave).
__global__ void peer_signal(uint32_t* counters, uint32_t* peer_flag) {
    if (threadIdx.x) return;
    __threadfence_system();
    const uint32_t sent = counters[0] + 1;
    counters[0] = sent;
    peer_store(peer_flag, sent);
}
// Waits for the next message. After `timeout` clock ticks it records the failure for
// the host and lets the stream go on (its results are void) instead of hanging the GPU.
__global__ void peer_wait(uint32_t* counters, uint32_t* flag, uint64_t timeout) {
    if (threadIdx.x) return;
    const uint32_t expected = counters[1] + 1;
    counters[1] = expected;
    const uint64_t start = peer_clock();
    while (int32_t(peer_load(flag) - expected) < 0) {
        if (peer_clock() - start > timeout) { counters[2] = expected; break; }
#if defined(__HIPCC__)
        __builtin_amdgcn_s_sleep(1);
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}
#if defined(__HIPCC__)
// peer_signal and peer_wait of a head whose devices also add part sums (qwen_parts.hpp, two RDNA4 GPUs): the device's sums' state
// (SumLink) is given, and its failed wait (word 2) goes into the channel's spare counter (word 3) for the host to read with the
// counters, in the launch the head makes anyway.
__global__ void peer_signal_sums(uint32_t* counters, uint32_t* peer_flag, const uint32_t* sums) {
    if (threadIdx.x) return;
    counters[3] = sums[2];
    __threadfence_system();
    const uint32_t sent = counters[0] + 1;
    counters[0] = sent;
    peer_store(peer_flag, sent);
}
__global__ void peer_wait_sums(uint32_t* counters, uint32_t* flag, uint64_t timeout, const uint32_t* sums) {
    if (threadIdx.x) return;
    counters[3] = sums[2];
    const uint32_t expected = counters[1] + 1;
    counters[1] = expected;
    const uint64_t start = peer_clock();
    while (int32_t(peer_load(flag) - expected) < 0) {
        if (peer_clock() - start > timeout) { counters[2] = expected; break; }
        __builtin_amdgcn_s_sleep(1);
    }
    __threadfence_system();
}
#endif




// peer_copy and peer_signal in one block, for a decode pass's few rows: each value stored at system scope, the stores
// waited for (an agent-scope release, as link_tail.hpp's sums wait for theirs) before one thread raises the flag.
__global__ void __launch_bounds__(1024) peer_copy_signal(float* to, const float* from, size_t rows, size_t width, size_t stride,
                                                         size_t pitch, uint32_t* counters, uint32_t* peer_flag) {
    for (size_t i = threadIdx.x; i < rows * width; i += blockDim.x) {
        const float value = from[(i / width) * stride + i % width];
        float* at = to + (i / width) * pitch + i % width;
#if defined(__HIPCC__)
        __hip_atomic_store(at, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        *static_cast<volatile float*>(at) = value;
#endif
    }
#if defined(__HIPCC__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
    __syncthreads();
    if (threadIdx.x) return;
    __threadfence_system();
    const uint32_t sent = counters[0] + 1;
    counters[0] = sent;
    peer_store(peer_flag, sent);
}
// `count` rows of `width` floats (`stride` apart) into the peer's input area at `offset` floats, `pitch` apart there (0: `width`).
void peer_send(Device& d, const float* rows, size_t count, size_t width, size_t stride, size_t offset, size_t pitch = 0) {
    if (!pitch) pitch = width;
    if (!d.link.peer || width > pitch || offset + count * pitch > d.link.rows * peer_row_floats)
        throw std::runtime_error("invalid Straydog peer transfer");
    if (count * width <= 4 * peer_row_floats) {
        peer_copy_signal<<<1, 1024, 0, d.stream>>>(d.link.peer_inbox + offset, rows, count, width, stride, pitch, d.link.counters,
                                                   d.link.peer_flag);
        return;
    }
    peer_copy<<<unsigned(std::min<size_t>((count * width + 255) / 256, 1024)), 256, 0, d.stream>>>(
        d.link.peer_inbox + offset, rows, count, width, stride, pitch);
    peer_signal<<<1, 32, 0, d.stream>>>(d.link.counters, d.link.peer_flag);
}
// Channel offsets: counters (sent, received, gave up) and flag words of the second channel.
constexpr size_t peer_partial_counters = 4, peer_partial_flag = 16;
// The owner's rows of `width` hidden values (the model's) into the helper's input area, a row of the inbox each (peer_row_floats).
void peer_send_rows(Device& d, const float* rows, size_t count, size_t width, size_t stride) {
    peer_send(d, rows, count, width, stride, 0, peer_row_floats);
}
// The helper's partial sums are in the owner's inbox (second channel).
// `sums` (a device that also adds part sums): their failed wait rides in the channel's spare counter (peer_signal_sums).
void peer_signal_peer(Device& d, bool sums) {
#if defined(__HIPCC__)
    if (sums) {
        peer_signal_sums<<<1, 32, 0, d.stream>>>(d.link.counters + peer_partial_counters, d.link.peer_flag + peer_partial_flag, d.sums.state);
        return;
    }
#else
    (void)sums;
#endif
    peer_signal<<<1, 32, 0, d.stream>>>(d.link.counters + peer_partial_counters, d.link.peer_flag + peer_partial_flag);
}
// The helper waits for the owner's rows; the owner for the helper's partial sums.
void peer_receive_rows(Device& d) { peer_wait<<<1, 32, 0, d.stream>>>(d.link.counters, d.link.flag, d.await_timeout); }
void peer_receive(Device& d, bool sums) {
#if defined(__HIPCC__)
    if (sums) {
        peer_wait_sums<<<1, 32, 0, d.stream>>>(d.link.counters + peer_partial_counters, d.link.flag + peer_partial_flag, d.await_timeout,
                                               d.sums.state);
        return;
    }
#else
    (void)sums;
#endif
    peer_wait<<<1, 32, 0, d.stream>>>(d.link.counters + peer_partial_counters, d.link.flag + peer_partial_flag,
                                      d.await_timeout);
}


// After both streams are idle: a wait that gave up voids the results and leaves the
// counters out of step, so both links restart from zero and the call fails.
// peer_settle's check of both links' counters as read back (this device's, then its peer's).
void peer_counters_check(Device& d, const uint32_t (&failed)[2][8]) {
    Device* peer = d.link.peer;
    if (!peer || (!failed[0][2] && !failed[0][6] && !failed[1][2] && !failed[1][6])) return;
    auto reset = [](Device& side) {
        on_device(side.ordinal, [&]() {
            check(hipMemset(side.link.counters, 0, 32));
            if (side.link.direct) check(hipMemset(side.link.flag, 0, (peer_partial_flag + 1) * 4));
            else for (size_t i : {size_t(0), peer_partial_flag}) static_cast<volatile uint32_t*>(side.link.flag)[i] = 0;
        });
    };
    reset(d); reset(*peer);
    throw std::runtime_error("a Straydog GPU waited too long for its peer");
}
void peer_settle(Device& d) {
    Device* peer = d.link.peer;
    if (!peer) return;
    uint32_t failed[2][8] = {};
    check(hipMemcpy(failed[0], d.link.counters, 32, hipMemcpyDeviceToHost));
    on_device(peer->ordinal, [&]() { check(hipMemcpy(failed[1], peer->link.counters, 32, hipMemcpyDeviceToHost)); });
    peer_counters_check(d, failed);
}

// Link two devices for expert parallelism with inboxes of `rows` rows each way.
void attach_peer(Device& a, Device& b, size_t rows) {
    if (&a == &b || a.link.peer || b.link.peer || !rows || rows > 4096)
        throw std::runtime_error("invalid Straydog peer link");
    int ab = 0, ba = 0;
    check(hipDeviceCanAccessPeer(&ab, a.ordinal, b.ordinal));
    check(hipDeviceCanAccessPeer(&ba, b.ordinal, a.ordinal));
    // STRAYDOG_PEER_DIRECT=0 links them through page-locked host memory even where they reach each other directly: the link two
    // GPUs get on Windows (WDDM), measured on a pair that has the direct one.
    const char* peer_direct = std::getenv("STRAYDOG_PEER_DIRECT");
    const bool direct = ab && ba && !(peer_direct && std::string(peer_direct) == "0");
    // Inputs, partial sums (each a row of peer_row_floats a row), then the owner's routes (rows x 21 words).
    const size_t inbox_bytes = rows * (peer_row_floats * 2 + 21) * 4;
    auto enable = [](int from, int to) {
        on_device(from, [&]() {
            const hipError_t state = hipDeviceEnablePeerAccess(to, 0);
            if (state == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            else check(state);
        });
    };
    if (direct) { enable(a.ordinal, b.ordinal); enable(b.ordinal, a.ordinal); }
    for (Device* side : {&a, &b}) {
        on_device(side->ordinal, [&]() {
            if (direct) {
                if (inbox_bytes + 256 > side->budget - side->used) throw std::runtime_error("Straydog peer inbox exceeds the VRAM budget");
                check(hipMalloc(reinterpret_cast<void**>(&side->link.inbox), inbox_bytes));
                check(hipMalloc(reinterpret_cast<void**>(&side->link.flag), 256));
                check(hipMemset(side->link.flag, 0, 256));
                side->used += inbox_bytes + 256;
            } else {
                check(hipHostMalloc(&side->link.host, inbox_bytes + 256,
                                    hipHostMallocMapped | hipHostMallocPortable));
                std::memset(side->link.host, 0, inbox_bytes + 256);
                side->link.flag = static_cast<uint32_t*>(side->link.host);
                side->link.inbox = reinterpret_cast<float*>(static_cast<uint8_t*>(side->link.host) + 256);
            }
            check(hipMalloc(reinterpret_cast<void**>(&side->link.counters), 256));
            check(hipMemset(side->link.counters, 0, 256));
            side->link.rows = rows;
            side->link.direct = direct;
        });
    }
    a.link.peer = &b; b.link.peer = &a;
    a.link.index = 0; b.link.index = 1;
    a.link.peer_inbox = b.link.inbox; b.link.peer_inbox = a.link.inbox;
    a.link.peer_flag = b.link.flag; b.link.peer_flag = a.link.flag;
    for (Device* side : {&a, &b}) side->link.routes = reinterpret_cast<int32_t*>(side->link.inbox + rows * peer_row_floats * 2);
    a.link.peer_routes = b.link.routes; b.link.peer_routes = a.link.routes;
}
