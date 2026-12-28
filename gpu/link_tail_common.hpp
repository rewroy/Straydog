#pragma once
// The linked sum folded into the end of a kernel (link_tail.hpp): its type and device functions, which the GEMV kernels and the
// experts' read. Included in a unit after peer_common.hpp.
#include "peer_common.hpp"
// A value of this device's inbox as the other device wrote it (never a stale cached line).
__device__ inline float link_load(const float* value) {
#if defined(__HIPCC__)
    return __hip_atomic_load(value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *static_cast<const volatile float*>(value);
#endif
}

// Eight bytes of this device's inbox as the other device wrote them (never a stale cached line).
__device__ inline uint64_t link_load64(const void* at) {
#if defined(__HIPCC__)
    return __hip_atomic_load(static_cast<const uint64_t*>(at), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *static_cast<const volatile uint64_t*>(at);
#endif
}

// A value of a part into the other device's inbox.
__device__ __forceinline__ void link_send(float* at, float value) {
#if defined(__HIPCC__)
    __hip_atomic_store(at, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *static_cast<volatile float*>(at) = value;
#endif
}

// Eight bytes of a part into the other device's inbox (two floats per PCIe write).
__device__ __forceinline__ void link_send64(void* at, uint64_t value) {
#if defined(__HIPCC__)
    __hip_atomic_store(static_cast<uint64_t*>(at), value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *static_cast<volatile uint64_t*>(at) = value;
#endif
}

#if defined(__HIPCC__)
// Sixteen bytes of a part into the other device's inbox (four floats per 16B non-temporal PCIe write).
// Safe because every participating block finishes with `link_tail_blocks` (per-block agent release fence
// + atomic block counter + last-block `__threadfence_system()` before raising `peer_flag`).
using sd_link_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void link_send128(void* at, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    __builtin_nontemporal_store(sd_link_u32x4{w0, w1, w2, w3}, static_cast<sd_link_u32x4*>(at));
}
#endif

// Without out, the tail only sends: the last block raises the other's flag (a part link's sum,
// below, whose consumer adds the parts).
struct LinkTail {
    const float* part;      // this device's part of the sum (count floats), as the kernel stores it
    uint32_t count;
    uint32_t* state;        // this device's sums: [0] sent, [1] its flag (the other raises it), [2] a
                            // failed wait, [3] the blocks in of the kernel that runs it
    uint32_t* peer_flag;
    float* peer_inbox;
    const float* inbox;
    uint32_t capacity;
    int accumulate;
    uint64_t timeout;
    float* out;
    uint64_t skew = 0;      // development (sd_link_skew): the last block's waves past the first wait
                            // this many clock ticks before they add
};

// The other's inbox slot this sum's part goes to (the count is the last sum's until the last block
// of this kernel moves it on).
__device__ __forceinline__ float* link_tail_slot(const LinkTail& tail) {
    return tail.peer_inbox + size_t((tail.state[0] + 1) & 1) * tail.capacity;
}

// Every thread of every participating block (`expected_blocks` total), after its stores of the part and their link_send.
__device__ inline void link_tail_blocks(const LinkTail& tail, uint32_t expected_blocks) {
    __shared__ uint32_t last, count;
#if defined(__HIPCC__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
    __syncthreads();
    // The sum's count, read by one thread for the whole block before the barrier: thread 0 of the
    // last block stores the next count right after it, and a wave that read the count after that
    // store would add the other's part of the sum before (waves of a block can run far apart on a
    // GPU another process loads).
    if (!threadIdx.x) {
        last = atomicAdd(tail.state + 3, 1u) == expected_blocks - 1;
        count = tail.state[0];
    }
    __syncthreads();
    if (!last) return;
    if (tail.skew && threadIdx.x >= 32) {
        const uint64_t start = peer_clock();
        while (peer_clock() - start < tail.skew) {
#if defined(__HIPCC__)
            __builtin_amdgcn_s_sleep(8);
#endif
        }
    }
    __threadfence();
    const uint32_t sent = count + 1;
    if (!tail.out) {
        // a part sent as it formed (part_wait's sums): the other adds it as it reads it
        if (!threadIdx.x) {
            tail.state[3] = 0;
            tail.state[0] = sent;
            __threadfence_system();
            peer_store(tail.peer_flag, sent);
        }
        return;
    }
    const size_t slot = size_t(sent & 1) * tail.capacity;
    if (!threadIdx.x) {
        tail.state[3] = 0;
        tail.state[0] = sent;
        __threadfence_system();
        peer_store(tail.peer_flag, sent);
        const uint64_t start = peer_clock();
        while (int32_t(peer_load(tail.state + 1) - sent) < 0) {
            if (peer_clock() - start > tail.timeout) { tail.state[2] = sent; break; }
#if defined(__HIPCC__)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
    }
    __syncthreads();
    // A few values a thread, each one's loads issued before any add (one block adds them all).
    constexpr unsigned each = 8;
    for (size_t first = 0; first < tail.count; first += size_t(each) * blockDim.x) {
        float theirs[each], mine[each], old[each];
        #pragma unroll
        for (unsigned j = 0; j < each; ++j) {
            const size_t i = first + j * blockDim.x + threadIdx.x;
            if (i >= tail.count) continue;
            theirs[j] = link_load(tail.inbox + slot + i);
#if defined(__HIPCC__)
            mine[j] = __hip_atomic_load(tail.part + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
            mine[j] = *static_cast<const volatile float*>(tail.part + i);
#endif
            old[j] = tail.accumulate ? tail.out[i] : 0.0f;
        }
        #pragma unroll
        for (unsigned j = 0; j < each; ++j) {
            const size_t i = first + j * blockDim.x + threadIdx.x;
            if (i >= tail.count) continue;
            const float sum = mine[j] + theirs[j];
            tail.out[i] = tail.accumulate ? old[j] + sum : sum;
        }
    }
}

// Every thread of every block, after its stores of the part and their link_send.
__device__ inline void link_tail(const LinkTail& tail) {
    link_tail_blocks(tail, gridDim.x * gridDim.y * gridDim.z);
}

// ---- Parts sent as they form (a part link: device_link.hpp, sd_link_parts) ----
struct PartRead {
    const float* inbox;     // this device's inbox: two slots of capacity floats, the other writes
    uint32_t* state;        // [0] sums sent, [1] its flag, [2] a failed wait, [3] producer blocks in,
                            // [4] the other's reads of its sums, [5] consumer blocks done reading
    uint32_t* peer_reads;   // the other's state[4]
    uint32_t capacity;
    uint64_t timeout;
};

__device__ inline uint32_t part_wait(const PartRead& link) {
    const uint32_t n = *static_cast<volatile uint32_t*>(link.state);
    const uint64_t start = peer_clock();
    for (;;) {
        const uint32_t sent = peer_flag_load(link.state + 1), read = peer_flag_load(link.state + 4);
        if (int32_t(sent - n) >= 0 && int32_t(read - (n - 1)) >= 0) break;
        if (*static_cast<volatile uint32_t*>(link.state + 2) || peer_clock() - start > link.timeout) {
            link.state[2] = n;
            break;
        }
#if defined(__HIPCC__)
        __builtin_amdgcn_s_sleep(1);
#endif
    }
#if defined(__HIPCC__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
    __threadfence_system();
#endif
    return n;
}

__device__ inline void part_read_done(const PartRead& link, uint32_t n) {
    if (atomicAdd(link.state + 5, 1u) != gridDim.x * gridDim.y * gridDim.z - 1) return;
    link.state[5] = 0;
    peer_store(link.peer_reads, n);
}

inline PartLink& part_link(Device& d, int channel) {
    if (!d.part_peer || channel < 0 || channel >= int(sizeof(d.part_links) / sizeof(d.part_links[0])))
        throw std::runtime_error("no Straydog part link");
    return d.part_links[channel];
}
inline LinkTail part_send_tail(Device& d, int channel) {
    PartLink& link = part_link(d, channel);
    return LinkTail{nullptr, 0, link.state, link.peer_state + 1, link.peer_inbox, link.inbox, uint32_t(link.capacity), 0,
                    d.await_timeout, nullptr};
}
inline PartRead part_read(Device& d, int channel) {
    PartLink& link = part_link(d, channel);
    return PartRead{link.inbox, link.state, link.peer_state + 4, uint32_t(link.capacity), d.await_timeout};
}