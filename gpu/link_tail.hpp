// A tensor-parallel linked sum (device_link.hpp) folded into the end of the kernel that forms this
// device's part of it, so that a decode step saves the sum's launch: each block, as it stores its
// share of the part, also stores it into the other device's inbox (at system scope via link_send /
// link_send64, or via 16-byte non-temporal link_send128 on HIP), flushes those stores to L2/global
// with an agent-scope release and counts itself in; the last block in issues `__threadfence_system()`
// (flushing all blocks' L2/peer stores to system visibility) before raising the other's flag with a
// system-scope release, then waits for its own flag and adds the two parts:
// link_sum_kernel's steps and arithmetic, its count, flag and inbox slots. Included in the GPU TU
// after peer.hpp (peer_load, peer_store, peer_clock).

#include "link_tail_common.hpp"

// A part's columns [first, first + count) of `rows` rows (`stride` floats apart) into the other's
// inbox at their places, then its flag raised in a single coalesced launch (64-bit peer writes when
// contiguous and 8-byte aligned).
__global__ void __launch_bounds__(256) part_send_kernel(
    const float* part, size_t rows, size_t stride, size_t first, size_t count,
    float* peer_inbox, uint32_t* state, uint32_t* peer_flag, size_t capacity) {
    SD_KERNEL_ACQUIRE;
    __shared__ uint32_t sent;
    if (!threadIdx.x) sent = state[0] + 1;
    __syncthreads();
    const uint32_t next = sent;
    float* slot = peer_inbox + size_t(next & 1) * capacity;
    const size_t total = rows * count;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool contiguous = (count == stride && first == 0);
    const bool wide64 = contiguous && ((total & 1) == 0)
        && ((uintptr_t(part) & 7) == 0) && ((uintptr_t(slot) & 7) == 0);
    if (wide64) {
        const size_t pairs = total >> 1;
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(part);
        uint64_t* dst64 = reinterpret_cast<uint64_t*>(slot);
        for (size_t i = tid; i < pairs; i += step) link_send64(dst64 + i, src64[i]);
    } else if (contiguous) {
        for (size_t i = tid; i < total; i += step) link_send(slot + i, part[i]);
    } else {
        for (size_t i = tid; i < total; i += step) {
            const size_t at = (i / count) * stride + first + i % count;
            link_send(slot + at, part[at]);
        }
    }
#if defined(__HIPCC__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
    __syncthreads();
    if (!threadIdx.x) {
        if (atomicAdd(state + 3, 1u) == gridDim.x - 1) {
            state[3] = 0;
            state[0] = next;
            __threadfence_system();
            peer_store(peer_flag, next);
        }
    }
}
inline void part_send(Device& d, int channel, const float* part, size_t rows, size_t stride, size_t first, size_t count) {
    const LinkTail tail = part_send_tail(d, channel);
    // (the part's end in floats, (rows - 1) * stride + first + count, without wrapping)
    uint64_t end = 0;
    if (!rows || !count || mul_overflows(uint64_t(rows - 1), uint64_t(stride), &end) ||
        add_overflows(end, uint64_t(first), &end) || add_overflows(end, uint64_t(count), &end) || end > tail.capacity)
        throw std::runtime_error("a part exceeds its inbox");
    const size_t total = rows * count;
    const size_t work = (count == stride && first == 0 && (total & 1) == 0) ? (total >> 1) : total;
    const unsigned blocks = unsigned(std::max<size_t>(1, std::min<size_t>((work + 255) / 256, 64)));
    part_send_kernel<<<blocks, 256, 0, d.stream>>>(part, rows, stride, first, count, tail.peer_inbox, tail.state, tail.peer_flag, tail.capacity);
    check(hipGetLastError());
}
