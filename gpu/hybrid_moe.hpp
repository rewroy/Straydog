// Single-token hybrid MoE: GPU part and the host CPU-expert step (see hybrid_slots.hpp).
// blockIdx.y a row, in every kernel of this file that takes one. The kernels and functions with a template M are compiled for a Qwen model
// (core.hpp): a row's M::top_k routed experts and the shared expert, rows of M::hidden values; the exchange rows' layout is one for every
// model (hybrid_slots.hpp).
__device__ inline uint64_t await_clock() {
#if defined(__HIPCC__)
    return wall_clock64();
#else
    uint64_t now; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); return now;
#endif
}
// Where the host's wait for a layer's export goes, on the GPU's own clock, in device memory (d.flags + 8, read by
// sd_hybrid_gpu_timing when a request ends): [0] the layer's start, once the previous layer's CPU result is in
// (hybrid_finish), [1] its export (hybrid_tick), [2] start to export summed, [3] export to the resident experts'
// combine summed. One thread's store in kernels that run anyway: nothing crosses the bus for it.
inline uint64_t* hybrid_clock(Device& d) { return reinterpret_cast<uint64_t*>(d.flags + 8); }
template<class M>
__global__ void hybrid_combine(const float* outputs, const float* probabilities, const int32_t* selected,
                               const MoeGroup* groups, ExpertGemv plan, float* result, uint64_t* clock) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, K = M::top_k;
    const size_t column = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (column == 0 && blockIdx.y == 0) clock[3] += await_clock() - clock[1];
    if (column >= H) return;
    outputs += size_t(blockIdx.y) * (K + 1) * H; probabilities += size_t(blockIdx.y) * (K + 1); selected += size_t(blockIdx.y) * K;
    result += size_t(blockIdx.y) * H;
    const ExpertRow row{plan.stage, plan.assign ? plan.assign + size_t(blockIdx.y) * K : nullptr};
    float sum = 0;
    for (size_t route = 0; route < K; ++route)
        if (expert_source<M>(groups, selected, route, 0, plan, row)) sum += probabilities[route] * outputs[route * H + column];
    result[column] = sum + probabilities[K] * outputs[K * H + column];
}
// The GPU exports which routes it evaluates, so host decisions always follow the
// table entries in effect for this token, even while slots are being swapped. Written straight to mapped
// pinned host memory (no memcpy graph node), a row at each hybrid_row_floats.
template<class M>
__global__ void hybrid_export(const int32_t* selected, const float* probabilities, const float* input, size_t input_stride,
                              const MoeGroup* groups, ExpertGemv plan, volatile float* target) { SD_KERNEL_ACQUIRE;
    constexpr size_t K = M::top_k;
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    selected += size_t(blockIdx.y) * K; probabilities += size_t(blockIdx.y) * (K + 1); input += size_t(blockIdx.y) * input_stride;
    target += size_t(blockIdx.y) * hybrid_row_floats;
    if (i < K) {
        target[i] = float(selected[i]);
        target[hybrid_export_flags + i] = groups[selected[i]].weights[0].data ? 1.0f : expert_source<M>(groups, selected, i, 0, plan) ? 2.0f : 0.0f;
    }
    if (i < K + 1) target[16 + i] = probabilities[i];
    if (i < M::hidden) target[32 + i] = input[i];
}
#if defined(__HIPCC__)
// Graph-safe completion signal: each replay advances a device counter and copies
// it after the exported data, so the host waits for exactly this layer's export.
// `timed`: the layer has a start in clock[0] (the span's first layer has none).
__global__ void hybrid_tick(uint32_t* counter, volatile uint32_t* published, uint64_t* clock, bool timed, volatile int32_t* need,
                            const int32_t* selected, const MoeGroup* groups, uint32_t rows, volatile int32_t* histogram) { SD_KERNEL_ACQUIRE;
    // (HIP's finish reads the result in place, so the host always has a route to wait for)
    (void)selected; (void)groups; (void)rows; (void)histogram;
    *need = 1;
    const uint64_t now = await_clock();
    if (timed) clock[2] += now - clock[0];
    clock[1] = now;
    __threadfence_system();
    *published = ++*counter;
    __threadfence_system();
}
#else
// The layer's staging plan, formed by a block, a thread a route (forty at most): the misses, the first route to name each missed expert and the slots in the
// order of those firsts come from shared memory in three barriers, where one thread walking the routes took a dependent load a route (about 0.4 us each,
// 16 us a layer of four rows). The values are those a walk in route order forms: with `staged`, if the pass misses no more than `cap` distinct experts each
// gets a staging slot, in the order the rows' routes meet it (a later route to it, of any row, the same slot), and the host has no route in the layer; with
// more, none is staged and the CPU takes them all (staging costs the GPU about 95 us an expert, in series, where the CPU computes a layer's misses in
// parallel: it wins with a few, loses with many). The plan goes to `assign` (a slot, or -1, for each route) and to `stage_list` (the experts by slot), and
// the export's mark of each route that has a slot becomes 2 (the router exported 0 for every missed one): the host computes the ones left at 0. Without
// `staged`, whether the host has a route (a missed one) is all that is formed. The layer passes are counted by how many distinct experts they miss (none,
// one, ... five or more: DS41_PROFILE=hc reports them). With `check` (hc) the plan is held against a walk of the routes in order, in the same pass; the
// differences are counted at `bad`.
// (a row's M::top_k routes, a route r of the rows at r / top_k, r % top_k; room for hybrid_rows rows of ten, Qwen3.8's)
template<class M>
__device__ void hybrid_plan_block(const int32_t* selected, const MoeGroup* groups, uint32_t rows, uint32_t cap, bool staged, int32_t* assign, int32_t* stage_list,
                                  int32_t* stage_count, volatile float* target, volatile int32_t* need, volatile int32_t* histogram, bool check,
                                  volatile int32_t* bad, const float* activation, size_t activation_stride) {
    constexpr uint32_t K = uint32_t(M::top_k), H = uint32_t(M::hidden);
    __shared__ int32_t shared_expert[40], shared_first[40], shared_rank[40];
    const uint32_t routes = rows * K, route = threadIdx.x;
    int32_t expert = -1;
    if (route < routes) {
        const int32_t selected_expert = selected[route];
        if (!groups[selected_expert].weights[0].data) expert = selected_expert;
        shared_expert[route] = expert;
    }
    __syncthreads();
    // (a missed route is a first when no route before it names its expert)
    int32_t first_route = -1, first = 0;
    if (route < routes && expert >= 0) {
        first_route = int32_t(route);
        for (uint32_t j = 0; j < route; ++j)
            if (shared_expert[j] == expert) { first_route = int32_t(j); break; }
        first = first_route == int32_t(route);
    }
    if (route < routes) shared_first[route] = first;
    __syncthreads();
    uint32_t used = 0, rank = 0;
    for (uint32_t j = 0; j < routes; ++j) {
        if (j == route) rank = used;
        used += shared_first[j];
    }
    if (route < routes && first) shared_rank[route] = int32_t(rank);
    __syncthreads();
    const bool stage = staged && used <= cap;
    if (route < routes && staged) {
        const int32_t slot = stage && expert >= 0 ? shared_rank[first_route] : -1;
        assign[route] = slot;
        if (slot >= 0) target[size_t(route / K) * hybrid_row_floats + hybrid_export_flags + route % K] = 2.0f;
        if (stage && first) stage_list[rank] = expert;
    }
    // (the activation, for the host's own routes: where it has none it reads nothing of it)
    const bool host_routes = used && !stage;
    if (activation && host_routes)
        for (uint32_t i = threadIdx.x; i < rows * (H / 4); i += blockDim.x) {
            const uint32_t row = i / (H / 4), k = i % (H / 4);
            reinterpret_cast<float4*>(const_cast<float*>(target) + size_t(row) * hybrid_row_floats + 32)[k] =
                reinterpret_cast<const float4*>(activation + size_t(row) * activation_stride)[k];
        }
    __threadfence();
    __syncthreads();
    if (threadIdx.x) return;
    histogram[used < 5 ? used : 5] += 1;
    if (staged) *stage_count = stage ? int32_t(used) : 0;
    // (the CPU's distinct experts in this layer, 0 where it has none: the next layer's await waits for its result where it has any, and
    // the next layer's operands are read into L2 where it has two or more, hybrid_l2_ahead)
    *need = (used && !stage) ? int32_t(used) : 0;
    if (check) {
        // Reuse dead shared_expert[40] (only threadIdx.x == 0 runs here after __syncthreads()) to avoid a 160-byte local stack frame for all threads.
        int32_t* list = shared_expert;
        uint32_t listed = 0;
        for (uint32_t i = 0; i < routes; ++i) {
            const int32_t e = selected[i];
            if (groups[e].weights[0].data) continue;
            bool seen = false;
            for (uint32_t j = 0; j < listed && !seen; ++j) seen = list[j] == e;
            if (!seen) list[listed++] = e;
        }
        const bool whole = staged && listed <= cap;
        uint32_t differing = listed != used;
        if (staged) {
            for (uint32_t i = 0; i < routes; ++i) {
                const int32_t e = selected[i];
                int32_t slot = -1;
                if (whole && !groups[e].weights[0].data)
                    for (uint32_t j = 0; j < listed; ++j)
                        if (list[j] == e) { slot = int32_t(j); break; }
                differing += *reinterpret_cast<volatile int32_t*>(assign + i) != slot;
                differing += (target[size_t(i / K) * hybrid_row_floats + hybrid_export_flags + i % K] == 2.0f) != (slot >= 0);
            }
            for (uint32_t j = 0; whole && j < listed; ++j) differing += *reinterpret_cast<volatile int32_t*>(stage_list + j) != list[j];
            differing += *reinterpret_cast<volatile int32_t*>(stage_count) != int32_t(whole ? listed : 0);
        }
        differing += *need != int32_t((listed && !whole) ? listed : 0);
        if (activation && host_routes)
            for (uint32_t i = 0; i < rows * H; ++i)
                differing += target[size_t(i / H) * hybrid_row_floats + 32 + i % H] != activation[size_t(i / H) * activation_stride + i % H];
        if (differing) atomicAdd(const_cast<int32_t*>(bad), int32_t(differing));
    }
}
// Graph-safe completion signal: each replay advances a device counter and copies it after the exported data, so the host waits for exactly this layer's
// export. `timed`: the layer has a start in clock[0] (the span's first layer has none). The count is published after one system fence that orders the
// export before it; the count itself needs none after it (the kernel's end sends it).
__device__ __forceinline__ void hybrid_publish_count(uint32_t* counter, volatile uint32_t* published, uint64_t* clock, bool timed) {
    const uint64_t now = await_clock();
    if (timed) clock[2] += now - clock[0];
    clock[1] = now;
    __threadfence_system();
    *published = ++*counter;
}
template<class M>
__global__ void hybrid_tick(uint32_t* counter, volatile uint32_t* published, uint64_t* clock, bool timed, volatile int32_t* need,
                            const int32_t* selected, const MoeGroup* groups, uint32_t rows, volatile int32_t* histogram, bool check, volatile int32_t* bad,
                            volatile float* target, const float* activation, size_t activation_stride) {
    SD_KERNEL_ACQUIRE;
    hybrid_plan_block<M>(selected, groups, rows, 0, false, nullptr, nullptr, nullptr, target, need, histogram, check, bad, activation, activation_stride);
    if (threadIdx.x) return;
    hybrid_publish_count(counter, published, clock, timed);
}
template<class M>
__global__ void hybrid_tick_plan(uint32_t* counter, volatile uint32_t* published, uint64_t* clock, bool timed, const int32_t* selected,
                                 const MoeGroup* groups, uint32_t rows, uint32_t cap, int32_t* assign, int32_t* stage_list,
                                 int32_t* stage_count, volatile float* target, volatile int32_t* need, volatile int32_t* histogram, bool check,
                                 volatile int32_t* bad, const float* activation, size_t activation_stride) { SD_KERNEL_ACQUIRE;
    hybrid_plan_block<M>(selected, groups, rows, cap, true, assign, stage_list, stage_count, target, need, histogram, check, bad, activation, activation_stride);
    if (threadIdx.x) return;
    hybrid_publish_count(counter, published, clock, timed);
}
#endif
// A row's four streams (4 x hidden) plus the mix (after its hidden mixed values) times the GPU's and the CPU's sums. A thread takes four columns
// of all four streams, so each of the CPU's sums is read once, four in one load: unstaged, they are read across the bus from the pinned
// exchange, where a thread a value of each stream had read every value four times and taken a Windows layer ~13 us. Grid hidden / 256
// (hybrid_finish_threads a block) by the rows; every row 16-byte aligned.
constexpr unsigned hybrid_finish_threads = 64;
template<class M>
__global__ void __launch_bounds__(hybrid_finish_threads) hybrid_finish(float* hidden, const float* mixed, size_t mixed_stride, const float* gpu,
                                                                   const float* cpu, size_t cpu_stride, uint64_t* clock) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden;
    static_assert(H % (4 * hybrid_finish_threads) == 0, "whole blocks of four columns");
    const size_t column = (size_t(blockIdx.x) * hybrid_finish_threads + threadIdx.x) * 4;
    if (column == 0 && blockIdx.y == 0) clock[0] = await_clock();
    hidden += size_t(blockIdx.y) * 4 * H; mixed += size_t(blockIdx.y) * mixed_stride; gpu += size_t(blockIdx.y) * H;
    cpu += size_t(blockIdx.y) * cpu_stride;
    const float4 own = *reinterpret_cast<const float4*>(gpu + column), host = *reinterpret_cast<const float4*>(cpu + column);
    const float4 sum = make_float4(own.x + host.x, own.y + host.y, own.z + host.z, own.w + host.w);
    #pragma unroll
    for (size_t stream = 0; stream < 4; ++stream) {
        const float mix = mixed[H + stream];
        float4* at = reinterpret_cast<float4*>(hidden + stream * H + column);
        float4 value = *at;
        value.x += mix * sum.x; value.y += mix * sum.y; value.z += mix * sum.z; value.w += mix * sum.w;
        *at = value;
    }
}
// Graph-safe wait for the host's CPU result of the previous layer (one block): each
// replay advances the awaited count and spins until the host has
// published as many results, optionally copying the result to device memory. After
// `timeout` ticks (~1 s under Windows' 2 s kernel watchdog, 10 s elsewhere) it gives up
// and marks the failure for the host instead of hanging the device; the layer's output is
// then void.
// hybrid_await_past_deadline: a wait gives up only on a count read after its deadline. Most of a spin is the read of the host's count over
// the bus, and a GPU held off the device meanwhile (WDDM pages VRAM when it runs short) comes back to compare the count it read before
// with a clock past the deadline: the host had long published (an RTX 5070 Ti at an automatic 12.4 GiB of 16 with 2.3 GiB taken by other
// programs failed its first request so, the host's last CPU step 0 ms and its slowest 6 ms, 46 of 47 results published; an RTX 4060 PC at
// 5.07 to 5.5 GiB of 8, five times in one day, never at 4.57).
// (M: the result's row of M::hidden values)
template<class M>
__global__ void hybrid_await(volatile uint32_t* counters, const volatile float* result, float* target, uint64_t timeout,
                             const volatile int32_t* need, volatile uint32_t* awaited, volatile uint32_t* device_failed) { SD_KERNEL_ACQUIRE;
    __shared__ uint32_t ready, none;
    if (threadIdx.x == 0) {
        ready = *device_failed == 0;
#if defined(__HIPCC__)
        (void)awaited;
        const uint32_t expected = counters[hybrid_awaited_slot] + 1;
        counters[hybrid_awaited_slot] = expected;
        const uint64_t start = await_clock();
        // A layer whose routes the GPU holds or stages has no CPU result: its next layer does not wait for the host's work on it, only
        // for the host to have read the export of the layer before it, whose place the next export takes (hybrid_slot_floats).
        none = *need == 0;
        const uint32_t wanted = none ? expected - 1 : expected;
        uint32_t spin = 0;
        while (ready && int32_t(counters[hybrid_published_slot] - wanted) < 0) {
            // The host can cancel a wait after entry; keep its clock deadline checked every spin.
            if ((++spin & 255) == 0 && counters[hybrid_await_failed_slot]) {
                ready = 0; break;
            }
            if (await_clock() - start > timeout) {
                // (the count is read again past the deadline: hybrid_await_past_deadline)
                if (int32_t(counters[hybrid_published_slot] - wanted) < 0) ready = 0;
                else counters[hybrid_await_late_slot] = counters[hybrid_await_late_slot] + 1;
                break;
            }
            __builtin_amdgcn_s_sleep(2);
        }
        __threadfence_system();
#else
        // The awaits of the span are counted on the device (the host counts its publishes from the span's start). A layer with no CPU result is waited for
        // by nothing: its export has a place of its own (hybrid_slot_of), and a healthy wait touches no host memory.
        const uint32_t expected = *awaited + 1;
        *awaited = expected;
        none = *need == 0;
        if (!none) {
            const uint64_t start = await_clock();
            uint32_t spin = 0;
            while (ready && int32_t(counters[hybrid_published_slot] - expected) < 0) {
                if ((++spin & 255) == 0 && counters[hybrid_await_failed_slot]) {
                    ready = 0; break;
                }
                if (await_clock() - start > timeout) {
                    // (the count is read again past the deadline: hybrid_await_past_deadline)
                    if (int32_t(counters[hybrid_published_slot] - expected) < 0) ready = 0;
                    else counters[hybrid_await_late_slot] = counters[hybrid_await_late_slot] + 1;
                    break;
                }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(256);
#endif
            }
            __threadfence_system();
        }
#endif
        if (!ready) {
            // The host may have cleared its flag at a span boundary; an earlier device failure must be reported again, even with no CPU route.
            *device_failed = 1;
            counters[hybrid_await_failed_slot] = 1;
            __threadfence_system();
        }
    }
    __syncthreads();
#if defined(__HIPCC__)
    // Fine-grained HIP exchange memory can be read directly by hybrid_finish;
    // a null target requests the wait alone, avoiding a separate staging copy.
    if (target)
        for (size_t i = threadIdx.x; i < M::hidden; i += blockDim.x) target[i] = ready && !none ? result[i] : 0.0f;
#else
    // Uncached 16-byte reads, all in flight at once (volatile scalar reads serialize).
    const float4* source = reinterpret_cast<const float4*>(const_cast<const float*>(result));
    for (size_t i = threadIdx.x; i < M::hidden / 4; i += blockDim.x)
        reinterpret_cast<float4*>(target)[i] = ready && !none ? __ldcv(source + i) : make_float4(0, 0, 0, 0);
#endif
}
#if !defined(__HIPCC__)
// The later rows' CPU results to device memory, once hybrid_await has seen them all published: rows of M::hidden values, M::hidden apart.
template<class M>
__global__ void hybrid_stage(const volatile float* result, float* target, const volatile int32_t* need) {
    result += size_t(blockIdx.y) * hybrid_row_floats; target += size_t(blockIdx.y) * M::hidden;
    const float4* source = reinterpret_cast<const float4*>(const_cast<const float*>(result));
    const bool none = *need == 0;
    for (size_t i = threadIdx.x; i < M::hidden / 4; i += blockDim.x) reinterpret_cast<float4*>(target)[i] = none ? make_float4(0, 0, 0, 0) : __ldcv(source + i);
}
// Fused graph-safe wait + uncached PCIe host-result read + residual update (CUDA):
// replaces hybrid_await + hybrid_stage + hybrid_finish (2-3 launches and a d.cpu_partial VRAM round-trip)
// with one 512-thread block, issuing all rows' PCIe __ldcv loads upfront when H / 4 == 512 and steps <= 4
// so multi-row PCIe latency overlaps while preserving bit-exact residual arithmetic, hybrid_clock[0], and timeout semantics.
template<class M>
__global__ void __launch_bounds__(512) hybrid_await_finish(
    volatile uint32_t* counters, const volatile float* result, uint64_t timeout,
    const volatile int32_t* need, volatile uint32_t* awaited, volatile uint32_t* device_failed,
    float* hidden, const float* mixed, size_t mixed_stride, const float* gpu,
    size_t steps, uint64_t* clock) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, H4 = H / 4;
    static_assert(H % 4 == 0, "hidden width must be 16-byte aligned");
    __shared__ uint32_t ready, none;
    if (threadIdx.x == 0) {
        ready = *device_failed == 0;
        const uint32_t expected = *awaited + 1;
        *awaited = expected;
        none = *need == 0;
        if (!none) {
            const uint64_t start = await_clock();
            uint32_t spin = 0;
            while (ready && int32_t(counters[hybrid_published_slot] - expected) < 0) {
                if ((++spin & 255) == 0 && counters[hybrid_await_failed_slot]) {
                    ready = 0; break;
                }
                if (await_clock() - start > timeout) {
                    if (int32_t(counters[hybrid_published_slot] - expected) < 0) ready = 0;
                    else counters[hybrid_await_late_slot] = counters[hybrid_await_late_slot] + 1;
                    break;
                }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(256);
#endif
            }
            __threadfence_system();
        }
        if (!ready) {
            *device_failed = 1;
            counters[hybrid_await_failed_slot] = 1;
            __threadfence_system();
        }
        clock[0] = await_clock();
    }
    __syncthreads();
    const bool read_host = ready && !none;
    if constexpr (H4 == 512) {
        if (steps <= 4) {
            const size_t col4 = threadIdx.x, col = col4 * 4;
            float4 hosts[4];
            if (read_host) {
                #pragma unroll
                for (size_t row = 0; row < 4; ++row) {
                    if (row < steps) {
                        const float4* c_row = reinterpret_cast<const float4*>(const_cast<const float*>(result + row * hybrid_row_floats));
                        hosts[row] = __ldcv(c_row + col4);
                    }
                }
            }
            for (size_t row = 0; row < steps; ++row) {
                float* h_row = hidden + row * 4 * H;
                const float* m_row = mixed + row * mixed_stride;
                const float* g_row = gpu + row * H;
                const float4 own = *reinterpret_cast<const float4*>(g_row + col);
                const float4 host = read_host ? hosts[row] : make_float4(0, 0, 0, 0);
                const float4 sum = make_float4(own.x + host.x, own.y + host.y, own.z + host.z, own.w + host.w);
                const float mix0 = m_row[H + 0], mix1 = m_row[H + 1], mix2 = m_row[H + 2], mix3 = m_row[H + 3];
                float4* at0 = reinterpret_cast<float4*>(h_row + 0 * H + col);
                float4* at1 = reinterpret_cast<float4*>(h_row + 1 * H + col);
                float4* at2 = reinterpret_cast<float4*>(h_row + 2 * H + col);
                float4* at3 = reinterpret_cast<float4*>(h_row + 3 * H + col);
                float4 v0 = *at0, v1 = *at1, v2 = *at2, v3 = *at3;
                v0.x += mix0 * sum.x; v0.y += mix0 * sum.y; v0.z += mix0 * sum.z; v0.w += mix0 * sum.w;
                v1.x += mix1 * sum.x; v1.y += mix1 * sum.y; v1.z += mix1 * sum.z; v1.w += mix1 * sum.w;
                v2.x += mix2 * sum.x; v2.y += mix2 * sum.y; v2.z += mix2 * sum.z; v2.w += mix2 * sum.w;
                v3.x += mix3 * sum.x; v3.y += mix3 * sum.y; v3.z += mix3 * sum.z; v3.w += mix3 * sum.w;
                *at0 = v0; *at1 = v1; *at2 = v2; *at3 = v3;
            }
            return;
        }
    }
    for (size_t row = 0; row < steps; ++row) {
        float* h_row = hidden + row * 4 * H;
        const float* m_row = mixed + row * mixed_stride;
        const float* g_row = gpu + row * H;
        const float4* c_row = reinterpret_cast<const float4*>(const_cast<const float*>(result + row * hybrid_row_floats));
        const float mix0 = m_row[H + 0], mix1 = m_row[H + 1], mix2 = m_row[H + 2], mix3 = m_row[H + 3];
        for (size_t col4 = threadIdx.x; col4 < H4; col4 += blockDim.x) {
            const size_t col = col4 * 4;
            const float4 own = *reinterpret_cast<const float4*>(g_row + col);
            const float4 host = read_host ? __ldcv(c_row + col4) : make_float4(0, 0, 0, 0);
            const float4 sum = make_float4(own.x + host.x, own.y + host.y, own.z + host.z, own.w + host.w);
            float4* at0 = reinterpret_cast<float4*>(h_row + 0 * H + col);
            float4* at1 = reinterpret_cast<float4*>(h_row + 1 * H + col);
            float4* at2 = reinterpret_cast<float4*>(h_row + 2 * H + col);
            float4* at3 = reinterpret_cast<float4*>(h_row + 3 * H + col);
            float4 v0 = *at0, v1 = *at1, v2 = *at2, v3 = *at3;
            v0.x += mix0 * sum.x; v0.y += mix0 * sum.y; v0.z += mix0 * sum.z; v0.w += mix0 * sum.w;
            v1.x += mix1 * sum.x; v1.y += mix1 * sum.y; v1.z += mix1 * sum.z; v1.w += mix1 * sum.w;
            v2.x += mix2 * sum.x; v2.y += mix2 * sum.y; v2.z += mix2 * sum.z; v2.w += mix2 * sum.w;
            v3.x += mix3 * sum.x; v3.y += mix3 * sum.y; v3.z += mix3 * sum.z; v3.w += mix3 * sum.w;
            *at0 = v0; *at1 = v1; *at2 = v2; *at3 = v3;
        }
    }
}
#endif
// (d.cpu_partial: the rows' CPU results, M::hidden apart, then the plan's room after room for Qwen3.8's, the widest)
inline int32_t* hybrid_plan_room(const Device& d) { return reinterpret_cast<int32_t*>(d.cpu_partial + hybrid_rows * Qwen38::hidden); }
constexpr size_t hybrid_plan_awaited = 90;   // CUDA: the span's awaits so far, uint32 (hybrid_await)
inline uint32_t* hybrid_awaited(const Device& d) { return reinterpret_cast<uint32_t*>(hybrid_plan_room(d) + hybrid_plan_awaited); }
#if defined(__HIPCC__)
#define HYBRID_AWAITED(d) (static_cast<volatile uint32_t*>(nullptr))
#else
#define HYBRID_AWAITED(d) (reinterpret_cast<volatile uint32_t*>(hybrid_awaited(d)))
#endif
// Host side of hybrid_await for one span. HIP resumes from its mapped awaited count;
// CUDA resets its device count at the idle span boundary. A span that unwinds still publishes every
// result its launched graphs await, then drains the stream.
struct HybridWaitTimeout : std::runtime_error {
    HybridWaitTimeout() : std::runtime_error("hybrid CPU result was not published in time") {}
};
// Development fault injection, consumed only at the host's checked wait boundary.
std::atomic<uint64_t> test_hybrid_timeouts{0};

struct HybridAwait {
    Device& d;
    volatile uint32_t* counters;
    uint32_t launched = 0, published = 0;
    bool timed_out = false;
    const int unwinding = std::uncaught_exceptions();
    explicit HybridAwait(Device& device, bool active = true)
        : d(device), counters(reinterpret_cast<volatile uint32_t*>(device.exchange + hybrid_sequence_slot)) {
#if defined(__HIPCC__)
        if (active) counters[hybrid_published_slot] = counters[hybrid_awaited_slot];
#else
        if (active) {
            // (the span's awaits and publishes are both counted from 0; the stream is idle, the reset is stream-ordered before the first await)
            counters[hybrid_published_slot] = 0;
            check(hipMemsetAsync(hybrid_awaited(device), 0, 4, device.stream));
        }
#endif
        counters[hybrid_await_failed_slot] = 0;
        d.span_call_ns = d.span_cpu_ns = d.span_export_ns = 0;
        d.span_call = "none";
        d.span_layer = SIZE_MAX;
        // (waits the spans before found past their deadline with the result there: the GPU was held off, and the request went on)
        const uint32_t late = counters[hybrid_await_late_slot];
        if (late != d.late_seen) {
            d.late_waits += uint32_t(late - d.late_seen);
            d.late_seen = late;
            const auto now = std::chrono::steady_clock::now();
            if (d.late_told == std::chrono::steady_clock::time_point{} || now - d.late_told >= std::chrono::seconds(10)) {
                d.late_told = now;
                std::fprintf(stderr, "Straydog GPU wait: GPU %d's wait passed its deadline and found the host's result there, %llu times in all "
                                     "(the GPU was held off meanwhile, as when VRAM runs short; before, each stopped its request)\n",
                             d.ordinal, static_cast<unsigned long long>(d.late_waits));
            }
        }
    }
    void publish() {
        std::atomic_thread_fence(std::memory_order_release);
        counters[hybrid_published_slot] = counters[hybrid_published_slot] + 1;
        ++published;
    }
    void check_failed() {
        uint64_t left = test_hybrid_timeouts.load();
        while (left && !test_hybrid_timeouts.compare_exchange_weak(left, left - 1)) {}
        if (left) {
            counters[hybrid_await_failed_slot] = 1;
            std::atomic_thread_fence(std::memory_order_release);
        }
        if (counters[hybrid_await_failed_slot]) {
            timed_out = true;
            throw HybridWaitTimeout();
        }
    }
    ~HybridAwait() {
        if (std::uncaught_exceptions() == unwinding) return;
        while (published < launched) publish();
        // A timeout is drained with checked errors by its C ABI catch. The first
        // CUDA/HIP failure must reach that catch instead of being discarded here.
        if (!timed_out) {
            const hipError_t drained=hipStreamSynchronize(d.stream);
            if (drained!=hipSuccess) d.span_drain_error=drained;
            cleanup(drained);
        }
    }
};

// Single-token GPU part, split so the host can start its experts as soon as the
// routing and activation are exported while the GPU evaluates resident experts.
struct HybridScratch { float *gate_up, *product, *outputs, *probabilities; int32_t* selected; };
// (token_moe's layout)
template<class M>
HybridScratch hybrid_scratch(ResidentMoe& plan, size_t rows) {
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const size_t routes = rows * (K + 1);
    HybridScratch s{};
    s.gate_up = plan.workspace; s.product = s.gate_up + routes * 2 * F;
    s.outputs = s.product + routes * F; s.probabilities = s.outputs + routes * H;
    s.selected = reinterpret_cast<int32_t*>(s.probabilities + routes) + routes;
    return s;
}
// Whether this layer's missed routes go to the staging plan (hybrid_tick_plan), CUDA's: its banks are mapped, the level is above 0 and the staging slots
// and the plan's room exist. The plan is in the tail of d.cpu_partial after the rows' results: assign[40], stage_list[32], stage_count.
inline bool hybrid_staged(const Device& d, const ResidentMoe& plan) {
#if !defined(__HIPCC__)
    return plan.mapped[0] && hybrid_level(d, plan) && d.slots.base && d.slots.stage >= 2 && d.cpu_partial;
#else
    (void)d; (void)plan;
    return false;
#endif
}
constexpr size_t hybrid_plan_list = 40, hybrid_plan_count = 72, hybrid_plan_need = 73;
// (an interleaved verification's second group of rows has a need of its own: its tick runs before the first group's next await reads that one)
constexpr size_t hybrid_plan_group_need = 91;
inline int32_t* hybrid_need(const Device& d) { return hybrid_plan_room(d) + hybrid_plan_need; }
inline int32_t* hybrid_need(const Device& d, size_t group) { return hybrid_plan_room(d) + (group ? hybrid_plan_group_need : hybrid_plan_need); }
// DS41_PROFILE=hc counts: the layer passes by how many distinct experts they miss (none ... five or more), the MTP layer's apart from the model's (the room's
// ints 74 ... 79 and 84 ... 89; 80 is the count of staged bytes differing from the bank's).
constexpr size_t hybrid_plan_histogram = 74, hybrid_plan_draft_histogram = 84, hybrid_plan_bad = 80, hybrid_plan_tick_bad = 81, hybrid_plan_overlap_bad = 82;
inline int32_t* hybrid_histogram(const Device& d, const ResidentMoe& plan) {
    return hybrid_plan_room(d) + (plan.drafter ? hybrid_plan_draft_histogram : hybrid_plan_histogram);
}
// `exporting`: for the router's mark of each route (a missed one is 0 then: hybrid_tick_plan makes the staged ones 2).
ExpertGemv hybrid_assist(const Device& d, const ResidentMoe& plan, bool exporting = false) {
    ExpertGemv assist{};
    for (size_t role = 0; role < 3; ++role) { assist.mapped[role] = plan.mapped[role]; assist.bytes[role] = plan.host_bytes[role]; }
    assist.assist = plan.mapped[0] ? hybrid_level(d, plan) : 0;
    if (hybrid_staged(d, plan)) {
        if (exporting) assist.assist = 0;
        else {
            assist.assign = hybrid_plan_room(d);
            assist.stage = expert_stage_pointer(d); assist.slot_bytes = d.slots.bytes;
        }
    }
    return assist;
}
#if !defined(__HIPCC__)
// A layer's router in one launch (CUDA): the router (experts rows of hidden values, BF16 or F32) and the shared expert's gate (one row), each on the
// lanes and in the order gemv() gives it, then the routing and the export in the last block to finish: every block stores its rows, fences
// and counts itself in, and the last block (which resets the count: a graph replays the launch) forms the top-k and the softmax and
// exports them. The scores land in d.output as the separate kernels leave them, and every value is the one those compute
// (hybrid_route_export_separate: gemv(), resident_route and hybrid_export), as tests/router_gpu.rs checks bit for bit.
struct HybridRouter { Matrix scores, gate; unsigned scores_lanes, gate_lanes, scores_waves; const float* router_bias; const uint8_t* active_mask; };
// gemv_rows<kind, 1> with a lane's units loaded all at once (ten at a time) and then summed in the order gemv_rows sums them: the loads of a
// row are independent, so the row costs a memory latency or two in place of one for every two units; every dot and every addition is the same.
template<int kind>
__device__ __forceinline__ void hybrid_router_rows(const Matrix& matrix, size_t first_row, unsigned lanes, const float* x, float* y) {
    const unsigned lane = threadIdx.x % 32, sub = lane % lanes;
    const size_t row = first_row + lane / lanes;
    const size_t units = matrix.cols / GemvFormat<kind>::elements;
    constexpr int batch = 10;
    float sum = 0;
    for (size_t first = sub; first < units; first += size_t(batch) * lanes) {
        float dots[batch];
        #pragma unroll
        for (int j = 0; j < batch; ++j) {
            const size_t unit = first + size_t(j) * lanes;
            dots[j] = 0;
            if (row < matrix.rows && unit < units) {
                float one[1];
                GemvFormat<kind>::template dots<1>(matrix.data + row * matrix.row_bytes, unit, x, 0, one);
                dots[j] = one[0];
            }
        }
        #pragma unroll
        for (int j = 0; j < batch; ++j)
            if (row < matrix.rows && first + size_t(j) * lanes < units) sum += dots[j];
    }
    for (unsigned offset = lanes / 2; offset; offset /= 2) sum += __shfl_xor(sum, offset, 32);
    if (sub == 0 && row < matrix.rows) gemv_store(matrix, row, 0, sum, y, 0, GemvResidual{});
}
__device__ __forceinline__ void hybrid_router_wave(const Matrix& matrix, size_t first_row, unsigned lanes, const float* x, float* y) {
    if (matrix.kind == 30) hybrid_router_rows<30>(matrix, first_row, lanes, x, y);
    else hybrid_router_rows<0>(matrix, first_row, lanes, x, y);
}
// blockIdx.y a row; 8 waves a block, the router's waves and then the gate's. The last block to finish takes the row's top-k (M::top_k: K) as
// resident_route does, by rank in place of rounds: a wave's 64 scores each count the scores of the wave that beat them (higher, or equal and a lower
// expert) and the K with fewer than K are its candidates, in order; the 8 K candidates count each other in the same way. Experts are ordered totally
// (no two alike), so the K and their order are the ones resident_route's rounds find; then the same softmax (every exp, the sum in order, every division).
template<class M>
__global__ void __launch_bounds__(256) hybrid_router(HybridRouter router, const float* input, size_t input_stride, float* scores,
                                                     int32_t* selected, float* probabilities, const MoeGroup* groups, ExpertGemv plan,
                                                     volatile float* target, uint32_t* counters, bool defer_activation) { SD_KERNEL_ACQUIRE;
    constexpr int K = int(M::top_k), C = 8 * K;
    static_assert(3 * C <= 256, "three threads count each candidate");
    __shared__ uint32_t last;
    __shared__ float candidate_value[C], top_value[K], weight[K];
    __shared__ int candidate_index[C], below[3][C], top_index[K];
    const size_t row = blockIdx.y, experts = router.scores.rows, stride = experts + 1;
    const size_t wave = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    const float* x = input + row * input_stride;
    float* y = scores + row * stride;
    // (candidates no score takes, as resident_route's masked ones)
    if (threadIdx.x < unsigned(C)) { candidate_value[threadIdx.x] = -INFINITY; candidate_index[threadIdx.x] = 0x7fffffff; }
    if (threadIdx.x < unsigned(K)) { top_value[threadIdx.x] = -INFINITY; top_index[threadIdx.x] = 0x7fffffff; }
    if (wave < router.scores_waves) hybrid_router_wave(router.scores, wave * (32 / router.scores_lanes), router.scores_lanes, x, y);
    else hybrid_router_wave(router.gate, (wave - router.scores_waves) * (32 / router.gate_lanes), router.gate_lanes, x, y);
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) {
        const bool done = atomicAdd(counters + row, 1u) == gridDim.x - 1;
        if (done) { counters[row] = 0; __threadfence(); }
        last = done;
    }
    __syncthreads();
    // (the activation to the host: the grid's first threads, a value each, as hybrid_export did)
    target += row * hybrid_row_floats;
    const auto activation = [&]() {
        for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < M::hidden; i += size_t(gridDim.x) * 256) target[32 + i] = x[i];
    };
    if (!last) { if (!defer_activation) activation(); return; }
    const unsigned lane = threadIdx.x % 32, own = threadIdx.x / 32;
    // a wave's 64 scores, two a lane (the scores another block stored: read at L2)
    const int index0 = int(own * 64 + lane), index1 = index0 + 32;
    const bool ok0 = size_t(index0) < experts && (!router.active_mask || router.active_mask[index0] != 0);
    const bool ok1 = size_t(index1) < experts && (!router.active_mask || router.active_mask[index1] != 0);
    const int id0 = ok0 ? index0 : 0x7fffffff, id1 = ok1 ? index1 : 0x7fffffff;
    const float value0 = ok0 ? (__ldcg(scores + row * stride + index0) + (router.router_bias ? router.router_bias[index0] : 0.0f)) : -INFINITY;
    const float value1 = ok1 ? (__ldcg(scores + row * stride + index1) + (router.router_bias ? router.router_bias[index1] : 0.0f)) : -INFINITY;
    int rank0 = 0, rank1 = 0;
    #pragma unroll 8
    for (unsigned s = 0; s < 32; ++s) {
        const float other0 = __shfl_sync(0xffffffffu, value0, s), other1 = __shfl_sync(0xffffffffu, value1, s);
        const int at0 = __shfl_sync(0xffffffffu, id0, s), at1 = __shfl_sync(0xffffffffu, id1, s);
        rank0 += int(route_better(other0, at0, value0, id0)) + int(route_better(other1, at1, value0, id0));
        rank1 += int(route_better(other0, at0, value1, id1)) + int(route_better(other1, at1, value1, id1));
    }
    if (ok0 && rank0 < K) { candidate_value[own * K + rank0] = value0; candidate_index[own * K + rank0] = id0; }
    if (ok1 && rank1 < K) { candidate_value[own * K + rank1] = value1; candidate_index[own * K + rank1] = id1; }
    __syncthreads();
    // the 8 K candidates, each counted by three threads over a third of them
    if (threadIdx.x < unsigned(3 * C)) {
        const unsigned who = threadIdx.x % C, part = threadIdx.x / C;
        const float mine = candidate_value[who]; const int at = candidate_index[who];
        int beat = 0;
        for (unsigned j = part; j < unsigned(C); j += 3) beat += int(route_better(candidate_value[j], candidate_index[j], mine, at));
        below[part][who] = beat;
    }
    __syncthreads();
    if (threadIdx.x < unsigned(C)) {
        const int rank = below[0][threadIdx.x] + below[1][threadIdx.x] + below[2][threadIdx.x];
        if (rank < K) { top_value[rank] = candidate_value[threadIdx.x]; top_index[rank] = candidate_index[threadIdx.x]; }
    }
    __syncthreads();
    // the softmax over the K (selection-only bias: compute gating probabilities from raw unpenalized scores)
    if (router.router_bias) {
        if (threadIdx.x < unsigned(K)) {
            const int expert = top_index[threadIdx.x];
            top_value[threadIdx.x] = unsigned(expert) < unsigned(experts) ? __ldcg(scores + row * stride + size_t(expert)) : -INFINITY;
        }
        __syncthreads();
        if (threadIdx.x < unsigned(K)) {
            float peak = top_value[0];
            for (size_t k = 1; k < size_t(K); ++k) peak = fmaxf(peak, top_value[k]);
            weight[threadIdx.x] = expf(top_value[threadIdx.x] - peak);
        }
    } else {
        if (threadIdx.x < unsigned(K)) weight[threadIdx.x] = expf(top_value[threadIdx.x] - top_value[0]);
    }
    __syncthreads();
    selected += row * K; probabilities += row * (K + 1);
    const size_t i = threadIdx.x;
    if (i < size_t(K)) {
        float sum = 0;
        for (size_t k = 0; k < size_t(K); ++k) sum += weight[k];
        const int expert = unsigned(top_index[i]) < unsigned(experts) ? top_index[i] : int(i);
        const float probability = weight[i] / sum;
        selected[i] = expert; probabilities[i] = probability;
        target[i] = float(expert); target[16 + i] = probability;
    } else if (i == size_t(K)) {
        const float gate = hc_sigmoid(__ldcg(scores + row * stride + experts));
        probabilities[K] = gate; target[16 + K] = gate;
    }
    __syncthreads();
    if (i < size_t(K)) target[hybrid_export_flags + i] = groups[selected[i]].weights[0].data ? 1.0f : expert_source<M>(groups, selected, i, 0, plan) ? 2.0f : 0.0f;
    if (!defer_activation) activation();
}
// Arguments for fusing hybrid_tick / hybrid_tick_plan into the single final block of hybrid_router_bf16_f32_256.
struct HybridTick {
    uint32_t* counter;
    volatile uint32_t* published;
    uint64_t* clock;
    int32_t* assign;
    int32_t* stage_list;
    int32_t* stage_count;
    volatile int32_t* need;
    volatile int32_t* histogram;
    volatile int32_t* bad;
    uint32_t cap;
    uint32_t direct_assist;
    uint8_t timed;
    uint8_t staged;
    uint8_t check;
};
// Specialized 256-expert BF16 router + F32 shared-gate kernel (16 blocks x 512 threads per row):
// - 16 uniform blocks (16 warps/block = 1 expert/warp, zero loop over rows, half the atomic contenders of 33 blocks).
// - Shared gate (1 x hidden F32) runs on warp 1 of the last block in parallel with warp 0's zero-syncthreads 8-round top-K,
//   eliminating the separate 33rd block and straggler imbalance while keeping every dot, reduction, tie-break and softmax bit-exact.
// - With FusedTick=true, the single final block across all rows also builds the staging plan, writes the host exchange (once,
//   so a single __threadfence_system orders all rows' mapped host stores), copies activations with all 512 threads, and publishes.
template<class M, bool FusedTick, int ScoreKind = 30>
__device__ __forceinline__ void hybrid_router_256_body(const uint8_t* __restrict__ w_scores, const uint8_t* __restrict__ w_gate,
                                                       const float* __restrict__ input, size_t input_stride, float* __restrict__ scores,
                                                       int32_t* __restrict__ selected, float* __restrict__ probabilities,
                                                       const MoeGroup* __restrict__ groups, ExpertGemv plan,
                                                       volatile float* target, uint32_t* counters, bool defer_activation,
                                                       HybridTick tick) {
    constexpr int E = 256, K = int(M::top_k);
    constexpr size_t H = M::hidden, stride = size_t(E) + 1u;
    constexpr size_t score_units = H / 8u / 32u;
    constexpr size_t gate_units = H / 4u / 32u;
    constexpr size_t gate_batch = (gate_units % 8u == 0u) ? 8u : 5u;
    static_assert(H % 256u == 0u && K <= 32 && (ScoreKind == 30 || ScoreKind == 0), "256-expert BF16/F32+F32 hybrid router");
    const size_t row = blockIdx.y;
    const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const float* x = input + row * input_stride;
    float* y = scores + row * stride;

    // 1. 16 warps compute 16 contiguous expert rows (identical load on all 16 blocks).
    const size_t erow = size_t(blockIdx.x) * 16u + warp;
    float sum = 0.0f;
    if constexpr (ScoreKind == 30) {
        const uint4* wptr = reinterpret_cast<const uint4*>(w_scores + erow * (H * 2u));
        uint4 q[score_units];
        #pragma unroll
        for (size_t j = 0; j < score_units; ++j) q[j] = wptr[lane + j * 32u];
        #pragma unroll
        for (size_t j = 0; j < score_units; ++j) {
            const size_t unit = lane + j * 32u;
            const float4 a = gemv_load4(x + unit * 8u);
            const float4 b = gemv_load4(x + unit * 8u + 4u);
            float d = __uint_as_float(q[j].x << 16) * a.x;
            d = fmaf(__uint_as_float(q[j].x & 0xffff0000u), a.y, d);
            d = fmaf(__uint_as_float(q[j].y << 16), a.z, d);
            d = fmaf(__uint_as_float(q[j].y & 0xffff0000u), a.w, d);
            d = fmaf(__uint_as_float(q[j].z << 16), b.x, d);
            d = fmaf(__uint_as_float(q[j].z & 0xffff0000u), b.y, d);
            d = fmaf(__uint_as_float(q[j].w << 16), b.z, d);
            d = fmaf(__uint_as_float(q[j].w & 0xffff0000u), b.w, d);
            sum += d;
        }
    } else {
        const float4* wptr = reinterpret_cast<const float4*>(w_scores + erow * (H * 4u));
        #pragma unroll
        for (size_t base = 0; base < gate_units; base += gate_batch) {
            float4 w[gate_batch];
            #pragma unroll
            for (size_t j = 0; j < gate_batch; ++j) w[j] = wptr[lane + (base + j) * 32u];
            #pragma unroll
            for (size_t j = 0; j < gate_batch; ++j) {
                const size_t unit = lane + (base + j) * 32u;
                const float4 a = gemv_load4(x + unit * 4u);
                sum += fmaf(w[j].x, a.x, fmaf(w[j].y, a.y, fmaf(w[j].z, a.z, w[j].w * a.w)));
            }
        }
    }
    for (unsigned off = 16u; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0u) y[erow] = sum;

    // 2. Single GPU-scope acquire-release barrier across the 16 blocks of this row.
    __shared__ uint32_t last;
    __syncthreads();
    if (t == 0u) {
        uint32_t prev;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(prev) : "l"(counters + row), "r"(1u) : "memory");
#else
        __threadfence();
        prev = atomicAdd(counters + row, 1u);
#endif
        const bool done = (prev == 15u);
        if (done) counters[row] = 0u;
        last = done;
    }
    __syncthreads();
    if constexpr (!FusedTick) {
        volatile float* row_target = target + row * hybrid_row_floats;
        if (!defer_activation) {
            for (size_t i = size_t(blockIdx.x) * 512u + t; i < H; i += 16u * 512u) row_target[32u + i] = x[i];
        }
    }
    if (!last) return;

    int32_t* row_selected = selected + row * size_t(K);
    float* row_probabilities = probabilities + row * size_t(K + 1);
    if (warp == 0u) {
        // Warp 0: zero-syncthreads 8-round warp argmax over all 256 scores, then exact-order softmax and export.
        float vals[8];
        int idxs[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            idxs[j] = j * 32 + int(lane);
            vals[j] = __ldcg(y + idxs[j]);
        }
        float top0 = 0.0f, my_v = 0.0f;
        int my_i = 0;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            float bv = vals[0];
            int bi = idxs[0];
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (route_better(vals[j], idxs[j], bv, bi)) { bv = vals[j]; bi = idxs[j]; }
            }
            float wv = bv;
            int wi = bi;
            #pragma unroll
            for (unsigned off = 16u; off; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (route_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
            }
            if (k == 0) top0 = wv;
            if (lane == unsigned(k)) { my_v = wv; my_i = wi; }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (idxs[j] == wi) { vals[j] = -INFINITY; idxs[j] = 0x7fffffff; }
            }
        }
        constexpr unsigned k_mask = (1u << K) - 1u;
        if (lane < unsigned(K)) {
            const float w = expf(my_v - top0);
            float wsum = 0.0f;
            #pragma unroll
            for (int k = 0; k < K; ++k) wsum += __shfl_sync(k_mask, w, k);
            const int expert = my_i;
            const float p = w / wsum;
            row_selected[lane] = expert;
            row_probabilities[lane] = p;
            if constexpr (!FusedTick) {
                volatile float* row_target = target + row * hybrid_row_floats;
                row_target[lane] = float(expert);
                row_target[16u + lane] = p;
                __syncwarp(k_mask);
                if (plan.assist) __threadfence_block();
                row_target[hybrid_export_flags + lane] = groups[expert].weights[0].data ? 1.0f : expert_source<M>(groups, row_selected, lane, 0, plan) ? 2.0f : 0.0f;
            }
        }
    } else if (warp == 1u) {
        // Warp 1: compute the shared-expert gate (1 x hidden F32) in parallel with Warp 0's top-K.
        const float4* gptr = reinterpret_cast<const float4*>(w_gate);
        float gsum = 0.0f;
        #pragma unroll
        for (size_t base = 0; base < gate_units; base += gate_batch) {
            float4 gw[gate_batch];
            #pragma unroll
            for (size_t j = 0; j < gate_batch; ++j) gw[j] = gptr[lane + (base + j) * 32u];
            #pragma unroll
            for (size_t j = 0; j < gate_batch; ++j) {
                const size_t unit = lane + (base + j) * 32u;
                const float4 a = gemv_load4(x + unit * 4u);
                gsum += fmaf(gw[j].x, a.x, fmaf(gw[j].y, a.y, fmaf(gw[j].z, a.z, gw[j].w * a.w)));
            }
        }
        for (unsigned off = 16u; off; off >>= 1) gsum += __shfl_xor(gsum, off, 32);
        if (lane == 0u) {
            y[E] = gsum;
            const float gate = hc_sigmoid(gsum);
            row_probabilities[K] = gate;
            if constexpr (!FusedTick) {
                target[row * hybrid_row_floats + 16u + K] = gate;
            }
        }
    }
    if constexpr (FusedTick) {
        __syncthreads();
        const uint32_t rows = gridDim.y;
        if (rows > 1u) {
            if (t == 0u) {
                uint32_t prev;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(prev) : "l"(counters + hybrid_rows), "r"(1u) : "memory");
#else
                __threadfence();
                prev = atomicAdd(counters + hybrid_rows, 1u);
#endif
                const bool done = (prev == rows - 1u);
                if (done) counters[hybrid_rows] = 0u;
                last = done;
            }
            __syncthreads();
            if (!last) return;
        }
        // Single final block for all rows: build the staging plan, write the host exchange, copy activations and publish.
        __shared__ int32_t shared_sel[40], shared_expert[40], shared_first[40], shared_rank[40], check_list[40];
        const uint32_t routes = rows * uint32_t(K);
        int32_t sel = -1, expert = -1;
        if (t < routes) {
            sel = (rows > 1u) ? __ldcg(selected + t) : selected[t];
            shared_sel[t] = sel;
            if (!groups[sel].weights[0].data) expert = sel;
            shared_expert[t] = expert;
            target[size_t(t / uint32_t(K)) * hybrid_row_floats + (t % uint32_t(K))] = float(sel);
        }
        if (t < rows * uint32_t(K + 1)) {
            const uint32_t pr = t / uint32_t(K + 1), pk = t % uint32_t(K + 1);
            target[size_t(pr) * hybrid_row_floats + 16u + pk] = (rows > 1u) ? __ldcg(probabilities + t) : probabilities[t];
        }
        __syncthreads();
        int32_t first_route = -1, first = 0;
        if (t < routes && expert >= 0) {
            first_route = int32_t(t);
            for (uint32_t j = 0u; j < t; ++j)
                if (shared_expert[j] == expert) { first_route = int32_t(j); break; }
            first = first_route == int32_t(t);
        }
        if (t < routes) shared_first[t] = first;
        __syncthreads();
        uint32_t used = 0u, rank = 0u;
        for (uint32_t j = 0u; j < routes; ++j) {
            if (j == t) rank = used;
            used += uint32_t(shared_first[j]);
        }
        if (t < routes && first) shared_rank[t] = int32_t(rank);
        __syncthreads();
        const bool stage = tick.staged && used <= tick.cap;
        if (t < routes) {
            int32_t slot = -1;
            if (tick.staged) {
                slot = stage && expert >= 0 ? shared_rank[first_route] : -1;
                tick.assign[t] = slot;
                if (stage && first) tick.stage_list[rank] = expert;
            }
            float flag = 1.0f;
            if (expert >= 0) {
                if (tick.staged) {
                    flag = slot >= 0 ? 2.0f : 0.0f;
                } else if (tick.direct_assist) {
                    uint32_t earlier = 0u, absent = 0u;
                    const uint32_t base = (t / uint32_t(K)) * uint32_t(K);
                    for (uint32_t j = 0u; j < uint32_t(K); ++j) {
                        const bool miss = shared_expert[base + j] >= 0;
                        absent += miss;
                        earlier += miss && (base + j < t);
                    }
                    const uint32_t share = min(tick.direct_assist, (5u * absent + 4u) / 12u);
                    flag = earlier < share ? 2.0f : 0.0f;
                } else {
                    flag = 0.0f;
                }
            }
            target[size_t(t / uint32_t(K)) * hybrid_row_floats + hybrid_export_flags + (t % uint32_t(K))] = flag;
        }
        const bool host_routes = used && !stage;
        if (host_routes) {
            for (uint32_t i = t; i < rows * (H / 4u); i += 512u) {
                const uint32_t r = i / (H / 4u), k = i % (H / 4u);
                reinterpret_cast<float4*>(const_cast<float*>(target) + size_t(r) * hybrid_row_floats + 32u)[k] =
                    reinterpret_cast<const float4*>(input + size_t(r) * input_stride)[k];
            }
        }
        __threadfence();
        __syncthreads();
        if (t) return;
        tick.histogram[used < 5u ? used : 5u] += 1;
        if (tick.staged) *tick.stage_count = stage ? int32_t(used) : 0;
        *tick.need = host_routes ? int32_t(used) : 0;
        if (tick.check) {
            uint32_t listed = 0u;
            for (uint32_t i = 0u; i < routes; ++i) {
                const int32_t e = shared_sel[i];
                if (groups[e].weights[0].data) continue;
                bool seen = false;
                for (uint32_t j = 0u; j < listed && !seen; ++j) seen = check_list[j] == e;
                if (!seen) check_list[listed++] = e;
            }
            const bool whole = tick.staged && listed <= tick.cap;
            uint32_t differing = listed != used;
            if (tick.staged) {
                for (uint32_t i = 0u; i < routes; ++i) {
                    const int32_t e = shared_sel[i];
                    int32_t slot = -1;
                    if (whole && !groups[e].weights[0].data)
                        for (uint32_t j = 0u; j < listed; ++j)
                            if (check_list[j] == e) { slot = int32_t(j); break; }
                    differing += *reinterpret_cast<volatile int32_t*>(tick.assign + i) != slot;
                    differing += (target[size_t(i / uint32_t(K)) * hybrid_row_floats + hybrid_export_flags + (i % uint32_t(K))] == 2.0f) != (slot >= 0);
                }
                for (uint32_t j = 0u; whole && j < listed; ++j) differing += *reinterpret_cast<volatile int32_t*>(tick.stage_list + j) != check_list[j];
                differing += *reinterpret_cast<volatile int32_t*>(tick.stage_count) != int32_t(whole ? listed : 0);
            }
            differing += *tick.need != int32_t((listed && !whole) ? listed : 0);
            if (host_routes)
                for (uint32_t i = 0u; i < rows * uint32_t(H); ++i)
                    differing += target[size_t(i / uint32_t(H)) * hybrid_row_floats + 32u + (i % uint32_t(H))] != input[size_t(i / uint32_t(H)) * input_stride + (i % uint32_t(H))];
            if (differing) atomicAdd(const_cast<int32_t*>(tick.bad), int32_t(differing));
        }
        hybrid_publish_count(tick.counter, tick.published, tick.clock, tick.timed != 0);
    }
}
template<class M, int ScoreKind = 30>
__global__ void __launch_bounds__(512) hybrid_router_256(const uint8_t* __restrict__ w_scores, const uint8_t* __restrict__ w_gate,
                                                         const float* __restrict__ input, size_t input_stride, float* __restrict__ scores,
                                                         int32_t* __restrict__ selected, float* __restrict__ probabilities,
                                                         const MoeGroup* __restrict__ groups, ExpertGemv plan,
                                                         volatile float* target, uint32_t* counters, bool defer_activation) { SD_KERNEL_ACQUIRE;
    const HybridTick no_tick{};
    hybrid_router_256_body<M, false, ScoreKind>(w_scores, w_gate, input, input_stride, scores, selected, probabilities, groups, plan, target, counters,
                                                defer_activation, no_tick);
}
template<class M, int ScoreKind = 30>
__global__ void __launch_bounds__(512) hybrid_router_publish_256(const uint8_t* __restrict__ w_scores, const uint8_t* __restrict__ w_gate,
                                                                 const float* __restrict__ input, size_t input_stride, float* __restrict__ scores,
                                                                 int32_t* __restrict__ selected, float* __restrict__ probabilities,
                                                                 const MoeGroup* __restrict__ groups, volatile float* target,
                                                                 uint32_t* counters, HybridTick tick) { SD_KERNEL_ACQUIRE;
    const ExpertGemv no_plan{};
    hybrid_router_256_body<M, true, ScoreKind>(w_scores, w_gate, input, input_stride, scores, selected, probabilities, groups, no_plan, target, counters,
                                               true, tick);
}
// The launch of hybrid_router for the router and the gate of `plan`; false (nothing launched) where gemv() would not run them as it does
// (other formats or shapes, misaligned input), and the separate kernels do.
template<class M>
bool hybrid_router_launch(Device& d, ResidentMoe& plan, const HybridScratch& s, const float* input, size_t rows, size_t input_stride, size_t slot = 0,
                          bool defer_activation = false) {
    const size_t experts = plan.experts;
    HybridRouter router{plan.weights[(experts + 1) * 3], plan.weights[(experts + 1) * 3 + 1], 0, 0, 0, plan.router_bias, plan.active_mask_dev};
    router.gate.output_offset = experts;
    const Matrix& scores = router.scores;
    const Matrix& gate = router.gate;
    if ((scores.kind != 30 && scores.kind != 0) || (gate.kind != 30 && gate.kind != 0) || scores.rows != experts || experts > 512 || gate.rows != 1 ||
        scores.cols != M::hidden || gate.cols != M::hidden || scores.input_offset || gate.input_offset || scores.output_offset ||
        !rows || rows > hybrid_rows || input_stride % 4)
        return false;
    router.scores_lanes = gemv_q8_lanes(d, scores, gemv_lanes(scores, input));
    router.gate_lanes = gemv_q8_lanes(d, gate, gemv_lanes(gate, input));
    if (!router.scores_lanes || !router.gate_lanes) return false;
    if (experts == 256 && !plan.router_bias && !plan.active_mask_dev && (scores.kind == 30 || scores.kind == 0) && gate.kind == 0 && router.scores_lanes == 32 && router.gate_lanes == 32 &&
        scores.row_bytes == M::hidden * (scores.kind == 30 ? 2u : 4u) && gate.row_bytes == M::hidden * 4u) {
        if (scores.kind == 30)
            hybrid_router_256<M, 30><<<dim3(16u, unsigned(rows)), 512, 0, d.stream>>>(
                scores.data, gate.data, input, input_stride, d.output, s.selected, s.probabilities,
                static_cast<const MoeGroup*>(plan.table), hybrid_assist(d, plan, true),
                d.exchange_device + slot * hybrid_slot_floats, d.flags + hybrid_router_counters, defer_activation);
        else
            hybrid_router_256<M, 0><<<dim3(16u, unsigned(rows)), 512, 0, d.stream>>>(
                scores.data, gate.data, input, input_stride, d.output, s.selected, s.probabilities,
                static_cast<const MoeGroup*>(plan.table), hybrid_assist(d, plan, true),
                d.exchange_device + slot * hybrid_slot_floats, d.flags + hybrid_router_counters, defer_activation);
        check(hipGetLastError());
        return true;
    }
    router.scores_waves = unsigned(gemv_waves(scores, router.scores_lanes));
    const size_t waves = router.scores_waves + gemv_waves(gate, router.gate_lanes);
    hybrid_router<M><<<dim3(unsigned((waves + 7) / 8), unsigned(rows)), 256, 0, d.stream>>>(
        router, input, input_stride, d.output, s.selected, s.probabilities, static_cast<const MoeGroup*>(plan.table), hybrid_assist(d, plan, true),
        d.exchange_device + slot * hybrid_slot_floats, d.flags + hybrid_router_counters, defer_activation);
    check(hipGetLastError());
    return true;
}
#endif
// The rows' routes and activations to the host: every row in one launch of each kernel, as moe_tokens_experts.
template<class M>
void hybrid_route_export_separate(Device& d, ResidentMoe& plan, const float* input, size_t rows = 1, size_t input_stride = M::hidden + 4, size_t slot = 0) {
    const size_t experts = plan.experts;
    const HybridScratch s = hybrid_scratch<M>(plan, rows);
    Matrix projections[2] = {plan.weights[(experts + 1) * 3], plan.weights[(experts + 1) * 3 + 1]};
    projections[1].output_offset = experts;
    gemv(d, projections, 2, input, d.output, rows, input_stride, experts + 1);
    launch_resident_route(M::id, unsigned(rows), d.stream, d.output, d.output + experts, experts, s.selected, s.probabilities, experts + 1, experts + 1, plan.router_bias, plan.active_mask_dev);
    hybrid_export<M><<<dim3(unsigned((M::hidden + 255) / 256), unsigned(rows)), 256, 0, d.stream>>>(s.selected, s.probabilities, input, input_stride,
                                                                 static_cast<const MoeGroup*>(plan.table), hybrid_assist(d, plan, true),
                                                                 d.exchange_device + slot * hybrid_slot_floats);
    check(hipGetLastError());
}
// (one kernel where the router's shapes allow it: CUDA's hybrid_router, else the three above)
// CUDA: with the router's one kernel the activation is not exported here: it goes to the host with the plan, and only where the host has a route (true is
// returned: hybrid_publish is to be given `input`). The host reads the activation for its own routes and for nothing else, and every byte exported is a
// byte the tick's fence has to see across the bus before the count is published.
template<class M>
bool hybrid_route_export(Device& d, ResidentMoe& plan, const float* input, size_t rows = 1, size_t input_stride = M::hidden + 4, size_t slot = 0) {
#if !defined(__HIPCC__)
    if (hybrid_router_launch<M>(d, plan, hybrid_scratch<M>(plan, rows), input, rows, input_stride, slot, true)) return true;
#endif
    hybrid_route_export_separate<M>(d, plan, input, rows, input_stride, slot);
    return false;
}
#if !defined(__HIPCC__)
// The experts a layer's GPU takes over the bus, copied into VRAM's staging slots by every thread at once: the experts of the plan (hybrid_tick_plan),
// each once. A kernel reads host memory as fast as it has loads in flight: 43 GB/s with all of these, 7 with few (a GEMV's lanes are taken to be the
// latter: unmeasured).
__global__ void hybrid_stage_assist(ExpertGemv plan, const int32_t* stage_list, const int32_t* stage_count) {
    const size_t step = size_t(gridDim.x) * blockDim.x, thread = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t count = *stage_count;
    for (int32_t slot = 0; slot < count; ++slot) {
        uint8_t* to = const_cast<uint8_t*>(plan.stage) + size_t(slot) * plan.slot_bytes;
        for (size_t role = 0; role < 3; ++role) {
            const uint4* from = reinterpret_cast<const uint4*>(plan.mapped[role] + size_t(stage_list[slot]) * plan.bytes[role]);
            uint4* into = reinterpret_cast<uint4*>(to);
            for (size_t i = thread; i < plan.bytes[role] / 16; i += step) into[i] = from[i];
            to += plan.bytes[role];
        }
    }
}
#endif
// DS41_PROFILE containing "hc": each staged expert's bytes are checked against the bank's (hybrid_stage_verify), and the counts are said when a span
// ends (hybrid_check_report): the differences found, and the layer passes by how many distinct experts they missed.
inline bool hybrid_check() {
    static const bool on = [] { const char* p = std::getenv("DS41_PROFILE"); return p && std::strstr(p, "hc"); }();
    return on;
}
#if !defined(__HIPCC__)
__global__ void hybrid_stage_verify(ExpertGemv plan, const int32_t* stage_list, const int32_t* stage_count, volatile int32_t* bad) {
    const size_t step = size_t(gridDim.x) * blockDim.x, thread = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t count = *stage_count;
    for (int32_t slot = 0; slot < count; ++slot) {
        const uint8_t* to = plan.stage + size_t(slot) * plan.slot_bytes;
        for (size_t role = 0; role < 3; ++role) {
            const uint4* from = reinterpret_cast<const uint4*>(plan.mapped[role] + size_t(stage_list[slot]) * plan.bytes[role]);
            const uint4* into = reinterpret_cast<const uint4*>(to);
            for (size_t i = thread; i < plan.bytes[role] / 16; i += step) {
                const uint4 a = from[i], b = into[i];
                if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) atomicAdd(const_cast<int32_t*>(bad), 1);
            }
            to += plan.bytes[role];
        }
    }
}
#endif
void hybrid_check_report(Device& d) {
    if (!hybrid_check() || !d.cpu_partial) return;
    // (per device, in the order the devices first report: the layers of one device's plan are the passes it counts)
    // (two devices' spans end on two threads where a read overlaps them: the list is taken under a lock)
    static std::mutex devices_lock;
    static std::vector<std::pair<const void*, uint64_t>> devices;
    size_t which = 0;
    uint64_t spans = 0;
    {
        std::lock_guard<std::mutex> hold(devices_lock);
        while (which < devices.size() && devices[which].first != d.cpu_partial) ++which;
        if (which == devices.size()) devices.emplace_back(d.cpu_partial, 0);
        spans = ++devices[which].second;
    }
    int32_t counts[7] = {}, draft[6] = {}, tick_bad = 0, overlap_bad = 0;
    download(d, counts, hybrid_plan_room(d) + hybrid_plan_histogram, 6 * 4);
    download(d, &counts[6], hybrid_plan_room(d) + hybrid_plan_bad, 4);
    download(d, &tick_bad, hybrid_plan_room(d) + hybrid_plan_tick_bad, 4);
    download(d, &overlap_bad, hybrid_plan_room(d) + hybrid_plan_overlap_bad, 4);
    download(d, draft, hybrid_plan_room(d) + hybrid_plan_draft_histogram, 6 * 4);
    if (spans == 1 || spans % 100 == 0 || counts[6] || tick_bad || overlap_bad)
        std::fprintf(stderr, "Straydog hybrid check: device %zu, %llu spans, staged bytes differing from the bank's: %d, tick plans differing from a walk of the routes in order: %d, overlapped layers' outputs differing from one launch's: %d; layer passes by distinct missed experts 0/1/2/3/4/5+: %d %d %d %d %d %d; the MTP layer's: %d %d %d %d %d %d\n",
                     which, (unsigned long long)spans, counts[6], tick_bad, overlap_bad, counts[0], counts[1], counts[2], counts[3], counts[4], counts[5],
                     draft[0], draft[1], draft[2], draft[3], draft[4], draft[5]);
}
#if !defined(__HIPCC__)
// How a staging layer overlaps its copy with its resident experts (hybrid_resident_experts): 1, the default, beside their gate and up; 2 (DS41_PROFILE
// containing "so2"), beside their down as well, two launches more; 0 ("so0"), none, the copy first in the device stream as before.
inline int hybrid_overlap() {
    static const int level = [] {
        const char* p = std::getenv("DS41_PROFILE");
        return p && std::strstr(p, "so0") ? 0 : p && std::strstr(p, "so2") ? 2 : 1;
    }();
    return level;
}
// DS41_PROFILE=hc: an overlapped layer's outputs against those of one launch for all its routes (the scratch after d.cpu_partial's room), bit for bit, for
// the routes the GPU evaluates and the shared expert.
template<class M>
__global__ void hybrid_check_outputs(const float* outputs, const float* reference, const int32_t* selected, const MoeGroup* groups, ExpertGemv plan,
                                     volatile int32_t* bad) {
    constexpr size_t H = M::hidden, K = M::top_k;
    const size_t row = blockIdx.y, column = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (column >= H) return;
    selected += row * K; outputs += row * (K + 1) * H; reference += row * (K + 1) * H;
    const ExpertRow staging{plan.stage, plan.assign ? plan.assign + row * K : nullptr};
    int32_t differing = 0;
    for (size_t route = 0; route < K + 1; ++route)
        if (route == K || expert_source<M>(groups, selected, route, 0, plan, staging))
            differing += __float_as_uint(outputs[route * H + column]) != __float_as_uint(reference[route * H + column]);
    if (differing) atomicAdd(const_cast<int32_t*>(bad), differing);
}
#endif
// The experts the GPU evaluates of the rows hybrid_route_export routed, the rows side by side.
// CUDA, a layer that stages (hybrid_staged): the copy of its staged experts (hybrid_stage_assist) goes to a stream of its own, forked from the device's after the
// tick, and the resident routes' experts (and the shared expert) run beside it; the staged routes' follow once it is joined, so that the layer takes the
// longer of the two and the staged experts' compute, not their sum. A launch's routes are chosen by ExpertGemv::only (1 resident, 2 staged): each route's
// tiles are the same tiles as in one launch for all, and moe_product forms the same products wherever it runs, so the sums are the same.
template<class M>
void hybrid_resident_experts(Device& d, ResidentMoe& plan, const float* input, float* partial, size_t rows = 1, size_t input_stride = M::hidden + 4) {
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const HybridScratch s = hybrid_scratch<M>(plan, rows);
    const size_t routes = rows * (K + 1);
    auto* groups = static_cast<MoeGroup*>(plan.table);
    const uint8_t* stage = nullptr;
    const int32_t* assign = nullptr;
    int overlap = 0;
#if !defined(__HIPCC__)
    if (hybrid_staged(d, plan)) {
        const ExpertGemv copy = hybrid_assist(d, plan);
        stage = copy.stage; assign = copy.assign;
        overlap = d.stage_stream && d.stage_fork && d.stage_join ? hybrid_overlap() : 0;
        hipStream_t copier = d.stream;
        if (overlap) {
            copier = d.stage_stream;
            check(hipEventRecord(d.stage_fork, d.stream));
            check(hipStreamWaitEvent(d.stage_stream, d.stage_fork, 0));
        }
        hybrid_stage_assist<<<64, 256, 0, copier>>>(copy, assign + hybrid_plan_list, assign + hybrid_plan_count);
        if (hybrid_check())
            hybrid_stage_verify<<<64, 256, 0, copier>>>(copy, assign + hybrid_plan_list, assign + hybrid_plan_count, hybrid_plan_room(d) + hybrid_plan_bad);
        if (overlap) check(hipEventRecord(d.stage_join, d.stage_stream));
    }
#endif
    if (overlap) {
#if !defined(__HIPCC__)
        // beside the copy: the resident routes' gate and up, and with level 2 their products and down
        const bool fused_gu_both =
            resident_expert_kq8_fused_takes<M>(d, plan, input, rows, input_stride, false, stage, d.slots.bytes, 1) &&
            resident_expert_kq8_fused_takes<M>(d, plan, input, rows, input_stride, false, stage, d.slots.bytes, 2);
        bool fused_gu1 = false;
        if (fused_gu_both) {
            fused_gu1 = resident_expert_kq8_fused_launch<M>(d, plan, groups, s.selected, input, s.product, rows, input_stride, (K + 1) * F, false,
                                                            stage, d.slots.bytes, assign, 1);
        } else {
            resident_expert_launch<M>(d, plan, groups, s.selected, false, input, s.gate_up, rows, input_stride, (K + 1) * 2 * F, false, stage, d.slots.bytes, assign, 1);
        }
        if (overlap >= 2) {
            if (!fused_gu1)
                launch_moe_product(M::id, unsigned((routes * F + 255) / 256), d.stream, s.gate_up, routes, s.product);
            if (!resident_expert_down_kq8_launch<M>(d, plan, groups, s.selected, s.product, s.outputs, rows, (K + 1) * F, (K + 1) * H,
                                                    stage, d.slots.bytes, assign, 1))
                resident_expert_launch<M>(d, plan, groups, s.selected, true, s.product, s.outputs, rows, (K + 1) * F, (K + 1) * H, false, stage, d.slots.bytes, assign, 1);
        }
        check(hipStreamWaitEvent(d.stream, d.stage_join, 0));
        // after it: the staged routes', and the products of all routes (the staged routes' gate and up are in now; the resident routes' products come out as before)
        if (fused_gu1) {
            resident_expert_kq8_fused_launch<M>(d, plan, groups, s.selected, input, s.product, rows, input_stride, (K + 1) * F, false,
                                                stage, d.slots.bytes, assign, 2);
        } else {
            resident_expert_launch<M>(d, plan, groups, s.selected, false, input, s.gate_up, rows, input_stride, (K + 1) * 2 * F, false, stage, d.slots.bytes, assign, 2);
            launch_moe_product(M::id, unsigned((routes * F + 255) / 256), d.stream, s.gate_up, routes, s.product);
        }
        if (!resident_expert_down_kq8_launch<M>(d, plan, groups, s.selected, s.product, s.outputs, rows, (K + 1) * F, (K + 1) * H,
                                                stage, d.slots.bytes, assign, overlap >= 2 ? 2 : 0))
            resident_expert_launch<M>(d, plan, groups, s.selected, true, s.product, s.outputs, rows, (K + 1) * F, (K + 1) * H, false, stage, d.slots.bytes, assign,
                                      overlap >= 2 ? 2 : 0);
        if (hybrid_check() && hybrid_check_scratch_floats()) {
            // (the same layer in one launch for all its routes, on the scratch, and the outputs held against it)
            float* reference = d.cpu_partial + hybrid_partial_floats;
            float* reference_product = reference + routes * 2 * F;
            float* reference_outputs = reference_product + routes * F;
            const bool ref_fused = resident_expert_kq8_fused_launch<M>(d, plan, groups, s.selected, input, reference_product, rows, input_stride,
                                                                       (K + 1) * F, false, stage, d.slots.bytes, assign, 0);
            if (!ref_fused) {
                resident_expert_launch<M>(d, plan, groups, s.selected, false, input, reference, rows, input_stride, (K + 1) * 2 * F, false, stage, d.slots.bytes, assign);
                launch_moe_product(M::id, unsigned((routes * F + 255) / 256), d.stream, reference, routes, reference_product);
            }
            if (!resident_expert_down_kq8_launch<M>(d, plan, groups, s.selected, reference_product, reference_outputs, rows, (K + 1) * F, (K + 1) * H,
                                                    stage, d.slots.bytes, assign, 0))
                resident_expert_launch<M>(d, plan, groups, s.selected, true, reference_product, reference_outputs, rows, (K + 1) * F, (K + 1) * H, false, stage,
                                          d.slots.bytes, assign);
            hybrid_check_outputs<M><<<dim3(unsigned((H + 255) / 256), unsigned(rows)), 256, 0, d.stream>>>(s.outputs, reference_outputs, s.selected, groups,
                                                                                                           hybrid_assist(d, plan),
                                                                                                           hybrid_plan_room(d) + hybrid_plan_overlap_bad);
        }
#endif
    } else {
        bool fused_gu = false;
#if !defined(__HIPCC__)
        fused_gu = resident_expert_kq8_fused_launch<M>(d, plan, groups, s.selected, input, s.product, rows, input_stride, (K + 1) * F, false,
                                                       stage, d.slots.bytes, assign, 0);
#endif
        if (!fused_gu) {
            resident_expert_launch<M>(d, plan, groups, s.selected, false, input, s.gate_up, rows, input_stride, (K + 1) * 2 * F, false, stage, d.slots.bytes, assign);
            launch_moe_product(M::id, unsigned((routes * F + 255) / 256), d.stream, s.gate_up, routes, s.product);
        }
        bool fused_down = false;
#if !defined(__HIPCC__)
        fused_down = resident_expert_down_kq8_launch<M>(d, plan, groups, s.selected, s.product, s.outputs, rows, (K + 1) * F, (K + 1) * H,
                                                        stage, d.slots.bytes, assign, 0);
#endif
        if (!fused_down)
            resident_expert_launch<M>(d, plan, groups, s.selected, true, s.product, s.outputs, rows, (K + 1) * F, (K + 1) * H, false, stage, d.slots.bytes, assign);
    }
    hybrid_combine<M><<<dim3(unsigned((H + 255) / 256), unsigned(rows)), 256, 0, d.stream>>>(s.outputs, s.probabilities, s.selected, groups,
                                                                                            hybrid_assist(d, plan), partial, hybrid_clock(d));
    check(hipGetLastError());
}

// The layer's export is complete: publish it, with the staging plan where the GPU takes the missed routes.
// `activation` (CUDA: the router's input, rows of `activation_stride`; null: the export has it already) goes to the host here where the host has a route.
template<class M>
void hybrid_publish(Device& d, ResidentMoe& plan, size_t rows, bool finish, size_t slot, const float* activation = nullptr, size_t activation_stride = 0,
                    size_t group = 0) {
    auto* published = reinterpret_cast<uint32_t*>(d.exchange_device + hybrid_sequence_slot);
#if !defined(__HIPCC__)
    if (hybrid_staged(d, plan)) {
        const HybridScratch s = hybrid_scratch<M>(plan, rows);
        int32_t* room = hybrid_plan_room(d);
        const uint32_t cap = uint32_t(std::min<size_t>(std::min<size_t>(hybrid_level(d, plan), d.slots.stage), 32));
        hybrid_tick_plan<M><<<1, 256, 0, d.stream>>>(d.flags + 1, published, hybrid_clock(d), finish, s.selected, static_cast<const MoeGroup*>(plan.table),
                                                uint32_t(rows), cap, room, room + hybrid_plan_list, room + hybrid_plan_count, d.exchange_device + slot * hybrid_slot_floats,
                                                hybrid_need(d, group), hybrid_histogram(d, plan), hybrid_check(), hybrid_plan_room(d) + hybrid_plan_tick_bad, activation, activation_stride);
        return;
    }
#endif
#if defined(__HIPCC__)
    hybrid_tick<<<1, 1, 0, d.stream>>>(d.flags + 1, published, hybrid_clock(d), finish, hybrid_need(d, group), hybrid_scratch<M>(plan, rows).selected,
                                       static_cast<const MoeGroup*>(plan.table), uint32_t(rows), hybrid_histogram(d, plan));
#else
    hybrid_tick<M><<<1, 256, 0, d.stream>>>(d.flags + 1, published, hybrid_clock(d), finish, hybrid_need(d, group), hybrid_scratch<M>(plan, rows).selected,
                                         static_cast<const MoeGroup*>(plan.table), uint32_t(rows), hybrid_histogram(d, plan), hybrid_check(),
                                         hybrid_plan_room(d) + hybrid_plan_tick_bad, d.exchange_device + slot * hybrid_slot_floats, activation, activation_stride);
#endif
}

#if !defined(__HIPCC__)
template<class M>
bool hybrid_router_publish_launch(Device& d, ResidentMoe& plan, const HybridScratch& s, const float* input, size_t rows, size_t input_stride,
                                  bool finish, size_t slot, size_t group = 0) {
    if (!d.cpu_partial) return false;
    const size_t experts = plan.experts;
    const Matrix& scores = plan.weights[(experts + 1) * 3];
    const Matrix& gate = plan.weights[(experts + 1) * 3 + 1];
    if (experts != 256 || plan.router_bias || plan.active_mask_dev || (scores.kind != 30 && scores.kind != 0) || gate.kind != 0 || scores.rows != 256 || gate.rows != 1 ||
        scores.cols != M::hidden || gate.cols != M::hidden || scores.input_offset || gate.input_offset || scores.output_offset ||
        scores.row_bytes != M::hidden * (scores.kind == 30 ? 2u : 4u) || gate.row_bytes != M::hidden * 4u ||
        !rows || rows > hybrid_rows || input_stride % 4)
        return false;
    Matrix gate_offset = gate;
    gate_offset.output_offset = experts;
    if (gemv_q8_lanes(d, scores, gemv_lanes(scores, input)) != 32 || gemv_q8_lanes(d, gate_offset, gemv_lanes(gate_offset, input)) != 32)
        return false;
    const bool staged = hybrid_staged(d, plan);
    int32_t* room = hybrid_plan_room(d);
    const ExpertGemv assist = hybrid_assist(d, plan, true);
    HybridTick tick{};
    tick.counter = d.flags + 1;
    tick.published = reinterpret_cast<uint32_t*>(d.exchange_device + hybrid_sequence_slot);
    tick.clock = hybrid_clock(d);
    tick.need = hybrid_need(d, group);
    tick.histogram = hybrid_histogram(d, plan);
    tick.bad = room + hybrid_plan_tick_bad;
    tick.timed = finish ? 1 : 0;
    tick.staged = staged ? 1 : 0;
    tick.check = hybrid_check() ? 1 : 0;
    if (staged) {
        tick.assign = room;
        tick.stage_list = room + hybrid_plan_list;
        tick.stage_count = room + hybrid_plan_count;
        tick.cap = uint32_t(std::min<size_t>(std::min<size_t>(hybrid_level(d, plan), d.slots.stage), 32));
    } else {
        tick.direct_assist = assist.mapped[0] ? assist.assist : 0u;
    }
    if (scores.kind == 30)
        hybrid_router_publish_256<M, 30><<<dim3(16u, unsigned(rows)), 512, 0, d.stream>>>(
            scores.data, gate.data, input, input_stride, d.output, s.selected, s.probabilities,
            static_cast<const MoeGroup*>(plan.table), d.exchange_device + slot * hybrid_slot_floats,
            d.flags + hybrid_router_counters, tick);
    else
        hybrid_router_publish_256<M, 0><<<dim3(16u, unsigned(rows)), 512, 0, d.stream>>>(
            scores.data, gate.data, input, input_stride, d.output, s.selected, s.probabilities,
            static_cast<const MoeGroup*>(plan.table), d.exchange_device + slot * hybrid_slot_floats,
            d.flags + hybrid_router_counters, tick);
    check(hipGetLastError());
    return true;
}
#endif
template<class M>
void hybrid_route_publish(Device& d, ResidentMoe& plan, const float* input, size_t rows, size_t input_stride, bool finish, size_t slot, size_t group = 0) {
#if !defined(__HIPCC__)
    if (hybrid_router_publish_launch<M>(d, plan, hybrid_scratch<M>(plan, rows), input, rows, input_stride, finish, slot, group)) return;
#endif
    const bool deferred = hybrid_route_export<M>(d, plan, input, rows, input_stride, slot);
    hybrid_publish<M>(d, plan, rows, finish, slot, deferred ? input : nullptr, input_stride, group);
}

// Host half of a hybrid layer: CPU experts for absent routes, then the residual update.
extern "C" int sd_cpu_experts_run_rows(void*, const int*, uint32_t, const uint32_t*, const uint8_t* const*, const uint8_t* const*,
                                       const uint8_t* const*, const float*, uint64_t, uint64_t, const float* const*, float* const*);
extern "C" const char* sd_cpu_error();
extern "C" int sd_cpu_read_ahead(void*, const uint8_t* const*, const uint64_t*, uint32_t);
// `rows` rows' exports (a decode step's one, a verification's tokens) at exported[r], their CPU experts' sums (M::hidden values) to result[r]: the
// rows' CPU routes in one call of the CPU engine, so an expert that rows share is read once and the engine's phases hand over once.
template<class M>
void hybrid_host_experts_rows(Device& d, ResidentMoe& plan, size_t rows, const float* const* exported, float* const* result) {
    constexpr size_t K = M::top_k;
    if (rows > 16) throw std::runtime_error("invalid hybrid rows");
    BankReading reading(d);   // (the CPU's workers read the banks' bytes in here: sd_hybrid_repoint waits)
    const uint8_t* gate[160]; const uint8_t* up[160]; const uint8_t* down[160]; float weights[160];
    uint32_t counts[16];
    size_t count = 0;
    const uint8_t* ranges[480]; uint64_t sizes[480];
    uint32_t hinted = 0;
    for (size_t r = 0; r < rows; ++r) {
        if (d.hint_experts) ++plan.host_token;   // (a token a row, as when each row's routes were a call of their own)
        const float* e = exported[r];
        size_t selected[K];
        const size_t before = count;
        for (size_t route = 0; route < K; ++route) {
            const float raw = e[route];
            if (!(raw >= 0 && raw < float(plan.experts))) throw std::runtime_error("invalid hybrid expert route");
            const size_t expert = size_t(raw);
            selected[route] = expert;
            // (the counts a later start warms up from: where the route went, an assisted one to the host's side)
            ++(e[hybrid_export_flags + route] == 1.0f ? plan.routed_gpu : plan.routed_host)[expert];
            if (e[hybrid_export_flags + route] != 0) { ++(e[hybrid_export_flags + route] > 1.5f ? d.assisted_experts : d.gpu_experts); continue; }
            // (speed first: a CPU route below the floor's weight is left out, sd_hybrid_route_floor)
            if (e[16 + route] < d.route_floor) { ++d.dropped_experts; continue; }
            gate[count] = expert_host(plan, 0, expert);
            up[count] = expert_host(plan, 1, expert);
            down[count] = expert_host(plan, 2, expert);
            weights[count++] = e[16 + route];
            // (a layer held as page-locked copies has nothing to read ahead: the copies are in memory)
            if (d.hint_experts && !plan.host_copy) {
                // Only experts unread for 64 tokens: 15% of the routes, and 98-100% of the misses of an LRU of 15 to 27 GiB in a
                // 5592-token trace. Hinting every route costs 3% here and 5.4 ms a token on Windows with the pages in memory.
                const bool old = plan.host_token - plan.host_read[expert] > 64;
                plan.host_read[expert] = plan.host_token;
                if (old) {
                    for (size_t role = 0; role < 3; ++role) {
                        ranges[hinted + role] = role == 0 ? gate[count - 1] : role == 1 ? up[count - 1] : down[count - 1];
                        sizes[hinted + role] = plan.host_bytes[role];
                    }
                    hinted += 3;
                }
            }
        }
        counts[r] = uint32_t(count - before);
        if (!d.deferred.empty()) observe_deferred(d, true);
        hybrid_observe_token(plan, selected, K);
    }
    if (count) {
        if (!d.cpu) throw std::runtime_error("hybrid experts need an attached CPU expert engine");
        if (hinted && sd_cpu_read_ahead(d.cpu, ranges, sizes, hinted))
            throw std::runtime_error(std::string("Straydog CPU experts: ") + sd_cpu_error());
        const int kinds[3] = {plan.weights[0].kind, plan.weights[1].kind, plan.weights[2].kind};
        const float* xs[16];
        for (size_t r = 0; r < rows; ++r) xs[r] = exported[r] + 32;
        struct CpuActiveGuard {
            Device& dev;
            explicit CpuActiveGuard(Device& dev) : dev(dev) { dev.cpu_experts_active.store(true, std::memory_order_seq_cst); }
            ~CpuActiveGuard() {
                dev.cpu_experts_active.store(false, std::memory_order_seq_cst);
                if (dev.copier_waiting.load(std::memory_order_seq_cst) != 0) {
                    std::lock_guard<std::mutex> lock(dev.copier_mutex);
                    dev.copier_cv.notify_all();
                }
            }
        } cpu_active(d);
        if (sd_cpu_experts_run_rows(d.cpu, kinds, uint32_t(rows), counts, gate, up, down, weights, M::hidden, M::ffn, xs, result))
            throw std::runtime_error(std::string("Straydog CPU experts: ") + sd_cpu_error());
        d.cpu_experts += count;
    } else for (size_t r = 0; r < rows; ++r) std::fill(result[r], result[r] + M::hidden, 0.0f);
}
template<class M>
void hybrid_host_experts(Device& d, ResidentMoe& plan, const float* exported, float* result) {
    hybrid_host_experts_rows<M>(d, plan, 1, &exported, &result);
}

