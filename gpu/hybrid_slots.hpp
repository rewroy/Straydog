#include "layer_trace.hpp"
#include "hybrid_slots_common.hpp"
// Partially resident experts. Dense layer operands, the router and the shared
// expert stay pinned on the GPU; routed experts occupy a bounded pool of device
// slots chosen from routing statistics. Decode evaluates resident experts on the
// GPU and the rest on the host CPU engine in F32 from the authenticated mapping;
// prefill streams every missing expert through staging slots, so prompt rows are
// still computed by the GPU expert GEMM. Every routed expert always contributes.
// Each row: selected | probabilities | activation, then its CPU result (a kernel steps through the rows by hybrid_row_floats). The layout is
// one for every model, Qwen3.8's (the widest): a row's ids at [0, 16), its probabilities (the shared expert's gate last) at [16, 32), its
// activation of M::hidden values from 32, the route flags at hybrid_export_flags (1 the GPU's, 2 assisted, 0 the host's), then its CPU
// result of M::hidden values at hybrid_row_export.
constexpr size_t hybrid_row_export = 2608, hybrid_row_floats = hybrid_row_export + Qwen38::hidden, hybrid_rows = 4;
constexpr size_t hybrid_export_flags = 2592;
static_assert(32 + Qwen38::hidden <= hybrid_export_flags && hybrid_export_flags + 16 <= hybrid_row_export, "an export row's fields");
// Two layers' exchanges, by the layer's parity: a layer's router writes its export beside the one the host may still be reading, so the GPU needs
// the host's publish of the layer before the last (hybrid_await) and not of the one before.
constexpr size_t hybrid_slot_floats = hybrid_rows * hybrid_row_floats;
constexpr size_t hybrid_export_at(size_t row, size_t slot = 0) { return slot * hybrid_slot_floats + row * hybrid_row_floats; }
constexpr size_t hybrid_result_at(size_t row, size_t slot = 0) { return hybrid_export_at(row, slot) + hybrid_row_export; }
// CUDA: an export slot to each layer of the model (the MTP layer last: Qwen3.8's 49, room for any model's), so that a layer's export is written
// where no other layer's was and nothing waits for the host to have read one before the next is written; HIP: the two by parity, as above.
#if defined(__HIPCC__)
constexpr size_t hybrid_layer_slots = 2;
constexpr size_t hybrid_slot_of(size_t layer) { return layer & 1; }
#else
constexpr size_t hybrid_layer_slots = Qwen38::layers + 1;
constexpr size_t hybrid_slot_of(size_t layer) { return layer; }
#endif
// An interleaved verification (hybrid_verify_span, STRAYDOG_INTERLEAVE) runs its rows as two groups, the second group's exports in the second half.
constexpr size_t hybrid_exchange_slots = 2 * hybrid_layer_slots;
constexpr size_t hybrid_sequence_slot = hybrid_exchange_slots * hybrid_slot_floats;     // export completion counter (uint32)
constexpr size_t hybrid_exchange_floats = hybrid_sequence_slot + 16;
// d.cpu_partial (device): the rows' staged CPU results and the plan's room after them, two exports' worth as before.
constexpr size_t hybrid_partial_floats = 2 * hybrid_slot_floats + 16;
// DS41_PROFILE=hc (CUDA): after those, a layer's gate and up, products and down once more, in one launch for all its routes (hybrid_resident_experts holds
// the overlapped layer's outputs against them): room for Qwen3.8's, the widest.
#if !defined(__HIPCC__)
inline size_t hybrid_check_scratch_floats() {
    const char* profile = std::getenv("DS41_PROFILE");
    using M = Qwen38;
    return profile && std::strstr(profile, "hc") ? hybrid_rows * (M::top_k + 1) * (2 * M::ffn + M::ffn + M::hidden) : 0;
}
#else
inline size_t hybrid_check_scratch_floats() { return 0; }
#endif
// From hybrid_sequence_slot, as uint32: +1 CPU results published by the host, +2 results
// awaited by the GPU (hybrid_await), +3 nonzero once an await gave up.
constexpr size_t hybrid_published_slot = 1, hybrid_awaited_slot = 2, hybrid_await_failed_slot = 3;
// +4: the waits that passed their deadline and found the host's result there (the GPU held off meanwhile), counted by the GPU from the start.
constexpr size_t hybrid_await_late_slot = 4;
// Device::flags[4]: a failed await stays latched until checked recovery; the existing device initialization clears it.
constexpr size_t hybrid_await_device_failed = 4;
// Device::flags[16 + row]: the blocks of a row that hybrid_router has counted in, and +hybrid_rows across rows (zero between launches, from create_hybrid_moe on).
constexpr size_t hybrid_router_counters = 16;

size_t expert_slot_bytes(const ResidentMoe& plan) {
    return plan.host_bytes[0] + plan.host_bytes[1] + plan.host_bytes[2];
}

// Ask the OS to read these experts' host bank slices now, as concurrent large reads. Cold mapped
// weights otherwise arrive one page fault at a time in whichever copy or CPU thread touches them
// first (~1 GB/s from an NVMe that reads 5 GB/s in parallel). The hint itself costs a system call
// even for resident pages, so an expert hinted within the last 30 s is skipped, and the hints go
// on the device's read-ahead thread (see ReadAhead). A hint only: it never changes results.
void prefetch_experts(Device& d, ResidentMoe& plan, const size_t* experts, size_t count) {
    // A layer held as page-locked copies (sd_hybrid_repoint) no longer reads the mapping: there is nothing to ask the OS for.
    if (plan.host_copy) return;
#if defined(_WIN32) || defined(__linux__)
    const auto now = std::chrono::steady_clock::now();
    if (plan.prefetched.size() != plan.experts) plan.prefetched.assign(plan.experts, {});
    std::vector<std::pair<const uint8_t*, size_t>> ranges;
    for (size_t i = 0; i < count; ++i) {
        // (a tiered expert is read from the engine's page-locked copy, never the mapping: a hint would only walk pages that cannot leave
        // memory)
        if (expert_tiered(plan, experts[i])) continue;
        auto& last = plan.prefetched[experts[i]];
        if (last != std::chrono::steady_clock::time_point{} && now - last < std::chrono::seconds(30)) continue;
        last = now;
        for (size_t role = 0; role < 3; ++role)
            ranges.emplace_back(expert_host(plan, role, experts[i]), plan.host_bytes[role]);
    }
    if (ranges.empty()) return;
#endif
#if defined(_WIN32) || defined(__linux__)
    if (!d.read_ahead) d.read_ahead = std::make_unique<ReadAhead>();
    d.read_ahead->add(ranges);
#else
    (void)d; (void)plan; (void)experts; (void)count;
#endif
}

// routed: the GGML kinds of the host banks' gate, up and down slices.
void* create_hybrid_moe(Device& d, void* const* pointers, const int* kinds, const int* routed_kinds, size_t experts,
                        const uint8_t* const* host, void* workspace, size_t capacity) {
    const QwenMoeSizes model = qwen_moe_sizes(d.qwen_model);
    const size_t F = model.ffn, H = model.hidden;
    if (!pointers || !kinds || !routed_kinds || !host || experts < model.top_k || experts > model.experts || !capacity || capacity > 4096)
        throw std::runtime_error("invalid hybrid MoE plan");
    // Prefill computes absent experts only with the grouped FP16 expert GEMM: refuse the plan at load,
    // not at first use.
    if (!(d.expert_prefill && d.half_gemm))
        throw std::runtime_error("partially resident experts need matmul_precision fp16 on an RDNA4 or CUDA sm_70+ GPU");
    for (size_t role = 0; role < 3; ++role)
        if (!host[role]) throw std::runtime_error("hybrid MoE requires the host expert banks");
    auto storage = d.allocations.find(workspace);
    if (storage == d.allocations.end() || storage->second < (capacity * 49302 + 65536) * 4)
        throw std::runtime_error("invalid hybrid MoE workspace");
    auto plan = std::make_unique<ResidentMoe>();
    plan->experts = experts; plan->capacity = capacity; plan->hybrid = true;
    plan->host_read.assign(experts, 0); plan->host_token = 65;   // every expert starts out old
    plan->workspace = static_cast<float*>(workspace); plan->dependencies.assign(pointers, pointers + 5);
    // Routed experts are slices of ffn x hidden, ffn x hidden and hidden x ffn (Qwen3.8: 640x2560, 640x2560 and 2560x640).
    const size_t rows[8] = {F, F, H, F, F, H, experts, 1};
    const size_t cols[8] = {H, H, F, H, H, F, H, H};
    Matrix routed[3]{};
    for (size_t role = 0; role < 3; ++role) {
        const size_t row_bytes = matrix_row_bytes(routed_kinds[role], cols[role]);
        routed[role] = {nullptr, row_bytes, rows[role], cols[role], 0, 0, 0, routed_kinds[role]};
        plan->host[role] = host[role]; plan->host_bytes[role] = rows[role] * row_bytes;
    }
    Matrix dense[5]{};
    for (size_t i = 0; i < 5; ++i) {
        const size_t row_bytes = matrix_row_bytes(kinds[i], cols[i + 3]);
        auto found = d.allocations.find(pointers[i]);
        if (found == d.allocations.end() || found->second != rows[i + 3] * row_bytes)
            throw std::runtime_error("invalid hybrid MoE dense operand size");
        if (soa_range_overlaps_any(d, static_cast<const uint8_t*>(pointers[i]), found->second))
            throw std::runtime_error("cannot register an SoA-repacked buffer in hybrid MoE plan");
        dense[i] = {static_cast<const uint8_t*>(pointers[i]), row_bytes, rows[i + 3], cols[i + 3], 0, 0, 0, kinds[i]};
        if (i < 3 && pointers[i]) soa_mark_no_repack(d, kinds[i], pointers[i]);
    }
    for (size_t expert = 0; expert < experts; ++expert)
        for (size_t role = 0; role < 3; ++role) plan->weights.push_back(routed[role]);
    for (size_t i = 0; i < 5; ++i) plan->weights.push_back(dense[i]);
    plan->slot_of.assign(experts, -1);
    plan->usage.assign(experts, 0);
    plan->usage_fast.assign(experts, 0);
    plan->usage_slow.assign(experts, 0);
    plan->usage_prompt_base.assign(experts, 0);
    plan->usage_prompt_ema.assign(experts, 0);
    plan->usage_slow_weight = 0.0;
    plan->usage_prompt_tokens = 0.0;
    plan->usage_in_prompt = false;
    plan->routed_gpu.assign(experts, 0); plan->routed_host.assign(experts, 0);
    std::vector<MoeGroup> groups(experts + 1);
    for (size_t group = 0; group <= experts; ++group)
        groups[group] = {{plan->weights[group * 3], plan->weights[group * 3 + 1], plan->weights[group * 3 + 2]}, 0, 0, 0};
    const size_t bytes = groups.size() * sizeof(MoeGroup);
    if (bytes > budget_available(d)) throw std::runtime_error("hybrid MoE metadata exceeds VRAM budget");
    void* table = nullptr; check(hipMalloc(&table, bytes));
    try {
        upload(d, table, groups.data(), bytes);
#if !defined(__HIPCC__)
        check(hipMemsetAsync(d.flags + hybrid_router_counters, 0, (hybrid_rows + 1) * sizeof(unsigned), d.stream));
#else
        check(hipMemsetAsync(d.flags + hybrid_router_counters, 0, hybrid_rows * sizeof(unsigned), d.stream));
#endif
        check(hipStreamSynchronize(d.stream));
    } catch (...) { cleanup(hipFree(table)); throw; }
    d.allocations.emplace(table, bytes); d.used += bytes; plan->table = table;
    void* handle = plan.get(); d.resident.emplace(handle, std::move(plan));
    return handle;
}

bool slot_soa_plan(const ResidentMoe& plan) {
    const Matrix& gate=plan.weights[0]; const Matrix& up=plan.weights[1];
    return gate.kind==up.kind && expert_soa_eligible(gate.kind,gate.rows,gate.cols) &&
           expert_soa_eligible(up.kind,up.rows,up.cols);
}
inline uint8_t* expert_slot_pointer(const Device& d, size_t slot) {
    return d.slots.segmented ? d.slots.pointers.at(slot) : d.slots.base+d.slots.at.at(slot);
}
inline uint8_t* expert_scratch_pointer(const Device& d) {
    return d.slots.segmented ? d.slots.scratch : d.slots.base+d.slots.arena-d.slots.soa_scratch;
}
uint32_t slot_soa_layout(const Device& d,const ResidentMoe& plan,const uint8_t* base,size_t role) {
    if (!base || role>=2 || !d.slots.soa_scratch || !slot_soa_plan(plan)) return 0;
    if (d.slots.segmented) {
        const uintptr_t address=reinterpret_cast<uintptr_t>(base);
        for (const auto& chunk : d.slots.chunks) {
            const uintptr_t begin=reinterpret_cast<uintptr_t>(chunk.base);
            if (chunk.base && address>=begin && address-begin<chunk.count*chunk.stride && (address-begin)%chunk.stride==0) return 1;
        }
        return 0;
    }
    const uintptr_t address=reinterpret_cast<uintptr_t>(base),begin=reinterpret_cast<uintptr_t>(d.slots.base);
    return address>=begin && address-begin<d.slots.arena-d.slots.soa_scratch ? 1 : 0;
}

// The pool in slots of the sizes its layers take. A mixed bundle's layers differ by as much as 1.8 times, and a slot of the largest size for
// all of them holds a quarter fewer experts. Sizes within a tenth share a group, a group's slots are in proportion to its layers, and an
// expert only replaces one of its own group, so the scores compare within a group: a layer's routes want about what another's do.
struct ExpertCacheLayout {
    size_t arena=0, scratch=0;
    std::vector<size_t> at, stride, counts;
    std::vector<uint8_t> group;
};
ExpertCacheLayout expert_cache_layout(Device& d, size_t arena, bool assign_groups=true) {
    ExpertCacheLayout result;
    result.arena=arena;
    std::vector<std::pair<size_t, ResidentMoe*>> layers, drafters;
    for (auto& item : d.resident) if (item.second->hybrid) {
        if (item.second->drafter) drafters.emplace_back(expert_slot_bytes(*item.second), item.second.get());
        else layers.emplace_back(expert_slot_bytes(*item.second), item.second.get());
    }
    auto by_size = [](const auto& a, const auto& b) { return a.first != b.first ? a.first < b.first : a.second < b.second; };
    std::sort(layers.begin(), layers.end(), by_size);
    std::sort(drafters.begin(), drafters.end(), by_size);
    struct Group { size_t bytes, shares, cap; bool drafter; };
    std::vector<Group> groups;
    size_t floor_bytes = 0;
    for (const auto& layer : layers) {
        if (groups.empty() || layer.first > floor_bytes + floor_bytes / 10) { groups.push_back({layer.first, 0, 0, false}); floor_bytes = layer.first; }
        groups.back().bytes = (layer.first + 255) / 256 * 256;
        groups.back().shares += 2;
        groups.back().cap += layer.second->experts;
        if (assign_groups) layer.second->slot_group = uint8_t(groups.size() - 1);
    }
    // Give the unpipelined MTP drafter layer its own size group at 3.0x a pipelined decoder layer's share
    // (capped at its expert count) so it does not compete with the last decoder layer and reaches 100%
    // residency (pure-GPU fused draft graph) on 16 GB+ GPUs while scaling gracefully on smaller cards.
    for (const auto& layer : drafters) {
        const size_t stride = (layer.first + 255) / 256 * 256;
        groups.push_back({stride, 6, layer.second->experts, true});
        if (assign_groups) layer.second->slot_group = uint8_t(groups.size() - 1);
    }
    size_t total_weight = 0, decoder_weight = 0;
    for (const Group& group : groups) {
        total_weight += group.bytes * group.shares;
        if (!group.drafter) decoder_weight += group.bytes * group.shares;
    }
    for (const auto& group : groups) { result.stride.push_back(group.bytes); result.counts.push_back(0); }
    std::vector<size_t> wanted(groups.size(), 0);
    size_t drafter_arena = 0;
    for (size_t g = 0; g < groups.size() && total_weight; ++g) {
        if (!groups[g].drafter) continue;
        wanted[g] = std::min(groups[g].cap, size_t(double(arena) * double(groups[g].shares) / double(total_weight)));
        drafter_arena += wanted[g] * groups[g].bytes;
    }
    const size_t rem_arena = arena > drafter_arena ? arena - drafter_arena : 0;
    for (size_t g = 0; g < groups.size() && decoder_weight; ++g) {
        if (groups[g].drafter) continue;
        wanted[g] = size_t(double(rem_arena) * double(groups[g].shares) / double(decoder_weight));
    }
    size_t at = 0;
    for (size_t g = 0; g < groups.size(); ++g) {
        for (size_t i = 0; i < wanted[g]; ++i, at += groups[g].bytes) {
            result.at.push_back(at);
            result.group.push_back(uint8_t(g));
            ++result.counts[g];
        }
    }
    size_t scratch=0;
    for (const auto& layer:layers) if (slot_soa_plan(*layer.second))
        for (size_t role=0;role<2;++role) {
            const Matrix& matrix=layer.second->weights[role];
            scratch=std::max(scratch,(matrix.rows*matrix.row_bytes+255)/256*256);
        }
    for (const auto& layer:drafters) if (slot_soa_plan(*layer.second))
        for (size_t role=0;role<2;++role) {
            const Matrix& matrix=layer.second->weights[role];
            scratch=std::max(scratch,(matrix.rows*matrix.row_bytes+255)/256*256);
        }
    // Reuse the unused tail first; at most one cache slot gives way to the
    // private conversion buffer. Allocation bytes and the stage boundary stay.
    if (scratch && !result.at.empty()) {
        if (arena-at<scratch && result.at.size()>1) {
            at=result.at.back(); --result.counts[result.group.back()]; result.at.pop_back(); result.group.pop_back();
        }
        if (arena-at>=scratch) result.scratch=scratch;
    }
    return result;
}
void expert_slots_carve(Device& d, size_t arena) {
    auto layout=expert_cache_layout(d,arena);
    d.slots.at=std::move(layout.at); d.slots.group=std::move(layout.group);
    d.slots.soa_scratch=layout.scratch;
    d.slots.arena = arena;
    d.slots.cache = d.slots.at.size();
    d.slots.owner.assign(d.slots.cache, {nullptr, -1});
}

struct ExpertCacheOOM : std::runtime_error {
    ExpertCacheOOM() : std::runtime_error("not enough VRAM for retained expert cache (code 2)") {}
};
constexpr size_t expert_cache_chunk_bytes=256*1024*1024;
size_t expert_cache_chunk_slots(size_t stride) { return std::max<size_t>(1,expert_cache_chunk_bytes/stride); }
size_t expert_cache_physical(const Device& d) {
    if (!d.slots.segmented) return d.slots.base ? (d.slots.stage_bytes ? d.slots.stage_bytes : d.slots.arena+d.slots.stage*d.slots.bytes) : 0;
    size_t bytes=d.slots.stage_bytes+d.slots.scratch_bytes+d.slots.padding_bytes;
    for (const auto& chunk : d.slots.chunks) bytes+=chunk.bytes;
    return bytes;
}
size_t expert_cache_pool_reserve(const Device& d) {
    size_t bytes=d.slots.base_reserve+d.slots.scratch_reserve+d.slots.padding_reserve;
    for (const auto& chunk:d.slots.chunks) bytes+=chunk.reserve;
    return bytes;
}
void expert_cache_account(Device& d) {
    d.slots.arena=expert_cache_physical(d)-d.slots.stage*d.slots.bytes;
}
uint8_t* expert_cache_allocate(Device& d, size_t bytes, size_t& reserve) {
    const size_t charge=d.slots.retained_requested ? expert_cache_allocation_reserve : 0;
    const size_t available=budget_available(d);
    if (!bytes || bytes>available || charge>available-bytes) throw ExpertCacheOOM();
    uint8_t* pointer=nullptr;
    const auto status=hipMalloc(reinterpret_cast<void**>(&pointer),bytes);
    if (status==hipErrorOutOfMemory) { (void)hipGetLastError(); throw ExpertCacheOOM(); }
    check(status);
    d.used+=bytes;
    retained_reserve_add(d,charge); reserve=charge;
    return pointer;
}
void expert_cache_free(Device& d, uint8_t*& pointer, size_t& bytes, size_t& reserve) {
    if (!pointer) return;
    if (bytes>d.used || reserve>d.retained_reserve) throw std::runtime_error("invalid expert pool accounting");
    check(hipFree(pointer)); pointer=nullptr;
    d.used-=bytes; bytes=0; d.retained_reserve-=reserve; reserve=0;
}
// Both construction rollback and full release keep ownership of any failed free.
void expert_cache_free_segmented(Device& d) {
    std::string failure;
    auto release=[&](uint8_t*& pointer,size_t& bytes,size_t& reserve) {
        try { expert_cache_free(d,pointer,bytes,reserve); }
        catch (const std::exception& error) { if (failure.empty()) failure=error.what(); }
    };
    for (auto& chunk : d.slots.chunks) release(chunk.base,chunk.bytes,chunk.reserve);
    release(d.slots.padding,d.slots.padding_bytes,d.slots.padding_reserve);
    release(d.slots.scratch,d.slots.scratch_bytes,d.slots.scratch_reserve);
    release(d.slots.base,d.slots.stage_bytes,d.slots.base_reserve);
    if (!failure.empty()) throw std::runtime_error(failure);
    d.slots.chunks.clear(); d.slots.pointers.clear(); d.slots.segmented=false;
}
size_t expert_cache_padding(const ExpertCacheLayout& layout) {
    size_t consumed=layout.scratch+allocation_tail; // stage guard is charged to the old arena's slack
    if (layout.scratch) consumed+=allocation_tail;
    for (size_t g=0;g<layout.counts.size();++g) {
        const size_t chunk=expert_cache_chunk_slots(layout.stride[g]);
        consumed+=layout.counts[g]*layout.stride[g]+((layout.counts[g]+chunk-1)/chunk)*allocation_tail;
    }
    if (consumed>layout.arena) throw ExpertCacheOOM();
    return layout.arena-consumed;
}
struct ExpertCacheFootprint {
    size_t cache=0, nominal=0, reserve=0;
};
ExpertCacheFootprint expert_cache_footprint(Device& d,size_t cache,size_t stage,size_t slot_bytes) {
    ExpertCacheFootprint result{cache,checked_product({uint64_t(cache+stage),uint64_t(slot_bytes)}),0};
    size_t allocations=1;
    if (cache && d.slots.retained_requested && !d.slots.retained_disabled) {
        const auto layout=expert_cache_layout(d,checked_product({uint64_t(cache),uint64_t(slot_bytes)}),false);
        const size_t padding=expert_cache_padding(layout);
        allocations+=size_t(layout.scratch!=0)+size_t(padding!=0);
        for (size_t g=0;g<layout.counts.size();++g) {
            const size_t step=expert_cache_chunk_slots(layout.stride[g]);
            allocations+=(layout.counts[g]+step-1)/step;
        }
    }
    if (d.slots.retained_requested) result.reserve=checked_product({uint64_t(allocations),uint64_t(expert_cache_allocation_reserve)});
    return result;
}
// Padding can disappear at a group boundary; the cost is not monotone. Search
// downward from the caller's nominal ceiling, keeping the legacy group quotas.
ExpertCacheFootprint expert_cache_fit(Device& d,size_t cap,size_t stage,size_t slot_bytes,size_t available) {
    if (!slot_bytes || slot_bytes%256 || stage<2 || stage>65536 || cap>65536-stage)
        throw std::runtime_error("invalid expert slot capacity plan");
    cap=std::min(cap,available/slot_bytes>stage ? available/slot_bytes-stage : 0);
    for (;;) {
        try {
            auto result=expert_cache_footprint(d,cap,stage,slot_bytes);
            if (result.nominal<=available && result.reserve<=available-result.nominal) return result;
        } catch (const ExpertCacheOOM&) {}
        if (!cap) throw ExpertCacheOOM();
        --cap;
    }
}
ExpertCacheFootprint expert_cache_plan(Device& d,size_t cap,size_t stage,size_t slot_bytes,size_t margin,size_t extra) {
    if (d.slots.restore_cap_live) cap=std::min(cap,d.slots.restore_cap);
    const size_t pool=expert_cache_physical(d),pool_reserve=expert_cache_pool_reserve(d);
    if (pool>d.used || pool_reserve>d.retained_reserve) throw std::runtime_error("invalid expert pool accounting");
    const size_t partial=d.cpu_partial ? 0 : (hybrid_partial_floats+hybrid_check_scratch_floats())*4;
    // Keep the legacy logical margin/allowance and independently cover the
    // actual missing workspace. The existing partial buffer is already fixed.
    const size_t allowance=std::max(checked_sum({uint64_t(margin),32768}),partial);
    size_t fixed=checked_sum({uint64_t(d.used-pool),uint64_t(d.retained_reserve-pool_reserve),uint64_t(allowance),uint64_t(extra)});
    if (extra && d.slots.retained_requested) fixed=checked_sum({uint64_t(fixed),uint64_t(expert_cache_allocation_reserve)});
    if (!d.cpu_partial) {
        fixed=checked_sum({uint64_t(fixed),uint64_t(d.slots.retained_requested ? expert_cache_allocation_reserve : 0)});
    }
    return expert_cache_fit(d,cap,stage,slot_bytes,fixed<d.budget ? d.budget-fixed : 0);
}
void expert_cache_make_segmented(Device& d, size_t arena, size_t extra) {
    auto layout=expert_cache_layout(d,arena);
    const size_t padding=expert_cache_padding(layout),stage=d.slots.stage*d.slots.bytes;
    const auto footprint=expert_cache_footprint(d,arena/d.slots.bytes,d.slots.stage,d.slots.bytes);
    const size_t wanted=checked_sum({uint64_t(footprint.nominal),uint64_t(footprint.reserve),uint64_t(extra),
                                    uint64_t(extra && d.slots.retained_requested ? expert_cache_allocation_reserve : 0)});
    if (wanted>budget_available(d)) throw ExpertCacheOOM();
    size_t chunks=0;
    for (size_t g=0;g<layout.counts.size();++g) {
        const size_t n=expert_cache_chunk_slots(layout.stride[g]); chunks+=(layout.counts[g]+n-1)/n;
    }
    d.slots.chunks.reserve(chunks); d.slots.pointers.reserve(layout.at.size());
    d.slots.owner.assign(layout.at.size(),{nullptr,-1});
    d.slots.segmented=true;
    try {
        d.slots.base=expert_cache_allocate(d,stage+allocation_tail,d.slots.base_reserve); d.slots.stage_bytes=stage+allocation_tail; vram_tag(d.slots.base,"expert slots: staging");
        check(hipMemsetAsync(d.slots.base+stage,0,allocation_tail,d.stream));
        if (layout.scratch) {
            d.slots.scratch=expert_cache_allocate(d,layout.scratch+allocation_tail,d.slots.scratch_reserve); d.slots.scratch_bytes=layout.scratch+allocation_tail; vram_tag(d.slots.scratch,"expert slots: scratch");
            check(hipMemsetAsync(d.slots.scratch+layout.scratch,0,allocation_tail,d.stream));
        }
        if (padding) { d.slots.padding=expert_cache_allocate(d,padding,d.slots.padding_reserve); d.slots.padding_bytes=padding; vram_tag(d.slots.padding,"expert slots: padding"); }
        for (size_t g=0;g<layout.counts.size();++g) {
            const size_t step=expert_cache_chunk_slots(layout.stride[g]);
            for (size_t first=0;first<layout.counts[g];first+=step) {
                const size_t count=std::min(step,layout.counts[g]-first),bytes=count*layout.stride[g]+allocation_tail;
                size_t reserve=0;
                uint8_t* pointer=expert_cache_allocate(d,bytes,reserve);
                vram_tag(pointer,"expert slots");
                d.slots.chunks.push_back({pointer,bytes,layout.stride[g],count,uint8_t(g),reserve});
                ++d.slots.retained_stats[13];
                check(hipMemsetAsync(pointer+bytes-allocation_tail,0,allocation_tail,d.stream));
                for (size_t i=0;i<count;++i) d.slots.pointers.push_back(pointer+i*layout.stride[g]);
            }
        }
        check(hipStreamSynchronize(d.stream));
    } catch (...) {
        auto original=std::current_exception();
        expert_cache_free_segmented(d);
        std::rethrow_exception(original);
    }
    d.slots.at=std::move(layout.at); d.slots.group=std::move(layout.group);
    d.slots.cache=d.slots.at.size(); d.slots.soa_scratch=layout.scratch; d.slots.arena=arena;
}
// A failed attempt leaves the pool as it was: empty. The caller retries a smaller one. This does not shrink the cache itself.
void rollback_expert_slots(Device& d, size_t added) {
    d.copier.reset();
    if (d.swapped) { cleanup(hipEventDestroy(d.swapped)); d.swapped = nullptr; }
    if (d.copy_stream) { cleanup(hipStreamDestroy(d.copy_stream)); d.copy_stream = nullptr; }
    if (d.stage_stream) { cleanup(hipStreamDestroy(d.stage_stream)); d.stage_stream = nullptr; }
    if (d.stage_fork) { cleanup(hipEventDestroy(d.stage_fork)); d.stage_fork = nullptr; }
    if (d.stage_join) { cleanup(hipEventDestroy(d.stage_join)); d.stage_join = nullptr; }
    if (d.exchange) { cleanup(hipHostFree(d.exchange)); d.exchange = nullptr; }
    d.exchange_device = nullptr;
    if (d.slots.host) { cleanup(hipHostFree(d.slots.host)); d.slots.host = nullptr; }
    if (d.slots.retained_requested) {
        std::string failure;
        if (d.cpu_partial) {
            size_t bytes=(hybrid_partial_floats+hybrid_check_scratch_floats())*4;
            uint8_t* pointer=reinterpret_cast<uint8_t*>(d.cpu_partial);
            try { expert_cache_free(d,pointer,bytes,d.cpu_partial_reserve); d.cpu_partial=nullptr; }
            catch (const std::exception& error) { failure=error.what(); }
        }
        try {
            if (d.slots.segmented) expert_cache_free_segmented(d);
            else expert_cache_free(d,d.slots.base,d.slots.stage_bytes,d.slots.base_reserve);
        } catch (const std::exception& error) { if (failure.empty()) failure=error.what(); }
        if (!failure.empty()) throw std::runtime_error(failure);
    } else if (d.slots.segmented) {
        std::string failure;
        if (d.cpu_partial) {
            const auto status=hipFree(d.cpu_partial);
            if (status==hipSuccess) { d.cpu_partial=nullptr; d.used-=added; added=0; }
            else failure=hipGetErrorString(status);
        }
        try { expert_cache_free_segmented(d); }
        catch (const std::exception& error) { if (failure.empty()) failure=error.what(); }
        if (!failure.empty()) throw std::runtime_error(failure);
    } else {
        if (d.cpu_partial) { cleanup(hipFree(d.cpu_partial)); d.cpu_partial = nullptr; }
        if (d.slots.base) { cleanup(hipFree(d.slots.base)); d.slots.base = nullptr; }
        d.used -= added;
    }
    d.slots.stage = 0; d.slots.chunk = 0; d.slots.bytes = 0; d.slots.cache = 0; d.slots.arena = 0; d.slots.soa_scratch=0;
    d.slots.at.clear(); d.slots.group.clear(); d.slots.owner.clear(); d.slots.pending.clear();
    d.slots.pending_settled = 0; d.slots.pending_landed.store(0, std::memory_order_relaxed);
    d.hybrid_sequence = 0;
}
void create_expert_slots(Device& d, size_t cache, size_t stage, size_t slot_bytes, bool mirror) {
    if (d.slots.base || !slot_bytes || slot_bytes % 256 || stage < 2 || cache + stage > 65536)
        throw std::runtime_error("invalid Straydog expert slot pool");
    for (const auto& entry : d.resident)
        if (entry.second->hybrid && expert_slot_bytes(*entry.second) > slot_bytes)
            throw std::runtime_error("an expert does not fit the Straydog expert slot size");
    if (d.slots.retained_requested) cache=expert_cache_plan(d,cache,stage,slot_bytes,0,0).cache;
    const size_t bytes = (cache + stage) * slot_bytes;   // (`cache` slots of the largest size: expert_slots_carve makes more of it)
    const size_t extra = (hybrid_partial_floats + hybrid_check_scratch_floats()) * 4;
    const size_t available=budget_available(d);
    if (bytes > available || extra > available - bytes)
        throw std::runtime_error("expert slot pool exceeds the Straydog VRAM budget");
    size_t added = 0;
    try {
        d.slots.stage = stage; d.slots.bytes = slot_bytes;
        if (cache != 0 && d.slots.retained_requested && !d.slots.retained_disabled) {
            try { expert_cache_make_segmented(d,cache*slot_bytes,extra); }
            catch (const ExpertCacheOOM&) { d.slots.retained_disabled=true; d.slots.retained_why=13; }
        }
        if (!d.slots.segmented) {
            if (d.slots.retained_requested) d.slots.base=expert_cache_allocate(d,bytes,d.slots.base_reserve);
            else { check(hipMalloc(reinterpret_cast<void**>(&d.slots.base), bytes)); d.used+=bytes; added+=bytes; }
            vram_tag(d.slots.base,"expert slots (one block with the staging)");
            d.slots.stage_bytes=bytes;
            expert_slots_carve(d, cache * slot_bytes);
        }
        // (the first 32 staging slots are the chunks' two buffers; those past them, where there are any, hold prestaged experts)
        d.slots.chunk = std::min<size_t>(stage, 32);
        if (d.slots.retained_requested)
            d.cpu_partial=reinterpret_cast<float*>(expert_cache_allocate(d,extra,d.cpu_partial_reserve));
        else { check(hipMalloc(reinterpret_cast<void**>(&d.cpu_partial), extra)); if (d.slots.segmented) { d.used+=extra; added+=extra; } }
        vram_tag(d.cpu_partial,"expert CPU partial sums");
#if !defined(__HIPCC__)
        check(hipMemset(d.cpu_partial, 0, extra));   // (the counts of a layer's missed experts live here and are added to on every pass: they start at 0)
#else
        { const char* profile = std::getenv("DS41_PROFILE"); if (profile && std::strstr(profile, "hc")) check(hipMemset(d.cpu_partial, 0, extra)); }   // (the check's counters start at 0)
#endif
        if (!d.slots.retained_requested && !d.slots.segmented) { d.used+=extra; added+=extra; }
        // Host (not VRAM) memory: the staging slots' page-locked mirror for gathered prefill copies.
        // A refusal here is named, so the caller can start without the mirror instead of shrinking the cache.
        if (mirror) {
            const hipError_t pinned = hipHostMalloc(reinterpret_cast<void**>(&d.slots.host), d.slots.chunk * slot_bytes, hipHostMallocDefault);
            if (pinned != hipSuccess)
                throw std::runtime_error(std::string(gpu_error_text(pinned)) + " (expert slot staging mirror, code " + std::to_string(int(pinned)) + ")");
            // (a gathered chunk goes over in one copy, the slots' padding past each expert's bytes with it: zeros, never another's bytes)
            std::memset(d.slots.host, 0, d.slots.chunk * slot_bytes);
        }
        check(hipHostMalloc(reinterpret_cast<void**>(&d.exchange), hybrid_exchange_floats * 4, hipHostMallocDefault));
        std::memset(d.exchange, 0, hybrid_exchange_floats * 4);
        check(hipHostGetDevicePointer(reinterpret_cast<void**>(&d.exchange_device), d.exchange, 0));
        check(hipMemsetAsync(d.flags, 0, 16, d.stream));
        check(hipStreamSynchronize(d.stream));
        d.hybrid_sequence = 0;
        check(hipStreamCreate(&d.copy_stream));
        check(hipEventCreateWithFlags(&d.swapped, hipEventDisableTiming));
#if !defined(__HIPCC__)
        // (the staging copy's stream and its fork and join, made here, not in a graph's capture; of the highest priority, as the send stream of qwen_parts.hpp is:
        // the copy starts at once beside the resident experts' launches, which fill the device)
        int least = 0, greatest = 0;
        check(hipDeviceGetStreamPriorityRange(&least, &greatest));
        check(hipStreamCreateWithPriority(&d.stage_stream, hipStreamDefault, greatest));
        check(hipEventCreateWithFlags(&d.stage_fork, hipEventDisableTiming));
        check(hipEventCreateWithFlags(&d.stage_join, hipEventDisableTiming));
#endif
        d.copier = std::make_unique<Background>(d.ordinal);
    } catch (...) {
        rollback_expert_slots(d, added);
        throw;
    }
}

// The nanoseconds since `began`.
inline uint64_t span_ns_since(std::chrono::steady_clock::time_point began) {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - began).count());
}
// A host call of a hybrid span that took the time since `began`: the longest is kept with what it was (Device::span_call_ns). Under a kernel
// run-time limit the GPU awaits the host's result for ~1 s at most (hybrid_await), and a host held up in a call meanwhile is one way to miss it.
inline void span_call_took(Device& d, std::chrono::steady_clock::time_point began, const char* what) {
    const uint64_t ns = span_ns_since(began);
    if (ns > d.span_call_ns) { d.span_call_ns = ns; d.span_call = what; }
}
// A unit's wait for its export and its CPU experts, in nanoseconds: the longest of each is kept (Device::span_export_ns, span_cpu_ns).
inline void span_unit_took(Device& d, size_t layer, uint64_t export_ns, uint64_t cpu_ns) {
    d.span_layer = layer;
    d.span_export_ns = std::max(d.span_export_ns, export_ns);
    d.span_cpu_ns = std::max(d.span_cpu_ns, cpu_ns);
}

// Spin until the GPU publishes this export (pinned memory written by stream-ordered
// copies), failing instead of hanging if the stream reports an error.
void hybrid_wait_export(Device& d, uint32_t expected) {
    volatile uint32_t* published = reinterpret_cast<volatile uint32_t*>(d.exchange + hybrid_sequence_slot);
    // (the count may be ahead of this layer's: the GPU goes on, up to a layer, while the host has not yet read this export)
    for (uint64_t spin = 0; int32_t(*published - expected) < 0; ++spin) {
        if ((spin & 4095) == 4095) {
            const auto queried = std::chrono::steady_clock::now();
            const hipError_t state = hipStreamQuery(d.stream);
            span_call_took(d, queried, "a stream query waiting for an export");
            if (state != hipSuccess && state != hipErrorNotReady) check(state);
            if (state == hipSuccess && int32_t(*published - expected) < 0) throw std::runtime_error("hybrid export was not published");
        }
#ifdef __x86_64__
        __builtin_ia32_pause();
#elif defined(_M_X64)
        _mm_pause();
#endif
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

// Point the plan's host mirror and device table entry for `expert` at `base` (nullptr evicts).
void set_expert(Device& d, ResidentMoe& plan, size_t expert, uint8_t* base, hipStream_t stream) {
    size_t offset = 0;
    for (size_t role = 0; role < 3; ++role) {
        plan.weights[expert * 3 + role].data = base ? base + offset : nullptr;
        plan.weights[expert * 3 + role].layout=slot_soa_layout(d,plan,base,role);
        offset += plan.host_bytes[role];
    }
    auto* entry = static_cast<MoeGroup*>(plan.table) + expert;
    check(hipMemcpyAsync(entry, &plan.weights[expert * 3], 3 * sizeof(Matrix), hipMemcpyHostToDevice, stream));
}
extern "C" void sd_cpu_stream_copy(void* dst, const void* src, size_t bytes);

inline bool hybrid_yield_swap_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool enabled = [] {
        const char* p = std::getenv("STRAYDOG_YIELD_SWAP");
        return !p || std::string(p) != "0";
    }();
    return enabled;
#endif
}

inline void hybrid_copier_yield_if_cpu_busy(Device& d) {
    if (!d.cpu_experts_active.load(std::memory_order_acquire)) return;
    d.copier_waiting.fetch_add(1, std::memory_order_seq_cst);
    if (d.cpu_experts_active.load(std::memory_order_seq_cst)) {
        std::unique_lock<std::mutex> lock(d.copier_mutex);
        d.copier_cv.wait(lock, [&]() { return !d.cpu_experts_active.load(std::memory_order_acquire); });
    }
    d.copier_waiting.fetch_sub(1, std::memory_order_relaxed);
}

void copy_expert(Device& d, const ResidentMoe& plan, size_t expert, uint8_t* base, hipStream_t stream) {
    size_t offset = 0;
    for (size_t role = 0; role < 3; ++role) {
        const uint8_t* source=expert_host(plan,role,expert);
        if (slot_soa_layout(d,plan,base,role)) {
            uint8_t* scratch=expert_scratch_pointer(d);
            check(hipMemcpyAsync(scratch,source,plan.host_bytes[role],hipMemcpyHostToDevice,stream));
            const Matrix& matrix=plan.weights[role];
            expert_soa_pack_launch(scratch,base+offset,matrix.kind,matrix.rows,matrix.cols,stream);
        } else check(hipMemcpyAsync(base+offset,source,plan.host_bytes[role],hipMemcpyHostToDevice,stream));
        offset += plan.host_bytes[role];
    }
}

// Prefill: missing experts are copied into staging slots in chunks on the copy
// stream while earlier chunks compute. Device table entries are switched by a
// kernel in stream order (no host round trip) and restored afterwards.
// (with `region` set, a chunk's matrices lie role by role: the gate of its i-th expert at region[0] + (index + i) * stride[0], and so on)
struct ExpertPointers {
    int32_t expert[hybrid_point_limit]; const uint8_t* base[hybrid_point_limit]; uint32_t count; uint64_t gate, up;
    const uint8_t* region[3]; uint64_t stride[3]; uint32_t index;
    uint32_t layout[hybrid_point_limit][3];
};
__global__ void hybrid_point(MoeGroup* groups, ExpertPointers list) {
    const uint32_t i = threadIdx.x;
    if (i >= list.count) return;
    MoeGroup& group = groups[list.expert[i]];
    if (list.region[0]) {
        for (int role = 0; role < 3; ++role) {
            group.weights[role].data = list.region[role] + size_t(list.index + i) * list.stride[role];
            group.weights[role].layout=0;
        }
        return;
    }
    const uint8_t* base = list.base[i];
    group.weights[0].data = base;
    group.weights[1].data = base ? base + list.gate : nullptr;
    group.weights[2].data = base ? base + list.gate + list.up : nullptr;
    for (int role=0;role<3;++role) group.weights[role].layout=list.layout[i][role];
}
// Gather experts' gate, up and down slices from the mapped banks into the slot images at `slots`.
void hybrid_gather(Device& d, const ResidentMoe& plan, const size_t* experts, size_t count, uint8_t* const* slots,
                   const uint8_t* const* bank_sources) {
    BankReading reading(d);   // (sd_hybrid_repoint waits for the CPU's workers)
    std::vector<const uint8_t*> sources;
    std::vector<uint8_t*> targets;
    std::vector<uint64_t> bytes;
    for (size_t i = 0; i < count; ++i) {
        size_t offset = 0;
        for (size_t role = 0; role < 3; ++role) {
            sources.push_back(bank_sources ? bank_sources[role] + experts[i] * plan.host_bytes[role] : expert_host(plan, role, experts[i]));
            targets.push_back(slots[i] + offset);
            bytes.push_back(plan.host_bytes[role]);
            offset += plan.host_bytes[role];
        }
    }
    if (sd_cpu_gather(d.cpu, sources.data(), targets.data(), bytes.data(), uint32_t(sources.size())))
        throw std::runtime_error(std::string("Straydog CPU gather: ") + sd_cpu_error());
}
void hybrid_point_experts(Device& d, ResidentMoe& plan, const size_t* experts, size_t count, const uint8_t* base,
                          uint8_t* const* regions) {
    for (size_t first = 0; first < count; first += hybrid_point_limit) {
        ExpertPointers list{};
        list.count = uint32_t(std::min(hybrid_point_limit, count - first));
        list.gate = plan.host_bytes[0]; list.up = plan.host_bytes[1];
        if (regions)
            for (int role = 0; role < 3; ++role) { list.region[role] = regions[role]; list.stride[role] = plan.host_bytes[role]; }
        list.index = uint32_t(first);
        for (uint32_t i = 0; i < list.count; ++i) {
            list.expert[i] = int32_t(experts[first + i]);
            list.base[i] = base ? base + (first + i) * d.slots.bytes : nullptr;
        }
        hybrid_point<<<1, hybrid_point_limit, 0, d.stream>>>(static_cast<MoeGroup*>(plan.table), list);
    }
    check(hipGetLastError());
}
// The places of `plan`'s experts the mirror holds for this batch (pregather_start), which may still be landing (pregather_wait); null when it holds
// none of them. A gather ahead of another layer or another batch is waited for and forgotten.
const std::vector<int32_t>* pregather_held(Device& d, const ResidentMoe& plan) {
    auto& pg = d.pregather;
    if (!pg.plan) return nullptr;
    if (pg.plan != &plan || pg.made_position != pg.position || pg.made_rows != pg.rows) { pg.worker->wait(); pg.plan = nullptr; return nullptr; }
    return &pg.place;
}
// Until the mirror's first `through` experts have landed; a gather that failed is rethrown.
void pregather_wait(Device& d, size_t through) {
    auto& pg = d.pregather;
    if (pg.ready.load(std::memory_order_acquire) >= through) return;
    const auto waiting = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> held(pg.lock);
        pg.landed.wait(held, [&]() { return pg.failed.load(std::memory_order_acquire) || pg.ready.load(std::memory_order_acquire) >= through; });
    }
    if (d.phase_on) d.phase_host_ahead_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waiting).count());
    if (pg.failed.load(std::memory_order_acquire)) {
        pg.worker->wait();
        throw std::runtime_error("Straydog gather ahead failed");
    }
}
// What banks::VISIBLE_KEPT keeps of the GPUs' view of host memory beside the page locks (crates/straydog-engine/src/banks.rs): a K/V growth's
// old and new planes at once, a layer-order pass's rows, a GiB for what nothing counts.
constexpr uint64_t visible_kept_bytes = uint64_t(3) << 30;
// The GPU's view of host memory as this process holds it now (Windows: DXGI's NON_LOCAL group, which page-locked memory the GPU reads is
// charged to one to one): the page-locked bytes, the budget and what may be reserved; not `known` where there is no such figure (another
// system, HIP).
struct HostView { bool known = false; uint64_t usage = 0, budget = 0, reservable = 0; };
HostView host_view_now(const Device& d) {
    HostView view;
    view.known = sd_host_visible(int(d.ordinal), &view.usage, &view.budget, &view.reservable) == 1 && view.reservable > 0;
    return view;
}
// A layer's streamed experts are asked for: the next layer's experts that neither its slots nor its tier hold are gathered by the CPU's workers into
// the mirror, on a thread of its own, while this thread settles the layer and queues the next one's dense work; the next layer copies them from
// the mirror by DMA (hybrid_stream_missing). Only where the guess is the set: a batch whose routes cover nearly every expert (rows x top_k routes at
// least four times the experts: e^-4 of them unused) and a layer whose banks the workers gather (not page-locked, not held as copies, not a
// layer-order pass), and a batch of Pregather::min_rows or more. On Windows unless STRAYDOG_PREGATHER=0 (Device::Pregather).
void pregather_start(Device& d) {
    auto& pg = d.pregather;
    if (pg.plan) pg.plan = nullptr;   // (gathered ahead for a layer that streamed nothing)
    if (pg.worker) pg.worker->wait();   // (the last gather ahead may still be landing: the mirror is written again below)
    const ResidentMoe* next = pg.next;
    if (pg.disabled || !next || !next->hybrid || next->layer_prefill || next->host_copy || !d.slots.host || !d.cpu || next->mapped[0] ||
        pg.rows * qwen_moe_sizes(d.qwen_model).top_k < 4 * next->experts || pg.rows < pg.min_rows || !d.slots.bytes)
        return;
    std::vector<size_t> experts;
    // (those the last batch through that layer routed to, where there was one: a request's next batch reads the text that followed)
    const bool guessed = next->last_routed.size() == next->experts;
    for (size_t expert = 0; expert < next->experts; ++expert)
        if (next->slot_of[expert] < 0 && !expert_tiered(*next, expert) && (!guessed || next->last_routed[expert])) experts.push_back(expert);
    if (experts.size() < 16) return;
    if (pg.capacity < experts.size()) {
        if (pg.read_pending) { check(hipEventSynchronize(pg.read)); pg.read_pending = false; }
        if (pg.mirror) { check(hipHostFree(pg.mirror)); pg.mirror = nullptr; pg.capacity = 0; }
        // Room for the layer that gathers the most, once: allocated layer by layer as wider ones came, the page-locked mirror and its zeroing
        // fall in the middle of a prompt (on an R9700, two 2,127-token batches with the gather ahead had a moe_combine of 264 ms, 30 ms at
        // most without).
        size_t room = experts.size();
        for (const auto& entry : d.resident) {
            const ResidentMoe& plan = *entry.second;
            if (!plan.hybrid || plan.host_copy || plan.mapped[0]) continue;
            size_t gathered = 0;
            for (size_t expert = 0; expert < plan.experts; ++expert) gathered += plan.slot_of[expert] < 0 && !expert_tiered(plan, expert);
            room = std::max(room, gathered);
        }
        // The mirror is made only where what the process holds of the GPU's view of host memory, the mirror and what is kept fit what it may
        // reserve: past it, an RTX 4060's work faulted with an illegal memory access, with VRAM and the commit to spare (20.2 GiB of banks and
        // tier and 1.5 of state of 23.6 reservable, the mirror made at the first wide batch after a start's first request). Without it the
        // experts go over the bus as they did before the gather ahead. One line in the log says which it was, with the figures.
        const size_t bytes = room * d.slots.bytes;
        const double gib = double(uint64_t(1) << 30);
        const HostView view = host_view_now(d);
        if (view.known && view.usage + bytes + visible_kept_bytes > view.reservable) {
            std::fprintf(stderr, "Straydog gather ahead: off, no mirror of %.2f GiB: the GPU's view of host memory holds %.2f GiB of %.2f GiB reservable "
                                 "(budget %.2f GiB), %.2f GiB kept; the experts go over the bus as they do without it\n", double(bytes) / gib,
                         double(view.usage) / gib, double(view.reservable) / gib, double(view.budget) / gib, double(visible_kept_bytes) / gib);
            pg.disabled = true;
            return;
        }
        // (a machine that refuses this much page-locked memory goes on without gathering ahead)
        const hipError_t made = hipHostMalloc(reinterpret_cast<void**>(&pg.mirror), bytes, hipHostMallocDefault);
        if (made != hipSuccess) {
            (void)hipGetLastError();
            std::fprintf(stderr, "Straydog gather ahead: off, the mirror of %.2f GiB was refused (%s)\n", double(bytes) / gib, gpu_error_text(made));
            pg.mirror = nullptr; pg.disabled = true;
            return;
        }
        std::memset(pg.mirror, 0, bytes);   // (the slots' padding past each expert's bytes, as the staging mirror's)
        pg.capacity = room;
        if (view.known) {
            const HostView now = host_view_now(d);
            std::fprintf(stderr, "Straydog gather ahead: a mirror of %.2f GiB page-locked; the GPU's view of host memory holds %.2f GiB of %.2f GiB "
                                 "reservable (%.2f GiB before it, budget %.2f GiB), %.2f GiB kept\n", double(bytes) / gib, double(now.usage) / gib,
                         double(now.reservable) / gib, double(view.usage) / gib, double(now.budget) / gib, double(visible_kept_bytes) / gib);
        }
    }
    if (!pg.read) check(hipEventCreateWithFlags(&pg.read, hipEventDisableTiming));
    if (!pg.worker) pg.worker = std::make_unique<Background>(d.ordinal);
    pg.place.assign(next->experts, -1);
    for (size_t i = 0; i < experts.size(); ++i) pg.place[experts[i]] = int32_t(i);
    pg.plan = next; pg.made_position = pg.position; pg.made_rows = pg.rows;
    pg.gathered += experts.size();
    const bool wait_read = pg.read_pending;
    pg.read_pending = false;
    pg.ready.store(0, std::memory_order_release);
    pg.failed.store(false, std::memory_order_release);
    Device* device = &d;
    const size_t step = std::max<size_t>(1, std::min(d.slots.chunk / 2, hybrid_point_limit));   // (the streamed chunks' size)
    pg.worker->run([device, next, experts = std::move(experts), wait_read, step]() {
        auto& pg = device->pregather;
        try {
            // (the copies of the last gather ahead out of the mirror have landed before it is written again)
            if (wait_read) check(hipEventSynchronize(pg.read));
            std::vector<uint8_t*> targets;
            for (size_t first = 0; first < experts.size(); first += step) {
                const size_t count = std::min(step, experts.size() - first);
                targets.clear();
                for (size_t i = 0; i < count; ++i) targets.push_back(pg.mirror + (first + i) * device->slots.bytes);
                hybrid_gather(*device, *next, experts.data() + first, count, targets.data(), nullptr);
                { std::lock_guard<std::mutex> held(pg.lock); pg.ready.store(first + count, std::memory_order_release); }
                pg.landed.notify_all();
            }
        } catch (...) {
            { std::lock_guard<std::mutex> held(pg.lock); pg.failed.store(true, std::memory_order_release); }
            pg.landed.notify_all();
            throw;
        }
    });
}
#if !defined(__HIPCC__)
// Prestage (CUDA): the staging slots past the chunks' two buffers hold, for a wide prompt batch's layer, the experts its slots do not hold
// that the last batch through the layer used most. Their copies go over the bus from the layer's page-locked banks beside the layer's own
// dense work (they are asked for before its router has run), and the experts the batch then needs among them are computed with the resident
// ones, with no wait for the bus; the others stream in chunks as ever. The bytes the GEMMs read are the banks' bytes, whichever way they came.
struct EachPointers { int32_t expert[hybrid_point_limit]; const uint8_t* data[hybrid_point_limit][3]; uint32_t count; };
__global__ void hybrid_point_each(MoeGroup* groups, EachPointers list) {
    const uint32_t i = threadIdx.x;
    if (i >= list.count) return;
    MoeGroup& group = groups[list.expert[i]];
    for (int role = 0; role < 3; ++role) { group.weights[role].data=list.data[i][role]; group.weights[role].layout=0; }
}
void prestage_issue(Device& d, ResidentMoe& plan) {
    auto& ps = d.prestage;
    ps.plan = nullptr; ps.experts.clear();
    if (d.copier) d.copier->wait();   // the copy stream is this thread's again
    if (!ps.event) {
        check(hipEventCreateWithFlags(&ps.event, hipEventDisableTiming));
    } else {
        check(hipEventSynchronize(ps.event));   // (copies of a layer that did not use them are done before these overwrite the region)
    }
    const size_t capacity = prestage_capacity(d);
    std::vector<size_t> candidates;
    const bool history = plan.last_counts.size() == plan.experts;
    for (size_t expert = 0; expert < plan.experts; ++expert)
        if (plan.slot_of[expert] < 0 && (!history || plan.last_counts[expert] > 0)) candidates.push_back(expert);
    if (candidates.size() > capacity) {
        std::stable_sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
            return history ? plan.last_counts[a] > plan.last_counts[b] : plan.usage[a] > plan.usage[b];
        });
        candidates.resize(capacity);
    }
    std::sort(candidates.begin(), candidates.end());
    if (candidates.empty()) return;
    uint8_t* regions[3];
    prestage_regions(d, plan, regions);
    for (size_t i = 0; i < candidates.size();) {
        size_t j = i + 1;
        while (j < candidates.size() && candidates[j] == candidates[j - 1] + 1 && expert_host_follows(plan, candidates[j - 1], candidates[j])) ++j;
        for (size_t role = 0; role < 3; ++role)
            check(hipMemcpyAsync(regions[role] + i * plan.host_bytes[role], expert_host(plan, role, candidates[i]),
                                 (j - i) * plan.host_bytes[role], hipMemcpyHostToDevice, d.copy_stream));
        i = j;
    }
    check(hipEventRecord(ps.event, d.copy_stream));
    ps.position.assign(plan.experts, -1);
    for (size_t i = 0; i < candidates.size(); ++i) ps.position[candidates[i]] = int32_t(i);
    if (d.phase_on) { d.phase_prestage_issued += candidates.size(); d.phase_bus_bytes += candidates.size() * expert_slot_bytes(plan); }
    ps.experts = std::move(candidates);
    ps.plan = &plan;
}
// Point (or, `clear`, empty) the table entries of `experts` at (from) their prestaged copies.
void hybrid_point_staged(Device& d, ResidentMoe& plan, const size_t* experts, size_t count, bool clear) {
    uint8_t* regions[3];
    prestage_regions(d, plan, regions);
    for (size_t first = 0; first < count; first += hybrid_point_limit) {
        EachPointers list{};
        list.count = uint32_t(std::min(hybrid_point_limit, count - first));
        for (uint32_t i = 0; i < list.count; ++i) {
            const size_t expert = experts[first + i];
            list.expert[i] = int32_t(expert);
            for (size_t role = 0; role < 3; ++role)
                list.data[i][role] = clear ? nullptr : regions[role] + size_t(d.prestage.position[expert]) * plan.host_bytes[role];
        }
        hybrid_point_each<<<1, hybrid_point_limit, 0, d.stream>>>(static_cast<MoeGroup*>(plan.table), list);
    }
    check(hipGetLastError());
}
#endif
// Routing scores blend a short-window EMA (hybrid_fast_decay) with a long-window
// decode-only EMA (hybrid_slow_decay), both normalized to the reference scale
// 1 / (1 - hybrid_token_decay) so every layer's scores stay comparable and the
// hysteresis threshold remains invariant:
// - The short EMA reacts within a few tokens without letting a single one-off hit
//   evict warm residents (0.97 vs 0.95).
// - The slow decode EMA retains session-recurring experts (reasoning, tool calls,
//   formatting) across long prose replies so turn boundaries do not start cold.
// - Once a token has been decoded, a whole prompt (even across multiple batches of
//   a layer-order pass) moves the fast EMA by at most hybrid_prompt_tokens decoded
//   tokens and never overwrites the slow decode EMA. Before decoding starts, the
//   first prompt replaces the warm-start scores as before.
double hybrid_token_decay = 0.95;
constexpr double hybrid_fast_decay = 0.97;
constexpr double hybrid_slow_decay = 0.999;
constexpr double hybrid_slow_weight = 0.40;
constexpr double hybrid_prompt_tokens = 8;
static void hybrid_combine_usage(ResidentMoe& plan) {
    if (!plan.usage_decoded || plan.usage_slow_weight <= 0.0) {
        plan.usage = plan.usage_fast;
        return;
    }
    const double fast_w = 1.0 - hybrid_slow_weight * plan.usage_slow_weight;
    for (size_t expert = 0; expert < plan.experts; ++expert)
        plan.usage[expert] = fast_w * plan.usage_fast[expert] + hybrid_slow_weight * plan.usage_slow[expert];
}
void hybrid_observe_batch(ResidentMoe& plan, const unsigned* counts, size_t tokens, const int32_t* tail, size_t tail_tokens, size_t top_k) {
    const double decay = hybrid_fast_decay;
    const double step_gain = (1.0 - decay) / (1.0 - hybrid_token_decay);
    std::vector<double> recent(plan.experts, 0.0), tail_counts(plan.experts, 0.0);
    double weight = step_gain;
    for (size_t t = tail_tokens; t-- > 0; weight *= decay)
        for (size_t route = 0; route < top_k; ++route) {
            const size_t expert = size_t(tail[t * top_k + route]);
            if (expert >= plan.experts) throw std::runtime_error("invalid hybrid prompt route");
            recent[expert] += weight; tail_counts[expert] += 1;
        }
    const size_t head = tokens - tail_tokens;
    const double head_weight = head ? weight * (1 - std::pow(decay, double(head))) / ((1 - decay) * double(head)) : 0;
    if (plan.usage_decoded) {
        if (!plan.usage_in_prompt) {
            plan.usage_in_prompt = true;
            plan.usage_prompt_base = plan.usage_fast;
            plan.usage_prompt_ema.assign(plan.experts, 0.0);
            plan.usage_prompt_tokens = 0.0;
        }
        const double batch_decay = std::pow(decay, double(tokens));
        for (size_t expert = 0; expert < plan.experts; ++expert) {
            const double contrib = (counts[expert] - tail_counts[expert]) * head_weight + recent[expert];
            plan.usage_prompt_ema[expert] = plan.usage_prompt_ema[expert] * batch_decay + contrib;
        }
        plan.usage_prompt_tokens += double(tokens);
        const double total_whole = std::pow(decay, plan.usage_prompt_tokens);
        const double keep = std::pow(decay, std::min(plan.usage_prompt_tokens, hybrid_prompt_tokens));
        const double denom = 1.0 - total_whole;
        const double scale = (plan.usage_prompt_tokens > 0 && denom > 1e-12) ? (1.0 - keep) / denom : 0.0;
        for (size_t expert = 0; expert < plan.experts; ++expert)
            plan.usage_fast[expert] = plan.usage_prompt_base[expert] * keep + plan.usage_prompt_ema[expert] * scale;
    } else {
        const double whole = std::pow(decay, double(tokens));
        const double keep = whole;
        const double denom = 1.0 - whole;
        const double scale = (tokens && denom > 1e-12) ? (1.0 - keep) / denom : 0.0;
        for (size_t expert = 0; expert < plan.experts; ++expert)
            plan.usage_fast[expert] = plan.usage_fast[expert] * keep + ((counts[expert] - tail_counts[expert]) * head_weight + recent[expert]) * scale;
    }
    hybrid_combine_usage(plan);
}
// (an entry: the counts, then from deferred_tail_offset the last routes, top_k a token; deferred_slots entries, 4 MiB page-locked)
void observe_deferred(Device& d, bool all) {
    while (!d.deferred.empty()) {
        const Device::DeferredObservation next = d.deferred.front();
        const hipEvent_t landed = d.deferred_events[next.slot];
        if (all) {
            check(hipEventSynchronize(landed));
        } else {
            const hipError_t state = hipEventQuery(landed);
            if (state == hipErrorNotReady) return;
            check(state);
        }
        const uint8_t* entry = d.deferred_host + next.slot * deferred_entry_bytes;
        const auto* counts = reinterpret_cast<const unsigned*>(entry);
        hybrid_observe_batch(*next.plan, counts, next.steps, reinterpret_cast<const int32_t*>(entry + deferred_tail_offset), next.tail,
                             qwen_moe_sizes(d.qwen_model).top_k);
        if (d.phase_on) for (size_t expert = 0; expert < next.plan->experts; ++expert) d.phase_routes[0] += counts[expert];
        d.deferred.pop_front();
    }
}
bool defer_observation(Device& d, ResidentMoe& plan, const unsigned* counts, size_t groups_count, const int32_t* selected, size_t steps) {
    const size_t tail = std::min(steps, hybrid_prompt_tail);
    if (!observation_deferrable(groups_count, steps)) return false;
    if (!d.deferred_host) {
        void* host = nullptr;
        check(hipHostMalloc(&host, deferred_slots * deferred_entry_bytes, hipHostMallocDefault));
        d.deferred_host = static_cast<uint8_t*>(host);
        d.deferred_events.assign(deferred_slots, nullptr);
        for (hipEvent_t& event : d.deferred_events) check(hipEventCreateWithFlags(&event, hipEventDisableTiming));
    }
    // (every entry waiting: the oldest is observed, its copies waited for, before its entry takes this chunk's)
    if (d.deferred.size() == deferred_slots) {
        const Device::DeferredObservation oldest = d.deferred.front();
        check(hipEventSynchronize(d.deferred_events[oldest.slot]));
        observe_deferred(d, false);
    }
    const size_t slot = d.deferred_next;
    d.deferred_next = (slot + 1) % deferred_slots;
    uint8_t* entry = d.deferred_host + slot * deferred_entry_bytes;
    // (on the device's stream: the next chunk's routing, queued after, writes the same counts and routes)
    check(hipMemcpyAsync(entry, counts, groups_count * 4, hipMemcpyDeviceToHost, d.stream));
    const size_t top_k = qwen_moe_sizes(d.qwen_model).top_k;
    if (tail) check(hipMemcpyAsync(entry + deferred_tail_offset, selected + (steps - tail) * top_k, tail * top_k * 4, hipMemcpyDeviceToHost, d.stream));
    check(hipEventRecord(d.deferred_events[slot], d.stream));
    d.deferred.push_back({&plan, steps, tail, slot});
    return true;
}
// (`selected`: a token's top_k routes)
void hybrid_observe_token(ResidentMoe& plan, const size_t* selected, size_t top_k) {
    constexpr double fast_step = (1.0 - hybrid_fast_decay) / (1.0 - 0.95);
    constexpr double slow_step = (1.0 - hybrid_slow_decay) / (1.0 - 0.95);
    plan.usage_decoded = true;
    plan.usage_in_prompt = false;
    plan.usage_prompt_tokens = 0.0;
    for (double& value : plan.usage_fast) value *= hybrid_fast_decay;
    for (size_t route = 0; route < top_k; ++route) plan.usage_fast[selected[route]] += fast_step;
    for (double& value : plan.usage_slow) value *= hybrid_slow_decay;
    for (size_t route = 0; route < top_k; ++route) plan.usage_slow[selected[route]] += slow_step;
    plan.usage_slow_weight = plan.usage_slow_weight * hybrid_slow_decay + (1.0 - hybrid_slow_decay);
    hybrid_combine_usage(plan);
}

// Swap in higher-scoring experts. Table switches run in stream order through
// kernels and the copy stream, so asynchronous swaps never expose a slot that is
// still being written or read; the host follows the residency the GPU exports.
// Table updates for (expert, base) pairs of one plan; a null base marks the expert absent.
void hybrid_point_list(Device& d, ResidentMoe& plan, const std::vector<std::pair<size_t, const uint8_t*>>& items) {
    for (size_t first = 0; first < items.size(); first += hybrid_point_limit) {
        ExpertPointers list{};
        list.count = uint32_t(std::min(hybrid_point_limit, items.size() - first));
        list.gate = plan.host_bytes[0]; list.up = plan.host_bytes[1];
        for (uint32_t i = 0; i < list.count; ++i) {
            list.expert[i] = int32_t(items[first + i].first);
            list.base[i] = items[first + i].second;
            for (size_t role=0;role<3;++role) list.layout[i][role]=slot_soa_layout(d,plan,list.base[i],role);
        }
        hybrid_point<<<1, hybrid_point_limit, 0, d.stream>>>(static_cast<MoeGroup*>(plan.table), list);
    }
    check(hipGetLastError());
}
static void hybrid_publish_pending(Device& d, size_t begin, size_t end) {
    if (begin >= end) return;
    std::unordered_map<ResidentMoe*, std::vector<std::pair<size_t, const uint8_t*>>> loaded;
    for (size_t i = begin; i < end; ++i) {
        const size_t slot = d.slots.pending[i];
        ResidentMoe* plan = d.slots.owner[slot].first;
        const size_t expert = size_t(d.slots.owner[slot].second);
        uint8_t* base = expert_slot_pointer(d, slot);
        loaded[plan].emplace_back(expert, base);
        plan->slot_of[expert] = int32_t(slot);
        plan->weights[expert * 3].data = base;
    }
    for (const auto& item : loaded) hybrid_point_list(d, *item.first, item.second);
}
// Swapped-in experts become visible only after their copies have landed; until
// then they stay absent (CPU in decode, streamed in prefill). Returns false while
// the copies are still in flight and `wait` is not set. During bulk ping-pong refills,
// already-landed hottest prefixes are published incrementally into GPU slot tables.
bool hybrid_settle(Device& d, bool wait) {
    if (d.slots.pending.empty()) return true;
    auto publish_ready = [&]() {
        const size_t ready = std::min(d.slots.pending.size(), d.slots.pending_landed.load(std::memory_order_acquire));
        const size_t delta = ready > d.slots.pending_settled ? ready - d.slots.pending_settled : 0;
        if (delta >= (d.slots.pending_settled == 0 ? 16 : 64)) {
            hybrid_publish_pending(d, d.slots.pending_settled, ready);
            d.slots.pending_settled = ready;
        }
    };
    if (d.copier) {
        if (!wait && d.copier->busy()) { publish_ready(); return false; }
        d.copier->wait();   // the copies are issued and d.swapped is recorded (or the failure rethrown)
    }
    if (wait) check(hipEventSynchronize(d.swapped));
    else {
        const hipError_t state = hipEventQuery(d.swapped);
        if (state == hipErrorNotReady) { publish_ready(); return false; }
        check(state);
    }
    hybrid_publish_pending(d, d.slots.pending_settled, d.slots.pending.size());
    d.slots.pending.clear();
    d.slots.pending_settled = 0;
    d.slots.pending_landed.store(0, std::memory_order_relaxed);
    return true;
}

// Every expert leaves the slots and their VRAM goes; the table says so before the next kernel. Keeps the stage's size and
// its host mirror; restore_expert_slots gives the pool its VRAM back at the size that then fits.
void release_expert_slots(Device& d) {
    d.slots.growth.reset();
    expert_cache_free(d,d.slots.untracked_kv,d.slots.untracked_kv_bytes,d.slots.untracked_kv_reserve);
    if (!d.slots.base && !d.slots.segmented) return;
    if (d.slots.segmented) { expert_cache_quiesce(d); kv_clear_graphs(d); }
    hybrid_settle(d, true);
    for (auto& item : d.resident) {
        if (!item.second->hybrid) continue;
        ResidentMoe& plan = *item.second;
        std::vector<std::pair<size_t, const uint8_t*>> absent;
        for (size_t expert = 0; expert < plan.experts; ++expert)
            if (plan.slot_of[expert] >= 0) {
                absent.emplace_back(expert, nullptr); plan.slot_of[expert] = -1;
                if (d.slots.segmented) for (size_t role=0;role<3;++role) {
                    plan.weights[expert*3+role].data=nullptr; plan.weights[expert*3+role].layout=0;
                }
            }
        hybrid_point_list(d, plan, absent);
    }
    check(hipStreamSynchronize(d.stream));
    if (d.copy_stream) check(hipStreamSynchronize(d.copy_stream));
    if (d.slots.segmented) expert_cache_free_segmented(d);
    else {
        if (d.slots.retained_requested) expert_cache_free(d,d.slots.base,d.slots.stage_bytes,d.slots.base_reserve);
        else { check(hipFree(d.slots.base)); d.used-=d.slots.arena+d.slots.stage*d.slots.bytes; d.slots.stage_bytes=0; }
    }
    d.prestage.plan = nullptr; d.prestage.experts.clear();   // (the region went with the pool)
    d.slots.base = nullptr;
    d.slots.cache = 0;
    d.slots.arena = 0;
    d.slots.soa_scratch=0;
    d.slots.at.clear(); d.slots.group.clear();
    d.slots.owner.clear();
}
// The end of the message of a growth or a pool that found no memory (crates/straydog/src/worker.rs: not fatal).
constexpr const char* kv_no_memory = "not enough host memory for the K/V of this sequence";
// The same for a K/V held in VRAM (sd_kv_grow): the device has no room for the longer one beside what it holds.
constexpr const char* kv_no_vram = "not enough VRAM for the K/V of this sequence";
void restore_expert_slots(Device& d, size_t cache) {
    if (d.slots.base || !d.slots.bytes) throw std::runtime_error("invalid Straydog expert slot pool");
    if (!cache) d.slots.restore_cap_live=false;
    if (d.slots.retained_requested) cache=expert_cache_plan(d,cache,d.slots.stage,d.slots.bytes,0,0).cache;
    size_t bytes = (cache + d.slots.stage) * d.slots.bytes;
    if (bytes > budget_available(d)) throw std::runtime_error("expert slot pool exceeds the Straydog VRAM budget");
    if (cache != 0 && d.slots.retained_requested && !d.slots.retained_disabled) {
        try {
            expert_cache_make_segmented(d,cache*d.slots.bytes,0);
            kv_clear_graphs(d);
            d.slots.restore_cap_live=false;
            return;
        } catch (const ExpertCacheOOM&) { d.slots.retained_disabled=true; d.slots.retained_why=14; }
    }
    // The budget was measured at the start: other programs may hold what it counted by now, and a sequence must not die of that
    // when the experts that find no slot can run on the CPU. A smaller pool, then, down to the stage alone.
    while (true) {
        hipError_t error=hipSuccess;
        if (d.slots.retained_requested) {
            try { d.slots.base=expert_cache_allocate(d,bytes,d.slots.base_reserve); }
            catch (const ExpertCacheOOM&) { error=hipErrorOutOfMemory; }
        } else error=hipMalloc(reinterpret_cast<void**>(&d.slots.base),bytes);
        if (error == hipSuccess) { vram_tag(d.slots.base,"expert slots (one block with the staging)"); break; }
        if (error != hipErrorOutOfMemory) check(error);
        (void)hipGetLastError();
        d.slots.base = nullptr;
        std::fprintf(stderr, "Straydog: no VRAM for %zu MiB of expert slots\n", bytes >> 20);
        // (not even the stage: the request fails, and the next one asks for the pool again)
        if (!cache) throw std::runtime_error(kv_no_memory);
        cache = cache < 16 ? 0 : cache / 8 * 7;
        bytes = (cache + d.slots.stage) * d.slots.bytes;
    }
    if (!d.slots.retained_requested) d.used += bytes;
    d.slots.stage_bytes=bytes;
    expert_slots_carve(d, cache * d.slots.bytes);
    // The pool is at another address now, and its arena another size: the staging slots (base + arena, CUDA's assist) that the hybrid
    // layers' captured graphs hold by value are gone, and a replay would read and write freed memory. A K/V growth has dropped them
    // already (sd_kv_grow); a raised budget and a long prompt's end have not. Restores are rare: capturing again costs little.
    kv_clear_graphs(d);
    d.slots.restore_cap_live=false;
}

// Bounded swaps (max_swaps > 0) never block the compute stream: victims are
// unmapped in stream order, the copy stream loads the new experts after that,
// and hybrid_settle maps them once loaded. A refresh in flight skips the round.
void hybrid_rebalance(Device& d, size_t max_swaps, bool wait) {
    observe_deferred(d, true);
    // A rebalance after prefill completes the prompt's observation window even for single-token
    // (prefill-only) requests that never call hybrid_observe_token.
    for (auto& item : d.resident) if (item.second->hybrid) {
        item.second->usage_in_prompt = false;
        item.second->usage_prompt_tokens = 0.0;
    }
    if (!d.slots.base || !hybrid_settle(d, wait)) return;
    struct Entry { ResidentMoe* plan; size_t expert; double score; };
    const auto order = [](const Entry& a, const Entry& b) {
        return a.score != b.score ? a.score > b.score : a.plan != b.plan ? a.plan < b.plan : a.expert < b.expert;
    };
    const auto weakest = [&](const Entry& a, const Entry& b) { return order(b, a); };
    size_t group_count = 0;
    for (const uint8_t group : d.slots.group) group_count = std::max(group_count, size_t(group) + 1);
    // A layer's size group can have no slots, including a stage-only pool.
    for (const auto& item : d.resident)
        if (item.second->hybrid) group_count = std::max(group_count, size_t(item.second->slot_group) + 1);
    std::vector<std::vector<Entry>> residents(group_count), waiting(group_count);
    std::vector<std::vector<size_t>> free_slots(group_count);
    // Bounded refreshes only need each group's strongest candidates and weakest residents: the `max_swaps` first of each order are kept as
    // the experts are scanned, in that order (the orders are total, so they are the ones a sort of every expert would put first). Every
    // expert listed and then partially sorted took the host 0.15 ms a refresh, and 1.85 ms where its cores are shared and slow (27 plans,
    // 9,720 slots: a verification pass of a pair of RTX 3090 there spent that between a span's end and the next device's start).
    // (a bound above the few hundred a decoding refresh asks for is a prompt's whole re-pick: every expert is listed and sorted, as with no
    // bound. Kept in order as they were scanned, a device's 9,700 residents were 560 MB of moves, 35 ms of a slow host after every prompt.)
    const bool listed = !max_swaps || max_swaps > 512;
    const auto keep = [max_swaps, listed](std::vector<Entry>& kept, const Entry& entry, const auto& before, bool strongest) {
        if (listed) { kept.push_back(entry); return; }
        if (kept.size() == max_swaps) {
            // (most experts fall here, at one comparison of scores: the order's other keys only part equal scores)
            const double last = kept.back().score;
            if (strongest ? entry.score < last : entry.score > last) return;
            if (!before(entry, kept.back())) return;
            kept.pop_back();
        }
        kept.insert(std::upper_bound(kept.begin(), kept.end(), entry, before), entry);
    };
    for (size_t slot = 0; slot < d.slots.cache; ++slot) if (!d.slots.owner[slot].first) free_slots[d.slots.group[slot]].push_back(slot);
    if (!listed) for (size_t g = 0; g < group_count; ++g) { residents[g].reserve(max_swaps + 1); waiting[g].reserve(max_swaps + 1); }
    for (auto& item : d.resident) {
        if (!item.second->hybrid) continue;
        ResidentMoe& plan = *item.second;
        const bool fill_cold = plan.drafter && !free_slots[plan.slot_group].empty();
        for (size_t expert = 0; expert < plan.experts; ++expert) {
            if (plan.slot_of[expert] >= 0) keep(residents[plan.slot_group], {&plan, expert, plan.usage[expert]}, weakest, false);
            else if (plan.slot_of[expert] == -1 && (plan.usage[expert] > 0 || fill_cold)) keep(waiting[plan.slot_group], {&plan, expert, plan.usage[expert]}, order, true);
        }
    }
    std::vector<Entry> candidates;
    for (size_t g = 0; g < group_count; ++g) {
        candidates.insert(candidates.end(), waiting[g].begin(), waiting[g].end());
        // (a refresh that listed every resident ranks them)
        if (listed) std::sort(residents[g].begin(), residents[g].end(), weakest);
    }
    std::sort(candidates.begin(), candidates.end(), order);
    std::unordered_map<ResidentMoe*, std::vector<std::pair<size_t, const uint8_t*>>> released;
    std::vector<size_t> victim(group_count, 0), next_free(group_count, 0);
    // Fill empty slots across every size group first so bounded refreshes never leave
    // vacant slots behind while spending their budget evicting live residents.
    size_t total_free = 0;
    for (size_t g = 0; g < group_count; ++g) total_free += free_slots[g].size();
    const size_t evict_cap = (!wait && max_swaps && total_free)
        ? (max_swaps > total_free ? max_swaps - total_free : 0)
        : (max_swaps ? max_swaps : SIZE_MAX);
    std::vector<uint8_t> taken(candidates.size(), 0);
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
        if (max_swaps && d.slots.pending.size() == max_swaps) break;
        const Entry& candidate = candidates[ci];
        const size_t g = candidate.plan->slot_group;
        if (next_free[g] >= free_slots[g].size()) continue;
        const size_t slot = free_slots[g][next_free[g]++];
        taken[ci] = 1;
        candidate.plan->slot_of[candidate.expert] = -2;   // loading
        d.slots.owner[slot] = {candidate.plan, int32_t(candidate.expert)};
        d.slots.pending.push_back(slot);
    }
    size_t evicted = 0;
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
        if (max_swaps && d.slots.pending.size() == max_swaps) break;
        if (evicted >= evict_cap) break;
        if (taken[ci]) continue;
        const Entry& candidate = candidates[ci];
        const size_t g = candidate.plan->slot_group;
        // Hysteresis: replace only clearly weaker residents.
        if (victim[g] == residents[g].size() || candidate.score <= residents[g][victim[g]].score * 1.25 + 0.05) continue;
        const Entry& old = residents[g][victim[g]++];
        const size_t slot = size_t(old.plan->slot_of[old.expert]);
        released[old.plan].emplace_back(old.expert, nullptr);
        old.plan->slot_of[old.expert] = -1;
        old.plan->weights[old.expert * 3].data = nullptr;
        candidate.plan->slot_of[candidate.expert] = -2;   // loading
        d.slots.owner[slot] = {candidate.plan, int32_t(candidate.expert)};
        d.slots.pending.push_back(slot);
        ++evicted;
    }
    if (d.slots.pending.empty()) return;
    for (const auto& item : released) hybrid_point_list(d, *item.first, item.second);
    hipEvent_t unmapped = nullptr;
    check(hipEventCreateWithFlags(&unmapped, hipEventDisableTiming));
    check(hipEventRecord(unmapped, d.stream));
    check(hipStreamWaitEvent(d.copy_stream, unmapped, 0));
    cleanup(hipEventDestroy(unmapped));
    // Copies from pageable mappings block the issuing thread until staged, so bounded
    // swaps are issued from the device's background thread; hybrid_settle waits for it.
    struct Copy { ResidentMoe* plan; size_t expert; uint8_t* base; };
    std::vector<Copy> copies;
    for (const size_t slot : d.slots.pending)
        copies.push_back({d.slots.owner[slot].first, size_t(d.slots.owner[slot].second), expert_slot_pointer(d,slot)});
    d.slots.pending_settled = 0;
    d.slots.pending_landed.store(0, std::memory_order_relaxed);
    const bool yield_staged = !wait && d.copier && d.slots.host && d.slots.chunk >= 2 && hybrid_yield_swap_enabled();
    auto issue = [&d, copies, yield_staged]() {
        const size_t half = std::max<size_t>(1, d.slots.chunk / 2);
        const bool pingpong = yield_staged && copies.size() > d.slots.chunk;
        hipEvent_t half_done[2] = {nullptr, nullptr};
        bool armed[2] = {false, false};
        size_t half_end[2] = {0, 0};
        if (pingpong) {
            for (int b = 0; b < 2; ++b) check(hipEventCreateWithFlags(&half_done[b], hipEventDisableTiming));
        }
        try {
            if (!pingpong) {
                for (const Copy& copy : copies) prefetch_experts(d, *copy.plan, &copy.expert, 1);
            }
            for (size_t idx = 0; idx < copies.size(); ++idx) {
                const size_t local = pingpong ? (idx % half) : idx;
                const int buf = pingpong ? int((idx / half) & 1) : 0;
                if (pingpong && local == 0) {
                    if (armed[buf]) {
                        check(hipEventSynchronize(half_done[buf]));
                        armed[buf] = false;
                        // All copies up to half_end[buf] are now device-wide visible in VRAM.
                        d.slots.pending_landed.store(half_end[buf], std::memory_order_release);
                    }
                    const size_t end = std::min(copies.size(), idx + half);
                    for (size_t j = idx; j < end; ++j) prefetch_experts(d, *copies[j].plan, &copies[j].expert, 1);
                }
                const Copy& copy = copies[idx];
                const ResidentMoe& plan = *copy.plan;
                const bool already_pinned = plan.mapped[0] != nullptr || expert_tiered(plan, copy.expert);
                if (!yield_staged || already_pinned) {
                    copy_expert(d, plan, copy.expert, copy.base, d.copy_stream);
                } else {
                    const size_t slot_idx = pingpong ? (size_t(buf) * half + local) : idx;
                    uint8_t* stage = d.slots.host + slot_idx * d.slots.bytes;
                    size_t offset = 0;
                    bool any_soa = false;
                    constexpr size_t chunk_bytes = 65536;
                    for (size_t role = 0; role < 3; ++role) {
                        const uint8_t* source = expert_host(plan, role, copy.expert);
                        const size_t total = plan.host_bytes[role];
                        any_soa |= slot_soa_layout(d, plan, copy.base, role);
                        for (size_t pos = 0; pos < total; pos += chunk_bytes) {
                            // Only yield to CPU experts on small steady-state swaps; during bulk refills
                            // (pingpong), yielding starves slot refilling while empty slots keep the CPU busy.
                            if (!pingpong) hybrid_copier_yield_if_cpu_busy(d);
                            BankReading reading(d);
                            const size_t step = std::min(chunk_bytes, total - pos);
                            sd_cpu_stream_copy(stage + offset + pos, source + pos, step);
                        }
                        offset += total;
                    }
                    if (!any_soa) {
                        check(hipMemcpyAsync(copy.base, stage, offset, hipMemcpyHostToDevice, d.copy_stream));
                    } else {
                        size_t role_off = 0;
                        for (size_t role = 0; role < 3; ++role) {
                            const size_t total = plan.host_bytes[role];
                            if (slot_soa_layout(d, plan, copy.base, role)) {
                                uint8_t* scratch = expert_scratch_pointer(d);
                                check(hipMemcpyAsync(scratch, stage + role_off, total, hipMemcpyHostToDevice, d.copy_stream));
                                const Matrix& matrix = plan.weights[role];
                                expert_soa_pack_launch(scratch, copy.base + role_off, matrix.kind, matrix.rows, matrix.cols, d.copy_stream);
                            } else {
                                check(hipMemcpyAsync(copy.base + role_off, stage + role_off, total, hipMemcpyHostToDevice, d.copy_stream));
                            }
                            role_off += total;
                        }
                    }
                }
                if (pingpong && (local + 1 == half || idx + 1 == copies.size())) {
                    check(hipEventRecord(half_done[buf], d.copy_stream));
                    armed[buf] = true;
                    half_end[buf] = idx + 1;
                }
            }
            check(hipEventRecord(d.swapped, d.copy_stream));
        } catch (...) {
            for (int b = 0; b < 2; ++b) if (half_done[b]) cleanup(hipEventDestroy(half_done[b]));
            throw;
        }
        for (int b = 0; b < 2; ++b) if (half_done[b]) cleanup(hipEventDestroy(half_done[b]));
    };
    if (wait || !d.copier) issue();
    else d.copier->run(std::move(issue));
    d.swapped_experts += d.slots.pending.size();
    if (wait) { hybrid_settle(d, true); check(hipStreamSynchronize(d.stream)); }
}

// The current chunk ownership is authoritative even when a growth is refused
// halfway through changing groups. Rebuild dense slot ids only while quiescent.
void expert_cache_reindex(Device& d) {
    std::stable_sort(d.slots.chunks.begin(),d.slots.chunks.end(),[](const auto& a,const auto& b) { return a.group<b.group; });
    std::vector<uint8_t*> pointers;
    std::vector<size_t> offsets;
    std::vector<uint8_t> groups;
    size_t total=0;
    for (const auto& chunk : d.slots.chunks) total+=chunk.count;
    pointers.reserve(total); offsets.reserve(total); groups.reserve(total);
    std::map<const uint8_t*,size_t> index;
    size_t offset=0;
    for (const auto& chunk : d.slots.chunks) {
        if (!chunk.base) throw std::runtime_error("unowned expert cache chunk");
        for (size_t i=0;i<chunk.count;++i) {
            uint8_t* pointer=chunk.base+i*chunk.stride;
            index.emplace(pointer,pointers.size()); pointers.push_back(pointer);
            offsets.push_back(offset); groups.push_back(chunk.group); offset+=chunk.stride;
        }
    }
    std::vector<std::pair<ResidentMoe*,int32_t>> owners(total,{nullptr,-1});
    for (auto& item : d.resident) if (item.second->hybrid) {
        auto& plan=*item.second;
        for (size_t expert=0;expert<plan.experts;++expert) if (plan.slot_of[expert]>=0) {
            auto found=index.find(plan.weights[expert*3].data);
            if (found==index.end() || owners[found->second].first || groups[found->second]!=plan.slot_group)
                throw std::runtime_error("inconsistent retained expert ownership");
            owners[found->second]={&plan,int32_t(expert)};
        }
    }
    for (size_t slot=0;slot<owners.size();++slot) if (owners[slot].first)
        owners[slot].first->slot_of[size_t(owners[slot].second)]=int32_t(slot);
    d.slots.pointers=std::move(pointers); d.slots.at=std::move(offsets); d.slots.group=std::move(groups);
    d.slots.owner=std::move(owners); d.slots.cache=total;
    expert_cache_account(d);
}

size_t expert_cache_counts_bytes(const std::vector<size_t>& stride,const std::vector<size_t>& counts) {
    size_t bytes=0;
    for (size_t g=0;g<counts.size();++g) {
        const size_t step=expert_cache_chunk_slots(stride[g]);
        bytes=checked_sum({uint64_t(bytes),uint64_t(checked_product({uint64_t(counts[g]),uint64_t(stride[g])})),
                          uint64_t(checked_product({uint64_t((counts[g]+step-1)/step),uint64_t(allocation_tail)}))});
    }
    return bytes;
}
size_t expert_cache_counts_cost(const std::vector<size_t>& stride,const std::vector<size_t>& counts) {
    size_t cost=expert_cache_counts_bytes(stride,counts);
    for (size_t g=0;g<counts.size();++g) {
        const size_t step=expert_cache_chunk_slots(stride[g]);
        cost=checked_sum({uint64_t(cost),uint64_t(checked_product({uint64_t((counts[g]+step-1)/step),uint64_t(expert_cache_allocation_reserve)}))});
    }
    return cost;
}

// A host-only replay of resize's ownership and allocation order. Occupancy is
// enough: moving old residents fills the same first vacant destinations no
// matter which resident is visited first. No device pointer or owner is changed.
struct ExpertCacheReplay {
    struct Chunk {
        size_t bytes=0, reserve=0, stride=0;
        std::vector<uint8_t> occupied;
    };
    size_t used=0, reserve=0, budget=0;
    std::vector<std::vector<Chunk>> groups;

    ExpertCacheReplay(const Device& d,const ExpertCacheGrowth& growth,const std::vector<size_t>& during)
        : used(d.used),reserve(d.retained_reserve),budget(d.budget),groups(during.size()) {
        if (during.size()!=growth.stride.size() || during.size()!=growth.counts.size())
            throw std::runtime_error("invalid retained resize replay groups");
        for (size_t g=0;g<during.size();++g) if (!growth.stride[g] || during[g]>growth.counts[g])
            throw std::runtime_error("invalid retained resize replay quota");
        std::map<const uint8_t*,std::pair<size_t,std::pair<size_t,size_t>>> slots;
        for (const auto& c:d.slots.chunks) {
            if (!c.base || !c.count || c.group>=groups.size() || c.stride!=growth.stride[c.group])
                throw std::runtime_error("invalid retained resize replay chunk");
            const size_t payload=checked_product({uint64_t(c.count),uint64_t(c.stride)});
            if (c.bytes!=checked_sum({uint64_t(payload),allocation_tail}))
                throw std::runtime_error("invalid retained resize replay bytes");
            auto& group=groups[c.group];
            const size_t at=group.size();
            group.push_back({c.bytes,c.reserve,c.stride,std::vector<uint8_t>(c.count,0)});
            for (size_t i=0;i<c.count;++i)
                if (!slots.emplace(c.base+i*c.stride,std::make_pair(size_t(c.group),std::make_pair(at,i))).second)
                    throw std::runtime_error("duplicate retained resize replay slot");
        }
        std::vector<size_t> kept(groups.size(),0);
        for (const auto& entry:growth.target) if (entry.original) {
            const size_t g=entry.plan->slot_group;
            if (g>=groups.size() || during[g]>growth.counts[g])
                throw std::runtime_error("invalid retained resize replay quota");
            if (kept[g]>=during[g]) continue;
            ++kept[g];
            auto found=slots.find(entry.original);
            if (found==slots.end() || found->second.first!=g)
                throw std::runtime_error("missing retained resize replay source");
            auto& occupied=groups[g][found->second.second.first].occupied[found->second.second.second];
            if (occupied) throw std::runtime_error("duplicate retained resize replay source");
            occupied=1;
        }
        // prepare frees padding after dropping non-kept owners and before resize.
        release(d.slots.padding_bytes,d.slots.padding_reserve);
    }
    void release(size_t bytes,size_t charge) {
        if (bytes>used || charge>reserve) throw std::runtime_error("invalid retained resize replay accounting");
        used-=bytes; reserve-=charge;
    }
    bool allocate(size_t bytes) {
        const size_t charge=expert_cache_allocation_reserve;
        if (!bytes || used>budget || reserve>budget-used || bytes>budget-used-reserve || charge>budget-used-reserve-bytes)
            return false;
        used+=bytes; reserve+=charge;
        return true;
    }
    bool resize(const std::vector<size_t>& stride,const std::vector<size_t>& counts,size_t& rejected) {
        for (size_t g=0;g<groups.size();++g) {
            const size_t step=expert_cache_chunk_slots(stride[g]);
            auto old=groups[g];
            std::vector<bool> reusable(old.size(),false),freed(old.size(),false);
            // Keep old[c] in its original position even after a pre-free. The
            // real resize also keeps this snapshot while reindexing live owners.
            for (size_t c=0;c<old.size();++c) {
                const size_t first=checked_product({uint64_t(c),uint64_t(step)});
                reusable[c]=first<counts[g] && old[c].occupied.size()==std::min(step,counts[g]-first) && old[c].stride==stride[g];
                if (!reusable[c] && std::none_of(old[c].occupied.begin(),old[c].occupied.end(),[](uint8_t v) { return v!=0; })) {
                    release(old[c].bytes,old[c].reserve); freed[c]=true;
                }
            }
            std::vector<Chunk> desired;
            for (size_t c=0,first=0;first<counts[g];++c,first+=step) {
                const size_t count=std::min(step,counts[g]-first);
                if (c<old.size() && reusable[c]) desired.push_back(old[c]);
                else {
                    const size_t bytes=checked_sum({uint64_t(checked_product({uint64_t(count),uint64_t(stride[g])})),allocation_tail});
                    if (!allocate(bytes)) { rejected=g; return false; }
                    desired.push_back({bytes,expert_cache_allocation_reserve,stride[g],std::vector<uint8_t>(count,0)});
                }
            }
            size_t moved=0;
            for (size_t c=0;c<old.size();++c) if (!reusable[c])
                moved+=size_t(std::count(old[c].occupied.begin(),old[c].occupied.end(),uint8_t(1)));
            for (auto& chunk:desired) for (auto& occupied:chunk.occupied) if (!occupied && moved) { occupied=1; --moved; }
            if (moved) throw std::runtime_error("retained resize replay exceeds its slots");
            // The copies and table publication must finish before these frees.
            for (size_t c=0;c<old.size();++c) if (!reusable[c] && !freed[c]) release(old[c].bytes,old[c].reserve);
            groups[g]=std::move(desired);
        }
        return true;
    }
};

bool expert_cache_during_fits(const Device& d,const ExpertCacheGrowth& growth,const std::vector<size_t>& during,
                              size_t fixed_peak,size_t& rejected) {
    rejected=SIZE_MAX;
    ExpertCacheReplay replay(d,growth,during);
    // In a canonical group all reused chunks are a prefix; newly allocated
    // chunks are appended after them by the real resize. Decline an unfamiliar
    // shape rather than predicting a different next-resize order.
    std::vector<bool> tail(during.size(),false);
    for (const auto& chunk:d.slots.chunks) {
        const size_t step=expert_cache_chunk_slots(growth.stride[chunk.group]);
        if (tail[chunk.group] || chunk.count>step) return false;
        tail[chunk.group]=chunk.count<step;
    }
    if (!replay.resize(growth.stride,during,rejected)) return false;
    const size_t fixed=d.used-expert_cache_physical(d),fixed_reserve=d.retained_reserve-expert_cache_pool_reserve(d);
    if (replay.used<fixed || replay.reserve<fixed_reserve) throw std::runtime_error("invalid retained resize replay fixed accounting");
    const size_t pool=replay.used-fixed,pool_reserve=replay.reserve-fixed_reserve;
    if (checked_sum({uint64_t(fixed_peak),uint64_t(pool),uint64_t(pool_reserve)})>d.budget) return false;
    replay.used=checked_sum({uint64_t(growth.expected_fixed),uint64_t(pool)});
    replay.reserve=checked_sum({uint64_t(growth.expected_reserve),uint64_t(pool_reserve)});
    if (!replay.resize(growth.stride,growth.counts,rejected)) return false;
    const size_t wanted=checked_sum({uint64_t(growth.arena),uint64_t(checked_product({uint64_t(d.slots.stage),uint64_t(d.slots.bytes)}))});
    const size_t physical=replay.used-growth.expected_fixed;
    if (physical>wanted) throw std::runtime_error("retained resize replay exceeds legacy arena");
    return physical==wanted || replay.allocate(wanted-physical);
}

// Preserve the final target and its order. Only a group whose real allocation
// order would exceed the budget gives up temporary residents, at a boundary
// already backed by full chunks. Recheck both resizes and the K/V peak each time.
bool expert_cache_trim_during(const Device& d,const ExpertCacheGrowth& growth,size_t fixed_peak,std::vector<size_t>& during) {
    for (;;) {
        size_t rejected=SIZE_MAX;
        if (expert_cache_during_fits(d,growth,during,fixed_peak,rejected)) return true;
        if (rejected==SIZE_MAX || rejected>=during.size() || !during[rejected]) return false;
        const size_t step=expert_cache_chunk_slots(growth.stride[rejected]);
        size_t full=0;
        for (const auto& chunk:d.slots.chunks) if (chunk.group==rejected) {
            if (chunk.stride!=growth.stride[rejected] || chunk.count!=step) break;
            ++full;
        }
        during[rejected]=std::min((during[rejected]-1)/step,full)*step;
    }
}

// All current resident identities must belong to keep. New tails are allocated
// before their old sources go; data in retained full chunks stays in place.
void expert_cache_resize(Device& d,const std::vector<size_t>& stride,const std::vector<size_t>& counts) {
    if (!d.slots.segmented || !d.slots.pending.empty()) throw std::runtime_error("expert cache is not quiescent");
    for (size_t g=0;g<counts.size();++g) {
        const size_t step=expert_cache_chunk_slots(stride[g]);
        std::vector<ExpertCacheChunk> old;
        for (const auto& chunk : d.slots.chunks) if (chunk.group==g) old.push_back(chunk);
        std::vector<ExpertCacheChunk> desired;
        const size_t wanted=(counts[g]+step-1)/step;
        desired.reserve(wanted);
        d.slots.chunks.reserve(d.slots.chunks.size()+wanted);
        // Obsolete chunks with no surviving owner need no relocation. Reclaim
        // them before allocating a replacement tail, not after an avoidable OOM.
        for (size_t c=0;c<old.size();++c) {
            const size_t first=c*step;
            const bool reusable=first<counts[g] && old[c].count==std::min(step,counts[g]-first) && old[c].stride==stride[g];
            if (reusable) continue;
            const uintptr_t begin=reinterpret_cast<uintptr_t>(old[c].base),end=begin+old[c].count*old[c].stride;
            bool occupied=false;
            for (const auto& item : d.resident) if (item.second->hybrid && item.second->slot_group==g) {
                const auto& plan=*item.second;
                for (size_t expert=0;expert<plan.experts;++expert) if (plan.slot_of[expert]>=0) {
                    const uintptr_t pointer=reinterpret_cast<uintptr_t>(plan.weights[expert*3].data);
                    if (pointer>=begin && pointer<end) { occupied=true; break; }
                }
                if (occupied) break;
            }
            if (occupied) continue;
            auto actual=std::find_if(d.slots.chunks.begin(),d.slots.chunks.end(),[&](const auto& item) { return item.base==old[c].base; });
            const size_t bytes=actual->bytes;
            expert_cache_free(d,actual->base,actual->bytes,actual->reserve);
            d.slots.retained_stats[11]+=bytes; ++d.slots.retained_stats[14];
        }
        d.slots.chunks.erase(std::remove_if(d.slots.chunks.begin(),d.slots.chunks.end(),[](const auto& c) { return !c.base; }),d.slots.chunks.end());
        expert_cache_reindex(d);
        try {
            for (size_t c=0,first=0;first<counts[g];++c,first+=step) {
                const size_t count=std::min(step,counts[g]-first);
                if (c<old.size() && old[c].count==count && old[c].stride==stride[g]) desired.push_back(old[c]);
                else {
                    const size_t bytes=checked_sum({uint64_t(checked_product({uint64_t(count),uint64_t(stride[g])})),allocation_tail});
                    size_t reserve=0;
                    uint8_t* pointer=expert_cache_allocate(d,bytes,reserve);
                    vram_tag(pointer,"expert slots");
                    ExpertCacheChunk chunk{pointer,bytes,stride[g],count,uint8_t(g),reserve};
                    d.slots.chunks.push_back(chunk); desired.push_back(chunk); ++d.slots.retained_stats[13];
                    check(hipMemsetAsync(pointer+bytes-allocation_tail,0,allocation_tail,d.copy_stream));
                }
            }
        } catch (const ExpertCacheOOM&) { expert_cache_reindex(d); throw; }
        std::vector<uint8_t*> destinations;
        for (const auto& chunk : desired) for (size_t i=0;i<chunk.count;++i) destinations.push_back(chunk.base+i*chunk.stride);
        std::map<const uint8_t*,size_t> index;
        for (size_t i=0;i<destinations.size();++i) index.emplace(destinations[i],i);
        std::vector<bool> occupied(destinations.size(),false);
        struct Move { ResidentMoe* plan; size_t expert; const uint8_t* from; uint8_t* to; };
        std::vector<Move> moves;
        for (auto& item : d.resident) if (item.second->hybrid && item.second->slot_group==g) {
            auto& plan=*item.second;
            for (size_t expert=0;expert<plan.experts;++expert) if (plan.slot_of[expert]>=0) {
                const uint8_t* pointer=plan.weights[expert*3].data;
                auto at=index.find(pointer);
                if (at!=index.end()) occupied[at->second]=true;
                else moves.push_back({&plan,expert,pointer,nullptr});
            }
        }
        size_t next=0;
        for (auto& move : moves) {
            while (next<occupied.size() && occupied[next]) ++next;
            if (next==occupied.size()) throw std::runtime_error("retained expert group exceeds its slots");
            move.to=destinations[next]; occupied[next++]=true;
            const size_t bytes=expert_slot_bytes(*move.plan);
            check(hipMemcpyAsync(move.to,move.from,bytes,hipMemcpyDeviceToDevice,d.copy_stream));
            ++d.slots.retained_stats[4]; d.slots.retained_stats[5]+=bytes;
            if (d.slots.growth) for (auto& entry : d.slots.growth->target)
                if (entry.plan==move.plan && entry.expert==move.expert) { entry.moved=true; break; }
        }
        check(hipStreamSynchronize(d.copy_stream));
        for (const auto& move : moves) set_expert(d,*move.plan,move.expert,move.to,d.stream);
        check(hipStreamSynchronize(d.stream));
        for (const auto& chunk : old) {
            const bool kept=std::any_of(desired.begin(),desired.end(),[&](const auto& item) { return item.base==chunk.base; });
            if (kept) continue;
            auto actual=std::find_if(d.slots.chunks.begin(),d.slots.chunks.end(),[&](const auto& item) { return item.base==chunk.base; });
            if (actual==d.slots.chunks.end()) continue; // empty obsolete chunk was reclaimed before allocation
            const size_t bytes=actual->bytes;
            expert_cache_free(d,actual->base,actual->bytes,actual->reserve);
            d.slots.retained_stats[11]+=bytes; ++d.slots.retained_stats[14];
        }
        d.slots.chunks.erase(std::remove_if(d.slots.chunks.begin(),d.slots.chunks.end(),[](const auto& c) { return !c.base; }),d.slots.chunks.end());
        expert_cache_reindex(d);
    }
}

// Whether the slots are refreshed at one of the points where decoding looks (every four tokens: hybrid_rebalance, 32 swaps at the most):
// once 64 routes have missed the slots since the last refresh, or 64 tokens have passed. A refresh moves a waiting expert in only where
// routes missed it, so with few misses it finds little to do, and it is not free: it scans every plan's experts and its swaps copy and
// pack on the device. Where the slots miss many routes (a GPU holding a part of the experts: 46 routes a token on one 26 GiB card, 143 on a
// 16 GiB one) the 64 are there at every look and the refresh is every four tokens, as it always was. Where they hold nearly all (two RTX
// 3090 with every layer's bank page-locked: 99.4% of the routes resident, 3.2 missed a token) a refresh every four tokens took 1.6 ms a
// token of a slow host for 0.3 ms of staging: 100 tok/s with it, 115 with the slots held as they were.
constexpr uint64_t hybrid_refresh_misses = 64, hybrid_refresh_tokens = 64;
inline bool hybrid_refresh_due(Device& d) {
    const uint64_t misses = d.cpu_experts + d.assisted_experts;
    // (the counts may have gone back: a speculative pass's rows put back, a request's statistics cleared)
    if (misses < d.refresh_misses) d.refresh_misses = misses;
    if (d.hybrid_tokens < d.refresh_tokens) d.refresh_tokens = d.hybrid_tokens;
    if (misses - d.refresh_misses < hybrid_refresh_misses && d.hybrid_tokens - d.refresh_tokens < hybrid_refresh_tokens) return false;
    d.refresh_misses = misses; d.refresh_tokens = d.hybrid_tokens;
    return true;
}


// A layer's table entries after its bank: the experts a slot still holds (a pool lent only in part, sd_expert_slots_lend) point at their
// slots again, the others are absent.
static std::vector<std::pair<size_t, const uint8_t*>> prefill_bank_after(const ResidentMoe& plan) {
    std::vector<std::pair<size_t, const uint8_t*>> entries;
    entries.reserve(plan.experts);
    for (size_t expert = 0; expert < plan.experts; ++expert)
        entries.emplace_back(expert, plan.slot_of[expert] >= 0 ? plan.weights[expert * 3].data : nullptr);
    return entries;
}
// A whole prompt segment uses one layer at a time. Its table may point into a borrowed bank pool only until it is cleared.
void clear_prefill_bank(Device& d) {
    // (a bank loading ahead on its thread: its copies issued, or its failure, which a commit would have said, left behind)
    if (d.bank_loader) { try { d.bank_loader->wait(); } catch (...) {} }
    if (d.copy_stream) check(hipStreamSynchronize(d.copy_stream));
    check(hipStreamSynchronize(d.stream));
    d.layer_bank_loading = false;
    d.layer_bank_ahead_plan = nullptr;   // (a bank copied ahead and never pointed at: its copies are done, and no table points at it)
    d.layer_bank_ahead_half = -1;
    // (the pass's last chunks' observations, before anything chooses the slots from them)
    observe_deferred(d, true);
    if (!d.layer_prefill_plan) return;
    auto& plan = *d.layer_prefill_plan;
    hybrid_point_list(d, plan, prefill_bank_after(plan));
    check(hipStreamSynchronize(d.stream));
    plan.layer_prefill = false;
    d.layer_prefill_plan = nullptr;
    d.layer_prefill_storage = nullptr;
    d.layer_bank_half = -1;
    d.layer_bank_used[0] = d.layer_bank_used[1] = false;
}
// The layer before's bank given up behind its compute, in stream order and without the host waiting for that compute: its experts' table
// entries emptied after it on the device's stream, and its half of the pool marked free when that compute ends (two halves only).
void release_prefill_bank_behind(Device& d) {
    if (!d.layer_prefill_plan) return;
    auto& plan = *d.layer_prefill_plan;
    hybrid_point_list(d, plan, prefill_bank_after(plan));
    const int half = d.layer_bank_half;
    if (!d.layer_bank_free[half]) check(hipEventCreateWithFlags(&d.layer_bank_free[half], hipEventDisableTiming));
    check(hipEventRecord(d.layer_bank_free[half], d.stream));
    d.layer_bank_used[half] = true;
    plan.layer_prefill = false;
    d.layer_prefill_plan = nullptr;
}
static size_t prefill_bank_experts(const ResidentMoe& plan) {
    return plan.active_mask.empty() ? plan.experts : plan.active_count;
}
static bool prefill_bank_active(const ResidentMoe& plan, size_t expert) {
    return plan.active_mask.empty() || plan.active_mask[expert] != 0;
}
static size_t prefill_bank_slot(const ResidentMoe& plan, size_t expert) {
    return plan.active_mask.empty() ? expert : size_t(plan.active_slot[expert]);
}
// Whether a pool of `bytes` holds two of `layer`'s banks, so that one loads while the other's layer computes.
bool prefill_bank_halves(Device& d, size_t layer, size_t bytes) {
    const auto decoder = d.decoder.find(layer);
    if (decoder == d.decoder.end()) throw std::runtime_error("invalid layer prefill bank layer");
    const auto& plan = *d.resident.at(decoder->second.moe);
    return prefill_bank_experts(plan) * expert_slot_bytes(plan) <= ((bytes / 2) & ~size_t(255));
}
// Points the device's table at a loaded bank, behind its copies on the device's stream.
static void point_prefill_bank(Device& d, ResidentMoe& plan, void* storage, uint8_t* bank, int use, bool halves) {
#if !defined(__HIPCC__)
    check(hipStreamWaitEvent(d.stream, d.layer_bank_loaded, 0));
#endif
    const size_t entry = expert_slot_bytes(plan);
    std::vector<std::pair<size_t, const uint8_t*>> loaded;
    size_t copied = 0;
    // (an expert a slot holds through the pass was not copied into the bank: load_prefill_bank; pruned experts stay null)
    for (size_t expert = 0; expert < plan.experts; ++expert) {
        if (!prefill_bank_active(plan, expert)) {
            loaded.emplace_back(expert, nullptr);
            continue;
        }
        const bool held = plan.slot_of[expert] >= 0;
        loaded.emplace_back(expert, held ? plan.weights[expert * 3].data : bank + prefill_bank_slot(plan, expert) * entry);
        copied += !held;
    }
    d.layer_prefill_plan = &plan;
    d.layer_prefill_storage = storage;
    hybrid_point_list(d, plan, loaded);
    if (halves) d.layer_bank_half = use;
    else check(hipStreamSynchronize(d.stream));
    plan.layer_prefill = true;
    d.streamed_experts += copied;
}
// `ahead`: the bank goes into the half the computing layer does not use (two halves only), while that layer's compute is still being
// queued, and the layer's turn points the table at it (commit_prefill_bank): the copies have the rest of that layer's compute to land in.
// Whether `bytes` at `host` lie in a range sd_host_register or sd_host_pin page-locked (transfer.hpp).
bool host_range_registered(const void* host, size_t bytes);
void load_prefill_bank(Device& d, size_t layer, void* storage, size_t bytes,
                       const uint8_t* const* sources = nullptr, const uint64_t* source_bytes = nullptr, bool ahead = false) {
    const auto decoder = d.decoder.find(layer);
    const auto allocation = d.allocations.find(storage);
    if (decoder == d.decoder.end() || allocation == d.allocations.end() || bytes > allocation->second || d.qwen_parts != 1)
        throw std::runtime_error("invalid layer prefill bank storage");
    auto& plan = *d.resident.at(decoder->second.moe);
    const size_t entry = expert_slot_bytes(plan), required = prefill_bank_experts(plan) * entry;
    if (d.bank_loader) d.bank_loader->wait();   // (a bank loaded ahead on its thread: its copies are issued)
    // (the load before's copies have landed before this one fills the staging again, and before its caller lets that layer's registration go:
    // issued a layer's compute ago, they are done by now, where waiting for them at their own load's end kept the host from queueing the
    // layer's compute behind them)
    if (d.layer_bank_loading) {
        check(hipEventSynchronize(d.layer_bank_loaded));
        d.layer_bank_loading = false;
    }
    // A pool of two banks' (gpu.rs's begin_layer_prefill, where they leave the rows as many): this layer's copies go into the half the
    // layer before did not use, once the compute of the layer before that has ended, while the layer before computes; the table entries go
    // to the device's stream, behind it. One bank: the host waits for the layer before's compute first, as before.
    const size_t half = (bytes / 2) & ~size_t(255);
    const bool halves = required <= half;
    if (ahead && (!halves || d.layer_bank_ahead_plan))
        throw std::runtime_error("a layer prefill bank loaded ahead needs a pool of two banks, and one at a time");
    int use = 0;
    if (halves) {
        if (!ahead) release_prefill_bank_behind(d);
        use = d.layer_bank_half < 0 ? 0 : 1 - d.layer_bank_half;
    } else {
        clear_prefill_bank(d);
    }
    // (the slots hold experts through the pass only where the pool lent it what it takes: sd_expert_slots_lend)
    if (!plan.hybrid || required > bytes || (d.slots.cache && !d.slots.lent) || !d.slots.host || d.slots.stage < 2 || !d.cpu)
        throw std::runtime_error("layer prefill bank needs an empty or lent expert cache and staging");
    if (sources) {
        for (size_t role = 0; role < 3; ++role)
            if (!source_bytes || !sources[role] || source_bytes[role] != plan.host_bytes[role] * plan.experts)
                throw std::runtime_error("invalid copied layer bank source");
    }
    // (a copied layer whose read-ahead buffer is page-locked (the engine's lock_bank_buffer): its roles go to the VRAM straight from it, as the
    // mapping's registered banks do, with no gather through the staging; the copies are waited for before the load returns, the buffer being
    // read into again once it has)
    bool locked_sources = sources != nullptr;
    for (size_t role = 0; role < 3 && locked_sources; ++role)
        locked_sources = host_range_registered(sources[role], size_t(source_bytes[role]));
    if (d.copier) d.copier->wait();
    // (the copies: the hint, the gather of a copied layer and its copies, behind the half's last compute on the copy stream, then the event
    // after them. Loaded ahead, they run on a thread of their own (bank_loader) while this thread queues the layer's compute: a copied layer's
    // gather, 41-73 ms on an RTX 5070 Ti PC, left the GPU without queued work in the middle of a 90,000-token prompt's layers, 1.2 s. The next
    // load, the commit and the clearing wait for them)
    const uint8_t* const copied[3] = {sources ? sources[0] : nullptr, sources ? sources[1] : nullptr, sources ? sources[2] : nullptr};
    const bool from_copies = sources != nullptr;
    auto* bank = static_cast<uint8_t*>(storage) + (halves ? size_t(use) * half : 0);
    const bool after_free = halves && d.layer_bank_used[use];
    // (the experts a slot still holds through the pass, a pool lent in part (sd_expert_slots_lend), are read in their slots: only the others
    // are copied, and point_prefill_bank points the table at the slots for those. Listed here: the copies may run on the loader's thread)
    std::vector<size_t> absent;
    absent.reserve(prefill_bank_experts(plan));
    for (size_t expert = 0; expert < plan.experts; ++expert)
        if (prefill_bank_active(plan, expert) && plan.slot_of[expert] < 0) absent.push_back(expert);
    auto copies = [&d, &plan, layer, required, entry, bank, use, after_free, from_copies, locked_sources, c0 = copied[0], c1 = copied[1], c2 = copied[2],
                   experts = std::move(absent)]() {
    const uint8_t* const own[3] = {c0, c1, c2};
    const uint8_t* const* sources = from_copies ? own : nullptr;
    (void)layer; (void)required; (void)use;
    const auto load_started = std::chrono::steady_clock::now();
    const auto since = [](std::chrono::steady_clock::time_point from) {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - from).count());
    };
#if defined(STRAYDOG_PREFILL_OBSERVER)
    LayerBankTrace trace(d, layer, required);
    const uint64_t hint_started = layer_trace_tick();
#endif
    if (!sources && !experts.empty()) prefetch_experts(d, plan, experts.data(), experts.size());
#if defined(STRAYDOG_PREFILL_OBSERVER)
    trace.hint_ns += layer_trace_tick() - hint_started;
#endif
    if (after_free) check(hipStreamWaitEvent(d.copy_stream, d.layer_bank_free[use], 0));
    if ((!sources && plan.mapped[0]) || locked_sources) {
        size_t offset = 0;
#if defined(STRAYDOG_PREFILL_OBSERVER)
        trace.before_copy(0);
#endif
        for (size_t at = 0; at < experts.size();) {
            size_t end = at + 1;
            while (end < experts.size() && experts[end] == experts[end - 1] + 1
                   && prefill_bank_slot(plan, experts[end]) == prefill_bank_slot(plan, experts[end - 1]) + 1) ++end;
            const size_t first = experts[at], count = end - at;
            const size_t first_slot = prefill_bank_slot(plan, first);
            offset = 0;
            for (size_t role = 0; role < 3; ++role) {
                const uint8_t* from = (locked_sources ? sources[role] : plan.host[role]) + first * plan.host_bytes[role];
                check(hipMemcpy2DAsync(bank + first_slot * entry + offset, entry, from, plan.host_bytes[role], plan.host_bytes[role],
                                       count, hipMemcpyHostToDevice, d.copy_stream));
                offset += plan.host_bytes[role];
            }
            at = end;
        }
#if defined(STRAYDOG_PREFILL_OBSERVER)
        trace.after_copy(0);
#endif
        if (locked_sources) {
            check(hipStreamSynchronize(d.copy_stream));
            d.bank_locked_copies += 1;
        }
    } else {
        // The same authenticated mapping/file gather as ordinary streaming, overlapped with the previous half's DMA.
        const size_t half = d.slots.chunk / 2;
        StreamEvents events;
        for (size_t first = 0, chunk = 0; first < experts.size(); first += half, ++chunk) {
            const size_t count = std::min(half, experts.size() - first), buffer = chunk % 2;
#if defined(STRAYDOG_PREFILL_OBSERVER)
            const uint64_t wait_started = layer_trace_tick();
#endif
            if (chunk >= 2) {
                const auto staged = std::chrono::steady_clock::now();
                check(hipEventSynchronize(events.loaded[buffer]));
                d.bank_staging_wait_ns += since(staged);
            }
#if defined(STRAYDOG_PREFILL_OBSERVER)
            trace.wait_ns += layer_trace_tick() - wait_started;
#endif
            uint8_t* host = d.slots.host + buffer * half * d.slots.bytes;
            std::vector<uint8_t*> targets;
            for (size_t i = 0; i < count; ++i) targets.push_back(host + i * d.slots.bytes);
#if defined(STRAYDOG_PREFILL_OBSERVER)
            const uint64_t gather_started = layer_trace_tick();
#endif
            const auto gathering = std::chrono::steady_clock::now();
            hybrid_gather(d, plan, experts.data() + first, count, targets.data(), sources);
            d.bank_gather_ns += since(gathering);
#if defined(STRAYDOG_PREFILL_OBSERVER)
            trace.gather_ns += layer_trace_tick() - gather_started;
            trace.before_copy(buffer);
            const uint64_t submit_started = layer_trace_tick();
#endif
            for (size_t i = 0; i < count; ++i)
                check(hipMemcpyAsync(bank + prefill_bank_slot(plan, experts[first + i]) * entry, targets[i], entry, hipMemcpyHostToDevice, d.copy_stream));
#if defined(STRAYDOG_PREFILL_OBSERVER)
            trace.submit_ns += layer_trace_tick() - submit_started;
            trace.after_copy(buffer);
#endif
            check(hipEventRecord(events.loaded[buffer], d.copy_stream));
        }
#if defined(STRAYDOG_PREFILL_OBSERVER)
        const uint64_t drain_started = layer_trace_tick();
        check(hipStreamSynchronize(d.copy_stream));
        trace.wait_ns += layer_trace_tick() - drain_started;
#endif
    }
    // (the device's stream waits for the copies, not the host: the caller queues the layer's compute behind them at once; the next load, or
    // clearing the bank, waits for them on the host. The trace's copy times are read at its end, so it waits for them there)
#if defined(__HIPCC__)
    // (HIP waits for the copies here, as before, with no event between the streams: left to the device's stream, and loaded ahead, a 95K prompt
    // on an R9700 with 20 of 48 layers locked took 45.5 s where it took 43.1-43.2, the 32K ones the same; waited for here behind an event the
    // device's stream also waited for, 45.2 s against 43.0-43.2)
    check(hipStreamSynchronize(d.copy_stream));
#else
    if (!d.layer_bank_loaded) check(hipEventCreateWithFlags(&d.layer_bank_loaded, hipEventDisableTiming));
    check(hipEventRecord(d.layer_bank_loaded, d.copy_stream));
    d.layer_bank_loading = true;
#if defined(STRAYDOG_PREFILL_OBSERVER)
    check(hipStreamSynchronize(d.copy_stream));
#endif
#endif
#if defined(STRAYDOG_PREFILL_OBSERVER)
    trace.emit();
#endif
    d.bank_loads += 1;
    d.bank_load_ns += since(load_started);
    };
#if !defined(STRAYDOG_PREFILL_OBSERVER)
    if (ahead) {
        if (!d.bank_loader) d.bank_loader = std::make_unique<Background>(d.ordinal);
        d.bank_loader->run(copies);
        d.layer_bank_ahead_plan = &plan;
        d.layer_bank_ahead_layer = layer;
        d.layer_bank_ahead_half = use;
        d.layer_bank_ahead_bank = bank;
        d.layer_bank_ahead_storage = storage;
        return;
    }
#endif
    copies();
    if (ahead) {
        d.layer_bank_ahead_plan = &plan;
        d.layer_bank_ahead_layer = layer;
        d.layer_bank_ahead_half = use;
        d.layer_bank_ahead_bank = bank;
        d.layer_bank_ahead_storage = storage;
        return;
    }
    point_prefill_bank(d, plan, storage, bank, use, halves);
}
// `layer`'s turn: a bank loaded ahead for it takes over from the layer before, whose bank is given up behind its compute, and the table points
// at it behind its copies. A bank loaded at its turn has been pointed at already.
void commit_prefill_bank(Device& d, size_t layer) {
    if (d.bank_loader) d.bank_loader->wait();
    if (!d.layer_bank_ahead_plan) {
        const auto decoder = d.decoder.find(layer);
        if (decoder == d.decoder.end() || d.layer_prefill_plan != d.resident.at(decoder->second.moe).get())
            throw std::runtime_error("no layer prefill bank loaded for this layer");
        return;
    }
    if (d.layer_bank_ahead_layer != layer) throw std::runtime_error("the layer prefill bank loaded ahead is another layer's");
    ResidentMoe& plan = *d.layer_bank_ahead_plan;
    release_prefill_bank_behind(d);
    d.layer_bank_ahead_plan = nullptr;
    point_prefill_bank(d, plan, d.layer_bank_ahead_storage, d.layer_bank_ahead_bank, d.layer_bank_ahead_half, true);
    d.layer_bank_ahead_half = -1;
}
