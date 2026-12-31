// Decode spans keep the residual streams on device across contiguous layers.
// PLE remains at its existing CPU/GPU boundary between layers zero and one.

#if defined(STRAYDOG_PREFILL_OBSERVER)
// A validation observer is absent from normal execution. Downloads deliberately settle the stream: these are not performance runs.
void observe_prefill(Device& d, size_t layer, size_t phase, size_t position, size_t steps, size_t width, const float* values) {
    if (!d.prefill_observer) return;
    std::vector<float> rows(steps * width);
    download(d, rows.data(), values, rows.size() * sizeof(float));
    if (d.prefill_observer(d.prefill_observer_context, layer, phase, position, steps, width, rows.data()))
        throw std::runtime_error("prefill validation observer failed");
}

#define SD_PREFILL_OBSERVE(...) observe_prefill(__VA_ARGS__)
#else
#define SD_PREFILL_OBSERVE(...) ((void)0)
#endif

// Layer M::layers (Qwen3.8 48, Qwen4 40) is the MTP draft layer: full (QSA) attention like every fourth layer.
template<class M> bool decoder_linear(size_t layer) { return layer % 4 != 3 && layer < M::layers; }
inline bool decoder_linear(const Device& d, size_t layer) {
    return with_qwen_model(d.qwen_model, [&](auto m) { return decoder_linear<decltype(m)>(layer); });
}

#if !defined(__HIPCC__)
// A partially resident layer's dense operands read into L2 ahead of it (CUDA). Once a layer's graph has exported its routes and run its
// resident experts, the GPU waits for the host's CPU experts; the next layer's operands, read into L2 then in the order its kernels
// read them, up to three quarters of the L2, are read from there where they would come from device memory. Only where the CPU has two
// experts or more in the layer (the tick's count, `need`): reading Qwen4's ~36 MB takes the GPU ~45 us on an RTX 5070 Ti, beside its
// ~60 us of resident experts, and a CPU expert ~60 us, so with fewer the next layer would wait for the reads. Loads, not prefetch
// hints, which the memory system drops when busy: on Qwen4 UD-Q4_K_XL at 9.5 GiB the hints made the layers' GPU time 4.6% shorter,
// these loads 12%. Nothing here changes a value.
struct L2Ahead { const uint8_t* start[16]; uint32_t lines[16]; uint32_t count; };
// Device::flags[hybrid_l2_sink]: where hybrid_l2_ahead may store (nothing reads it).
constexpr size_t hybrid_l2_sink = 60;
// (a line's 128 bytes by eight threads. A thread's values are xored and stored to the sink where they equal `key`: ptxas drops a load
// whose value nothing uses, as it did here, and a store that may depend on every load keeps them; the host's key is one no sum is
// expected to equal)
__global__ void __launch_bounds__(256) hybrid_l2_ahead(L2Ahead ahead, const volatile int32_t* need, uint32_t* sink, uint32_t key) {
    if (*need < 2) return;
    const size_t threads = size_t(gridDim.x) * 256, own = size_t(blockIdx.x) * 256 + threadIdx.x;
    uint32_t mixed = 0;
    for (uint32_t r = 0; r < ahead.count; ++r)
        for (size_t piece = own; piece < size_t(ahead.lines[r]) * 8; piece += threads) {
            const uint4 v = __ldcg(reinterpret_cast<const uint4*>(ahead.start[r] + piece * 16));
            mixed ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    if (mixed == key) *sink = mixed;
}
#endif
// (layer's operands: its HyperConnection's, its attention's or DeltaNet's projections, its second HyperConnection's and its router;
// `need`, the tick's word of the layer before it; nothing on HIP)
template<class M>
void hybrid_l2_ahead_launch(Device& d, size_t layer, const int32_t* need) {
#if !defined(__HIPCC__)
    const auto found = d.decoder.find(layer);
    if (!d.l2_bytes || layer >= M::layers || found == d.decoder.end()) return;
    const DecoderLayer& plan = found->second;
    const auto experts = d.resident.find(plan.moe);
    if (experts == d.resident.end()) return;
    using L = QwenLayer<M>;
    constexpr size_t H = M::hidden, S = 4 * M::hidden, R = M::hc_rank;
    void* const* pointers = plan.pointers.data(); const int* kinds = plan.kinds.data();
    L2Ahead ahead{};
    size_t room = d.l2_bytes / 4 * 3;
    auto add = [&](const void* data, size_t bytes) {
        if (!data || !bytes || !room || ahead.count == 16) return;
        bytes = std::min(bytes, room); room -= bytes;
        const uintptr_t at = reinterpret_cast<uintptr_t>(data), first = at & ~uintptr_t(127);
        ahead.start[ahead.count] = reinterpret_cast<const uint8_t*>(first);
        ahead.lines[ahead.count++] = uint32_t((at + bytes - first + 127) / 128);
    };
    auto matrix = [&](size_t i, size_t rows, size_t cols) { add(pointers[i], rows * matrix_row_bytes(kinds[i], cols)); };
    // (a HyperConnection's norm, down and injection rows, then its up rows: hc_decode's order)
    auto hyperconnection = [&](size_t i) { matrix(i, 1, S); matrix(i + 1, R, S); matrix(i + 3, 4, S); matrix(i + 2, S, R); };
    const bool linear = decoder_linear<M>(layer);
    hyperconnection(0);
    if (linear) {
        const size_t rows[5] = {L::channels, L::gate, L::value, L::value, H}, cols[5] = {H, H, H, H, L::gate};
        for (size_t i = 0; i < 5; ++i) matrix(4 + i, rows[i], cols[i]);
    } else {
        const size_t rows[6] = {L::query * 512, L::kv * 256, L::kv * 256, 512, 128, H}, cols[6] = {H, H, H, H, H, L::query * 256};
        for (size_t i = 0; i < 6; ++i) matrix(4 + i, rows[i], cols[i]);
    }
    hyperconnection(4 + (linear ? 9 : 10));
    const ResidentMoe& moe = *experts->second;
    for (size_t i = 0; i < 2; ++i) {
        const Matrix& router = moe.weights[(moe.experts + 1) * 3 + i];
        add(router.data, router.rows * router.row_bytes);
    }
    if (!ahead.count) return;
    hybrid_l2_ahead<<<d.compute_units * 4, 256, 0, d.stream>>>(ahead, need, d.flags + hybrid_l2_sink, 0x9e3779b9u);
    check(hipGetLastError());
#else
    (void)d; (void)layer; (void)need;
#endif
}

// parts: 2 registers this device's part `part` of a layer split across two GPUs (QwenHeads<M, 2>: its rows of the projections,
// its columns of the output projection, its heads' states), which needs Device::qwen_parts set (sd_qwen_parts).
template<class M>
void register_decoder_layer(Device& d,size_t layer,size_t context,void* const* pointers,const int* kinds,
                            size_t count,void* const* states,void* workspace,void* moe,size_t parts=1,size_t part=0) {
    using L=QwenLayer<M>;
    constexpr size_t H=M::hidden,S=L::streams,R=M::hc_rank;
    const bool linear=decoder_linear<M>(layer);
    if (layer>M::layers || !context || context>262144 || !pointers || !kinds || !states ||
        count!=(linear ? 17 : 18) || d.decoder.find(layer)!=d.decoder.end() || d.resident.find(moe)==d.resident.end() ||
        (parts!=1 && parts!=2) || part>=parts || (parts==2 && (d.qwen_parts!=2 || !d.sums.peer)))
        throw std::runtime_error("invalid decoder layer registration");
    auto allocation=[&](void* pointer,size_t bytes) {
        auto found=d.allocations.find(pointer);
        if (found==d.allocations.end() || found->second!=bytes)
            throw std::runtime_error("invalid decoder layer allocation");
    };
    auto scratch=d.allocations.find(workspace);
    constexpr size_t extra=1024*2564+8;
    if (scratch==d.allocations.end() || scratch->second%4 || scratch->second/4<extra+15364 ||
        (scratch->second/4-extra)%15364)
        throw std::runtime_error("invalid decoder workspace allocation");
    const size_t capacity=(scratch->second/4-extra)/15364;
    // (a batch wider than the plan's experts' chunk: their workspace holds its row scratch all the same, moe_workspace_floats)
    const auto& expert_plan=*d.resident.find(moe)->second;
    const auto moe_workspace=d.allocations.find(expert_plan.workspace);
    if (capacity>prefill_rows_max || moe_workspace==d.allocations.end() ||
        moe_workspace->second/4<moe_workspace_floats(capacity,d.qwen_parts==2 && expert_plan.part))
        throw std::runtime_error("invalid decoder workspace capacity");
    const size_t hc_rows[4]={1,R,S,4},hc_cols[4]={S,S,R,S};
    const size_t gd_rows[9]={L::channels/parts,L::gate/parts,L::value/parts,L::value/parts,H,L::channels/parts,1,1,1};
    const size_t gd_cols[9]={H,H,H,H,L::gate/parts,4,L::value/parts,L::value/parts,128};
    const size_t qs_rows[10]={L::query*512/parts,512/parts,512/parts,512,128,H,1,1,1,1};
    const size_t qs_cols[10]={H,H,H,H,H,L::query*256/parts,256,256,128,128};
    const size_t attention=linear ? 9 : 10;
    for (size_t i=0;i<count;++i) {
        size_t rows,cols;
        if (i<4 || i>=4+attention) {
            const size_t slot=i<4 ? i : i-4-attention;
            rows=hc_rows[slot]; cols=hc_cols[slot];
            if ((slot==0 && kinds[i]!=0) || (kinds[i]!=0 && kinds[i]!=1 && kinds[i]!=30 && !(kinds[i]==8 && (slot==1 || slot==2))))
                throw std::runtime_error("invalid decoder HC type");
            if (pointers[i]) soa_mark_no_repack(d, kinds[i], pointers[i]);
        } else {
            const size_t slot=i-4;
            rows=linear ? gd_rows[slot] : qs_rows[slot]; cols=linear ? gd_cols[slot] : qs_cols[slot];
            if (slot>=(linear ? 5 : 6) && kinds[i]!=0)
                throw std::runtime_error("invalid decoder norm type");
        }
        allocation(pointers[i],rows*matrix_row_bytes(kinds[i],cols));
    }
    if (linear) { allocation(states[0],4*L::channels/parts*4); allocation(states[1],L::value/parts*128*128*4); }
    else {
        // (a K/V that grows: its indexer and scratch hold the whole context from the start;
        //  in SharedPaged mode, states[0..1] are the shared PagedKvPool allocations)
        auto room=[&](void* pointer,size_t bytes) {
            auto found=d.allocations.find(pointer);
            if (found==d.allocations.end() || found->second<bytes)
                throw std::runtime_error("invalid decoder layer allocation");
        };
        if (d.paged_kv.active) {
            if (states[0]!=d.paged_kv.kv_pool || states[1]!=d.paged_kv.index_pool ||
                layer/4>=d.paged_kv.qsa_layers)
                throw std::runtime_error("invalid paged KV decoder layer allocation");
        } else {
            allocation(states[0],context*4/parts*d.kv_row); room(states[1],((context/4+1)*128+qsa_history*128)*4);
        }
        room(states[2],256*(context/4+1)*4);
    }
    // Repack Q8_0 and K-quant (Q4_K/Q5_K/Q6_K) dense projections (non-HC) in-place into 16-row SoA (0 extra VRAM)
    // only after all operand and state validations pass, and only when Q8 decode kernels are enabled.
    if (d.q8_decode || d.q8_wide) {
        const size_t dense_slots = linear ? 5u : 6u;
        for (size_t slot = 0; slot < dense_slots; ++slot) {
            const size_t i = 4 + slot;
            if (!pointers[i]) continue;
            const size_t rows = linear ? gd_rows[slot] : qs_rows[slot];
            const size_t cols = linear ? gd_cols[slot] : qs_cols[slot];
            if (kinds[i] == 8) {
                q8_maybe_repack_soa_min(d, static_cast<const uint8_t*>(pointers[i]), rows, cols, 16);
            } else if (kquant_k16_kind(kinds[i])) {
                kquant_k16_maybe_repack(d, static_cast<const uint8_t*>(pointers[i]), kinds[i], rows, cols, 16);
            }
        }
    }
    DecoderLayer plan{}; plan.index=layer; plan.context=context; plan.capacity=capacity; plan.moe=moe;
    plan.parts=parts; plan.part=part;
    plan.paged_qsa_layer=linear ? 0u : uint32_t(layer/4);
    plan.active_paged_slot=0;
    plan.workspace=static_cast<float*>(workspace);
    plan.pointers.assign(pointers,pointers+count); plan.kinds.assign(kinds,kinds+count);
    std::copy(states,states+3,plan.states);
    plan.dependencies=plan.pointers;
    plan.dependencies.push_back(workspace);
    for (size_t i=0;i<(linear ? 2 : 3);++i) plan.dependencies.push_back(states[i]);
    if (!linear && d.paged_kv.active) {
        plan.dependencies.push_back(d.paged_kv.page_table_dev);
        plan.dependencies.push_back(d.paged_kv.history_dev);
    }
    if (!linear && parts==2) {
        // (a part's K/V has its head's two planes: the decode mirrors are laid out anew)
        d.kv_planes[states[0]]=2;
        if (d.kv_stage) { kv_clear_graphs(d); kv_layout(d); }
    }
    auto& expert=*d.resident.find(moe)->second;
    expert.drafter=layer==M::layers;
    plan.dependencies.insert(plan.dependencies.end(),expert.dependencies.begin(),expert.dependencies.end());
    plan.dependencies.push_back(expert.table); plan.dependencies.push_back(expert.workspace);
    if (!linear && d.paged_kv.active) {
        // Slot-specific tail dependency pointers (updated by sd_qwen_select_slot) so each slot
        // gets its own captured graph key while the base pointers above stay intact for sd_release.
        plan.dependencies.push_back(d.paged_kv.page_table_dev);
        plan.dependencies.push_back(d.paged_kv.history_dev + size_t(plan.paged_qsa_layer) * size_t(paged_kv_history_rows * 128u));
    }
    d.decoder.emplace(layer,std::move(plan));
}
void register_decoder_layer(Device& d,size_t layer,size_t context,void* const* pointers,const int* kinds,
                             size_t count,void* const* states,void* workspace,void* moe,size_t parts=1,size_t part=0) {
    with_qwen_model(d.qwen_model,[&](auto m) {
        register_decoder_layer<decltype(m)>(d,layer,context,pointers,kinds,count,states,workspace,moe,parts,part);
    });
}

extern "C" int sd_cpu_is_paging(void*);

// Unlocked Windows banks may prelaunch the next layer's graph when the host is not paging and recent unlocked
// CPU layers finished well below Windows' 1 s await deadline. STRAYDOG_UNLOCKED_PRELAUNCH=0 disables this.
constexpr uint64_t hybrid_unlocked_cpu_limit_ns = 15000000ull;

inline bool hybrid_unlocked_prelaunch_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool enabled = [] {
        const char* p = std::getenv("STRAYDOG_UNLOCKED_PRELAUNCH");
        return !p || std::string(p) != "0";
    }();
    return enabled;
#endif
}

struct UnlockedPrelaunchGuard {
    Device& d;
    size_t span_layers;
    bool host_paging;
    uint64_t late_before;
    bool early;
    uint64_t max_cpu_ns = 0;

    UnlockedPrelaunchGuard(Device& device, size_t layers, uint64_t late_waits_before)
        : d(device), span_layers(layers),
          host_paging(device.await_watchdog && sd_cpu_is_paging(device.cpu) != 0),
          late_before(late_waits_before), early(false) {
        if (!d.await_watchdog) { early = true; return; }
        if (host_paging) {
            d.unlocked_prelaunch_ready = false;
            d.unlocked_prelaunch_cooldown = std::max<uint32_t>(d.unlocked_prelaunch_cooldown, 4u);
        }
        if (d.late_waits != late_before) {
            d.unlocked_prelaunch_ready = false;
            d.unlocked_prelaunch_cooldown = std::max<uint32_t>(d.unlocked_prelaunch_cooldown, 8u);
        }
        early = hybrid_unlocked_prelaunch_enabled() && !host_paging && d.unlocked_prelaunch_ready && d.unlocked_prelaunch_cooldown == 0;
    }

    void observe(const ResidentMoe& plan, uint64_t cpu_ns) {
        if (!d.await_watchdog || plan.mapped[0] != nullptr) return;
        if (cpu_ns > max_cpu_ns) max_cpu_ns = cpu_ns;
        if (cpu_ns > hybrid_unlocked_cpu_limit_ns) {
            early = false;
            d.unlocked_prelaunch_ready = false;
            d.unlocked_prelaunch_cooldown = std::max<uint32_t>(d.unlocked_prelaunch_cooldown, 8u);
        }
    }

    void finish() {
        if (!d.await_watchdog || span_layers < 4 || host_paging || d.late_waits != late_before || max_cpu_ns > hybrid_unlocked_cpu_limit_ns)
            return;
        if (d.unlocked_prelaunch_cooldown > 0) --d.unlocked_prelaunch_cooldown;
        if (d.unlocked_prelaunch_cooldown == 0) d.unlocked_prelaunch_ready = true;
    }
};

// With prelaunch, layer L+1's graph is launched before the host computes layer L's
// CPU experts and starts by awaiting that result on the GPU, so no launch latency
// sits between the host's result and the GPU's next layer.
// Under a kernel run-time limit (Windows display GPUs) an await may last ~1 s at
// most, so layer L+1 goes ahead of layer L's CPU experts where those read
// page-locked banks, or where unlocked banks have proven non-paging and fast
// (UnlockedPrelaunchGuard); otherwise it is launched once L's result is published.
bool hybrid_early(const Device& d,size_t layer,bool unlocked_early=false) {
    return !d.await_watchdog || unlocked_early || d.resident.find(d.decoder.find(layer)->second.moe)->second->mapped[0]!=nullptr;
}
// For one unit of a layer that is not early as a whole: whether every route its CPU takes (the rows' exports: a route the CPU runs has the
// flag 0 and a weight at the floor or over, as hybrid_host_experts_rows takes them) reads an expert of the layer's tier (page-locked
// copies) — or there are no CPU routes at all — so its CPU work waits for no storage either and the next launch may go ahead of it.
template<class M>
bool hybrid_unit_tiered(const Device& d,const ResidentMoe& plan,size_t rows,const float* const* exported) {
    for (size_t r=0;r<rows;++r) {
        const float* e=exported[r];
        for (size_t route=0;route<M::top_k;++route) {
            if (e[hybrid_export_flags+route]!=0 || e[16+route]<d.route_floor) continue;
            if (plan.tier[0].empty()) return false;
            const float raw=e[route];
            if (!(raw>=0 && raw<float(plan.experts)) || !expert_tiered(plan,size_t(raw))) return false;
        }
    }
    return true;
}
bool hybrid_ahead_locked(const Device& d,size_t begin,size_t end) {
    bool any_early=false;
    // (a layer with a tier may be early unit by unit: hybrid_unit_tiered)
    for (size_t layer=begin;layer<end;++layer)
        any_early|=hybrid_early(d,layer) || !d.resident.find(d.decoder.find(layer)->second.moe)->second->tier[0].empty();
    return d.hybrid_prelaunch && any_early;
}
bool hybrid_ahead(const Device& d,size_t begin,size_t end) {
    const bool locked_early=hybrid_ahead_locked(d,begin,end);
#if defined(__HIPCC__)
    // With high residency, the CPU fits inside the resident GPU work and the
    // extra wait dispatch loses. Use accumulated timings, not a VRAM cutoff:
    // prelaunch when CPU work is at least half the time waiting for exports.
    return locked_early && d.hybrid_cpu_ns>=d.hybrid_wait_ns/2;
#else
    // A single-layer span (layer 0 before PLE, or MTP layer 40 before draft_head) has no next layer to prelaunch;
    // skipping prelaunch avoids HybridAwait setup and the trailing hipStreamSynchronize before the next op on d.stream.
    return d.hybrid_prelaunch && (end-begin>1) && (locked_early || hybrid_unlocked_prelaunch_enabled());
#endif
}

// Partially resident layers alternate a captured GPU part with the host CPU experts.
template<class M>
void hybrid_decode_span(Device& d,size_t begin,size_t end,size_t position,const float* input,float* output) {
    constexpr size_t H=M::hidden,S=4*M::hidden;
#if !defined(__HIPCC__)
    if (end>hybrid_layer_slots) throw std::runtime_error("decoder span has no compatible hybrid layer");   // (a layer a slot of the exchange)
#endif
    float* workspace=nullptr;
    for (size_t layer=begin;layer<end;++layer) {
        auto found=d.decoder.find(layer);
        if (found==d.decoder.end() || position>=found->second.context ||
            (workspace && workspace!=found->second.workspace) || !d.resident.find(found->second.moe)->second->hybrid)
            throw std::runtime_error("decoder span has no compatible hybrid layer");
        workspace=found->second.workspace;
    }
    kv_prepare_span(d,begin,end,position);
    float* hidden=workspace; float* mixed=hidden+S; float* branch=mixed+H+4;
    auto* gpu_position=reinterpret_cast<uint32_t*>(branch+H);
    const uint32_t current[2]={uint32_t(position),uint32_t(position)-d.rope_delta};
    if (input) upload(d,hidden,input,S*4);
    upload(d,gpu_position,current,sizeof(current));
    if (position!=d.hybrid_position) { d.hybrid_position=position; ++d.hybrid_tokens; }
    hybrid_settle(d,false);
    const bool ahead=hybrid_ahead(d,begin,end);
    const uint64_t late_before=d.late_waits;
    HybridAwait await(d,ahead);
    UnlockedPrelaunchGuard unlocked(d,end-begin,late_before);
    auto* counters=reinterpret_cast<volatile uint32_t*>(d.exchange_device+hybrid_sequence_slot);
    auto finish_previous=[&](size_t previous) {
        const size_t slot=hybrid_slot_of(previous);
#if !defined(__HIPCC__)
        if (ahead) {
            hybrid_await_finish<M><<<1,512,0,d.stream>>>(counters,d.exchange_device+hybrid_result_at(0,slot),d.await_timeout,hybrid_need(d),
                                                         HYBRID_AWAITED(d),d.flags+hybrid_await_device_failed,
                                                         hidden,mixed,0,branch,1,hybrid_clock(d));
            return;
        }
#endif
        if (ahead) hybrid_await<M><<<1,256,0,d.stream>>>(counters,d.exchange_device+hybrid_result_at(0,slot),nullptr,d.await_timeout,hybrid_need(d),
                                                      HYBRID_AWAITED(d),d.flags+hybrid_await_device_failed);
        hybrid_finish<M><<<unsigned(H/256),hybrid_finish_threads,0,d.stream>>>(hidden,mixed,0,branch,d.exchange_device+hybrid_result_at(0,slot),0,hybrid_clock(d));
    };
    // One captured graph per layer: the previous layer's residual (adding the CPU
    // result), this layer up to routing, the export to pinned memory and its
    // completion count, then the resident experts.
    auto launch=[&](size_t layer) {
        const auto& plan=d.decoder.find(layer)->second;
        auto& experts=*d.resident.find(plan.moe)->second;
        auto* pointers=plan.pointers.data(); const int* kinds=plan.kinds.data();
        const size_t attention=decoder_linear<M>(layer) ? 9 : 10;
        const bool finish=layer>begin;
        auto submit=[&]() {
            if (finish) finish_previous(layer-1);
            const GemvResidual residual{hidden,mixed,0,0};
            hyperconnection<M>(d,pointers,kinds,1,true,hidden,mixed,true);
            if (decoder_linear<M>(layer))
                gated_delta<M>(d,pointers+4,kinds+4,plan.states[0],plan.states[1],1,mixed,nullptr,true,residual);
            else
                qsa_decode_device<M>(d,pointers+4,kinds+4,plan.states[0],plan.states[1],plan.states[2],
                    plan.context,gpu_position,mixed,nullptr,residual,
                    paged_kv_desc_for(d,plan.paged_qsa_layer,plan.active_paged_slot),
                    paged_kv_history_for(d,plan.paged_qsa_layer,plan.active_paged_slot,static_cast<float*>(plan.states[1]),plan.context/4+1));
            hyperconnection<M>(d,pointers+4+attention,kinds+4+attention,1,true,hidden,mixed,true);
            hybrid_route_publish<M>(d,experts,mixed,1,H+4,finish,hybrid_slot_of(layer));
            hybrid_resident_experts<M>(d,experts,mixed,branch);
            if (layer+1<end) hybrid_l2_ahead_launch<M>(d,layer+1,hybrid_need(d));
            check(hipGetLastError());
        };
        // Counted before launching: publishing a result nobody awaits is harmless.
        if (ahead && finish) ++await.launched;
        const auto launched=std::chrono::steady_clock::now();
        run_graph(d,ahead ? "hybrid-await" : "hybrid-layer",plan.dependencies.data(),plan.dependencies.size(),
                  layer*2+finish,submit);
        span_call_took(d,launched,"a layer's launch");
        const auto flushed=std::chrono::steady_clock::now();
        flush_launches(d);
        span_call_took(d,flushed,"a stream query flushing a launch");
    };
    auto launch_after=[&](size_t layer) {
        if (layer+1<end) launch(layer+1);
        else {
            ++await.launched; finish_previous(end-1); check(hipGetLastError());
            const auto flushed=std::chrono::steady_clock::now();
            flush_launches(d);
            span_call_took(d,flushed,"a stream query flushing a launch");
        }
    };
    if (ahead) launch(begin);
    for (size_t layer=begin;layer<end;++layer) {
        bool before=ahead && hybrid_early(d,layer,unlocked.early);
        if (!ahead) launch(layer);
        else if (before) launch_after(layer);
        auto& experts=*d.resident.find(d.decoder.find(layer)->second.moe)->second;
        const auto waited=std::chrono::steady_clock::now();
        hybrid_wait_export(d,++d.hybrid_sequence);
        if (ahead) await.check_failed();
        const auto computed=std::chrono::steady_clock::now();
        const float* exported=d.exchange+hybrid_export_at(0,hybrid_slot_of(layer));
        // (a layer not early as a whole whose routes this token are all in its tier: the next layer goes ahead of them now)
        if (ahead && !before && hybrid_unit_tiered<M>(d,experts,1,&exported)) {
            launch_after(layer);
            before=true;
        }
        hybrid_host_experts<M>(d,experts,exported,d.exchange+hybrid_result_at(0,hybrid_slot_of(layer)));
        if (ahead) await.publish();
        const auto finished=std::chrono::steady_clock::now();
        const uint64_t wait_ns=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(computed-waited).count());
        const uint64_t cpu_ns=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(finished-computed).count());
        d.hybrid_wait_ns+=wait_ns;
        d.hybrid_cpu_ns+=cpu_ns;
        unlocked.observe(experts,cpu_ns);
        span_unit_took(d,layer,wait_ns,cpu_ns);
        if (ahead && !before) launch_after(layer);
    }
    unlocked.finish();
    if (!ahead) finish_previous(end-1);
    d.hybrid_layers+=end-begin; d.hybrid_timed_layers+=end-begin-1;
    check(hipGetLastError());
    if (output) download(d,output,hidden,S*4);
    else if (ahead) check(hipStreamSynchronize(d.stream));
    if (ahead) await.check_failed();
    hybrid_check_report(d);
    // Follow decode routing: up to 32 swaps every four tokens where the slots miss routes (hybrid_refresh_due), issued after this
    // device's last layer so the copies overlap the head and the next token's start.
    if ((end==M::layers || d.decoder.find(end)==d.decoder.end()) && d.hybrid_tokens%4==0 && hybrid_refresh_due(d)) hybrid_rebalance(d,32,false);
}

template<class M>
void decode_span(Device& d,size_t begin,size_t end,size_t position,const float* input,float* output) {
    constexpr size_t H=M::hidden,S=4*M::hidden;
    if (begin>=end || end>M::layers+1) throw std::runtime_error("invalid decoder span");
    auto first=d.decoder.find(begin);
    if (first!=d.decoder.end() && d.resident.find(first->second.moe)->second->hybrid) {
        hybrid_decode_span<M>(d,begin,end,position,input,output);
        return;
    }
    float* workspace=nullptr;
    std::vector<void*> dependencies;
    for (size_t layer=begin;layer<end;++layer) {
        auto found=d.decoder.find(layer);
        if (found==d.decoder.end() || position>=found->second.context ||
            (workspace && workspace!=found->second.workspace))
            throw std::runtime_error("decoder span has no compatible resident layer");
        workspace=found->second.workspace;
        dependencies.insert(dependencies.end(),found->second.dependencies.begin(),found->second.dependencies.end());
    }
    kv_prepare_span(d,begin,end,position);
    float* hidden=workspace; float* mixed=hidden+S; float* branch=mixed+H+4;
    auto* gpu_position=reinterpret_cast<uint32_t*>(branch+H);
    const uint32_t current[2]={uint32_t(position),uint32_t(position)-d.rope_delta};
    if (input) upload(d,hidden,input,S*4);
    upload(d,gpu_position,current,sizeof(current));
    auto submit=[&]() {
        // Both residual updates are fused: into the attention output projection and
        // into the expert combination, exactly as speculative verification does.
        const GemvResidual residual{hidden,mixed,0,0};
        for (size_t layer=begin;layer<end;++layer) {
            const auto& plan=d.decoder.find(layer)->second;
            auto* pointers=plan.pointers.data(); const int* kinds=plan.kinds.data();
            hyperconnection<M>(d,pointers,kinds,1,true,hidden,mixed,true);
            dflash2_tap_input_verify<M>(d,layer,mixed,H+4,0,1);
            const size_t attention=decoder_linear<M>(layer) ? 9 : 10;
            if (decoder_linear<M>(layer))
                gated_delta<M>(d,pointers+4,kinds+4,plan.states[0],plan.states[1],1,mixed,nullptr,true,residual);
            else
                qsa_decode_device<M>(d,pointers+4,kinds+4,plan.states[0],plan.states[1],plan.states[2],
                    plan.context,gpu_position,mixed,nullptr,residual,
                    paged_kv_desc_for(d,plan.paged_qsa_layer,plan.active_paged_slot),
                    paged_kv_history_for(d,plan.paged_qsa_layer,plan.active_paged_slot,static_cast<float*>(plan.states[1]),plan.context/4+1));
            hyperconnection<M>(d,pointers+4+attention,kinds+4+attention,1,true,hidden,mixed,true);
            moe_tokens<M>(d,plan.moe,1,mixed,H+4,hidden);
            dflash2_tap_verify<M>(d,layer,hidden,0,1);
        }
        check(hipGetLastError());
    };
    if (span_has_parts(d,begin,end)) {
        run_with_helper(d,begin,end,1,[&]() {
            run_graph(d,"decode-span",dependencies.data(),dependencies.size(),begin*64+end,submit);
        });
        finish_with_helper(d);
    } else run_graph(d,"decode-span",dependencies.data(),dependencies.size(),begin*64+end,submit);
    if (output) download(d,output,hidden,S*4);
}
void decode_span(Device& d,size_t begin,size_t end,size_t position,const float* input,float* output) {
    with_qwen_model(d.qwen_model,[&](auto m) { decode_span<decltype(m)>(d,begin,end,position,input,output); });
}

// Logical prefill batches retain routed expert reuse while projections process
// their bounded physical chunks. Each CPU boundary is also a cancellation point.
template<class M>
__global__ void decoder_batch_residual(float* hidden,const float* mixed,const float* branch,size_t steps) {
    constexpr size_t H=M::hidden,S=4*M::hidden;
    const size_t i=size_t(blockIdx.x)*256+threadIdx.x,token=i/S;
    if (token<steps) hidden[i]+=mixed[steps*H+token*4+(i%S)/H]*branch[token*H+i%H];
}
struct PrefillTiming {
    hipEvent_t first=nullptr,last=nullptr;
    PrefillTiming() {
        check(hipEventCreate(&first));
        try { check(hipEventCreate(&last)); }
        catch (...) { cleanup(hipEventDestroy(first)); throw; }
    }
    ~PrefillTiming() { cleanup(hipEventDestroy(first)); cleanup(hipEventDestroy(last)); }
};
__global__ void decoder_nonfinite(const float* values,size_t count,unsigned* flag) {
    unsigned bad=0;
    for (size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<count;i+=size_t(gridDim.x)*256) bad|=!isfinite(values[i]);
    if (bad) atomicOr(flag,1u);
}
// Prefill keeps the hidden rows in this device's decoder workspace between spans.
// input==nullptr continues from the previous span; output receives only the
// trailing output_rows rows (zero leaves everything on the device).
template<class M>
void prefill_span(Device& d,size_t begin,size_t end,size_t position,size_t steps,const float* input,float* output,
                  size_t output_rows,double* timings=nullptr) {
    constexpr size_t H=M::hidden,S=4*M::hidden;
    if (begin>=end || end>M::layers+1 || !steps || steps>4096 || end-begin>4 || output_rows>steps || (output_rows && !output))
        throw std::runtime_error("invalid prefill span");
    float* workspace=nullptr;
    for (size_t layer=begin;layer<end;++layer) {
        auto found=d.decoder.find(layer);
        if (found==d.decoder.end() || steps>found->second.capacity || position>found->second.context ||
            steps>found->second.context-position || (workspace && workspace!=found->second.workspace))
            throw std::runtime_error("prefill span has no compatible resident layer");
        workspace=found->second.workspace;
    }
    float* hidden=workspace; float* mixed=hidden+steps*S; float* branch=mixed+steps*(H+4);
    std::vector<std::unique_ptr<PrefillTiming>> events;
    std::vector<size_t> categories;
    if (timings) {
        std::fill(timings,timings+4,0);
        for (size_t i=0;i<(end-begin)*4;++i) events.push_back(std::make_unique<PrefillTiming>());
    }
    auto record=[&](size_t category,auto&& work) {
        const size_t index=categories.size();
        if (timings) check(hipEventRecord(events[index]->first,d.stream));
        work();
        if (timings) { check(hipEventRecord(events[index]->last,d.stream)); categories.push_back(category); }
    };
    // (CUDA, FP16 projections: the residual updates that a hyperconnection's normalization follows are made with it, hc_residual_normalize_half)
#if defined(__HIPCC__)
    const bool fused=false;
#else
    const bool fused=batch_half(d,steps);
#endif
    bool normalized_ahead=false;
    if (input) upload(d,hidden,input,steps*S*4);
    // The span's first host-K/V attention layer stages its prefix while the layers before it run.
    if (steps>1 && !d.layer_prefill_plan) kv_prefetch_from(d,begin,position);
    for (size_t layer=begin;layer<end;++layer) {
        const auto& plan=d.decoder.find(layer)->second;
        auto* pointers=plan.pointers.data(); const int* kinds=plan.kinds.data();
        // Between attention and MoE the expert workspace is idle; it holds batch rows.
        const auto& experts=*d.resident.find(plan.moe)->second;
        float* scratch=experts.workspace;
        // (the workspace's own size: the layer order's prompt buffers on CUDA take moe_grouped_row floats a row, not 49302)
        const auto held=d.allocations.find(experts.workspace);
        const size_t workspace_floats=held!=d.allocations.end() ? held->second/4 : experts.capacity*49302+65536;
        if (steps*std::max({hc_batch_floats,gdn_batch_floats,qsa_batch_floats})>workspace_floats)
            throw std::runtime_error("prefill batch exceeds the resident expert workspace");
        const bool linear=decoder_linear<M>(layer);
        SD_PREFILL_OBSERVE(d,layer,0,position,steps,S,hidden);
        if (d.phase_on) {
            d.phase_mtp=layer==M::layers;
            if (d.phase_first==size_t(-1)) { d.phase_first=M::layers; for (const auto& entry : d.decoder) d.phase_first=std::min(d.phase_first,entry.first); }
            const bool start=layer==d.phase_first;
            if (start) ++d.phase_batches;
            ++d.phase_layers;
            phase(d,start ? "gap_batch_start" : layer==begin ? "gap_span_start" : "gap_in_span");
        }
        record(0,[&]() { hc_prefill<M>(d,pointers,kinds,steps,hidden,mixed,scratch,normalized_ahead); });
        dflash2_tap_input_prefill<M>(d,layer,mixed,position,0,steps);
        normalized_ahead=false;
        phase(d,"hc");
        SD_PREFILL_OBSERVE(d,layer,1,position,steps,H,mixed);
        record(linear ? 1 : 2,[&]() {
            if (linear) {
                const size_t chunk=d.input_capacity>=16*1024*1024 ? 512 : 128;
                gdn_prefill<QwenLayer<M>>(d,pointers+4,kinds+4,plan.states[0],plan.states[1],steps,chunk,mixed,branch,scratch);
            } else {
                qsa_prefill<QwenLayer<M>>(d,pointers+4,kinds+4,plan.states[0],plan.states[1],plan.states[2],
                            plan.context,position,steps,mixed,branch,scratch,-1,false,
                            paged_kv_desc_for(d,plan.paged_qsa_layer,plan.active_paged_slot),
                            paged_kv_history_for(d,plan.paged_qsa_layer,plan.active_paged_slot,static_cast<float*>(plan.states[1]),plan.context/4+1));
                if (steps>1 && !d.layer_prefill_plan) kv_prefetch_from(d,layer+1,position);
            }
        });
        phase(d,linear ? "gdn" : "attn");
        SD_PREFILL_OBSERVE(d,layer,2,position,steps,H,branch);
        if (fused)
            hc_residual_normalize_half<M><<<unsigned(steps*4),256,0,d.stream>>>(hidden,mixed,branch,steps,static_cast<const float*>(pointers[4+(linear ? 9 : 10)]),
                hc_scratch_half<M>(scratch,steps),scratch);
        else decoder_batch_residual<M><<<unsigned((steps*S+255)/256),256,0,d.stream>>>(hidden,mixed,branch,steps);
        SD_PREFILL_OBSERVE(d,layer,3,position,steps,S,hidden);
        record(0,[&]() { hc_prefill<M>(d,pointers+4+(linear ? 9 : 10),kinds+4+(linear ? 9 : 10),steps,hidden,mixed,scratch,fused); });
        phase(d,"hc");
        SD_PREFILL_OBSERVE(d,layer,4,position,steps,H,mixed);
        {
            // (the layer after this one on this device, whose experts this one's MoE may gather ahead: pregather_start)
            const auto following=d.decoder.find(layer+1);
            const bool parts=d.resident.find(plan.moe)->second->part;
            d.pregather.next=!parts && following!=d.decoder.end() ? d.resident.find(following->second.moe)->second.get() : nullptr;
            d.pregather.position=position; d.pregather.rows=steps;
        }
        record(3,[&]() {
            if (d.resident.find(plan.moe)->second->part) resident_moe_parts<M>(d,plan.moe,layer,steps,mixed,branch);
            else resident_moe<M>(d,plan.moe,steps,mixed,branch,true);
        });
        d.pregather.next=nullptr;   // (a MoE run outside this loop gathers nothing ahead)
        phase(d,"moe_combine");
        SD_PREFILL_OBSERVE(d,layer,5,position,steps,H,branch);
        if (fused && layer+1<end) {
            // (the next layer's first hyperconnection reads its normalized rows from that layer's expert workspace)
            const auto& next=d.decoder.find(layer+1)->second;
            hc_residual_normalize_half<M><<<unsigned(steps*4),256,0,d.stream>>>(hidden,mixed,branch,steps,static_cast<const float*>(next.pointers[0]),
                hc_scratch_half<M>(d.resident.find(next.moe)->second->workspace,steps),d.resident.find(next.moe)->second->workspace);
            normalized_ahead=true;
        } else decoder_batch_residual<M><<<unsigned((steps*S+255)/256),256,0,d.stream>>>(hidden,mixed,branch,steps);
        dflash2_tap_prefill<M>(d,layer,hidden,position,0,steps);
        SD_PREFILL_OBSERVE(d,layer,6,position,steps,S,hidden);
        phase(d,"residual");
    }
    const bool parts=span_has_parts(d,begin,end);
    if (d.prefill_deferred && !output_rows && !timings) {
        decoder_nonfinite<<<256,256,0,d.stream>>>(hidden,steps*S,d.flags+prefill_deferred_flag);
        check(hipGetLastError());
        return;
    }
    check(hipMemsetAsync(d.flags,0,4,d.stream));
    decoder_nonfinite<<<256,256,0,d.stream>>>(hidden,steps*S,d.flags);
    check(hipGetLastError());
    if (parts) finish_with_helper(d);
    unsigned flag=0;
    download(d,&flag,d.flags,4);
    if (output_rows) {
        // (the flag's read above waited for the span: what follows is the rows' copy alone)
        const auto started=std::chrono::steady_clock::now();
        download(d,output,hidden+(steps-output_rows)*S,output_rows*S*4);
        d.rows_down_ns+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count());
        d.rows_down_bytes+=uint64_t(output_rows)*S*4;
    }
    if (flag) throw std::runtime_error("Straydog GPU produced non-finite decoder state");
    for (size_t i=0;i<categories.size();++i) {
        float elapsed=0; check(hipEventElapsedTime(&elapsed,events[i]->first,events[i]->last));
        timings[categories[i]]+=double(elapsed)/1000.0;
    }
}
void prefill_span(Device& d,size_t begin,size_t end,size_t position,size_t steps,const float* input,float* output,
                  size_t output_rows,double* timings=nullptr) {
    with_qwen_model(d.qwen_model,[&](auto m) {
        prefill_span<decltype(m)>(d,begin,end,position,steps,input,output,output_rows,timings);
    });
}

void dflash2_tap_input_prefill_multi(Device& d, size_t layer, const float* mixed, size_t own_first, size_t own_count,
                                     const sd_prefill_slot* slots, size_t num_slots);
void dflash2_tap_prefill_multi(Device& d, size_t layer, const float* hidden, size_t own_first, size_t own_count,
                               const sd_prefill_slot* slots, size_t num_slots);
template<class M>
void dflash2_tap_input_prefill_multi(Device& d, size_t layer, const float* mixed, size_t own_first, size_t own_count,
                                     const sd_prefill_slot* slots, size_t num_slots) {
    if constexpr (std::is_same_v<M, Qwen38> || std::is_same_v<M, Qwen4>)
        dflash2_tap_input_prefill_multi(d, layer, mixed, own_first, own_count, slots, num_slots);
}
template<class M>
void dflash2_tap_prefill_multi(Device& d, size_t layer, const float* hidden, size_t own_first, size_t own_count,
                               const sd_prefill_slot* slots, size_t num_slots) {
    if constexpr (std::is_same_v<M, Qwen38> || std::is_same_v<M, Qwen4>)
        dflash2_tap_prefill_multi(d, layer, hidden, own_first, own_count, slots, num_slots);
}

// Phase 4C: Single-GPU multi-request batched prefill span across 2..=8 VRAM-resident slots.
template<class M>
void prefill_span_multi(Device& d, size_t begin, size_t end, const sd_prefill_slot* slots, size_t num_slots,
                        const float* input, float* output, size_t output_rows) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    if (begin >= end || end > M::layers || !slots || num_slots < 2 || num_slots > 8 || end - begin > 4 ||
        (output_rows && !output))
        throw std::runtime_error("invalid multi-slot prefill span");
    size_t total_steps = 0, wanted_count = 0;
    for (size_t s = 0; s < num_slots; ++s) {
        if (!slots[s].rows || slots[s].row_off != total_steps || slots[s].tap_rows > slots[s].rows)
            throw std::runtime_error("invalid multi-slot prefill slot layout");
        if (slots[s].tap_rows && (!d.dflash_prefill_tap || size_t(slots[s].tap_off) + size_t(slots[s].tap_rows) > d.dflash_prefill_cap))
            throw std::runtime_error("multi-slot prefill DFlash2 tap exceeds allocated capacity");
        if (slots[s].want_output) ++wanted_count;
        total_steps += slots[s].rows;
    }
    if (!total_steps || total_steps > 4096 || (output_rows && output_rows != wanted_count))
        throw std::runtime_error("invalid multi-slot prefill total steps or output rows");
    float* workspace = nullptr;
    for (size_t layer = begin; layer < end; ++layer) {
        auto found = d.decoder.find(layer);
        if (found == d.decoder.end() || total_steps > found->second.capacity ||
            (workspace && workspace != found->second.workspace) ||
            d.resident.find(found->second.moe)->second->hybrid)
            throw std::runtime_error("multi-slot prefill span has no compatible resident layer");
        const DecoderLayer& plan = found->second;
        workspace = plan.workspace;
        for (size_t s = 0; s < num_slots; ++s) {
            if (slots[s].slot >= plan.slot_states.size() ||
                size_t(slots[s].position) + size_t(slots[s].rows) > plan.context)
                throw std::runtime_error("multi-slot prefill slot out of range");
        }
    }
    if (span_has_parts(d, begin, end))
        throw std::runtime_error("multi-slot prefill does not support helper-thread expert parallelism");
    float* hidden = workspace;
    float* mixed = hidden + total_steps * S;
    float* branch = mixed + total_steps * (H + 4);
#if defined(__HIPCC__)
    const bool fused = false;
#else
    const bool fused = batch_half(d, total_steps);
#endif
    bool normalized_ahead = false;
    if (input) upload(d, hidden, input, total_steps * S * 4);
    for (size_t layer = begin; layer < end; ++layer) {
        const DecoderLayer& plan = d.decoder.find(layer)->second;
        void* const* pointers = plan.pointers.data();
        const int* kinds = plan.kinds.data();
        const auto& experts = *d.resident.find(plan.moe)->second;
        float* scratch = experts.workspace;
        const auto held = d.allocations.find(experts.workspace);
        const size_t workspace_floats = held != d.allocations.end() ? held->second / 4 : experts.capacity * 49302 + 65536;
        if (total_steps * std::max({hc_batch_floats, gdn_batch_floats, qsa_batch_floats}) > workspace_floats)
            throw std::runtime_error("multi-slot prefill batch exceeds resident expert workspace");
        const bool linear = decoder_linear<M>(layer);
        hc_prefill<M>(d, pointers, kinds, total_steps, hidden, mixed, scratch, normalized_ahead);
        dflash2_tap_input_prefill_multi<M>(d, layer, mixed, 0, total_steps, slots, num_slots);
        normalized_ahead = false;
        if (linear) {
            const size_t chunk = d.input_capacity >= 16 * 1024 * 1024 ? 512 : 128;
            gdn_prefill_multi<QwenLayer<M>>(d, plan, slots, num_slots, total_steps, chunk, mixed, branch, scratch);
        } else {
            qsa_prefill_multi<QwenLayer<M>>(d, plan, slots, num_slots, total_steps, mixed, branch, scratch, -1, false);
        }
        if (fused)
            hc_residual_normalize_half<M><<<unsigned(total_steps * 4), 256, 0, d.stream>>>(
                hidden, mixed, branch, total_steps, static_cast<const float*>(pointers[4 + (linear ? 9 : 10)]),
                hc_scratch_half<M>(scratch, total_steps), scratch);
        else
            decoder_batch_residual<M><<<unsigned((total_steps * S + 255) / 256), 256, 0, d.stream>>>(
                hidden, mixed, branch, total_steps);
        hc_prefill<M>(d, pointers + 4 + (linear ? 9 : 10), kinds + 4 + (linear ? 9 : 10),
                      total_steps, hidden, mixed, scratch, fused);
        resident_moe<M>(d, plan.moe, total_steps, mixed, branch, true);
        if (fused && layer + 1 < end) {
            const auto& next = d.decoder.find(layer + 1)->second;
            hc_residual_normalize_half<M><<<unsigned(total_steps * 4), 256, 0, d.stream>>>(
                hidden, mixed, branch, total_steps, static_cast<const float*>(next.pointers[0]),
                hc_scratch_half<M>(d.resident.find(next.moe)->second->workspace, total_steps),
                d.resident.find(next.moe)->second->workspace);
            normalized_ahead = true;
        } else {
            decoder_batch_residual<M><<<unsigned((total_steps * S + 255) / 256), 256, 0, d.stream>>>(
                hidden, mixed, branch, total_steps);
        }
        dflash2_tap_prefill_multi<M>(d, layer, hidden, 0, total_steps, slots, num_slots);
    }
    check(hipMemsetAsync(d.flags, 0, 4, d.stream));
    decoder_nonfinite<<<256, 256, 0, d.stream>>>(hidden, total_steps * S, d.flags);
    check(hipGetLastError());
    unsigned flag = 0;
    download(d, &flag, d.flags, 4);
    if (output_rows) {
        size_t out_i = 0;
        for (size_t s = 0; s < num_slots; ++s) {
            if (!slots[s].want_output) continue;
            const size_t last_row = size_t(slots[s].row_off) + size_t(slots[s].rows) - 1;
            download(d, output + out_i * S, hidden + last_row * S, S * 4);
            ++out_i;
        }
    }
    if (flag) throw std::runtime_error("Straydog GPU produced non-finite decoder state");
}
void prefill_span_multi(Device& d, size_t begin, size_t end, const sd_prefill_slot* slots, size_t num_slots,
                        const float* input, float* output, size_t output_rows) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        prefill_span_multi<decltype(m)>(d, begin, end, slots, num_slots, input, output, output_rows);
    });
}

#undef SD_PREFILL_OBSERVE
