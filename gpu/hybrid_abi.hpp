// Resident/hybrid MoE, expert slots, host registration, and diagnostic test C ABI (included by kernels.cpp inside extern "C").
int sd_experts_finalize(void* handle) {
    try { finalize_resident_experts(device(handle)); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
void* sd_resident_moe_create(void* handle,void* const* pointers,const int* kinds,uint64_t experts,
                            void* workspace,uint64_t capacity) {
    try { return create_resident_moe(device(handle),pointers,kinds,size_t(experts),workspace,size_t(capacity)); }
    catch (const std::exception& e) { last_error=e.what(); return nullptr; }
}
// Expert parallelism: a plan holding routed experts [first, first + count),
// and the shared expert when `shared` (pointers 3-5 null otherwise).
void* sd_resident_moe_part(void* handle,void* const* pointers,const int* kinds,uint64_t experts,uint64_t first,
                           uint64_t count,int shared,void* workspace,uint64_t capacity) {
    try {
        return create_resident_moe(device(handle),pointers,kinds,size_t(experts),workspace,size_t(capacity),
                                   size_t(first),size_t(count),shared!=0);
    } catch (const std::exception& e) { last_error=e.what(); return nullptr; }
}
// Experts on both GPUs: banks of every routed expert, the plan this device's half [own_first, own_first + own_count) as a layer
// part's, for every path (without the shared expert, whose half sd_moe_shared_half attaches); the full banks also serve the
// layer's rows plan (sd_decoder_moe_rows).
void* sd_resident_moe_both(void* handle,void* const* pointers,const int* kinds,uint64_t experts,uint64_t own_first,
                           uint64_t own_count,void* workspace,uint64_t capacity) {
    try {
        return create_resident_moe(device(handle),pointers,kinds,size_t(experts),workspace,size_t(capacity),
                                   0,size_t(experts),false,size_t(own_first),size_t(own_count));
    } catch (const std::exception& e) { last_error=e.what(); return nullptr; }
}
// The plan this device evaluates for `layer` while its linked peer owns the layer.
int sd_helper_moe(void* handle,uint64_t layer,void* plan) {
    try {
        auto& value=device(handle);
        auto found=value.resident.find(plan);
        // (the model's layers and its MTP layer after them)
        const size_t layers=with_qwen_model(value.qwen_model,[](auto m) { return size_t(decltype(m)::layers); });
        if (layer>layers || found==value.resident.end() || !found->second->part || found->second->shared ||
            value.helper_moe.count(size_t(layer)))
            throw std::runtime_error("invalid resident MoE helper");
        value.helper_moe.emplace(size_t(layer),plan);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Link two devices for expert parallelism; inboxes hold `rows` rows each way.
int sd_peer_attach(void* first,void* second,uint64_t rows) {
    try { attach_peer(device(first),device(second),size_t(rows)); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// 1 when the linked devices write each other's VRAM, 0 through host memory, -1 unlinked.
int sd_peer_direct(void* handle) {
    try { const auto& value=device(handle); return value.link.peer ? int(value.link.direct) : -1; }
    catch (const std::exception& e) { last_error=e.what(); return -2; }
}
void* sd_hybrid_moe_create(void* handle,void* const* pointers,const int* kinds,const int* routed_kinds,uint64_t experts,
                           const uint8_t* const* host,void* workspace,uint64_t capacity) {
    try { return create_hybrid_moe(device(handle),pointers,kinds,routed_kinds,size_t(experts),host,workspace,size_t(capacity)); }
    catch (const std::exception& e) { last_error=e.what(); return nullptr; }
}
int sd_moe_router_bias(void* handle, void* plan, const void* bias, uint64_t experts) {
    try {
        auto& d = device(handle);
        auto it = d.resident.find(plan);
        if (it == d.resident.end()) throw std::runtime_error("unknown Straydog MoE plan");
        ResidentMoe& p = *it->second;
        const auto drop_old_dep = [&]() {
            if (p.router_bias && p.router_bias != bias) {
                auto dep = std::find(p.dependencies.begin(), p.dependencies.end(), const_cast<float*>(p.router_bias));
                if (dep != p.dependencies.end()) p.dependencies.erase(dep);
            }
        };
        if (!bias) {
            drop_old_dep();
            p.router_bias = nullptr;
            soa_invalidate_graphs(d);
            return 0;
        }
        if (size_t(experts) != p.experts) throw std::runtime_error("invalid Straydog MoE router bias length");
        auto alloc = d.allocations.find(const_cast<void*>(bias));
        if (alloc == d.allocations.end() || alloc->second < size_t(experts) * sizeof(float))
            throw std::runtime_error("invalid Straydog MoE router bias allocation");
        drop_old_dep();
        p.router_bias = static_cast<const float*>(bias);
        if (std::find(p.dependencies.begin(), p.dependencies.end(), const_cast<void*>(bias)) == p.dependencies.end())
            p.dependencies.push_back(const_cast<void*>(bias));
        soa_invalidate_graphs(d);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_moe_active_mask(void* handle, void* plan, const void* mask_dev, const uint8_t* mask_host, uint64_t experts) {
    try {
        auto& d = device(handle);
        if (d.bank_loader) d.bank_loader->wait();
        auto it = d.resident.find(plan);
        if (it == d.resident.end()) throw std::runtime_error("unknown Straydog MoE plan");
        ResidentMoe& p = *it->second;
        const auto drop_old_dep = [&]() {
            if (p.active_mask_dev && p.active_mask_dev != mask_dev) {
                auto dep = std::find(p.dependencies.begin(), p.dependencies.end(), const_cast<uint8_t*>(p.active_mask_dev));
                if (dep != p.dependencies.end()) p.dependencies.erase(dep);
            }
        };
        if (!mask_dev) {
            drop_old_dep();
            p.active_mask_dev = nullptr;
            p.active_mask.clear();
            p.active_slot.clear();
            p.active_count = 0;
            soa_invalidate_graphs(d);
            return 0;
        }
        const size_t n = size_t(experts);
        if (!mask_host || n != p.experts) throw std::runtime_error("invalid Straydog MoE active mask length");
        auto alloc = d.allocations.find(const_cast<void*>(mask_dev));
        if (alloc == d.allocations.end() || alloc->second < n)
            throw std::runtime_error("invalid Straydog MoE active mask allocation");
        const size_t min_active = with_qwen_model(d.qwen_model, [](auto m) { return size_t(decltype(m)::top_k); });
        std::vector<uint8_t> host_copy(n);
        std::vector<int32_t> compact_slot(n, -1);
        size_t active = 0;
        for (size_t e = 0; e < n; ++e) {
            if (mask_host[e] != 0) {
                host_copy[e] = 1;
                compact_slot[e] = int32_t(active++);
            } else {
                host_copy[e] = 0;
            }
        }
        if (active < min_active) throw std::runtime_error("Straydog MoE active mask keeps fewer experts than top_k");
        drop_old_dep();
        p.active_mask_dev = static_cast<const uint8_t*>(mask_dev);
        p.active_mask = std::move(host_copy);
        p.active_slot = std::move(compact_slot);
        p.active_count = active;
        if (std::find(p.dependencies.begin(), p.dependencies.end(), const_cast<void*>(mask_dev)) == p.dependencies.end())
            p.dependencies.push_back(const_cast<void*>(mask_dev));
        soa_invalidate_graphs(d);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_expert_slots(void* handle,uint64_t cache,uint64_t stage,uint64_t slot_bytes,int mirror) {
    try { create_expert_slots(device(handle),size_t(cache),size_t(stage),size_t(slot_bytes), mirror != 0); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// A K/V growth takes the VRAM of the expert slots for its longer indexers and gives back what is left.
int sd_expert_slots_release(void* handle) {
    try { release_expert_slots(device(handle)); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_expert_slots_restore(void* handle,uint64_t cache) {
    Device* active=nullptr;
    try { active=&device(handle); restore_expert_slots(*active,size_t(cache)); return 0; }
    catch (const std::exception& e) { if (active) active->slots.restore_cap_live=false; last_error=e.what(); return -1; }
}
int sd_expert_slots_plan(void* handle,uint64_t cap,uint64_t stage,uint64_t bytes,
                         uint64_t margin,uint64_t extra,uint64_t* cache,uint64_t* nominal,uint64_t* reserve) {
    try {
        if (!cache || !nominal || !reserve || cap>SIZE_MAX || stage>SIZE_MAX || bytes>SIZE_MAX || margin>SIZE_MAX || extra>SIZE_MAX)
            throw std::runtime_error("invalid expert slot capacity output");
        auto plan=expert_cache_plan(device(handle),size_t(cap),size_t(stage),size_t(bytes),size_t(margin),size_t(extra));
        *cache=plan.cache; *nominal=plan.nominal; *reserve=plan.reserve;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}
int sd_expert_slots_accounting(void* handle,uint64_t* out,uint64_t count) {
    try {
        if (!out || count!=16) throw std::runtime_error("invalid expert allocation accounting output");
        const auto& d=device(handle);
        const size_t pool=expert_cache_physical(d),pool_reserve=expert_cache_pool_reserve(d);
        size_t pool_count=size_t(d.slots.base!=nullptr)+size_t(d.slots.scratch!=nullptr)+size_t(d.slots.padding!=nullptr);
        for (const auto& chunk:d.slots.chunks) pool_count+=chunk.base!=nullptr;
        size_t kv=d.slots.untracked_kv_bytes;
        for (void* pointer:d.retained_kv_allocations) kv=checked_sum({uint64_t(kv),uint64_t(d.allocations.at(pointer)),allocation_tail});
        const size_t kv_count=d.retained_kv_allocations.size()+size_t(d.slots.untracked_kv!=nullptr);
        const size_t kv_reserve=checked_sum({uint64_t(checked_product({uint64_t(d.retained_kv_allocations.size()),uint64_t(expert_cache_allocation_reserve)})),uint64_t(d.slots.untracked_kv_reserve)});
        const size_t cpu=d.cpu_partial ? (hybrid_partial_floats+hybrid_check_scratch_floats())*4 : 0;
        const size_t reserve=checked_sum({uint64_t(pool_reserve),uint64_t(kv_reserve),uint64_t(d.cpu_partial_reserve)});
        if (reserve!=d.retained_reserve) throw std::runtime_error("retained allocation reserve owner mismatch");
        const uint64_t words[16]={d.used,d.budget,reserve,reserve/expert_cache_allocation_reserve,d.retained_reserve_peak,
            expert_cache_chunk_bytes,pool,pool_reserve,pool_count,kv,kv_reserve,kv_count,cpu,d.cpu_partial_reserve,uint64_t(d.cpu_partial!=nullptr),
            uint64_t(d.slots.retained_requested)|uint64_t(d.slots.segmented)<<1|uint64_t(d.slots.retained_disabled)<<2};
        std::copy_n(words,16,out); return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}

int sd_expert_slots_retain_prepare(void* handle,const uint64_t* layers,uint64_t count,
                                   uint64_t capacity,uint64_t margin,int* retained) {
    try {
        auto& d=device(handle);
        // (at most a layer each of the model's layers and its MTP layer)
        const size_t most=with_qwen_model(d.qwen_model,[](auto m) { return size_t(decltype(m)::layers)+1; });
        if (!retained || (count && !layers) || count>most || capacity>262144)
            throw std::runtime_error("invalid retained expert cache growth");
        *retained=0; d.slots.retained_oom=false;
        if (d.slots.growth) throw std::runtime_error("retained expert growth already active");
        d.slots.restore_cap_live=false;
        if (!d.slots.retained_requested || !d.slots.base) return 0;
        ++d.slots.retained_stats[0];
        if (!d.slots.segmented || d.slots.retained_disabled) { ++d.slots.retained_stats[2]; if (!d.slots.retained_why) d.slots.retained_why=1; return 0; }
        for (const auto& item : d.resident) if (item.second->hybrid && item.second->layer_prefill) {
            ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=3; return 0;
        }
        expert_cache_quiesce(d);
        const size_t fixed=d.used-expert_cache_physical(d);
        const size_t fixed_reserve=d.retained_reserve-expert_cache_pool_reserve(d);
        size_t delta=0,reserve_delta=0,peak=checked_sum({uint64_t(fixed),uint64_t(fixed_reserve)});
        std::map<void*,std::pair<size_t,bool>> scratch_sizes;
        std::set<uint64_t> visited;
        for (size_t i=0;i<size_t(count);++i) {
            if (!visited.insert(layers[i]).second) throw std::runtime_error("duplicate retained K/V layer");
            auto found=d.decoder.find(size_t(layers[i]));
            if (found==d.decoder.end() || decoder_linear(d,size_t(layers[i])) || found->second.parts!=1)
                throw std::runtime_error("invalid retained K/V layer");
            const auto& plan=found->second;
            if (capacity<=plan.context) continue;
            const size_t pool=size_t(capacity)/4+1;
            size_t added=0,removed=0,added_reserve=0,removed_reserve=0;
            if (!d.host_states.count(plan.states[0])) {
                const size_t bytes=checked_product({capacity,4,uint64_t(d.kv_row)});
                added=checked_sum({uint64_t(bytes),allocation_tail});
                removed=checked_sum({uint64_t(d.allocations.at(plan.states[0])),allocation_tail});
                added_reserve+=expert_cache_allocation_reserve;
                removed_reserve+=retained_kv_charged(d,plan.states[0]) ? expert_cache_allocation_reserve : 0;
            }
            const size_t index_bytes=checked_product({uint64_t(checked_sum({uint64_t(checked_product({uint64_t(pool),128})),qsa_history*128})),4});
            const size_t old_index=d.allocations.at(plan.states[1]);
            if (old_index<index_bytes) {
                added=checked_sum({uint64_t(added),uint64_t(index_bytes),allocation_tail});
                removed=checked_sum({uint64_t(removed),uint64_t(old_index),allocation_tail});
                added_reserve+=expert_cache_allocation_reserve;
                removed_reserve+=retained_kv_charged(d,plan.states[1]) ? expert_cache_allocation_reserve : 0;
            }
            if (plan.states[2]) {
                auto inserted=scratch_sizes.emplace(plan.states[2],std::make_pair(d.allocations.at(plan.states[2]),retained_kv_charged(d,plan.states[2])));
                size_t& old=inserted.first->second.first;
                const size_t bytes=checked_product({256,uint64_t(pool),4});
                if (old<bytes) {
                    added=checked_sum({uint64_t(added),uint64_t(bytes),allocation_tail});
                    removed=checked_sum({uint64_t(removed),uint64_t(old),allocation_tail}); old=bytes;
                    added_reserve+=expert_cache_allocation_reserve;
                    removed_reserve+=inserted.first->second.second ? expert_cache_allocation_reserve : 0;
                    inserted.first->second.second=true;
                }
            }
            peak=std::max(peak,checked_sum({uint64_t(fixed),uint64_t(delta),uint64_t(added),
                                         uint64_t(fixed_reserve),uint64_t(reserve_delta),uint64_t(added_reserve)}));
            if (removed>added || removed_reserve>added_reserve) throw std::runtime_error("invalid retained K/V allocation delta");
            delta=checked_sum({uint64_t(delta),uint64_t(added-removed)});
            reserve_delta=checked_sum({uint64_t(reserve_delta),uint64_t(added_reserve-removed_reserve)});
        }
        auto growth=std::make_unique<ExpertCacheGrowth>();
        growth->expected_fixed=checked_sum({uint64_t(fixed),uint64_t(delta)});
        growth->expected_reserve=checked_sum({uint64_t(fixed_reserve),uint64_t(reserve_delta)});
        const size_t reserved=checked_sum({uint64_t(growth->expected_fixed),uint64_t(growth->expected_reserve),margin,32768});
        ExpertCacheFootprint footprint;
        try { footprint=expert_cache_fit(d,65536-d.slots.stage,d.slots.stage,d.slots.bytes,d.budget>reserved ? d.budget-reserved : 0); }
        catch (const ExpertCacheOOM&) { ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=4; return 0; }
        d.slots.restore_cap=footprint.cache; d.slots.restore_cap_live=true;
        growth->arena=footprint.cache*d.slots.bytes;
        auto layout=expert_cache_layout(d,growth->arena);
        if (layout.scratch!=d.slots.soa_scratch) { ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=5; return 0; }
        try { (void)expert_cache_padding(layout); }
        catch (const ExpertCacheOOM&) { ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=6; return 0; }
        growth->stride=layout.stride; growth->counts=layout.counts;
        std::vector<RetainedExpert> candidates;
        for (auto& item : d.resident) if (item.second->hybrid) {
            auto& plan=*item.second;
            for (size_t expert=0;expert<plan.experts;++expert) if (plan.usage[expert]>0) {
                if (!std::isfinite(plan.usage[expert])) throw std::runtime_error("non-finite expert cache score");
                uint8_t* original=nullptr;
                if (plan.slot_of[expert]>=0) {
                    const size_t slot=size_t(plan.slot_of[expert]);
                    if (d.slots.owner.at(slot)!=std::make_pair(&plan,int32_t(expert)))
                        throw std::runtime_error("invalid original expert cache owner");
                    original=expert_slot_pointer(d,slot);
                    if (plan.weights[expert*3].data!=original) throw std::runtime_error("invalid original expert cache pointer");
                }
                candidates.push_back({&plan,expert,original,false});
            }
        }
        std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b) {
            const double x=a.plan->usage[a.expert],y=b.plan->usage[b.expert];
            return x!=y ? x>y : a.plan!=b.plan ? a.plan<b.plan : a.expert<b.expert;
        });
        std::vector<size_t> filled(layout.counts.size(),0),intersection(layout.counts.size(),0);
        for (const auto& entry : candidates) {
            const size_t group=entry.plan->slot_group;
            if (filled.at(group)==layout.counts[group]) continue;
            ++filled[group]; growth->target.push_back(entry); intersection[group]+=entry.original!=nullptr;
        }
        const size_t permanent=checked_sum({uint64_t(peak),uint64_t(d.slots.stage_bytes),uint64_t(d.slots.scratch_bytes),
                                           uint64_t(d.slots.base_reserve),uint64_t(d.slots.scratch_reserve)});
        if (permanent>d.budget) { ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=7; return 0; }
        const size_t available=d.budget-permanent;
        std::vector<size_t> during=layout.counts;
        // Empty final slots go first. If more physical room is required, each
        // next removal buys the most bytes, stopping as soon as the peak fits.
        for (bool occupied : {false,true}) {
            while (expert_cache_counts_cost(layout.stride,during)>available) {
                size_t chosen=SIZE_MAX,best=0;
                for (size_t g=0;g<during.size();++g) {
                    if (!during[g] || (!occupied && during[g]<=intersection[g])) continue;
                    const size_t step=expert_cache_chunk_slots(layout.stride[g]);
                    const size_t gain=layout.stride[g]+((during[g]-1)%step==0 ? allocation_tail+expert_cache_allocation_reserve : 0);
                    if (gain>best) { chosen=g; best=gain; }
                }
                if (chosen==SIZE_MAX) break;
                --during[chosen];
            }
        }
        if (expert_cache_counts_cost(layout.stride,during)>available) { ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=8; return 0; }
        if (!expert_cache_trim_during(d,*growth,peak,during)) { ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=9; return 0; }
        std::vector<size_t> kept(during.size(),0);
        std::set<std::pair<ResidentMoe*,size_t>> keep;
        for (auto& entry : growth->target) if (entry.original) {
            const size_t g=entry.plan->slot_group;
            entry.temporary=kept[g]>=during[g];
            if (!entry.temporary) { ++kept[g]; keep.emplace(entry.plan,entry.expert); }
        }
        kv_clear_graphs(d);
        d.prestage.plan=nullptr; d.prestage.experts.clear();
        d.slots.growth=std::move(growth);
        for (auto& item : d.resident) if (item.second->hybrid) {
            auto& plan=*item.second;
            for (size_t expert=0;expert<plan.experts;++expert) if (plan.slot_of[expert]>=0 && !keep.count({&plan,expert})) {
                set_expert(d,plan,expert,nullptr,d.stream); plan.slot_of[expert]=-1;
            }
        }
        check(hipStreamSynchronize(d.stream));
        for (const auto& entry : d.slots.growth->target) if (entry.temporary) {
            ++d.slots.retained_stats[8]; d.slots.retained_stats[15]+=expert_slot_bytes(*entry.plan);
        }
        const size_t padding=d.slots.padding_bytes;
        expert_cache_free(d,d.slots.padding,d.slots.padding_bytes,d.slots.padding_reserve); d.slots.retained_stats[11]+=padding;
        expert_cache_account(d);
        try { expert_cache_resize(d,layout.stride,during); }
        catch (const ExpertCacheOOM&) {
            ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=10; return 0;
        }
        *retained=1;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}

int sd_expert_slots_retain_finish(void* handle,int* retained) {
    try {
        auto& d=device(handle);
        if (!retained || !d.slots.growth || !d.slots.segmented) throw std::runtime_error("no retained expert growth to finish");
        *retained=0;
        expert_cache_quiesce(d);
        auto& growth=*d.slots.growth;
        if (d.used-expert_cache_physical(d)!=growth.expected_fixed) throw std::runtime_error("retained K/V allocation accounting changed");
        if (d.retained_reserve-expert_cache_pool_reserve(d)!=growth.expected_reserve) throw std::runtime_error("retained K/V reserve accounting changed");
        try {
            expert_cache_resize(d,growth.stride,growth.counts);
            const size_t wanted=checked_sum({uint64_t(growth.arena),uint64_t(d.slots.stage*d.slots.bytes)});
            const size_t physical=expert_cache_physical(d);
            if (physical>wanted) throw std::runtime_error("retained expert cache exceeds legacy arena");
            const size_t padding=wanted-physical;
            if (padding) { d.slots.padding=expert_cache_allocate(d,padding,d.slots.padding_reserve); d.slots.padding_bytes=padding;  vram_tag(d.slots.padding,"expert slots: padding"); }
            expert_cache_account(d);
        } catch (const ExpertCacheOOM&) {
            ++d.slots.retained_stats[2]; d.slots.retained_disabled=true; d.slots.retained_why=11; return 0;
        }
        std::vector<std::vector<size_t>> vacant(growth.counts.size());
        for (size_t slot=0;slot<d.slots.cache;++slot) if (!d.slots.owner[slot].first) vacant[d.slots.group[slot]].push_back(slot);
        std::vector<size_t> used(vacant.size(),0);
        std::vector<std::pair<const RetainedExpert*,size_t>> loaded;
        loaded.reserve(growth.target.size());
        for (const auto& entry : growth.target) {
            if (entry.plan->slot_of[entry.expert]>=0) continue;
            const size_t group=entry.plan->slot_group;
            if (used[group]>=vacant[group].size()) throw std::runtime_error("missing retained expert destination");
            const size_t slot=vacant[group][used[group]++];
            uint8_t* base=expert_slot_pointer(d,slot);
            copy_expert(d,*entry.plan,entry.expert,base,d.copy_stream);
            const size_t metric=entry.temporary ? 9 : 6;
            ++d.slots.retained_stats[metric]; d.slots.retained_stats[metric+1]+=expert_slot_bytes(*entry.plan);
            for (size_t role=0;role<2;++role) d.slots.retained_stats[12]+=slot_soa_layout(d,*entry.plan,base,role)!=0;
            loaded.emplace_back(&entry,slot);
        }
        check(hipStreamSynchronize(d.copy_stream));
        for (const auto& item : loaded) {
            const auto& entry=*item.first; const size_t slot=item.second;
            set_expert(d,*entry.plan,entry.expert,expert_slot_pointer(d,slot),d.stream);
            entry.plan->slot_of[entry.expert]=int32_t(slot); d.slots.owner[slot]={entry.plan,int32_t(entry.expert)};
        }
        // Repair all host matrix mirrors as well as the device table, including
        // in-place residents that originally arrived through hybrid_settle.
        for (const auto& entry : growth.target) {
            if (entry.plan->slot_of[entry.expert]<0) throw std::runtime_error("unpublished retained target expert");
            uint8_t* base=expert_slot_pointer(d,size_t(entry.plan->slot_of[entry.expert]));
            set_expert(d,*entry.plan,entry.expert,base,d.stream);
            if (entry.original==base && !entry.temporary && !entry.moved) ++d.slots.retained_stats[3];
        }
        check(hipStreamSynchronize(d.stream));
        // At this quiescent boundary the published pool is exactly the legacy
        // target, not merely a pool containing every requested target identity.
        std::set<std::pair<ResidentMoe*,size_t>> expected,actual;
        for (const auto& entry : growth.target)
            if (!expected.emplace(entry.plan,entry.expert).second) throw std::runtime_error("duplicate retained target identity");
        if (d.slots.owner.size()!=d.slots.cache || d.slots.pointers.size()!=d.slots.cache || d.slots.group.size()!=d.slots.cache)
            throw std::runtime_error("retained slot catalogue size mismatch");
        for (size_t slot=0;slot<d.slots.cache;++slot) {
            const auto owner=d.slots.owner[slot];
            if (!owner.first) continue;
            const size_t expert=size_t(owner.second);
            if (owner.second<0 || expert>=owner.first->experts || owner.first->slot_of[expert]!=int32_t(slot)
                || d.slots.group[slot]!=owner.first->slot_group || !actual.emplace(owner.first,expert).second)
                throw std::runtime_error("retained owner/slot identity mismatch");
            const uint8_t* base=expert_slot_pointer(d,slot);
            size_t offset=0;
            for (size_t role=0;role<3;++role) {
                const auto& matrix=owner.first->weights[expert*3+role];
                if (matrix.data!=base+offset || matrix.layout!=slot_soa_layout(d,*owner.first,base,role))
                    throw std::runtime_error("retained expert matrix identity mismatch");
                offset+=owner.first->host_bytes[role];
            }
        }
        if (actual!=expected) throw std::runtime_error("retained resident set differs from legacy target");
        for (const auto& item : d.resident) if (item.second->hybrid) {
            auto* plan=item.second.get();
            for (size_t expert=0;expert<plan->experts;++expert) {
                const int32_t slot=plan->slot_of[expert];
                if (slot < -1 || (slot>=0 && (size_t(slot)>=d.slots.cache || d.slots.owner[size_t(slot)]!=std::make_pair(plan,int32_t(expert)))))
                    throw std::runtime_error("retained slot/owner reverse identity mismatch");
            }
        }
        ++d.slots.retained_stats[1]; d.hybrid_tokens=0; d.slots.growth.reset(); d.slots.restore_cap_live=false;
        *retained=1;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}

// A long prompt's layer-order pass borrows `bytes` of the expert pool's VRAM (its banks, rows and wider workspaces) where the pool is held in
// chunks (STRAYDOG_KV_CACHE_RETAIN, on by default): whole chunks go, the last of a group first, and the experts that score highest stay,
// moved within the device out of the chunks that go. sd_expert_slots_lend_back gives the pool its size again, the slots it gained empty for
// the reply's re-pick. Where the whole pool was let go instead, every expert was copied again after the pass while the reply began (an RTX
// 5070 Ti at VRAM auto, Qwen4-35B-A3B: some 3,500 experts, 7.4 GB; replies of 212-314 tokens 102-123 tok/s after it, 150-160 after a short
// prompt). *lent 0: the pool is not held in chunks, or a pass holds a bank already: the caller lets it all go, as before.
int sd_expert_slots_lend(void* handle,uint64_t bytes,uint64_t* kept,int* lent) {
    try {
        auto& d=device(handle);
        if (!kept || !lent) throw std::runtime_error("invalid expert pool lend output");
        *kept=0; *lent=0;
        if (d.slots.lent) throw std::runtime_error("the expert pool is lent already");
        if (!d.slots.retained_requested || !d.slots.segmented || d.slots.retained_disabled || d.slots.growth || d.slots.chunks.empty()) return 0;
        for (const auto& item : d.resident) if (item.second->hybrid && item.second->layer_prefill) return 0;
        expert_cache_quiesce(d);
        // (the layout the chunks hold now: a K/V growth may have changed it since the start's)
        std::vector<size_t> stride, counts;
        for (const auto& chunk : d.slots.chunks) {
            if (chunk.group>=stride.size()) { stride.resize(size_t(chunk.group)+1,0); counts.resize(size_t(chunk.group)+1,0); }
            if (stride[chunk.group] && stride[chunk.group]!=chunk.stride) throw std::runtime_error("an expert cache group of two strides");
            stride[chunk.group]=chunk.stride; counts[chunk.group]+=chunk.count;
        }
        // (a group with no chunk: no slots, at a stride that divides nothing by zero)
        for (size_t& each : stride) if (!each) each=1;
        auto saved=std::make_unique<ExpertCacheLend>();
        saved->arena=d.slots.arena; saved->stride=stride; saved->counts=counts;
        // (whole chunks only: a group's last chunk cut short would be allocated anew before its old one went;
        // prefer non-drafter groups with >1 chunk so small single-layer groups and the drafter stay intact)
        std::vector<uint8_t> is_drafter(counts.size(),0);
        for (const auto& item : d.resident) if (item.second->hybrid && item.second->drafter && item.second->slot_group<is_drafter.size())
            is_drafter[item.second->slot_group]=1;
        std::vector<size_t> during=counts;
        size_t freed=checked_sum({uint64_t(d.slots.padding_bytes),uint64_t(d.slots.padding_reserve)});
        const size_t full=expert_cache_counts_cost(stride,counts);
        while (freed+full-expert_cache_counts_cost(stride,during)<bytes) {
            size_t chosen=SIZE_MAX,best=0;
            int best_tier=-1;
            for (size_t g=0;g<during.size();++g) {
                if (!during[g]) continue;
                const size_t step=expert_cache_chunk_slots(stride[g]);
                const size_t last=during[g]-(during[g]-1)/step*step;
                const size_t gain=last*stride[g];
                const int tier=(during[g]>step ? 2 : 0)+(is_drafter[g] ? 0 : 1);
                if (tier>best_tier || (tier==best_tier && gain>best)) { chosen=g; best=gain; best_tier=tier; }
            }
            if (chosen==SIZE_MAX) break;
            const size_t step=expert_cache_chunk_slots(stride[chosen]);
            during[chosen]-=during[chosen]-(during[chosen]-1)/step*step;
        }
        // (the experts that stay: the highest scores of each group, as many as its slots that stay)
        struct Held { ResidentMoe* plan; size_t expert; double score; };
        std::vector<Held> held;
        for (auto& item : d.resident) if (item.second->hybrid) {
            auto& plan=*item.second;
            for (size_t expert=0;expert<plan.experts;++expert) if (plan.slot_of[expert]>=0) {
                if (!std::isfinite(plan.usage[expert])) throw std::runtime_error("non-finite expert cache score");
                held.push_back({&plan,expert,plan.usage[expert]});
            }
        }
        std::sort(held.begin(),held.end(),[](const Held& a,const Held& b) {
            return a.score!=b.score ? a.score>b.score : a.plan!=b.plan ? a.plan<b.plan : a.expert<b.expert;
        });
        std::vector<size_t> staying(during.size(),0);
        kv_clear_graphs(d);
        d.prestage.plan=nullptr; d.prestage.experts.clear();
        size_t stays=0;
        for (const auto& entry : held) {
            const size_t group=entry.plan->slot_group;
            if (group<during.size() && staying[group]<during[group]) { ++staying[group]; ++stays; continue; }
            set_expert(d,*entry.plan,entry.expert,nullptr,d.stream); entry.plan->slot_of[entry.expert]=-1;
        }
        check(hipStreamSynchronize(d.stream));
        const size_t padding=d.slots.padding_bytes;
        expert_cache_free(d,d.slots.padding,d.slots.padding_bytes,d.slots.padding_reserve); d.slots.retained_stats[11]+=padding;
        expert_cache_account(d);
        expert_cache_resize(d,stride,during);
        d.slots.lent=std::move(saved);
        *kept=stays; *lent=1;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}

// The pool lent by sd_expert_slots_lend at its size again, after the pass: the chunks it gave allocated anew, empty, the experts it kept where
// they are. *back 0: the device had no room for them (the pool stays as it is, smaller, and the caller gives it back whole).
int sd_expert_slots_lend_back(void* handle,int* back) {
    try {
        auto& d=device(handle);
        if (!back) throw std::runtime_error("invalid expert pool lend output");
        *back=0;
        if (!d.slots.lent) throw std::runtime_error("the expert pool is not lent");
        expert_cache_quiesce(d);
        const auto saved=std::move(d.slots.lent);
        try {
            expert_cache_resize(d,saved->stride,saved->counts);
            const size_t wanted=checked_sum({uint64_t(saved->arena),uint64_t(d.slots.stage*d.slots.bytes)});
            const size_t physical=expert_cache_physical(d);
            if (physical>wanted) throw std::runtime_error("lent expert cache exceeds its arena");
            if (wanted>physical) { d.slots.padding=expert_cache_allocate(d,wanted-physical,d.slots.padding_reserve); d.slots.padding_bytes=wanted-physical;  vram_tag(d.slots.padding,"expert slots: padding"); }
            expert_cache_account(d);
        } catch (const ExpertCacheOOM&) { ++d.slots.retained_stats[2]; kv_clear_graphs(d); return 0; }
        kv_clear_graphs(d);
        *back=1;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}

// The pool at `cache` slots of the largest size, for a budget raised between requests, its experts where they are: the chunks it gains
// are allocated and their slots left empty for the next re-pick. Where the pool was let go and placed again, every expert was copied anew
// and the request after waited for it (an RTX 5070 Ti PC after its first request, VRAM auto: 3,313 -> 3,585 slots, 525 ms). *grown below 1
// (the reason, below): the pool is not held in chunks, it would be smaller or laid out otherwise, or the device had no room; nothing changed,
// and the caller lets the pool go and places it again, as before.
int sd_expert_slots_grow(void* handle,uint64_t cache,int* grown) {
    try {
        auto& d=device(handle);
        if (!grown) throw std::runtime_error("invalid expert pool growth output");
        *grown=0;
        // (why it did not: -1 the pool is not held in chunks or their keeping was turned off, -2 a layer-order pass holds it, -3 the larger
        // pool lays out otherwise, -4 a group would be smaller, -5 no larger, -6 the device had no room)
        if (!d.slots.retained_requested || !d.slots.segmented || d.slots.retained_disabled || d.slots.chunks.empty()) { *grown=-1; return 0; }
        if (d.slots.growth || d.slots.lent) { *grown=-2; return 0; }
        for (const auto& item : d.resident) if (item.second->hybrid && item.second->layer_prefill) { *grown=-2; return 0; }
        auto layout=expert_cache_layout(d,size_t(cache)*d.slots.bytes,false);
        if (layout.scratch!=d.slots.soa_scratch) { *grown=-3; return 0; }
        std::vector<size_t> held(layout.counts.size(),0);
        for (const auto& chunk : d.slots.chunks) {
            if (chunk.group>=layout.counts.size() || layout.stride[chunk.group]!=chunk.stride) { *grown=-3; return 0; }
            held[chunk.group]+=chunk.count;
        }
        // (a group the larger layout would make smaller, as a pool made smaller where it is leaves one, whole chunks off the group whose
        // last chunk gave the most: it keeps what it holds, and the others grow by what the larger pool's cost leaves them, the group that
        // would grow most giving way first)
        std::vector<size_t> target=layout.counts;
        for (size_t g=0;g<held.size();++g) target[g]=std::max(target[g],held[g]);
        const size_t limit=expert_cache_counts_cost(layout.stride,layout.counts);
        while (expert_cache_counts_cost(layout.stride,target)>limit) {
            size_t chosen=SIZE_MAX,most=0;
            for (size_t g=0;g<target.size();++g)
                if (target[g]>held[g] && (target[g]-held[g])*layout.stride[g]>most) { chosen=g; most=(target[g]-held[g])*layout.stride[g]; }
            if (chosen==SIZE_MAX) { *grown=-4; return 0; }
            --target[chosen];
        }
        if (target==held) { *grown=-5; return 0; }
        layout.counts=target;
        expert_cache_quiesce(d);
        // (a growing group's last chunk cut short would be allocated anew beside the old one, and the raise has no room for both: an RTX
        // 5070 Ti PC at VRAM auto raised 0.5 GiB for 272 more slots and refused. It goes first: the group's lowest-scored experts are let go
        // for as many slots as it holds, the others in it move into the group's whole chunks (expert_cache_resize), and the growth then only
        // adds chunks. The slots let go are empty with the new ones, for the next re-pick.)
        std::vector<size_t> whole=held;
        for (size_t g=0;g<held.size();++g)
            if (layout.counts[g]>held[g]) whole[g]=held[g]/expert_cache_chunk_slots(layout.stride[g])*expert_cache_chunk_slots(layout.stride[g]);
        if (whole!=held) {
            struct Held { ResidentMoe* plan; size_t expert; double score; };
            std::vector<Held> residents;
            for (auto& item : d.resident) if (item.second->hybrid) {
                auto& plan=*item.second;
                for (size_t expert=0;expert<plan.experts;++expert) if (plan.slot_of[expert]>=0) {
                    if (!std::isfinite(plan.usage[expert])) throw std::runtime_error("non-finite expert cache score");
                    residents.push_back({&plan,expert,plan.usage[expert]});
                }
            }
            std::sort(residents.begin(),residents.end(),[](const Held& a,const Held& b) {
                return a.score!=b.score ? a.score>b.score : a.plan!=b.plan ? a.plan<b.plan : a.expert<b.expert;
            });
            kv_clear_graphs(d);
            d.prestage.plan=nullptr; d.prestage.experts.clear();
            std::vector<size_t> staying(whole.size(),0);
            for (const auto& entry : residents) {
                const size_t group=entry.plan->slot_group;
                if (group<whole.size() && staying[group]<whole[group]) { ++staying[group]; continue; }
                set_expert(d,*entry.plan,entry.expert,nullptr,d.stream); entry.plan->slot_of[entry.expert]=-1;
            }
            check(hipStreamSynchronize(d.stream));
        }
        const size_t padding=d.slots.padding_bytes;
        expert_cache_free(d,d.slots.padding,d.slots.padding_bytes,d.slots.padding_reserve); d.slots.retained_stats[11]+=padding;
        expert_cache_account(d);
        try {
            if (whole!=held) expert_cache_resize(d,layout.stride,whole);
            expert_cache_resize(d,layout.stride,layout.counts);
            const size_t wanted=checked_sum({uint64_t(layout.arena),uint64_t(d.slots.stage*d.slots.bytes)});
            const size_t physical=expert_cache_physical(d);
            if (wanted>physical) { d.slots.padding=expert_cache_allocate(d,wanted-physical,d.slots.padding_reserve); d.slots.padding_bytes=wanted-physical;  vram_tag(d.slots.padding,"expert slots: padding"); }
            expert_cache_account(d);
        } catch (const ExpertCacheOOM&) { ++d.slots.retained_stats[2]; kv_clear_graphs(d); *grown=-6; return 0; }
        kv_clear_graphs(d);
        *grown=1;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}

// The pool made smaller where it is for a budget lowered between requests to `budget`, as much as the plan of a pool placed again leaves
// free (the margin and its allowance, expert_cache_plan): whole chunks go, the group whose last chunk gives the most first, with the
// lowest-scored experts let go for their slots and the others moved into the chunks that stay. Where the pool was let go and placed again,
// every expert that stayed was copied anew and the request after waited for it (an RTX 5070 Ti PC at VRAM auto, 12.50 -> 12.25 GiB: 619
// ms, and the next request 593). *shrunk 1: the caller lowers the budget; below 1 (-1 not held in chunks, -2 a prompt pass or a growth
// holds it, -3 whole chunks would not free enough): nothing changed, and the caller lets the pool go as before.
int sd_expert_slots_shrink(void* handle,uint64_t budget,uint64_t margin,int* shrunk) {
    try {
        auto& d=device(handle);
        if (!shrunk) throw std::runtime_error("invalid expert pool shrink output");
        *shrunk=0;
        if (!d.slots.retained_requested || !d.slots.segmented || d.slots.retained_disabled || d.slots.chunks.empty()) { *shrunk=-1; return 0; }
        if (d.slots.growth || d.slots.lent) { *shrunk=-2; return 0; }
        for (const auto& item : d.resident) if (item.second->hybrid && item.second->layer_prefill) { *shrunk=-2; return 0; }
        // (what stays beside the pool, as expert_cache_plan counts it for a pool placed again)
        const size_t pool=expert_cache_physical(d),pool_reserve=expert_cache_pool_reserve(d);
        if (pool>d.used || pool_reserve>d.retained_reserve) throw std::runtime_error("invalid expert pool accounting");
        const size_t partial=d.cpu_partial ? 0 : (hybrid_partial_floats+hybrid_check_scratch_floats())*4;
        size_t fixed=checked_sum({uint64_t(d.used-pool),uint64_t(d.retained_reserve-pool_reserve),
                                  uint64_t(std::max(checked_sum({margin,32768}),uint64_t(partial)))});
        if (!d.cpu_partial) fixed=checked_sum({uint64_t(fixed),uint64_t(expert_cache_allocation_reserve)});
        if (fixed>=budget) { *shrunk=-3; return 0; }
        const size_t available=size_t(budget)-fixed;
        // (the pool but its chunks and padding: the stage and the scratch, which stay)
        size_t chunked=0,chunked_reserve=0;
        for (const auto& chunk : d.slots.chunks) { chunked+=chunk.bytes; chunked_reserve+=chunk.reserve; }
        const size_t other=pool-d.slots.padding_bytes-chunked,other_reserve=pool_reserve-d.slots.padding_reserve-chunked_reserve;
        std::vector<size_t> stride,counts;
        for (const auto& chunk : d.slots.chunks) {
            if (chunk.group>=stride.size()) { stride.resize(size_t(chunk.group)+1,0); counts.resize(size_t(chunk.group)+1,0); }
            if (stride[chunk.group] && stride[chunk.group]!=chunk.stride) throw std::runtime_error("an expert cache group of two strides");
            stride[chunk.group]=chunk.stride; counts[chunk.group]+=chunk.count;
        }
        for (size_t& each : stride) if (!each) each=1;
        const auto cost=[&](const std::vector<size_t>& during) {
            size_t chunks=0;
            for (size_t g=0;g<during.size();++g) { const size_t step=expert_cache_chunk_slots(stride[g]); chunks+=(during[g]+step-1)/step; }
            return checked_sum({uint64_t(other),uint64_t(other_reserve),uint64_t(expert_cache_counts_cost(stride,during)),
                                uint64_t(checked_product({uint64_t(chunks),uint64_t(expert_cache_allocation_reserve)}))});
        };
        // (whole chunks only: a group's last chunk cut short would be allocated anew before its old one went;
        // prefer non-drafter groups with >1 chunk before shrinking the drafter or emptying a 1-chunk group)
        std::vector<uint8_t> is_drafter(counts.size(),0);
        for (const auto& item : d.resident) if (item.second->hybrid && item.second->drafter && item.second->slot_group<is_drafter.size())
            is_drafter[item.second->slot_group]=1;
        std::vector<size_t> during=counts;
        while (cost(during)>available) {
            size_t chosen=SIZE_MAX,best=0;
            int best_tier=-1;
            for (size_t g=0;g<during.size();++g) {
                if (!during[g]) continue;
                const size_t step=expert_cache_chunk_slots(stride[g]);
                const size_t gain=(during[g]-(during[g]-1)/step*step)*stride[g];
                const int tier=(during[g]>step ? 2 : 0)+(is_drafter[g] ? 0 : 1);
                if (tier>best_tier || (tier==best_tier && gain>best)) { chosen=g; best=gain; best_tier=tier; }
            }
            if (chosen==SIZE_MAX) { *shrunk=-3; return 0; }
            const size_t step=expert_cache_chunk_slots(stride[chosen]);
            during[chosen]=(during[chosen]-1)/step*step;
        }
        expert_cache_quiesce(d);
        if (during!=counts) {
            // (the experts that stay: the highest scores of each group, as many as its slots that stay)
            struct Held { ResidentMoe* plan; size_t expert; double score; };
            std::vector<Held> held;
            for (auto& item : d.resident) if (item.second->hybrid) {
                auto& plan=*item.second;
                for (size_t expert=0;expert<plan.experts;++expert) if (plan.slot_of[expert]>=0) {
                    if (!std::isfinite(plan.usage[expert])) throw std::runtime_error("non-finite expert cache score");
                    held.push_back({&plan,expert,plan.usage[expert]});
                }
            }
            std::sort(held.begin(),held.end(),[](const Held& a,const Held& b) {
                return a.score!=b.score ? a.score>b.score : a.plan!=b.plan ? a.plan<b.plan : a.expert<b.expert;
            });
            kv_clear_graphs(d);
            d.prestage.plan=nullptr; d.prestage.experts.clear();
            std::vector<size_t> staying(during.size(),0);
            for (const auto& entry : held) {
                const size_t group=entry.plan->slot_group;
                if (group<during.size() && staying[group]<during[group]) { ++staying[group]; continue; }
                set_expert(d,*entry.plan,entry.expert,nullptr,d.stream); entry.plan->slot_of[entry.expert]=-1;
            }
            check(hipStreamSynchronize(d.stream));
        }
        const size_t padding=d.slots.padding_bytes;
        expert_cache_free(d,d.slots.padding,d.slots.padding_bytes,d.slots.padding_reserve); d.slots.retained_stats[11]+=padding;
        expert_cache_account(d);
        if (during!=counts) expert_cache_resize(d,stride,during);
        expert_cache_account(d);
        kv_clear_graphs(d);
        *shrunk=1;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}

// Why a K/V growth last placed the expert pool again, or why its chunks stopped being kept (0: they are kept): 1 not held in chunks,
// 3 a layer-order pass held it, 4 no footprint fits, 5 the scratch would move, 6 no padding fits, 7 what stays exceeds the budget,
// 8 the growth's peak does not fit, 9 nothing could be trimmed for the peak, 10 the pool's resize had no room, 11 the finish had no room,
// 12 the K/V had no VRAM, 13 the pool could not be made in chunks at its start, 14 nor where it was placed again.
int sd_expert_slots_retain_why(void* handle,int* why) {
    try {
        if (!why) throw std::runtime_error("invalid retained expert pool reason output");
        *why=device(handle).slots.retained_why;
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}
int sd_expert_slots_retain_oom(void* handle) {
    try { return int(device(handle).slots.retained_oom); }
    catch (const std::exception& error) { last_error=error.what(); return -1; }
}
int sd_expert_slots_retain_stats(void* handle,uint64_t* out,uint64_t count) {
    try {
        if (!out || count!=16) throw std::runtime_error("invalid retained expert cache counters");
        const auto& d=device(handle); std::copy_n(d.slots.retained_stats,16,out); return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}
int sd_expert_slots_residency(void* handle,uint64_t* out,uint64_t capacity,uint64_t* rows) {
    try {
        auto& d=device(handle);
        if (!rows) throw std::runtime_error("invalid expert cache residency output");
        expert_cache_quiesce(d);
        size_t count=0;
        for (const auto& owner : d.slots.owner) count+=owner.first!=nullptr;
        *rows=count;
        if (!out) return 0;
        if (capacity<count) throw std::runtime_error("expert cache residency output too small");
        std::map<ResidentMoe*,size_t> layers;
        for (const auto& item : d.decoder) if (item.second.moe) {
            auto found=d.resident.find(item.second.moe);
            if (found!=d.resident.end()) {
                auto inserted=layers.emplace(found->second.get(),item.first);
                if (!inserted.second && inserted.first->second!=item.first) throw std::runtime_error("ambiguous expert cache layer");
            }
        }
        size_t row=0;
        std::vector<uint8_t> bytes;
        for (size_t slot=0;slot<d.slots.owner.size();++slot) {
            const auto owner=d.slots.owner[slot];
            if (!owner.first) continue;
            auto layer=layers.find(owner.first);
            if (layer==layers.end()) throw std::runtime_error("expert cache owner has no decoder layer");
            const size_t expert=size_t(owner.second),size=expert_slot_bytes(*owner.first);
            if (owner.first->slot_of[expert]!=int32_t(slot)) throw std::runtime_error("expert residency slot mismatch");
            const uint8_t* base=expert_slot_pointer(d,slot);
            bytes.resize(size); check(hipMemcpy(bytes.data(),base,size,hipMemcpyDeviceToHost));
            uint64_t hash=0xcbf29ce484222325ULL;
            for (uint8_t byte : bytes) { hash^=byte; hash*=0x100000001b3ULL; }
            uint64_t layout=0;
            for (size_t role=0;role<3;++role) layout|=uint64_t(slot_soa_layout(d,*owner.first,base,role))<<role;
            const uint64_t values[8]={uint64_t(layer->second),uint64_t(expert),uint64_t(d.slots.group[slot]),uint64_t(slot),
                                      uint64_t(reinterpret_cast<uintptr_t>(base)),uint64_t(size),layout,hash};
            std::copy_n(values,8,out+row*8); ++row;
        }
        return 0;
    } catch (const std::exception& error) { last_error=error.what(); return -1; }
}
// Speed first: a route whose expert the CPU would run, of a router weight below `floor`, is left out of its token (its weight
// taken as 0); 0 leaves none out. The GPU's routes are kept whatever their weight: they cost no read from host memory.
int sd_hybrid_route_floor(void* handle, float floor) {
    try {
        if (!(floor >= 0.0f && floor < 1.0f)) throw std::runtime_error("invalid Straydog route floor");
        device(handle).route_floor = floor;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_hybrid_prompt_share(void* handle, int on) {
    try { device(handle).prompt_cpu = on != 0; return 0; } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_hybrid_supported(void* handle) {
    try { const Device& d=device(handle); return int(d.expert_prefill && d.half_gemm); }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_attach_cpu(void* handle,void* engine) {
    try { device(handle).cpu=engine; return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// max_swaps==0 refreshes the whole cache and waits for it.
// Finish background swap copies, which read the mapped banks: call before unmapping them.
int sd_hybrid_drain(void* handle) {
    try {
        auto& d=device(handle);
        if (d.copier) d.copier->wait();
        if (d.copy_stream) check(hipStreamSynchronize(d.copy_stream));
        return 0;
    }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_rebalance(void* handle,uint64_t max_swaps) {
    try {
        auto& d=device(handle);
        hybrid_rebalance(d,size_t(max_swaps),max_swaps==0);
        if (!max_swaps) d.hybrid_tokens=0;   // decode swaps count tokens from here
        return 0;
    }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_timing(void* handle,uint64_t* wait_ns,uint64_t* cpu_ns,uint64_t* swapped,uint64_t* assisted) {
    try {
        if (!wait_ns || !cpu_ns || !swapped || !assisted) throw std::runtime_error("invalid hybrid timers");
        auto& d=device(handle); *wait_ns=d.hybrid_wait_ns; *cpu_ns=d.hybrid_cpu_ns; *swapped=d.swapped_experts;
        *assisted=d.assisted_experts; return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The GPU's side of the hybrid layers (hybrid_clock), in ns: its layer work from the CPU result's arrival to the export,
// over every layer (the span's first has no start: the timed layers' mean stands for it), and its resident experts.
int sd_hybrid_gpu_timing(void* handle,uint64_t* layer_ns,uint64_t* experts_ns) {
    try {
        if (!layer_ns || !experts_ns) throw std::runtime_error("invalid hybrid timers");
        auto& d=device(handle);
        uint64_t clock[4];
        download(d,clock,hybrid_clock(d),sizeof(clock));
#if defined(__HIPCC__)
        int rate=0;
        check(hipDeviceGetAttribute(&rate,hipDeviceAttributeWallClockRate,d.ordinal));
        const double ns=rate>0 ? 1e6/rate : 0;
#else
        const double ns=1;   // %globaltimer counts nanoseconds
#endif
        *layer_ns=d.hybrid_timed_layers ? uint64_t(double(clock[2])*ns*double(d.hybrid_layers)/double(d.hybrid_timed_layers)) : 0;
        *experts_ns=uint64_t(double(clock[3])*ns);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_prompt_cpu(void* handle,uint64_t* routes) {
    try {
        if (!routes) throw std::runtime_error("invalid hybrid counters");
        *routes=device(handle).prompt_cpu_routes;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_counts(void* handle,uint64_t* gpu,uint64_t* cpu,uint64_t* streamed,uint64_t* cached) {
    try {
        if (!gpu || !cpu || !streamed || !cached) throw std::runtime_error("invalid hybrid counters");
        auto& d=device(handle);
        size_t occupied=0;
        for (const auto& owner : d.slots.owner) occupied+=owner.first!=nullptr;
        *gpu=d.gpu_experts; *cpu=d.cpu_experts; *streamed=d.streamed_experts; *cached=occupied;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// A partially resident layer's plan: the decode and verification rows routed to each of its experts since the last clear, to the device (the expert
// held a slot) and to the host. `out` (room for `room` values) takes the device's counts, then the host's. The experts counted: 0 for a plan of
// another kind; `clear` zeroes the counts after they are read.
int sd_hybrid_routes(void* handle,void* plan,uint32_t* out,uint64_t room,int clear) {
    try {
        auto& d=device(handle);
        const auto found=d.resident.find(plan);
        if (found==d.resident.end()) throw std::runtime_error("invalid hybrid plan");
        ResidentMoe& moe=*found->second;
        if (!moe.hybrid) return 0;
        if (!out || room<2*moe.experts) throw std::runtime_error("invalid hybrid route counts");
        std::copy(moe.routed_gpu.begin(),moe.routed_gpu.end(),out);
        std::copy(moe.routed_host.begin(),moe.routed_host.end(),out+moe.experts);
        if (clear) {
            std::fill(moe.routed_gpu.begin(),moe.routed_gpu.end(),0u);
            std::fill(moe.routed_host.begin(),moe.routed_host.end(),0u);
        }
        return int(moe.experts);
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Where a partially resident layer's experts are now, for the dashboard: 1 for one in a slot, 2 for one on its way into one, 0 for one on the host
// alone, into `out` (room for `room` values). The experts written; 0 for a plan of another kind. The host's table is read, never the GPU
// (sd_expert_slots_residency waits for the device and reads every slot).
int sd_hybrid_places(void* handle,void* plan,uint8_t* out,uint64_t room) {
    try {
        auto& d=device(handle);
        const auto found=d.resident.find(plan);
        if (found==d.resident.end()) throw std::runtime_error("invalid hybrid plan");
        const ResidentMoe& moe=*found->second;
        if (!moe.hybrid) return 0;
        if (!out || room<moe.experts || moe.slot_of.size()<moe.experts) throw std::runtime_error("invalid hybrid places");
        for (size_t expert=0;expert<moe.experts;++expert) out[expert]=moe.slot_of[expert]>=0 ? 1 : moe.slot_of[expert]==-2 ? 2 : 0;
        return int(moe.experts);
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The scores a partially resident layer's experts are ranked by (hybrid_rebalance), set from `rates`, the routes a token to each expert: what the moving
// average of the routes (hybrid_observe_token) comes to when they keep that rate. A warm start sets them before the first request, so that the slots fill
// with the experts an earlier run used most rather than with what the start-up's own passes left.
int sd_hybrid_seed(void* handle,void* plan,const double* rates,uint64_t experts) {
    try {
        auto& d=device(handle);
        const auto found=d.resident.find(plan);
        if (found==d.resident.end() || !found->second->hybrid || !rates || experts!=found->second->experts)
            throw std::runtime_error("invalid hybrid scores");
        for (size_t expert=0;expert<size_t(experts);++expert)
            if (!(rates[expert]>=0)) throw std::runtime_error("invalid hybrid scores");
        for (size_t expert=0;expert<size_t(experts);++expert) {
            const double score=rates[expert]/(1-hybrid_token_decay);
            found->second->usage[expert]=score;
            found->second->usage_fast[expert]=score;
            found->second->usage_slow[expert]=0.0;
        }
        found->second->usage_slow_weight=0.0;
        found->second->usage_in_prompt=false;
        found->second->usage_prompt_tokens=0.0;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// One bounded refresh of the expert slots by those scores that never waits for its copies (sd_hybrid_rebalance with max_swaps > 0): `*pending` is the
// swaps still on their way after it (0: the slots hold what the scores want), and the pool's size and occupation are `*slots` and `*held`.
int sd_hybrid_refresh(void* handle,uint64_t max_swaps,uint64_t* pending,uint64_t* slots,uint64_t* held) {
    try {
        if (!max_swaps || !pending || !slots || !held) throw std::runtime_error("invalid hybrid refresh");
        auto& d=device(handle);
        hybrid_rebalance(d,size_t(max_swaps),false);
        size_t occupied=0;
        for (const auto& owner : d.slots.owner) occupied+=owner.first!=nullptr;
        *pending=d.slots.pending.size()-d.slots.pending_settled; *slots=d.slots.cache; *held=occupied;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_cache_bytes(void* handle,uint64_t* bytes) {
    try {
        if (!bytes) throw std::runtime_error("invalid hybrid cache bytes");
        auto& d=device(handle);
        *bytes=d.slots.base ? d.slots.arena : 0;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The pool's size and occupation, as sd_hybrid_refresh reports them.
int sd_hybrid_slots(void* handle,uint64_t* slots,uint64_t* held) {
    try {
        if (!slots || !held) throw std::runtime_error("invalid hybrid slots");
        auto& d=device(handle);
        size_t occupied=0;
        for (const auto& owner : d.slots.owner) occupied+=owner.first!=nullptr;
        *slots=d.slots.cache; *held=occupied;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
extern "C++" {
// The most absent routes a layer's GPU takes that the engine tries (sd_hybrid_assist_level). CUDA copies them to VRAM's staging slots
// first (hybrid_stage_assist): two a layer, where four saved the CPU 1.3 ms a token and cost 1.7 of waiting on an RTX 5070 Ti. HIP
// reads them in place: four, on an R9700.
#if defined(__HIPCC__)
constexpr uint32_t hybrid_assist_cap=4;
#else
constexpr uint32_t hybrid_assist_cap=8;   // CUDA: the distinct missed experts of a layer's pass the GPU stages (hybrid_tick_plan); the level is that many
#endif
// A layer's assist level and the banks it reads in place are baked into its captured graphs (hybrid_assist is passed to the layer's
// kernels by value, in decode's graphs and in verification's alike): a change of level, or of the plans whose banks are mapped, drops
// every hybrid layer graph, whose replay would keep the old, and the next pass captures them again. Graphs of other tags hold no level.
void hybrid_drop_graphs(Device& d) {
    check(hipStreamSynchronize(d.stream));
    for (auto graph=d.graphs.begin();graph!=d.graphs.end();) {
        if (graph->first.compare(0,7,"hybrid-")==0) {
            check(hipGraphExecDestroy(graph->second.executable));
            check(hipGraphDestroy(graph->second.graph));
            graph=d.graphs.erase(graph);
        } else ++graph;
    }
}
void hybrid_set_assist(Device& d,uint32_t level) {
    if (level==d.assist) return;
    hybrid_drop_graphs(d);
    d.assist=level;
}
} // extern "C++"
uint32_t sd_hybrid_assist_cap(void) { return hybrid_assist_cap; }
// Let the GPU read the first `assist` absent routes of a layer straight from
// page-locked host banks while the CPU evaluates the rest. Returns plans mapped.
// It may be called again as more banks are page-locked (the engine locks them behind "ready", a layer at a time): a plan already mapped
// stays so (its banks stay locked until the device ends), those now locked are mapped, and the layers' graphs are captured anew if
// any were, since a graph captured before holds the plan's banks as they were.
int sd_hybrid_assist(void* handle,uint32_t assist,uint64_t* mapped) {
    try {
        if (!mapped || assist>10) throw std::runtime_error("invalid hybrid assist");
        auto& d=device(handle);
        *mapped=0;
        bool changed=false;
        for (auto& item : d.resident) {
            ResidentMoe& plan=*item.second;
            if (!plan.hybrid) continue;
            if (plan.mapped[0]) { ++*mapped; continue; }
            void* views[3]{};
            bool ok=true;
            for (size_t role=0;role<3 && ok;++role) {
                if (plan.host_copy && plan.host_base[role]) {
                    // A copy's bank lies inside its allocation: the runtime maps the allocation, not an address in it, and the bank's view is at the same offset.
                    ok=hipHostGetDevicePointer(&views[role],const_cast<uint8_t*>(plan.host_base[role]),0)==hipSuccess;
                    if (ok) views[role]=static_cast<uint8_t*>(views[role])+(plan.host[role]-plan.host_base[role]);
                } else ok=hipHostGetDevicePointer(&views[role],const_cast<uint8_t*>(plan.host[role]),0)==hipSuccess;
            }
            (void)hipGetLastError();   // clear the failed lookup
            for (size_t role=0;role<3;++role) plan.mapped[role]=ok ? static_cast<const uint8_t*>(views[role]) : nullptr;
            *mapped+=ok;
            changed|=ok;
        }
        if (changed) hybrid_drop_graphs(d);
        d.hint_experts=*mapped==0;
#if defined(__HIPCC__)
        hybrid_set_assist(d,assist);
#else
        // CUDA: an assisted expert read over PCIe by the zero-copy GEMV outlasts the CPU experts on the
        // measured RTX 5070 Ti, so each layer waits for it: a kernel copies it to a staging slot first
        // (hybrid_stage_assist).
        hybrid_set_assist(d,std::min(assist,hybrid_assist_cap));
#endif
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The GPU stops reading a layer's page-locked banks in place: the plan whose gate bank is at `gate` has its banks as it had them before
// sd_hybrid_assist mapped them, so the slots' copies and the CPU's experts read them as they read any layer's that is not locked. The copies
// of the banks' experts that were in flight are waited for, and so are the layers' graphs that hold the view (they are dropped, and the next
// pass captures them again). `found` is 1 where this device holds the plan. The caller unregisters the banks after: the engine gives
// locked layers back when a K/V growth finds no memory (Model::give_back).
int sd_hybrid_unmap(void* handle,const void* gate,uint64_t* found) {
    try {
        if (!gate || !found) throw std::runtime_error("invalid hybrid unmap");
        auto& d=device(handle);
        *found=0;
        for (auto& item : d.resident) {
            ResidentMoe& plan=*item.second;
            if (!plan.hybrid || plan.host[0]!=gate) continue;
            *found=1;
            if (!plan.mapped[0]) break;
            if (d.copier) d.copier->wait();
            if (d.copy_stream) check(hipStreamSynchronize(d.copy_stream));
            hybrid_drop_graphs(d);   // (it waits for the stream: no kernel is still reading the banks)
            for (size_t role=0;role<3;++role) plan.mapped[role]=nullptr;
            break;
        }
        bool any=false;
        for (const auto& item : d.resident) any|=item.second->hybrid && item.second->mapped[0];
        d.hint_experts=!any;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Wait until no CPU expert reads a layer's banks (d.bank_readers 0), giving up after 5 s: by the clock, for a sleep of 1 ms is 15.5 on Windows
// (its timer's tick, where nothing asked for a finer one), and 5000 of them were 78 s there.
static void bank_readers_gone(Device& d) {
    const auto began = std::chrono::steady_clock::now();
    while (d.bank_readers.load() != 0) {
        if (std::chrono::steady_clock::now() - began > std::chrono::seconds(5)) throw std::runtime_error("the CPU's experts are still reading the layer's banks");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
// The plan whose host banks begin at `from` (its gate bank's address) reads the same banks from `host` (gate, up and down) from now on: the engine
// holds page-locked copies of the banks where the GPU cannot page-lock the model's read-only mapping (`copy` 1, with `base`: the start of the allocation
// each bank lies in, which the assist maps), and points the plan back at the mapping before it frees them (`copy` 0, `base` not read). Nothing may read the old memory when this returns: the swap copies in flight (the device's thread and the copy
// stream) and the kernels that read the banks in place or hold the view in a captured graph (the device) are waited for, and so are the CPU's workers
// (BankReading; they run inside the engine's calls on this thread, so a count above zero is a fault, and the plan is left as it was). The plan's view
// for the GPU's assist is dropped: sd_hybrid_assist maps the new memory. `found` is 1 where this device holds the plan.
int sd_hybrid_repoint(void* handle,const void* from,const uint8_t* const* host,const uint8_t* const* base,int copy,uint64_t* found) {
    try {
        if (!from || !host || !host[0] || !host[1] || !host[2] || !found) throw std::runtime_error("invalid hybrid repoint");
        if (copy && (!base || !base[0] || !base[1] || !base[2])) throw std::runtime_error("invalid hybrid repoint: a copy's allocations");
        auto& d=device(handle);
        *found=0;
        ResidentMoe* target=nullptr;
        for (auto& item : d.resident)
            if (item.second->hybrid && item.second->host[0]==from) { target=item.second.get(); break; }
        if (!target) return 0;
        *found=1;
        if (d.copier) d.copier->wait();
        if (d.copy_stream) check(hipStreamSynchronize(d.copy_stream));
        hybrid_drop_graphs(d);   // (it waits for the stream: no kernel is still reading the banks)
        check(hipDeviceSynchronize());
        bank_readers_gone(d);
        for (size_t role=0;role<3;++role) {
            target->mapped[role]=nullptr; target->host[role]=host[role]; target->host_base[role]=copy ? base[role] : nullptr;
        }
        target->host_copy=copy!=0;
        target->prefetched.clear();
        bool any=false;
        for (const auto& item : d.resident) any|=item.second->hybrid && item.second->mapped[0];
        d.hint_experts=!any;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The pinned tier of the layer whose gate bank is at `from` (sd_hybrid_repoint's key): `experts` addresses per role (null: the expert's bank),
// or none (`gate` null) to clear it. Every reader of the layer's host bytes is waited for first, as a repoint waits.
int sd_hybrid_tier(void* handle,const void* from,uint64_t experts,const uint8_t* const* gate,const uint8_t* const* up,const uint8_t* const* down,
                   uint64_t* found) {
    try {
        if (!from || !found || (gate && (!up || !down))) throw std::runtime_error("invalid hybrid tier");
        auto& d=device(handle);
        *found=0;
        ResidentMoe* target=nullptr;
        for (auto& item : d.resident)
            if (item.second->hybrid && item.second->host[0]==from) { target=item.second.get(); break; }
        if (!target) return 0;
        if (gate && experts!=target->experts) throw std::runtime_error("invalid hybrid tier: its experts");
        *found=1;
        if (d.copier) d.copier->wait();
        if (d.copy_stream) check(hipStreamSynchronize(d.copy_stream));
        check(hipDeviceSynchronize());
        bank_readers_gone(d);
        const uint8_t* const* roles[3]={gate,up,down};
        for (size_t role=0;role<3;++role) {
            if (gate) target->tier[role].assign(roles[role],roles[role]+experts);
            else target->tier[role].clear();
        }
        target->prefetched.clear();
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The assist level alone, once sd_hybrid_assist has mapped the banks (mapping them again is the dear part of that call). A level past
// the cap is refused.
int sd_hybrid_assist_level(void* handle,uint32_t assist) {
    try {
        if (assist>hybrid_assist_cap) throw std::runtime_error("invalid hybrid assist level");
        hybrid_set_assist(device(handle),assist);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_interleave(void* handle,int on) {
    try {
        if (on!=0 && on!=1) throw std::runtime_error("invalid hybrid interleave");
        device(handle).hybrid_interleave=on==1;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Page-lock an already mapped read-only range so expert copies use direct DMA.
int sd_host_register(void* pointer,uint64_t bytes) {
    try {
        if (!pointer || !bytes) throw std::runtime_error("invalid host registration");
        hipError_t state=hipHostRegister(pointer,size_t(bytes),hipHostRegisterPortable|hipHostRegisterReadOnly|hipHostRegisterMapped);
        // A device that cannot register memory read-only (CUDA's cudaDevAttrHostRegisterReadOnlySupported 0: two RTX 3090s on Windows
        // 10 refused a loader's slot so, and the start failed) takes it without the flag: a writable range such as that slot registers
        // so, and a read-only mapping then fails as it would have, which its caller goes on without (the layer is not page-locked).
        if (state==hipErrorNotSupported) {
            (void)hipGetLastError();
            state=hipHostRegister(pointer,size_t(bytes),hipHostRegisterPortable|hipHostRegisterMapped);
        }
        check(state);
        std::lock_guard<std::mutex> lock(registered_mutex);
        registered[reinterpret_cast<uintptr_t>(pointer)]={size_t(bytes),false};
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// sd_host_register from a thread that is not the device's own (the engine's locking behind "ready"): the thread's current device is set to
// `ordinal` first, so that no context opens on another device. Page locks are portable: every device sees them.
int sd_host_register_on(int ordinal,void* pointer,uint64_t bytes) {
    try {
        check(hipSetDevice(ordinal));
        return sd_host_register(pointer,bytes);
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// `bytes` of page-locked host memory that every device sees (portable) and can read in place (mapped): the engine's copies of the expert banks where
// the GPU cannot register the model's read-only mapping (sd_hybrid_repoint). Allocated under the context of device `ordinal`, from any thread.
int sd_host_alloc_on(int ordinal,uint64_t bytes,void** pointer) {
    try {
        if (!pointer || !bytes || bytes>std::numeric_limits<size_t>::max()) throw std::runtime_error("invalid host allocation");
        *pointer=nullptr;
        check(hipSetDevice(ordinal));
        void* value=nullptr;
#if !defined(__HIPCC__)
        value=::operator new(size_t(bytes),std::align_val_t(4096),std::nothrow);
        if (value) {
            // Record ownership while the pointer is private, before registering its writable pages.
            try {
                std::lock_guard<std::mutex> lock(registered_host_allocations_mutex);
                registered_host_allocations.insert(value);
            } catch (const std::bad_alloc&) {
                ::operator delete(value,std::align_val_t(4096));
                value=nullptr;
            } catch (...) {
                ::operator delete(value,std::align_val_t(4096));
                throw;
            }
        }
        if (value) {
            const cudaError_t state=cudaHostRegister(value,size_t(bytes),cudaHostRegisterPortable|cudaHostRegisterMapped);
            if (state==cudaSuccess) {
                *pointer=value;
                return 0;
            }
            (void)cudaGetLastError();
            {
                std::lock_guard<std::mutex> lock(registered_host_allocations_mutex);
                registered_host_allocations.erase(value);
            }
            ::operator delete(value,std::align_val_t(4096));
            value=nullptr;
        }
#endif
        check(hipHostMalloc(&value,size_t(bytes),hipHostMallocPortable|hipHostMallocMapped));
        *pointer=value;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Give back memory sd_host_alloc_on returned, once nothing reads it.
int sd_host_free(int ordinal,void* pointer) {
    try {
        if (!pointer) throw std::runtime_error("invalid host free");
        check(hipSetDevice(ordinal));
#if !defined(__HIPCC__)
        bool registered=false;
        {
            std::lock_guard<std::mutex> lock(registered_host_allocations_mutex);
            registered=registered_host_allocations.find(pointer)!=registered_host_allocations.end();
        }
        if (registered) {
            check(cudaHostUnregister(pointer));
            {
                std::lock_guard<std::mutex> lock(registered_host_allocations_mutex);
                registered_host_allocations.erase(pointer);
            }
            ::operator delete(pointer,std::align_val_t(4096));
            return 0;
        }
#endif
        check(hipHostFree(pointer));
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Page-lock host memory that devices may also write (downloads into it).
int sd_host_pin(void* pointer,uint64_t bytes) {
    try {
        if (!pointer || !bytes) throw std::runtime_error("invalid host registration");
        check(hipHostRegister(pointer,size_t(bytes),hipHostRegisterPortable));
        std::lock_guard<std::mutex> lock(registered_mutex);
        registered[reinterpret_cast<uintptr_t>(pointer)]={size_t(bytes),true};
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_host_unregister(void* pointer) {
    try {
        check(hipHostUnregister(pointer));
        std::lock_guard<std::mutex> lock(registered_mutex);
        registered.erase(reinterpret_cast<uintptr_t>(pointer));
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Tests: `rows` x `cols` of `weights` (format `kind`) expanded to FP16 into `output` as a GEMM's weights are, through the generic
// expand_matrix (`generic`) or the way a GEMM takes them; waited for.
int sd_test_expand(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, void* output, int generic) {
    try {
        auto& d = device(handle);
        if (!weights || !output || !rows || !cols) throw std::runtime_error("invalid expansion test");
        const Matrix matrix{static_cast<const uint8_t*>(weights), matrix_row_bytes(kind, size_t(cols)), size_t(rows), size_t(cols), 0, 0, 0, kind};
        if (kind == 12 && q4k_is_soa_range(d, matrix.data, size_t(rows), size_t(cols))) {
            launch_expand_q4k_soa(matrix, static_cast<float*>(output), d.stream, true);
        } else if (kind == 8 && q8_is_soa_range(d, matrix.data, size_t(rows), size_t(cols))) {
            launch_expand_q8_soa(matrix, static_cast<float*>(output), d.stream, true);
        } else if (kquant_k16_kind(kind) && kquant_k16_is_soa_range(d, kind, matrix.data, size_t(rows), size_t(cols))) {
            launch_expand_kquant_k16_soa(matrix, static_cast<float*>(output), d.stream, true);
        } else if (q4k_ptr_in_soa(d, matrix.data)) {
            throw std::runtime_error("Q4_K SoA matrix cannot fall back to row-major test expand");
        } else if (q8_ptr_in_soa(d, matrix.data)) {
            throw std::runtime_error("Q8_0 SoA matrix cannot fall back to row-major test expand");
        } else if (dense_ptr_in_any_k16_soa(d, matrix.data)) {
            throw std::runtime_error("Marlin-K16 SoA matrix cannot fall back to row-major test expand");
        } else {
            expand_with(matrix, static_cast<float*>(output), d.stream, true, generic == 0);
        }
        check(hipStreamSynchronize(d.stream));
        if (kind == 30 && generic == 0 && d.muse_q8_soa) {
            d.f16_promoted.insert(static_cast<const uint8_t*>(output));
        }
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Tests / Phase 2: in-place Marlin-K16 16-row SoA repack of an uploaded K-quant matrix (12/13/14).
// Returns 1 if repacked (or already repacked), 0 if ineligible/skipped, -1 on error.
int sd_test_repack_kquant_k16(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols) {
    try {
        auto& d = device(handle);
        if (!weights || !rows || !cols) throw std::runtime_error("invalid Marlin-K16 repack test");
        const bool ok = kquant_k16_repack_dense(d, static_cast<const uint8_t*>(weights), kind, size_t(rows), size_t(cols));
        if (ok) check(hipStreamSynchronize(d.stream));
        return ok ? 1 : 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
// Development: the next `count` page-locked host allocations a request makes are refused (0: none; host_allocate).
int sd_test_refuse_host(uint64_t count) {
    refuse_host_allocations.store(count);
    return 0;
}
// Development (tests/stream_fault_gpu.rs): the `count`-th streamed chunk of a prompt batch's layers from now fails, once its GEMMs are queued and its
// experts' table entries point at its buffer (0: none). The answer is the count that was left of the one before (0: it fired, or none was asked).
int sd_test_fail_streamed(uint64_t count) {
    return int(std::min<uint64_t>(fail_streamed_chunk.exchange(count), 1 << 30));
}
// Development: the text a failed call with `code` carries when the runtime answers NULL (runtime_null != 0) or its own text; copied into
// `out` (NUL-terminated, cut to `capacity`); the length, or -1 for a bad buffer. Touches no device and no driver.
int sd_test_gpu_error_text(int code, int runtime_null, char* out, size_t capacity) {
    if (out == nullptr || capacity == 0) return -1;
    const hipError_t error = static_cast<hipError_t>(code);
    const std::string text(gpu_error_text_of(error, runtime_null != 0 ? nullptr : "the runtime's own words"));
    const size_t length = std::min(text.size(), capacity - 1);
    std::memcpy(out, text.data(), length);
    out[length] = '\0';
    return int(length);
}
int sd_test_hybrid_timeout(uint64_t count) {
    test_hybrid_timeouts.store(count);
    return 0;
}
int sd_hybrid_wait_check(void* handle) {
    try {
        auto& d = device(handle);
        if (d.exchange || !d.resident.empty() || !d.graphs.empty())
            throw std::runtime_error("the hybrid wait check needs a fresh device");
        create_expert_slots(d, 0, 2, 256, false);
        auto* counters = reinterpret_cast<volatile uint32_t*>(d.exchange + hybrid_sequence_slot);
        auto* gpu_counters = reinterpret_cast<volatile uint32_t*>(d.exchange_device + hybrid_sequence_slot);
        const int32_t needs_result = 1, no_result = 0;
        // (the CPU's result a layer is a row of the device's model's hidden values)
        const size_t hidden = with_qwen_model(d.qwen_model, [](auto m) { return size_t(decltype(m)::hidden); });
        auto launch_wait = [&](uint64_t timeout, bool cpu_result = true) {
            check(hipMemcpyAsync(hybrid_need(d), cpu_result ? &needs_result : &no_result, sizeof(needs_result), hipMemcpyHostToDevice, d.stream));
            with_qwen_model(d.qwen_model, [&](auto m) {
                using M = decltype(m);
                hybrid_await<M><<<1, 256, 0, d.stream>>>(gpu_counters, d.exchange_device, d.cpu_partial, timeout, hybrid_need(d), HYBRID_AWAITED(d),
                                                       d.flags + hybrid_await_device_failed);
#if defined(__HIPCC__)
                hybrid_tick<<<1, 1, 0, d.stream>>>(d.flags + 1, gpu_counters, hybrid_clock(d), false, hybrid_need(d), nullptr, nullptr, 0,
                                                 hybrid_plan_room(d) + hybrid_plan_histogram);
#else
                // No routes are needed for this handshake; the existing tick still advances the export counter.
                hybrid_tick<M><<<1, 256, 0, d.stream>>>(d.flags + 1, gpu_counters, hybrid_clock(d), false, hybrid_need(d), nullptr, nullptr, 0,
                                                      hybrid_plan_room(d) + hybrid_plan_histogram, false, nullptr, nullptr, nullptr, 0);
#endif
            });
            check(hipGetLastError());
        };
        auto awaited_count = [&]() -> uint32_t {
#if defined(__HIPCC__)
            return counters[hybrid_awaited_slot];
#else
            uint32_t count = 0;
            check(hipMemcpy(&count, hybrid_awaited(d), sizeof(count), hipMemcpyDeviceToHost));
            return count;
#endif
        };
        auto device_failed = [&]() -> uint32_t {
            uint32_t failed = 0;
            check(hipMemcpy(&failed, d.flags + hybrid_await_device_failed, sizeof(failed), hipMemcpyDeviceToHost));
            return failed;
        };
        if (device_failed()) throw std::runtime_error("the fresh hybrid device failure flag was not clear");
#if defined(__HIPCC__)
        constexpr uint32_t recovered_awaits = 3, completed_awaits = 4;
#else
        constexpr uint32_t recovered_awaits = 0, completed_awaits = 1;
#endif
        {
            HybridAwait await(d);
            await.launched = 2;
            d.hybrid_sequence = 1; // The host export count has not caught up to every issued wait.
            launch_wait(0);
            launch_wait(0);
            check(hipStreamSynchronize(d.stream));
            if (!device_failed() || !counters[hybrid_await_failed_slot])
                throw std::runtime_error("the expired hybrid wait did not latch both failure flags");
        }
        bool failed = false;
        try {
            // A new span clears the host flag, but must preserve and re-report the device failure.
            HybridAwait await(d);
            if (counters[hybrid_await_failed_slot] || !device_failed())
                throw std::runtime_error("the hybrid span did not preserve its device failure latch");
            await.launched = 1;
            await.publish();
            // Publication already satisfies the wait; even a no-CPU-result layer must re-report the device failure.
            launch_wait(d.await_timeout, false);
            check(hipStreamSynchronize(d.stream));
            if (!device_failed() || !counters[hybrid_await_failed_slot])
                throw std::runtime_error("the latched hybrid wait did not re-report its failure");
            await.check_failed();
        } catch (const HybridWaitTimeout&) {
            recover_hybrid_wait(handle);
            failed = last_error == "the GPU wait timed out; the interrupted pass was discarded";
        }
        if (!failed || d.hybrid_sequence != 3 || counters[0] != 3 ||
            counters[hybrid_published_slot] != recovered_awaits || awaited_count() != recovered_awaits || counters[hybrid_await_failed_slot] || device_failed())
            throw std::runtime_error("the expired hybrid wait was not recovered");
        {
            HybridAwait await(d);
            for (size_t i = 0; i < hidden; ++i) d.exchange[i] = 42.0f;
            await.launched = 1;
            await.publish();
            launch_wait(d.await_timeout);
            hybrid_wait_export(d, ++d.hybrid_sequence);
            check(hipStreamSynchronize(d.stream));
            await.check_failed();
        }
        std::vector<float> result(hidden);
        check(hipMemcpy(result.data(), d.cpu_partial, result.size() * sizeof(float), hipMemcpyDeviceToHost));
        if (d.hybrid_sequence != 4 || counters[0] != 4 ||
            counters[hybrid_published_slot] != completed_awaits || awaited_count() != completed_awaits || counters[hybrid_await_failed_slot] || device_failed() ||
            std::any_of(result.begin(), result.end(), [](float value) { return value != 42.0f; }))
            throw std::runtime_error("the hybrid wait after recovery failed");
        return 0;
    } catch (const std::exception& error) { last_error = error.what(); return -1; }
}
// Development (tests/router_gpu.rs): a partially resident layer's router on the given weights, once as the separate kernels run it and then as
// the one kernel (hybrid_router) runs it, `repeats` launches of a captured graph with the buffers cleared between them. `router` is `experts` rows of
// the device's model's hidden values and `gate` one row, of kind 30 (BF16) or 0 (F32); `input` is `rows` rows of hidden floats. Every result holds two
// copies, the separate kernels' and then the one kernel's: scores (rows x (experts + 1)), selected (rows x top_k), probabilities (rows x (top_k + 1))
// and exported (rows x hybrid_row_floats, as the host reads it). With `assist` more than 0 the layer's GPU assists that many absent routes (as
// sd_hybrid_assist_level does), where the export marks them. *fused is 0, and the second copy left alone, where the one kernel does not take these
// (HIP, other shapes).
extern "C++" {
template<class M>
static void hybrid_route_check(Device& d, const void* router, int router_kind, const void* gate, int gate_kind, uint64_t experts, uint64_t rows,
                               const float* input, uint32_t repeats, uint32_t assist, const float* router_bias, const uint8_t* active_mask, int* fused,
                               float* scores, int32_t* selected, float* probabilities, float* exported) {
    constexpr size_t W = M::hidden, K = M::top_k, routes = M::top_k + 1;
    // (4500 floats a route hold hybrid_scratch's layout a route: gate and up, product, output and probability)
    static_assert(3 * M::ffn + W + 2 <= 4500, "a route's router scratch outgrew its bound");
    if (!router || !gate || !input || !fused || !scores || !selected || !probabilities || !exported || experts < K || experts > M::experts ||
        !rows || rows > hybrid_rows || !repeats || (router_kind != 0 && router_kind != 30) || (gate_kind != 0 && gate_kind != 30))
        throw std::runtime_error("invalid hybrid router check");
    const size_t E = size_t(experts), R = size_t(rows), stride = W + 4;
    std::vector<void*> buffers;
    struct Release {
        std::vector<void*>& all; Device& device; float* exchange; uint32_t assist;
        ~Release() { device.exchange_device = exchange; device.assist = assist; for (void* pointer : all) cleanup(hipFree(pointer)); }
    } release{buffers, d, d.exchange_device, d.assist};
    const auto allocate = [&](size_t bytes) { void* pointer = nullptr; check(hipMalloc(&pointer, bytes)); buffers.push_back(pointer); return pointer; };
    const size_t router_row = W * (router_kind == 30 ? 2 : 4), gate_row = W * (gate_kind == 30 ? 2 : 4);
    void* device_router = allocate(E * router_row); upload(d, device_router, router, E * router_row);
    void* device_gate = allocate(gate_row); upload(d, device_gate, gate, gate_row);
    std::vector<float> rows_in(R * stride, 0.0f);
    for (size_t r = 0; r < R; ++r) std::copy(input + r * W, input + (r + 1) * W, rows_in.begin() + r * stride);
    auto* device_input = static_cast<float*>(allocate(rows_in.size() * 4)); upload(d, device_input, rows_in.data(), rows_in.size() * 4);
    ResidentMoe plan;
    plan.experts = E; plan.hybrid = true;
    if (router_bias) {
        auto* device_bias = static_cast<float*>(allocate(E * sizeof(float)));
        upload(d, device_bias, router_bias, E * sizeof(float));
        plan.router_bias = device_bias;
    }
    if (active_mask) {
        size_t active_n = 0;
        for (size_t e = 0; e < E; ++e) active_n += (active_mask[e] != 0);
        if (active_n < K) throw std::runtime_error("hybrid router check active mask keeps fewer experts than top_k");
        auto* device_mask = static_cast<uint8_t*>(allocate(E));
        upload(d, device_mask, active_mask, E);
        plan.active_mask_dev = device_mask;
    }
    if (assist) {   // (the banks the GPU reads in place: any address, a byte each)
        for (size_t role = 0; role < 3; ++role) { plan.mapped[role] = static_cast<const uint8_t*>(device_router); plan.host_bytes[role] = 1; }
        d.assist = assist;
    }
    plan.weights.assign((E + 1) * 3 + 2, Matrix{});
    plan.weights[(E + 1) * 3] = {static_cast<const uint8_t*>(device_router), router_row, E, W, 0, 0, 0, router_kind};
    plan.weights[(E + 1) * 3 + 1] = {static_cast<const uint8_t*>(device_gate), gate_row, 1, W, 0, 0, 0, gate_kind};
    // (every third expert is resident: any address stands for its data)
    std::vector<MoeGroup> groups(E + 1, MoeGroup{});
    for (size_t e = 0; e < E; e += 3) groups[e].weights[0].data = static_cast<const uint8_t*>(device_router);
    plan.table = allocate(groups.size() * sizeof(MoeGroup)); upload(d, plan.table, groups.data(), groups.size() * sizeof(MoeGroup));
    const size_t workspace_bytes = R * routes * 4500 * 4, exported_bytes = R * hybrid_row_floats * 4, output_bytes = R * (E + 1) * 4;
    plan.workspace = static_cast<float*>(allocate(workspace_bytes));
    auto* exchange = static_cast<float*>(allocate(exported_bytes));
    d.exchange_device = exchange;
    const HybridScratch s = hybrid_scratch<M>(plan, R);
    const auto clear = [&]() {
        check(hipMemsetAsync(plan.workspace, 0, workspace_bytes, d.stream));
        check(hipMemsetAsync(exchange, 0, exported_bytes, d.stream));
        check(hipMemsetAsync(d.output, 0, output_bytes, d.stream));
    };
    const auto collect = [&](size_t copy) {
        download(d, scores + copy * R * (E + 1), d.output, output_bytes);
        download(d, selected + copy * R * K, s.selected, R * K * 4);
        download(d, probabilities + copy * R * routes, s.probabilities, R * routes * 4);
        download(d, exported + copy * R * hybrid_row_floats, exchange, exported_bytes);
    };
    clear();
    hybrid_route_export_separate<M>(d, plan, device_input, R, stride);
    collect(0);
    *fused = 0;
#if !defined(__HIPCC__)
    clear();
    if (hybrid_router_launch<M>(d, plan, s, device_input, R, stride)) {   // (the shapes it takes: once as ever, then as the graph's replays)
        static std::atomic<size_t> variants{0};
        const size_t variant = ++variants;
        for (uint32_t launch = 0; launch < repeats; ++launch) {
            clear();
            run_graph(d, "hybrid-router-check", nullptr, 0, variant, [&]() { hybrid_router_launch<M>(d, plan, s, device_input, R, stride); });
        }
        collect(1);
        *fused = 1;
    }
#endif
}
} // extern "C++"
int sd_hybrid_route_check(void* handle, const void* router, int router_kind, const void* gate, int gate_kind, uint64_t experts, uint64_t rows,
                          const float* input, uint32_t repeats, uint32_t assist, int* fused, float* scores, int32_t* selected,
                          float* probabilities, float* exported) {
    try {
        auto& d = device(handle);
        with_qwen_model(d.qwen_model, [&](auto m) {
            hybrid_route_check<decltype(m)>(d, router, router_kind, gate, gate_kind, experts, rows, input, repeats, assist, nullptr, nullptr, fused,
                                            scores, selected, probabilities, exported);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_route_check_bias(void* handle, const void* router, int router_kind, const void* gate, int gate_kind, uint64_t experts, uint64_t rows,
                               const float* input, uint32_t repeats, uint32_t assist, const float* router_bias, int* fused, float* scores,
                               int32_t* selected, float* probabilities, float* exported) {
    try {
        auto& d = device(handle);
        with_qwen_model(d.qwen_model, [&](auto m) {
            hybrid_route_check<decltype(m)>(d, router, router_kind, gate, gate_kind, experts, rows, input, repeats, assist, router_bias, nullptr, fused,
                                            scores, selected, probabilities, exported);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_hybrid_route_check_mask(void* handle, const void* router, int router_kind, const void* gate, int gate_kind, uint64_t experts, uint64_t rows,
                               const float* input, uint32_t repeats, uint32_t assist, const float* router_bias, const uint8_t* active_mask,
                               int* fused, float* scores, int32_t* selected, float* probabilities, float* exported) {
    try {
        auto& d = device(handle);
        with_qwen_model(d.qwen_model, [&](auto m) {
            hybrid_route_check<decltype(m)>(d, router, router_kind, gate, gate_kind, experts, rows, input, repeats, assist, router_bias, active_mask,
                                            fused, scores, selected, probabilities, exported);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
