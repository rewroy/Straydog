#pragma once
// Launch a cached graph (graph_cache.hpp).
void graph_launch(Device& d, CachedGraph& g);
// Graphs own no model state: all referenced allocations are immutable weights or
// existing bounded workspaces. Eviction invalidates a graph before freeing data.
template<class Function>
void run_graph(Device& d, const char* tag, void* const* dependencies, size_t count,
                size_t variant, Function&& submit) {
    if (!d.graph_capture) { submit(); return; }
    std::string key(tag);
    key.append(reinterpret_cast<const char*>(&variant),sizeof(variant));
    key.append(reinterpret_cast<const char*>(&d.half_gemm),sizeof(d.half_gemm));
    key.append(reinterpret_cast<const char*>(&d.gemm_min_batch),sizeof(d.gemm_min_batch));
    key.append(reinterpret_cast<const char*>(dependencies),count*sizeof(void*));
    auto found=d.graphs.find(key);
    if (found!=d.graphs.end()) {
        graph_launch(d,found->second);
        ++d.graph_replays;
        return;
    }
    if (d.graphs.size()>=(d.pipelined ? 1024 : 512)) { submit(); return; }
    CachedGraph cached{};
    cached.dependencies.assign(dependencies,dependencies+count);
    bool capturing=false;
    try {
        check(hipStreamBeginCapture(d.stream,hipStreamCaptureModeThreadLocal)); capturing=true;
        submit();
        const auto ended=hipStreamEndCapture(d.stream,&cached.graph); capturing=false;
        check(ended);
        check(hipGraphInstantiate(&cached.executable,cached.graph,nullptr,nullptr,0));
        check(hipGraphLaunch(cached.executable,d.stream));
        d.graphs.emplace(std::move(key),std::move(cached));
    } catch (...) {
        if (capturing) {
            hipGraph_t unfinished=nullptr;
            const auto ended=hipStreamEndCapture(d.stream,&unfinished);
            if (unfinished) cleanup(hipGraphDestroy(unfinished));
            if (ended!=hipSuccess) std::fprintf(stderr,"Straydog graph capture cancelled\n");
        }
        if (cached.executable) cleanup(hipGraphExecDestroy(cached.executable));
        if (cached.graph) cleanup(hipGraphDestroy(cached.graph));
        throw;
    }
}

constexpr size_t max_e2_graphs = 64;

inline void clear_e2_graphs(Device& d) {
    if (d.e2_graphs.empty()) return;
    if (d.stream) check(hipStreamSynchronize(d.stream));
    for (auto& entry : d.e2_graphs) {
        if (entry.second.executable) cleanup(hipGraphExecDestroy(entry.second.executable));
        if (entry.second.graph) cleanup(hipGraphDestroy(entry.second.graph));
    }
    d.e2_graphs.clear();
    d.e2_graph_lru.clear();
    d.e2_graph_lru_pos.clear();
}

// Bounded LRU graph cache dedicated to E2 meta-driven continuous batching (`max_e2_graphs = 64` per GPU).
// Synchronizes `d.stream` strictly BEFORE `hipGraphExecDestroy` on LRU eviction so an in-flight graph
// is never destroyed while executing.
template<class Function>
void run_graph_e2_lru(Device& d, const char* tag, void* const* dependencies, size_t count,
                      size_t variant, Function&& submit) {
    if (!d.graph_capture) { submit(); return; }
    std::string key(tag);
    key.append(reinterpret_cast<const char*>(&variant), sizeof(variant));
    key.append(reinterpret_cast<const char*>(&d.half_gemm), sizeof(d.half_gemm));
    key.append(reinterpret_cast<const char*>(&d.gemm_min_batch), sizeof(d.gemm_min_batch));
    key.append(reinterpret_cast<const char*>(dependencies), count * sizeof(void*));
    auto found = d.e2_graphs.find(key);
    if (found != d.e2_graphs.end()) {
        auto pos_it = d.e2_graph_lru_pos.find(key);
        if (pos_it != d.e2_graph_lru_pos.end()) {
            d.e2_graph_lru.splice(d.e2_graph_lru.begin(), d.e2_graph_lru, pos_it->second);
        }
        graph_launch(d, found->second);
        ++d.graph_replays;
        return;
    }
    while (d.e2_graph_lru.size() >= max_e2_graphs) {
        const std::string victim = d.e2_graph_lru.back();
        d.e2_graph_lru.pop_back();
        d.e2_graph_lru_pos.erase(victim);
        auto vit = d.e2_graphs.find(victim);
        if (vit != d.e2_graphs.end()) {
            check(hipStreamSynchronize(d.stream));
            if (vit->second.executable) check(hipGraphExecDestroy(vit->second.executable));
            if (vit->second.graph) check(hipGraphDestroy(vit->second.graph));
            d.e2_graphs.erase(vit);
        }
    }
    CachedGraph cached{};
    cached.dependencies.assign(dependencies, dependencies + count);
    bool capturing = false;
    try {
        check(hipStreamBeginCapture(d.stream, hipStreamCaptureModeThreadLocal)); capturing = true;
        submit();
        const auto ended = hipStreamEndCapture(d.stream, &cached.graph); capturing = false;
        check(ended);
        check(hipGraphInstantiate(&cached.executable, cached.graph, nullptr, nullptr, 0));
        check(hipGraphLaunch(cached.executable, d.stream));
        d.e2_graph_lru.push_front(key);
        d.e2_graph_lru_pos[key] = d.e2_graph_lru.begin();
        d.e2_graphs.emplace(std::move(key), std::move(cached));
    } catch (...) {
        if (capturing) {
            hipGraph_t unfinished = nullptr;
            const auto ended = hipStreamEndCapture(d.stream, &unfinished);
            if (unfinished) cleanup(hipGraphDestroy(unfinished));
            if (ended != hipSuccess) std::fprintf(stderr, "Straydog E2 graph capture cancelled\n");
        }
        if (cached.executable) cleanup(hipGraphExecDestroy(cached.executable));
        if (cached.graph) cleanup(hipGraphDestroy(cached.graph));
        throw;
    }
}
