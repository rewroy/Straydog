// Prefill bank, layer-row, rows-overlap, RoPE, and prefill span C ABI (included by kernels.cpp inside extern "C").
extern "C++" {
// A token's hidden values on a device (its Qwen model's, Device::qwen_model), and the floats of its layer order's row: the four
// HyperConnection streams of them.
static size_t prefill_hidden(const Device& d) { return with_qwen_model(d.qwen_model, [](auto m) { return size_t(decltype(m)::hidden); }); }
static size_t prefill_row_floats(const Device& d) { return 4 * prefill_hidden(d); }
// The embeddings (`steps` rows of hidden values) tiled into each of a row's four streams.
template<class M>
__global__ void prefill_tile(const float* embeddings,size_t steps,float* hidden) {
    constexpr size_t H=M::hidden;
    const size_t index=size_t(blockIdx.x)*256+threadIdx.x;
    if (index>=steps*4*H) return;
    const size_t row=index/(4*H),column=index%(4*H)%H;
    hidden[index]=embeddings[row*H+column];
}
} // extern "C++"
int sd_prefill_bank_allocate(void* handle, uint64_t bytes, void** storage) {
    try {
        if (!storage || !bytes) throw std::runtime_error("invalid layer bank allocation");
        *storage = nullptr;
        auto& d = device(handle);
        const size_t available=budget_available(d);
        if (bytes > available || allocation_tail > available - bytes) return 1;
        const hipError_t status = hipMalloc(storage, size_t(bytes) + allocation_tail);
        if (status == hipErrorOutOfMemory) { (void)hipGetLastError(); *storage = nullptr; return 1; }
        check(status);
        try { d.allocations.emplace(*storage, size_t(bytes)); }
        catch (...) { cleanup(hipFree(*storage)); *storage = nullptr; throw; }
        d.used += size_t(bytes) + allocation_tail;
        check(hipMemsetAsync(static_cast<uint8_t*>(*storage) + bytes, 0, allocation_tail, d.stream));
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_bank(void* handle, uint64_t layer, void* storage, uint64_t bytes, int ahead) {
    try { load_prefill_bank(device(handle), size_t(layer), storage, size_t(bytes), nullptr, nullptr, ahead != 0); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_bank_from(void* handle, uint64_t layer, void* storage, uint64_t bytes,
                         const uint8_t* const* sources, const uint64_t* source_bytes, int ahead) {
    try {
        if (!sources || !source_bytes) throw std::runtime_error("missing copied layer bank sources");
        load_prefill_bank(device(handle), size_t(layer), storage, size_t(bytes), sources, source_bytes, ahead != 0);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_bank_commit(void* handle, uint64_t layer) {
    try { commit_prefill_bank(device(handle), size_t(layer)); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_bank_times(void* handle, uint64_t* out) {
    try {
        if (!out) throw std::runtime_error("missing bank load times");
        auto& d = device(handle);
        out[0] = d.bank_loads; out[1] = d.bank_load_ns; out[2] = d.bank_staging_wait_ns; out[3] = d.bank_gather_ns;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_bank_half_free(void* handle) {
    try {
        auto& d = device(handle);
        const int use = d.layer_bank_half < 0 ? 0 : 1 - d.layer_bank_half;
        if (!d.layer_bank_used[use] || !d.layer_bank_free[use]) return 1;
        const hipError_t state = hipEventQuery(d.layer_bank_free[use]);
        if (state == hipErrorNotReady) return 0;
        check(state);
        return 1;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_bank_ahead_ready(void* handle) {
    try { auto& d = device(handle); return !d.bank_loader || !d.bank_loader->busy() ? 1 : 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_bank_halves(void* handle, uint64_t layer, uint64_t bytes) {
    try { return prefill_bank_halves(device(handle), size_t(layer), size_t(bytes)) ? 1 : 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_phase_report(void* handle) {
    try { Device& d=device(handle); if (d.phase_on) phase_report_since(d); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_bank_clear(void* handle) {
    try { clear_prefill_bank(device(handle)); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_observe(void* handle, sd_prefill_observer observer, void* context) {
#if defined(STRAYDOG_PREFILL_OBSERVER)
    try {
        auto& d = device(handle);
        check(hipStreamSynchronize(d.stream));
        d.prefill_observer = observer;
        d.prefill_observer_context = observer ? context : nullptr;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
#else
    (void)handle; (void)context;
    if (!observer) return 0;
    last_error = "prefill observer is not included in this build";
    return -1;
#endif
}
int sd_prefill_rows(void* handle, uint64_t layer, const float* rows, uint64_t steps) {
    try {
        auto& d = device(handle);
        const auto found = d.decoder.find(size_t(layer));
        if (!rows || found == d.decoder.end() || !steps || steps > found->second.capacity)
            throw std::runtime_error("invalid prefill hidden rows");
        // (the stream is idle: the span before this one waited for its output. The last piece's copy lands under the next span)
        const size_t bytes = size_t(steps) * prefill_row_floats(d) * 4;
        const auto started = std::chrono::steady_clock::now();
        upload(d, found->second.workspace, rows, bytes);
        d.rows_up_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        d.rows_up_bytes += uint64_t(bytes);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Layer order's hidden rows held in VRAM for a pass (an allocation of sd_prefill_bank_allocate): rows [first, first + steps) of `storage`,
// 4 x hidden floats a row.
static float* held_layer_rows(Device& d, void* storage, uint64_t first, uint64_t steps) {
    auto found = d.allocations.find(storage);
    const size_t row = prefill_row_floats(d);
    if (!storage || found == d.allocations.end() || !steps || first + steps > found->second / (row * 4))
        throw std::runtime_error("invalid layer rows held in VRAM");
    return static_cast<float*>(storage) + size_t(first) * row;
}
// A pass's rows from the host into the rows held in VRAM (the embeddings, once a pass).
int sd_layer_rows_put(void* handle, void* storage, uint64_t first, const float* rows, uint64_t steps) {
    try {
        auto& d = device(handle);
        float* held = held_layer_rows(d, storage, first, steps);
        if (!rows) throw std::runtime_error("no layer rows to put");
        const size_t bytes = size_t(steps) * prefill_row_floats(d) * 4;
        const auto started = std::chrono::steady_clock::now();
        upload(d, held, rows, bytes);
        d.rows_up_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        d.rows_up_bytes += uint64_t(bytes);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The rows held in VRAM back to the host (the last layer's output, once a pass), after the work queued before them.
int sd_layer_rows_get(void* handle, void* storage, uint64_t first, float* rows, uint64_t steps) {
    try {
        auto& d = device(handle);
        const float* held = held_layer_rows(d, storage, first, steps);
        if (!rows) throw std::runtime_error("no place for the layer rows");
        // (the wait the download makes anyway, first: what is timed is the copy alone)
        check(hipStreamSynchronize(d.stream));
        const size_t bytes = size_t(steps) * prefill_row_floats(d) * 4;
        const auto started = std::chrono::steady_clock::now();
        download(d, rows, held, bytes);
        d.rows_down_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        d.rows_down_bytes += uint64_t(bytes);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// sd_prefill_rows from rows held in VRAM: a device copy into the layer's workspace.
static void prefill_rows_held(Device& d, uint64_t layer, void* storage, uint64_t first, uint64_t steps) {
    const auto found = d.decoder.find(size_t(layer));
    if (found == d.decoder.end() || !steps || steps > found->second.capacity)
        throw std::runtime_error("invalid prefill hidden rows");
    const float* held = held_layer_rows(d, storage, first, steps);
    check(hipMemcpyAsync(found->second.workspace, held, size_t(steps) * prefill_row_floats(d) * 4, hipMemcpyDeviceToDevice, d.stream));
}
int sd_prefill_rows_held(void* handle, uint64_t layer, void* storage, uint64_t first, uint64_t steps) {
    try {
        prefill_rows_held(device(handle), layer, storage, first, steps);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// sd_prefill_span of the rows a workspace holds, its output copied back into the rows held in VRAM: the same span, with its check of
// the values each span (as with an output to the host), and a device copy where the host's was.
// (deferred where the caller deferred the spans, sd_prefill_defer: their rows' check then waits for the pass's sd_prefill_settle, and the host
// does not wait for each span; else checked at its end, as the host's way is)
static void prefill_span_held(Device& d, uint64_t begin, uint64_t end, uint64_t position, uint64_t steps, void* storage, uint64_t first) {
    float* held = held_layer_rows(d, storage, first, steps);
    const auto found = d.decoder.find(size_t(begin));
    if (found == d.decoder.end()) throw std::runtime_error("prefill span has no compatible resident layer");
    with_qwen_model(d.qwen_model, [&](auto m) {
        prefill_span<decltype(m)>(d, size_t(begin), size_t(end), size_t(position), size_t(steps), nullptr, nullptr, 0, nullptr);
    });
    check(hipMemcpyAsync(held, found->second.workspace, size_t(steps) * prefill_row_floats(d) * 4, hipMemcpyDeviceToDevice, d.stream));
}
int sd_prefill_span_held(void* handle, uint64_t begin, uint64_t end, uint64_t position, uint64_t steps, void* storage, uint64_t first) {
    try {
        prefill_span_held(device(handle), begin, end, position, steps, storage, first);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Layer order's hidden rows kept on the host and moved beside the compute (RowsOverlap, core.hpp). The held path's work, on a ring of two
// chunk slots in VRAM that stands for the rows a pass would hold there. For the chunk c of a layer, slot s = c % 2:
//   up stream:     wait left[s] (the slot's rows of its last use have reached the host) and written[c] (the layer before has written this chunk's
//                  rows to the host) -> copy host rows c into slot s -> record uploaded[s]
//   device stream: wait uploaded[s] -> copy slot s into the layer's workspace -> (the layer's PLE) -> the span, its rows copied back into slot s,
//                  as sd_prefill_rows_held and sd_prefill_span_held do -> record computed[s]
//   down stream:   wait computed[s] -> copy slot s out to host rows c -> record left[s] and written[c]
// Every wait is an event recorded before the wait is queued (the calls come in that order from the caller), so a stream waits for exactly the
// work it depends on and nothing else.
static RowsOverlap& rows_overlap_active(Device& d) {
    if (!d.rows_overlap || !d.rows_overlap->active) throw std::runtime_error("no layer rows are moving beside the compute");
    return *d.rows_overlap;
}
// (a slot's rows are the device's layer order's rows, prefill_row_floats a row)
static float* rows_overlap_slot(const Device& d, RowsOverlap& o, size_t slot) {
    return static_cast<float*>(o.ring) + slot * o.slot_rows * prefill_row_floats(d);
}
// Adds the copies whose events are done to the device's time counters; the others are left for later. Never waits.
static void rows_overlap_reap(Device& d, RowsOverlap& o) {
    size_t kept = 0;
    for (size_t i = 0; i < o.timed.size(); ++i) {
        const RowsOverlap::Timed entry = o.timed[i];
        const hipError_t state = hipEventQuery(entry.last);
        if (state == hipErrorNotReady) { o.timed[kept++] = entry; continue; }
        float milliseconds = 0;
        if (state != hipSuccess || hipEventElapsedTime(&milliseconds, entry.first, entry.last) != hipSuccess) { (void)hipGetLastError(); milliseconds = 0; }
        const uint64_t nanoseconds = milliseconds > 0 ? uint64_t(double(milliseconds) * 1e6) : 0;
        (entry.kind == 0 ? d.rows_up_ns : entry.kind == 1 ? d.rows_down_ns : d.rows_overlap_stream_wait_ns) += nanoseconds;
        o.spare.push_back(entry);
    }
    o.timed.resize(kept);
}
// A new entry of the timed copies (kind: see RowsOverlap::Timed), its first event recorded on `stream`; rows_overlap_stop records its last, after the
// copy is queued. (No reaping between the two: the index holds.)
static size_t rows_overlap_start(RowsOverlap& o, hipStream_t stream, int kind) {
    RowsOverlap::Timed entry;
    if (!o.spare.empty()) { entry = o.spare.back(); o.spare.pop_back(); }
    entry.kind = kind;
    // (owned by the list before an event is made: a failing creation leaves none behind)
    o.timed.push_back(entry);
    const size_t at = o.timed.size() - 1;
    if (!o.timed[at].first) check(hipEventCreate(&o.timed[at].first));
    if (!o.timed[at].last) check(hipEventCreate(&o.timed[at].last));
    check(hipEventRecord(o.timed[at].first, stream));
    return at;
}
static void rows_overlap_stop(RowsOverlap& o, hipStream_t stream, size_t at) { check(hipEventRecord(o.timed[at].last, stream)); }
// The pass's rows (`host_rows` rows of 4 x hidden floats, prefill_row_floats) are page-locked here, until sd_rows_overlap_end, and `storage` (an allocation of
// sd_prefill_bank_allocate of `slots` slots of `slot_rows` rows, one or two) is the ring. 1 where the host rows could not be page-locked (nothing
// has changed; the error says why), -1 on an error.
// `lock`: page-lock the host rows here (sd_rows_overlap_begin); else they are locked already, left so by a pass before
// (sd_rows_overlap_end_kept, sd_rows_overlap_begin_locked), and stay so whatever this returns.
static int rows_overlap_open(void* handle, void* storage, uint64_t slot_rows, float* host, uint64_t host_rows, bool lock) {
    try {
        auto& d = device(handle);
        if (d.rows_overlap && d.rows_overlap->active) throw std::runtime_error("layer rows are already moving beside the compute");
        const auto ring = d.allocations.find(storage);
        const size_t row = prefill_row_floats(d);
        if (!storage || ring == d.allocations.end() || !slot_rows || !host || !host_rows || ring->second < size_t(slot_rows) * row * 4)
            throw std::runtime_error("invalid layer rows ring");
        const size_t slots = std::min<size_t>(2, ring->second / (size_t(slot_rows) * row * 4));
        const hipError_t locked = lock ? hipHostRegister(host, size_t(host_rows) * row * 4, hipHostRegisterPortable) : hipSuccess;
        if (locked != hipSuccess) {
            (void)hipGetLastError();
            last_error = std::string("the hidden rows could not be page-locked (") + gpu_error_text(locked) + ")";
            return 1;
        }
        try {
            if (!d.rows_overlap) d.rows_overlap = std::make_unique<RowsOverlap>();
            auto& o = *d.rows_overlap;
            // (streams of their own, that do not wait for the legacy default stream nor the device's: the copies run beside its work)
            if (!o.up) check(hipStreamCreateWithFlags(&o.up, hipStreamNonBlocking));
            if (!o.down) check(hipStreamCreateWithFlags(&o.down, hipStreamNonBlocking));
            for (size_t s = 0; s < 2; ++s)
                for (hipEvent_t* event : {&o.uploaded[s], &o.computed[s], &o.left[s]})
                    if (!*event) check(hipEventCreateWithFlags(event, hipEventDisableTiming));
            std::fill(o.valid.begin(), o.valid.end(), 0);
            o.state[0] = o.state[1] = RowsOverlap::slot_free;
            o.slot_used[0] = o.slot_used[1] = false;
            o.ring = storage; o.slot_rows = size_t(slot_rows); o.slots = slots;
            o.host = host; o.host_rows = size_t(host_rows);
            o.active = true;
        } catch (...) { if (lock) cleanup(hipHostUnregister(host)); throw; }
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_rows_overlap_begin(void* handle, void* storage, uint64_t slot_rows, float* host, uint64_t host_rows) {
    return rows_overlap_open(handle, storage, slot_rows, host, host_rows, true);
}
// sd_rows_overlap_begin over host rows page-locked already, by a pass before that left them so (sd_rows_overlap_end_kept): nothing is
// locked here, and the caller lets go of them (sd_host_unlock) when it frees them. On one R9700 a 32,768-token pass's rows (1.34 GB) took
// 268-277 ms to lock.
int sd_rows_overlap_begin_locked(void* handle, void* storage, uint64_t slot_rows, float* host, uint64_t host_rows) {
    return rows_overlap_open(handle, storage, slot_rows, host, host_rows, false);
}
// Chunk `chunk`'s `steps` rows from host row `row` up into its slot, queued on the up stream behind the copy out of the slot's last rows and
// the layer before's copy out of this chunk's rows.
int sd_rows_overlap_up(void* handle, uint64_t chunk, uint64_t row, uint64_t steps) {
    try {
        auto& d = device(handle);
        auto& o = rows_overlap_active(d);
        const size_t slot = size_t(chunk % 2);
        if (slot >= o.slots || !steps || steps > o.slot_rows || row + steps > o.host_rows || o.state[slot] != RowsOverlap::slot_free)
            throw std::runtime_error("invalid layer rows to bring up");
        if (o.timed.size() >= 64) rows_overlap_reap(d, o);
        if (o.slot_used[slot]) check(hipStreamWaitEvent(o.up, o.left[slot], 0));
        if (chunk < o.valid.size() && o.valid[chunk]) check(hipStreamWaitEvent(o.up, o.written[chunk], 0));
        const size_t floats = prefill_row_floats(d), bytes = size_t(steps) * floats * 4;
        const size_t timer = rows_overlap_start(o, o.up, 0);
        check(hipMemcpyAsync(rows_overlap_slot(d, o, slot), o.host + size_t(row) * floats, bytes, hipMemcpyHostToDevice, o.up));
        rows_overlap_stop(o, o.up, timer);
        check(hipEventRecord(o.uploaded[slot], o.up));
        o.state[slot] = RowsOverlap::slot_uploaded;
        o.slot_steps[slot] = size_t(steps);
        d.rows_up_bytes += bytes;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// sd_prefill_rows_held of the chunk's slot, after the device stream has waited for the rows to come up.
int sd_rows_overlap_load(void* handle, uint64_t layer, uint64_t chunk, uint64_t steps) {
    try {
        auto& d = device(handle);
        auto& o = rows_overlap_active(d);
        const size_t slot = size_t(chunk % 2);
        if (slot >= o.slots || o.state[slot] != RowsOverlap::slot_uploaded || steps != o.slot_steps[slot])
            throw std::runtime_error("invalid layer rows to load");
        const size_t timer = rows_overlap_start(o, d.stream, 2);
        check(hipStreamWaitEvent(d.stream, o.uploaded[slot], 0));
        rows_overlap_stop(o, d.stream, timer);
        prefill_rows_held(d, layer, o.ring, uint64_t(slot * o.slot_rows), steps);
        o.state[slot] = RowsOverlap::slot_loaded;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// sd_prefill_span_held of the chunk's slot (the span with its check of the values, its rows copied into the slot), then the slot out to host
// row `row` on the down stream, behind the span.
int sd_rows_overlap_span(void* handle, uint64_t layer, uint64_t chunk, uint64_t row, uint64_t position, uint64_t steps) {
    try {
        auto& d = device(handle);
        auto& o = rows_overlap_active(d);
        const size_t slot = size_t(chunk % 2);
        if (slot >= o.slots || o.state[slot] != RowsOverlap::slot_loaded || steps != o.slot_steps[slot] || row + steps > o.host_rows)
            throw std::runtime_error("invalid layer rows to compute");
        prefill_span_held(d, layer, layer + 1, position, steps, o.ring, uint64_t(slot * o.slot_rows));
        check(hipEventRecord(o.computed[slot], d.stream));
        check(hipStreamWaitEvent(o.down, o.computed[slot], 0));
        const size_t floats = prefill_row_floats(d), bytes = size_t(steps) * floats * 4;
        const size_t timer = rows_overlap_start(o, o.down, 1);
        check(hipMemcpyAsync(o.host + size_t(row) * floats, rows_overlap_slot(d, o, slot), bytes, hipMemcpyDeviceToHost, o.down));
        rows_overlap_stop(o, o.down, timer);
        check(hipEventRecord(o.left[slot], o.down));
        if (chunk >= o.written.size()) { o.written.resize(size_t(chunk) + 1, nullptr); o.valid.resize(size_t(chunk) + 1, 0); }
        if (!o.written[chunk]) check(hipEventCreateWithFlags(&o.written[chunk], hipEventDisableTiming));
        check(hipEventRecord(o.written[chunk], o.down));
        o.valid[chunk] = 1;
        o.slot_used[slot] = true;
        o.state[slot] = RowsOverlap::slot_free;
        d.rows_down_bytes += bytes;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The pass's rows are on the host again: waits for every copy out (and in), and the next pass starts clean.
int sd_rows_overlap_wait(void* handle) {
    try {
        auto& d = device(handle);
        auto& o = rows_overlap_active(d);
        if (o.state[0] != RowsOverlap::slot_free || o.state[1] != RowsOverlap::slot_free)
            throw std::runtime_error("layer rows moving beside the compute ended with a chunk in flight");
        const auto started = std::chrono::steady_clock::now();
        check(hipStreamSynchronize(o.down));
        d.rows_overlap_host_wait_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        check(hipStreamSynchronize(o.up));
        rows_overlap_reap(d, o);
        std::fill(o.valid.begin(), o.valid.end(), 0);
        o.slot_used[0] = o.slot_used[1] = false;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Ends the rows' moving, however the pass ended: waits for the copies, and lets the host rows' pages go, or (`kept` not null) leaves them
// page-locked and gives them in `*kept` for sd_host_unlock. Nothing where none is moving.
static void rows_overlap_finish(Device& d, void** kept) {
    if (!d.rows_overlap || !d.rows_overlap->active) return;
    auto& o = *d.rows_overlap;
    const hipError_t down = hipStreamSynchronize(o.down), up = hipStreamSynchronize(o.up);
    const hipError_t unlocked = kept ? hipSuccess : hipHostUnregister(o.host);
    if (kept) *kept = o.host;
    o.active = false; o.host = nullptr; o.ring = nullptr; o.host_rows = 0;
    o.state[0] = o.state[1] = RowsOverlap::slot_free;
    o.slot_used[0] = o.slot_used[1] = false;
    std::fill(o.valid.begin(), o.valid.end(), 0);
    rows_overlap_reap(d, o);
    check(down); check(up); check(unlocked);
}
int sd_rows_overlap_end(void* handle) {
    try {
        rows_overlap_finish(device(handle), nullptr);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// sd_rows_overlap_end, the host rows left page-locked: `*host` is them (null where none were moving), for the caller to let go of with
// sd_host_unlock beside what follows and before it frees them. On an RTX 5070 Ti PC under Windows, letting go of a 99K prompt's rows
// (4.06 GB) took 211 ms, 32K's 57 ms.
int sd_rows_overlap_end_kept(void* handle, void** host) {
    try {
        if (!host) throw std::runtime_error("no place for the rows left locked");
        *host = nullptr;
        rows_overlap_finish(device(handle), host);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Lets go of host memory page-locked by sd_rows_overlap_begin and left so by sd_rows_overlap_end_kept, from any thread: the registration is
// portable, so no device's state is asked for.
int sd_host_unlock(void* host) {
    try {
        if (host) check(hipHostUnregister(host));
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Rows moved beside the compute: nanoseconds the device stream waited for rows to come up, nanoseconds the host waited for the last rows to go
// down (the copies' own times and bytes are sd_prefill_row_transfers').
int sd_rows_overlap_times(void* handle, uint64_t* out) {
    try {
        auto& d = device(handle);
        if (!out) throw std::runtime_error("no place for the overlap times");
        out[0] = d.rows_overlap_stream_wait_ns; out[1] = d.rows_overlap_host_wait_ns;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Layer order's hidden rows moved so far: up nanoseconds, up bytes, down nanoseconds, down bytes.
int sd_prefill_row_transfers(void* handle, uint64_t* out) {
    try {
        auto& d = device(handle);
        if (!out) throw std::runtime_error("no place for the row transfers");
        out[0] = d.rows_up_ns; out[1] = d.rows_up_bytes; out[2] = d.rows_down_ns; out[3] = d.rows_down_bytes;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_span(void* handle,uint64_t begin,uint64_t end,uint64_t position,uint64_t steps,
                     const float* input,float* output,uint64_t output_rows,double* timings) {
    try {
        Device& d=device(handle);
        with_qwen_model(d.qwen_model,[&](auto m) {
            prefill_span<decltype(m)>(d,size_t(begin),size_t(end),size_t(position),size_t(steps),input,output,size_t(output_rows),timings);
        });
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Deferred prefill: while on, spans that return no rows end without waiting for the device.
int sd_rope_delta(void* handle,uint32_t delta) {
    try {
        device(handle).rope_delta=delta;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}

int sd_rope_rows(void* handle,uint64_t first,uint64_t count,const uint32_t* axes) {
    try {
        Device& d=device(handle);
        constexpr size_t most=4096+4;
        if (count>most || (count && !axes)) throw std::runtime_error("invalid Straydog rope table");
        if (count && !d.rope_rows) check(hipMalloc(reinterpret_cast<void**>(&d.rope_rows),most*3*4));
        if (count) upload(d,d.rope_rows,axes,size_t(count)*3*4);
        d.rope_first=size_t(first); d.rope_count=size_t(count);
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}

int sd_prefill_defer(void* handle,int on) {
    try {
        Device& d=device(handle);
        if (on && !d.prefill_deferred) check(hipMemsetAsync(d.flags+prefill_deferred_flag,0,4,d.stream));
        d.prefill_deferred=on!=0;
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Waits for the device, ends deferral and fails if a deferred span produced non-finite rows.
int sd_prefill_settle(void* handle) {
    try {
        Device& d=device(handle);
        unsigned flag=0;
        download(d,&flag,d.flags+prefill_deferred_flag,4);
        check(hipStreamSynchronize(d.helper_stream));
        d.prefill_deferred=false;
        if (d.link.peer) peer_settle(d);
        if (flag) throw std::runtime_error("Straydog GPU produced non-finite decoder state");
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_handoff(void* from,void* to,uint64_t from_layer,uint64_t to_layer,uint64_t steps) {
    try {
        auto workspace=[](Device& d,uint64_t layer,uint64_t steps) {
            auto found=d.decoder.find(size_t(layer));
            if (found==d.decoder.end() || !steps || steps>found->second.capacity)
                throw std::runtime_error("prefill handoff has no compatible resident layer");
            return found->second.workspace;
        };
        Device& a=device(from);
        const float* source=workspace(a,from_layer,steps);
        Device& b=device(to);
        float* target=workspace(b,to_layer,steps);
        if (a.qwen_model!=b.qwen_model) throw std::runtime_error("prefill handoff between devices of different models");
        // The copy starts once the source stream has written the rows, and the source's later
        // work (the next batch, with deferred spans) waits until the rows have left.
        on_device(a.ordinal,[&]() { check(hipEventRecord(a.handoff,a.stream)); });
        on_device(b.ordinal,[&]() {
            check(hipStreamWaitEvent(b.stream,a.handoff,0));
            check(hipMemcpyPeerAsync(target,b.ordinal,source,a.ordinal,size_t(steps)*prefill_row_floats(b)*4,b.stream));
            check(hipEventRecord(b.handoff,b.stream));
        });
        on_device(a.ordinal,[&]() { check(hipStreamWaitEvent(a.stream,b.handoff,0)); });
        // Both sides of the handoff now have their work queued.
#if !defined(__HIPCC__)
        on_device(a.ordinal,[&]() { flush_launches(a); });
        on_device(b.ordinal,[&]() { flush_launches(b); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// `rows` rows of a table of `kind` as the file holds them (`row_bytes` each, `width` values) into F32 rows at `target`: staged as they
// are (an IQ4_NL row is 0.14 of its F32 row) into the GEMM workspace, d.expanded, and expanded from there on the stream, which takes the
// workspace's next use after it. Formats whose value is its block's scale times a code, one product (Q8_0, IQ4_NL), as the host decodes
// them: the same F32 rows.
void stage_table_rows(Device& d, RowStaging& staging, float* target, const uint8_t* raw, size_t rows, size_t row_bytes, size_t width, int kind) {
    const size_t bytes=rows*row_bytes;
    if ((kind!=8 && kind!=20) || !raw || !rows || bytes%4 || width%32 || row_bytes!=width/32*(kind==8 ? 34 : 18))
        throw std::runtime_error("invalid Straydog table rows");
    if (!d.expanded || bytes+64>d.expanded_bytes) throw std::runtime_error("Straydog table rows exceed the GEMM workspace");
    stage_rows(d,staging,d.expanded,reinterpret_cast<const float*>(raw),bytes/4);
    Matrix table{reinterpret_cast<const uint8_t*>(d.expanded),row_bytes,rows,width,0,0,0,kind};
    expand(table,target,d.stream,false);
}
// sd_prefill_embed's rows as the token table holds them (stage_table_rows).
int sd_prefill_embed_table(void* handle,uint64_t layer,const uint8_t* rows,uint64_t row_bytes,int kind,uint64_t steps) {
    try {
        Device& d=device(handle);
        auto found=d.decoder.find(size_t(layer));
        if (found==d.decoder.end() || !steps || steps>found->second.capacity)
            throw std::runtime_error("prefill embeddings have no compatible resident layer");
        const size_t width=prefill_hidden(d),row=4*width;
        float* hidden=found->second.workspace; float* target=hidden+size_t(steps)*row;
        stage_table_rows(d,d.prefill_rows,target,rows,size_t(steps),size_t(row_bytes),width,kind);
        with_qwen_model(d.qwen_model,[&](auto m) {
            prefill_tile<decltype(m)><<<unsigned((size_t(steps)*row+255)/256),256,0,d.stream>>>(target,size_t(steps),hidden);
        });
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_embed(void* handle,uint64_t layer,const float* embeddings,uint64_t steps) {
    try {
        Device& d=device(handle);
        auto found=d.decoder.find(size_t(layer));
        if (!embeddings || found==d.decoder.end() || !steps || steps>found->second.capacity)
            throw std::runtime_error("prefill embeddings have no compatible resident layer");
        // The rows land after the hidden rows (where a span's mixed rows go) and are tiled from there.
        const size_t width=prefill_hidden(d),row=4*width;
        float* hidden=found->second.workspace; float* rows=hidden+size_t(steps)*row;
        stage_rows(d,d.prefill_rows,rows,embeddings,size_t(steps)*width);
        with_qwen_model(d.qwen_model,[&](auto m) {
            prefill_tile<decltype(m)><<<unsigned((size_t(steps)*row+255)/256),256,0,d.stream>>>(rows,size_t(steps),hidden);
        });
        check(hipGetLastError());
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// The embeddings `from` staged (sd_prefill_embed, layer `layer`'s workspace) into `to`'s, device to device, and tiled there: a batch that
// starts on both devices (a layer in parts) crosses the host once. The copy starts once `from`'s stream has the rows, and `from`'s
// later work (the span that writes over them) waits until they have left.
int sd_prefill_embed_peer(void* from,void* to,uint64_t layer,uint64_t steps) {
    try {
        Device& a=device(from);
        Device& b=device(to);
        auto rows=[&](Device& d) {
            auto found=d.decoder.find(size_t(layer));
            if (found==d.decoder.end() || !steps || steps>found->second.capacity)
                throw std::runtime_error("prefill embeddings have no compatible resident layer");
            return found->second.workspace+size_t(steps)*4*prefill_hidden(d);
        };
        if (a.qwen_model!=b.qwen_model || prefill_hidden(a)!=prefill_hidden(b))
            throw std::runtime_error("prefill embeddings between devices of different models");
        const float* source=rows(a);
        float* target=rows(b);
        const size_t width=prefill_hidden(b),row=4*width;
        on_device(a.ordinal,[&]() { check(hipEventRecord(a.handoff,a.stream)); });
        on_device(b.ordinal,[&]() {
            check(hipStreamWaitEvent(b.stream,a.handoff,0));
            check(hipMemcpyPeerAsync(target,b.ordinal,source,a.ordinal,size_t(steps)*width*4,b.stream));
            check(hipEventRecord(b.handoff,b.stream));
            float* hidden=target-size_t(steps)*row;
            with_qwen_model(b.qwen_model,[&](auto m) {
                prefill_tile<decltype(m)><<<unsigned((size_t(steps)*row+255)/256),256,0,b.stream>>>(target,size_t(steps),hidden);
            });
            check(hipGetLastError());
        });
        on_device(a.ordinal,[&]() { check(hipStreamWaitEvent(a.stream,b.handoff,0)); });
#if !defined(__HIPCC__)
        on_device(a.ordinal,[&]() { flush_launches(a); });
        on_device(b.ordinal,[&]() { flush_launches(b); });
#endif
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_ple_rows(void* handle,void* const* pointers,const int* kinds,void* history,uint64_t steps,
                        const float* embeddings,const uint8_t* table,uint64_t row_bytes,int kind,uint64_t layer);
int sd_prefill_ple(void* handle,void* const* pointers,const int* kinds,void* history,uint64_t steps,
                   const float* embeddings,uint64_t layer) {
    return sd_prefill_ple_rows(handle,pointers,kinds,history,steps,embeddings,nullptr,0,0,layer);
}
// `embeddings` F32 rows, or (`table`) the rows as the PLE table holds them, `row_bytes` each of `kind` (stage_table_rows).
int sd_prefill_ple_rows(void* handle,void* const* pointers,const int* kinds,void* history,uint64_t steps,
                        const float* embeddings,const uint8_t* table,uint64_t row_bytes,int kind,uint64_t layer) {
    try {
        auto& d=device(handle);
        auto found=d.decoder.find(size_t(layer));
        if (found==d.decoder.end() || !steps || steps>found->second.capacity)
            throw std::runtime_error("PLE has no compatible resident decoder workspace");
        // (the batch's rows staged at once where the first layer's were, the rows after the hidden ones, which the spans after it
        // overwrite only once it has read them: 256-row uploads wrapped upload's arena, which waits for the stream. Nothing reads
        // the layer's rows on the host, and what follows is queued on the stream: no wait at its end either.)
        const size_t width=prefill_hidden(d),row=4*width;
        float* rows=found->second.workspace+size_t(steps)*row;
        if (table) {
            // (the table's rows of 128 values, sixteen a token, as the host decodes them in order)
            if (!row_bytes || width%(row_bytes/(kind==8 ? 34 : 18)*32)) throw std::runtime_error("invalid Straydog PLE table rows");
            const size_t per=row_bytes/(kind==8 ? 34 : 18)*32;
            stage_table_rows(d,d.ple_rows,rows,table,size_t(steps)*width/per,size_t(row_bytes),per,kind);
        } else stage_rows(d,d.ple_rows,rows,embeddings,size_t(steps)*width);
        const size_t at=capture_row(d,size_t(steps));
        for (size_t first=0,count=0;first<steps;first+=count) {
            count=std::min<size_t>(256,size_t(steps)-first);
            if (at>first && at<first+count) count=at-first;
            with_qwen_model(d.qwen_model,[&](auto m) {
                ple<decltype(m)>(d,pointers,kinds,history,count,rows+first*width,nullptr,nullptr,found->second.workspace+first*row,false,false,true);
            });
            if (first+count==at) capture_state(d,history);
        }
        return 0;
    } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int sd_prefill_span_multi(void* handle, uint64_t begin, uint64_t end, const sd_prefill_slot* slots, uint64_t num_slots,
                          const float* input, float* output, uint64_t output_rows) {
    try {
        Device& d = device(handle);
        prefill_span_multi(d, size_t(begin), size_t(end), slots, size_t(num_slots), input, output, size_t(output_rows));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int sd_prefill_ple_multi(void* handle, void* const* pointers, const int* kinds, const sd_prefill_slot* slots,
                         uint64_t num_slots, const float* embeddings, uint64_t layer) {
    try {
        Device& d = device(handle);
        auto found = d.decoder.find(size_t(layer));
        if (found == d.decoder.end() || !slots || num_slots < 2 || !embeddings)
            throw std::runtime_error("multi-slot PLE has no compatible resident decoder workspace");
        size_t total_steps = 0;
        for (size_t s = 0; s < size_t(num_slots); ++s) {
            if (!slots[s].rows || slots[s].row_off != total_steps)
                throw std::runtime_error("invalid multi-slot PLE slot layout");
            total_steps += slots[s].rows;
        }
        if (!total_steps || total_steps > found->second.capacity)
            throw std::runtime_error("multi-slot PLE exceeds decoder workspace capacity");
        const size_t width = prefill_hidden(d), row = 4 * width;
        float* rows = found->second.workspace + total_steps * row;
        stage_rows(d, d.ple_rows, rows, embeddings, total_steps * width);
        with_qwen_model(d.qwen_model, [&](auto m) {
            ple_prefill_multi<decltype(m)>(d, pointers, kinds, slots, size_t(num_slots), total_steps,
                                           found->second.workspace, rows);
        });
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
