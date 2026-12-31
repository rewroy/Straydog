// Speculative verification: up to eight consecutive tokens pass each decoder layer
// with the one-token arithmetic, so their logits match token-by-token decode
// bitwise. Weight reads are shared by the multi-vector GEMV and HyperConnection
// kernels; recurrence, attention and experts advance token by token in causal
// order. Each DeltaNet layer keeps a snapshot of its states and the tokens'
// projections, so a partial acceptance restores the snapshot and replays only the
// accepted tokens. QSA K/V needs no rollback: rejected positions are rewritten
// before any later token can select them.
constexpr size_t verify_max = 8;
constexpr size_t qwen_per_slot_max = 14;
// Fixed 6-bucket padding for E2 meta-driven verification and DFlash2 batch graphs.
inline size_t e2_pad_bucket(size_t rows) {
    if (rows <= 8) return 8;
    if (rows <= 16) return 16;
    if (rows <= 24) return 24;
    if (rows <= 32) return 32;
    if (rows <= 48) return 48;
    return 64;
}
// A token's DeltaNet projections (qkv | gate | beta | alpha) and attention projections (QwenHeads' qsa_projection), and a DeltaNet layer's
// snapshot: its convolution history and recurrent state (Qwen3.8: 16480, 13952 and 4 x 10240 + 48 x 128 x 128 floats).
template<class M> constexpr size_t verify_projection = QwenLayer<M>::projection;
template<class M> constexpr size_t verify_qsa = QwenLayer<M>::qsa_projection;
template<class M> constexpr size_t verify_snapshot = 4 * QwenLayer<M>::channels + QwenLayer<M>::value * 128 * 128;
static_assert(verify_projection<Qwen38> == 16480 && verify_qsa<Qwen38> == 13952, "Qwen3.8's verification rows");
static_assert(verify_max <= kv_mirror_margin && verify_max + 2 <= qsa_history, "a rejected row must leave what the kept rows read");
static_assert(qwen_per_slot_max + 2 <= qsa_history, "Qwen4 per-slot rows must preserve qsa_history rolling window");
// The rows' positions, then at this distance their rope positions (the same numbers but past an image: Device::rope_delta).
constexpr size_t verify_ropes = verify_max;
constexpr size_t qwen_verify_ropes = qwen_verify_max;

template<class M> constexpr size_t verify_max_for() { return qwen_verify_max; }
template<class M> constexpr size_t verify_ropes_for() { return verify_max_for<M>(); }

struct VerifyLayout {
    float* hidden; float* mixed; float* branch; uint32_t* positions; uint32_t* ropes;
    float* post; float* qsa; float* attended;
};
constexpr size_t verify_front = 131072;
constexpr size_t qwen_verify_front = 1048576;
static_assert(verify_max * (10240 + 2564 + 2560) + verify_max * 2 <= verify_front, "a verification's rows overlap what follows them");
static_assert(qwen_verify_max * (10240 + 2564 + 2560) + qwen_verify_max * 2 <= qwen_verify_front, "Qwen4 64-row front overlaps");
// (Qwen3.8's, the widest model's: the decoder workspace a verification needs for every model)
constexpr size_t verify_extent = verify_front + verify_max * (6144 + verify_qsa<Qwen38> + 6144);
constexpr size_t qwen_verify_extent = qwen_verify_front + qwen_verify_max * (6144 + verify_qsa<Qwen38> + 6144);
template<class M> constexpr size_t verify_extent_for() { return qwen_verify_extent; }
// The rows of a model's verification in a decoder workspace: hidden rows of 4 x hidden, mixed rows of hidden + 4, branch rows of hidden;
// from qwen_verify_front on, the DeltaNet outputs, the attention projections and the attended rows.
template<class M, size_t VMAX = verify_max_for<M>(), size_t FRONT = qwen_verify_front>
VerifyLayout verify_layout(float* workspace) {
    using L = QwenLayer<M>;
    constexpr size_t H = M::hidden;
    VerifyLayout v{};
    v.hidden = workspace; v.mixed = v.hidden + VMAX * 4 * H; v.branch = v.mixed + VMAX * (H + 4);
    v.positions = reinterpret_cast<uint32_t*>(v.branch + VMAX * H);
    v.ropes = v.positions + VMAX;
    v.post = workspace + FRONT; v.qsa = v.post + VMAX * L::gate; v.attended = v.qsa + VMAX * verify_qsa<M>;
    return v;
}
template<class M>
void hc_operands(void* const* pointers, const int* kinds, Matrix (&matrices)[4]) {
    constexpr size_t S = 4 * M::hidden, R = M::hc_rank;
    const size_t rows[4] = {1,R,S,4}, cols[4] = {S,S,R,S};
    for (size_t i = 0; i < 4; ++i)
        matrices[i] = {static_cast<const uint8_t*>(pointers[i]),matrix_row_bytes(kinds[i],cols[i]),rows[i],cols[i],0,0,0,kinds[i]};
}

// A DeltaNet layer's snapshot and saved projections; a part's are its heads' (QwenHeads<M, 2>).
template<class M> size_t verify_snapshot_floats(const DecoderLayer& plan) { return verify_snapshot<M> / plan.parts; }
template<class M> size_t verify_projection_floats(const DecoderLayer& plan) {
    return plan.parts == 2 ? QwenHeads<M, 2>::projection : QwenHeads<M, 1>::projection;
}
template<class M>
void verify_buffers(Device& d, DecoderLayer& plan) {
    if (plan.snapshot && (!d.pipelined || plan.snapshot_alt)) return;
    // (a partially resident layer's rows are at most hybrid_rows: a low VRAM budget's expert slots keep the rest)
    const size_t rows = d.resident.find(plan.moe)->second->hybrid ? hybrid_rows : verify_max_for<M>();
    const size_t bytes = (verify_snapshot_floats<M>(plan) + rows * verify_projection_floats<M>(plan)) * 4;
    // (a pipelined device holds a second window beside the first: the pass behind one in flight saves its own)
    for (int copy = plan.snapshot ? 1 : 0; copy < (d.pipelined ? 2 : 1); ++copy) {
        const size_t available=budget_available(d);
        if (bytes > available || allocation_tail > available - bytes)
            throw std::runtime_error("speculative verification state exceeds the Straydog VRAM budget");
        float* buffer = nullptr;
        check(hipMalloc(reinterpret_cast<void**>(&buffer), bytes + allocation_tail));
        d.allocations.emplace(buffer, bytes); d.used += bytes + allocation_tail;
        (copy ? plan.snapshot_alt : plan.snapshot) = buffer;
        (copy ? plan.projections_alt : plan.projections) = buffer + verify_snapshot_floats<M>(plan);
    }
}

// Pipelined verification (the first device runs the next pass's layers while the second finishes this one's): each pass of a
// device is in a window, 0 or 1 by turns, that holds its DeltaNet snapshots, projections, verified marks and replay lists. The
// window in force is the one `plan.snapshot` and the rest name (the pairs swap), so nothing else reads a window.
void set_window(Device& d, size_t window) {
    if (window > 1) throw std::runtime_error("invalid verification window");
    if (window == d.window) return;
    if (window && !d.pipelined) throw std::runtime_error("a second verification window needs the pipelined setup");
    for (auto& entry : d.decoder) {
        DecoderLayer& plan = entry.second;
        std::swap(plan.snapshot, plan.snapshot_alt); std::swap(plan.projections, plan.projections_alt);
        std::swap(plan.verified, plan.verified_alt);
        std::swap(plan.touched_epoch, plan.touched_epoch_alt);
    }
    d.gdn_replays.swap(d.gdn_replays_alt);
    d.window = window;
}
// The graphs of a layer capture its window's buffers: another window, another graph.
#if defined(__HIPCC__)
constexpr size_t window_variant(const Device&) { return 0; }
#else
size_t window_variant(const Device& d) { return d.window << 24; }
#endif
// A span the other thread has told to stop (sd_abort_span) unwinds as an exception does: HybridAwait publishes what the graphs
// launched ahead still wait for and drains the stream.
struct SpanAborted : std::runtime_error { SpanAborted() : std::runtime_error("Straydog span aborted") {} };

// steps tokens of a DeltaNet layer; a replay reads the states from the snapshot.
// `first`: the verification's row the steps start at (an interleaved verification's second group). Only the rows from the first save the
// state before them (plan.snapshot, what a replay starts from); a later group continues from the state the earlier rows left.
template<class M>
void gdn_verify(Device& d, const DecoderLayer& plan, size_t steps, bool replay, float* post, size_t first = 0, bool snapshot_copied = false) {
    using L = QwenLayer<M>;
    void* const* p = plan.pointers.data() + 4;
    auto* conv = static_cast<float*>(plan.states[0]); auto* recurrent = static_cast<float*>(plan.states[1]);
    const float* history_in = replay ? plan.snapshot : gdn_history_snapshot<M>(d, conv, 1, !snapshot_copied);
    gdn_tokens<L><<<unsigned(L::value),gdn_threads,0,d.stream>>>(replay ? plan.snapshot + 4 * L::channels : recurrent, history_in,
        recurrent, conv, static_cast<const float*>(p[5]), static_cast<const float*>(p[6]), static_cast<const float*>(p[7]),
        static_cast<const float*>(p[8]), plan.projections + first * verify_projection<M>, verify_projection<M>, steps,
        replay || first ? nullptr : plan.snapshot, post);
}

// A layer's part on a device of two (qwen_parts.hpp).
template<class M> void verify_layer_part(Device& d, DecoderLayer& plan, size_t steps, const VerifyLayout& v, const DecoderLayer* next = nullptr);
template<class M> void verify_layer_part_batch(Device& d, DecoderLayer& plan, const sd_batch_slot* slots, size_t num_slots,
                                               size_t total_steps, const VerifyLayout& v, const DecoderLayer* next = nullptr,
                                               bool use_e2_meta = false, size_t total_groups = 0);

// The layout's rows from `first` on (an interleaved verification's second group): the same buffers, `first` rows in.
template<class M>
VerifyLayout verify_rows(const VerifyLayout& v, size_t first) {
    using L = QwenLayer<M>;
    constexpr size_t H = M::hidden;
    VerifyLayout rows = v;
    rows.hidden += first * 4 * H; rows.mixed += first * (H + 4); rows.branch += first * H; rows.positions += first; rows.ropes += first;
    rows.post += first * L::gate; rows.qsa += first * verify_qsa<M>; rows.attended += first * L::query * 256;
    return rows;
}

// A layer up to its experts: the rows in v.mixed, the attention's residual in v.hidden. `first`: the verification's row v starts at
// (verify_rows), for the linear layers' projections and state snapshot.
template<class M>
void verify_layer_front(Device& d, DecoderLayer& plan, size_t steps, const VerifyLayout& v, size_t first = 0) {
    using L = QwenLayer<M>;
    constexpr size_t H = M::hidden;
    void* const* pointers = plan.pointers.data(); const int* kinds = plan.kinds.data();
    const bool linear = decoder_linear<M>(plan.index);
    const size_t attention = linear ? 9 : 10;
    Matrix hc[4];
    hc_operands<M>(pointers, kinds, hc);
    const HcCopy copy = linear ? gdn_history_copy<M>(d, static_cast<float*>(plan.states[0]), 1) : HcCopy{};
    hc_decode_qwen<M>(d, hc, true, v.hidden, d.output, v.mixed, steps, H + 4, copy);
    dflash2_tap_input_verify<M>(d, plan.index, v.mixed, H + 4, first, steps);
    const GemvResidual residual{v.hidden, v.mixed, 4 * H, H + 4};
    if (linear) {
        const size_t rows[5] = {L::channels,L::gate,L::value,L::value,H}, cols[5] = {H,H,H,H,L::gate};
        Matrix m[5];
        size_t offset = 0;
        for (size_t i = 0; i < 5; ++i) {
            m[i] = {static_cast<const uint8_t*>(pointers[4+i]),matrix_row_bytes(kinds[4+i],cols[i]),rows[i],cols[i],0,0,0,kinds[4+i]};
            if (i < 4) { m[i].output_offset = offset; offset += rows[i]; }
        }
        gemv_qwen(d, m, 4, v.mixed, plan.projections + first * verify_projection<M>, steps, H + 4, verify_projection<M>);
        gdn_verify<M>(d, plan, steps, false, v.post, first, true);
        gemv_qwen(d, &m[4], 1, v.post, nullptr, steps, L::gate, 0, residual);
    } else {
        Matrix m[6];
        qsa_operands<M>(pointers + 4, kinds + 4, m);
        size_t offset = 0;
        for (size_t i = 0; i < 5; ++i) { m[i].output_offset = offset; offset += m[i].rows; }
        gemv_qwen(d, m, 5, v.mixed, v.qsa, steps, H + 4, verify_qsa<M>);
        const PagedKvDesc paged = paged_kv_desc_for(d, plan.paged_qsa_layer, plan.active_paged_slot);
        float* history_ov = paged_kv_history_for(d, plan.paged_qsa_layer, plan.active_paged_slot,
                                                 static_cast<float*>(plan.states[1]), plan.context / 4 + 1);
        if (steps == 1)
            qsa_decode_attend<M>(d, pointers + 4, plan.states[0], plan.states[1], plan.states[2], plan.context,
                                 v.positions, v.ropes, v.qsa, v.attended, paged, history_ov);
        else   // (the rows side by side: each row the one token's arithmetic)
            qsa_decode_attend_rows<QwenLayer<M>>(d, pointers + 4, plan.states[0], plan.states[1], plan.states[2], plan.context,
                                      v.positions, v.ropes, v.qsa, verify_qsa<M>, v.attended, steps, paged, history_ov);
        gemv_qwen(d, &m[5], 1, v.attended, nullptr, steps, L::query * 256, 0, residual);
    }
    hc_operands<M>(pointers + 4 + attention, kinds + 4 + attention, hc);
    hc_decode_qwen<M>(d, hc, true, v.hidden, d.output, v.mixed, steps, H + 4);
}

template<class M>
void verify_layer(Device& d, DecoderLayer& plan, size_t steps, const VerifyLayout& v) {
    verify_layer_front<M>(d, plan, steps, v);
    moe_tokens<M>(d, plan.moe, steps, v.mixed, M::hidden + 4, v.hidden);
    dflash2_tap_verify<M>(d, plan.index, v.hidden, 0, steps);
}

// Single-GPU E2 continuous-batched counterpart of `verify_layer`.
template<class M>
void verify_layer_batch(Device& d, DecoderLayer& plan, const sd_batch_slot* slots, size_t num_slots,
                        size_t total_steps, const VerifyLayout& v, bool use_e2_meta = false, size_t total_groups = 0) {
    using L = QwenLayer<M>;
    constexpr size_t H = M::hidden;
    void* const* pointers = plan.pointers.data(); const int* kinds = plan.kinds.data();
    const bool linear = decoder_linear<M>(plan.index);
    const size_t attention = linear ? 9 : 10;
    Matrix hc[4];
    hc_operands<M>(pointers, kinds, hc);
    const E2BatchMeta* meta_ptr = use_e2_meta ? d.e2_meta_dev : nullptr;
    const HcCopyBatch batch_copy = (use_e2_meta && linear) ? gdn_history_copy_batch<M>(d, uint32_t(plan.index), 1) : HcCopyBatch{};
    const bool conv_copied = hc_decode_qwen<M>(d, hc, true, v.hidden, d.output, v.mixed, total_steps, H + 4, HcCopy{},
                                               meta_ptr, (use_e2_meta && linear) ? &batch_copy : nullptr);
    dflash2_tap_input_verify<M>(d, plan.index, v.mixed, H + 4, 0, total_steps);
    const GemvResidual residual{v.hidden, v.mixed, 4 * H, H + 4};
    if (linear) {
        const size_t rows[5] = {L::channels, L::gate, L::value, L::value, H}, cols[5] = {H, H, H, H, L::gate};
        Matrix m[5];
        size_t offset = 0;
        for (size_t i = 0; i < 5; ++i) {
            m[i] = {static_cast<const uint8_t*>(pointers[4 + i]), matrix_row_bytes(kinds[4 + i], cols[i]),
                    rows[i], cols[i], 0, 0, 0, kinds[4 + i]};
            if (i < 4) { m[i].output_offset = offset; offset += rows[i]; }
        }
        gemv_qwen(d, m, 4, v.mixed, plan.projections, total_steps, H + 4, verify_projection<M>);
        void* const* p = pointers + 4;
        if (use_e2_meta) {
            gdn_tokens_batch<M, L>(d, uint32_t(plan.index), 1, num_slots, p, plan.projections, verify_projection<M>, v.post, total_steps, conv_copied);
        } else {
            for (size_t s = 0; s < num_slots; ++s) {
                const DecoderSlotState& st = plan.slot_states[slots[s].slot];
                const size_t off = slots[s].row_off;
                const size_t n_i = slots[s].rows;
                auto* conv = static_cast<float*>(st.states[0]);
                auto* recurrent = static_cast<float*>(st.states[1]);
                const float* history_in = gdn_history_snapshot_kernel<M>(d, conv, 1);
                gdn_tokens<L><<<unsigned(L::value), gdn_threads, 0, d.stream>>>(
                    recurrent, history_in, recurrent, conv,
                    static_cast<const float*>(p[5]), static_cast<const float*>(p[6]), static_cast<const float*>(p[7]),
                    static_cast<const float*>(p[8]), plan.projections + off * verify_projection<M>, verify_projection<M>,
                    n_i, st.snapshot, v.post + off * L::gate);
            }
        }
        gemv_qwen(d, &m[4], 1, v.post, nullptr, total_steps, L::gate, 0, residual);
    } else {
        Matrix m[6];
        qsa_operands<M>(pointers + 4, kinds + 4, m);
        size_t offset = 0;
        for (size_t i = 0; i < 5; ++i) { m[i].output_offset = offset; offset += m[i].rows; }
        gemv_qwen(d, m, 5, v.mixed, v.qsa, total_steps, H + 4, verify_qsa<M>);
        if (use_e2_meta) {
            qsa_decode_attend_batch<L>(d, uint32_t(plan.index), plan.paged_qsa_layer, pointers + 4,
                                       d.paged_kv.kv_pool, d.paged_kv.index_pool, plan.states[2], plan.context,
                                       v.qsa, verify_qsa<M>, v.attended, total_steps, total_groups);
        } else {
            for (size_t s = 0; s < num_slots; ++s) {
                const DecoderSlotState& st = plan.slot_states[slots[s].slot];
                const size_t off = slots[s].row_off;
                const size_t n_i = slots[s].rows;
                qsa_decode_attend_rows<L>(d, pointers + 4, st.states[0], st.states[1], st.states[2], plan.context,
                                          v.positions + off, v.ropes + off,
                                          v.qsa + off * verify_qsa<M>, verify_qsa<M>,
                                          v.attended + off * L::query * 256, n_i,
                                          paged_kv_desc_for(d, plan.paged_qsa_layer, st.paged_slot),
                                          paged_kv_history_for(d, plan.paged_qsa_layer, st.paged_slot,
                                                               static_cast<float*>(st.states[1]), plan.context / 4 + 1));
            }
        }
        gemv_qwen(d, &m[5], 1, v.attended, nullptr, total_steps, L::query * 256, 0, residual);
    }
    hc_operands<M>(pointers + 4 + attention, kinds + 4 + attention, hc);
    hc_decode_qwen<M>(d, hc, true, v.hidden, d.output, v.mixed, total_steps, H + 4, HcCopy{}, meta_ptr);
    moe_tokens<M>(d, plan.moe, total_steps, v.mixed, M::hidden + 4, v.hidden, meta_ptr);
    dflash2_tap_verify<M>(d, plan.index, v.hidden, 0, total_steps);
}

// A verification through partially resident layers runs its rows as two interleaved groups (hybrid_verify_span) where the engine asks
// (sd_hybrid_interleave: where the CPU's experts take longer than the GPU's work would with the rows split) or STRAYDOG_INTERLEAVE=1
// names it (=0: never), and no layer stages experts for the GPU (CUDA's assist). Where the GPU is the longer side it loses (one R9700 at
// --vram 5.5 with its assist: 2-row passes 37.4-40.2 ms -> 46.4-47.7).
inline bool hybrid_interleave_on(const Device& d) {
    // (-1: unset, the engine's choice, sd_hybrid_interleave)
    static const int named = [] {
        const char* value = std::getenv("STRAYDOG_INTERLEAVE");
        return !value ? -1 : std::string(value) == "1" ? 1 : std::string(value) == "0" ? 0 : -1;
    }();
    return named < 0 ? d.hybrid_interleave : named == 1;
}

// Rows of a verification through partially resident layers: verify_layer's arithmetic up to the experts, then the rows' routes
// side by side (hybrid_moe.hpp), each row's CPU experts on the host. Under prelaunch a layer's graph awaits the last one's.
// The rows come from the host (`input`) or from device memory (`source`). The MTP layer (begin 48), running ahead of the
// model's layers in the same pass, counts no token and starts no swaps of its own.
template<class M>
void hybrid_verify_span(Device& d, size_t begin, size_t end, size_t position, size_t steps, const float* input, float* output,
                        const float* source = nullptr) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    if ((!input && !source) || !steps || steps > verify_max || steps > hybrid_rows) throw std::runtime_error("invalid hybrid verification");
#if !defined(__HIPCC__)
    if (end > hybrid_layer_slots) throw std::runtime_error("invalid hybrid verification");   // (a layer a slot of the exchange)
#endif
    float* workspace = nullptr;
    for (size_t layer = begin; layer < end; ++layer) {
        auto found = d.decoder.find(layer);
        if (found == d.decoder.end() || position + steps > found->second.context || (workspace && workspace != found->second.workspace) ||
            !d.resident.find(found->second.moe)->second->hybrid)
            throw std::runtime_error("verification span has no compatible hybrid layer");
        workspace = found->second.workspace;
        if (decoder_linear<M>(layer)) verify_buffers<M>(d, found->second);
    }
    if (d.allocations.find(workspace)->second / 4 < verify_extent)
        throw std::runtime_error("speculative verification needs a larger decoder workspace");
#if !defined(__HIPCC__)
    if (d.aborted()) throw SpanAborted();
#endif
    const uint64_t epoch=d.front_active ? d.front_epoch[d.window] : 0;
    if (epoch && (d.front_position[d.window]!=position || d.front_rows[d.window]!=steps))
        throw std::runtime_error("verification front differs from its generation");
    kv_prepare_span(d, begin, end, position, steps);
    const VerifyLayout v = verify_layout<M, verify_max, verify_front>(workspace);
    if (input) upload(d, v.hidden, input, steps * S * 4);
    else if (source != v.hidden) check(hipMemcpyAsync(v.hidden, source, steps * S * 4, hipMemcpyDeviceToDevice, d.stream));
    constexpr size_t VMAX = verify_max;
    constexpr size_t VROPES = verify_ropes;
    uint32_t positions[VMAX + VROPES]{};
    for (size_t b = 0; b < steps; ++b) {
        positions[b] = uint32_t(position + b);
        positions[VROPES + b] = positions[b] - d.rope_delta;
    }
    upload(d, v.positions, positions, sizeof(positions));
    if (begin < M::layers && position != d.hybrid_position) { d.hybrid_position = position; d.hybrid_tokens += steps; }
    hybrid_settle(d, false);
    const bool ahead = hybrid_ahead(d, begin, end);
    const uint64_t late_before = d.late_waits;
    HybridAwait await(d, ahead);
    UnlockedPrelaunchGuard unlocked(d, end - begin, late_before);
    auto* counters = reinterpret_cast<volatile uint32_t*>(d.exchange_device + hybrid_sequence_slot);
    // The previous layer's CPU result: its exchange is the one of its parity.
    auto finish_previous = [&](size_t previous) {
        const size_t slot = hybrid_slot_of(previous);
#if !defined(__HIPCC__)
        if (ahead) {
            hybrid_await_finish<M><<<1,512,0,d.stream>>>(counters, d.exchange_device + hybrid_result_at(0, slot), d.await_timeout, hybrid_need(d),
                                                         HYBRID_AWAITED(d), d.flags + hybrid_await_device_failed,
                                                         v.hidden, v.mixed, H + 4, v.branch, steps, hybrid_clock(d));
            dflash2_tap_verify<M>(d, previous, v.hidden, 0, steps);
            return;
        }
#endif
        if (ahead) hybrid_await<M><<<1,256,0,d.stream>>>(counters, d.exchange_device + hybrid_result_at(0, slot), nullptr, d.await_timeout, hybrid_need(d),
                                                      HYBRID_AWAITED(d), d.flags + hybrid_await_device_failed);
        hybrid_finish<M><<<dim3(unsigned(H / 256),unsigned(steps)),hybrid_finish_threads,0,d.stream>>>(v.hidden, v.mixed, H + 4, v.branch,
                                                                   d.exchange_device + hybrid_result_at(0, slot),
                                                                   hybrid_row_floats, hybrid_clock(d));
        dflash2_tap_verify<M>(d, previous, v.hidden, 0, steps);
    };
    auto launch = [&](size_t layer) {
        DecoderLayer& plan = d.decoder.find(layer)->second;
        ResidentMoe& experts = *d.resident.find(plan.moe)->second;
        const bool finish = layer > begin;
        if (epoch && plan.touched_epoch==epoch) throw std::runtime_error("a verification front overwrote its snapshot");
        auto submit = [&]() {
            if (finish) finish_previous(layer - 1);
            verify_layer_front<M>(d, plan, steps, v);
            hybrid_route_publish<M>(d, experts, v.mixed, steps, H + 4, finish, hybrid_slot_of(layer));
            hybrid_resident_experts<M>(d, experts, v.mixed, v.branch, steps);
            if (layer + 1 < end) hybrid_l2_ahead_launch<M>(d, layer + 1, hybrid_need(d));
            check(hipGetLastError());
        };
        if (ahead && finish) ++await.launched;
        const auto launched = std::chrono::steady_clock::now();
        run_graph(d, ahead ? "hybrid-verify-await" : "hybrid-verify", plan.dependencies.data(), plan.dependencies.size(),
                  (layer * 2 + finish) * 8 + steps + window_variant(d), submit);
        span_call_took(d, launched, "a layer's launch");
        const auto flushed = std::chrono::steady_clock::now();
        flush_launches(d);
        span_call_took(d, flushed, "a stream query flushing a launch");
        // CUDA gdn_tokens saves every state before its token loop and has no abort path.
        // A successful issue plus the checked drain proves this generation's snapshot was written.
        if (epoch) plan.touched_epoch=epoch;
    };
    auto launch_after = [&](size_t layer) {
        if (layer + 1 < end) launch(layer + 1);
        else {
            ++await.launched;
            finish_previous(end - 1);
            check(hipGetLastError());
            const auto flushed = std::chrono::steady_clock::now();
            flush_launches(d);
            span_call_took(d, flushed, "a stream query flushing a launch");
        }
    };
    // Interleaved (hybrid_interleave_on), the two rows run as two groups of rows, one layer of a group a unit, in the order (layer, group). The host
    // computes a unit's CPU experts while the GPU runs the other group's unit before it and then this group's next layer (queued behind it,
    // awaiting this unit's result), so the GPU's layer work and resident experts overlap the CPU's experts instead of following them.
    // Each row's arithmetic is the one of the rows taken together: the rows of a layer still run in order (the first group's before the
    // second's: its attention reads their K/V, its linear state continues from theirs), and only the first group saves the state a replay
    // starts from. Each group's exports have exchange slots of their own (the second half, hybrid_exchange_slots).
    // (two rows only: one RTX 5070 Ti at 5.5 GiB took 3- and 4-row passes longer interleaved, 57-65 -> 68 and 69-76 -> 77-79 ms, where
    // its 2-row passes gained: decode chat 38.4 -> 43.4, code 47.6 -> 49.8 tok/s)
    bool interleaved = hybrid_interleave_on(d) && steps == 2 && end - begin >= 2 && !epoch && d.hybrid_prelaunch;
#if !defined(__HIPCC__)
    // (CUDA: a layer that stages experts copies them on a stream of its own into slots both groups would share)
    for (size_t layer = begin; interleaved && layer < end; ++layer)
        interleaved = !hybrid_staged(d, *d.resident.find(d.decoder.find(layer)->second.moe)->second);
    // (and only under prelaunch: keep automatic interleaving off on unlocked Windows banks where
    // prelaunch was previously off, unless STRAYDOG_INTERLEAVE=1 explicitly asks for it)
    static const bool explicit_interleave = [] {
        const char* value = std::getenv("STRAYDOG_INTERLEAVE");
        return value && std::string(value) == "1";
    }();
    interleaved = interleaved && (explicit_interleave ? ahead : hybrid_ahead_locked(d, begin, end));
#endif
    if (interleaved) {
        const size_t first_rows[2] = {0, (steps + 1) / 2}, group_rows[2] = {(steps + 1) / 2, steps / 2};
        const size_t units = 2 * (end - begin);
        auto unit_slot = [&](size_t u) { return hybrid_slot_of(begin + u / 2) + (u % 2) * hybrid_layer_slots; };
        // Unit u's CPU result, awaited and added to its group's rows (at the start of the group's next unit, or after the last layer).
        auto finish_unit = [&](size_t u) {
            const size_t g = u % 2;
            const VerifyLayout r = verify_rows<M>(v, first_rows[g]);
#if !defined(__HIPCC__)
            hybrid_await_finish<M><<<1,512,0,d.stream>>>(counters, d.exchange_device + hybrid_result_at(0, unit_slot(u)), d.await_timeout,
                                                         hybrid_need(d, g), HYBRID_AWAITED(d), d.flags + hybrid_await_device_failed,
                                                         r.hidden, r.mixed, H + 4, r.branch, group_rows[g], hybrid_clock(d));
#else
            hybrid_await<M><<<1,256,0,d.stream>>>(counters, d.exchange_device + hybrid_result_at(0, unit_slot(u)), nullptr, d.await_timeout,
                                               hybrid_need(d, g), HYBRID_AWAITED(d), d.flags + hybrid_await_device_failed);
            hybrid_finish<M><<<dim3(unsigned(H / 256),unsigned(group_rows[g])),hybrid_finish_threads,0,d.stream>>>(r.hidden, r.mixed, H + 4, r.branch,
                                                                              d.exchange_device + hybrid_result_at(0, unit_slot(u)),
                                                                              hybrid_row_floats, hybrid_clock(d));
#endif
            dflash2_tap_verify<M>(d, begin + u / 2, r.hidden, first_rows[g], group_rows[g]);
        };
        auto launch_unit = [&](size_t u) {
            const size_t layer = begin + u / 2, g = u % 2;
            DecoderLayer& plan = d.decoder.find(layer)->second;
            ResidentMoe& experts = *d.resident.find(plan.moe)->second;
            const VerifyLayout r = verify_rows<M>(v, first_rows[g]);
            const bool finish = layer > begin;
            auto submit = [&]() {
                if (finish) finish_unit(u - 2);
                verify_layer_front<M>(d, plan, group_rows[g], r, first_rows[g]);
                hybrid_route_publish<M>(d, experts, r.mixed, group_rows[g], H + 4, finish, unit_slot(u), g);
                hybrid_resident_experts<M>(d, experts, r.mixed, r.branch, group_rows[g]);
                // (the second group's unit is a layer's last: the next layer's operands then, as hybrid_l2_ahead_launch says)
                if (g == 1 && layer + 1 < end) hybrid_l2_ahead_launch<M>(d, layer + 1, hybrid_need(d, 1));
                check(hipGetLastError());
            };
            if (finish) ++await.launched;
            const auto launched = std::chrono::steady_clock::now();
            run_graph(d, "hybrid-verify-pair", plan.dependencies.data(), plan.dependencies.size(),
                      ((((layer * 2 + finish) * 8 + steps) * 2 + g) << 4) + window_variant(d), submit);
            span_call_took(d, launched, "a unit's launch");
            const auto flushed = std::chrono::steady_clock::now();
            flush_launches(d);
            span_call_took(d, flushed, "a stream query flushing a launch");
        };
        launch_unit(0);
        launch_unit(1);
        // The group's next layer (or, after the last, the group's finish), queued behind the other group's unit the GPU runs meanwhile.
        auto queue_next = [&](size_t u) {
            if (u + 2 < units) launch_unit(u + 2);
            else {
                ++await.launched;
                finish_unit(u);
                check(hipGetLastError());
                const auto flushed = std::chrono::steady_clock::now();
                flush_launches(d);
                span_call_took(d, flushed, "a stream query flushing a launch");
            }
        };
        for (size_t u = 0; u < units; ++u) {
            const size_t layer = begin + u / 2, g = u % 2;
            ResidentMoe& experts = *d.resident.find(d.decoder.find(layer)->second.moe)->second;
            // (as for the rows taken together: under a kernel run-time limit only a layer whose CPU experts never wait for storage is
            // awaited by a launch made before them)
            const auto waited = std::chrono::steady_clock::now();
            hybrid_wait_export(d, ++d.hybrid_sequence);
            await.check_failed();
#if !defined(__HIPCC__)
            if (d.aborted()) throw SpanAborted();
#endif
            const auto computed = std::chrono::steady_clock::now();
            const float* rows_exported[16]; float* rows_result[16];
            for (size_t row = 0; row < group_rows[g]; ++row) {
                rows_exported[row] = d.exchange + hybrid_export_at(row, unit_slot(u));
                rows_result[row] = d.exchange + hybrid_result_at(row, unit_slot(u));
            }
            // (early as a layer, or this unit's CPU routes all in the layer's tier: hybrid_unit_tiered)
            const bool before = hybrid_early(d, layer, unlocked.early) || hybrid_unit_tiered<M>(d, experts, group_rows[g], rows_exported);
            if (before) queue_next(u);
            hybrid_host_experts_rows<M>(d, experts, group_rows[g], rows_exported, rows_result);
            await.publish();
            const auto finished = std::chrono::steady_clock::now();
            const uint64_t wait_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(computed - waited).count());
            const uint64_t cpu_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(finished - computed).count());
            d.hybrid_wait_ns += wait_ns;
            d.hybrid_cpu_ns += cpu_ns;
            unlocked.observe(experts, cpu_ns);
            span_unit_took(d, layer, wait_ns, cpu_ns);
            if (!before) queue_next(u);
        }
        unlocked.finish();
    } else {
        if (ahead) launch(begin);
        for (size_t layer = begin; layer < end; ++layer) {
            bool before = ahead && hybrid_early(d, layer, unlocked.early);
            if (!ahead) launch(layer);
            else if (before) launch_after(layer);
            ResidentMoe& experts = *d.resident.find(d.decoder.find(layer)->second.moe)->second;
            const auto waited = std::chrono::steady_clock::now();
            hybrid_wait_export(d, ++d.hybrid_sequence);
            if (ahead) await.check_failed();
    #if !defined(__HIPCC__)
            if (d.aborted()) throw SpanAborted();
    #endif
            const auto computed = std::chrono::steady_clock::now();
            {
                const float* rows_exported[16]; float* rows_result[16];
                for (size_t row = 0; row < steps; ++row) {
                    rows_exported[row] = d.exchange + hybrid_export_at(row, hybrid_slot_of(layer));
                    rows_result[row] = d.exchange + hybrid_result_at(row, hybrid_slot_of(layer));
                }
                // (a layer not early as a whole whose routes this pass are all in its tier: the next layer goes ahead of them now)
                if (ahead && !before && hybrid_unit_tiered<M>(d, experts, steps, rows_exported)) {
                    launch_after(layer);
                    before = true;
                }
                hybrid_host_experts_rows<M>(d, experts, steps, rows_exported, rows_result);
            }
            if (ahead) await.publish();
            const auto finished = std::chrono::steady_clock::now();
            const uint64_t wait_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(computed - waited).count());
            const uint64_t cpu_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(finished - computed).count());
            d.hybrid_wait_ns += wait_ns;
            d.hybrid_cpu_ns += cpu_ns;
            unlocked.observe(experts, cpu_ns);
            span_unit_took(d, layer, wait_ns, cpu_ns);
            if (ahead && !before) launch_after(layer);
        }
        unlocked.finish();
        if (!ahead) finish_previous(end - 1);
    }
    d.hybrid_layers += end - begin; d.hybrid_timed_layers += end - begin - 1;
    check(hipGetLastError());
    for (size_t layer = begin; layer < end; ++layer) d.decoder.find(layer)->second.verified = steps;
    if (output) download(d, output, v.hidden, steps * S * 4);
    else if (ahead) check(hipStreamSynchronize(d.stream));
    if (ahead) await.check_failed();
    hybrid_check_report(d);
    if (begin < M::layers && (end == M::layers || d.decoder.find(end) == d.decoder.end()) && d.hybrid_verify_balanced / 4 != d.hybrid_tokens / 4 &&
        !d.frozen_slots) {
        d.hybrid_verify_balanced = d.hybrid_tokens;
        if (hybrid_refresh_due(d)) hybrid_rebalance(d, 32, false);
    }
}

// The span's layers queued on the device (and on its peer when the experts are in parts), with nothing waited for or
// downloaded: the rows come from the host (`input`), from device memory (`source`), or are already in the span's workspace
// (neither). `parts` tells the caller to finish_with_helper before it reads anything back. Returns the workspace's rows.
template<class M>
float* verify_span_queue(Device& d, size_t begin, size_t end, size_t position, size_t steps, const float* input,
                         const float* source, bool& parts) {
    constexpr size_t S = 4 * M::hidden;
    constexpr size_t VMAX = verify_max_for<M>();
    constexpr size_t VROPES = verify_ropes_for<M>();
    if (!steps || steps > VMAX || begin >= end || end > M::layers + 1) throw std::runtime_error("invalid verification span");
    float* workspace = nullptr;
    std::vector<void*> dependencies;
    for (size_t layer = begin; layer < end; ++layer) {
        auto found = d.decoder.find(layer);
        if (found == d.decoder.end() || position + steps > found->second.context ||
            (workspace && workspace != found->second.workspace) || d.resident.find(found->second.moe)->second->hybrid)
            throw std::runtime_error("verification span has no compatible resident layer");
        workspace = found->second.workspace;
        if (decoder_linear<M>(layer)) verify_buffers<M>(d, found->second);
        dependencies.insert(dependencies.end(), found->second.dependencies.begin(), found->second.dependencies.end());
    }
    const size_t ws_floats = d.allocations.find(workspace)->second / 4;
    const bool compact_layout = ws_floats < verify_extent_for<M>();
    if (compact_layout && (steps > verify_max || ws_floats < verify_extent))
        throw std::runtime_error("speculative verification needs a larger decoder workspace");
    kv_prepare_span(d,begin,end,position,steps);
    const VerifyLayout v = compact_layout ? verify_layout<M, verify_max, verify_front>(workspace) : verify_layout<M>(workspace);
    if (input) upload(d, v.hidden, input, steps * S * 4);
    else if (source && source != v.hidden) check(hipMemcpyAsync(v.hidden, source, steps * S * 4, hipMemcpyDeviceToDevice, d.stream));
    if (compact_layout) {
        uint32_t positions[verify_max + verify_ropes]{};
        for (size_t b = 0; b < steps; ++b) {
            positions[b] = uint32_t(position + b);
            positions[verify_ropes + b] = positions[b] - d.rope_delta;
        }
        upload(d, v.positions, positions, sizeof(positions));
    } else {
        uint32_t positions[VMAX + VROPES]{};
        for (size_t b = 0; b < steps; ++b) {
            positions[b] = uint32_t(position + b);
            positions[VROPES + b] = positions[b] - d.rope_delta;
        }
        upload(d, v.positions, positions, sizeof(positions));
    }
    auto submit = [&]() {
        for (size_t layer = begin; layer < end; ++layer) {
            DecoderLayer& plan = d.decoder.find(layer)->second;
            const DecoderLayer* next = layer + 1 < end ? &d.decoder.find(layer + 1)->second : nullptr;
            if (plan.parts == 2) verify_layer_part<M>(d, plan, steps, v, next && next->parts == 2 ? next : nullptr);
            else verify_layer<M>(d, plan, steps, v);
        }
        check(hipGetLastError());
    };
    parts = span_has_parts(d, begin, end);
    if (parts) {
        run_with_helper(d, begin, end, steps, [&]() {
            run_graph(d, "verify-span", dependencies.data(), dependencies.size(), ((begin * 64 + end) * 128 + steps) * 2 + size_t(compact_layout), submit);
        });
    } else if (d.decoder.find(begin)->second.parts == 2) {
        // Layers in parts run as graphs of a few layers: the first graph is two layers (the device's start), and the rest
        // run in 20-layer chunks so direct_replay pays minimal graph-boundary overhead while keeping the host ahead of the GPU.
        for (size_t first = begin; first < end;) {
            const size_t last = std::min(end, first + (first == begin ? 2 : 20));
            std::vector<void*> chunk;
            for (size_t layer = first; layer < last; ++layer) {
                const auto& plan = d.decoder.find(layer)->second;
                chunk.insert(chunk.end(), plan.dependencies.begin(), plan.dependencies.end());
            }
            run_graph(d, "verify-span", chunk.data(), chunk.size(), ((first * 64 + last) * 128 + steps) * 2 + size_t(compact_layout), [&]() {
                for (size_t layer = first; layer < last; ++layer) {
                    const DecoderLayer* next = layer + 1 < last ? &d.decoder.find(layer + 1)->second : nullptr;
                    verify_layer_part<M>(d, d.decoder.find(layer)->second, steps, v, next && next->parts == 2 ? next : nullptr);
                }
                check(hipGetLastError());
            });
            first = last;
        }
    } else run_graph(d, "verify-span", dependencies.data(), dependencies.size(), ((begin * 64 + end) * 128 + steps) * 2 + size_t(compact_layout), submit);
    for (size_t layer = begin; layer < end; ++layer) d.decoder.find(layer)->second.verified = steps;
    return v.hidden;
}
float* verify_span_queue(Device& d, size_t begin, size_t end, size_t position, size_t steps, const float* input,
                         const float* source, bool& parts) {
    return with_qwen_model(d.qwen_model, [&](auto m) {
        return verify_span_queue<decltype(m)>(d, begin, end, position, steps, input, source, parts);
    });
}

// input==nullptr continues from rows already in the span's workspace; output may be nullptr.
template<class M>
void verify_span(Device& d, size_t begin, size_t end, size_t position, size_t steps, const float* input, float* output) {
    auto first = d.decoder.find(begin);
    if (begin < end && first != d.decoder.end() && d.resident.find(first->second.moe)->second->hybrid) {
        // (no rows given: they are in the span's workspace, where the layers before it left them)
        hybrid_verify_span<M>(d, begin, end, position, steps, input, output, input ? nullptr : verify_layout<M>(first->second.workspace).hidden);
        return;
    }
    bool parts = false;
    float* hidden = verify_span_queue<M>(d, begin, end, position, steps, input, nullptr, parts);
    if (parts) finish_with_helper(d);
    if (output) download(d, output, hidden, steps * 4 * M::hidden * 4);
    else check(hipStreamSynchronize(d.stream));
}
void verify_span(Device& d, size_t begin, size_t end, size_t position, size_t steps, const float* input, float* output) {
    with_qwen_model(d.qwen_model, [&](auto m) { verify_span<decltype(m)>(d, begin, end, position, steps, input, output); });
}
void hybrid_verify_span(Device& d, size_t begin, size_t end, size_t position, size_t steps, const float* input, float* output,
                        const float* source = nullptr) {
    with_qwen_model(d.qwen_model, [&](auto m) { hybrid_verify_span<decltype(m)>(d, begin, end, position, steps, input, output, source); });
}

// A verification's replay of the kept tokens for every DeltaNet layer of a span in one launch (blockIdx.y a layer): each
// from its snapshot over its saved projections into its states, gdn_tokens' arithmetic. (A launch a layer cost the
// span ~18 us a layer, ahead of the drafting on the device that runs the MTP layer.)
struct GdnReplay {
    const float* snapshot; float* state; float* history;
    const float* coefficients; const float* bias; const float* decay; const float* norm; const float* projections;
};
template<class H>
__global__ void __launch_bounds__(gdn_threads) gdn_replay_layers(const GdnReplay* layers, size_t tokens) {
    const GdnReplay& l = layers[blockIdx.y];
    gdn_tokens_head<H>(blockIdx.x, l.snapshot + 4 * H::channels, l.snapshot, l.state, l.history, l.coefficients, l.bias,
                       l.decay, l.norm, l.projections, H::projection, tokens, nullptr, nullptr);
}
template<class M>
void gdn_replay_span(Device& d, size_t begin, size_t end, size_t kept) {
    std::vector<GdnReplay> layers;
    size_t parts = 0;
    for (size_t layer = begin; layer < end; ++layer) {
        if (!decoder_linear<M>(layer)) continue;
        const DecoderLayer& plan = d.decoder.find(layer)->second;
        if (parts && plan.parts != parts) throw std::runtime_error("a replay span mixes whole and partial layers");
        parts = plan.parts;
        void* const* p = plan.pointers.data() + 4;
        layers.push_back({plan.snapshot, static_cast<float*>(plan.states[1]), static_cast<float*>(plan.states[0]),
                          static_cast<const float*>(p[5]), static_cast<const float*>(p[6]), static_cast<const float*>(p[7]),
                          static_cast<const float*>(p[8]), plan.projections});
    }
    if (layers.empty()) return;
    // (the list is the same pointers at every commit of the span: uploaded once, again only if a layer was registered anew)
    const auto* bytes = reinterpret_cast<const uint8_t*>(layers.data());
    const std::vector<uint8_t> host(bytes, bytes + layers.size() * sizeof(GdnReplay));
    auto& cached = d.gdn_replays[{begin, end}];
    if (cached.first != host) {
        if (cached.second && cached.first.size() < host.size()) cached.second = nullptr;
        if (!cached.second) cached.second = allocate(d, host.size());
        upload(d, cached.second, host.data(), host.size());
        cached.first = host;
    }
    if (parts == 2)
        gdn_replay_layers<QwenHeads<M, 2>><<<dim3(unsigned(QwenHeads<M, 2>::value), unsigned(layers.size())), gdn_threads, 0, d.stream>>>(
            static_cast<const GdnReplay*>(cached.second), kept);
    else gdn_replay_layers<QwenLayer<M>><<<dim3(unsigned(QwenLayer<M>::value), unsigned(layers.size())), gdn_threads, 0, d.stream>>>(
            static_cast<const GdnReplay*>(cached.second), kept);
}

// A partially resident model's verification buffers before its expert slots take what VRAM is left.
void verify_reserve(Device& d) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        using M = decltype(m);
        for (auto& entry : d.decoder) if (decoder_linear<M>(entry.first)) verify_buffers<M>(d, entry.second);
    });
}

// Keep the first `kept` verified tokens: DeltaNet layers restore their snapshot and
// replay those tokens; everything else already holds causal state.
void verify_commit(Device& d, size_t begin, size_t end, size_t kept, bool force = false) {
    if (begin >= end || !kept) throw std::runtime_error("invalid speculative commit");
    size_t steps = 0;
    for (size_t layer = begin; layer < end; ++layer) {
        auto found = d.decoder.find(layer);
        if (found == d.decoder.end() || !found->second.verified || (steps && found->second.verified != steps))
            throw std::runtime_error("invalid speculative commit");
        steps = found->second.verified;
    }
    if (kept > steps) throw std::runtime_error("invalid speculative commit");
    // (`force`: the states went on past the kept rows, with a pass behind this one that is given up, and are put back to them
    // even where every row was kept)
    if (kept < steps || force) {
        with_qwen_model(d.qwen_model, [&](auto m) { gdn_replay_span<decltype(m)>(d, begin, end, kept); });
        // (queued, not waited for: the stream orders the replay before every later use of the state, and nothing reads it here)
        check(hipGetLastError());
    }
    for (size_t layer = begin; layer < end; ++layer) d.decoder.find(layer)->second.verified = 0;
}

constexpr size_t max_batch_graph_patterns = 32;

inline bool batch_slots_equal(const std::vector<sd_batch_slot>& a, const sd_batch_slot* b, size_t n) {
    if (a.size() != n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (a[i].slot != b[i].slot || a[i].row_off != b[i].row_off || a[i].rows != b[i].rows ||
            a[i].position != b[i].position || a[i].rope_delta != b[i].rope_delta)
            return false;
    }
    return true;
}

// Uploads the static per-layer/per-slot DeltaNet & QSA rolling-history pointer table once after
// VRAM slot registration (never inside graph capture).
inline void e2_ensure_static_table(Device& d) {
    if (!d.e2_static_dev) check(hipMalloc(reinterpret_cast<void**>(&d.e2_static_dev), sizeof(E2StaticTable)));
    if (!d.e2_meta_dev) check(hipMalloc(reinterpret_cast<void**>(&d.e2_meta_dev), sizeof(E2BatchMeta)));
    if (!d.e2_static_dirty) return;
    E2StaticTable host{};
    for (const auto& entry : d.decoder) {
        const size_t layer = entry.first;
        const DecoderLayer& plan = entry.second;
        if (layer >= E2StaticTable::max_layers) continue;
        const bool linear = decoder_linear(d, layer);
        if (linear) {
            void* const* p = plan.pointers.data() + 4;
            const size_t proj_stride = with_qwen_model(d.qwen_model, [&](auto m) {
                return verify_projection_floats<decltype(m)>(plan);
            });
            host.gdn_layer[layer] = {
                static_cast<const float*>(p[5]), static_cast<const float*>(p[6]),
                static_cast<const float*>(p[7]), static_cast<const float*>(p[8]),
                plan.projections, proj_stride,
            };
        }
        const size_t nslots = std::min(plan.slot_states.size(), E2StaticTable::max_slots);
        for (size_t s = 0; s < nslots; ++s) {
            const DecoderSlotState& st = plan.slot_states[s];
            if (linear) {
                host.gdn[layer][s] = {static_cast<float*>(st.states[0]), static_cast<float*>(st.states[1]), st.snapshot};
            } else {
                host.qsa_history[layer][s] = paged_kv_history_for(
                    d, plan.paged_qsa_layer, st.paged_slot,
                    static_cast<float*>(st.states[1]), plan.context / 4 + 1);
            }
        }
    }
    upload(d, d.e2_static_dev, &host, sizeof(host));
    d.e2_static_dirty = false;
}

// E2 continuous-batched verification span queue across 2..=verify_max canonically sorted (ascending slot)
// VRAM slots. Supports both single-GPU (`parts == 1`) and 2-GPU TP (`parts == 2`) fully resident placements.
template<class M>
void verify_batch_queue(Device& d, size_t begin, size_t end, const sd_batch_slot* slots, size_t num_slots,
                        const float* input) {
    constexpr size_t S = 4 * M::hidden;
    constexpr size_t VMAX = verify_max_for<M>();
    constexpr size_t VROPES = verify_ropes_for<M>();
    if (!slots || num_slots < 2 || num_slots > VMAX || begin >= end || end > M::layers)
        throw std::runtime_error("invalid E2 batch verification span");
    size_t total_steps = 0;
    uint64_t mask = 0;
    bool all_slots_within_e2 = num_slots <= E2StaticTable::max_slots;
    for (size_t s = 0; s < num_slots; ++s) {
        if (slots[s].slot >= 64 || !slots[s].rows || slots[s].row_off != total_steps)
            throw std::runtime_error("invalid E2 batch slot layout");
        if (s > 0 && slots[s].slot <= slots[s - 1].slot)
            throw std::runtime_error("E2 batch slots must be strictly ascending");
        if (slots[s].slot >= E2StaticTable::max_slots) all_slots_within_e2 = false;
        mask |= (uint64_t(1) << slots[s].slot);
        total_steps += slots[s].rows;
    }
    if (!total_steps || total_steps > VMAX)
        throw std::runtime_error("invalid E2 batch total rows");

    if (begin == 0) {
        if (d.batch_pending_mask != 0)
            throw std::runtime_error("E2 batch started while previous batch slots remain uncommitted");
    } else {
        if (d.batch_pending_mask == 0 || !batch_slots_equal(d.batch_pending_slots, slots, num_slots))
            throw std::runtime_error("E2 batch continuation does not match active pending batch");
    }

    float* workspace = nullptr;
    size_t layer_parts = 0;
    for (size_t layer = begin; layer < end; ++layer) {
        auto found = d.decoder.find(layer);
        if (found == d.decoder.end() || (workspace && workspace != found->second.workspace) ||
            d.resident.find(found->second.moe)->second->hybrid)
            throw std::runtime_error("E2 batch span has no compatible resident layer");
        DecoderLayer& plan = found->second;
        if (layer_parts && plan.parts != layer_parts)
            throw std::runtime_error("E2 batch span mixes whole and partial layers");
        layer_parts = plan.parts;
        workspace = plan.workspace;
        for (size_t s = 0; s < num_slots; ++s) {
            if (slots[s].slot >= plan.slot_states.size())
                throw std::runtime_error("E2 batch slot not registered in decoder layer");
            if (size_t(slots[s].position) + size_t(slots[s].rows) > plan.context)
                throw std::runtime_error("E2 batch slot exceeds allocated context");
            if (decoder_linear<M>(layer) && (!plan.projections || !plan.slot_states[slots[s].slot].snapshot))
                throw std::runtime_error("E2 batch DeltaNet slot missing snapshot or projections");
        }
    }
    if (span_has_parts(d, begin, end))
        throw std::runtime_error("E2 batch does not support helper-thread expert parallelism");
    if (d.allocations.find(workspace)->second / 4 < verify_extent_for<M>())
        throw std::runtime_error("E2 batch needs a larger decoder workspace");

    const VerifyLayout v = verify_layout<M>(workspace);
    if (input) upload(d, v.hidden, input, total_steps * S * 4);

    // Phase 4B: split static/dynamic meta-driven E2 batching + bounded LRU graph cache (`max_e2_graphs = 64`).
    // Engaged whenever SharedPaged KV is active and all participating slots fit `E2StaticTable::max_slots` (<= 8).
    const bool use_e2_meta = d.paged_kv.active && d.qsa_hist != nullptr && all_slots_within_e2
                          && end <= E2StaticTable::max_layers && total_steps <= qsa_two_rows;

    if (use_e2_meta) {
        e2_ensure_static_table(d);
        E2BatchMeta host_meta{};
        host_meta.num_slots = uint32_t(num_slots);
        host_meta.total_steps = uint32_t(total_steps);
        host_meta.page_table_stride = d.paged_kv.max_pages_per_slot;
        uint32_t total_groups = 0;
        for (size_t s = 0; s < num_slots; ++s) {
            host_meta.slots[s] = {slots[s].slot, slots[s].row_off, slots[s].rows, slots[s].position, slots[s].rope_delta};
            for (size_t k = 0; k < slots[s].rows; ++k) {
                const size_t r = slots[s].row_off + k;
                host_meta.row_to_slot[r] = slots[s].slot;
                host_meta.row_to_sidx[r] = uint32_t(s);
                host_meta.row_local_off[r] = uint32_t(k);
                host_meta.positions[r] = uint32_t(slots[s].position + k);
                host_meta.ropes[r] = host_meta.positions[r] - slots[s].rope_delta;
            }
            uint32_t rem = slots[s].rows, off = slots[s].row_off;
            while (rem > 0) {
                const uint32_t take = std::min<uint32_t>(rem, 4u);
                if (total_groups >= 24u) throw std::runtime_error("E2 batch exceeds 24 QSA row groups");
                host_meta.groups[total_groups++] = {slots[s].slot, off, take, uint32_t(s)};
                off += take;
                rem -= take;
            }
        }
        host_meta.total_groups = total_groups;
        const size_t b_pad = e2_pad_bucket(total_steps);
        if (b_pad > total_steps) {
            check(hipMemsetAsync(v.hidden + total_steps * S, 0, (b_pad - total_steps) * S * 4, d.stream));
        }
        upload(d, d.e2_meta_dev, &host_meta, sizeof(host_meta));

        // Slot-independent static dependencies so graphs hit across arbitrary active slot subsets.
        auto build_e2_static_deps = [&](size_t first, size_t last) {
            std::vector<void*> deps;
            deps.push_back(d.e2_static_dev);
            deps.push_back(d.e2_meta_dev);
            deps.push_back(d.paged_kv.kv_pool);
            deps.push_back(d.paged_kv.index_pool);
            deps.push_back(d.paged_kv.page_table_dev);
            deps.push_back(d.paged_kv.history_dev);
            deps.push_back(d.input);
            deps.push_back(d.output);
            if (d.dflash_tap) deps.push_back(d.dflash_tap);
            for (size_t layer = first; layer < last; ++layer) {
                const DecoderLayer& plan = d.decoder.find(layer)->second;
                deps.push_back(plan.workspace);
                deps.push_back(plan.moe);
                if (plan.projections) deps.push_back(plan.projections);
                if (!decoder_linear<M>(layer) && plan.states[2]) deps.push_back(plan.states[2]);
                for (void* p : plan.pointers) if (p) deps.push_back(p);
            }
            return deps;
        };

        // Fixed-grid 6-bucket variant (independent of num_slots and total_groups; max 4 chunks x 6 = 24 graphs <= 64).
        auto variant_for = [&](size_t first, size_t last) -> size_t {
            return (first * 64 + last) * 128 + b_pad;
        };

        if (layer_parts == 2) {
            for (size_t first = begin; first < end;) {
                const size_t last = std::min(end, first + (first == begin ? 2 : 20));
                std::vector<void*> deps = build_e2_static_deps(first, last);
                run_graph_e2_lru(d, "verify-e2-meta", deps.data(), deps.size(), variant_for(first, last), [&]() {
                    for (size_t layer = first; layer < last; ++layer) {
                        const DecoderLayer* next = layer + 1 < last ? &d.decoder.find(layer + 1)->second : nullptr;
                        verify_layer_part_batch<M>(d, d.decoder.find(layer)->second, slots, num_slots, b_pad, v,
                                                   next && next->parts == 2 ? next : nullptr, true, 24u);
                    }
                    check(hipGetLastError());
                });
                first = last;
            }
        } else {
            std::vector<void*> deps = build_e2_static_deps(begin, end);
            run_graph_e2_lru(d, "verify-e2-meta", deps.data(), deps.size(), variant_for(begin, end), [&]() {
                for (size_t layer = begin; layer < end; ++layer) {
                    verify_layer_batch<M>(d, d.decoder.find(layer)->second, slots, num_slots, b_pad, v, true, 24u);
                }
                check(hipGetLastError());
            });
        }
    } else {
        uint32_t positions[VMAX + VROPES]{};
        for (size_t s = 0; s < num_slots; ++s) {
            for (size_t k = 0; k < slots[s].rows; ++k) {
                const size_t r = slots[s].row_off + k;
                positions[r] = uint32_t(slots[s].position + k);
                positions[VROPES + r] = positions[r] - slots[s].rope_delta;
            }
        }
        upload(d, v.positions, positions, sizeof(positions));

        // Build canonical ascending `(slot:rows,...)` pattern key; capture after 1 eager run up to 32 unique patterns.
        std::string pat;
        for (size_t s = 0; s < num_slots; ++s) {
            if (s > 0) pat.push_back(',');
            pat += std::to_string(slots[s].slot);
            pat.push_back(':');
            pat += std::to_string(slots[s].rows);
        }
        bool use_graph = false;
        if (d.batch_graph_registered.count(pat)) {
            use_graph = true;
        } else if (begin == 0) {
            size_t& seen = d.batch_graph_seen[pat];
            if (seen >= 1 && d.batch_graph_registered.size() < max_batch_graph_patterns) {
                d.batch_graph_registered.insert(pat);
                use_graph = true;
            } else {
                ++seen;
            }
        }

        auto build_chunk_deps = [&](size_t first, size_t last) {
            std::vector<void*> deps;
            deps.push_back(d.input);
            deps.push_back(d.output);
            if (d.dflash_tap) deps.push_back(d.dflash_tap);
            for (size_t layer = first; layer < last; ++layer) {
                const DecoderLayer& plan = d.decoder.find(layer)->second;
                deps.push_back(plan.workspace);
                deps.push_back(plan.moe);
                if (plan.projections) deps.push_back(plan.projections);
                for (void* p : plan.pointers) if (p) deps.push_back(p);
                for (size_t s = 0; s < num_slots; ++s) {
                    const DecoderSlotState& st = plan.slot_states[slots[s].slot];
                    for (int k = 0; k < 3; ++k) if (st.states[k]) deps.push_back(st.states[k]);
                    if (st.snapshot) deps.push_back(st.snapshot);
                }
            }
            return deps;
        };

        if (layer_parts == 2) {
            for (size_t first = begin; first < end;) {
                const size_t last = std::min(end, first + (first == begin ? 2 : 20));
                auto run_chunk = [&]() {
                    for (size_t layer = first; layer < last; ++layer) {
                        const DecoderLayer* next = layer + 1 < last ? &d.decoder.find(layer + 1)->second : nullptr;
                        verify_layer_part_batch<M>(d, d.decoder.find(layer)->second, slots, num_slots, total_steps, v,
                                                   next && next->parts == 2 ? next : nullptr);
                    }
                    check(hipGetLastError());
                };
                if (use_graph) {
                    std::vector<void*> deps = build_chunk_deps(first, last);
                    const std::string tag = "verify-batch:" + std::to_string(first) + "-" + std::to_string(last) + ":" + pat;
                    run_graph(d, tag.c_str(), deps.data(), deps.size(), total_steps, run_chunk);
                } else {
                    run_chunk();
                }
                first = last;
            }
        } else {
            auto run_span = [&]() {
                for (size_t layer = begin; layer < end; ++layer) {
                    verify_layer_batch<M>(d, d.decoder.find(layer)->second, slots, num_slots, total_steps, v);
                }
                check(hipGetLastError());
            };
            if (use_graph) {
                std::vector<void*> deps = build_chunk_deps(begin, end);
                const std::string tag = "verify-batch:" + std::to_string(begin) + "-" + std::to_string(end) + ":" + pat;
                run_graph(d, tag.c_str(), deps.data(), deps.size(), total_steps, run_span);
            } else {
                run_span();
            }
        }
    }

    if (begin == 0) {
        d.batch_pending_slots.assign(slots, slots + num_slots);
        d.batch_pending_mask = mask;
    }
    for (size_t layer = begin; layer < end; ++layer) d.decoder.find(layer)->second.verified = total_steps;
}

template<class M>
void gdn_replay_batch_span(Device& d, size_t begin, size_t end, size_t slot, size_t row_off, size_t kept) {
    std::vector<GdnReplay> layers;
    size_t parts = 0;
    for (size_t layer = begin; layer < end; ++layer) {
        if (!decoder_linear<M>(layer)) continue;
        const DecoderLayer& plan = d.decoder.find(layer)->second;
        if (parts && plan.parts != parts) throw std::runtime_error("a batch replay span mixes whole and partial layers");
        parts = plan.parts;
        const DecoderSlotState& st = plan.slot_states.at(slot);
        const size_t proj_stride = verify_projection_floats<M>(plan);
        void* const* p = plan.pointers.data() + 4;
        layers.push_back({st.snapshot, static_cast<float*>(st.states[1]), static_cast<float*>(st.states[0]),
                          static_cast<const float*>(p[5]), static_cast<const float*>(p[6]), static_cast<const float*>(p[7]),
                          static_cast<const float*>(p[8]), plan.projections + row_off * proj_stride});
    }
    if (layers.empty()) return;
    const auto* bytes = reinterpret_cast<const uint8_t*>(layers.data());
    const std::vector<uint8_t> host(bytes, bytes + layers.size() * sizeof(GdnReplay));
    auto& cached = d.gdn_batch_replays[{begin, end, slot, row_off}];
    if (cached.first != host) {
        if (cached.second && cached.first.size() < host.size()) cached.second = nullptr;
        if (!cached.second) cached.second = allocate(d, host.size());
        upload(d, cached.second, host.data(), host.size());
        cached.first = host;
    }
    if (parts == 2)
        gdn_replay_layers<QwenHeads<M, 2>><<<dim3(unsigned(QwenHeads<M, 2>::value), unsigned(layers.size())), gdn_threads, 0, d.stream>>>(
            static_cast<const GdnReplay*>(cached.second), kept);
    else
        gdn_replay_layers<QwenLayer<M>><<<dim3(unsigned(QwenLayer<M>::value), unsigned(layers.size())), gdn_threads, 0, d.stream>>>(
            static_cast<const GdnReplay*>(cached.second), kept);
}

void verify_batch_commit(Device& d, size_t begin, size_t end, size_t slot, size_t row_off, size_t rows_fed, size_t kept) {
    if (begin >= end || slot >= 64 || !kept || kept > rows_fed)
        throw std::runtime_error("invalid E2 batch commit");
    if ((d.batch_pending_mask & (uint64_t(1) << slot)) == 0)
        throw std::runtime_error("E2 batch commit for non-pending slot");
    bool matched = false;
    for (const auto& s : d.batch_pending_slots) {
        if (s.slot == slot && s.row_off == row_off && s.rows == rows_fed) {
            matched = true;
            break;
        }
    }
    if (!matched) throw std::runtime_error("E2 batch commit slot metadata mismatch");
    if (kept < rows_fed) {
        with_qwen_model(d.qwen_model, [&](auto m) {
            gdn_replay_batch_span<decltype(m)>(d, begin, end, slot, row_off, kept);
        });
        check(hipGetLastError());
    }
    d.batch_pending_mask &= ~(uint64_t(1) << slot);
    if (d.batch_pending_mask == 0) {
        for (size_t layer = begin; layer < end; ++layer) {
            auto found = d.decoder.find(layer);
            if (found != d.decoder.end()) found->second.verified = 0;
        }
        d.batch_pending_slots.clear();
    }
}

struct GdnReplayBatchArgs {
    uint8_t layer_idx[E2StaticTable::max_layers];
    uint8_t slot[E2StaticTable::max_slots];
    uint16_t row_off[E2StaticTable::max_slots];
    uint16_t kept[E2StaticTable::max_slots];
};

template<class H>
__global__ void __launch_bounds__(gdn_threads) gdn_replay_batch_many_kernel(
    const E2StaticTable* __restrict__ st, GdnReplayBatchArgs args) { SD_KERNEL_ACQUIRE;
    const size_t layer = size_t(args.layer_idx[blockIdx.y]);
    const size_t slot = size_t(args.slot[blockIdx.z]);
    const size_t row_off = size_t(args.row_off[blockIdx.z]);
    const size_t kept = size_t(args.kept[blockIdx.z]);
    const E2GdnLayerPtrs& lp = st->gdn_layer[layer];
    const E2GdnSlotPtrs& sp = st->gdn[layer][slot];
    gdn_tokens_head<H>(blockIdx.x, sp.snapshot + 4 * H::channels, sp.snapshot, sp.recurrent, sp.conv,
                       lp.coefficients, lp.bias, lp.decay, lp.norm,
                       lp.projections + row_off * lp.proj_stride, H::projection, kept, nullptr, nullptr);
}

void verify_batch_commit_many(Device& d, size_t begin, size_t end, const sd_verify_commit_slot* slots, size_t num_slots) {
    if (!num_slots) return;
    if (begin >= end || !slots) throw std::runtime_error("invalid E2 batch commit");
    uint64_t commit_mask = 0;
    size_t replay_count = 0;
    size_t replay_indices[E2StaticTable::max_slots]{};
    bool all_static = num_slots <= E2StaticTable::max_slots && end <= E2StaticTable::max_layers;
    for (size_t i = 0; i < num_slots; ++i) {
        const size_t slot = size_t(slots[i].slot);
        const size_t row_off = size_t(slots[i].row_off);
        const size_t rows_fed = size_t(slots[i].rows_fed);
        const size_t kept = size_t(slots[i].kept);
        if (slot >= 64 || !kept || kept > rows_fed)
            throw std::runtime_error("invalid E2 batch commit");
        const uint64_t bit = uint64_t(1) << slot;
        if ((commit_mask & bit) != 0)
            throw std::runtime_error("duplicate slot in E2 batch commit");
        if ((d.batch_pending_mask & bit) == 0)
            throw std::runtime_error("E2 batch commit for non-pending slot");
        bool matched = false;
        for (const auto& s : d.batch_pending_slots) {
            if (s.slot == slot && s.row_off == row_off && s.rows == rows_fed) {
                matched = true;
                break;
            }
        }
        if (!matched) throw std::runtime_error("E2 batch commit slot metadata mismatch");
        commit_mask |= bit;
        if (kept < rows_fed) {
            if (slot >= E2StaticTable::max_slots || replay_count >= E2StaticTable::max_slots) {
                all_static = false;
            } else {
                replay_indices[replay_count++] = i;
            }
        }
    }
    if (replay_count > 0 || !all_static) {
        if (all_static && replay_count > 0) {
            with_qwen_model(d.qwen_model, [&](auto m) {
                using M = decltype(m);
                GdnReplayBatchArgs args{};
                size_t num_linear = 0;
                size_t parts = 0;
                for (size_t layer = begin; layer < end; ++layer) {
                    if (!decoder_linear<M>(layer)) continue;
                    const DecoderLayer& plan = d.decoder.find(layer)->second;
                    if (parts && plan.parts != parts)
                        throw std::runtime_error("a batch replay span mixes whole and partial layers");
                    parts = plan.parts;
                    args.layer_idx[num_linear++] = uint8_t(layer);
                }
                if (num_linear > 0) {
                    e2_ensure_static_table(d);
                    for (size_t r = 0; r < replay_count; ++r) {
                        const auto& cs = slots[replay_indices[r]];
                        args.slot[r] = uint8_t(cs.slot);
                        args.row_off[r] = uint16_t(cs.row_off);
                        args.kept[r] = uint16_t(cs.kept);
                    }
                    if (parts == 2) {
                        gdn_replay_batch_many_kernel<QwenHeads<M, 2>><<<dim3(unsigned(QwenHeads<M, 2>::value), unsigned(num_linear), unsigned(replay_count)), gdn_threads, 0, d.stream>>>(
                            d.e2_static_dev, args);
                    } else {
                        gdn_replay_batch_many_kernel<QwenLayer<M>><<<dim3(unsigned(QwenLayer<M>::value), unsigned(num_linear), unsigned(replay_count)), gdn_threads, 0, d.stream>>>(
                            d.e2_static_dev, args);
                    }
                    check(hipGetLastError());
                }
            });
        } else {
            for (size_t i = 0; i < num_slots; ++i) {
                if (slots[i].kept < slots[i].rows_fed) {
                    with_qwen_model(d.qwen_model, [&](auto m) {
                        gdn_replay_batch_span<decltype(m)>(d, begin, end, size_t(slots[i].slot), size_t(slots[i].row_off), size_t(slots[i].kept));
                    });
                    check(hipGetLastError());
                }
            }
        }
    }
    d.batch_pending_mask &= ~commit_mask;
    if (d.batch_pending_mask == 0) {
        for (size_t layer = begin; layer < end; ++layer) {
            auto found = d.decoder.find(layer);
            if (found != d.decoder.end()) found->second.verified = 0;
        }
        d.batch_pending_slots.clear();
    }
}

void verify_batch_abort(Device& d, size_t begin, size_t end, size_t slot) {
    if (slot >= 64) return;
    d.batch_pending_mask &= ~(uint64_t(1) << slot);
    if (d.batch_pending_mask == 0) {
        for (size_t layer = begin; layer < end; ++layer) {
            auto found = d.decoder.find(layer);
            if (found != d.decoder.end()) found->second.verified = 0;
        }
        d.batch_pending_slots.clear();
    }
}

// Restore only graphs issued in this front. Validate the whole set before copying any state.
// Aborted CUDA fronts drain all issued graphs, whose DeltaNet snapshots are unconditional
// (gdn_tokens_head, before the token loop). A new generation never reuses its own snapshot.
template<class M>
int verify_window_restore(Device& d,size_t begin,size_t end,uint64_t epoch,size_t position,size_t rows,uint64_t* touched) {
    if (!touched || begin>=end || end>M::layers) throw std::runtime_error("invalid snapshot recovery span");
    *touched=0;
    check(d.span_drain_error);
    check(hipStreamSynchronize(d.stream));
    if (!d.pipelined || !d.front_active || !epoch || d.front_epoch[d.window]!=epoch || d.front_position[d.window]!=position ||
        d.front_rows[d.window]!=rows || d.usage_epoch!=epoch) return 1;
    uint64_t mask=0;
    for (size_t layer=begin;layer<end;++layer) {
        auto found=d.decoder.find(layer);
        if (found==d.decoder.end()) return 1;
        const DecoderLayer& plan=found->second;
        const auto resident=d.resident.find(plan.moe);
        // Only hybrid_verify_span stamps successful issues into this window.
        if (resident==d.resident.end() || !resident->second->hybrid || plan.parts!=1) return 1;
        if (plan.touched_epoch!=epoch) continue;
        if (decoder_linear<M>(layer) && (!plan.snapshot || plan.parts!=1)) return 1;
        mask|=uint64_t(1)<<layer;
    }
    kv_stage_settle(d);
    for (size_t layer=begin;layer<end;++layer) {
        DecoderLayer& plan=d.decoder.find(layer)->second;
        // Span preparation advances these views before individual graphs are issued.
        // The real K/V and QSA pools remain causal: future slots are rewritten before selection.
        if (!decoder_linear<M>(layer)) kv_invalidate_write(d,plan.states[0],position);
        if (!(mask&(uint64_t(1)<<layer))) continue;
        if (decoder_linear<M>(layer)) {
            constexpr size_t history=4*QwenLayer<M>::channels;
            check(hipMemcpyAsync(plan.states[0],plan.snapshot,history*sizeof(float),hipMemcpyDeviceToDevice,d.stream));
            check(hipMemcpyAsync(plan.states[1],plan.snapshot+history,(verify_snapshot<M>-history)*sizeof(float),hipMemcpyDeviceToDevice,d.stream));
        }
        plan.verified=0;
    }
    check(hipStreamSynchronize(d.stream));
    d.front_epoch[d.window]=0;
    *touched=mask;
    return 0;
}
int verify_window_restore(Device& d,size_t begin,size_t end,uint64_t epoch,size_t position,size_t rows,uint64_t* touched) {
    return with_qwen_model(d.qwen_model,[&](auto m) {
        return verify_window_restore<decltype(m)>(d,begin,end,epoch,position,rows,touched);
    });
}

// Row argmax in two passes (64 chunks per row, then one block per row); ties keep
// the lowest index, like numpy.argmax.
constexpr unsigned argmax_chunks = 64;
__device__ void argmax_reduce(float& best, uint32_t& index, float* values, uint32_t* indices) {
    values[threadIdx.x] = best; indices[threadIdx.x] = index;
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) {
            const float other = values[threadIdx.x + offset]; const uint32_t at = indices[threadIdx.x + offset];
            if (other > values[threadIdx.x] || (other == values[threadIdx.x] && at < indices[threadIdx.x])) {
                values[threadIdx.x] = other; indices[threadIdx.x] = at;
            }
        }
        __syncthreads();
    }
    best = values[0]; index = indices[0];
}
__global__ void row_argmax_chunks(const float* values, size_t count, size_t stride, float* best_values, uint32_t* best_indices) { SD_KERNEL_ACQUIRE;
    const float* row = values + size_t(blockIdx.y) * stride;
    const size_t per = (count + argmax_chunks - 1) / argmax_chunks, first = blockIdx.x * per, last = std::min(count, first + per);
    float best = -INFINITY; uint32_t index = UINT32_MAX;
    for (size_t i = first + threadIdx.x; i < last; i += blockDim.x)
        if (row[i] > best || (row[i] == best && uint32_t(i) < index)) { best = row[i]; index = uint32_t(i); }
    __shared__ float shared_values[256]; __shared__ uint32_t shared_indices[256];
    argmax_reduce(best, index, shared_values, shared_indices);
    if (threadIdx.x == 0) {
        best_values[blockIdx.y * argmax_chunks + blockIdx.x] = best; best_indices[blockIdx.y * argmax_chunks + blockIdx.x] = index;
    }
}
__global__ void row_argmax_finish(const float* best_values, const uint32_t* best_indices, int32_t* result) { SD_KERNEL_ACQUIRE;
    float best = -INFINITY; uint32_t index = UINT32_MAX;
    if (threadIdx.x < argmax_chunks) {
        best = best_values[blockIdx.x * argmax_chunks + threadIdx.x]; index = best_indices[blockIdx.x * argmax_chunks + threadIdx.x];
    }
    __shared__ float shared_values[256]; __shared__ uint32_t shared_indices[256];
    argmax_reduce(best, index, shared_values, shared_indices);
    if (threadIdx.x == 0) result[blockIdx.x] = int32_t(index);
}
void row_argmax(Device& d, const float* values, size_t rows, size_t count, size_t stride, float* scratch, int32_t* result) {
    auto* indices = reinterpret_cast<uint32_t*>(scratch + rows * argmax_chunks);
    row_argmax_chunks<<<dim3(argmax_chunks, unsigned(rows)),256,0,d.stream>>>(values, count, stride, scratch, indices);
    row_argmax_finish<<<unsigned(rows),256,0,d.stream>>>(scratch, indices, result);
}

// A Gumbel(0, 1) variate for (seed, salt, index): a counter-based draw, so that a row's noise needs no state
// and a seed gives the same tokens however the launch is scheduled. In double: the float tail would cut it at 17.
__device__ __forceinline__ float gumbel_noise(uint64_t seed, uint64_t salt, uint64_t index) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ull * (index + 1) + 0xd1b54a32d192ed03ull * (salt + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const double uniform = (double(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return float(-log(-log(uniform)));
}
// row_argmax_chunks over values * inverse_temperature + Gumbel noise: the argmax of that is a draw from softmax(values * inverse_temperature).
// `sample_at` holds, as uint32, the inverse temperature's float bits (0: no sampling, the plain argmax) and a 64-bit seed (low word first).
__global__ void row_sample_chunks(const float* values, size_t count, size_t stride, const uint32_t* sample_at, uint32_t salt, float* best_values, uint32_t* best_indices) { SD_KERNEL_ACQUIRE;
    const float inverse_temperature = __uint_as_float(sample_at[0]);
    const uint64_t seed = uint64_t(sample_at[1]) | uint64_t(sample_at[2]) << 32;
    const float* row = values + size_t(blockIdx.y) * stride;
    const size_t per = (count + argmax_chunks - 1) / argmax_chunks, first = blockIdx.x * per, last = std::min(count, first + per);
    float best = -INFINITY; uint32_t index = UINT32_MAX;
    for (size_t i = first + threadIdx.x; i < last; i += blockDim.x) {
        const float value = inverse_temperature != 0.0f ? row[i] * inverse_temperature + gumbel_noise(seed, salt, i) : row[i];
        if (value > best || (value == best && uint32_t(i) < index)) { best = value; index = uint32_t(i); }
    }
    __shared__ float shared_values[256]; __shared__ uint32_t shared_indices[256];
    argmax_reduce(best, index, shared_values, shared_indices);
    if (threadIdx.x == 0) {
        best_values[blockIdx.y * argmax_chunks + blockIdx.x] = best; best_indices[blockIdx.y * argmax_chunks + blockIdx.x] = index;
    }
}
// row_argmax, or a draw from the row's softmax when sample_at asks for one (see row_sample_chunks); `salt` tells the rows of one seed apart.
void row_sample(Device& d, const float* values, size_t rows, size_t count, size_t stride, const uint32_t* sample_at, uint32_t salt, float* scratch, int32_t* result) {
    auto* indices = reinterpret_cast<uint32_t*>(scratch + rows * argmax_chunks);
    row_sample_chunks<<<dim3(argmax_chunks, unsigned(rows)),256,0,d.stream>>>(values, count, stride, sample_at, salt, scratch, indices);
    row_argmax_finish<<<unsigned(rows),256,0,d.stream>>>(scratch, indices, result);
}

// The probability of a drawn token under the softmax it was drawn from: the reciprocal of the sum over the row of
// exp((value - the token's value) * inverse temperature). `sample_at` holds the inverse temperature's float bits in word 0
// (the draw's: see row_sample_chunks). A sum that overflows (a token drawn at a probability below e^-88: none is) or a token
// outside the row gives 0.
__global__ void row_draw_sum_chunks(const float* values, size_t count, const int32_t* chosen, const uint32_t* sample_at, float* sums) { SD_KERNEL_ACQUIRE;
    const float inverse_temperature = __uint_as_float(sample_at[0]);
    const int32_t token = chosen[0];
    const float best = token >= 0 && size_t(token) < count ? values[token] : 0.0f;
    const size_t per = (count + argmax_chunks - 1) / argmax_chunks, first = blockIdx.x * per, last = std::min(count, first + per);
    float sum = 0.0f;
    for (size_t i = first + threadIdx.x; i < last; i += blockDim.x) sum += expf((values[i] - best) * inverse_temperature);
    __shared__ float shared[256];
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) shared[threadIdx.x] += shared[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) sums[blockIdx.x] = shared[0];
}
__global__ void row_draw_probability_finish(const float* sums, size_t count, const int32_t* chosen, float* result) { SD_KERNEL_ACQUIRE;
    if (threadIdx.x) return;
    float sum = 0.0f;
    for (unsigned i = 0; i < argmax_chunks; ++i) sum += sums[i];
    const int32_t token = chosen[0];
    result[0] = token >= 0 && size_t(token) < count && isfinite(sum) && sum > 0.0f ? 1.0f / sum : 0.0f;
}
// result[0] = the probability of `chosen[0]`, a token drawn from a row by row_sample, under that row's softmax (see above);
// `scratch` holds argmax_chunks floats.
void row_draw_probability(Device& d, const float* values, size_t count, const int32_t* chosen, const uint32_t* sample_at, float* scratch, float* result) {
    row_draw_sum_chunks<<<argmax_chunks,256,0,d.stream>>>(values, count, chosen, sample_at, scratch);
    row_draw_probability_finish<<<1,32,0,d.stream>>>(scratch, count, chosen, result);
}

// Per row, the chosen logit and the sum of exp(logit - chosen) over the row, as two floats
// at result[2 * row]: a softmax's top probability, also across the halves of a split head.
__global__ void row_exp_sum_chunks(const float* values, size_t count, size_t stride, const int32_t* chosen, float* sums) { SD_KERNEL_ACQUIRE;
    const float* row = values + size_t(blockIdx.y) * stride;
    const float best = row[chosen[blockIdx.y]];
    const size_t per = (count + argmax_chunks - 1) / argmax_chunks, first = blockIdx.x * per, last = std::min(count, first + per);
    float sum = 0.0f;
    for (size_t i = first + threadIdx.x; i < last; i += blockDim.x) sum += expf(row[i] - best);
    __shared__ float shared[256];
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) shared[threadIdx.x] += shared[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) sums[blockIdx.y * argmax_chunks + blockIdx.x] = shared[0];
}
__global__ void row_exp_sum_finish(const float* values, size_t stride, const int32_t* chosen, const float* sums, float* result) { SD_KERNEL_ACQUIRE;
    if (threadIdx.x) return;
    float sum = 0.0f;
    for (unsigned i = 0; i < argmax_chunks; ++i) sum += sums[blockIdx.x * argmax_chunks + i];
    result[2 * blockIdx.x] = values[size_t(blockIdx.x) * stride + chosen[blockIdx.x]];
    result[2 * blockIdx.x + 1] = sum;
}
void row_exp_sum(Device& d, const float* values, size_t rows, size_t count, size_t stride, const int32_t* chosen,
                 float* scratch, float* result) {
    row_exp_sum_chunks<<<dim3(argmax_chunks, unsigned(rows)),256,0,d.stream>>>(values, count, stride, chosen, scratch);
    row_exp_sum_finish<<<unsigned(rows),32,0,d.stream>>>(values, stride, chosen, scratch, result);
}
// Temperature-scaled partition sum per row: (peak_logit, sum_j exp((logit_j - peak_logit) * inv_temp))
// stored as two floats at result[2 * row]. Reads `inv_temp` from device memory (`inv_temp_dev`) when non-null
// so CUDA graph replays remain temperature-agnostic; otherwise uses scalar `inv_temp`.
__global__ void row_exp_sum_temp_chunks(const float* values, size_t count, size_t stride, const int32_t* chosen,
                                        float inv_temp_val, const float* inv_temp_dev, float* sums) { SD_KERNEL_ACQUIRE;
    const float* row = values + size_t(blockIdx.y) * stride;
    const float inv_temp = inv_temp_dev ? *inv_temp_dev : inv_temp_val;
    const int32_t pick = chosen[blockIdx.y];
    const float best = (pick >= 0 && size_t(pick) < count) ? row[pick] : NAN;
    const size_t per = (count + argmax_chunks - 1) / argmax_chunks, first = blockIdx.x * per, last = std::min(count, first + per);
    float sum = isfinite(best) ? 0.0f : NAN;
    if (isfinite(best)) {
        for (size_t i = first + threadIdx.x; i < last; i += blockDim.x) {
            const float v = row[i];
            if (isnan(v) || v > best) { sum = NAN; break; }
            sum += expf((v - best) * inv_temp);
        }
    }
    __shared__ float shared[256];
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned offset = 128; offset; offset /= 2) {
        if (threadIdx.x < offset) shared[threadIdx.x] += shared[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) sums[blockIdx.y * argmax_chunks + blockIdx.x] = shared[0];
}
__global__ void row_exp_sum_temp_finish(const float* values, size_t count, size_t stride, const int32_t* chosen, const float* sums, float* result) { SD_KERNEL_ACQUIRE;
    if (threadIdx.x) return;
    double sum = 0.0;
    for (unsigned i = 0; i < argmax_chunks; ++i) sum += double(sums[blockIdx.x * argmax_chunks + i]);
    const int32_t pick = chosen[blockIdx.x];
    const float best = (pick >= 0 && size_t(pick) < count) ? values[size_t(blockIdx.x) * stride + pick] : NAN;
    result[2 * blockIdx.x] = best;
    result[2 * blockIdx.x + 1] = (isfinite(best) && isfinite(sum) && sum > 0.0) ? float(sum) : NAN;
}
void row_exp_sum_temp(Device& d, const float* values, size_t rows, size_t count, size_t stride, const int32_t* chosen,
                      float inv_temp_val, const float* inv_temp_dev, float* scratch, float* result) {
    row_exp_sum_temp_chunks<<<dim3(argmax_chunks, unsigned(rows)),256,0,d.stream>>>(values, count, stride, chosen, inv_temp_val, inv_temp_dev, scratch);
    row_exp_sum_temp_finish<<<unsigned(rows),32,0,d.stream>>>(values, count, stride, chosen, scratch, result);
}
// Merge per-shard (peak_logit, z_sum) pairs into global softmax partition sum Z at temperature `inv_temp` (in FP64).
__global__ void head_z_merge(const float* own, const float* other, size_t steps, float inv_temp_val, const float* inv_temp_dev, float* result) { SD_KERNEL_ACQUIRE;
    const size_t row = threadIdx.x;
    if (row >= steps) return;
    const double inv_temp = double(inv_temp_dev ? *inv_temp_dev : inv_temp_val);
    const double m0 = double(own[2 * row]), z0 = double(own[2 * row + 1]);
    double total = z0;
    if (other) {
        const double m1 = double(other[2 * row]), z1 = double(other[2 * row + 1]);
        const double mg = fmax(m0, m1);
        total = (isfinite(m0) && isfinite(m1) && isfinite(z0) && isfinite(z1))
            ? (z0 * exp((m0 - mg) * inv_temp) + z1 * exp((m1 - mg) * inv_temp))
            : double(NAN);
    } else if (!isfinite(m0) || !isfinite(z0)) {
        total = double(NAN);
    }
    result[row] = (isfinite(total) && total > 0.0) ? float(total) : NAN;
}
// The `top` greatest of each row of `count` values, the lower index first on a tie (the order of sampling's candidates: a draw
// among them is the draw among the whole row's when its cut keeps at most `top`), as (value, index) pairs most likely
// first: every chunk's `top` (argmax_chunks blocks a row), then one block a row the chunks'. A wave takes its share's `top`
// in rounds of shuffles alone (each lane's best kept, found again only when taken), the block's first wave the waves'
// (rounds of block-wide bests, two barriers each, took a chunk 42 us).
constexpr unsigned head_top_max = 64, head_top_held = 16;
__device__ __forceinline__ bool top_better(float a, uint32_t ia, float b, uint32_t ib) { return a > b || (a == b && ia < ib); }
// The wave's `top` best of the pairs its lanes hold (unset: -inf at index ~0u), most likely first, written by lane 0.
__device__ void top_wave(float (&values)[head_top_held], uint32_t (&indices)[head_top_held], unsigned top, float* out_values,
                         uint32_t* out_indices) {
    float best = -INFINITY; uint32_t at = ~0u;
    const auto rescan = [&]() {
        best = -INFINITY; at = ~0u;
        #pragma unroll
        for (unsigned i = 0; i < head_top_held; ++i)
            if (top_better(values[i], indices[i], best, at)) { best = values[i]; at = indices[i]; }
    };
    rescan();
    for (unsigned round = 0; round < top; ++round) {
        float value = best; uint32_t index = at;
        for (unsigned offset = 16; offset; offset /= 2) {
            const float other = __shfl_xor(value, offset, 32); const uint32_t other_at = __shfl_xor(index, offset, 32);
            if (top_better(other, other_at, value, index)) { value = other; index = other_at; }
        }
        if (threadIdx.x % 32 == 0) { out_values[round] = value; out_indices[round] = index; }
        if (index != ~0u && at == index) {
            #pragma unroll
            for (unsigned i = 0; i < head_top_held; ++i)
                if (indices[i] == index) { values[i] = -INFINITY; indices[i] = ~0u; }
            rescan();
        }
    }
}
// The block's `top` of `count` pairs (from_values[i], from_indices ? from_indices[i] : first + i), into out: each wave its run's,
// then the first wave the waves'. At most 8 x 32 x head_top_held pairs.
__device__ void top_block(const float* from_values, const uint32_t* from_indices, size_t first, size_t count, unsigned top,
                          float* out_values, uint32_t* out_indices) {
    __shared__ float wave_values[8 * head_top_max];
    __shared__ uint32_t wave_indices[8 * head_top_max];
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32, waves = blockDim.x / 32;
    const size_t share = (count + waves - 1) / waves, begin = std::min(count, size_t(wave) * share), end = std::min(count, begin + share);
    float held[head_top_held]; uint32_t at[head_top_held];
    #pragma unroll
    for (unsigned i = 0; i < head_top_held; ++i) {
        const size_t j = begin + lane + size_t(i) * 32;
        const bool in = j < end;
        held[i] = in ? from_values[j] : -INFINITY;
        at[i] = in ? (from_indices ? from_indices[j] : uint32_t(first + j)) : ~0u;
    }
    top_wave(held, at, top, wave_values + wave * top, wave_indices + wave * top);
    __syncthreads();
    if (wave) return;
    #pragma unroll
    for (unsigned i = 0; i < head_top_held; ++i) {
        const size_t j = lane + size_t(i) * 32;
        const bool in = j < size_t(waves) * top;
        held[i] = in ? wave_values[j] : -INFINITY; at[i] = in ? wave_indices[j] : ~0u;
    }
    top_wave(held, at, top, out_values, out_indices);
}
constexpr unsigned head_top_blocks = 256;
constexpr size_t head_top_row_scratch = 128 + size_t(head_top_max) * head_top_max * 2;

// 256-thread descending bitonic sort by `top_better` (non-NaN values; sentinels are (-INFINITY, ~0u)).
__device__ __forceinline__ void top_bitonic_256(float (&sv)[256], uint32_t (&si)[256]) {
    const unsigned t = threadIdx.x;
    for (unsigned k = 2; k <= 256; k <<= 1) {
        for (unsigned j = k >> 1; j > 0; j >>= 1) {
            const unsigned partner = t ^ j;
            if (partner > t) {
                const bool want_desc = (t & k) == 0;
                const float vt = sv[t], vp = sv[partner];
                const uint32_t it = si[t], ip = si[partner];
                const bool swap = want_desc ? top_better(vp, ip, vt, it) : top_better(vt, it, vp, ip);
                if (swap) { sv[t] = vp; si[t] = ip; sv[partner] = vt; si[partner] = it; }
            }
            __syncthreads();
        }
    }
}

// 256-thread exclusive prefix sum of a 0/1 flag across 8 32-lane waves.
__device__ __forceinline__ unsigned top_prefix_256(unsigned flag, unsigned& total_out) {
    const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    unsigned val = flag;
    for (unsigned off = 1; off < 32; off <<= 1) {
        const unsigned prev = __shfl_up(val, off, 32);
        if (lane >= off) val += prev;
    }
    __shared__ unsigned wsum[8];
    if (lane == 31) wsum[wave] = val;
    __syncthreads();
    if (wave == 0) {
        unsigned wt = lane < 8 ? wsum[lane] : 0u;
        for (unsigned off = 1; off < 8; off <<= 1) {
            const unsigned prev = __shfl_up(wt, off, 32);
            if (lane >= off) wt += prev;
        }
        if (lane < 8) wsum[lane] = wt;
    }
    __syncthreads();
    total_out = wsum[7];
    const unsigned res = (wave > 0 ? wsum[wave - 1] : 0u) + val - flag;
    __syncthreads();
    return res;
}

__global__ void __launch_bounds__(256) row_top_small(const float* values, size_t count, size_t stride, unsigned top,
                                                     float* result, int32_t* chosen_out) { SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const unsigned t = threadIdx.x;
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    float v = -INFINITY;
    uint32_t idx = ~0u;
    if (t < count) {
        const float x = values[row * stride + t];
        if (!isnan(x)) { v = x; idx = uint32_t(t); }
    }
    sv[t] = v; si[t] = idx;
    __syncthreads();
    top_bitonic_256(sv, si);
    float* out = result + row * 2 * top;
    uint32_t* out_idx = reinterpret_cast<uint32_t*>(out + top);
    if (t < top) { out[t] = sv[t]; out_idx[t] = si[t]; }
    if (t == 0 && chosen_out) chosen_out[row] = int32_t(si[0]);
}

// Pass 1: find each of the 256 chunks' single maximum (value, index) per row.
__global__ void __launch_bounds__(256) row_top_blockmax(const float* values, size_t count, size_t stride, float* scratch) { SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.y, b = blockIdx.x;
    const float* r = values + row * stride;
    const size_t per = (count + head_top_blocks - 1) / head_top_blocks;
    const size_t first = std::min(count, b * per), last = std::min(count, first + per);
    float best = -INFINITY; uint32_t index = ~0u;
    for (size_t i = first + threadIdx.x; i < last; i += 256) {
        const float v = r[i];
        if (top_better(v, uint32_t(i), best, index)) { best = v; index = uint32_t(i); }
    }
    __shared__ float sv[256]; __shared__ uint32_t si[256];
    argmax_reduce(best, index, sv, si);
    if (threadIdx.x == 0) {
        float* row_s = scratch + row * head_top_row_scratch;
        float* bmax = row_s + 128;
        uint32_t* bidx = reinterpret_cast<uint32_t*>(row_s + 128 + size_t(head_top_max) * head_top_max);
        bmax[b] = best; bidx[b] = index;
    }
}

// Pass 2: find the `top`-th largest chunk maximum `tau` (exact lower bound for the global top-`top`)
// and record the at most `top` active chunks: every chunk with max > tau, plus the first `top - gt_count`
// chunks (in index order) with max == tau.
__global__ void __launch_bounds__(256) row_top_threshold(unsigned top, float* scratch) { SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const unsigned t = threadIdx.x;
    float* row_s = scratch + row * head_top_row_scratch;
    uint32_t* meta = reinterpret_cast<uint32_t*>(row_s);
    const float* bmax = row_s + 128;
    const uint32_t* bidx = reinterpret_cast<uint32_t*>(row_s + 128 + size_t(head_top_max) * head_top_max);
    const float orig_v = bmax[t];
    const uint32_t orig_i = bidx[t];
    __shared__ float sv[256]; __shared__ uint32_t si[256];
    sv[t] = orig_v; si[t] = orig_i;
    __syncthreads();
    top_bitonic_256(sv, si);
    const float tau = sv[top - 1];
    const bool valid = orig_i != ~0u;
    const bool is_gt = valid && (orig_v > tau);
    const bool is_eq = valid && (orig_v == tau);
    unsigned gt_total = 0, eq_total = 0, active_total = 0;
    (void)top_prefix_256(is_gt ? 1u : 0u, gt_total);
    const unsigned eq_rank = top_prefix_256(is_eq ? 1u : 0u, eq_total);
    const bool active = is_gt || (is_eq && gt_total < top && eq_rank < (top - gt_total));
    const unsigned out_pos = top_prefix_256(active ? 1u : 0u, active_total);
    if (active) meta[4 + out_pos] = t;
    if (t == 0) {
        meta[0] = active_total;
        meta[1] = __float_as_uint(tau);
        meta[2] = 0u;
    }
}

// Pass 3: scan only the `<= top` active chunks, collecting all elements `>= tau` (at most `top` per chunk,
// falling back to `top_block` only if a single chunk has more than `top` elements `>= tau`).
__global__ void __launch_bounds__(256) row_top_filter(const float* values, size_t count, size_t stride, unsigned top, float* scratch) { SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.y;
    float* row_s = scratch + row * head_top_row_scratch;
    uint32_t* meta = reinterpret_cast<uint32_t*>(row_s);
    const uint32_t active_total = meta[0];
    if (blockIdx.x >= active_total) return;
    const uint32_t b = meta[4 + blockIdx.x];
    const float tau = __uint_as_float(meta[1]);
    const float* r = values + row * stride;
    const size_t per = (count + head_top_blocks - 1) / head_top_blocks;
    const size_t first = std::min(count, size_t(b) * per), last = std::min(count, first + per);
    __shared__ uint32_t blk_cnt;
    __shared__ float blk_v[head_top_max];
    __shared__ uint32_t blk_i[head_top_max];
    __shared__ uint32_t base;
    if (threadIdx.x == 0) blk_cnt = 0u;
    __syncthreads();
    for (size_t i = first + threadIdx.x; i < last; i += 256) {
        const float v = r[i];
        if (v >= tau) {
            const uint32_t pos = atomicAdd(&blk_cnt, 1u);
            if (pos < head_top_max) { blk_v[pos] = v; blk_i[pos] = uint32_t(i); }
        }
    }
    __syncthreads();
    uint32_t emit = blk_cnt;
    if (emit > top) {
        top_block(r + first, nullptr, first, last - first, top, blk_v, blk_i);
        emit = top;
        __syncthreads();
    }
    if (emit == 0) return;
    if (threadIdx.x == 0) base = atomicAdd(&meta[2], emit);
    __syncthreads();
    float* cand_v = row_s + 128;
    uint32_t* cand_i = reinterpret_cast<uint32_t*>(row_s + 128 + size_t(head_top_max) * head_top_max);
    if (threadIdx.x < emit) {
        cand_v[base + threadIdx.x] = blk_v[threadIdx.x];
        cand_i[base + threadIdx.x] = blk_i[threadIdx.x];
    }
}

// Pass 4: sort the collected candidates (typically ~74 <= 256 via one bitonic sort; fallback to `top_block` up to 4096)
// and optionally emit the top-1 argmax into `chosen_out`.
__global__ void __launch_bounds__(256) row_top_finish(unsigned top, float* scratch, float* result, int32_t* chosen_out) { SD_KERNEL_ACQUIRE;
    const size_t row = blockIdx.x;
    const unsigned t = threadIdx.x;
    float* row_s = scratch + row * head_top_row_scratch;
    const uint32_t n = reinterpret_cast<const uint32_t*>(row_s)[2];
    const float* cand_v = row_s + 128;
    const uint32_t* cand_i = reinterpret_cast<const uint32_t*>(row_s + 128 + size_t(head_top_max) * head_top_max);
    float* out = result + row * 2 * top;
    uint32_t* out_idx = reinterpret_cast<uint32_t*>(out + top);
    if (n <= 256u) {
        __shared__ float sv[256]; __shared__ uint32_t si[256];
        sv[t] = t < n ? cand_v[t] : -INFINITY;
        si[t] = t < n ? cand_i[t] : ~0u;
        __syncthreads();
        top_bitonic_256(sv, si);
        if (t < top) { out[t] = sv[t]; out_idx[t] = si[t]; }
        if (t == 0 && chosen_out) chosen_out[row] = int32_t(si[0]);
    } else {
        top_block(cand_v, cand_i, 0, n, top, out, out_idx);
        __syncthreads();
        if (t == 0 && chosen_out) chosen_out[row] = int32_t(out_idx[0]);
    }
}
// The two halves' `top` pairs of each row (the peer's rows [0, split), this device's from split on) as one row's: one wave.
// (this device's rows are the head's from `first`, then the tokens of `extra_tokens`, a draft's vocabulary)
__global__ void __launch_bounds__(32) head_top_merge(const float* own, const float* peer, uint32_t first, uint32_t own_rows, const int32_t* extra_tokens,
                                                     unsigned top, float* result) {
    const size_t row = blockIdx.x;
    const float* low = peer + row * 2 * top; const float* high = own + row * 2 * top;
    float held[head_top_held]; uint32_t at[head_top_held];
    #pragma unroll
    for (unsigned i = 0; i < head_top_held; ++i) {
        const size_t index = threadIdx.x + size_t(i) * 32;
        held[i] = -INFINITY; at[i] = ~0u;
        if (index < top) { held[i] = low[index]; at[i] = __float_as_uint(low[top + index]); }
        else if (index < 2 * size_t(top)) {
            const uint32_t row_at = __float_as_uint(high[index]);
            held[i] = high[index - top]; at[i] = row_at < own_rows ? row_at + first : uint32_t(extra_tokens[row_at - own_rows]);
        }
    }
    float* out = result + row * 2 * top;
    top_wave(held, at, top, out, reinterpret_cast<uint32_t*>(out + top));
}
// Each row's `top` pairs into result: `top` values, then `top` indices (bits); scratch: rows x head_top_row_scratch words.
// When `chosen_out` is non-null, also writes each row's exact top-1 argmax index (avoiding a separate row_argmax pass).
void row_top(Device& d, const float* values, size_t rows, size_t count, size_t stride, unsigned top, float* scratch, float* result,
             int32_t* chosen_out = nullptr) {
    if (!top || top > head_top_max || (count + head_top_blocks - 1) / head_top_blocks > 256 * head_top_held)
        throw std::runtime_error("invalid Straydog row top");
    if (count <= head_top_blocks) {
        row_top_small<<<unsigned(rows), 256, 0, d.stream>>>(values, count, stride, top, result, chosen_out);
        return;
    }
    row_top_blockmax<<<dim3(head_top_blocks, unsigned(rows)), 256, 0, d.stream>>>(values, count, stride, scratch);
    row_top_threshold<<<unsigned(rows), 256, 0, d.stream>>>(top, scratch);
    row_top_filter<<<dim3(top, unsigned(rows)), 256, 0, d.stream>>>(values, count, stride, top, scratch);
    row_top_finish<<<unsigned(rows), 256, 0, d.stream>>>(top, scratch, result, chosen_out);
}
// Single-block fused argmax + exp-sum for reduced draft heads (<= 65536 rows: eliminates 2-pass launch & inter-kernel gap).
__global__ void __launch_bounds__(1024) draft_argmax_exp_single(const float* row, size_t count, float* out, bool for_peer) { SD_KERNEL_ACQUIRE;
    const unsigned t = threadIdx.x, lane = t & 31u, wave = t >> 5;
    float best = -INFINITY; uint32_t index = UINT32_MAX;
    for (size_t i = t; i < count; i += 1024) {
        const float v = row[i];
        if (v > best || (v == best && uint32_t(i) < index)) { best = v; index = uint32_t(i); }
    }
    for (unsigned off = 16; off; off >>= 1) {
        const float ov = __shfl_xor(best, off, 32); const uint32_t oi = __shfl_xor(index, off, 32);
        if (ov > best || (ov == best && oi < index)) { best = ov; index = oi; }
    }
    __shared__ float wv[32]; __shared__ uint32_t wi[32]; __shared__ float ws[32];
    if (lane == 0) { wv[wave] = best; wi[wave] = index; }
    __syncthreads();
    if (wave == 0) {
        float bv = wv[lane]; uint32_t bi = wi[lane];
        for (unsigned off = 16; off; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32); const uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[0] = bv; wi[0] = bi; }
    }
    __syncthreads();
    const float top = wv[0];
    float esum = 0.0f;
    for (size_t i = t; i < count; i += 1024) esum += expf(row[i] - top);
    for (unsigned off = 16; off; off >>= 1) esum += __shfl_xor(esum, off, 32);
    if (lane == 0) ws[wave] = esum;
    __syncthreads();
    if (wave == 0) {
        float tot = ws[lane];
        for (unsigned off = 16; off; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0) {
            if (for_peer) {
                out[0] = top; out[1] = __int_as_float(int32_t(wi[0]));
                out[16] = top; out[17] = tot;
            } else {
                out[0] = top; out[1] = tot; out[2] = __int_as_float(int32_t(wi[0]));
            }
        }
    }
}
// Single-row fused argmax + exp-sum for draft_head (replaces row_argmax_chunks/finish + head_part + row_exp_sum_chunks/finish).
__global__ void __launch_bounds__(256) draft_argmax_exp_chunks(const float* row, size_t count, float* best_values,
                                                               uint32_t* best_indices, float* exp_sums) { SD_KERNEL_ACQUIRE;
    const size_t per = (count + argmax_chunks - 1) / argmax_chunks;
    const size_t first = size_t(blockIdx.x) * per, last = std::min(count, first + per);
    float best = -INFINITY; uint32_t index = UINT32_MAX;
    for (size_t i = first + threadIdx.x; i < last; i += 256) {
        const float v = row[i];
        if (v > best || (v == best && uint32_t(i) < index)) { best = v; index = uint32_t(i); }
    }
    __shared__ float sv[256]; __shared__ uint32_t si[256];
    argmax_reduce(best, index, sv, si);
    const float blk_max = sv[0];
    float esum = 0.0f;
    for (size_t i = first + threadIdx.x; i < last; i += 256) esum += expf(row[i] - blk_max);
    for (unsigned off = 16; off; off >>= 1) esum += __shfl_xor(esum, off, 32);
    __shared__ float ws[8];
    if ((threadIdx.x & 31u) == 0) ws[threadIdx.x >> 5] = esum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += ws[i];
        best_values[blockIdx.x] = blk_max;
        best_indices[blockIdx.x] = si[0];
        exp_sums[blockIdx.x] = tot;
    }
}
__global__ void __launch_bounds__(64) draft_argmax_exp_finish(const float* best_values, const uint32_t* best_indices,
                                                              const float* exp_sums, float* out, bool for_peer) { SD_KERNEL_ACQUIRE;
    const unsigned t = threadIdx.x;
    __shared__ float sv[64]; __shared__ uint32_t si[64]; __shared__ float se[64];
    sv[t] = best_values[t]; si[t] = best_indices[t]; se[t] = exp_sums[t];
    __syncthreads();
    for (unsigned off = 32; off; off >>= 1) {
        if (t < off) {
            const float ov = sv[t + off]; const uint32_t oi = si[t + off];
            if (ov > sv[t] || (ov == sv[t] && oi < si[t])) { sv[t] = ov; si[t] = oi; }
        }
        __syncthreads();
    }
    const float top = sv[0];
    se[t] = se[t] * expf(best_values[t] - top);
    __syncthreads();
    for (unsigned off = 32; off; off >>= 1) {
        if (t < off) se[t] += se[t + off];
        __syncthreads();
    }
    if (t == 0) {
        if (for_peer) {
            out[0] = top; out[1] = __int_as_float(int32_t(si[0]));
            out[16] = top; out[17] = se[0];
        } else {
            out[0] = top; out[1] = se[0]; out[2] = __int_as_float(int32_t(si[0]));
        }
    }
}
__global__ void __launch_bounds__(32) draft_head_merge(const float* own, const float* peer, size_t split, size_t own_rows,
                                                       const int32_t* extra_tokens, const uint32_t* counters, uint32_t* packed_out) { SD_KERNEL_ACQUIRE;
    if (threadIdx.x < 8u) packed_out[threadIdx.x] = counters[threadIdx.x];
    if (threadIdx.x) return;
    const float own_val = own[0], own_sum = own[1];
    const int32_t own_pick = __float_as_int(own[2]);
    const float peer_val = peer[0], peer_sum = peer[17];
    const int32_t peer_pick = __float_as_int(peer[1]);
    const int32_t own_tok = size_t(own_pick) < own_rows ? int32_t(split) + own_pick : extra_tokens[size_t(own_pick) - own_rows];
    const int32_t tok = peer_val >= own_val ? peer_pick : own_tok;
    const float top = fmaxf(own_val, peer_val);
    const float denom = own_sum * expf(own_val - top) + peer_sum * expf(peer_val - top);
    packed_out[8] = uint32_t(tok);
    packed_out[9] = __float_as_uint(1.0f / denom);
}

// The top token's probability from the (logit, sum) pairs of the head, or of both halves.
__global__ void head_confidence(const float* own, const float* other, size_t steps, float* result) {
    const size_t row = threadIdx.x;
    if (row >= steps) return;
    float best = own[2 * row], sum = own[2 * row + 1];
    if (other) {
        const float peer = other[2 * row], top = fmaxf(best, peer);
        sum = sum * expf(best - top) + other[2 * row + 1] * expf(peer - top);
    }
    result[row] = 1.0f / sum;
}

// HyperConnection mix (norm, down, up) and the vocabulary head for up to eight rows,
// each with the one-row arithmetic; returns the first maximum of every row and, when
// asked, its probability (drafts stop at an unlikely one).
// The rows come from the host (`input`) or, when that is null, from device memory (`source`).
// With `top` (at most head_top_max), each row's `top` greatest logits and their tokens (row_top) come back in `best`.
constexpr size_t head_top_floats = verify_max * 2 * head_top_max + verify_max * head_top_row_scratch;
constexpr size_t qwen_head_top_floats = qwen_verify_max * 2 * head_top_max + qwen_verify_max * head_top_row_scratch;
// Diagnostics and their cleanup restore the caller's device with checked errors.
template <class Function>
void head_on_device(int ordinal, Function&& work) {
    int current = 0;
    check(hipGetDevice(&current));
    if (current != ordinal) check(hipSetDevice(ordinal));
    std::exception_ptr failure;
    try { work(); } catch (...) { failure = std::current_exception(); }
    if (current != ordinal) check(hipSetDevice(current));
    if (failure) std::rethrow_exception(failure);
}

// Events exist only for explicit diagnostics, outside capture, on their owning GPU.
class HeadEventTimer {
public:
    HeadEventTimer(Device& d, bool enabled) : d_(d), stream_(d.stream) {
        if (!enabled) return;
        try {
            head_on_device(d_.ordinal, [&]() {
                check(d_.head_timing_error);
                hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
                check(hipStreamIsCapturing(stream_, &capture));
                if (d_.op_recording || capture != hipStreamCaptureStatusNone)
                    throw std::runtime_error("head timing requires an uncaptured stream");
                check(hipEventCreate(&start_));
                check(hipEventCreate(&stop_));
            });
        } catch (...) { release(); throw; }
    }
    ~HeadEventTimer() { release(); }
    HeadEventTimer(const HeadEventTimer&) = delete;
    HeadEventTimer& operator=(const HeadEventTimer&) = delete;
    void begin() {
        if (start_) head_on_device(d_.ordinal, [&]() { check(hipEventRecord(start_, stream_)); });
    }
    void end() {
        if (stop_) head_on_device(d_.ordinal, [&]() { check(hipEventRecord(stop_, stream_)); });
    }
    double milliseconds() {
        if (!stop_) return 0;
        float elapsed = 0;
        head_on_device(d_.ordinal, [&]() {
            check(hipEventSynchronize(stop_));
            check(hipEventElapsedTime(&elapsed, start_, stop_));
        });
        return double(elapsed);
    }
    void close() { check(release()); }
private:
    Device& d_;
    hipStream_t stream_;
    hipEvent_t start_ = nullptr, stop_ = nullptr;
    hipError_t release() noexcept {
        if (!start_ && !stop_) return hipSuccess;
        hipError_t first = hipSuccess;
        auto note = [&](hipError_t error) {
            if (error != hipSuccess) {
                if (first == hipSuccess) first = error;
                if (d_.head_timing_error == hipSuccess) d_.head_timing_error = error;
            }
        };
        int previous = -1;
        const hipError_t current = hipGetDevice(&previous);
        note(current);
        const hipError_t selected = hipSetDevice(d_.ordinal);
        note(selected);
        if (selected == hipSuccess) {
            if (start_) note(hipEventDestroy(start_));
            if (stop_) note(hipEventDestroy(stop_));
        }
        if (current == hipSuccess && previous != d_.ordinal) note(hipSetDevice(previous));
        start_ = stop_ = nullptr;
        return first;
    }
};

// The launches of a head or of a drafter's prologue as one cached graph where that is cheaper to issue: a CUDA build's, outside a capture
// and with no phase marks in them (a mark is an event of the profile's own). Each is eight to twelve launches of small kernels between two
// waits of the host: on a host whose cores are shared and slow a launch costs 12 us to issue and a graph's replay 10 us whatever it holds
// (two RTX 3090: about fifty such launches a pass of the pipeline). A HIP build issues them as it did.
template<class Function>
void run_small_graph(Device& d, const char* tag, void* const* dependencies, size_t count, size_t variant, Function&& submit) {
#if !defined(__HIPCC__)
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(d.stream, &capture));
    if (capture == cudaStreamCaptureStatusNone && !d.phase_on) { run_graph(d, tag, dependencies, count, variant, submit); return; }
#else
    (void)d; (void)tag; (void)dependencies; (void)count; (void)variant;
#endif
    submit();
}

// A head's graph holds the count of a draft vocabulary's extra rows: when that count has changed, the graphs of the same head at the counts
// before are dropped, so that a long conversation's heads (a token past the vocabulary's first rows noted now and then) do not fill the
// device's graph cache, which the layers' graphs share.
constexpr size_t output_head_extras_at = size_t(1) << 15, output_head_extras_bits = size_t(0x7fff) * output_head_extras_at;
constexpr size_t head_peer_payload_off = 256;
inline void output_head_forget(Device& d, size_t variant, const char* prefix = "output-head") {
#if !defined(__HIPCC__)
    const std::string tag(prefix);
    for (auto graph = d.graphs.begin(); graph != d.graphs.end();) {
        size_t held = 0;
        if (graph->first.size() >= tag.size() + sizeof(held) && graph->first.compare(0, tag.size(), tag) == 0) {
            std::memcpy(&held, graph->first.data() + tag.size(), sizeof(held));
            if (held != variant && (held & ~output_head_extras_bits) == (variant & ~output_head_extras_bits)) {
                check(hipStreamSynchronize(d.stream));
                check(hipGraphExecDestroy(graph->second.executable));
                check(hipGraphDestroy(graph->second.graph));
                graph = d.graphs.erase(graph);
                continue;
            }
        }
        ++graph;
    }
#else
    (void)d; (void)variant; (void)prefix;
#endif
}

// Output-head (`output.weight`) LoRA kernels: `y[s, tok] += sum_{r=0}^{rank-1} (mixed[s] . A_scaled[r]) * B_T[r, tok]`.
// `head_lora_a_kernel` reduces over `hidden` with a fixed tree independent of `steps` (0-ULP V=1 vs V=2..8 parity).
// `head_lora_b_kernel` reads each `B_T[r, tok]` ONCE across all `STEPS` rows in registers (1x bandwidth for V=1..8, 0-ULP parity).
constexpr size_t head_lora_rank_max = 64;

__global__ void __launch_bounds__(256) head_lora_a_kernel(
    const float* __restrict__ mixed, size_t mixed_stride,
    const float* __restrict__ a, size_t hidden, size_t rank, float* __restrict__ t_out) {
    SD_KERNEL_ACQUIRE;
    const size_t r = blockIdx.x;
    const size_t s = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const float* x = mixed + s * mixed_stride;
    const float* ar = a + r * hidden;
    float sum = 0.0f;
    for (size_t k = tid; k < hidden; k += 256) {
        sum = fmaf(x[k], ar[k], sum);
    }
    sum = wave_reduce_add<32>(sum);
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? warp_sums[lane] : 0.0f;
        v = wave_reduce_add<8>(v);
        if (lane == 0) t_out[s * rank + r] = v;
    }
}

template<bool B_F16, int STEPS>
__global__ void __launch_bounds__(256) head_lora_b_kernel(
    const float* __restrict__ t_in, const void* __restrict__ b_data,
    size_t rank, size_t b_stride, size_t row_offset, size_t main_rows,
    size_t extra_rows, const int32_t* __restrict__ extra_tokens,
    float* __restrict__ logits, size_t out_stride) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= main_rows + extra_rows) return;
    const int32_t tok = (i < main_rows) ? int32_t(row_offset + i) : extra_tokens[i - main_rows];
    if (tok < 0 || size_t(tok) >= b_stride) return;
    const size_t col = size_t(tok);
    const __half* b16 = B_F16 ? static_cast<const __half*>(b_data) : nullptr;
    const float* b32 = B_F16 ? nullptr : static_cast<const float*>(b_data);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (size_t r = 0; r < rank; ++r) {
        const float bv = B_F16 ? __half2float(b16[r * b_stride + col]) : b32[r * b_stride + col];
        a0 = fmaf(t_in[0 * rank + r], bv, a0);
        if constexpr (STEPS > 1) a1 = fmaf(t_in[1 * rank + r], bv, a1);
        if constexpr (STEPS > 2) a2 = fmaf(t_in[2 * rank + r], bv, a2);
        if constexpr (STEPS > 3) a3 = fmaf(t_in[3 * rank + r], bv, a3);
        if constexpr (STEPS > 4) a4 = fmaf(t_in[4 * rank + r], bv, a4);
        if constexpr (STEPS > 5) a5 = fmaf(t_in[5 * rank + r], bv, a5);
        if constexpr (STEPS > 6) a6 = fmaf(t_in[6 * rank + r], bv, a6);
        if constexpr (STEPS > 7) a7 = fmaf(t_in[7 * rank + r], bv, a7);
    }
    logits[0 * out_stride + i] += a0;
    if constexpr (STEPS > 1) logits[1 * out_stride + i] += a1;
    if constexpr (STEPS > 2) logits[2 * out_stride + i] += a2;
    if constexpr (STEPS > 3) logits[3 * out_stride + i] += a3;
    if constexpr (STEPS > 4) logits[4 * out_stride + i] += a4;
    if constexpr (STEPS > 5) logits[5 * out_stride + i] += a5;
    if constexpr (STEPS > 6) logits[6 * out_stride + i] += a6;
    if constexpr (STEPS > 7) logits[7 * out_stride + i] += a7;
}

template<bool B_F16>
void launch_head_lora_b(Device& d, const float* t_ptr, size_t steps, size_t row_offset, size_t main_rows,
                        size_t extra_rows, const int32_t* extra_tokens, float* logits, size_t out_stride) {
    const unsigned blocks = unsigned((main_rows + extra_rows + 255) / 256);
    if (!blocks) return;
    const auto& l = d.head_lora;
    switch (steps) {
        case 1: head_lora_b_kernel<B_F16, 1><<<blocks, 256, 0, d.stream>>>(t_ptr, l.b, l.rank, l.b_stride, row_offset, main_rows, extra_rows, extra_tokens, logits, out_stride); break;
        case 2: head_lora_b_kernel<B_F16, 2><<<blocks, 256, 0, d.stream>>>(t_ptr, l.b, l.rank, l.b_stride, row_offset, main_rows, extra_rows, extra_tokens, logits, out_stride); break;
        case 3: head_lora_b_kernel<B_F16, 3><<<blocks, 256, 0, d.stream>>>(t_ptr, l.b, l.rank, l.b_stride, row_offset, main_rows, extra_rows, extra_tokens, logits, out_stride); break;
        case 4: head_lora_b_kernel<B_F16, 4><<<blocks, 256, 0, d.stream>>>(t_ptr, l.b, l.rank, l.b_stride, row_offset, main_rows, extra_rows, extra_tokens, logits, out_stride); break;
        case 5: head_lora_b_kernel<B_F16, 5><<<blocks, 256, 0, d.stream>>>(t_ptr, l.b, l.rank, l.b_stride, row_offset, main_rows, extra_rows, extra_tokens, logits, out_stride); break;
        case 6: head_lora_b_kernel<B_F16, 6><<<blocks, 256, 0, d.stream>>>(t_ptr, l.b, l.rank, l.b_stride, row_offset, main_rows, extra_rows, extra_tokens, logits, out_stride); break;
        case 7: head_lora_b_kernel<B_F16, 7><<<blocks, 256, 0, d.stream>>>(t_ptr, l.b, l.rank, l.b_stride, row_offset, main_rows, extra_rows, extra_tokens, logits, out_stride); break;
        case 8: head_lora_b_kernel<B_F16, 8><<<blocks, 256, 0, d.stream>>>(t_ptr, l.b, l.rank, l.b_stride, row_offset, main_rows, extra_rows, extra_tokens, logits, out_stride); break;
        default: throw std::runtime_error("invalid Straydog head LoRA steps");
    }
}

void apply_head_lora(Device& d, const float* mixed, size_t mixed_stride, float* logits, size_t out_stride,
                     size_t steps, size_t hidden, size_t row_offset, size_t main_rows,
                     size_t extra_rows = 0, const int32_t* extra_tokens = nullptr) {
    const auto& l = d.head_lora;
    if (!l.rank) return;
    if (steps == 0 || steps > qwen_verify_max || l.rank > head_lora_rank_max || !l.a || !l.b || !l.t ||
        l.hidden != hidden || row_offset + main_rows > l.b_stride ||
        (extra_rows && (!extra_tokens || l.b_stride != l.vocab)))
        throw std::runtime_error("invalid Straydog head LoRA state");
    head_lora_a_kernel<<<dim3(unsigned(l.rank), unsigned(steps)), 256, 0, d.stream>>>(
        mixed, mixed_stride, l.a, hidden, l.rank, l.t);
    auto dispatch_b = [&](const float* t_ptr, size_t chunk, float* out_ptr) {
        if (l.b_f16) launch_head_lora_b<true>(d, t_ptr, chunk, row_offset, main_rows, extra_rows, extra_tokens, out_ptr, out_stride);
        else launch_head_lora_b<false>(d, t_ptr, chunk, row_offset, main_rows, extra_rows, extra_tokens, out_ptr, out_stride);
    };
    for (size_t off = 0; off < steps; off += 8) {
        const size_t chunk = std::min<size_t>(8, steps - off);
        dispatch_b(l.t + off * l.rank, chunk, logits + off * out_stride);
    }
}

__global__ void __launch_bounds__(256) head_mask_unused(float* logits, size_t steps, size_t stride, size_t vocabulary,
                                                        const int32_t* extra_tokens, size_t extra_read) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < extra_read && extra_tokens[i] < 0) {
        for (size_t s = 0; s < steps; ++s) logits[s * stride + vocabulary + i] = -INFINITY;
    }
}
__global__ void __launch_bounds__(64) head_extra_tokens(int32_t* chosen, float* ranked, uint32_t steps, uint32_t rows, const int32_t* extra_tokens,
                                                        uint32_t extra_count, unsigned top) {
    const uint32_t row = blockIdx.x;
    if (row >= steps) return;
    if (threadIdx.x == 0) {
        const uint32_t pick = uint32_t(chosen[row]);
        if (pick >= rows && pick - rows < extra_count) chosen[row] = extra_tokens[pick - rows];
    }
    if (threadIdx.x < top) {
        uint32_t* at = reinterpret_cast<uint32_t*>(ranked + size_t(row) * 2 * top + top) + threadIdx.x;
        if (*at >= rows && *at - rows < extra_count) *at = uint32_t(extra_tokens[*at - rows]);
    }
}
// `source` rows on the device (rather than `input`'s on the host) come back in `rows` when asked, with the tokens.
// `allocated` (a draft's vocabulary on one device, draft_head): the head's rows the allocation holds, where `vocabulary` rows of it are read.
// `extras` (a draft's vocabulary on one device as well): `extra_count` more rows, of the tokens `extra_tokens`, read after the head's first
// `vocabulary` rows; the tokens and the top pairs that fall among them come back as those tokens. No logits with them.
// (An index past the rows read is no row's: the choice of a step whose scores are all NaN, and a top pair that was not filled, stay as they
// are. Equal scores among the extras fall to the one added first, where the whole head's fall to the lower token, and an extra's score is
// summed in the lanes its few rows give it: this head's tokens are a draft's guesses, which the verification's whole head decides.)
template<class M>
void output_head(Device& d, void* const* pointers, const int* kinds, size_t steps, size_t vocabulary,
                 const float* input, int32_t* tokens, float* logits, float* confidence, const float* source = nullptr,
                 unsigned top_count = 0, float* best = nullptr, float* rows_out = nullptr, size_t allocated = 0,
                 bool draft_timing = false, const uint8_t* extras = nullptr, size_t extra_count = 0, const int32_t* extra_tokens = nullptr,
                 float inv_temp = 0.0f, float* z_out = nullptr) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    constexpr size_t VMAX = verify_max_for<M>();
    constexpr size_t TOP_FLOATS = qwen_head_top_floats;
#if !defined(__HIPCC__)
    // Bucket extra rows to 1024-row steps on CUDA so growing dynamic draft vocabulary tokens does not
    // invalidate and re-capture the output-head CUDA graph on every new token. Unused trailing slots hold -1
    // in `extra_tokens` and are masked to -INFINITY before argmax / softmax / top-k.
    const size_t extra_read = extra_count && d.draft_extra_capacity >= extra_count
        ? std::min(d.draft_extra_capacity, ((extra_count + 1023) / 1024) * 1024)
        : extra_count;
#else
    const size_t extra_read = extra_count;
#endif
    const size_t read = vocabulary + extra_read;
    const bool want_z = z_out != nullptr;
    if (!steps || steps > VMAX || (!input && !source) || !tokens || !vocabulary)
        throw std::runtime_error("invalid Straydog output head");
    // Chunk full-logits calls (> 16 rows) or calls exceeding d.output_capacity into <= 16-row slices.
    if ((logits && steps > 16) || (steps > 16 && steps * read > d.output_capacity)) {
        for (size_t off = 0; off < steps; off += 16) {
            const size_t chunk = std::min<size_t>(16, steps - off);
            output_head<M>(
                d, pointers, kinds, chunk, vocabulary,
                input ? input + off * S : nullptr,
                tokens + off,
                logits ? logits + off * vocabulary : nullptr,
                confidence ? confidence + off : nullptr,
                source ? source + off * S : nullptr,
                top_count,
                best ? best + off * 2 * top_count : nullptr,
                rows_out ? rows_out + off * S : nullptr,
                allocated, draft_timing, extras, extra_count, extra_tokens,
                inv_temp, z_out ? z_out + off : nullptr);
        }
        return;
    }
    if (steps * read > d.output_capacity ||
        steps * (S + H + 4) + 2 * VMAX * argmax_chunks + 4 * VMAX + TOP_FLOATS > d.input_capacity ||
        top_count > head_top_max || (top_count && !best) || (extra_count && (!extras || !extra_tokens || logits)) ||
        extra_read > 0x7fffu ||
        (want_z && (!top_count || confidence || logits || extra_count || !(inv_temp > 0.0f) || !std::isfinite(inv_temp))) ||
        (!want_z && inv_temp != 0.0f))
        throw std::runtime_error("invalid Straydog output head");
    Matrix hc[4];
    hc_operands<M>(pointers, kinds, hc);
    const Matrix head{static_cast<const uint8_t*>(pointers[3]),matrix_row_bytes(kinds[3],H),vocabulary,H,0,0,0,kinds[3]};
    for (size_t i = 0; i < 3; ++i) {
        auto found = d.allocations.find(pointers[i]);
        if (found == d.allocations.end() || found->second != hc[i].rows * hc[i].row_bytes) throw std::runtime_error("invalid head operand");
    }
    auto found = d.allocations.find(pointers[3]);
    if (found == d.allocations.end() || found->second != (allocated ? allocated : vocabulary) * head.row_bytes) throw std::runtime_error("invalid head operand");
    const bool timed = draft_timing && d.head_timing_enabled;
    HeadEventTimer total_time(d, timed), projection_time(d, timed);
    float* rows = d.input; float* mixed = rows + steps * S;
    float* partial = mixed + steps * (H + 4);
    auto* chosen = reinterpret_cast<int32_t*>(partial + 2 * VMAX * argmax_chunks);
    const float* hc_in = input ? rows : source;
    if (input) upload(d, rows, input, steps * S * 4);
    float* top = reinterpret_cast<float*>(chosen + VMAX);
    float* inv_temp_dev = top + 3 * VMAX;
    if (want_z) upload(d, inv_temp_dev, &inv_temp, sizeof(float));
    float* ranked = top + 4 * VMAX;
    const Matrix own[2] = {head, {extras, head.row_bytes, extra_read, H, 0, vocabulary, 0, kinds[3]}};
    auto launches = [&]() {
        hc_decode_qwen<M>(d, hc, false, hc_in, d.output, mixed, steps, H + 4);
        total_time.begin(); projection_time.begin();
        gemv_qwen(d, own, extra_read ? 2 : 1, mixed, d.output, steps, H + 4, read);
        apply_head_lora(d, mixed, H + 4, d.output, read, steps, H, 0, vocabulary, extra_read, extra_tokens);
        projection_time.end();
#if !defined(__HIPCC__)
        if (extra_read) head_mask_unused<<<unsigned((extra_read + 255) / 256), 256, 0, d.stream>>>(
            d.output, steps, read, vocabulary, extra_tokens, extra_read);
#endif
        if (top_count && !confidence) {
            row_top(d, d.output, steps, read, read, top_count, ranked + VMAX * 2 * head_top_max, ranked, chosen);
            if (want_z) {
                row_exp_sum_temp(d, d.output, steps, read, read, chosen, 0.0f, inv_temp_dev, partial, top);
                head_z_merge<<<1, 64, 0, d.stream>>>(top, nullptr, steps, 0.0f, inv_temp_dev, top + 2 * VMAX);
            }
        } else {
            row_argmax(d, d.output, steps, read, read, partial, chosen);
            if (confidence) {
                row_exp_sum(d, d.output, steps, read, read, chosen, partial, top);
                head_confidence<<<1, 64, 0, d.stream>>>(top, nullptr, steps, top + 2 * VMAX);
            }
            if (top_count) row_top(d, d.output, steps, read, read, top_count, ranked + VMAX * 2 * head_top_max, ranked);
        }
        // (after the probability, which is read at the chosen row: the rows past the head's become their tokens)
        if (extra_read) head_extra_tokens<<<unsigned(steps), 64, 0, d.stream>>>(chosen, ranked, uint32_t(steps), uint32_t(vocabulary), extra_tokens,
                                                                                    uint32_t(extra_read), top_count);
        check(hipGetLastError());
    };
    if (timed) launches();   // (the timers' events are this call's own)
    else {
        // (what the launches hold beside the operands: the rows read, the extra rows, the rows of the pass, the pairs asked for, and head LoRA)
        void* dependencies[12] = {pointers[0], pointers[1], pointers[2], pointers[3], const_cast<uint8_t*>(extras), const_cast<int32_t*>(extra_tokens),
                                  d.input, d.output, const_cast<float*>(hc_in), d.head_lora.a, d.head_lora.b, d.head_lora.t};
        static_assert(((size_t(1) << 30) & output_head_extras_bits) == 0 && (size_t(1) << 30) < (size_t(1) << 32),
                      "want_z variant bit must not collide with output_head_extras_bits or vocabulary");
        static_assert((size_t(64) + (size_t(64) << 7) + (size_t(1) << 14)) < output_head_extras_at,
                      "steps/top_count/confidence must not collide with output_head_extras_at");
        const size_t variant = steps + (size_t(top_count) << 7) + (size_t(confidence != nullptr) << 14) + (size_t(want_z) << 30) + output_head_extras_at * extra_read +
                               (vocabulary << 32);
        if (extra_read && extra_read != d.head_graph_extras) {
            output_head_forget(d, variant);
            d.head_graph_extras = extra_read;
        }
        run_small_graph(d, "output-head", dependencies, 12, variant, launches);
    }
    total_time.end();
    Piece pieces[6]; size_t count = 0;
    if (rows_out) pieces[count++] = {rows_out, hc_in, steps * S * 4};
    pieces[count++] = {tokens, chosen, steps * 4};
    if (confidence) pieces[count++] = {confidence, top + 2 * VMAX, steps * 4};
    if (want_z) pieces[count++] = {z_out, top + 2 * VMAX, steps * 4};
    if (logits) pieces[count++] = {logits, d.output, steps * vocabulary * 4};
    if (top_count) pieces[count++] = {best, ranked, steps * 2 * top_count * 4};
    download_pieces(d, pieces, count);
    if (timed) {
        const double projection = projection_time.milliseconds(), total = total_time.milliseconds();
        projection_time.close(); total_time.close();
        ++d.head_timing_calls[0];
        d.head_timing_ms[0] += projection; d.head_timing_ms[1] += total;
    }
}
void output_head(Device& d, void* const* pointers, const int* kinds, size_t steps, size_t vocabulary,
                 const float* input, int32_t* tokens, float* logits, float* confidence, const float* source = nullptr,
                 unsigned top_count = 0, float* best = nullptr, float* rows_out = nullptr, size_t allocated = 0,
                 bool draft_timing = false, const uint8_t* extras = nullptr, size_t extra_count = 0, const int32_t* extra_tokens = nullptr,
                 float inv_temp = 0.0f, float* z_out = nullptr) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        output_head<decltype(m)>(d, pointers, kinds, steps, vocabulary, input, tokens, logits, confidence, source, top_count, best, rows_out,
                                 allocated, draft_timing, extras, extra_count, extra_tokens, inv_temp, z_out);
    });
}

// The non-finite values among `count` floats: each block's verdict into flags[block].
__global__ void __launch_bounds__(256) head_nonfinite(const float* values, size_t count, uint32_t* flags) {
    unsigned bad = 0;
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < count; i += size_t(gridDim.x) * 256)
        bad |= (__float_as_uint(values[i]) & 0x7f800000u) == 0x7f800000u;
    __shared__ unsigned any;
    if (threadIdx.x == 0) any = 0;
    __syncthreads();
    if (bad) atomicOr(&any, 1u);
    __syncthreads();
    if (threadIdx.x == 0) flags[blockIdx.x] = any;
}
constexpr size_t decode_head_flags = 64;

// A decode step's head: the HyperConnection mix of one row of 4 x hidden and the vocabulary projection of the mixed row, both launched
// before the host waits (the mix was a launch, a wait and a copy to the host, and the projection a copy back, a launch and a wait),
// the logits checked for non-finite values on the device (the host's pass over them took 100 us), then read back in the one wait,
// followed by the checks' flags. The arithmetic is output_head's one row's, which is sd_hyperconnection's mix and
// sd_matvec_batch's product. `logits` has room for vocabulary + decode_head_flags floats.
template<class M>
void decode_head(Device& d, void* const* pointers, const int* kinds, size_t vocabulary, const float* input, float* logits) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    if (!input || !logits || !vocabulary || vocabulary + decode_head_flags > d.output_capacity || S + H + 4 > d.input_capacity)
        throw std::runtime_error("invalid Straydog decode head");
    Matrix hc[4];
    hc_operands<M>(pointers, kinds, hc);
    const Matrix head{static_cast<const uint8_t*>(pointers[3]),matrix_row_bytes(kinds[3],H),vocabulary,H,0,0,0,kinds[3]};
    for (size_t i = 0; i < 3; ++i) {
        auto found = d.allocations.find(pointers[i]);
        if (found == d.allocations.end() || found->second != hc[i].rows * hc[i].row_bytes) throw std::runtime_error("invalid head operand");
    }
    auto found = d.allocations.find(pointers[3]);
    if (found == d.allocations.end() || found->second != vocabulary * head.row_bytes) throw std::runtime_error("invalid head operand");
    float* rows = d.input; float* mixed = rows + S;
    upload(d, rows, input, S * 4);
    hc_decode<M>(d, hc, false, rows, d.output, mixed, 1, H + 4);
    gemv(d, &head, 1, mixed, d.output, 1, H + 4, vocabulary);
    apply_head_lora(d, mixed, H + 4, d.output, vocabulary, 1, H, 0, vocabulary);
    head_nonfinite<<<unsigned(decode_head_flags), 256, 0, d.stream>>>(d.output, vocabulary, reinterpret_cast<uint32_t*>(d.output + vocabulary));
    check(hipGetLastError());
    download(d, logits, d.output, (vocabulary + decode_head_flags) * 4);
    const auto* flags = reinterpret_cast<const uint32_t*>(logits + vocabulary);
    for (size_t i = 0; i < decode_head_flags; ++i)
        if (flags[i]) throw std::runtime_error("Straydog GPU produced non-finite values");
}
void decode_head(Device& d, void* const* pointers, const int* kinds, size_t vocabulary, const float* input, float* logits) {
    with_qwen_model(d.qwen_model, [&](auto m) { decode_head<decltype(m)>(d, pointers, kinds, vocabulary, input, logits); });
}

// The vocabulary head split by rows across two linked GPUs: the peer evaluates
// rows [0, split) from the mixed rows this device sends it, this device rows [split, vocabulary).
// Every logit is formed as on one GPU, and the first maximum of the whole row is the lower
// half's on a tie, so tokens (and logits) equal the one-GPU head's.
__global__ void head_part(const float* logits, size_t width, const int32_t* chosen, size_t steps, float* result) { SD_KERNEL_ACQUIRE;
    const size_t row = threadIdx.x;
    if (row >= steps) return;
    const int32_t pick = chosen[row];
    result[2 * row] = (pick >= 0 && size_t(pick) < width) ? logits[row * width + pick] : NAN;
    result[2 * row + 1] = __int_as_float(pick);
}
// (rows past `own_rows`: the tokens of `extra_tokens`, a draft's vocabulary)
__global__ void head_choose(const float* logits, size_t width, size_t split, const int32_t* chosen, const float* peer,
                            size_t steps, int32_t* tokens, size_t own_rows = SIZE_MAX, const int32_t* extra_tokens = nullptr,
                            const uint32_t* counters = nullptr, uint32_t* packed_out = nullptr) { SD_KERNEL_ACQUIRE;
    const size_t row = threadIdx.x;
    if (packed_out && row < 8) packed_out[row] = counters[row];
    if (row >= steps) return;
    const int32_t c = chosen[row];
    const float own = (c >= 0 && size_t(c) < width) ? logits[row * width + c] : NAN;
    const int32_t token = (c < 0 || size_t(c) >= width) ? -1
        : (size_t(c) < own_rows ? int32_t(split) + c : extra_tokens[size_t(c) - own_rows]);
    const int32_t pick = peer[2 * row] >= own ? __float_as_int(peer[2 * row + 1]) : token;
    tokens[row] = pick;
    if (packed_out) packed_out[8 + row] = uint32_t(pick);
}
// (qwen_parts.hpp's: the sums' counts started over and an error, after a part's wait gave up)
void qwen_sums_settle(Device& d);
// `rows_of` (a draft's vocabulary): the peer's rows [0, low) and this device's [first, end) and `extra_count` rows of the tokens of
// `extra_tokens` at `extras` (rows_of.end 0: the whole head).
struct HeadRows { size_t low = 0, first = 0, end = 0, extra_count = 0; const uint8_t* extras = nullptr; const int32_t* extra_tokens = nullptr; };
template<class M>
void output_head_split(Device& d, void* const* pointers, const int* kinds, size_t steps, size_t vocabulary, size_t split,
                       void* peer_head, const float* input, int32_t* tokens, float* logits, float* confidence,
                       const float* source = nullptr, unsigned top_count = 0, float* best_out = nullptr, float* rows_out = nullptr,
                       HeadRows rows_of = {}, bool draft_timing = false, void* const* peer_hc = nullptr, const float* peer_source = nullptr,
                       float inv_temp = 0.0f, float* z_out = nullptr) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    Device* peer = d.link.peer;
    const bool want_z = z_out != nullptr;
    if (!rows_of.end) rows_of = {split, split, vocabulary};
    if (rows_of.low > split || !rows_of.low || rows_of.first >= rows_of.end || rows_of.end > vocabulary ||
        (logits && (rows_of.low != split || rows_of.first != split || rows_of.end != vocabulary || rows_of.extra_count)) ||
        (rows_of.extra_count && (!rows_of.extras || !rows_of.extra_tokens)) ||
        (want_z && (!top_count || confidence || logits || rows_of.low != split || rows_of.first != split ||
                    rows_of.end != vocabulary || rows_of.extra_count || !(inv_temp > 0.0f) || !std::isfinite(inv_temp))) ||
        (!want_z && inv_temp != 0.0f))
        throw std::runtime_error("invalid Straydog split output head rows");
    constexpr size_t VMAX = verify_max_for<M>();
    constexpr size_t TOP_FLOATS = qwen_head_top_floats;
    const size_t low_rows = rows_of.low, high_rows = rows_of.end - rows_of.first, own_rows = high_rows + rows_of.extra_count;
    if (!peer || !steps || steps > VMAX || (!input && !source) || !tokens || !split || split >= vocabulary)
        throw std::runtime_error("invalid Straydog split output head");
    // Chunk full-logits calls (> 16 rows) or calls exceeding per-GPU output_capacity into <= 16-row slices.
    if ((logits && steps > 16) || (steps > 16 && (steps * own_rows > d.output_capacity || steps * low_rows > peer->output_capacity))) {
        for (size_t off = 0; off < steps; off += 16) {
            const size_t chunk = std::min<size_t>(16, steps - off);
            output_head_split<M>(
                d, pointers, kinds, chunk, vocabulary, split, peer_head,
                input ? input + off * S : nullptr,
                tokens + off,
                logits ? logits + off * vocabulary : nullptr,
                confidence ? confidence + off : nullptr,
                source ? source + off * S : nullptr,
                top_count,
                best_out ? best_out + off * 2 * top_count : nullptr,
                rows_out ? rows_out + off * S : nullptr,
                rows_of, draft_timing, peer_hc,
                peer_source ? peer_source + off * S : nullptr,
                inv_temp, z_out ? z_out + off : nullptr);
        }
        return;
    }
    if (steps * own_rows > d.output_capacity) throw std::runtime_error("invalid Straydog split output head rows");
    const size_t peer_payload = logits ? steps * split : (top_count ? steps * 2 * top_count : 0);
    if (steps * low_rows > peer->output_capacity ||
        head_peer_payload_off + peer_payload > d.link.rows * 2560 || H * steps > peer->link.rows * 2560 ||
        steps * (S + H + 4) + 2 * VMAX * argmax_chunks + 5 * VMAX + 2 * TOP_FLOATS > d.input_capacity ||
        2 * VMAX * argmax_chunks + VMAX + TOP_FLOATS + (peer->link.direct ? 0 : steps * H) > peer->input_capacity ||
        (peer_hc && (!peer_source || 2 * VMAX * argmax_chunks + VMAX + TOP_FLOATS + steps * (H + 4) > peer->input_capacity)) ||
        top_count > head_top_max || (top_count && (!best_out || logits)))
        throw std::runtime_error("invalid Straydog split output head");
    Matrix hc[4];
    hc_operands<M>(pointers, kinds, hc);
    const size_t row_bytes = matrix_row_bytes(kinds[3], H);
    for (size_t i = 0; i < 3; ++i) {
        auto found = d.allocations.find(pointers[i]);
        if (found == d.allocations.end() || found->second != hc[i].rows * hc[i].row_bytes) throw std::runtime_error("invalid head operand");
    }
    auto found = d.allocations.find(pointers[3]);
    auto lower = peer->allocations.find(peer_head);
    if (found == d.allocations.end() || found->second != vocabulary * row_bytes ||
        lower == peer->allocations.end() || lower->second != split * row_bytes)
        throw std::runtime_error("invalid head operand");
    if (d.head_lora.rank != peer->head_lora.rank)
        throw std::runtime_error("split output head LoRA mismatch between devices");
    if (d.head_lora.rank && (d.head_lora.hidden != H || peer->head_lora.hidden != H ||
                             d.head_lora.b_stride != vocabulary || peer->head_lora.b_stride < low_rows))
        throw std::runtime_error("invalid split output head LoRA layout");
    // (both devices hold the rows the head reads, a layer in parts, and the other its own HyperConnection: each mixes the rows itself,
    // and the other's half of the head starts without waiting for this one's rows -- the same weights on the same rows, the same values)
    Matrix peer_matrices[4];
    if (peer_hc) {
        void* const own[4] = {peer_hc[0], peer_hc[1], peer_hc[2], nullptr};
        hc_operands<M>(own, kinds, peer_matrices);
        for (size_t i = 0; i < 3; ++i) {
            auto held = peer->allocations.find(peer_hc[i]);
            if (held == peer->allocations.end() || held->second != peer_matrices[i].rows * peer_matrices[i].row_bytes)
                throw std::runtime_error("invalid head operand on the other device");
        }
    }
    const bool timed = draft_timing && d.head_timing_enabled;
    HeadEventTimer total_time(d, timed), local_time(d, timed), peer_time(*peer, timed);
    // Layers in parts: whether a part's sum gave up its wait for the other's part (each device's SumLink state, word 2) comes back in
    // the spare counter of the link's second channel, written by each device's signal or wait of this head, which follows every sum of
    // the pass on its stream. Read by itself after the head, with a blocking copy a device, it was the last thing a pass waited for.
    const bool sums = d.sums.peer == peer && peer->sums.peer == &d;
    float* rows = d.input; float* mixed = rows + steps * S;
    float* partial = mixed + steps * (H + 4);
    auto* chosen = reinterpret_cast<int32_t*>(partial + 2 * VMAX * argmax_chunks);
    int32_t* final_tokens = chosen + VMAX;
    const float* hc_in = input ? rows : source;
    if (input) upload(d, rows, input, steps * S * 4);
    float* top = reinterpret_cast<float*>(final_tokens + VMAX);
    float* ranked = top + 4 * VMAX;
    float* merged = ranked + TOP_FLOATS;
    const bool fast_draft = (steps == 1 && confidence != nullptr && top_count == 0 && !logits);
    const bool pack_verify = !fast_draft && !logits && !top_count && !confidence && !rows_out;
    uint32_t* packed_dev = reinterpret_cast<uint32_t*>(top + 2 * VMAX);
    const Matrix own[2] = {{static_cast<const uint8_t*>(pointers[3]) + rows_of.first * row_bytes, row_bytes, high_rows, H, 0, 0, 0, kinds[3]},
                           {rows_of.extras, row_bytes, rows_of.extra_count, H, 0, high_rows, 0, kinds[3]}};

    // Queue ALL local pre-sync work on `d` (HC + own 270 MB head GEMV + LoRA + local argmax/top-k) and flush
    // BEFORE switching host context to `peer`, eliminating the ~150-200 us GPU 1 idle bubble on 2xR9700.
    const bool graph_split = !timed && !want_z && rows_of.extra_count == 0;
    auto own_local_work = [&]() {
        hc_decode_qwen<M>(d, hc, false, hc_in, d.output, mixed, steps, H + 4);
        total_time.begin();
        if (!peer_hc) {
            peer_send(d, mixed, steps, H, H + 4, 0);
            flush_launches(d);
        }
        local_time.begin();
        gemv_qwen(d, own, rows_of.extra_count ? 2 : 1, mixed, d.output, steps, H + 4, own_rows);
        apply_head_lora(d, mixed, H + 4, d.output, own_rows, steps, H, rows_of.first, high_rows, rows_of.extra_count, rows_of.extra_tokens);
        local_time.end();
        if (fast_draft) {
            if (own_rows <= 65536) {
                draft_argmax_exp_single<<<1, 1024, 0, d.stream>>>(d.output, own_rows, top, false);
            } else {
                draft_argmax_exp_chunks<<<argmax_chunks, 256, 0, d.stream>>>(d.output, own_rows, partial, reinterpret_cast<uint32_t*>(partial + argmax_chunks), partial + 2 * argmax_chunks);
                draft_argmax_exp_finish<<<1, argmax_chunks, 0, d.stream>>>(partial, reinterpret_cast<uint32_t*>(partial + argmax_chunks), partial + 2 * argmax_chunks, top, false);
            }
        } else if (top_count && !confidence && !logits) {
            row_top(d, d.output, steps, own_rows, own_rows, top_count, ranked + VMAX * 2 * head_top_max, ranked, chosen);
            if (want_z) row_exp_sum_temp(d, d.output, steps, own_rows, own_rows, chosen, inv_temp, nullptr, partial, top);
        } else {
            row_argmax(d, d.output, steps, own_rows, own_rows, partial, chosen);
            if (confidence) row_exp_sum(d, d.output, steps, own_rows, own_rows, chosen, partial, top);
            if (top_count) row_top(d, d.output, steps, own_rows, own_rows, top_count, ranked + VMAX * 2 * head_top_max, ranked);
        }
        check(hipGetLastError());
    };
    if (graph_split && peer_hc) {
        void* own_deps[10] = {pointers[0], pointers[1], pointers[2], pointers[3], d.input, d.output,
                              const_cast<float*>(hc_in), d.head_lora.a, d.head_lora.b, d.head_lora.t};
        const size_t own_var = ((steps & 127u) | (size_t(top_count & 127u) << 7) |
                               (size_t(confidence != nullptr) << 14) | (size_t(logits != nullptr) << 15) |
                               (size_t(fast_draft) << 16) | (high_rows << 20))
                               ^ (rows_of.first * size_t(0x9e3779b97f4a7c15ULL));
        run_small_graph(d, "split-head-own", own_deps, 10, own_var, own_local_work);
    } else {
        own_local_work();
    }
    flush_launches(d);

    float* received = peer_partials(d.link);
    // The logits of the lower half reach the host through this device's inbox only over a direct link (the inbox in its VRAM).
    const bool host_logits = logits && !d.link.direct;
    uint8_t* helper_slots[VMAX] = {};
    head_on_device(peer->ordinal, [&]() {
        Device& h = *peer;
        const Matrix low{static_cast<const uint8_t*>(peer_head), row_bytes, low_rows, H, 0, 0, 0, kinds[3]};
        float* scratch = h.input;
        auto* best = reinterpret_cast<int32_t*>(scratch + 2 * VMAX * argmax_chunks);
        auto peer_local_work = [&]() {
            const float* mixed_rows = nullptr;
            size_t mixed_stride = H;
            if (peer_hc) {
                float* local = scratch + 2 * VMAX * argmax_chunks + VMAX + TOP_FLOATS;
                hc_decode_qwen<M>(h, peer_matrices, false, peer_source, h.output, local, steps, H + 4);
                mixed_rows = local; mixed_stride = H + 4;
            } else {
                peer_receive_rows(h);
                mixed_rows = peer_inputs(h.link);
                if (!h.link.direct) {
                    float* local = scratch + 2 * VMAX * argmax_chunks + VMAX + TOP_FLOATS;
                    peer_copy<<<unsigned((steps * H + 255) / 256), 256, 0, h.stream>>>(local, mixed_rows, steps, H, H);
                    mixed_rows = local;
                }
            }
            peer_time.begin();
            gemv_qwen(h, &low, 1, mixed_rows, h.output, steps, mixed_stride, low_rows);
            apply_head_lora(h, mixed_rows, mixed_stride, h.output, low_rows, steps, H, 0, low_rows);
            peer_time.end();
            if (fast_draft) {
                if (low_rows <= 65536) {
                    draft_argmax_exp_single<<<1, 1024, 0, h.stream>>>(h.output, low_rows, peer_remote_partials(h.link), true);
                } else {
                    draft_argmax_exp_chunks<<<argmax_chunks, 256, 0, h.stream>>>(h.output, low_rows, scratch, reinterpret_cast<uint32_t*>(scratch + argmax_chunks), scratch + 2 * argmax_chunks);
                    draft_argmax_exp_finish<<<1, argmax_chunks, 0, h.stream>>>(scratch, reinterpret_cast<uint32_t*>(scratch + argmax_chunks), scratch + 2 * argmax_chunks, peer_remote_partials(h.link), true);
                }
            } else if (top_count && !confidence && !logits) {
                static_assert(4 * verify_max_for<M>() <= head_peer_payload_off, "peer_remote_partials layout: head_part [0,2*V) + Z [2*V,4*V) <= head_peer_payload_off");
                float* ranked_p = scratch + 2 * VMAX * argmax_chunks + VMAX;
                row_top(h, h.output, steps, low_rows, low_rows, top_count, ranked_p + VMAX * 2 * head_top_max, ranked_p, best);
                head_part<<<1, 64, 0, h.stream>>>(h.output, low_rows, best, steps, peer_remote_partials(h.link));
                if (want_z) row_exp_sum_temp(h, h.output, steps, low_rows, low_rows, best, inv_temp, nullptr, scratch, peer_remote_partials(h.link) + 2 * VMAX);
                peer_copy<<<1, 256, 0, h.stream>>>(peer_remote_partials(h.link) + head_peer_payload_off, ranked_p, 1, steps * 2 * top_count, 0);
            } else {
                static_assert(4 * verify_max_for<M>() <= head_peer_payload_off, "peer_remote_partials layout: head_part [0,2*V) + exp_sum [2*V,4*V) <= head_peer_payload_off");
                row_argmax(h, h.output, steps, low_rows, low_rows, scratch, best);
                head_part<<<1, 64, 0, h.stream>>>(h.output, low_rows, best, steps, peer_remote_partials(h.link));
                if (confidence) row_exp_sum(h, h.output, steps, low_rows, low_rows, best, scratch, peer_remote_partials(h.link) + 2 * VMAX);
                if (logits && !host_logits) peer_copy<<<1024, 256, 0, h.stream>>>(peer_remote_partials(h.link) + head_peer_payload_off, h.output, steps, split, split);
                if (top_count) {
                    float* ranked_p = scratch + 2 * VMAX * argmax_chunks + VMAX;
                    row_top(h, h.output, steps, low_rows, low_rows, top_count, ranked_p + VMAX * 2 * head_top_max, ranked_p);
                    peer_copy<<<1, 256, 0, h.stream>>>(peer_remote_partials(h.link) + head_peer_payload_off, ranked_p, 1, steps * 2 * top_count, 0);
                }
            }
            check(hipGetLastError());
        };
        if (graph_split && peer_hc) {
            void* peer_deps[11] = {peer_hc[0], peer_hc[1], peer_hc[2], peer_head, h.input, h.output,
                                   const_cast<float*>(peer_source), peer_remote_partials(h.link),
                                   h.head_lora.a, h.head_lora.b, h.head_lora.t};
            const size_t peer_var = (steps & 127u) | (size_t(top_count & 127u) << 7) |
                                    (size_t(confidence != nullptr) << 14) | (size_t(logits != nullptr && !host_logits) << 15) |
                                    (size_t(fast_draft) << 16) | (low_rows << 20);
            run_small_graph(h, "split-head-peer", peer_deps, 11, peer_var, peer_local_work);
        } else {
            peer_local_work();
        }
        peer_signal_peer(h, sums);
        if (host_logits)
            for (size_t row = 0; row < steps; ++row) {
                helper_slots[row] = io_slot(h, split * 4);
                check(hipMemcpyAsync(helper_slots[row], h.output + row * split, split * 4, hipMemcpyDeviceToHost, h.stream));
            }
        check(hipGetLastError());
        flush_launches(h);
    });

    peer_receive(d, sums);
    if (fast_draft) {
        draft_head_merge<<<1, 32, 0, d.stream>>>(top, received, rows_of.first, high_rows, rows_of.extra_tokens, d.link.counters, packed_dev);
    } else if (top_count && !confidence && !logits) {
        head_choose<<<1, 64, 0, d.stream>>>(d.output, own_rows, rows_of.first, chosen, received, steps, final_tokens, high_rows,
                                            rows_of.extra_tokens, nullptr, nullptr);
        if (want_z) head_z_merge<<<1, 64, 0, d.stream>>>(top, received + 2 * VMAX, steps, inv_temp, nullptr, top + 2 * VMAX);
        head_top_merge<<<unsigned(steps), 32, 0, d.stream>>>(ranked, received + head_peer_payload_off, uint32_t(rows_of.first), uint32_t(high_rows), rows_of.extra_tokens,
                                                             top_count, merged);
    } else {
        head_choose<<<1, 64, 0, d.stream>>>(d.output, own_rows, rows_of.first, chosen, received, steps, final_tokens, high_rows,
                                            rows_of.extra_tokens, pack_verify ? d.link.counters : nullptr, pack_verify ? packed_dev : nullptr);
        if (confidence) {
            head_confidence<<<1, 64, 0, d.stream>>>(top, received + 2 * VMAX, steps, top + 2 * VMAX);
        }
        if (top_count) {
            head_top_merge<<<unsigned(steps), 32, 0, d.stream>>>(ranked, received + head_peer_payload_off, uint32_t(rows_of.first), uint32_t(high_rows), rows_of.extra_tokens,
                                                                 top_count, merged);
        }
    }
    check(hipGetLastError());
    total_time.end();
    // (finish_with_helper's waits with the read-back's: both links' counters ride along, the peer's queued after its part, where
    // peer_settle read each with a blocking copy after the streams' waits: a draft step's head ended 0.13 ms after its last
    // kernel, now 0.06)
    uint32_t counters[2][8] = {};
    uint32_t packed_host[8 + VMAX] = {};
    uint8_t* peer_counters = nullptr;
    head_on_device(peer->ordinal, [&]() {
        peer_counters = io_slot(*peer, 32);
        check(hipMemcpyAsync(peer_counters, peer->link.counters, 32, hipMemcpyDeviceToHost, peer->stream));
    });
    Piece pieces[6 + 2 * VMAX]; size_t count = 0;
    if (fast_draft) {
        pieces[count++] = {packed_host, packed_dev, 10 * 4};
        if (rows_out) pieces[count++] = {rows_out, hc_in, steps * S * 4};
    } else if (pack_verify) {
        pieces[count++] = {packed_host, packed_dev, (8 + steps) * 4};
    } else {
        pieces[count++] = {counters[0], d.link.counters, 32};
        if (rows_out) pieces[count++] = {rows_out, hc_in, steps * S * 4};
        pieces[count++] = {tokens, final_tokens, steps * 4};
        if (confidence) pieces[count++] = {confidence, top + 2 * VMAX, steps * 4};
        if (want_z) pieces[count++] = {z_out, top + 2 * VMAX, steps * 4};
        if (top_count) pieces[count++] = {best_out, merged, steps * 2 * top_count * 4};
        if (logits)
            for (size_t row = 0; row < steps; ++row) {
                if (!host_logits) pieces[count++] = {logits + row * vocabulary, received + head_peer_payload_off + row * split, split * 4};
                pieces[count++] = {logits + row * vocabulary + split, d.output + row * (vocabulary - split), (vocabulary - split) * 4};
            }
    }
    download_pieces(d, pieces, count);
    if (fast_draft) {
        std::memcpy(counters[0], packed_host, 32);
        tokens[0] = int32_t(packed_host[8]);
        std::memcpy(confidence, &packed_host[9], 4);
    } else if (pack_verify) {
        std::memcpy(counters[0], packed_host, 32);
        for (size_t r = 0; r < steps; ++r) tokens[r] = int32_t(packed_host[8 + r]);
    }
    check(hipStreamSynchronize(d.helper_stream));
    head_on_device(peer->ordinal, [&]() {
        check(hipStreamSynchronize(peer->stream)); check(hipStreamSynchronize(peer->helper_stream));
        std::memcpy(counters[1], peer_counters, 32);
    });
    if (host_logits) {
        StagingCopier::Item items[VMAX];
        for (size_t row = 0; row < steps; ++row) items[row] = {logits + row * vocabulary, helper_slots[row], split * 4};
        StagingCopier::instance().copy_items(items, steps);
    }
    peer->io_used = 0;   // (its stream is idle: download's, and its read-backs are copied out)
    if (sums && (counters[0][peer_partial_counters + 3] || counters[1][peer_partial_counters + 3])) {
        std::exception_ptr sums_err;
        try { qwen_sums_settle(d); } catch (...) { sums_err = std::current_exception(); }
        peer_counters_check(d, counters);
        if (sums_err) std::rethrow_exception(sums_err);
    } else {
        peer_counters_check(d, counters);
    }
    // One-shot device sync on the first TP=2 pass only (warmed streams are already synchronized above via
    // download_pieces + hipStreamSynchronize on both main and helper streams).
    if (sums && (!d.sums_primed || !peer->sums_primed)) {
        for (Device* side : {&d, peer}) head_on_device(side->ordinal, [&]() { check(hipDeviceSynchronize()); });
        d.sums_primed = true;
        peer->sums_primed = true;
    }
    if (timed) {
        const double local = local_time.milliseconds(), remote = peer_time.milliseconds(), total = total_time.milliseconds();
        local_time.close(); peer_time.close(); total_time.close();
        ++d.head_timing_calls[1];
        d.head_timing_ms[2] += local; d.head_timing_ms[3] += remote; d.head_timing_ms[4] += total;
        d.head_timing_ms[5] += total - std::max(local, remote);
    }
}
void output_head_split(Device& d, void* const* pointers, const int* kinds, size_t steps, size_t vocabulary, size_t split,
                       void* peer_head, const float* input, int32_t* tokens, float* logits, float* confidence,
                       const float* source = nullptr, unsigned top_count = 0, float* best_out = nullptr, float* rows_out = nullptr,
                       HeadRows rows_of = {}, bool draft_timing = false, void* const* peer_hc = nullptr, const float* peer_source = nullptr,
                       float inv_temp = 0.0f, float* z_out = nullptr) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        output_head_split<decltype(m)>(d, pointers, kinds, steps, vocabulary, split, peer_head, input, tokens, logits, confidence, source,
                                       top_count, best_out, rows_out, rows_of, draft_timing, peer_hc, peer_source, inv_temp, z_out);
    });
}

__global__ void __launch_bounds__(256) mtp_norm_both(const float* e_in, size_t h_dim, const float* w_e, float* ne_out,
                                                     const float* h_in, size_t s_dim, const float* w_h, float* nh_out) { SD_KERNEL_ACQUIRE;
    const bool is_h = blockIdx.x != 0;
    const size_t width = is_h ? s_dim : h_dim;
    const float* row = (is_h ? h_in : e_in) + size_t(blockIdx.y) * width;
    const float* weight = is_h ? w_h : w_e;
    float* dst = (is_h ? nh_out : ne_out) + size_t(blockIdx.y) * width;
    const size_t n4 = width / 4;
    float squares = 0.0f;
    for (size_t i = threadIdx.x; i < n4; i += 256) {
        const float4 v = reinterpret_cast<const float4*>(row)[i];
        squares += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    for (unsigned off = 16; off; off >>= 1) squares += __shfl_xor(squares, off, 32);
    __shared__ float wsum[8];
    if ((threadIdx.x & 31u) == 0) wsum[threadIdx.x >> 5] = squares;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += wsum[i];
    const float scale = 1.0f / sqrtf(tot / float(width) + 1e-6f);
    for (size_t i = threadIdx.x; i < n4; i += 256) {
        const float4 v = reinterpret_cast<const float4*>(row)[i];
        const float4 w = reinterpret_cast<const float4*>(weight)[i];
        reinterpret_cast<float4*>(dst)[i] = make_float4(v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w);
    }
}
template<class M>
__global__ void mtp_combine(const float* streams, const float* embedding, float* output) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    const size_t row = blockIdx.y, i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < S) output[row * S + i] = streams[row * S + i] + embedding[row * H + i % H];
}
// MTP input: RMSNorm(embedding)·fc_embedding added to every stream of
// fc_hidden(RMSNorm over the four-stream hidden), operands (norm_e, fc_e, norm_h, fc_h).
// The prologue's inputs and output live in the device's input area: embeddings (steps x hidden),
// then hidden rows (steps x 4 x hidden), which the prologue replaces with its output rows.
float* mtp_prologue_embeddings(Device& d) { return d.input; }
template<class M> float* mtp_prologue_hidden(Device& d, size_t steps) { return d.input + steps * M::hidden; }
template<class M>
void mtp_prologue_check(Device& d, void* const* pointers, const int* kinds, size_t steps) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    if (!steps || steps > 4096 || steps * (2 * S + 2 * H) > d.input_capacity || steps * (S + H) > d.output_capacity)
        throw std::runtime_error("invalid MTP prologue");
    const size_t widths[4] = {H, H, S, H};
    for (size_t i = 0; i < 4; ++i) {
        auto found = d.allocations.find(pointers[i]);
        const size_t bytes = (i % 2 == 0) ? widths[i] * 4 : H * matrix_row_bytes(kinds[i], H);
        if (found == d.allocations.end() || found->second != bytes || (i % 2 == 0 && kinds[i] != 0))
            throw std::runtime_error("invalid MTP operand");
    }
}
void mtp_prologue_check(Device& d, void* const* pointers, const int* kinds, size_t steps) {
    with_qwen_model(d.qwen_model, [&](auto m) { mtp_prologue_check<decltype(m)>(d, pointers, kinds, steps); });
}
template<class M>
void mtp_prologue_launches(Device& d, void* const* pointers, const int* kinds, size_t steps, bool rows_exact,
                           const float* h_in, float* h_out) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    float* e = mtp_prologue_embeddings(d); float* h = mtp_prologue_hidden<M>(d, steps);
    float* ne = h + steps * S; float* nh = ne + steps * H;
    mtp_norm_both<<<dim3(2, unsigned(steps)), 256, 0, d.stream>>>(e, H, static_cast<const float*>(pointers[0]), ne,
                                                                   h_in, S, static_cast<const float*>(pointers[2]), nh);
    phase(d, "pro_norm");
    const Matrix fe{static_cast<const uint8_t*>(pointers[1]),matrix_row_bytes(kinds[1],H),H,H,0,0,0,kinds[1]};
    const Matrix fh{static_cast<const uint8_t*>(pointers[3]),matrix_row_bytes(kinds[3],H),H,H,0,0,0,kinds[3]};
    float* projected = d.output;   // steps x 4 x hidden streams, then steps x hidden embeddings
    if (rows_exact) {
        gemv(d, &fe, 1, ne, projected + steps * S, steps, H, H);
        // (the four streams of two rows a launch, the matrix read once for them: a vector's dots are the same in a launch of eight)
        for (size_t b = 0; b < steps; b += 2) gemv(d, &fh, 1, nh + b * S, projected + b * S, 4 * std::min<size_t>(2, steps - b), H, H);
    } else {   // prompt rows: drafter numerics never change verified tokens
        Matrix descriptors[max_batch]{};
        hc_project(d, fe, steps, ne, projected + steps * S, descriptors);
        hc_project(d, fh, steps * 4, nh, projected, descriptors);
    }
    phase(d, "pro_gemm");
    mtp_combine<M><<<dim3(unsigned(S / 256), unsigned(steps)),256,0,d.stream>>>(projected, projected + steps * S, h_out);
    phase(d, "pro_combine");
    check(hipGetLastError());
}
// The prologue over the rows already in the input area (see mtp_prologue_hidden). `exact`: every row on the one-row GEMV's
// arithmetic (a drafting step); otherwise a prompt's rows past four take the batch projection.
template<class M>
void mtp_prologue_device(Device& d, void* const* pointers, const int* kinds, size_t steps, bool exact = false) {
    mtp_prologue_check<M>(d, pointers, kinds, steps);
    float* h = mtp_prologue_hidden<M>(d, steps);
    const bool rows_exact = exact || steps <= size_t(gemv_verify_vectors);
    auto launches = [&]() { mtp_prologue_launches<M>(d, pointers, kinds, steps, rows_exact, h, h); };
    // (a drafting step's rows: one graph. A prompt's rows keep their launches: their count varies and they are not a pass's.)
    if (rows_exact) {
        void* dependencies[6] = {pointers[0], pointers[1], pointers[2], pointers[3], d.input, d.output};
        run_small_graph(d, "mtp-prologue", dependencies, 6, steps, launches);
    } else launches();
}
void mtp_prologue_device(Device& d, void* const* pointers, const int* kinds, size_t steps, bool exact = false) {
    with_qwen_model(d.qwen_model, [&](auto m) { mtp_prologue_device<decltype(m)>(d, pointers, kinds, steps, exact); });
}
void mtp_prologue(Device& d, void* const* pointers, const int* kinds, size_t steps, const float* embeddings,
                  const float* hidden, float* output) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        using M = decltype(m);
        constexpr size_t H = M::hidden, S = 4 * M::hidden;
        if (!embeddings || !hidden || !output) throw std::runtime_error("invalid MTP prologue");
        mtp_prologue_check<M>(d, pointers, kinds, steps);
        upload(d, mtp_prologue_embeddings(d), embeddings, steps * H * 4);
        upload(d, mtp_prologue_hidden<M>(d, steps), hidden, steps * S * 4);
        mtp_prologue_device<M>(d, pointers, kinds, steps);
        download(d, output, mtp_prologue_hidden<M>(d, steps), steps * S * 4);
    });
}

// A drafting step's MTP layer with nothing waited for: the prologue over `embeddings` and the hidden rows, then the layer
// (`layer`) on them. The hidden rows come from the host, or (`hidden` null, one row) are the last of the `previous` rows the
// layer's last step left in its workspace. A layer in parts is queued on this device alone: the host queues the other's too.
// Returns the layer's rows; `parts` as verify_span_queue's.
template<class M>
float* draft_queue(Device& d, void* const* mtp, const int* mtp_kinds, size_t layer, size_t position, size_t steps,
                   const float* embeddings, const float* hidden, size_t previous, bool& parts) {
    constexpr size_t H = M::hidden, S = 4 * M::hidden;
    auto found = d.decoder.find(layer);
    if (!embeddings || found == d.decoder.end() || (!hidden && (steps != 1 || !previous || previous > verify_max)))
        throw std::runtime_error("invalid drafting step");
    if (steps > verify_max) throw std::runtime_error("invalid drafting step");
    mtp_prologue_check<M>(d, mtp, mtp_kinds, steps);
    DecoderLayer& plan = found->second;
    const bool hybrid = d.resident.find(plan.moe)->second->hybrid;
    // Layers in parts (RDNA4 TP=2): fuse MTP prologue + MTP layer into a single cached graph (direct_replay),
    // writing mtp_combine straight to v.hidden and reading previous rows directly without D2D copies.
    if (!hybrid && plan.parts == 2 && !span_has_parts(d, layer, layer + 1)) {
        if (position + steps > plan.context) throw std::runtime_error("verification span has no compatible resident layer");
        if (decoder_linear<M>(layer)) verify_buffers<M>(d, plan);
        const size_t ws_floats = d.allocations.find(plan.workspace)->second / 4;
        const bool compact_layout = ws_floats < verify_extent_for<M>();
        if (compact_layout && ws_floats < verify_extent)
            throw std::runtime_error("speculative verification needs a larger decoder workspace");
        kv_prepare_span(d, layer, layer + 1, position, steps);
        const VerifyLayout v = compact_layout ? verify_layout<M, verify_max, verify_front>(plan.workspace) : verify_layout<M>(plan.workspace);
        upload(d, mtp_prologue_embeddings(d), embeddings, steps * H * 4);
        float* rows = mtp_prologue_hidden<M>(d, steps);
        const float* h_in = hidden ? rows : (v.hidden + (previous - 1) * S);
        if (hidden) upload(d, rows, hidden, steps * S * 4);
        if (compact_layout) {
            uint32_t positions[verify_max + verify_ropes]{};
            for (size_t b = 0; b < steps; ++b) {
                positions[b] = uint32_t(position + b);
                positions[verify_ropes + b] = positions[b] - d.rope_delta;
            }
            upload(d, v.positions, positions, sizeof(positions));
        } else {
            constexpr size_t VMAX = verify_max_for<M>();
            constexpr size_t VROPES = verify_ropes_for<M>();
            uint32_t positions[VMAX + VROPES]{};
            for (size_t b = 0; b < steps; ++b) {
                positions[b] = uint32_t(position + b);
                positions[VROPES + b] = positions[b] - d.rope_delta;
            }
            upload(d, v.positions, positions, sizeof(positions));
        }
        std::vector<void*> deps = plan.dependencies;
        for (size_t i = 0; i < 4; ++i) deps.push_back(mtp[i]);
        deps.push_back(d.input); deps.push_back(d.output);
        const size_t variant = (((layer * 16 + (hidden ? 0 : previous)) * 16) + steps) * 2 + size_t(compact_layout);
        parts = false;
        run_graph(d, "draft-step", deps.data(), deps.size(), variant, [&]() {
            mtp_prologue_launches<M>(d, mtp, mtp_kinds, steps, true, h_in, v.hidden);
            verify_layer_part<M>(d, plan, steps, v);
            check(hipGetLastError());
        });
        plan.verified = steps;
        return v.hidden;
    }
    const size_t ws_floats = d.allocations.find(plan.workspace)->second / 4;
    const bool compact_layout = hybrid || ws_floats < verify_extent_for<M>();
    const VerifyLayout v = compact_layout ? verify_layout<M, verify_max, verify_front>(plan.workspace) : verify_layout<M>(plan.workspace);
    upload(d, mtp_prologue_embeddings(d), embeddings, steps * H * 4);
    float* rows = mtp_prologue_hidden<M>(d, steps);
#if !defined(__HIPCC__)
    if (hybrid) {
        hybrid_settle(d, false);
        auto& experts = *d.resident.find(plan.moe)->second;
        bool all_resident = !hybrid_check() && !d.front_active && !d.aborted() && position + steps <= plan.context &&
                            steps <= size_t(gemv_wide_vectors) && steps <= experts.capacity &&
                            ws_floats >= verify_extent && !experts.part;
        for (size_t e = 0; all_resident && e < experts.experts; ++e) all_resident = experts.slot_of[e] >= 0;
        if (all_resident) {
            if (decoder_linear<M>(layer)) verify_buffers<M>(d, plan);
            kv_prepare_span(d, layer, layer + 1, position, steps);
            const float* h_in = hidden ? rows : (v.hidden + (previous - 1) * S);
            if (hidden) upload(d, rows, hidden, steps * S * 4);
            uint32_t positions[verify_max + verify_ropes]{};
            for (size_t b = 0; b < steps; ++b) {
                positions[b] = uint32_t(position + b);
                positions[verify_ropes + b] = positions[b] - d.rope_delta;
            }
            upload(d, v.positions, positions, sizeof(positions));
            std::vector<void*> deps = plan.dependencies;
            for (size_t i = 0; i < 4; ++i) deps.push_back(mtp[i]);
            deps.push_back(d.input); deps.push_back(d.output);
            const size_t variant = ((layer * 32 + (hidden ? 0 : previous)) * 32) + steps;
            parts = false;
            run_graph(d, "draft-step-resident", deps.data(), deps.size(), variant, [&]() {
                mtp_prologue_launches<M>(d, mtp, mtp_kinds, steps, true, h_in, v.hidden);
                verify_layer<M>(d, plan, steps, v);
                check(hipGetLastError());
            });
            plan.verified = steps;
            return v.hidden;
        }
    }
#endif
    if (hybrid || !span_has_parts(d, layer, layer + 1)) {
        if (d.allocations.find(plan.workspace)->second / 4 < verify_extent)
            throw std::runtime_error("speculative verification needs a larger decoder workspace");
        const float* h_in = hidden ? rows : (v.hidden + (previous - 1) * S);
        if (hidden) upload(d, rows, hidden, steps * S * 4);
        void* deps[7] = {mtp[0], mtp[1], mtp[2], mtp[3], d.input, d.output, plan.workspace};
        const size_t variant = ((layer * 32 + (hidden ? 0 : previous)) * 32) + steps;
        run_small_graph(d, "mtp-prologue-direct", deps, 7, variant, [&]() {
            mtp_prologue_launches<M>(d, mtp, mtp_kinds, steps, true, h_in, v.hidden);
        });
        if (hybrid) {
            hybrid_verify_span<M>(d, layer, layer + 1, position, steps, nullptr, nullptr, v.hidden);
            return v.hidden;
        }
        return verify_span_queue<M>(d, layer, layer + 1, position, steps, nullptr, v.hidden, parts);
    }
    if (hidden) upload(d, rows, hidden, steps * S * 4);
    else check(hipMemcpyAsync(rows, v.hidden + (previous - 1) * S, S * 4,
                              hipMemcpyDeviceToDevice, d.stream));
    mtp_prologue_device<M>(d, mtp, mtp_kinds, steps, true);
    return verify_span_queue<M>(d, layer, layer + 1, position, steps, nullptr, rows, parts);
}
float* draft_queue(Device& d, void* const* mtp, const int* mtp_kinds, size_t layer, size_t position, size_t steps,
                   const float* embeddings, const float* hidden, size_t previous, bool& parts) {
    return with_qwen_model(d.qwen_model, [&](auto m) {
        return draft_queue<decltype(m)>(d, mtp, mtp_kinds, layer, position, steps, embeddings, hidden, previous, parts);
    });
}
// The head's rows a draft reads on this device alone (pipelined verification): the first rows of a draft's vocabulary, to which draft_head
// adds the rows of the tokens noted past them; the head of every row where there is no such vocabulary.
size_t draft_read_rows(const Device& d, size_t vocabulary, unsigned top) {
    (void)top;
    return d.pipelined_chain && d.draft_rows && d.draft_rows < vocabulary ? d.draft_rows : vocabulary;
}
// The vocabulary head on a draft's row `last` (on this device), its token and probability back; with `top`, instead of the
// probability, the row's `top` greatest logits and their tokens for the host to draw the draft from (sampling::accept_top_drawn).
void draft_head(Device& d, void* const* head, const int* head_kinds, size_t vocabulary, size_t split, void* peer_head,
                const float* last, bool parts, int32_t* token, float* confidence, unsigned top = 0, float* best = nullptr,
                void* const* peer_hc = nullptr, const float* peer_last = nullptr) {
    if (!head || !head_kinds || !token || !confidence || (top && !best)) throw std::runtime_error("invalid drafting step");
    int32_t token_row[verify_max];
    float confidence_row[verify_max];
    // (a draft's vocabulary, sd_draft_vocabulary: the extra tokens' rows here, the head's first rows split so that both devices
    // read as many)
    HeadRows rows_of{};
    if (split && d.draft_rows && d.draft_rows < vocabulary) {
        size_t low = std::min({split, (d.draft_rows + d.draft_extra_count) / 2, d.draft_rows - 1});
        const bool head_q8_soa = head_kinds[3] == 8 && (
            q8_ptr_in_soa(d, static_cast<const uint8_t*>(head[3])) ||
            (d.link.peer && peer_head && q8_ptr_in_soa(*d.link.peer, static_cast<const uint8_t*>(peer_head))));
        const bool head_k16_soa = kquant_k16_kind(head_kinds[3]) && (
            kquant_k16_ptr_in_soa(d, head_kinds[3], static_cast<const uint8_t*>(head[3])) ||
            (d.link.peer && peer_head && kquant_k16_ptr_in_soa(*d.link.peer, head_kinds[3], static_cast<const uint8_t*>(peer_head))));
        const bool head_soa = head_q8_soa || head_k16_soa;
        if (head_soa) {
            if (d.draft_rows < 2 * Q8_SOA_TILE_ROWS || (d.draft_rows % Q8_SOA_TILE_ROWS) != 0 || split < Q8_SOA_TILE_ROWS) {
                throw std::runtime_error("SoA split draft head requires 16-row-aligned draft_rows");
            }
            const size_t max_low = std::min(split & ~size_t(Q8_SOA_TILE_ROWS - 1), d.draft_rows - Q8_SOA_TILE_ROWS);
            low = std::clamp<size_t>(low & ~size_t(Q8_SOA_TILE_ROWS - 1), Q8_SOA_TILE_ROWS, max_low);
            if ((low % Q8_SOA_TILE_ROWS) != 0 || ((d.draft_rows - low) % Q8_SOA_TILE_ROWS) != 0) {
                throw std::runtime_error("SoA split draft head alignment invariant violated");
            }
        }
        rows_of = {low, low, d.draft_rows, d.draft_extra_count, d.draft_extras, d.draft_extra_tokens};
    }
    float* probability = top ? nullptr : confidence_row;
    confidence_row[0] = 1;
    if (split) output_head_split(d, head, head_kinds, 1, vocabulary, split, peer_head, nullptr, token_row, nullptr, probability, last,
                                 top, best, nullptr, rows_of, true, peer_last ? peer_hc : nullptr, peer_last);
    else {
        // (pipelined verification: the other device is busy, so the draft's vocabulary is read on this one alone: its first rows and the rows
        // of the tokens noted past them, as the split head reads them between the two devices -- with the greatest logits for a drawn
        // draft as well. A head of every row took 825 us of an RTX 3090 a draft, twice a pass. The probability, or the pairs a draft is
        // drawn from, are under those rows' softmax, as in the split head.)
        const size_t read = draft_read_rows(d, vocabulary, top);
        const bool reduced = read < vocabulary;
        output_head(d, head, head_kinds, 1, read, nullptr, token_row, nullptr, probability, last, top, best, nullptr,
                    reduced ? vocabulary : 0, true, reduced ? d.draft_extras : nullptr, reduced ? d.draft_extra_count : 0,
                    reduced ? d.draft_extra_tokens : nullptr);
        if (parts) finish_with_helper(d);
    }
    *token = token_row[0]; *confidence = confidence_row[0];
}
// One drafting step with the host in none of its stages: draft_queue, and when `head` is given the vocabulary head on the
// layer's last row, whose token and probability come back. A chain of steps reads nothing back until its token.
void draft_step(Device& d, void* const* mtp, const int* mtp_kinds, size_t layer, size_t position, size_t steps,
                const float* embeddings, const float* hidden, size_t previous,
                void* const* head, const int* head_kinds, size_t vocabulary, size_t split, void* peer_head,
                int32_t* token, float* confidence, unsigned top = 0, float* best = nullptr) {
    if (head && (!head_kinds || !token || !confidence)) throw std::runtime_error("invalid drafting step");
    bool parts = false;
    float* output = draft_queue(d, mtp, mtp_kinds, layer, position, steps, embeddings, hidden, previous, parts);
    if (!head) {
        if (parts) finish_with_helper(d);
#if defined(__HIPCC__)
        else check(hipStreamSynchronize(d.stream));
#endif
        return;
    }
    draft_head(d, head, head_kinds, vocabulary, split, peer_head, output + (steps - 1) * 4 * qwen_hidden(d), parts, token, confidence, top, best);
}

// The PLE layer after a verification's first layer, with no wait between them: `layer`'s verified rows (still in its
// workspace; see verify_span_queue) are copied to `kept` for a replay, the PLE state to `snapshot` for one, and the layer
// runs on them in place. Both the PLE layer's rows and the first layer's are read back with one wait.
template<class M>
float* verified_rows(Device& d, size_t layer, size_t steps) {
    auto found = d.decoder.find(layer);
    if (found == d.decoder.end() || !steps || steps > verify_max_for<M>() || found->second.verified != steps)
        throw std::runtime_error("PLE layer has no verified rows");
    return verify_layout<M>(found->second.workspace).hidden;
}
// The PLE layer's state: ten rows of 4 x hidden (ple.hpp's history), and the verified rows kept for a replay.
template<class M>
void ple_state_check(Device& d, void* history, void* snapshot, void* kept) {
    constexpr size_t S = 4 * M::hidden;
    auto state = d.allocations.find(history), copy = d.allocations.find(snapshot), rows = d.allocations.find(kept);
    if (state == d.allocations.end() || copy == d.allocations.end() || rows == d.allocations.end() ||
        state->second != 10 * S * 4 || copy->second != state->second || rows->second < verify_max_for<M>() * S * 4)
        throw std::runtime_error("invalid PLE state");
}
void ple_front(Device& d, void* const* pointers, const int* kinds, void* history, void* snapshot, void* kept, size_t layer,
               size_t steps, const float* embeddings, float* first, float* hidden) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        using M = decltype(m);
        constexpr size_t S = 4 * M::hidden;
        if (!first != !hidden) throw std::runtime_error("invalid PLE rows");
        if (!snapshot && !kept) {
            if (first || !steps || steps > verify_max_for<M>()) throw std::runtime_error("invalid PLE decode rows");
            auto found = d.decoder.find(layer);
            if (found == d.decoder.end()) throw std::runtime_error("PLE layer has no decoded rows");
            float* rows = found->second.workspace;
            ple<M>(d, pointers, kinds, history, steps, embeddings, nullptr, nullptr, rows, true, false);
            return;
        }
        float* rows = verified_rows<M>(d, layer, steps);
        ple_state_check<M>(d, history, snapshot, kept);
        check(hipMemcpyAsync(snapshot, history, 10 * S * 4, hipMemcpyDeviceToDevice, d.stream));
        check(hipMemcpyAsync(kept, rows, steps * S * 4, hipMemcpyDeviceToDevice, d.stream));
        ple<M>(d, pointers, kinds, history, steps, embeddings, nullptr, nullptr, rows, true, false);
        // (no rows asked for: the layers after it continue from the workspace, nothing waited for)
        if (!first) return;
        const Piece pieces[2] = {{hidden, rows, steps * S * 4}, {first, kept, steps * S * 4}};
        download_pieces(d, pieces, 2);
    });
}
// A partial acceptance: the PLE state back to the snapshot, then the layer over the first `steps` rows kept by ple_front
// (their output is not wanted, only the state). Queued, not waited for: the stream orders it before what follows.
void ple_replay(Device& d, void* const* pointers, const int* kinds, void* history, void* snapshot, void* kept, size_t steps,
                const float* embeddings) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        using M = decltype(m);
        ple_state_check<M>(d, history, snapshot, kept);
        check(hipMemcpyAsync(history, snapshot, 10 * 4 * M::hidden * 4, hipMemcpyDeviceToDevice, d.stream));
        ple<M>(d, pointers, kinds, history, steps, embeddings, nullptr, nullptr, static_cast<float*>(kept), true, false);
    });
}

// E2 continuous-batched PLE front: copies layer 0 output (`v.hidden[0..total_steps*S]`) into `kept`
// (`@ple-rows:blk.1.`) BEFORE in-place update, shares key/value/gate/normalize across all rows, and
// runs per-slot snapshot (when n_i > 1) + `ple_convolve`.
void ple_front_batch(Device& d, void* const* pointers, const int* kinds, const sd_batch_slot* slots, size_t num_slots,
                     void* kept, size_t layer, const float* embeddings) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        using M = decltype(m);
        constexpr size_t H = M::hidden, S = 4 * M::hidden;
        constexpr size_t VMAX = verify_max_for<M>();
        if (!pointers || !kinds || !slots || !embeddings || num_slots < 2 || num_slots > VMAX)
            throw std::runtime_error("invalid E2 batch PLE rows");
        size_t total_steps = 0;
        for (size_t s = 0; s < num_slots; ++s) {
            if (slots[s].slot >= d.ple_slots.size() || !slots[s].rows || slots[s].row_off != total_steps)
                throw std::runtime_error("invalid E2 batch PLE slot");
            total_steps += slots[s].rows;
        }
        if (!total_steps || total_steps > VMAX || total_steps * (3 * S + H) > d.output_capacity || total_steps * S > d.input_capacity)
            throw std::runtime_error("invalid E2 batch PLE geometry");
        const size_t op_rows[6] = {S, H, 1, 1, 1, S}, op_cols[6] = {H, H, S, S, S, 4};
        Matrix matrices[6]{};
        for (size_t i = 0; i < 6; ++i) {
            const size_t bytes = matrix_row_bytes(kinds[i], op_cols[i]);
            auto found = d.allocations.find(pointers[i]);
            if (found == d.allocations.end() || found->second != op_rows[i] * bytes || (i >= 2 && kinds[i] != 0))
                throw std::runtime_error("invalid PLE operand");
            matrices[i] = {static_cast<const uint8_t*>(pointers[i]), bytes, op_rows[i], op_cols[i], 0, 0, 0, kinds[i]};
        }
        float* rows = verified_rows<M>(d, layer, total_steps);
        for (size_t s = 0; s < num_slots; ++s) {
            const PleSlotState& ps = d.ple_slots[slots[s].slot];
            ple_state_check<M>(d, ps.history, ps.snapshot, kept);
        }
        upload(d, d.input, embeddings, total_steps * H * 4);
        float* key = d.output;
        float* value = key + total_steps * S;
        float* gated = value + total_steps * H + total_steps * S;
        gemv_qwen(d, &matrices[0], 1, d.input, key, total_steps, H, S);
        gemv_qwen(d, &matrices[1], 1, d.input, value, total_steps, H, H);
        ple_gate<M><<<unsigned(total_steps * 4), 256, 0, d.stream>>>(
            rows, key, value, static_cast<float*>(pointers[2]), static_cast<float*>(pointers[3]), gated);
        hc_normalize<M><<<unsigned(total_steps * 4), 256, 0, d.stream>>>(
            gated, static_cast<float*>(pointers[4]), d.input);
        // Save post-normalize PLE rows (`d.input`, exact `total_steps * S * 4` bytes) into `kept` so
        // partial-accept `ple_replay_batch` updates `ps.history` directly in 1 kernel with zero recomputation!
        check(hipMemcpyAsync(kept, d.input, total_steps * S * 4, hipMemcpyDeviceToDevice, d.stream));
        for (size_t s = 0; s < num_slots; ++s) {
            const PleSlotState& ps = d.ple_slots[slots[s].slot];
            const size_t off = slots[s].row_off;
            const size_t n_i = slots[s].rows;
            if (n_i > 1) {
                check(hipMemcpyAsync(ps.snapshot, ps.history, 10 * S * 4, hipMemcpyDeviceToDevice, d.stream));
            }
            ple_convolve<M><<<unsigned((S + 255) / 256), 256, 0, d.stream>>>(
                rows + off * S, gated + off * S, d.input + off * S,
                static_cast<float*>(ps.history), static_cast<const float*>(pointers[5]), n_i);
        }
        check(hipGetLastError());
    });
}

// Offset-aware E2 partial-accept PLE replay for one slot: 0-ULP history-only commit from `ps.snapshot`
// and cached post-normalize rows `kept + row_off * S` (zero GEMV/gate/normalize recomputation).
void ple_replay_batch(Device& d, void* const* pointers, const int* kinds, size_t slot, size_t row_off,
                      size_t kept_rows, void* kept, const float* embeddings) {
    with_qwen_model(d.qwen_model, [&](auto m) {
        using M = decltype(m);
        constexpr size_t S = 4 * M::hidden;
        if (!pointers || !kinds || !embeddings || slot >= d.ple_slots.size() || !kept_rows || row_off + kept_rows > verify_max_for<M>())
            throw std::runtime_error("invalid E2 batch PLE replay");
        const PleSlotState& ps = d.ple_slots[slot];
        ple_state_check<M>(d, ps.history, ps.snapshot, kept);
        ple_history_commit_kernel<M><<<unsigned((S + 255) / 256), 256, 0, d.stream>>>(
            static_cast<float*>(ps.history), static_cast<const float*>(ps.snapshot),
            static_cast<const float*>(kept) + row_off * S, kept_rows);
        check(hipGetLastError());
    });
}
