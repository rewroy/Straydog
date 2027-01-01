// Qwen's routed gate and up of the lattice formats (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) and of the K-quants (Q4_K, Q5_K, Q6_K: Qwen4's) on
// INT8 activations, the rows of a pass that route to one expert reading its weights once. Included after resident_moe.hpp's expert_source and
// before resident_expert_launch. The K-quants' rows are read in their GGUF layout on the GEMV's INT8 units (GemvQ8<kind>, resident_gate_up_kq8),
// a group's minimum against the activations' F32 sum of it, which the plan writes beside the rows.
//
// The F32 kernel (resident_expert_gemv) loads 128 bytes of activations and turns 32 grid bytes into floats for every 10 to 14 bytes of
// weights it reads, once for every (row, route) of the pass. Here a unit's eight grid words take their signs once, whatever the rows, and
// a row's unit is eight integer dots against its activations quantized to INT8 per 32 values with an F32 scale (gemv_q8_group, as the
// dense projections' inputs are): exact in INT32, then one F32 multiply-add.
//
// Two launches a pass. The first, one small block a row, writes what every block of the second reads, to a scratch of the device: the
// sign masks, the rows' quantized activations, and for each (row, route) of the pass the rows it evaluates -- rows of a pass share about
// a quarter of their routes, and the first row that routes to an expert from given weights takes up to three more that do, the others'
// blocks returning at their first load. The second is the weights' read: a block of it computes nothing before its rows but copies what
// it looks up -- the grid, the masks, its rows' activations -- from the scratch to its shared memory, and keeps no stack (a block that
// quantized its own activations and formed its own masks cost more than its rows' work once a row had more than two lanes, and one that
// kept the launch's plan in its threads' stacks took 3 us to return with nothing to do).
//
// A row's sums are those of the row alone: its own activations' scales, its own integers, the same lanes in the same order, so that what
// shares a pass does not change a row.
//
// A row in the SoA layout (expert_soa.hpp: a field of four units side by side) is walked four units at a load, as words of 16 and 4
// bytes -- a fifth of the load instructions -- every lanes-th such quad a lane; a native row (IQ2_XXS, a staged expert) a unit at a time
// (STRAYDOG_EXPERT_Q8_LANES: the lanes of a matrix row, a power of two up to 16; two, where it is not set).
#pragma once
#include "resident_expert_q8_common.hpp"

__host__ __device__ constexpr bool expert_q8_kind(int kind) { return kind == 16 || kind == 17 || kind == 18 || kind == 21 || kind == 22; }
// Sign masks a kind keeps: a mask to every eight sign bits (IQ2_S, IQ3_S), or to every seven stored ones (IQ2_XXS, IQ2_XS, IQ3_XXS: the
// eighth is their parity).
__host__ __device__ constexpr int expert_q8_masks(int kind) { return kind == 21 || kind == 22 ? 256 : 128; }
__device__ __forceinline__ const uint8_t* expert_q8_grid(int kind) {
    return kind == 16 ? iq_grid2xxs : kind == 17 ? iq_grid2xs : kind == 22 ? iq_grid2s : kind == 18 ? iq_grid3xxs : iq_grid3s;
}
// Byte j of the word is 0xff where bit j of the four is set.
__device__ __forceinline__ uint32_t expert_q8_spread4(uint32_t bits) { return ((bits * 0x00204081u) & 0x01010101u) * 0xffu; }
// expert_source of route `route` of the pass's row `row` (M::top_k routes a row), for the gate (role 0) or the up (1). No copy of the plan, and none of its arrays
// indexed by a number the thread computes: either makes the compiler keep the whole plan in every thread's stack, written at the
// kernel's entry -- 120 bytes of local memory a thread before a block with nothing to do could return (3200 such blocks took 116 us).
template<class M>
__device__ __forceinline__ const uint8_t* expert_q8_source(const MoeGroup* groups, const int32_t* selected, const ExpertGemv& plan, uint32_t row,
                                                           uint32_t route, uint32_t role) {
    constexpr uint32_t K = uint32_t(M::top_k);
    const int32_t* routes = selected + row * K;
    const uint32_t expert = uint32_t(routes[route]);
    const uint8_t* data = role ? groups[expert].weights[1].data : groups[expert].weights[0].data;
    if (data) return plan.only == 2 ? nullptr : data;
    const uint8_t* mapped = role ? plan.mapped[1] : plan.mapped[0];
    if (plan.only == 1 || !plan.assist || !mapped) return nullptr;
    const uint64_t within = role ? plan.bytes[0] : 0, bytes = role ? plan.bytes[1] : plan.bytes[0];
    if (plan.assign) {
        const int32_t slot = plan.assign[row * K + route];
        if (slot < 0) return nullptr;
        if (plan.stage) return plan.stage + uint64_t(slot) * plan.slot_bytes + within;
        return mapped + uint64_t(expert) * bytes;
    }
    uint32_t earlier = 0, absent = 0;
    for (uint32_t r = 0; r < K; ++r) {
        const bool missing = groups[routes[r]].weights[0].data == nullptr;
        absent += missing; earlier += missing && r < route;
    }
    if (earlier >= min(plan.assist, (5 * absent + 4) / 12)) return nullptr;
    if (plan.stage) return plan.stage + (uint64_t(row) * plan.assist + earlier) * plan.slot_bytes + within;
    return mapped + uint64_t(expert) * bytes;
}
// A unit's packed fields, of either layout: the grid codes, the signs, the high bits, the sub-scales and the block's scale.
struct ExpertQ8Unit { uint32_t q0, q1, signs, high, scale, d; };
template<int kind>
__device__ __forceinline__ ExpertQ8Unit expert_q8_unit(const uint8_t* data, uint32_t rows, uint32_t cols, uint32_t row_bytes, uint32_t layout, uint32_t row,
                                                       uint32_t unit) {
    ExpertQ8Unit u{};
    if constexpr (kind == 16) {
        // (IQ2_XXS in the SoA layout: the codes at 0, the sign and scale words after them, the blocks' scales by (block, row) after those)
        if (layout) {
            const uint32_t count = rows * (cols / 32), index = (unit / 4) * rows * 4 + row * 4 + unit % 4;
            u.q0 = reinterpret_cast<const uint32_t*>(data)[index];
            u.signs = reinterpret_cast<const uint32_t*>(data)[count + index];
            u.scale = u.signs >> 28;
            u.d = reinterpret_cast<const uint16_t*>(data + 8 * count)[(unit / 8) * rows + row];
            return u;
        }
    }
    if constexpr (kind == 17 || kind == 18 || kind == 21 || kind == 22) {
        if (layout) {
            Matrix m{};
            m.data = data; m.rows = rows; m.cols = cols;
            const ExpertSoaFields f = expert_soa_fields<kind>(m, row, unit);
            u.q0 = f.q0; u.q1 = f.q1; u.signs = f.signs; u.high = f.high; u.scale = f.scale; u.d = f.d;
            if constexpr (kind == 18) u.scale = f.signs >> 28;
            return u;
        }
    }
    constexpr uint32_t block_bytes = kind == 16 ? 66 : kind == 17 ? 74 : kind == 18 ? 98 : kind == 21 ? 110 : 82;
    const uint16_t* h = reinterpret_cast<const uint16_t*>(data + row * row_bytes + (unit / 8) * block_bytes);
    const unsigned ib = unit % 8;
    u.d = h[0];
    if constexpr (kind == 22) {
        u.q0 = iq_pair(h, 1 + 2 * ib);
        u.signs = iq_pair(h, 17 + 2 * ib);
        u.high = (h[33 + ib / 2] >> (8 * (ib & 1))) & 255;
        u.scale = (h[37 + ib / 2] >> (8 * (ib & 1))) & 255;
    } else if constexpr (kind == 16) {
        u.q0 = iq_pair(h, 1 + 4 * ib);
        u.signs = iq_pair(h, 3 + 4 * ib);
        u.scale = u.signs >> 28;
    } else {
        u.q0 = iq_pair(h, 1 + 4 * ib);
        u.q1 = iq_pair(h, 3 + 4 * ib);
        if constexpr (kind == 17) u.scale = (h[33 + ib / 2] >> (8 * (ib & 1))) & 255;
        else if constexpr (kind == 18) { u.signs = iq_pair(h, 33 + 2 * ib); u.scale = u.signs >> 28; }
        else {
            u.signs = iq_pair(h, 37 + 2 * ib);
            u.high = (h[33 + ib / 2] >> (8 * (ib & 1))) & 255;
            u.scale = ((h[53 + ib / 4] >> (8 * ((ib / 2) & 1))) >> (4 * (ib & 1))) & 15;
        }
    }
    return u;
}
// The unit's 32 grid values as eight words of signed bytes: a grid byte is 1 to 62, so where its mask byte is set (g ^ 0xff) + 1 is its
// negative in the byte, without a carry.
template<int kind>
__device__ __forceinline__ void expert_q8_words(const ExpertQ8Unit& u, const uint8_t* table, const uint2* masks, uint32_t (&words)[8]) {
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint2 g, m;
        if constexpr (kind == 22) {
            g = reinterpret_cast<const uint2*>(table)[((u.q0 >> (8 * l)) & 255) | ((u.high << (8 - 2 * l)) & 0x300)];
            m = masks[(u.signs >> (8 * l)) & 255];
        } else if constexpr (kind == 16) {
            g = reinterpret_cast<const uint2*>(table)[(u.q0 >> (8 * l)) & 255];
            m = masks[(u.signs >> (7 * l)) & 127];
        } else if constexpr (kind == 17) {
            const unsigned code = ((l < 2 ? u.q0 : u.q1) >> (16 * (l & 1))) & 0xffffu;
            g = reinterpret_cast<const uint2*>(table)[code & 511];
            m = masks[code >> 9];
        } else {
            const uint32_t pair = (l < 2 ? u.q0 : u.q1) >> (16 * (l & 1));
            if constexpr (kind == 18) {
                const uint32_t* grid = reinterpret_cast<const uint32_t*>(table);
                g = uint2{grid[pair & 255], grid[(pair >> 8) & 255]};
                m = masks[(u.signs >> (7 * l)) & 127];
            } else {
                const uint32_t* grid = reinterpret_cast<const uint32_t*>(table);
                g = uint2{grid[(pair & 255) | ((u.high << (8 - 2 * l)) & 256)], grid[((pair >> 8) & 255) | ((u.high << (7 - 2 * l)) & 256)]};
                m = masks[(u.signs >> (8 * l)) & 255];
            }
        }
        words[2 * l] = (g.x ^ m.x) + (m.x & 0x01010101u);
        words[2 * l + 1] = (g.y ^ m.y) + (m.y & 0x01010101u);
    }
}
// The unit against one row's staged activations: its integer sum with the sub-scales in, exact in INT32 (16 values of at most 62 * 127
// each, times at most 31).
template<int kind>
__device__ __forceinline__ int expert_q8_sum(const ExpertQ8Unit& u, const uint32_t (&words)[8], const uint32_t* x) {
    const uint4 a = reinterpret_cast<const uint4*>(x)[0], b = reinterpret_cast<const uint4*>(x)[1];
    int first = gemv_dot_s8s8(words[0], a.x, 0), second = gemv_dot_s8s8(words[4], b.x, 0);
    first = gemv_dot_s8s8(words[1], a.y, first); second = gemv_dot_s8s8(words[5], b.y, second);
    first = gemv_dot_s8s8(words[2], a.z, first); second = gemv_dot_s8s8(words[6], b.z, second);
    first = gemv_dot_s8s8(words[3], a.w, first); second = gemv_dot_s8s8(words[7], b.w, second);
    if constexpr (kind == 22 || kind == 17) return int(2 * (u.scale & 15) + 1) * first + int(2 * (u.scale >> 4) + 1) * second;
    else return int(2 * u.scale + 1) * (first + second);
}
// What a unit's integer sum is scaled by besides the activations' scale: IQ2's d * (0.5 + s) * 0.25 (IQ2_XXS's s the unit's, the others'
// one to each half), IQ3_XXS's d * (0.5 + s) * 0.5 and IQ3_S's d * (1 + 2 s), the (2 s + 1) in the integer.
template<int kind>
__device__ __forceinline__ float expert_q8_factor(const ExpertQ8Unit& u) {
    return gemv_half(u.d) * (kind == 21 ? 1.0f : kind == 18 ? 0.25f : 0.125f);
}
// Four units of a row in the SoA layout (units 4 * quad to 4 * quad + 3), their fields loaded as words: the planes hold a field of the
// four side by side (expert_soa_fields' places). `row16` is 16 * row; `step` is the bytes between a quad's fields and the next quad's in a
// plane of 4-byte fields (16 * rows), `count` the fields of a plane. The matrix's data is at a multiple of 16 bytes (the caller's check).
// All in 32-bit arithmetic: a slice is far below 4 GiB.
template<int kind>
__device__ __forceinline__ void expert_q8_quad(const uint8_t* data, uint32_t rows, uint32_t count, uint32_t row16, uint32_t quad, ExpertQ8Unit (&u)[4]) {
    static_assert(kind == 16 || kind == 17 || kind == 18 || kind == 21 || kind == 22);
    const uint32_t at = quad * rows * 16 + row16, narrow = at / 4, block = ((quad / 2) * rows) * 2 + row16 / 8;
    const uint4 a = *reinterpret_cast<const uint4*>(data + at), b = *reinterpret_cast<const uint4*>(data + 4 * count + at);
    const uint32_t first[4] = {a.x, a.y, a.z, a.w}, second[4] = {b.x, b.y, b.z, b.w};
    if constexpr (kind == 16) {
        const uint32_t d = *reinterpret_cast<const uint16_t*>(data + 8 * count + block);
        #pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = ExpertQ8Unit{first[j], 0, second[j], 0, second[j] >> 28, d};
        (void)narrow;
    } else if constexpr (kind == 17) {
        const uint32_t scale = *reinterpret_cast<const uint32_t*>(data + 8 * count + narrow);
        const uint32_t d = *reinterpret_cast<const uint16_t*>(data + 9 * count + block);
        #pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = ExpertQ8Unit{first[j], second[j], 0, 0, (scale >> (8 * j)) & 255, d};
    } else if constexpr (kind == 22) {
        const uint32_t high = *reinterpret_cast<const uint32_t*>(data + 8 * count + narrow);
        const uint32_t scale = *reinterpret_cast<const uint32_t*>(data + 9 * count + narrow);
        const uint32_t d = *reinterpret_cast<const uint16_t*>(data + 10 * count + block);
        #pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = ExpertQ8Unit{first[j], 0, second[j], (high >> (8 * j)) & 255, (scale >> (8 * j)) & 255, d};
    } else {
        const uint4 c = *reinterpret_cast<const uint4*>(data + 8 * count + at);
        const uint32_t signs[4] = {c.x, c.y, c.z, c.w};
        if constexpr (kind == 18) {
            const uint32_t d = *reinterpret_cast<const uint16_t*>(data + 12 * count + block);
            #pragma unroll
            for (int j = 0; j < 4; ++j) u[j] = ExpertQ8Unit{first[j], second[j], signs[j], 0, signs[j] >> 28, d};
        } else {
            const uint32_t high = *reinterpret_cast<const uint32_t*>(data + 12 * count + narrow);
            const uint32_t pairs = *reinterpret_cast<const uint16_t*>(data + 13 * count + (quad / 2) * rows * 4 + row16 / 4 + (quad % 2) * 2);
            const uint32_t d = *reinterpret_cast<const uint16_t*>(data + 13 * count + count / 2 + block);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                u[j] = ExpertQ8Unit{first[j], second[j], signs[j], (high >> (8 * j)) & 255, (pairs >> (8 * (j / 2) + 4 * (j & 1))) & 15, d};
        }
    }
}
// One unit against V staged rows, added to their sums.
template<int kind, int V>
__device__ __forceinline__ void expert_q8_add(const ExpertQ8Unit& u, uint32_t unit, const uint8_t* table, const uint2* masks,
                                              const uint32_t* const (&rows_x)[4], uint32_t words, float (&sums)[4]) {
    uint32_t grid[8];
    expert_q8_words<kind>(u, table, masks, grid);
    const float factor = expert_q8_factor<kind>(u);
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const uint32_t* x = rows_x[v];
        const float scale = reinterpret_cast<const float*>(x + words)[unit];
        sums[v] = fmaf(float(expert_q8_sum<kind>(u, grid, x + unit * 8)), factor * scale, sums[v]);
    }
}
// A lane's units of matrix row `row` against V staged rows. A row of the SoA layout is walked four units (a quad) at a load, every
// lanes-th quad from `sub`; a native row a unit at a time, every lanes-th unit from `sub`. A lane's sum is in the order of its units.
template<int kind, int V>
__device__ __forceinline__ void expert_q8_lane(const uint8_t* data, uint32_t rows, uint32_t cols, uint32_t row_bytes, uint32_t layout, uint32_t row, uint32_t sub,
                                               uint32_t lanes, const uint8_t* table, const uint2* masks, const uint32_t* const (&rows_x)[4], float (&sums)[4]) {
    const uint32_t units = cols / 32, words = cols / 4;
    if constexpr (kind == 16 || kind == 17 || kind == 18 || kind == 21 || kind == 22) {
        // (a slot whose planes are not at a multiple of 16 bytes, or whose units are not whole quads, is read a unit at a time below)
        if (layout && reinterpret_cast<uintptr_t>(data) % 16 == 0 && units % 8 == 0) {
            const uint32_t count = rows * units, row16 = row * 16;
            for (uint32_t quad = sub; quad < units / 4; quad += lanes) {
                ExpertQ8Unit u[4];
                expert_q8_quad<kind>(data, rows, count, row16, quad, u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) expert_q8_add<kind, V>(u[j], quad * 4 + j, table, masks, rows_x, words, sums);
            }
            return;
        }
    }
    for (uint32_t unit = sub; unit < units; unit += lanes)
        expert_q8_add<kind, V>(expert_q8_unit<kind>(data, rows, cols, row_bytes, layout, row, unit), unit, table, masks, rows_x, words, sums);
}
// The pass's scratch: a block a row (grid.y), 256 threads. Its first lanes quantize the row's activations, a lane a group of 32; its first
// top_k write the row's routes' entries (a (row, route) is row * top_k + route); the first row's block writes the masks as well.
template<class M>
__global__ void __launch_bounds__(256) resident_gate_up_q8_plan(const MoeGroup* groups, const int32_t* selected, ExpertGemv plan, const float* input,
                                                                size_t input_stride, uint8_t* scratch, uint32_t rows, uint32_t share, uint32_t cols) { SD_KERNEL_ACQUIRE;
    const uint32_t row = blockIdx.y, lane = threadIdx.x, each = uint32_t(expert_q8_row_words(cols));
    if (row == 0) {
        uint2* masks8 = reinterpret_cast<uint2*>(scratch + expert_q8_masks8_at);
        uint2* masks7 = reinterpret_cast<uint2*>(scratch + expert_q8_masks7_at);
        if (lane < 256) masks8[lane] = uint2{expert_q8_spread4(lane & 15), expert_q8_spread4(lane >> 4)};
        if (lane < 128) { const unsigned bits = iq_signs(lane); masks7[lane] = uint2{expert_q8_spread4(bits & 15), expert_q8_spread4(bits >> 4)}; }
    }
    if (lane < cols / 32) {
        uint32_t* rows_base = reinterpret_cast<uint32_t*>(scratch + expert_q8_rows_at);
        uint32_t* to = rows_base + row * each;
        // (and each group's F32 sum after the rows, expert_q8_sums_words: the K-quants' minimums take it)
        float* sums = reinterpret_cast<float*>(rows_base + expert_q8_sums_words()) + row * (cols / 32);
        gemv_q8_group(input + size_t(row) * input_stride + lane * 32, to + lane * 8, reinterpret_cast<float*>(to + cols / 4) + lane, sums + lane);
    }
    constexpr uint32_t K = uint32_t(M::top_k);
    if (lane >= K) return;
    const uint32_t route = lane, pair = row * K + route;
    uint32_t* entry = reinterpret_cast<uint32_t*>(scratch + expert_q8_entries_at) + pair * expert_q8_entry_words;
    const int32_t expert = selected[pair];
    const uint8_t* gate = expert_q8_source<M>(groups, selected, plan, row, route, 0);
    const Matrix &first = groups[expert].weights[0], &second = groups[expert].weights[1];
    // (the experts in SoA slots alone, or the K-quants' rows in VRAM: a staged expert's image, the host's native layout, is the F32 kernel's --
    // a lane a row reads such lattice rows a cache line a lane, and took three times as long as the SoA rows)
    if (!gate || !first.data || !second.data || !expert_q8_taken(first, second)) { entry[0] = 0; return; }
    // The rows that route to this expert from these weights, in order: every fourth leads, and takes the three after it.
    uint32_t earlier = 0, count = 1;
    entry[1] = pair;
    for (uint32_t other = 0; other < rows; ++other) {
        if (other == row || !share) continue;
        for (uint32_t r = 0; r < K; ++r) {
            if (selected[other * K + r] != expert || expert_q8_source<M>(groups, selected, plan, other, r, 0) != gate) continue;
            if (other < row) ++earlier;
            else if (count < expert_q8_share) entry[1 + count++] = other * K + r;
        }
    }
    const uint8_t* up = expert_q8_source<M>(groups, selected, plan, row, route, 1);
    entry[5] = 3;
    *reinterpret_cast<const uint8_t**>(entry + 6) = gate;
    *reinterpret_cast<const uint8_t**>(entry + 8) = up;
    entry[0] = earlier % expert_q8_share || !up ? 0 : count;
}
// Bytes of a kind's grid: 8 values a row (IQ2: 256, 512 and 1024 rows) or 4 (IQ3: 256 and 512 rows).
__host__ __device__ constexpr uint32_t expert_q8_grid_bytes(int kind) {
    return kind == 16 ? 256 * 8 : kind == 17 ? 512 * 8 : kind == 22 ? 1024 * 8 : kind == 18 ? 256 * 4 : 512 * 4;
}
// Shared memory of a block of the read (bytes): the kind's grid, its masks and the activations of the rows it evaluates, `rows` at the most; a
// K-quant's, the activations of expert_q8_share rows and their groups' sums, a row's words apart (GemvQ8Input's one stride).
__host__ __device__ constexpr size_t expert_q8_shared_bytes(int kind, size_t cols, size_t rows) {
    return expert_kq8_kind(kind) ? 2 * size_t(expert_q8_share) * expert_q8_row_words(cols) * 4
        : expert_q8_grid_bytes(kind) + size_t(expert_q8_masks(kind)) * 8 + (rows < expert_q8_share ? rows : expert_q8_share) * expert_q8_row_words(cols) * 4;
}
// The weights' read. grid.x: the waves of a route's gate and up (`waves` each, `lanes` lanes a matrix row) in blocks of eight; grid.y: the
// pass's (row, route), row * top_k + route. `output` takes a route's gate and up as resident_expert_gemv leaves them (2 x ffn a route).
// A block that has rows to evaluate first copies the grid, the masks and those rows' activations to its shared memory, 16 bytes a lane at
// a time (some ten instructions a lane): read from global memory in the loop they were two thirds of the launch (RTX 3090, 40 routes:
// 86 us, 59 without the grid and the masks' loads, 63 without the activations'; without the weights' own loads, 79).
template<class M, int kind>
__global__ void __launch_bounds__(256) resident_gate_up_q8(const uint8_t* scratch, float* output, size_t output_stride, uint32_t matrix_rows, uint32_t cols,
                                                           uint32_t row_bytes, uint32_t waves, uint32_t lanes) { SD_KERNEL_ACQUIRE;
    constexpr uint32_t K = uint32_t(M::top_k), F = uint32_t(M::ffn);
    extern __shared__ __align__(16) uint32_t expert_q8_lds[];
    const uint32_t* entry = reinterpret_cast<const uint32_t*>(scratch + expert_q8_entries_at) + blockIdx.y * expert_q8_entry_words;
    const uint32_t count = entry[0];
    if (!count) return;
    const uint32_t each = uint32_t(expert_q8_row_words(cols));
    constexpr uint32_t grid_chunks = expert_q8_grid_bytes(kind) / 16, mask_chunks = uint32_t(expert_q8_masks(kind)) / 2;
    {
        const uint4* grid = reinterpret_cast<const uint4*>(expert_q8_grid(kind));
        const uint4* signs = reinterpret_cast<const uint4*>(scratch + (kind == 21 || kind == 22 ? expert_q8_masks8_at : expert_q8_masks7_at));
        const uint4* rows = reinterpret_cast<const uint4*>(scratch + expert_q8_rows_at);
        uint4* to = reinterpret_cast<uint4*>(expert_q8_lds);
        const uint32_t row_chunks = each / 4, chunks = grid_chunks + mask_chunks + count * row_chunks;
        // (a lane's loads first, all of them, and then its stores: a load that misses the first cache takes about a microsecond here, and a
        // lane that stored each chunk before it loaded the next waited for its six loads one after another)
        constexpr uint32_t most = (expert_q8_grid_bytes(kind) / 16 + uint32_t(expert_q8_masks(kind)) / 2 + expert_q8_share * 256 + 255) / 256;
        const uint32_t user_rows[4] = {entry[1] / K, entry[2] / K, entry[3] / K, entry[4] / K};
        uint4 values[most];
        #pragma unroll
        for (uint32_t k = 0; k < most; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < grid_chunks) values[k] = grid[i];
            else if (i < grid_chunks + mask_chunks) values[k] = signs[i - grid_chunks];
            else if (i < chunks) {
                const uint32_t at = i - grid_chunks - mask_chunks, v = at / row_chunks;
                const uint32_t user = v == 0 ? user_rows[0] : v == 1 ? user_rows[1] : v == 2 ? user_rows[2] : user_rows[3];
                values[k] = rows[user * row_chunks + at % row_chunks];
            }
        }
        #pragma unroll
        for (uint32_t k = 0; k < most; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < chunks) to[i] = values[k];
        }
    }
    __syncthreads();
    const uint32_t wave = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, role = wave / waves;
    if (role >= 2) return;
    const uint32_t lane = threadIdx.x % 32, sub = lane % lanes, matrix_row = (wave % waves) * (32 / lanes) + lane / lanes;
    if (matrix_row >= matrix_rows) return;
    const uint8_t* data = role ? *reinterpret_cast<const uint8_t* const*>(entry + 8) : *reinterpret_cast<const uint8_t* const*>(entry + 6);
    const uint32_t layout = (entry[5] >> role) & 1;
    const uint8_t* table = reinterpret_cast<const uint8_t*>(expert_q8_lds);
    const uint2* masks = reinterpret_cast<const uint2*>(expert_q8_lds + grid_chunks * 4);
    const uint32_t* staged = expert_q8_lds + (grid_chunks + mask_chunks) * 4;
    const uint32_t* const rows_x[4] = {staged, staged + each, staged + 2 * each, staged + 3 * each};
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    switch (count) {
        case 1: expert_q8_lane<kind, 1>(data, matrix_rows, cols, row_bytes, layout, matrix_row, sub, lanes, table, masks, rows_x, sums); break;
        case 2: expert_q8_lane<kind, 2>(data, matrix_rows, cols, row_bytes, layout, matrix_row, sub, lanes, table, masks, rows_x, sums); break;
        case 3: expert_q8_lane<kind, 3>(data, matrix_rows, cols, row_bytes, layout, matrix_row, sub, lanes, table, masks, rows_x, sums); break;
        default: expert_q8_lane<kind, 4>(data, matrix_rows, cols, row_bytes, layout, matrix_row, sub, lanes, table, masks, rows_x, sums);
    }
    const uint32_t users[4] = {entry[1], entry[2], entry[3], entry[4]};
    #pragma unroll
    for (uint32_t v = 0; v < expert_q8_share; ++v) {
        if (v >= count) break;
        float total = sums[v];
        for (uint32_t offset = lanes / 2; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
        if (sub == 0) output[size_t(users[v] / K) * output_stride + (users[v] % K) * 2 * F + role * F + matrix_row] = total;
    }
}
// A lane's units of a K-quant matrix row (its bytes at `row`) against V staged rows, every lanes-th unit from `sub`, in the order of its units.
template<int kind, int V>
__device__ __forceinline__ void expert_kq8_lane(const uint8_t* row, uint32_t units, uint32_t sub, uint32_t lanes, const GemvQ8Input& in, float (&sums)[4]) {
    for (uint32_t unit = sub; unit < units; unit += lanes) {
        float r[V];
        GemvQ8<kind>::template dots<V>(row, unit, in, r);
        #pragma unroll
        for (int v = 0; v < V; ++v) sums[v] += r[v];
    }
}
// The K-quants' read: resident_gate_up_q8's grid, entries and outputs, with no grid or masks to stage -- the rows' activations alone and,
// expert_q8_share rows on, their groups' sums, each `each` words apart -- and a lane's units of its matrix row on GemvQ8<kind> (64 values a
// unit; Q6_K's 128). A row's sums are those of the row alone, as resident_gate_up_q8's.
template<class M, int kind>
__global__ void __launch_bounds__(256) resident_gate_up_kq8(const uint8_t* scratch, float* output, size_t output_stride, uint32_t matrix_rows, uint32_t cols,
                                                            uint32_t row_bytes, uint32_t waves, uint32_t lanes) { SD_KERNEL_ACQUIRE;
    static_assert(expert_kq8_kind(kind));
    constexpr uint32_t K = uint32_t(M::top_k), F = uint32_t(M::ffn);
    extern __shared__ __align__(16) uint32_t expert_q8_lds[];
    const uint32_t* entry = reinterpret_cast<const uint32_t*>(scratch + expert_q8_entries_at) + blockIdx.y * expert_q8_entry_words;
    const uint32_t count = entry[0];
    if (!count) return;
    const uint32_t each = uint32_t(expert_q8_row_words(cols)), groups = cols / 32, row_chunks = each / 4;
    float* staged_sums = reinterpret_cast<float*>(expert_q8_lds) + expert_q8_share * each;
    {
        const uint32_t* rows_base = reinterpret_cast<const uint32_t*>(scratch + expert_q8_rows_at);
        const uint4* rows = reinterpret_cast<const uint4*>(rows_base);
        const float* sums = reinterpret_cast<const float*>(rows_base + expert_q8_sums_words());
        uint4* to = reinterpret_cast<uint4*>(expert_q8_lds);
        const uint32_t user_rows[4] = {entry[1] / K, entry[2] / K, entry[3] / K, entry[4] / K};
        for (uint32_t i = threadIdx.x; i < count * row_chunks; i += blockDim.x) {
            const uint32_t v = i / row_chunks;
            const uint32_t user = v == 0 ? user_rows[0] : v == 1 ? user_rows[1] : v == 2 ? user_rows[2] : user_rows[3];
            to[i] = rows[user * row_chunks + i % row_chunks];
        }
        for (uint32_t i = threadIdx.x; i < count * groups; i += blockDim.x) {
            const uint32_t v = i / groups;
            const uint32_t user = v == 0 ? user_rows[0] : v == 1 ? user_rows[1] : v == 2 ? user_rows[2] : user_rows[3];
            staged_sums[v * each + i % groups] = sums[user * groups + i % groups];
        }
    }
    __syncthreads();
    const uint32_t wave = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, role = wave / waves;
    if (role >= 2) return;
    const uint32_t lane = threadIdx.x % 32, sub = lane % lanes, matrix_row = (wave % waves) * (32 / lanes) + lane / lanes;
    if (matrix_row >= matrix_rows) return;
    const uint8_t* data = role ? *reinterpret_cast<const uint8_t* const*>(entry + 8) : *reinterpret_cast<const uint8_t* const*>(entry + 6);
    const uint8_t* row = data + size_t(matrix_row) * row_bytes;
    const GemvQ8Input in{expert_q8_lds, reinterpret_cast<const float*>(expert_q8_lds + cols / 4), staged_sums, each};
    const uint32_t units = cols / uint32_t(GemvQ8<kind>::elements);
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    switch (count) {
        case 1: expert_kq8_lane<kind, 1>(row, units, sub, lanes, in, sums); break;
        case 2: expert_kq8_lane<kind, 2>(row, units, sub, lanes, in, sums); break;
        case 3: expert_kq8_lane<kind, 3>(row, units, sub, lanes, in, sums); break;
        default: expert_kq8_lane<kind, 4>(row, units, sub, lanes, in, sums);
    }
    const uint32_t users[4] = {entry[1], entry[2], entry[3], entry[4]};
    #pragma unroll
    for (uint32_t v = 0; v < expert_q8_share; ++v) {
        if (v >= count) break;
        float total = sums[v];
        for (uint32_t offset = lanes / 2; offset; offset /= 2) total += __shfl_xor(total, offset, 32);
        if (sub == 0) output[size_t(users[v] / K) * output_stride + (users[v] % K) * 2 * F + role * F + matrix_row] = total;
    }
}
// Whether the pass's stage is one the kernels above take (the caller's kernel where it is not).
template<class M>
inline bool resident_gate_up_q8_takes(const Device& d, const ResidentMoe& plan, const float* input, size_t tokens, size_t input_stride) {
    const Matrix &gate = plan.weights[0], &up = plan.weights[1];
    const int kind = gate.kind;
    // (the lattice kinds that have an SoA layout, expert_soa_eligible: the kernels read native rows as well, but a lane a row reads them a cache
    // line a lane, and they stay with the F32 kernel; the K-quants in their GGUF layout, whole 256-value blocks a row)
    const bool lattice = expert_q8_kind(kind) && expert_soa_eligible(kind, gate.rows, gate.cols);
    if (!(expert_q8_level() && (lattice || expert_kq8_kind(kind)) && up.kind == kind &&
          gate.rows == up.rows && gate.cols == up.cols && gate.rows == M::ffn && gate.cols % 256 == 0 && gate.cols / 32 <= 256 &&
          gate.cols <= expert_q8_scratch_cols && d.expert_q8_scratch && expert_q8_row_words(gate.cols) <= 4 * 256 &&
          expert_q8_shared_bytes(kind, gate.cols, tokens) <= gemv_q8_lds_limit && tokens && tokens <= expert_q8_rows_most &&
          reinterpret_cast<uintptr_t>(input) % 16 == 0 && (input_stride * 4) % 16 == 0)) {
        return false;
    }
    for (size_t e = 0; e < plan.experts; ++e) {
        const Matrix &g = plan.weights[e * 3], &u = plan.weights[e * 3 + 1];
        if (!g.data) continue;
        if (lattice) {
            if (g.layout > MATRIX_LAYOUT_LATTICE_SOA || (u.data && u.layout > MATRIX_LAYOUT_LATTICE_SOA)) return false;
        } else {
            if (g.layout != MATRIX_LAYOUT_NATIVE || (u.data && u.layout != MATRIX_LAYOUT_NATIVE)) return false;
        }
    }
    return true;
}
// Launches them for the pass's rows (a stage resident_gate_up_q8_takes).
template<class M>
inline void resident_gate_up_q8_launch(Device& d, const ResidentMoe& plan, const MoeGroup* groups, const int32_t* selected, ExpertGemv geometry,
                                       const float* input, float* output, size_t tokens, size_t input_stride, size_t output_stride) {
    for (size_t e = 0; e < plan.experts; ++e) {
        const Matrix &g = plan.weights[e * 3], &u = plan.weights[e * 3 + 1];
        if ((g.data && g.layout == MATRIX_LAYOUT_KQUANT_K16) || (u.data && u.layout == MATRIX_LAYOUT_KQUANT_K16)) {
            throw std::runtime_error("resident_gate_up_q8_launch does not accept Marlin-K16 layout");
        }
    }
    const Matrix &gate = plan.weights[0];
    const int kind = gate.kind;
    const int level = expert_q8_level();
    // Two lanes a matrix row for IQ SoA (two runs of 16 rows side by side); 8 lanes for K-quant native rows so a warp spans only 4 rows.
    const int lanes = expert_kq8_kind(kind) ? 8 : 2;
    const uint32_t share = expert_kq8_kind(kind) ? (expert_kq8_share() ? 1u : 0u) : (level == 1 ? 1u : 0u);
    static bool told[64] = {};
    if (!told[kind & 63]) {
        told[kind & 63] = true;
        std::fprintf(stderr, "Straydog expert Q8: routed gate and up of kind %d on INT8 activations, level %d, %d lanes a row, %zu rows a pass at the first\n",
                     kind, level, lanes, tokens);
    }
    uint8_t* scratch = d.expert_q8_scratch;
    const uint32_t waves = uint32_t((gate.rows * lanes + 31) / 32);
    resident_gate_up_q8_plan<M><<<dim3(1, unsigned(tokens)), 256, 0, d.stream>>>(groups, selected, geometry, input, input_stride, scratch, uint32_t(tokens),
                                                                             share, uint32_t(gate.cols));
    // (Blocks of 256 threads: one copies some 14 to 22 KB of tables before its rows, and an SM loads about 10 GB/s whatever the source, so
    // larger blocks copy less, but each takes longer to end and they came out slower: RTX 3090, 40 routes, 71 us at 256 threads, 87 at 512.)
    const int block = 256;
    const dim3 grid(unsigned((2 * size_t(waves) + 7) / 8), unsigned(tokens * M::top_k));
    const size_t shared = expert_q8_shared_bytes(kind, gate.cols, tokens);
    #define SD_EXPERT_Q8(format) \
        case format: resident_gate_up_q8<M, format><<<grid, block, shared, d.stream>>>(scratch, output, output_stride, uint32_t(gate.rows), uint32_t(gate.cols), \
                                                                             uint32_t(gate.row_bytes), waves, uint32_t(lanes)); break;
    #define SD_EXPERT_KQ8(format) \
        case format: resident_gate_up_kq8<M, format><<<grid, block, shared, d.stream>>>(scratch, output, output_stride, uint32_t(gate.rows), uint32_t(gate.cols), \
                                                                              uint32_t(gate.row_bytes), waves, uint32_t(lanes)); break;
    switch (kind) { SD_EXPERT_Q8(16) SD_EXPERT_Q8(17) SD_EXPERT_Q8(18) SD_EXPERT_Q8(21) SD_EXPERT_Q8(22) SD_EXPERT_KQ8(12) SD_EXPERT_KQ8(13) SD_EXPERT_KQ8(14) }
    #undef SD_EXPERT_Q8
    #undef SD_EXPERT_KQ8
    check(hipGetLastError());
}

#if !defined(__HIPCC__)
// ---- CUDA K-quant routed + shared gate+up+SiLU: zero-SMEM, 128B-coalesced lanes=16 ----
// Uses d.expert_q8_scratch directly from L1 cache (2.56-10.24 KiB input rows): zero SMEM, zero __syncthreads(),
// 4 consecutive lanes read one contiguous 128B cache line per super-block with 4-way L1 broadcast of header/qh, zero stack spill.

template<class M>
__device__ __forceinline__ const uint8_t* expert_kq8_source(const MoeGroup* groups, const int32_t* selected, const ExpertGemv& plan,
                                                            uint32_t row, uint32_t route, uint32_t role, bool allow_staged) {
    constexpr uint32_t K = uint32_t(M::top_k);
    const uint32_t expert = uint32_t(selected[row * K + route]);
    const uint8_t* data = role == 0 ? groups[expert].weights[0].data : role == 1 ? groups[expert].weights[1].data : groups[expert].weights[2].data;
    if (data) return plan.only == 2 ? nullptr : data;
    if (!allow_staged || plan.only == 1 || !plan.assist || !plan.stage || !plan.assign) return nullptr;
    const int32_t slot = plan.assign[row * K + route];
    if (slot < 0) return nullptr;
    const uint64_t within = (role > 0 ? plan.bytes[0] : 0ull) + (role > 1 ? plan.bytes[1] : 0ull);
    return plan.stage + uint64_t(slot) * plan.slot_bytes + within;
}

template<class M>
__global__ void __launch_bounds__(256) resident_kq8_plan(const MoeGroup* groups, const int32_t* selected, ExpertGemv plan,
                                                         const float* input, size_t input_stride, uint8_t* scratch,
                                                         uint32_t rows, uint32_t share, uint32_t cols, uint32_t allow_staged) {
    SD_KERNEL_ACQUIRE;
    const uint32_t row = blockIdx.y, lane = threadIdx.x;
    if (lane < cols / 32) {
        const uint32_t each = uint32_t(expert_q8_row_words(cols));
        uint32_t* rows_base = reinterpret_cast<uint32_t*>(scratch + expert_q8_rows_at);
        uint32_t* to = rows_base + row * each;
        float* sums = reinterpret_cast<float*>(rows_base + expert_q8_sums_words()) + row * (cols / 32);
        gemv_q8_group(input + size_t(row) * input_stride + lane * 32, to + lane * 8, reinterpret_cast<float*>(to + cols / 4) + lane, sums + lane);
    }
    constexpr uint32_t K = uint32_t(M::top_k);
    if (lane >= K) return;
    const uint32_t route = lane, pair = row * K + route;
    uint32_t* entry = reinterpret_cast<uint32_t*>(scratch + expert_q8_entries_at) + pair * expert_q8_entry_words;
    const int32_t expert = selected[pair];
    const bool staged = allow_staged != 0;
    const uint8_t* gate = expert_kq8_source<M>(groups, selected, plan, row, route, 0, staged);
    const uint8_t* up = expert_kq8_source<M>(groups, selected, plan, row, route, 1, staged);
    if (!gate || !up) { entry[0] = 0; return; }
    uint32_t earlier = 0, count = 1;
    entry[1] = pair;
    if (share) {
        for (uint32_t other = 0; other < rows; ++other) {
            if (other == row) continue;
            for (uint32_t r = 0; r < K; ++r) {
                if (selected[other * K + r] != expert) continue;
                if (expert_kq8_source<M>(groups, selected, plan, other, r, 0, staged) != gate) continue;
                if (other < row) ++earlier;
                else if (count < expert_q8_share) entry[1 + count++] = other * K + r;
            }
        }
    }
    entry[5] = 0;
    *reinterpret_cast<const uint8_t**>(entry + 6) = gate;
    *reinterpret_cast<const uint8_t**>(entry + 8) = up;
    entry[0] = (earlier % expert_q8_share) ? 0u : count;
}

// One 64-value pair of Q4_K (12) against V L1-cached INT8 rows (4 consecutive lanes share one 144B super-block).
template<int V>
__device__ __forceinline__ void expert_kq8_q4k_pair(const uint8_t* __restrict__ row_ptr, uint32_t unit,
                                                    const uint32_t* const (&xq_ptrs)[4],
                                                    const float* const (&xd_ptrs)[4],
                                                    const float* const (&xs_ptrs)[4],
                                                    float (&sums)[4]) {
    const uint8_t* blk = row_ptr + size_t(unit >> 2) * 144u;
    const uint32_t pair = unit & 3u;
    const uint4 header = *reinterpret_cast<const uint4*>(blk);
    const uint4* packed = reinterpret_cast<const uint4*>(blk + 16u + 32u * pair);
    const uint4 q0 = packed[0], q1 = packed[1];
    uint32_t scales, mins;
    gemv_pair_scale_min(int(pair), header.y, header.z, header.w, scales, mins);
    const float d = gemv_half(header.x), dmin = gemv_half(header.x >> 16);
    const float sc0 = float(scales & 255u), sc1 = float(scales >> 8);
    const float mn0 = float(mins & 255u), mn1 = float(mins >> 8);
    const uint32_t c00 = q0.x & 0x0F0F0F0Fu, c01 = q0.y & 0x0F0F0F0Fu, c02 = q0.z & 0x0F0F0F0Fu, c03 = q0.w & 0x0F0F0F0Fu;
    const uint32_t c04 = q1.x & 0x0F0F0F0Fu, c05 = q1.y & 0x0F0F0F0Fu, c06 = q1.z & 0x0F0F0F0Fu, c07 = q1.w & 0x0F0F0F0Fu;
    int s0[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xq_ptrs[v] + unit * 16u);
        const uint4 xa = x4[0], xb = x4[1];
        int a = gemv_dot_u8s8(c00, xa.x, 0);
        a = gemv_dot_u8s8(c01, xa.y, a);
        a = gemv_dot_u8s8(c02, xa.z, a);
        a = gemv_dot_u8s8(c03, xa.w, a);
        a = gemv_dot_u8s8(c04, xb.x, a);
        a = gemv_dot_u8s8(c05, xb.y, a);
        a = gemv_dot_u8s8(c06, xb.z, a);
        s0[v] = gemv_dot_u8s8(c07, xb.w, a);
    }
    const uint32_t c10 = (q0.x >> 4) & 0x0F0F0F0Fu, c11 = (q0.y >> 4) & 0x0F0F0F0Fu, c12 = (q0.z >> 4) & 0x0F0F0F0Fu, c13 = (q0.w >> 4) & 0x0F0F0F0Fu;
    const uint32_t c14 = (q1.x >> 4) & 0x0F0F0F0Fu, c15 = (q1.y >> 4) & 0x0F0F0F0Fu, c16 = (q1.z >> 4) & 0x0F0F0F0Fu, c17 = (q1.w >> 4) & 0x0F0F0F0Fu;
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xq_ptrs[v] + unit * 16u + 8u);
        const uint4 xc = x4[0], xdw = x4[1];
        int s1 = gemv_dot_u8s8(c10, xc.x, 0);
        s1 = gemv_dot_u8s8(c11, xc.y, s1);
        s1 = gemv_dot_u8s8(c12, xc.z, s1);
        s1 = gemv_dot_u8s8(c13, xc.w, s1);
        s1 = gemv_dot_u8s8(c14, xdw.x, s1);
        s1 = gemv_dot_u8s8(c15, xdw.y, s1);
        s1 = gemv_dot_u8s8(c16, xdw.z, s1);
        s1 = gemv_dot_u8s8(c17, xdw.w, s1);
        const float* xd = xd_ptrs[v] + unit * 2u;
        const float* xs = xs_ptrs[v] + unit * 2u;
        sums[v] += d * (sc0 * xd[0] * float(s0[v]) + sc1 * xd[1] * float(s1))
                 - dmin * (mn0 * xs[0] + mn1 * xs[1]);
    }
}

// One 64-value pair of Q5_K (13) against V L1-cached INT8 rows (4 consecutive lanes share header+qh in L1 and read 128B contiguous qs).
template<int V>
__device__ __forceinline__ void expert_kq8_q5k_pair(const uint8_t* __restrict__ row_ptr, uint32_t unit,
                                                    const uint32_t* const (&xq_ptrs)[4],
                                                    const float* const (&xd_ptrs)[4],
                                                    const float* const (&xs_ptrs)[4],
                                                    float (&sums)[4]) {
    const uint8_t* blk = row_ptr + size_t(unit >> 2) * 176u;
    const uint32_t pair = unit & 3u;
    const uint4 header = *reinterpret_cast<const uint4*>(blk);
    const uint4 h0 = reinterpret_cast<const uint4*>(blk + 16u)[0];
    const uint4 h1 = reinterpret_cast<const uint4*>(blk + 16u)[1];
    const uint4* packed = reinterpret_cast<const uint4*>(blk + 48u + 32u * pair);
    const uint4 q0 = packed[0], q1 = packed[1];
    uint32_t scales, mins;
    gemv_pair_scale_min(int(pair), header.y, header.z, header.w, scales, mins);
    const float d = gemv_half(header.x), dmin = gemv_half(header.x >> 16);
    const float sc0 = float(scales & 255u), sc1 = float(scales >> 8);
    const float mn0 = float(mins & 255u), mn1 = float(mins >> 8);
    const unsigned sh0 = 2u * pair, sh1 = 2u * pair + 1u;
    const uint32_t c00 = (q0.x & 0x0F0F0F0Fu) | (((h0.x >> sh0) & 0x01010101u) << 4);
    const uint32_t c01 = (q0.y & 0x0F0F0F0Fu) | (((h0.y >> sh0) & 0x01010101u) << 4);
    const uint32_t c02 = (q0.z & 0x0F0F0F0Fu) | (((h0.z >> sh0) & 0x01010101u) << 4);
    const uint32_t c03 = (q0.w & 0x0F0F0F0Fu) | (((h0.w >> sh0) & 0x01010101u) << 4);
    const uint32_t c04 = (q1.x & 0x0F0F0F0Fu) | (((h1.x >> sh0) & 0x01010101u) << 4);
    const uint32_t c05 = (q1.y & 0x0F0F0F0Fu) | (((h1.y >> sh0) & 0x01010101u) << 4);
    const uint32_t c06 = (q1.z & 0x0F0F0F0Fu) | (((h1.z >> sh0) & 0x01010101u) << 4);
    const uint32_t c07 = (q1.w & 0x0F0F0F0Fu) | (((h1.w >> sh0) & 0x01010101u) << 4);
    int s0[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xq_ptrs[v] + unit * 16u);
        const uint4 xa = x4[0], xb = x4[1];
        int a = gemv_dot_u8s8(c00, xa.x, 0);
        a = gemv_dot_u8s8(c01, xa.y, a);
        a = gemv_dot_u8s8(c02, xa.z, a);
        a = gemv_dot_u8s8(c03, xa.w, a);
        a = gemv_dot_u8s8(c04, xb.x, a);
        a = gemv_dot_u8s8(c05, xb.y, a);
        a = gemv_dot_u8s8(c06, xb.z, a);
        s0[v] = gemv_dot_u8s8(c07, xb.w, a);
    }
    const uint32_t c10 = ((q0.x >> 4) & 0x0F0F0F0Fu) | (((h0.x >> sh1) & 0x01010101u) << 4);
    const uint32_t c11 = ((q0.y >> 4) & 0x0F0F0F0Fu) | (((h0.y >> sh1) & 0x01010101u) << 4);
    const uint32_t c12 = ((q0.z >> 4) & 0x0F0F0F0Fu) | (((h0.z >> sh1) & 0x01010101u) << 4);
    const uint32_t c13 = ((q0.w >> 4) & 0x0F0F0F0Fu) | (((h0.w >> sh1) & 0x01010101u) << 4);
    const uint32_t c14 = ((q1.x >> 4) & 0x0F0F0F0Fu) | (((h1.x >> sh1) & 0x01010101u) << 4);
    const uint32_t c15 = ((q1.y >> 4) & 0x0F0F0F0Fu) | (((h1.y >> sh1) & 0x01010101u) << 4);
    const uint32_t c16 = ((q1.z >> 4) & 0x0F0F0F0Fu) | (((h1.z >> sh1) & 0x01010101u) << 4);
    const uint32_t c17 = ((q1.w >> 4) & 0x0F0F0F0Fu) | (((h1.w >> sh1) & 0x01010101u) << 4);
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xq_ptrs[v] + unit * 16u + 8u);
        const uint4 xc = x4[0], xdw = x4[1];
        int s1 = gemv_dot_u8s8(c10, xc.x, 0);
        s1 = gemv_dot_u8s8(c11, xc.y, s1);
        s1 = gemv_dot_u8s8(c12, xc.z, s1);
        s1 = gemv_dot_u8s8(c13, xc.w, s1);
        s1 = gemv_dot_u8s8(c14, xdw.x, s1);
        s1 = gemv_dot_u8s8(c15, xdw.y, s1);
        s1 = gemv_dot_u8s8(c16, xdw.z, s1);
        s1 = gemv_dot_u8s8(c17, xdw.w, s1);
        const float* xd = xd_ptrs[v] + unit * 2u;
        const float* xs = xs_ptrs[v] + unit * 2u;
        sums[v] += d * (sc0 * xd[0] * float(s0[v]) + sc1 * xd[1] * float(s1))
                 - dmin * (mn0 * xs[0] + mn1 * xs[1]);
    }
}

// One 64-value quarter of a 210-byte Q6_K super-block (unit = b*4 + half*2 + qtr):
// qtr=0 evaluates k=0,2 (low[0..7]), qtr=1 evaluates k=1,3 (low[8..15]). 4 consecutive lanes read 128B contiguous ql with zero stack spill.
template<int V>
__device__ __forceinline__ void expert_kq8_q6k_quarter(const uint8_t* __restrict__ row_ptr, uint32_t unit,
                                                       const uint32_t* const (&xq_ptrs)[4],
                                                       const float* const (&xd_ptrs)[4],
                                                       float (&sums)[4]) {
    const uint32_t b = unit >> 2, half = (unit >> 1) & 1u, qtr = unit & 1u;
    const uint8_t* blk = row_ptr + size_t(b) * 210u;
    const uintptr_t address = reinterpret_cast<uintptr_t>(blk);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(address & ~uintptr_t(3));
    const uint32_t shift = uint32_t(address & 3);
    uint32_t lo[8], high[8];
    {
        const uint32_t lo_off = 16u * half + 8u * qtr;
        uint32_t prev = base[lo_off];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t next = (shift || i < 7) ? base[lo_off + i + 1] : 0u;
            lo[i] = gemv_realign(prev, next, shift);
            prev = next;
        }
    }
    {
        const uint32_t hi_off = 32u + 8u * half;
        uint32_t prev = base[hi_off];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t next = (shift || i < 7) ? base[hi_off + i + 1] : 0u;
            high[i] = gemv_realign(prev, next, shift);
            prev = next;
        }
    }
    const uint32_t w0 = base[48u + 2u * half], w1 = base[49u + 2u * half];
    const uint32_t w2 = shift ? base[50u + 2u * half] : 0u;
    const uint32_t sc0_w = gemv_realign(w0, w1, shift), sc1_w = gemv_realign(w1, w2, shift);
    const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk + 208u));
    const uint32_t g0 = b * 8u + half * 4u + qtr;
    const uint32_t g2 = g0 + 2u;
    const unsigned hsh0 = 2u * qtr, hsh2 = 4u + 2u * qtr;
    const int sc0_lo = int(int8_t(uint8_t(sc0_w >> (16u * qtr))));
    const int sc0_hi = int(int8_t(uint8_t(sc0_w >> (16u * qtr + 8u))));
    const int sc2_lo = int(int8_t(uint8_t(sc1_w >> (16u * qtr))));
    const int sc2_hi = int(int8_t(uint8_t(sc1_w >> (16u * qtr + 8u))));
    float res[V];
    {
        uint32_t q[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m)
            q[m] = gemv_q6_signed((lo[m] & 0x0F0F0F0Fu) | (((high[m] >> hsh0) & 0x03030303u) << 4));
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xq_ptrs[v] + g0 * 8u);
            const uint4 xa = x4[0], xb = x4[1];
            int l = gemv_dot_s8s8(q[0], xa.x, 0);
            l = gemv_dot_s8s8(q[1], xa.y, l);
            l = gemv_dot_s8s8(q[2], xa.z, l);
            l = gemv_dot_s8s8(q[3], xa.w, l);
            int h = gemv_dot_s8s8(q[4], xb.x, 0);
            h = gemv_dot_s8s8(q[5], xb.y, h);
            h = gemv_dot_s8s8(q[6], xb.z, h);
            h = gemv_dot_s8s8(q[7], xb.w, h);
            res[v] = xd_ptrs[v][g0] * float(sc0_lo * l + sc0_hi * h);
        }
    }
    {
        uint32_t q[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m)
            q[m] = gemv_q6_signed(((lo[m] >> 4) & 0x0F0F0F0Fu) | (((high[m] >> hsh2) & 0x03030303u) << 4));
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xq_ptrs[v] + g2 * 8u);
            const uint4 xa = x4[0], xb = x4[1];
            int l = gemv_dot_s8s8(q[0], xa.x, 0);
            l = gemv_dot_s8s8(q[1], xa.y, l);
            l = gemv_dot_s8s8(q[2], xa.z, l);
            l = gemv_dot_s8s8(q[3], xa.w, l);
            int h = gemv_dot_s8s8(q[4], xb.x, 0);
            h = gemv_dot_s8s8(q[5], xb.y, h);
            h = gemv_dot_s8s8(q[6], xb.z, h);
            h = gemv_dot_s8s8(q[7], xb.w, h);
            sums[v] += d * fmaf(xd_ptrs[v][g2], float(sc2_lo * l + sc2_hi * h), res[v]);
        }
    }
}

// One 34-byte Q8_0 block (32 values) against V L1-cached INT8 rows, strictly in-bounds tail load.
template<int V>
__device__ __forceinline__ void expert_kq8_q80_unit(const uint8_t* __restrict__ row_ptr, uint32_t grp,
                                                    const uint32_t* const (&xq_ptrs)[4],
                                                    const float* const (&xd_ptrs)[4],
                                                    float (&sums)[4]) {
    const uint8_t* blk = row_ptr + size_t(grp) * 34u;
    const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
    const uintptr_t address = reinterpret_cast<uintptr_t>(blk + 2u);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(address & ~uintptr_t(3));
    const bool odd = (address & 2u) != 0;
    uint32_t q[8];
    if (!odd) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = base[i];
    } else {
        uint32_t prev = base[0];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t next = base[i + 1];
            q[i] = gemv_realign(prev, next, 2);
            prev = next;
        }
    }
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xq_ptrs[v] + grp * 8u);
        const uint4 xa = x4[0], xb = x4[1];
        int s = gemv_dot_s8s8(q[0], xa.x, 0);
        s = gemv_dot_s8s8(q[1], xa.y, s);
        s = gemv_dot_s8s8(q[2], xa.z, s);
        s = gemv_dot_s8s8(q[3], xa.w, s);
        s = gemv_dot_s8s8(q[4], xb.x, s);
        s = gemv_dot_s8s8(q[5], xb.y, s);
        s = gemv_dot_s8s8(q[6], xb.z, s);
        s = gemv_dot_s8s8(q[7], xb.w, s);
        sums[v] = fmaf(d * xd_ptrs[v][grp], float(s), sums[v]);
    }
}

template<int kind, int V, uint32_t LANES>
__device__ __forceinline__ void expert_kq8_eval_units(const uint8_t* __restrict__ row_ptr, uint32_t sub, uint32_t cols,
                                                      const uint32_t* const (&xq_ptrs)[4],
                                                      const float* const (&xd_ptrs)[4],
                                                      const float* const (&xs_ptrs)[4],
                                                      bool is_q80, float (&sums)[4]) {
    if (is_q80) {
        const uint32_t n_groups = cols / 32u;
        #pragma unroll 1
        for (uint32_t g = sub; g < n_groups; g += LANES)
            expert_kq8_q80_unit<V>(row_ptr, g, xq_ptrs, xd_ptrs, sums);
        return;
    }
    const uint32_t n_units = cols / 64u;
    #pragma unroll 1
    for (uint32_t u = sub; u < n_units; u += LANES) {
        if constexpr (kind == 12) expert_kq8_q4k_pair<V>(row_ptr, u, xq_ptrs, xd_ptrs, xs_ptrs, sums);
        else if constexpr (kind == 13) expert_kq8_q5k_pair<V>(row_ptr, u, xq_ptrs, xd_ptrs, xs_ptrs, sums);
        else expert_kq8_q6k_quarter<V>(row_ptr, u, xq_ptrs, xd_ptrs, sums);
    }
}

// Fused K-quant routed + shared gate + up + SiLU(gate)*up on INT8 activations (zero SMEM, zero __syncthreads()).
// Block = 256 threads (8 warps); each warp handles 1 output row (lanes 0..15 gate, lanes 16..31 up),
// 8 output rows/block -> grid.x = F / 8 (64 blocks/expert on Qwen4). 4 consecutive lanes hit one 128B cache line.
template<class M, int kind>
__global__ void __launch_bounds__(256) resident_gate_up_kq8_fused(const uint8_t* __restrict__ scratch, float* __restrict__ product,
                                                                  size_t output_stride, uint32_t tokens, uint32_t routed_row_bytes,
                                                                  const uint8_t* __restrict__ sh_gate, const uint8_t* __restrict__ sh_up,
                                                                  uint32_t sh_row_bytes, uint32_t sh_is_q8) {
    SD_KERNEL_ACQUIRE;
    static_assert(expert_kq8_kind(kind));
    constexpr uint32_t K = uint32_t(M::top_k), F = uint32_t(M::ffn), H = uint32_t(M::hidden);
    static_assert(H % 256 == 0);
    const uint32_t routed_y = tokens * K;
    const bool is_shared = blockIdx.y >= routed_y;
    uint32_t count = 0, base_v = 0;
    uint32_t users[4] = {}, user_rows[4] = {};
    const uint8_t *gate_ptr = nullptr, *up_ptr = nullptr;
    if (!is_shared) {
        const uint32_t* entry = reinterpret_cast<const uint32_t*>(scratch + expert_q8_entries_at) + blockIdx.y * expert_q8_entry_words;
        count = entry[0];
        if (!count) return;
        users[0] = entry[1]; users[1] = entry[2]; users[2] = entry[3]; users[3] = entry[4];
        user_rows[0] = users[0] / K; user_rows[1] = users[1] / K; user_rows[2] = users[2] / K; user_rows[3] = users[3] / K;
        gate_ptr = *reinterpret_cast<const uint8_t* const*>(entry + 6);
        up_ptr = *reinterpret_cast<const uint8_t* const*>(entry + 8);
    } else {
        base_v = (blockIdx.y - routed_y) * expert_q8_share;
        if (base_v >= tokens) return;
        count = min(uint32_t(expert_q8_share), tokens - base_v);
        user_rows[0] = base_v; user_rows[1] = base_v + 1u; user_rows[2] = base_v + 2u; user_rows[3] = base_v + 3u;
        gate_ptr = sh_gate;
        up_ptr = sh_up;
    }

    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t matrix_row = blockIdx.x * 8u + wave;
    if (matrix_row >= F) return;
    const bool is_up = lane >= 16u;
    const uint32_t sub = lane & 15u;

    constexpr uint32_t each = uint32_t(expert_q8_row_words(H)), n_groups = H / 32u;
    const uint32_t* rows_base = reinterpret_cast<const uint32_t*>(scratch + expert_q8_rows_at);
    const float* sums_base = reinterpret_cast<const float*>(rows_base + expert_q8_sums_words());
    const uint32_t* xq_ptrs[4];
    const float* xd_ptrs[4];
    const float* xs_ptrs[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint32_t ur = user_rows[v];
        xq_ptrs[v] = rows_base + size_t(ur) * each;
        xd_ptrs[v] = reinterpret_cast<const float*>(xq_ptrs[v] + H / 4u);
        xs_ptrs[v] = sums_base + size_t(ur) * n_groups;
    }

    const uint32_t row_bytes = is_shared ? sh_row_bytes : routed_row_bytes;
    const uint8_t* row_ptr = (is_up ? up_ptr : gate_ptr) + size_t(matrix_row) * row_bytes;
    const bool is_q80 = is_shared && (sh_is_q8 != 0);
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    switch (count) {
        case 1: expert_kq8_eval_units<kind, 1, 16u>(row_ptr, sub, H, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
        case 2: expert_kq8_eval_units<kind, 2, 16u>(row_ptr, sub, H, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
        case 3: expert_kq8_eval_units<kind, 3, 16u>(row_ptr, sub, H, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
        default: expert_kq8_eval_units<kind, 4, 16u>(row_ptr, sub, H, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
    }

    #pragma unroll
    for (uint32_t v = 0; v < expert_q8_share; ++v) {
        if (v >= count) break;
        float val = sums[v];
        val += __shfl_xor(val, 8, 32);
        val += __shfl_xor(val, 4, 32);
        val += __shfl_xor(val, 2, 32);
        val += __shfl_xor(val, 1, 32);
        const float up_val = __shfl_xor(val, 16, 32);
        if (!is_up && sub == 0u) {
            const float prod = val * hc_sigmoid(val) * up_val;
            if (!is_shared) {
                const uint32_t p = users[v];
                product[size_t(p / K) * output_stride + size_t(p % K) * F + matrix_row] = prod;
            } else {
                product[size_t(base_v + v) * output_stride + size_t(K) * F + matrix_row] = prod;
            }
        }
    }
}

// CUDA Marlin-K16 (layout == 3) fused routed gate+up+SiLU + native shared gate+up+SiLU on INT8 activations.
// Grid: (F / 64, tokens * K + shared_slices), 256 threads (8 warps):
//   routed: warps 0..3 Gate (64 rows), warps 4..7 Up (64 rows), 100% 16B coalesced uint4 loads + __dp4a + __shfl_xor(16).
//   shared: native (Q8_0 or routed kind), each warp covers 8 rows via existing expert_kq8_eval_units.
template<class M, int kind>
__global__ void __launch_bounds__(256) resident_gate_up_kq8_fused_k16(const uint8_t* __restrict__ scratch, float* __restrict__ product,
                                                                      size_t output_stride, uint32_t tokens,
                                                                      const uint8_t* __restrict__ sh_gate, const uint8_t* __restrict__ sh_up,
                                                                      uint32_t sh_row_bytes, uint32_t sh_is_q8) {
    SD_KERNEL_ACQUIRE;
    static_assert(kind == 12 || kind == 13);
    constexpr uint32_t K = uint32_t(M::top_k), F = uint32_t(M::ffn), H = uint32_t(M::hidden);
    static_assert(F % 64 == 0 && H % 256 == 0);
    constexpr uint32_t units = H / 256u;
    const uint32_t routed_y = tokens * K;
    const bool is_shared = blockIdx.y >= routed_y;
    uint32_t count = 0u, base_v = 0u;
    uint32_t users[4] = {}, user_rows[4] = {};
    const uint8_t *gate_ptr = nullptr, *up_ptr = nullptr;
    if (!is_shared) {
        const uint32_t* entry = reinterpret_cast<const uint32_t*>(scratch + expert_q8_entries_at) + blockIdx.y * expert_q8_entry_words;
        count = entry[0];
        if (!count) return;
        users[0] = entry[1]; users[1] = entry[2]; users[2] = entry[3]; users[3] = entry[4];
        user_rows[0] = users[0] / K; user_rows[1] = users[1] / K; user_rows[2] = users[2] / K; user_rows[3] = users[3] / K;
        gate_ptr = *reinterpret_cast<const uint8_t* const*>(entry + 6);
        up_ptr = *reinterpret_cast<const uint8_t* const*>(entry + 8);
    } else {
        base_v = (blockIdx.y - routed_y) * expert_q8_share;
        if (base_v >= tokens) return;
        count = min(uint32_t(expert_q8_share), tokens - base_v);
        user_rows[0] = base_v; user_rows[1] = base_v + 1u; user_rows[2] = base_v + 2u; user_rows[3] = base_v + 3u;
    }

    constexpr uint32_t each = uint32_t(expert_q8_row_words(H)), n_groups = H / 32u;
    const uint32_t* rows_base = reinterpret_cast<const uint32_t*>(scratch + expert_q8_rows_at);
    const float* sums_base = reinterpret_cast<const float*>(rows_base + expert_q8_sums_words());
    const uint32_t* xq_ptrs[4];
    const float* xd_ptrs[4];
    const float* xs_ptrs[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint32_t ur = user_rows[v];
        xq_ptrs[v] = rows_base + size_t(ur) * each;
        xd_ptrs[v] = reinterpret_cast<const float*>(xq_ptrs[v] + H / 4u);
        xs_ptrs[v] = sums_base + size_t(ur) * n_groups;
    }

    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (is_shared) {
        const bool is_up = lane >= 16u;
        const uint32_t sub = lane & 15u;
        const bool is_q80 = (sh_is_q8 != 0);
        for (uint32_t r_it = 0u; r_it < 8u; ++r_it) {
            const uint32_t matrix_row = blockIdx.x * 64u + wave * 8u + r_it;
            const uint8_t* row_ptr = (is_up ? sh_up : sh_gate) + size_t(matrix_row) * sh_row_bytes;
            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            switch (count) {
                case 1: expert_kq8_eval_units<kind, 1, 16u>(row_ptr, sub, H, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
                case 2: expert_kq8_eval_units<kind, 2, 16u>(row_ptr, sub, H, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
                case 3: expert_kq8_eval_units<kind, 3, 16u>(row_ptr, sub, H, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
                default: expert_kq8_eval_units<kind, 4, 16u>(row_ptr, sub, H, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
            }
            #pragma unroll
            for (uint32_t v = 0u; v < expert_q8_share; ++v) {
                if (v >= count) break;
                float val = sums[v];
                val += __shfl_xor(val, 8, 32);
                val += __shfl_xor(val, 4, 32);
                val += __shfl_xor(val, 2, 32);
                val += __shfl_xor(val, 1, 32);
                const float up_val = __shfl_xor(val, 16, 32);
                if (!is_up && sub == 0u) {
                    product[size_t(base_v + v) * output_stride + size_t(K) * F + matrix_row] = val * hc_sigmoid(val) * up_val;
                }
            }
        }
        return;
    }

    const unsigned r = lane & 15u, half = lane >> 4;
    const bool is_up = wave >= 4u;
    const uint32_t local_w = wave & 3u;
    const size_t tile = size_t(blockIdx.x) * 4u + size_t(local_w);
    constexpr size_t ub = kquant_k16_unit_bytes(kind);
    const uint8_t* tile_base = (is_up ? up_ptr : gate_ptr) + tile * size_t(units) * ub;

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    switch (count) {
        case 1:
            #pragma unroll 1
            for (uint32_t u = 0u; u < units; ++u)
                moe_k16_q4k_q5k_tile_multi_dot<kind, 1>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 1u, sums);
            break;
        case 2:
            #pragma unroll 1
            for (uint32_t u = 0u; u < units; ++u)
                moe_k16_q4k_q5k_tile_multi_dot<kind, 2>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 2u, sums);
            break;
        case 3:
            #pragma unroll 1
            for (uint32_t u = 0u; u < units; ++u)
                moe_k16_q4k_q5k_tile_multi_dot<kind, 3>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 3u, sums);
            break;
        default:
            #pragma unroll 1
            for (uint32_t u = 0u; u < units; ++u)
                moe_k16_q4k_q5k_tile_multi_dot<kind, 4>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 4u, sums);
            break;
    }

    __shared__ float s_up[4][64];
    if (is_up && half == 0u) {
        #pragma unroll
        for (uint32_t v = 0u; v < expert_q8_share; ++v)
            if (v < count) s_up[v][local_w * 16u + r] = sums[v];
    }
    __syncthreads();
    if (!is_up && half == 0u) {
        const size_t matrix_row = tile * 16u + size_t(r);
        #pragma unroll
        for (uint32_t v = 0u; v < expert_q8_share; ++v) {
            if (v >= count) break;
            const float g = sums[v], up = s_up[v][local_w * 16u + r];
            const uint32_t p = users[v];
            product[size_t(p / K) * output_stride + size_t(p % K) * F + matrix_row] = g * hc_sigmoid(g) * up;
        }
    }
}

inline bool expert_kq8_matrix_aligned(const Matrix& m) {
    if (m.layout == MATRIX_LAYOUT_KQUANT_K16) {
        return !m.data || reinterpret_cast<uintptr_t>(m.data) % 16u == 0;
    }
    const size_t align = (m.kind == 14) ? 4u : 16u;
    const size_t row_align = (m.kind == 14) ? 2u : 16u;
    return (!m.data || reinterpret_cast<uintptr_t>(m.data) % align == 0) && (m.row_bytes % row_align == 0);
}

template<class M>
bool resident_expert_kq8_fused_takes(const Device& d, const ResidentMoe& plan, const float* input, size_t tokens,
                                     size_t input_stride, bool shared_done, const uint8_t* assist_stage, uint64_t assist_slot_bytes,
                                     unsigned only) {
    constexpr size_t F = M::ffn, H = M::hidden;
    if (!d.expert_q8_scratch || !tokens || tokens > expert_q8_rows_most) return false;
    if (shared_done || !expert_q8_level()) return false;
    if constexpr (H % 256 != 0) return false;
    const size_t eff_in_stride = input_stride ? input_stride : H;
    if (reinterpret_cast<uintptr_t>(input) % 16 != 0 || (eff_in_stride * 4) % 16 != 0) return false;

    const size_t assist = plan.mapped[0] ? hybrid_level(d, plan) : 0;
    const bool allow_staged = assist_stage != nullptr && assist_slot_bytes > 0;
    if (plan.mapped[0] && assist > 0 && only != 1 && !allow_staged) return false;
    if (only == 2 && !allow_staged) return false;

    const size_t shared = plan.experts * 3;
    const bool with_shared = plan.shared && only != 2;

    const Matrix &gate = plan.weights[0], &up = plan.weights[1];
    const int kind = gate.kind;
    if (!expert_kq8_kind(kind) || up.kind != kind || gate.rows != F || up.rows != F || gate.cols != H || up.cols != H) return false;
    if (H / 32 > 256 || H > expert_q8_scratch_cols || !expert_kq8_matrix_aligned(gate) || !expert_kq8_matrix_aligned(up)) return false;
    if (allow_staged && only != 1) {
        const size_t align = (kind == 14) ? 4u : 16u;
        if (reinterpret_cast<uintptr_t>(assist_stage) % align != 0 || assist_slot_bytes % align != 0 ||
            plan.host_bytes[0] % align != 0 || plan.host_bytes[1] % align != 0)
            return false;
    }
    if (with_shared) {
        const Matrix &sg = plan.weights[shared], &su = plan.weights[shared + 1];
        if (!sg.data || !su.data || sg.rows != F || su.rows != F || sg.cols != H || su.cols != H) return false;
        if (sg.layout != MATRIX_LAYOUT_NATIVE || su.layout != MATRIX_LAYOUT_NATIVE) return false;
        if ((sg.kind != 8 && sg.kind != kind) || su.kind != sg.kind) return false;
        if (sg.kind != 8 && (!expert_kq8_matrix_aligned(sg) || !expert_kq8_matrix_aligned(su))) return false;
        if (sg.kind == 8 && (reinterpret_cast<uintptr_t>(sg.data) % 4 != 0 || reinterpret_cast<uintptr_t>(su.data) % 4 != 0)) return false;
    }
    if (plan.hybrid) {
        const size_t align = (kind == 14) ? 4u : 16u;
        if (plan.host_bytes[0] % align != 0 || plan.host_bytes[1] % align != 0) return false;
        if (d.slots.bytes && d.slots.bytes % align != 0) return false;
    }
    bool any_k16 = false, any_native = false;
    for (size_t e = 0; e < plan.experts; ++e) {
        const Matrix &g = plan.weights[e * 3], &u = plan.weights[e * 3 + 1];
        if (!g.data) {
            if (u.data && u.layout == MATRIX_LAYOUT_KQUANT_K16) return false;
            continue;
        }
        if (g.layout == MATRIX_LAYOUT_KQUANT_K16) {
            if (plan.hybrid || !u.data || u.layout != MATRIX_LAYOUT_KQUANT_K16 ||
                !expert_kquant_k16_eligible(kind, 0, F, H) || (F % 64 != 0) ||
                !expert_kq8_matrix_aligned(g) || !expert_kq8_matrix_aligned(u))
                return false;
            any_k16 = true;
        } else if (g.layout == MATRIX_LAYOUT_NATIVE) {
            if (!expert_kq8_matrix_aligned(g)) return false;
            if (!plan.hybrid && (!u.data || u.layout != MATRIX_LAYOUT_NATIVE || !expert_kq8_matrix_aligned(u))) return false;
            if (u.data && (u.layout != MATRIX_LAYOUT_NATIVE || !expert_kq8_matrix_aligned(u))) return false;
            any_native = true;
        } else {
            return false;
        }
    }
    if (any_k16 && any_native) return false;
    return true;
}

template<class M>
bool resident_expert_kq8_fused_launch(Device& d, const ResidentMoe& plan, const MoeGroup* groups, const int32_t* selected,
                                      const float* input, float* output, size_t tokens, size_t input_stride,
                                      size_t output_stride, bool shared_done, const uint8_t* assist_stage,
                                      uint64_t assist_slot_bytes, const int32_t* assist_assign, unsigned only) {
    bool any_k16 = false, any_other = false;
    for (size_t e = 0; e < plan.experts; ++e) {
        const Matrix &g = plan.weights[e * 3], &u = plan.weights[e * 3 + 1];
        const bool gk = g.data && g.layout == MATRIX_LAYOUT_KQUANT_K16;
        const bool uk = u.data && u.layout == MATRIX_LAYOUT_KQUANT_K16;
        if (gk || uk) {
            if (plan.hybrid || !gk || !uk || g.kind != u.kind || !expert_kquant_k16_eligible(g.kind, 0, g.rows, g.cols))
                throw std::runtime_error("resident_expert_kq8_fused_launch: invalid or unsupported Marlin-K16 gate/up layout");
            any_k16 = true;
        } else if (g.data || u.data) {
            any_other = true;
        }
    }
    if (any_k16 && any_other)
        throw std::runtime_error("resident_expert_kq8_fused_launch: mixed native and Marlin-K16 routed gate/up");
    if (plan.shared && only != 2) {
        const size_t sh = plan.experts * 3;
        if ((plan.weights[sh].data && plan.weights[sh].layout == MATRIX_LAYOUT_KQUANT_K16) ||
            (plan.weights[sh + 1].data && plan.weights[sh + 1].layout == MATRIX_LAYOUT_KQUANT_K16)) {
            throw std::runtime_error("resident_expert_kq8_fused_launch does not accept shared Marlin-K16 layout");
        }
    }
    if (!resident_expert_kq8_fused_takes<M>(d, plan, input, tokens, input_stride, shared_done, assist_stage, assist_slot_bytes, only))
        return false;
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const size_t eff_in_stride = input_stride ? input_stride : H;
    const size_t eff_out_stride = output_stride ? output_stride : (K + 1) * F;
    const size_t shared = plan.experts * 3;
    const bool with_shared = plan.shared && only != 2;
    const uint32_t shared_slices = with_shared ? uint32_t((tokens + expert_q8_share - 1) / expert_q8_share) : 0u;
    const uint32_t share = expert_kq8_share() ? 1u : 0u;
    const bool allow_staged = assist_stage != nullptr && assist_slot_bytes > 0;
    uint8_t* scratch = d.expert_q8_scratch;

    ExpertGemv geometry{};
    for (size_t role = 0; role < 3; ++role) { geometry.mapped[role] = plan.mapped[role]; geometry.bytes[role] = plan.host_bytes[role]; }
    geometry.assist = plan.mapped[0] ? hybrid_level(d, plan) : 0;
    geometry.stage = assist_stage; geometry.slot_bytes = assist_slot_bytes; geometry.assign = assist_assign; geometry.only = only;

    resident_kq8_plan<M><<<dim3(1, unsigned(tokens)), 256, 0, d.stream>>>(
        groups, selected, geometry, input, eff_in_stride, scratch, uint32_t(tokens), share, uint32_t(H), allow_staged ? 1u : 0u);

    const Matrix& gate = plan.weights[0];
    const int kind = gate.kind;
    static bool told_gu[64] = {};
    if (!told_gu[kind & 63]) {
        told_gu[kind & 63] = true;
        std::fprintf(stderr, "Straydog expert Q8: fused K-quant%s gate+up+SiLU of kind %d (share=%u, %zu rows at first)\n",
                     any_k16 ? " K16" : "", kind, share, tokens);
    }
    const uint8_t* sh_g = with_shared ? plan.weights[shared].data : nullptr;
    const uint8_t* sh_u = with_shared ? plan.weights[shared + 1].data : nullptr;
    const uint32_t sh_rb = with_shared ? uint32_t(plan.weights[shared].row_bytes) : 0u;
    const uint32_t sh_q8 = with_shared && plan.weights[shared].kind == 8 ? 1u : 0u;
    if (any_k16) {
        const dim3 grid(unsigned(F / 64), unsigned(tokens * K + shared_slices));
        if (kind == 12)
            resident_gate_up_kq8_fused_k16<M, 12><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), sh_g, sh_u, sh_rb, sh_q8);
        else
            resident_gate_up_kq8_fused_k16<M, 13><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), sh_g, sh_u, sh_rb, sh_q8);
    } else {
        const dim3 grid(unsigned((F + 7) / 8), unsigned(tokens * K + shared_slices));
        switch (kind) {
            case 12: resident_gate_up_kq8_fused<M, 12><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), uint32_t(gate.row_bytes), sh_g, sh_u, sh_rb, sh_q8); break;
            case 13: resident_gate_up_kq8_fused<M, 13><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), uint32_t(gate.row_bytes), sh_g, sh_u, sh_rb, sh_q8); break;
            case 14: resident_gate_up_kq8_fused<M, 14><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), uint32_t(gate.row_bytes), sh_g, sh_u, sh_rb, sh_q8); break;
        }
    }
    check(hipGetLastError());
    return true;
}

// ---- CUDA K-quant routed + shared down on INT8 activations: zero-SMEM, multi-row weight sharing, lanes=8 ----
template<class M>
__global__ void __launch_bounds__(256) resident_kq8_down_plan(const MoeGroup* groups, const int32_t* selected, ExpertGemv plan,
                                                              const float* product, size_t product_stride, uint8_t* scratch,
                                                              uint32_t rows, uint32_t share, uint32_t allow_staged, uint32_t with_shared) {
    SD_KERNEL_ACQUIRE;
    constexpr uint32_t K = uint32_t(M::top_k), F = uint32_t(M::ffn), G = F / 32u;
    constexpr uint32_t route_words = uint32_t(expert_q8_down_route_words(F));
    const uint32_t row = blockIdx.y, tid = threadIdx.x;
    const bool staged = allow_staged != 0;

    // 1. Quantize every active route's F-element product vector for this row into scratch (1 thread per 32-element group).
    const uint32_t total_groups = (K + (with_shared ? 1u : 0u)) * G;
    for (uint32_t idx = tid; idx < total_groups; idx += blockDim.x) {
        const uint32_t r = idx / G, g = idx % G;
        const bool active = (r == K) ? (with_shared != 0) : (expert_kq8_source<M>(groups, selected, plan, row, r, 2, staged) != nullptr);
        if (!active) continue;
        const uint32_t flat = row * (K + 1u) + r;
        uint32_t* to = reinterpret_cast<uint32_t*>(scratch + expert_q8_rows_at) + size_t(flat) * route_words;
        float* xd = reinterpret_cast<float*>(to + F / 4u);
        float* xs = xd + G;
        gemv_q8_group(product + size_t(row) * product_stride + size_t(r) * F + size_t(g) * 32u, to + g * 8u, xd + g, xs + g);
    }

    // 2. Deduplicate up to expert_q8_share routes sharing the same down weights into entries[].
    if (tid >= K) return;
    const uint32_t route = tid, pair = row * K + route;
    uint32_t* entry = reinterpret_cast<uint32_t*>(scratch + expert_q8_entries_at) + pair * expert_q8_entry_words;
    const int32_t expert = selected[pair];
    const uint8_t* down = expert_kq8_source<M>(groups, selected, plan, row, route, 2, staged);
    if (!down) { entry[0] = 0u; return; }
    uint32_t earlier = 0u, count = 1u;
    entry[1] = pair;
    if (share) {
        for (uint32_t other = 0u; other < rows; ++other) {
            if (other == row) continue;
            for (uint32_t r = 0u; r < K; ++r) {
                if (selected[other * K + r] != expert) continue;
                if (expert_kq8_source<M>(groups, selected, plan, other, r, 2, staged) != down) continue;
                if (other < row) ++earlier;
                else if (count < expert_q8_share) entry[1 + count++] = other * K + r;
            }
        }
    }
    entry[5] = 0u;
    *reinterpret_cast<const uint8_t**>(entry + 6) = down;
    entry[0] = (earlier % expert_q8_share) ? 0u : count;
}

// Block = 256 threads (8 warps); 8 lanes/row -> 4 rows/warp -> 32 output rows/block -> grid.x = H / 32.
// For F=512: each lane handles exactly 1 K-quant 64-value unit (zero loop) or 2 Q8_0 32-value units.
template<class M, int kind>
__global__ void __launch_bounds__(256) resident_down_kq8_fused(const uint8_t* __restrict__ scratch, float* __restrict__ outputs,
                                                               size_t output_stride, uint32_t tokens, uint32_t routed_row_bytes,
                                                               const uint8_t* __restrict__ sh_down, uint32_t sh_row_bytes, uint32_t sh_is_q8) {
    SD_KERNEL_ACQUIRE;
    static_assert(expert_kq8_kind(kind));
    constexpr uint32_t K = uint32_t(M::top_k), F = uint32_t(M::ffn), H = uint32_t(M::hidden);
    static_assert(F % 256 == 0);
    constexpr uint32_t route_words = uint32_t(expert_q8_down_route_words(F)), G = F / 32u;
    const uint32_t routed_y = tokens * K;
    const bool is_shared = blockIdx.y >= routed_y;
    uint32_t count = 0u, base_v = 0u;
    uint32_t users[4] = {}, flat_routes[4] = {};
    const uint8_t* down_ptr = nullptr;
    if (!is_shared) {
        const uint32_t* entry = reinterpret_cast<const uint32_t*>(scratch + expert_q8_entries_at) + blockIdx.y * expert_q8_entry_words;
        count = entry[0];
        if (!count) return;
        users[0] = entry[1]; users[1] = entry[2]; users[2] = entry[3]; users[3] = entry[4];
        #pragma unroll
        for (int v = 0; v < 4; ++v) flat_routes[v] = (users[v] / K) * (K + 1u) + (users[v] % K);
        down_ptr = *reinterpret_cast<const uint8_t* const*>(entry + 6);
    } else {
        base_v = (blockIdx.y - routed_y) * expert_q8_share;
        if (base_v >= tokens) return;
        count = min(uint32_t(expert_q8_share), tokens - base_v);
        #pragma unroll
        for (uint32_t v = 0; v < 4; ++v) flat_routes[v] = (base_v + v) * (K + 1u) + K;
        down_ptr = sh_down;
    }

    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t row_in_wave = lane >> 3, sub = lane & 7u;
    const uint32_t matrix_row = blockIdx.x * 32u + wave * 4u + row_in_wave;
    if (matrix_row >= H) return;

    const uint32_t* rows_base = reinterpret_cast<const uint32_t*>(scratch + expert_q8_rows_at);
    const uint32_t* xq_ptrs[4];
    const float* xd_ptrs[4];
    const float* xs_ptrs[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint32_t* base = rows_base + size_t(flat_routes[v]) * route_words;
        xq_ptrs[v] = base;
        xd_ptrs[v] = reinterpret_cast<const float*>(base + F / 4u);
        xs_ptrs[v] = xd_ptrs[v] + G;
    }

    const uint32_t row_bytes = is_shared ? sh_row_bytes : routed_row_bytes;
    const uint8_t* row_ptr = down_ptr + size_t(matrix_row) * row_bytes;
    const bool is_q80 = is_shared && (sh_is_q8 != 0);
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    switch (count) {
        case 1: expert_kq8_eval_units<kind, 1, 8u>(row_ptr, sub, F, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
        case 2: expert_kq8_eval_units<kind, 2, 8u>(row_ptr, sub, F, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
        case 3: expert_kq8_eval_units<kind, 3, 8u>(row_ptr, sub, F, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
        default: expert_kq8_eval_units<kind, 4, 8u>(row_ptr, sub, F, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
    }

    #pragma unroll
    for (uint32_t v = 0; v < expert_q8_share; ++v) {
        if (v >= count) break;
        float val = sums[v];
        val += __shfl_xor(val, 4, 32);
        val += __shfl_xor(val, 2, 32);
        val += __shfl_xor(val, 1, 32);
        if (sub == 0u) {
            if (!is_shared) {
                const uint32_t p = users[v];
                outputs[size_t(p / K) * output_stride + size_t(p % K) * H + matrix_row] = val;
            } else {
                outputs[size_t(base_v + v) * output_stride + size_t(K) * H + matrix_row] = val;
            }
        }
    }
}

__host__ __device__ constexpr bool expert_down_iq_kind(int kind) { return kind == 18 || kind == 22; }

template<int kind, int V, uint32_t LANES>
__device__ __forceinline__ void expert_down_iq_eval_units(const uint8_t* __restrict__ row_ptr, uint32_t sub, uint32_t rows,
                                                          uint32_t cols, uint32_t row_bytes,
                                                          const uint8_t* __restrict__ table, const uint2* __restrict__ masks,
                                                          const uint32_t* const (&xq_ptrs)[4],
                                                          const float* const (&xd_ptrs)[4],
                                                          bool is_q80, float (&sums)[4]) {
    if (is_q80) {
        const uint32_t n_groups = cols / 32u;
        #pragma unroll 1
        for (uint32_t g = sub; g < n_groups; g += LANES)
            expert_kq8_q80_unit<V>(row_ptr, g, xq_ptrs, xd_ptrs, sums);
        return;
    }
    const uint32_t n_units = cols / 32u;
    #pragma unroll 1
    for (uint32_t u = sub; u < n_units; u += LANES) {
        const ExpertQ8Unit unit = expert_q8_unit<kind>(row_ptr, rows, cols, row_bytes, 0u, 0u, u);
        uint32_t grid[8];
        expert_q8_words<kind>(unit, table, masks, grid);
        const float factor = expert_q8_factor<kind>(unit);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            sums[v] = fmaf(float(expert_q8_sum<kind>(unit, grid, xq_ptrs[v] + u * 8u)), factor * xd_ptrs[v][u], sums[v]);
        }
    }
}

// CUDA INT8-activation routed (IQ3_XXS 18 / IQ2_S 22) + Q8_0 shared down with self-contained LDS grid & sign masks,
// multi-row weight sharing (share <= 4 via resident_kq8_down_plan), and lanes=8.
template<class M, int kind>
__global__ void __launch_bounds__(256) resident_down_iq_q8_fused(const uint8_t* __restrict__ scratch, float* __restrict__ outputs,
                                                                 size_t output_stride, uint32_t tokens, uint32_t routed_row_bytes,
                                                                 const uint8_t* __restrict__ sh_down, uint32_t sh_row_bytes, uint32_t sh_is_q8) {
    SD_KERNEL_ACQUIRE;
    static_assert(expert_down_iq_kind(kind));
    constexpr uint32_t K = uint32_t(M::top_k), F = uint32_t(M::ffn), H = uint32_t(M::hidden);
    static_assert(F % 256 == 0);
    constexpr uint32_t route_words = uint32_t(expert_q8_down_route_words(F)), G = F / 32u;
    constexpr uint32_t grid_words = (kind == 22) ? 2048u : 256u;   // IQ2_S: 8 KiB, IQ3_XXS: 1 KiB
    constexpr uint32_t mask_entries = (kind == 22) ? 256u : 128u;
    const uint32_t routed_y = tokens * K;
    const bool is_shared = blockIdx.y >= routed_y;
    uint32_t count = 0u, base_v = 0u;
    uint32_t users[4] = {}, flat_routes[4] = {};
    const uint8_t* down_ptr = nullptr;
    if (!is_shared) {
        const uint32_t* entry = reinterpret_cast<const uint32_t*>(scratch + expert_q8_entries_at) + blockIdx.y * expert_q8_entry_words;
        count = entry[0];
        if (!count) return;
        users[0] = entry[1]; users[1] = entry[2]; users[2] = entry[3]; users[3] = entry[4];
        #pragma unroll
        for (int v = 0; v < 4; ++v) flat_routes[v] = (users[v] / K) * (K + 1u) + (users[v] % K);
        down_ptr = *reinterpret_cast<const uint8_t* const*>(entry + 6);
    } else {
        base_v = (blockIdx.y - routed_y) * expert_q8_share;
        if (base_v >= tokens) return;
        count = min(uint32_t(expert_q8_share), tokens - base_v);
        #pragma unroll
        for (uint32_t v = 0; v < 4; ++v) flat_routes[v] = (base_v + v) * (K + 1u) + K;
        down_ptr = sh_down;
    }

    __shared__ __align__(16) uint32_t lds_grid[grid_words];
    __shared__ __align__(16) uint2 lds_masks[mask_entries];
    const bool is_q80 = is_shared && (sh_is_q8 != 0);
    if (!is_q80) {
        const uint32_t* src_grid = reinterpret_cast<const uint32_t*>(expert_q8_grid(kind));
        for (uint32_t i = threadIdx.x; i < grid_words; i += blockDim.x) lds_grid[i] = src_grid[i];
        if (threadIdx.x < mask_entries) {
            const unsigned bits = (kind == 22) ? threadIdx.x : iq_signs(threadIdx.x);
            lds_masks[threadIdx.x] = uint2{expert_q8_spread4(bits & 15u), expert_q8_spread4(bits >> 4)};
        }
        __syncthreads();
    }

    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t row_in_wave = lane >> 3, sub = lane & 7u;
    const uint32_t matrix_row = blockIdx.x * 32u + wave * 4u + row_in_wave;
    if (matrix_row >= H) return;

    const uint32_t* rows_base = reinterpret_cast<const uint32_t*>(scratch + expert_q8_rows_at);
    const uint32_t* xq_ptrs[4];
    const float* xd_ptrs[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint32_t* base = rows_base + size_t(flat_routes[v]) * route_words;
        xq_ptrs[v] = base;
        xd_ptrs[v] = reinterpret_cast<const float*>(base + F / 4u);
    }

    const uint32_t row_bytes = is_shared ? sh_row_bytes : routed_row_bytes;
    const uint8_t* row_ptr = down_ptr + size_t(matrix_row) * row_bytes;
    const uint8_t* table = reinterpret_cast<const uint8_t*>(lds_grid);
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    switch (count) {
        case 1: expert_down_iq_eval_units<kind, 1, 8u>(row_ptr, sub, H, F, row_bytes, table, lds_masks, xq_ptrs, xd_ptrs, is_q80, sums); break;
        case 2: expert_down_iq_eval_units<kind, 2, 8u>(row_ptr, sub, H, F, row_bytes, table, lds_masks, xq_ptrs, xd_ptrs, is_q80, sums); break;
        case 3: expert_down_iq_eval_units<kind, 3, 8u>(row_ptr, sub, H, F, row_bytes, table, lds_masks, xq_ptrs, xd_ptrs, is_q80, sums); break;
        default: expert_down_iq_eval_units<kind, 4, 8u>(row_ptr, sub, H, F, row_bytes, table, lds_masks, xq_ptrs, xd_ptrs, is_q80, sums); break;
    }

    #pragma unroll
    for (uint32_t v = 0; v < expert_q8_share; ++v) {
        if (v >= count) break;
        float val = sums[v];
        val += __shfl_xor(val, 4, 32);
        val += __shfl_xor(val, 2, 32);
        val += __shfl_xor(val, 1, 32);
        if (sub == 0u) {
            if (!is_shared) {
                const uint32_t p = users[v];
                outputs[size_t(p / K) * output_stride + size_t(p % K) * H + matrix_row] = val;
            } else {
                outputs[size_t(base_v + v) * output_stride + size_t(K) * H + matrix_row] = val;
            }
        }
    }
}

// CUDA Marlin-K16 (layout == 3) fused routed down + native shared down on INT8 activations.
// Grid: (H / 128, tokens * K + shared_slices), 256 threads (8 warps = 128 output rows/block).
template<class M, int kind>
__global__ void __launch_bounds__(256) resident_down_kq8_fused_k16(const uint8_t* __restrict__ scratch, float* __restrict__ outputs,
                                                                   size_t output_stride, uint32_t tokens,
                                                                   const uint8_t* __restrict__ sh_down, uint32_t sh_row_bytes, uint32_t sh_is_q8) {
    SD_KERNEL_ACQUIRE;
    static_assert(kind == 13 || kind == 14);
    constexpr uint32_t K = uint32_t(M::top_k), F = uint32_t(M::ffn), H = uint32_t(M::hidden);
    static_assert(H % 128 == 0 && F % 256 == 0);
    constexpr uint32_t route_words = uint32_t(expert_q8_down_route_words(F)), G = F / 32u, units = F / 256u;
    const uint32_t routed_y = tokens * K;
    const bool is_shared = blockIdx.y >= routed_y;
    uint32_t count = 0u, base_v = 0u;
    uint32_t users[4] = {}, flat_routes[4] = {};
    const uint8_t* down_ptr = nullptr;
    if (!is_shared) {
        const uint32_t* entry = reinterpret_cast<const uint32_t*>(scratch + expert_q8_entries_at) + blockIdx.y * expert_q8_entry_words;
        count = entry[0];
        if (!count) return;
        users[0] = entry[1]; users[1] = entry[2]; users[2] = entry[3]; users[3] = entry[4];
        #pragma unroll
        for (int v = 0; v < 4; ++v) flat_routes[v] = (users[v] / K) * (K + 1u) + (users[v] % K);
        down_ptr = *reinterpret_cast<const uint8_t* const*>(entry + 6);
    } else {
        base_v = (blockIdx.y - routed_y) * expert_q8_share;
        if (base_v >= tokens) return;
        count = min(uint32_t(expert_q8_share), tokens - base_v);
        #pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) flat_routes[v] = (base_v + v) * (K + 1u) + K;
    }

    const uint32_t* rows_base = reinterpret_cast<const uint32_t*>(scratch + expert_q8_rows_at);
    const uint32_t* xq_ptrs[4];
    const float* xd_ptrs[4];
    const float* xs_ptrs[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint32_t* base = rows_base + size_t(flat_routes[v]) * route_words;
        xq_ptrs[v] = base;
        xd_ptrs[v] = reinterpret_cast<const float*>(base + F / 4u);
        xs_ptrs[v] = xd_ptrs[v] + G;
    }

    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (is_shared) {
        const uint32_t row_in_wave = lane >> 3, sub = lane & 7u;
        const bool is_q80 = (sh_is_q8 != 0);
        for (uint32_t r_it = 0u; r_it < 4u; ++r_it) {
            const uint32_t matrix_row = blockIdx.x * 128u + wave * 16u + r_it * 4u + row_in_wave;
            const uint8_t* row_ptr = sh_down + size_t(matrix_row) * sh_row_bytes;
            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            switch (count) {
                case 1: expert_kq8_eval_units<kind, 1, 8u>(row_ptr, sub, F, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
                case 2: expert_kq8_eval_units<kind, 2, 8u>(row_ptr, sub, F, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
                case 3: expert_kq8_eval_units<kind, 3, 8u>(row_ptr, sub, F, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
                default: expert_kq8_eval_units<kind, 4, 8u>(row_ptr, sub, F, xq_ptrs, xd_ptrs, xs_ptrs, is_q80, sums); break;
            }
            #pragma unroll
            for (uint32_t v = 0u; v < expert_q8_share; ++v) {
                if (v >= count) break;
                float val = sums[v];
                val += __shfl_xor(val, 4, 32);
                val += __shfl_xor(val, 2, 32);
                val += __shfl_xor(val, 1, 32);
                if (sub == 0u) outputs[size_t(base_v + v) * output_stride + size_t(K) * H + matrix_row] = val;
            }
        }
        return;
    }

    const unsigned r = lane & 15u, half = lane >> 4;
    const size_t tile = size_t(blockIdx.x) * 8u + size_t(wave);
    constexpr size_t ub = kquant_k16_unit_bytes(kind);
    const uint8_t* tile_base = down_ptr + tile * size_t(units) * ub;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    switch (count) {
        case 1:
            #pragma unroll 1
            for (uint32_t u = 0u; u < units; ++u) {
                if constexpr (kind == 13) moe_k16_q4k_q5k_tile_multi_dot<13, 1>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 1u, sums);
                else moe_k16_q6k_tile_multi_dot<1>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, 1u, sums);
            }
            break;
        case 2:
            #pragma unroll 1
            for (uint32_t u = 0u; u < units; ++u) {
                if constexpr (kind == 13) moe_k16_q4k_q5k_tile_multi_dot<13, 2>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 2u, sums);
                else moe_k16_q6k_tile_multi_dot<2>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, 2u, sums);
            }
            break;
        case 3:
            #pragma unroll 1
            for (uint32_t u = 0u; u < units; ++u) {
                if constexpr (kind == 13) moe_k16_q4k_q5k_tile_multi_dot<13, 3>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 3u, sums);
                else moe_k16_q6k_tile_multi_dot<3>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, 3u, sums);
            }
            break;
        default:
            #pragma unroll 1
            for (uint32_t u = 0u; u < units; ++u) {
                if constexpr (kind == 13) moe_k16_q4k_q5k_tile_multi_dot<13, 4>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 4u, sums);
                else moe_k16_q6k_tile_multi_dot<4>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, 4u, sums);
            }
            break;
    }
    if (half == 0u) {
        const size_t matrix_row = tile * 16u + size_t(r);
        #pragma unroll
        for (uint32_t v = 0u; v < expert_q8_share; ++v) {
            if (v >= count) break;
            const uint32_t p = users[v];
            outputs[size_t(p / K) * output_stride + size_t(p % K) * H + matrix_row] = sums[v];
        }
    }
}

template<class M>
bool resident_expert_down_kq8_takes(const Device& d, const ResidentMoe& plan, const float* input, size_t tokens,
                                    size_t input_stride, const uint8_t* assist_stage, uint64_t assist_slot_bytes, unsigned only) {
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    if (!d.expert_q8_scratch || !tokens || tokens > expert_q8_rows_most) return false;
    if (!expert_q8_level()) return false;
    if constexpr (F % 256 != 0 || F > Qwen4::ffn) return false;
    const size_t eff_in_stride = input_stride ? input_stride : (K + 1) * F;
    if (reinterpret_cast<uintptr_t>(input) % 16 != 0 || (eff_in_stride * 4) % 16 != 0) return false;

    const size_t assist = plan.mapped[2] ? hybrid_level(d, plan) : 0;
    const bool allow_staged = assist_stage != nullptr && assist_slot_bytes > 0;
    if (plan.mapped[2] && assist > 0 && only != 1 && !allow_staged) return false;
    if (only == 2 && !allow_staged) return false;

    const size_t shared = plan.experts * 3;
    const bool with_shared = plan.shared && only != 2;

    const Matrix& down = plan.weights[2];
    const int kind = down.kind;
    const bool is_iq = expert_down_iq_kind(kind);
    if ((!expert_kq8_kind(kind) && !is_iq) || down.rows != H || down.cols != F) return false;
    const size_t align = is_iq ? 2u : (kind == 14) ? 4u : 16u;
    auto aligned_matrix = [&](const Matrix& m) {
        return is_iq ? (m.row_bytes % 2u == 0 && reinterpret_cast<uintptr_t>(m.data) % 2u == 0) : expert_kq8_matrix_aligned(m);
    };
    if (!aligned_matrix(down)) return false;
    if (allow_staged && only != 1) {
        const size_t offset = plan.host_bytes[0] + plan.host_bytes[1];
        if (reinterpret_cast<uintptr_t>(assist_stage) % align != 0 || assist_slot_bytes % align != 0 || offset % align != 0)
            return false;
    }
    if (with_shared) {
        const Matrix& sd = plan.weights[shared + 2];
        if (!sd.data || sd.rows != H || sd.cols != F) return false;
        if (sd.layout != MATRIX_LAYOUT_NATIVE) return false;
        if (sd.kind != 8 && sd.kind != kind) return false;
        if (sd.kind != 8 && !aligned_matrix(sd)) return false;
        if (sd.kind == 8 && reinterpret_cast<uintptr_t>(sd.data) % 4 != 0) return false;
    }
    if (plan.hybrid) {
        if ((plan.host_bytes[0] + plan.host_bytes[1]) % align != 0) return false;
        if (d.slots.bytes && d.slots.bytes % align != 0) return false;
    }
    bool any_k16 = false, any_native = false;
    for (size_t e = 0; e < plan.experts; ++e) {
        const Matrix& dm = plan.weights[e * 3 + 2];
        if (!dm.data) continue;
        if (dm.layout == MATRIX_LAYOUT_KQUANT_K16) {
            if (plan.hybrid || is_iq || !expert_kquant_k16_eligible(kind, 2, H, F) || (H % 128 != 0) || !aligned_matrix(dm))
                return false;
            any_k16 = true;
        } else if (dm.layout == MATRIX_LAYOUT_NATIVE) {
            if (!aligned_matrix(dm)) return false;
            any_native = true;
        } else {
            return false;
        }
    }
    if (any_k16 && any_native) return false;
    return true;
}

template<class M>
bool resident_expert_down_kq8_launch(Device& d, const ResidentMoe& plan, const MoeGroup* groups, const int32_t* selected,
                                     const float* input, float* output, size_t tokens, size_t input_stride,
                                     size_t output_stride, const uint8_t* assist_stage, uint64_t assist_slot_bytes,
                                     const int32_t* assist_assign, unsigned only) {
    bool any_k16 = false, any_other = false;
    for (size_t e = 0; e < plan.experts; ++e) {
        const Matrix& dm = plan.weights[e * 3 + 2];
        if (!dm.data) continue;
        if (dm.layout == MATRIX_LAYOUT_KQUANT_K16) {
            if (plan.hybrid || !expert_kquant_k16_eligible(dm.kind, 2, dm.rows, dm.cols))
                throw std::runtime_error("resident_expert_down_kq8_launch: invalid or unsupported Marlin-K16 down layout");
            any_k16 = true;
        } else {
            any_other = true;
        }
    }
    if (any_k16 && any_other)
        throw std::runtime_error("resident_expert_down_kq8_launch: mixed native and Marlin-K16 routed down");
    if (plan.shared && only != 2) {
        const Matrix& sd = plan.weights[plan.experts * 3 + 2];
        if (sd.data && sd.layout == MATRIX_LAYOUT_KQUANT_K16) {
            throw std::runtime_error("resident_expert_down_kq8_launch does not accept shared Marlin-K16 layout");
        }
    }
    if (!resident_expert_down_kq8_takes<M>(d, plan, input, tokens, input_stride, assist_stage, assist_slot_bytes, only))
        return false;
    if constexpr (M::ffn % 256 != 0 || M::ffn > Qwen4::ffn) return false;
    else {
        constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
        const size_t eff_in_stride = input_stride ? input_stride : (K + 1) * F;
        const size_t eff_out_stride = output_stride ? output_stride : (K + 1) * H;
        const size_t shared = plan.experts * 3;
        const bool with_shared = plan.shared && only != 2;
        const uint32_t shared_slices = with_shared ? uint32_t((tokens + expert_q8_share - 1) / expert_q8_share) : 0u;
        const uint32_t share = expert_kq8_share() ? 1u : 0u;
        const bool allow_staged = assist_stage != nullptr && assist_slot_bytes > 0;
        uint8_t* scratch = d.expert_q8_scratch;

        ExpertGemv geometry{};
        for (size_t role = 0; role < 3; ++role) { geometry.mapped[role] = plan.mapped[role]; geometry.bytes[role] = plan.host_bytes[role]; }
        geometry.assist = plan.mapped[2] ? hybrid_level(d, plan) : 0;
        geometry.stage = assist_stage; geometry.slot_bytes = assist_slot_bytes; geometry.assign = assist_assign; geometry.only = only;

        resident_kq8_down_plan<M><<<dim3(1, unsigned(tokens)), 256, 0, d.stream>>>(
            groups, selected, geometry, input, eff_in_stride, scratch, uint32_t(tokens), share, allow_staged ? 1u : 0u, with_shared ? 1u : 0u);

        const Matrix& down = plan.weights[2];
        const int kind = down.kind;
        static bool told_down[64] = {};
        if (!told_down[kind & 63]) {
            told_down[kind & 63] = true;
            std::fprintf(stderr, "Straydog expert Q8: fused %s%s down of kind %d (share=%u, %zu rows at first)\n",
                         expert_down_iq_kind(kind) ? "IQ" : "K-quant", any_k16 ? " K16" : "", kind, share, tokens);
        }
        const uint8_t* sh_d = with_shared ? plan.weights[shared + 2].data : nullptr;
        const uint32_t sh_rb = with_shared ? uint32_t(plan.weights[shared + 2].row_bytes) : 0u;
        const uint32_t sh_q8 = with_shared && plan.weights[shared + 2].kind == 8 ? 1u : 0u;
        if (any_k16) {
            const dim3 grid(unsigned(H / 128), unsigned(tokens * K + shared_slices));
            if (kind == 13)
                resident_down_kq8_fused_k16<M, 13><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), sh_d, sh_rb, sh_q8);
            else
                resident_down_kq8_fused_k16<M, 14><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), sh_d, sh_rb, sh_q8);
        } else {
            const dim3 grid(unsigned((H + 31) / 32), unsigned(tokens * K + shared_slices));
            switch (kind) {
                case 12: resident_down_kq8_fused<M, 12><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), uint32_t(down.row_bytes), sh_d, sh_rb, sh_q8); break;
                case 13: resident_down_kq8_fused<M, 13><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), uint32_t(down.row_bytes), sh_d, sh_rb, sh_q8); break;
                case 14: resident_down_kq8_fused<M, 14><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), uint32_t(down.row_bytes), sh_d, sh_rb, sh_q8); break;
                case 18: resident_down_iq_q8_fused<M, 18><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), uint32_t(down.row_bytes), sh_d, sh_rb, sh_q8); break;
                case 22: resident_down_iq_q8_fused<M, 22><<<grid, 256, 0, d.stream>>>(scratch, output, eff_out_stride, uint32_t(tokens), uint32_t(down.row_bytes), sh_d, sh_rb, sh_q8); break;
            }
        }
        check(hipGetLastError());
        return true;
    }
}
#endif
