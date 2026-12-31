#include "resident_moe_common.hpp"
#include "resident_expert_q8_common.hpp"
// (peer.hpp's, in kernels.cpp: `count` rows of `width` floats, `stride` apart, into the peer's input area at `offset`, `pitch` apart there)
void peer_send(Device& d, const float* rows, size_t count, size_t width, size_t stride, size_t offset, size_t pitch);
// Fully resident execution is an optional budget-checked path. Expert banks stay
// packed; routing, grouping, every top-k expert and shared expert remain on GPU.
// The kernels and host code below are compiled for a Qwen model (M, core.hpp): a token's M::top_k routed experts and the shared
// expert after them (M::top_k + 1 routes), a route's gate and up rows of M::ffn values each (side by side: 2 x ffn a route), its
// product of M::ffn and its output row of M::hidden. moe.cu's entries (resident_moe_common.hpp) run the device's model (Device::qwen_model).
template<class M>
__global__ void resident_mix(Matrix matrix, const float* input, float* output) {
    const size_t token=blockIdx.x,lane=threadIdx.x;
    float sum=0;
    for (size_t col=lane;col<M::hidden;col+=256) sum+=grouped_weight(matrix,0,col)*input[token*M::hidden+col];
    __shared__ float partial[256]; partial[lane]=sum; __syncthreads();
    for (unsigned offset=128;offset;offset/=2) {
        if (lane<offset) partial[lane]+=partial[lane+offset];
        __syncthreads();
    }
    if (lane==0) output[token]=partial[0];
}

// Exact top-k (M::top_k) of up to 512 router scores per token, ordered by value then lower
// index: each wave extracts its 64-value top-k with shuffles, then wave 0 merges
// the 8 x top_k candidates. Softmax over the selected scores matches the prior sort.
// Optionally (RDNA4 Q8 MoE), idle waves 1..3 (threads 32 on, one a group) concurrently quantize
// `q8_in + token * q8_stride` (M::hidden floats -> hidden / 32 groups) into `q8_rows` at zero extra cost.
template<class M>
__global__ void resident_route(const float* scores,const float* mix,size_t experts,
                               int32_t* selected,float* probabilities,size_t row_stride=0,size_t mix_stride=1,
                               const float* q8_in=nullptr,size_t q8_stride=0,uint32_t* q8_rows=nullptr,
                               const float* router_bias=nullptr,const uint8_t* active_mask=nullptr) { SD_KERNEL_ACQUIRE;
    constexpr int K = int(M::top_k);
    constexpr size_t groups = M::hidden / 32, row_words = expert_q8_row_words(M::hidden);
    static_assert(8 * K <= 96 && groups <= 224, "wave 0's lanes hold the candidates in three runs; the quantizing threads are of waves 1..7");
    const size_t token=blockIdx.x,lane=threadIdx.x%32,wave=threadIdx.x/32;
    if (!row_stride) row_stride=experts;
    __shared__ RouteCandidate candidates[8*K];
    float v[2]; int ix[2];
    for (int j=0;j<2;++j) {
        const size_t i=wave*64+lane+32*j;
        const bool ok=i<experts && (!active_mask || active_mask[i]!=0);
        ix[j]=ok ? int(i) : 0x7fffffff;
        v[j]=ok ? (scores[token*row_stride+i] + (router_bias ? router_bias[i] : 0.0f)) : -INFINITY;
    }
    for (int round=0;round<K;++round) {
        const bool first=route_better(v[0],ix[0],v[1],ix[1]);
        float value=first ? v[0] : v[1]; int index=first ? ix[0] : ix[1];
        route_best(value,index);
        if (lane==0) candidates[wave*K+round]={value,index};
        for (int j=0;j<2;++j) if (ix[j]==index) { v[j]=-INFINITY; ix[j]=0x7fffffff; }
    }
    __syncthreads();
    if (wave) {
        if (q8_rows && threadIdx.x>=32 && threadIdx.x<32+groups) {
            const size_t g=size_t(threadIdx.x-32);
            uint32_t* row_xq=q8_rows+token*row_words;
            float* row_xd=reinterpret_cast<float*>(row_xq+M::hidden/4);
            float* row_xs=reinterpret_cast<float*>(q8_rows+expert_q8_sums_words())+token*groups;
            gemv_q8_group(q8_in+token*q8_stride+g*32,row_xq+g*8,row_xd+g,row_xs+g);
        }
        return;
    }
    float c[3]; int ci[3];
    for (int j=0;j<3;++j) {
        const size_t i=lane+32*j;
        c[j]=i<8*K ? candidates[i].value : -INFINITY; ci[j]=i<8*K ? candidates[i].index : 0x7fffffff;
    }
    float top[K]; int top_index[K];
    for (int round=0;round<K;++round) {
        int best=0;
        for (int j=1;j<3;++j) if (route_better(c[j],ci[j],c[best],ci[best])) best=j;
        float value=c[best]; int index=ci[best];
        route_best(value,index);
        top[round]=value; top_index[round]=index;
        for (int j=0;j<3;++j) if (ci[j]==index) { c[j]=-INFINITY; ci[j]=0x7fffffff; }
    }
    if (lane==0) {
        float raw[K], sum=0, weights[K], peak;
        if (router_bias) {
            for (size_t i=0;i<K;++i) raw[i]=unsigned(top_index[i])<unsigned(experts) ? scores[token*row_stride+size_t(top_index[i])] : -INFINITY;
            peak=raw[0];
            for (size_t i=1;i<K;++i) peak=fmaxf(peak, raw[i]);
        } else {
            for (size_t i=0;i<K;++i) raw[i]=top[i];
            peak=top[0];
        }
        for (size_t i=0;i<K;++i) { weights[i]=expf(raw[i]-peak); sum+=weights[i]; }
        for (size_t i=0;i<K;++i) {
            selected[token*K+i]=unsigned(top_index[i])<unsigned(experts) ? top_index[i] : int(i);
            probabilities[token*(K+1)+i]=weights[i]/sum;
        }
        probabilities[token*(K+1)+K]=hc_sigmoid(mix[token*mix_stride]);
    }
}

// A row's assisted experts stage after the earlier rows' (hybrid_stage_assist): the row's staging, the plan's moved to blockIdx.y.
template<class M>
__device__ __forceinline__ ExpertRow expert_row_stage(const ExpertGemv& plan) {
    if (plan.assign) return ExpertRow{plan.stage,plan.assign+size_t(blockIdx.y)*M::top_k};
    if (plan.stage) return ExpertRow{plan.stage+size_t(blockIdx.y)*plan.assist*plan.slot_bytes,plan.assign};
    return ExpertRow{plan.stage,plan.assign};
}
// A stage's wave: its route (M::top_k: the shared expert), role, wave within the matrix and lanes; false past the stage's waves.
// (The roles one after another, written out: a loop over them would read the plan's arrays at its counter, see expert_source.)
template<class M>
__device__ __forceinline__ bool expert_wave(size_t wave,bool down,const ExpertGemv& plan,size_t& route,size_t& role,size_t& local,
                                            unsigned& lanes) {
    constexpr size_t K = M::top_k;
    const size_t first=plan.routed_waves[0], second=down ? 0 : plan.routed_waves[1];
    if (wave<K*first) { route=wave/first; local=wave%first; role=down ? 2 : 0; lanes=plan.routed_lanes[0]; return true; }
    wave-=K*first;
    if (!down) {
        if (wave<K*second) { route=wave/second; local=wave%second; role=1; lanes=plan.routed_lanes[1]; return true; }
        wave-=K*second;
    }
    if (wave<plan.shared_waves[0]) { route=K; local=wave; role=down ? 2 : 0; lanes=plan.shared_lanes[0]; return true; }
    wave-=plan.shared_waves[0];
    if (!down) {
        if (wave<plan.shared_waves[1]) { route=K; local=wave; role=1; lanes=plan.shared_lanes[1]; return true; }
    }
    return false;
}
// The wave's matrix (null data: a partially resident expert the host evaluates) at its input and output places.
template<class M>
__device__ __forceinline__ Matrix expert_matrix(const MoeGroup* groups,const int32_t* selected,size_t experts,bool down,
                                                const ExpertGemv& plan,const ExpertRow& row,size_t route,size_t role) {
    constexpr size_t K = M::top_k, F = M::ffn;
    const size_t expert=route<K ? size_t(selected[route]) : experts;
    Matrix matrix=groups[expert].weights[role];
    if (route<K) {
        matrix.data=expert_source<M>(groups,selected,route,role,plan,row);
        // An absent route's mapped or staging image is still the host's native layout.
        if (!groups[expert].weights[role].data) matrix.layout=0;
    }
    matrix.input_offset=down ? route*F : 0;
    matrix.output_offset=down ? route*M::hidden : route*2*F+role*F;
    return matrix;
}
// blockIdx.y selects a token: its routes, its input row and its output block.
template<class M>
__global__ void resident_expert_gemv(const MoeGroup* groups,const int32_t* selected,size_t experts,bool down,
                                     ExpertGemv plan,const float* input,float* output,
                                     size_t input_stride=0,size_t output_stride=0) { SD_KERNEL_ACQUIRE;
    const size_t wave=size_t(blockIdx.x)*(blockDim.x/32)+threadIdx.x/32;
    selected+=size_t(blockIdx.y)*M::top_k; input+=size_t(blockIdx.y)*input_stride; output+=size_t(blockIdx.y)*output_stride;
    const ExpertRow row=expert_row_stage<M>(plan);
    size_t route=0,role=0,local=0; unsigned lanes=0;
    if (!expert_wave<M>(wave,down,plan,route,role,local,lanes)) return;
    const Matrix matrix=expert_matrix<M>(groups,selected,experts,down,plan,row,route,role);
    if (!matrix.data) return;
    resident_wave<1>(matrix,local,lanes,input,0,output,0);
}
// resident_expert_gemv of a stage whose routed slices take one format, `routed` (gate and up alike): only that format's F32
// rows are compiled, and the shared expert's down rows of a light format, so the kernel keeps few registers (the kernel of
// every format took 186 VGPRs, eight waves a SIMD) and a gate or up row takes more lanes (its 80 units walked by 8 lanes at
// 10 each, not 4 at 20: Qwen3.8's). The shared expert's gate and up go beside it (resident_expert_launch); their Q8 units here took 204.
#define SD_EXPERT_ROUTED_FORMATS(X) X(6) X(12) X(13) X(14) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(42)
#define SD_EXPERT_SHARED_DOWN(X) X(8) X(20)
#define SD_EXPERT_LISTED(format) format,
template<class M,int routed>
__global__ void __launch_bounds__(256) resident_expert_gemv_kind(const MoeGroup* groups,const int32_t* selected,size_t experts,bool down,
                                                                 ExpertGemv plan,const float* input,float* output,
                                                                 size_t input_stride,size_t output_stride) { SD_KERNEL_ACQUIRE;
    const size_t wave=size_t(blockIdx.x)*(blockDim.x/32)+threadIdx.x/32;
    selected+=size_t(blockIdx.y)*M::top_k; input+=size_t(blockIdx.y)*input_stride; output+=size_t(blockIdx.y)*output_stride;
    const ExpertRow row=expert_row_stage<M>(plan);
    size_t route=0,role=0,local=0; unsigned lanes=0;
    if (!expert_wave<M>(wave,down,plan,route,role,local,lanes)) return;
    const Matrix matrix=expert_matrix<M>(groups,selected,experts,down,plan,row,route,role);
    if (!matrix.data) return;
    const size_t first=local*(32/lanes);
    if (route<M::top_k) { resident_rows<routed,1>(matrix,first,lanes,input,0,output,0,{}); return; }
    #define SD_EXPERT_DOWN(format) case format: gemv_rows<format,1>(matrix,first,lanes,input,0,output,0,{}); break;
    switch (matrix.kind) { SD_EXPERT_SHARED_DOWN(SD_EXPERT_DOWN) }
    #undef SD_EXPERT_DOWN
}
// A layer part's gate and up stage (qwen_parts.hpp) with moe_product's product formed in the same wave: a wave's lane groups take
// rows j.. of a route's gate and the same rows of its up, each row summed as gemv_rows sums it, and the gate's lanes form
// silu(gate) * up, a launch a layer less; then waves form the shared expert's product from the gate and up its router's launch
// formed (moe_tokens_experts). The same sums and products as resident_expert_gemv_kind's and moe_product's.
template<class M,int routed>
__global__ void __launch_bounds__(256) resident_expert_pairs(const MoeGroup* groups,const int32_t* selected,unsigned waves_per_route,
                                                             unsigned lanes,const float* input,size_t input_stride,const float* gate_up,
                                                             float* product,size_t shared_cols) { SD_KERNEL_ACQUIRE;
    constexpr size_t K = M::top_k, F = M::ffn;
    const size_t wave=size_t(blockIdx.x)*(blockDim.x/32)+threadIdx.x/32, token=blockIdx.y;
    selected+=token*K; input+=token*input_stride;
    const float* own=gate_up+token*(K+1)*2*F; float* products=product+token*(K+1)*F;
    const unsigned lane=threadIdx.x%32, group=lane/lanes, sub=lane%lanes, half=32/lanes/2;
    if (wave>=K*size_t(waves_per_route)) {
        const size_t i=(wave-K*size_t(waves_per_route))*32+lane;
        if (i<shared_cols) {
            const float gate=own[K*2*F+i];
            products[K*F+i]=gate*hc_sigmoid(gate)*own[K*2*F+F+i];
        }
        return;
    }
    const size_t route=wave/waves_per_route, row=(wave%waves_per_route)*half+group%half;
    const Matrix& matrix=groups[selected[route]].weights[group<half ? 0 : 1];
    if (!matrix.data) return;
    float sum;
    if constexpr (routed==16 || routed==17 || routed==18 || routed==21 || routed==22) {
        if (matrix.layout) sum=resident_pair_sum<routed,true>(matrix,row,sub,lanes,input);
        else sum=resident_pair_sum<routed,false>(matrix,row,sub,lanes,input);
    } else sum=resident_pair_sum<routed,false>(matrix,row,sub,lanes,input);
    for (unsigned offset=lanes/2;offset;offset/=2) sum+=__shfl_xor(sum,offset,32);
    const float up=__shfl(sum,int((lane+half*lanes)%32),32);
    if (group<half && sub==0 && row<matrix.rows) products[route*F+row]=sum*hc_sigmoid(sum)*up;
}
// Lanes for every routed expert of a bank: all slices share kind, shape and stride.
// A stage runs the top_k routed experts per role (and the shared expert) side by side.
unsigned resident_lanes(const std::vector<Matrix>& weights,size_t role,const float* input,size_t concurrent) {
    const unsigned first=gemv_lanes(weights[role],input,concurrent), second=gemv_lanes(weights[3+role],input,concurrent);
    return first==second ? first : 0;
}
// Shared Marlin-K16 (layout == 3) 16-row coalesced tile-dot helpers (HIP + CUDA).
// Explicit FMA with fp-contract(off) guarantees Tier 0 0-ULP parity between V=1..16 (MAX_R=1) and V=17..64 (MAX_R=4).
__device__ __forceinline__ float moe_k16_q45_accum(
    float acc, float d, float dmin, float sc0, float sc1, float mn0, float mn1,
    float xd0, float xd1, float xs0, float xs1, int s0, int s1) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    {
        const float p0 = fmaf(d * sc0 * xd0, float(s0), -(dmin * mn0) * xs0);
        const float p1 = fmaf(d * sc1 * xd1, float(s1), -(dmin * mn1) * xs1);
        return acc + (p0 + p1);
    }
}

__device__ __forceinline__ float moe_k16_q6_accum(float acc, float d, float xd, int sc_lo, int sc_hi, int lo, int hi) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    {
        return fmaf(d * xd, float(sc_lo * lo + sc_hi * hi), acc);
    }
}

// One 16-row x 256-col Marlin-K16 tile-unit (Q4_K 12 or Q5_K 13) against 1..MAX_R Q8_1 input vectors.
// All 32 lanes of a wave/warp (r = lane & 15, half = lane >> 4) participate in lockstep; exact integer
// reduction across halves via __shfl_xor(..., 16, 32) occurs before F32 scaling.
template<int kind, int MAX_R>
__device__ __forceinline__ void moe_k16_q4k_q5k_tile_multi_dot(
    const uint8_t* __restrict__ tb, uint32_t u,
    const uint32_t* const* xq_list, const float* const* xd_list, const float* const* xs_list,
    uint32_t n_routes, float* acc) {
    static_assert(kind == 12 || kind == 13);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u, half = lane >> 4;
    const uint4 head = *reinterpret_cast<const uint4*>(tb + size_t(r) * 16u);
    const float d = gemv_half(head.x), dmin = gemv_half(head.x >> 16);
    uint4 qh = make_uint4(0, 0, 0, 0);
    if constexpr (kind == 13) {
        qh = *reinterpret_cast<const uint4*>(tb + 256u + size_t(lane) * 16u);
    }
    constexpr size_t qs_off = (kind == 13) ? 768u : 256u;
    const unsigned x_off = half * 2u;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        uint32_t scales, mins;
        gemv_pair_scale_min(pair, head.y, head.z, head.w, scales, mins);
        const float sc0 = float(scales & 255u), sc1 = float(scales >> 8);
        const float mn0 = float(mins & 255u), mn1 = float(mins >> 8);
        const uint4 qv = *reinterpret_cast<const uint4*>(tb + qs_off + size_t(pair) * 512u + size_t(lane) * 16u);
        uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        if constexpr (kind == 12) {
            lo0 = qv.x & 0x0F0F0F0Fu; lo1 = qv.z & 0x0F0F0F0Fu;
            lo2 = qv.y & 0x0F0F0F0Fu; lo3 = qv.w & 0x0F0F0F0Fu;
            hi0 = (qv.x >> 4) & 0x0F0F0F0Fu; hi1 = (qv.z >> 4) & 0x0F0F0F0Fu;
            hi2 = (qv.y >> 4) & 0x0F0F0F0Fu; hi3 = (qv.w >> 4) & 0x0F0F0F0Fu;
        } else {
            const unsigned g0 = unsigned(2 * pair), g1 = unsigned(2 * pair + 1);
            lo0 = (qv.x & 0x0F0F0F0Fu) | (((qh.x >> g0) & 0x01010101u) << 4);
            lo1 = (qv.z & 0x0F0F0F0Fu) | (((qh.z >> g0) & 0x01010101u) << 4);
            lo2 = (qv.y & 0x0F0F0F0Fu) | (((qh.y >> g0) & 0x01010101u) << 4);
            lo3 = (qv.w & 0x0F0F0F0Fu) | (((qh.w >> g0) & 0x01010101u) << 4);
            hi0 = ((qv.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> g1) & 0x01010101u) << 4);
            hi1 = ((qv.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> g1) & 0x01010101u) << 4);
            hi2 = ((qv.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> g1) & 0x01010101u) << 4);
            hi3 = ((qv.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> g1) & 0x01010101u) << 4);
        }
        const uint32_t unit = u * 4u + uint32_t(pair);
        #pragma unroll
        for (int ri = 0; ri < MAX_R; ++ri) {
            if (uint32_t(ri) < n_routes) {
                const uint32_t* x0 = xq_list[ri] + unit * 16u;
                const uint32_t* x1 = x0 + 8u;
                const uint2 xa0 = *reinterpret_cast<const uint2*>(x0 + x_off);
                const uint2 xb0 = *reinterpret_cast<const uint2*>(x0 + 4u + x_off);
                const uint2 xa1 = *reinterpret_cast<const uint2*>(x1 + x_off);
                const uint2 xb1 = *reinterpret_cast<const uint2*>(x1 + 4u + x_off);
                int s0 = gemv_dot_u8s8(lo0, xa0.x, 0);
                s0 = gemv_dot_u8s8(lo1, xa0.y, s0);
                s0 = gemv_dot_u8s8(lo2, xb0.x, s0);
                s0 = gemv_dot_u8s8(lo3, xb0.y, s0);
                int s1 = gemv_dot_u8s8(hi0, xa1.x, 0);
                s1 = gemv_dot_u8s8(hi1, xa1.y, s1);
                s1 = gemv_dot_u8s8(hi2, xb1.x, s1);
                s1 = gemv_dot_u8s8(hi3, xb1.y, s1);
                s0 += __shfl_xor(s0, 16, 32);
                s1 += __shfl_xor(s1, 16, 32);
                const float* xd = xd_list[ri] + 2u * unit;
                const float* xs = xs_list[ri] + 2u * unit;
                acc[ri] = moe_k16_q45_accum(acc[ri], d, dmin, sc0, sc1, mn0, mn1, xd[0], xd[1], xs[0], xs[1], s0, s1);
            }
        }
    }
}

// One 16-row x 256-col Marlin-K16 Q6_K tile-unit against 1..MAX_R Q8_1 input vectors (zero realign shifts).
template<int MAX_R>
__device__ __forceinline__ void moe_k16_q6k_tile_multi_dot(
    const uint8_t* __restrict__ tb, uint32_t u,
    const uint32_t* const* xq_list, const float* const* xd_list,
    uint32_t n_routes, float* acc) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u, half = lane >> 4;
    const float d = gemv_half(*reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(r) * 2u));
    const unsigned x_off = half * 2u;
    #pragma unroll 1
    for (uint32_t H = 0u; H < 2u; ++H) {
        const uint4 qh = *reinterpret_cast<const uint4*>(tb + 2048u + size_t(H) * 512u + size_t(lane) * 16u);
        const uint2 sc = *reinterpret_cast<const uint2*>(tb + 3072u + size_t(H * 16u + r) * 8u);
        const uint4 ql0 = *reinterpret_cast<const uint4*>(tb + size_t(H * 2u) * 512u + size_t(lane) * 16u);
        const uint4 ql1 = *reinterpret_cast<const uint4*>(tb + size_t(H * 2u + 1u) * 512u + size_t(lane) * 16u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4& ql = (k & 1) ? ql1 : ql0;
            const unsigned lsh = 4u * unsigned(k >> 1);
            const unsigned hsh = 2u * unsigned(k);
            const uint32_t sw = (k < 2) ? sc.x : sc.y;
            const unsigned sbit = 16u * unsigned(k & 1);
            const int sc_lo = int(int8_t((sw >> sbit) & 0xFFu));
            const int sc_hi = int(int8_t((sw >> (sbit + 8u)) & 0xFFu));
            const uint32_t q_lo0 = gemv_q6_signed(((ql.x >> lsh) & 0x0F0F0F0Fu) | (((qh.x >> hsh) & 0x03030303u) << 4));
            const uint32_t q_lo1 = gemv_q6_signed(((ql.z >> lsh) & 0x0F0F0F0Fu) | (((qh.z >> hsh) & 0x03030303u) << 4));
            const uint32_t q_hi0 = gemv_q6_signed(((ql.y >> lsh) & 0x0F0F0F0Fu) | (((qh.y >> hsh) & 0x03030303u) << 4));
            const uint32_t q_hi1 = gemv_q6_signed(((ql.w >> lsh) & 0x0F0F0F0Fu) | (((qh.w >> hsh) & 0x03030303u) << 4));
            const uint32_t grp = u * 8u + H * 4u + uint32_t(k);
            #pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (uint32_t(ri) < n_routes) {
                    const uint32_t* x = xq_list[ri] + grp * 8u;
                    const uint2 xa = *reinterpret_cast<const uint2*>(x + x_off);
                    const uint2 xb = *reinterpret_cast<const uint2*>(x + 4u + x_off);
                    int lo = gemv_dot_s8s8(q_lo0, xa.x, 0);
                    lo = gemv_dot_s8s8(q_lo1, xa.y, lo);
                    int hi = gemv_dot_s8s8(q_hi0, xb.x, 0);
                    hi = gemv_dot_s8s8(q_hi1, xb.y, hi);
                    lo += __shfl_xor(lo, 16, 32);
                    hi += __shfl_xor(hi, 16, 32);
                    acc[ri] = moe_k16_q6_accum(acc[ri], d, xd_list[ri][grp], sc_lo, sc_hi, lo, hi);
                }
            }
        }
    }
}

// Coalesced 16-row F32-activation Marlin-K16 dot product for HIP+CUDA common fallback (resident_kquant_k16_launch).
template<int kind>
__device__ __forceinline__ float moe_k16_f32_tile_dot(const Matrix& m, size_t tile, const float* __restrict__ x) {
    static_assert(kind == 12 || kind == 13 || kind == 14);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u, half = lane >> 4;
    const size_t units = m.cols / 256u;
    float acc = 0.0f;
    for (size_t u = 0; u < units; ++u) {
        const uint8_t* tb = m.data + (tile * units + u) * kquant_k16_unit_bytes(kind);
        if constexpr (kind == 12 || kind == 13) {
            const uint4 head = *reinterpret_cast<const uint4*>(tb + size_t(r) * 16u);
            const float d = gemv_half(head.x), dmin = gemv_half(head.x >> 16);
            uint4 qhv = make_uint4(0, 0, 0, 0);
            if constexpr (kind == 13) qhv = *reinterpret_cast<const uint4*>(tb + 256u + size_t(lane) * 16u);
            const uint32_t qhw[4] = {qhv.x, qhv.z, qhv.y, qhv.w};
            constexpr size_t qs_off = (kind == 13) ? 768u : 256u;
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                uint32_t scales, mins;
                gemv_pair_scale_min(pair, head.y, head.z, head.w, scales, mins);
                const float ds0 = d * float(scales & 255u), dm0 = dmin * float(mins & 255u);
                const float ds1 = d * float(scales >> 8), dm1 = dmin * float(mins >> 8);
                const uint4 qv = *reinterpret_cast<const uint4*>(tb + qs_off + size_t(pair) * 512u + size_t(lane) * 16u);
                const uint32_t qw[4] = {qv.x, qv.z, qv.y, qv.w};
                const float* x0 = x + u * 256u + size_t(pair) * 64u + size_t(half) * 8u;
                const float* x1 = x0 + 32u;
                const unsigned g0 = unsigned(2 * pair), g1 = unsigned(2 * pair + 1);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const size_t off = (w < 2) ? size_t(w * 4) : size_t(16 + (w - 2) * 4);
                    const uint32_t cw = qw[w], hw = qhw[w];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const unsigned bq = (cw >> (8 * b)) & 0xFFu;
                        unsigned c0 = bq & 15u, c1 = (bq >> 4) & 15u;
                        if constexpr (kind == 13) {
                            const unsigned bh = (hw >> (8 * b)) & 0xFFu;
                            c0 |= ((bh >> g0) & 1u) << 4;
                            c1 |= ((bh >> g1) & 1u) << 4;
                        }
                        acc = fmaf(ds0 * float(c0) - dm0, x0[off + size_t(b)], acc);
                        acc = fmaf(ds1 * float(c1) - dm1, x1[off + size_t(b)], acc);
                    }
                }
            }
        } else {
            const float d = gemv_half(*reinterpret_cast<const uint16_t*>(tb + 3328u + size_t(r) * 2u));
            #pragma unroll 1
            for (int H = 0; H < 2; ++H) {
                const uint4 qhv = *reinterpret_cast<const uint4*>(tb + 2048u + size_t(H) * 512u + size_t(lane) * 16u);
                const uint32_t qhw[4] = {qhv.x, qhv.z, qhv.y, qhv.w};
                const int8_t* sc = reinterpret_cast<const int8_t*>(tb + 3072u + size_t(H * 16 + int(r)) * 8u);
                #pragma unroll
                for (int qtr = 0; qtr < 2; ++qtr) {
                    const uint4 qlv = *reinterpret_cast<const uint4*>(tb + size_t(H * 2 + qtr) * 512u + size_t(lane) * 16u);
                    const uint32_t qlw[4] = {qlv.x, qlv.z, qlv.y, qlv.w};
                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int k = pass * 2 + qtr;
                        const unsigned lsh = 4u * unsigned(pass), hsh = 2u * unsigned(k);
                        const float ds_lo = d * float(int(sc[2 * k])), ds_hi = d * float(int(sc[2 * k + 1]));
                        const float* xp = x + u * 256u + size_t(H) * 128u + size_t(k) * 32u + size_t(half) * 8u;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const size_t off = (w < 2) ? size_t(w * 4) : size_t(16 + (w - 2) * 4);
                            const float ds = (w < 2) ? ds_lo : ds_hi;
                            const uint32_t lw = qlw[w], hw = qhw[w];
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const unsigned lo = (lw >> (8 * b + int(lsh))) & 15u;
                                const unsigned hi = (hw >> (8 * b + int(hsh))) & 3u;
                                acc = fmaf(ds * float(int(lo | (hi << 4)) - 32), xp[off + size_t(b)], acc);
                            }
                        }
                    }
                }
            }
        }
    }
    acc += __shfl_xor(acc, 16, 32);
    return acc;
}

#include "resident_expert_q8.hpp"
#include "moe_gemm_cuda_q8.hpp"

#if defined(__HIPCC__)
inline bool expert_pairs_q8_enabled() {
    const char* p = std::getenv("STRAYDOG_EXPERT_Q8");
    return !p || p[0] != '0' || p[1] != '\0';
}

template<int kind>
__device__ __forceinline__ void expert_pairs_q8_words(const ExpertQ8Unit& u, const uint8_t* table, uint32_t (&words)[8]) {
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint2 g;
        unsigned s;
        if constexpr (kind == 22) {
            g = reinterpret_cast<const uint2*>(table)[((u.q0 >> (8 * l)) & 255) | ((u.high << (8 - 2 * l)) & 0x300)];
            s = (u.signs >> (8 * l)) & 255;
        } else if constexpr (kind == 16) {
            g = reinterpret_cast<const uint2*>(table)[(u.q0 >> (8 * l)) & 255];
            s = iq_signs((u.signs >> (7 * l)) & 127);
        } else if constexpr (kind == 17) {
            const unsigned code = ((l < 2 ? u.q0 : u.q1) >> (16 * (l & 1))) & 0xffffu;
            g = reinterpret_cast<const uint2*>(table)[code & 511];
            s = iq_signs(code >> 9);
        } else if constexpr (kind == 18) {
            const uint32_t pair = (l < 2 ? u.q0 : u.q1) >> (16 * (l & 1));
            const uint32_t* grid = reinterpret_cast<const uint32_t*>(table);
            g = uint2{grid[pair & 255], grid[(pair >> 8) & 255]};
            s = iq_signs((u.signs >> (7 * l)) & 127);
        } else {
            const uint32_t pair = (l < 2 ? u.q0 : u.q1) >> (16 * (l & 1));
            const uint32_t* grid = reinterpret_cast<const uint32_t*>(table);
            g = uint2{grid[(pair & 255) | ((u.high << (8 - 2 * l)) & 256)],
                      grid[((pair >> 8) & 255) | ((u.high << (7 - 2 * l)) & 256)]};
            s = (u.signs >> (8 * l)) & 255;
        }
        const uint32_t mx = expert_q8_spread4(s & 15), my = expert_q8_spread4(s >> 4);
        words[2 * l] = (g.x ^ mx) + (mx & 0x01010101u);
        words[2 * l + 1] = (g.y ^ my) + (my & 0x01010101u);
    }
}

inline bool expert_down_q8_enabled() {
    const char* p = std::getenv("STRAYDOG_MOE_DOWN_Q8");
    return !p || p[0] != '0' || p[1] != '\0';
}
inline bool moe_router_fused_enabled() {
    static const bool on = [] {
        const char* p = std::getenv("STRAYDOG_MOE_ROUTER_FUSED");
        return !p || p[0] != '0' || p[1] != '\0';
    }();
    return on;
}
constexpr size_t moe_router_barrier_word = 40;

// Unpack one Q2_0 byte (4 LSB-first 2-bit codes c0..c3 in 0..3) into 4 signed int8 bytes (c - 1) in {-1, 0, 1, 2}.
__device__ __forceinline__ uint32_t moe_q2_byte_to_s8x4(uint32_t b) {
    const uint32_t w = (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
    return ((w | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// RDNA4 zero-spill fused INT8-activation SoA gate+up+SiLU kernel for resident TP=2 MoE (ffn x hidden experts, kinds 16/18/21/22).
// Block = 256 threads (8 waves), lanes = 2 (8 gate + 8 up rows/wave = 64 rows/block -> ffn / 64 blocks/route; Qwen3.8 10, 100 routed + shared blocks).
// Reads pre-quantized x (Qwen3.8 2.88 KiB/token, L1-resident) written concurrently by resident_route -> 0 B LDS, 0 __syncthreads().
template<class M, int routed>
__global__ void __launch_bounds__(256) resident_expert_pairs_q8(const MoeGroup* groups, const int32_t* selected,
                                                                const uint32_t* q8_rows, const float* gate_up,
                                                                float* product, size_t shared_cols) { SD_KERNEL_ACQUIRE;
    static_assert(routed == 16 || routed == 17 || routed == 18 || routed == 21 || routed == 22);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr uint32_t lanes = 2, half = 32 / lanes / 2;   // half = 8 rows/wave -> 64 rows/block
    static_assert(F % (8 * half) == 0 && H % 128 == 0, "whole blocks of a route's rows; whole quads of a row");
    constexpr uint32_t blocks_per_route = uint32_t(F / (8 * half));
    constexpr uint32_t routed_blocks = uint32_t(K) * blocks_per_route;
    const size_t token = blockIdx.y;
    const float* own = gate_up + token * (K + 1) * 2 * F;
    float* products = product + token * (K + 1) * F;
    if (shared_cols && blockIdx.x >= routed_blocks) {
        const size_t i = size_t(blockIdx.x - routed_blocks) * 256 + threadIdx.x;
        if (i < shared_cols) {
            const float gate = own[K * 2 * F + i];
            products[K * F + i] = gate * hc_sigmoid(gate) * own[K * 2 * F + F + i];
        }
        return;
    }
    const size_t route = blockIdx.x / blocks_per_route;
    const size_t block_in_route = blockIdx.x % blocks_per_route;
    const int32_t expert = selected[token * K + route];
    const Matrix& m_gate = groups[expert].weights[0];
    if (!m_gate.data) return;
    const Matrix& m_up = groups[expert].weights[1];

    const uint32_t* __restrict__ xq = q8_rows + token * expert_q8_row_words(H);
    const float* __restrict__ xd = reinterpret_cast<const float*>(xq + H / 4);

    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned group = lane / lanes, sub = lane % lanes;
    const uint32_t row = uint32_t((block_in_route * 8 + wave) * half + group % half);
    const uint8_t* data = group < half ? m_gate.data : m_up.data;
    const uint8_t* table = expert_q8_grid(routed);
    float sum = 0.0f;
    #pragma unroll 1
    for (uint32_t quad = sub; quad < uint32_t(H / 128); quad += lanes) {
        ExpertQ8Unit u[4];
        expert_q8_quad<routed>(data, uint32_t(F), uint32_t(F * (H / 32)), row * 16, quad, u);
        const float fd = expert_q8_factor<routed>(u[0]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t w[8];
            expert_pairs_q8_words<routed>(u[j], table, w);
            const uint32_t unit = quad * 4 + j;
            sum = fmaf(float(expert_q8_sum<routed>(u[j], w, xq + unit * 8)), fd * xd[unit], sum);
        }
    }
    sum += __shfl_xor(sum, 1, 32);
    const float up = __shfl(sum, int((lane + half * lanes) % 32), 32);
    if (group < half && sub == 0) products[route * F + row] = sum * hc_sigmoid(sum) * up;
}

// RDNA4 zero-spill INT8-activation MoE Down kernel for IQ4_NL (20), Q2_0 (42), IQ3_XXS (18), IQ2_S (22) routed experts + Q8_0 shared expert.
// Block = 256 threads (8 waves), lanes = 2 (16 rows/wave = 128 rows/block -> hidden / 128 blocks/route; Qwen3.8 20, 220 blocks/token).
// Remote routes exit on instruction #1 before touching LDS; active blocks stage per-32-group Q8 product in LDS.
template<class M, int routed>
__global__ void __launch_bounds__(256) resident_expert_down_q8(const MoeGroup* groups, const int32_t* selected,
                                                               size_t experts, const float* product, float* outputs) { SD_KERNEL_ACQUIRE;
    static_assert(routed == 20 || routed == 42 || routed == 18 || routed == 22);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr uint32_t blocks_per_route = uint32_t(H / 128);
    static_assert(H % 128 == 0 && F % 64 == 0, "whole blocks of a route's output rows; whole Q2_0 blocks of a row");
    const size_t token = blockIdx.y;
    const size_t route = blockIdx.x / blocks_per_route;
    const size_t block_in_route = blockIdx.x % blocks_per_route;
    const size_t expert = route < K ? size_t(selected[token * K + route]) : experts;
    const Matrix& m = groups[expert].weights[2];
    if (!m.data) return;

    const uint32_t n_groups = uint32_t(m.cols / 32u);
    __shared__ __align__(16) uint32_t xq[F / 4];
    __shared__ __align__(16) float xd[F / 32];
    if (threadIdx.x < n_groups) {
        gemv_q8_group(product + token * (K + 1) * F + route * F + size_t(threadIdx.x) * 32,
                      xq + threadIdx.x * 8, xd + threadIdx.x, nullptr);
    }
    __syncthreads();

    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned sub = lane & 1u;
    const size_t row = (block_in_route * 8u + wave) * 16u + (lane >> 1);
    const uint8_t* row_ptr = m.data + row * m.row_bytes;
    float sum = 0.0f;

    if (route < K) {
        if constexpr (routed == 18 || routed == 22) {
            // Native IQ3_XXS (18) / IQ2_S (22): ffn / 32 units of 32 values (Qwen4 F=512 -> 16 units, 8 units/lane).
            const uint8_t* table = expert_q8_grid(routed);
            #pragma unroll 1
            for (uint32_t u = sub; u < uint32_t(F / 32); u += 2u) {
                const ExpertQ8Unit unit = expert_q8_unit<routed>(row_ptr, uint32_t(H), uint32_t(F), uint32_t(m.row_bytes), 0u, 0u, u);
                uint32_t w[8];
                expert_pairs_q8_words<routed>(unit, table, w);
                sum = fmaf(float(expert_q8_sum<routed>(unit, w, xq + u * 8u)), expert_q8_factor<routed>(unit) * xd[u], sum);
            }
        } else if constexpr (routed == 20) {
            // IQ4_NL: ffn / 32 blocks of 32 values (18 bytes/block; Qwen3.8 20, exact 10 blocks/lane).
            #pragma unroll 1
            for (uint32_t u = sub; u < uint32_t(F / 32); u += 2u) {
                const uint8_t* blk = row_ptr + u * 18u;
                const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
                const gemv_word4 qv = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
                const uint4* x4 = reinterpret_cast<const uint4*>(xq + u * 8u);
                const uint4 xa = x4[0], xb = x4[1];
                int s = 0;
                s = gemv_dot_s8s8(gemv_iq4(qv[0] & 0x0F0F0F0Fu) ^ 0x80808080u, xa.x, s);
                s = gemv_dot_s8s8(gemv_iq4(qv[1] & 0x0F0F0F0Fu) ^ 0x80808080u, xa.y, s);
                s = gemv_dot_s8s8(gemv_iq4(qv[2] & 0x0F0F0F0Fu) ^ 0x80808080u, xa.z, s);
                s = gemv_dot_s8s8(gemv_iq4(qv[3] & 0x0F0F0F0Fu) ^ 0x80808080u, xa.w, s);
                s = gemv_dot_s8s8(gemv_iq4((qv[0] >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u, xb.x, s);
                s = gemv_dot_s8s8(gemv_iq4((qv[1] >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u, xb.y, s);
                s = gemv_dot_s8s8(gemv_iq4((qv[2] >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u, xb.z, s);
                s = gemv_dot_s8s8(gemv_iq4((qv[3] >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u, xb.w, s);
                sum = fmaf(d * xd[u], float(s), sum);
            }
        } else {
            // Q2_0: ffn / 64 blocks of 64 values (18 bytes/block; Qwen3.8 10, exact 5 blocks/lane).
            #pragma unroll 1
            for (uint32_t u = sub; u < uint32_t(F / 64); u += 2u) {
                const uint8_t* blk = row_ptr + u * 18u;
                const float scale = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
                const gemv_word4 qv = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
                const uint4* x4 = reinterpret_cast<const uint4*>(xq + u * 16u);
                const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                int s0 = 0, s1 = 0;
                s0 = gemv_dot_s8s8(moe_q2_byte_to_s8x4(qv[0] & 255u), x0.x, s0);
                s0 = gemv_dot_s8s8(moe_q2_byte_to_s8x4((qv[0] >> 8) & 255u), x0.y, s0);
                s0 = gemv_dot_s8s8(moe_q2_byte_to_s8x4((qv[0] >> 16) & 255u), x0.z, s0);
                s0 = gemv_dot_s8s8(moe_q2_byte_to_s8x4(qv[0] >> 24), x0.w, s0);
                s0 = gemv_dot_s8s8(moe_q2_byte_to_s8x4(qv[1] & 255u), x1.x, s0);
                s0 = gemv_dot_s8s8(moe_q2_byte_to_s8x4((qv[1] >> 8) & 255u), x1.y, s0);
                s0 = gemv_dot_s8s8(moe_q2_byte_to_s8x4((qv[1] >> 16) & 255u), x1.z, s0);
                s0 = gemv_dot_s8s8(moe_q2_byte_to_s8x4(qv[1] >> 24), x1.w, s0);
                s1 = gemv_dot_s8s8(moe_q2_byte_to_s8x4(qv[2] & 255u), x2.x, s1);
                s1 = gemv_dot_s8s8(moe_q2_byte_to_s8x4((qv[2] >> 8) & 255u), x2.y, s1);
                s1 = gemv_dot_s8s8(moe_q2_byte_to_s8x4((qv[2] >> 16) & 255u), x2.z, s1);
                s1 = gemv_dot_s8s8(moe_q2_byte_to_s8x4(qv[2] >> 24), x2.w, s1);
                s1 = gemv_dot_s8s8(moe_q2_byte_to_s8x4(qv[3] & 255u), x3.x, s1);
                s1 = gemv_dot_s8s8(moe_q2_byte_to_s8x4((qv[3] >> 8) & 255u), x3.y, s1);
                s1 = gemv_dot_s8s8(moe_q2_byte_to_s8x4((qv[3] >> 16) & 255u), x3.z, s1);
                s1 = gemv_dot_s8s8(moe_q2_byte_to_s8x4(qv[3] >> 24), x3.w, s1);
                sum = fmaf(scale, fmaf(xd[2u * u], float(s0), xd[2u * u + 1u] * float(s1)), sum);
            }
        }
    } else {
        // Shared expert down (Q8_0, cols = ffn or its half in a layer part -> ffn / 32 or ffn / 64 blocks of 32).
        #pragma unroll 1
        for (uint32_t u = sub; u < n_groups; u += 2u) {
            const uint8_t* blk = row_ptr + u * 34u;
            const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
            const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
            const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(blk + 18);
            const uint4* x4 = reinterpret_cast<const uint4*>(xq + u * 8u);
            const uint4 xa = x4[0], xb = x4[1];
            int s = 0;
            s = gemv_dot_s8s8(q0[0], xa.x, s);
            s = gemv_dot_s8s8(q0[1], xa.y, s);
            s = gemv_dot_s8s8(q0[2], xa.z, s);
            s = gemv_dot_s8s8(q0[3], xa.w, s);
            s = gemv_dot_s8s8(q1[0], xb.x, s);
            s = gemv_dot_s8s8(q1[1], xb.y, s);
            s = gemv_dot_s8s8(q1[2], xb.z, s);
            s = gemv_dot_s8s8(q1[3], xb.w, s);
            sum = fmaf(d * xd[u], float(s), sum);
        }
    }

    sum += __shfl_xor(sum, 1, 32);
    if (sub == 0) outputs[token * (K + 1) * H + route * H + row] = sum;
}

// Shared Q4_K 64-element pair term helper so single-route (`moe_kq8_block_dot<12>`) and multi-route
// (`moe_kq8_block_multi_dot<12>`) emit identical FMA/rounding sequences for strict 0-ULP parity.
__device__ __forceinline__ float moe_q4k_pair_term(
    float d, float dmin, float sc0, float sc1, float mn0, float mn1,
    float xd0, float xd1, float xs0, float xs1, int s0, int s1) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    {
        return d * (sc0 * xd0 * float(s0) + sc1 * xd1 * float(s1))
             - dmin * (mn0 * xs0 + mn1 * xs1);
    }
}

// Whole-block (256-value) Q4_K / Q5_K INT8 dot product: loads the 16-byte header (and 32-byte qh for Q5_K)
// once per 256-value block instead of 4 times, eliminating 25%-45% redundant weight loads.
template<int kind>
__device__ __forceinline__ float moe_kq8_block_dot(const uint8_t* block, uint32_t blk_idx, const GemvQ8Input& in) {
    static_assert(kind == 12 || kind == 13);
    const uint4 header = *reinterpret_cast<const uint4*>(block);
    const float d = gemv_half(header.x), dmin = gemv_half(header.x >> 16);
    float acc_sum = 0.0f;
    if constexpr (kind == 12) {
        #pragma unroll
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            const uint4* packed = reinterpret_cast<const uint4*>(block + 16u + 32u * pair);
            const uint4 q0 = packed[0], q1 = packed[1];
            uint32_t scales, mins;
            gemv_pair_scale_min(int(pair), header.y, header.z, header.w, scales, mins);
            const uint32_t unit = blk_idx * 4u + pair;
            const uint32_t* x = in.xq + unit * 16u;
            const uint32_t codes[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            int s0 = 0, s1 = 0;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                s0 = gemv_dot_u8s8(codes[m] & 0x0F0F0F0Fu, x[m], s0);
                s1 = gemv_dot_u8s8((codes[m] >> 4) & 0x0F0F0F0Fu, x[8 + m], s1);
            }
            const float* xd = in.xd + 2u * unit;
            const float* xs = in.xs + 2u * unit;
            acc_sum += moe_q4k_pair_term(d, dmin, float(scales & 255u), float(scales >> 8),
                                         float(mins & 255u), float(mins >> 8), xd[0], xd[1], xs[0], xs[1], s0, s1);
        }
    } else {
        const uint4 h0 = reinterpret_cast<const uint4*>(block + 16u)[0];
        const uint4 h1 = reinterpret_cast<const uint4*>(block + 16u)[1];
        #pragma unroll
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            const uint4* packed = reinterpret_cast<const uint4*>(block + 48u + 32u * pair);
            const uint32_t unit = blk_idx * 4u + pair;
            float r[1];
            GemvQ8<13>::template dots<1>(GemvQ8<13>::Unit{header, packed[0], packed[1], h0, h1}, unit, GemvQ8<13>::Staged<0>{in, unit}, r);
            acc_sum += r[0];
        }
    }
    return acc_sum;
}

#if defined(__HIPCC__)
// Minimum decode/verify batch size for worklist-grouped MoE (`moe_grouped_*_kq8`):
// - Unset (default): `17` (activates on `17..=64`-row wide Qwen4 E2 batches; `1..=16` rows stay on 2-kernel decode).
// - `STRAYDOG_MOE_GROUPED_DECODE=1`: `2` (explicitly activates grouped MoE at 2..=16 rows for 0-ULP parity testing).
// - `STRAYDOG_MOE_GROUPED_DECODE=0`: `SIZE_MAX` (disabled).
inline size_t moe_grouped_decode_min_tokens() {
    const char* v = std::getenv("STRAYDOG_MOE_GROUPED_DECODE");
    if (!v || !*v) return 17;
    const std::string s(v);
    if (s == "0" || s == "off" || s == "false") return SIZE_MAX;
    if (s == "1" || s == "on" || s == "true") return 2;
    return 17;
}

__device__ __forceinline__ uint32_t moe_q6k_realign4(uint32_t lo, uint32_t hi, uint32_t bs) {
    return bs == 0u ? lo : __builtin_amdgcn_alignbyte(hi, lo, bs);
}

typedef uint32_t moe_word4_a4 __attribute__((ext_vector_type(4), aligned(4)));

// Whole-256-value (210-byte) 4-byte-aligned 128-bit Q6_K reader for 1..MAX_R routes:
// Loops across Half 0 and Half 1 with `#pragma unroll 1` so LLVM cannot hoist Half 1's 128-bit
// loads into Half 0's live range (slashing VGPR pressure and boosting RDNA4 wave occupancy while
// keeping compile-time constant indices -> `0 B` scratch / `0 B` spill and 0-ULP V=1 parity).
template<int MAX_R>
__device__ __forceinline__ void moe_q6k_q8_block_multi_dot(
    const uint8_t* block, uint32_t blk_idx,
    const uint32_t* const* xq_list, const float* const* xd_list,
    uint32_t n_routes, float (&out_h0)[MAX_R], float (&out_h1)[MAX_R]) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(block);
    const uint32_t bs = uint32_t(addr & 3u);
    const uint32_t* base4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    const float d = gemv_half(*reinterpret_cast<const uint16_t*>(block + 208u));

    #pragma unroll 1
    for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
        const uint32_t qh_off = 32u + half_idx * 8u;
        const moe_word4_a4 uh0 = *reinterpret_cast<const moe_word4_a4*>(base4 + qh_off);
        const moe_word4_a4 uh1 = *reinterpret_cast<const moe_word4_a4*>(base4 + qh_off + 4u);
        const uint32_t wh_tail = bs ? base4[qh_off + 8u] : 0u;
        const uint32_t qh[8] = {
            moe_q6k_realign4(uh0[0], uh0[1], bs), moe_q6k_realign4(uh0[1], uh0[2], bs),
            moe_q6k_realign4(uh0[2], uh0[3], bs), moe_q6k_realign4(uh0[3], uh1[0], bs),
            moe_q6k_realign4(uh1[0], uh1[1], bs), moe_q6k_realign4(uh1[1], uh1[2], bs),
            moe_q6k_realign4(uh1[2], uh1[3], bs), moe_q6k_realign4(uh1[3], wh_tail, bs),
        };
        const uint32_t sc_off = 48u + half_idx * 2u;
        const uint32_t sw0 = base4[sc_off], sw1 = base4[sc_off + 1u], sw2 = bs ? base4[sc_off + 2u] : 0u;
        const uint32_t sc_lo = moe_q6k_realign4(sw0, sw1, bs);
        const uint32_t sc_hi = moe_q6k_realign4(sw1, sw2, bs);

        const uint32_t ql_off = half_idx * 16u;
        const moe_word4_a4 ul0 = *reinterpret_cast<const moe_word4_a4*>(base4 + ql_off);
        const moe_word4_a4 ul1 = *reinterpret_cast<const moe_word4_a4*>(base4 + ql_off + 4u);
        const moe_word4_a4 ul2 = *reinterpret_cast<const moe_word4_a4*>(base4 + ql_off + 8u);
        const moe_word4_a4 ul3 = *reinterpret_cast<const moe_word4_a4*>(base4 + ql_off + 12u);
        const uint32_t wl_tail = bs ? base4[ql_off + 16u] : 0u;
        const uint32_t qla[8] = {
            moe_q6k_realign4(ul0[0], ul0[1], bs), moe_q6k_realign4(ul0[1], ul0[2], bs),
            moe_q6k_realign4(ul0[2], ul0[3], bs), moe_q6k_realign4(ul0[3], ul1[0], bs),
            moe_q6k_realign4(ul1[0], ul1[1], bs), moe_q6k_realign4(ul1[1], ul1[2], bs),
            moe_q6k_realign4(ul1[2], ul1[3], bs), moe_q6k_realign4(ul1[3], ul2[0], bs),
        };
        const uint32_t qlb[8] = {
            moe_q6k_realign4(ul2[0], ul2[1], bs), moe_q6k_realign4(ul2[1], ul2[2], bs),
            moe_q6k_realign4(ul2[2], ul2[3], bs), moe_q6k_realign4(ul2[3], ul3[0], bs),
            moe_q6k_realign4(ul3[0], ul3[1], bs), moe_q6k_realign4(ul3[1], ul3[2], bs),
            moe_q6k_realign4(ul3[2], ul3[3], bs), moe_q6k_realign4(ul3[3], wl_tail, bs),
        };
        const uint32_t unit = blk_idx * 2u + half_idx;
        float res[MAX_R] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t (&ql_src)[8] = (k & 1) ? qlb : qla;
            const unsigned ql_shift = 4u * unsigned(k >> 1);
            const unsigned qh_shift = 2u * unsigned(k);
            const uint32_t sw = (k < 2) ? sc_lo : sc_hi;
            const unsigned sbit = 16u * unsigned(k & 1);
            const int scale_lo = int(int8_t((sw >> sbit) & 0xFFu));
            const int scale_hi = int(int8_t((sw >> (sbit + 8u)) & 0xFFu));
            const uint32_t q0 = gemv_q6_signed(((ql_src[0] >> ql_shift) & 0x0F0F0F0Fu) | (((qh[0] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t q1 = gemv_q6_signed(((ql_src[1] >> ql_shift) & 0x0F0F0F0Fu) | (((qh[1] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t q2 = gemv_q6_signed(((ql_src[2] >> ql_shift) & 0x0F0F0F0Fu) | (((qh[2] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t q3 = gemv_q6_signed(((ql_src[3] >> ql_shift) & 0x0F0F0F0Fu) | (((qh[3] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t q4 = gemv_q6_signed(((ql_src[4] >> ql_shift) & 0x0F0F0F0Fu) | (((qh[4] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t q5 = gemv_q6_signed(((ql_src[5] >> ql_shift) & 0x0F0F0F0Fu) | (((qh[5] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t q6 = gemv_q6_signed(((ql_src[6] >> ql_shift) & 0x0F0F0F0Fu) | (((qh[6] >> qh_shift) & 0x03030303u) << 4));
            const uint32_t q7 = gemv_q6_signed(((ql_src[7] >> ql_shift) & 0x0F0F0F0Fu) | (((qh[7] >> qh_shift) & 0x03030303u) << 4));
            #pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (uint32_t(ri) < n_routes) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(xq_list[ri] + unit * 32u + 8u * unsigned(k));
                    const uint4 xa = x4[0], xb = x4[1];
                    int lo = 0, hi = 0;
                    lo = gemv_dot_s8s8(q0, xa.x, lo);
                    lo = gemv_dot_s8s8(q1, xa.y, lo);
                    lo = gemv_dot_s8s8(q2, xa.z, lo);
                    lo = gemv_dot_s8s8(q3, xa.w, lo);
                    hi = gemv_dot_s8s8(q4, xb.x, hi);
                    hi = gemv_dot_s8s8(q5, xb.y, hi);
                    hi = gemv_dot_s8s8(q6, xb.z, hi);
                    hi = gemv_dot_s8s8(q7, xb.w, hi);
                    res[ri] = fmaf(xd_list[ri][unit * 4u + unsigned(k)], float(scale_lo * lo + scale_hi * hi), res[ri]);
                }
            }
        }
        #pragma unroll
        for (int ri = 0; ri < MAX_R; ++ri) {
            if (uint32_t(ri) < n_routes) {
                if (half_idx == 0u) out_h0[ri] += d * res[ri];
                else out_h1[ri] += d * res[ri];
            }
        }
    }
}

template<int kind, int MAX_R>
__device__ __forceinline__ void moe_kq8_block_multi_dot(
    const uint8_t* block, uint32_t blk_idx,
    const uint32_t* const* xq_list, const float* const* xd_list, const float* const* xs_list,
    uint32_t n_routes, float (&acc)[MAX_R]) {
    static_assert(kind == 12 || kind == 13);
    const uint4 header = *reinterpret_cast<const uint4*>(block);
    const float d = gemv_half(header.x), dmin = gemv_half(header.x >> 16);
    float loc[MAX_R] = {};
    if constexpr (kind == 12) {
        #pragma unroll
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            const uint4* packed = reinterpret_cast<const uint4*>(block + 16u + 32u * pair);
            const uint4 q0 = packed[0], q1 = packed[1];
            uint32_t scales, mins;
            gemv_pair_scale_min(int(pair), header.y, header.z, header.w, scales, mins);
            const uint32_t unit = blk_idx * 4u + pair;
            const uint32_t lo0 = q0.x & 0x0F0F0F0Fu, lo1 = q0.y & 0x0F0F0F0Fu, lo2 = q0.z & 0x0F0F0F0Fu, lo3 = q0.w & 0x0F0F0F0Fu;
            const uint32_t lo4 = q1.x & 0x0F0F0F0Fu, lo5 = q1.y & 0x0F0F0F0Fu, lo6 = q1.z & 0x0F0F0F0Fu, lo7 = q1.w & 0x0F0F0F0Fu;
            const uint32_t hi0 = (q0.x >> 4) & 0x0F0F0F0Fu, hi1 = (q0.y >> 4) & 0x0F0F0F0Fu, hi2 = (q0.z >> 4) & 0x0F0F0F0Fu, hi3 = (q0.w >> 4) & 0x0F0F0F0Fu;
            const uint32_t hi4 = (q1.x >> 4) & 0x0F0F0F0Fu, hi5 = (q1.y >> 4) & 0x0F0F0F0Fu, hi6 = (q1.z >> 4) & 0x0F0F0F0Fu, hi7 = (q1.w >> 4) & 0x0F0F0F0Fu;
            const float sc0 = float(scales & 255u), sc1 = float(scales >> 8);
            const float mn0 = float(mins & 255u), mn1 = float(mins >> 8);
            #pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (uint32_t(ri) < n_routes) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(xq_list[ri] + unit * 16u);
                    const uint4 xa = x4[0], xb = x4[1], xc = x4[2], xd_q = x4[3];
                    int s0 = 0, s1 = 0;
                    s0 = gemv_dot_u8s8(lo0, xa.x, s0); s0 = gemv_dot_u8s8(lo1, xa.y, s0);
                    s0 = gemv_dot_u8s8(lo2, xa.z, s0); s0 = gemv_dot_u8s8(lo3, xa.w, s0);
                    s0 = gemv_dot_u8s8(lo4, xb.x, s0); s0 = gemv_dot_u8s8(lo5, xb.y, s0);
                    s0 = gemv_dot_u8s8(lo6, xb.z, s0); s0 = gemv_dot_u8s8(lo7, xb.w, s0);
                    s1 = gemv_dot_u8s8(hi0, xc.x, s1); s1 = gemv_dot_u8s8(hi1, xc.y, s1);
                    s1 = gemv_dot_u8s8(hi2, xc.z, s1); s1 = gemv_dot_u8s8(hi3, xc.w, s1);
                    s1 = gemv_dot_u8s8(hi4, xd_q.x, s1); s1 = gemv_dot_u8s8(hi5, xd_q.y, s1);
                    s1 = gemv_dot_u8s8(hi6, xd_q.z, s1); s1 = gemv_dot_u8s8(hi7, xd_q.w, s1);
                    const float* xd = xd_list[ri] + 2u * unit;
                    const float* xs = xs_list[ri] + 2u * unit;
                    loc[ri] += moe_q4k_pair_term(d, dmin, sc0, sc1, mn0, mn1, xd[0], xd[1], xs[0], xs[1], s0, s1);
                }
            }
        }
    } else {
        const uint4 h0 = reinterpret_cast<const uint4*>(block + 16u)[0];
        const uint4 h1 = reinterpret_cast<const uint4*>(block + 16u)[1];
        #pragma unroll
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            const uint4* packed = reinterpret_cast<const uint4*>(block + 48u + 32u * pair);
            const uint4 p0 = packed[0], p1 = packed[1];
            const uint32_t unit = blk_idx * 4u + pair;
            #pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (uint32_t(ri) < n_routes) {
                    const GemvQ8Input in{xq_list[ri], xd_list[ri], xs_list[ri], 0};
                    float r[1];
                    GemvQ8<13>::template dots<1>(GemvQ8<13>::Unit{header, p0, p1, h0, h1}, unit, GemvQ8<13>::Staged<0>{in, unit}, r);
                    loc[ri] += r[0];
                }
            }
        }
    }
    #pragma unroll
    for (int ri = 0; ri < MAX_R; ++ri) {
        if (uint32_t(ri) < n_routes) acc[ri] += loc[ri];
    }
}
#endif

// RDNA4 INT8-activation gate+up+SiLU of K-quant routed experts (Q4_K 12, Q5_K 13: Qwen4-35B-A3B's UD-Q4_K_XL):
// 8 waves, 4 lanes/row (4 gate + 4 up rows/wave = 32 rows/block -> 16 blocks/route on Qwen4, saturating all 64 CUs),
// reading whole 256-value K-quant blocks with low VGPR pressure (`<= 76` VGPRs, 0 B spill) and skipping E2 padding rows.
template<class M, int routed, bool HAS_META = false>
__global__ void __launch_bounds__(256) resident_expert_pairs_kq8(const MoeGroup* groups, const int32_t* selected,
                                                                 const uint32_t* q8_rows, const float* gate_up,
                                                                 float* product, size_t shared_cols,
                                                                 uint32_t num_tokens = 1u,
                                                                 const E2BatchMeta* e2_meta = nullptr) { SD_KERNEL_ACQUIRE;
    static_assert(routed == 12 || routed == 13);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr uint32_t lanes = 4, half = 4, blk_bytes = routed == 12 ? 144u : 176u, n_blocks = uint32_t(H / 256);
    static_assert(F % 32 == 0 && H % 256 == 0, "whole blocks of a route's rows; whole K-quant blocks of a row");
    constexpr uint32_t blocks_per_route = uint32_t(F / 32), routed_blocks = uint32_t(K) * blocks_per_route;
    const size_t token = blockIdx.y;
    if constexpr (HAS_META) {
        const uint32_t valid_tokens = min(num_tokens, e2_meta->total_steps);
        if (token >= valid_tokens) return;
    }
    const float* own = gate_up + token * (K + 1) * 2 * F;
    float* products = product + token * (K + 1) * F;
    if (shared_cols && blockIdx.x >= routed_blocks) {
        const size_t i = size_t(blockIdx.x - routed_blocks) * 256 + threadIdx.x;
        if (i < shared_cols) {
            const float gate = own[K * 2 * F + i];
            products[K * F + i] = gate * hc_sigmoid(gate) * own[K * 2 * F + F + i];
        }
        return;
    }
    const size_t route = blockIdx.x / blocks_per_route, block_in_route = blockIdx.x % blocks_per_route;
    const int32_t expert = selected[token * K + route];
    const Matrix& m_gate = groups[expert].weights[0];
    if (!m_gate.data) return;
    const Matrix& m_up = groups[expert].weights[1];
    const uint32_t* xq = q8_rows + token * expert_q8_row_words(H);
    const GemvQ8Input in{xq, reinterpret_cast<const float*>(xq + H / 4),
                         reinterpret_cast<const float*>(q8_rows + expert_q8_sums_words()) + token * (H / 32), 0};
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / lanes, sub = lane % lanes;
    const uint32_t row = uint32_t((block_in_route * 8 + wave) * half + group % half);
    const Matrix& m = group < half ? m_gate : m_up;
    const uint8_t* data = m.data + size_t(row) * m.row_bytes;
    float sum = 0.0f;
    for (uint32_t b = sub; b < n_blocks; b += lanes)
        sum += moe_kq8_block_dot<routed>(data + size_t(b) * blk_bytes, b, in);
    sum += __shfl_xor(sum, 2, 32);
    sum += __shfl_xor(sum, 1, 32);
    const float up = __shfl(sum, int((lane + half * lanes) % 32), 32);
    if (group < half && sub == 0) products[route * F + row] = sum * hc_sigmoid(sum) * up;
}

// RDNA4 INT8-activation MoE down of K-quant routed experts (Q5_K 13, Q6_K 14) and the Q8_0 or Q5_K shared expert:
// 8 waves, 2 lanes/row (16 rows/wave = 128 rows/block -> hidden / 128 = 16 blocks/route on Qwen4).
// - Routed Q6_K uses our low-VGPR 2-half `#pragma unroll 1` 128-bit reader (`<= 96` VGPRs, 0 B spill, full 64 waves/WGP).
// - Shared expert `down` (`route == K`, `token == 0` only): `token > 0` returns immediately; Q8_0 shared `down` evaluates
//   up to 8 tokens per weight load in 5 KiB LDS (1-read for V=1..8 with 0 extra launches and 0-ULP V=1 parity).
template<class M, int routed, bool HAS_META = false>
__global__ void __launch_bounds__(256) resident_expert_down_kq8(const MoeGroup* groups, const int32_t* selected,
                                                                size_t experts, const float* product, float* outputs,
                                                                uint32_t num_tokens = 1u,
                                                                const E2BatchMeta* e2_meta = nullptr) { SD_KERNEL_ACQUIRE;
    static_assert(routed == 13 || routed == 14);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr uint32_t lanes = 2u, blocks_per_route = uint32_t(H / 128), units = uint32_t(F / GemvQ8<routed>::elements);
    static_assert(H % 128 == 0 && F % 256 == 0, "whole blocks of a route's output rows; whole K-quant blocks of a row");
    const uint32_t valid_tokens = HAS_META ? min(num_tokens, e2_meta->total_steps) : num_tokens;
    const size_t token = blockIdx.y, route = blockIdx.x / blocks_per_route, block_in_route = blockIdx.x % blocks_per_route;
    if constexpr (HAS_META) {
        if (token >= valid_tokens) return;
    }
    if (route == K && token > 0) return;

    const size_t expert = route < K ? size_t(selected[token * K + route]) : experts;
    const Matrix& m = groups[expert].weights[2];
    if (!m.data) return;
    const uint32_t n_groups = uint32_t(m.cols / 32u);
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32, sub = lane & 1u;
    const size_t row = (block_in_route * 8u + wave) * 16u + (lane >> 1);
    const uint8_t* row_ptr = m.data + row * m.row_bytes;

    // 8 x (F/4 + 2*(F/32)) words = 5,120 B static LDS (zero occupancy impact on RDNA4 or CUDA; 1 weight read for V <= 8).
    constexpr int SH_TILE = 8;
    __shared__ __align__(16) uint32_t xq_lds[SH_TILE][F / 4];
    __shared__ __align__(16) float xd_lds[SH_TILE][F / 32];
    __shared__ __align__(16) float xs_lds[SH_TILE][F / 32];

    if (route < K) {
        constexpr bool need_xs = (routed == 13);
        if (threadIdx.x < n_groups) {
            gemv_q8_group(product + (token * (K + 1) + route) * F + size_t(threadIdx.x) * 32u,
                          xq_lds[0] + threadIdx.x * 8u, xd_lds[0] + threadIdx.x,
                          need_xs ? (xs_lds[0] + threadIdx.x) : nullptr);
        }
        __syncthreads();
        float sum = 0.0f;
        const GemvQ8Input in{xq_lds[0], xd_lds[0], xs_lds[0], 0};
        if constexpr (routed == 13) {
            constexpr uint32_t n_blocks = uint32_t(F / 256);
            #pragma unroll 1
            for (uint32_t b = sub; b < n_blocks; b += lanes)
                sum += moe_kq8_block_dot<13>(row_ptr + size_t(b) * 176u, b, in);
        } else {
#if defined(__HIPCC__)
            constexpr uint32_t n_blocks = uint32_t(F / 256);
            const uint32_t* xq_one[1] = {xq_lds[0]};
            const float* xd_one[1] = {xd_lds[0]};
            #pragma unroll 1
            for (uint32_t b_base = 0; b_base < n_blocks; b_base += 2u) {
                float h0[1] = {0.0f}, h1[1] = {0.0f};
                const uint32_t b = b_base + sub;
                if (b < n_blocks) {
                    moe_q6k_q8_block_multi_dot<1>(row_ptr + size_t(b) * 210u, b, xq_one, xd_one, 1u, h0, h1);
                }
                const float swapped = __shfl_xor(sub == 0u ? h1[0] : h0[0], 1, 32);
                sum = (sub == 0u) ? ((sum + h0[0]) + swapped) : ((sum + swapped) + h1[0]);
            }
#else
            #pragma unroll 1
            for (uint32_t u = sub; u < units; u += lanes) {
                float r[1];
                GemvQ8<14>::template dots<1>(row_ptr, u, in, r);
                sum += r[0];
            }
#endif
        }
        sum += __shfl_xor(sum, 1, 32);
        if (sub == 0u) outputs[(token * (K + 1) + route) * H + row] = sum;
        return;
    }

    // Shared expert `down` (`route == K`, `token == 0` only): Q8_0 1-read per 8-token tile with 0-ULP V=1 parity.
    const bool need_xs = (m.kind == 13);
    for (uint32_t v_base = 0u; v_base < valid_tokens; v_base += uint32_t(SH_TILE)) {
        const uint32_t nt = min(uint32_t(SH_TILE), valid_tokens - v_base);
        const uint32_t total_g = nt * n_groups;
        for (uint32_t idx = threadIdx.x; idx < total_g; idx += 256u) {
            const uint32_t vi = idx / n_groups;
            const uint32_t g = idx % n_groups;
            gemv_q8_group(product + (size_t(v_base + vi) * (K + 1) + K) * F + size_t(g) * 32u,
                          xq_lds[vi] + g * 8u, xd_lds[vi] + g,
                          need_xs ? (xs_lds[vi] + g) : nullptr);
        }
        __syncthreads();
        if (m.kind == 13) {
            // MTP layer only (Q5_K shared down): preserve exact 256-value block stride (`b = sub; b += lanes`,
            // lane 0 -> units 0..3, lane 1 -> units 4..7) matching HEAD and `moe_shared_down_wide_kq8` for 0-ULP parity.
            const uint32_t n_blocks = uint32_t(m.cols / 256u);
            #pragma unroll 1
            for (uint32_t vi = 0u; vi < nt; ++vi) {
                const GemvQ8Input in_v{xq_lds[vi], xd_lds[vi], xs_lds[vi], 0};
                float s = 0.0f;
                #pragma unroll 1
                for (uint32_t b = sub; b < n_blocks; b += lanes) {
                    const uint8_t* block = row_ptr + size_t(b) * 176u;
                    const uint4 header = *reinterpret_cast<const uint4*>(block);
                    const uint4 h0 = reinterpret_cast<const uint4*>(block + 16u)[0];
                    const uint4 h1 = reinterpret_cast<const uint4*>(block + 16u)[1];
                    #pragma unroll 1
                    for (uint32_t pair = 0u; pair < 4u; ++pair) {
                        const uint4* packed = reinterpret_cast<const uint4*>(block + 48u + 32u * pair);
                        const uint32_t unit = b * 4u + pair;
                        float r[1];
                        GemvQ8<13>::template dots<1>(GemvQ8<13>::Unit{header, packed[0], packed[1], h0, h1},
                                                     unit, GemvQ8<13>::Staged<0>{in_v, unit}, r);
                        s += r[0];
                    }
                }
                s += __shfl_xor(s, 1, 32);
                if (sub == 0u) outputs[(size_t(v_base + vi) * (K + 1) + K) * H + row] = s;
            }
        } else {
            float sum[SH_TILE] = {};
            #pragma unroll 1
            for (uint32_t u = sub; u < n_groups; u += lanes) {
                const uint8_t* blk = row_ptr + u * 34u;
                const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
                const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
                const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(blk + 18);
                #pragma unroll
                for (int vi = 0; vi < SH_TILE; ++vi) {
                    if (uint32_t(vi) < nt) {
                        const uint4* x4 = reinterpret_cast<const uint4*>(xq_lds[vi] + u * 8u);
                        const uint4 xa = x4[0], xb = x4[1];
                        int t = 0;
                        t = gemv_dot_s8s8(q0[0], xa.x, t); t = gemv_dot_s8s8(q0[1], xa.y, t);
                        t = gemv_dot_s8s8(q0[2], xa.z, t); t = gemv_dot_s8s8(q0[3], xa.w, t);
                        t = gemv_dot_s8s8(q1[0], xb.x, t); t = gemv_dot_s8s8(q1[1], xb.y, t);
                        t = gemv_dot_s8s8(q1[2], xb.z, t); t = gemv_dot_s8s8(q1[3], xb.w, t);
                        sum[vi] = fmaf(d * xd_lds[vi][u], float(t), sum[vi]);
                    }
                }
            }
            #pragma unroll
            for (int vi = 0; vi < SH_TILE; ++vi) {
                float s = sum[vi];
                s += __shfl_xor(s, 1, 32);
                if (uint32_t(vi) < nt && sub == 0u) {
                    outputs[(size_t(v_base + uint32_t(vi)) * (K + 1) + K) * H + row] = s;
                }
            }
        }
        if (v_base + uint32_t(SH_TILE) < valid_tokens) __syncthreads();
    }
}

#if defined(__HIPCC__)
// Deterministic parallel 512-bit worklist builder for Qwen4 decode/E2 verification (`V = 2..=64`).
// Uses LDS 512-bit bitmasks (`atomicOr` in <=2 iterations) + mandatory `held` check + 8-wave
// parallel Exclusive Prefix Sum + `__ffs` ascending scatter (0 B spill, 0-ULP deterministic order).
template<class M>
__global__ void __launch_bounds__(256) moe_build_decode_worklist_kernel(
    const MoeGroup* __restrict__ groups, const int32_t* __restrict__ selected,
    const E2BatchMeta* __restrict__ e2_meta, uint32_t batch_tokens,
    MoeDecodeWorklist* __restrict__ wl) {
    SD_KERNEL_ACQUIRE;
    static_assert(M::experts == 256 && M::top_k == 8, "Qwen4 256-expert top-8 worklist");
    constexpr uint32_t K = uint32_t(M::top_k);
    const uint32_t valid = e2_meta ? min(batch_tokens, e2_meta->total_steps) : batch_tokens;
    const uint32_t total_routes = valid * K;
    const uint32_t n_words = (total_routes + 31u) >> 5;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_masks[16][256];
    __shared__ uint16_t s_packed[512];
    __shared__ uint32_t s_wave_u[8];
    __shared__ uint32_t s_wave_r[8];
    __shared__ uint32_t s_wave_u_off[8];
    __shared__ uint32_t s_wave_r_off[8];
    __shared__ uint32_t s_total_held;

    for (uint32_t w = 0u; w < n_words; ++w) {
        s_masks[w][tid] = 0u;
    }
    __syncthreads();

    for (uint32_t i = tid; i < total_routes; i += 256u) {
        const uint32_t e = uint32_t(selected[i]);
        if (e < 256u) {
            atomicOr(&s_masks[i >> 5][e], 1u << (i & 31u));
        }
    }
    __syncthreads();

    // Mandatory `held` filter matching `resident_moe.hpp` plan creation (guarantees unique_count <= held_count).
    const bool held = groups[tid].weights[0].data != nullptr;
    uint32_t cnt = 0u;
    if (held) {
        for (uint32_t w = 0u; w < n_words; ++w) {
            cnt += uint32_t(__popc(s_masks[w][tid]));
        }
    }

    // 8-wave parallel inclusive prefix sum for active experts (`u_scan`) and held routes (`r_scan`).
    const uint32_t u_val = cnt > 0u ? 1u : 0u;
    uint32_t u_scan = u_val;
    uint32_t r_scan = cnt;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t u_up = __shfl_up(u_scan, off, 32);
        const uint32_t r_up = __shfl_up(r_scan, off, 32);
        if (lane >= off) {
            u_scan += u_up;
            r_scan += r_up;
        }
    }
    if (lane == 31u) {
        s_wave_u[wave] = u_scan;
        s_wave_r[wave] = r_scan;
    }
    __syncthreads();

    if (wave == 0u && lane < 8u) {
        const uint32_t wu = s_wave_u[lane];
        const uint32_t wr = s_wave_r[lane];
        uint32_t wu_s = wu;
        uint32_t wr_s = wr;
        #pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t wu_up = __shfl_up(wu_s, off, 32);
            const uint32_t wr_up = __shfl_up(wr_s, off, 32);
            if (lane >= off) {
                wu_s += wu_up;
                wr_s += wr_up;
            }
        }
        s_wave_u_off[lane] = wu_s - wu;
        s_wave_r_off[lane] = wr_s - wr;
        if (lane == 7u) {
            wl->expert_offsets[wu_s] = uint16_t(wr_s);
            wl->unique_count = wu_s;
            wl->total_held_routes = wr_s;
            wl->valid_steps = valid;
            s_total_held = wr_s;
        }
    }
    __syncthreads();

    if (cnt > 0u) {
        const uint32_t u_off = s_wave_u_off[wave] + (u_scan - u_val);
        const uint32_t r_off = s_wave_r_off[wave] + (r_scan - cnt);
        wl->active_experts[u_off] = uint16_t(tid);
        wl->expert_offsets[u_off] = uint16_t(r_off);
        uint32_t pos = r_off;
        for (uint32_t w = 0u; w < n_words; ++w) {
            uint32_t m = s_masks[w][tid];
            while (m) {
                const uint32_t bit = uint32_t(__ffs(int(m)) - 1);
                m &= (m - 1u);
                const uint32_t i = (w << 5) | bit;
                s_packed[pos++] = uint16_t(((i / K) << 4) | (i % K));
            }
        }
    }
    __syncthreads();

    const uint32_t held_routes = s_total_held;
    for (uint32_t i = tid; i < held_routes; i += 256u) {
        wl->packed_routes[i] = s_packed[i];
    }
}

// Expert-grouped Gate+Up+SiLU for K-quant routed experts (`V = 2..=64`, static fixed-graph grid).
// Evaluates up to `R_TILE = 4` routes sharing an active expert in a single weight load with 0-ULP V=1 parity.
template<class M, int routed>
__global__ void __launch_bounds__(256) moe_grouped_pairs_kq8(
    const MoeGroup* __restrict__ groups, const MoeDecodeWorklist* __restrict__ wl,
    const uint32_t* __restrict__ q8_rows, float* __restrict__ product) {
    SD_KERNEL_ACQUIRE;
    static_assert(routed == 12 || routed == 13);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr uint32_t lanes = 4u, half = 4u, blk_bytes = routed == 12 ? 144u : 176u, n_blocks = uint32_t(H / 256);
    constexpr int R_TILE = 4;

    const uint32_t u_idx = blockIdx.y;
    if (u_idx >= wl->unique_count) return;

    const uint32_t expert = wl->active_experts[u_idx];
    const Matrix& m_gate = groups[expert].weights[0];
    if (!m_gate.data) return;
    const Matrix& m_up = groups[expert].weights[1];

    const uint32_t beg = wl->expert_offsets[u_idx];
    const uint32_t end = wl->expert_offsets[u_idx + 1u];
    const unsigned wave = threadIdx.x / 32u, lane = threadIdx.x % 32u, group = lane / lanes, sub = lane % lanes;
    const uint32_t row = uint32_t((blockIdx.x * 8u + wave) * half + group % half);
    const Matrix& m = group < half ? m_gate : m_up;
    const uint8_t* data = m.data + size_t(row) * m.row_bytes;
    const float* xs_all = reinterpret_cast<const float*>(q8_rows + expert_q8_sums_words());

    for (uint32_t base = beg; base < end; base += uint32_t(R_TILE)) {
        const uint32_t n_chunk = min(uint32_t(R_TILE), end - base);
        uint32_t toks[R_TILE] = {};
        uint32_t rts[R_TILE] = {};
        const uint32_t* xq_ptrs[R_TILE] = {};
        const float* xd_ptrs[R_TILE] = {};
        const float* xs_ptrs[R_TILE] = {};
        #pragma unroll
        for (int ri = 0; ri < R_TILE; ++ri) {
            if (uint32_t(ri) < n_chunk) {
                const uint16_t pr = wl->packed_routes[base + uint32_t(ri)];
                const uint32_t tok = uint32_t(pr >> 4);
                toks[ri] = tok;
                rts[ri] = uint32_t(pr & 15u);
                const uint32_t* xq = q8_rows + size_t(tok) * expert_q8_row_words(H);
                xq_ptrs[ri] = xq;
                xd_ptrs[ri] = reinterpret_cast<const float*>(xq + H / 4);
                xs_ptrs[ri] = xs_all + size_t(tok) * (H / 32);
            }
        }
        float sum[R_TILE] = {};
        #pragma unroll 1
        for (uint32_t b = sub; b < n_blocks; b += lanes) {
            moe_kq8_block_multi_dot<routed, R_TILE>(
                data + size_t(b) * blk_bytes, b, xq_ptrs, xd_ptrs, xs_ptrs, n_chunk, sum);
        }
        #pragma unroll
        for (int ri = 0; ri < R_TILE; ++ri) {
            if (uint32_t(ri) < n_chunk) {
                float s = sum[ri];
                s += __shfl_xor(s, 2, 32);
                s += __shfl_xor(s, 1, 32);
                const float up = __shfl(s, int((lane + half * lanes) % 32), 32);
                if (group < half && sub == 0u) {
                    product[(size_t(toks[ri]) * (K + 1) + rts[ri]) * F + row] = s * hc_sigmoid(s) * up;
                }
            }
        }
    }
}

// Quantize held `(K + 1)` intermediate `product` rows per valid token ONCE into `d.q8_stage` (160 words/route).
template<class M>
__global__ void __launch_bounds__(256) moe_quantize_products_q8_kernel(
    const MoeGroup* __restrict__ groups, const int32_t* __restrict__ selected,
    const float* __restrict__ product, const MoeDecodeWorklist* __restrict__ wl,
    uint32_t* __restrict__ stage_q8) {
    SD_KERNEL_ACQUIRE;
    constexpr size_t K = M::top_k, F = M::ffn;
    constexpr uint32_t groups_per_route = uint32_t(F / 32);
    constexpr uint32_t total_groups = uint32_t(K + 1) * groups_per_route;
    constexpr size_t route_words = F / 4 + 2 * (F / 32);
    const uint32_t token = blockIdx.x;
    if (token >= wl->valid_steps || threadIdx.x >= total_groups) return;
    const uint32_t route = threadIdx.x / groups_per_route;
    const size_t expert = route < K ? size_t(selected[size_t(token) * K + route]) : M::experts;
    if (!groups[expert].weights[2].data) return;
    const uint32_t grp = threadIdx.x % groups_per_route;
    const size_t idx = size_t(token) * (K + 1) + route;
    uint32_t* base = stage_q8 + idx * route_words;
    float* xd = reinterpret_cast<float*>(base + F / 4);
    float* xs = xd + (F / 32);
    gemv_q8_group(product + idx * F + size_t(grp) * 32u, base + grp * 8u, xd + grp, xs + grp);
}

// Full-CU 2D-tiled 64-WG (`<<<dim3(H/32, v_tiles), 64>>>`) Shared Expert `down` (`T_TILE = 8`,
// 2 waves/WG x 16 rows/wave, 2 lanes/row, higher wave occupancy across v_tiles, 0 B spill, 0-ULP V=1 parity).
template<class M>
__global__ void __launch_bounds__(64) moe_shared_down_wide_kq8(
    const MoeGroup* __restrict__ groups, const MoeDecodeWorklist* __restrict__ wl,
    const uint32_t* __restrict__ stage_q8, float* __restrict__ outputs) {
    SD_KERNEL_ACQUIRE;
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr size_t route_words = F / 4 + 2 * (F / 32);
    constexpr int T_TILE = 8;
    const Matrix& m = groups[M::experts].weights[2];
    if (!m.data) return;
    const uint32_t valid = wl->valid_steps;
    const uint32_t t0 = blockIdx.y * uint32_t(T_TILE);
    if (t0 >= valid) return;

    const unsigned wave = threadIdx.x / 32u, lane = threadIdx.x % 32u, sub = lane & 1u;
    const size_t row = (size_t(blockIdx.x) * 2u + wave) * 16u + (lane >> 1);
    const uint8_t* row_ptr = m.data + row * m.row_bytes;
    const uint32_t n_groups = uint32_t(m.cols / 32u);

    const uint32_t nt = min(uint32_t(T_TILE), valid - t0);
    float sum[T_TILE] = {};
    if (m.kind == 13) {
        const uint32_t n_blocks = uint32_t(m.cols / 256u);
        #pragma unroll 1
        for (uint32_t b = sub; b < n_blocks; b += 2u) {
            const uint8_t* block = row_ptr + size_t(b) * 176u;
            const uint4 header = *reinterpret_cast<const uint4*>(block);
            const uint4 h0 = reinterpret_cast<const uint4*>(block + 16u)[0];
            const uint4 h1 = reinterpret_cast<const uint4*>(block + 16u)[1];
            #pragma unroll
            for (uint32_t pair = 0; pair < 4u; ++pair) {
                const uint4* packed = reinterpret_cast<const uint4*>(block + 48u + 32u * pair);
                const uint4 p0 = packed[0], p1 = packed[1];
                const uint32_t unit = b * 4u + pair;
                #pragma unroll
                for (int ti = 0; ti < T_TILE; ++ti) {
                    if (uint32_t(ti) < nt) {
                        const uint32_t* sb = stage_q8 + (size_t(t0 + uint32_t(ti)) * (K + 1) + K) * route_words;
                        const GemvQ8Input in{sb, reinterpret_cast<const float*>(sb + F / 4),
                                             reinterpret_cast<const float*>(sb + F / 4 + F / 32), 0};
                        float r[1];
                        GemvQ8<13>::template dots<1>(GemvQ8<13>::Unit{header, p0, p1, h0, h1}, unit, GemvQ8<13>::Staged<0>{in, unit}, r);
                        sum[ti] += r[0];
                    }
                }
            }
        }
    } else {
        #pragma unroll 1
        for (uint32_t u = sub; u < n_groups; u += 2u) {
            const uint8_t* blk = row_ptr + u * 34u;
            const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
            const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
            const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(blk + 18);
            #pragma unroll
            for (int ti = 0; ti < T_TILE; ++ti) {
                if (uint32_t(ti) < nt) {
                    const uint32_t* sb = stage_q8 + (size_t(t0 + uint32_t(ti)) * (K + 1) + K) * route_words;
                    const float* xd = reinterpret_cast<const float*>(sb + F / 4);
                    const uint4* x4 = reinterpret_cast<const uint4*>(sb + u * 8u);
                    const uint4 xa = x4[0], xb = x4[1];
                    int t = 0;
                    t = gemv_dot_s8s8(q0[0], xa.x, t); t = gemv_dot_s8s8(q0[1], xa.y, t);
                    t = gemv_dot_s8s8(q0[2], xa.z, t); t = gemv_dot_s8s8(q0[3], xa.w, t);
                    t = gemv_dot_s8s8(q1[0], xb.x, t); t = gemv_dot_s8s8(q1[1], xb.y, t);
                    t = gemv_dot_s8s8(q1[2], xb.z, t); t = gemv_dot_s8s8(q1[3], xb.w, t);
                    sum[ti] = fmaf(d * xd[u], float(t), sum[ti]);
                }
            }
        }
    }
    #pragma unroll
    for (int ti = 0; ti < T_TILE; ++ti) {
        if (uint32_t(ti) < nt) {
            float s = sum[ti];
            s += __shfl_xor(s, 1, 32);
            if (sub == 0u) outputs[(size_t(t0 + uint32_t(ti)) * (K + 1) + K) * H + row] = s;
        }
    }
}

// Expert-grouped Routed `down` for K-quant experts (`Q5_K` 13, `Q6_K` 14) with 0 B LDS and 0-ULP V=1 parity.
template<class M, int routed>
__global__ void __launch_bounds__(256) moe_grouped_down_kq8(
    const MoeGroup* __restrict__ groups, const MoeDecodeWorklist* __restrict__ wl,
    const uint32_t* __restrict__ stage_q8, float* __restrict__ outputs) {
    SD_KERNEL_ACQUIRE;
    static_assert(routed == 13 || routed == 14);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr size_t route_words = F / 4 + 2 * (F / 32);
    constexpr uint32_t n_blocks = uint32_t(F / 256);
    constexpr int R_TILE = 4;

    const uint32_t u_idx = blockIdx.y;
    if (u_idx >= wl->unique_count) return;
    const uint32_t expert = wl->active_experts[u_idx];
    const Matrix& m = groups[expert].weights[2];
    if (!m.data) return;

    const uint32_t beg = wl->expert_offsets[u_idx];
    const uint32_t end = wl->expert_offsets[u_idx + 1u];
    const unsigned wave = threadIdx.x / 32u, lane = threadIdx.x % 32u, sub = lane & 1u;
    const size_t row = (size_t(blockIdx.x) * 8u + wave) * 16u + (lane >> 1);
    const uint8_t* row_ptr = m.data + row * m.row_bytes;

    for (uint32_t base = beg; base < end; base += uint32_t(R_TILE)) {
        const uint32_t n_chunk = min(uint32_t(R_TILE), end - base);
        size_t route_idx[R_TILE] = {};
        const uint32_t* xq_ptrs[R_TILE] = {};
        const float* xd_ptrs[R_TILE] = {};
        const float* xs_ptrs[R_TILE] = {};
        #pragma unroll
        for (int ri = 0; ri < R_TILE; ++ri) {
            if (uint32_t(ri) < n_chunk) {
                const uint16_t pr = wl->packed_routes[base + uint32_t(ri)];
                const size_t idx = size_t(pr >> 4) * (K + 1) + size_t(pr & 15u);
                route_idx[ri] = idx;
                const uint32_t* sb = stage_q8 + idx * route_words;
                xq_ptrs[ri] = sb;
                xd_ptrs[ri] = reinterpret_cast<const float*>(sb + F / 4);
                xs_ptrs[ri] = reinterpret_cast<const float*>(sb + F / 4 + F / 32);
            }
        }
        float sum[R_TILE] = {};
        if constexpr (routed == 13) {
            #pragma unroll 1
            for (uint32_t b = sub; b < n_blocks; b += 2u) {
                moe_kq8_block_multi_dot<13, R_TILE>(
                    row_ptr + size_t(b) * 176u, b, xq_ptrs, xd_ptrs, xs_ptrs, n_chunk, sum);
            }
        } else {
            #pragma unroll 1
            for (uint32_t b_base = 0; b_base < n_blocks; b_base += 2u) {
                float h0[R_TILE] = {}, h1[R_TILE] = {};
                const uint32_t b = b_base + sub;
                if (b < n_blocks) {
                    moe_q6k_q8_block_multi_dot<R_TILE>(
                        row_ptr + size_t(b) * 210u, b, xq_ptrs, xd_ptrs, n_chunk, h0, h1);
                }
                #pragma unroll
                for (int ri = 0; ri < R_TILE; ++ri) {
                    if (uint32_t(ri) < n_chunk) {
                        const float swapped = __shfl_xor(sub == 0u ? h1[ri] : h0[ri], 1, 32);
                        sum[ri] = (sub == 0u) ? ((sum[ri] + h0[ri]) + swapped) : ((sum[ri] + swapped) + h1[ri]);
                    }
                }
            }
        }
        #pragma unroll
        for (int ri = 0; ri < R_TILE; ++ri) {
            if (uint32_t(ri) < n_chunk) {
                float s = sum[ri];
                s += __shfl_xor(s, 1, 32);
                if (sub == 0u) outputs[route_idx[ri] * H + row] = s;
            }
        }
    }
}
#endif

#if defined(__HIPCC__)
// RDNA4 Marlin-K16 (layout == 3) gate+up+SiLU for V=1..16: 8 waves = 4 gate (waves 0..3) + 4 up (waves 4..7)
// covering 64 output rows/block (F / 64 blocks/route), 100% 16B coalesced loads, Tier 0 0-ULP vs moe_grouped_pairs_kq8_k16.
template<class M, int routed, bool HAS_META = false>
__global__ void __launch_bounds__(256) resident_expert_pairs_kq8_k16(const MoeGroup* groups, const int32_t* selected,
                                                                     const uint32_t* q8_rows, const float* gate_up,
                                                                     float* product, size_t shared_cols,
                                                                     uint32_t num_tokens = 1u,
                                                                     const E2BatchMeta* e2_meta = nullptr) { SD_KERNEL_ACQUIRE;
    static_assert(routed == 12 || routed == 13);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr uint32_t units = uint32_t(H / 256);
    static_assert(F % 64 == 0 && H % 256 == 0);
    constexpr uint32_t blocks_per_route = uint32_t(F / 64), routed_blocks = uint32_t(K) * blocks_per_route;
    const size_t token = blockIdx.y;
    if constexpr (HAS_META) {
        const uint32_t valid_tokens = min(num_tokens, e2_meta->total_steps);
        if (token >= valid_tokens) return;
    }
    const float* own = gate_up + token * (K + 1) * 2 * F;
    float* products = product + token * (K + 1) * F;
    if (shared_cols && blockIdx.x >= routed_blocks) {
        const size_t i = size_t(blockIdx.x - routed_blocks) * 256u + threadIdx.x;
        if (i < shared_cols) {
            const float gate = own[K * 2 * F + i];
            products[K * F + i] = gate * hc_sigmoid(gate) * own[K * 2 * F + F + i];
        }
        return;
    }
    const size_t route = blockIdx.x / blocks_per_route, block_in_route = blockIdx.x % blocks_per_route;
    const int32_t expert = selected[token * K + route];
    const Matrix& m_gate = groups[expert].weights[0];
    if (!m_gate.data) return;
    const Matrix& m_up = groups[expert].weights[1];

    const unsigned wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u, half = lane >> 4;
    const bool is_up = wave >= 4u;
    const uint32_t local_w = wave & 3u;
    const size_t tile = block_in_route * 4u + size_t(local_w);
    const Matrix& m = is_up ? m_up : m_gate;

    const uint32_t* xq = q8_rows + token * expert_q8_row_words(H);
    const uint32_t* xq_ptrs[1] = {xq};
    const float* xd_ptrs[1] = {reinterpret_cast<const float*>(xq + H / 4)};
    const float* xs_ptrs[1] = {reinterpret_cast<const float*>(q8_rows + expert_q8_sums_words()) + token * (H / 32)};

    float acc[1] = {0.0f};
    constexpr size_t ub = kquant_k16_unit_bytes(routed);
    const uint8_t* tile_base = m.data + tile * size_t(units) * ub;
    #pragma unroll 1
    for (uint32_t u = 0u; u < units; ++u) {
        moe_k16_q4k_q5k_tile_multi_dot<routed, 1>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, 1u, acc);
    }

    __shared__ float s_up[64];
    if (is_up && half == 0u) s_up[local_w * 16u + r] = acc[0];
    __syncthreads();
    if (!is_up && half == 0u) {
        const float g = acc[0];
        const float up = s_up[local_w * 16u + r];
        products[route * F + tile * 16u + size_t(r)] = g * hc_sigmoid(g) * up;
    }
}

// RDNA4 Marlin-K16 (layout == 3) routed down + native shared down for V=1..16 (128 output rows/block, H/128 blocks/route).
template<class M, int routed, bool HAS_META = false>
__global__ void __launch_bounds__(256) resident_expert_down_kq8_k16(const MoeGroup* groups, const int32_t* selected,
                                                                    size_t experts, const float* product, float* outputs,
                                                                    uint32_t num_tokens = 1u,
                                                                    const E2BatchMeta* e2_meta = nullptr) { SD_KERNEL_ACQUIRE;
    static_assert(routed == 13 || routed == 14);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr uint32_t blocks_per_route = uint32_t(H / 128), units = uint32_t(F / 256);
    static_assert(H % 128 == 0 && F % 256 == 0);
    const uint32_t valid_tokens = HAS_META ? min(num_tokens, e2_meta->total_steps) : num_tokens;
    const size_t token = blockIdx.y, route = blockIdx.x / blocks_per_route, block_in_route = blockIdx.x % blocks_per_route;
    if constexpr (HAS_META) {
        if (token >= valid_tokens) return;
    }
    if (route == K && token > 0) return;

    const size_t expert = route < K ? size_t(selected[token * K + route]) : experts;
    const Matrix& m = groups[expert].weights[2];
    if (!m.data) return;
    const uint32_t n_groups = uint32_t(m.cols / 32u);
    const unsigned wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;

    constexpr int SH_TILE = 8;
    __shared__ __align__(16) uint32_t xq_lds[SH_TILE][F / 4];
    __shared__ __align__(16) float xd_lds[SH_TILE][F / 32];
    __shared__ __align__(16) float xs_lds[SH_TILE][F / 32];

    if (route < K) {
        constexpr bool need_xs = (routed == 13);
        if (threadIdx.x < n_groups) {
            gemv_q8_group(product + (token * (K + 1) + route) * F + size_t(threadIdx.x) * 32u,
                          xq_lds[0] + threadIdx.x * 8u, xd_lds[0] + threadIdx.x,
                          need_xs ? (xs_lds[0] + threadIdx.x) : nullptr);
        }
        __syncthreads();
        const unsigned r = lane & 15u, half = lane >> 4;
        const size_t tile = block_in_route * 8u + size_t(wave);
        const uint32_t* xq_one[1] = {xq_lds[0]};
        const float* xd_one[1] = {xd_lds[0]};
        const float* xs_one[1] = {xs_lds[0]};
        float acc[1] = {0.0f};
        constexpr size_t ub = kquant_k16_unit_bytes(routed);
        const uint8_t* tile_base = m.data + tile * size_t(units) * ub;
        #pragma unroll 1
        for (uint32_t u = 0u; u < units; ++u) {
            if constexpr (routed == 13)
                moe_k16_q4k_q5k_tile_multi_dot<13, 1>(tile_base + size_t(u) * ub, u, xq_one, xd_one, xs_one, 1u, acc);
            else
                moe_k16_q6k_tile_multi_dot<1>(tile_base + size_t(u) * ub, u, xq_one, xd_one, 1u, acc);
        }
        if (half == 0u) outputs[(token * (K + 1) + route) * H + tile * 16u + size_t(r)] = acc[0];
        return;
    }

    // Native shared expert down (Q8_0 or Q5_K), identical to resident_expert_down_kq8.
    const unsigned sub = lane & 1u;
    const size_t row = (block_in_route * 8u + wave) * 16u + (lane >> 1);
    const uint8_t* row_ptr = m.data + row * m.row_bytes;
    const bool need_xs = (m.kind == 13);
    for (uint32_t v_base = 0u; v_base < valid_tokens; v_base += uint32_t(SH_TILE)) {
        const uint32_t nt = min(uint32_t(SH_TILE), valid_tokens - v_base);
        const uint32_t total_g = nt * n_groups;
        for (uint32_t idx = threadIdx.x; idx < total_g; idx += 256u) {
            const uint32_t vi = idx / n_groups, g = idx % n_groups;
            gemv_q8_group(product + (size_t(v_base + vi) * (K + 1) + K) * F + size_t(g) * 32u,
                          xq_lds[vi] + g * 8u, xd_lds[vi] + g,
                          need_xs ? (xs_lds[vi] + g) : nullptr);
        }
        __syncthreads();
        if (m.kind == 13) {
            const uint32_t n_blocks = uint32_t(m.cols / 256u);
            #pragma unroll 1
            for (uint32_t vi = 0u; vi < nt; ++vi) {
                const GemvQ8Input in_v{xq_lds[vi], xd_lds[vi], xs_lds[vi], 0};
                float s = 0.0f;
                #pragma unroll 1
                for (uint32_t b = sub; b < n_blocks; b += 2u) {
                    const uint8_t* block = row_ptr + size_t(b) * 176u;
                    const uint4 header = *reinterpret_cast<const uint4*>(block);
                    const uint4 h0 = reinterpret_cast<const uint4*>(block + 16u)[0];
                    const uint4 h1 = reinterpret_cast<const uint4*>(block + 16u)[1];
                    #pragma unroll 1
                    for (uint32_t pair = 0u; pair < 4u; ++pair) {
                        const uint4* packed = reinterpret_cast<const uint4*>(block + 48u + 32u * pair);
                        const uint32_t unit = b * 4u + pair;
                        float r_out[1];
                        GemvQ8<13>::template dots<1>(GemvQ8<13>::Unit{header, packed[0], packed[1], h0, h1},
                                                     unit, GemvQ8<13>::Staged<0>{in_v, unit}, r_out);
                        s += r_out[0];
                    }
                }
                s += __shfl_xor(s, 1, 32);
                if (sub == 0u) outputs[(size_t(v_base + vi) * (K + 1) + K) * H + row] = s;
            }
        } else {
            float sum[SH_TILE] = {};
            #pragma unroll 1
            for (uint32_t u = sub; u < n_groups; u += 2u) {
                const uint8_t* blk = row_ptr + u * 34u;
                const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
                const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
                const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(blk + 18);
                #pragma unroll
                for (int vi = 0; vi < SH_TILE; ++vi) {
                    if (uint32_t(vi) < nt) {
                        const uint4* x4 = reinterpret_cast<const uint4*>(xq_lds[vi] + u * 8u);
                        const uint4 xa = x4[0], xb = x4[1];
                        int t = 0;
                        t = gemv_dot_s8s8(q0[0], xa.x, t); t = gemv_dot_s8s8(q0[1], xa.y, t);
                        t = gemv_dot_s8s8(q0[2], xa.z, t); t = gemv_dot_s8s8(q0[3], xa.w, t);
                        t = gemv_dot_s8s8(q1[0], xb.x, t); t = gemv_dot_s8s8(q1[1], xb.y, t);
                        t = gemv_dot_s8s8(q1[2], xb.z, t); t = gemv_dot_s8s8(q1[3], xb.w, t);
                        sum[vi] = fmaf(d * xd_lds[vi][u], float(t), sum[vi]);
                    }
                }
            }
            #pragma unroll
            for (int vi = 0; vi < SH_TILE; ++vi) {
                float s = sum[vi];
                s += __shfl_xor(s, 1, 32);
                if (uint32_t(vi) < nt && sub == 0u) outputs[(size_t(v_base + uint32_t(vi)) * (K + 1) + K) * H + row] = s;
            }
        }
        if (v_base + uint32_t(SH_TILE) < valid_tokens) __syncthreads();
    }
}

// Expert-grouped Marlin-K16 Gate+Up+SiLU for V=2..64 (Tier 0 0-ULP vs resident_expert_pairs_kq8_k16).
template<class M, int routed>
__global__ void __launch_bounds__(256) moe_grouped_pairs_kq8_k16(
    const MoeGroup* __restrict__ groups, const MoeDecodeWorklist* __restrict__ wl,
    const uint32_t* __restrict__ q8_rows, float* __restrict__ product) {
    SD_KERNEL_ACQUIRE;
    static_assert(routed == 12 || routed == 13);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr uint32_t units = uint32_t(H / 256);
    constexpr int R_TILE = 4;
    static_assert(F % 64 == 0 && H % 256 == 0);

    const uint32_t u_idx = blockIdx.y;
    if (u_idx >= wl->unique_count) return;
    const uint32_t expert = wl->active_experts[u_idx];
    const Matrix& m_gate = groups[expert].weights[0];
    if (!m_gate.data) return;
    const Matrix& m_up = groups[expert].weights[1];

    const uint32_t beg = wl->expert_offsets[u_idx];
    const uint32_t end = wl->expert_offsets[u_idx + 1u];
    const unsigned wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u, half = lane >> 4;
    const bool is_up = wave >= 4u;
    const uint32_t local_w = wave & 3u;
    const size_t tile = size_t(blockIdx.x) * 4u + size_t(local_w);
    const Matrix& m = is_up ? m_up : m_gate;
    constexpr size_t ub = kquant_k16_unit_bytes(routed);
    const uint8_t* tile_base = m.data + tile * size_t(units) * ub;
    const float* xs_all = reinterpret_cast<const float*>(q8_rows + expert_q8_sums_words());

    __shared__ float s_up[R_TILE][64];
    for (uint32_t base = beg; base < end; base += uint32_t(R_TILE)) {
        const uint32_t n_chunk = min(uint32_t(R_TILE), end - base);
        uint32_t toks[R_TILE] = {}, rts[R_TILE] = {};
        const uint32_t* xq_ptrs[R_TILE] = {};
        const float* xd_ptrs[R_TILE] = {};
        const float* xs_ptrs[R_TILE] = {};
        #pragma unroll
        for (int ri = 0; ri < R_TILE; ++ri) {
            if (uint32_t(ri) < n_chunk) {
                const uint16_t pr = wl->packed_routes[base + uint32_t(ri)];
                const uint32_t tok = uint32_t(pr >> 4);
                toks[ri] = tok; rts[ri] = uint32_t(pr & 15u);
                const uint32_t* xq = q8_rows + size_t(tok) * expert_q8_row_words(H);
                xq_ptrs[ri] = xq;
                xd_ptrs[ri] = reinterpret_cast<const float*>(xq + H / 4);
                xs_ptrs[ri] = xs_all + size_t(tok) * (H / 32);
            }
        }
        float acc[R_TILE] = {};
        #pragma unroll 1
        for (uint32_t u = 0u; u < units; ++u) {
            moe_k16_q4k_q5k_tile_multi_dot<routed, R_TILE>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, n_chunk, acc);
        }
        if (is_up && half == 0u) {
            #pragma unroll
            for (int ri = 0; ri < R_TILE; ++ri)
                if (uint32_t(ri) < n_chunk) s_up[ri][local_w * 16u + r] = acc[ri];
        }
        __syncthreads();
        if (!is_up && half == 0u) {
            #pragma unroll
            for (int ri = 0; ri < R_TILE; ++ri) {
                if (uint32_t(ri) < n_chunk) {
                    const float g = acc[ri];
                    const float up = s_up[ri][local_w * 16u + r];
                    product[(size_t(toks[ri]) * (K + 1) + rts[ri]) * F + tile * 16u + size_t(r)] = g * hc_sigmoid(g) * up;
                }
            }
        }
        if (base + uint32_t(R_TILE) < end) __syncthreads();
    }
}

// Expert-grouped Marlin-K16 Routed Down for V=2..64 (Tier 0 0-ULP vs resident_expert_down_kq8_k16).
template<class M, int routed>
__global__ void __launch_bounds__(256) moe_grouped_down_kq8_k16(
    const MoeGroup* __restrict__ groups, const MoeDecodeWorklist* __restrict__ wl,
    const uint32_t* __restrict__ stage_q8, float* __restrict__ outputs) {
    SD_KERNEL_ACQUIRE;
    static_assert(routed == 13 || routed == 14);
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    constexpr size_t route_words = F / 4 + 2 * (F / 32);
    constexpr uint32_t units = uint32_t(F / 256);
    constexpr int R_TILE = 4;
    static_assert(H % 128 == 0 && F % 256 == 0);

    const uint32_t u_idx = blockIdx.y;
    if (u_idx >= wl->unique_count) return;
    const uint32_t expert = wl->active_experts[u_idx];
    const Matrix& m = groups[expert].weights[2];
    if (!m.data) return;

    const uint32_t beg = wl->expert_offsets[u_idx];
    const uint32_t end = wl->expert_offsets[u_idx + 1u];
    const unsigned wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u, half = lane >> 4;
    const size_t tile = size_t(blockIdx.x) * 8u + size_t(wave);
    constexpr size_t ub = kquant_k16_unit_bytes(routed);
    const uint8_t* tile_base = m.data + tile * size_t(units) * ub;

    for (uint32_t base = beg; base < end; base += uint32_t(R_TILE)) {
        const uint32_t n_chunk = min(uint32_t(R_TILE), end - base);
        size_t route_idx[R_TILE] = {};
        const uint32_t* xq_ptrs[R_TILE] = {};
        const float* xd_ptrs[R_TILE] = {};
        const float* xs_ptrs[R_TILE] = {};
        #pragma unroll
        for (int ri = 0; ri < R_TILE; ++ri) {
            if (uint32_t(ri) < n_chunk) {
                const uint16_t pr = wl->packed_routes[base + uint32_t(ri)];
                const size_t idx = size_t(pr >> 4) * (K + 1) + size_t(pr & 15u);
                route_idx[ri] = idx;
                const uint32_t* sb = stage_q8 + idx * route_words;
                xq_ptrs[ri] = sb;
                xd_ptrs[ri] = reinterpret_cast<const float*>(sb + F / 4);
                xs_ptrs[ri] = reinterpret_cast<const float*>(sb + F / 4 + F / 32);
            }
        }
        float acc[R_TILE] = {};
        #pragma unroll 1
        for (uint32_t u = 0u; u < units; ++u) {
            if constexpr (routed == 13)
                moe_k16_q4k_q5k_tile_multi_dot<13, R_TILE>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, xs_ptrs, n_chunk, acc);
            else
                moe_k16_q6k_tile_multi_dot<R_TILE>(tile_base + size_t(u) * ub, u, xq_ptrs, xd_ptrs, n_chunk, acc);
        }
        if (half == 0u) {
            #pragma unroll
            for (int ri = 0; ri < R_TILE; ++ri) {
                if (uint32_t(ri) < n_chunk) outputs[route_idx[ri] * H + tile * 16u + size_t(r)] = acc[ri];
            }
        }
    }
}
#endif

// Fused Qwen4 Router (256x2048 BF16) + Mix (1x2048 BF16) + parallel V-wave Top-8 Softmax + Shared Gate/Up (sh_rows x 2048 Q8_0 or Q5_K) + SiLU + Q8 input staging.
// Grid: (32 + sh_rows/8) blocks x 256 threads (64 on TP=2 with sh_rows=256; 96 on 1-GPU with sh_rows=512).
// Blocks 0..31: Router 8 rows/blk [1 row/wave, 32 lanes/row] + Mix + last-block parallel V-wave Top-8 with zero LDS/barriers;
// Blocks 32..: Shared Gate/Up+SiLU + blk32 q8_rows write. Zero spin-wait, zero spill.
template<class M, int V, int sh_kind>
__global__ void __launch_bounds__(256) moe_qwen4_router_shared(Matrix router, Matrix mix, Matrix sh_gate, Matrix sh_up,
                                                               const float* input, size_t input_stride,
                                                               float* scores_buf, int32_t* selected, float* probabilities,
                                                               float* product, uint32_t* q8_rows, uint32_t* barrier_rt,
                                                               uint32_t row_base = 0u) { SD_KERNEL_ACQUIRE;
    static_assert(M::id == Qwen4::id && M::hidden == 2048 && M::top_k == 8 && M::ffn == 512 && V >= 1 && V <= 8 && (sh_kind == 8 || sh_kind == 13));
    constexpr size_t H = 2048, K = 8, F = 512, E = 256;
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    __shared__ union {
        struct { float mred[V][8]; uint32_t is_last; } r;
        struct { __align__(16) uint32_t xq[V][H / 4]; float xd[V][H / 32]; float xs[V][H / 32]; } s;
    } lds;

    if (blockIdx.x < 32u) {
        const uint32_t row = blockIdx.x * 8u + wave;
        const uint8_t* rptr = router.data + size_t(row) * router.row_bytes;
        float sum[V] = {};
        #pragma unroll 1
        for (uint32_t u = lane; u < 256u; u += 32u) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(rptr + u * 16u);
            const float w0 = __uint_as_float((w4.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(w4.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((w4.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(w4.y & 0xFFFF0000u);
            const float w4f = __uint_as_float((w4.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(w4.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((w4.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(w4.w & 0xFFFF0000u);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float* xv = input + size_t(v) * input_stride + u * 8u;
                const float4 a0 = gemv_load4(xv), a1 = gemv_load4(xv + 4u);
                float acc = sum[v];
                acc = fmaf(w0, a0.x, acc); acc = fmaf(w1, a0.y, acc); acc = fmaf(w2, a0.z, acc); acc = fmaf(w3, a0.w, acc);
                acc = fmaf(w4f, a1.x, acc); acc = fmaf(w5, a1.y, acc); acc = fmaf(w6, a1.z, acc); acc = fmaf(w7, a1.w, acc);
                sum[v] = acc;
            }
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            float s = sum[v];
            s += __shfl_xor(s, 16, 32); s += __shfl_xor(s, 8, 32); s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
            if (lane == 0) scores_buf[size_t(v) * 257u + row] = s;
        }
        if (blockIdx.x == 0u) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(mix.data + size_t(t) * 16u);
            const float w0 = __uint_as_float((w4.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(w4.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((w4.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(w4.y & 0xFFFF0000u);
            const float w4f = __uint_as_float((w4.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(w4.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((w4.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(w4.w & 0xFFFF0000u);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const float* xv = input + size_t(v) * input_stride + size_t(t) * 8u;
                const float4 a0 = gemv_load4(xv), a1 = gemv_load4(xv + 4u);
                float ms = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, w3 * a0.w)))
                         + fmaf(w4f, a1.x, fmaf(w5, a1.y, fmaf(w6, a1.z, w7 * a1.w)));
                for (unsigned off = 16; off; off >>= 1) ms += __shfl_xor(ms, off, 32);
                if (lane == 0) lds.r.mred[v][wave] = ms;
            }
            __syncthreads();
            if (t == 0) {
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    float tot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) tot += lds.r.mred[v][i];
                    scores_buf[size_t(v) * 257u + E] = tot;
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (t == 0) lds.r.is_last = (atomicAdd(barrier_rt, 1u) == 31u) ? 1u : 0u;
        __syncthreads();
        if (!lds.r.is_last) return;
        if (t == 0) *barrier_rt = 0u;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        // Parallel Top-8 across V waves (each wave handles 1 token: 32 lanes x 8 experts = 256, zero LDS, zero barriers).
        if (wave < uint32_t(V)) {
            const uint32_t v = wave;
            const float* sc = scores_buf + size_t(v) * 257u;
            float vals[8]; int idxs[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t e = lane + 32u * uint32_t(j);
                vals[j] = sc[e]; idxs[j] = int(e);
            }
            float top[K]; int top_idx[K];
            #pragma unroll 1
            for (int round = 0; round < int(K); ++round) {
                float bv = vals[0]; int bi = idxs[0];
                #pragma unroll
                for (int j = 1; j < 8; ++j) {
                    if (route_better(vals[j], idxs[j], bv, bi)) { bv = vals[j]; bi = idxs[j]; }
                }
                route_best(bv, bi);
                top[round] = bv; top_idx[round] = bi;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (idxs[j] == bi) { vals[j] = -INFINITY; idxs[j] = 0x7fffffff; }
                }
            }
            if (lane == 0) {
                float sm = 0.0f, w[K];
                #pragma unroll
                for (size_t i = 0; i < K; ++i) { w[i] = expf(top[i] - top[0]); sm += w[i]; }
                const float inv_sm = 1.0f / sm;
                #pragma unroll
                for (size_t i = 0; i < K; ++i) {
                    selected[size_t(v) * K + i] = top_idx[i] < int(E) ? top_idx[i] : int(i);
                    probabilities[size_t(v) * (K + 1) + i] = w[i] * inv_sm;
                }
                probabilities[size_t(v) * (K + 1) + K] = hc_sigmoid(sc[E]);
            }
        }
        return;
    }

    const uint32_t sblk = blockIdx.x - 32u;
    if (t < 64u) {
        constexpr size_t groups = H / 32, row_words = expert_q8_row_words(H);
        float* sums_base = reinterpret_cast<float*>(q8_rows + expert_q8_sums_words());
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const size_t gv = size_t(row_base) + size_t(v);
            uint32_t* dst_xq = &lds.s.xq[v][t * 8u];
            float* dst_xd = &lds.s.xd[v][t];
            float* dst_xs = (sh_kind == 13) ? &lds.s.xs[v][t] : (sblk == 0u ? (sums_base + gv * groups + t) : nullptr);
            gemv_q8_group(input + size_t(v) * input_stride + size_t(t) * 32u, dst_xq, dst_xd, dst_xs);
            if (sblk == 0u) {
                uint32_t* row_xq = q8_rows + gv * row_words;
                float* row_xd = reinterpret_cast<float*>(row_xq + H / 4);
                const uint4* src4 = reinterpret_cast<const uint4*>(dst_xq);
                uint4* g4 = reinterpret_cast<uint4*>(row_xq + t * 8u);
                g4[0] = src4[0]; g4[1] = src4[1];
                row_xd[t] = *dst_xd;
                if constexpr (sh_kind == 13) sums_base[gv * groups + t] = lds.s.xs[v][t];
            }
        }
    }
    __syncthreads();

    const uint32_t row = sblk * 8u + wave;
    const bool is_up = lane >= 16u;
    const uint32_t sub = lane & 15u;
    const uint8_t* ptr = (is_up ? sh_up.data : sh_gate.data) + size_t(row) * (is_up ? sh_up.row_bytes : sh_gate.row_bytes);
    float sum[V] = {};
    if constexpr (sh_kind == 8) {
        #pragma unroll 1
        for (uint32_t u = sub; u < 64u; u += 16u) {
            const uint8_t* blk = ptr + u * 34u;
            const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
            const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
            const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(blk + 18);
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const uint4* x4 = reinterpret_cast<const uint4*>(&lds.s.xq[v][u * 8u]);
                const uint4 xa = x4[0], xb = x4[1];
                int acc = 0;
                acc = gemv_dot_s8s8(q0[0], xa.x, acc); acc = gemv_dot_s8s8(q0[1], xa.y, acc);
                acc = gemv_dot_s8s8(q0[2], xa.z, acc); acc = gemv_dot_s8s8(q0[3], xa.w, acc);
                acc = gemv_dot_s8s8(q1[0], xb.x, acc); acc = gemv_dot_s8s8(q1[1], xb.y, acc);
                acc = gemv_dot_s8s8(q1[2], xb.z, acc); acc = gemv_dot_s8s8(q1[3], xb.w, acc);
                sum[v] = fmaf(d * lds.s.xd[v][u], float(acc), sum[v]);
            }
        }
    } else {
        // Q5_K (kind 13, 32 pairs of 64 values across H=2048 -> 2 pairs/lane across 16 lanes).
        #pragma unroll 1
        for (uint32_t u = sub; u < 32u; u += 16u) {
            const uint8_t* blk = ptr + size_t(u >> 2) * 176u;
            const uint4 header = *reinterpret_cast<const uint4*>(blk);
            const uint4 h0 = reinterpret_cast<const uint4*>(blk + 16u)[0];
            const uint4 h1 = reinterpret_cast<const uint4*>(blk + 16u)[1];
            const uint4* packed = reinterpret_cast<const uint4*>(blk + 48u + 32u * (u & 3u));
            const GemvQ8<13>::Unit unit{header, packed[0], packed[1], h0, h1};
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const GemvQ8Input in{lds.s.xq[v], lds.s.xd[v], lds.s.xs[v], 0};
                float r[1];
                GemvQ8<13>::template dots<1>(unit, u, GemvQ8<13>::Staged<0>{in, u}, r);
                sum[v] += r[0];
            }
        }
    }
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        float val = sum[v];
        val += __shfl_xor(val, 8, 32); val += __shfl_xor(val, 4, 32);
        val += __shfl_xor(val, 2, 32); val += __shfl_xor(val, 1, 32);
        const float other = __shfl_xor(val, 16, 32);
        if (lane == 0) product[size_t(v) * (K + 1) * F + K * F + row] = val * hc_sigmoid(val) * other;
    }
}
// Wide (9 <= tokens <= 64) Qwen4 Q8 input quantizer with device-side E2 padding skip.
template<class M>
__global__ void __launch_bounds__(256) moe_qwen4_quant_inputs_kernel(
    const float* input, size_t input_stride, uint32_t* q8_rows,
    uint32_t tokens, const E2BatchMeta* e2_meta = nullptr) { SD_KERNEL_ACQUIRE;
    constexpr size_t H = 2048, groups = H / 32, row_words = expert_q8_row_words(H);
    const uint32_t valid = e2_meta ? min(tokens, e2_meta->total_steps) : tokens;
    const uint32_t v = blockIdx.x, t = threadIdx.x;
    if (v >= valid || t >= 64u) return;
    uint32_t* row_xq = q8_rows + size_t(v) * row_words;
    float* row_xd = reinterpret_cast<float*>(row_xq + H / 4);
    float* sums_base = reinterpret_cast<float*>(q8_rows + expert_q8_sums_words());
    gemv_q8_group(input + size_t(v) * input_stride + size_t(t) * 32u,
                  row_xq + size_t(t) * 8u, row_xd + t, sums_base + size_t(v) * groups + t);
}

// Wide tiled fused router + shared expert (9..=64 tokens): 8-vector tiles along `blockIdx.y`
// (high parallel CU occupancy + L2/Infinity-Cache weight reuse) with device-side E2 padding tile
// skip, safe sentinel writes on padding rows, 0 B spill, and 0-ULP parity with `V=1`.
template<class M, int sh_kind>
__global__ void __launch_bounds__(256) moe_qwen4_router_shared_wide(
    Matrix router, Matrix mix, Matrix sh_gate, Matrix sh_up,
    const float* input, size_t input_stride,
    float* scores_buf, int32_t* selected, float* probabilities,
    float* product, const uint32_t* q8_rows, uint32_t* barrier_rt,
    uint32_t tokens, const E2BatchMeta* e2_meta = nullptr) { SD_KERNEL_ACQUIRE;
    static_assert(M::id == Qwen4::id && M::hidden == 2048 && M::top_k == 8 && M::ffn == 512 &&
                  (sh_kind == 8 || sh_kind == 13));
    constexpr size_t H = 2048, K = 8, F = 512, E = 256, groups = H / 32, row_words = expert_q8_row_words(H);
    const uint32_t t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const uint32_t tile = blockIdx.y;
    const uint32_t v0 = tile * 8u;
    if (v0 >= tokens) return;
    const uint32_t valid = e2_meta ? min(tokens, e2_meta->total_steps) : tokens;
    const uint32_t tile_tokens = min(8u, tokens - v0);
    if (v0 >= valid) {
        // Pure padding tile: block 0 writes safe sentinel indices and zero probabilities for
        // non-meta downstream paths without touching router/shared weights or barriers.
        if (blockIdx.x == 0u && wave < tile_tokens && lane == 0u) {
            const uint32_t v_abs = v0 + wave;
            #pragma unroll
            for (size_t i = 0; i < K; ++i) {
                selected[size_t(v_abs) * K + i] = int32_t(i);
                probabilities[size_t(v_abs) * (K + 1) + i] = 0.0f;
            }
            probabilities[size_t(v_abs) * (K + 1) + K] = 0.0f;
        }
        return;
    }
    const uint32_t v_cnt = min(8u, valid - v0);
    uint32_t* tile_barrier = barrier_rt + tile;

    if (blockIdx.x < 32u) {
        __shared__ float mred[8][8];
        __shared__ uint32_t is_last;
        const uint32_t row = blockIdx.x * 8u + wave;
        const uint8_t* rptr = router.data + size_t(row) * router.row_bytes;
        float sum[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) sum[v] = 0.0f;
        #pragma unroll 1
        for (uint32_t u = lane; u < 256u; u += 32u) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(rptr + u * 16u);
            const float w0 = __uint_as_float((w4.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(w4.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((w4.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(w4.y & 0xFFFF0000u);
            const float w4f = __uint_as_float((w4.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(w4.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((w4.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(w4.w & 0xFFFF0000u);
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                if (uint32_t(v) < v_cnt) {
                    const float* xv = input + size_t(v0 + uint32_t(v)) * input_stride + u * 8u;
                    const float4 a0 = gemv_load4(xv), a1 = gemv_load4(xv + 4u);
                    float acc = sum[v];
                    acc = fmaf(w0, a0.x, acc); acc = fmaf(w1, a0.y, acc); acc = fmaf(w2, a0.z, acc); acc = fmaf(w3, a0.w, acc);
                    acc = fmaf(w4f, a1.x, acc); acc = fmaf(w5, a1.y, acc); acc = fmaf(w6, a1.z, acc); acc = fmaf(w7, a1.w, acc);
                    sum[v] = acc;
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            if (uint32_t(v) < v_cnt) {
                float s = sum[v];
                s += __shfl_xor(s, 16, 32); s += __shfl_xor(s, 8, 32); s += __shfl_xor(s, 4, 32);
                s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
                if (lane == 0) scores_buf[size_t(v0 + uint32_t(v)) * 257u + row] = s;
            }
        }
        if (blockIdx.x == 0u) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(mix.data + size_t(t) * 16u);
            const float w0 = __uint_as_float((w4.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(w4.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((w4.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(w4.y & 0xFFFF0000u);
            const float w4f = __uint_as_float((w4.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(w4.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((w4.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(w4.w & 0xFFFF0000u);
            #pragma unroll
            for (uint32_t vi = 0u; vi < 8u; ++vi) {
                if (vi < v_cnt) {
                    const float* xv = input + size_t(v0 + vi) * input_stride + size_t(t) * 8u;
                    const float4 a0 = gemv_load4(xv), a1 = gemv_load4(xv + 4u);
                    float ms = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, w3 * a0.w)))
                             + fmaf(w4f, a1.x, fmaf(w5, a1.y, fmaf(w6, a1.z, w7 * a1.w)));
                    for (unsigned off = 16; off; off >>= 1) ms += __shfl_xor(ms, off, 32);
                    if (lane == 0) mred[vi][wave] = ms;
                }
            }
            __syncthreads();
            if (t < v_cnt) {
                float tot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) tot += mred[t][i];
                scores_buf[size_t(v0 + t) * 257u + E] = tot;
            }
        }
        __threadfence();
        __syncthreads();
        if (t == 0) is_last = (atomicAdd(tile_barrier, 1u) == 31u) ? 1u : 0u;
        __syncthreads();
        if (!is_last) return;
        if (t == 0) *tile_barrier = 0u;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (wave < v_cnt) {
            const uint32_t v_abs = v0 + wave;
            const float* sc = scores_buf + size_t(v_abs) * 257u;
            float vals[8]; int idxs[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t e = lane + 32u * uint32_t(j);
                vals[j] = sc[e]; idxs[j] = int(e);
            }
            float top[K]; int top_idx[K];
            #pragma unroll 1
            for (int round = 0; round < int(K); ++round) {
                float bv = vals[0]; int bi = idxs[0];
                #pragma unroll
                for (int j = 1; j < 8; ++j) {
                    if (route_better(vals[j], idxs[j], bv, bi)) { bv = vals[j]; bi = idxs[j]; }
                }
                route_best(bv, bi);
                top[round] = bv; top_idx[round] = bi;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (idxs[j] == bi) { vals[j] = -INFINITY; idxs[j] = 0x7fffffff; }
                }
            }
            if (lane == 0) {
                float sm = 0.0f, w[K];
                #pragma unroll
                for (size_t i = 0; i < K; ++i) { w[i] = expf(top[i] - top[0]); sm += w[i]; }
                const float inv_sm = 1.0f / sm;
                #pragma unroll
                for (size_t i = 0; i < K; ++i) {
                    selected[size_t(v_abs) * K + i] = top_idx[i] < int(E) ? top_idx[i] : int(i);
                    probabilities[size_t(v_abs) * (K + 1) + i] = w[i] * inv_sm;
                }
                probabilities[size_t(v_abs) * (K + 1) + K] = hc_sigmoid(sc[E]);
            }
        } else if (wave < tile_tokens && lane == 0u) {
            const uint32_t v_abs = v0 + wave;
            #pragma unroll
            for (size_t i = 0; i < K; ++i) {
                selected[size_t(v_abs) * K + i] = int32_t(i);
                probabilities[size_t(v_abs) * (K + 1) + i] = 0.0f;
            }
            probabilities[size_t(v_abs) * (K + 1) + K] = 0.0f;
        }
        return;
    }

    const uint32_t sblk = blockIdx.x - 32u;
    const uint32_t row = sblk * 8u + wave;
    const bool is_up = lane >= 16u;
    const uint32_t sub = lane & 15u;
    const uint8_t* ptr = (is_up ? sh_up.data : sh_gate.data) + size_t(row) * (is_up ? sh_up.row_bytes : sh_gate.row_bytes);
    const float* sums_base = reinterpret_cast<const float*>(q8_rows + expert_q8_sums_words());
    float sum[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) sum[v] = 0.0f;
    if constexpr (sh_kind == 8) {
        #pragma unroll 1
        for (uint32_t u = sub; u < 64u; u += 16u) {
            const uint8_t* blk = ptr + u * 34u;
            const float d = gemv_half(*reinterpret_cast<const uint16_t*>(blk));
            const gemv_word4 q0 = *reinterpret_cast<const gemv_word4_u*>(blk + 2);
            const gemv_word4 q1 = *reinterpret_cast<const gemv_word4_u*>(blk + 18);
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                if (uint32_t(v) < v_cnt) {
                    const uint32_t* row_xq = q8_rows + size_t(v0 + uint32_t(v)) * row_words;
                    const float* row_xd = reinterpret_cast<const float*>(row_xq + H / 4);
                    const uint4* x4 = reinterpret_cast<const uint4*>(row_xq + u * 8u);
                    const uint4 xa = x4[0], xb = x4[1];
                    int acc = 0;
                    acc = gemv_dot_s8s8(q0[0], xa.x, acc); acc = gemv_dot_s8s8(q0[1], xa.y, acc);
                    acc = gemv_dot_s8s8(q0[2], xa.z, acc); acc = gemv_dot_s8s8(q0[3], xa.w, acc);
                    acc = gemv_dot_s8s8(q1[0], xb.x, acc); acc = gemv_dot_s8s8(q1[1], xb.y, acc);
                    acc = gemv_dot_s8s8(q1[2], xb.z, acc); acc = gemv_dot_s8s8(q1[3], xb.w, acc);
                    sum[v] = fmaf(d * row_xd[u], float(acc), sum[v]);
                }
            }
        }
    } else {
        #pragma unroll 1
        for (uint32_t u = sub; u < 32u; u += 16u) {
            const uint8_t* blk = ptr + size_t(u >> 2) * 176u;
            const uint4 header = *reinterpret_cast<const uint4*>(blk);
            const uint4 h0 = reinterpret_cast<const uint4*>(blk + 16u)[0];
            const uint4 h1 = reinterpret_cast<const uint4*>(blk + 16u)[1];
            const uint4* packed = reinterpret_cast<const uint4*>(blk + 48u + 32u * (u & 3u));
            const GemvQ8<13>::Unit unit{header, packed[0], packed[1], h0, h1};
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                if (uint32_t(v) < v_cnt) {
                    const uint32_t v_abs = v0 + uint32_t(v);
                    const uint32_t* row_xq = q8_rows + size_t(v_abs) * row_words;
                    const float* row_xd = reinterpret_cast<const float*>(row_xq + H / 4);
                    const float* row_xs = sums_base + size_t(v_abs) * groups;
                    const GemvQ8Input in{row_xq, row_xd, row_xs, 0};
                    float r[1];
                    GemvQ8<13>::template dots<1>(unit, u, GemvQ8<13>::Staged<0>{in, u}, r);
                    sum[v] += r[0];
                }
            }
        }
    }
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        if (uint32_t(v) < v_cnt) {
            float val = sum[v];
            val += __shfl_xor(val, 8, 32); val += __shfl_xor(val, 4, 32);
            val += __shfl_xor(val, 2, 32); val += __shfl_xor(val, 1, 32);
            const float other = __shfl_xor(val, 16, 32);
            if (lane == 0) product[size_t(v0 + uint32_t(v)) * (K + 1) * F + K * F + row] = val * hc_sigmoid(val) * other;
        }
    }
}
#endif
inline bool expert_k16_enabled() {
    const char* v = std::getenv("STRAYDOG_EXPERT_K16");
    return !v || v[0] != '0' || v[1] != '\0';
}

inline void resident_check_no_k16(const ResidentMoe& plan, bool check_gate_up, bool check_down, const char* where) {
    const size_t groups = plan.experts + (plan.shared ? 1u : 0u);
    for (size_t g = 0; g < groups; ++g) {
        if (check_gate_up) {
            for (size_t role = 0; role < 2; ++role) {
                const Matrix& m = plan.weights[g * 3 + role];
                if (m.data && m.layout == MATRIX_LAYOUT_KQUANT_K16) {
                    throw std::runtime_error(std::string(where) + ": Marlin-K16 gate/up layout not enabled on this path");
                }
            }
        }
        if (check_down) {
            const Matrix& m = plan.weights[g * 3 + 2];
            if (m.data && m.layout == MATRIX_LAYOUT_KQUANT_K16) {
                throw std::runtime_error(std::string(where) + ": Marlin-K16 down layout not enabled on this path");
            }
        }
    }
}

struct ResidentK16State { bool gate_up = false, down = false; };

inline ResidentK16State resident_validate_k16(const ResidentMoe& plan, bool check_gate_up, bool check_down, const char* where) {
    ResidentK16State st{};
    if (plan.shared) {
        const size_t sh = plan.experts * 3;
        if (check_gate_up) {
            if ((plan.weights[sh].data && plan.weights[sh].layout == MATRIX_LAYOUT_KQUANT_K16) ||
                (plan.weights[sh + 1].data && plan.weights[sh + 1].layout == MATRIX_LAYOUT_KQUANT_K16))
                throw std::runtime_error(std::string(where) + ": shared expert gate/up does not accept Marlin-K16");
        }
        if (check_down && plan.weights[sh + 2].data && plan.weights[sh + 2].layout == MATRIX_LAYOUT_KQUANT_K16)
            throw std::runtime_error(std::string(where) + ": shared expert down does not accept Marlin-K16");
    }
    bool gu_k16 = false, gu_other = false, dn_k16 = false, dn_other = false;
    for (size_t e = 0; e < plan.experts; ++e) {
        if (check_gate_up) {
            const Matrix &g = plan.weights[e * 3], &u = plan.weights[e * 3 + 1];
            const bool gk = g.data && g.layout == MATRIX_LAYOUT_KQUANT_K16;
            const bool uk = u.data && u.layout == MATRIX_LAYOUT_KQUANT_K16;
            if (gk || uk) {
                if (plan.hybrid || !gk || !uk || g.kind != u.kind || g.rows != u.rows || g.cols != u.cols ||
                    !expert_kquant_k16_eligible(g.kind, 0, g.rows, g.cols) ||
                    reinterpret_cast<uintptr_t>(g.data) % 16 != 0 || reinterpret_cast<uintptr_t>(u.data) % 16 != 0)
                    throw std::runtime_error(std::string(where) + ": invalid or unpaired Marlin-K16 gate/up bank");
                gu_k16 = true;
            } else if (g.data || u.data) {
                gu_other = true;
            }
        }
        if (check_down) {
            const Matrix& dm = plan.weights[e * 3 + 2];
            if (dm.data && dm.layout == MATRIX_LAYOUT_KQUANT_K16) {
                if (plan.hybrid || !expert_kquant_k16_eligible(dm.kind, 2, dm.rows, dm.cols) ||
                    reinterpret_cast<uintptr_t>(dm.data) % 16 != 0)
                    throw std::runtime_error(std::string(where) + ": invalid Marlin-K16 down bank");
                dn_k16 = true;
            } else if (dm.data) {
                dn_other = true;
            }
        }
    }
    if (gu_k16 && gu_other) throw std::runtime_error(std::string(where) + ": mixed native and Marlin-K16 routed gate/up");
    if (dn_k16 && dn_other) throw std::runtime_error(std::string(where) + ": mixed native and Marlin-K16 routed down");
    st.gate_up = gu_k16;
    st.down = dn_k16;
    return st;
}

// HIP+CUDA common F32-activation Marlin-K16 routed expert GEMV fallback (used by resident_expert_launch
// for CUDA TP=2 together==true, HIP !pairs_q8/!down_q8/!paired, and moe_steps_compute(steps==1)).
template<class M>
__global__ void __launch_bounds__(256) resident_kquant_k16_gemv(const MoeGroup* groups, const int32_t* selected,
                                                                size_t experts, bool down, ExpertGemv plan,
                                                                const float* input, float* output,
                                                                size_t input_stride, size_t output_stride) { SD_KERNEL_ACQUIRE;
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const size_t tiles_per_mat = (down ? H : F) / K16_TILE_ROWS;
    const size_t roles = down ? 1u : 2u;
    const size_t total_waves = K * roles * tiles_per_mat;
    const size_t wave = size_t(blockIdx.x) * 8u + size_t(threadIdx.x >> 5);
    if (wave >= total_waves) return;

    const size_t mat_idx = wave / tiles_per_mat;
    const size_t tile = wave % tiles_per_mat;
    const size_t role = down ? 2u : (mat_idx / K);
    const size_t route = down ? mat_idx : (mat_idx % K);

    selected += size_t(blockIdx.y) * K;
    input += size_t(blockIdx.y) * input_stride;
    output += size_t(blockIdx.y) * output_stride;
    const ExpertRow row_stage = expert_row_stage<M>(plan);
    const Matrix m = expert_matrix<M>(groups, selected, experts, down, plan, row_stage, route, role);
    if (!m.data) return;

    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = lane & 15u, half = lane >> 4;
    const float* x = input + m.input_offset;
    float sum = 0.0f;
    if (m.layout == MATRIX_LAYOUT_KQUANT_K16) {
        if (m.kind == 12) sum = moe_k16_f32_tile_dot<12>(m, tile, x);
        else if (m.kind == 13) sum = moe_k16_f32_tile_dot<13>(m, tile, x);
        else if (m.kind == 14) sum = moe_k16_f32_tile_dot<14>(m, tile, x);
    } else {
        const size_t row = tile * K16_TILE_ROWS + size_t(r);
        for (size_t col = half; col < m.cols; col += 2u) {
            sum = fmaf(expert_soa_weight(m, row, col), x[col], sum);
        }
        sum += __shfl_xor(sum, 16, 32);
    }
    if (half == 0u) output[m.output_offset + tile * K16_TILE_ROWS + size_t(r)] = sum;
}

template<class M>
void resident_kquant_k16_launch(Device& d, const ResidentMoe& plan, const MoeGroup* groups, const int32_t* selected,
                                bool down, const ExpertGemv& geometry, const float* input, float* output,
                                size_t tokens, size_t input_stride, size_t output_stride, bool with_shared, unsigned only) {
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const size_t shared = plan.experts * 3;
    if (with_shared && only != 2) {
        if (!down) {
            Matrix pair[2] = {plan.weights[shared], plan.weights[shared + 1]};
            pair[1].output_offset = F;
            gemv_qwen(d, pair, 2, input, output + K * 2 * F, tokens,
                      input_stride ? input_stride : H, output_stride ? output_stride : (K + 1) * 2 * F);
        } else {
            Matrix sm = plan.weights[shared + 2];
            sm.input_offset = K * F;
            gemv_qwen(d, &sm, 1, input, output + K * H, tokens,
                      input_stride ? input_stride : (K + 1) * F, output_stride ? output_stride : (K + 1) * H);
        }
    }
    const size_t tiles_per_mat = (down ? H : F) / K16_TILE_ROWS;
    const size_t total_waves = K * (down ? 1u : 2u) * tiles_per_mat;
    const dim3 grid(unsigned((total_waves + 7u) / 8u), unsigned(tokens));
    resident_kquant_k16_gemv<M><<<grid, 256, 0, d.stream>>>(
        groups, selected, plan.experts, down, geometry, input, output, input_stride, output_stride);
    check(hipGetLastError());
}

// shared_done: the shared expert's gate and up are in `output` already (moe_tokens_experts' router launch).
template<class M>
void resident_expert_launch(Device& d,const ResidentMoe& plan,const MoeGroup* groups,const int32_t* selected,
                            bool down,const float* input,float* output,
                            size_t tokens,size_t input_stride,size_t output_stride,bool shared_done,
                            const uint8_t* assist_stage,uint64_t assist_slot_bytes,const int32_t* assist_assign,unsigned only) {
    const ResidentK16State k16 = resident_validate_k16(plan, !down, down, "resident_expert_launch");
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const auto& weights=plan.weights;
    const size_t shared=plan.experts*3, roles=down ? 1 : 2;
    const bool with_shared=plan.shared && !(shared_done && !down);
    ExpertGemv geometry{};
    for (size_t role=0;role<3;++role) { geometry.mapped[role]=plan.mapped[role]; geometry.bytes[role]=plan.host_bytes[role]; }
    geometry.assist=plan.mapped[0] ? hybrid_level(d,plan) : 0;
    geometry.stage=assist_stage; geometry.slot_bytes=assist_slot_bytes; geometry.assign=assist_assign; geometry.only=only;
    if ((!down && k16.gate_up) || (down && k16.down)) {
        resident_kquant_k16_launch<M>(d, plan, groups, selected, down, geometry, input, output,
                                      tokens, input_stride, output_stride, with_shared, only);
        return;
    }
    // The routed gate and up of the experts in SoA slots on INT8 activations (resident_expert_q8.hpp). The shared expert's gate and up go to the
    // dense GEMV on the side stream, forked before the routed launches and joined after them, so that the two run together: behind them on the
    // device's stream they added 11 to 33 us a launch (RTX 3090, 1 to 4 rows). What else the GPU evaluates of the launch -- a staged expert,
    // whose image is the host's native layout -- stays with the kernels below, which then take those routes alone (ExpertGemv::only 3) and no
    // shared expert.
    bool q8=false;
    if (!down && only!=2 && resident_gate_up_q8_takes<M>(d,plan,input,tokens,input_stride)) {
        if (with_shared) {
            // (a HIP build's development switch: the stream made at its first use, as the layers in parts make it)
            if (!d.side_stream) {
                check(hipStreamCreate(&d.side_stream));
                check(hipEventCreateWithFlags(&d.side_fork,hipEventDisableTiming));
                check(hipEventCreateWithFlags(&d.side_join,hipEventDisableTiming));
            }
            check(hipEventRecord(d.side_fork,d.stream));
            check(hipStreamWaitEvent(d.side_stream,d.side_fork,0));
            {
                StreamScope side(d,d.side_stream);
                Matrix pair[2]={weights[shared],weights[shared+1]};
                pair[1].output_offset=F;
                gemv_qwen(d,pair,2,input,output+K*2*F,tokens,input_stride ? input_stride : H,output_stride ? output_stride : (K+1)*2*F);
            }
            check(hipEventRecord(d.side_join,d.side_stream));
        }
        resident_gate_up_q8_launch<M>(d,plan,groups,selected,geometry,input,output,tokens,input_stride,output_stride);
        if (with_shared) check(hipStreamWaitEvent(d.stream,d.side_join,0));
        // (a partially resident plan's resident experts are all in slots: a launch of them alone has nothing left, nor has any launch while
        // the GPU takes no expert over the bus -- the F32 kernel launched for nothing took 28 to 41 us of an RTX 3090's four-row pass)
        if (plan.hybrid && (only==1 || !geometry.assist)) return;
        q8=true;
        geometry.only=3;
    }
    // The kernel of the stage's routed format (resident_expert_gemv_kind) when it has one: its shared down rows of a light
    // format; the shared gate and up (on the Q8 GEMV: Device::q8_wide) on a stream of their own beside it, joined after.
    const int routed=weights[down ? 2 : 0].kind;
    const auto in=[](int kind,std::initializer_list<int> kinds) { return std::find(kinds.begin(),kinds.end(),kind)!=kinds.end(); };
    bool kind=in(routed,{6,12,13,14,16,17,18,20,21,22,23,42}) && (down || weights[1].kind==routed) && (!down || !with_shared ||
              in(weights[shared+2].kind,{8,20})) && (down || (d.q8_wide && d.rdna4));
    size_t waves=0;
    for (size_t r=0;r<roles;++r) {
        const size_t role=down ? 2 : r;
        geometry.routed_lanes[r]=resident_lanes(weights,role,input,kind && !down ? 4 : K*roles);
        geometry.routed_waves[r]=uint32_t(gemv_waves(weights[role],geometry.routed_lanes[r]));
        Matrix matrix=weights[shared+role];
        if (down) matrix.input_offset=K*F;
        geometry.shared_lanes[r]=gemv_lanes(matrix,input,K*roles);
        // (a part without the shared expert has none of its waves; nor a gate and up stage that runs it beside)
        geometry.shared_waves[r]=with_shared && !(kind && !down) ? uint32_t(gemv_waves(matrix,geometry.shared_lanes[r])) : 0;
        waves+=K*size_t(geometry.routed_waves[r])+geometry.shared_waves[r];
        kind&=geometry.routed_lanes[r]!=0;
    }
    // (the staged routes alone: no shared expert in the launch, and the routed tiles as they are in the launch for all)
    if (only==2 || q8) {
        waves=0;
        for (size_t r=0;r<roles;++r) { geometry.shared_waves[r]=0; waves+=K*size_t(geometry.routed_waves[r]); }
    }
    const bool beside=kind && !down && with_shared && only!=2 && !q8;
    // (Layers in parts, qwen_parts.hpp, run it first on the device's stream: on the side stream, every pass of three or
    // four rows took 7.5 ms more at 20K.)
    // (Past four rows, not on it either: such a pass left every pass after it ~4.3 ms longer, whatever its rows.)
    const bool aside=beside && d.qwen_parts==1 && tokens<=4;
    if (beside && !aside) {
        Matrix pair[2]={weights[shared],weights[shared+1]};
        pair[1].output_offset=F;
        gemv_qwen(d,pair,2,input,output+K*2*F,tokens,input_stride ? input_stride : H,output_stride ? output_stride : (K+1)*2*F);
    } else if (aside) {
        if (!d.side_stream) {
            check(hipStreamCreate(&d.side_stream));
            check(hipEventCreateWithFlags(&d.side_fork,hipEventDisableTiming));
            check(hipEventCreateWithFlags(&d.side_join,hipEventDisableTiming));
        }
        check(hipEventRecord(d.side_fork,d.stream));
        check(hipStreamWaitEvent(d.side_stream,d.side_fork,0));
        {
            StreamScope side(d,d.side_stream);
            Matrix pair[2]={weights[shared],weights[shared+1]};
            pair[1].output_offset=F;
            gemv(d,pair,2,input,output+K*2*F,tokens,input_stride ? input_stride : H,output_stride ? output_stride : (K+1)*2*F);
        }
        check(hipEventRecord(d.side_join,d.side_stream));
    }
    const dim3 grid(unsigned((waves+7)/8),unsigned(tokens));
    #define SD_EXPERT_ROUTED(format) \
        case format: resident_expert_gemv_kind<M,format><<<grid,256,0,d.stream>>>(groups,selected,plan.experts,down,geometry,input,output, \
                                                                                  input_stride,output_stride); break;
    switch (kind ? routed : -1) {
        SD_EXPERT_ROUTED_FORMATS(SD_EXPERT_ROUTED)
        default:
            resident_expert_gemv<M><<<grid,256,0,d.stream>>>(groups,selected,plan.experts,down,geometry,input,output,input_stride,
                                                             output_stride);
    }
    #undef SD_EXPERT_ROUTED
    check(hipGetLastError());
    if (aside) check(hipStreamWaitEvent(d.stream,d.side_join,0));
}
void resident_expert_launch(Device& d,const ResidentMoe& plan,const MoeGroup* groups,const int32_t* selected,
                            bool down,const float* input,float* output,
                            size_t tokens,size_t input_stride,size_t output_stride,bool shared_done,
                            const uint8_t* assist_stage,uint64_t assist_slot_bytes,const int32_t* assist_assign,unsigned only) {
    with_qwen_model(d.qwen_model,[&](auto m) {
        resident_expert_launch<decltype(m)>(d,plan,groups,selected,down,input,output,tokens,input_stride,output_stride,shared_done,
                                            assist_stage,assist_slot_bytes,assist_assign,only);
    });
}

__global__ void resident_clear(MoeGroup* groups,unsigned* cursors,size_t count) {
    const size_t index=size_t(blockIdx.x)*256+threadIdx.x;
    if (index<count) { groups[index].count=0; cursors[index]=0; }
}
// (a batch's routes: each row's M::top_k routed ones, then every row's shared expert)
template<class M>
__global__ void resident_histogram(MoeGroup* groups,const int32_t* selected,size_t steps,size_t experts) {
    const size_t route=size_t(blockIdx.x)*256+threadIdx.x;
    if (route>=steps*(M::top_k+1)) return;
    const size_t expert=route<steps*M::top_k ? size_t(selected[route]) : experts;
    atomicAdd(reinterpret_cast<unsigned long long*>(&groups[expert].count),1ull);
}
__global__ void resident_prefix(MoeGroup* groups,size_t count,bool half,size_t minimum,
                                MoeTile* tiles,size_t limit,bool rdna4,unsigned* total) {
    size_t first=0,half_tile=0,scalar_tile=0;
    for (size_t group=0;group<count;++group) {
        groups[group].first=first; groups[group].half=int(half && groups[group].count>=minimum);
        for (size_t row=0;row<groups[group].count;row+=rdna4 && groups[group].half && groups[group].count>=32 ? 32 : 16) {
            if (rdna4 && groups[group].half) tiles[half_tile++]={uint32_t(group),uint32_t(row)};
            else tiles[limit+scalar_tile++]={uint32_t(group),uint32_t(row)};
        }
        first+=groups[group].count;
    }
    total[0]=unsigned(half_tile); total[1]=unsigned(scalar_tile);
}
template<class M>
__global__ void resident_scatter(const MoeGroup* groups,unsigned* cursors,const int32_t* selected,
                                 size_t steps,size_t experts,int32_t* positions) {
    const size_t route=size_t(blockIdx.x)*256+threadIdx.x;
    if (route>=steps*(M::top_k+1)) return;
    const size_t expert=route<steps*M::top_k ? size_t(selected[route]) : experts;
    const unsigned offset=atomicAdd(cursors+expert,1u);
    positions[groups[expert].first+offset]=int32_t(route);
}

// Banks hold routed experts [first, first + count); a part plan (expert parallelism)
// leaves the others with null data, and without `shared` the shared
// expert too (null pointers 3-5), so this device evaluates only its own routes.
// `own_first`, `own_count` (experts on both GPUs: banks of every routed expert, sd_resident_moe_both): the experts of the banks this
// plan reads, every path's, a layer part's half; the others' banks serve the layer's rows plan (DecoderLayer::moe_rows).
template<class M>
void* create_resident_moe(Device& d,void* const* pointers,const int* kinds,size_t experts,
                          void* workspace,size_t capacity,size_t first,size_t count,bool shared,size_t own_first,size_t own_count) {
    constexpr size_t F = M::ffn, H = M::hidden;
    if (count==SIZE_MAX) count=experts;
    const bool both=own_count!=SIZE_MAX;
    if (!both) { own_first=first; own_count=count; }
    if (!pointers || !kinds || experts<M::top_k || experts>M::experts || !capacity || capacity>4096 || !count ||
        first>experts || count>experts-first || !own_count || own_first>experts || own_count>experts-own_first ||
        (both && (first!=0 || count!=experts || own_count==experts || d.qwen_parts!=2 || shared)))
        throw std::runtime_error("invalid resident MoE plan");
    auto storage=d.allocations.find(workspace);
    if (storage==d.allocations.end() || storage->second<moe_workspace_floats(capacity,d.qwen_parts==2 && (own_count<experts || !shared))*4)
        throw std::runtime_error("invalid resident MoE workspace");
    auto plan=std::make_unique<ResidentMoe>(); plan->experts=experts; plan->capacity=capacity;
    plan->part=own_count<experts || !shared; plan->shared=shared;
    plan->workspace=static_cast<float*>(workspace);
    const size_t rows[8]={F,F,H,F,F,H,experts,1};
    const size_t cols[8]={H,H,F,H,H,F,H,H};
    Matrix matrices[8]{};
    for (size_t i=0;i<8;++i) {
        const size_t row_bytes=matrix_row_bytes(kinds[i],cols[i]);
        if (!shared && i>=3 && i<6) {
            if (pointers[i]) throw std::runtime_error("invalid resident MoE part");
        } else {
            auto found=d.allocations.find(pointers[i]);
            if (found==d.allocations.end() || found->second!=(i<3 ? count : 1)*rows[i]*row_bytes)
                throw std::runtime_error("invalid resident MoE bank size");
            if (soa_range_overlaps_any(d, static_cast<const uint8_t*>(pointers[i]), found->second))
                throw std::runtime_error("cannot register an SoA-repacked buffer in resident MoE plan");
            plan->dependencies.push_back(pointers[i]);
            if (i < 6 && pointers[i]) soa_mark_no_repack(d, kinds[i], pointers[i]);
        }
        matrices[i]={static_cast<const uint8_t*>(pointers[i]),row_bytes,rows[i],cols[i],0,0,0,kinds[i]};
    }
    // The allocation may still be empty: the verified load fills it after placement.
    // Existing direct callers retain native banks unless they explicitly finalize.
    for (size_t role=0;role<3;++role) {
        const auto layout=d.expert_layouts.find(matrices[role].data);
        if (layout!=d.expert_layouts.end() && (layout->second.layout || layout->second.packing))
            throw std::runtime_error("cannot create a native expert plan from an already converted bank");
        if (role < 2) plan->routed_banks[role]=matrices[role];
        else plan->routed_down_bank=matrices[role];
    }
    plan->routed_count=count;
    plan->pack_routed=kinds[0]==kinds[1];
    const bool k16_device_ok =
#if defined(__HIPCC__)
        d.rdna4 && d.half_gemm;
#else
        d.half_gemm;
#endif
    plan->pack_kquant_pairs = k16_device_ok && kinds[0] == kinds[1] &&
        expert_kquant_k16_eligible(kinds[0], 0, rows[0], cols[0]);
    plan->pack_kquant_down = k16_device_ok &&
        expert_kquant_k16_eligible(kinds[2], 2, rows[2], cols[2]);
    size_t held_count=0;
    for (size_t expert=0;expert<experts;++expert) {
        const bool held=expert>=first && expert-first<count && expert>=own_first && expert-own_first<own_count;
        if (held) ++held_count;
        for (size_t role=0;role<3;++role) {
            Matrix matrix=matrices[role];
            matrix.data=held ? matrix.data+(expert-first)*matrix.rows*matrix.row_bytes : nullptr;
            plan->weights.push_back(matrix);
        }
    }
    plan->held_count=held_count;
    for (size_t i=3;i<8;++i) plan->weights.push_back(matrices[i]);
    std::vector<MoeGroup> groups(experts+1);
    for (size_t group=0;group<=experts;++group)
        groups[group]={{plan->weights[group*3],plan->weights[group*3+1],plan->weights[group*3+2]},0,0,0};
    const size_t bytes=groups.size()*sizeof(MoeGroup);
    if (bytes>budget_available(d)) throw std::runtime_error("resident MoE metadata exceeds VRAM budget");
    void* table=nullptr; check(hipMalloc(&table,bytes));
    try {
        upload(d,table,groups.data(),bytes);
        check(hipStreamSynchronize(d.stream));
    } catch (...) { cleanup(hipFree(table)); throw; }
    d.allocations.emplace(table,bytes); d.used+=bytes; plan->table=table;
    void* handle=plan.get(); d.resident.emplace(handle,std::move(plan));
    return handle;
}
void* create_resident_moe(Device& d,void* const* pointers,const int* kinds,size_t experts,
                          void* workspace,size_t capacity,size_t first,size_t count,bool shared,size_t own_first,size_t own_count) {
    return with_qwen_model(d.qwen_model,[&](auto m) {
        return create_resident_moe<decltype(m)>(d,pointers,kinds,experts,workspace,capacity,first,count,shared,own_first,own_count);
    });
}

// All deferred writes/fills must have completed before this explicit load boundary.
void finalize_resident_experts(Device& d) {
    check(hipStreamSynchronize(d.stream));
    struct Bank { Matrix matrix; size_t count; bool blocked; };
    struct K16Bank { Matrix matrix; size_t role_group; size_t count; bool blocked; };
    std::unordered_map<const uint8_t*,Bank> banks;
    std::unordered_map<const uint8_t*,K16Bank> k16_banks;
    const bool k16_on = expert_k16_enabled();
    for (const auto& item:d.resident) {
        const ResidentMoe& plan=*item.second;
        if (plan.hybrid || !plan.routed_count) continue;
        const auto scratch=d.allocations.find(plan.workspace);
        for (size_t role=0;role<2;++role) {
            const Matrix& matrix=plan.routed_banks[role];
            const size_t mat_bytes=matrix.rows*matrix.row_bytes;
            if (expert_soa_eligible(matrix.kind,matrix.rows,matrix.cols)) {
                const bool allowed=plan.pack_routed &&
                    scratch!=d.allocations.end() && scratch->second>=mat_bytes;
                const auto inserted=banks.emplace(matrix.data,Bank{matrix,plan.routed_count,!allowed});
                Bank& bank=inserted.first->second;
                bank.blocked|=!allowed || bank.matrix.kind!=matrix.kind || bank.matrix.rows!=matrix.rows ||
                    bank.matrix.cols!=matrix.cols || bank.matrix.row_bytes!=matrix.row_bytes || bank.count!=plan.routed_count;
            }

            if (expert_kquant_k16_eligible(matrix.kind,role,matrix.rows,matrix.cols)) {
                const bool k16_allowed=k16_on && plan.pack_kquant_pairs &&
                    reinterpret_cast<uintptr_t>(matrix.data)%16==0 &&
                    scratch!=d.allocations.end() && scratch->second>=mat_bytes &&
                    !soa_range_overlaps_any(d,matrix.data,plan.routed_count*mat_bytes);
                const auto kins=k16_banks.emplace(matrix.data,K16Bank{matrix,0u,plan.routed_count,!k16_allowed});
                K16Bank& kb=kins.first->second;
                kb.blocked|=!k16_allowed || kb.role_group!=0u || kb.matrix.kind!=matrix.kind ||
                    kb.matrix.rows!=matrix.rows || kb.matrix.cols!=matrix.cols ||
                    kb.matrix.row_bytes!=matrix.row_bytes || kb.count!=plan.routed_count;
            }
        }
        const Matrix& down_mat=plan.routed_down_bank;
        if (down_mat.data && expert_kquant_k16_eligible(down_mat.kind,2,down_mat.rows,down_mat.cols)) {
            const size_t mat_bytes=down_mat.rows*down_mat.row_bytes;
            const bool k16_allowed=k16_on && plan.pack_kquant_down &&
                reinterpret_cast<uintptr_t>(down_mat.data)%16==0 &&
                scratch!=d.allocations.end() && scratch->second>=mat_bytes &&
                !soa_range_overlaps_any(d,down_mat.data,plan.routed_count*mat_bytes);
            const auto kins=k16_banks.emplace(down_mat.data,K16Bank{down_mat,1u,plan.routed_count,!k16_allowed});
            K16Bank& kb=kins.first->second;
            kb.blocked|=!k16_allowed || kb.role_group!=1u || kb.matrix.kind!=down_mat.kind ||
                kb.matrix.rows!=down_mat.rows || kb.matrix.cols!=down_mat.cols ||
                kb.matrix.row_bytes!=down_mat.row_bytes || kb.count!=plan.routed_count;
        }
    }
    // Down and shared weights keep their native readers for lattice IQ banks; for both lattice IQ
    // and K16 banks, block any incompatible alias (shared experts, hybrid plans, cross-role,
    // mismatched kind/shape/stride, or misaligned sub-range overlap).
    for (const auto& item:d.resident) {
        const ResidentMoe& plan=*item.second;
        for (size_t index=0;index<plan.weights.size();++index) {
            const uint8_t* ptr=plan.weights[index].data;
            if (!ptr) continue;
            const Matrix& wm = plan.weights[index];
            const bool is_shared_or_other = plan.hybrid || index>=plan.experts*3;
            const size_t expected_rg = (index%3==2) ? 1u : 0u;
            const size_t wbytes = wm.rows * wm.row_bytes;
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr), p1 = p0 + wbytes;
            for (auto& bv : banks) {
                const size_t bv_mat_bytes = bv.second.matrix.rows * bv.second.matrix.row_bytes;
                const uintptr_t b0 = reinterpret_cast<uintptr_t>(bv.first);
                const uintptr_t b1 = b0 + bv.second.count * bv_mat_bytes;
                if (p0 < b1 && b0 < p1) {
                    const bool compatible_slice =
                        !is_shared_or_other &&
                        expected_rg == 0u &&
                        wm.kind == bv.second.matrix.kind &&
                        wm.rows == bv.second.matrix.rows &&
                        wm.cols == bv.second.matrix.cols &&
                        wm.row_bytes == bv.second.matrix.row_bytes &&
                        p0 >= b0 && p1 <= b1 && ((p0 - b0) % bv_mat_bytes) == 0;
                    if (!compatible_slice) {
                        bv.second.blocked = true;
                    }
                }
            }
            for (auto& kv : k16_banks) {
                const size_t kb_mat_bytes = kv.second.matrix.rows * kv.second.matrix.row_bytes;
                const uintptr_t b0 = reinterpret_cast<uintptr_t>(kv.first);
                const uintptr_t b1 = b0 + kv.second.count * kb_mat_bytes;
                if (p0 < b1 && b0 < p1) {
                    const bool compatible_slice =
                        !is_shared_or_other &&
                        kv.second.role_group == expected_rg &&
                        wm.kind == kv.second.matrix.kind &&
                        wm.rows == kv.second.matrix.rows &&
                        wm.cols == kv.second.matrix.cols &&
                        wm.row_bytes == kv.second.matrix.row_bytes &&
                        p0 >= b0 && p1 <= b1 && ((p0 - b0) % kb_mat_bytes) == 0;
                    if (!compatible_slice) {
                        kv.second.blocked = true;
                    }
                }
            }
        }
        for (size_t hr = 0; hr < 3; ++hr) {
            const uint8_t* ptr = plan.half[hr].data;
            if (!ptr) continue;
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t p1 = p0 + plan.half[hr].rows * plan.half[hr].row_bytes;
            for (auto& bv : banks) {
                const uintptr_t b0 = reinterpret_cast<uintptr_t>(bv.first);
                const uintptr_t b1 = b0 + bv.second.count * bv.second.matrix.rows * bv.second.matrix.row_bytes;
                if (p0 < b1 && b0 < p1) bv.second.blocked = true;
            }
            for (auto& kv : k16_banks) {
                const uintptr_t b0 = reinterpret_cast<uintptr_t>(kv.first);
                const uintptr_t b1 = b0 + kv.second.count * kv.second.matrix.rows * kv.second.matrix.row_bytes;
                if (p0 < b1 && b0 < p1) kv.second.blocked = true;
            }
        }
    }
    // Cross-layout collision (exact pointer or overlapping range) between lattice IQ and K16 blocks both.
    for (auto& kv : k16_banks) {
        const uintptr_t k0 = reinterpret_cast<uintptr_t>(kv.first);
        const uintptr_t k1 = k0 + kv.second.count * kv.second.matrix.rows * kv.second.matrix.row_bytes;
        for (auto& bv : banks) {
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(bv.first);
            const uintptr_t b1 = b0 + bv.second.count * bv.second.matrix.rows * bv.second.matrix.row_bytes;
            if (k0 < b1 && b0 < k1) {
                bv.second.blocked = true;
                kv.second.blocked = true;
            }
        }
    }
    // Atomic gate+up pair blocking (transitive across plans sharing a gate/up bank).
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto& item : d.resident) {
            const ResidentMoe& plan = *item.second;
            if (plan.hybrid || !plan.routed_count) continue;
            auto g = k16_banks.find(plan.routed_banks[0].data);
            auto u = k16_banks.find(plan.routed_banks[1].data);
            const bool g_ok = g != k16_banks.end() && !g->second.blocked;
            const bool u_ok = u != k16_banks.end() && !u->second.blocked;
            if (g_ok != u_ok) {
                if (g_ok) { g->second.blocked = true; changed = true; }
                if (u_ok) { u->second.blocked = true; changed = true; }
            }
        }
    }
    // An incompatible or native-only alias prevents conversion, independent of plan order.
    for (const auto& item:banks) if (item.second.blocked) {
        const Bank& bank=item.second;
        const auto old=d.expert_layouts.find(item.first);
        if (old!=d.expert_layouts.end() && (old->second.layout || old->second.packing))
            throw std::runtime_error("an already converted expert bank has a native-only alias");
        d.expert_layouts.emplace(item.first,ExpertBankLayout{bank.matrix.kind,bank.matrix.rows,bank.matrix.cols,bank.count,0});
    }
    for (const auto& item:k16_banks) if (item.second.blocked) {
        const K16Bank& bank=item.second;
        const auto old=d.expert_layouts.find(item.first);
        if (old!=d.expert_layouts.end() && (old->second.layout || old->second.packing))
            throw std::runtime_error("an already converted expert bank has a native-only alias");
        d.expert_layouts.emplace(item.first,ExpertBankLayout{bank.matrix.kind,bank.matrix.rows,bank.matrix.cols,bank.count,0});
    }
    for (auto& item:d.resident) {
        ResidentMoe& plan=*item.second;
        if (plan.hybrid || !plan.routed_count) continue;
        for (size_t role=0;role<2;++role) {
            Matrix bank=plan.routed_banks[role];
            if (expert_soa_eligible(bank.kind,bank.rows,bank.cols)) {
                resident_pack_bank(d,bank,plan.routed_count,plan.workspace,plan.pack_routed);
            } else if (expert_kquant_k16_eligible(bank.kind,role,bank.rows,bank.cols)) {
                const auto ki = k16_banks.find(bank.data);
                const bool en = k16_on && plan.pack_kquant_pairs && ki != k16_banks.end() && !ki->second.blocked;
                resident_pack_kquant_bank(d,bank,role,plan.routed_count,plan.workspace,en);
            }
            for (size_t expert=0;expert<plan.experts;++expert) {
                Matrix& matrix=plan.weights[expert*3+role];
                matrix.layout=matrix.data ? bank.layout : 0;
            }
        }
        if (plan.routed_down_bank.data &&
            expert_kquant_k16_eligible(plan.routed_down_bank.kind,2,plan.routed_down_bank.rows,plan.routed_down_bank.cols)) {
            Matrix bank=plan.routed_down_bank;
            const auto ki = k16_banks.find(bank.data);
            const bool en = k16_on && plan.pack_kquant_down && ki != k16_banks.end() && !ki->second.blocked;
            resident_pack_kquant_bank(d,bank,2,plan.routed_count,plan.workspace,en);
            for (size_t expert=0;expert<plan.experts;++expert) {
                Matrix& matrix=plan.weights[expert*3+2];
                matrix.layout=matrix.data ? bank.layout : 0;
            }
        }
        // The shared group can hold a half expert in table and remain absent in
        // batch_table. Update routed groups alone, preserving both shared meanings.
        std::vector<MoeGroup> groups(plan.experts);
        for (size_t expert=0;expert<plan.experts;++expert)
            groups[expert]={{plan.weights[expert*3],plan.weights[expert*3+1],plan.weights[expert*3+2]},0,0,0};
        const size_t bytes=groups.size()*sizeof(MoeGroup);
        upload(d,plan.table,groups.data(),bytes);
        if (plan.batch_table) upload(d,plan.batch_table,groups.data(),bytes);
    }
    check(hipStreamSynchronize(d.stream));
}

// Prefill experts on RDNA4: device grouping, one host read of the expert counts,
// then exactly sized gate/up and down tile launches. Gate/up stores FP16
// SiLU(gate)*up per grouped row in the gate/up scratch; down scatters per route.
#if defined(__HIPCC__)
// The resident plans' layer: the model's hidden width, expert width and routes per token (Qwen3.8: 2560, 640, ten; fixed at
// compile time in their expert launches).
template<class M> constexpr MoeShape resident_shape{uint32_t(M::hidden),uint32_t(M::ffn),uint32_t(M::top_k)};
// Formats of a group's gate, up and down banks (routed experts share theirs).
inline MoeKinds moe_kinds(const ResidentMoe& plan,size_t group) {
    return {plan.weights[group*3].kind,plan.weights[group*3+1].kind,plan.weights[group*3+2].kind};
}
// The tile list below, built on the device so that the host need not wait for the routing: the
// groups' first rows, then each present group's rows in blocks of moe_block_m, in group order (a
// part's absent groups, the peer's experts, have no weights). `count` receives the number.
// One block of moe_tile_threads threads, each scanning a run of groups.
constexpr unsigned moe_tile_threads=256;
__global__ void __launch_bounds__(moe_tile_threads) moe_device_tiles(const MoeGroup* groups,size_t groups_count,
                                                                   const unsigned* counts,uint32_t* firsts,MoeTile* tiles,
                                                                   unsigned* count) {
    __shared__ unsigned rows[moe_tile_threads],blocks[moe_tile_threads];
    const unsigned t=threadIdx.x,per=unsigned((groups_count+moe_tile_threads-1)/moe_tile_threads);
    const size_t begin=std::min(groups_count,size_t(t)*per),end=std::min(groups_count,begin+per);
    unsigned own_rows=0,own_blocks=0;
    for (size_t group=begin;group<end;++group) {
        own_rows+=counts[group];
        if (groups[group].weights[0].data) own_blocks+=(counts[group]+moe_block_m-1)/moe_block_m;
    }
    rows[t]=own_rows; blocks[t]=own_blocks;
    __syncthreads();
    // Inclusive scans of both, then each thread's exclusive start.
    for (unsigned offset=1;offset<moe_tile_threads;offset*=2) {
        const unsigned r=t>=offset ? rows[t-offset] : 0,b=t>=offset ? blocks[t-offset] : 0;
        __syncthreads();
        rows[t]+=r; blocks[t]+=b;
        __syncthreads();
    }
    unsigned first=rows[t]-own_rows,tile=blocks[t]-own_blocks;
    for (size_t group=begin;group<end;++group) {
        firsts[group]=first; first+=counts[group];
        if (!groups[group].weights[0].data) continue;
        for (unsigned row=0;row<counts[group];row+=moe_block_m) tiles[tile++]=MoeTile{uint32_t(group),row};
    }
    if (t==moe_tile_threads-1) *count=blocks[t];
}
#endif
constexpr size_t prompt_cpu_routes_max=4096;
// Whether a prompt batch's streamed experts of `plan` are gathered by the CPU's workers (banks not page-locked; hybrid_stream_missing).
inline bool prompt_gathered(const Device& d,const ResidentMoe& plan) { return d.slots.host && d.cpu && !plan.mapped[0]; }
// Multi-row CPU expert kernels (gate_pair/triple/quad + down_pair_k/triple_k/quad_k) read each
// expert's weight bank once per up-to-4-row group. Relative to a 1-row expert (1.0), 2..4 rows
// amortize the weight read almost completely and extra rows beyond 4 scale by ~0.22x each.
inline double prompt_cpu_expert_units(size_t rows) {
    if (rows <= 1) return double(rows);
    if (rows <= 4) return 1.0 + 0.04 * double(rows - 1);
    return 1.12 + 0.22 * double(rows - 4);
}
// The experts of `missing` (a batch's rows each in `counts`) the CPU takes instead of the bus: the GPU streams an expert whatever
// its rows, while the CPU amortizes each expert's weight read across up to 4 rows at a time, so those with the fewest rows go to
// the CPU while its cost stays under the gather/stream budget (each cost from the last batches, Device::prompt_stream_ns,
// prompt_gather_ns and prompt_cpu_ns in 1-row expert units). They leave `missing`.
inline std::vector<size_t> prompt_cpu_share(const Device& d,const ResidentMoe& plan,const unsigned* counts,std::vector<size_t>& missing) {
    std::vector<size_t> taken;
    if (!d.prompt_cpu || !d.cpu || !plan.host[0] || missing.empty()) return taken;
    const double stream=d.prompt_stream_ns>0 ? d.prompt_stream_ns : double(expert_slot_bytes(plan))/16.0;
    const double route=d.prompt_cpu_ns>0 ? d.prompt_cpu_ns : 60000.0;
    std::vector<size_t> order(missing);
    std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b) { return counts[a]<counts[b]; });
    // (at most prompt_cpu_routes_max routes a batch: the CPU's buffers and the batch's pinned results stay within some tens of MB)
    size_t routes_taken=0;
    // Banks not page-locked: the CPU's workers gather each streamed expert into pinned memory before the bus takes it, and the CPU's own
    // routes share the same workers. An expert goes to the CPU whenever its multi-row CPU compute cost is cheaper than gathering it.
    auto gathered_rule=[&](const std::vector<size_t>& candidates) {
        const double gather=d.prompt_gather_ns>0 ? d.prompt_gather_ns : double(expert_slot_bytes(plan))/16.0;
        for (size_t expert : candidates) {
            if (route*prompt_cpu_expert_units(counts[expert])>0.9*gather || routes_taken+counts[expert]>prompt_cpu_routes_max) break;
            routes_taken+=counts[expert];
            taken.push_back(expert);
        }
    };
    // Experts the bus takes by DMA (a page-locked layer's, a tier's): the CPU computes the fewest-rowed of them beside the streaming of the
    // rest, while its time stays under its share of what streaming those left takes.
    auto parallel_rule=[&](const std::vector<size_t>& candidates) {
        double cpu=0;
        size_t left=candidates.size();
        for (size_t expert : candidates) {
            const double next=cpu+route*prompt_cpu_expert_units(counts[expert]);
            if (next>d.prompt_scale*stream*double(left-1) || routes_taken+counts[expert]>prompt_cpu_routes_max) break;
            routes_taken+=counts[expert];
            cpu=next; --left; taken.push_back(expert);
        }
    };
    if (prompt_gathered(d,plan) && !plan.tier[0].empty()) {
        // A layer with a host tier: where every expert the batch streams is tiered, nothing is gathered and the bus takes them all by DMA,
        // as a page-locked layer's: the CPU takes its share beside them. Where some are not, the CPU's workers gather those, and a route
        // given to the CPU slows that gather: the gathered rule. (Tiered experts by the parallel rule beside a gather gave the CPU 44-49K
        // routes of a 2,076-token prompt on an RTX 5070 Ti at --vram 5.5, where whole layers gave it 15-18K, and read it 33 % slower.)
        bool all=true;
        for (size_t expert : order) all=all && expert_tiered(plan,expert);
        if (all) parallel_rule(order);
        else gathered_rule(order);
    } else if (prompt_gathered(d,plan)) {
        gathered_rule(order);
    } else {
        parallel_rule(order);
    }
    if (taken.empty()) return taken;
    std::vector<bool> gone(plan.experts,false);
    for (size_t expert : taken) gone[expert]=true;
    missing.erase(std::remove_if(missing.begin(),missing.end(),[&](size_t expert) { return bool(gone[expert]); }),missing.end());
    return taken;
}
// One CPU route's output row (blockIdx.x of `rows`, M::hidden values) to its route's row of the outputs.
template<class M>
__global__ void prompt_cpu_scatter(const float* rows,const int32_t* routes,float* outputs) {
    const float* from=rows+size_t(blockIdx.x)*M::hidden;
    float* to=outputs+size_t(routes[blockIdx.x])*M::hidden;
    for (unsigned i=threadIdx.x;i<M::hidden;i+=256) to[i]=from[i];
}
// (a sample moves the average by at most half or double: one prompt that waited on a contended drive does not set what the next batches take)
inline void prompt_cost(double& average,double sample) {
    average=average>0 ? 0.7*average+0.3*std::clamp(sample,0.5*average,2.0*average) : sample;
}
// Room for `floats` in the pinned prompt buffer (between batches: no copy reads it).
// Pinned memory, or where the system refuses it (a machine short of memory) pageable memory, whose copies the driver stages; null
// when even that is refused: the batch then streams the CPU's experts as well (grouped_expert_prefill).
inline float* prompt_host(Device& d,size_t floats) {
    if (!d.prompt_rows) check(hipEventCreateWithFlags(&d.prompt_rows,hipEventDisableTiming));
    if (d.prompt_host_floats>=floats) return d.prompt_host;
    if (d.prompt_host && d.prompt_host_pinned) check(hipHostFree(d.prompt_host));
    d.prompt_host=nullptr; d.prompt_host_floats=0; d.prompt_host_pinned=false;
    std::vector<float>().swap(d.prompt_pageable);
    void* pinned=nullptr;
    if (hipHostMalloc(&pinned,floats*4,hipHostMallocDefault)==hipSuccess) {
        d.prompt_host=static_cast<float*>(pinned); d.prompt_host_pinned=true;
    } else {
        (void)hipGetLastError();   // (the refusal is not the stream's error)
        try { d.prompt_pageable.resize(floats); }
        catch (const std::bad_alloc&) { return nullptr; }
        d.prompt_host=d.prompt_pageable.data();
    }
    d.prompt_host_floats=floats;
    return d.prompt_host;
}
#if !defined(__HIPCC__)
// moe_device_tiles' lists for the CUDA kernels, the shared expert's group `skip` left out of the tiles (its own list: its format is not the routed
// experts'), the groups' first rows made all the same. The tiles of the groups that have weights now, which are the layer's resident experts: those
// beyond the slots have none until a copy is pointed at.
constexpr unsigned moe_tile_threads_cuda=256;
__global__ void __launch_bounds__(moe_tile_threads_cuda) moe_device_tiles_cuda(const MoeGroup* groups,size_t groups_count,const unsigned* counts,
                                                                              uint32_t* firsts,MoeTile* tiles,unsigned* count,size_t skip) {
    __shared__ unsigned rows[moe_tile_threads_cuda],blocks[moe_tile_threads_cuda];
    const unsigned t=threadIdx.x,per=unsigned((groups_count+moe_tile_threads_cuda-1)/moe_tile_threads_cuda);
    const size_t begin=std::min(groups_count,size_t(t)*per),end=std::min(groups_count,begin+per);
    unsigned own_rows=0,own_blocks=0;
    for (size_t group=begin;group<end;++group) {
        own_rows+=counts[group];
        if (group!=skip && groups[group].weights[0].data) own_blocks+=(counts[group]+moe_block_m-1)/moe_block_m;
    }
    rows[t]=own_rows; blocks[t]=own_blocks;
    __syncthreads();
    for (unsigned offset=1;offset<moe_tile_threads_cuda;offset*=2) {
        const unsigned r=t>=offset ? rows[t-offset] : 0,b=t>=offset ? blocks[t-offset] : 0;
        __syncthreads();
        rows[t]+=r; blocks[t]+=b;
        __syncthreads();
    }
    unsigned first=rows[t]-own_rows,tile=blocks[t]-own_blocks;
    for (size_t group=begin;group<end;++group) {
        firsts[group]=first; first+=counts[group];
        if (group==skip || !groups[group].weights[0].data) continue;
        for (unsigned row=0;row<counts[group];row+=moe_block_m) tiles[tile++]=MoeTile{uint32_t(group),row};
    }
    if (t==moe_tile_threads_cuda-1) *count=blocks[t];
}
// The shared expert's tiles: its rows are all of the batch's, in blocks of moe_block_m.
__global__ void moe_shared_tiles(MoeTile* tiles,size_t group,size_t steps) {
    const size_t tile=size_t(blockIdx.x)*256+threadIdx.x;
    if (tile*moe_block_m<steps) tiles[tile]=MoeTile{uint32_t(group),uint32_t(tile*moe_block_m)};
}
// `download` on a stream of its own: the host waits for the copy, not for what the device's stream has queued since (the stream must have been made
// to wait for the event the bytes follow).
inline void download_side(Device& d,hipStream_t stream,void* host,const void* device,size_t bytes) {
    uint8_t* slot=io_slot(d,bytes);
    check(hipMemcpyAsync(slot,device,bytes,hipMemcpyDeviceToHost,stream));
    check(hipStreamSynchronize(stream));
    std::memcpy(host,slot,bytes);
}
#endif
template<class M>
void grouped_expert_prefill(Device& d,ResidentMoe& plan,MoeGroup* groups,size_t experts,size_t steps,const int32_t* selected,
                            int32_t* positions,unsigned* cursors,const float* input,float* scratch,float* outputs) {
    const ResidentK16State k16 = resident_validate_k16(plan, true, true, "grouped_expert_prefill");
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const size_t routes=steps*(K+1), groups_count=experts+1;
    unsigned* counts=cursors+((experts+2)&~size_t(1));
    uint32_t* firsts=counts+groups_count;
    auto* tiles=reinterpret_cast<MoeTile*>(firsts+((groups_count+1)&~size_t(1)));
    const size_t max_tiles=(routes+moe_block_m-1)/moe_block_m+groups_count;
    if (steps*K*4+(((experts+2)&~size_t(1))+2*groups_count+2)*4+(max_tiles+1)*sizeof(MoeTile)>65536*4)
        throw std::runtime_error("resident MoE grouping scratch overflow");
    resident_clear<<<unsigned((experts+256)/256),256,0,d.stream>>>(groups,cursors,groups_count);
    resident_histogram<M><<<unsigned((routes+255)/256),256,0,d.stream>>>(groups,selected,steps,experts);
    moe_counts<<<unsigned((groups_count+255)/256),256,0,d.stream>>>(groups,groups_count,counts);
#if !defined(__HIPCC__)
    // A hybrid layer's resident experts (and its shared expert) are queued before the host knows the counts: the device builds their tile list, and the
    // host reads the counts, plans the experts beyond the slots and builds their tiles while the GEMMs run, where it waited for the counts with the
    // stream idle after them, then planned and uploaded (a 1.2 ms gap a layer on the first device of two RTX 4090s).
    const bool eager=d.moe_eager && plan.hybrid && !plan.part && !plan.batch_table && plan.weights[experts*3].data && steps>1;
    if (eager) {
        if (!d.counts_event) check(hipEventCreateWithFlags(&d.counts_event,hipEventDisableTiming));
        check(hipEventRecord(d.counts_event,d.stream));
    }
    // (CUDA, a wide batch: the layer's experts beyond the slots that its last batch used most start over the bus now, beside the layer's
    // own work that is still queued ahead of this)
    const bool prestaging=prestage_wanted(d,plan,steps);
    PrestageUse prestage(d,plan,prestaging);   // (undone on every way out: an error leaves no table entry at the region, nor the layer as the prestaged one)
    if (prestaging) prestage_issue(d,plan);
#endif
    phase(d,"moe_group");
#if !defined(__HIPCC__)
    // FP16 product uses routes * ffn halves (Qwen3.8 routes*1280 bytes), then the converted token inputs steps * hidden halves (steps*5120 bytes):
    // within moe_grouped_front floats a row (or, F32 layout, before the outputs).
    auto* product=reinterpret_cast<__half*>(scratch);
    auto* half_input=product+routes*F;
    // (the routed experts on INT8 operands, moe_gemm_cuda_q8.hpp: the token rows' INT8 values and scales after the FP16 inputs, steps * (hidden +
    // hidden / 8) bytes more (Qwen3.8 2880); the products' INT8 rows in the FP16 product rows' bytes)
    auto* q8_input=reinterpret_cast<int8_t*>(half_input+steps*H);
    auto* q8_scales=reinterpret_cast<float*>(q8_input+steps*H);
    constexpr bool q8_has_xsums=((K+1)*F/2+H/2+H/4+2*(H/32))<=moe_grouped_front;
    float* q8_xsums=q8_has_xsums ? q8_scales+steps*(H/32) : nullptr;
    static_assert(((K+1)*F/2+H/2+H/4+H/32)<=moe_grouped_front, "the FP16 and INT8 products and inputs fit a grouped row's front");
    bool q8_ready=false;
    auto q8_inputs=[&]() {
        if (!d.prompt_q8 || q8_ready) return;
        moe_input_q8<M><<<unsigned((steps*(H/32)+7)/8),256,0,d.stream>>>(steps,input,q8_input,q8_scales,q8_xsums);
        q8_ready=true;
    };
    // (the tile lists: the device's from 0, the shared expert's first and the routed experts' after it, the host's from host_base)
    const size_t routed_most=(steps*K+moe_block_m-1)/moe_block_m+experts;
    const size_t shared_tiles=eager ? (steps+moe_block_m-1)/moe_block_m : 0;
    const size_t host_base=eager ? (shared_tiles+routed_most+63)/64*64 : 0;
    auto* built_count=reinterpret_cast<unsigned*>(tiles+host_base+routed_most);   // (the host's list, as long as the routed one at most, then the count)
    if (eager && (host_base+routed_most+2)*sizeof(MoeTile)+steps*K*4+(((experts+2)&~size_t(1))+2*groups_count+2)*4>65536*4)
        throw std::runtime_error("resident MoE grouping scratch overflow");
    const char* phase_gate="res_gate_up",*phase_down="res_down";
    // Banks have one format per role. Separate the final shared-expert
    // tiles so its format cannot inflate the routed Q2 kernel's registers.
    // Whether the resident launch can have a group in the native layout, the gate/up kernel that stages those in shared memory then paying for what
    // it holds (88 registers and 34 KB a block, where the kernel without the staging has 77 and 18 KB): a routed group in a slot or a bank that has
    // data and a gate or up that the SoA packing did not take (hybrid_slots.hpp set_expert, finalize_resident_experts: the plan's mirror of the
    // device table, as the launch will read it). The streamed and prestaged experts are always native (their bytes are the banks' or the staging
    // region's, outside the slots), and so is the shared expert.
    bool resident_native=false;
    for (size_t e=0;e<experts && !resident_native;++e)
        for (size_t role=0;role<2;++role)
            if (plan.weights[e*3+role].data && !plan.weights[e*3+role].layout) resident_native=true;
    auto cuda_launch=[&](const MoeTile* list,size_t start,size_t finish,size_t group,bool native,const unsigned* built=nullptr) {
        if (finish<=start) return;
        // (a tile's 64 product columns, its 128 output columns: Qwen3.8 10 and 20 of them)
        const dim3 gate_grid(unsigned(F/64),unsigned(finish-start),moe_block_m/moe_cuda_m);
        const dim3 down_grid(unsigned(H/128),unsigned(finish-start),moe_block_m/moe_cuda_m);
        // Each format with a compiled decode has its own kernel (moe_cuda_mode): a switch on the kind for every
        // sixteen weights made the generic kernel's prefill about ten times the RDNA4 kernels' a routed row.
        const int gate_kind=plan.weights[group*3].kind, up_kind=plan.weights[group*3+1].kind;
        const int down_kind=plan.weights[group*3+2].kind;
        const bool q8_gate_ok=gate_kind==up_kind && moe_q8_gate_kind(gate_kind) && (!moe_q8_biased(gate_kind) || q8_has_xsums);
        const bool q8_down_ok=moe_q8_down_kind(down_kind);
        bool q8_gate_done=false;
        if (d.prompt_q8 && group==0 && q8_gate_ok && q8_down_ok) {
            q8_inputs();
            auto* rows=reinterpret_cast<uint8_t*>(product);
            const dim3 gate_tiles(unsigned(F/64),unsigned(finish-start)), down_tiles(unsigned(H/128),unsigned(finish-start));
            #define SD_Q8_GATE(kind) case kind: moe_gate_up_q8<M,kind,false><<<gate_tiles,256,0,d.stream>>>(groups,list+start,positions,steps,q8_input,q8_scales,q8_xsums,rows,built); break;
            #define SD_Q8_DOWN(kind) case kind: moe_down_q8<M,kind><<<down_tiles,256,0,d.stream>>>(groups,list+start,positions,rows,outputs,built); break;
            switch (gate_kind) { SD_Q8_GATE(12) SD_Q8_GATE(13) SD_Q8_GATE(14) SD_Q8_GATE(16) SD_Q8_GATE(17) SD_Q8_GATE(18) SD_Q8_GATE(21) SD_Q8_GATE(22) }
            phase(d,phase_gate);
            switch (down_kind) { SD_Q8_DOWN(12) SD_Q8_DOWN(13) SD_Q8_DOWN(14) SD_Q8_DOWN(16) SD_Q8_DOWN(17) SD_Q8_DOWN(18) SD_Q8_DOWN(20) SD_Q8_DOWN(21) SD_Q8_DOWN(22) SD_Q8_DOWN(23) SD_Q8_DOWN(42) }
            phase(d,phase_down);
            #undef SD_Q8_DOWN
            #undef SD_Q8_GATE
            check(hipGetLastError());
            return;
        }
        if (d.prompt_q8 && group==0 && q8_gate_ok && !q8_down_ok && (gate_kind==12 || gate_kind==13 || gate_kind==14)) {
            q8_inputs();
            auto* rows=reinterpret_cast<uint8_t*>(product);
            const dim3 gate_tiles(unsigned(F/64),unsigned(finish-start));
            #define SD_Q8_GATE_HALF(kind) case kind: moe_gate_up_q8<M,kind,true><<<gate_tiles,256,0,d.stream>>>(groups,list+start,positions,steps,q8_input,q8_scales,q8_xsums,rows,built); break;
            switch (gate_kind) { SD_Q8_GATE_HALF(12) SD_Q8_GATE_HALF(13) SD_Q8_GATE_HALF(14) }
            #undef SD_Q8_GATE_HALF
            phase(d,phase_gate);
            q8_gate_done=true;
        }
        // (the K-quants have a compiled decode for down as for gate and up: a routed down of Q5_K or Q6_K, Qwen4's UD-Q4_K_XL)
        const int gate_mode=gate_kind==up_kind ? moe_cuda_gate_mode(gate_kind) : 0, down_mode=moe_cuda_gate_mode(down_kind);
        if (d.moe_pipe<0) { const char* mode=std::getenv("STRAYDOG_MOE_PIPE"); d.moe_pipe=d.mma_f16 && !(mode && std::string(mode)=="0") ? 1 : 0; }
        const bool pipe=d.moe_pipe==1;
        const int gate_only=moe_cuda_gate_mode(gate_kind), up_only=moe_cuda_gate_mode(up_kind);
        const dim3 gate_generic(unsigned(F/64),unsigned(finish-start)), down_generic(unsigned(H/128),unsigned(finish-start));
        // (the staging kernel only for the formats that have it, and only where a group can be native: any other launch is the one kernel)
        #define SD_CUDA_STAGED(mode) (mode==18 || mode==21 || mode==22)
        #define SD_CUDA_GATE(mode) case mode: \
            if (native && SD_CUDA_STAGED(mode)) moe_gate_up_mma<M,mode,mode,true,SD_CUDA_STAGED(mode)><<<mode==42 ? gate_grid : gate_generic,256,0,d.stream>>>( \
                groups,list+start,positions,steps,half_input,product,built); \
            else if (pipe && mode!=42) moe_gate_up_pipe<M,mode,mode,true><<<gate_generic,256,0,d.stream>>>( \
                groups,list+start,positions,steps,half_input,product,built); \
            else moe_gate_up_mma<M,mode,mode,true,false><<<mode==42 ? gate_grid : gate_generic,256,0,d.stream>>>( \
                groups,list+start,positions,steps,half_input,product,built); break;
        #define SD_CUDA_DOWN(mode) case mode: \
            if (pipe && mode!=42) moe_down_pipe<M,mode><<<down_generic,256,0,d.stream>>>(groups,list+start,positions,product,outputs,built); \
            else moe_down_mma<M,mode><<<mode==42 ? down_grid : down_generic,256,0,d.stream>>>(groups,list+start,positions,product,outputs,built); break;
        // (a shared expert's gate and up of two formats, each one with a compiled decode: the pair's kernel; any other pair the generic)
        bool paired=false;
        #define SD_CUDA_PAIR(g,u) if (!paired && gate_only==g && up_only==u) { paired=true; \
            if (pipe) moe_gate_up_pipe<M,g,u,true><<<gate_generic,256,0,d.stream>>>(groups,list+start,positions,steps,half_input,product,built); \
            else moe_gate_up_mma<M,g,u,true><<<gate_generic,256,0,d.stream>>>(groups,list+start,positions,steps,half_input,product,built); }
        #define SD_CUDA_PAIRS(g) SD_CUDA_PAIR(g,12) SD_CUDA_PAIR(g,13) SD_CUDA_PAIR(g,14) SD_CUDA_PAIR(g,23)
        #define SD_CUDA_MODES(X) X(0) X(6) X(8) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42)
        #define SD_CUDA_GATE_MODES(X) SD_CUDA_MODES(X) X(12) X(13) X(14)
        if (!q8_gate_done) {
            if (gate_kind!=up_kind && gate_only && up_only) { SD_CUDA_PAIRS(12) SD_CUDA_PAIRS(13) SD_CUDA_PAIRS(14) SD_CUDA_PAIRS(23) }
            if (!paired) switch (gate_mode) { SD_CUDA_GATE_MODES(SD_CUDA_GATE) }
            phase(d,group==0 ? phase_gate : "shared_gate_up");
        }
        #undef SD_CUDA_PAIRS
        #undef SD_CUDA_PAIR
        switch (down_mode) { SD_CUDA_GATE_MODES(SD_CUDA_DOWN) }
        phase(d,group==0 ? phase_down : "shared_down");
        #undef SD_CUDA_GATE_MODES
        #undef SD_CUDA_MODES
        #undef SD_CUDA_DOWN
        #undef SD_CUDA_GATE
        #undef SD_CUDA_STAGED
        check(hipGetLastError());
    };
    if (eager) {
        // The layer's resident experts and its shared expert: their lists, the groups' first rows and places, the FP16 rows, and the GEMMs, queued.
        moe_device_tiles_cuda<<<1,moe_tile_threads_cuda,0,d.stream>>>(groups,groups_count,counts,firsts,tiles+shared_tiles,built_count,experts);
        moe_shared_tiles<<<unsigned((shared_tiles+255)/256),256,0,d.stream>>>(tiles,experts,steps);
        moe_set_groups<<<unsigned((groups_count+255)/256),256,0,d.stream>>>(groups,groups_count,firsts);
        resident_scatter<M><<<unsigned((routes+255)/256),256,0,d.stream>>>(groups,cursors,selected,steps,experts,positions);
        moe_input_half<<<unsigned((steps*H+1023)/1024),256,0,d.stream>>>(steps*H,input,half_input);
        cuda_launch(tiles+shared_tiles,0,routed_most,0,resident_native,built_count);
        cuda_launch(tiles,0,shared_tiles,experts,true);
    }
#endif
#if !defined(__HIPCC__)
    // A layer-order pass's layer has every expert in its bank: none streams, none is prestaged, none goes to the CPU, and the device's tile list
    // has queued them all above. The host reads the counts only for the slots' statistics: they are copied behind the routing and observed in
    // order once landed (observe_deferred), and the host goes on at once to the next chunk and to the next layer's bank, which then loads while
    // this layer computes. Reading them here kept the host one chunk behind the GPU's routing, so the next layer's bank began loading only as
    // the layer's last chunk computed: an 8000-token prompt on an RTX 5070 Ti PC (UD-IQ2_XS at --vram 9) waited 85 ms at each layer's start,
    // 4.27 of its 9.14 s, with a layer's compute of 82 ms beside it (STRAYDOG_PREFILL_PHASES=2).
    if (eager && plan.layer_prefill) {
        observe_deferred(d,false);
        if (defer_observation(d,plan,counts,groups_count,selected,steps)) { phase(d,"moe_resident"); return; }
    }
#endif
#if defined(__HIPCC__)
    // (a layer-order pass's layer, every expert in its bank, as one all on the device: its counts are observed later, as on CUDA above)
    const bool banked=plan.hybrid && plan.layer_prefill && observation_deferrable(groups_count,steps);
    if (!plan.hybrid || banked) {
        // All on the device: the host queues the experts (and then the peer's half, the next
        // layer) without waiting for this layer's routing.
        auto* tile_count=reinterpret_cast<unsigned*>(tiles+max_tiles);
        moe_device_tiles<<<1,moe_tile_threads,0,d.stream>>>(groups,groups_count,counts,firsts,tiles,tile_count);
        moe_set_groups<<<unsigned((groups_count+255)/256),256,0,d.stream>>>(groups,groups_count,firsts);
        resident_scatter<M><<<unsigned((routes+255)/256),256,0,d.stream>>>(groups,cursors,selected,steps,experts,positions);
        // (a layer part's half of the shared expert runs beside the grouped experts: qwen_parts.hpp)
        const unsigned shared=plan.weights[experts*3].data && !plan.batch_table ? unsigned((steps+moe_block_m-1)/moe_block_m) : 0;
        // FP16 products (routes * ffn halves), then the FP16 token inputs (steps * hidden), within the gate/up scratch.
        auto* product=reinterpret_cast<_Float16*>(scratch);
        auto* half_input=product+routes*F;
        moe_input_half<<<unsigned((steps*H+1023)/1024),256,0,d.stream>>>(steps*H,input,half_input);
        const MoeLayouts routed_layouts{
            k16.gate_up ? MATRIX_LAYOUT_KQUANT_K16 : 0u,
            k16.gate_up ? MATRIX_LAYOUT_KQUANT_K16 : 0u,
            k16.down ? MATRIX_LAYOUT_KQUANT_K16 : 0u,
        };
        moe_expert_launch<H,F,K,true>(d.stream,moe_kinds(plan,0),moe_kinds(plan,experts),groups,tiles,positions,steps,resident_shape<M>,half_input,
                          product,outputs,tile_count,unsigned(max_tiles),shared,routed_layouts);
        check(hipGetLastError());
        if (banked) {
            observe_deferred(d,false);
            defer_observation(d,plan,counts,groups_count,selected,steps);
        }
        return;
    }
#endif
    // (the host's reads of the device: eagerly queued layers read on a stream of their own that waits for the counts alone)
#if defined(__HIPCC__)
    auto read_back=[&](void* host,const void* device,size_t bytes) { download(d,host,device,bytes); };
#else
    if (eager) {
        if (!d.rows_stream) check(hipStreamCreate(&d.rows_stream));
        check(hipStreamWaitEvent(d.rows_stream,d.counts_event,0));
    }
    auto read_back=[&](void* host,const void* device,size_t bytes) {
        if (eager) download_side(d,d.rows_stream,host,device,bytes); else download(d,host,device,bytes);
    };
#endif
    // (observations deferred before this one go first, in order)
    if (!d.deferred.empty()) observe_deferred(d,true);
    std::vector<unsigned> host_counts(groups_count);
    const auto counts_asked=std::chrono::steady_clock::now();
    read_back(host_counts.data(),counts,groups_count*4);
    if (d.phase_on) {
        d.phase_host_counts_ns+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-counts_asked).count());
        ++d.phase_host_layers;
    }
    const size_t tail=plan.hybrid ? std::min(steps,hybrid_prompt_tail) : 0;
    std::vector<int32_t> host_tail(tail*K);
    if (tail) read_back(host_tail.data(),selected+(steps-tail)*K,tail*K*4);
    std::vector<uint32_t> host_firsts(groups_count);
    std::vector<size_t> missing, prestaged;
    std::vector<bool> absent(groups_count,false);
    if (plan.part)
        for (size_t group=0;group<groups_count;++group) absent[group]=plan.weights[group*3].data==nullptr;
    if (plan.batch_table) absent[experts]=true;
    std::vector<size_t> on_cpu;
    if (plan.hybrid) {
        hybrid_observe_batch(plan,host_counts.data(),steps,host_tail.data(),tail,K);
        plan.last_routed.resize(experts);
        for (size_t expert=0;expert<experts;++expert) plan.last_routed[expert]=host_counts[expert]>0;
        for (size_t expert=0;expert<experts;++expert)
            if (!plan.layer_prefill && host_counts[expert] && plan.slot_of[expert]<0) { missing.push_back(expert); absent[expert]=true; }
#if !defined(__HIPCC__)
        // Those prestaged (and still beyond the slots) are computed beside the resident ones: they leave the experts to stream.
        if (prestaging && d.prestage.plan==&plan) {
            std::vector<size_t> rest;
            for (size_t expert : missing) (d.prestage.position[expert]>=0 ? prestaged : rest).push_back(expert);
            missing.swap(rest);
        }
        if (prestaging) plan.last_counts.assign(host_counts.begin(),host_counts.begin()+plan.experts);
#endif
        on_cpu=prompt_cpu_share(d,plan,host_counts.data(),missing);
    }
    // The CPU's routes, expert by expert (before the GPU's work is queued: a download waits for it), and the rows of their tokens
    // (queued before the GPU's work: they come over while the bus takes the experts the other way).
    std::vector<int32_t> cpu_routes;
    std::vector<uint32_t> cpu_experts;   // each CPU route's expert
    float* cpu_rows=nullptr;
    float* cpu_results=nullptr;
    if (!on_cpu.empty()) {
        std::vector<int32_t> chosen(steps*K);
        read_back(chosen.data(),selected,steps*K*4);
        std::vector<std::vector<int32_t>> by_expert(experts);
        std::vector<bool> taken(experts,false);
        for (size_t expert : on_cpu) taken[expert]=true;
        for (size_t route=0;route<steps*K;++route)
            if (taken[size_t(chosen[route])]) by_expert[size_t(chosen[route])].push_back(int32_t(route));
        for (size_t expert : on_cpu) {
            cpu_routes.insert(cpu_routes.end(),by_expert[expert].begin(),by_expert[expert].end());
            cpu_experts.insert(cpu_experts.end(),by_expert[expert].size(),uint32_t(expert));
        }
        const size_t n=cpu_routes.size();
        cpu_rows=prompt_host(d,steps*H+n*(H+1));
        if (cpu_rows) {
            cpu_results=cpu_rows+steps*H;
            std::memcpy(cpu_results+n*H,cpu_routes.data(),n*4);
#if defined(__HIPCC__)
            check(hipMemcpyAsync(cpu_rows,input,steps*H*4,hipMemcpyDeviceToHost,d.stream));
            check(hipEventRecord(d.prompt_rows,d.stream));
#else
            // (the rows are final: the counts' download above waited for the work that made them. Their copy on a stream of its own leaves the
            // GEMMs, which are queued on the device's stream next, to start at once: a wide batch's rows are 42 MB, 2 ms of the bus)
            if (!d.rows_stream) check(hipStreamCreate(&d.rows_stream));
            check(hipMemcpyAsync(cpu_rows,input,steps*H*4,hipMemcpyDeviceToHost,d.rows_stream));
            check(hipEventRecord(d.prompt_rows,d.rows_stream));
#endif
        } else {
            // (no host memory for the rows: the CPU's experts are streamed with the rest)
            missing.insert(missing.end(),on_cpu.begin(),on_cpu.end());
            std::sort(missing.begin(),missing.end());
            on_cpu.clear(); cpu_routes.clear(); cpu_experts.clear();
        }
    }
    size_t first=0;
    for (size_t group=0;group<groups_count;++group) { host_firsts[group]=uint32_t(first); first+=host_counts[group]; }
    if (first!=routes) throw std::runtime_error("inconsistent Straydog expert grouping");
    // Resident groups (and the shared expert) first; then each streamed expert's tiles in order.
    std::vector<MoeTile> host_tiles;
    host_tiles.reserve(max_tiles);
    auto add=[&](size_t group) {
        for (size_t row=0;row<host_counts[group];row+=moe_block_m) host_tiles.push_back({uint32_t(group),uint32_t(row)});
    };
#if !defined(__HIPCC__)
    if (!eager)   // (an eagerly queued layer's resident experts have their tiles from the device)
#endif
    for (size_t group=0;group<groups_count;++group) if (!absent[group]) add(group);
    const size_t resident_tiles=host_tiles.size();
    for (size_t expert : prestaged) add(expert);
    const size_t prestaged_end=host_tiles.size();
    // (a pageable layer's tiered experts first: hybrid_stream_missing copies them by DMA and gathers only the chunks after them)
    if (!plan.mapped[0] && !plan.tier[0].empty())
        std::stable_partition(missing.begin(),missing.end(),[&](size_t expert) { return expert_tiered(plan,expert); });
    // (then those the CPU's workers gathered ahead while the last layer ran, in the order they lie in their mirror: pregather_start)
    if (const std::vector<int32_t>* ahead=plan.hybrid ? pregather_held(d,plan) : nullptr) {
        auto rest=std::find_if(missing.begin(),missing.end(),[&](size_t expert) { return !expert_tiered(plan,expert); });
        std::stable_partition(rest,missing.end(),[&](size_t expert) { return (*ahead)[expert]>=0; });
    }
    std::vector<size_t> offsets{prestaged_end};
    for (size_t expert : missing) { add(expert); offsets.push_back(host_tiles.size()); }
    if (host_tiles.size()>max_tiles) throw std::runtime_error("inconsistent Straydog expert grouping");
#if defined(__HIPCC__)
    upload(d,firsts,host_firsts.data(),groups_count*4);
    if (!host_tiles.empty()) upload(d,tiles,host_tiles.data(),host_tiles.size()*sizeof(MoeTile));
    moe_set_groups<<<unsigned((groups_count+255)/256),256,0,d.stream>>>(groups,groups_count,firsts);
    resident_scatter<M><<<unsigned((routes+255)/256),256,0,d.stream>>>(groups,cursors,selected,steps,experts,positions);
    auto* product=reinterpret_cast<_Float16*>(scratch);
    // FP16 product uses routes * ffn halves, then the converted token inputs steps * hidden halves: both fit before the outputs
    // (Qwen3.8: routes*1280 and steps*5120 bytes, of routes*7680 from scratch).
    auto* half_input=product+routes*F;
    moe_input_half<<<unsigned((steps*H+1023)/1024),256,0,d.stream>>>(steps*H,input,half_input);
#else
    if (host_tiles.size()>(eager ? routed_most : max_tiles)) throw std::runtime_error("inconsistent Straydog expert grouping");
    if (!host_tiles.empty()) upload(d,tiles+host_base,host_tiles.data(),host_tiles.size()*sizeof(MoeTile));
    if (!eager) {
        upload(d,firsts,host_firsts.data(),groups_count*4);
        moe_set_groups<<<unsigned((groups_count+255)/256),256,0,d.stream>>>(groups,groups_count,firsts);
        resident_scatter<M><<<unsigned((routes+255)/256),256,0,d.stream>>>(groups,cursors,selected,steps,experts,positions);
        moe_input_half<<<unsigned((steps*H+1023)/1024),256,0,d.stream>>>(steps*H,input,half_input);
    }
#endif
    phase(d,"moe_hostgap");
    if (d.phase_on) { d.phase_prestage_used+=prestaged.size(); d.phase_streamed+=missing.size(); d.phase_missing_layers+=missing.empty() ? 0 : 1;
                      d.phase_cpu_routes+=cpu_routes.size(); d.phase_bus_bytes+=(missing.size()+prestaged.size()*0)*expert_slot_bytes(plan);
                      for (size_t group=0;group<experts;++group) if (!absent[group]) d.phase_routes[0]+=host_counts[group];
                      for (size_t expert : prestaged) d.phase_routes[1]+=host_counts[expert];
                      for (size_t expert : missing) d.phase_routes[2]+=host_counts[expert];
                      d.phase_routes[3]+=cpu_routes.size(); }
#if defined(__HIPCC__)
    const char* phase_gate="res_gate_up",*phase_down="res_down";
#endif
    auto launch=[&](size_t begin,size_t end) {
        if (end<=begin) return;
#if defined(__HIPCC__)
        // The resident list ends with the shared expert's tiles.
        const unsigned shared=begin==0 && end==resident_tiles && !absent[experts] ?
            unsigned((host_counts[experts]+moe_block_m-1)/moe_block_m) : 0;
        const MoeLayouts routed_layouts{
            k16.gate_up ? MATRIX_LAYOUT_KQUANT_K16 : 0u,
            k16.gate_up ? MATRIX_LAYOUT_KQUANT_K16 : 0u,
            k16.down ? MATRIX_LAYOUT_KQUANT_K16 : 0u,
        };
        moe_expert_launch<H,F,K,true>(d.stream,moe_kinds(plan,0),moe_kinds(plan,experts),groups,tiles+begin,positions,steps,resident_shape<M>,half_input,
                          product,outputs,nullptr,unsigned(end-begin),shared,routed_layouts);
#else
        if (begin==0 && end==resident_tiles) {
            const size_t shared_begin=end-(host_counts[experts]+moe_block_m-1)/moe_block_m;
            cuda_launch(tiles+host_base,begin,shared_begin,0,resident_native);
            cuda_launch(tiles+host_base,shared_begin,end,experts,true);
        } else cuda_launch(tiles+host_base,begin,end,0,true);
#endif
        check(hipGetLastError());
    };
    launch(0,resident_tiles);
    phase(d,"moe_resident");
#if !defined(__HIPCC__)
    if (!prestaged.empty()) {
        // (the copies are asked for ahead on the copy stream: the GEMMs of the experts they hold wait for them, and for nothing else)
        check(hipStreamWaitEvent(d.stream,d.prestage.event,0));
        phase(d,"pre_wait");
        prestage.point(prestaged);
        phase_gate="pre_gate_up"; phase_down="pre_down";
        launch(resident_tiles,prestaged_end);
        phase(d,"moe_prestaged");
    }
#endif
    // Meanwhile the CPU computes its routes (one row a route, weight 1: the combine weighs them) overlapped with copy-stream DMAs,
    // and their outputs scatter through the gate/up scratch only after all GPU GEMMs have been queued on d.stream.
    uint64_t cpu_ns=0,compute_ns=0;
    auto cpu_compute=[&]() {
        const size_t n=cpu_routes.size();
        if (!n) return;
        BankReading reading(d);   // (the CPU's workers read the banks' bytes below: sd_hybrid_repoint waits)
        const auto began=std::chrono::steady_clock::now();
        check(hipEventSynchronize(d.prompt_rows));
        const auto computing=std::chrono::steady_clock::now();
        std::vector<const uint8_t*> gate(n),up(n),down(n);
        std::vector<const float*> xs(n);
        std::vector<float*> outs(n);
        std::vector<float> weights(n,1.0f);
        std::vector<uint32_t> counts(n,1);
        for (size_t i=0;i<n;++i) {
            const size_t expert=cpu_experts[i];
            gate[i]=expert_host(plan,0,expert);
            up[i]=expert_host(plan,1,expert);
            down[i]=expert_host(plan,2,expert);
            xs[i]=cpu_rows+size_t(cpu_routes[i])/K*H;
            outs[i]=cpu_results+i*H;
        }
        const int kinds[3]={plan.weights[0].kind,plan.weights[1].kind,plan.weights[2].kind};
        if (sd_cpu_experts_run_prompt(d.cpu,kinds,uint32_t(n),counts.data(),gate.data(),up.data(),down.data(),weights.data(),H,F,
                                    xs.data(),outs.data()))
            throw std::runtime_error(std::string("Straydog CPU experts: ")+sd_cpu_error());
        const auto done=std::chrono::steady_clock::now();
        cpu_ns=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(done-began).count());
        if (d.phase_on) d.phase_host_cpu_ns+=cpu_ns;
        compute_ns=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(done-computing).count());
        d.prompt_cpu_routes+=n;
    };
    auto cpu_scatter=[&]() {
        const size_t n=cpu_routes.size();
        if (!n) return;
        // (the scratch before the outputs, the GPU's GEMMs done with it: a staged row and its route each)
        const size_t room=size_t(outputs-scratch)/(H+1);
        const auto* routes_host=reinterpret_cast<const int32_t*>(cpu_results+n*H);
        for (size_t at=0;at<n;at+=room) {
            const size_t part=std::min(room,n-at);
            auto* staged_routes=reinterpret_cast<int32_t*>(scratch+part*H);
            check(hipMemcpyAsync(scratch,cpu_results+at*H,part*H*4,hipMemcpyHostToDevice,d.stream));
            check(hipMemcpyAsync(staged_routes,routes_host+at,part*4,hipMemcpyHostToDevice,d.stream));
            prompt_cpu_scatter<M><<<unsigned(part),256,0,d.stream>>>(scratch,staged_routes,outputs);
            check(hipGetLastError());
        }
        phase(d,"moe_cpu_scatter");
    };
    phase_gate="str_gate_up"; phase_down="str_down";
    const uint64_t stream_ns=hybrid_stream_missing(d,plan,missing,[&](size_t begin,size_t count) { launch(offsets[begin],offsets[begin+count]); },
                                                   cpu_compute,cpu_scatter);
#if !defined(__HIPCC__)
    prestage.end();
#endif
    // A streamed expert's cost is learned where the bus takes them all: a layer that gathers waits for its gathers too, and its time is not
    // the bus's (after a 58K-token prompt whose gathers fought a cold drive, an RTX 5070 Ti at --vram 5.5 gave the CPU ~370 experts a layer of
    // the next 765-token batch, 174 ms a layer)
    const bool gathered=prompt_gathered(d,plan) && std::any_of(missing.begin(),missing.end(),[&](size_t expert) { return !expert_tiered(plan,expert); });
    if (missing.size()>=16 && !gathered) prompt_cost(d.prompt_stream_ns,double(stream_ns)/double(missing.size()));
    if (cpu_routes.size()>=16) {
        double cpu_units=0;
        for (size_t expert : on_cpu) cpu_units+=prompt_cpu_expert_units(host_counts[expert]);
        if (cpu_units>0) prompt_cost(d.prompt_cpu_ns,double(compute_ns)/cpu_units);
    }
    // A route's cost is learned only from routes the CPU computed: one learned while the model's pages were still on the drive (the
    // warm-up after a start, 0.74-0.91 ms a route on an RTX 5070 Ti PC, 0.03-0.17 ms once they are in memory) kept the CPU out of every
    // later batch, whose experts all streamed. A layer that streamed experts while the CPU took none moves the cost a tenth lower, so
    // that the CPU takes routes again within a batch's layers and the cost is measured anew. Not below four fifths of what streaming an
    // expert costs (its gather where the CPU's workers gather it, else the bus's): there the CPU takes only experts of one row, so a CPU
    // that is slow indeed loses at most a few of those before its cost is measured up again.
    else if (cpu_routes.empty() && !missing.empty() && d.prompt_cpu && d.cpu && d.prompt_cpu_ns>0) {
        const double gather=d.prompt_gather_ns>0 ? d.prompt_gather_ns : double(expert_slot_bytes(plan))/16.0;
        const double stream=d.prompt_stream_ns>0 ? d.prompt_stream_ns : double(expert_slot_bytes(plan))/16.0;
        const double floor=0.8*(prompt_gathered(d,plan) ? gather : stream);
        if (d.prompt_cpu_ns>floor) d.prompt_cpu_ns=std::max(floor,0.9*d.prompt_cpu_ns);
    }
    // The share moves toward the CPU finishing at nine tenths of the GPU's time (a CPU that took everything finished last); a gathered
    // layer's CPU time is its gathers' too, and its share is set otherwise (prompt_cpu_share).
    if (!cpu_routes.empty() && (!prompt_gathered(d,plan) || !plan.tier[0].empty())) {
        const double ratio=stream_ns ? double(cpu_ns)/double(stream_ns) : 2.0;
        d.prompt_scale=std::clamp(d.prompt_scale*std::clamp(0.9/ratio,0.6,1.2),0.05,2.0);
    }

    // Host vectors reach the device through the staging arena, so resident experts need no wait
    // here and the caller can queue the next work (the peer's half, the next layer) at once.
    // A layer-order pass's layer has every expert in its bank and streams none, prestages none and gives the CPU none: nothing of the host's
    // is read by the work queued, so the host goes on at once, to the next chunk and to the next layer's bank, which loads while this layer
    // computes (a pool of two banks, load_prefill_bank). Waiting here had the host behind the GPU at every chunk: an 8000-token prompt on an
    // RTX 5070 Ti (UD-IQ2_XS, 29 layers copied) kept the GPU waiting at a span's start for 4.33 of 7.80 s with two banks as with one.
    const bool behind=plan.layer_prefill && missing.empty() && prestaged.empty() && cpu_routes.empty();
    if (plan.hybrid && !behind) check(hipStreamSynchronize(d.stream));
#if !defined(__HIPCC__)
    // (the device's tile list against the plan's needs the stream idle: not checked behind a layer-order pass's layer, whose groups are all
    // in its bank, as the device's list has them)
    if (eager && !behind) {
        // (the stream is idle: the device's tile list is read back and must be the one the plan implies, the resident groups' tiles)
        unsigned built=0;
        download(d,&built,built_count,4);
        size_t expected=0;
        for (size_t group=0;group<experts;++group) if (!absent[group]) expected+=(host_counts[group]+moe_block_m-1)/moe_block_m;
        if (built!=expected) throw std::runtime_error("inconsistent Straydog expert grouping: the device's tiles are not the resident experts'");
    }
#endif
}

// moe_combine for per-token blocks of M::top_k + 1 expert outputs (the routed ones, then shared).
// moe_combine_blocks followed by the decoder residual update: token t adds
// mixed[t*stride + hidden + s] times its combined row to stream s of hidden row t (4 x hidden).
template<class M>
__global__ void moe_combine_residual(const float* outputs,const float* probabilities,const float* mixed,size_t stride,
                                     float* hidden,const E2BatchMeta* e2_meta=nullptr) {
    constexpr size_t K = M::top_k, H = M::hidden;
    const size_t index=size_t(blockIdx.x)*256+threadIdx.x,token=blockIdx.y;
    if (index>=4*H || (e2_meta && token>=size_t(e2_meta->total_steps))) return;
    const size_t col=index%H;
    float sum=0;
    for (size_t expert=0;expert<K;++expert)
        sum+=probabilities[token*(K+1)+expert]*outputs[(token*(K+1)+expert)*H+col];
    const float combined=sum+probabilities[token*(K+1)+K]*outputs[(token*(K+1)+K)*H+col];
    hidden[token*4*H+index]+=mixed[token*stride+H+index/H]*combined;
}
// Up to eight decode tokens (HyperConnection rows input_stride apart: hidden inputs
// then the four stream mixes) with the one-token arithmetic: every kernel takes
// all tokens, the expert GEMVs per token, and the result is added to hidden rows.
// The tokens' workspace: the gate and up rows (2 x ffn a route), the products (ffn a route), the outputs (hidden a route),
// the probabilities (top_k + 1 a token), the routes' places and the top_k a token.
template<class M>
TokenMoe token_moe(Device& d,void* handle,size_t tokens) {
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    auto found=d.resident.find(handle);
    bool hybrid_ok = found != d.resident.end() && !found->second->hybrid;
    if (found != d.resident.end() && found->second->hybrid) {
        const auto& p = *found->second;
        hybrid_ok = p.experts > 0;
        for (size_t e = 0; hybrid_ok && e < p.experts; ++e) hybrid_ok = p.slot_of[e] >= 0;
    }
    constexpr size_t max_tokens = size_t(64);
    if (found==d.resident.end() || !tokens || tokens>max_tokens || tokens>found->second->capacity || !hybrid_ok)
        throw std::runtime_error("invalid resident MoE token batch");
    ResidentMoe& plan=*found->second;
    const size_t routes=tokens*(K+1);
    float* outputs=plan.workspace+routes*2*F+routes*F; float* probabilities=outputs+routes*H;
    return {&plan,static_cast<MoeGroup*>(plan.table),outputs,probabilities,
            reinterpret_cast<int32_t*>(probabilities+tokens*(K+1))+routes};
}
TokenMoe token_moe(Device& d,void* handle,size_t tokens) {
    return with_qwen_model(d.qwen_model,[&](auto m) { return token_moe<decltype(m)>(d,handle,tokens); });
}
// Route the tokens and evaluate every route whose expert this device holds.
template<class M>
void moe_tokens_experts(Device& d,const TokenMoe& moe,size_t tokens,const float* input,size_t input_stride,const E2BatchMeta* e2_meta) {
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const ResidentMoe& plan=*moe.plan;
    const ResidentK16State k16 = resident_validate_k16(plan, true, true, "moe_tokens_experts");
    const size_t experts=plan.experts,routes=tokens*(K+1);
    Matrix projections[2]={plan.weights[(experts+1)*3],plan.weights[(experts+1)*3+1]};
    projections[1].output_offset=experts;   // each token: router scores then mix
    float* gate_up=plan.workspace; float* product=gate_up+routes*2*F;
    // Layers in parts (qwen_parts.hpp): the shared expert's half, gate and up, runs in the router's launch (the same row read;
    // one launch a layer less), the scores after the decode workspace with the gate and up rows' stride.
    const size_t room = tokens <= 4 ? 4 : tokens <= 8 ? 8 : tokens <= 16 ? 16 : tokens <= 32 ? 32 : 64;
    const size_t scores = room * (K + 1) * (2 * F + F + H) + (room > 16 ? 2048 : 512);
    const auto scratch=d.allocations.find(plan.workspace);
    // (Qwen4 alone on one RDNA4 device, its layers whole: the router, the mix and the whole shared expert's gate and up in that launch too,
    //  then the K-quant pairs and down kernels of the layers in parts, which take the shared expert at its whole width)
    bool alone=false;
#if defined(__HIPCC__)
    if constexpr (M::id == Qwen4::id) alone = d.qwen_parts==1 && d.rdna4 && !d.link.peer && plan.shared && !plan.part && !plan.hybrid;
#endif
    const bool together=(d.qwen_parts==2 && plan.half[0].data || alone) && plan.shared && scratch!=d.allocations.end() &&
                        scratch->second/4>=scores+room*(K+1)*2*F;
    const int routed=plan.weights[0].kind;
    const unsigned lanes=together && plan.weights[1].kind==routed && routed!=14 && !plan.mapped[0] && d.q8_wide && d.rdna4 ?
        resident_lanes(plan.weights,0,input,4) : 0;
    // (only the formats it is compiled for: IQ2_XS's experts have others among them)
    bool listed=false;
    for (const int kind : {SD_EXPERT_ROUTED_FORMATS(SD_EXPERT_LISTED)}) listed|=kind==routed;
    const bool paired=listed && lanes>=2 && lanes<=16 && lanes==resident_lanes(plan.weights,1,input,4);
#if defined(__HIPCC__)
    // (the K-quants, 12 and 13, in their GGUF layout: resident_expert_pairs_kq8; the IQ kinds in the SoA layout: resident_expert_pairs_q8)
    const bool k_quant = routed==12 || routed==13;
    bool pairs_q8 = paired && expert_pairs_q8_enabled() && d.expert_q8_scratch && tokens <= expert_q8_rows_most &&
        (routed==16 || routed==17 || routed==18 || routed==21 || routed==22 || k_quant) &&
        plan.weights[0].rows==F && plan.weights[0].cols==H;
    if (pairs_q8) {
        bool found_held = false;
        for (size_t e = 0; e < experts; ++e) {
            const Matrix &g = plan.weights[e*3], &u = plan.weights[e*3+1];
            if (g.data) {
                // (a K-quant row in its GGUF layout must start 16-byte aligned; an IQ kind's SoA layout is aligned whatever its rows' size)
                found_held = (k_quant ? g.row_bytes%16==0 && u.row_bytes%16==0 : g.layout && u.layout) && u.data &&
                    reinterpret_cast<uintptr_t>(g.data)%16==0 && reinterpret_cast<uintptr_t>(u.data)%16==0;
                break;
            }
        }
        pairs_q8 = found_held;
    }
    uint32_t* q8_rows = pairs_q8 ? reinterpret_cast<uint32_t*>(d.expert_q8_scratch + expert_q8_rows_at) : nullptr;
#endif
    bool router_shared_fused = false;
#if defined(__HIPCC__)
    if constexpr (M::id == Qwen4::id) {
        const Matrix& sh_g = plan.weights[experts * 3];
        const Matrix& sh_u = plan.weights[experts * 3 + 1];
        const bool sh_q8 = sh_g.kind == 8 && sh_u.kind == 8;
        const bool sh_q5k = sh_g.kind == 13 && sh_u.kind == 13 &&
            sh_g.row_bytes % 16 == 0 && sh_u.row_bytes % 16 == 0 &&
            reinterpret_cast<uintptr_t>(sh_g.data) % 16 == 0 && reinterpret_cast<uintptr_t>(sh_u.data) % 16 == 0;
        // (every pass up to eight rows, a verification's most: a row's sums are the same whatever the rows beside it, so a pass of drafts
        // or of a copy leaves the bits of one-token decoding; at four, passes of five to eight rows took the unfused router and shared
        // expert, whose sums are in another order, and a copy changed the next turn's answer)
        if (together && pairs_q8 && moe_router_fused_enabled() && !plan.router_bias && !plan.active_mask_dev && tokens >= 1 && tokens <= 64 && experts == 256 &&
            projections[0].kind == 30 && projections[1].kind == 30 && (sh_q8 || sh_q5k) &&
            (sh_g.rows == F / 2 || sh_g.rows == F) && sh_u.rows == sh_g.rows &&
            reinterpret_cast<uintptr_t>(projections[0].data) % 16 == 0 && reinterpret_cast<uintptr_t>(projections[1].data) % 16 == 0 &&
            projections[0].row_bytes % 16 == 0 && projections[1].row_bytes % 16 == 0 &&
            d.stream != d.side_stream && d.stream != d.helper_stream) {
            // 32 blocks for router/mix/top-8 + sh_rows/8 blocks for shared gate/up+SiLU (64 on TP=2, 96 on 1-GPU).
            const unsigned grid_blocks = 32u + unsigned(sh_g.rows / 8);
            uint32_t* br = d.flags + moe_router_barrier_word;
            if (tokens <= 8) {
                const float* in_ptr = input;
                float* sc_ptr = gate_up;
                int32_t* sel_ptr = moe.selected;
                float* prob_ptr = moe.probabilities;
                float* prod_ptr = product;
                if (sh_q8) {
                    switch (tokens) {
                        case 1: moe_qwen4_router_shared<M, 1, 8><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 2: moe_qwen4_router_shared<M, 2, 8><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 3: moe_qwen4_router_shared<M, 3, 8><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 4: moe_qwen4_router_shared<M, 4, 8><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 5: moe_qwen4_router_shared<M, 5, 8><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 6: moe_qwen4_router_shared<M, 6, 8><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 7: moe_qwen4_router_shared<M, 7, 8><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 8: moe_qwen4_router_shared<M, 8, 8><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                    }
                } else {
                    switch (tokens) {
                        case 1: moe_qwen4_router_shared<M, 1, 13><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 2: moe_qwen4_router_shared<M, 2, 13><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 3: moe_qwen4_router_shared<M, 3, 13><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 4: moe_qwen4_router_shared<M, 4, 13><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 5: moe_qwen4_router_shared<M, 5, 13><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 6: moe_qwen4_router_shared<M, 6, 13><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 7: moe_qwen4_router_shared<M, 7, 13><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                        case 8: moe_qwen4_router_shared<M, 8, 13><<<grid_blocks, 256, 0, d.stream>>>(projections[0], projections[1], sh_g, sh_u, in_ptr, input_stride, sc_ptr, sel_ptr, prob_ptr, prod_ptr, q8_rows, br, 0u); break;
                    }
                }
            } else {
                moe_qwen4_quant_inputs_kernel<M><<<unsigned(tokens), 256, 0, d.stream>>>(input, input_stride, q8_rows, uint32_t(tokens), e2_meta);
                const unsigned v_tiles = unsigned((tokens + 7) / 8);
                if (sh_q8) {
                    moe_qwen4_router_shared_wide<M, 8><<<dim3(grid_blocks, v_tiles), 256, 0, d.stream>>>(
                        projections[0], projections[1], sh_g, sh_u, input, input_stride, gate_up, moe.selected, moe.probabilities, product, q8_rows, br, uint32_t(tokens), e2_meta);
                } else {
                    moe_qwen4_router_shared_wide<M, 13><<<dim3(grid_blocks, v_tiles), 256, 0, d.stream>>>(
                        projections[0], projections[1], sh_g, sh_u, input, input_stride, gate_up, moe.selected, moe.probabilities, product, q8_rows, br, uint32_t(tokens), e2_meta);
                }
            }
            check(hipGetLastError());
            router_shared_fused = true;
        }
    }
#endif
    if (router_shared_fused) {
        // Router, mix, Top-8, q8_rows, and shared gate/up+SiLU already computed in moe_qwen4_router_shared.
    } else if (together) {
        Matrix list[4]={projections[0],projections[1],plan.weights[experts*3],plan.weights[experts*3+1]};
        list[0].output_offset=scores; list[1].output_offset=scores+experts;
        list[2].output_offset=K*2*F; list[3].output_offset=K*2*F+F;
        gemv_qwen(d,list,4,input,gate_up,tokens,input_stride,(K+1)*2*F);
#if defined(__HIPCC__)
        resident_route<M><<<unsigned(tokens),256,0,d.stream>>>(gate_up+scores,gate_up+scores+experts,experts,moe.selected,
                                                               moe.probabilities,(K+1)*2*F,(K+1)*2*F,
                                                               q8_rows ? input : nullptr, input_stride, q8_rows, plan.router_bias, plan.active_mask_dev);
#else
        resident_route<M><<<unsigned(tokens),256,0,d.stream>>>(gate_up+scores,gate_up+scores+experts,experts,moe.selected,
                                                               moe.probabilities,(K+1)*2*F,(K+1)*2*F,
                                                               nullptr, 0, nullptr, plan.router_bias, plan.active_mask_dev);
#endif
    } else {
        gemv_qwen(d,projections,2,input,d.output,tokens,input_stride,experts+1);
        resident_route<M><<<unsigned(tokens),256,0,d.stream>>>(d.output,d.output+experts,experts,moe.selected,moe.probabilities,
                                                               experts+1,experts+1, nullptr, 0, nullptr, plan.router_bias, plan.active_mask_dev);
    }
#if defined(__HIPCC__)
    const int down_kind = plan.weights[2].kind;
    // (Q5_K's units and Marlin-K16 banks load as 16-byte words: a held expert's down must start 16-byte aligned)
    bool down_aligned = down_kind != 13 && !k16.down;
    if (!down_aligned)
        for (size_t e = 0; e < experts; ++e) {
            const Matrix& m = plan.weights[e * 3 + 2];
            if (m.data) {
                down_aligned = reinterpret_cast<uintptr_t>(m.data) % 16 == 0 && (k16.down || m.row_bytes % 16 == 0);
                break;
            }
        }
    const Matrix& sh_down = plan.weights[experts * 3 + 2];
    const bool sh_down_ok = (sh_down.kind == 8 || (sh_down.kind == 13 && (down_kind == 13 || down_kind == 14) &&
                             sh_down.cols % 256 == 0 && sh_down.row_bytes % 16 == 0 &&
                             (!sh_down.data || reinterpret_cast<uintptr_t>(sh_down.data) % 16 == 0))) &&
                            sh_down.rows == H && (sh_down.cols == F / 2 || sh_down.cols == F);
    // Defensive bound matching token_moe's decode/verify limit (64 total rows for Qwen4 and Qwen3.8).
    constexpr size_t down_q8_max = size_t(64);
    const bool down_q8 = together && d.rdna4 && d.q8_wide && expert_down_q8_enabled() &&
        tokens >= 1 && tokens <= down_q8_max &&
        !plan.mapped[2] && (down_kind == 20 || down_kind == 42 ||
                            ((down_kind == 13 || down_kind == 14 || down_kind == 18 || down_kind == 22) && F % 256 == 0)) && down_aligned &&
        plan.weights[2].rows == H && plan.weights[2].cols == F && sh_down_ok;
    const size_t q8_prod_bytes = tokens * (K + 1) * (F / 4 + 2 * (F / 32)) * sizeof(uint32_t);
    const bool can_use_q8_stage = d.q8_stage && d.q8_stage_bytes >= q8_prod_bytes &&
                                  d.stream != d.side_stream && d.stream != d.helper_stream;
    const bool grouped_kq8 = [&]() -> bool {
        if constexpr (M::id == Qwen4::id && F % 256 == 0) {
            return tokens >= moe_grouped_decode_min_tokens() && router_shared_fused && pairs_q8 && k_quant && down_q8 &&
                   (down_kind == 13 || down_kind == 14) && d.moe_decode_worklist && can_use_q8_stage &&
                   plan.held_count > 0;
        }
        return false;
    }();
    if (grouped_kq8) {
        if constexpr (M::id == Qwen4::id && F % 256 == 0) {
            const unsigned max_held = unsigned(std::min<size_t>(plan.held_count, tokens * K));
            moe_build_decode_worklist_kernel<M><<<1, 256, 0, d.stream>>>(
                moe.groups, moe.selected, e2_meta, uint32_t(tokens), d.moe_decode_worklist);
            if (k16.gate_up) {
                const dim3 gu_k16_grid(unsigned(F / 64), max_held);
                if (routed == 12)
                    moe_grouped_pairs_kq8_k16<M, 12><<<gu_k16_grid, 256, 0, d.stream>>>(moe.groups, d.moe_decode_worklist, q8_rows, product);
                else
                    moe_grouped_pairs_kq8_k16<M, 13><<<gu_k16_grid, 256, 0, d.stream>>>(moe.groups, d.moe_decode_worklist, q8_rows, product);
            } else {
                const dim3 gu_grid(unsigned(F / 32), max_held);
                if (routed == 12)
                    moe_grouped_pairs_kq8<M, 12><<<gu_grid, 256, 0, d.stream>>>(moe.groups, d.moe_decode_worklist, q8_rows, product);
                else
                    moe_grouped_pairs_kq8<M, 13><<<gu_grid, 256, 0, d.stream>>>(moe.groups, d.moe_decode_worklist, q8_rows, product);
            }
            moe_quantize_products_q8_kernel<M><<<unsigned(tokens), 256, 0, d.stream>>>(
                moe.groups, moe.selected, product, d.moe_decode_worklist, d.q8_stage);
            const unsigned sh_v_tiles = unsigned((tokens + 7) / 8);
            moe_shared_down_wide_kq8<M><<<dim3(unsigned(H / 32), sh_v_tiles), 64, 0, d.stream>>>(
                moe.groups, d.moe_decode_worklist, d.q8_stage, moe.outputs);
            const dim3 dn_grid(unsigned(H / 128), max_held);
            if (k16.down) {
                if (down_kind == 13)
                    moe_grouped_down_kq8_k16<M, 13><<<dn_grid, 256, 0, d.stream>>>(moe.groups, d.moe_decode_worklist, d.q8_stage, moe.outputs);
                else
                    moe_grouped_down_kq8_k16<M, 14><<<dn_grid, 256, 0, d.stream>>>(moe.groups, d.moe_decode_worklist, d.q8_stage, moe.outputs);
            } else {
                if (down_kind == 13)
                    moe_grouped_down_kq8<M, 13><<<dn_grid, 256, 0, d.stream>>>(moe.groups, d.moe_decode_worklist, d.q8_stage, moe.outputs);
                else
                    moe_grouped_down_kq8<M, 14><<<dn_grid, 256, 0, d.stream>>>(moe.groups, d.moe_decode_worklist, d.q8_stage, moe.outputs);
            }
            check(hipGetLastError());
            return;
        }
    }
#endif
#if defined(__HIPCC__)
    const bool use_paired = paired && (pairs_q8 || !k16.gate_up);
#else
    const bool use_paired = paired && !k16.gate_up;
#endif
    if (use_paired) {
        const unsigned shared_cols=router_shared_fused ? 0u : unsigned(plan.weights[experts*3].rows);
#if defined(__HIPCC__)
        if (pairs_q8) {
            const unsigned shared_blocks = shared_cols ? (shared_cols + 255) / 256 : 0u;
            const dim3 grid(unsigned(K * F / 64) + shared_blocks, unsigned(tokens));
            const dim3 kq_grid(unsigned(K * F / 32) + shared_blocks, unsigned(tokens));
            const dim3 kq_k16_grid(unsigned(K * F / 64) + shared_blocks, unsigned(tokens));
            switch (routed) {
                case 16: resident_expert_pairs_q8<M,16><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols); break;
                case 17: resident_expert_pairs_q8<M,17><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols); break;
                case 18: resident_expert_pairs_q8<M,18><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols); break;
                case 21: resident_expert_pairs_q8<M,21><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols); break;
                case 22: resident_expert_pairs_q8<M,22><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols); break;
                case 12:
                    if (k16.gate_up) {
                        if (e2_meta) resident_expert_pairs_kq8_k16<M,12,true><<<kq_k16_grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols,uint32_t(tokens),e2_meta);
                        else resident_expert_pairs_kq8_k16<M,12,false><<<kq_k16_grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols,uint32_t(tokens),nullptr);
                    } else {
                        if (e2_meta) resident_expert_pairs_kq8<M,12,true><<<kq_grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols,uint32_t(tokens),e2_meta);
                        else resident_expert_pairs_kq8<M,12,false><<<kq_grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols,uint32_t(tokens),nullptr);
                    }
                    break;
                case 13:
                    if (k16.gate_up) {
                        if (e2_meta) resident_expert_pairs_kq8_k16<M,13,true><<<kq_k16_grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols,uint32_t(tokens),e2_meta);
                        else resident_expert_pairs_kq8_k16<M,13,false><<<kq_k16_grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols,uint32_t(tokens),nullptr);
                    } else {
                        if (e2_meta) resident_expert_pairs_kq8<M,13,true><<<kq_grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols,uint32_t(tokens),e2_meta);
                        else resident_expert_pairs_kq8<M,13,false><<<kq_grid,256,0,d.stream>>>(moe.groups,moe.selected,q8_rows,gate_up,product,shared_cols,uint32_t(tokens),nullptr);
                    }
                    break;
            }
            check(hipGetLastError());
        } else
#endif
        {
            const unsigned per_route=unsigned((F+16/lanes-1)/(16/lanes));
            const dim3 grid(unsigned((K*size_t(per_route)+(shared_cols+31)/32+7)/8),unsigned(tokens));
            #define SD_EXPERT_PAIRS(format) case format: if (format==14) break; resident_expert_pairs<M,format><<<grid,256,0,d.stream>>>( \
                moe.groups,moe.selected,per_route,lanes,input,input_stride,gate_up,product,shared_cols); break;
            switch (routed) {
                SD_EXPERT_ROUTED_FORMATS(SD_EXPERT_PAIRS)
                default: throw std::runtime_error("invalid Straydog expert pairs");
            }
            #undef SD_EXPERT_PAIRS
            check(hipGetLastError());
        }
    } else {
        bool fused_gu = false;
#if !defined(__HIPCC__)
        fused_gu = resident_expert_kq8_fused_launch<M>(d,plan,moe.groups,moe.selected,input,product,tokens,input_stride,(K+1)*F,together,nullptr,0,nullptr,0);
#endif
        if (!fused_gu) {
            resident_expert_launch<M>(d,plan,moe.groups,moe.selected,false,input,gate_up,tokens,input_stride,(K+1)*2*F,together);
            moe_product<M><<<unsigned((routes*F+255)/256),256,0,d.stream>>>(gate_up,routes,product);
        }
    }
#if defined(__HIPCC__)
    if (down_q8) {
        const dim3 grid(unsigned((K + 1) * (H / 128)), unsigned(tokens));
        switch (down_kind) {
            case 20: resident_expert_down_q8<M,20><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs); break;
            case 42: resident_expert_down_q8<M,42><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs); break;
            case 18: resident_expert_down_q8<M,18><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs); break;
            case 22: resident_expert_down_q8<M,22><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs); break;
            default:
                // (a K-quant's rows are whole blocks of 256: not Qwen3.8's experts, whose 640 columns no K-quant down has)
                if constexpr (F % 256 == 0) {
                    if (k16.down) {
                        if (down_kind == 13) {
                            if (e2_meta) resident_expert_down_kq8_k16<M,13,true><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs,uint32_t(tokens),e2_meta);
                            else resident_expert_down_kq8_k16<M,13,false><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs,uint32_t(tokens),nullptr);
                        } else {
                            if (e2_meta) resident_expert_down_kq8_k16<M,14,true><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs,uint32_t(tokens),e2_meta);
                            else resident_expert_down_kq8_k16<M,14,false><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs,uint32_t(tokens),nullptr);
                        }
                    } else if (down_kind == 13) {
                        if (e2_meta) resident_expert_down_kq8<M,13,true><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs,uint32_t(tokens),e2_meta);
                        else resident_expert_down_kq8<M,13,false><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs,uint32_t(tokens),nullptr);
                    } else {
                        if (e2_meta) resident_expert_down_kq8<M,14,true><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs,uint32_t(tokens),e2_meta);
                        else resident_expert_down_kq8<M,14,false><<<grid,256,0,d.stream>>>(moe.groups,moe.selected,experts,product,moe.outputs,uint32_t(tokens),nullptr);
                    }
                }
                break;
        }
        check(hipGetLastError());
    } else
#else
    if (!resident_expert_down_kq8_launch<M>(d,plan,moe.groups,moe.selected,product,moe.outputs,tokens,(K+1)*F,(K+1)*H,nullptr,0,nullptr,0))
#endif
    resident_expert_launch<M>(d,plan,moe.groups,moe.selected,true,product,moe.outputs,tokens,(K+1)*F,(K+1)*H);
}
void moe_tokens_experts(Device& d,const TokenMoe& moe,size_t tokens,const float* input,size_t input_stride,const E2BatchMeta* e2_meta) {
    with_qwen_model(d.qwen_model,[&](auto m) { moe_tokens_experts<decltype(m)>(d,moe,tokens,input,input_stride,e2_meta); });
}
template<class M>
void resident_moe_tokens(Device& d,void* handle,size_t tokens,const float* input,size_t input_stride,float* hidden,const E2BatchMeta* e2_meta=nullptr) {
    const TokenMoe moe=token_moe<M>(d,handle,tokens);
    if (moe.plan->part) throw std::runtime_error("a resident MoE part needs its peer");
    moe_tokens_experts<M>(d,moe,tokens,input,input_stride,e2_meta);
    moe_combine_residual<M><<<dim3(unsigned(4*M::hidden/256),unsigned(tokens)),256,0,d.stream>>>(moe.outputs,moe.probabilities,input,
                                                                                                   input_stride,hidden,e2_meta);
    check(hipGetLastError());
}

// A device's partial sums, a token's row of M::hidden at a row of the peer link's inbox (peer_row_floats apart).
template<class M>
__global__ void moe_partial(const float* outputs,const float* probabilities,const int32_t* selected,
                            const MoeGroup* groups,size_t steps,bool prefill,float* partial) {
    constexpr size_t H = M::hidden;
    const size_t index=size_t(blockIdx.x)*256+threadIdx.x;
    if (index>=steps*H) return;
    partial[(index/H)*peer_row_floats+index%H]=moe_own_partial<M>(outputs,probabilities,selected,groups,steps,prefill,index/H,index%H);
}
// combined = (partial of device 0 + partial of device 1) + shared; decode adds it to the
// hidden streams (hidden != null, 4 x hidden a token), prefill writes it to `result` (hidden a token). The peer's partial rows are the
// link's inbox rows (peer_row_floats apart).
template<class M>
__global__ void moe_combine_parts(const float* outputs,const float* probabilities,const int32_t* selected,
                                  const MoeGroup* groups,size_t steps,bool prefill,const float* peer,unsigned index,
                                  const float* mixed,size_t stride,float* hidden,float* result) {
    constexpr size_t K = M::top_k, H = M::hidden;
    const size_t i=size_t(blockIdx.x)*256+threadIdx.x,token=blockIdx.y;
    if (i>=(hidden ? 4*H : H) || token>=steps) return;
    const size_t col=i%H;
    const float own=moe_own_partial<M>(outputs,probabilities,selected,groups,steps,prefill,token,col);
    const float other=peer[token*peer_row_floats+col];
    const float* shared=prefill ? outputs+(steps*K+token)*H : outputs+(token*(K+1)+K)*H;
    const float combined=(index==0 ? own+other : other+own)+probabilities[token*(K+1)+K]*shared[col];
    if (hidden) hidden[token*4*H+i]+=mixed[token*stride+H+i/H]*combined;
    else result[token*H+col]=combined;
}
// The owner's MoE for up to eight decode tokens: its peer evaluates the other experts
// (helper_moe_tokens, in the peer's graph) at the same time.
template<class M>
void resident_moe_tokens_parts(Device& d,void* handle,size_t tokens,const float* input,size_t input_stride,float* hidden) {
    const TokenMoe moe=token_moe<M>(d,handle,tokens);
    if (!moe.plan->part || !moe.plan->shared || !d.link.peer) throw std::runtime_error("invalid resident MoE part");
    peer_send_rows(d,input,tokens,M::hidden,input_stride);
    moe_tokens_experts<M>(d,moe,tokens,input,input_stride);
    peer_receive(d);
    moe_combine_parts<M><<<dim3(unsigned(4*M::hidden/256),unsigned(tokens)),256,0,d.stream>>>(moe.outputs,moe.probabilities,moe.selected,moe.groups,
        tokens,false,peer_partials(d.link),d.link.index,input,input_stride,hidden,nullptr);
    check(hipGetLastError());
}
// A decode layer's MoE: the whole plan here, or this device's part with its peer's.
template<class M>
void moe_tokens(Device& d,void* handle,size_t tokens,const float* input,size_t input_stride,float* hidden,const E2BatchMeta* e2_meta) {
    auto found=d.resident.find(handle);
    if (found!=d.resident.end() && found->second->part) resident_moe_tokens_parts<M>(d,handle,tokens,input,input_stride,hidden);
    else resident_moe_tokens<M>(d,handle,tokens,input,input_stride,hidden,e2_meta);
}
void moe_tokens(Device& d,void* handle,size_t tokens,const float* input,size_t input_stride,float* hidden,const E2BatchMeta* e2_meta) {
    with_qwen_model(d.qwen_model,[&](auto m) { moe_tokens<decltype(m)>(d,handle,tokens,input,input_stride,hidden,e2_meta); });
}
// The helper's side for one layer: the owner's rows arrive in this device's inbox and its
// partial sums go straight into the owner's.
template<class M>
void helper_moe_tokens(Device& h,size_t layer,size_t tokens) {
    constexpr size_t H = M::hidden;
    auto found=h.helper_moe.find(layer);
    if (found==h.helper_moe.end() || !h.link.peer) throw std::runtime_error("no resident MoE part helps this layer");
    const TokenMoe moe=token_moe<M>(h,found->second,tokens);
    peer_receive_rows(h);
    moe_tokens_experts<M>(h,moe,tokens,peer_inputs(h.link),peer_row_floats);
    moe_partial<M><<<unsigned((tokens*H+255)/256),256,0,h.stream>>>(moe.outputs,moe.probabilities,moe.selected,
        moe.groups,tokens,false,peer_remote_partials(h.link));
    peer_signal_peer(h);
    check(hipGetLastError());
}
std::vector<void*> helper_dependencies(Device& h,size_t begin,size_t end) {
    std::vector<void*> dependencies{h.link.inbox,h.link.peer_inbox};
    for (size_t layer=begin;layer<end;++layer) {
        auto found=h.helper_moe.find(layer);
        if (found==h.helper_moe.end()) continue;
        const auto& plan=*h.resident.find(found->second)->second;
        dependencies.insert(dependencies.end(),plan.dependencies.begin(),plan.dependencies.end());
        dependencies.push_back(plan.table); dependencies.push_back(plan.workspace);
    }
    return dependencies;
}
// The helper's graph for a span the owner runs: one MoE part per layer that has one.
void helper_span(Device& h,size_t begin,size_t end,size_t tokens) {
    const auto dependencies=helper_dependencies(h,begin,end);
    run_graph(h,"helper-span",dependencies.data(),dependencies.size(),(begin*64+end)*8+tokens,[&]() {
        with_qwen_model(h.qwen_model,[&](auto m) {
            for (size_t layer=begin;layer<end;++layer)
                if (h.helper_moe.count(layer)) helper_moe_tokens<decltype(m)>(h,layer,tokens);
        });
    });
}
// Whether the owner runs [begin, end) with its peer helping: every layer's MoE is a part. (A layer split
// across both devices, DecoderLayer::parts, has no helper: each device runs its part and they add them.)
bool span_has_parts(Device& d,size_t begin,size_t end) {
    bool parts=false;
    for (size_t layer=begin;layer<end;++layer) {
        auto found=d.decoder.find(layer);
        if (found==d.decoder.end()) return false;
        const bool part=d.resident.find(found->second.moe)->second->part && found->second.parts==1;
        if (layer>begin && part!=parts) throw std::runtime_error("a decoder span mixes whole and partial experts");
        parts=part;
    }
    if (parts && (!d.link.peer || !d.link.peer->helper_moe.count(begin)))
        throw std::runtime_error("a resident MoE part has no linked peer");
    return parts;
}
void finish_with_helper(Device& d) {
    Device& h=*d.link.peer;
    on_device(h.ordinal,[&]() { check(hipStreamSynchronize(h.stream)); check(hipStreamSynchronize(h.helper_stream)); });
    check(hipStreamSynchronize(d.stream)); check(hipStreamSynchronize(d.helper_stream));
    peer_settle(d);
}
// A batch's workspace: the gate and up rows (2 x ffn a route; a layer in parts' prompt batch and CUDA's grouped prompt experts: a front
// of moe_compact_gate_up_row or moe_grouped_front floats a row, core.hpp's fixed strides), the products (ffn a route), the outputs (hidden
// a route), the probabilities (top_k + 1 a row), the routes' places, the top_k a row and the grouping scratch.
template<class M>
StepMoe step_moe(Device& d,void* handle,size_t steps) {
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    auto found=d.resident.find(handle);
    if (found==d.resident.end() || !steps || steps>found->second->capacity)
        throw std::runtime_error("invalid resident MoE execution");
    ResidentMoe& plan=*found->second;
    if (plan.hybrid && (steps==1 || !(d.expert_prefill && d.half_gemm)))
        throw std::runtime_error("partially resident experts need the hybrid decoder or the grouped FP16 prefill path");
    if (plan.part && steps>1 && !(d.expert_prefill && d.half_gemm))
        throw std::runtime_error("a resident MoE part needs the grouped FP16 prefill path");
    const size_t experts=plan.experts,routes=steps*(K+1);
    StepMoe moe{};
    moe.plan=&plan; moe.groups=static_cast<MoeGroup*>(plan.batch_table ? plan.batch_table : plan.table);
    // (a layer in parts' prompt batch: the grouped FP16 path's halves in a gate and up scratch of 4800 floats a row, and no F32 product rows)
    const bool compact=plan.part && d.qwen_parts==2 && steps>1;
    // (CUDA's grouped prompt experts: their FP16 and INT8 products and inputs in a front of moe_grouped_front floats a row, the route outputs right
    // after it, where the F32 gate and up rows and products that they never write took routes*1920 floats)
#if !defined(__HIPCC__)
    const bool grouped=!compact && steps>1 && d.expert_prefill && d.half_gemm;
#else
    const bool grouped=false;
#endif
    static_assert(((K+1)*F+H)/2<=moe_compact_gate_up_row, "a layer part's FP16 products and inputs fit its row of the gate and up scratch");
    moe.gate_up=plan.workspace;
    float* product=moe.gate_up+(compact ? steps*moe_compact_gate_up_row : grouped ? steps*moe_grouped_front : routes*2*F);
    moe.outputs=compact || grouped ? product : product+routes*F; moe.probabilities=moe.outputs+routes*H;
    moe.positions=reinterpret_cast<int32_t*>(moe.probabilities+steps*(K+1));
    moe.selected=moe.positions+routes;
    moe.cursors=reinterpret_cast<unsigned*>(moe.selected+steps*K);
    moe.total=moe.cursors+((experts+2)&~size_t(1));
    moe.tiles=reinterpret_cast<MoeTile*>(moe.total+2);
    moe.max_tiles=(routes+15)/16+experts+1;
    if (steps*K*4+((experts+2)&~size_t(1))*4+8+2*moe.max_tiles*sizeof(MoeTile)>65536*4 ||
        steps*H>d.input_capacity || steps*H>d.output_capacity)
        throw std::runtime_error("resident MoE scratch overflow");
    // (the layout's end within the plan's allocation: a workspace sized for the grouped rows does not hold the F32 layout's)
    const auto held=d.allocations.find(plan.workspace);
    if (held!=d.allocations.end() && size_t(reinterpret_cast<float*>(moe.selected)-plan.workspace)+65536>held->second/4)
        throw std::runtime_error("resident MoE workspace too small for the batch's layout");
    return moe;
}
StepMoe step_moe(Device& d,void* handle,size_t steps) {
    return with_qwen_model(d.qwen_model,[&](auto m) { return step_moe<decltype(m)>(d,handle,steps); });
}
// Route `steps` rows and evaluate every route whose expert this device holds.
// The routing of `steps` rows: router, mix and the top_k into moe.selected and moe.probabilities.
template<class M>
void moe_steps_route(Device& d,const StepMoe& moe,size_t steps,const float* source) {
    const ResidentMoe& plan=*moe.plan;
    const size_t experts=plan.experts;
    const Matrix router=plan.weights[(experts+1)*3],mix=plan.weights[(experts+1)*3+1];
    Matrix descriptors[max_batch]{};
    if (steps==1) {
        Matrix projections[2]={router,mix};
        projections[1].output_offset=experts;
        gemv(d,projections,2,source,d.output);
    } else {
        hc_project(d,router,steps,source,d.output,descriptors);
        resident_mix<M><<<unsigned(steps),256,0,d.stream>>>(mix,source,d.output+steps*experts);
    }
    resident_route<M><<<unsigned(steps),256,0,d.stream>>>(d.output,d.output+steps*experts,experts,moe.selected,moe.probabilities,
                                                           0, 1, nullptr, 0, nullptr, plan.router_bias, plan.active_mask_dev);
    phase(d,"moe_router");
}
void moe_steps_route(Device& d,const StepMoe& moe,size_t steps,const float* source) {
    with_qwen_model(d.qwen_model,[&](auto m) { moe_steps_route<decltype(m)>(d,moe,steps,source); });
}
// Every routed row whose expert this device holds, from moe.selected. Only the plan's own
// workspace and table: a helper stream can run it beside the device's other work.
template<class M>
void moe_steps_compute(Device& d,const StepMoe& moe,size_t steps,const float* source) {
    constexpr size_t K = M::top_k, F = M::ffn, H = M::hidden;
    const ResidentMoe& plan=*moe.plan;
    (void)resident_validate_k16(plan, true, true, "moe_steps_compute");
    const size_t experts=plan.experts,routes=steps*(K+1),max_tiles=moe.max_tiles;
    float* gate_up=moe.gate_up; float* product=gate_up+routes*2*F; float* outputs=moe.outputs;
    MoeGroup* groups=moe.groups; MoeTile* tiles=moe.tiles; unsigned* total=moe.total;
    // (the grouped GEMMs' tiles: 64 columns of a gate or up row, of a down row)
    const unsigned gate_columns=unsigned(F/64), down_columns=unsigned(H/64);
    if (steps==1) {
        resident_expert_launch<M>(d,plan,groups,moe.selected,false,source,gate_up);
        moe_product<M><<<unsigned((routes*F+255)/256),256,0,d.stream>>>(gate_up,routes,product);
        resident_expert_launch<M>(d,plan,groups,moe.selected,true,product,outputs);
    } else if (d.expert_prefill && d.half_gemm) {
        grouped_expert_prefill<M>(d,*moe.plan,groups,experts,steps,moe.selected,moe.positions,moe.cursors,source,gate_up,outputs);
    } else {
        resident_clear<<<unsigned((experts+256)/256),256,0,d.stream>>>(groups,moe.cursors,experts+1);
        resident_histogram<M><<<unsigned((routes+255)/256),256,0,d.stream>>>(groups,moe.selected,steps,experts);
        resident_prefix<<<1,1,0,d.stream>>>(groups,experts+1,d.half_gemm,d.gemm_min_batch,tiles,max_tiles,d.rdna4,total);
        resident_scatter<M><<<unsigned((routes+255)/256),256,0,d.stream>>>(groups,moe.cursors,moe.selected,steps,experts,moe.positions);
        if (d.rdna4 && d.half_gemm) {
            grouped_moe_wmma<M,16,true><<<dim3(gate_columns,unsigned(max_tiles),2),128,0,d.stream>>>(groups,tiles,moe.positions,steps,false,source,gate_up,total,2);
            grouped_moe_wmma<M,32,true><<<dim3(gate_columns,unsigned(max_tiles),2),256,0,d.stream>>>(groups,tiles,moe.positions,steps,false,source,gate_up,total);
        }
        grouped_moe<M,true><<<dim3(gate_columns,unsigned(max_tiles),2),256,0,d.stream>>>(groups,tiles+max_tiles,moe.positions,steps,false,source,gate_up,total+1);
        moe_product<M><<<unsigned((routes*F+255)/256),256,0,d.stream>>>(gate_up,routes,product);
        if (d.rdna4 && d.half_gemm) {
            grouped_moe_wmma<M,16,true><<<dim3(down_columns,unsigned(max_tiles),1),128,0,d.stream>>>(groups,tiles,moe.positions,steps,true,product,outputs,total,2);
            grouped_moe_wmma<M,32,true><<<dim3(down_columns,unsigned(max_tiles),1),256,0,d.stream>>>(groups,tiles,moe.positions,steps,true,product,outputs,total);
        }
        grouped_moe<M,true><<<dim3(down_columns,unsigned(max_tiles),1),256,0,d.stream>>>(groups,tiles+max_tiles,moe.positions,steps,true,product,outputs,total+1);
    }
}
void moe_steps_compute(Device& d,const StepMoe& moe,size_t steps,const float* source) {
    with_qwen_model(d.qwen_model,[&](auto m) { moe_steps_compute<decltype(m)>(d,moe,steps,source); });
}
template<class M>
void moe_steps_experts(Device& d,const StepMoe& moe,size_t steps,const float* source) {
    moe_steps_route<M>(d,moe,steps,source);
    moe_steps_compute<M>(d,moe,steps,source);
}
template<class M>
void resident_moe(Device& d,void* handle,size_t steps,const float* input,float* output,bool device_io) {
    constexpr size_t H = M::hidden;
    if (!input || !output) throw std::runtime_error("invalid resident MoE execution");
    const StepMoe moe=step_moe<M>(d,handle,steps);
    if (moe.plan->part) throw std::runtime_error("a resident MoE part needs its peer");
    // Device-resident inputs are read in place and results written straight to the caller.
    const float* source=input;
    if (!device_io) { upload(d,d.input,input,steps*H*4); source=d.input; }
    float* result=device_io ? output : d.output;
    auto submit=[&]() {
        moe_steps_experts<M>(d,moe,steps,source);
        moe_combine<M><<<unsigned((steps*H+255)/256),256,0,d.stream>>>(moe.outputs,moe.probabilities,steps,result);
        check(hipGetLastError());
    };
    std::vector<void*> dependencies=moe.plan->dependencies;
    dependencies.push_back(moe.plan->table); dependencies.push_back(moe.plan->workspace);
    // Multi-token routing reads expert counts on the host, so it is never captured.
    if (!device_io && steps==1)
        run_graph(d,"resident-moe",dependencies.data(),dependencies.size(),steps,submit);
    else submit();
    if (!device_io) download(d,output,d.output,steps*H*4);
}
void resident_moe(Device& d,void* handle,size_t steps,const float* input,float* output,bool device_io) {
    with_qwen_model(d.qwen_model,[&](auto m) { resident_moe<decltype(m)>(d,handle,steps,input,output,device_io); });
}
// Prefill MoE with the peer evaluating the other experts (device rows in and out). Each
// device's grouping reads its expert counts on the host and then queues its experts without
// waiting for them, so the owner's experts (with the shared expert, the larger half) are
// queued first and run while the helper routes and evaluates its own.
template<class M>
void resident_moe_parts(Device& d,void* handle,size_t layer,size_t steps,const float* input,float* output) {
    constexpr size_t K = M::top_k, H = M::hidden;
    const StepMoe moe=step_moe<M>(d,handle,steps);
    if (!moe.plan->part || !moe.plan->shared || !d.link.peer || steps>d.link.rows)
        throw std::runtime_error("invalid resident MoE part");
    Device& h=*d.link.peer;
    auto helper=h.helper_moe.find(layer);
    if (helper==h.helper_moe.end()) throw std::runtime_error("no resident MoE part helps this layer");
    // The owner routes; its top ten go with the rows, so the helper needs no router (and none of
    // the device scratch a router uses) and runs on its helper stream beside its own batch.
    moe_steps_route<M>(d,moe,steps,input);
    check(hipMemcpyAsync(d.link.peer_routes,moe.selected,steps*K*4,hipMemcpyDefault,d.stream));
    check(hipMemcpyAsync(d.link.peer_routes+steps*K,moe.probabilities,steps*(K+1)*4,hipMemcpyDefault,d.stream));
    // (the batch's rows one after another in the helper's input area: its experts read them as the owner's are read, hidden values apart)
    peer_send(d,input,steps,H,H,0,H);
    moe_steps_compute<M>(d,moe,steps,input);
    on_device(h.ordinal,[&]() {
        StreamScope helping(h,h.helper_stream);
        peer_receive_rows(h);
        // A help workspace smaller than the batch takes it in pieces: every row's experts are
        // its own, so the partial sums are those of one pass.
        const ResidentMoe& plan=*h.resident.find(helper->second)->second;
        const int32_t* selected=h.link.routes;
        const float* probabilities=reinterpret_cast<const float*>(h.link.routes+steps*K);
        for (size_t first=0;first<steps;first+=plan.capacity) {
            const size_t count=std::min(plan.capacity,steps-first);
            StepMoe part=step_moe<M>(h,helper->second,count);
            // The piece's routes in the piece's layout: its top_k, then its probabilities.
            check(hipMemcpyAsync(part.selected,selected+first*K,count*K*4,hipMemcpyDeviceToDevice,h.stream));
            check(hipMemcpyAsync(part.probabilities,probabilities+first*(K+1),count*(K+1)*4,hipMemcpyDeviceToDevice,h.stream));
            moe_steps_compute<M>(h,part,count,peer_inputs(h.link)+first*H);
            moe_partial<M><<<unsigned((count*H+255)/256),256,0,h.stream>>>(part.outputs,part.probabilities,part.selected,
                part.groups,count,true,peer_remote_partials(h.link)+first*peer_row_floats);
        }
        peer_signal_peer(h);
        check(hipGetLastError());
    });
    peer_receive(d);
    moe_combine_parts<M><<<dim3(unsigned(H/256),unsigned(steps)),256,0,d.stream>>>(moe.outputs,moe.probabilities,moe.selected,moe.groups,
        steps,true,peer_partials(d.link),d.link.index,nullptr,0,nullptr,output);
    check(hipGetLastError());
    // The owner's rows and the helper's partials each have a peer wait behind them. Both
    // streams must be queued before either is flushed, including the helper's separate stream.
#if !defined(__HIPCC__)
    flush_launches(d);
    on_device(h.ordinal,[&]() {
        StreamScope helping(h,h.helper_stream);
        flush_launches(h);
    });
#endif
}
void resident_moe_parts(Device& d,void* handle,size_t layer,size_t steps,const float* input,float* output) {
    with_qwen_model(d.qwen_model,[&](auto m) { resident_moe_parts<decltype(m)>(d,handle,layer,steps,input,output); });
}
