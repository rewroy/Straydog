// Independent causal QSA with exact positive-float radix top-512 block selection.
__device__ float qsa_rope(float own, float partner, size_t column, size_t position) {
    if (column>=64) return own;
    const float angle=float(position)/powf(1e7f,float(column%32)/32.0f);
    return own*cosf(angle)+(column<32 ? -partner : partner)*sinf(angle);
}

__global__ void qsa_normalize(const float* source, const float* norm, size_t heads, size_t width,
                               size_t stride, size_t position, float* target, const uint32_t* dynamic_position=nullptr) {
    if (dynamic_position) position=*dynamic_position;
    const size_t head=blockIdx.x, token=head/heads, column=threadIdx.x;
    __shared__ float values[256], sums[256];
    const float x=source[head*stride+column]; values[column]=x*norm[column]; sums[column]=x*x;
    __syncthreads();
    for (unsigned offset=unsigned(width/2);offset;offset/=2) {
        if (column<offset) sums[column]+=sums[column+offset];
        __syncthreads();
    }
    const float denominator=sqrtf(sums[0]/float(width)+1e-6f);
    const float own=values[column]/denominator;
    const float partner=column<64 ? values[(column+32)%64]/denominator : 0;
    target[head*width+column]=qsa_rope(own,partner,column,position+token);
}

// A row of a sequence with images: mRoPE's own position for each axis (t, h, w), interleaved over the pairs. Text
// holds one position on all three, which is qsa_rope's angle.
__device__ float qsa_rope_axes(float own, float partner, size_t column, const uint32_t* axes) {
    if (column>=64) return own;
    const size_t pair=column%32;
    const float angle=float(axes[pair%3])/powf(1e7f,float(pair)/32.0f);
    return own*cosf(angle)+(column<32 ? -partner : partner)*sinf(angle);
}

// qsa_normalize over rows whose rope positions come from `axes` (three a row, from the chunk's first): a prefill
// batch of a sequence with images. A prompt without images never launches it.
__global__ void qsa_normalize_axes(const float* source, const float* norm, size_t heads, size_t width,
                                   size_t stride, const uint32_t* axes, float* target) {
    const size_t head=blockIdx.x, token=head/heads, column=threadIdx.x;
    __shared__ float values[256], sums[256];
    const float x=source[head*stride+column]; values[column]=x*norm[column]; sums[column]=x*x;
    __syncthreads();
    for (unsigned offset=unsigned(width/2);offset;offset/=2) {
        if (column<offset) sums[column]+=sums[column+offset];
        __syncthreads();
    }
    const float denominator=sqrtf(sums[0]/float(width)+1e-6f);
    const float own=values[column]/denominator;
    const float partner=column<64 ? values[(column+32)%64]/denominator : 0;
    target[head*width+column]=qsa_rope_axes(own,partner,column,axes+token*3);
}

// The three single-token normalizations of QSA decode in one launch: a block for each query head (width 256, stride 512), then each
// key head, then the four index-query heads (width 128, in place) of a Qwen model's whole layer (M); each block is exactly qsa_normalize's.
__device__ void qsa_normalize_block(const float* source, const float* norm, size_t head, size_t width, size_t stride,
                                    size_t position, float* target, size_t threads) {
    const size_t column=threadIdx.x;
    __shared__ float values[256], sums[256];
    float x=0;
    if (column<threads) { x=source[head*stride+column]; values[column]=x*norm[column]; sums[column]=x*x; }
    __syncthreads();
    for (unsigned offset=unsigned(width/2);offset;offset/=2) {
        if (column<offset) sums[column]+=sums[column+offset];
        __syncthreads();
    }
    if (column>=threads) return;
    const float denominator=sqrtf(sums[0]/float(width)+1e-6f);
    const float own=values[column]/denominator;
    const float partner=column<64 ? values[(column+32)%64]/denominator : 0;
    target[head*width+column]=qsa_rope(own,partner,column,position);
}
template<class M>
__global__ void qsa_normalize_decode(const float* qgate, const float* key, float* iq, const float* qnorm, const float* knorm,
                                     const float* iqnorm, float* target, const uint32_t* position) { SD_KERNEL_ACQUIRE;
    constexpr size_t Q=M::queries, K=M::kvs;
    const size_t block=blockIdx.x, pos=*position;
    if (block<Q) qsa_normalize_block(qgate,qnorm,block,256,512,pos,target,256);
    else if (block<Q+K) qsa_normalize_block(key,knorm,block-Q,256,256,pos,target+Q*256,256);
    else qsa_normalize_block(iq,iqnorm,block-Q-K,128,128,pos,iq,128);
}

// The indexer's rolling history: its last sixteen inputs, a ring by position. A block pools the
// inputs of its four positions; one completed after a rewind (a verification's rejected rows, a
// draft's) still finds its earlier inputs there, which those rows, at most verify_max positions on
// from the last kept one, cannot have overwritten in a ring of four blocks. (Two blocks would not do
// at seven rows: a kept row's input three back lies one ring from the pass's last row.)
constexpr size_t qsa_history = 16;

__global__ void qsa_pool(const float* incoming, const float* history, const float* norm,
                         size_t pool, size_t base, float* blocks, PagedKvDesc paged = {}) {
    SD_KERNEL_ACQUIRE;
    const size_t block=base/4+blockIdx.x, column=threadIdx.x;
    const size_t begin=block*4;
    float x=0;
    for (size_t tap=0;tap<4;++tap) {
        const size_t pos=begin+tap;
        x+=pos<base ? history[(pos%qsa_history)*128+column] : incoming[(pos-base)*128+column];
    }
    x/=4.0f;
    __shared__ float values[128], sums[128]; values[column]=x*norm[column]; sums[column]=x*x;
    __syncthreads();
    for (unsigned offset=64;offset;offset/=2) {
        if (column<offset) sums[column]+=sums[column+offset];
        __syncthreads();
    }
    const float denominator=sqrtf(sums[0]/128.0f+1e-6f);
    const float own=values[column]/denominator;
    const float partner=column<64 ? values[(column+32)%64]/denominator : 0;
    size_t col_stride=pool;
    float* blk_base=paged_idx_col0_mut(blocks,pool,block,paged,col_stride);
    blk_base[column*col_stride]=qsa_rope(own,partner,column,begin);
}

// qsa_pool in a sequence with images: a block turns by the rope position of its first token, whose row of `axes`
// (three a row, from position `first`) may lie in an image or in the batch before.
__global__ void qsa_pool_axes(const float* incoming, const float* history, const float* norm,
                              size_t pool, size_t base, const uint32_t* axes, size_t first, float* blocks,
                              PagedKvDesc paged = {}) {
    SD_KERNEL_ACQUIRE;
    const size_t block=base/4+blockIdx.x, column=threadIdx.x;
    const size_t begin=block*4;
    float x=0;
    for (size_t tap=0;tap<4;++tap) {
        const size_t pos=begin+tap;
        x+=pos<base ? history[(pos%qsa_history)*128+column] : incoming[(pos-base)*128+column];
    }
    x/=4.0f;
    __shared__ float values[128], sums[128]; values[column]=x*norm[column]; sums[column]=x*x;
    __syncthreads();
    for (unsigned offset=64;offset;offset/=2) {
        if (column<offset) sums[column]+=sums[column+offset];
        __syncthreads();
    }
    const float denominator=sqrtf(sums[0]/128.0f+1e-6f);
    const float own=values[column]/denominator;
    const float partner=column<64 ? values[(column+32)%64]/denominator : 0;
    size_t col_stride=pool;
    float* blk_base=paged_idx_col0_mut(blocks,pool,block,paged,col_stride);
    blk_base[column*col_stride]=qsa_rope_axes(own,partner,column,axes+(begin-first)*3);
}

__global__ void qsa_save_history(const float* incoming, size_t base, size_t steps, float* history) {
    const size_t i=threadIdx.x+size_t(blockIdx.x)*256;
    const size_t kept=steps<qsa_history ? steps : qsa_history;
    if (i>=kept*128) return;
    const size_t token=steps-kept+i/128;
    history[((base+token)%qsa_history)*128+i%128]=incoming[token*128+i%128];
}

__global__ void qsa_block_scores(const float* queries, const float* blocks, size_t pool,
                                 size_t base, size_t steps, float* scores, const uint32_t* dynamic_position=nullptr,
                                 size_t query_stride=512, PagedKvDesc paged = {}) { SD_KERNEL_ACQUIRE;
    if (dynamic_position) base=*dynamic_position;
    const size_t token=blockIdx.y, block=size_t(blockIdx.x)*256+threadIdx.x;
    const size_t complete=(base+token+1)/4;
    if (complete<=512 || block>=complete) return;
    size_t col_stride=pool;
    const float* blk_base=paged_idx_col0_const(blocks,pool,block,paged,col_stride);
    float a=0,b=0,c=0,d=0;
    for (size_t col=0;col<128;++col) {
        const float key=blk_base[col*col_stride];
        const float* query=queries+token*query_stride+col;
        a+=key*query[0]; b+=key*query[128]; c+=key*query[256]; d+=key*query[384];
    }
    scores[token*pool+block]=fmaxf(a,0.0f)+fmaxf(b,0.0f)+fmaxf(c,0.0f)+fmaxf(d,0.0f);
}

// Inclusive prefix sum over a 256-thread block (eight waves of 32 lanes).
__device__ unsigned qsa_block_scan(unsigned value, unsigned* waves) {
    const unsigned lane=threadIdx.x%32, wave=threadIdx.x/32;
    for (unsigned offset=1;offset<32;offset*=2) {
        const unsigned other=__shfl_up(value,offset,32);
        if (lane>=offset) value+=other;
    }
    if (lane==31) waves[wave]=value;
    __syncthreads();
    unsigned before=0;
    for (unsigned w=0;w<wave;++w) before+=waves[w];
    __syncthreads();
    return value+before;
}

// H: the layer's (or part's) heads (QwenHeads), whose packed rows come before the selections.
template<class H>
__global__ void qsa_select(const float* scores, size_t pool, size_t base, size_t steps,
                           size_t selected, float* packed, const uint32_t* dynamic_position=nullptr, const unsigned* only=nullptr) {
    if (only && !(only[256] && only[blockIdx.x])) return;   // (the intervals' fallback: the rows they flagged)
    if (dynamic_position) base=*dynamic_position;
    const size_t token=blockIdx.x, position=base+token, complete=(position+1)/4, lane=threadIdx.x;
    const size_t index_start=steps*H::packed;
    float* indices=packed+index_start+token*selected;
    const float* row=scores+token*pool;
    if (complete<=512) {
        // Every causal position is selected, in order.
        for (size_t i=lane;i<=position;i+=256) indices[i]=float(i);
        if (lane==0) packed[index_start+steps*selected+token]=float(position+1);
        return;
    }
    // Radix select of the 512th largest score, eight bits per pass. Each wave keeps
    // its own histogram; a suffix scan finds the bucket holding the 512th value.
    __shared__ unsigned counts[8*256], waves[8], threshold, remaining;
    if (lane==0) { threshold=0; remaining=512; }
    unsigned mask=0;
    for (int shift=24;shift>=0;shift-=8) {
        #pragma unroll
        for (int w=0;w<8;++w) counts[w*256+lane]=0;
        __syncthreads();
        const unsigned prefix=threshold, wanted=remaining;
        unsigned* own=counts+(lane/32)*256;
        for (size_t block=lane;block<complete;block+=256) {
            const unsigned value=__float_as_uint(row[block]);
            if ((value&mask)==prefix) atomicAdd(own+((value>>shift)&255),1u);
        }
        __syncthreads();
        const unsigned bucket=255-unsigned(lane);
        unsigned total=0;
        #pragma unroll
        for (int w=0;w<8;++w) total+=counts[w*256+bucket];
        const unsigned at_least=qsa_block_scan(total,waves);   // values in buckets >= bucket
        if (at_least>=wanted && at_least-total<wanted) {
            threshold=prefix|(bucket<<shift); remaining=wanted-(at_least-total);
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    // Each lane owns a contiguous run of blocks; prefix sums keep block order and
    // take the earliest blocks equal to the threshold, exactly as a serial scan.
    const unsigned prefix=threshold, wanted=remaining;
    const size_t per=(complete+255)/256, first=std::min(complete,lane*per), last=std::min(complete,first+per);
    unsigned greater=0, equal=0;
    for (size_t block=first;block<last;++block) {
        const unsigned value=__float_as_uint(row[block]);
        greater+=value>prefix; equal+=value==prefix;
    }
    const unsigned equal_before=qsa_block_scan(equal,waves)-equal;
    const unsigned take_equal=equal_before>=wanted ? 0u : std::min(equal,wanted-equal_before);
    const unsigned taken=greater+take_equal;
    const unsigned taken_before=qsa_block_scan(taken,waves)-taken;
    size_t out=size_t(taken_before)*4; unsigned equal_seen=0;
    for (size_t block=first;block<last;++block) {
        const unsigned value=__float_as_uint(row[block]);
        bool take=value>prefix;
        if (value==prefix && equal_seen<take_equal) { take=true; ++equal_seen; }
        if (take) {
            #pragma unroll
            for (size_t tap=0;tap<4;++tap) indices[out+tap]=float(block*4+tap);
            out+=4;
        }
    }
    const size_t head=512*4;
    for (size_t i=lane;complete*4+i<=position;i+=256) indices[head+i]=float(complete*4+i);
    if (lane==0) packed[index_start+steps*selected+token]=float(head+position+1-complete*4);
}

// Prefill block scores as a tiled product: 256 threads cover 32 tokens and 128 blocks, each
// thread four tokens, four blocks and the four heads, with keys and queries staged in LDS
// sixteen columns at a time. Every dot product adds its columns in order with the fused
// multiply-adds of qsa_block_scores, so the scores are the same bits.
__global__ void __launch_bounds__(256) qsa_block_scores_tiled(const float* queries, const float* blocks, size_t pool,
                                                              size_t base, size_t steps, float* scores, const unsigned* only = nullptr,
                                                              PagedKvDesc paged = {}) {
    SD_KERNEL_ACQUIRE;
    const size_t first_token = size_t(blockIdx.y) * 32, first_block = size_t(blockIdx.x) * 128;
    const size_t complete = (base + std::min(steps, first_token + 32)) / 4;
    if (complete <= 512 || first_block >= complete) return;
    if (only) {   // (the intervals' fallback: tiles with a row they flagged)
        bool flagged = false;
        if (only[256]) for (unsigned i = 0; i < 32; ++i) flagged |= first_token + i < steps && only[first_token + i];
        if (!flagged) return;
    }
    const size_t col_stride = paged.page_table ? size_t(paged_kv_index_per_page) : pool;
    const float* half_base[2] = {blocks + first_block, blocks + first_block + 64};
    if (paged.page_table) {
        const uint32_t lp0 = uint32_t(first_block >> paged_kv_index_shift);
        const size_t layer_base = size_t(paged.layer_idx) * size_t(paged.total_pages);
        #pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t lp = lp0 + h;
            if (size_t(lp) * paged_kv_index_per_page < complete) {
                int32_t phys = lp < paged.max_pages ? paged.page_table[lp] : -1;
                if (phys < 0) {
                    if (paged.oob_flag) atomicOr(paged.oob_flag, 1u << 2);
                    phys = 0;
                }
                half_base[h] = blocks + (layer_base + size_t(phys)) * size_t(paged_kv_index_page_floats);
            } else {
                half_base[h] = nullptr;
            }
        }
    }
    __shared__ SD_ALIGN(16) float keys[16][128];
    __shared__ SD_ALIGN(16) float query[16][132];   // [column][token * 4 + head], padded against bank conflicts
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32;
    float sums[4][4][4] = {};   // token, head, block
    for (size_t k = 0; k < 128; k += 16) {
        for (unsigned i = t; i < 16 * 128; i += 256) {
            const unsigned b_off = i & 127u;
            const size_t block = first_block + b_off;
            const float* base_ptr = half_base[b_off >> 6];
            keys[i >> 7][b_off] = (block < complete && block < pool && base_ptr)
                ? base_ptr[(k + (i >> 7)) * col_stride + (b_off & 63u)]
                : 0.0f;
        }
        for (unsigned i = t; i < 16 * 128; i += 256) {
            const size_t token = first_token + i / 64;
            query[i % 16][i / 16] = token < steps ? queries[token * 512 + (i / 16 % 4) * 128 + k + i % 16] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned c = 0; c < 16; ++c) {
            const float4 four = *reinterpret_cast<const float4*>(&keys[c][lane * 4]);
            const float key[4] = {four.x, four.y, four.z, four.w};
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const float4 heads = *reinterpret_cast<const float4*>(&query[c][(wave * 4 + i) * 4]);
                const float q[4] = {heads.x, heads.y, heads.z, heads.w};
                #pragma unroll
                for (unsigned h = 0; h < 4; ++h) {
                    #pragma unroll
                    for (unsigned b = 0; b < 4; ++b) sums[i][h][b] = fmaf(key[b], q[h], sums[i][h][b]);
                }
            }
        }
        __syncthreads();
    }
    for (unsigned i = 0; i < 4; ++i) {
        const size_t token = first_token + wave * 4 + i;
        if (token >= steps || (base + token + 1) / 4 <= 512) continue;
        for (unsigned b = 0; b < 4; ++b) {
            const size_t block = first_block + lane * 4 + b;
            if (block < pool)
                scores[token * pool + block] = fmaxf(sums[i][0][b], 0.0f) + fmaxf(sums[i][1][b], 0.0f) +
                                               fmaxf(sums[i][2][b], 0.0f) + fmaxf(sums[i][3][b], 0.0f);
        }
    }
}

__device__ inline unsigned qsa_ballot(bool predicate) {
#if defined(__HIPCC__)
    return unsigned(__ballot(predicate));
#else
    return __ballot_sync(0xffffffffu, predicate);
#endif
}
// qsa_select's selection for a prefill chunk, with each token's row read once: the block keeps
// it in registers, block i * threads + thread as the thread's value i (at most 64: 1024 threads
// cover a 262144-token context, 256 threads 65536 tokens). The same radix passes find the 512th
// value; ballots count the greater and equal values per wave in block order, so the earliest
// equal blocks are taken, in block order, as qsa_select takes them. (A decode or verification pass's few rows, a block each: 1024
// threads; qsa_select's 256 reread a 20K row four times in 41 us.)
constexpr unsigned qsa_select_run = 64;
// (a row's selection, the kernel's body: also qsa_select_finish's for a row too short to take the histogram pass)
template <unsigned threads, class H>
__device__ __forceinline__ void qsa_select_row(const float* scores, size_t pool, size_t base, size_t steps, size_t selected, float* packed,
                                               size_t token) {
    constexpr unsigned waves = threads / 32;
    const size_t position = base + token, complete = (position + 1) / 4;
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32;
    const size_t index_start = steps * H::packed;
    float* indices = packed + index_start + token * selected;
    if (complete <= 512) {
        for (size_t i = t; i <= position; i += threads) indices[i] = float(i);
        if (t == 0) packed[index_start + steps * selected + token] = float(position + 1);
        return;
    }
    const float* row = scores + token * pool;
    const unsigned runs = unsigned((complete + threads - 1) / threads);
    uint32_t values[qsa_select_run];
    #pragma unroll
    for (unsigned i = 0; i < qsa_select_run; ++i) {
        const size_t block = size_t(i) * threads + t;
        values[i] = i < runs && block < complete ? __float_as_uint(row[block]) : 0u;
    }
    __shared__ unsigned counts[waves * 256], partial[waves], threshold, remaining;
    if (t == 0) { threshold = 0; remaining = 512; }
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned i = t; i < waves * 256; i += threads) counts[i] = 0;
        __syncthreads();
        const unsigned prefix = threshold, wanted = remaining;
        unsigned* own = counts + wave * 256;
        #pragma unroll
        for (unsigned i = 0; i < qsa_select_run; ++i)
            if (i < runs && size_t(i) * threads + t < complete && (values[i] & mask) == prefix)
                atomicAdd(own + ((values[i] >> shift) & 255), 1u);
        __syncthreads();
        const unsigned bucket = 255 - (t & 255);
        unsigned total = 0, sum = 0;
        if (t < 256)
            for (unsigned w = 0; w < waves; ++w) total += counts[w * 256 + bucket];
        const unsigned at_least = qsa_rows_scan<waves>(total, partial, sum) + total;   // values in buckets >= bucket
        if (t < 256 && at_least >= wanted && at_least - total < wanted) {
            threshold = prefix | (bucket << shift); remaining = wanted - (at_least - total);
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned prefix = threshold, wanted = remaining;
    // Greater and equal counts per (value, wave), in block order: thread t owns entries 2t and 2t + 1.
    unsigned* greater = counts;
    unsigned* equal = counts + 2 * threads;
    for (unsigned i = t; i < 4 * threads; i += threads) counts[i] = 0;
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < qsa_select_run; ++i) {
        if (i >= runs) break;
        const bool valid = size_t(i) * threads + t < complete;
        const unsigned above = qsa_ballot(valid && values[i] > prefix), same = qsa_ballot(valid && values[i] == prefix);
        if (lane == 0) { greater[i * waves + wave] = __popc(above); equal[i * waves + wave] = __popc(same); }
    }
    __syncthreads();
    const unsigned g0 = greater[2 * t], g1 = greater[2 * t + 1], e0 = equal[2 * t], e1 = equal[2 * t + 1];
    unsigned total = 0;
    const unsigned greater_before = qsa_rows_scan<waves>(g0 + g1, partial, total);
    const unsigned equal_before = qsa_rows_scan<waves>(e0 + e1, partial, total);
    greater[2 * t] = greater_before; greater[2 * t + 1] = greater_before + g0;
    equal[2 * t] = equal_before; equal[2 * t + 1] = equal_before + e0;
    __syncthreads();
    const unsigned below = (1u << lane) - 1;
    #pragma unroll
    for (unsigned i = 0; i < qsa_select_run; ++i) {
        if (i >= runs) break;
        const size_t block = size_t(i) * threads + t;
        const bool valid = block < complete, above = valid && values[i] > prefix, same = valid && values[i] == prefix;
        const unsigned above_mask = qsa_ballot(above), same_mask = qsa_ballot(same);
        if (!above && !same) continue;
        const unsigned equal_seen = equal[i * waves + wave] + __popc(same_mask & below);
        if (same && equal_seen >= wanted) continue;
        const size_t out = size_t(greater[i * waves + wave] + __popc(above_mask & below) + std::min(equal_seen, wanted)) * 4;
        #pragma unroll
        for (size_t tap = 0; tap < 4; ++tap) indices[out + tap] = float(block * 4 + tap);
    }
    const size_t head = 512 * 4;
    for (size_t i = t; complete * 4 + i <= position; i += threads) indices[head + i] = float(complete * 4 + i);
    if (t == 0) packed[index_start + steps * selected + token] = float(head + position + 1 - complete * 4);
}
template <unsigned threads, class H>
__global__ void __launch_bounds__(threads) qsa_select_rows(const float* scores, size_t pool, size_t base, size_t steps,
                                                          size_t selected, float* packed, const uint32_t* dynamic_position = nullptr,
                                                          const unsigned* only = nullptr) { SD_KERNEL_ACQUIRE;
    if (only && !(only[256] && only[blockIdx.x])) return;   // (the intervals' fallback: the rows they flagged)
    if (dynamic_position) base = *dynamic_position;
    qsa_select_row<threads, H>(scores, pool, base, steps, selected, packed, blockIdx.x);
}
// Small-context (complete <= 2048, at most 2 runs of 1024 threads) selection reusing the caller's shared counts[4 * threads],
// partial[waves], threshold and remaining: zero extra shared memory and only two value registers per thread.
template <unsigned threads, class H>
__device__ __forceinline__ void qsa_select_row_small_pos(const float* scores, size_t pool, size_t position, size_t steps, size_t selected, float* packed,
                                                         size_t token, unsigned* counts, unsigned* partial, unsigned& threshold, unsigned& remaining) {
    constexpr unsigned waves = threads / 32;
    const size_t complete = (position + 1) / 4;
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32;
    const size_t index_start = steps * H::packed;
    float* indices = packed + index_start + token * selected;
    if (complete <= 512) {
        for (size_t i = t; i <= position; i += threads) indices[i] = float(i);
        if (t == 0) packed[index_start + steps * selected + token] = float(position + 1);
        return;
    }
    const float* row = scores + token * pool;
    const unsigned runs = unsigned((complete + threads - 1) / threads);
    uint32_t values[2];
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const size_t block = size_t(i) * threads + t;
        values[i] = i < runs && block < complete ? __float_as_uint(row[block]) : 0u;
    }
    if (t == 0) { threshold = 0; remaining = 512; }
    unsigned mask = 0;
    constexpr unsigned subhists = (4 * threads) / 256;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned i = t; i < subhists * 256; i += threads) counts[i] = 0;
        __syncthreads();
        const unsigned prefix = threshold, wanted = remaining;
        unsigned* own = counts + (wave % subhists) * 256;
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i)
            if (i < runs && size_t(i) * threads + t < complete && (values[i] & mask) == prefix)
                atomicAdd(own + ((values[i] >> shift) & 255), 1u);
        __syncthreads();
        const unsigned bucket = 255 - (t & 255);
        unsigned total = 0, sum = 0;
        if (t < 256)
            for (unsigned w = 0; w < subhists; ++w) total += counts[w * 256 + bucket];
        const unsigned at_least = qsa_rows_scan<waves>(total, partial, sum) + total;
        if (t < 256 && at_least >= wanted && at_least - total < wanted) {
            threshold = prefix | (bucket << shift); remaining = wanted - (at_least - total);
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned prefix = threshold, wanted = remaining;
    unsigned* greater = counts;
    unsigned* equal = counts + 2 * threads;
    for (unsigned i = t; i < 4 * threads; i += threads) counts[i] = 0;
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        if (i >= runs) break;
        const bool valid = size_t(i) * threads + t < complete;
        const unsigned above = qsa_ballot(valid && values[i] > prefix), same = qsa_ballot(valid && values[i] == prefix);
        if (lane == 0) { greater[i * waves + wave] = __popc(above); equal[i * waves + wave] = __popc(same); }
    }
    __syncthreads();
    const unsigned g0 = greater[2 * t], g1 = greater[2 * t + 1], e0 = equal[2 * t], e1 = equal[2 * t + 1];
    unsigned total = 0;
    const unsigned greater_before = qsa_rows_scan<waves>(g0 + g1, partial, total);
    const unsigned equal_before = qsa_rows_scan<waves>(e0 + e1, partial, total);
    greater[2 * t] = greater_before; greater[2 * t + 1] = greater_before + g0;
    equal[2 * t] = equal_before; equal[2 * t + 1] = equal_before + e0;
    __syncthreads();
    const unsigned below = (1u << lane) - 1;
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        if (i >= runs) break;
        const size_t block = size_t(i) * threads + t;
        const bool valid = block < complete, above = valid && values[i] > prefix, same = valid && values[i] == prefix;
        const unsigned above_mask = qsa_ballot(above), same_mask = qsa_ballot(same);
        if (!above && !same) continue;
        const unsigned equal_seen = equal[i * waves + wave] + __popc(same_mask & below);
        if (same && equal_seen >= wanted) continue;
        const size_t out = size_t(greater[i * waves + wave] + __popc(above_mask & below) + std::min(equal_seen, wanted)) * 4;
        #pragma unroll
        for (size_t tap = 0; tap < 4; ++tap) indices[out + tap] = float(block * 4 + tap);
    }
    const size_t head = 512 * 4;
    for (size_t i = t; complete * 4 + i <= position; i += threads) indices[head + i] = float(complete * 4 + i);
    if (t == 0) packed[index_start + steps * selected + token] = float(head + position + 1 - complete * 4);
}
template <unsigned threads, class H>
__device__ __forceinline__ void qsa_select_row_small(const float* scores, size_t pool, size_t base, size_t steps, size_t selected, float* packed,
                                                     size_t token, unsigned* counts, unsigned* partial, unsigned& threshold, unsigned& remaining) {
    qsa_select_row_small_pos<threads, H>(scores, pool, base + token, steps, selected, packed, token, counts, partial, threshold, remaining);
}
// A decode or verification pass's selection (at most qsa_two_rows rows) in two launches, no workgroup waiting on another: one
// workgroup a row (qsa_select_rows) took 37 us of an R9700 at a 30K-token context (7,500 blocks), on one CU while the rest of the
// GPU waited. Past qsa_two_from blocks, qsa_select_hist counts each slice's blocks by the top 11 bits of their scores (16 slices a
// row, every bin written), and qsa_select_finish (a workgroup a row) adds the slices' counts, finds the bin of the 512th score, and
// takes the remaining 21 bits in three passes over the blocks of that bin only (one 256-bin count each, the few blocks of the bin
// adding into it), then places the blocks as qsa_select_rows does: the same threshold, the same count of its equals, the same
// order, so the same indices. A shorter row is qsa_select_rows' in the second launch.
constexpr unsigned qsa_two_slices = 16, qsa_u16_slices = 32;
constexpr size_t qsa_two_rows = 64, qsa_two_from = 2048, qsa_two_bins = 2048;
constexpr size_t qsa_two_bytes = qsa_two_rows * qsa_two_slices * qsa_two_bins * 4;
static_assert(qsa_u16_slices * (qsa_two_bins / 2) == qsa_two_slices * qsa_two_bins, "32 u16 slices fit in qsa_two_bytes");
// Multi-token (V=1..4) fused block scores + 32-slice u16-packed top-11-bit histogram:
// reads each block's 128-float key ONCE across all V tokens, stages queries in LDS, and avoids a second pass over scores.
// Bit-exact with qsa_block_scores + qsa_select_hist.
template <int V>
__global__ void __launch_bounds__(256) qsa_block_scores_hist_v(const float* queries, const float* blocks, size_t pool,
                                                               const uint32_t* dynamic_position, size_t query_stride,
                                                               float* scores, uint32_t* hist, PagedKvDesc paged = {}) { SD_KERNEL_ACQUIRE;
    static_assert(V >= 1 && V <= 4);
    const size_t base = *dynamic_position;
    const size_t complete_max = (base + size_t(V)) / 4;
    if (complete_max <= 512) return;
    const uint32_t t = threadIdx.x, slice = blockIdx.x;
    const size_t first = complete_max * slice / qsa_u16_slices;
    const size_t last = complete_max * (slice + 1) / qsa_u16_slices;
    const bool any_hist = complete_max > qsa_two_from;
    __shared__ __align__(16) float sq[V][4][128];
    __shared__ uint32_t local[V][qsa_two_bins / 2];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        const float* qv = queries + size_t(v) * query_stride;
        const uint32_t c0 = t, c1 = t + 256u;
        sq[v][c0 >> 7][c0 & 127u] = qv[c0];
        sq[v][c1 >> 7][c1 & 127u] = qv[c1];
    }
    if (any_hist) {
        #pragma unroll
        for (int v = 0; v < V; ++v)
            for (unsigned i = t; i < qsa_two_bins / 2; i += 256) local[v][i] = 0u;
    }
    __syncthreads();
    if (paged.page_table) {
        const size_t total_pages_used = (complete_max + size_t(paged_kv_index_mask)) >> paged_kv_index_shift;
        const uint32_t pg_in_wg = t >> paged_kv_index_shift;
        const uint32_t boff = t & paged_kv_index_mask;
        const float* layer_blocks = blocks + size_t(paged.layer_idx) * size_t(paged.total_pages) * size_t(paged_kv_index_page_floats);
        for (size_t lp = size_t(slice) * 4u + pg_in_wg; lp < total_pages_used; lp += size_t(qsa_u16_slices) * 4u) {
            const size_t block = (lp << paged_kv_index_shift) + size_t(boff);
            if (block >= complete_max) break;
            int32_t phys = lp < paged.max_pages ? paged.page_table[lp] : -1;
            if (phys < 0) {
                if (paged.oob_flag) atomicOr(paged.oob_flag, 1u << 3);
                phys = 0;
            }
            const float* blk_base = layer_blocks + size_t(phys) * size_t(paged_kv_index_page_floats) + size_t(boff);
            float a[V] = {}, b[V] = {}, c[V] = {}, d[V] = {};
            #pragma unroll 4
            for (size_t col = 0; col < 128; ++col) {
                const float key = blk_base[col << paged_kv_index_shift];
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    a[v] += key * sq[v][0][col];
                    b[v] += key * sq[v][1][col];
                    c[v] += key * sq[v][2][col];
                    d[v] += key * sq[v][3][col];
                }
            }
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const size_t comp = (base + size_t(v) + 1) / 4;
                if (comp > 512 && block < comp) {
                    const float s = fmaxf(a[v], 0.0f) + fmaxf(b[v], 0.0f) + fmaxf(c[v], 0.0f) + fmaxf(d[v], 0.0f);
                    scores[size_t(v) * pool + block] = s;
                    if (comp > qsa_two_from) {
                        const uint32_t bin = __float_as_uint(s) >> 21;
                        atomicAdd(&local[v][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                    }
                }
            }
        }
    } else {
        for (size_t block = first + t; block < last; block += 256) {
            const float* blk_base = blocks + block;
            float a[V] = {}, b[V] = {}, c[V] = {}, d[V] = {};
            #pragma unroll 4
            for (size_t col = 0; col < 128; ++col) {
                const float key = blk_base[col * pool];
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    a[v] += key * sq[v][0][col];
                    b[v] += key * sq[v][1][col];
                    c[v] += key * sq[v][2][col];
                    d[v] += key * sq[v][3][col];
                }
            }
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const size_t comp = (base + size_t(v) + 1) / 4;
                if (comp > 512 && block < comp) {
                    const float s = fmaxf(a[v], 0.0f) + fmaxf(b[v], 0.0f) + fmaxf(c[v], 0.0f) + fmaxf(d[v], 0.0f);
                    scores[size_t(v) * pool + block] = s;
                    if (comp > qsa_two_from) {
                        const uint32_t bin = __float_as_uint(s) >> 21;
                        atomicAdd(&local[v][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                    }
                }
            }
        }
    }
    if (any_hist) {
        __syncthreads();
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            if ((base + size_t(v) + 1) / 4 > qsa_two_from) {
                uint32_t* out = hist + (size_t(v) * qsa_u16_slices + slice) * (qsa_two_bins / 2);
                for (unsigned i = t; i < qsa_two_bins / 2; i += 256) out[i] = local[v][i];
            }
        }
    }
}
// Single-token-per-blockIdx.y fallback for V=5..8 using the same 32-slice u16-packed layout.
__global__ void __launch_bounds__(256) qsa_block_scores_hist_u16(const float* queries, const float* blocks, size_t pool,
                                                                 const uint32_t* dynamic_position, size_t query_stride,
                                                                 float* scores, uint32_t* hist, PagedKvDesc paged = {}) { SD_KERNEL_ACQUIRE;
    const size_t base = *dynamic_position, token = blockIdx.y;
    const size_t complete = (base + token + 1) / 4;
    if (complete <= 512) return;
    const uint32_t t = threadIdx.x, slice = blockIdx.x;
    const size_t first = complete * slice / qsa_u16_slices;
    const size_t last = complete * (slice + 1) / qsa_u16_slices;
    const bool do_hist = complete > qsa_two_from;
    __shared__ __align__(16) float sq[4][128];
    __shared__ uint32_t local[qsa_two_bins / 2];
    const float* qv = queries + token * query_stride;
    sq[t >> 7][t & 127u] = qv[t];
    sq[(t + 256u) >> 7][(t + 256u) & 127u] = qv[t + 256u];
    if (do_hist)
        for (unsigned i = t; i < qsa_two_bins / 2; i += 256) local[i] = 0u;
    __syncthreads();
    float* out_scores = scores + token * pool;
    if (paged.page_table) {
        const size_t total_pages_used = (complete + size_t(paged_kv_index_mask)) >> paged_kv_index_shift;
        const uint32_t pg_in_wg = t >> paged_kv_index_shift;
        const uint32_t boff = t & paged_kv_index_mask;
        const float* layer_blocks = blocks + size_t(paged.layer_idx) * size_t(paged.total_pages) * size_t(paged_kv_index_page_floats);
        for (size_t lp = size_t(slice) * 4u + pg_in_wg; lp < total_pages_used; lp += size_t(qsa_u16_slices) * 4u) {
            const size_t block = (lp << paged_kv_index_shift) + size_t(boff);
            if (block >= complete) break;
            int32_t phys = lp < paged.max_pages ? paged.page_table[lp] : -1;
            if (phys < 0) {
                if (paged.oob_flag) atomicOr(paged.oob_flag, 1u << 4);
                phys = 0;
            }
            const float* blk_base = layer_blocks + size_t(phys) * size_t(paged_kv_index_page_floats) + size_t(boff);
            float a = 0, b = 0, c = 0, d = 0;
            #pragma unroll 4
            for (size_t col = 0; col < 128; ++col) {
                const float key = blk_base[col << paged_kv_index_shift];
                a += key * sq[0][col]; b += key * sq[1][col]; c += key * sq[2][col]; d += key * sq[3][col];
            }
            const float s = fmaxf(a, 0.0f) + fmaxf(b, 0.0f) + fmaxf(c, 0.0f) + fmaxf(d, 0.0f);
            out_scores[block] = s;
            if (do_hist) {
                const uint32_t bin = __float_as_uint(s) >> 21;
                atomicAdd(&local[bin >> 1], (bin & 1u) ? 0x10000u : 1u);
            }
        }
    } else {
        for (size_t block = first + t; block < last; block += 256) {
            const float* blk_base = blocks + block;
            float a = 0, b = 0, c = 0, d = 0;
            #pragma unroll 4
            for (size_t col = 0; col < 128; ++col) {
                const float key = blk_base[col * pool];
                a += key * sq[0][col]; b += key * sq[1][col]; c += key * sq[2][col]; d += key * sq[3][col];
            }
            const float s = fmaxf(a, 0.0f) + fmaxf(b, 0.0f) + fmaxf(c, 0.0f) + fmaxf(d, 0.0f);
            out_scores[block] = s;
            if (do_hist) {
                const uint32_t bin = __float_as_uint(s) >> 21;
                atomicAdd(&local[bin >> 1], (bin & 1u) ? 0x10000u : 1u);
            }
        }
    }
    if (do_hist) {
        __syncthreads();
        uint32_t* out = hist + (token * qsa_u16_slices + slice) * (qsa_two_bins / 2);
        for (unsigned i = t; i < qsa_two_bins / 2; i += 256) out[i] = local[i];
    }
}
// Low-VGPR 32-slice u16 histogram selection finish: eliminates the 64-VGPR values[] array and 64-iteration unrolled loops,
// gathering prefix11 candidates into LDS for O(1) radix refinement and streaming scores cleanly from L2. Bit-exact.
template <class H>
__global__ void __launch_bounds__(1024) qsa_select_finish_u16(const float* scores, size_t pool, size_t steps, size_t selected, float* packed,
                                                              const uint32_t* dynamic_position, const uint32_t* hist) { SD_KERNEL_ACQUIRE;
    constexpr unsigned threads = 1024, waves = threads / 32;
    const size_t base = *dynamic_position, token = blockIdx.x, position = base + token, complete = (position + 1) / 4;
    __shared__ unsigned counts[4 * threads], bins[qsa_two_bins], partial[waves], cand[1024], cand_n, threshold, remaining;
    if (complete <= qsa_two_from) {
        qsa_select_row_small<threads, H>(scores, pool, base, steps, selected, packed, token, counts, partial, threshold, remaining);
        return;
    }
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32;
    const size_t index_start = steps * H::packed;
    float* indices = packed + index_start + token * selected;
    const float* row = scores + token * pool;
    const unsigned runs = unsigned((complete + threads - 1) / threads);
    {
        unsigned lo = 0, hi = 0;
        const uint32_t* hbase = hist + token * (qsa_u16_slices * (qsa_two_bins / 2)) + t;
        #pragma unroll 4
        for (unsigned slice = 0; slice < qsa_u16_slices; ++slice) {
            const uint32_t p = hbase[slice * (qsa_two_bins / 2)];
            lo += p & 0xFFFFu;
            hi += p >> 16;
        }
        bins[2u * t] = lo;
        bins[2u * t + 1u] = hi;
    }
    if (t == 0) cand_n = 0;
    __syncthreads();
    {
        const unsigned high = bins[qsa_two_bins - 1 - 2 * t], low = bins[qsa_two_bins - 2 - 2 * t];
        unsigned sum = 0;
        const unsigned above = qsa_rows_scan<waves>(high + low, partial, sum);
        if (above < 512 && above + high >= 512) {
            threshold = unsigned(qsa_two_bins - 1 - 2 * t) << 21; remaining = 512 - above;
        } else if (above + high < 512 && above + high + low >= 512) {
            threshold = unsigned(qsa_two_bins - 2 - 2 * t) << 21; remaining = 512 - above - high;
        }
        __syncthreads();
    }
    const unsigned prefix11 = threshold;
    #pragma unroll 1
    for (unsigned i = 0; i < runs; ++i) {
        const size_t block = size_t(i) * threads + t;
        if (block < complete) {
            const unsigned v = __float_as_uint(row[block]);
            if ((v & 0xFFE00000u) == prefix11) {
                const unsigned slot = atomicAdd(&cand_n, 1u);
                if (slot < 1024u) cand[slot] = v;
            }
        }
    }
    __syncthreads();
    const unsigned nc = cand_n;
    unsigned mask = 0xFFE00000u;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 13 : pass == 1 ? 5 : 0;
        if (t < 256) counts[t] = 0;
        __syncthreads();
        const unsigned prefix = threshold, wanted = remaining;
        if (nc <= 1024u) {
            if (t < nc && (cand[t] & mask) == prefix) atomicAdd(&counts[(cand[t] >> shift) & 255], 1u);
        } else {
            #pragma unroll 1
            for (unsigned i = 0; i < runs; ++i) {
                const size_t block = size_t(i) * threads + t;
                if (block < complete) {
                    const unsigned v = __float_as_uint(row[block]);
                    if ((v & mask) == prefix) atomicAdd(&counts[(v >> shift) & 255], 1u);
                }
            }
        }
        __syncthreads();
        const unsigned bucket = 255 - (t & 255);
        const unsigned total = t < 256 ? counts[bucket] : 0;
        unsigned sum = 0;
        const unsigned at_least = qsa_rows_scan<waves>(total, partial, sum) + total;
        if (t < 256 && at_least >= wanted && at_least - total < wanted) {
            threshold = prefix | (bucket << shift); remaining = wanted - (at_least - total);
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned prefix = threshold, wanted = remaining;
    unsigned* greater = counts;
    unsigned* equal = counts + 2 * threads;
    for (unsigned i = t; i < 4 * threads; i += threads) counts[i] = 0;
    __syncthreads();
    #pragma unroll 1
    for (unsigned i = 0; i < runs; ++i) {
        const size_t block = size_t(i) * threads + t;
        const bool valid = block < complete;
        const unsigned v = valid ? __float_as_uint(row[block]) : 0u;
        const unsigned above = qsa_ballot(valid && v > prefix), same = qsa_ballot(valid && v == prefix);
        if (lane == 0) { greater[i * waves + wave] = __popc(above); equal[i * waves + wave] = __popc(same); }
    }
    __syncthreads();
    const unsigned g0 = greater[2 * t], g1 = greater[2 * t + 1], e0 = equal[2 * t], e1 = equal[2 * t + 1];
    unsigned total = 0;
    const unsigned greater_before = qsa_rows_scan<waves>(g0 + g1, partial, total);
    const unsigned equal_before = qsa_rows_scan<waves>(e0 + e1, partial, total);
    greater[2 * t] = greater_before; greater[2 * t + 1] = greater_before + g0;
    equal[2 * t] = equal_before; equal[2 * t + 1] = equal_before + e0;
    __syncthreads();
    const unsigned below = (1u << lane) - 1;
    #pragma unroll 1
    for (unsigned i = 0; i < runs; ++i) {
        const size_t block = size_t(i) * threads + t;
        const bool valid = block < complete;
        const unsigned v = valid ? __float_as_uint(row[block]) : 0u;
        const bool above = valid && v > prefix, same = valid && v == prefix;
        const unsigned above_mask = qsa_ballot(above), same_mask = qsa_ballot(same);
        if (!above && !same) continue;
        const unsigned equal_seen = equal[i * waves + wave] + __popc(same_mask & below);
        if (same && equal_seen >= wanted) continue;
        const size_t out = size_t(greater[i * waves + wave] + __popc(above_mask & below) + std::min(equal_seen, wanted)) * 4;
        #pragma unroll
        for (size_t tap = 0; tap < 4; ++tap) indices[out + tap] = float(block * 4 + tap);
    }
    const size_t head = 512 * 4;
    for (size_t i = t; complete * 4 + i <= position; i += threads) indices[head + i] = float(complete * 4 + i);
    if (t == 0) packed[index_start + steps * selected + token] = float(head + position + 1 - complete * 4);
}
// E2 batched fused block scores + 32-slice u16 histogram across up to 12 row groups (<= 4 consecutive rows
// of one Paged KV slot per group -> 24 KiB LDS, 0 B register spill on gfx1201, bit-exact with per-slot).
__global__ void __launch_bounds__(256) qsa_block_scores_hist_batch(
    const float* queries, const float* blocks, size_t pool, size_t query_stride,
    float* scores, uint32_t* hist, const E2BatchMeta* __restrict__ meta, PagedKvDesc paged_base) {
    SD_KERNEL_ACQUIRE;
    if (blockIdx.y >= meta->total_groups) return;
    const E2RowGroupMeta grp = meta->groups[blockIdx.y];
    const uint32_t nrows = grp.group_rows;
    size_t comp[4] = {0, 0, 0, 0};
    size_t complete_max = 0;
    bool any_hist = false;
    #pragma unroll
    for (uint32_t v = 0; v < 4; ++v) {
        if (v < nrows) {
            const size_t c = (size_t(meta->positions[grp.row_off + v]) + 1) / 4;
            comp[v] = c;
            if (c > complete_max) complete_max = c;
            if (c > qsa_two_from) any_hist = true;
        }
    }
    if (complete_max <= 512) return;
    const uint32_t t = threadIdx.x, slice = blockIdx.x;
    __shared__ __align__(16) float sq[4][4][128];
    __shared__ uint32_t local[4][qsa_two_bins / 2];
    const uint32_t c0 = t, c1 = t + 256u;
    #pragma unroll
    for (uint32_t v = 0; v < 4; ++v) {
        if (v < nrows) {
            const float* qv = queries + size_t(grp.row_off + v) * query_stride;
            sq[v][c0 >> 7][c0 & 127u] = qv[c0];
            sq[v][c1 >> 7][c1 & 127u] = qv[c1];
        } else {
            sq[v][c0 >> 7][c0 & 127u] = 0.0f;
            sq[v][c1 >> 7][c1 & 127u] = 0.0f;
        }
    }
    if (any_hist) {
        #pragma unroll
        for (uint32_t v = 0; v < 4; ++v) {
            if (comp[v] > qsa_two_from) {
                for (unsigned i = t; i < qsa_two_bins / 2; i += 256) local[v][i] = 0u;
            }
        }
    }
    __syncthreads();
    const int32_t* pt = paged_base.page_table + size_t(grp.slot_id) * size_t(paged_base.max_pages);
    const size_t total_pages_used = (complete_max + size_t(paged_kv_index_mask)) >> paged_kv_index_shift;
    const uint32_t pg_in_wg = t >> paged_kv_index_shift;
    const uint32_t boff = t & paged_kv_index_mask;
    const float* layer_blocks = blocks + size_t(paged_base.layer_idx) * size_t(paged_base.total_pages) * size_t(paged_kv_index_page_floats);
    for (size_t lp = size_t(slice) * 4u + pg_in_wg; lp < total_pages_used; lp += size_t(qsa_u16_slices) * 4u) {
        const size_t block = (lp << paged_kv_index_shift) + size_t(boff);
        if (block >= complete_max) break;
        int32_t phys = lp < paged_base.max_pages ? pt[lp] : -1;
        if (phys < 0) {
            if (paged_base.oob_flag) atomicOr(paged_base.oob_flag, 1u << 5);
            phys = 0;
        }
        const float* blk_base = layer_blocks + size_t(phys) * size_t(paged_kv_index_page_floats) + size_t(boff);
        float a[4] = {}, b[4] = {}, c[4] = {}, d[4] = {};
        #pragma unroll 4
        for (size_t col = 0; col < 128; ++col) {
            const float key = blk_base[col << paged_kv_index_shift];
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                a[v] += key * sq[v][0][col];
                b[v] += key * sq[v][1][col];
                c[v] += key * sq[v][2][col];
                d[v] += key * sq[v][3][col];
            }
        }
        #pragma unroll
        for (uint32_t v = 0; v < 4; ++v) {
            if (comp[v] > 512 && block < comp[v]) {
                const float s = fmaxf(a[v], 0.0f) + fmaxf(b[v], 0.0f) + fmaxf(c[v], 0.0f) + fmaxf(d[v], 0.0f);
                scores[size_t(grp.row_off + v) * pool + block] = s;
                if (comp[v] > qsa_two_from) {
                    const uint32_t bin = __float_as_uint(s) >> 21;
                    atomicAdd(&local[v][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                }
            }
        }
    }
    if (any_hist) {
        __syncthreads();
        #pragma unroll
        for (uint32_t v = 0; v < 4; ++v) {
            if (comp[v] > qsa_two_from) {
                uint32_t* out = hist + (size_t(grp.row_off + v) * qsa_u16_slices + slice) * (qsa_two_bins / 2);
                for (unsigned i = t; i < qsa_two_bins / 2; i += 256) out[i] = local[v][i];
            }
        }
    }
}
// E2 batched 32-slice u16 selection finish: reads per-row `position` directly from `E2BatchMeta`.
template <class H>
__global__ void __launch_bounds__(1024) qsa_select_finish_u16_batch(
    const float* scores, size_t pool, size_t steps, size_t selected, float* packed,
    const E2BatchMeta* __restrict__ meta, const uint32_t* hist) {
    SD_KERNEL_ACQUIRE;
    constexpr unsigned threads = 1024, waves = threads / 32;
    const size_t token = blockIdx.x;
    if (token >= size_t(meta->total_steps)) {
        if (threadIdx.x == 0) packed[steps * H::packed + steps * selected + token] = 0.0f;
        return;
    }
    const size_t position = size_t(meta->positions[token]), complete = (position + 1) / 4;
    __shared__ unsigned counts[4 * threads], bins[qsa_two_bins], partial[waves], cand[1024], cand_n, threshold, remaining;
    if (complete <= qsa_two_from) {
        qsa_select_row_small_pos<threads, H>(scores, pool, position, steps, selected, packed, token, counts, partial, threshold, remaining);
        return;
    }
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32;
    const size_t index_start = steps * H::packed;
    float* indices = packed + index_start + token * selected;
    const float* row = scores + token * pool;
    const unsigned runs = unsigned((complete + threads - 1) / threads);
    {
        unsigned lo = 0, hi = 0;
        const uint32_t* hbase = hist + token * (qsa_u16_slices * (qsa_two_bins / 2)) + t;
        #pragma unroll 4
        for (unsigned slice = 0; slice < qsa_u16_slices; ++slice) {
            const uint32_t p = hbase[slice * (qsa_two_bins / 2)];
            lo += p & 0xFFFFu;
            hi += p >> 16;
        }
        bins[2u * t] = lo;
        bins[2u * t + 1u] = hi;
    }
    if (t == 0) cand_n = 0;
    __syncthreads();
    {
        const unsigned high = bins[qsa_two_bins - 1 - 2 * t], low = bins[qsa_two_bins - 2 - 2 * t];
        unsigned sum = 0;
        const unsigned above = qsa_rows_scan<waves>(high + low, partial, sum);
        if (above < 512 && above + high >= 512) {
            threshold = unsigned(qsa_two_bins - 1 - 2 * t) << 21; remaining = 512 - above;
        } else if (above + high < 512 && above + high + low >= 512) {
            threshold = unsigned(qsa_two_bins - 2 - 2 * t) << 21; remaining = 512 - above - high;
        }
        __syncthreads();
    }
    const unsigned prefix11 = threshold;
    #pragma unroll 1
    for (unsigned i = 0; i < runs; ++i) {
        const size_t block = size_t(i) * threads + t;
        if (block < complete) {
            const unsigned v = __float_as_uint(row[block]);
            if ((v & 0xFFE00000u) == prefix11) {
                const unsigned slot = atomicAdd(&cand_n, 1u);
                if (slot < 1024u) cand[slot] = v;
            }
        }
    }
    __syncthreads();
    const unsigned nc = cand_n;
    unsigned mask = 0xFFE00000u;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 13 : pass == 1 ? 5 : 0;
        if (t < 256) counts[t] = 0;
        __syncthreads();
        const unsigned prefix = threshold, wanted = remaining;
        if (nc <= 1024u) {
            if (t < nc && (cand[t] & mask) == prefix) atomicAdd(&counts[(cand[t] >> shift) & 255], 1u);
        } else {
            #pragma unroll 1
            for (unsigned i = 0; i < runs; ++i) {
                const size_t block = size_t(i) * threads + t;
                if (block < complete) {
                    const unsigned v = __float_as_uint(row[block]);
                    if ((v & mask) == prefix) atomicAdd(&counts[(v >> shift) & 255], 1u);
                }
            }
        }
        __syncthreads();
        const unsigned bucket = 255 - (t & 255);
        const unsigned total = t < 256 ? counts[bucket] : 0;
        unsigned sum = 0;
        const unsigned at_least = qsa_rows_scan<waves>(total, partial, sum) + total;
        if (t < 256 && at_least >= wanted && at_least - total < wanted) {
            threshold = prefix | (bucket << shift); remaining = wanted - (at_least - total);
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned prefix = threshold, wanted = remaining;
    unsigned* greater = counts;
    unsigned* equal = counts + 2 * threads;
    for (unsigned i = t; i < 4 * threads; i += threads) counts[i] = 0;
    __syncthreads();
    #pragma unroll 1
    for (unsigned i = 0; i < runs; ++i) {
        const size_t block = size_t(i) * threads + t;
        const bool valid = block < complete;
        const unsigned v = valid ? __float_as_uint(row[block]) : 0u;
        const unsigned above = qsa_ballot(valid && v > prefix), same = qsa_ballot(valid && v == prefix);
        if (lane == 0) { greater[i * waves + wave] = __popc(above); equal[i * waves + wave] = __popc(same); }
    }
    __syncthreads();
    const unsigned g0 = greater[2 * t], g1 = greater[2 * t + 1], e0 = equal[2 * t], e1 = equal[2 * t + 1];
    unsigned total = 0;
    const unsigned greater_before = qsa_rows_scan<waves>(g0 + g1, partial, total);
    const unsigned equal_before = qsa_rows_scan<waves>(e0 + e1, partial, total);
    greater[2 * t] = greater_before; greater[2 * t + 1] = greater_before + g0;
    equal[2 * t] = equal_before; equal[2 * t + 1] = equal_before + e0;
    __syncthreads();
    const unsigned below = (1u << lane) - 1;
    #pragma unroll 1
    for (unsigned i = 0; i < runs; ++i) {
        const size_t block = size_t(i) * threads + t;
        const bool valid = block < complete;
        const unsigned v = valid ? __float_as_uint(row[block]) : 0u;
        const bool above = valid && v > prefix, same = valid && v == prefix;
        const unsigned above_mask = qsa_ballot(above), same_mask = qsa_ballot(same);
        if (!above && !same) continue;
        const unsigned equal_seen = equal[i * waves + wave] + __popc(same_mask & below);
        if (same && equal_seen >= wanted) continue;
        const size_t out = size_t(greater[i * waves + wave] + __popc(above_mask & below) + std::min(equal_seen, wanted)) * 4;
        #pragma unroll
        for (size_t tap = 0; tap < 4; ++tap) indices[out + tap] = float(block * 4 + tap);
    }
    const size_t head = 512 * 4;
    for (size_t i = t; complete * 4 + i <= position; i += threads) indices[head + i] = float(complete * 4 + i);
    if (t == 0) packed[index_start + steps * selected + token] = float(head + position + 1 - complete * 4);
}
__global__ void __launch_bounds__(256) qsa_select_hist_u16(const float* scores, size_t pool, const uint32_t* dynamic_position, uint32_t* hist) {
    SD_KERNEL_ACQUIRE;
    const size_t token = blockIdx.y, position = size_t(*dynamic_position) + token, complete = (position + 1) / 4;
    if (complete <= qsa_two_from) return;
    __shared__ uint32_t local[qsa_two_bins / 2];
    for (unsigned i = threadIdx.x; i < qsa_two_bins / 2; i += 256) local[i] = 0u;
    __syncthreads();
    const size_t slice = blockIdx.x, first = complete * slice / qsa_u16_slices, last = complete * (slice + 1) / qsa_u16_slices;
    const float* row = scores + token * pool;
    for (size_t block = first + threadIdx.x; block < last; block += 256) {
        const uint32_t bin = __float_as_uint(row[block]) >> 21;
        atomicAdd(&local[bin >> 1], (bin & 1u) ? 0x10000u : 1u);
    }
    __syncthreads();
    uint32_t* out = hist + (token * qsa_u16_slices + slice) * (qsa_two_bins / 2);
    for (unsigned i = threadIdx.x; i < qsa_two_bins / 2; i += 256) out[i] = local[i];
}
__global__ void __launch_bounds__(256) qsa_select_hist(const float* scores, size_t pool, const uint32_t* dynamic_position, uint32_t* hist) {
    SD_KERNEL_ACQUIRE;
    const size_t token = blockIdx.y, position = size_t(*dynamic_position) + token, complete = (position + 1) / 4;
    if (complete <= qsa_two_from) return;
    __shared__ uint32_t local[qsa_two_bins];
    for (unsigned i = threadIdx.x; i < qsa_two_bins; i += 256) local[i] = 0;
    __syncthreads();
    const size_t slice = blockIdx.x, first = complete * slice / qsa_two_slices, last = complete * (slice + 1) / qsa_two_slices;
    const float* row = scores + token * pool;
    for (size_t block = first + threadIdx.x; block < last; block += 256) atomicAdd(&local[__float_as_uint(row[block]) >> 21], 1u);
    __syncthreads();
    uint32_t* out = hist + (token * qsa_two_slices + slice) * qsa_two_bins;
    for (unsigned i = threadIdx.x; i < qsa_two_bins; i += 256) out[i] = local[i];
}
template <class H>
__global__ void __launch_bounds__(1024) qsa_select_finish(const float* scores, size_t pool, size_t steps, size_t selected, float* packed,
                                                          const uint32_t* dynamic_position, const uint32_t* hist) { SD_KERNEL_ACQUIRE;
    constexpr unsigned threads = 1024, waves = threads / 32;
    const size_t base = *dynamic_position, token = blockIdx.x, position = base + token, complete = (position + 1) / 4;
    __shared__ unsigned counts[4 * threads], bins[qsa_two_bins], partial[waves], threshold, remaining;
    if (complete <= qsa_two_from) {
        qsa_select_row_small<threads, H>(scores, pool, base, steps, selected, packed, token, counts, partial, threshold, remaining);
        return;
    }
    const unsigned t = threadIdx.x, lane = t % 32, wave = t / 32;
    const size_t index_start = steps * H::packed;
    float* indices = packed + index_start + token * selected;
    const float* row = scores + token * pool;
    const unsigned runs = unsigned((complete + threads - 1) / threads);
    uint32_t values[qsa_select_run];
    #pragma unroll
    for (unsigned i = 0; i < qsa_select_run; ++i) {
        const size_t block = size_t(i) * threads + t;
        values[i] = i < runs && block < complete ? __float_as_uint(row[block]) : 0u;
    }
    for (unsigned b = t; b < qsa_two_bins; b += threads) {
        unsigned total = 0;
        for (unsigned slice = 0; slice < qsa_two_slices; ++slice) total += hist[(token * qsa_two_slices + slice) * qsa_two_bins + b];
        bins[b] = total;
    }
    __syncthreads();
    {
        // (thread t the bins 2047 - 2t and 2046 - 2t: the blocks above its pair, every slice's)
        const unsigned high = bins[qsa_two_bins - 1 - 2 * t], low = bins[qsa_two_bins - 2 - 2 * t];
        unsigned sum = 0;
        const unsigned above = qsa_rows_scan<waves>(high + low, partial, sum);
        if (above < 512 && above + high >= 512) {
            threshold = unsigned(qsa_two_bins - 1 - 2 * t) << 21; remaining = 512 - above;
        } else if (above + high < 512 && above + high + low >= 512) {
            threshold = unsigned(qsa_two_bins - 2 - 2 * t) << 21; remaining = 512 - above - high;
        }
        __syncthreads();
    }
    unsigned mask = 0xFFE00000u;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 13 : pass == 1 ? 5 : 0;
        if (t < 256) counts[t] = 0;
        __syncthreads();
        const unsigned prefix = threshold, wanted = remaining;
        #pragma unroll
        for (unsigned i = 0; i < qsa_select_run; ++i)
            if (i < runs && size_t(i) * threads + t < complete && (values[i] & mask) == prefix)
                atomicAdd(&counts[(values[i] >> shift) & 255], 1u);
        __syncthreads();
        const unsigned bucket = 255 - (t & 255);
        const unsigned total = t < 256 ? counts[bucket] : 0;
        unsigned sum = 0;
        const unsigned at_least = qsa_rows_scan<waves>(total, partial, sum) + total;   // blocks in buckets >= bucket
        if (t < 256 && at_least >= wanted && at_least - total < wanted) {
            threshold = prefix | (bucket << shift); remaining = wanted - (at_least - total);
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned prefix = threshold, wanted = remaining;
    // (from here qsa_select_row's: greater and equal counts per (value, wave), in block order)
    unsigned* greater = counts;
    unsigned* equal = counts + 2 * threads;
    for (unsigned i = t; i < 4 * threads; i += threads) counts[i] = 0;
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < qsa_select_run; ++i) {
        if (i >= runs) break;
        const bool valid = size_t(i) * threads + t < complete;
        const unsigned above = qsa_ballot(valid && values[i] > prefix), same = qsa_ballot(valid && values[i] == prefix);
        if (lane == 0) { greater[i * waves + wave] = __popc(above); equal[i * waves + wave] = __popc(same); }
    }
    __syncthreads();
    const unsigned g0 = greater[2 * t], g1 = greater[2 * t + 1], e0 = equal[2 * t], e1 = equal[2 * t + 1];
    unsigned total = 0;
    const unsigned greater_before = qsa_rows_scan<waves>(g0 + g1, partial, total);
    const unsigned equal_before = qsa_rows_scan<waves>(e0 + e1, partial, total);
    greater[2 * t] = greater_before; greater[2 * t + 1] = greater_before + g0;
    equal[2 * t] = equal_before; equal[2 * t + 1] = equal_before + e0;
    __syncthreads();
    const unsigned below = (1u << lane) - 1;
    #pragma unroll
    for (unsigned i = 0; i < qsa_select_run; ++i) {
        if (i >= runs) break;
        const size_t block = size_t(i) * threads + t;
        const bool valid = block < complete, above = valid && values[i] > prefix, same = valid && values[i] == prefix;
        const unsigned above_mask = qsa_ballot(above), same_mask = qsa_ballot(same);
        if (!above && !same) continue;
        const unsigned equal_seen = equal[i * waves + wave] + __popc(same_mask & below);
        if (same && equal_seen >= wanted) continue;
        const size_t out = size_t(greater[i * waves + wave] + __popc(above_mask & below) + std::min(equal_seen, wanted)) * 4;
        #pragma unroll
        for (size_t tap = 0; tap < 4; ++tap) indices[out + tap] = float(block * 4 + tap);
    }
    const size_t head = 512 * 4;
    for (size_t i = t; complete * 4 + i <= position; i += threads) indices[head + i] = float(complete * 4 + i);
    if (t == 0) packed[index_start + steps * selected + token] = float(head + position + 1 - complete * 4);
}
// A pass's selections: the two launches where the device has the counts' room and the pass has at most qsa_two_rows rows, else one
// workgroup a row.
template <class H>
void qsa_select_decode(Device& d, const float* scores, size_t pool, size_t steps, size_t selected, float* packed, const uint32_t* positions) {
    if (d.qsa_hist && steps <= qsa_two_rows) {
        qsa_select_hist_u16<<<dim3(qsa_u16_slices, unsigned(steps)), 256, 0, d.stream>>>(scores, pool, positions, d.qsa_hist);
        qsa_select_finish_u16<H><<<unsigned(steps), 1024, 0, d.stream>>>(scores, pool, steps, selected, packed, positions, d.qsa_hist);
        return;
    }
    qsa_select_rows<1024, H><<<unsigned(steps), 1024, 0, d.stream>>>(scores, pool, 0, steps, selected, packed, positions);
}
// The exact scores and selection of a prefill chunk (of the rows `only` flags, when it is given; its flag of row 256 says whether
// any is). Rows of up to 6144 blocks select fastest with qsa_select's rereads; longer ones in registers, 256 threads while a row fits them.
template<class H>
void qsa_index_exact(Device& d, const float* queries, const float* blocks, size_t pool, size_t base, size_t steps, size_t selected,
                     float* scores, float* packed, const unsigned* only = nullptr, PagedKvDesc paged = {}) {
    const size_t complete = (base + steps) / 4;
    if (complete > 512)
        qsa_block_scores_tiled<<<dim3(unsigned((complete + 127) / 128), unsigned((steps + 31) / 32)), 256, 0, d.stream>>>(
            queries, blocks, pool, base, steps, scores, only, paged);
    if (complete <= 6144) qsa_select<H><<<unsigned(steps), 256, 0, d.stream>>>(scores, pool, base, steps, selected, packed, nullptr, only);
    else if (complete <= 256 * qsa_select_run)
        qsa_select_rows<256, H><<<unsigned(steps), 256, 0, d.stream>>>(scores, pool, base, steps, selected, packed, nullptr, only);
    else qsa_select_rows<1024, H><<<unsigned(steps), 1024, 0, d.stream>>>(scores, pool, base, steps, selected, packed, nullptr, only);
}
#include "qsa_interval.hpp"
// The block scores and selection of a prefill chunk. From qsa_iv_from complete blocks on RDNA4 the selection is made from FP16 matrix
// products with a provable bound (qsa_interval.hpp), the exact kernels running on the rows it leaves to them; the bits are the exact
// kernels' either way. The attention scratch is theirs while the caller says it holds nothing (a prompt's chunks attended each by its own selection);
// `iv_valid` carries the blocks of the keys it still holds from one call to the next of a span's chunks.
constexpr size_t qsa_iv_from = 6144;
template<class H>
void qsa_index_chunk(Device& d, const float* queries, const float* blocks, size_t pool, size_t base, size_t steps,
                     size_t selected, float* scores, float* packed, bool attention_scratch_free = false, size_t* iv_valid = nullptr,
                     PagedKvDesc paged = {}) {
#if defined(__HIPCC__)
    if (attention_scratch_free && d.rdna4 && d.attention_scores && qsa_iv_floats(pool) * 4 <= attention_score_bytes &&
        (base + steps) / 4 > qsa_iv_from) {
        size_t none = 0;
        qsa_iv_chunk<H>(d, queries, blocks, pool, base, steps, selected, scores, packed, iv_valid ? *iv_valid : none, paged);
        qsa_index_exact<H>(d, queries, blocks, pool, base, steps, selected, scores, packed,
                           reinterpret_cast<const unsigned*>(d.attention_scores + qsa_iv_flags_at(pool)), paged);
        return;
    }
#else
    (void)attention_scratch_free; (void)iv_valid;
#endif
    qsa_index_exact<H>(d, queries, blocks, pool, base, steps, selected, scores, packed, nullptr, paged);
}

__global__ void qsa_gate(float* output, const float* query_gate, size_t count) { SD_KERNEL_ACQUIRE;
    const size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    if (i<count) output[i]*=hc_sigmoid(query_gate[(i/256)*512+256+i%256]);
}
