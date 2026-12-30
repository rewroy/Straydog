// Single-token QSA uses a GPU position scalar, so a replayed decoder graph
// advances causal state without rebuilding host kernel arguments each token. Beside it lies the
// rope position, the same number but past an image (Device::rope_delta): the K/V, the blocks and
// the history go by `position`, the rotations by `rope`.
__global__ void qsa_pool_one(const float* incoming,const float* norm,size_t pool,
                             const uint32_t* position,const uint32_t* rope,float* blocks,float* history,
                             PagedKvDesc paged={}) { SD_KERNEL_ACQUIRE;
    const size_t column=threadIdx.x,pos=*position;
    history[(pos%qsa_history)*128+column]=incoming[column];
    if ((pos+1)%4) return;
    float x=0;
    for (size_t row=0;row<4;++row) x+=history[((pos-3+row)%qsa_history)*128+column];
    x/=4.0f;
    __shared__ float values[128],sums[128]; values[column]=x*norm[column]; sums[column]=x*x;
    __syncthreads();
    for (unsigned offset=64;offset;offset/=2) {
        if (column<offset) sums[column]+=sums[column+offset];
        __syncthreads();
    }
    const float denominator=sqrtf(sums[0]/128.0f+1e-6f);
    const float own=values[column]/denominator;
    const float partner=column<64 ? values[(column+32)%64]/denominator : 0;
    size_t col_stride=pool;
    float* blk_base=paged_idx_col0_mut(blocks,pool,pos/4,paged,col_stride);
    blk_base[column*col_stride]=qsa_rope(own,partner,column,size_t(*rope)-3);
}

// One token's attention from a whole layer's projections (qgate | key | value | index query |
// index key: QwenLayer<M>::qsa_projection values, Qwen3.8 13952): normalization, pooling, block selection, attention and
// the output gate, leaving the query heads' gated values (query heads x 256) in `attended`.
template<class M>
void qsa_decode_attend(Device& d,void* const* pointers,void* kv,void* index,void* scratch,size_t context,
                       const uint32_t* position,const uint32_t* rope,float* projections,float* attended,
                       PagedKvDesc paged={},float* history_override=nullptr) {
    using H=QwenLayer<M>;
    float* qgate=projections; float* key=qgate+H::query*512; float* value=key+H::kv*256; float* iq=value+H::kv*256; float* ik=iq+512;
    qsa_normalize_decode<M><<<unsigned(H::query+H::kv+4),256,0,d.stream>>>(qgate,key,iq,static_cast<const float*>(pointers[6]),
        static_cast<const float*>(pointers[7]),static_cast<const float*>(pointers[8]),d.input,rope);
    const size_t pool=context/4+1;
    auto* blocks=static_cast<float*>(index);
    float* history=history_override ? history_override : blocks+pool*128;
    qsa_pool_one<<<1,128,0,d.stream>>>(ik,static_cast<const float*>(pointers[9]),pool,position,rope,blocks,history,paged);
    constexpr size_t selected=2052;
    if (d.qsa_hist) {
        qsa_block_scores_hist_v<1><<<qsa_u16_slices,256,0,d.stream>>>(iq,blocks,pool,position,512,static_cast<float*>(scratch),d.qsa_hist,paged);
        qsa_select_finish_u16<H><<<1,1024,0,d.stream>>>(static_cast<float*>(scratch),pool,1,selected,d.input,position,d.qsa_hist);
    } else {
        qsa_block_scores<<<dim3(unsigned((pool+255)/256),1),256,0,d.stream>>>(iq,blocks,pool,0,1,static_cast<float*>(scratch),position,512,paged);
        qsa_select_decode<H>(d,static_cast<float*>(scratch),pool,1,selected,d.input,position);
    }
    const KvView view=kv_decode_view(d,kv,context);
    // (a K/V head's 256 values to a block of 256 threads)
    write_attention_kv<H><<<unsigned(H::kv),256,0,d.stream>>>(d.kv_row,static_cast<kv_t*>(kv),context,0,1,d.input,position,value,
                                           view.mirror,view.mirror_rows,paged);
    qsa_attention<H>(d,kv,context,0,1,selected,d.input,attended,position,view.mirror,view.mirror_rows,paged);
    qsa_gate<<<unsigned(H::query),256,0,d.stream>>>(attended,qgate,H::query*256);
}

// A verification's rows (up to eight consecutive tokens, positions[0..steps), rope positions ropes[0..steps)): qsa_decode_attend's
// kernels with a row to each block of a second grid dimension, every row's arithmetic the one
// token's. Row r's projections are at projections + r * stride (qgate | key | value | index query |
// index key), its attended values go to attended + r * H::query * 256; the normalized queries, keys and the
// selections are in d.input in the layout of `steps` rows.
// qsa_pool_one for each row in turn (a row completes a block from the history the rows before it wrote), by a block of 256 threads
// (columns 0..127 work; every thread passes the barriers).
__device__ void qsa_pool_rows_block(const float* incoming,size_t stride,const float* norm,size_t pool,const uint32_t* positions,
                                    const uint32_t* ropes,size_t steps,float* blocks,float* history,
                                    PagedKvDesc paged={}) {
    const size_t column=threadIdx.x;
    const bool own=column<128;
    __shared__ float values[128],sums[128];
    for (size_t row=0;row<steps;++row) {
        const size_t pos=positions[row];
        if (own) history[(pos%qsa_history)*128+column]=incoming[row*stride+column];
        if ((pos+1)%4==0) {
            float x=0;
            if (own) {
                for (size_t tap=0;tap<4;++tap) x+=history[((pos-3+tap)%qsa_history)*128+column];
                x/=4.0f;
                values[column]=x*norm[column]; sums[column]=x*x;
            }
            __syncthreads();
            for (unsigned offset=64;offset;offset/=2) {
                if (column<offset) sums[column]+=sums[column+offset];
                __syncthreads();
            }
            if (own) {
                const float denominator=sqrtf(sums[0]/128.0f+1e-6f);
                const float value=values[column]/denominator;
                const float partner=column<64 ? values[(column+32)%64]/denominator : 0;
                size_t col_stride=pool;
                float* blk_base=paged_idx_col0_mut(blocks,pool,pos/4,paged,col_stride);
                blk_base[column*col_stride]=qsa_rope(value,partner,column,size_t(ropes[row])-3);
            }
        }
        __syncthreads();
    }
}
// A verification's rows' normalization (queries, keys and index queries, a block a head and row), their keys and values written to
// the K/V (and its mirror) by the keys' blocks as write_attention_kv did, and the index keys pooled (qsa_pool_one for each row in
// turn) by one more block: three launches in one, the same values.
template<class H>
__global__ void qsa_normalize_rows(float* projections,size_t stride,const float* qnorm,const float* knorm,const float* iqnorm,
                                   float* target,size_t steps,const uint32_t* positions,const uint32_t* ropes,unsigned kv_row,kv_t* state,size_t context,
                                   kv_t* mirror,size_t mirror_rows,const float* pool_norm,size_t pool,float* blocks,float* history,
                                   PagedKvDesc paged={}) { SD_KERNEL_ACQUIRE;
    constexpr size_t keys=H::query*512, values=keys+H::kv*256, index=keys+H::kv*512;
    const size_t block=blockIdx.x,row=blockIdx.y,pos=positions[row],rope=ropes[row];
    float* own=projections+row*stride;
    if (block<H::query) qsa_normalize_block(own,qnorm,block,256,512,rope,target+row*H::query*256,256);
    else if (block<H::query+H::kv) {
        const size_t head=block-H::query,column=threadIdx.x;
        float* normalized=target+steps*H::query*256+row*H::kv*256;
        qsa_normalize_block(own+keys,knorm,head,256,256,rope,normalized,256);
        // (the block's 256 threads are the row's columns: each warp one Q8_0 block)
        const KvValue key=kv_encode(normalized[head*256+column],kv_row), value=kv_encode(own[values+head*256+column],kv_row);
        kv_put(paged_kv_row_mut(state,context,kv_row,head,pos,paged),column,key,kv_row);
        kv_put(paged_kv_row_mut(state,context,kv_row,H::kv+head,pos,paged),column,value,kv_row);
        if (mirror_rows) {
            const size_t slot=unsigned(pos)%unsigned(mirror_rows);
            kv_put(mirror+(head*mirror_rows+slot)*kv_row,column,key,kv_row);
            kv_put(mirror+((H::kv+head)*mirror_rows+slot)*kv_row,column,value,kv_row);
        }
    }
    else if (block<H::query+H::kv+4) qsa_normalize_block(own+index,iqnorm,block-H::query-H::kv,128,128,rope,own+index,128);
    else if (row==0) qsa_pool_rows_block(projections+index+512,stride,pool_norm,pool,positions,ropes,steps,blocks,history,paged);
}
// H: the layer's or its part's heads (QwenHeads<M, P>), its projections a row (qgate | key | value | index query | index key) and K/V.
template<class H>
void qsa_decode_attend_rows(Device& d,void* const* pointers,void* kv,void* index,void* scratch,size_t context,
                            const uint32_t* positions,const uint32_t* ropes,float* projections,size_t stride,float* attended,size_t steps,
                            PagedKvDesc paged={},float* history_override=nullptr) {
    constexpr size_t selected=2052,queries=H::query*512+H::kv*512;
    const size_t pool=context/4+1;
    auto* blocks=static_cast<float*>(index);
    float* history=history_override ? history_override : blocks+pool*128;
    const KvView view=kv_decode_view(d,kv,context);
    qsa_normalize_rows<H><<<dim3(unsigned(H::query+H::kv+5),unsigned(steps)),256,0,d.stream>>>(projections,stride,
        static_cast<const float*>(pointers[6]),static_cast<const float*>(pointers[7]),static_cast<const float*>(pointers[8]),d.input,
        steps,positions,ropes,d.kv_row,static_cast<kv_t*>(kv),context,view.mirror,view.mirror_rows,static_cast<const float*>(pointers[9]),pool,
        blocks,history,paged);
    if (d.qsa_hist && steps<=qsa_two_rows) {
        switch (steps) {
            case 1: qsa_block_scores_hist_v<1><<<qsa_u16_slices,256,0,d.stream>>>(projections+queries,blocks,pool,positions,stride,static_cast<float*>(scratch),d.qsa_hist,paged); break;
            case 2: qsa_block_scores_hist_v<2><<<qsa_u16_slices,256,0,d.stream>>>(projections+queries,blocks,pool,positions,stride,static_cast<float*>(scratch),d.qsa_hist,paged); break;
            case 3: qsa_block_scores_hist_v<3><<<qsa_u16_slices,256,0,d.stream>>>(projections+queries,blocks,pool,positions,stride,static_cast<float*>(scratch),d.qsa_hist,paged); break;
            case 4: qsa_block_scores_hist_v<4><<<qsa_u16_slices,256,0,d.stream>>>(projections+queries,blocks,pool,positions,stride,static_cast<float*>(scratch),d.qsa_hist,paged); break;
            default: qsa_block_scores_hist_u16<<<dim3(qsa_u16_slices,unsigned(steps)),256,0,d.stream>>>(projections+queries,blocks,pool,positions,stride,static_cast<float*>(scratch),d.qsa_hist,paged); break;
        }
        qsa_select_finish_u16<H><<<unsigned(steps),1024,0,d.stream>>>(static_cast<float*>(scratch),pool,steps,selected,d.input,positions,d.qsa_hist);
    } else {
        qsa_block_scores<<<dim3(unsigned((pool+255)/256),unsigned(steps)),256,0,d.stream>>>(projections+queries,blocks,pool,0,steps,
            static_cast<float*>(scratch),positions,stride,paged);
        qsa_select_decode<H>(d,static_cast<float*>(scratch),pool,steps,selected,d.input,positions);
    }
    qsa_attention_rows<H>(d,kv,context,steps,selected,d.input,attended,positions,view.mirror,view.mirror_rows,projections,stride,paged);
}
// E2 batched QSA normalization + K/V write + per-slot Indexer pooling across all participating slots
// in a single launch (`blockIdx.y = row` for Q/K/IQ; `block == H::query + H::kv + 4 && row < num_slots`
// runs each slot's `qsa_pool_rows_block` in parallel).
template<class H>
__global__ void qsa_normalize_rows_batch(
    float* projections, size_t stride, const float* qnorm, const float* knorm, const float* iqnorm,
    float* target, size_t total_steps, const E2StaticTable* __restrict__ stat, const E2BatchMeta* __restrict__ meta,
    uint32_t layer_idx, unsigned kv_row, kv_t* state, size_t context,
    const float* pool_norm, size_t pool, float* blocks, PagedKvDesc paged_base) {
    SD_KERNEL_ACQUIRE;
    constexpr size_t keys = H::query * 512, values = keys + H::kv * 256, index = keys + H::kv * 512;
    const size_t block = blockIdx.x, row = blockIdx.y;
    if (block < H::query + H::kv + 4) {
        if (row >= size_t(meta->total_steps)) return;
        float* own = projections + row * stride;
        if (block < H::query) {
            qsa_normalize_block(own, qnorm, block, 256, 512, size_t(meta->ropes[row]), target + row * H::query * 256, 256);
        } else if (block < H::query + H::kv) {
            const size_t head = block - H::query, column = threadIdx.x;
            const size_t pos = size_t(meta->positions[row]), rope = size_t(meta->ropes[row]);
            const uint32_t slot_id = meta->row_to_slot[row];
            PagedKvDesc paged = paged_base;
            paged.page_table = paged_base.page_table + size_t(slot_id) * size_t(paged_base.max_pages);
            float* normalized = target + total_steps * H::query * 256 + row * H::kv * 256;
            qsa_normalize_block(own + keys, knorm, head, 256, 256, rope, normalized, 256);
            const KvValue key = kv_encode(normalized[head * 256 + column], kv_row), value = kv_encode(own[values + head * 256 + column], kv_row);
            kv_put(paged_kv_row_mut(state, context, kv_row, head, pos, paged), column, key, kv_row);
            kv_put(paged_kv_row_mut(state, context, kv_row, H::kv + head, pos, paged), column, value, kv_row);
        } else {
            qsa_normalize_block(own + index, iqnorm, block - H::query - H::kv, 128, 128, size_t(meta->ropes[row]), own + index, 128);
        }
    } else if (row < size_t(meta->num_slots)) {
        const E2SlotMeta sm = meta->slots[row];
        PagedKvDesc paged = paged_base;
        paged.page_table = paged_base.page_table + size_t(sm.slot_id) * size_t(paged_base.max_pages);
        float* history = stat->qsa_history[layer_idx][sm.slot_id];
        qsa_pool_rows_block(projections + size_t(sm.row_off) * stride + index + 512, stride, pool_norm, pool,
                            meta->positions + sm.row_off, meta->ropes + sm.row_off, size_t(sm.rows),
                            blocks, history, paged);
    }
}
// E2 batched QSA decode attention for `b_pad <= 64` across up to 8 Paged KV slots in 5 fixed-grid launches
// (independent of slot count & group count, cutting ~350 launches/pass across 10 QSA layers).
template<class H>
void qsa_decode_attend_batch(Device& d, uint32_t layer_idx, uint32_t qsa_layer_idx, void* const* pointers,
                             void* kv, void* index, void* scratch, size_t context,
                             float* projections, size_t stride, float* attended,
                             size_t b_pad, size_t max_groups) {
    constexpr size_t selected = 2052, queries = H::query * 512 + H::kv * 512;
    const size_t pool = context / 4 + 1;
    auto* blocks = static_cast<float*>(index);
    const PagedKvDesc paged_base = paged_kv_desc_for(d, qsa_layer_idx, 0);
    qsa_normalize_rows_batch<H><<<dim3(unsigned(H::query + H::kv + 5), unsigned(b_pad)), 256, 0, d.stream>>>(
        projections, stride,
        static_cast<const float*>(pointers[6]), static_cast<const float*>(pointers[7]), static_cast<const float*>(pointers[8]),
        d.input, b_pad, d.e2_static_dev, d.e2_meta_dev, layer_idx,
        d.kv_row, static_cast<kv_t*>(kv), context,
        static_cast<const float*>(pointers[9]), pool, blocks, paged_base);
    if (!d.qsa_hist || b_pad > qsa_two_rows)
        throw std::runtime_error("QSA E2 batch requires qsa_hist and b_pad <= qsa_two_rows");
    qsa_block_scores_hist_batch<<<dim3(qsa_u16_slices, unsigned(max_groups)), 256, 0, d.stream>>>(
        projections + queries, blocks, pool, stride, static_cast<float*>(scratch), d.qsa_hist, d.e2_meta_dev, paged_base);
    qsa_select_finish_u16_batch<H><<<unsigned(b_pad), 1024, 0, d.stream>>>(
        static_cast<float*>(scratch), pool, b_pad, selected, d.input, d.e2_meta_dev, d.qsa_hist);
    qsa_attention_rows_batch<H>(d, kv, context, b_pad, selected, d.input, attended, d.e2_meta_dev,
                                projections, stride, paged_base);
}
// A whole layer's attention operands (M): the query | gate, key, value, index query and index key projections, then the output projection.
template<class M>
void qsa_operands(void* const* pointers,const int* kinds,Matrix (&matrices)[6]) {
    using H=QwenLayer<M>;
    constexpr size_t X=M::hidden;
    const size_t rows[6]={H::query*512,H::kv*256,H::kv*256,512,128,X},cols[6]={X,X,X,X,X,H::query*256};
    for (size_t i=0;i<6;++i)
        matrices[i]={static_cast<const uint8_t*>(pointers[i]),matrix_row_bytes(kinds[i],cols[i]),rows[i],cols[i],0,0,0,kinds[i]};
}
template<class M>
void qsa_decode_device(Device& d,void* const* pointers,const int* kinds,void* kv,void* index,
                       void* scratch,size_t context,const uint32_t* position,const float* input,float* output,
                       const GemvResidual& residual={},PagedKvDesc paged={},float* history_override=nullptr) {
    Matrix matrices[6]{};
    qsa_operands<M>(pointers,kinds,matrices);
    Matrix projections[5];
    size_t offset=0;
    for (size_t i=0;i<5;++i) {
        projections[i]=matrices[i]; projections[i].output_offset=offset; offset+=matrices[i].rows;
    }
    gemv(d,projections,5,input,d.output);
    float* attended=d.output+QwenLayer<M>::qsa_projection;
    qsa_decode_attend<M>(d,pointers,kv,index,scratch,context,position,position+1,d.output,attended,paged,history_override);
    if (residual.hidden) { gemv(d,&matrices[5],1,attended,nullptr,1,0,0,residual); return; }
    Matrix descriptors[max_batch]{};
    hc_project(d,matrices[5],1,attended,output,descriptors);
}

