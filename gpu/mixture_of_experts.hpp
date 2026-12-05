// Shared MoE elementwise kernels (SiLU gate*up and top-k + shared combine) of a Qwen model (M): a route's gate and up rows are
// M::ffn values each, side by side (2 x ffn a route), its product M::ffn, its output M::hidden.
template<class M>
__global__ void moe_product(const float* gate_up, size_t routes, float* product) { SD_KERNEL_ACQUIRE;
    constexpr size_t F = M::ffn;
    const size_t index=size_t(blockIdx.x)*256+threadIdx.x;
    if (index>=routes*F) return;
    const size_t base=(index/F)*(2*F)+index%F;
    const float gate=gate_up[base];
    product[index]=gate*hc_sigmoid(gate)*gate_up[base+F];
}

template<class M>
__global__ void moe_combine(const float* outputs, const float* probabilities, size_t steps, float* result) {
    constexpr size_t H = M::hidden, K = M::top_k;
    const size_t index=size_t(blockIdx.x)*256+threadIdx.x;
    if (index>=steps*H) return;
    const size_t token=index/H, col=index%H;
    float sum=0;
    for (size_t expert=0;expert<K;++expert)
        sum+=probabilities[token*(K+1)+expert]*outputs[(token*K+expert)*H+col];
    result[index]=sum+probabilities[token*(K+1)+K]*outputs[(steps*K+token)*H+col];
}
