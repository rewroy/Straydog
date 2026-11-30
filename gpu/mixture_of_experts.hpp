// Shared MoE elementwise kernels (SiLU gate*up and top-10 + shared combine).
__global__ void moe_product(const float* gate_up, size_t routes, float* product) { SD_KERNEL_ACQUIRE;
    const size_t index=size_t(blockIdx.x)*256+threadIdx.x;
    if (index>=routes*640) return;
    const size_t base=(index/640)*1280+index%640;
    const float gate=gate_up[base];
    product[index]=gate*hc_sigmoid(gate)*gate_up[base+640];
}

__global__ void moe_combine(const float* outputs, const float* probabilities, size_t steps, float* result) {
    const size_t index=size_t(blockIdx.x)*256+threadIdx.x;
    if (index>=steps*2560) return;
    const size_t token=index/2560, col=index%2560;
    float sum=0;
    for (size_t expert=0;expert<10;++expert)
        sum+=probabilities[token*11+expert]*outputs[(token*10+expert)*2560+col];
    result[index]=sum+probabilities[token*11+10]*outputs[(steps*10+token)*2560+col];
}
