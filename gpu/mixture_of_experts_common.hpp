#pragma once
// mixture_of_experts.hpp, in moe.cu: the product kernel the resident experts' launches use.
void launch_moe_product(unsigned blocks, hipStream_t stream, const float* gate_up, size_t routes, float* product);
