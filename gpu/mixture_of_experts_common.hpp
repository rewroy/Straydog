#pragma once
// mixture_of_experts.hpp, in moe.cu: the product kernel the resident experts' launches use, for a Qwen model (Device::qwen_model).
void launch_moe_product(int model, unsigned blocks, hipStream_t stream, const float* gate_up, size_t routes, float* product);
