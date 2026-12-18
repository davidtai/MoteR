// A chunk's MoE block output: y[m] = the PICKS expert outputs (halfs, already times their routing weights) + the shared
// expert's times its gate, four outputs a thread (kernels/moe_sum.metal). The row family sums in kernels/hc.cu (MOE)
// instead. Macros: DIM, PICKS.
#include "cuda/model.cuh"

extern "C" __global__ void moe_sum(const half *experts, const float4 *shared, const float *shared_gate, float4 *y) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint m = blockIdx.y;
    if (i >= DIM / 4) return;
    float4 v = shared_gate[m] * shared[m * (DIM / 4) + i];
    for (uint e = 0; e < PICKS; e++) v += half4_to_float4(experts + (size_t(m * PICKS + e) * DIM + 4 * i));
    y[m * (DIM / 4) + i] = v;
}
