// The rows a chunk's sorted (token, expert) pairs multiply: out[i] = x[order[i] / PICKS], halfs, eight a thread
// (kernels/moe_rows.metal). Macros: DIM, PICKS.
#include "cuda/model.cuh"

extern "C" __global__ void moe_rows(const half *x, const uint *order, half *out, const Ctl *ctl) {
    const uint i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const uint row = blockIdx.y;
    if (i >= DIM || row >= ctl->n * PICKS) return;
    *(uint4 *)(out + size_t(row) * DIM + i) = *(const uint4 *)(x + size_t(order[row] / PICKS) * DIM + i);
}
