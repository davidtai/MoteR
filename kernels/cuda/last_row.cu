// A chunk forward's last row of streams, for its readout as a forward of one row (kernels/last_row.metal). Macro: XS.
#include "cuda/model.cuh"

extern "C" __global__ void last_row(const float *h, float *to, const Ctl *ctl) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < XS) to[i] = h[size_t(ctl->n - 1) * XS + i];
}
