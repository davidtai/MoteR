// The streams the trunk left for a forward's tokens, kept for the MTP head's next row (kernels/mtp_keep.metal): slot q of
// the state's `last` (a slot SLOT floats after another) gets row q's, the last slot the last row's, and `kept` those ahead
// of row ctl->keep. One channel per thread. Macros: DIM, HC, SLOTS, SLOT.
#include "cuda/model.cuh"

extern "C" __global__ void mtp_keep(const float *h, float *last, const Ctl *ctl, float *kept) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HC * DIM) return;
    if (ctl->keep < ctl->n) kept[c] = h[size_t(ctl->keep - 1) * HC * DIM + c];
    for (uint q = 0; q < min(ctl->n, uint(SLOTS)); q++) {
        last[size_t(q) * SLOT + c] = h[size_t(q == SLOTS - 1 ? ctl->n - 1 : q) * HC * DIM + c];
    }
}
