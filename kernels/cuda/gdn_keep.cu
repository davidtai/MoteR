// GatedDeltaNet's conv history after a forward: the TAPS - 1 inputs of every channel ahead of the next token
// (kernels/gdn_keep.metal). `kept` gets the history ahead of row ctl->keep. One channel per thread. Macros: CH, TAPS, XS.
#include "cuda/model.cuh"

// Channel c's history after n rows.
__device__ inline void slide(float *to, const float *state, const half *qkvz, uint c, uint n) {
    for (uint k = 0; k < TAPS - 1; k++) {
        to[c * (TAPS - 1) + k] = k + n < TAPS - 1 ? state[c * (TAPS - 1) + k + n] : __half2float(qkvz[size_t(k + n - (TAPS - 1)) * XS + c]);
    }
}

extern "C" __global__ void gdn_keep(const half *qkvz, float *state, const Ctl *ctl, float *kept) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CH) return;
    if (ctl->keep < ctl->n) slide(kept, state, qkvz, c, ctl->keep);
    slide(state, state, qkvz, c, ctl->n);
}
