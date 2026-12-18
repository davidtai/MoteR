// The n-gram embedding into the streams, one channel of one row per thread: h += gv + silu(conv), a causal depthwise conv
// over the normed gated values `gn` with taps DIL tokens apart (kernels/ple_conv.metal). A tap reaches a row of this
// forward or, before it, of `hist`: the REACH = (TAPS - 1) * DIL rows ahead of the forward (ple_keep), in the state's
// slot `cur`. Macros: DIM, HC, TAPS, DIL.
#include "cuda/model.cuh"

#define REACH ((TAPS - 1) * DIL)

extern "C" __global__ void ple_conv(float *h, const float *gv, const float *gn, const float *hist, const float *w, const Ctl *ctl) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint m = blockIdx.y;
    if (m >= ctl->n || c >= HC * DIM) return;
    hist += size_t(ctl->cur) * (REACH + 1) * HC * DIM;
    float v = 0;
    for (uint k = 0; k < TAPS; k++) {
        const uint back = (TAPS - 1 - k) * DIL;
        if (back > ctl->pos + m) continue;
        v += w[c * TAPS + k] * (back <= m ? gn[size_t(m - back) * HC * DIM + c] : hist[size_t(REACH + m - back) * HC * DIM + c]);
    }
    h[size_t(m) * HC * DIM + c] += gv[size_t(m) * HC * DIM + c] + silu(v);
}
