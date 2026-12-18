// GatedDeltaNet's causal depthwise conv over the q | k | v projections, in place, one channel per thread
// (kernels/gdn_conv.metal). Macros: CH, TAPS, XS, SLOTS, SLOT.
#include "cuda/model.cuh"

extern "C" __global__ void gdn_conv(float *qkv, const float *w, float *state, const Ctl *ctl) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CH) return;
    float s[TAPS];
    for (uint k = 0; k < TAPS - 1; k++) s[k] = state[size_t(ctl->cur) * SLOT + c * (TAPS - 1) + k];
    for (uint m = 0; m < ctl->n; m++) {
        s[TAPS - 1] = qkv[size_t(m) * XS + c];
        float v = 0;
        for (uint k = 0; k < TAPS; k++) v += w[c * TAPS + k] * s[k];
        qkv[size_t(m) * XS + c] = silu(v);
        for (uint k = 0; k < TAPS - 1; k++) {
            s[k] = s[k + 1];
            state[size_t(min(m, uint(SLOTS - 1))) * SLOT + c * (TAPS - 1) + k] = s[k];
        }
    }
}
