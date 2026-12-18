// Rows of floats as halfs: out[m][K] from x[m], rows XS floats apart, four values a thread. Macros: K, XS.
#include "cuda/model.cuh"

extern "C" __global__ void to_half(const float *x, half *out, const Ctl *ctl) {
    const uint i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const uint m = blockIdx.y;
    if (i >= K || m >= ctl->n) return;
    const float *p = x + size_t(m) * XS + i;
    half *o = out + size_t(m) * K + i;
    *(__half2 *)o = __floats2half2_rn(p[0], p[1]);
    *(__half2 *)(o + 2) = __floats2half2_rn(p[2], p[3]);
}
