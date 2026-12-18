// GatedDeltaNet's output from its recurrence's: out = w o / rms(o) * sigmoid(z), as the halfs the chunk family's linears
// take, one value head of one row per block of DK threads (kernels/gdn_gate.metal). z is the last NV DK halfs of the
// row's `qkvz`. Macros: NK, NV, DK, XS.
#include "cuda/model.cuh"

extern "C" __global__ void gdn_gate(const float *o, const half *qkvz, const float *w, const Ctl *ctl, half *out) {
    GG_BUILTINS
    const uint t = blockIdx.x;
    const uint m = blockIdx.y;
    const uint j = threadIdx.x;
    if (m >= ctl->n) return;
    __shared__ float part[DK / 32];
    const size_t at = (size_t(m) * NV + t) * DK + j;
    const float v = o[at];
    const float total = group_sum(v * v, part, thread_index_in_simdgroup, simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);
    out[at] = __float2half(w[j] * v * rsqrtf(total / DK + EPS) * sigmoid(__half2float(qkvz[size_t(m) * XS + (2 * NK + NV + t) * DK + j])));
}
