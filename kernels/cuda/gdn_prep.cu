// What GatedDeltaNet's recurrence reads, one head of one row per block of DK threads (kernels/gdn_prep.metal): the causal
// depthwise conv over the q | k | v projections and silu; q and k l2-normed, q also / sqrt(DK); and per value head the
// state's log decay and the write strength, `gb` = log decay [NV] | strength [NV]. Macros: NK, NV, DK, CH, TAPS, XS.
#include "cuda/model.cuh"

extern "C" __global__ void gdn_prep(const half *qkvz, const float *w, const float *state, const float *ba, const float *a,
                                    const float *dt, half *gin, float *gb, const Ctl *ctl) {
    GG_BUILTINS
    const uint h = blockIdx.x;
    const uint m = blockIdx.y;
    const uint j = threadIdx.x;
    if (m >= ctl->n) return;
    const uint c = h * DK + j;
    float v = 0;
    for (uint k = 0; k < TAPS; k++) {
        const uint back = TAPS - 1 - k;
        v += w[c * TAPS + k] * (back <= m ? __half2float(qkvz[size_t(m - back) * XS + c]) : state[c * (TAPS - 1) + TAPS - 1 + m - back]);
    }
    v = silu(v);
    __shared__ float part[DK / 32];
    if (h < 2 * NK) {
        v *= rsqrtf(group_sum(v * v, part, thread_index_in_simdgroup, simdgroup_index_in_threadgroup, simdgroups_per_threadgroup) + 1e-6f);
        if (h < NK) v *= rsqrtf(float(DK));
    } else if (j == 0) {
        const uint t = h - 2 * NK;
        const float rate = ba[m * 2 * NV + NV + t] + dt[t];
        gb[m * 2 * NV + t] = a[t] * (rate > 20.0f ? rate : __logf(1.0f + __expf(rate)));
        gb[m * 2 * NV + NV + t] = sigmoid(ba[m * 2 * NV + t]);
    }
    gin[size_t(m) * CH + c] = __float2half(v);
}
