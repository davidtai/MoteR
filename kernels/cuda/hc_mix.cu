// A hyper-connection's read: out[m][i] = mean over the HC streams s of sigmoid(a[m] . up[s * DIM + i]) * hn[m][s * DIM +
// i], with `a` the low-rank activations (rows XS apart) and `hn` the normed streams (kernels/hc_mix.metal). A
// simdgroup packs 32 / (HC * (K / UNIT)) outputs in parallel: a lane a unit of one stream's row.
// Macros: TY, K (the low rank), N (HC * DIM), M, XS, HC, DIM.
#include "cuda/quant.cuh"
#include "cuda/model.cuh"

#define MV_UNITS (K / UNIT)
#define GROUP_LANES (HC * MV_UNITS)
#if GROUP_LANES > 32 || (32 % GROUP_LANES) != 0 || (MV_UNITS & (MV_UNITS - 1)) != 0 || (HC & (HC - 1)) != 0
#error "hc_mix: the low rank's units and the streams must pack a warp"
#endif
#define PER_SG (32 / GROUP_LANES)

extern "C" __global__ void hc_mix(const uint8_t *w, const float *a, const float *hn, float *out) {
    GG_BUILTINS
    GG_STAGE
    const uint lid = thread_index_in_simdgroup;
    const uint slot = lid / GROUP_LANES;
    const uint rem = lid % GROUP_LANES;
    const uint s = rem / MV_UNITS;
    const uint u = rem % MV_UNITS;
    const uint i = (blockIdx.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * PER_SG + slot;
    const bool live = i < DIM;
    GgDot<float, M, XS> o(a + u * UNIT);
    if (live) DEQ_AT(w, i + s * DIM, u / UPB, u % UPB, o);
#pragma unroll
    for (uint m = 0; m < M; m++) {
        float dot = o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
        for (uint off = 1; off < MV_UNITS; off <<= 1) dot += __shfl_xor_sync(FULL_MASK, dot, off);
        float v = live && u == 0 ? sigmoid(dot) * hn[(m * HC + s) * DIM + i] : 0.0f;
        for (uint off = MV_UNITS; off < GROUP_LANES; off <<= 1) v += __shfl_xor_sync(FULL_MASK, v, off);
        if (rem == 0 && live) out[m * DIM + i] = v / HC;
    }
}
