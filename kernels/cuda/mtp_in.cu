// The MTP head's input, one token per block (kernels/mtp_in.metal): HC rows of 2 DIM for nextn.eh_proj, a stream each. A row
// is the token's embedding RMS-normed times `ew`, then that stream as it was left for the token before, normed over all the
// streams at once times `hw` (halfs under HALF, for the chunk family). The streams before row m of a forward are row m - 1
// of `h`; before its first row, what the state kept (`last`, in slot `cur`). A forward from position 0 has no head row for
// its first token. DRAFT: the one row, off `last`. Macros: DIM, HC, HALF, DRAFT, SLOT.
#include "cuda/model.cuh"

#if HALF
typedef half OT;
#else
typedef float OT;
#endif

__device__ __forceinline__ OT to_ot(float v) {
#if HALF
    return __float2half(v);
#else
    return v;
#endif
}

extern "C" __global__ void mtp_in(const float *e, const float *h, const float *last, const float *ew, const float *hw, OT *out, const Ctl *ctl) {
    GG_BUILTINS
    const uint threads = blockDim.x;
    const uint tid = threadIdx.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, sgs = simdgroups_per_threadgroup;
    const uint r = blockIdx.y;
#if DRAFT
    if (r != 0) return;
    const uint m = 0;
#else
    const uint m = r + (ctl->pos == 0);
    if (m >= ctl->n) return;
#endif
    const float *x = m == 0 ? last + size_t(ctl->cur) * SLOT : h + size_t(m - 1) * HC * DIM;
    const float *er = e + size_t(r) * DIM;
    __shared__ float part[32];
    float sq = 0;
    for (uint i = tid; i < DIM; i += threads) sq += er[i] * er[i];
    const float es = rsqrtf(group_sum(sq, part, lane, sg, sgs) / DIM + EPS);
    sq = 0;
    for (uint i = tid; i < HC * DIM; i += threads) sq += x[i] * x[i];
    const float xs = rsqrtf(group_sum(sq, part, lane, sg, sgs) / (HC * DIM) + EPS);
    OT *o = out + size_t(r) * HC * 2 * DIM;
    for (uint i = tid; i < DIM; i += threads) {
        const OT v = to_ot(er[i] * es * ew[i]);
        for (uint s = 0; s < HC; s++) o[s * 2 * DIM + i] = v;
    }
    for (uint i = tid; i < HC * DIM; i += threads) o[(i / DIM) * 2 * DIM + DIM + i % DIM] = to_ot(x[i] * xs * hw[i]);
}
