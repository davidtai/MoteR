// QSA's indexer inputs, one vector of one row per block of ID threads (kernels/qsa_prep.metal). Groups 0..IH are the query
// heads: RMS norm times qw, rope at the row's position, into `q` (only for a row that has blocks to pick). Group IH is
// the row's key: stored raw in `keys`, and when the row completes a block of RATIO tokens, the block's key into `blocks`:
// the mean of its raw keys, RMS norm times kw, rope at the block's first position. KEYS: the grid is the keys' groups
// alone. Macros: IH, ID, ROPE, RATIO, IKS, BUDGET, KEYS.
#include "cuda/model.cuh"

extern "C" __global__ void qsa_prep(const float *iq, const float *ik, const float *qw, const float *kw, float *q, half *keys,
                                    half *blocks, const Ctl *ctl) {
    GG_BUILTINS
    const uint u = blockIdx.x + KEYS * IH;
    const uint m = blockIdx.y;
    const uint d = threadIdx.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    if (m >= ctl->n) return;
    const uint pos = ctl->pos + m;
    __shared__ float part[ID / 32];
    if (u < IH) {
        if ((pos + 1) / RATIO <= BUDGET / RATIO) return;
        const float *x = iq + (m * IH + u) * ID;
        const float scale = rsqrtf(group_sum(x[d] * x[d], part, lane, sg, ID / 32) / ID + EPS);
        float v = x[d] * scale * qw[d];
        if (d < ROPE) v = rope(v, x[ROPE_PARTNER(d)] * scale * qw[ROPE_PARTNER(d)], d, ctl->cos[m], ctl->sin[m]);
        q[(m * IH + u) * ID + d] = v;
        return;
    }
    keys[size_t(pos) * IKS + d] = __float2half(ik[m * ID + d]);
    if (pos % RATIO != RATIO - 1) return;
    // Every key as the history rounds it, whether this forward or an earlier one stored it.
    float mean[2];
    for (uint e = 0; e < 2; e++) {
        const uint at = e == 0 ? d : ROPE_PARTNER(d % ROPE);
        float total = 0;
        for (uint j = 0; j < RATIO; j++) {
            const uint token = pos + 1 - RATIO + j;
            total += token >= ctl->pos ? __half2float(__float2half(ik[(token - ctl->pos) * ID + at])) : __half2float(keys[size_t(token) * IKS + at]);
        }
        mean[e] = total / RATIO;
    }
    const float scale = rsqrtf(group_sum(mean[0] * mean[0], part, lane, sg, ID / 32) / ID + EPS);
    float v = mean[0] * scale * kw[d];
    if (d < ROPE) v = rope(v, mean[1] * scale * kw[ROPE_PARTNER(d)], d, ctl->block_cos[m], ctl->block_sin[m]);
    blocks[size_t(pos / RATIO) * IKS + d] = __float2half(v);
}
