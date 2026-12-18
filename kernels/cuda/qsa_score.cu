// QSA's score of one block for one row per warp: the sum over the indexer's heads of relu(q . key) / sqrt(ID)
// (kernels/qsa_score.metal). A lane holds its slice of every head's q in registers and reads a block's key once,
// coalesced; a block of SGS warps takes SGS * BPS blocks, a warp BPS of them in turn. `scores` rows are SCAP wide.
// Macros: IH, ID, RATIO, IKS, SCAP, SGS, BPS.
#include "cuda/model.cuh"

extern "C" __global__ void qsa_score(const float *q, const half *blocks, float *scores, const Ctl *ctl) {
    GG_BUILTINS
    const uint m = blockIdx.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    if (m >= ctl->n) return;
    const uint count = (ctl->pos + m + 1) / RATIO;
    constexpr uint C = (ID / 4 + 31) / 32;
    float4 qv[IH][C];
#pragma unroll
    for (uint h = 0; h < IH; h++) {
#pragma unroll
        for (uint c = 0; c < C; c++) {
            const uint d4 = c * 32 + lane;
            qv[h][c] = d4 * 4 < ID ? *(const float4 *)(q + (m * IH + h) * ID + 4 * d4) : f4(0.0f);
        }
    }
    for (uint j = 0; j < BPS; j++) {
        const uint b = (blockIdx.x * SGS + sg) * BPS + j;
        if (b >= count) return;
        const half *k = blocks + size_t(b) * IKS;
        float4 acc[IH];
#pragma unroll
        for (uint h = 0; h < IH; h++) acc[h] = f4(0.0f);
#pragma unroll
        for (uint c = 0; c < C; c++) {
            const uint d4 = c * 32 + lane;
            if (d4 * 4 >= ID) break;
            const float4 kv = half4_to_float4(k + 4 * d4);
#pragma unroll
            for (uint h = 0; h < IH; h++) acc[h] += kv * qv[h][c];
        }
        float total = 0;
#pragma unroll
        for (uint h = 0; h < IH; h++) total += fmaxf(warp_sum(hsum4(acc[h])), 0.0f);
        // abs: a sum of relus is never below zero, and qsa_select orders scores by their bits, where -0 would lead.
        if (lane == 0) scores[size_t(m) * SCAP + b] = fabsf(total) * rsqrtf(float(ID));
    }
}
