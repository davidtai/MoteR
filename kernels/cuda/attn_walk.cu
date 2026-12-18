// Attention over a chunk (kernels/attn_walk.metal): two warps per row and key-value head, each with half of its query heads
// (the sums of more do not fit a lane's registers). A lane holds HD / 32 dims of its heads' queries and outputs; the keys go
// by a block of RATIO at a time, the softmax carried along. q and out are halfs [row][head][HD], the gate the second half
// of a head's `qg` row. Macros: HEADS, KV, HD, KVS, BUDGET, RATIO.
// Buffers: 0 q, 1 the key cache, 2 the value cache, 3 qg, 4 out, 5 the control block, 6 the picked blocks.
#include "cuda/model.cuh"

// A warp's query heads.
#define SHARE (HEADS / KV / 2)
#define PICKS (BUDGET / RATIO)
// A lane's dims, in fours.
#define W (HD / 128)

#if RATIO != 4 || HD % 128 != 0
#error "attn_walk: a block is four keys, a lane's dims come in fours"
#endif

extern "C" __global__ void __launch_bounds__(64) attn_walk(const half *q, const half *kc, const half *vc, const float *qg, half *out, const Ctl *ctl, const uint *sel) {
    GG_BUILTINS
    const uint m = blockIdx.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    if (m >= ctl->n) return;
    const int last = int(ctl->pos + m);
    const int complete = (last + 1) / RATIO;
    const int nsel = min(PICKS, complete);
    const int ntail = last + 1 - complete * RATIO;
    // The blocks to walk: the row's picks (every block while they fit the budget), then the unfinished one.
    const int walk = nsel + (ntail > 0 ? 1 : 0);
    const uint *blk = sel + m * PICKS;
    const uint head = m * HEADS + (blockIdx.y * 2 + sg) * SHARE;
    const uint dim = lane * 4 * W;
    const half *kb = kc + blockIdx.y * HD + dim;
    const half *vb = vc + blockIdx.y * HD + dim;
    // exp2 below: the scores in bits.
    const float scale = rsqrtf(float(HD)) * LOG2E;

    float4 qa[SHARE][W], o[SHARE][W];
    float best[SHARE], total[SHARE];
#pragma unroll
    for (uint h = 0; h < SHARE; h++) {
#pragma unroll
        for (uint w = 0; w < W; w++) {
            qa[h][w] = half4_to_float4(q + size_t(head + h) * HD + dim + 4 * w);
            o[h][w] = f4(0.0f);
        }
        best[h] = -3.0e38f;
        total[h] = 0.0f;
    }
    for (int u = 0; u < walk; u++) {
        const int block = u >= nsel ? complete : complete > PICKS ? int(blk[u]) : u;
        const int seen = u < nsel ? RATIO : ntail;
        // Keys past the row's own are masked, but a weight of 0 must not meet a value never written.
        float4 k[RATIO][W], v[RATIO][W];
#pragma unroll
        for (int j = 0; j < RATIO; j++) {
            const size_t row = size_t(min(block * RATIO + j, last)) * KVS;
#pragma unroll
            for (uint w = 0; w < W; w++) {
                k[j][w] = half4_to_float4(kb + row + 4 * w);
                v[j][w] = half4_to_float4(vb + row + 4 * w);
            }
        }
#pragma unroll
        for (uint h = 0; h < SHARE; h++) {
            float s[RATIO];
#pragma unroll
            for (int j = 0; j < RATIO; j++) {
                float4 d = f4(0.0f);
#pragma unroll
                for (uint w = 0; w < W; w++) d += qa[h][w] * k[j][w];
                s[j] = j < seen ? warp_sum(hsum4(d)) * scale : NEG_INF;
            }
            const float now = fmaxf(best[h], fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])));
            if (now != best[h]) {
                const float fade = exp2f(best[h] - now);
                total[h] *= fade;
#pragma unroll
                for (uint w = 0; w < W; w++) o[h][w] = o[h][w] * fade;
                best[h] = now;
            }
#pragma unroll
            for (int j = 0; j < RATIO; j++) {
                s[j] = exp2f(s[j] - now);
                total[h] += s[j];
#pragma unroll
                for (uint w = 0; w < W; w++) o[h][w] = fma4(f4(s[j]), v[j][w], o[h][w]);
            }
        }
    }
#pragma unroll
    for (uint h = 0; h < SHARE; h++) {
        const float *gate = qg + size_t(head + h) * 2 * HD + HD + dim;
        half *to = out + size_t(head + h) * HD + dim;
#pragma unroll
        for (uint w = 0; w < W; w++) store4(to + 4 * w, o[h][w] / total[h] * sigmoid4(*(const float4 *)(gate + 4 * w)));
    }
}
