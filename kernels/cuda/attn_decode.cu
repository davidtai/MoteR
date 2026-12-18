// Single-pass FlashDecoding attention for the row family (M <= max_rows), the query heads of a KV head together
// (kernels/attn_decode.metal): its keys and values are read from memory once for all SHARE of its query heads. A block is
// one (KV head, row, split): a warp per query head, taking SHARE keys a step cooperatively (each loads one key's K and V
// into shared tiles, which all of them read) and keeping an online softmax of its own (q pre-scaled by log2(e)/sqrt(HD)
// so it uses single-instruction exp2). SPLITS blocks take every SPLITS-th step of the visible keys and leave their
// partials (max, sum, accumulator) in `part`; kernels/attn_combine.cu merges them. The next step's loads are issued
// before the current one is computed. Macros: HEADS, KV, HD, KVS, BUDGET, RATIO, SPLITS.
#include "cuda/model.cuh"

#define SHARE (HEADS / KV)
#define VPL (HD / 128)
#define PS (HD + 4)

extern "C" __global__ void attn_decode(const float *q, const half *kc, const half *vc, float *part, const Ctl *ctl, const uint *sel) {
    GG_BUILTINS
    const uint g = blockIdx.x;
    const uint m = blockIdx.y;
    const uint split = blockIdx.z;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    if (m >= ctl->n) return;
    const uint h = g * SHARE + sg;
    const Visible keys = visible(ctl, m, sel);
    const float scale = rsqrtf(float(HD)) * LOG2E;

    float4 qr[VPL];
#pragma unroll
    for (uint v = 0; v < VPL; v++) qr[v] = *(const float4 *)(q + size_t(m * HEADS + h) * HD + (v * 32 + lane) * 4) * scale;
    const half *kb = kc + g * HD;
    const half *vb = vc + g * HD;

    // [buffer][K or V][key of the step][4 halfs of the key]
    __shared__ uint2 tile[2][2][SHARE][VPL * 32];

    float m_i = NEG_INF;
    float l_i = 0.0f;
    float4 acc[VPL];
#pragma unroll
    for (uint v = 0; v < VPL; v++) acc[v] = f4(0.0f);

    // This warp's key of a step (one past the end loads the step's first, which scores nothing).
    uint2 kr[VPL];
    uint2 vr[VPL];
    uint i = split * SHARE;
    auto fetch = [&](uint first) {
        const uint at = first + sg;
        const size_t off = size_t(keys.token(at < keys.count ? at : first)) * KVS;
#pragma unroll
        for (uint v = 0; v < VPL; v++) {
            kr[v] = *(const uint2 *)(kb + off + (v * 32 + lane) * 4);
            vr[v] = *(const uint2 *)(vb + off + (v * 32 + lane) * 4);
        }
    };
    if (i < keys.count) fetch(i);
    for (uint b = 0; i < keys.count; i += SPLITS * SHARE, b ^= 1) {
#pragma unroll
        for (uint v = 0; v < VPL; v++) {
            tile[b][0][sg][v * 32 + lane] = kr[v];
            tile[b][1][sg][v * 32 + lane] = vr[v];
        }
        __syncthreads();
        if (i + SPLITS * SHARE < keys.count) fetch(i + SPLITS * SHARE);
        float score[SHARE];
        float top = m_i;
#pragma unroll
        for (uint u = 0; u < SHARE; u++) {
            float dot_s = 0.0f;
#pragma unroll
            for (uint v = 0; v < VPL; v++) {
                const uint2 k2 = tile[b][0][u][v * 32 + lane];
                dot_s += dot4(qr[v], half4_to_float4((const half *)&k2));
            }
            score[u] = i + u < keys.count ? warp_sum(dot_s) : NEG_INF;
            top = fmaxf(top, score[u]);
        }
        const float alpha = m_i == NEG_INF ? 0.0f : exp2f(m_i - top);
        l_i *= alpha;
#pragma unroll
        for (uint v = 0; v < VPL; v++) acc[v] = acc[v] * alpha;
#pragma unroll
        for (uint u = 0; u < SHARE; u++) {
            const float p = exp2f(score[u] - top);
            l_i += p;
#pragma unroll
            for (uint v = 0; v < VPL; v++) {
                const uint2 v2 = tile[b][1][u][v * 32 + lane];
                acc[v] = fma4(f4(p), half4_to_float4((const half *)&v2), acc[v]);
            }
        }
        m_i = top;
    }

    float *out = part + (size_t(m * HEADS + h) * SPLITS + split) * PS;
    if (lane == 0) *(float2 *)out = make_float2(m_i, l_i);
#pragma unroll
    for (uint v = 0; v < VPL; v++) *(float4 *)(out + 4 + (v * 32 + lane) * 4) = acc[v];
}
