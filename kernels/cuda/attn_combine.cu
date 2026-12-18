// The SPLITS partial softmaxes of a query head (kernels/attn_decode.cu) merged (kernels/attn_combine.metal): out = sum_w
// acc_w 2^(m_w - m) / sum_w l_w 2^(m_w - m), times sigmoid(the head's gate). A thread a float4 of the head. Macros:
// HEADS, HD, SPLITS.
#include "cuda/model.cuh"

#define PS (HD + 4)

extern "C" __global__ void attn_combine(const float *part, const float *qg, float *out, const Ctl *ctl) {
    const uint h = blockIdx.x;
    const uint m = blockIdx.y;
    const uint tid = threadIdx.x;
    if (m >= ctl->n) return;
    const float *base = part + size_t(m * HEADS + h) * SPLITS * PS;
    float m_all = NEG_INF;
    for (uint w = 0; w < SPLITS; w++) m_all = fmaxf(m_all, base[w * PS]);
    float l_all = 0.0f;
    float4 sum = f4(0.0f);
    for (uint w = 0; w < SPLITS; w++) {
        const float *p = base + w * PS;
        if (p[1] == 0.0f) continue;
        const float f = exp2f(p[0] - m_all);
        l_all += p[1] * f;
        sum += *(const float4 *)(p + 4 + 4 * tid) * f;
    }
    const float4 gv = *(const float4 *)(qg + (size_t(m * HEADS + h) * 2 + 1) * HD + 4 * tid);
    *(float4 *)(out + size_t(m * HEADS + h) * HD + 4 * tid) = (sum / l_all) * sigmoid4(gv);
}
