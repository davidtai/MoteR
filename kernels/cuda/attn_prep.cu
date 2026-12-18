// Attention's inputs, one head of one row per block of HD threads (kernels/attn_prep.metal). Groups 0..HEADS are the query
// heads: RMS norm times w, rope, into `q` (halfs under HALF, for the chunk family's tile). The next KV are the key heads:
// the same, appended to the key cache at the row's position. The last KV are the value heads, appended as they are. A row
// of `qg` is per head the query then its output gate; the caches are [token][KVS halfs] with this layer's KV * HD at the
// bound offset. KEYS: the grid starts at the key heads. Macros: HEADS, KV, HD, ROPE, KVS, HALF, KEYS.
#include "cuda/model.cuh"

#if HALF
typedef half QT;
#else
typedef float QT;
#endif

__device__ __forceinline__ QT to_qt(float v) {
#if HALF
    return __float2half(v);
#else
    return v;
#endif
}

extern "C" __global__ void attn_prep(const float *qg, const float *kraw, const float *vraw, const float *qw, const float *kw, QT *q,
                                     half *kc, half *vc, const Ctl *ctl) {
    GG_BUILTINS
    const uint u = blockIdx.x + KEYS * HEADS;
    const uint m = blockIdx.y;
    const uint d = threadIdx.x;
    if (m >= ctl->n) return;
    const size_t at = size_t(ctl->pos + m) * KVS;
    if (u >= HEADS + KV) {
        const uint h = u - HEADS - KV;
        vc[at + h * HD + d] = __float2half(vraw[(m * KV + h) * HD + d]);
        return;
    }
    const bool query = u < HEADS;
    const float *x = query ? qg + (m * HEADS + u) * 2 * HD : kraw + (m * KV + u - HEADS) * HD;
    const float *w = query ? qw : kw;
    __shared__ float part[HD / 32];
    const float total = group_sum(x[d] * x[d], part, thread_index_in_simdgroup, simdgroup_index_in_threadgroup, HD / 32);
    const float scale = rsqrtf(total / HD + EPS);
    float v = x[d] * scale * w[d];
    if (d < ROPE) {
        const bool hi = d >= ROPE / 2;
        const uint pair = hi ? d - ROPE / 2 : d + ROPE / 2;
        const float other = x[pair] * scale * w[pair];
        const float c = ctl->cos[m][d % (ROPE / 2)];
        const float s = ctl->sin[m][d % (ROPE / 2)];
        v = hi ? v * c + other * s : v * c - other * s;
    }
    if (query) q[(m * HEADS + u) * HD + d] = to_qt(v);
    else kc[at + (u - HEADS) * HD + d] = __float2half(v);
}
