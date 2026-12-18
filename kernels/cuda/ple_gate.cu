// The n-gram embedding's gate, one stream of one row per block (kernels/ple_gate.metal). With key the stream's slice of the
// key projection and value the shared value projection:
//   g = (rms(key) wk) . (rms(h) wq) / sqrt(DIM);  g = sign(g) sqrt(max(|g|, 1e-6));  gv = sigmoid(g) value
// `gv` gets the gated value, `gn` (what the conv reads) its RMS norm times wc. Macros: DIM, HC.
#include "cuda/model.cuh"

extern "C" __global__ void ple_gate(const float *key, const float *value, const float *h, const float *wk, const float *wq,
                                    const float *wc, float *gv, float *gn, const Ctl *ctl) {
    GG_BUILTINS
    const uint threads = blockDim.x;
    const uint tid = threadIdx.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, sgs = simdgroups_per_threadgroup;
    const uint s = blockIdx.x;
    const uint m = blockIdx.y;
    if (m >= ctl->n) return;
    const float *ks = key + (size_t(m) * HC + s) * DIM;
    const float *hs = h + (size_t(m) * HC + s) * DIM;
    const float *vm = value + size_t(m) * DIM;
    __shared__ float part[4][32];
    float kk = 0, hh = 0, vv = 0;
    for (uint i = tid; i < DIM; i += threads) {
        kk += ks[i] * ks[i];
        hh += hs[i] * hs[i];
        vv += vm[i] * vm[i];
    }
    kk = warp_sum(kk);
    hh = warp_sum(hh);
    vv = warp_sum(vv);
    if (lane == 0) {
        part[0][sg] = kk;
        part[1][sg] = hh;
        part[2][sg] = vv;
    }
    __syncthreads();
    kk = 0;
    hh = 0;
    vv = 0;
    for (uint g = 0; g < sgs; g++) {
        kk += part[0][g];
        hh += part[1][g];
        vv += part[2][g];
    }
    float dot = 0;
    for (uint i = tid; i < DIM; i += threads) dot += ks[i] * wk[s * DIM + i] * hs[i] * wq[s * DIM + i];
    dot = warp_sum(dot);
    if (lane == 0) part[3][sg] = dot;
    __syncthreads();
    dot = 0;
    for (uint g = 0; g < sgs; g++) dot += part[3][g];
    float gate = dot * rsqrtf(kk / DIM + EPS) * rsqrtf(hh / DIM + EPS) * rsqrtf(float(DIM));
    gate = copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate);
    const float open = sigmoid(gate);
    const float scale = rsqrtf(open * open * vv / DIM + EPS);
    for (uint i = tid; i < DIM; i += threads) {
        const float v = open * vm[i];
        gv[(size_t(m) * HC + s) * DIM + i] = v;
        gn[(size_t(m) * HC + s) * DIM + i] = v * scale * wc[s * DIM + i];
    }
}
