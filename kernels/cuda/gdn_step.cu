// GatedDeltaNet's recurrence and output gate, one value head per block of DK * LANES threads (kernels/gdn_step.metal),
// in llama.cpp's tiled head order: value head t pairs with key head t % NK. Per token, with S the head's [key dim, value
// dim] state:
//   q, k l2-normed (q also / sqrt(DK));  S *= exp(a softplus(alpha + dt));  delta = (v - S^T k) sigmoid(beta)
//   S += k delta^T;  o = S^T q;  out = w o / rms(o) * sigmoid(z)
// LANES consecutive lanes own value dim j, holding its DK-wide column of S in registers across all ctl->n tokens.
// Macros: NK, NV, DK, XS, SLOTS, SLOT, LANES.
#include "cuda/model.cuh"

#define VECS (DK / (4 * LANES))
#define SGS ((DK * LANES) / 32)

extern "C" __global__ void gdn_step(const float *qkvz, const float *ba, const float *a, const float *dt, const float *w,
                                    float *state, float *out, const Ctl *ctl) {
    GG_BUILTINS
    const uint t = blockIdx.x;
    const uint tid = threadIdx.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint j = tid / LANES;
    const uint p = tid % LANES;
    __shared__ float part[3][SGS];
    __shared__ float4 qsh[DK / 4];
    __shared__ float4 ksh[DK / 4];
    float *slot = state + (size_t(t) * DK + j) * DK;

    // Load this value dim's column of S once from the starting slot into registers.
    const float4 *col0 = (const float4 *)(slot + size_t(ctl->cur) * SLOT);
    float4 sv[VECS];
#pragma unroll
    for (uint i = 0; i < VECS; i++) sv[i] = col0[i * LANES + p];

    for (uint m = 0; m < ctl->n; m++) {
        float4 *next = (float4 *)(slot + size_t(min(m, uint(SLOTS - 1))) * SLOT);
        const float *row = qkvz + size_t(m) * XS;
        const float *q = row + (t % NK) * DK;
        const float *k = row + (NK + t % NK) * DK;
        if (tid < DK / 4) {
            qsh[tid] = *(const float4 *)(q + 4 * tid);
            ksh[tid] = *(const float4 *)(k + 4 * tid);
        }
        const float qj = p == 0 ? q[j] : 0.0f;
        const float kj = p == 0 ? k[j] : 0.0f;
        float qq = warp_sum(qj * qj);
        float kk = warp_sum(kj * kj);
        if (lane == 0) {
            part[0][sg] = qq;
            part[1][sg] = kk;
        }
        __syncthreads();
        qq = 0;
        kk = 0;
        for (uint g = 0; g < SGS; g++) {
            qq += part[0][g];
            kk += part[1][g];
        }
        const float qs = rsqrtf(qq + 1e-6f) * rsqrtf(float(DK));
        const float ks = rsqrtf(kk + 1e-6f);
        const float beta = sigmoid(ba[m * 2 * NV + t]);
        const float rate = ba[m * 2 * NV + NV + t] + dt[t];
        const float decay = __expf(a[t] * (rate > 20.0f ? rate : __logf(1.0f + __expf(rate))));

        float4 mem4 = f4(0.0f);
#pragma unroll
        for (uint i = 0; i < VECS; i++) mem4 += sv[i] * ksh[i * LANES + p];
        float mem = hsum4(mem4);
        for (uint off = 1; off < LANES; off <<= 1) mem += __shfl_xor_sync(FULL_MASK, mem, off);

        const float v = row[(2 * NK + t) * DK + j];
        const float delta = (v - decay * ks * mem) * beta;
        const float kd = ks * delta;

        float4 o4 = f4(0.0f);
#pragma unroll
        for (uint i = 0; i < VECS; i++) {
            const uint idx = i * LANES + p;
            const float4 s = sv[i] * decay + ksh[idx] * kd;
            sv[i] = s;
            next[idx] = s;
            o4 += s * qsh[idx];
        }
        float o = hsum4(o4);
        for (uint off = 1; off < LANES; off <<= 1) o += __shfl_xor_sync(FULL_MASK, o, off);
        o *= qs;

        float oo = warp_sum(p == 0 ? o * o : 0.0f);
        if (lane == 0) part[2][sg] = oo;
        __syncthreads();
        if (p == 0) {
            oo = 0;
            for (uint g = 0; g < SGS; g++) oo += part[2][g];
            const float z = row[(2 * NK + NV + t) * DK + j];
            out[(size_t(m) * NV + t) * DK + j] = w[j] * o * rsqrtf(oo / DK + EPS) * sigmoid(z);
        }
        if (m + 1 < ctl->n) __syncthreads();
    }
}
