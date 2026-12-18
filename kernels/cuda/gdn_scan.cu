// GatedDeltaNet's recurrence over a forward's rows, in llama.cpp's tiled head order: value head t pairs with key head
// t % NK (kernels/gdn_scan.metal's contract, run token by token). Per token, with S the head's [value dim][key dim] state
// and gdn_prep's q, k, v, log decay g and strength b:
//   S *= exp(g);  u = b (v - S k);  S += u k^T;  o = S q
// A block takes JD value dims of a head, LP lanes to a value dim, each holding its share of the dim's key row of S in
// registers across all ctl->n rows; the tokens' q, k and decays are staged CT at a time. `gin` is gdn_prep's q | k | v,
// halfs, `state` [NV][value dim][key dim], `kept` a copy ahead of row ctl->keep, `out` [row][NV][DK] floats.
// Macros: NK, NV, DK (128), CH. Buffers 0 to 5 as kernels/gdn_scan.metal's (its `work` at 6 is not used).
#include "cuda/model.cuh"

#if DK != 128
#error "gdn_scan: a lane holds 16 of a state row's 128 keys"
#endif
#define JD 32
#define LP 8
#define CT 16
#define KV4 (DK / 4 / LP)

extern "C" __global__ void __launch_bounds__(JD * LP) gdn_scan(const half *gin, const float *gb, float *state, float *out, const Ctl *ctl, float *kept) {
    const uint t = blockIdx.y;
    const uint tid = threadIdx.x;
    const uint j = blockIdx.x * JD + tid / LP;
    const uint p = tid % LP;
    const uint key = t % NK;
    const uint n = ctl->n, keep = ctl->keep;
    __shared__ float4 qs[CT][DK / 4];
    __shared__ float4 ks[CT][DK / 4];
    __shared__ float decay[CT], beta[CT];
    float4 *row = (float4 *)(state + (size_t(t) * DK + j) * DK);
    float4 s[KV4];
#pragma unroll
    for (uint c = 0; c < KV4; c++) s[c] = row[c * LP + p];

    for (uint m0 = 0; m0 < n; m0 += CT) {
        const uint cnt = min(uint(CT), n - m0);
        __syncthreads();
        for (uint e = tid; e < cnt * (DK / 4); e += JD * LP) {
            const uint tt = e / (DK / 4), i = e % (DK / 4);
            const half *r = gin + size_t(m0 + tt) * CH;
            qs[tt][i] = half4_to_float4(r + key * DK + 4 * i);
            ks[tt][i] = half4_to_float4(r + (NK + key) * DK + 4 * i);
        }
        if (tid < cnt) {
            decay[tid] = expf(gb[size_t(m0 + tid) * 2 * NV + t]);
            beta[tid] = gb[size_t(m0 + tid) * 2 * NV + NV + t];
        }
        __syncthreads();
        for (uint tt = 0; tt < cnt; tt++) {
            const uint m = m0 + tt;
            if (m == keep) {
                float4 *to = (float4 *)(kept + (size_t(t) * DK + j) * DK);
#pragma unroll
                for (uint c = 0; c < KV4; c++) to[c * LP + p] = s[c];
            }
            float4 acc = f4(0.0f);
#pragma unroll
            for (uint c = 0; c < KV4; c++) acc += s[c] * ks[tt][c * LP + p];
            float mem = hsum4(acc);
#pragma unroll
            for (uint off = 1; off < LP; off <<= 1) mem += __shfl_xor_sync(FULL_MASK, mem, off);
            const float v = __half2float(gin[size_t(m) * CH + (2 * NK + t) * DK + j]);
            const float kd = (v - decay[tt] * mem) * beta[tt];
            float4 oacc = f4(0.0f);
#pragma unroll
            for (uint c = 0; c < KV4; c++) {
                s[c] = s[c] * decay[tt] + ks[tt][c * LP + p] * kd;
                oacc += s[c] * qs[tt][c * LP + p];
            }
            float o = hsum4(oacc);
#pragma unroll
            for (uint off = 1; off < LP; off <<= 1) o += __shfl_xor_sync(FULL_MASK, o, off);
            if (p == 0) out[(size_t(m) * NV + t) * DK + j] = o;
        }
    }
#pragma unroll
    for (uint c = 0; c < KV4; c++) row[c * LP + p] = s[c];
}
