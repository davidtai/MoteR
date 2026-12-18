// out[rows, N] = act(a[rows, K] b[N, K]^T) in integers on the tensor cores (kernels/cuda/gemm.cu's job, without its fp16
// dequant pass): `a` is quant_x.cu's records of the rows and `b` the weight's own blocks. A block owns TR rows by 64 outputs
// (imma.cuh's multiply) and applies the activation to its sums in registers. Macros: TY, K, N, TR, ACT (as matvec.cu's, 0
// to 2), HC, LOW, HOUT: out as halfs, and PER: rows a token. Buffers: 0 a, 1 b, 2 out, 3 what the activation reads (ACT 2:
// the gate rows), 4 the control block.
#include "cuda/imma.cuh"
#include "cuda/model.cuh"

#if HOUT
typedef half OT;
#else
typedef float OT;
#endif

extern "C" __global__ void __launch_bounds__(128) gemm_mma(const uint8_t *x, const uint8_t *w, OT *out
#if ACT == 2
                                                           , const float *aux
#endif
                                                           , const Ctl *ctl) {
    GG_BUILTINS
    DP_GRID_STAGE
    const uint tid = threadIdx.x;
    const int rows = int(ctl->n) * PER;
    const int m0 = blockIdx.y * TR;
    if (m0 >= rows) return;
    const uint n0 = blockIdx.x * WR;

    const uint8_t *src[CH];
#pragma unroll
    for (int i = 0; i < CH; i++) {
        const int c = tid + 128 * i;
        src[i] = x + size_t(m0 + min(c / PPR, rows - m0 - 1)) * (DP_SLICES * DP_REC) + c % PPR * 16;
    }
    __syncthreads();

    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tg = lane & 3;
    const int wt_slot = warp % WT, wi = warp / WT;
    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    // A weight row past the last reads the last one that exists (its sums are not stored).
    imma_run(acc, src, [&](uint row) { return w + size_t(min(n0 + row, uint(N - 1))) * NB * BB; });
#pragma unroll
    for (int j = 0; j < NJ; j++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int m = m0 + wt_slot * 16 + gid + 8 * h, n = n0 + (wi + WW * j) * 8 + tg * 2 + e;
                if (m >= rows || n >= N) continue;
                const size_t o = size_t(m) * N + n;
                float v = acc[j][2 * h + e];
#if ACT == 1
                v = n < LOW ? silu(v / HC) : 2.0f * sigmoid(v / HC);
#elif ACT == 2
                v *= silu(aux[o]);
#endif
#if HOUT
                out[o] = __float2half(v);
#else
                out[o] = v;
#endif
            }
        }
    }
}
