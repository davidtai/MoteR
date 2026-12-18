// out[rows, N] = act(a[rows, K] b[N, K]^T) on the tensor cores: the chunk family's linear (kernels/gemm.metal). `a` holds
// the rows as halfs and `b` the weight as halfs (dequant); the sums are f32. A block owns TM rows by TN outputs and applies
// the activation to its sums in registers. Macros: K, N, TM, TN, ACT as matvec.cu's (0 to 2), HC, LOW, HOUT: out as halfs,
// and PER: rows a token. Buffers: 0 a, 1 b, 2 out, 3 what the activation reads (ACT 2: the gate rows), 4 the control block.
#include "cuda/mma.cuh"
#include "cuda/model.cuh"

#if HOUT
typedef half OT;
#else
typedef float OT;
#endif

#define WARPS_N (TN >= 128 ? 4 : 2)
#define WARPS_M (8 / WARPS_N)
typedef TileMul<TM, TN, WARPS_M, WARPS_N> Tile;

extern "C" __global__ void __launch_bounds__(256) gemm(const half *a, const half *b, OT *out
#if ACT == 2
                                                       , const float *aux
#endif
                                                       , const Ctl *ctl) {
    __shared__ __align__(16) half sa[2 * TM * MM_LD];
    __shared__ __align__(16) half sb[2 * TN * MM_LD];
    const int rows = int(ctl->n) * PER;
    const int m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    if (m0 >= rows) return;
    Tile t;
    t.run(sa, sb, a + size_t(m0) * K, rows - m0, b + size_t(n0) * K, N - n0, K);
#pragma unroll
    for (int i = 0; i < Tile::MI; i++) {
#pragma unroll
        for (int j = 0; j < Tile::NI; j++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int m = m0 + Tile::row_of(i, 2 * h), n = n0 + Tile::col_of(j);
                if (m >= rows || n >= N) continue;
                const size_t o = size_t(m) * N + n;
                float v0 = t.acc[i][j][2 * h], v1 = t.acc[i][j][2 * h + 1];
#if ACT == 1
                v0 = n < LOW ? silu(v0 / HC) : 2.0f * sigmoid(v0 / HC);
                v1 = n + 1 < LOW ? silu(v1 / HC) : 2.0f * sigmoid(v1 / HC);
#elif ACT == 2
                const float2 ax = *(const float2 *)(aux + o);
                v0 *= silu(ax.x);
                v1 *= silu(ax.y);
#endif
#if HOUT
                *(__half2 *)(out + o) = __floats2half2_rn(v0, v1);
#else
                *(float2 *)(out + o) = make_float2(v0, v1);
#endif
            }
        }
    }
}
