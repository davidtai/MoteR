// An MoE bank over a chunk on the tensor cores: out[i] = act(x[i] w[expert of i]^T) for the (token, expert) pairs sorted by
// expert (moe_sort), x [pairs, K] halfs (kernels/moe_gather.metal). An expert's run is cut into tiles of TR rows; block
// (g, t) is tile t times 64 of the expert's weight rows. Each K step every thread decodes one 32-weight unit into shared
// memory, and the warps multiply the tile's rows of x by them, 16 rows of x and 64 / WW of the weight rows each: the
// weights never leave the block, and are decoded once per TR of an expert's rows. A tile of 16 or 32 rows is for chunks
// that give an expert only a few. Macros: TY, K, N (outputs an expert), EXPERTS, TR (16, 32 or 64), and ACT: 0 the sums as floats, in sorted
// order; 2 SwiGLU's second half times the pair's routing weight, silu(gate) * v * weight, as halfs in sorted order; 3 the
// sums as halfs at the pair's own row (`order`'s). PAIR: w is a gate bank and `up` its up bank, of one type, and a block's
// weight rows 32 outputs of each: ACT 2 without the gate rows ever leaving the registers.
// Buffers: 0 x, 1 the bank, 2 out, 3 `up` (PAIR) or the gate rows (ACT 2), then the picks, the order and the runs.
#define UNIT32 1
#include "cuda/mma.cuh"
#include "cuda/quant.cuh"
#include "cuda/model.cuh"

struct Pick {
    uint id;
    float weight;
};

// A K step, and a row of `wt`: the step's weights, then 8 halfs of padding that spread the rows over the banks.
#define KS (2 * UNIT)
#define WS (KS + 8)
// A block's weight rows, and the outputs of a bank they are.
#define WR 64
#define COLS (WR / (1 + PAIR))
#if TR != 16 && TR != 32 && TR != 64
#error "moe_gather: a tile is 16, 32 or 64 rows, a piece of 16 for each warp over them"
#endif
// The warps over a tile's rows, those over its weight rows, and the 8-row pieces of weight rows a warp multiplies: piece
// p of warp `wi` is the tile's piece wi + WW p, so that a gate bank's pieces and its up bank's are NJ / 2 apart.
#define WT (TR / 16)
#define WW (4 / WT)
#define NJ (8 / WW)

#if PAIR || ACT == 2 || ACT == 3
typedef half OT;
#else
typedef float OT;
#endif

extern "C" __global__ void __launch_bounds__(128) moe_gather(const half *x, const uint8_t *w, OT *out
#if PAIR
                                                             , const uint8_t *up
#elif ACT == 2
                                                             , const float *gate
#endif
                                                             , const Pick *pick, const uint *order, const int *runs) {
    GG_BUILTINS
    GG_STAGE
    __shared__ __align__(16) half wt[WR * WS];
    __shared__ __align__(16) half xs[2][TR * WS];
    const uint tid = threadIdx.x;
    const int t = blockIdx.y;
    const int *offs = runs;
    const int *tiles = runs + EXPERTS + 1;
    if (t >= tiles[EXPERTS]) return;
    int lo = 0, hi = EXPERTS - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tiles[mid] <= t) lo = mid; else hi = mid - 1;
    }
    const int m0 = offs[lo] + (t - tiles[lo]) * TR;
    const int live = min(TR, offs[lo + 1] - m0);
    const uint n0 = blockIdx.x * COLS;
#if PAIR
    const uint8_t *we = (tid % WR < COLS ? w : up) + size_t(lo) * N * ROWB;
#else
    const uint8_t *we = w + size_t(lo) * N * ROWB;
#endif
    // This thread's weight row and which unit of a step it decodes.
    const uint wr = n0 + tid % COLS;
    const uint part = tid / WR;
    GgRow o0 = {wt + (tid % WR) * WS + part * UNIT};

    const int lane = tid & 31, warp = tid >> 5;
    const int wt_slot = warp % WT, wi = warp / WT;
    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // Stage s takes columns [k0, k0 + KS) of the tile's rows of x.
    auto load = [&](int s, int k0) {
#pragma unroll
        for (int c = tid; c < TR * KS / 8; c += 128) {
            const int r = c / (KS / 8), k = (c % (KS / 8)) * 8;
            cp_async16(&xs[s][r * WS + k], x + size_t(m0 + min(r, live - 1)) * K + k0 + k);
        }
    };
    load(0, 0);
    cp_async_commit();
    for (int u = 0, step = 0; u < K / UNIT; u += 2, step++) {
        if (u + 2 < K / UNIT) load((step + 1) & 1, (step + 1) * KS);
        cp_async_commit();
        DEQ_UNIT(we, wr, u + part, o0);
        cp_async_wait<1>();
        __syncthreads();
        const half *ta = xs[step & 1];
#pragma unroll
        for (int kk = 0; kk < KS; kk += 16) {
            uint fa[4], fb[NJ][2];
            const int r = wt_slot * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            ldmatrix_x4(fa, ta + r * WS + kk + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                uint r4[4];
                const int wrow = (wi + WW * (j + (lane >> 4))) * 8 + (lane & 7);
                ldmatrix_x4(r4, wt + wrow * WS + kk + ((lane >> 3) & 1) * 8);
                fb[j][0] = r4[0];
                fb[j][1] = r4[1];
                fb[j + 1][0] = r4[2];
                fb[j + 1][1] = r4[3];
            }
#pragma unroll
            for (int j = 0; j < NJ; j++) mma16816(acc[j], fa, fb[j][0], fb[j][1]);
        }
        __syncthreads();
    }
    // Each warp's 16 rows: the lane's and the 8 below.
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = wt_slot * 16 + (lane >> 2) + 8 * h;
        if (r >= live) continue;
        const uint pair_at = order[m0 + r];
        const float weight = pick[pair_at].weight;
#pragma unroll
        for (int j = 0; j < (PAIR ? NJ / 2 : NJ); j++) {
            const int c = (wi + WW * j) * 8 + (lane & 3) * 2;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const float v = acc[j][2 * h + e];
                const size_t to = size_t(m0 + r) * N + n0 + c + e;
#if PAIR
                out[to] = __float2half(acc[j + NJ / 2][2 * h + e] * silu(v) * weight);
#elif ACT == 2
                out[to] = __float2half(v * silu(gate[to]) * weight);
#elif ACT == 3
                out[size_t(pair_at) * N + n0 + c + e] = __float2half(v);
#else
                out[to] = v;
#endif
            }
        }
    }
}
