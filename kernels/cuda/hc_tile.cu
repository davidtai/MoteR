// A hyper-connection's read over a chunk on the tensor cores, the streams mixed down to one (kernels/hc_tile.metal):
//   x[m][i] = the mean over the HC streams s of sigmoid(low[m] . up[s DIM + i]) * hn[m][s DIM + i]
// A block is 64 rows by 64 dims over 2 x 2 warps: for each stream the low-rank product in registers, weighed into the sums. `a` is the
// low-rank rows as halfs, `up` the weight as halfs, `hn` the normed streams as halfs; x gets floats and xh halfs.
// Macros: DIM, HC, LOW. Buffers: 0 a, 1 up, 2 hn, 3 x, 4 xh, 5 the control block.
#include "cuda/mma.cuh"
#include "cuda/model.cuh"

typedef TileMul<64, 64, 2, 2> Tile;

extern "C" __global__ void __launch_bounds__(128) hc_tile(const half *a, const half *up, const half *hn, float *x, half *xh, const Ctl *ctl) {
    __shared__ __align__(16) half sa[2 * 64 * MM_LD];
    __shared__ __align__(16) half sb[2 * 64 * MM_LD];
    const int rows = ctl->n;
    const int m0 = blockIdx.y * 64, i0 = blockIdx.x * 64;
    if (m0 >= rows) return;
    float sum[Tile::MI][Tile::NI][4] = {};
    for (int s = 0; s < HC; s++) {
        Tile t;
        t.run(sa, sb, a + size_t(m0) * LOW, rows - m0, up + size_t(s * DIM + i0) * LOW, 64, LOW);
#pragma unroll
        for (int i = 0; i < Tile::MI; i++) {
#pragma unroll
            for (int j = 0; j < Tile::NI; j++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int m = m0 + Tile::row_of(i, e), d = i0 + Tile::col_of(j) + (e & 1);
                    if (m >= rows) continue;
                    sum[i][j][e] += sigmoid(t.acc[i][j][e]) * __half2float(hn[(size_t(m) * HC + s) * DIM + d]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Tile::MI; i++) {
#pragma unroll
        for (int j = 0; j < Tile::NI; j++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int m = m0 + Tile::row_of(i, 2 * h), d = i0 + Tile::col_of(j);
                if (m >= rows) continue;
                const float v0 = sum[i][j][2 * h] / HC, v1 = sum[i][j][2 * h + 1] / HC;
                *(float2 *)(x + size_t(m) * DIM + d) = make_float2(v0, v1);
                *(__half2 *)(xh + size_t(m) * DIM + d) = __floats2half2_rn(v0, v1);
            }
        }
    }
}
