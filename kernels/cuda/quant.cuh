// The weight side of every CUDA kernel, quant.h's twin: macro TY picks the block decoder, K is the weights per row, and
// the macros it defines are the same (BE, BB, UNIT, UPB, NB, ROWB, DEQ_AT, DEQ_UNIT, GG_STAGE). The decoders are the
// Metal ones, read through msl_on.h; they are device code by nvrtc's -default-device.
// GG_STAGE, first statement of a kernel, copies an IQ codebook into shared memory, where
// the data-dependent reads of a decode do not queue as they do on global memory. GG_NO_STAGE reads it in place.
#include "cuda/common.cuh"
#include "cuda/msl_on.h"
#include "quant_types.h"
#include "cuda/msl_off.h"

#define GG_STAGE_LANE (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z))
#define GG_STAGE_STEP (blockDim.x * blockDim.y * blockDim.z)

#if defined(GG_GRID) && !defined(GG_NO_STAGE)
#ifdef GG_DEQ_H
// The IQ2 grids of 8 magnitudes an entry stage as two half4 each (exact): a lookup skips the byte unpack.
#define GG_STAGE \
    __shared__ gg_v4<half> gg_grid[2 * GG_GRID_LEN]; \
    for (uint gg_i = GG_STAGE_LANE; gg_i < GG_GRID_LEN; gg_i += GG_STAGE_STEP) { \
        const uint64_t gg_e = GG_GRID[gg_i]; \
        gg_grid[2 * gg_i] = gg_v4<half>(gg_grid4(uint32_t(gg_e))); \
        gg_grid[2 * gg_i + 1] = gg_v4<half>(gg_grid4(uint32_t(gg_e >> 32))); \
    } \
    __syncthreads();
#define DEQ_AT(w, row, blk, u, o) GG_DEQ_H((w) + (size_t(row) * NB + (blk)) * BB, u, o, gg_grid)
#else
#define GG_STAGE \
    __shared__ GG_GRID_T gg_grid[GG_GRID_LEN]; \
    for (uint gg_i = GG_STAGE_LANE; gg_i < GG_GRID_LEN; gg_i += GG_STAGE_STEP) gg_grid[gg_i] = GG_GRID[gg_i]; \
    __syncthreads();
#define DEQ_AT(w, row, blk, u, o) GG_DEQ((w) + (size_t(row) * NB + (blk)) * BB, u, o, gg_grid)
#endif
#else
#define GG_STAGE
#define DEQ_AT(w, row, blk, u, o) GG_DEQ((w) + (size_t(row) * NB + (blk)) * BB, u, o)
#endif

#ifndef DEQ_UNIT
#define DEQ_UNIT(w, row, u, o) DEQ_AT(w, row, (u) / UPB, (u) % UPB, o)
#endif
