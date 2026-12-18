// A chunk's (token, expert) pairs sorted by expert, for moe_gather (kernels/moe_sort.metal): order[i] is the pair (token *
// PICKS + slot) at sorted place i, in no particular order within an expert; `runs` is each expert's first place [EXPERTS +
// 1], then its first tile of TR places [EXPERTS + 1] (the last of each: the total). One block counts the pairs of each
// expert, turns the counts into places, and hands them out. Macros: EXPERTS, PICKS, TR.
#include "cuda/model.cuh"

struct Pick {
    uint id;
    float weight;
};

extern "C" __global__ void moe_sort(const Pick *pick, uint *order, int *runs, const Ctl *ctl) {
    __shared__ int next[EXPERTS];
    const uint tid = threadIdx.x;
    const uint threads = blockDim.x;
    const uint pairs = ctl->n * PICKS;
    if (tid < EXPERTS) next[tid] = 0;
    __syncthreads();
    for (uint p = tid; p < pairs; p += threads) atomicAdd(&next[pick[p].id], 1);
    __syncthreads();
    int first = 0, tile = 0;
    if (tid < EXPERTS) {
        for (uint e = 0; e < tid; e++) {
            const int count = next[e];
            first += count;
            tile += (count + TR - 1) / TR;
        }
        const int mine = next[tid];
        runs[tid] = first;
        runs[EXPERTS + 1 + tid] = tile;
        if (tid == EXPERTS - 1) {
            runs[EXPERTS] = first + mine;
            runs[2 * EXPERTS + 1] = tile + (mine + TR - 1) / TR;
        }
    }
    __syncthreads();
    if (tid < EXPERTS) next[tid] = first;
    __syncthreads();
    for (uint p = tid; p < pairs; p += threads) order[atomicAdd(&next[pick[p].id], 1)] = p;
}
