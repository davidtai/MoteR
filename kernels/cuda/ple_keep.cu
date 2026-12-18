// The n-gram conv's history after a forward (kernels/ple_keep.metal): the REACH = (TAPS - 1) * DIL rows of normed gated
// values ahead of the next token, what was kept sliding down under this forward's rows `gn`. `hist` holds it by slot:
// slot q (REACH + 1 rows) gets the history after row q, the last slot after the last row. `kept` gets the history ahead of
// row ctl->keep. One channel per thread. Macros: DIM, HC, TAPS, DIL, SLOTS.
#include "cuda/model.cuh"

#define REACH ((TAPS - 1) * DIL)

extern "C" __global__ void ple_keep(const float *gn, float *hist, const Ctl *ctl, float *kept) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HC * DIM) return;
    float old[REACH];
    for (uint i = 0; i < REACH; i++) old[i] = hist[(size_t(ctl->cur) * (REACH + 1) + i) * HC * DIM + c];
    // Channel c's history after n rows.
#define SLIDE(to, n) \
    for (uint i = 0; i < REACH; i++) (to)[i * HC * DIM + c] = i + (n) < REACH ? old[i + (n)] : gn[size_t(i + (n) - REACH) * HC * DIM + c];
    if (ctl->keep < ctl->n) SLIDE(kept, ctl->keep)
    for (uint q = 0; q < min(ctl->n, uint(SLOTS)); q++) SLIDE(hist + size_t(q) * (REACH + 1) * HC * DIM, q == SLOTS - 1 ? ctl->n : q + 1)
}
