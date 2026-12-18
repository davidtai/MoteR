// What the trunk's CUDA kernels share, model.h's twin: the per-step control block the host fills (src/model.zig `Ctl`),
// the activations, and Metal's thread builtins as locals so a kernel reads as the Metal one does.
#include "cuda/common.cuh"

#define MAX_ROWS 8192
#define ROPE_PAIRS 32
#define EPS 1e-6f

struct Ctl {
    uint pos;
    uint n;
    uint keep;
    uint cur;
    uint ids[MAX_ROWS];
    float cos[MAX_ROWS][ROPE_PAIRS];
    float sin[MAX_ROWS][ROPE_PAIRS];
    float block_cos[MAX_ROWS][ROPE_PAIRS];
    float block_sin[MAX_ROWS][ROPE_PAIRS];
};

// The built-ins a kernel names the Metal way, for blocks of any shape: lanes number along x, then y, then z.
#define GG_BUILTINS \
    const uint3 threadgroup_position_in_grid = make_uint3(blockIdx.x, blockIdx.y, blockIdx.z); \
    const uint thread_index_in_threadgroup = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z); \
    const uint thread_index_in_simdgroup = thread_index_in_threadgroup & 31u; \
    const uint simdgroup_index_in_threadgroup = thread_index_in_threadgroup >> 5; \
    const uint simdgroups_per_threadgroup = (blockDim.x * blockDim.y * blockDim.z) >> 5; \
    const uint threads_per_simdgroup = 32; \
    (void)threadgroup_position_in_grid; (void)thread_index_in_threadgroup; (void)thread_index_in_simdgroup; \
    (void)simdgroup_index_in_threadgroup; (void)simdgroups_per_threadgroup; (void)threads_per_simdgroup;

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float4 sigmoid4(float4 x) { return make_float4(sigmoid(x.x), sigmoid(x.y), sigmoid(x.z), sigmoid(x.w)); }

// The sum of `v` over the block, the same in every thread: `part` is a shared float per warp.
__device__ __forceinline__ float group_sum(float v, float *part, uint lane, uint sg, uint sgs) {
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[sg] = v;
    __syncthreads();
    float total = 0;
    for (uint g = 0; g < sgs; g++) total += part[g];
    return total;
}

#ifdef ROPE
#define ROPE_PARTNER(d) ((d) >= ROPE / 2 ? (d) - ROPE / 2 : (d) + ROPE / 2)
__device__ __forceinline__ float rope(float v, float other, uint d, const float *c, const float *s) {
    const uint i = d % (ROPE / 2);
    return d >= ROPE / 2 ? v * c[i] + other * s[i] : v * c[i] - other * s[i];
}
#endif

#ifdef BUDGET
struct Visible {
    uint blocks;
    uint picked;
    uint count;
    const uint *sel;
    __device__ uint token(uint i) const {
        if (picked == blocks) return i;
        return i < picked * RATIO ? sel[i / RATIO] * RATIO + i % RATIO : blocks * RATIO + i - picked * RATIO;
    }
};

__device__ __forceinline__ Visible visible(const Ctl *ctl, uint m, const uint *sel) {
    const uint seen = ctl->pos + m + 1;
    Visible v;
    v.blocks = seen / RATIO;
    v.picked = min(v.blocks, uint(BUDGET / RATIO));
    v.count = v.picked * RATIO + seen - v.blocks * RATIO;
    v.sel = sel + m * (BUDGET / RATIO);
    return v;
}
#endif

#define NEG_INF __int_as_float(0xff800000)
#define LOG2E 1.4426950408889634f

// The sum of `v` over the lanes before this one, and over the warp.
__device__ __forceinline__ uint warp_prefix(uint v, uint lane) {
    uint x = v;
#pragma unroll
    for (uint o = 1; o < 32; o <<= 1) {
        const uint y = __shfl_up_sync(FULL_MASK, x, o);
        if (lane >= o) x += y;
    }
    return x - v;
}
