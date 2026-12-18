// Rows of a weight as f32, COPIES times side by side: out[m] = COPIES x row m of w (kernels/rows.metal). Macros: TY,
// K, COPIES, IDS.
#define GG_NO_STAGE
#define FLOAT_UNIT 4
#include "cuda/quant.cuh"
#include "cuda/model.cuh"

struct Copies {
    float *out;
    __device__ void emit(uint i, gg_v4<float> v) {
        for (uint c = 0; c < COPIES; c++) *(float4 *)(out + c * K + 4 * i) = make_float4(v.x, v.y, v.z, v.w);
    }
};

extern "C" __global__ void rows(const uint8_t *w, float *out, const Ctl *ctl) {
    const uint u = blockIdx.x * blockDim.x + threadIdx.x;
    const uint m = blockIdx.y;
    if (u >= K / UNIT) return;
#if IDS
    if (ctl->ids[m] >> 31) return;
#endif
    Copies o = {out + size_t(m) * COPIES * K + u * UNIT};
    DEQ_AT(w, m, u / UPB, u % UPB, o);
}
