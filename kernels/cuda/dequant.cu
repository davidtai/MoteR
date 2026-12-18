// Raw ggml blocks as plain numbers: out[i] for weight i of the tensor read flat (K = its weights), one decode unit a
// thread (kernels/dequant.metal). Macros: TY, K, HALF (out as halfs), STAGE (an IQ codebook goes to shared memory first).
#if !STAGE
#define GG_NO_STAGE
#endif
#define FLOAT_UNIT 4
#include "cuda/quant.cuh"
#include "cuda/model.cuh"

#if HALF
typedef half OUT;
#else
typedef float OUT;
#endif

extern "C" __global__ void dequant(const uint8_t *w, OUT *out) {
    GG_STAGE
    const size_t u = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (u >= K / UNIT) return;
    GgOut<OUT> o{out + u * UNIT};
    DEQ_AT(w, 0, u / UPB, u % UPB, o);
}
