// Quantizes the activation rows an integer matvec or MoE bank reads (kernels/cuda/dp4a.cuh) into records (dp_quant.cuh):
// XR rows of K values, XS apart (a multiple of 4), floats or, XH, halfs. 8 lanes to a slice, 4 values each, so a warp takes
// 4 slices in a load that is whole cache lines. Macros: K, XS, XR, XH. Buffers: 0 the values, 1 the records.
#include "cuda/common.cuh"
#include "cuda/dp_quant.cuh"

extern "C" __global__ void __launch_bounds__(128) quant_x(const
#if XH
                                                          half
#else
                                                          float
#endif
                                                              *x, uint8_t *out) {
    const uint lane = threadIdx.x & 31, part = lane & 7;
    const uint g = blockIdx.x * 16 + (threadIdx.x >> 5) * 4 + (lane >> 3);
    const bool live = g < XR * DP_SLICES;
    const uint r = g / DP_SLICES, s = g % DP_SLICES;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
#if XH
        const uint2 u = *(const uint2 *)(x + size_t(r) * XS + 32 * s + 4 * part);
        const float2 lo = __half22float2(*(const __half2 *)&u.x), hi = __half22float2(*(const __half2 *)&u.y);
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
#else
        v = *(const float4 *)(x + size_t(r) * XS + 32 * s + 4 * part);
#endif
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (uint o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, o));
    const float d = amax * (1.0f / 127.0f), id = d > 0.0f ? 1.0f / d : 0.0f;
    const int a = __float2int_rn(v.x * id), b = __float2int_rn(v.y * id), c = __float2int_rn(v.z * id), e = __float2int_rn(v.w * id);
    int sum = a + b + c + e;
#pragma unroll
    for (uint o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(FULL_MASK, sum, o);
    if (!live) return;
    uint8_t *rec = out + size_t(g) * DP_REC;
    *(int *)(rec + 4 * part) = (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | (e << 24);
    if (part == 0) *(float2 *)(rec + 32) = make_float2(d, d * float(sum));
}
