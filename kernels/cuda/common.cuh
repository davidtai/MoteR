// What the CUDA kernels share. The block decoders and codebooks (blocks/*.h, tables/*.h) are written in Metal's
// dialect and are the same files on both backends: this header is the CUDA half of that, MSL's vectors, the emitters
// the decoders hand their weights to, and the helpers of blocks/common.h. The vectors are `gg_v4<T>`: CUDA's own
// float4 and uint4 keep their names (and their 16-byte loads) for the kernels, and msl_on.h renames the Metal
// spellings only while the decoders are read.
#include <cuda_fp16.h>

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef __half half;

#define WARP 32
#define FULL_MASK 0xffffffffu

struct gg_b4 {
    bool x, y, z, w;
};

template <typename T>
struct gg_v4 {
    T x, y, z, w;
    gg_v4() = default;
    __device__ gg_v4(T a) : x(a), y(a), z(a), w(a) {}
    __device__ gg_v4(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
    template <typename U>
    __device__ gg_v4(gg_v4<U> o) : x((T)o.x), y((T)o.y), z((T)o.z), w((T)o.w) {}
};

typedef gg_v4<float> gf4;

// Component-wise arithmetic, which MSL has on its vector types and CUDA's have none of.
#define GG_OP_VV(OP) \
    template <typename T> \
    __device__ inline gg_v4<T> operator OP(gg_v4<T> a, gg_v4<T> b) { return gg_v4<T>(T(a.x OP b.x), T(a.y OP b.y), T(a.z OP b.z), T(a.w OP b.w)); }
#define GG_OP_VS(OP, S) \
    template <typename T> \
    __device__ inline gg_v4<T> operator OP(gg_v4<T> a, S b) { return gg_v4<T>(T(a.x OP b), T(a.y OP b), T(a.z OP b), T(a.w OP b)); }
#define GG_OP_SV(OP, S) \
    template <typename T> \
    __device__ inline gg_v4<T> operator OP(S a, gg_v4<T> b) { return gg_v4<T>(T(a OP b.x), T(a OP b.y), T(a OP b.z), T(a OP b.w)); }
#define GG_OPS_S(S) GG_OP_VS(+, S) GG_OP_VS(-, S) GG_OP_VS(*, S) GG_OP_VS(|, S) GG_OP_VS(&, S) GG_OP_VS(^, S) GG_OP_VS(>>, S) GG_OP_VS(<<, S)

GG_OP_VV(+)
GG_OP_VV(-)
GG_OP_VV(*)
GG_OP_VV(|)
GG_OP_VV(&)
GG_OP_VV(^)
GG_OP_VV(>>)
GG_OP_VV(<<)
GG_OPS_S(int)
GG_OPS_S(unsigned)
GG_OPS_S(float)
GG_OP_SV(*, float)
GG_OP_SV(-, float)

template <typename T>
__device__ inline gg_v4<T> &operator+=(gg_v4<T> &a, gg_v4<T> b) {
    a = a + b;
    return a;
}
template <typename T>
__device__ inline gg_v4<T> &operator|=(gg_v4<T> &a, gg_v4<T> b) {
    a = a | b;
    return a;
}

template <typename T>
__device__ inline gg_b4 operator!=(gg_v4<T> a, int b) {
    return gg_b4{a.x != (T)b, a.y != (T)b, a.z != (T)b, a.w != (T)b};
}

// MSL's bit-cast.
template <typename To, typename From>
__device__ inline To as_type(From v) {
    static_assert(sizeof(To) == sizeof(From), "as_type: sizes differ");
    To o;
    memcpy(&o, &v, sizeof(To));
    return o;
}

__device__ inline gg_v4<float> gg_select(gg_v4<float> a, gg_v4<float> b, gg_b4 c) {
    return gg_v4<float>(c.x ? b.x : a.x, c.y ? b.y : a.y, c.z ? b.z : a.z, c.w ? b.w : a.w);
}

// blocks/common.h's helpers, in this dialect. A 4-byte load of unaligned bytes goes byte by byte.
__device__ inline gg_v4<unsigned> gg_u4_load(const uint8_t *p) {
    if ((((unsigned long long)p) & 3ull) == 0ull) {
        const unsigned w = *(const unsigned *)p;
        return gg_v4<unsigned>(w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, w >> 24);
    }
    return gg_v4<unsigned>(unsigned(p[0]), unsigned(p[1]), unsigned(p[2]), unsigned(p[3]));
}
__device__ inline gg_v4<int> gg_i4_load(const uint8_t *p) {
    if ((((unsigned long long)p) & 3ull) == 0ull) {
        const unsigned w = *(const unsigned *)p;
        return gg_v4<int>(int(int8_t(w & 0xFF)), int(int8_t((w >> 8) & 0xFF)), int(int8_t((w >> 16) & 0xFF)), int(int8_t(w >> 24)));
    }
    return gg_v4<int>(int(int8_t(p[0])), int(int8_t(p[1])), int(int8_t(p[2])), int(int8_t(p[3])));
}
#define GG_U4(p) gg_u4_load((const uint8_t *)(p))
#define GG_I4(p) gg_i4_load((const uint8_t *)(p))

__device__ inline gg_v4<unsigned> gg_bytes(unsigned w) {
    return gg_v4<unsigned>(w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, w >> 24);
}

__device__ inline float gg_half(const uint8_t *b, uint off) {
    return __half2float(__ushort_as_half((unsigned short)(uint16_t(b[off]) | (uint16_t(b[off + 1]) << 8))));
}

__device__ inline uint32_t gg_u32(const uint8_t *b, uint off) {
    return uint32_t(b[off]) | (uint32_t(b[off + 1]) << 8) | (uint32_t(b[off + 2]) << 16) | (uint32_t(b[off + 3]) << 24);
}

// +-1 per weight from a sign byte, bit j set = weight j negative. `hi` picks bits 4..7.
__device__ inline gg_v4<float> gg_signs(uint bits, bool hi) {
    const gg_v4<unsigned> mask = hi ? gg_v4<unsigned>(16u, 32u, 64u, 128u) : gg_v4<unsigned>(1u, 2u, 4u, 8u);
    return gg_select(gg_v4<float>(1.0f), gg_v4<float>(-1.0f), (gg_v4<unsigned>(bits) & mask) != 0);
}

// ggml's ksigns_iq2xs[i]: 7 sign bits plus an eighth that makes the count of minus signs even.
__device__ inline uint gg_ksigns(uint i) {
    return i | ((__popc(i) & 1) << 7);
}

// The 4 magnitudes packed in one 32-bit grid word, low byte first.
__device__ inline gg_v4<float> gg_grid4(uint32_t word) {
    return gg_v4<float>(gg_v4<unsigned>(word, word >> 8, word >> 16, word >> 24) & 0xFF);
}

// The emitters a decoder hands each group of 4 weights to: o.emit(i, v) is weights [4i, 4i + 4) of the unit.

// Straight to a row of T.
template <typename T>
struct GgOut {
    T *out;
    __device__ void emit(uint i, gg_v4<float> v);
};
template <>
__device__ inline void GgOut<float>::emit(uint i, gg_v4<float> v) {
    *(float4 *)(out + 4 * i) = make_float4(v.x, v.y, v.z, v.w);
}
template <>
__device__ inline void GgOut<half>::emit(uint i, gg_v4<float> v) {
    *(__half2 *)(out + 4 * i) = __floats2half2_rn(v.x, v.y);
    *(__half2 *)(out + 4 * i + 2) = __floats2half2_rn(v.z, v.w);
}

// Four activation values as floats, in one load where the type allows.
template <typename T>
__device__ inline gg_v4<float> gg_load4(const T *p);
template <>
__device__ inline gg_v4<float> gg_load4<float>(const float *p) {
    const float4 v = *(const float4 *)p;
    return gg_v4<float>(v.x, v.y, v.z, v.w);
}
template <>
__device__ inline gg_v4<float> gg_load4<half>(const half *p) {
    const float2 a = __half22float2(*(const __half2 *)p), b = __half22float2(*(const __half2 *)(p + 2));
    return gg_v4<float>(a.x, a.y, b.x, b.y);
}

// One unit against ROWS activation rows of K values each (`x` = the unit's first value in row 0, rows STRIDE apart): a
// verify step or a decode batch pays for the weights once.
template <typename T, uint ROWS, uint STRIDE>
struct GgDot {
    const T *x;
    gg_v4<float> acc[ROWS];
    __device__ GgDot(const T *x_) : x(x_) {
#pragma unroll
        for (uint m = 0; m < ROWS; m++) acc[m] = gg_v4<float>(0.0f);
    }
    __device__ void emit(uint i, gg_v4<float> v) {
#pragma unroll
        for (uint m = 0; m < ROWS; m++) acc[m] += v * gg_load4<T>(x + m * STRIDE + 4 * i);
    }
};

// One unit against ROWS activation rows already in registers (`x`: the unit's GROUPS groups of 4 values, row after row).
template <uint ROWS, uint GROUPS>
struct GgDotRegs {
    const gg_v4<float> *x;
    gg_v4<float> acc[ROWS];
    __device__ GgDotRegs(const gg_v4<float> *x_) : x(x_) {
#pragma unroll
        for (uint m = 0; m < ROWS; m++) acc[m] = gg_v4<float>(0.0f);
    }
    __device__ void emit(uint i, gg_v4<float> v) {
#pragma unroll
        for (uint m = 0; m < ROWS; m++) acc[m] += v * x[m * GROUPS + i];
    }
};

// A unit's weights in registers, as halfs, until a tile in shared memory is free to take them.
struct GgKeep {
    __half2 v[16];
    __device__ void emit(uint i, gg_v4<float> w) {
        v[2 * i] = __floats2half2_rn(w.x, w.y);
        v[2 * i + 1] = __floats2half2_rn(w.z, w.w);
    }
};

// Weights of one row into a row of a shared tile, four at a store.
struct GgRow {
    half *row;
    __device__ void emit(uint i, gg_v4<float> v) {
        *(__half2 *)(row + 4 * i) = __floats2half2_rn(v.x, v.y);
        *(__half2 *)(row + 4 * i + 2) = __floats2half2_rn(v.z, v.w);
    }
};

// The sum over a warp, the same in every lane.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
    return v;
}

// float4 arithmetic, which MSL has and CUDA's vector types do not.
__device__ __forceinline__ float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 operator-(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
__device__ __forceinline__ float4 operator*(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float4 operator*(float4 a, float b) { return make_float4(a.x * b, a.y * b, a.z * b, a.w * b); }
__device__ __forceinline__ float4 operator*(float a, float4 b) { return b * a; }
__device__ __forceinline__ float4 operator/(float4 a, float b) { return a * (1.0f / b); }
__device__ __forceinline__ float4 &operator+=(float4 &a, float4 b) { a = a + b; return a; }
__device__ __forceinline__ float4 f4(float v) { return make_float4(v, v, v, v); }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ float hsum4(float4 a) { return a.x + a.y + a.z + a.w; }
__device__ __forceinline__ float4 fma4(float4 a, float4 b, float4 c) { return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)); }
__device__ __forceinline__ float4 half4_to_float4(const half *p) {
    const float2 a = __half22float2(*(const __half2 *)p), b = __half22float2(*(const __half2 *)(p + 2));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store4(half *p, float4 v) {
    *(__half2 *)p = __floats2half2_rn(v.x, v.y);
    *(__half2 *)(p + 2) = __floats2half2_rn(v.z, v.w);
}
__device__ __forceinline__ void store4(float *p, float4 v) { *(float4 *)p = v; }
