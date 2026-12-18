// The activations of an integer matvec, 8 bits per value with a scale per 32 (ggml's q8_1): a slice's record is its 8
// words of 4 int8, its scale d, and d times the sum of its values, padded to 48 bytes (three 16-byte loads). Rows are
// DP_SLICES records, K / 32.
#define DP_SLICES (K / 32)
#define DP_REC 48

// What a lane of the matvec reads of a record.
struct DpSlice {
    int4 q[2];
    float d, s;
};
__device__ __forceinline__ DpSlice dp_load(const uint8_t *rows, uint slice) {
    const int4 *p = (const int4 *)(rows + size_t(slice) * DP_REC);
    DpSlice r;
    r.q[0] = p[0];
    r.q[1] = p[1];
    const float2 ds = *(const float2 *)(p + 2);
    r.d = ds.x;
    r.s = ds.y;
    return r;
}
