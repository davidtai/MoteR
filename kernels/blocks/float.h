// F32 / F16 / BF16 behind the block decoders' interface, so a float weight runs the same shape kernels: a "block" is
// one unit of UNIT values (32 for the matvecs, 4 for a load-time dequant of any length).
template <typename O>
inline void deq_f32(const device uint8_t *b, uint, thread O &o) {
    const device packed_float4 *w = (const device packed_float4 *)b;
    for (uint i = 0; i < UNIT / 4; i++) o.emit(i, float4(w[i]));
}

template <typename O>
inline void deq_f16(const device uint8_t *b, uint, thread O &o) {
    const device packed_half4 *w = (const device packed_half4 *)b;
    for (uint i = 0; i < UNIT / 4; i++) o.emit(i, float4(half4(w[i])));
}

// bf16 is the top half of an f32.
template <typename O>
inline void deq_bf16(const device uint8_t *b, uint, thread O &o) {
    const device packed_ushort4 *w = (const device packed_ushort4 *)b;
    for (uint i = 0; i < UNIT / 4; i++) o.emit(i, as_type<float4>(uint4(ushort4(w[i])) << 16));
}
