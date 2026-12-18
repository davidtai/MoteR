// Metal's spellings, for as long as the block decoders and codebooks are read (cuda/quant.cuh turns them off after):
// the address spaces mean nothing here, the vector types are common.cuh's, and `constant` is plain const (nvrtc's
// -default-device makes the tables and the decoders device code).
#define device
#define thread
#define threadgroup
#define constant const
#define float4 gg_v4<float>
#define uint4 gg_v4<unsigned>
#define int4 gg_v4<int>
#define uchar4 gg_v4<uint8_t>
#define char4 gg_v4<int8_t>
#define ushort4 gg_v4<ushort>
#define half4 gg_v4<half>
#define packed_float4 gg_v4<float>
#define packed_half4 gg_v4<half>
#define packed_ushort4 gg_v4<ushort>
#define packed_uchar4 gg_v4<uint8_t>
#define packed_char4 gg_v4<int8_t>
#define select gg_select
#define popcount __popc
