//! ggml tensor types, their block geometry, and the CPU reference dequant (the test oracle: the GPU decoders are
//! checked against it, and it against ggml's own output in tests/fixtures). Ported from mote's src/quants.zig,
//! itself lifted from mlx-serve (src/sdk/quant/gguf/quants.zig); the engine itself never dequantizes on the CPU.
//!
//! Every function keeps the Zig code's order of f32 operations, so that the results are the same bits.

mod iq_tables;

#[cfg(test)]
mod tests;

use iq_tables as tables;

/// A ggml tensor type that this port can decode. The discriminants are the on-disk GGUF tensor type ids. A file
/// may name other ids: `GgmlType::from_id` gives `None` for them, where Zig had the enum's `_` and `supported()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    Iq1M = 29,
    Bf16 = 30,
}

impl GgmlType {
    /// Every type, in the order of its id.
    pub const ALL: [GgmlType; 22] = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq1S,
        GgmlType::Iq4Nl,
        GgmlType::Iq3S,
        GgmlType::Iq2S,
        GgmlType::Iq4Xs,
        GgmlType::Iq1M,
        GgmlType::Bf16,
    ];

    /// The on-disk GGUF tensor type id.
    pub fn id(self) -> u32 {
        self as u32
    }

    /// The type of an on-disk id, `None` for one that this port can't decode.
    pub fn from_id(id: u32) -> Option<GgmlType> {
        for i in 0..GgmlType::ALL.len() {
            if GgmlType::ALL[i].id() == id {
                return Some(GgmlType::ALL[i]);
            }
        }
        None
    }

    /// ggml's name of the type, as Zig's `@tagName` gave it.
    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "f32",
            GgmlType::F16 => "f16",
            GgmlType::Q4_0 => "q4_0",
            GgmlType::Q4_1 => "q4_1",
            GgmlType::Q5_0 => "q5_0",
            GgmlType::Q5_1 => "q5_1",
            GgmlType::Q8_0 => "q8_0",
            GgmlType::Q2K => "q2_k",
            GgmlType::Q3K => "q3_k",
            GgmlType::Q4K => "q4_k",
            GgmlType::Q5K => "q5_k",
            GgmlType::Q6K => "q6_k",
            GgmlType::Iq2Xxs => "iq2_xxs",
            GgmlType::Iq2Xs => "iq2_xs",
            GgmlType::Iq3Xxs => "iq3_xxs",
            GgmlType::Iq1S => "iq1_s",
            GgmlType::Iq4Nl => "iq4_nl",
            GgmlType::Iq3S => "iq3_s",
            GgmlType::Iq2S => "iq2_s",
            GgmlType::Iq4Xs => "iq4_xs",
            GgmlType::Iq1M => "iq1_m",
            GgmlType::Bf16 => "bf16",
        }
    }

    /// Weights per block.
    pub fn block_elems(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 | GgmlType::Iq4Nl => 32,
            GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq2S
            | GgmlType::Iq4Xs
            | GgmlType::Iq1S
            | GgmlType::Iq1M => 256,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 | GgmlType::Bf16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
            GgmlType::Q2K => 84,
            GgmlType::Q3K => 110,
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
            GgmlType::Iq2Xxs => 66,
            GgmlType::Iq3Xxs => 98,
            GgmlType::Iq4Nl => 18,
            GgmlType::Iq3S => 110,
            GgmlType::Iq2S => 82,
            GgmlType::Iq2Xs => 74,
            GgmlType::Iq4Xs => 136,
            GgmlType::Iq1S => 50,
            GgmlType::Iq1M => 56,
        }
    }

    /// Weights per decode unit of the GPU kernels (kernels/quant.h; a float type's unit is the kernel's choice).
    pub fn unit_elems(self) -> usize {
        match self {
            GgmlType::Q4K | GgmlType::Q5K => 64,
            GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q6K => 128,
            _ => {
                let elems = self.block_elems();
                if elems < 32 { elems } else { 32 }
            }
        }
    }

    pub fn is_quantized(self) -> bool {
        self.block_elems() > 1
    }
}

/// Zig's `error.UnsupportedType` has no variant here: a `GgmlType` is always one that this port decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLength,
}

/// Whole blocks of any type as f32.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), Error> {
    let be = ty.block_elems();
    let bb = ty.block_bytes();
    if dst.len() % be != 0 || src.len() != dst.len() / be * bb {
        return Err(Error::BadLength);
    }
    let mut i = 0;
    while i < dst.len() / be {
        let blk = &src[i * bb..i * bb + bb];
        let y = &mut dst[i * be..i * be + be];
        match ty {
            GgmlType::F32 => y[0] = f32::from_bits(read_u32(blk, 0)),
            GgmlType::F16 => y[0] = half(blk, 0),
            GgmlType::Bf16 => y[0] = f32::from_bits((read_u16(blk, 0) as u32) << 16),
            GgmlType::Q4_0 => q4_0(blk, y, -8.0, 0.0, 2),
            GgmlType::Q4_1 => q4_0(blk, y, 0.0, half(blk, 2), 4),
            GgmlType::Q5_0 => q5_0(blk, y, -16.0, 0.0, 6),
            GgmlType::Q5_1 => q5_0(blk, y, 0.0, half(blk, 2), 8),
            GgmlType::Q8_0 => q8_0(blk, y),
            GgmlType::Q2K => q2_k(blk, y),
            GgmlType::Q3K => q3_k(blk, y),
            GgmlType::Q4K => q45_k(blk, y, false),
            GgmlType::Q5K => q45_k(blk, y, true),
            GgmlType::Q6K => q6_k(blk, y),
            GgmlType::Iq2Xxs => iq2_xxs(blk, y),
            GgmlType::Iq2S => iq2_s(blk, y),
            GgmlType::Iq3Xxs => iq3_xxs(blk, y),
            GgmlType::Iq3S => iq3_s(blk, y),
            GgmlType::Iq4Nl => iq4_nibbles(&blk[2..18], y, half(blk, 0)),
            GgmlType::Iq4Xs => iq4_xs(blk, y),
            GgmlType::Iq2Xs => iq2_xs(blk, y),
            GgmlType::Iq1S => iq1_s(blk, y),
            GgmlType::Iq1M => iq1_m(blk, y),
        }
        i += 1;
    }
    Ok(())
}

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// IEEE half-precision bits as f32. Every half is exact in f32, so this is the conversion that Zig's
/// `@floatCast(@as(f16, ..))` makes. Rattle has no `f16` type.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exponent = ((h >> 10) & 0x1F) as u32;
    let mantissa = (h & 0x3FF) as u32;
    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        // A subnormal half is mantissa * 2^-24, which f32 holds exactly. 0x3380_0000 is 2^-24.
        let magnitude = mantissa as f32 * f32::from_bits(0x3380_0000);
        return if sign != 0 { -magnitude } else { magnitude };
    }
    if exponent == 31 {
        // Infinity, or a NaN with the same payload bits.
        return f32::from_bits(sign | 0x7F80_0000 | (mantissa << 13));
    }
    f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13))
}

fn half(b: &[u8], off: usize) -> f32 {
    f16_to_f32(read_u16(b, off))
}

/// The grids pack one magnitude per byte, low byte first.
fn grid_byte(entry: u64, j: usize) -> f32 {
    ((entry >> (8 * j)) as u8) as f32
}

fn sign(bits: u8, j: usize) -> f32 {
    if bits & tables::KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 }
}

/// Q4_0 / Q4_1: 16 nibble bytes at `qs`, low nibbles first; y = (q + off) * d + m.
fn q4_0(b: &[u8], y: &mut [f32], off: f32, m: f32, qs: usize) {
    let d = half(b, 0);
    for j in 0..16 {
        let q = b[qs + j];
        y[j] = ((q & 0xF) as f32 + off) * d + m;
        y[j + 16] = ((q >> 4) as f32 + off) * d + m;
    }
}

/// Q5_0 / Q5_1: fifth bits in the u32 before the nibbles, bit j for weight j, bit j + 16 for weight j + 16.
fn q5_0(b: &[u8], y: &mut [f32], off: f32, m: f32, qs: usize) {
    let d = half(b, 0);
    let qh = read_u32(b, qs - 4);
    for j in 0..16 {
        let q = b[qs + j];
        let sh = j as u32;
        let low = (q & 0xF) | ((((qh >> sh) << 4) & 0x10) as u8);
        let high = (q >> 4) | (((qh >> (sh + 12)) & 0x10) as u8);
        y[j] = (low as f32 + off) * d + m;
        y[j + 16] = (high as f32 + off) * d + m;
    }
}

fn q8_0(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for j in 0..32 {
        y[j] = (b[2 + j] as i8) as f32 * d;
    }
}

fn q2_k(b: &[u8], y: &mut [f32]) {
    let scales = &b[0..16];
    let d = half(b, 80);
    let min = half(b, 82);
    let mut yi = 0;
    for n in 0..2 {
        let q = &b[16 + 32 * n..16 + 32 * n + 32];
        for j in 0..4 {
            for h in 0..2 {
                let sc = scales[n * 8 + j * 2 + h];
                let dl = d * (sc & 0xF) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    let v = q[16 * h + l];
                    y[yi] = dl * ((v >> (2 * j)) & 3) as f32 - ml;
                    yi += 1;
                }
            }
        }
    }
}

fn q3_k(b: &[u8], y: &mut [f32]) {
    let hm = &b[0..32];
    let d_all = half(b, 108);
    let kmask1: u32 = 0x03030303;
    let kmask2: u32 = 0x0f0f0f0f;
    let mut aux = [0u32; 4];
    for i in 0..3 {
        aux[i] = read_u32(b, 96 + 4 * i);
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

    let mut yi = 0;
    for n in 0..2 {
        let q = &b[32 + 32 * n..32 + 32 * n + 32];
        for j in 0..4 {
            let m = 1u8 << (n * 4 + j);
            for h in 0..2 {
                let is = n * 8 + j * 2 + h;
                let sc = ((aux[is / 4] >> (8 * (is % 4))) as u8) as i8;
                let dl = d_all * (sc as i32 - 32) as f32;
                for l in 0..16 {
                    let low = ((q[16 * h + l] >> (2 * j)) & 3) as i32;
                    let high: i32 = if hm[16 * h + l] & m != 0 { 0 } else { 4 };
                    y[yi] = dl * (low - high) as f32;
                    yi += 1;
                }
            }
        }
    }
}

fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        return ((q[j] & 63) as f32, (q[j + 4] & 63) as f32);
    }
    (
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f32,
        ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32,
    )
}

/// Q4_K and Q5_K share the layout, Q5_K adds a high-bit plane (qh).
fn q45_k(b: &[u8], y: &mut [f32], five: bool) {
    let d = half(b, 0);
    let min = half(b, 2);
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = if five { &b[48..176] } else { &b[16..144] };
    let mut yi = 0;
    for j in 0..4 {
        let ql = &qs[32 * j..32 * j + 32];
        for h in 0..2 {
            let (sc, mn) = scale_min_k4(2 * j + h, scales);
            let dl = d * sc;
            let ml = min * mn;
            let hbit = 1u8 << (2 * j + h);
            for l in 0..32 {
                let v = ql[l];
                let mut q: u8 = if h == 0 { v & 0xF } else { v >> 4 };
                if five && qh[l] & hbit != 0 {
                    q += 16;
                }
                y[yi] = dl * q as f32 - ml;
                yi += 1;
            }
        }
    }
}

fn q6_k(b: &[u8], y: &mut [f32]) {
    let d = half(b, 208);
    for n in 0..2 {
        let ql = &b[64 * n..64 * n + 64];
        let qh = &b[128 + 32 * n..128 + 32 * n + 32];
        let sc = &b[192 + 8 * n..192 + 8 * n + 8];
        for l in 0..32 {
            let is = l / 16;
            let lows = [ql[l] & 0xF, ql[l + 32] & 0xF, ql[l] >> 4, ql[l + 32] >> 4];
            for k in 0..4 {
                let q = (lows[k] | (((qh[l] >> (2 * k)) & 3) << 4)) as i32 - 32;
                let s = sc[is + 2 * k] as i8;
                y[128 * n + 32 * k + l] = d * s as f32 * q as f32;
            }
        }
    }
}

fn iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for ib32 in 0..8 {
        let aux8 = &b[2 + 8 * ib32..2 + 8 * ib32 + 8];
        let aux1 = read_u32(aux8, 4);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = tables::IQ2XXS_GRID[aux8[l] as usize];
            let signs = tables::KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = db * grid_byte(grid, j) * sign(signs, j);
            }
        }
    }
}

fn iq2_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..34];
    let signs = &b[34..66];
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25,
            d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
            let grid = tables::IQ2S_GRID[idx];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = db[l / 2] * grid_byte(grid, j) * sign(signs[4 * ib32 + l], j);
            }
        }
    }
}

fn iq3_xxs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..66];
    for ib32 in 0..8 {
        let aux = read_u32(b, 66 + 4 * ib32);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = tables::KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            for g in 0..2 {
                let grid = tables::IQ3XXS_GRID[qs[8 * ib32 + 2 * l + g] as usize] as u64;
                for j in 0..4 {
                    y[32 * ib32 + 8 * l + 4 * g + j] = db * grid_byte(grid, j) * sign(signs, 4 * g + j);
                }
            }
        }
    }
}

fn iq3_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs = &b[74..106];
    let scales = &b[106..110];
    for ib32 in 0..8 {
        let nib = if ib32 % 2 == 0 { scales[ib32 / 2] & 0xF } else { scales[ib32 / 2] >> 4 };
        let db = d * (1 + 2 * nib as u32) as f32;
        for l in 0..4 {
            for g in 0..2 {
                let hi = ((qh[ib32] as usize) << (8 - g - 2 * l)) & 256;
                let grid = tables::IQ3S_GRID[qs[8 * ib32 + 2 * l + g] as usize | hi] as u64;
                for j in 0..4 {
                    y[32 * ib32 + 8 * l + 4 * g + j] = db * grid_byte(grid, j) * sign(signs[4 * ib32 + l], 4 * g + j);
                }
            }
        }
    }
}

/// 32 weights from 16 bytes of codebook nibbles, shared by IQ4_NL and IQ4_XS.
fn iq4_nibbles(qs: &[u8], y: &mut [f32], d: f32) {
    for j in 0..16 {
        let q = qs[j];
        y[j] = d * tables::KVALUES_IQ4NL[(q & 0xF) as usize] as f32;
        y[j + 16] = d * tables::KVALUES_IQ4NL[(q >> 4) as usize] as f32;
    }
}

fn iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let scales_h = read_u16(b, 2);
    for ib in 0..8 {
        let lo = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF;
        let ls = lo as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
        iq4_nibbles(&b[8 + 16 * ib..8 + 16 * ib + 16], &mut y[32 * ib..32 * ib + 32], d * (ls - 32) as f32);
    }
}

fn iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let scales = &b[66..74];
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25,
            d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let q = read_u16(b, 2 + 2 * (4 * ib32 + l));
            let grid = tables::IQ2XS_GRID[(q & 511) as usize];
            let signs = tables::KSIGNS_IQ2XS[(q >> 9) as usize];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = db[l / 2] * grid_byte(grid, j) * sign(signs, j);
            }
        }
    }
}

const IQ1_DELTA: f32 = 0.125;

/// 8 weights of the IQ1 grid: byte j of the entry holds weight j + 1 in its low nibble and weight j + 4 + 1 in its
/// high one.
fn iq1_group(y: &mut [f32], idx: usize, dl: f32, negative: bool) {
    let grid = tables::IQ1S_GRID_GPU[idx];
    let delta: f32 = if negative { -IQ1_DELTA } else { IQ1_DELTA };
    for j in 0..4 {
        let byte = (grid >> (8 * j)) as u8;
        y[j] = dl * ((byte & 0xF) as f32 - 1.0 + delta);
        y[j + 4] = dl * ((byte >> 4) as f32 - 1.0 + delta);
    }
}

fn iq1_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for ib in 0..8 {
        let qh = read_u16(b, 34 + 2 * ib);
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        for l in 0..4 {
            let idx = b[2 + 4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
            iq1_group(&mut y[32 * ib + 8 * l..32 * ib + 8 * l + 8], idx, dl, qh & 0x8000 != 0);
        }
    }
}

fn iq1_m(b: &[u8], y: &mut [f32]) {
    let mut sc = [0u16; 4];
    for i in 0..4 {
        sc[i] = read_u16(b, 48 + 2 * i);
    }
    // The block's f16 scale is the top nibble of each scale word.
    let d_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32(d_bits);
    for ib in 0..8 {
        for l in 0..4 {
            let dl = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3 * (l / 2))) & 7) + 1) as f32;
            let qh = b[32 + 2 * ib + l / 2] >> (4 * (l % 2));
            let idx = b[4 * ib + l] as usize | (((qh & 7) as usize) << 8);
            iq1_group(&mut y[32 * ib + 8 * l..32 * ib + 8 * l + 8], idx, dl, qh & 8 != 0);
        }
    }
}
