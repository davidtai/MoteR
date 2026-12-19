//! The GPU dequant test of mote's tests/quants.zig, on CUDA: kernels/cuda/dequant.cu, compiled by NVRTC and run on
//! the card, equals the CPU reference (`quants::dequantize`) for every type. The weights are blocks of the same
//! ggml-checked fixtures that //quants tests the CPU reference against (tests/fixtures/*.bin), and random floats
//! for f32, f16 and bf16.
//!
//! It needs an NVIDIA GPU, the driver and NVRTC, and MOTE_KERNELS naming this repository's kernels/ folder (see
//! kernels/BUILD.bazel). Each type is a test of its own, so a failure names its type.
//!
//! mote ran this test on Metal only: it wrote the weights through the buffer's bytes, which a CUDA `buffer` has no
//! host copy of. Here the weights go through a `host_buffer` and `publish`, and the result comes back by `fetch`.

use crate::Kernels;
use cuda::Device;
use quants::{dequantize, GgmlType};

/// SplitMix64, for the choice of blocks and the float weights. mote used Zig's default PRNG; which numbers come
/// out doesn't matter, only that the run can be repeated.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// A number in [0, n).
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A float in [0, 1), with 24 random bits.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Zig's `std.math.approxEqRel`.
fn approx_eq_rel(x: f32, y: f32, tolerance: f32) -> bool {
    if x == y {
        return true;
    }
    if x.is_nan() || y.is_nan() {
        return false;
    }
    let (ax, ay) = (x.abs(), y.abs());
    (x - y).abs() <= (if ax > ay { ax } else { ay }) * tolerance
}

/// A quantized type's fixture: N raw blocks, then ggml's own f32 dequant of them.
fn fixture(ty: GgmlType) -> &'static [u8] {
    match ty {
        GgmlType::Q4_0 => &quant_fixtures::Q4_0,
        GgmlType::Q4_1 => &quant_fixtures::Q4_1,
        GgmlType::Q5_0 => &quant_fixtures::Q5_0,
        GgmlType::Q5_1 => &quant_fixtures::Q5_1,
        GgmlType::Q8_0 => &quant_fixtures::Q8_0,
        GgmlType::Q2K => &quant_fixtures::Q2_K,
        GgmlType::Q3K => &quant_fixtures::Q3_K,
        GgmlType::Q4K => &quant_fixtures::Q4_K,
        GgmlType::Q5K => &quant_fixtures::Q5_K,
        GgmlType::Q6K => &quant_fixtures::Q6_K,
        GgmlType::Iq2Xxs => &quant_fixtures::IQ2_XXS,
        GgmlType::Iq2Xs => &quant_fixtures::IQ2_XS,
        GgmlType::Iq2S => &quant_fixtures::IQ2_S,
        GgmlType::Iq3Xxs => &quant_fixtures::IQ3_XXS,
        GgmlType::Iq3S => &quant_fixtures::IQ3_S,
        GgmlType::Iq4Nl => &quant_fixtures::IQ4_NL,
        GgmlType::Iq4Xs => &quant_fixtures::IQ4_XS,
        GgmlType::Iq1S => &quant_fixtures::IQ1_S,
        GgmlType::Iq1M => &quant_fixtures::IQ1_M,
        GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => panic!("{} has no fixture", ty.name()),
    }
}

/// `rows` rows of `k` weights of `ty` in `bytes`: blocks of the fixture picked at random, or random floats near
/// [-0.5, 0.5). `reference` receives the CPU dequant of them.
fn make_weight(ty: GgmlType, rng: &mut Rng, k: usize, rows: usize, bytes: &mut [u8], reference: &mut [f32]) {
    let bb = ty.block_bytes();
    let blocks = rows * k / ty.block_elems();
    if ty.is_quantized() {
        let data = fixture(ty);
        let n_fx = data.len() / (bb + 4 * ty.block_elems());
        for b in 0..blocks {
            let src = rng.below(n_fx);
            bytes[b * bb..b * bb + bb].copy_from_slice(&data[src * bb..src * bb + bb]);
        }
    } else {
        for i in 0..rows * k {
            let sign = if rng.below(2) == 1 { 1u32 } else { 0 };
            match ty {
                GgmlType::F32 => {
                    let v = rng.unit() - 0.5;
                    bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_bits().to_le_bytes());
                }
                GgmlType::F16 => {
                    // A normal half below 0.5: exponent field 1 to 13 of bias 15, any mantissa.
                    let bits = (sign << 15) | ((1 + rng.below(13) as u32) << 10) | rng.below(1 << 10) as u32;
                    bytes[2 * i..2 * i + 2].copy_from_slice(&(bits as u16).to_le_bytes());
                }
                GgmlType::Bf16 => {
                    // A normal bfloat below 0.5: exponent field 113 to 125 of bias 127, any mantissa.
                    let bits = (sign << 15) | ((113 + rng.below(13) as u32) << 7) | rng.below(1 << 7) as u32;
                    bytes[2 * i..2 * i + 2].copy_from_slice(&(bits as u16).to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
    }
    dequantize(ty, &bytes[..blocks * bb], reference).unwrap();
}

/// mote's "GPU dequant equals the CPU reference for every type", for one type: 4096 weights.
fn dequant_matches_cpu(ty: GgmlType) {
    let dir = std::env::var("MOTE_KERNELS").expect("MOTE_KERNELS names this repository's kernels/ folder");
    assert!(!dir.is_empty());
    let dev = Device::init().expect("a CUDA device, with the driver and NVRTC");
    let ks = Kernels::new(dev).unwrap();
    let mut rng = Rng(3 + ty.id() as u64);

    let n = 4096;
    let len = n / ty.block_elems() * ty.block_bytes();
    let mut w = dev.host_buffer(len).unwrap();
    let mut reference = vec![0.0f32; n];
    make_weight(ty, &mut rng, n, 1, &mut w.bytes_mut()[..len], &mut reference);
    dev.publish(&w, 0, len);
    let o = dev.host_buffer(n * 4).unwrap();

    let launch = ks.dequant(ty, n).unwrap();
    let mut c = dev.commands();
    // On CUDA, binding a pipeline clears the buffers bound before it (mote's cuda.zig), so they come after it.
    c.set_pipeline(launch.pipeline);
    c.set_buffer(&w, 0, 0);
    c.set_buffer(&o, 0, 1);
    c.dispatch_within(launch.groups, launch.group, 0);
    c.commit();
    dev.fetch(&o, 0, n * 4);
    c.wait().unwrap();

    let got = o.f32s();
    for i in 0..n {
        if !approx_eq_rel(reference[i], got[i], 1e-5) {
            panic!("{}[{}]: gpu {} cpu {}", ty.name(), i, got[i], reference[i]);
        }
    }
}

#[test]
fn q4_0_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q4_0);
}

#[test]
fn q4_1_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q4_1);
}

#[test]
fn q5_0_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q5_0);
}

#[test]
fn q5_1_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q5_1);
}

#[test]
fn q8_0_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q8_0);
}

#[test]
fn q2_k_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q2K);
}

#[test]
fn q3_k_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q3K);
}

#[test]
fn q4_k_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q4K);
}

#[test]
fn q5_k_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q5K);
}

#[test]
fn q6_k_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Q6K);
}

#[test]
fn iq2_xxs_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq2Xxs);
}

#[test]
fn iq2_xs_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq2Xs);
}

#[test]
fn iq2_s_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq2S);
}

#[test]
fn iq3_xxs_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq3Xxs);
}

#[test]
fn iq3_s_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq3S);
}

#[test]
fn iq4_nl_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq4Nl);
}

#[test]
fn iq4_xs_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq4Xs);
}

#[test]
fn iq1_s_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq1S);
}

#[test]
fn iq1_m_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Iq1M);
}

#[test]
fn f32_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::F32);
}

#[test]
fn f16_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::F16);
}

#[test]
fn bf16_dequant_matches_cpu() {
    dequant_matches_cpu(GgmlType::Bf16);
}
