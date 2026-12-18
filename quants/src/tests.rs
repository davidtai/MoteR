//! The CPU half of mote's tests/quants.zig: the reference dequant matches ggml for every quantized type, on the
//! ggml-checked fixtures in tests/fixtures. The GPU halves of that file come with the CUDA backend (PLAN.md).

use crate::{dequantize, GgmlType};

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

/// A fixture is N raw blocks followed by ggml's own f32 dequant of them.
fn check(ty: GgmlType, data: &[u8]) {
    let bb = ty.block_bytes();
    let n = data.len() / (bb + 4 * ty.block_elems());
    let blocks = &data[..n * bb];
    let want = &data[n * bb..];
    let mut got = vec![0.0f32; want.len() / 4];
    dequantize(ty, blocks, &mut got).unwrap();
    for i in 0..got.len() {
        let w = f32::from_bits(u32::from_le_bytes([want[4 * i], want[4 * i + 1], want[4 * i + 2], want[4 * i + 3]]));
        // ggml's C build may fuse a*b-c.
        if !approx_eq_rel(w, got[i], 1e-5) {
            panic!("{}[{}]: got {} want {}", ty.name(), i, got[i], w);
        }
    }
}

#[test]
fn q4_0_matches_ggml() {
    check(GgmlType::Q4_0, &quant_fixtures::Q4_0);
}

#[test]
fn q4_1_matches_ggml() {
    check(GgmlType::Q4_1, &quant_fixtures::Q4_1);
}

#[test]
fn q5_0_matches_ggml() {
    check(GgmlType::Q5_0, &quant_fixtures::Q5_0);
}

#[test]
fn q5_1_matches_ggml() {
    check(GgmlType::Q5_1, &quant_fixtures::Q5_1);
}

#[test]
fn q8_0_matches_ggml() {
    check(GgmlType::Q8_0, &quant_fixtures::Q8_0);
}

#[test]
fn q2_k_matches_ggml() {
    check(GgmlType::Q2K, &quant_fixtures::Q2_K);
}

#[test]
fn q3_k_matches_ggml() {
    check(GgmlType::Q3K, &quant_fixtures::Q3_K);
}

#[test]
fn q4_k_matches_ggml() {
    check(GgmlType::Q4K, &quant_fixtures::Q4_K);
}

#[test]
fn q5_k_matches_ggml() {
    check(GgmlType::Q5K, &quant_fixtures::Q5_K);
}

#[test]
fn q6_k_matches_ggml() {
    check(GgmlType::Q6K, &quant_fixtures::Q6_K);
}

#[test]
fn iq2_xxs_matches_ggml() {
    check(GgmlType::Iq2Xxs, &quant_fixtures::IQ2_XXS);
}

#[test]
fn iq2_xs_matches_ggml() {
    check(GgmlType::Iq2Xs, &quant_fixtures::IQ2_XS);
}

#[test]
fn iq2_s_matches_ggml() {
    check(GgmlType::Iq2S, &quant_fixtures::IQ2_S);
}

#[test]
fn iq3_xxs_matches_ggml() {
    check(GgmlType::Iq3Xxs, &quant_fixtures::IQ3_XXS);
}

#[test]
fn iq3_s_matches_ggml() {
    check(GgmlType::Iq3S, &quant_fixtures::IQ3_S);
}

#[test]
fn iq4_nl_matches_ggml() {
    check(GgmlType::Iq4Nl, &quant_fixtures::IQ4_NL);
}

#[test]
fn iq4_xs_matches_ggml() {
    check(GgmlType::Iq4Xs, &quant_fixtures::IQ4_XS);
}

#[test]
fn iq1_s_matches_ggml() {
    check(GgmlType::Iq1S, &quant_fixtures::IQ1_S);
}

#[test]
fn iq1_m_matches_ggml() {
    check(GgmlType::Iq1M, &quant_fixtures::IQ1_M);
}
