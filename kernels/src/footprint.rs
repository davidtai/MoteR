//! The kernels' contracts: for a kernel source and the macros that it is compiled with, the buffer indices that it
//! takes and the bytes that it may read or write from the start of each (`cuda::Footprint`). `Kernels::get`
//! attaches one to every pipeline it compiles, and `cuda::Commands::dispatch_within` launches such a pipeline only
//! if each bound buffer has that room and the grid is within the footprint's: a proof checks that, and nothing checks
//! this file against the CUDA sources. Each footprint is an axiom about its kernel (TRUST.md), written from the
//! source named.
//!
//! A kernel that reads its row count from the control block (`ctl->n`, kernels/cuda/model.cuh's `Ctl`, 8 bytes up to
//! and with `n`) states the bytes per row: the host writes that count (`//model`'s `forward` and `draft`), and the
//! launch passes the most it can be.
//!
//! A kernel with no entry here has no stated footprint, and launches as in mote (`cuda/src/unstated.rs`).

use cuda::{Footprint, Macro, MAX_ARGS};
use quants::GgmlType;

/// Any number of blocks on an axis: each block is guarded there.
const ANY: u64 = u64::MAX;
/// The bytes of `Ctl` up to and with `n`, which is all that these kernels read of it.
const CTL_N: u64 = 8;

/// The value of macro `name`, if it is there and not negative.
fn value(macros: &[Macro], name: &str) -> Option<u64> {
    for i in 0..macros.len() {
        if macros[i].name == name {
            if macros[i].value < 0 {
                return None;
            }
            return Some(macros[i].value as u64);
        }
    }
    None
}

/// A flag's value: 0 where it is not given.
fn flag(macros: &[Macro], name: &str) -> bool {
    match value(macros, name) {
        Some(v) => v != 0,
        None => false,
    }
}

/// The bytes of `quant_x`'s records of `rows` rows of `k` values (dp_quant.cuh: a 48-byte record a slice of 32). The
/// one owner of that size: `quant_x`'s footprint and the scratch that holds the records (`//model`) both take it.
pub fn quant_x_bytes(rows: usize, k: usize) -> usize {
    rows * (k / 32) * 48
}

/// Bytes of a weight of `n` rows of `k`, in ggml blocks of `ty`.
fn weight_bytes(ty: GgmlType, n: u64, k: u64) -> u64 {
    n * (k / ty.block_elems() as u64 * ty.block_bytes() as u64)
}

/// What `file`'s kernel touches when compiled with `macros`, or `None` where this file states nothing.
pub fn of(file: &str, macros: &[Macro]) -> Option<Footprint> {
    let mut base = [0u64; MAX_ARGS];
    let mut per_row = [0u64; MAX_ARGS];
    let mut groups = [ANY, ANY, ANY];
    let uses: u32;
    if file == "quant_x" {
        // kernels/cuda/quant_x.cu: thread g < XR * (K / 32) (the others return) reads values r * XS + 32 * s .. + 32 of
        // row r = g / (K / 32), slice s, and writes the 48-byte record g. Buffers: 0 the values (halfs if XH, else
        // floats), 1 the records. No control block: XR rows.
        let k = value(macros, "K")?;
        let xs = value(macros, "XS")?;
        let rows = value(macros, "XR")?;
        let size = if flag(macros, "XH") { 2 } else { 4 };
        let slices = k / 32;
        uses = 0b11;
        base[0] = if rows == 0 || slices == 0 { 0 } else { ((rows - 1) * xs + 32 * slices) * size };
        base[1] = quant_x_bytes(rows as usize, k as usize) as u64;
    } else if file == "dequant" {
        // kernels/cuda/dequant.cu: thread u < K / UNIT (the others return) decodes unit u of the K weights read flat,
        // from its block (quant.cuh's DEQ_AT: block u / UPB, whose bytes alone each decoder reads), into
        // out[u * UNIT ..][..UNIT]. Buffers: 0 the blocks, 1 out (halfs if HALF, else floats).
        let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
        let k = value(macros, "K")?;
        uses = 0b11;
        base[0] = weight_bytes(ty, 1, k);
        base[1] = k * if flag(macros, "HALF") { 2 } else { 4 };
    } else if file == "to_half" {
        // kernels/cuda/to_half.cu: thread i < K (a multiple of 4; the others return) of row m < ctl->n reads
        // x[m * XS + i ..][..4] and writes out[m * K + i ..][..4]. Buffers: 0 x (floats), 1 out (halfs), 2 the
        // control block.
        let k = value(macros, "K")?;
        let xs = value(macros, "XS")?;
        let k4 = (k + 3) / 4 * 4;
        uses = 0b111;
        per_row[0] = (if xs > k4 { xs } else { k4 }) * 4;
        per_row[1] = k4 * 2;
        base[2] = CTL_N;
    } else if file == "gemm" {
        // kernels/cuda/gemm.cu over rows = ctl->n * PER: a block at (x, y) owns rows y * TM .. and outputs x * TN ..,
        // returns past the last row, and loads rows of a (K halfs each) and of b (N rows of K halfs) clamped to the
        // last (mma.cuh's `load`). b's rows are clamped from x * TN on, so x stays below N / TN rounded up. It writes
        // out, and reads the gate rows (ACT 2), as pairs at m * N + n for an even n < N: one value past the last row
        // if N is odd. Buffers: 0 a, 1 b, 2 out (halfs if HOUT, else floats), 3 the gate rows (ACT 2), 4 the control
        // block.
        let k = value(macros, "K")?;
        let n = value(macros, "N")?;
        let per = value(macros, "PER")?;
        let tn = value(macros, "TN")?;
        let gated = value(macros, "ACT")? == 2;
        let size = if flag(macros, "HOUT") { 2 } else { 4 };
        if tn == 0 {
            return None;
        }
        uses = if gated { 0b11111 } else { 0b10111 };
        per_row[0] = per * k * 2;
        base[1] = n * k * 2;
        per_row[2] = per * n * size;
        base[2] = (n % 2) * size;
        if gated {
            per_row[3] = per * n * 4;
            base[3] = (n % 2) * 4;
        }
        base[4] = CTL_N;
        groups[0] = (n + tn - 1) / tn;
    } else if file == "gemm_mma" {
        // kernels/cuda/gemm_mma.cu over rows = ctl->n * PER: a block returns past the last row, reads each row's
        // K / 32 records of x (imma.cuh: rows clamped to the last, steps of SLICES records within the row), the
        // weight's rows clamped to N - 1 (N rows of TY blocks), and writes out, and reads the gate rows (ACT 2), at
        // m * N + n for m < rows and n < N only. Buffers: 0 x (`quant_x`'s records), 1 the weight, 2 out (halfs if
        // HOUT, else floats), 3 the gate rows (ACT 2), 4 the control block.
        let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
        let k = value(macros, "K")?;
        let n = value(macros, "N")?;
        let per = value(macros, "PER")?;
        let gated = value(macros, "ACT")? == 2;
        let size = if flag(macros, "HOUT") { 2 } else { 4 };
        uses = if gated { 0b11111 } else { 0b10111 };
        per_row[0] = quant_x_bytes(per as usize, k as usize) as u64;
        base[1] = weight_bytes(ty, n, k);
        per_row[2] = per * n * size;
        if gated {
            per_row[3] = per * n * 4;
        }
        base[4] = CTL_N;
    } else {
        return None;
    }
    Some(Footprint { uses, base, per_row, groups })
}
