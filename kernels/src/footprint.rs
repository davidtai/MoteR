//! The kernels' contracts: for a kernel source and the macros that it is compiled with, the buffer indices that it
//! takes and the bytes that it may read or write from the start of each (`cuda::Footprint`). `Kernels::get`
//! attaches one to every pipeline it compiles, and `cuda::Commands::dispatch_within` launches such a pipeline only
//! if each bound buffer has that room: a proof checks that, and nothing checks this file against the CUDA sources.
//! Each footprint is an axiom about its kernel (TRUST.md), written from the source named, and holds for any grid,
//! since every access of the kernel is guarded by its macros.
//!
//! A kernel with no entry here has no stated footprint, and launches as in mote (`cuda/src/unstated.rs`).

use cuda::{Footprint, Macro, MAX_ARGS};
use quants::GgmlType;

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

/// What `file`'s kernel touches when compiled with `macros`, or `None` where this file states nothing.
pub fn of(file: &str, macros: &[Macro]) -> Option<Footprint> {
    let mut bytes = [0u64; MAX_ARGS];
    let uses: u32;
    if file == "quant_x" {
        // kernels/cuda/quant_x.cu: thread g < XR * (K / 32) reads values r * XS + 32 * s .. + 32 of row r = g / (K / 32),
        // slice s, and writes the 48-byte record g (dp_quant.cuh's DP_REC). Buffers: 0 the values (halfs if XH, else
        // floats), 1 the records.
        let k = value(macros, "K")?;
        let xs = value(macros, "XS")?;
        let rows = value(macros, "XR")?;
        let half = value(macros, "XH")? != 0;
        let slices = k / 32;
        let size = if half { 2 } else { 4 };
        uses = 0b11;
        bytes[0] = if rows == 0 || slices == 0 { 0 } else { ((rows - 1) * xs + 32 * slices) * size };
        bytes[1] = rows * slices * 48;
    } else if file == "dequant" {
        // kernels/cuda/dequant.cu: thread u < K / UNIT decodes unit u of the K weights read flat, from its block
        // (quant.cuh's DEQ_AT: block u / UPB, whose bytes alone each decoder reads), into out[u * UNIT ..][..UNIT].
        // Buffers: 0 the blocks, 1 out (halfs if HALF, else floats).
        let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
        let k = value(macros, "K")?;
        let half = match value(macros, "HALF") {
            Some(h) => h != 0,
            None => false,
        };
        uses = 0b11;
        bytes[0] = k / ty.block_elems() as u64 * ty.block_bytes() as u64;
        bytes[1] = k * if half { 2 } else { 4 };
    } else {
        return None;
    }
    Some(Footprint { uses, bytes })
}
