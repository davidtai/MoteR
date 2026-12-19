//! The kernels' contracts: for a kernel source and the macros that it is compiled with, the buffer indices that it
//! takes and the bytes that it may read or write from the start of each (`cuda::Footprint`). `Kernels::get`
//! attaches one to every pipeline it compiles, and `cuda::Commands::dispatch` launches a pipeline only if each bound
//! buffer has that room and the grid is within the footprint's: a proof checks that, and nothing checks this file
//! against the CUDA sources. Each footprint is an axiom about its kernel (TRUST.md), written from the source lines
//! that it names.
//!
//! A kernel that reads its row count from the control block (`ctl->n`, kernels/cuda/model.cuh's `Ctl`) states bytes
//! per row, and one that reads the history up to `ctl->pos + ctl->n` bytes per position: the host writes both
//! (`//model`'s `forward` and `draft`), and the launch passes the most they can be.
//!
//! Producers. Some kernels index by values that another kernel computed: the experts that `moe_route` picks, the
//! order and runs that `moe_sort` makes, the blocks that `qsa_select` selects. Each producer's output range is an
//! axiom too, stated at the producer below with the lines that guarantee it, and the consumers' footprints are
//! derived from those ranges. A buffer that no producer has written yet holds zeros (`Device::buffer`), which are in
//! each range.
//!
//! A kernel with no entry here has no footprint, and `dispatch` refuses to launch it.

use cuda::{Footprint, Macro, MAX_ARGS};
use quants::GgmlType;

/// Any number of blocks on an axis: each block is guarded there.
const ANY: u64 = u64::MAX;
/// The bytes of `Ctl` (kernels/cuda/model.cuh) up to and with `n`, `keep` and `cur`: a kernel that reads no later
/// field takes that many.
const CTL_N: u64 = 8;
const CTL_KEEP: u64 = 12;
const CTL_CUR: u64 = 16;
/// The whole `Ctl`, for a kernel that reads its ids or its tables of angles: `pos`, `n`, `keep`, `cur`, then
/// MAX_ROWS ids and four tables of MAX_ROWS x ROPE_PAIRS floats (model.cuh:5-6, :9-19), 4,227,088 bytes. The host's
/// control blocks have exactly that room (`//model`'s `layout::BYTES`).
const CTL_BYTES: u64 = (4 + 8192 * (1 + 4 * 32)) * 4;

/// `a - b`, or 0 where `b` is the larger.
fn past(a: u64, b: u64) -> u64 {
    if a > b { a - b } else { 0 }
}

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

/// The bytes of a row of `k` weights of `ty` as the decoders read it (quant.cuh: NB blocks of BB bytes; a float type
/// in units of 4, kernels/blocks/float.h), or `None` if `k` is not a whole number of blocks, where the last unit
/// would read past the row.
fn row_bytes(ty: GgmlType, k: u64) -> Option<u64> {
    let be = if ty.is_quantized() { ty.block_elems() as u64 } else { 4 };
    if k % be != 0 {
        return None;
    }
    Some(k / ty.block_elems() as u64 * ty.block_bytes() as u64)
}

/// Bytes of a weight of `n` rows of `k`, in ggml blocks of `ty`.
fn weight_bytes(ty: GgmlType, n: u64, k: u64) -> u64 {
    n * (k / ty.block_elems() as u64 * ty.block_bytes() as u64)
}

/// A footprint as it is written down: each buffer the kernel takes, with its bytes.
struct Shape {
    f: Footprint,
}

impl Shape {
    fn new() -> Shape {
        Shape {
            f: Footprint {
                uses: 0,
                base: [0; MAX_ARGS],
                per_row: [0; MAX_ARGS],
                per_pos: [0; MAX_ARGS],
                per_block: [0; MAX_ARGS],
                block_div: 0,
                last_most: ANY,
                groups: [ANY, ANY, ANY],
                groups_per_row: [0, 0, 0],
                least: [0, 0, 0],
                block: [ANY, ANY, ANY],
            },
        }
    }

    /// The kernel takes the buffer at `index`: at most `base` bytes, `per_row` more a row and `per_pos` more a history
    /// position.
    fn take(&mut self, index: usize, base: u64, per_row: u64, per_pos: u64) {
        self.f.uses |= 1u32 << index;
        self.f.base[index] = base;
        self.f.per_row[index] = per_row;
        self.f.per_pos[index] = per_pos;
    }

    /// The bytes hold for at most `most` blocks on `axis`.
    fn grid(&mut self, axis: usize, most: u64) {
        self.f.groups[axis] = most;
    }

    /// The bytes hold for at most one block a row on `axis`: the kernel takes its rows from the grid there, not
    /// from the control block.
    fn grid_rows(&mut self, axis: usize) {
        self.f.groups[axis] = 0;
        self.f.groups_per_row[axis] = 1;
    }

    /// `per_block` more bytes at `index` for each block of `div` history positions up to the last.
    fn by_block(&mut self, index: usize, per_block: u64, div: u64) {
        self.f.per_block[index] = per_block;
        self.f.block_div = div;
    }

    /// The bytes hold for blocks of at most `most` threads on `axis`.
    fn block(&mut self, axis: usize, most: u64) {
        self.f.block[axis] = most;
    }

    /// The bytes hold only up to the last position `most`.
    fn last_most(&mut self, most: u64) {
        self.f.last_most = most;
    }

    /// The bytes, or a producer's range, hold only for blocks of exactly `threads` threads on `axis`.
    fn block_exactly(&mut self, axis: usize, threads: u64) {
        self.f.least[axis] = threads;
        self.f.block[axis] = threads;
    }

    fn done(self) -> Option<Footprint> {
        Some(self.f)
    }
}

/// What `file`'s kernel touches when compiled with `macros`, or `None` where this file states nothing.
pub fn of(file: &str, macros: &[Macro]) -> Option<Footprint> {
    match file {
        "quant_x" => quant_x(macros),
        "dequant" => dequant(macros),
        "to_half" => to_half(macros),
        "gemm" => gemm(macros),
        "gemm_mma" => gemm_mma(macros),
        "gdn_conv" => gdn_conv(macros),
        "gdn_gate" => gdn_gate(macros),
        "gdn_keep" => gdn_keep(macros),
        "gdn_prep" => gdn_prep(macros),
        "gdn_scan" => gdn_scan(macros),
        "gdn_step" => gdn_step(macros),
        "matvec" => matvec(macros),
        "hc_mix" => hc_mix(macros),
        "hc" => hc(macros),
        "hc_tile" => hc_tile(macros),
        "attn_prep" => attn_prep(macros),
        "qsa_prep" => qsa_prep(macros),
        "qsa_score" => qsa_score(macros),
        "qsa_select" => qsa_select(macros),
        "attn_decode" => attn_decode(macros),
        "attn_combine" => attn_combine(macros),
        "attn_walk" => attn_chunk(macros, 2),
        "attn_mma" => attn_chunk(macros, 1),
        "moe_route" => moe_route(macros),
        "moe_sort" => moe_sort(macros),
        "moe_rows" => moe_rows(macros),
        "moe_sum" => moe_sum(macros),
        "moe_gather" => moe_bank(macros, false),
        "moe_mma" => moe_bank(macros, true),
        "ple_gate" => ple_gate(macros),
        "ple_conv" => ple_conv(macros),
        "ple_keep" => ple_keep(macros),
        "mtp_in" => mtp_in(macros),
        "mtp_keep" => mtp_keep(macros),
        "rows" => rows(macros),
        "logit_stats" => logit_stats(macros),
        _ => None,
    }
}

/// kernels/cuda/quant_x.cu: thread g < XR * (K / 32) (the others return, :16, :36) reads values r * XS + 32 * s
/// .. + 32 of row r = g / (K / 32), slice s (:21, :25), and writes the 48-byte record g (:37-39). Buffers: 0 the values
/// (halfs if XH, else floats), 1 the records. No control block: XR rows.
fn quant_x(macros: &[Macro]) -> Option<Footprint> {
    let k = value(macros, "K")?;
    let xs = value(macros, "XS")?;
    let rows = value(macros, "XR")?;
    let size = if flag(macros, "XH") { 2 } else { 4 };
    let slices = k / 32;
    let mut s = Shape::new();
    s.take(0, if rows == 0 || slices == 0 { 0 } else { ((rows - 1) * xs + 32 * slices) * size }, 0, 0);
    s.take(1, quant_x_bytes(rows as usize, k as usize) as u64, 0, 0);
    s.done()
}

/// kernels/cuda/dequant.cu: thread u < K / UNIT (the others return, :19) decodes unit u of the K weights read flat,
/// from its block (quant.cuh's DEQ_AT: block u / UPB, whose bytes alone each decoder reads), into out[u * UNIT ..]
/// [..UNIT] (:20-21). Buffers: 0 the blocks, 1 out (halfs if HALF, else floats).
fn dequant(macros: &[Macro]) -> Option<Footprint> {
    let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
    let k = value(macros, "K")?;
    let mut s = Shape::new();
    s.take(0, weight_bytes(ty, 1, k), 0, 0);
    s.take(1, k * if flag(macros, "HALF") { 2 } else { 4 }, 0, 0);
    s.done()
}

/// kernels/cuda/to_half.cu: thread i < K (a multiple of 4; the others return, :7) of row m < ctl->n reads
/// x[m * XS + i ..][..4] and writes out[m * K + i ..][..4] (:8-11). Buffers: 0 x (floats), 1 out (halfs), 2 the
/// control block.
fn to_half(macros: &[Macro]) -> Option<Footprint> {
    let k = value(macros, "K")?;
    let xs = value(macros, "XS")?;
    let k4 = (k + 3) / 4 * 4;
    let mut s = Shape::new();
    s.take(0, 0, (if xs > k4 { xs } else { k4 }) * 4, 0);
    s.take(1, 0, k4 * 2, 0);
    s.take(2, CTL_N, 0, 0);
    s.done()
}

/// kernels/cuda/gemm.cu over rows = ctl->n * PER (:25): a block at (x, y) owns rows y * TM .. and outputs x * TN ..,
/// returns past the last row (:27), and loads rows of a (K halfs each) and of b (N rows of K halfs) clamped to the
/// last (:29; mma.cuh:67, :72). b's rows are clamped from x * TN on, so x stays below N / TN rounded up. It
/// writes out, and reads the gate rows (ACT 2), as pairs at m * N + n for an even n < N (:44, :49, :51): one value past the
/// last row if N is odd. Buffers: 0 a, 1 b, 2 out (halfs if HOUT, else floats), 3 the gate rows (ACT 2), 4 the
/// control block.
fn gemm(macros: &[Macro]) -> Option<Footprint> {
    let k = value(macros, "K")?;
    let n = value(macros, "N")?;
    let per = value(macros, "PER")?;
    let tn = value(macros, "TN")?;
    let size = if flag(macros, "HOUT") { 2 } else { 4 };
    if tn == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 0, per * k * 2, 0);
    s.take(1, n * k * 2, 0, 0);
    s.take(2, (n % 2) * size, per * n * size, 0);
    if value(macros, "ACT")? == 2 {
        s.take(3, (n % 2) * 4, per * n * 4, 0);
    }
    s.take(4, CTL_N, 0, 0);
    s.grid(0, (n + tn - 1) / tn);
    s.done()
}

/// kernels/cuda/gemm_mma.cu over rows = ctl->n * PER (:23): a block returns past the last row (:25), reads each
/// row's K / 32 records of x (:32; imma.cuh: rows clamped to the last, steps of SLICES records within the row), the
/// weight's rows clamped to N - 1 (:42, N rows of TY blocks), and writes out, and reads the gate rows (ACT 2), at
/// m * N + n for m < rows and n < N only (:56-61). Buffers: 0 x (`quant_x`'s records), 1 the weight, 2 out (halfs if
/// HOUT, else floats), 3 the gate rows (ACT 2), 4 the control block.
fn gemm_mma(macros: &[Macro]) -> Option<Footprint> {
    let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
    let k = value(macros, "K")?;
    let n = value(macros, "N")?;
    let per = value(macros, "PER")?;
    let size = if flag(macros, "HOUT") { 2 } else { 4 };
    let mut s = Shape::new();
    s.take(0, 0, quant_x_bytes(per as usize, k as usize) as u64, 0);
    s.take(1, weight_bytes(ty, n, k), 0, 0);
    s.take(2, 0, per * n * size, 0);
    if value(macros, "ACT")? == 2 {
        s.take(3, 0, per * n * 4, 0);
    }
    s.take(4, CTL_N, 0, 0);
    s.done()
}

// GatedDeltaNet. A row of qkvz holds q, k (NK heads each), v and z (NV each), DK values a head: 2 (NK + NV) DK, at
// stride XS. The state of a slot is SLOT floats: each layer's recurrent state, NV DK x DK floats, then its conv
// window, CH (TAPS - 1) floats. `cur` is the slot a row-family forward starts from, at most SLOTS - 1 (forward.rs
// writes `st.cur`, which `forward` keeps below the program's states). A loop `k < TAPS - 1` runs forever at TAPS = 0,
// so no footprint is stated there.

/// kernels/cuda/gdn_conv.cu: channel c < CH (the others return, :6-7) of each row m < ctl->n (:10) reads qkv[m * XS +
/// c] and writes it back (:11, :14), reads w[c * TAPS ..][..TAPS] (:13), and reads the window at slot `cur` and writes
/// it at slot min(m, SLOTS - 1) (:9, :17). Buffers: 0 qkv (floats), 1 w, 2 the state at the layer's conv window, 3
/// the control block (`n`, `cur`).
fn gdn_conv(macros: &[Macro]) -> Option<Footprint> {
    let ch = value(macros, "CH")?;
    let taps = value(macros, "TAPS")?;
    let xs = value(macros, "XS")?;
    let slots = value(macros, "SLOTS")?;
    let slot = value(macros, "SLOT")?;
    if taps == 0 || slots == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 4 * past(ch, xs), 4 * xs, 0);
    s.take(1, 4 * ch * taps, 0, 0);
    s.take(2, 4 * ((slots - 1) * slot + ch * (taps - 1)), 0, 0);
    s.take(3, CTL_CUR, 0, 0);
    s.done()
}

/// kernels/cuda/gdn_gate.cu: block (t, m) with t = blockIdx.x unguarded, so t < NV, and m < ctl->n (:8-11); thread
/// j = threadIdx.x < DK (:10, the block of DK threads that `part[DK / 32]` sums over, :12). It reads o and writes out at
/// (m NV + t) DK + j (:13-16), reads z at qkvz[m * XS + (2 NK + NV + t) DK + j] and w[j] (:16). Buffers: 0 o, 1 qkvz
/// (halfs), 2 w, 3 the control block, 4 out (halfs).
fn gdn_gate(macros: &[Macro]) -> Option<Footprint> {
    let (nk, nv, dk, xs) = (value(macros, "NK")?, value(macros, "NV")?, value(macros, "DK")?, value(macros, "XS")?);
    let mut s = Shape::new();
    s.take(0, 0, 4 * nv * dk, 0);
    s.take(1, 2 * past(2 * (nk + nv) * dk, xs), 2 * xs, 0);
    s.take(2, 4 * dk, 0, 0);
    s.take(3, CTL_N, 0, 0);
    s.take(4, 0, 2 * nv * dk, 0);
    s.grid(0, nv);
    s.block(0, dk);
    s.block(1, 1);
    s.block(2, 1);
    s.done()
}

/// kernels/cuda/gdn_keep.cu: channel c < CH (the others return, :13-14) slides the conv window of slot 0 over the rows
/// m < ctl->n, reading qkvz[m * XS + c] (:8), and over the rows up to `keep` into `kept` if keep < n (:15-16).
/// Buffers: 0 qkvz (halfs), 1 the state at the layer's conv window, 2 the control block (`n`, `keep`), 3 the kept
/// window.
fn gdn_keep(macros: &[Macro]) -> Option<Footprint> {
    let (ch, taps, xs) = (value(macros, "CH")?, value(macros, "TAPS")?, value(macros, "XS")?);
    if taps == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 2 * past(ch, xs), 2 * xs, 0);
    s.take(1, 4 * ch * (taps - 1), 0, 0);
    s.take(2, CTL_KEEP, 0, 0);
    s.take(3, 4 * ch * (taps - 1), 0, 0);
    s.done()
}

/// kernels/cuda/gdn_prep.cu: block (h, m) with h = blockIdx.x unguarded, so h < 2 NK + NV, and m < ctl->n (:9-12);
/// thread j < DK (:11), channel c = h DK + j. It reads the conv inputs qkvz[(m - back) * XS + c] and the window of
/// slot 0 at c (TAPS - 1) + .. (:17), w[c * TAPS ..][..TAPS], and for a value head (h >= 2 NK, t = h - 2 NK < NV)
/// ba, a and dt at t, writing gb[2 (m NV + t) ..][..2] (:26-28); it writes gin[m * CH + c] (:30). Buffers: 0 qkvz
/// (halfs), 1 w, 2 the state at the conv window, 3 ba, 4 a, 5 dt, 6 gin (halfs), 7 gb, 8 the control block.
fn gdn_prep(macros: &[Macro]) -> Option<Footprint> {
    let (nk, nv, dk) = (value(macros, "NK")?, value(macros, "NV")?, value(macros, "DK")?);
    let (ch, taps, xs) = (value(macros, "CH")?, value(macros, "TAPS")?, value(macros, "XS")?);
    if taps == 0 {
        return None;
    }
    let heads = 2 * nk + nv;
    let mut s = Shape::new();
    s.take(0, 2 * past(heads * dk, xs), 2 * xs, 0);
    s.take(1, 4 * heads * dk * taps, 0, 0);
    s.take(2, 4 * heads * dk * (taps - 1), 0, 0);
    s.take(3, 0, 8 * nv, 0);
    s.take(4, 4 * nv, 0, 0);
    s.take(5, 4 * nv, 0, 0);
    s.take(6, 2 * past(heads * dk, ch), 2 * ch, 0);
    s.take(7, 0, 8 * nv, 0);
    s.take(8, CTL_N, 0, 0);
    s.grid(0, heads);
    s.block(0, dk);
    s.block(1, 1);
    s.block(2, 1);
    s.done()
}

/// kernels/cuda/gdn_scan.cu (DK = 128, :11-12): block (x, t) with j = x 32 + tid / 8 unguarded, so x < DK / 32, and
/// t = blockIdx.y unguarded, so t < NV (:20-23); 256 threads. Over the rows m < ctl->n it reads q, k and v of row m
/// from gin at m * CH (:39-41, :61), and gb at 2 (m NV + t) (:44-45); it reads and writes the recurrent state of slot 0,
/// row (t DK + j) of DK floats (:29, :32, :76), writes out[(m NV + t) DK + j] (:72), and at m = keep < n the state
/// into `kept` (:50-53). Buffers: 0 gin (halfs), 1 gb, 2 the state at the layer, 3 out, 4 the control block (`n`,
/// `keep`), 5 the kept state.
fn gdn_scan(macros: &[Macro]) -> Option<Footprint> {
    let (nk, nv, dk, ch) = (value(macros, "NK")?, value(macros, "NV")?, value(macros, "DK")?, value(macros, "CH")?);
    let heads = 2 * nk + nv;
    let mut s = Shape::new();
    s.take(0, 2 * past(heads * dk, ch), 2 * ch, 0);
    s.take(1, 0, 8 * nv, 0);
    s.take(2, 4 * nv * dk * dk, 0, 0);
    s.take(3, 0, 4 * nv * dk, 0);
    s.take(4, CTL_KEEP, 0, 0);
    s.take(5, 4 * nv * dk * dk, 0, 0);
    s.grid(0, dk / 32);
    s.grid(1, nv);
    s.block(0, 256);
    s.block(1, 1);
    s.block(2, 1);
    s.done()
}

/// kernels/cuda/gdn_step.cu: block t = blockIdx.x unguarded, so t < NV (:16); thread tid < DK LANES (:19-20), j =
/// tid / LANES. It reads the state column (t DK + j) of DK floats at slot `cur` and writes it at slot
/// min(m, SLOTS - 1) (:24-33, :78); for each row m < ctl->n it reads q, k (tid < DK / 4, as float4), v and z of
/// qkvz[m * XS ..] (:34-42, :68, :91), ba at 2 (m NV + t), a and dt at t (:58-60), w[j] (:92), and writes
/// out[(m NV + t) DK + j] (:92). Buffers: 0 qkvz (floats), 1 ba, 2 a, 3 dt, 4 w, 5 the state at the layer, 6 out,
/// 7 the control block (`n`, `cur`).
fn gdn_step(macros: &[Macro]) -> Option<Footprint> {
    let (nk, nv, dk, xs) = (value(macros, "NK")?, value(macros, "NV")?, value(macros, "DK")?, value(macros, "XS")?);
    let (lanes, slots, slot) = (value(macros, "LANES")?, value(macros, "SLOTS")?, value(macros, "SLOT")?);
    if slots == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 4 * past(2 * (nk + nv) * dk, xs), 4 * xs, 0);
    s.take(1, 0, 8 * nv, 0);
    s.take(2, 4 * nv, 0, 0);
    s.take(3, 4 * nv, 0, 0);
    s.take(4, 4 * dk, 0, 0);
    s.take(5, 4 * ((slots - 1) * slot + nv * dk * dk), 0, 0);
    s.take(6, 0, 4 * nv * dk, 0);
    s.take(7, CTL_CUR, 0, 0);
    s.grid(0, nv);
    s.block(0, dk * lanes);
    s.block(1, 1);
    s.block(2, 1);
    s.done()
}

// The row family and the hyper-connections.

/// kernels/cuda/matvec.cu: out[m, n] = act(x[m, k] w^T) for all M rows (it reads no control block), or an MoE bank's
/// picked experts. Rows of out: M, or M PICKS with picks; rows of x: M, or (M PICKS - 1) / XDIV + 1 with picks
/// (`Kernels::quant_rows`). Warps loop over the outputs, guarded, so any grid and block (:81, :88). Each output row
/// reads its weight row through DEQ_AT within NB blocks (:92-136), and the activations within the row's K (as float4,
/// common.cuh:183-186; or 40 of each 48-byte record, dp_quant.cuh:12-20). With picks the weight row is that of expert
/// `pick.id`, which `moe_route` keeps below EXPERTS (the producer's range, `moe_route` below). Buffers: 0 w, 1 x
/// (records if DP4A, else floats), 2 out, then 3 the other weight (PAIR) or the gate rows (ACT 2) or the conv's
/// weights (ACT 8), 4 the conv state (ACT 8) or the picks, 5 the control block (ACT 8: `n`, `cur`).
fn matvec(macros: &[Macro]) -> Option<Footprint> {
    let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
    let (k, n, m) = (value(macros, "K")?, value(macros, "N")?, value(macros, "M")?);
    let xs = value(macros, "XS")?;
    let os = match value(macros, "OS") {
        Some(os) => os,
        None => n,
    };
    let act = value(macros, "ACT")?;
    let picks = value(macros, "PICKS")?;
    let xdiv = value(macros, "XDIV")?;
    let pair = flag(macros, "PAIR");
    let conv = act == 8;
    // ACT 8 with picks or a pair, and ACT 3 without picks, don't compile (matvec.cu:157, :178).
    if m == 0 || xdiv == 0 || (conv && (picks > 0 || pair)) || (act == 3 && picks == 0) {
        return None;
    }
    let row = row_bytes(ty, k)?;
    let (out_rows, x_rows) = if picks > 0 { (m * picks, (m * picks - 1) / xdiv + 1) } else { (m, m) };
    let bank = if picks > 0 { value(macros, "EXPERTS")? * n * row } else { n * row };
    let mut s = Shape::new();
    s.take(0, bank, 0, 0);
    if flag(macros, "DP4A") {
        s.take(1, quant_x_bytes(x_rows as usize, k as usize) as u64, 0, 0);
    } else {
        s.take(1, 4 * ((x_rows - 1) * xs + k), 0, 0);
    }
    let out = 4 * ((out_rows - 1) * os + n);
    s.take(2, out, 0, 0);
    if pair {
        s.take(3, bank, 0, 0);
    } else if act == 2 {
        s.take(3, out, 0, 0);
    }
    if conv {
        let ch = value(macros, "CH")?;
        let taps = value(macros, "TAPS")?;
        let slots = value(macros, "SLOTS")?;
        let slot = value(macros, "SLOT")?;
        if taps == 0 || slots == 0 {
            return None;
        }
        let ch = if ch < n { ch } else { n };
        s.take(3, 4 * ch * taps, 0, 0);
        s.take(4, 4 * ((slots - 1) * slot + ch * (taps - 1)), 0, 0);
        s.take(5, CTL_CUR, 0, 0);
    } else if picks > 0 {
        s.take(4, 8 * m * picks, 0, 0);
    }
    s.done()
}

/// kernels/cuda/hc_mix.cu: output i < DIM (guarded, :23-24) of each of M rows reads the up projection's rows i + s DIM,
/// s < HC (:26), the low-rank row m (`a`, K values at stride XS, :25) and the normed streams (:31), and writes out[m DIM
/// + i] (:33). No control block. Buffers: 0 w, 1 a, 2 hn, 3 out.
fn hc_mix(macros: &[Macro]) -> Option<Footprint> {
    let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
    let (k, m, xs) = (value(macros, "K")?, value(macros, "M")?, value(macros, "XS")?);
    let (hc, dim) = (value(macros, "HC")?, value(macros, "DIM")?);
    if m == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, hc * dim * row_bytes(ty, k)?, 0, 0);
    s.take(1, 4 * ((m - 1) * xs + k), 0, 0);
    s.take(2, 4 * m * hc * dim, 0, 0);
    s.take(3, 4 * m * dim, 0, 0);
    s.done()
}

/// kernels/cuda/hc.cu: block (s, m), s = blockIdx.x < HC and m = blockIdx.y one a row, both unguarded (:29-30): it
/// takes its rows from the grid, not the control block (it reads none). Thread i < DIM / 4 (guarded, :46, :71) reads
/// and writes stream s of row m as float4 (:32, :47, :52, :55); ADD reads y's row (MOE: its PICKS expert rows, :34) and
/// the injection weight at low[m XS + LOW + s] (:39); MOE the shared expert's row and gate (:49); NORM reads w's stream s
/// (:66) and writes hn (halfs if HALF, :67, :72). Buffers: 0 h, 1 y, 2 low (ADD), 3 w, 4 hn (NORM), 5 shared, 6 the
/// shared gate (MOE).
fn hc(macros: &[Macro]) -> Option<Footprint> {
    let (dim, hc, xs, low) = (value(macros, "DIM")?, value(macros, "HC")?, value(macros, "XS")?, value(macros, "LOW")?);
    let (add, norm, moe) = (flag(macros, "ADD"), flag(macros, "NORM"), flag(macros, "MOE"));
    if moe && !add {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 0, 4 * hc * dim, 0);
    if add {
        let picks = if moe { value(macros, "PICKS")? } else { 1 };
        s.take(1, 0, 4 * picks * dim, 0);
        s.take(2, 4 * past(low + hc, xs), 4 * xs, 0);
    }
    if norm {
        s.take(3, 4 * hc * dim, 0, 0);
        s.take(4, 0, (if flag(macros, "HALF") { 2 } else { 4 }) * hc * dim, 0);
    }
    if moe {
        s.take(5, 0, 4 * dim, 0);
        s.take(6, 0, 4, 0);
    }
    s.grid(0, hc);
    s.grid_rows(1);
    s.done()
}

/// kernels/cuda/hc_tile.cu: a block owns rows y 64 .. (returning past ctl->n, :14-16) and outputs x 64 .. of DIM
/// (x unguarded, so x < DIM / 64), multiplying the low-rank rows (`a`, LOW halfs each, rows clamped to the last,
/// mma.cuh:67) by the up projection's rows s DIM + i0 .. (mma.cuh:72), reading the normed streams (halfs) and writing
/// x and xh (:41-44). LOW is a multiple of 32, at least 32 (one MM step). Buffers: 0 a, 1 up (halfs), 2 hn, 3 x, 4 xh,
/// 5 the control block.
fn hc_tile(macros: &[Macro]) -> Option<Footprint> {
    let (dim, hc, low) = (value(macros, "DIM")?, value(macros, "HC")?, value(macros, "LOW")?);
    if low < 32 || low % 32 != 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 0, 2 * low, 0);
    s.take(1, 2 * low * hc * dim, 0, 0);
    s.take(2, 0, 2 * hc * dim, 0);
    s.take(3, 0, 4 * dim, 0);
    s.take(4, 0, 2 * dim, 0);
    s.take(5, CTL_N, 0, 0);
    s.grid(0, dim / 64);
    s.done()
}

// Attention and QSA. A layer's keys and values sit in the histories at stride KVS from its own offset, KV HD halfs a
// position; its indexer keys at stride IKS, ID halfs, and a block's every RATIO positions. Every row m < ctl->n writes
// or reads positions up to pos + m, so up to the launch's last position L: 2 (KVS L + KV HD) bytes. K = BUDGET / RATIO
// blocks a row are selected past the budget.

/// The selected blocks a row, or `None` where there are none: qsa_select then has nothing to write and writes past
/// its rows (qsa_select.cu:51, :88).
fn selected(macros: &[Macro]) -> Option<u64> {
    let (budget, ratio) = (value(macros, "BUDGET")?, value(macros, "RATIO")?);
    if ratio == 0 || budget / ratio == 0 {
        return None;
    }
    Some(budget / ratio)
}

/// kernels/cuda/attn_prep.cu: block (u, m), m < ctl->n (:28), u = blockIdx.x a query head, then a key head, then a
/// value head (unguarded: x < HEADS + 2 KV, or 2 KV with KEYS, :30-32), thread d < HD (the block of HD threads that
/// `part[HD / 32]` sums over). It reads the raw rows (qg: 2 HEADS HD floats a row; k, v: KV HD), the norms and the
/// angles of row m (`cos`, `sin`), writes the query rows (halfs if HALF) and the key and value at position pos + m
/// (:29, :32, :50-51). Buffers: 0 qg, 1 k, 2 v, 3 the query norm, 4 the key norm, 5 q, 6 the keys, 7 the values,
/// 8 the control block.
fn attn_prep(macros: &[Macro]) -> Option<Footprint> {
    let (heads, kv, hd, kvs) = (value(macros, "HEADS")?, value(macros, "KV")?, value(macros, "HD")?, value(macros, "KVS")?);
    let keys = flag(macros, "KEYS");
    let q = if keys { 0 } else { 1 };
    let mut s = Shape::new();
    s.take(0, 0, q * 8 * heads * hd, 0);
    s.take(1, 0, 4 * kv * hd, 0);
    s.take(2, 0, 4 * kv * hd, 0);
    s.take(3, q * 4 * hd, 0, 0);
    s.take(4, 4 * hd, 0, 0);
    s.take(5, 0, q * heads * hd * if flag(macros, "HALF") { 2 } else { 4 }, 0);
    s.take(6, 2 * kv * hd, 0, 2 * kvs);
    s.take(7, 2 * kv * hd, 0, 2 * kvs);
    s.take(8, CTL_BYTES, 0, 0);
    s.grid(0, if keys { 2 * kv } else { heads + 2 * kv });
    s.block_exactly(0, hd);
    s.block_exactly(1, 1);
    s.block_exactly(2, 1);
    s.done()
}

/// kernels/cuda/qsa_prep.cu: row m < ctl->n (:15), thread d < ID. It reads the indexer's query rows (IH ID floats) and
/// key row, the norms and the angles; writes the normed queries, the key at position pos + m, and at the end of a
/// block of RATIO positions that block's key (block (pos + m) / RATIO <= L / RATIO, :43). Every block u >= IH runs the
/// keys' branch, so any grid. Buffers: 0 iq, 1 ik, 2 the query norm, 3 the key norm, 4 q, 5 the keys, 6 the blocks'
/// keys, 7 the control block.
fn qsa_prep(macros: &[Macro]) -> Option<Footprint> {
    let (ih, id, iks, ratio) = (value(macros, "IH")?, value(macros, "ID")?, value(macros, "IKS")?, value(macros, "RATIO")?);
    if ratio == 0 {
        return None;
    }
    let q = if flag(macros, "KEYS") { 0 } else { 1 };
    let mut s = Shape::new();
    s.take(0, 0, q * 4 * ih * id, 0);
    s.take(1, 0, 4 * id, 0);
    s.take(2, q * 4 * id, 0, 0);
    s.take(3, 4 * id, 0, 0);
    s.take(4, 0, q * 4 * ih * id, 0);
    s.take(5, 2 * id, 0, 2 * iks);
    s.take(6, 2 * id, 0, 0);
    s.by_block(6, 2 * iks, ratio);
    s.take(7, CTL_BYTES, 0, 0);
    s.block_exactly(0, id);
    s.block_exactly(1, 1);
    s.block_exactly(2, 1);
    s.done()
}

/// kernels/cuda/qsa_score.cu: row m < ctl->n (:11), block b < (pos + m + 1) / RATIO (guarded, :25); it reads the row's
/// indexer queries (float4 within ID, :20) and block b's key (:12, :34), and writes scores[m SCAP + b] (:42). b stays
/// below SCAP while the last position is below SCAP RATIO. Buffers: 0 q, 1 the blocks' keys, 2 the scores, 3 the
/// control block. Blocks of 32 x SGS threads.
fn qsa_score(macros: &[Macro]) -> Option<Footprint> {
    let (ih, id, iks, ratio) = (value(macros, "IH")?, value(macros, "ID")?, value(macros, "IKS")?, value(macros, "RATIO")?);
    let (scap, sgs) = (value(macros, "SCAP")?, value(macros, "SGS")?);
    if ratio == 0 || scap == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 0, 4 * ih * id, 0);
    s.take(1, 2 * id, 0, 0);
    s.by_block(1, 2 * iks, ratio);
    s.take(2, 0, 4 * scap, 0);
    s.take(3, CTL_N, 0, 0);
    s.last_most(scap * ratio - 1);
    s.block_exactly(0, 32);
    s.block_exactly(1, sgs);
    s.block_exactly(2, 1);
    s.done()
}

/// kernels/cuda/qsa_select.cu, a producer. Row m = blockIdx.x < ctl->n with blocks_m = (pos + m + 1) / RATIO > K
/// (:15; model.cuh:70-71) reads its blocks_m scores (:16) and, by three radix passes over a 2048-bin histogram that
/// takes exactly 256 threads (:19, :28-65), writes the K highest blocks' indices to sel[m K ..][..K] (:88-90).
///
/// Its range, an axiom: each entry written is a block index i < blocks_m (the loop at :89 runs i over the row's
/// blocks), the K entries are distinct and increasing, and nothing past sel[m K + K] is written. A row with
/// blocks_m <= K is not written; nor is one past ctl->n. Its consumers read row m only when blocks_m > K, the same
/// test on the same control block (model.cuh:62-63), after this kernel ran in the same forward (`run` runs the select
/// when the context is past the budget, which is when some row has blocks_m > K). Buffers: 0 the scores, 1 sel, 2 the
/// control block.
fn qsa_select(macros: &[Macro]) -> Option<Footprint> {
    let (scap, ratio) = (value(macros, "SCAP")?, value(macros, "RATIO")?);
    let k = selected(macros)?;
    if scap == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 0, 4 * scap, 0);
    s.take(1, 0, 4 * k, 0);
    s.take(2, CTL_N, 0, 0);
    s.last_most(scap * ratio - 1);
    s.block_exactly(0, 256);
    s.block_exactly(1, 1);
    s.block_exactly(2, 1);
    s.done()
}

/// kernels/cuda/attn_decode.cu: block (g, m, split), g < KV and split < SPLITS unguarded (:16, :92), m < ctl->n (:20);
/// warp sg < HEADS / KV a query head. It reads the row's queries, and the keys and values at the positions that row m
/// sees: t <= pos + m up to the budget, then the selected blocks' (sel[m K + t / RATIO] RATIO + t % RATIO, below
/// blocks_m RATIO <= pos + m + 1 by `qsa_select`'s range) and the tail after the last block (model.cuh:56-73). It
/// writes its partial softmax (HD + 4 floats a head and split, :92-95). Buffers: 0 q, 1 the keys, 2 the values, 3 the
/// partials, 4 the control block, 5 sel.
fn attn_decode(macros: &[Macro]) -> Option<Footprint> {
    let (heads, kv, hd, kvs) = (value(macros, "HEADS")?, value(macros, "KV")?, value(macros, "HD")?, value(macros, "KVS")?);
    let splits = value(macros, "SPLITS")?;
    let k = selected(macros)?;
    if kv == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 0, 4 * heads * hd, 0);
    s.take(1, 2 * kv * hd, 0, 2 * kvs);
    s.take(2, 2 * kv * hd, 0, 2 * kvs);
    s.take(3, 0, 4 * heads * splits * (hd + 4), 0);
    s.take(4, CTL_N, 0, 0);
    s.take(5, 0, 4 * k, 0);
    s.grid(0, kv);
    s.grid(2, splits);
    s.block_exactly(0, 32);
    s.block(1, heads / kv);
    s.block_exactly(2, 1);
    s.done()
}

/// kernels/cuda/attn_combine.cu: block (h, m), h < HEADS unguarded (:9), m < ctl->n; thread tid < HD / 4 unguarded. It
/// merges the row's partial softmaxes (:13-23), reads its gate rows (2 HEADS HD floats a row, :25) and writes the
/// output (:26). Buffers: 0 the partials, 1 qg, 2 out, 3 the control block.
fn attn_combine(macros: &[Macro]) -> Option<Footprint> {
    let (heads, hd, splits) = (value(macros, "HEADS")?, value(macros, "HD")?, value(macros, "SPLITS")?);
    let mut s = Shape::new();
    s.take(0, 0, 4 * heads * splits * (hd + 4), 0);
    s.take(1, 0, 8 * heads * hd, 0);
    s.take(2, 0, 4 * heads * hd, 0);
    s.take(3, CTL_N, 0, 0);
    s.grid(0, heads);
    s.block(0, hd / 4);
    s.done()
}

/// kernels/cuda/attn_walk.cu (warps 2) and attn_mma.cu (warps 1, `__launch_bounds__(32)`): row m = blockIdx.x <
/// ctl->n, key head blockIdx.y < KV unguarded. They read the row's query rows (halfs), the keys and values at positions
/// clamped to pos + m (`last`), through the selected blocks (sel[m K + u], u < min(K, blocks), read only past the
/// budget), the gate rows, and write the output (halfs). An entry of sel only needs to be a block index that doesn't
/// overflow `int(v) RATIO`, since the position is clamped: `qsa_select`'s range and zeros both are. Buffers: 0 q, 1 the
/// keys, 2 the values, 3 qg, 4 out, 5 the control block, 6 sel.
fn attn_chunk(macros: &[Macro], warps: u64) -> Option<Footprint> {
    let (heads, kv, hd, kvs) = (value(macros, "HEADS")?, value(macros, "KV")?, value(macros, "HD")?, value(macros, "KVS")?);
    let k = selected(macros)?;
    let mut s = Shape::new();
    s.take(0, 0, 2 * heads * hd, 0);
    s.take(1, 2 * kv * hd, 0, 2 * kvs);
    s.take(2, 2 * kv * hd, 0, 2 * kvs);
    s.take(3, 0, 8 * heads * hd, 0);
    s.take(4, 0, 2 * heads * hd, 0);
    s.take(5, CTL_N, 0, 0);
    s.take(6, 0, 4 * k, 0);
    s.grid(1, kv);
    s.block_exactly(0, 32);
    s.block_exactly(1, warps);
    s.block_exactly(2, 1);
    s.done()
}

// The MoE block. Pairs: a token's PICKS (expert, weight) picks, n PICKS of them a forward.

/// kernels/cuda/moe_route.cu, a producer. Block m = blockIdx.x (one a row, unguarded: the kernel reads no control
/// block, :19) of exactly N = 256 threads, one a logit (:8-10, :27): the PICKS largest logits of row m, their softmax
/// weights, and the shared expert's gate (float4 over x's row and wg, :39-41, :75).
///
/// Its range, an axiom: every pick written, pick[m PICKS + k] for k < PICKS (:71), has id < N, the experts: each round
/// of a warp has a winner (a NaN logit counts as -inf, :30; MoteR's change), whose id is its lane's `tid` (:36), and the
/// merge takes the least id among the candidates that equal the maximum, all real (:59-63). A Pick that no route wrote
/// is zeros: id 0. Buffers: 0 the logits, 1 the picks, 2 x, 3 wg, 4 the shared gate.
fn moe_route(macros: &[Macro]) -> Option<Footprint> {
    let (n, picks, dim) = (value(macros, "N")?, value(macros, "PICKS")?, value(macros, "DIM")?);
    let mut s = Shape::new();
    s.take(0, 0, 4 * n, 0);
    s.take(1, 0, 8 * picks, 0);
    s.take(2, 0, 4 * dim, 0);
    s.take(3, 16 * (dim / 4), 0, 0);
    s.take(4, 0, 4, 0);
    s.grid_rows(0);
    s.block_exactly(0, n);
    s.block_exactly(1, 1);
    s.block_exactly(2, 1);
    s.done()
}

/// kernels/cuda/moe_sort.cu, a producer. One block (:12; grid [1, 1, 1]) of at least EXPERTS threads (:17, :22) over
/// the pairs = ctl->n PICKS (:16): counts each expert's pairs from the picks' ids (< EXPERTS by `moe_route`'s range,
/// :19), writes runs and order (:29-33, :39).
///
/// Its range, an axiom: runs[e] for e <= EXPERTS is the number of pairs of the experts below e, so runs[0] = 0,
/// runs[EXPERTS] = pairs, nondecreasing (:29, :32); runs[EXPERTS + 1 + e] is the tiles of TR rows of the experts below
/// e, runs[2 EXPERTS + 1] their total (:30, :33); order is a permutation of the pairs [0, pairs), place i in [runs[e],
/// runs[e + 1]) holding a pair of expert e (:37-39). Zeros (no sort yet) are runs with no tiles. Buffers: 0 the picks,
/// 1 order, 2 runs (2 EXPERTS + 2 ints), 3 the control block.
fn moe_sort(macros: &[Macro]) -> Option<Footprint> {
    let (experts, picks) = (value(macros, "EXPERTS")?, value(macros, "PICKS")?);
    let mut s = Shape::new();
    s.take(0, 0, 8 * picks, 0);
    s.take(1, 0, 4 * picks, 0);
    s.take(2, 8 * (experts + 1), 0, 0);
    s.take(3, CTL_N, 0, 0);
    s.grid(0, 1);
    s.grid(1, 1);
    s.grid(2, 1);
    s.f.least[0] = experts;
    s.done()
}

/// kernels/cuda/moe_rows.cu: element i < DIM (uint4 of 8 halfs) of pair row < ctl->n PICKS (guarded, :8) copies x's
/// row order[row] / PICKS (< n by `moe_sort`'s range) to out's row `row` (:9). Buffers: 0 x (halfs), 1 order, 2 out
/// (halfs), 3 the control block.
fn moe_rows(macros: &[Macro]) -> Option<Footprint> {
    let (dim, picks) = (value(macros, "DIM")?, value(macros, "PICKS")?);
    let pad = 2 * ((dim + 7) / 8 * 8 - dim);
    let mut s = Shape::new();
    s.take(0, pad, 2 * dim, 0);
    s.take(1, 0, 4 * picks, 0);
    s.take(2, pad, 2 * picks * dim, 0);
    s.take(3, CTL_N, 0, 0);
    s.done()
}

/// kernels/cuda/moe_sum.cu: row m = blockIdx.y (unguarded, one a row: no control block, :8), float4 i < DIM / 4
/// (guarded, :9): y[m] = the shared expert's row times its gate plus the row's PICKS expert outputs (halfs, :10-12).
/// Buffers: 0 the experts' outputs, 1 the shared expert's, 2 the shared gate, 3 y.
fn moe_sum(macros: &[Macro]) -> Option<Footprint> {
    let (dim, picks) = (value(macros, "DIM")?, value(macros, "PICKS")?);
    let mut s = Shape::new();
    s.take(0, 0, 2 * picks * dim, 0);
    s.take(1, 0, 4 * dim, 0);
    s.take(2, 0, 4, 0);
    s.take(3, 0, 4 * dim, 0);
    s.grid_rows(1);
    s.done()
}

/// kernels/cuda/moe_gather.cu and moe_mma.cu (`int_mma`): block (x, t) takes outputs x COLS .. of N (x unguarded, so
/// x < N / COLS, COLS = 64 / (1 + PAIR)) and tile t of the sorted pairs, found by a search of runs that stays in
/// [0, EXPERTS) and gives rows [m0, m0 + live) inside expert lo's run, so below runs[EXPERTS] = pairs, when runs is
/// `moe_sort`'s with the same TR (moe_gather.cu:57-64, moe_mma.cu:39-46); it returns when t is past the tiles. It reads
/// x's rows (halfs: the sorted pairs' rows; records: with XT the token order[row] / XT's, else the pair's own), expert
/// lo's weight rows (and its up bank's, PAIR), the picks' weights at order[row], and writes out (and reads the gate,
/// ACT 2) at the pair's row, sorted or (ACT 3) at order[row]: all below pairs = n PICKS by `moe_sort`'s range.
/// Buffers: 0 x, 1 the bank, 2 out (halfs if PAIR or ACT 2 or 3), 3 the up bank (PAIR) or the gate rows (ACT 2), 4 the
/// picks, 5 order, 6 runs.
fn moe_bank(macros: &[Macro], int: bool) -> Option<Footprint> {
    let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
    let (k, n, experts) = (value(macros, "K")?, value(macros, "N")?, value(macros, "EXPERTS")?);
    let (tr, act, picks) = (value(macros, "TR")?, value(macros, "ACT")?, value(macros, "PICKS")?);
    let pair = flag(macros, "PAIR");
    if !(tr == 16 || tr == 32 || tr == 64) || (!int && k % 64 != 0) || (int && k % 32 != 0) {
        return None;
    }
    let bank = experts * n * row_bytes(ty, k)?;
    let cols = 64 / if pair { 2 } else { 1 };
    let out = if pair || act == 2 || act == 3 { 2 } else { 4 };
    let mut s = Shape::new();
    if int {
        let xt = value(macros, "XT")?;
        let rows = if xt > 0 { 1 } else { picks };
        s.take(0, 0, quant_x_bytes(rows as usize, k as usize) as u64, 0);
    } else {
        s.take(0, 0, 2 * k * picks, 0);
    }
    s.take(1, bank, 0, 0);
    s.take(2, 0, out * n * picks, 0);
    if pair {
        s.take(3, bank, 0, 0);
    } else if act == 2 {
        s.take(3, 0, 4 * n * picks, 0);
    }
    s.take(4, 0, 8 * picks, 0);
    s.take(5, 0, 4 * picks, 0);
    s.take(6, 8 * (experts + 1), 0, 0);
    s.grid(0, n / cols);
    s.done()
}

// The n-gram embedding, the MTP head's input, the embedding rows and the logits' statistics. HCD = HC DIM, a token's
// streams. A state's `hist` slot is (REACH + 1) HCD floats, REACH = (TAPS - 1) DIL; `cur`, its slot, is at most
// SLOTS - 1 (see the GatedDeltaNet note).

/// kernels/cuda/ple_gate.cu: block (s, m), s < HC unguarded, m < ctl->n; threads loop over DIM (guarded): it reads row
/// m's stream s of the key and of h, the value row, the norms' stream s, and writes gv and gn's stream s. Buffers:
/// 0 key, 1 value, 2 h, 3 wk, 4 wq, 5 wc, 6 gv, 7 gn, 8 the control block.
fn ple_gate(macros: &[Macro]) -> Option<Footprint> {
    let hcd = value(macros, "HC")? * value(macros, "DIM")?;
    let dim = value(macros, "DIM")?;
    let mut s = Shape::new();
    s.take(0, 0, 4 * hcd, 0);
    s.take(1, 0, 4 * dim, 0);
    s.take(2, 0, 4 * hcd, 0);
    s.take(3, 4 * hcd, 0, 0);
    s.take(4, 4 * hcd, 0, 0);
    s.take(5, 4 * hcd, 0, 0);
    s.take(6, 0, 4 * hcd, 0);
    s.take(7, 0, 4 * hcd, 0);
    s.take(8, CTL_N, 0, 0);
    s.grid(0, value(macros, "HC")?);
    s.done()
}

/// kernels/cuda/ple_conv.cu: channel c < HCD of row m < ctl->n (guarded): h[m] += gv[m] + silu(conv), the conv's taps
/// reading gn's rows m - back (back <= m) or the history's rows REACH + m - back < REACH of slot `cur`, and w[c TAPS ..]
/// [..TAPS]. Buffers: 0 h, 1 gv, 2 gn, 3 hist, 4 w, 5 the control block (`pos`, `n`, `cur`). The grid's z stays 1, so
/// that no two blocks add to one value.
fn ple_conv(macros: &[Macro]) -> Option<Footprint> {
    let hcd = value(macros, "HC")? * value(macros, "DIM")?;
    let (taps, dil, slots) = (value(macros, "TAPS")?, value(macros, "DIL")?, value(macros, "SLOTS")?);
    if taps == 0 || slots == 0 {
        return None;
    }
    let reach = (taps - 1) * dil;
    let mut s = Shape::new();
    s.take(0, 0, 4 * hcd, 0);
    s.take(1, 0, 4 * hcd, 0);
    s.take(2, 0, 4 * hcd, 0);
    s.take(3, 4 * ((slots - 1) * (reach + 1) * hcd + reach * hcd), 0, 0);
    s.take(4, 4 * hcd * taps, 0, 0);
    s.take(5, CTL_CUR, 0, 0);
    s.grid(2, 1);
    s.done()
}

/// kernels/cuda/ple_keep.cu: channel c < HCD (guarded) reads the REACH history rows of slot `cur`, then writes those
/// after row q of each slot q < min(n, SLOTS), and (keep < n) those ahead of row `keep` into kept, from gn's rows below
/// n. Buffers: 0 gn, 1 hist, 2 the control block (`n`, `keep`, `cur`), 3 kept. One block on y and z, so that no block
/// reads a slot that another writes.
fn ple_keep(macros: &[Macro]) -> Option<Footprint> {
    let hcd = value(macros, "HC")? * value(macros, "DIM")?;
    let (taps, dil, slots) = (value(macros, "TAPS")?, value(macros, "DIL")?, value(macros, "SLOTS")?);
    if taps < 2 || slots == 0 {
        return None;
    }
    let reach = (taps - 1) * dil;
    let mut s = Shape::new();
    s.take(0, 0, 4 * hcd, 0);
    s.take(1, 4 * ((slots - 1) * (reach + 1) * hcd + reach * hcd), 0, 0);
    s.take(2, CTL_CUR, 0, 0);
    s.take(3, 4 * reach * hcd, 0, 0);
    s.grid(1, 1);
    s.grid(2, 1);
    s.done()
}

/// kernels/cuda/mtp_in.cu: head row r = blockIdx.y, below ctl->n less 1 at pos 0 (or the one row, DRAFT); threads loop
/// over DIM and HCD (guarded). It reads the embedding row r, the streams before (h's row m - 1, or before the first row
/// `last` at slot `cur`), the norms, and writes HC rows of 2 DIM (halfs if HALF) at out[r HC 2 DIM]. Buffers: 0 e, 1 h,
/// 2 last, 3 ew, 4 hw, 5 out, 6 the control block (`pos`, `n`, `cur`).
fn mtp_in(macros: &[Macro]) -> Option<Footprint> {
    let (dim, hc) = (value(macros, "DIM")?, value(macros, "HC")?);
    let (slots, slot) = (value(macros, "SLOTS")?, value(macros, "SLOT")?);
    if slots == 0 {
        return None;
    }
    let hcd = hc * dim;
    let size = if flag(macros, "HALF") { 2 } else { 4 };
    let draft = flag(macros, "DRAFT");
    let mut s = Shape::new();
    if draft {
        s.take(0, 4 * dim, 0, 0);
        s.take(1, 0, 0, 0);
        s.take(5, 2 * hcd * size, 0, 0);
    } else {
        s.take(0, 0, 4 * dim, 0);
        s.take(1, 0, 4 * hcd, 0);
        s.take(5, 0, 2 * hcd * size, 0);
    }
    s.take(2, 4 * ((slots - 1) * slot + hcd), 0, 0);
    s.take(3, 4 * dim, 0, 0);
    s.take(4, 4 * hcd, 0, 0);
    s.take(6, CTL_CUR, 0, 0);
    s.done()
}

/// kernels/cuda/mtp_keep.cu: channel c < HCD (guarded) writes h's row q (the last row for the last slot) into slot q <
/// min(n, SLOTS) of `last`, and (keep < n) h's row keep - 1 into kept. Buffers: 0 h, 1 last, 2 the control block (`n`,
/// `keep`), 3 kept.
fn mtp_keep(macros: &[Macro]) -> Option<Footprint> {
    let hcd = value(macros, "HC")? * value(macros, "DIM")?;
    let (slots, slot) = (value(macros, "SLOTS")?, value(macros, "SLOT")?);
    if slots == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 0, 4 * hcd, 0);
    s.take(1, 4 * ((slots - 1) * slot + hcd), 0, 0);
    s.take(2, CTL_KEEP, 0, 0);
    s.take(3, 4 * hcd, 0, 0);
    s.done()
}

/// kernels/cuda/rows.cu: unit u < K / UNIT (guarded) of row m = blockIdx.y (unguarded, one a row) decodes weight row m
/// (DEQ_AT, quant.cuh:35) and writes it COPIES times at out[m COPIES K]; with IDS it reads ids[m] (an id's high bit
/// marks an image's row, which it skips). Buffers: 0 w, 1 out, 2 the control block.
fn rows(macros: &[Macro]) -> Option<Footprint> {
    let ty = GgmlType::from_id(value(macros, "TY")? as u32)?;
    let (k, copies) = (value(macros, "K")?, value(macros, "COPIES")?);
    let mut s = Shape::new();
    s.take(0, 0, row_bytes(ty, k)?, 0);
    s.take(1, 0, copies * k * 4, 0);
    if flag(macros, "IDS") {
        s.take(2, 16, 4, 0);
    } else {
        s.take(2, 0, 0, 0);
    }
    s.grid_rows(1);
    s.done()
}

/// kernels/cuda/logit_stats.cu: chunk c < (VOCAB + CHUNK - 1) / CHUNK (guarded) of row m = blockIdx.y (unguarded, one
/// a row: no control block) reads its logits and writes stats[m chunks + c] (a float2). Buffers: 0 the logits, 1 the
/// statistics.
fn logit_stats(macros: &[Macro]) -> Option<Footprint> {
    let (vocab, chunk) = (value(macros, "VOCAB")?, value(macros, "CHUNK")?);
    if chunk == 0 {
        return None;
    }
    let mut s = Shape::new();
    s.take(0, 0, 4 * vocab, 0);
    s.take(1, 0, 8 * ((vocab + chunk - 1) / chunk), 0);
    s.grid_rows(1);
    s.done()
}
