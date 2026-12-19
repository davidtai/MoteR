//! Kernel sources from `kernels/` beside the executable and the pipelines compiled from them. A pipeline is one
//! `kernels/cuda/<name>.cu` file specialised by integer macros (TY, K, N, M, ...): constant loop bounds, no
//! per-dispatch shape buffers. Pipelines are cached by (file, macros). Ported from the CUDA part of mote's
//! src/kernels.zig.
//!
//! What differs from mote:
//! - Only the CUDA paths are here. `qgemm`, `gemmSplitK` and `gemmReduce` launch Metal kernels that have no CUDA
//!   source (no kernels/cuda/qgemm.cu or gemm_reduce.cu), so they are left out, as are the Metal branches of
//!   `matvec`, `hcMix` and `dequantThreads`.
//! - `Launch` is `cuda::Launch`, so that `Commands::launch` can take it.
//! - The cache's lock is a `Mutex` around the maps, and a source is cloned out of it for the compile.

mod footprint;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

pub use cuda::{Launch, Macro};
pub use footprint::quant_x_bytes;
use cuda::{Device, Pipeline};
use quants::GgmlType;

/// Up to this many activation rows go through the matvec (decode, MTP verify): one kernel instance decodes each
/// weight once for all of them.
pub const MATVEC_MAX_ROWS: usize = 8;
const SIMD_WIDTH: usize = 32;
/// Warps a CUDA matvec block puts in flight.
const CUDA_WARPS: usize = 4;
/// The blocks of a matvec's grid a multiprocessor holds (kernels/cuda/matvec.cu): its warps loop over the rows.
const CUDA_BLOCKS: usize = 8;

/// CUDA's tile of the chunk family (kernels/cuda/gemm.cu): rows a block takes.
pub const GEMM_ROWS: usize = 128;
/// CUDA's integer `gemm`: the rows a block takes, and the K its steps (kernels/cuda/imma.cuh) divide.
pub const GEMM_INT_ROWS: usize = 64;
pub const INT_K: usize = 128;
/// Rows of an expert a `moe_gather` block takes: its weights are decoded once per that many. On the matrix units:
pub const MOE_TILE_ROWS: usize = 64;
/// Without them: a chunk's tile, and a short chunk's, where an expert has a few rows. A step decodes MOE_SIMD_STEP
/// weights of each weight row.
pub const MOE_SIMD_TILE_ROWS: usize = 32;
pub const MOE_SMALL_TILE_ROWS: usize = 8;
/// A short chunk's on CUDA: an expert gets only a few of its rows.
pub const MOE_CUDA_SMALL_TILE_ROWS: usize = 16;
const MOE_SIMD_STEP: usize = 32;
/// Outputs and warps of a `gemm` block: 8 warps take 128 x 128, or 128 x 64 (kernels/cuda/gemm.cu).
const GEMM_COLS: usize = 128;
const GEMM_SIMDGROUPS: usize = 8;

/// The bytes of codebook that a block's static shared memory can hold (`dp4a`, `int_mma`).
const STATIC_SHARED: usize = 47 * 1024;

/// What a matvec does to a dot product before storing it (the kernels' ACT). `bias` to `bias_add`: the vision
/// tower's, which only `gemm` knows. `conv`: GatedDeltaNet's conv (`Mat::conv`), which only the matvec does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None = 0,
    Hc = 1,
    Swiglu = 2,
    Weigh = 3,
    Bias = 4,
    Gelu = 5,
    GeluErf = 6,
    BiasAdd = 7,
    Conv = 8,
}

impl Act {
    /// The value of the kernels' ACT macro.
    pub fn id(self) -> i64 {
        self as i64
    }
}

/// GatedDeltaNet's causal conv at the end of its projection's matvec: the channels it takes (the first rows), its
/// taps, and the state's slots and floats a slot.
#[derive(Clone, Copy, Debug)]
pub struct Conv {
    pub ch: usize,
    pub taps: usize,
    pub slots: usize,
    pub slot: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GgmlType,
    pub k: usize,
    pub n: usize,
    /// Activation rows (tokens).
    pub m: usize,
    /// Floats between activation rows when they sit in wider rows (0: k), and between rows of out (0: n).
    pub xs: usize,
    pub os: usize,
    pub act: Act,
    /// `Act::Hc`: the stream count and the low rank.
    pub hc: usize,
    pub low: usize,
    /// An MoE bank: experts picked per token (n rows each), and whether every pick has its own activation row. The
    /// bank's experts (`picks` only): its footprint's weights are theirs.
    pub picks: usize,
    pub experts: usize,
    pub own_rows: bool,
    /// A SwiGLU's gate with its other half, a second weight of the same type and shape.
    pub pair: bool,
    /// `Act::Conv`: its shape. Buffers 3 the conv's weights, 4 its state, 5 the control block.
    pub conv: Option<Conv>,
    /// Buffer 1 holds the activations as `quant_x` made them, for the integer kernel (`dp4a`), not as floats.
    pub quantized: bool,
}

impl Mat {
    /// `x[1, k] w[n, k]^T` with Zig's defaults for the other fields. Set them with `Mat { m: 3, ..Mat::new(..) }`.
    pub fn new(ty: GgmlType, k: usize, n: usize) -> Mat {
        Mat {
            ty,
            k,
            n,
            m: 1,
            xs: 0,
            os: 0,
            act: Act::None,
            hc: 0,
            low: 0,
            picks: 0,
            experts: 0,
            own_rows: false,
            pair: false,
            conv: None,
            quantized: false,
        }
    }
}

/// Whether a K-quant's units, wider than 32 weights, would leave lanes of a warp idle on rows this short: the
/// kernel then decodes their 32-weight slices. Not by how many rows a warp takes: the slices add up in another
/// order, and a token's logits must not depend on how many tokens its forward has.
fn wants_slices(unit: usize, k: usize) -> bool {
    unit > 32 && k / unit < SIMD_WIDTH
}

/// Weights per decode unit as the matvecs see `ty` (floats come in units of 32).
pub fn unit_elems(ty: GgmlType) -> usize {
    if ty.is_quantized() { ty.unit_elems() } else { 32 }
}

/// Bytes per row of `k` weights.
pub fn row_bytes(ty: GgmlType, k: usize) -> usize {
    k / ty.block_elems() * ty.block_bytes()
}

fn mac(name: &'static str, value: usize) -> Macro {
    Macro { name, value: value as i64 }
}

fn flag(name: &'static str, value: bool) -> Macro {
    Macro { name, value: if value { 1 } else { 0 } }
}

fn ty_mac(ty: GgmlType) -> Macro {
    Macro { name: "TY", value: ty.id() as i64 }
}

fn act_mac(act: Act) -> Macro {
    Macro { name: "ACT", value: act.id() }
}

/// Whether MOTE_NO_DP4A is set: the integer kernels are then never used.
fn no_dp4a() -> bool {
    std::env::var_os("MOTE_NO_DP4A").is_some()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Cuda(cuda::Error),
    /// The executable's folder can't be found, to look for `kernels/` beside it.
    NoExeDir,
    /// A kernel source or a file it includes can't be read.
    SourceMissing,
    /// An `#include "` line with no closing quote.
    BadInclude,
}

impl From<cuda::Error> for Error {
    fn from(e: cuda::Error) -> Error {
        Error::Cuda(e)
    }
}

/// What the lock guards.
struct Cache {
    /// File name -> source with its `#include "..."` lines resolved.
    sources: HashMap<String, Vec<u8>>,
    /// "file|NAME=v|..." -> pipeline.
    pipelines: HashMap<String, Pipeline>,
}

pub struct Kernels {
    dev: Device,
    dir: String,
    cache: Mutex<Cache>,
}

impl Kernels {
    /// MOTE_KERNELS names the folder of the sources. Without it, that is `kernels/` beside the executable, with
    /// symlinks resolved: a package manager puts `bin/moter` beside `libexec/moter`.
    pub fn new(dev: Device) -> Result<Kernels, Error> {
        let dir = match std::env::var("MOTE_KERNELS") {
            Ok(dir) => dir,
            Err(_) => format!("{}/kernels", exe_dir()?),
        };
        Ok(Kernels { dev, dir, cache: Mutex::new(Cache { sources: HashMap::new(), pipelines: HashMap::new() }) })
    }

    pub fn device(&self) -> Device {
        self.dev
    }

    /// `file` with every `#include "x"` replaced by x's text (once per file, like `#pragma once`).
    fn source(&self, cache: &mut Cache, file: &str) -> Result<Vec<u8>, Error> {
        let key = String::from(file);
        if let Some(s) = cache.sources.get(&key) {
            return Ok(s.clone());
        }
        let mut text: Vec<u8> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        self.inline(&mut text, &mut seen, file)?;
        cache.sources.insert(key, text.clone());
        Ok(text)
    }

    fn inline(&self, text: &mut Vec<u8>, seen: &mut HashSet<String>, file: &str) -> Result<(), Error> {
        if !seen.insert(String::from(file)) {
            return Ok(());
        }
        let path = format!("{}/{}", self.dir, file);
        let raw = match std::fs::read(path.as_str()) {
            Ok(raw) => raw,
            Err(e) => {
                eprintln!("kernel source {}/{}: {}", self.dir, file, e);
                return Err(Error::SourceMissing);
            }
        };
        // Line by line, as Zig's `splitScalar`: a last '\n' is followed by an empty line.
        let mut at = 0;
        while at <= raw.len() {
            let mut end = at;
            while end < raw.len() && raw[end] != b'\n' {
                end += 1;
            }
            let line = &raw[at..end];
            let t = trim(line);
            if t.starts_with(INCLUDE) {
                let mut close = t.len();
                while close > 0 && t[close - 1] != b'"' {
                    close -= 1;
                }
                // `close` is one past the last quote. The opening one is at INCLUDE.len() - 1.
                if close <= INCLUDE.len() {
                    return Err(Error::BadInclude);
                }
                let name = match std::str::from_utf8(&t[INCLUDE.len()..close - 1]) {
                    Ok(name) => name,
                    Err(_) => return Err(Error::BadInclude),
                };
                self.inline(text, seen, name)?;
            } else {
                text.extend_from_slice(line);
                text.push(b'\n');
            }
            at = end + 1;
        }
        Ok(())
    }

    /// The pipeline of function `file` in kernels/cuda/`file`.cu under `macros`, compiled on first use, with the
    /// footprint that `footprint.rs` states for it. Thread-safe.
    pub fn get(&self, file: &str, macros: &[Macro]) -> Result<Pipeline, Error> {
        let mut key = String::from(file);
        for i in 0..macros.len() {
            key.push_str(&format!("|{}={}", macros[i].name, macros[i].value));
        }
        let src = {
            let mut cache = self.cache.lock().unwrap();
            if let Some(p) = cache.pipelines.get(&key) {
                return Ok(*p);
            }
            self.source(&mut *cache, &format!("cuda/{}.cu", file))?
        };

        let mut diag = String::new();
        let lib = match self.dev.library(&src, macros, &mut diag) {
            Ok(lib) => lib,
            Err(e) => {
                eprintln!("kernel {}: {}", key, diag);
                return Err(Error::Cuda(e));
            }
        };
        let p = self.dev.pipeline(lib, file, footprint::of(file, macros))?;

        let mut cache = self.cache.lock().unwrap();
        if let Some(q) = cache.pipelines.get(&key) {
            return Ok(*q);
        }
        cache.pipelines.insert(key, p);
        Ok(p)
    }

    /// out[m, n] = act(x[m, k] w^T), or an MoE bank's picked experts (kernels/cuda/matvec.cu): a warp an output
    /// row at a time, `CUDA_WARPS` warps a block. Buffers: 0 w, 1 x, 2 out, 3 the gate rows (`Act::Swiglu`) or
    /// the other weight (`pair`), 4 the picks.
    pub fn matvec(&self, o: Mat) -> Result<Launch, Error> {
        assert!(o.m >= 1 && (o.picks > 0 || o.m <= MATVEC_MAX_ROWS) && o.k % unit_elems(o.ty) == 0);
        let mut macros = vec![
            ty_mac(o.ty),
            mac("K", o.k),
            mac("N", o.n),
            mac("M", o.m),
            mac("XS", if o.xs == 0 { o.k } else { o.xs }),
            act_mac(o.act),
            mac("HC", o.hc),
            mac("LOW", o.low),
            mac("PICKS", o.picks),
            mac("XDIV", if o.own_rows { 1 } else if o.picks > 1 { o.picks } else { 1 }),
            flag("PAIR", o.pair),
            flag("DP4A", o.quantized),
        ];
        if let Some(c) = o.conv {
            macros.push(mac("CH", c.ch));
            macros.push(mac("TAPS", c.taps));
            macros.push(mac("SLOTS", c.slots));
            macros.push(mac("SLOT", c.slot));
        }
        if o.os != 0 {
            macros.push(mac("OS", o.os));
        }
        if o.picks > 0 {
            macros.push(mac("EXPERTS", o.experts));
        }
        if wants_slices(unit_elems(o.ty), o.k) {
            macros.push(mac("UNIT32", 1));
        }
        let p = self.get("matvec", &macros)?;
        let tasks = o.n * (if o.picks > 0 { o.m * o.picks } else { 1 });
        let want = (tasks + CUDA_WARPS - 1) / CUDA_WARPS;
        let most = self.dev.cores() * CUDA_BLOCKS;
        let blocks = if want < most { want } else { most };
        Ok(Launch { pipeline: p, groups: [1, blocks, 1], group: [SIMD_WIDTH, CUDA_WARPS, 1] })
    }

    /// Bytes of codebook a type's `dp4a` kernel stages in shared memory (kernels/cuda/dp4a.cuh), or `None` where
    /// it has no integer dot product.
    fn dp4a_grid(ty: GgmlType) -> Option<usize> {
        match ty {
            GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Iq4Xs => Some(0),
            GgmlType::Iq2Xxs | GgmlType::Iq3Xxs => Some(2048),
            GgmlType::Iq3S => Some(2048),
            GgmlType::Iq2Xs => Some(4096),
            GgmlType::Iq1S | GgmlType::Iq1M | GgmlType::Iq2S => Some(8192),
            _ => None,
        }
    }

    /// Whether a bank or weight of `ty` runs in integers on the matrix units (`moe_gather`'s `moe_mma`,
    /// `gemm_int`): the type has the matvec's dot product. MOTE_NO_DP4A=1: never.
    pub fn int_mma(ty: GgmlType) -> bool {
        if no_dp4a() {
            return false;
        }
        match Kernels::dp4a_grid(ty) {
            Some(grid) => grid <= STATIC_SHARED,
            None => false,
        }
    }

    /// Whether `matvec` runs `o` in integers against the activations quantized to 8 bits (`quant_x`): its type has
    /// the dot product, its rows' slices of 32 weights divide among the lanes, and the codebook fits a block's
    /// static shared memory. MOTE_NO_DP4A=1: never, the decoders' floats instead.
    pub fn dp4a(o: Mat) -> bool {
        if no_dp4a() {
            return false;
        }
        let grid = match Kernels::dp4a_grid(o.ty) {
            Some(grid) => grid,
            None => return false,
        };
        let slices = o.k / 32;
        o.k % 32 == 0 && (slices >= 32 || slices.is_power_of_two()) && grid <= STATIC_SHARED
    }

    /// The activation rows `o` multiplies, which `quant_x` quantizes.
    pub fn quant_rows(o: Mat) -> usize {
        if o.picks > 0 { o.m * o.picks / (if o.own_rows { 1 } else { o.picks }) } else { o.m }
    }

    /// The `rows` rows of `k` floats or, `half_in`, halfs, `xs` apart, as the records an integer matvec or MoE bank
    /// reads (kernels/cuda/quant_x.cu), `k / 32 * 48` bytes a row. Buffers: 0 the values, 1 the records.
    pub fn quant_x(&self, k: usize, xs: usize, rows: usize, half_in: bool) -> Result<Launch, Error> {
        let p = self.get("quant_x", &[mac("K", k), mac("XS", xs), mac("XR", rows), flag("XH", half_in)])?;
        Ok(Launch { pipeline: p, groups: [(rows * (k / 32) + 15) / 16, 1, 1], group: [128, 1, 1] })
    }

    /// A hyper-connection's read (kernels/cuda/hc_mix.cu): buffers 0 the up projection, 1 the low-rank rows, 2 the
    /// normed streams, 3 out [m, dim]. A warp packs `32 / (hc * units)` outputs, which needs the low rank's units to
    /// be a power of two that fit: the weight's wide units, or their 32-weight slices, whichever does.
    pub fn hc_mix(&self, ty: GgmlType, low: usize, dim: usize, hc: usize, m: usize, xs: usize) -> Result<Launch, Error> {
        let raw_unit = unit_elems(ty);
        let slices = !(low % raw_unit == 0 && (low / raw_unit).is_power_of_two() && hc * (low / raw_unit) <= SIMD_WIDTH);
        let lanes = hc * low / (if slices { 32 } else { raw_unit });
        let mut macros = vec![
            ty_mac(ty),
            mac("K", low),
            mac("N", hc * dim),
            mac("M", m),
            mac("XS", xs),
            mac("HC", hc),
            mac("DIM", dim),
        ];
        if slices {
            macros.push(mac("UNIT32", 1));
        }
        let p = self.get("hc_mix", &macros)?;
        let per_block = CUDA_WARPS * (SIMD_WIDTH / lanes);
        Ok(Launch { pipeline: p, groups: [1, (dim + per_block - 1) / per_block, 1], group: [SIMD_WIDTH, CUDA_WARPS, 1] })
    }

    /// out[rows, n] = act(a[rows, k] b[n, k]^T) on the matrix units, a and b halfs, out floats or, `half_out`,
    /// halfs (kernels/cuda/gemm.cu), `per` rows a token. Buffers: 0 a, 1 b, 2 out, 3 what the activation reads,
    /// 4 the control block. The grid's y counts GEMM_ROWS rows.
    pub fn gemm(&self, k: usize, n: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize) -> Result<Launch, Error> {
        // Half as wide a tile where that leaves fewer idle columns: the hyper-connections' 260 outputs.
        let cols = if (n - 1) % GEMM_COLS < GEMM_COLS / 2 { GEMM_COLS / 2 } else { GEMM_COLS };
        let p = self.get(
            "gemm",
            &[
                mac("K", k),
                mac("N", n),
                act_mac(act),
                mac("HC", hc),
                mac("LOW", low),
                mac("TM", GEMM_ROWS),
                mac("TN", cols),
                mac("SGS", GEMM_SIMDGROUPS),
                flag("HOUT", half_out),
                mac("PER", per),
                self.run(),
            ],
        )?;
        Ok(Launch { pipeline: p, groups: [(n + cols - 1) / cols, 1, 1], group: [SIMD_WIDTH * GEMM_SIMDGROUPS, 1, 1] })
    }

    /// `gemm` in integers on the matrix units (kernels/cuda/gemm_mma.cu), for a type `int_mma` takes and a `k` that
    /// `INT_K` divides: buffer 0 holds `quant_x`'s records of the rows, buffer 1 the weight's own blocks. The grid's
    /// y counts GEMM_INT_ROWS rows.
    pub fn gemm_int(&self, ty: GgmlType, k: usize, n: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize) -> Result<Launch, Error> {
        assert!(k % INT_K == 0);
        let p = self.get(
            "gemm_mma",
            &[
                ty_mac(ty),
                mac("K", k),
                mac("N", n),
                act_mac(act),
                mac("HC", hc),
                mac("LOW", low),
                mac("TR", GEMM_INT_ROWS),
                flag("HOUT", half_out),
                mac("PER", per),
            ],
        )?;
        Ok(Launch { pipeline: p, groups: [(n + 63) / 64, 1, 1], group: [128, 1, 1] })
    }

    /// How a lane holds its elements of a matrix multiply's result (the kernels' `RUN`): in fours on the matrix
    /// units, in twos without them.
    pub fn run(&self) -> Macro {
        Macro { name: "RUN", value: if self.dev.matrix_units() { 4 } else { 2 } }
    }

    /// An MoE bank over a chunk's pairs sorted by expert (kernels/cuda/moe_gather.cu, or moe_mma.cu in integers):
    /// `n` outputs an expert. Buffers: 0 x, 1 the bank, 2 out, 3 the gate rows (`Act::Swiglu`) or, `pair`, the up
    /// bank, 4 the picks, 5 the order, 6 the runs. The grid's y counts tiles of `tile` rows (one of the
    /// MOE_*_TILE_ROWS). `xt`: see `moe_mma`. `picks` (a token's pairs) is for the footprint: the kernels read the
    /// count of pairs from `runs`.
    pub fn moe_gather(&self, ty: GgmlType, k: usize, n: usize, experts: usize, picks: usize, act: Act, pair: bool, tile: usize, xt: usize) -> Result<Launch, Error> {
        assert!(k % 64 == 0 && n % 64 == 0);
        let cols: usize = if pair { 32 } else { 64 };
        if Kernels::int_mma(ty) {
            // x is `quant_x`'s records: a token's, of which each of `xt` pairs reads one, or (0) a sorted pair's own.
            let p = self.get(
                "moe_mma",
                &[
                    ty_mac(ty),
                    mac("K", k),
                    mac("N", n),
                    mac("EXPERTS", experts),
                    act_mac(act),
                    flag("PAIR", pair),
                    mac("TR", tile),
                    mac("XT", xt),
                    mac("PICKS", picks),
                ],
            )?;
            return Ok(Launch { pipeline: p, groups: [n / cols, 1, 1], group: [128, 1, 1] });
        }
        let shape = if tile <= MOE_SIMD_TILE_ROWS { mac("NK", MOE_SIMD_STEP) } else { self.run() };
        let p = self.get(
            "moe_gather",
            &[
                ty_mac(ty),
                mac("K", k),
                mac("N", n),
                mac("EXPERTS", experts),
                act_mac(act),
                flag("PAIR", pair),
                mac("TR", tile),
                shape,
                mac("PICKS", picks),
            ],
        )?;
        Ok(Launch { pipeline: p, groups: [n / cols, 1, 1], group: [128, 1, 1] })
    }

    /// kernels/cuda/dequant.cu has the one layout: a thread a decode unit.
    fn dequant_threads(ty: GgmlType, n: usize) -> usize {
        n / (if ty.is_quantized() { ty.unit_elems() } else { 4 })
    }

    /// The `n` weights at w as halfs, for `gemm`: buffers w, out.
    pub fn dequant_half(&self, ty: GgmlType, n: usize) -> Result<Launch, Error> {
        let unit = if ty.is_quantized() { ty.unit_elems() } else { 4 };
        assert!(n % unit == 0);
        let threads = Kernels::dequant_threads(ty, n);
        let coal = matches!(ty, GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs);
        let tg: usize = if coal || self.dev.matrix_units() || !self.dev.dynamic_caching() { 256 } else { 1024 };
        let p = self.get("dequant", &[ty_mac(ty), mac("K", n), mac("HALF", 1), mac("STAGE", 1)])?;
        Ok(Launch { pipeline: p, groups: [(threads + tg - 1) / tg, 1, 1], group: [tg, 1, 1] })
    }

    /// The `n` weights at w as f32: buffers w, out.
    pub fn dequant(&self, ty: GgmlType, n: usize) -> Result<Launch, Error> {
        let unit = if ty.is_quantized() { ty.unit_elems() } else { 4 };
        assert!(n % unit == 0);
        let threads = Kernels::dequant_threads(ty, n);
        let p = self.get("dequant", &[ty_mac(ty), mac("K", n)])?;
        Ok(Launch { pipeline: p, groups: [(threads + 63) / 64, 1, 1], group: [64, 1, 1] })
    }
}

const INCLUDE: &[u8] = b"#include \"";

/// `line` less the spaces and tabs at its ends.
fn trim(line: &[u8]) -> &[u8] {
    let mut start = 0;
    let mut end = line.len();
    while start < end && (line[start] == b' ' || line[start] == b'\t') {
        start += 1;
    }
    while end > start && (line[end - 1] == b' ' || line[end - 1] == b'\t') {
        end -= 1;
    }
    &line[start..end]
}

/// The folder of the running executable, symlinks resolved. A path that `canonicalize` can't follow is used as it
/// is, as mote's `exeDir` does.
fn exe_dir() -> Result<String, Error> {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(_) => return Err(Error::NoExeDir),
    };
    let exe = match std::fs::canonicalize(&exe) {
        Ok(real) => real,
        Err(_) => exe,
    };
    match exe.as_path().parent() {
        Some(dir) => match dir.to_str() {
            Some(dir) => Ok(String::from(dir)),
            None => Err(Error::NoExeDir),
        },
        None => Err(Error::NoExeDir),
    }
}
