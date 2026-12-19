//! The forward as a list of launches: mote's `Builder`, `Program`, `hoist` and `markWaits`, its CUDA paths only.
//! A program is built once per row count, on first use, and `forward.rs` runs it.

use cuda::{Launch, Macro};
use kernels::{Act, Conv, Kernels, Mat};
use quants::GgmlType;

use crate::{Buf, Error, Model, Part, Sc, Weight, MAX_ROWS, QSA_SCORE_BLOCKS, QSA_SCORE_SGS, SLOTS, WIDE, ATTN_SPLITS_MAX, CHUNK};

/// The trunk's forwards by their rows: up to `SLOTS` (a token and its drafts) each on a program of just that many,
/// up to `MAX_ROWS` on the row family's matvecs, or a chunk of a prompt on the matrix-multiply kernels, which leaves
/// no logits. Then the MTP head's over one token: the first of a run of drafts, which reads the trunk's streams, and
/// the ones after it, which read the head's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Program {
    /// The trunk's forward of this many rows, 1 to `SLOTS`.
    Rows(usize),
    Few,
    Chunk,
    Draft,
    Chain,
    /// A chunk of at most `NAX_SMALL_CHUNK_ROWS`: the same forward, its expert banks in tiles of fewer rows.
    ChunkSmall,
}

/// Programs there are: mote's `Program.count`.
pub(crate) const PROGRAMS: usize = SLOTS + 5;

impl Program {
    /// The program of a forward of `n` rows, where a conversation holds `live` copies of its recurrent state.
    pub(crate) fn of(n: usize, live: usize) -> Program {
        if n <= live {
            Program::Rows(n)
        } else if n <= MAX_ROWS {
            Program::Few
        } else {
            Program::Chunk
        }
    }

    /// mote's `@intFromEnum`: `Rows(n)` is `n - 1`, and the others follow `SLOTS - 1`.
    pub(crate) fn index(self) -> usize {
        match self {
            Program::Rows(n) => n - 1,
            Program::Few => SLOTS,
            Program::Chunk => SLOTS + 1,
            Program::Draft => SLOTS + 2,
            Program::Chain => SLOTS + 3,
            Program::ChunkSmall => SLOTS + 4,
        }
    }

    pub(crate) fn from_index(i: usize) -> Program {
        if i < SLOTS {
            return Program::Rows(i + 1);
        }
        match i - SLOTS {
            0 => Program::Few,
            1 => Program::Chunk,
            2 => Program::Draft,
            3 => Program::Chain,
            _ => Program::ChunkSmall,
        }
    }

    /// The name a profile prints: mote's tag name, or "rows" for a program of one row count.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Program::Rows(_) => "rows",
            Program::Few => "few",
            Program::Chunk => "chunk",
            Program::Draft => "draft",
            Program::Chain => "chain",
            Program::ChunkSmall => "chunk_small",
        }
    }

    pub(crate) fn rows(self, chunk_rows: usize) -> usize {
        match self {
            Program::Draft | Program::Chain => 1,
            Program::Few => MAX_ROWS,
            Program::Chunk | Program::ChunkSmall => chunk_rows,
            Program::Rows(n) => n,
        }
    }

    pub(crate) fn is_chunk(self) -> bool {
        self == Program::Chunk || self == Program::ChunkSmall
    }

    /// Slots of the recurrent state its kernels leave: the chunk family knows the first only.
    pub(crate) fn states(self, live: usize) -> usize {
        if self.is_chunk() { 1 } else { live }
    }
}

/// What a launch's buffer is: a fixed one, or the running conversation's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Src {
    Fixed(Buf),
    Slot(Part),
}

/// A launch's buffer at an argument index.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bind {
    pub(crate) index: u8,
    pub(crate) src: Src,
    pub(crate) off: usize,
}

/// When a step runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum When {
    Always,
    /// Only once the context outgrows QSA's budget.
    Sparse,
    /// So, and over the whole blocks so far rather than `launch.groups[0]`.
    PerBlock,
}

/// The grid axis that counts the forward's rows, `per` of them a block: fewer rows launch fewer blocks. `mul` grid
/// rows a row (an MoE's pairs), and `plus` blocks beyond those.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowScale {
    pub(crate) axis: usize,
    pub(crate) per: usize,
    pub(crate) mul: usize,
    pub(crate) plus: usize,
}

pub(crate) struct Step {
    pub(crate) name: String,
    pub(crate) launch: Launch,
    pub(crate) binds: Vec<Bind>,
    pub(crate) when: When,
    pub(crate) rows: Option<RowScale>,
    /// It waits for the steps before it (`mark_waits`); the others run alongside those since the last that waited.
    pub(crate) wait: bool,
}

impl Step {
    /// Whether its kernel may write the buffer of `bind`: on CUDA every buffer may be written.
    fn writes(&self, bind: &Bind) -> bool {
        (self.launch.pipeline.writes >> bind.index as u32) & 1 != 0
    }
}

/// Whether two steps touch a buffer one of them writes: they then keep their order.
fn conflict(a: &Step, b: &Step) -> bool {
    for x in a.binds.iter() {
        for y in b.binds.iter() {
            if x.src == y.src && (a.writes(x) || b.writes(y)) {
                return true;
            }
        }
    }
    false
}

/// Moves each step from `from` on up behind the last step it conflicts with, to wait with the steps there, not after
/// them: the MTP head's first steps then run beside the readout's matvec.
fn hoist(steps: &mut [Step], from: usize) {
    for i in from..steps.len() {
        let mut at = i;
        while at > 0 && !conflict(&steps[at - 1], &steps[i]) {
            at -= 1;
        }
        steps[at..i + 1].rotate_right(1);
    }
}

/// The most buffers `mark_waits` tracks since the last waiting step.
const SEEN: usize = 64;

/// Sets `wait` on each step that reads a buffer a step since the last waiting one wrote, or writes one such a step
/// read or wrote: a buffer whatever the offset, and a part of the state for the running conversation's.
fn mark_waits(steps: &mut [Step]) {
    let mut seen: Vec<(Src, bool)> = Vec::new();
    for step in steps.iter_mut() {
        let mut wait = seen.len() + step.binds.len() > SEEN;
        for bind in step.binds.iter() {
            for s in seen.iter() {
                wait = wait || (s.0 == bind.src && (s.1 || step.writes(bind)));
            }
        }
        step.wait = wait;
        if wait {
            seen.clear();
        }
        for bind in step.binds.iter() {
            seen.push((bind.src, step.writes(bind)));
        }
    }
}

/// Activation rows as the scratch's `xq` (or `qx`, `qh`) holds them: whose, and their shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Quantized {
    x: Buf,
    k: usize,
    xs: usize,
    rows: usize,
}

/// What `Builder::linear` needs beyond the weight's own shape (mote's anonymous options struct). `per`: rows a
/// token, side by side in x and in out.
#[derive(Clone)]
struct Lin {
    act: Act,
    gate: Option<Buf>,
    pair: Option<Weight>,
    picks: bool,
    own_rows: bool,
    halfs: bool,
    half_out: bool,
    per: usize,
}

impl Lin {
    fn new() -> Lin {
        Lin { act: Act::None, gate: None, pair: None, picks: false, own_rows: false, halfs: false, half_out: false, per: 1 }
    }
}

fn fx(index: u8, buf: Buf) -> Bind {
    Bind { index, src: Src::Fixed(buf), off: 0 }
}

fn sc(index: u8, which: Sc) -> Bind {
    fx(index, Buf::Scratch(which))
}

fn sl(index: u8, part: Part, off: usize) -> Bind {
    Bind { index, src: Src::Slot(part), off }
}

/// A weight at argument `index`.
fn wb(index: u8, w: &Weight) -> Bind {
    Bind { index, src: Src::Fixed(w.buf), off: w.off }
}

fn mac(name: &'static str, value: usize) -> Macro {
    Macro { name, value: value as i64 }
}

fn flag(name: &'static str, value: bool) -> Macro {
    Macro { name, value: if value { 1 } else { 0 } }
}

fn s(which: Sc) -> Buf {
    Buf::Scratch(which)
}

/// The largest power of two at most `v`, which is at least 1.
fn floor_power_of_two(v: usize) -> usize {
    let mut p: usize = 1;
    while p <= v / 2 {
        p *= 2;
    }
    p
}

struct Builder<'a> {
    md: &'a Model,
    /// Rows (tokens) the program takes, and the slots of the recurrent state it leaves.
    m: usize,
    slots: usize,
    /// The control block its kernels read.
    ctl: Buf,
    /// Rows of an expert's tokens a tile of the MoE banks takes.
    tile: usize,
    /// The streams a hyper-connection reads, if not the scratch's `h`.
    h: Option<Buf>,
    /// The last block was a row family's MoE, whose output the next `streams` sums from its parts.
    moe_y: bool,
    steps: Vec<Step>,
    /// What `xq` (or `qx`, `qh`) holds as the last step left it, to be used again by a launch of the same
    /// activations.
    quant: Option<Quantized>,
    /// "blk.<layer>." while a block is being built.
    prefix: String,
}

impl<'a> Builder<'a> {
    fn add(&mut self, name: &str, launch: Launch, binds: &[Bind]) {
        self.steps.push(Step { name: String::from(name), launch, binds: binds.to_vec(), when: When::Always, rows: None, wait: false });
        self.quant = None;
    }

    /// The step just added.
    fn last(&mut self) -> &mut Step {
        let n = self.steps.len();
        &mut self.steps[n - 1]
    }

    /// A matvec of `mat` over `x`: the bind of its argument 1. Where the integer kernel runs it, that is the
    /// activations quantized, a step of their own unless the last matvec's are those (`mat` is marked for them).
    fn activations(&mut self, mat: &mut Mat, x: Buf) -> Result<Bind, Error> {
        if !Kernels::dp4a(*mat) {
            return Ok(fx(1, x));
        }
        let want = Quantized { x, k: mat.k, xs: if mat.xs == 0 { mat.k } else { mat.xs }, rows: Kernels::quant_rows(*mat) };
        if self.quant != Some(want) {
            let launch = self.md.ker.quant_x(want.k, want.xs, want.rows, false)?;
            self.add("quant_x", launch, &[fx(0, x), sc(1, Sc::Xq)]);
            self.quant = Some(want);
        }
        mat.quantized = true;
        Ok(sc(1, Sc::Xq))
    }

    /// A kernel that is not a matvec: `groups` blocks of `group` threads, a 0 in `groups` standing for one per row.
    fn kernel(&mut self, file: &'static str, macros: &[Macro], groups: [usize; 3], group: [usize; 3], binds: &[Bind]) -> Result<(), Error> {
        let p = self.md.ker.get(file, macros)?;
        assert!(group[0] * group[1] * group[2] <= p.max_threads(), "{}: a block of {:?} threads is more than it takes", file, group);
        let mut axis: Option<usize> = None;
        for i in 0..3 {
            if axis.is_none() && groups[i] == 0 {
                axis = Some(i);
            }
        }
        let mut g = groups;
        if let Some(a) = axis {
            g[a] = self.m;
        }
        self.add(file, Launch { pipeline: p, groups: g, group }, binds);
        if let Some(a) = axis {
            self.last().rows = Some(RowScale { axis: a, per: 1, mul: 1, plus: 0 });
        }
        Ok(())
    }

    /// The block's tensor `leaf`.
    fn w(&self, leaf: &str) -> Result<Weight, Error> {
        self.md.weight(&format!("{}{}", self.prefix, leaf))
    }

    /// The block's f32 parameter `leaf` at argument `index`.
    fn param(&self, index: u8, leaf: &str) -> Result<Bind, Error> {
        let name = format!("{}{}", self.prefix, leaf);
        match self.md.param_at.get(&name.clone().into_bytes()) {
            Some(&at) => Ok(Bind { index, src: Src::Fixed(Buf::Params), off: at }),
            None => {
                eprintln!("missing tensor {}", name);
                Err(Error::MissingTensor)
            }
        }
    }

    /// out = act(x wt^T): `o` carries what the kernel needs beyond the weight's own shape.
    fn linear(&mut self, wt: &Weight, x: Buf, out: Buf, o: Lin) -> Result<(), Error> {
        // The model is borrowed through a copy of the reference, so that `self` stays free to change.
        let md = self.md;
        let hp = &md.hp;
        if self.m > MAX_ROWS && !o.picks {
            return self.gemm(wt, x, &o, out);
        }
        let n = if o.picks { wt.rows / hp.experts } else { wt.rows };
        // A matvec takes a token's rows one at a time: `MAX_ROWS` is all it has.
        for i in 1..o.per {
            let mat = Mat { m: self.m, xs: o.per * wt.k, os: o.per * n, ..Mat::new(wt.ty, wt.k, n) };
            let launch = self.md.ker.matvec(mat)?;
            self.add(&wt.leaf, launch, &[
                wb(0, wt),
                Bind { index: 1, src: Src::Fixed(x), off: i * wt.k * 4 },
                Bind { index: 2, src: Src::Fixed(out), off: i * n * 4 },
            ]);
        }
        let mut mat = Mat {
            m: self.m,
            xs: if o.per > 1 { o.per * wt.k } else { 0 },
            os: if o.per > 1 { o.per * n } else { 0 },
            act: o.act,
            hc: hp.hc,
            low: hp.low,
            picks: if o.picks { hp.picks } else { 0 },
            experts: if o.picks { hp.experts } else { 0 },
            own_rows: o.own_rows,
            pair: o.pair.is_some(),
            ..Mat::new(wt.ty, wt.k, n)
        };
        let x_bind = self.activations(&mut mat, x)?;
        let quantized = self.quant;
        let launch = self.md.ker.matvec(mat)?;
        let mut binds = vec![wb(0, wt), x_bind, fx(2, out)];
        if let Some(g) = o.gate {
            binds.push(fx(3, g));
        } else if let Some(up) = &o.pair {
            binds.push(wb(3, up));
        }
        if o.picks {
            binds.push(sc(4, Sc::Pick));
        }
        self.add(&wt.leaf, launch, &binds);
        self.quant = quantized;
        Ok(())
    }

    /// out = silu(x gate^T) * (x up^T), a SwiGLU's first half: one kernel over a few rows where the two weights are
    /// of one type, else two with the gate rows in `mid`.
    fn swiglu(&mut self, gate: &Weight, up: &Weight, x: Buf, mid: Buf, out: Buf, picks: bool) -> Result<(), Error> {
        if self.m <= MAX_ROWS && gate.ty == up.ty {
            return self.linear(gate, x, out, Lin { pair: Some(up.clone()), picks, ..Lin::new() });
        }
        self.linear(gate, x, mid, Lin { picks, ..Lin::new() })?;
        self.linear(up, x, out, Lin { act: Act::Swiglu, gate: Some(mid), picks, ..Lin::new() })
    }

    /// `linear` over a chunk. In integers where the weight's type has the dot product: the rows quantized (once for
    /// the gemms that read the same), the weight as it is. Else the weight decoded to halfs once, then the matrix
    /// units over the rows as halfs, which `x` holds if `o.halfs`; `out` gets halfs if `o.half_out`. (mote's short
    /// chunk `qgemm` and the split-K GEMM are Metal's: see lib.rs.)
    fn gemm(&mut self, wt: &Weight, x: Buf, o: &Lin, out: Buf) -> Result<(), Error> {
        let md = self.md;
        let hp = &md.hp;
        if Kernels::int_mma(wt.ty) && wt.k % kernels::INT_K == 0 {
            let half_in = o.halfs || x == s(Sc::X) || x == s(Sc::Hn);
            let src = if o.halfs {
                x
            } else if x == s(Sc::X) {
                s(Sc::Xh)
            } else if x == s(Sc::Hn) {
                s(Sc::Hn)
            } else {
                x
            };
            self.quantize(src, s(Sc::Qx), wt.k, o.per, half_in)?;
            let quantized = self.quant;
            let mut binds = vec![sc(0, Sc::Qx), wb(1, wt), fx(2, out)];
            if let Some(g) = o.gate {
                binds.push(fx(3, g));
            }
            binds.push(fx(4, self.ctl));
            let launch = self.md.ker.gemm_int(wt.ty, wt.k, wt.rows, o.act, hp.hc, hp.low, o.half_out, o.per)?;
            self.add(&wt.leaf, launch, &binds);
            self.last().rows = Some(RowScale { axis: 1, per: kernels::GEMM_INT_ROWS, mul: o.per, plus: 0 });
            self.quant = quantized;
            return Ok(());
        }
        let launch = self.md.ker.dequant_half(wt.ty, wt.k * wt.rows)?;
        self.add("dequant", launch, &[wb(0, wt), sc(1, Sc::Wh)]);
        // x and the normed streams come as halfs from the kernels that made them.
        let a = if o.halfs {
            x
        } else if x == s(Sc::X) {
            s(Sc::Xh)
        } else if x == s(Sc::Hn) {
            s(Sc::Hn)
        } else {
            s(Sc::Ah)
        };
        if !o.halfs && a == s(Sc::Ah) {
            let ctl = self.ctl;
            self.kernel("to_half", &[mac("K", wt.k), mac("XS", wt.k)], [(wt.k / 4 + 63) / 64, 0, 1], [64, 1, 1], &[fx(0, x), fx(1, a), fx(2, ctl)])?;
        }
        let mut binds = vec![fx(0, a), sc(1, Sc::Wh), fx(2, out)];
        if let Some(g) = o.gate {
            binds.push(fx(3, g));
        }
        binds.push(fx(4, self.ctl));
        let launch = self.md.ker.gemm(wt.k, wt.rows, o.act, hp.hc, hp.low, o.half_out, o.per)?;
        self.add(&wt.leaf, launch, &binds);
        self.last().rows = Some(RowScale { axis: 1, per: kernels::GEMM_ROWS, mul: o.per, plus: 0 });
        Ok(())
    }

    /// A hyper-connection's read, x = the streams mixed down to one: after `add`ing the previous block's output y
    /// into them by its injection weights. The low-rank projection also yields this read's injection weights.
    fn hc_read(&mut self, norm: &str, down: &str, up: &str, add_y: bool) -> Result<(), Error> {
        let nw = self.param(3, norm)?;
        self.streams(add_y, Some(nw))?;
        let dn = self.w(down)?;
        self.linear(&dn, s(Sc::Hn), s(Sc::Low), Lin { act: Act::Hc, ..Lin::new() })?;
        let u = self.w(up)?;
        let (dim, hc, low) = (self.md.hp.dim, self.md.hp.hc, self.md.hp.low);
        let ctl = self.ctl;
        if self.m > MAX_ROWS {
            let launch = self.md.ker.dequant_half(u.ty, u.k * u.rows)?;
            self.add("dequant", launch, &[wb(0, &u), sc(1, Sc::Wh)]);
            self.kernel("to_half", &[mac("K", low), mac("XS", dn.rows)], [(low / 4 + 63) / 64, 0, 1], [64, 1, 1], &[sc(0, Sc::Low), sc(1, Sc::Ah), fx(2, ctl)])?;
            let run = self.md.ker.run();
            self.kernel("hc_tile", &[mac("DIM", dim), mac("HC", hc), mac("LOW", low), run], [dim / 64, 0, 1], [128, 1, 1], &[
                sc(0, Sc::Ah),
                sc(1, Sc::Wh),
                sc(2, Sc::Hn),
                sc(3, Sc::X),
                sc(4, Sc::Xh),
                fx(5, ctl),
            ])?;
            if let Some(r) = &mut self.last().rows {
                r.per = 64;
            }
            return Ok(());
        }
        let launch = self.md.ker.hc_mix(u.ty, low, dim, hc, self.m, dn.rows)?;
        self.add("hc_mix", launch, &[wb(0, &u), sc(1, Sc::Low), sc(2, Sc::Hn), sc(3, Sc::X)]);
        Ok(())
    }

    /// kernels/cuda/hc.cu: h += y by the injection weights, and / or hn = h normed.
    fn streams(&mut self, add_y: bool, norm: Option<Bind>) -> Result<(), Error> {
        let (dim, hc, low, picks) = (self.md.hp.dim, self.md.hp.hc, self.md.hp.low, self.md.hp.picks);
        let moe_y = self.moe_y;
        assert!(add_y || !moe_y);
        self.moe_y = false;
        let mut binds = vec![fx(0, self.h.unwrap_or(s(Sc::H)))];
        if add_y {
            binds.push(sc(1, if moe_y { Sc::ExOut } else { Sc::Y }));
            binds.push(sc(2, Sc::Low));
        }
        if moe_y {
            binds.push(sc(5, Sc::ShOut));
            binds.push(sc(6, Sc::SharedGate));
        }
        let normed = norm.is_some();
        if let Some(nw) = norm {
            binds.push(nw);
            binds.push(sc(4, Sc::Hn));
        }
        let threads = if self.m > MAX_ROWS { 128 } else if WIDE < dim / 4 { WIDE } else { dim / 4 };
        let half = self.m > MAX_ROWS;
        self.kernel(
            "hc",
            &[
                mac("DIM", dim),
                mac("HC", hc),
                flag("ADD", add_y),
                flag("NORM", normed),
                mac("XS", low + hc),
                mac("LOW", low),
                flag("HALF", half),
                mac("THREADS", threads),
                flag("MOE", moe_y),
                mac("PICKS", picks),
            ],
            [hc, 0, 1],
            [threads, 1, 1],
            &binds,
        )
    }

    fn gdn(&mut self, index: usize) -> Result<(), Error> {
        let md = self.md;
        let hp = &md.hp;
        let ctl = self.ctl;
        let state = index * hp.gdn_bytes();
        let conv_state = state + 4 * hp.nv * hp.dk * hp.dk;
        let ch = (2 * hp.nk + hp.nv) * hp.dk;
        let qkvz = self.w("attn_qkv_gate.weight")?;
        let slot = [mac("SLOTS", self.slots), mac("SLOT", hp.gdn_state() / 4)];
        // The row family's conv is its projection's last step, a launch less, where a matvec instance holds every
        // token of a row: every GPU CUDA runs on.
        let conv_in_matvec = self.m <= MAX_ROWS && md.dev.dynamic_caching();
        if conv_in_matvec {
            let mut mat = Mat {
                m: self.m,
                act: Act::Conv,
                conv: Some(Conv { ch, taps: hp.taps, slots: self.slots, slot: hp.gdn_state() / 4 }),
                ..Mat::new(qkvz.ty, qkvz.k, qkvz.rows)
            };
            let x_bind = self.activations(&mut mat, s(Sc::X))?;
            let quantized = self.quant;
            let launch = md.ker.matvec(mat)?;
            let conv_w = self.param(3, "ssm_conv1d.weight")?;
            self.add(&qkvz.leaf, launch, &[wb(0, &qkvz), x_bind, sc(2, Sc::Qkvz), conv_w, sl(4, Part::Gdn, conv_state), fx(5, ctl)]);
            self.quant = quantized;
        } else {
            self.linear(&qkvz, s(Sc::X), s(Sc::Qkvz), Lin { half_out: true, ..Lin::new() })?;
        }
        let ba = self.w("ssm_beta_alpha.weight")?;
        self.linear(&ba, s(Sc::X), s(Sc::Ba), Lin::new())?;
        if self.m > MAX_ROWS {
            // Rows in parallel up to the recurrence, which takes them `GDN_BLOCK` at a time.
            let macros = [mac("NK", hp.nk), mac("NV", hp.nv), mac("DK", hp.dk), mac("CH", ch), mac("TAPS", hp.taps), mac("XS", qkvz.rows)];
            let binds = [
                sc(0, Sc::Qkvz),
                self.param(1, "ssm_conv1d.weight")?,
                sl(2, Part::Gdn, conv_state),
                sc(3, Sc::Ba),
                self.param(4, "ssm_a")?,
                self.param(5, "ssm_dt.bias")?,
                sc(6, Sc::Gin),
                sc(7, Sc::Gb),
                fx(8, ctl),
            ];
            self.kernel("gdn_prep", &macros, [2 * hp.nk + hp.nv, 0, 1], [hp.dk, 1, 1], &binds)?;
            self.kernel("gdn_keep", &macros, [(ch + 63) / 64, 1, 1], [64, 1, 1], &[
                sc(0, Sc::Qkvz),
                sl(1, Part::Gdn, conv_state),
                fx(2, ctl),
                Bind { index: 3, src: Src::Fixed(s(Sc::KeptGdn)), off: conv_state },
            ])?;
            let mut scan = macros.to_vec();
            scan.push(md.ker.run());
            self.kernel("gdn_scan", &scan, [hp.dk / 32, hp.nv, 1], [256, 1, 1], &[
                sc(0, Sc::Gin),
                sc(1, Sc::Gb),
                sl(2, Part::Gdn, state),
                sc(3, Sc::GdnOut),
                fx(4, ctl),
                Bind { index: 5, src: Src::Fixed(s(Sc::KeptGdn)), off: state },
            ])?;
            let norm = self.param(2, "ssm_norm.weight")?;
            self.kernel("gdn_gate", &macros, [hp.nv, 0, 1], [hp.dk, 1, 1], &[sc(0, Sc::GdnOut), sc(1, Sc::Qkvz), norm, fx(3, ctl), sc(4, Sc::Ah)])?;
            let out = self.w("ssm_out.weight")?;
            return self.linear(&out, s(Sc::Ah), s(Sc::Y), Lin { halfs: true, ..Lin::new() });
        }
        if !conv_in_matvec {
            let mut macros = vec![mac("CH", ch), mac("TAPS", hp.taps), mac("XS", qkvz.rows)];
            macros.extend_from_slice(&slot);
            let conv_w = self.param(1, "ssm_conv1d.weight")?;
            self.kernel("gdn_conv", &macros, [(ch + 63) / 64, 1, 1], [64, 1, 1], &[sc(0, Sc::Qkvz), conv_w, sl(2, Part::Gdn, conv_state), fx(3, ctl)])?;
        }
        let gdn_lanes = if 4 < WIDE / hp.dk { 4 } else { WIDE / hp.dk };
        let mut macros = vec![mac("NK", hp.nk), mac("NV", hp.nv), mac("DK", hp.dk), mac("XS", qkvz.rows), mac("LANES", gdn_lanes)];
        macros.extend_from_slice(&slot);
        let binds = [
            sc(0, Sc::Qkvz),
            sc(1, Sc::Ba),
            self.param(2, "ssm_a")?,
            self.param(3, "ssm_dt.bias")?,
            self.param(4, "ssm_norm.weight")?,
            sl(5, Part::Gdn, state),
            sc(6, Sc::GdnOut),
            fx(7, ctl),
        ];
        self.kernel("gdn_step", &macros, [hp.nv, 1, 1], [hp.dk * gdn_lanes, 1, 1], &binds)?;
        let out = self.w("ssm_out.weight")?;
        self.linear(&out, s(Sc::GdnOut), s(Sc::Y), Lin::new())
    }

    /// `keys`: only what the layer's history gets of these rows, nothing querying it yet.
    fn attention(&mut self, index: usize, keys: bool) -> Result<(), Error> {
        let md = self.md;
        let hp = &md.hp;
        let ctl = self.ctl;
        let chunk = self.m > MAX_ROWS;
        // This layer's part of a token's (or block's) row in the histories, in bytes.
        let cache = index * hp.kv * hp.hd * 2;
        let idx = index * hp.idx_dim * 2;
        let macros = [
            mac("HEADS", hp.heads),
            mac("KV", hp.kv),
            mac("HD", hp.hd),
            mac("ROPE", hp.rope),
            mac("KVS", hp.kv_stride()),
            mac("BUDGET", hp.budget),
            mac("RATIO", hp.compress),
            flag("HALF", chunk),
            flag("KEYS", keys),
        ];
        let qsa = [
            mac("IH", hp.idx_heads),
            mac("ID", hp.idx_dim),
            mac("ROPE", hp.rope),
            mac("IKS", hp.idx_stride()),
            mac("SCAP", md.ctx / hp.compress),
            mac("BUDGET", hp.budget),
            mac("RATIO", hp.compress),
            flag("KEYS", keys),
        ];
        // QSA: every token's indexer key joins the history; past the budget, each row picks the blocks it attends.
        // The projections first, then their norms and rope, so that each of the two runs side by side.
        let ik = self.w("indexer.k_proj.weight")?;
        self.linear(&ik, s(Sc::X), s(Sc::Ik), Lin::new())?;
        if !keys {
            let from = self.steps.len();
            let iq = self.w("indexer.q_proj.weight")?;
            self.linear(&iq, s(Sc::X), s(Sc::Iq), Lin::new())?;
            for step in self.steps[from..].iter_mut() {
                step.when = When::Sparse;
            }
            let q = self.w("attn_q.weight")?;
            self.linear(&q, s(Sc::X), s(Sc::Qg), Lin::new())?;
        }
        let k = self.w("attn_k.weight")?;
        self.linear(&k, s(Sc::X), s(Sc::KRaw), Lin::new())?;
        let v = self.w("attn_v.weight")?;
        self.linear(&v, s(Sc::X), s(Sc::VRaw), Lin::new())?;
        let prep = [
            sc(0, Sc::Iq),
            sc(1, Sc::Ik),
            self.param(2, "indexer.q_norm.weight")?,
            self.param(3, "indexer.k_norm.weight")?,
            sc(4, Sc::IdxQ),
            sl(5, Part::IdxK, idx),
            sl(6, Part::IdxB, idx),
            fx(7, ctl),
        ];
        self.kernel("qsa_prep", &qsa, [if keys { 1 } else { hp.idx_heads + 1 }, 0, 1], [hp.idx_dim, 1, 1], &prep)?;
        let prep = [
            sc(0, Sc::Qg),
            sc(1, Sc::KRaw),
            sc(2, Sc::VRaw),
            self.param(3, "attn_q_norm.weight")?,
            self.param(4, "attn_k_norm.weight")?,
            sc(5, if chunk { Sc::Ah } else { Sc::Q }),
            sl(6, Part::KvK, cache),
            sl(7, Part::KvV, cache),
            fx(8, ctl),
        ];
        self.kernel("attn_prep", &macros, [if keys { 2 * hp.kv } else { hp.heads + 2 * hp.kv }, 0, 1], [hp.hd, 1, 1], &prep)?;
        if keys {
            return Ok(());
        }
        let mut score = qsa.to_vec();
        score.push(mac("SGS", QSA_SCORE_SGS));
        score.push(mac("BPS", QSA_SCORE_BLOCKS));
        self.kernel("qsa_score", &score, [1, 0, 1], [32, QSA_SCORE_SGS, 1], &[sc(0, Sc::IdxQ), sl(1, Part::IdxB, idx), sc(2, Sc::Scores), fx(3, ctl)])?;
        self.last().when = When::PerBlock;
        self.kernel("qsa_select", &qsa, [0, 1, 1], [256, 1, 1], &[sc(0, Sc::Scores), sc(1, Sc::Sel), fx(2, ctl)])?;
        self.last().when = When::Sparse;
        let out = self.w("attn_output.weight")?;
        if chunk {
            // Scores, softmax and output in one pass: queries in and output out as halfs. (mote's `attn_tile` is
            // Metal's.)
            let binds = [
                sc(0, Sc::Ah),
                sl(1, Part::KvK, cache),
                sl(2, Part::KvV, cache),
                sc(3, Sc::Qg),
                sc(4, Sc::AttnOut),
                fx(5, ctl),
                sc(6, Sc::Sel),
            ];
            if hp.heads / hp.kv == 8 && hp.compress == 4 && hp.hd % 64 == 0 {
                self.kernel("attn_mma", &macros, [0, hp.kv, 1], [32, 1, 1], &binds)?;
            } else {
                self.kernel("attn_walk", &macros, [0, hp.kv, 1], [32, 2, 1], &binds)?;
            }
            return self.linear(&out, s(Sc::AttnOut), s(Sc::Y), Lin { halfs: true, ..Lin::new() });
        }
        // A KV head's keys are read once for all its query heads, a warp of a block each; `splits` blocks a (KV
        // head, row) share its keys, and a combine merges their partial softmaxes.
        let by_cores = floor_power_of_two(if md.cores / hp.kv > 1 { md.cores / hp.kv } else { 1 });
        let splits = if by_cores < 2 { 2 } else if by_cores > ATTN_SPLITS_MAX { ATTN_SPLITS_MAX } else { by_cores };
        let mut part = macros.to_vec();
        part.push(mac("SPLITS", splits));
        self.kernel("attn_decode", &part, [hp.kv, 0, splits], [32, hp.heads / hp.kv, 1], &[
            sc(0, Sc::Q),
            sl(1, Part::KvK, cache),
            sl(2, Part::KvV, cache),
            sc(3, Sc::AttnPart),
            fx(4, ctl),
            sc(5, Sc::Sel),
        ])?;
        self.kernel("attn_combine", &part, [hp.heads, 0, 1], [hp.hd / 4, 1, 1], &[sc(0, Sc::AttnPart), sc(1, Sc::Qg), sc(2, Sc::AttnOut), fx(3, ctl)])?;
        self.linear(&out, s(Sc::AttnOut), s(Sc::Y), Lin::new())
    }

    fn moe(&mut self) -> Result<(), Error> {
        let md = self.md;
        let hp = &md.hp;
        let ctl = self.ctl;
        let router = self.w("ffn_gate_inp.weight")?;
        self.linear(&router, s(Sc::X), s(Sc::Route), Lin::new())?;
        // The shared expert's gate/up right beside the router projection (both read x into disjoint scratch), so
        // moe_route and ffn_down_shexp also overlap behind a single barrier.
        let (gs, us) = (self.w("ffn_gate_shexp.weight")?, self.w("ffn_up_shexp.weight")?);
        self.swiglu(&gs, &us, s(Sc::X), s(Sc::ShGate), s(Sc::ShHidden), false)?;
        let parts = if hp.experts == 256 && hp.picks <= 8 { 1 } else { WIDE / hp.experts };
        let shared = self.param(3, "ffn_gate_inp_shexp.weight")?;
        self.kernel(
            "moe_route",
            &[mac("N", hp.experts), mac("PICKS", hp.picks), mac("DIM", hp.dim), mac("PARTS", parts)],
            [0, 1, 1],
            [hp.experts * parts, 1, 1],
            &[sc(0, Sc::Route), sc(1, Sc::Pick), sc(2, Sc::X), shared, sc(4, Sc::SharedGate)],
        )?;
        let ds = self.w("ffn_down_shexp.weight")?;
        self.linear(&ds, s(Sc::ShHidden), s(Sc::ShOut), Lin::new())?;
        let gate = self.w("ffn_gate_exps.weight")?;
        let up = self.w("ffn_up_exps.weight")?;
        let down = self.w("ffn_down_exps.weight")?;
        if self.m > MAX_ROWS {
            // The pairs sorted by expert: a bank's weights are then decoded once per tile of an expert's rows.
            let tile = self.tile;
            self.kernel("moe_sort", &[mac("EXPERTS", hp.experts), mac("PICKS", hp.picks), mac("TR", tile)], [1, 1, 1], [WIDE, 1, 1], &[
                sc(0, Sc::Pick),
                sc(1, Sc::Order),
                sc(2, Sc::Runs),
                fx(3, ctl),
            ])?;
            if gate.ty == up.ty && Kernels::int_mma(gate.ty) && Kernels::int_mma(down.ty) {
                // In integers: the tokens' rows once, and the hidden rows, quantized, the banks read as they are.
                self.quantize(s(Sc::Xh), s(Sc::Qx), hp.dim, 1, true)?;
                self.gather(&gate, Some(&up), s(Sc::Qx), s(Sc::ExHidden), Act::Swiglu, None, hp.picks)?;
                self.quantize(s(Sc::ExHidden), s(Sc::Qh), hp.ffn, hp.picks, true)?;
                self.gather(&down, None, s(Sc::Qh), s(Sc::ExOut), Act::Weigh, None, 0)?;
            } else {
                self.kernel("moe_rows", &[mac("DIM", hp.dim), mac("PICKS", hp.picks)], [(hp.dim / 8 + 63) / 64, 0, 1], [64, 1, 1], &[
                    sc(0, Sc::Xh),
                    sc(1, Sc::Order),
                    sc(2, Sc::Xg),
                    fx(3, ctl),
                ])?;
                let picks = hp.picks;
                if let Some(r) = &mut self.last().rows {
                    r.mul = picks;
                }
                if gate.ty == up.ty {
                    self.gather(&gate, Some(&up), s(Sc::Xg), s(Sc::ExHidden), Act::Swiglu, None, 0)?;
                } else {
                    self.gather(&gate, None, s(Sc::Xg), s(Sc::ExGate), Act::None, None, 0)?;
                    self.gather(&up, None, s(Sc::Xg), s(Sc::ExHidden), Act::Swiglu, Some(s(Sc::ExGate)), 0)?;
                }
                self.gather(&down, None, s(Sc::ExHidden), s(Sc::ExOut), Act::Weigh, None, 0)?;
            }
        } else {
            self.swiglu(&gate, &up, s(Sc::X), s(Sc::ExGate), s(Sc::ExHidden), true)?;
            self.linear(&down, s(Sc::ExHidden), s(Sc::ExOut), Lin { picks: true, own_rows: true, act: Act::Weigh, ..Lin::new() })?;
        }
        // The row family's sum is the next `streams`'s, as it adds it into the streams: a launch less.
        if self.m <= MAX_ROWS {
            self.moe_y = true;
            return Ok(());
        }
        self.kernel("moe_sum", &[mac("DIM", hp.dim), mac("PICKS", hp.picks)], [(hp.dim / 4 + 63) / 64, 0, 1], [64, 1, 1], &[
            sc(0, Sc::ExOut),
            sc(1, Sc::ShOut),
            sc(2, Sc::SharedGate),
            sc(3, Sc::Y),
        ])
    }

    /// A chunk's `per_token` rows of `k` halfs (or, not `half_in`, floats) a token, from `x`, as `quant_x`'s records
    /// in `out`: not again where the last launch left those of the same.
    fn quantize(&mut self, x: Buf, out: Buf, k: usize, per_token: usize, half_in: bool) -> Result<(), Error> {
        let want = Quantized { x, k, xs: if half_in { 1 } else { 0 }, rows: per_token };
        if self.quant == Some(want) {
            return Ok(());
        }
        // qx holds `sizes::qx_row` values a token: a program that would quantize more there is refused as it is built.
        if out == s(Sc::Qx) && per_token * (k / 32) > crate::sizes::qx_row(&self.md.hp) / 32 {
            eprintln!("{}: {} rows of {} values a token, past qx's {}", self.prefix, per_token, k, crate::sizes::qx_row(&self.md.hp));
            return Err(Error::UnsupportedModel);
        }
        let launch = self.md.ker.quant_x(k, k, self.m * per_token, half_in)?;
        self.add("quant_x", launch, &[fx(0, x), fx(1, out)]);
        self.last().rows = Some(RowScale { axis: 0, per: 16, mul: per_token * (k / 32), plus: 0 });
        self.quant = Some(want);
        Ok(())
    }

    /// An MoE bank over a chunk's sorted pairs (kernels/cuda/moe_gather.cu, moe_mma.cu): `Swiglu` leaves the hidden
    /// rows as halfs, already times their routing weights, from the gate rows or, with a gate bank, from it and its
    /// `up` bank at once; `Weigh` puts each pair's output at its own row.
    fn gather(&mut self, wt: &Weight, up: Option<&Weight>, x: Buf, out: Buf, act: Act, gate: Option<Buf>, xt: usize) -> Result<(), Error> {
        let (experts, picks) = (self.md.hp.experts, self.md.hp.picks);
        let mut binds = vec![fx(0, x), wb(1, wt), fx(2, out)];
        if let Some(u) = up {
            binds.push(wb(3, u));
        } else if let Some(g) = gate {
            binds.push(fx(3, g));
        }
        binds.push(sc(4, Sc::Pick));
        binds.push(sc(5, Sc::Order));
        binds.push(sc(6, Sc::Runs));
        let launch = self.md.ker.moe_gather(wt.ty, wt.k, wt.rows / experts, experts, picks, act, up.is_some(), self.tile, xt)?;
        self.add(&wt.leaf, launch, &binds);
        // An expert's last tile may be short: at most one more tile an expert than the pairs fill.
        let tile = self.tile;
        self.last().rows = Some(RowScale { axis: 1, mul: picks, per: tile, plus: experts });
        Ok(())
    }

    /// The n-gram embedding into the streams, from the rows `stage_ngrams` read.
    fn ple(&mut self) -> Result<(), Error> {
        let md = self.md;
        let hp = &md.hp;
        let ctl = self.ctl;
        let width = hp.ple_heads * hp.ple_row;
        let macros = [mac("DIM", hp.dim), mac("HC", hp.hc), mac("TAPS", hp.ple_taps), mac("DIL", hp.ngram)];
        let mut keep = macros.to_vec();
        keep.push(mac("SLOTS", self.slots));
        self.rows(md.table_ty, width, 1, false, sc(0, Sc::Ngrams), s(Sc::Emb))?;
        let key = self.w("ple_key.weight")?;
        self.linear(&key, s(Sc::Emb), s(Sc::PleKey), Lin::new())?;
        let value = self.w("ple_value.weight")?;
        self.linear(&value, s(Sc::Emb), s(Sc::PleValue), Lin::new())?;
        let gate = [
            sc(0, Sc::PleKey),
            sc(1, Sc::PleValue),
            sc(2, Sc::H),
            self.param(3, "ple_norm_key.weight")?,
            self.param(4, "ple_norm_query.weight")?,
            self.param(5, "ple_norm_conv.weight")?,
            sc(6, Sc::Gv),
            sc(7, Sc::Gn),
            fx(8, ctl),
        ];
        self.kernel("ple_gate", &macros, [hp.hc, 0, 1], [WIDE, 1, 1], &gate)?;
        let conv = [sc(0, Sc::H), sc(1, Sc::Gv), sc(2, Sc::Gn), sl(3, Part::Hist, 0), self.param(4, "ple_conv1d.weight")?, fx(5, ctl)];
        // ple_conv reads slot `cur` of the history, at most SLOTS - 1: for its footprint (kernels/src/footprint.rs).
        self.kernel("ple_conv", &keep, [(hp.hc * hp.dim + 63) / 64, 0, 1], [64, 1, 1], &conv)?;
        self.kernel("ple_keep", &keep, [(hp.hc * hp.dim + 63) / 64, 1, 1], [64, 1, 1], &[sc(0, Sc::Gn), sl(1, Part::Hist, 0), fx(2, ctl), sc(3, Sc::KeptHist)])
    }

    /// The streams read out through a hyper-connection into logits, and their statistics for `top`.
    fn readout(&mut self, norm: &str, down: &str, up: &str, add_y: bool) -> Result<(), Error> {
        let vocab = self.md.hp.vocab;
        self.hc_read(norm, down, up, add_y)?;
        // The output head, or the token embedding where the pack ties them.
        let head = if self.md.file.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let out = self.md.weight(head)?;
        self.linear(&out, s(Sc::X), s(Sc::Logits), Lin::new())?;
        self.kernel("logit_stats", &[mac("VOCAB", vocab), mac("CHUNK", CHUNK)], [((vocab + CHUNK - 1) / CHUNK + 1) / 2, 0, 1], [64, 1, 1], &[
            sc(0, Sc::Logits),
            sc(1, Sc::Stats),
        ])
    }

    /// The MTP head (its block is the prefix, its control block the builder's). A row is the token at a position
    /// with the streams the token before it left: h = nextn.eh_proj [embedding | streams], both normed
    /// (kernels/cuda/mtp_in.cu), then the block. Behind a forward of the trunk (not `drafting`) the rows are that
    /// forward's tokens and only the block's history takes them: the streams of the token before a forward's first
    /// are in the state, where the last token's then go. A draft is one row and runs the whole block to logits, off
    /// the streams at `before`.
    /// `before_slots`: the slots of `before` that the control block's `cur` may name (a chain's `before` is `H`, read
    /// at slot 0).
    fn head(&mut self, drafting: bool, before: Bind, before_slots: usize) -> Result<(), Error> {
        let md = self.md;
        let hp = &md.hp;
        let ctl = self.ctl;
        // Where a slot of the state keeps the last token's streams.
        let tail = hp.reach() * hp.hc * hp.dim * 4;
        let slot = mac("SLOT", hp.hist_bytes() / 4);
        // The embeddings go where a block's output does: none is waiting there.
        let embd_at = md.chunk_rows * kernels::row_bytes(md.embd_ty, hp.dim);
        self.rows(md.embd_ty, hp.dim, 1, true, Bind { index: 0, src: Src::Fixed(s(Sc::EmbdRows)), off: embd_at }, s(Sc::Y))?;
        let mtp_in = [
            sc(0, Sc::Y),
            sc(1, Sc::H),
            before,
            self.param(3, "nextn.enorm.weight")?,
            self.param(4, "nextn.hnorm.weight")?,
            sc(5, Sc::Eh),
            fx(6, if drafting { ctl } else { Buf::Ctl }),
        ];
        self.kernel(
            "mtp_in",
            &[mac("DIM", hp.dim), mac("HC", hp.hc), flag("HALF", self.m > MAX_ROWS), flag("DRAFT", drafting), slot, mac("SLOTS", before_slots)],
            [1, 0, 1],
            [WIDE, 1, 1],
            &mtp_in,
        )?;
        if !drafting {
            self.kernel("mtp_keep", &[mac("DIM", hp.dim), mac("HC", hp.hc), mac("SLOTS", self.slots), slot], [(hp.hc * hp.dim + 63) / 64, 1, 1], [64, 1, 1], &[
                sc(0, Sc::H),
                sl(1, Part::Hist, tail),
                fx(2, Buf::Ctl),
                Bind { index: 3, src: Src::Fixed(s(Sc::KeptHist)), off: tail },
            ])?;
        }
        let eh = self.w("nextn.eh_proj.weight")?;
        self.linear(&eh, s(Sc::Eh), s(Sc::H), Lin { halfs: true, per: hp.hc, ..Lin::new() })?;
        self.hc_read("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", false)?;
        self.attention(hp.layers / hp.interval, !drafting)?;
        if !drafting {
            return Ok(());
        }
        self.hc_read("hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", true)?;
        self.moe()?;
        self.readout("nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight", true)
    }

    /// kernels/cuda/rows.cu: rows of `k` weights as f32, `copies` times side by side. `ids`: the rows are the control
    /// block's ids', none for an image's token.
    fn rows(&mut self, ty: GgmlType, k: usize, copies: usize, ids: bool, src: Bind, out: Buf) -> Result<(), Error> {
        let unit = if ty.is_quantized() { ty.unit_elems() } else { 4 };
        let ctl = self.ctl;
        self.kernel("rows", &[mac("TY", ty.id() as usize), mac("K", k), mac("COPIES", copies), flag("IDS", ids)], [(k / unit + 63) / 64, 0, 1], [64, 1, 1], &[
            src,
            fx(1, out),
            fx(2, ctl),
        ])
    }
}

impl Model {
    /// Builds the forwards now rather than in the first request.
    pub fn warm(&mut self) -> Result<(), Error> {
        for i in 0..PROGRAMS {
            let p = Program::from_index(i);
            if (p == Program::Draft || p == Program::Chain) && !self.hp.mtp {
                continue;
            }
            self.build(p)?;
        }
        Ok(())
    }

    /// The launches of `which`, built (and their kernels compiled) on first use, into `programs`.
    pub(crate) fn build(&mut self, which: Program) -> Result<(), Error> {
        if self.programs[which.index()].is_some() {
            return Ok(());
        }
        let steps = self.make(which)?;
        self.programs[which.index()] = Some(steps);
        Ok(())
    }

    fn make(&self, which: Program) -> Result<Vec<Step>, Error> {
        let hp = &self.hp;
        let tile = if which == Program::ChunkSmall {
            kernels::MOE_CUDA_SMALL_TILE_ROWS
        } else if self.nax {
            kernels::MOE_TILE_ROWS
        } else {
            kernels::MOE_SIMD_TILE_ROWS
        };
        let mut b = Builder {
            md: self,
            m: which.rows(self.chunk_rows),
            slots: which.states(self.slots),
            ctl: Buf::Ctl,
            tile,
            h: None,
            moe_y: false,
            steps: Vec::new(),
            quant: None,
            prefix: String::new(),
        };
        // Where a slot of the state keeps the last token's streams.
        let last = hp.reach() * hp.hc * hp.dim * 4;
        if which == Program::Draft || which == Program::Chain {
            b.ctl = Buf::HeadCtl;
            b.prefix = format!("blk.{}.", hp.layers);
            let (before, before_slots) = if which == Program::Draft { (sl(2, Part::Hist, last), b.slots) } else { (sc(2, Sc::H), 1) };
            b.head(true, before, before_slots)?;
            let mut steps = b.steps;
            mark_waits(&mut steps);
            return Ok(steps);
        }
        b.rows(self.embd_ty, hp.dim, hp.hc, true, sc(0, Sc::EmbdRows), s(Sc::H))?;
        for layer in 0..hp.layers {
            b.prefix = format!("blk.{}.", layer);
            let mut pending = layer > 0;
            if layer == hp.ple_layer {
                if pending {
                    b.streams(true, None)?;
                }
                pending = false;
                b.ple()?;
            }
            b.hc_read("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", pending)?;
            if hp.is_attention(layer) {
                b.attention(layer / hp.interval, false)?;
            } else {
                b.gdn(layer - layer / hp.interval)?;
            }
            b.hc_read("hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", true)?;
            b.moe()?;
        }
        b.prefix = String::new();
        if !which.is_chunk() {
            b.readout("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", true)?;
        } else if hp.mtp {
            // A chunk leaves no logits: its prompt's last token is a forward of its own (//state). The MTP head reads
            // the chunk's streams, the last block's output added in where a block's output goes: none is waiting there.
            b.streams(true, None)?;
        }
        if hp.mtp {
            b.ctl = Buf::HeadCtl;
            b.prefix = format!("blk.{}.", hp.layers);
            let head_from = b.steps.len();
            let slots = b.slots;
            b.head(false, sl(2, Part::Hist, last), slots)?;
            hoist(&mut b.steps, head_from);
        }
        let mut steps = b.steps;
        mark_waits(&mut steps);
        Ok(steps)
    }
}
