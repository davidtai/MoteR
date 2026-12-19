//! The Qwen4 trunk. Weights stay in llama.cpp's layout (fused projections, tiled GatedDeltaNet value heads, folded
//! norms), copied to the card a window of a shard at a time, tensors bound by offset, blocks decoded inside the
//! kernels. A forward is data: per row count, a flat list of launches built once (`program.rs`), run on one stream
//! per step (`forward.rs`). Math: transformers' modeling_qwen4_exp.py; mote's tests/ref.py is the same in numpy.
//! Ported from mote's src/model.zig, its CUDA paths only.
//!
//! What differs from mote:
//! - mote's buffers were values that a launch's binding copied. A `cuda::Buffer` owns its memory, so a binding names
//!   its buffer (`Buf`: a scratch buffer, a window of weights, the parameters or a control block) and `run` looks it
//!   up. Two bindings of one buffer compare equal, as mote's buffer keys did.
//! - The model needs CUDA's matrix units (compute capability 8 or more) and refuses a card without them at load.
//!   mote took a `qgemm` path there whose CUDA source does not exist (PLAN.md, "Latent defects"), and its chunk
//!   kernels' `mma.sync.m16n8k16` needs sm_80 in any case. So the short-chunk `qgemm` and the Metal-only branches
//!   (split-K NAX GEMM, `attn_tile`) are left out.
//! - The weights are copied to the card by `buffer_no_copy` as in mote's CUDA build, but the extra pass that touched
//!   each page first is left out: the copy reads every page anyway.
//! - The n-gram table and token embedding are warmed by a thread of their own as in mote, through a mapping of its
//!   own: a detached thread can't borrow the model. The page cache is the one both mappings read.
//! - mote's `parallelFor` worker pool is `std::thread::scope` over chunks of the rows (PLAN.md, `os.zig`).
//! - An image's token writes its rows into the streams through a small pinned buffer and device copies: mote wrote
//!   them through `scratch.h`'s host view, which a CUDA buffer has no host copy of. No image reaches the trunk on
//!   this system in any case (//vision has no tower), so this path only keeps the API whole.
//! - Negative metadata where a count belongs is `BadMetadata`, where Zig's `@intCast` panicked.

mod debug;
mod forward;
mod program;
mod sizes;
mod zmath;
pub mod sample;

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use cuda::{Buffer, Device};
use kernels::Kernels;
use quants::GgmlType;

pub use debug::{logits, teacher_force, Line};
use program::{Program, Step, PROGRAMS};

/// Tokens one forward takes of the row family (a matvec's rows).
pub const MAX_ROWS: usize = kernels::MATVEC_MAX_ROWS;
/// Tokens the chunk family's GatedDeltaNet recurrence takes at a time (kernels/cuda/gdn_scan.cu): where it can leave
/// its state.
pub const GDN_BLOCK: usize = 64;
/// Most rows a chunk forward can take: kernels/cuda/model.cuh's MAX_ROWS, which sizes `Ctl`. A card with little
/// memory runs shorter chunks (`Model::chunk_rows`).
pub const MAX_CHUNK_ROWS: usize = 8192;
/// Shortest chunk worth running, and the step the length is rounded down by.
const MIN_CHUNK_ROWS: usize = 512;
/// Chunks up to this long run `ChunkSmall` (an MoE tile of fewer rows). mote's 256 was for Metal without matrix
/// units; every card this port runs on has them.
const SMALL_CHUNK_ROWS: usize = 256;
const NAX_SMALL_CHUNK_ROWS: usize = 768;
const CHUNK_STEP: usize = 256;
/// Bytes of scratch a chunk row takes, measured (538 KB), and the share of the GPU's working set the load aims to
/// stay under on Metal (kept for the API: a card uses all of it).
const SCRATCH_ROW_BYTES: usize = 585 << 10;
pub const WORKING_SET_SHARE: f64 = 0.8;
/// Bytes of the scratch's `xq`: the most rows of activations an integer matvec reads, quantized.
const XQ_BYTES: usize = 256 << 10;
/// The marks a conversation is given room for on a card: the two near the end of its prompt and a few periodic ones.
const CUDA_MARKS: usize = 4;
/// The context when none is asked for, at most: less where the memory left holds less (`Fit`).
pub const DEFAULT_CTX: usize = 131072;
/// Chunk rows a context chosen for the memory leaves room for, and the shortest such context.
const FIT_CHUNK_ROWS: usize = 1024;
const MIN_CTX: usize = 4096;
/// The most copies of the recurrent state a conversation holds (kernels/cuda/model.cuh `cur`): a forward of up to
/// this many rows can be cut back to any of them, which is how drafted tokens are checked. A card holds as many as
/// `Model::slots` says: the copies are tens of megabytes each, a conversation's, so a small card holds fewer.
pub const SLOTS: usize = 6;
/// The copies a card holds when its memory is small.
const FEW_SLOTS: usize = 4;
/// The most blocks sharing a KV head's keys in `attn_decode`.
const ATTN_SPLITS_MAX: usize = 64;
/// `qsa_score`: warps of a block, and QSA blocks a warp scores in turn.
const QSA_SCORE_SGS: usize = 8;
const QSA_SCORE_BLOCKS: usize = 4;
/// The memory a card needs to hold all `SLOTS`: its working set.
const SLOTS_MEMORY: u64 = 20 << 30;
const ROPE_PAIRS: usize = 32;
/// Logits per `logit_stats` chunk.
const CHUNK: usize = 512;
/// Logits `top` compares to the list's floor at once.
const SCAN_LANES: usize = 16;
/// The most n-gram hash heads a model may have.
const MAX_HEADS: usize = 64;
/// Threads of the kernels that reduce a whole vector in one block.
const WIDE: usize = 1024;
/// Launches of a forward committed on their own, first (mote: the GPU runs them while the CPU encodes the rest).
const EARLY_STEPS: usize = 32;
/// The host's page size, for the windows of weights. x86-64 Linux has 4 KiB pages.
const PAGE: usize = 4096;

/// Where a token is for rope, on the three axes its frequencies take by turns: time, height, width. A text token is
/// at one place on all three, one past everything before it; an image's tokens share a time and spread over the
/// image's grid from there.
pub type Pos = [u32; 3];

/// An image as a prompt holds it: `gh * gw` tokens of id `id`, row by row of its grid, each embedded as its row of
/// `rows` (the vision tower makes them).
pub struct Image {
    /// The high bit, which no token has, then a hash of the image's bytes: a prompt with another image in the same
    /// place is another prompt to the prefix cache.
    pub id: u32,
    pub gh: u32,
    pub gw: u32,
    pub rows: Vec<f32>,
    /// The request that last held it.
    pub used: u64,
}

pub fn is_image(id: u32) -> bool {
    id >> 31 != 0
}

/// The token `id` is to what reads token ids alone: `<|image_pad|>` for an image's.
fn plain(id: u32, image_pad: u32) -> u32 {
    if is_image(id) { image_pad } else { id }
}

/// A forward's inputs, as kernels/cuda/model.cuh's `Ctl` lays them out in a host buffer: offsets in 4-byte words.
/// `pos`, `n`, `keep`, `cur`, then the ids and the four tables of angles, `MAX_CHUNK_ROWS` rows of each.
mod layout {
    use super::{MAX_CHUNK_ROWS, ROPE_PAIRS};

    pub const POS: usize = 0;
    pub const N: usize = 1;
    pub const KEEP: usize = 2;
    pub const CUR: usize = 3;
    pub const IDS: usize = 4;
    pub const COS: usize = IDS + MAX_CHUNK_ROWS;
    pub const SIN: usize = COS + MAX_CHUNK_ROWS * ROPE_PAIRS;
    pub const BLOCK_COS: usize = SIN + MAX_CHUNK_ROWS * ROPE_PAIRS;
    pub const BLOCK_SIN: usize = BLOCK_COS + MAX_CHUNK_ROWS * ROPE_PAIRS;
    /// The whole block, in bytes.
    pub const BYTES: usize = (BLOCK_SIN + MAX_CHUNK_ROWS * ROPE_PAIRS) * 4;
}

/// The model's errors. `{:?}` gives the name of Zig's error, as mote's `@errorName` did: an error of a crate below is
/// shown by its own name, not as a wrapper.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Gguf(gguf::Error),
    Cuda(cuda::Error),
    Kernels(kernels::Error),
    Quants(quants::Error),
    UnsupportedModel,
    MissingMetadata,
    BadMetadata,
    MissingTensor,
    /// The card has no matrix units (compute capability below 8), which the chunk family's kernels need.
    UnsupportedGpu,
    ContextFull,
    UnknownImage,
    /// `logits`: the ids file can't be read, or holds something other than ids.
    BadIds,
}

impl std::fmt::Debug for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Error::Gguf(e) => write!(f, "{:?}", e),
            Error::Cuda(e) => write!(f, "{:?}", e),
            Error::Kernels(kernels::Error::Cuda(e)) => write!(f, "{:?}", e),
            Error::Kernels(e) => write!(f, "{:?}", e),
            Error::Quants(e) => write!(f, "{:?}", e),
            Error::UnsupportedModel => write!(f, "UnsupportedModel"),
            Error::MissingMetadata => write!(f, "MissingMetadata"),
            Error::BadMetadata => write!(f, "BadMetadata"),
            Error::MissingTensor => write!(f, "MissingTensor"),
            Error::UnsupportedGpu => write!(f, "UnsupportedGpu"),
            Error::ContextFull => write!(f, "ContextFull"),
            Error::UnknownImage => write!(f, "UnknownImage"),
            Error::BadIds => write!(f, "BadIds"),
        }
    }
}

impl From<gguf::Error> for Error {
    fn from(e: gguf::Error) -> Error {
        Error::Gguf(e)
    }
}

impl From<cuda::Error> for Error {
    fn from(e: cuda::Error) -> Error {
        Error::Cuda(e)
    }
}

impl From<kernels::Error> for Error {
    fn from(e: kernels::Error) -> Error {
        Error::Kernels(e)
    }
}

impl From<quants::Error> for Error {
    fn from(e: quants::Error) -> Error {
        Error::Quants(e)
    }
}

/// What else holds GPU memory once a model has loaded: the conversations its caller keeps (a `State` each) and the
/// caller's own buffers. The context, when none is asked for, and the chunk are fitted to it.
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    pub conversations: usize,
    pub extra: usize,
}

impl Default for Fit {
    fn default() -> Fit {
        Fit { conversations: 1, extra: 0 }
    }
}

pub struct Hparams {
    pub layers: usize,
    pub dim: usize,
    pub vocab: usize,
    /// Hyper-connection streams and the rank of their mixing projections.
    pub hc: usize,
    pub low: usize,
    /// GatedDeltaNet: key heads, value heads, head dim, conv taps.
    pub nk: usize,
    pub nv: usize,
    pub dk: usize,
    pub taps: usize,
    /// Attention, on every `interval`-th layer.
    pub interval: usize,
    pub heads: usize,
    pub kv: usize,
    pub hd: usize,
    pub rope: usize,
    pub theta: f64,
    /// QSA: the indexer's heads and dim, tokens it keeps, tokens per block.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub budget: usize,
    pub compress: usize,
    pub experts: usize,
    pub picks: usize,
    pub ffn: usize,
    pub shared_ffn: usize,
    /// The n-gram embedding: its layer, n, hash heads per order, a head's row width, conv taps, and the hash.
    pub ple_layer: usize,
    pub ngram: usize,
    pub ple_heads: usize,
    pub ple_row: usize,
    pub ple_taps: usize,
    pub eos: u32,
    /// The MTP head is in use: one more block (blk.<layers>, an attention's, with a history of its own), which
    /// guesses the token after the next from the trunk's streams.
    pub mtp: bool,
    /// The hash's tables, copied out of the file (PLAN.md: a struct can't borrow the file it sits beside).
    pub sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    pub mults: Vec<u64>,
}

/// `qwen4exp.<leaf>` as a count.
fn int(f: &gguf::File, leaf: &str) -> Result<usize, Error> {
    match f.get_int(&format!("qwen4exp.{}", leaf)) {
        Some(v) if v < 0 => Err(Error::BadMetadata),
        Some(v) => Ok(v as usize),
        None => Err(Error::MissingMetadata),
    }
}

fn array<'a>(f: &'a gguf::File, leaf: &str) -> Result<gguf::Array<'a>, Error> {
    match f.get_array(&format!("qwen4exp.{}", leaf)) {
        Some(a) => Ok(a),
        None => Err(Error::MissingMetadata),
    }
}

/// An array of counts, copied.
fn counts(a: &gguf::Array) -> Result<Vec<u64>, Error> {
    let mut out = Vec::new();
    for i in 0..a.len {
        let v = a.int(i);
        if v < 0 {
            return Err(Error::BadMetadata);
        }
        out.push(v as u64);
    }
    Ok(out)
}

impl Hparams {
    fn read(f: &gguf::File) -> Result<Hparams, Error> {
        let nextn = int(f, "nextn_predict_layers").unwrap_or(0);
        let vocab = match f.get_array("tokenizer.ggml.tokens") {
            Some(a) => a.len,
            None => return Err(Error::MissingMetadata),
        };
        let theta = match f.get_float("qwen4exp.rope.freq_base") {
            Some(t) => t,
            None => return Err(Error::MissingMetadata),
        };
        let ple_layer = array(f, "ple.layers")?.int(0);
        if ple_layer < 0 {
            return Err(Error::BadMetadata);
        }
        let eos = int(f, "ple.eos_token_id")?;
        if eos > u32::MAX as usize {
            return Err(Error::BadMetadata);
        }
        let hp = Hparams {
            layers: int(f, "block_count")? - nextn,
            dim: int(f, "embedding_length")?,
            vocab,
            hc: int(f, "hyper_connection.count")?,
            low: int(f, "hyper_connection.low_rank")?,
            nk: int(f, "ssm.group_count")?,
            nv: int(f, "ssm.time_step_rank")?,
            dk: int(f, "ssm.state_size")?,
            taps: int(f, "ssm.conv_kernel")?,
            interval: int(f, "full_attention_interval")?,
            heads: int(f, "attention.head_count")?,
            kv: int(f, "attention.head_count_kv")?,
            hd: int(f, "attention.key_length")?,
            rope: int(f, "rope.dimension_count")?,
            theta,
            idx_heads: int(f, "attention.indexer.head_count")?,
            idx_dim: int(f, "attention.indexer.key_length")?,
            budget: int(f, "attention.indexer.top_k")?,
            compress: compress_ratio(&array(f, "attention.compress_ratios")?)?,
            experts: int(f, "expert_count")?,
            picks: int(f, "expert_used_count")?,
            ffn: int(f, "expert_feed_forward_length")?,
            shared_ffn: int(f, "expert_shared_feed_forward_length")?,
            ple_layer: ple_layer as usize,
            ngram: int(f, "ple.ngram_size")?,
            ple_heads: (int(f, "ple.ngram_size")? - 1) * int(f, "ple.heads_per_ngram")?,
            ple_row: int(f, "embedding_length_per_layer_input")?,
            ple_taps: int(f, "ple.conv_kernel")?,
            eos: eos as u32,
            mtp: nextn == 1,
            sizes: counts(&array(f, "ple.head_vocab_sizes")?)?,
            offsets: counts(&array(f, "ple.head_offsets")?)?,
            mults: counts(&array(f, "ple.layer_multipliers")?)?,
        };
        // What the kernels assume beyond their macros.
        if hp.heads % hp.kv != 0
            || hp.heads / hp.kv > 8
            || hp.hd % 128 != 0
            || hp.hd % 8 != 0
            || hp.rope != 2 * ROPE_PAIRS
            || hp.rope > hp.idx_dim
            || hp.idx_dim % 32 != 0
            || hp.budget % hp.compress != 0
            || hp.nv % hp.nk != 0
            || hp.ngram < 2
            || hp.ngram > 8
            || !hp.dk.is_power_of_two()
            || hp.dk < 32
            || hp.dk > 512
            || hp.ple_heads > MAX_HEADS
            || hp.sizes.len() != hp.ple_heads
            || hp.offsets.len() != hp.ple_heads
            || hp.mults.len() != hp.ngram
        {
            return Err(Error::UnsupportedModel);
        }
        Ok(hp)
    }

    fn is_attention(&self, layer: usize) -> bool {
        (layer + 1) % self.interval == 0
    }

    /// Bytes of one GatedDeltaNet layer's state: the recurrent matrices, then the conv's last inputs.
    fn gdn_bytes(&self) -> usize {
        4 * (self.nv * self.dk * self.dk + (2 * self.nk + self.nv) * self.dk * (self.taps - 1))
    }

    /// Bytes of every GatedDeltaNet layer's state.
    pub fn gdn_state(&self) -> usize {
        (self.layers - self.layers / self.interval) * self.gdn_bytes()
    }

    /// Bytes of the n-gram conv's window, a token's streams after it (`State::hist`).
    pub fn hist_bytes(&self) -> usize {
        (self.reach() + 1) * self.hc * self.dim * 4
    }

    /// Attention layers: the trunk's, then the MTP head's.
    fn attentions(&self) -> usize {
        self.layers / self.interval + if self.mtp { 1 } else { 0 }
    }

    /// Halfs of one token's keys (or values) over every attention layer.
    fn kv_stride(&self) -> usize {
        self.attentions() * self.kv * self.hd
    }

    /// Halfs of one token's (or block's) indexer key over every attention layer.
    fn idx_stride(&self) -> usize {
        self.attentions() * self.idx_dim
    }

    /// Tokens back the n-gram conv reads.
    fn reach(&self) -> usize {
        (self.ple_taps - 1) * self.ngram
    }
}

/// Tokens per QSA block: the one non-zero ratio the attention layers carry.
fn compress_ratio(ratios: &gguf::Array) -> Result<usize, Error> {
    let mut ratio: i64 = 0;
    for i in 0..ratios.len {
        let r = ratios.int(i);
        if r != 0 && ratio != 0 && r != ratio {
            return Err(Error::UnsupportedModel);
        }
        if r != 0 {
            ratio = r;
        }
    }
    if ratio > 0 { Ok(ratio as usize) } else { Err(Error::UnsupportedModel) }
}

/// What `State::new` allocates, for a model of `hp` with `slots` copies of the recurrent state and `ctx` tokens.
fn state_bytes(hp: &Hparams, slots: usize, ctx: usize) -> usize {
    slots * (hp.gdn_state() + hp.hist_bytes())
        + ctx * (2 * hp.kv_stride() + hp.idx_stride()) * 2
        + ctx / hp.compress * hp.idx_stride() * 2
}

/// The state's buffers, by field name (mote's `Slot`): what a launch binds of the running conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Gdn,
    KvK,
    KvV,
    IdxK,
    IdxB,
    Hist,
}

/// A conversation's state: everything a forward appends to or advances. The per-token histories are token-major, a
/// row holding every attention layer's part, so a layer binds at a fixed offset whatever the length.
pub struct State {
    pub ids: Vec<u32>,
    /// Where each token is. It may run past `ids`: the places of drafts a forward ran, theirs once they come.
    /// (mote's `where`, a Rust keyword.)
    pub places: Vec<Pos>,
    /// The recurrent state, `Model::slots` copies of each buffer, `cur` the one that stands. GatedDeltaNet's
    /// recurrent and conv state, a layer after another.
    gdn: Buffer,
    /// The n-gram conv's inputs of the last `reach` tokens, then the last token's streams as the trunk left them.
    hist: Buffer,
    pub cur: u32,
    /// Attention keys (normed, rope applied) and values.
    kv_k: Buffer,
    kv_v: Buffer,
    /// QSA: every token's raw indexer key, and every whole block's pooled key.
    idx_k: Buffer,
    idx_b: Buffer,
}

impl State {
    /// What `new` allocates.
    pub fn bytes(md: &Model) -> usize {
        state_bytes(&md.hp, md.slots, md.ctx)
    }

    /// mote's `State.init`.
    pub fn new(md: &Model) -> Result<State, Error> {
        let hp = &md.hp;
        let d = md.dev;
        Ok(State {
            ids: Vec::new(),
            places: Vec::new(),
            gdn: d.buffer(md.slots * hp.gdn_state())?,
            hist: d.buffer(md.slots * hp.hist_bytes())?,
            cur: 0,
            kv_k: d.buffer(md.ctx * hp.kv_stride() * 2)?,
            kv_v: d.buffer(md.ctx * hp.kv_stride() * 2)?,
            idx_k: d.buffer(md.ctx * hp.idx_stride() * 2)?,
            idx_b: d.buffer(md.ctx / hp.compress * hp.idx_stride() * 2)?,
        })
    }

    /// The recurrent state in `slot`.
    pub fn recurrent(&self, md: &Model, slot: usize) -> Recurrent<'_> {
        Recurrent { gdn: &self.gdn, hist: &self.hist, gdn_at: slot * md.hp.gdn_state(), hist_at: slot * md.hp.hist_bytes() }
    }

    /// Back to `pos` tokens, where the recurrent state was `from` (`None`: none, no tokens).
    pub fn restore(&mut self, md: &Model, from: Option<&Recurrent>, pos: usize) {
        // The n-gram window needs no clearing: the conv never reads before the first token.
        match from {
            Some(r) => md.copy_recurrent(&self.recurrent(md, 0), r),
            None => md.dev.zero(&self.gdn, md.hp.gdn_state()),
        }
        self.cur = 0;
        self.ids.truncate(pos);
    }

    /// `restore` from the state's own slot `cur`, which a `Recurrent` borrowed from `self` can't be passed for.
    fn restore_current(&mut self, md: &Model, pos: usize) {
        md.copy_recurrent(&self.recurrent(md, 0), &self.recurrent(md, self.cur as usize));
        self.cur = 0;
        self.ids.truncate(pos);
    }

    fn buf(&self, which: Part) -> &Buffer {
        match which {
            Part::Gdn => &self.gdn,
            Part::KvK => &self.kv_k,
            Part::KvV => &self.kv_v,
            Part::IdxK => &self.idx_k,
            Part::IdxB => &self.idx_b,
            Part::Hist => &self.hist,
        }
    }
}

/// One copy of the recurrent state: `Hparams::gdn_state` and `hist_bytes` bytes from the offsets.
pub struct Recurrent<'a> {
    pub gdn: &'a Buffer,
    pub hist: &'a Buffer,
    pub gdn_at: usize,
    pub hist_at: usize,
}

/// The scratch buffers, by field name: what a launch binds of a forward's activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sc {
    H,
    Hn,
    X,
    Y,
    Low,
    Qkvz,
    Ba,
    GdnOut,
    Qg,
    KRaw,
    VRaw,
    Q,
    AttnOut,
    AttnPart,
    Iq,
    Ik,
    IdxQ,
    Scores,
    Sel,
    Route,
    Pick,
    Xq,
    Qx,
    Qh,
    SharedGate,
    ShGate,
    ShHidden,
    ShOut,
    ExGate,
    ExHidden,
    ExOut,
    Ngrams,
    EmbdRows,
    Emb,
    PleKey,
    PleValue,
    Gv,
    Gn,
    Logits,
    Stats,
    Eh,
    Xh,
    Ah,
    Wh,
    Order,
    Runs,
    Xg,
    Gin,
    Gb,
    GdnWork,
    KeptGdn,
    KeptHist,
}

/// A buffer the model owns, as a launch binds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Buf {
    Scratch(Sc),
    /// `Model::windows[i]`.
    Window(usize),
    Params,
    Ctl,
    HeadCtl,
}

/// Activations of one forward, `Model::chunk_rows` rows each (the logits: `MAX_ROWS`).
struct Scratch {
    h: Buffer,
    hn: Buffer,
    x: Buffer,
    y: Buffer,
    low: Buffer,
    qkvz: Buffer,
    ba: Buffer,
    gdn_out: Buffer,
    qg: Buffer,
    k_raw: Buffer,
    v_raw: Buffer,
    q: Buffer,
    attn_out: Buffer,
    /// Each query head's partial softmaxes, of `ATTN_SPLITS_MAX` splits at most.
    attn_part: Buffer,
    iq: Buffer,
    ik: Buffer,
    idx_q: Buffer,
    scores: Buffer,
    sel: Buffer,
    route: Buffer,
    pick: Buffer,
    /// The activations of the integer matvecs, quantized (`Builder::activations`).
    xq: Buffer,
    /// A chunk's rows (the widest a gemm reads: the streams) and its pairs' hidden rows, quantized for the integer
    /// gemms and MoE banks.
    qx: Buffer,
    qh: Buffer,
    shared_gate: Buffer,
    sh_gate: Buffer,
    sh_hidden: Buffer,
    sh_out: Buffer,
    ex_gate: Buffer,
    ex_hidden: Buffer,
    ex_out: Buffer,
    ngrams: Buffer,
    /// The token embedding's rows of a forward's ids, then of the MTP head's (`stage_embd`).
    embd_rows: Buffer,
    emb: Buffer,
    ple_key: Buffer,
    ple_value: Buffer,
    gv: Buffer,
    gn: Buffer,
    logits: Buffer,
    stats: Buffer,
    /// The MTP head's input rows (kernels/cuda/mtp_in.cu): floats in the row family, halfs in a chunk.
    eh: Buffer,
    /// The chunk family's: x and one other input as halfs, the weight being multiplied as halfs.
    xh: Buffer,
    ah: Buffer,
    wh: Buffer,
    /// An MoE's (token, expert) pairs sorted by expert, where each expert's run starts, and the pairs' rows of x.
    order: Buffer,
    runs: Buffer,
    xg: Buffer,
    /// What GatedDeltaNet's recurrence reads: q, k and v after the conv as halfs, and each value head's log decay
    /// and strength. `gdn_work` is what mote's Metal recurrence works in: kernels/cuda/gdn_scan.cu takes no such
    /// buffer (its head comment), so nothing binds it. It stays allocated, so that the memory a model takes, and the
    /// context fitted to what is left, are mote's.
    gin: Buffer,
    gb: Buffer,
    gdn_work: Buffer,
    /// A state's `gdn` and `hist` as a chunk forward passed them at its `keep` row.
    kept_gdn: Buffer,
    kept_hist: Buffer,
}

impl Scratch {
    fn get(&self, which: Sc) -> &Buffer {
        match which {
            Sc::H => &self.h,
            Sc::Hn => &self.hn,
            Sc::X => &self.x,
            Sc::Y => &self.y,
            Sc::Low => &self.low,
            Sc::Qkvz => &self.qkvz,
            Sc::Ba => &self.ba,
            Sc::GdnOut => &self.gdn_out,
            Sc::Qg => &self.qg,
            Sc::KRaw => &self.k_raw,
            Sc::VRaw => &self.v_raw,
            Sc::Q => &self.q,
            Sc::AttnOut => &self.attn_out,
            Sc::AttnPart => &self.attn_part,
            Sc::Iq => &self.iq,
            Sc::Ik => &self.ik,
            Sc::IdxQ => &self.idx_q,
            Sc::Scores => &self.scores,
            Sc::Sel => &self.sel,
            Sc::Route => &self.route,
            Sc::Pick => &self.pick,
            Sc::Xq => &self.xq,
            Sc::Qx => &self.qx,
            Sc::Qh => &self.qh,
            Sc::SharedGate => &self.shared_gate,
            Sc::ShGate => &self.sh_gate,
            Sc::ShHidden => &self.sh_hidden,
            Sc::ShOut => &self.sh_out,
            Sc::ExGate => &self.ex_gate,
            Sc::ExHidden => &self.ex_hidden,
            Sc::ExOut => &self.ex_out,
            Sc::Ngrams => &self.ngrams,
            Sc::EmbdRows => &self.embd_rows,
            Sc::Emb => &self.emb,
            Sc::PleKey => &self.ple_key,
            Sc::PleValue => &self.ple_value,
            Sc::Gv => &self.gv,
            Sc::Gn => &self.gn,
            Sc::Logits => &self.logits,
            Sc::Stats => &self.stats,
            Sc::Eh => &self.eh,
            Sc::Xh => &self.xh,
            Sc::Ah => &self.ah,
            Sc::Wh => &self.wh,
            Sc::Order => &self.order,
            Sc::Runs => &self.runs,
            Sc::Xg => &self.xg,
            Sc::Gin => &self.gin,
            Sc::Gb => &self.gb,
            Sc::GdnWork => &self.gdn_work,
            Sc::KeptGdn => &self.kept_gdn,
            Sc::KeptHist => &self.kept_hist,
        }
    }
}

/// Bytes [start, end) of a shard, and the device buffer that holds them.
struct Window {
    shard: u32,
    start: usize,
    end: usize,
    buf: Buffer,
}

/// A tensor's bytes in its shard.
#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
}

/// A weight as the kernels bind it.
#[derive(Clone)]
pub(crate) struct Weight {
    /// The tensor's name past its block: what a profile lists its matvec as.
    leaf: String,
    buf: Buf,
    off: usize,
    ty: GgmlType,
    /// Weights per row, and rows over every further dim.
    k: usize,
    rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Cand {
    pub id: u32,
    pub logit: f32,
}

#[derive(Clone, Copy, Default)]
struct Timing {
    seconds: f64,
    calls: usize,
}

pub struct Model {
    pub file: gguf::File,
    pub hp: Hparams,
    /// Tokens a conversation may hold.
    pub ctx: usize,
    /// Tokens a chunk forward takes: as many as the memory leaves room for, at most `MAX_CHUNK_ROWS`.
    pub chunk_rows: usize,
    pub dev: Device,
    pub ker: Kernels,
    /// The shards' tensors on the card, in windows: a window ends between two tensors, so none is split.
    windows: Vec<Window>,
    /// Every 1-D tensor and conv kernel as f32, and where each starts, in bytes.
    params: Buffer,
    param_at: HashMap<Vec<u8>, usize>,
    /// The n-gram table and the token embedding, read a row at a time.
    table: gguf::Tensor,
    table_ty: GgmlType,
    embd: gguf::Tensor,
    embd_ty: GgmlType,
    scratch: Scratch,
    /// The control blocks: a forward's, and the MTP head's, whose rows sit a token back in its history.
    ctl: Buffer,
    head_ctl: Buffer,
    /// One row of an image, on its way into the streams (`forward`).
    image_row: Buffer,
    inv_freq: [f32; ROPE_PAIRS],
    /// The images prompts may hold, and `<|image_pad|>`: what each of their tokens is to the n-gram hash and to the
    /// MTP head.
    pub images: Vec<Image>,
    pub image_pad: u32,
    programs: Vec<Option<Vec<Step>>>,
    /// The card has matrix units: always, since `load` refuses a card without them. Kept as mote's branches read it.
    nax: bool,
    /// The card's multiprocessors.
    cores: usize,
    /// Copies of the recurrent state a conversation holds on this card, at most `SLOTS`.
    pub slots: usize,
    /// Where `stage_ngrams` keeps the table rows it reads.
    ngram_rows: Vec<u64>,
    /// MOTE_PROFILE: GPU time by launch name for each program, from running every launch on its own, and the
    /// forwards counted.
    profile: Option<Vec<Vec<(String, Timing)>>>,
    forwards: [usize; PROGRAMS],
}

/// Bytes [start, end) of `bytes` that `bytes` has: `end` may pass its length by less than a page, since a mapping
/// covers whole pages and its last one reads as zeros past the file's end. mote's windows end on a page so; their
/// copy on the card has that tail as zeros (`buffer_no_copy_padded`), as mote's copy of the page did.
fn window_bytes(bytes: &[u8], start: usize, end: usize) -> &[u8] {
    assert!(start <= bytes.len() && end >= start && end <= (bytes.len() + PAGE - 1) / PAGE * PAGE);
    &bytes[start..if end < bytes.len() { end } else { bytes.len() }]
}

/// Every shard a kernel reads from, copied to the card in windows. The n-gram table and the token embedding are read
/// a row at a time from the mapping, so stay out (the embedding stays in if it is the output head too), and so does
/// an MTP head left off: the card holds what it reads, and no more.
fn wrap_shards(dev: Device, file: &gguf::File, hp: &Hparams) -> Result<Vec<Window>, Error> {
    let mtp = format!("blk.{}.", hp.layers);
    let tied = file.tensor("output.weight").is_none();
    let cap = dev.max_buffer_length() / PAGE * PAGE;
    let maps = file.maps();
    let mut windows: Vec<Window> = Vec::new();
    for shard in 0..maps.len() {
        let mut spans: Vec<Span> = Vec::new();
        let tensors = file.tensors();
        for i in 0..tensors.len() {
            let name = &tensors[i].0;
            let t = &tensors[i].1;
            if t.shard as usize != shard || &name[..] == &b"per_layer_token_embd.weight"[..] {
                continue;
            }
            if (!tied && &name[..] == &b"token_embd.weight"[..]) || (!hp.mtp && name.starts_with(mtp.as_bytes())) {
                continue;
            }
            spans.push(Span { start: t.offset as usize, end: (t.offset + t.size) as usize });
        }
        spans.sort_by(|a, b| a.start.cmp(&b.start));
        let bytes = maps[shard].bytes();
        let mut i = 0;
        while i < spans.len() {
            let start = spans[i].start / PAGE * PAGE;
            let mut end = (spans[i].end + PAGE - 1) / PAGE * PAGE;
            i += 1;
            while i < spans.len() && (spans[i].end + PAGE - 1) / PAGE * PAGE - start <= cap {
                let e = (spans[i].end + PAGE - 1) / PAGE * PAGE;
                if e > end {
                    end = e;
                }
                i += 1;
            }
            let buf = dev.buffer_no_copy_padded(window_bytes(bytes, start, end), end - start)?;
            windows.push(Window { shard: shard as u32, start, end, buf });
        }
    }
    Ok(windows)
}

/// The tensors kernels read as plain floats: norms, biases, per-head vectors and the conv kernels.
fn is_param(name: &[u8], t: &gguf::Tensor) -> bool {
    t.n_dims == 1 || name.ends_with(b"conv1d.weight")
}

/// Every parameter tensor as f32 in one buffer, and where each starts in bytes.
fn load_params(dev: Device, file: &gguf::File) -> Result<(Buffer, HashMap<Vec<u8>, usize>), Error> {
    let tensors = file.tensors();
    let mut total: usize = 0;
    for i in 0..tensors.len() {
        if is_param(&tensors[i].0, &tensors[i].1) {
            total += tensors[i].1.elems() as usize;
        }
    }
    let mut params = dev.host_buffer(total * 4)?;
    let mut at_of: HashMap<Vec<u8>, usize> = HashMap::new();
    {
        let dst = params.f32s_mut();
        let mut at: usize = 0;
        for i in 0..tensors.len() {
            let name = &tensors[i].0;
            let t = &tensors[i].1;
            if !is_param(name, t) {
                continue;
            }
            let n = t.elems() as usize;
            let ty = match t.ty() {
                Some(ty) => ty,
                None => return Err(Error::UnsupportedModel),
            };
            quants::dequantize(ty, file.data(t), &mut dst[at..at + n])?;
            at_of.insert(name.clone(), at * 4);
            at += n;
        }
    }
    dev.publish(&params, 0, total * 4);
    Ok((params, at_of))
}

/// The card's memory the load may still take: all of the working set less the marks its conversations will take
/// (`//state`, copies of the recurrent state made as requests come), less what is allocated and `fit.extra`. A
/// card's memory has nowhere to spill.
fn free(dev: Device, hp: &Hparams, fit: Fit) -> usize {
    let marks = fit.conversations * CUDA_MARKS * (hp.gdn_state() + hp.hist_bytes());
    let budget = (dev.recommended_max_working_set_size() as usize).saturating_sub(marks);
    budget.saturating_sub(dev.current_allocated_size()).saturating_sub(fit.extra)
}

/// The longest context that `fit.conversations` states hold beside a chunk of `FIT_CHUNK_ROWS`, in steps of 1024
/// tokens from `MIN_CTX` to `DEFAULT_CTX`.
fn fit_ctx(dev: Device, hp: &Hparams, slots: usize, fit: Fit) -> usize {
    let fixed = state_bytes(hp, slots, 0);
    let per_k = state_bytes(hp, slots, 1024) - fixed;
    let each = free(dev, hp, fit).saturating_sub(FIT_CHUNK_ROWS * SCRATCH_ROW_BYTES) / fit.conversations;
    clamp(each.saturating_sub(fixed) / per_k * 1024, MIN_CTX, DEFAULT_CTX)
}

/// The chunk rows that what is left of the working set after the conversations' states holds.
fn fit_chunk_rows(dev: Device, hp: &Hparams, slots: usize, ctx: usize, fit: Fit) -> usize {
    let rows = free(dev, hp, fit).saturating_sub(fit.conversations * state_bytes(hp, slots, ctx)) / SCRATCH_ROW_BYTES;
    clamp(rows / CHUNK_STEP * CHUNK_STEP, MIN_CHUNK_ROWS, MAX_CHUNK_ROWS)
}

fn clamp(v: usize, low: usize, high: usize) -> usize {
    if v < low {
        low
    } else if v > high {
        high
    } else {
        v
    }
}

fn alloc_scratch(dev: Device, file: &gguf::File, hp: &Hparams, r: usize, ctx: usize, table_ty: GgmlType, embd_ty: GgmlType) -> Result<Scratch, Error> {
    let streams = hp.hc * hp.dim;
    // The largest weight a chunk forward multiplies whole: the token embedding and the output head stay out.
    let mut widest: usize = 0;
    let tensors = file.tensors();
    for i in 0..tensors.len() {
        let t = &tensors[i].1;
        if t.n_dims == 2 && tensors[i].0.starts_with(b"blk.") && t.elems() as usize > widest {
            widest = t.elems() as usize;
        }
    }
    // The MTP head's input a token, which its gemm quantizes into qx: qx holds the wider of a stream row and a head
    // row (mote 9958d8b had streams only). `sizes` states what each has to hold.
    let head_in = sizes::head_row(hp);
    let qx_row = sizes::qx_row(hp);
    let f = |floats: usize| dev.buffer(floats * 4);
    Ok(Scratch {
        h: f(r * streams)?,
        hn: f(r * streams)?,
        x: f(r * hp.dim)?,
        y: f(r * hp.dim)?,
        low: f(r * (hp.low + hp.hc))?,
        qkvz: f(r * 2 * (hp.nk + hp.nv) * hp.dk)?,
        ba: f(r * 2 * hp.nv)?,
        gdn_out: f(r * hp.nv * hp.dk)?,
        qg: f(r * hp.heads * 2 * hp.hd)?,
        k_raw: f(r * hp.kv * hp.hd)?,
        v_raw: f(r * hp.kv * hp.hd)?,
        q: f(r * hp.heads * hp.hd)?,
        attn_out: f(r * hp.heads * hp.hd)?,
        attn_part: f(MAX_ROWS * hp.heads * ATTN_SPLITS_MAX * (hp.hd + 4))?,
        iq: f(r * hp.idx_heads * hp.idx_dim)?,
        ik: f(r * hp.idx_dim)?,
        idx_q: f(r * hp.idx_heads * hp.idx_dim)?,
        scores: f(r * (ctx / hp.compress))?,
        sel: f(r * (hp.budget / hp.compress))?,
        route: f(r * hp.experts)?,
        pick: f(r * hp.picks * 2)?,
        xq: dev.buffer(XQ_BYTES)?,
        qx: dev.buffer(kernels::quant_x_bytes(r, qx_row))?,
        qh: dev.buffer(r * hp.picks * (hp.ffn / 32) * 48)?,
        shared_gate: f(r)?,
        sh_gate: f(r * hp.shared_ffn)?,
        sh_hidden: f(r * hp.shared_ffn)?,
        sh_out: f(r * hp.dim)?,
        ex_gate: f(r * hp.picks * hp.ffn)?,
        ex_hidden: f(r * hp.picks * hp.ffn)?,
        ex_out: f(r * hp.picks * hp.dim)?,
        ngrams: dev.host_buffer(r * hp.ple_heads * kernels::row_bytes(table_ty, hp.ple_row))?,
        embd_rows: dev.host_buffer(2 * r * kernels::row_bytes(embd_ty, hp.dim))?,
        emb: f(r * hp.ple_heads * hp.ple_row)?,
        ple_key: f(r * streams)?,
        ple_value: f(r * hp.dim)?,
        gv: f(r * streams)?,
        gn: f(r * streams)?,
        logits: dev.host_buffer(MAX_ROWS * hp.vocab * 4)?,
        stats: dev.host_buffer(MAX_ROWS * 2 * ((hp.vocab + CHUNK - 1) / CHUNK) * 4)?,
        eh: dev.buffer(if hp.mtp { r * head_in * 2 } else { 16 })?,
        xh: dev.buffer(r * hp.dim * 2)?,
        ah: dev.buffer(r * streams * 2)?,
        wh: dev.buffer(widest * 2)?,
        order: f(r * hp.picks)?,
        runs: f(2 * (hp.experts + 1))?,
        xg: dev.buffer(r * hp.picks * hp.dim * 2)?,
        gin: dev.buffer(r * (2 * hp.nk + hp.nv) * hp.dk * 2)?,
        gb: f(r * 2 * hp.nv)?,
        gdn_work: dev.buffer(hp.nv * hp.dk * (2 * hp.dk + 8 * GDN_BLOCK))?,
        kept_gdn: dev.buffer(hp.gdn_state())?,
        kept_hist: dev.buffer(hp.hist_bytes())?,
    })
}

/// Touches every page of `len` bytes at `offset` of the file at `path`, through a mapping of its own, so that the
/// file cache holds them: a table not in it yet is tens of gigabytes to read.
fn warm_range(path: &str, offset: usize, len: usize) {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) => return,
    };
    let size = match file.metadata() {
        Ok(m) => m.len() as usize,
        Err(_) => return,
    };
    let map = match sys::Mapping::read_only(&file, size) {
        Some(map) => map,
        None => return,
    };
    let bytes = map.bytes();
    let end = if offset + len < bytes.len() { offset + len } else { bytes.len() };
    let mut touched: u64 = 0;
    let mut at = offset;
    while at < end {
        touched = touched.wrapping_add(bytes[at] as u64);
        at += PAGE;
    }
    std::hint::black_box(touched);
}

impl Model {
    /// `ctx`: tokens a conversation may hold, `None` for as many as `fit` leaves room for (`DEFAULT_CTX` at most).
    /// `mtp`: use the MTP head if the pack has one. `ple`: an n-gram table GGUF in place of the pack's last shard
    /// (else found as //gguf finds it).
    pub fn load(path: &str, ctx: Option<usize>, mtp: bool, ple: Option<&str>, fit: Fit) -> Result<Box<Model>, Error> {
        let file = gguf::File::open_with_ple(path, ple)?;
        if file.get_string("general.architecture") != Some(&b"qwen4exp"[..]) {
            return Err(Error::UnsupportedModel);
        }
        if let Some(name) = file.first_unsupported_tensor() {
            eprintln!("unsupported tensor type: {}", String::from_utf8_lossy(name).to_string());
            return Err(Error::UnsupportedModel);
        }
        let mut hp = Hparams::read(&file)?;
        hp.mtp = hp.mtp && mtp;
        let dev = Device::init()?;
        if !dev.matrix_units() {
            eprintln!("{}: MoteR needs CUDA's matrix units (compute capability 8.0 or later)", dev.name());
            return Err(Error::UnsupportedGpu);
        }
        let table = match file.tensor("per_layer_token_embd.weight") {
            Some(t) => *t,
            None => return Err(Error::MissingTensor),
        };
        let table_ty = match table.ty() {
            Some(ty) => ty,
            None => return Err(Error::UnsupportedModel),
        };
        if table.dims[0] as usize != hp.ple_row || table_ty.block_elems() > hp.ple_row {
            return Err(Error::UnsupportedModel);
        }
        let embd = match file.tensor("token_embd.weight") {
            Some(t) => *t,
            None => return Err(Error::MissingTensor),
        };
        let embd_ty = match embd.ty() {
            Some(ty) => ty,
            None => return Err(Error::UnsupportedModel),
        };

        let ker = Kernels::new(dev)?;
        let ctl = dev.host_buffer(layout::BYTES)?;
        let head_ctl = dev.host_buffer(layout::BYTES)?;
        let slots = if dev.recommended_max_working_set_size() >= SLOTS_MEMORY { SLOTS } else { FEW_SLOTS };
        let mut inv_freq = [0f32; ROPE_PAIRS];
        for i in 0..ROPE_PAIRS {
            inv_freq[i] = 1.0 / zmath::pow(hp.theta as f32, (2 * i) as f32 / hp.rope as f32);
        }
        let windows = wrap_shards(dev, &file, &hp)?;
        let (params, param_at) = load_params(dev, &file)?;
        let ctx = match ctx {
            Some(c) => (c + hp.compress - 1) / hp.compress * hp.compress,
            None => fit_ctx(dev, &hp, slots, fit),
        };
        let chunk_rows = fit_chunk_rows(dev, &hp, slots, ctx, fit);
        let scratch = alloc_scratch(dev, &file, &hp, chunk_rows, ctx, table_ty, embd_ty)?;
        let image_row = dev.host_buffer(hp.dim * 4)?;
        let ngram_rows = vec![0u64; MAX_CHUNK_ROWS * hp.ple_heads];
        let profile = if std::env::var_os("MOTE_PROFILE").is_some() {
            let mut tables: Vec<Vec<(String, Timing)>> = Vec::new();
            for _ in 0..PROGRAMS {
                tables.push(Vec::new());
            }
            Some(tables)
        } else {
            None
        };
        let mut programs: Vec<Option<Vec<Step>>> = Vec::new();
        for _ in 0..PROGRAMS {
            programs.push(None);
        }

        let warm = [
            (file.paths()[embd.shard as usize].clone(), embd.offset as usize, embd.size as usize),
            (file.paths()[table.shard as usize].clone(), table.offset as usize, table.size as usize),
        ];
        let md = Box::new(Model {
            file,
            hp,
            ctx,
            chunk_rows,
            dev,
            ker,
            windows,
            params,
            param_at,
            table,
            table_ty,
            embd,
            embd_ty,
            scratch,
            ctl,
            head_ctl,
            image_row,
            inv_freq,
            images: Vec::new(),
            image_pad: 0,
            programs,
            nax: dev.matrix_units(),
            cores: dev.cores(),
            slots,
            ngram_rows,
            profile,
            forwards: [0; PROGRAMS],
        });
        // On a thread of its own: dropping the handle detaches it.
        let _ = std::thread::spawn(move || {
            for i in 0..warm.len() {
                warm_range(&warm[i].0, warm[i].1, warm[i].2);
            }
        });
        Ok(md)
    }

    /// The weight `name`, in its window.
    fn weight(&self, name: &str) -> Result<Weight, Error> {
        let t = match self.file.tensor(name) {
            Some(t) => *t,
            None => {
                eprintln!("missing tensor {}", name);
                return Err(Error::MissingTensor);
            }
        };
        let ty = match t.ty() {
            Some(ty) => ty,
            None => return Err(Error::UnsupportedModel),
        };
        let leaf = if name.starts_with("blk.") {
            match name[4..].find('.') {
                Some(dot) => &name[4 + dot + 1..],
                None => name,
            }
        } else {
            name
        };
        let offset = t.offset as usize;
        for i in 0..self.windows.len() {
            let w = &self.windows[i];
            if w.shard == t.shard && offset >= w.start && offset + t.size as usize <= w.end {
                return Ok(Weight {
                    leaf: String::from(leaf),
                    buf: Buf::Window(i),
                    off: offset - w.start,
                    ty,
                    k: t.dims[0] as usize,
                    rows: (t.elems() / t.dims[0]) as usize,
                });
            }
        }
        Err(Error::MissingTensor)
    }

    /// The buffer a binding names.
    fn buffer(&self, which: Buf) -> &Buffer {
        match which {
            Buf::Scratch(s) => self.scratch.get(s),
            Buf::Window(i) => &self.windows[i].buf,
            Buf::Params => &self.params,
            Buf::Ctl => &self.ctl,
            Buf::HeadCtl => &self.head_ctl,
        }
    }

    /// to = from, on the GPU.
    pub fn copy_recurrent(&self, to: &Recurrent, from: &Recurrent) {
        self.dev.copy(to.gdn, to.gdn_at, from.gdn, from.gdn_at, self.hp.gdn_state());
        self.dev.copy(to.hist, to.hist_at, from.hist, from.hist_at, self.hp.hist_bytes());
    }

    /// The recurrent state a chunk forward left for its `keep` row.
    pub fn kept(&self) -> Recurrent<'_> {
        Recurrent { gdn: &self.scratch.kept_gdn, hist: &self.scratch.kept_hist, gdn_at: 0, hist_at: 0 }
    }

    /// The image of id `id` among those the model keeps.
    fn image(&self, id: u32) -> Result<&Image, Error> {
        for i in 0..self.images.len() {
            if self.images[i].id == id {
                return Ok(&self.images[i]);
            }
        }
        Err(Error::UnknownImage)
    }

    /// Where token `id` goes behind token `before` at `last` (`None`: it is the first). The next token of an image
    /// is the next of its grid, row by row; anything else, the first token of an image too, is one place past the
    /// furthest reach of the token before on any axis: an image takes as many places as its longer side.
    fn place(&self, before: Option<u32>, last: Option<Pos>, id: u32) -> Result<Pos, Error> {
        let l = match last {
            Some(l) => l,
            None => return Ok([0, 0, 0]),
        };
        if is_image(id) && before == Some(id) {
            let img = self.image(id)?;
            let n = (l[1] - l[0]) * img.gw + l[2] - l[0] + 1;
            if n < img.gh * img.gw {
                return Ok([l[0], l[0] + n / img.gw, l[0] + n % img.gw]);
            }
        }
        let mut most = l[0];
        if l[1] > most {
            most = l[1];
        }
        if l[2] > most {
            most = l[2];
        }
        Ok([most + 1, most + 1, most + 1])
    }

    /// The `out.len()` largest logits of row `m` of the last forward, best first (the lower id on a tie), and the
    /// row's log-sum-exp: a candidate's log-probability is its logit minus that.
    pub fn top(&self, m: usize, out: &mut [Cand]) -> f32 {
        let vocab = self.hp.vocab;
        let chunks = (vocab + CHUNK - 1) / CHUNK;
        let all_stats = self.scratch.stats.f32s();
        let stats = &all_stats[m * chunks * 2..(m + 1) * chunks * 2];
        let all_logits = self.scratch.logits.f32s();
        let logits = &all_logits[m * vocab..(m + 1) * vocab];
        let mut best = f32::NEG_INFINITY;
        for c in 0..chunks {
            if stats[2 * c] > best {
                best = stats[2 * c];
            }
        }
        let mut total: f64 = 0.0;
        for c in 0..chunks {
            total += zmath::exp64((stats[2 * c] - best) as f64) * stats[2 * c + 1] as f64;
        }
        let cap = out.len();
        let mut n: usize = 0;
        for c in 0..chunks {
            // A chunk whose maximum would not make the list holds nothing that would.
            if n == cap && stats[2 * c] <= out[n - 1].logit {
                continue;
            }
            let end = if (c + 1) * CHUNK < vocab { (c + 1) * CHUNK } else { vocab };
            let mut first = c * CHUNK;
            while first < end {
                // A full block with nothing above the list's floor holds nothing for it (a NaN is not below it).
                if n == cap && first + SCAN_LANES <= end {
                    let floor = out[n - 1].logit;
                    let mut all_below = true;
                    for v in &logits[first..first + SCAN_LANES] {
                        all_below = all_below && *v <= floor;
                    }
                    if all_below {
                        first += SCAN_LANES;
                        continue;
                    }
                }
                let upto = if first + SCAN_LANES < end { first + SCAN_LANES } else { end };
                for id in first..upto {
                    let v = logits[id];
                    if n == cap && v <= out[n - 1].logit {
                        continue;
                    }
                    if n < cap {
                        n += 1;
                    }
                    let mut at = n - 1;
                    while at > 0 && out[at - 1].logit < v {
                        out[at] = out[at - 1];
                        at -= 1;
                    }
                    out[at] = Cand { id: id as u32, logit: v };
                }
                first = upto;
            }
        }
        best + zmath::log64(total) as f32
    }

    /// MOTE_PROFILE: prints where the GPU time of the forwards since the last report went, slowest launch first.
    pub fn report(&mut self) {
        let tables = match &mut self.profile {
            Some(tables) => tables,
            None => return,
        };
        for i in 0..PROGRAMS {
            if self.forwards[i] == 0 {
                continue;
            }
            let forwards = self.forwards[i] as f64;
            self.forwards[i] = 0;
            let table = &mut tables[i];
            table.sort_by(|a, b| b.1.seconds.partial_cmp(&a.1.seconds).unwrap_or(std::cmp::Ordering::Equal));
            let mut total: f64 = 0.0;
            for t in table.iter() {
                total += t.1.seconds;
            }
            let p = Program::from_index(i);
            eprintln!(
                "forwards ({} {}): {}, {} ms of GPU each",
                p.name(),
                p.rows(self.chunk_rows),
                json::fixed64(forwards, 0),
                json::fixed64(total * 1000.0 / forwards, 3)
            );
            for t in table.iter() {
                eprintln!(
                    "  {:<28} {:>5} calls {:>7} ms {:>5}%",
                    t.0,
                    json::fixed64(t.1.calls as f64 / forwards, 1),
                    json::fixed64(t.1.seconds * 1000.0 / forwards, 3),
                    json::fixed64(t.1.seconds * 100.0 / total, 1)
                );
            }
            table.clear();
        }
    }
}
