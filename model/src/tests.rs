//! The model on a real pack and a real card: the checks of mote's tests/model.py that need no oracle. mlx-serve, the
//! oracle of the others, serves on a Mac; those run as in mote, through `moter logits` (`crate::logits`).
//!
//! - The same tokens through forwards of different widths are the same model: to the bit in rows (1 against 8 rows
//!   a forward, the pick's log-probability within 0.001), to the rounding of the halfs the matrix units multiply in a
//!   chunk (8 rows against 4096: within 0.1 on average).
//! - The MTP head must guess well: its pick is the token that came at more than 15% of positions. And the history
//!   its attention reads must be the same whichever forwards wrote it: 1 against 8 rows within 0.001 at every
//!   position, 1 against 4096 within `HEAD_CHUNK_BAR` at the median of the last 16 (model.py's 0.05 is Metal's;
//!   see the constant for CUDA's).
//!
//! The prompt is model.py's long prompt: a user turn of 2,380 tokens of text, past the indexer's budget of 2,048, so
//! QSA picks the blocks each query attends, in the chat template up to `<think>`, then a reply of 16 tokens. The text
//! is source code, as model.py's was (it read src/model.zig): this repository's CUDA kernels, from MOTE_KERNELS.
//! model.py's reply is mlx-serve's greedy one; here it is the trunk's own, from plain forwards. As in model.py, the
//! trunk's checks take the last 17 positions and the head's chunk check the last 16: the reply, where the model is
//! sure, and where the rounding of halfs moves a pick by no more than the bars.
//!
//! It needs an NVIDIA GPU with the driver and NVRTC, MOTE_KERNELS naming this repository's kernels/ folder, and
//! MOTE_TEST_GGUF naming the first shard of a Qwen4-35B-A3B pack with its MTP head (see model/BUILD.bazel). The model
//! loads once, with the MTP head, for all the checks, since two loads of a 35B pack may not fit beside each other.

use std::collections::HashMap;

use crate::{teacher_force, Cand, Fit, Model, State};

/// Tokens of the long prompt's text: model.py's `text[:2380]`.
const LONG: usize = 2380;
/// model.py's `HEAD` and `TAIL`: `<|im_start|>user\n` .. `<|im_end|>\n<|im_start|>assistant\n<think>`.
const HEAD: [u32; 3] = [248045, 846, 198];
const TAIL: [u32; 6] = [248046, 198, 248045, 74455, 198, 248068];
/// model.py's `GEN`: tokens of the reply.
const GEN: usize = 16;
/// The MTP head, 1 against 4096 rows a forward: the bar on the median |d logprob| of the pick over the last 16
/// positions. model.py's is 0.05, set on Metal, where a chunk multiplies halfs. On CUDA a chunk's gemms take their
/// rows quantized to 8 bits, and on the test box (Q8_0, 2026-12-19, the same lines from mote and moter) the median is
/// 0.0603. The head's own int8 is not the cause: with every gemm of the head in a chunk on halfs it is 0.0606
/// (nextn.eh_proj alone on halfs: 0.0616), so the gap comes from the trunk's chunk rows that the head reads. With
/// no int8 anywhere (MOTE_NO_DP4A=1, Metal's scheme) it is 0.0415, but the mean rises from 0.091 to 0.107 and the
/// max from 0.29 to 0.51: the median of 16 moves by about 0.02 between roundings of the same size. The head's
/// rounding costs MTP nothing measurable: greedy p01 p14 p21 (1,024 tokens each) are the same text, and 76.0% of
/// drafts come against 76.6% with the head on halfs. The bar is the measured median and that spread.
const HEAD_CHUNK_BAR: f32 = 0.08;

/// The kernel sources the text is made of, in this order.
const SOURCES: [&str; 8] = [
    "cuda/matvec.cu",
    "cuda/gemm.cu",
    "cuda/moe_gather.cu",
    "cuda/attn_decode.cu",
    "cuda/gdn_scan.cu",
    "cuda/qsa_select.cu",
    "cuda/hc.cu",
    "cuda/dequant.cu",
];

type Top = [(u32, f32); 5];

/// Each line's top 5, by position.
fn run(md: &mut Model, ids: &[u32], rows: usize, drafts: bool) -> HashMap<usize, Top> {
    let mut lines: HashMap<usize, Top> = HashMap::new();
    teacher_force(md, ids, rows, drafts, |line| {
        lines.insert(line.at, line.top);
    })
    .unwrap();
    lines
}

/// |the log-probability of `a`'s pick - its log-probability in `b`|, where a pick that `b`'s top 5 lacks counts 9
/// below: model.py's gap.
fn gap(a: &Top, b: &Top) -> f32 {
    let (token, lp) = a[0];
    let mut theirs = lp - 9.0;
    for i in 0..5 {
        if b[i].0 == token {
            theirs = b[i].1;
        }
    }
    (lp - theirs).abs()
}

/// The positions of both runs, ascending.
fn shared(a: &HashMap<usize, Top>, b: &HashMap<usize, Top>) -> Vec<usize> {
    let mut at: Vec<usize> = Vec::new();
    for k in a.keys() {
        if b.contains_key(k) {
            at.push(*k);
        }
    }
    at.sort();
    at
}

fn gaps(a: &HashMap<usize, Top>, b: &HashMap<usize, Top>, at: &[usize]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::new();
    for i in 0..at.len() {
        out.push(gap(&a[&at[i]], &b[&at[i]]));
    }
    out
}

fn mean(v: &[f32]) -> f32 {
    let mut total = 0.0;
    for x in v.iter() {
        total += *x;
    }
    total / v.len() as f32
}

fn max(v: &[f32]) -> f32 {
    let mut most = 0.0;
    for x in v.iter() {
        if *x > most {
            most = *x;
        }
    }
    most
}

fn median(v: &[f32]) -> f32 {
    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted[sorted.len() / 2]
}

/// Prints the check as model.py does, and counts a failure.
fn check(failures: &mut usize, name: &str, ok: bool, detail: String) {
    if !ok {
        *failures += 1;
    }
    eprintln!("{} {}: {}", if ok { "ok  " } else { "FAIL" }, name, detail);
}

/// The positions of both runs from `from` on, ascending.
fn shared_from(a: &HashMap<usize, Top>, b: &HashMap<usize, Top>, from: usize) -> Vec<usize> {
    let mut at = shared(a, b);
    at.retain(|k| *k >= from);
    at
}

/// The long prompt's text: the kernel sources, tokenized, cut to `LONG` tokens.
fn long_text(md: &Model) -> Vec<u32> {
    let dir = std::env::var("MOTE_KERNELS").expect("MOTE_KERNELS names this repository's kernels/ folder");
    let tok = tokenizer::Tokenizer::new(&md.file).unwrap();
    let mut text: Vec<u8> = Vec::new();
    for i in 0..SOURCES.len() {
        let path = format!("{}/{}", dir, SOURCES[i]);
        text.extend_from_slice(&std::fs::read(path.as_str()).expect("a kernel source"));
    }
    let mut ids: Vec<u32> = Vec::new();
    tok.encode(&text, false, &mut ids).unwrap();
    assert!(ids.len() >= LONG, "the kernel sources make {} tokens, fewer than {}", ids.len(), LONG);
    ids.truncate(LONG);
    ids
}

/// `HEAD`, the text, `TAIL`, then the trunk's greedy reply of `GEN` tokens, from plain forwards: the prompt in
/// chunks up to its last token, then a token a forward.
fn long_prompt(md: &mut Model) -> Vec<u32> {
    let mut ids: Vec<u32> = HEAD.to_vec();
    ids.extend_from_slice(&long_text(md));
    ids.extend_from_slice(&TAIL);
    let mut st = State::new(md).unwrap();
    let last = ids.len() - 1;
    let mut at = 0;
    while at < last {
        let n = if last - at < md.chunk_rows { last - at } else { md.chunk_rows };
        md.forward(&mut st, &ids[at..at + n], 0, false).unwrap();
        at += n;
    }
    md.forward(&mut st, &ids[last..], 0, true).unwrap();
    for _ in 0..GEN {
        let mut best = [Cand { id: 0, logit: 0.0 }];
        md.top(0, &mut best);
        ids.push(best[0].id);
        md.forward(&mut st, &[best[0].id], 0, true).unwrap();
    }
    ids
}

#[test]
fn forwards_of_every_width_and_the_mtp_head_agree() {
    let path = std::env::var("MOTE_TEST_GGUF").expect("MOTE_TEST_GGUF names the first shard of a Qwen4-35B-A3B pack");
    let ctx = HEAD.len() + LONG + TAIL.len() + GEN + 1;
    let mut md = Model::load(&path, Some(ctx), true, None, Fit::default()).unwrap();
    assert!(md.hp.mtp, "the pack has no MTP head");
    let ids = long_prompt(&mut md);
    let mut failures = 0;

    // The trunk: 8 rows a forward is the reference, as in model.py's long prompt, over its last GEN + 1 positions.
    let eight = run(&mut md, &ids, 8, false);
    let one = run(&mut md, &ids, 1, false);
    let chunk = run(&mut md, &ids, 4096, false);
    for (rows, other) in [(1usize, &one), (4096usize, &chunk)] {
        let at = shared_from(&eight, other, ids.len() - GEN - 1);
        let g = gaps(&eight, other, &at);
        let ok = if rows > 8 { mean(&g) < 0.1 } else { max(&g) < 0.001 };
        check(
            &mut failures,
            &format!("{} tokens, 8 vs {} rows a forward", ids.len(), rows),
            ok,
            format!("|d logprob| of the pick: mean {:.4}, max {:.4} at {} positions", mean(&g), max(&g), g.len()),
        );
    }

    // The MTP head.
    let one = run(&mut md, &ids, 1, true);
    let few = run(&mut md, &ids, 8, true);
    let chunk = run(&mut md, &ids, 4096, true);
    let mut hits = 0;
    for (at, top) in one.iter() {
        if *at + 2 < ids.len() && top[0].0 == ids[*at + 2] {
            hits += 1;
        }
    }
    check(
        &mut failures,
        "the MTP head's pick is the token that came",
        hits as f32 > 0.15 * one.len() as f32,
        format!("at {}/{} positions", hits, one.len()),
    );
    let at = shared(&one, &few);
    let g = gaps(&one, &few, &at);
    check(
        &mut failures,
        "the MTP head, 1 vs 8 rows a forward",
        max(&g) < 0.001,
        format!("|d logprob| of the pick: median {:.4}, max {:.4} at {} positions", median(&g), max(&g), g.len()),
    );
    let mut at = shared(&one, &chunk);
    if at.len() > 16 {
        at = at[at.len() - 16..].to_vec();
    }
    let g = gaps(&one, &chunk, &at);
    check(
        &mut failures,
        "the MTP head, 1 vs 4096 rows a forward",
        median(&g) < HEAD_CHUNK_BAR,
        format!("|d logprob| of the pick: median {:.4}, max {:.4} at {} positions", median(&g), max(&g), g.len()),
    );
    md.report();
    assert!(failures == 0, "{} checks failed", failures);
}
