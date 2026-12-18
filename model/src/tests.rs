//! The model on a real pack and a real card: the checks of mote's tests/model.py that need no oracle. mlx-serve, the
//! oracle of the others, serves on a Mac; those run as in mote, through `moter logits` (`crate::logits`).
//!
//! - The same tokens through forwards of different widths are the same model: to the bit in rows (1 against 8 rows
//!   a forward, the pick's log-probability within 0.001), to the rounding of the halfs the matrix units multiply in a
//!   chunk (8 rows against 4096: within 0.1 on average).
//! - The MTP head must guess well: its pick is the token that came at more than 15% of positions. And the history
//!   its attention reads must be the same whichever forwards wrote it: 1 against 8 rows within 0.001 at every
//!   position, 1 against 4096 within 0.05 at the median of the last 16.
//!
//! The text is 2,380 tokens, past the indexer's budget of 2,048, so QSA picks the blocks each query attends, as in
//! model.py's long prompt. It is source code, as model.py's was (it read src/model.zig): this repository's CUDA
//! kernels, from MOTE_KERNELS.
//!
//! It needs an NVIDIA GPU with the driver and NVRTC, MOTE_KERNELS naming this repository's kernels/ folder, and
//! MOTE_TEST_GGUF naming the first shard of a Qwen4-35B-A3B pack with its MTP head (see model/BUILD.bazel). The model
//! loads once, with the MTP head, for all the checks, since two loads of a 35B pack may not fit beside each other.

use std::collections::HashMap;

use crate::{teacher_force, Fit, Model};

/// Tokens of the long prompt: model.py's `text[:2380]`.
const LONG: usize = 2380;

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

/// The long prompt: the kernel sources, tokenized, cut to `LONG` tokens.
fn long_prompt(md: &Model) -> Vec<u32> {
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

#[test]
fn forwards_of_every_width_and_the_mtp_head_agree() {
    let path = std::env::var("MOTE_TEST_GGUF").expect("MOTE_TEST_GGUF names the first shard of a Qwen4-35B-A3B pack");
    let mut md = Model::load(&path, Some(LONG), true, None, Fit::default()).unwrap();
    assert!(md.hp.mtp, "the pack has no MTP head");
    let ids = long_prompt(&md);
    let mut failures = 0;

    // The trunk: 8 rows a forward is the reference, as in model.py's long prompt.
    let eight = run(&mut md, &ids, 8, false);
    let one = run(&mut md, &ids, 1, false);
    let chunk = run(&mut md, &ids, 4096, false);
    for (rows, other) in [(1usize, &one), (4096usize, &chunk)] {
        let at = shared(&eight, other);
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
        median(&g) < 0.05,
        format!("|d logprob| of the pick: median {:.4}, max {:.4} at {} positions", median(&g), max(&g), g.len()),
    );
    md.report();
    assert!(failures == 0, "{} checks failed", failures);
}
