//! The prefix cache and the drafted decode on a real pack and a real card. mote has no test of its own for
//! src/state.zig: tests/api.py reaches it through the server. These run its code at the boundary the server calls,
//! `Cache::acquire`, `Slot::prefill` and `Slot::next`, against the model's own plain forwards.
//!
//! - A reply decoded through `Slot::next` (the MTP head's drafts and the drafts copied from the text, checked by
//!   forwards of several rows) is the reply that greedy forwards of one token give. That holds to the bit by the
//!   kernels' design (a token's logits do not depend on how many tokens its forward has: kernels/src/lib.rs,
//!   `wants_slices`), which mote's tests/model.py holds to 0.001.
//! - A prompt the cache holds resumes from its mark a token before the end, also after another conversation ran in
//!   another slot: the first token's top 5 and the reply are those of the first run.
//!
//! The prompt is a few tokens, so that every forward of both sides is of the row family, and the two sides run the
//! same forwards up to the reply. It needs what //model:model_test needs (see state/BUILD.bazel).

use crate::{Cache, Slot};
use model::{Cand, Fit, Model, State};

/// Tokens of each reply.
const REPLY: usize = 64;

/// A few tokens each, with no digits (the tokenizer splits numbers into single digits).
const PROMPT: &[u8] = b"The capital of France is";
const OTHER: &[u8] = b"Roses are red, violets are";

fn encode(md: &Model, text: &[u8]) -> Vec<u32> {
    let tok = tokenizer::Tokenizer::new(&md.file).unwrap();
    let mut ids = Vec::new();
    tok.encode(text, false, &mut ids).unwrap();
    assert!(ids.len() >= 2 && ids.len() <= 9, "the prompt is {} tokens: the test needs 2 to 9", ids.len());
    ids
}

fn top5(md: &Model, row: usize) -> [Cand; 5] {
    let mut cands = [Cand { id: 0, logit: 0.0 }; 5];
    md.top(row, &mut cands);
    cands
}

fn same(a: &[Cand; 5], b: &[Cand; 5]) -> bool {
    for i in 0..5 {
        if a[i].id != b[i].id || a[i].logit.to_bits() != b[i].logit.to_bits() {
            return false;
        }
    }
    true
}

/// The greedy reply of plain forwards, one token each, after `prompt` ran as all but its last token, then that.
fn plain_reply(md: &mut Model, prompt: &[u32]) -> ([Cand; 5], Vec<u32>) {
    let mut st = State::new(md).unwrap();
    let last = prompt.len() - 1;
    md.forward(&mut st, &prompt[..last], 0, false).unwrap();
    md.forward(&mut st, &prompt[last..], 0, true).unwrap();
    let first = top5(md, 0);
    let mut reply = Vec::new();
    let mut token = first[0].id;
    for _ in 0..REPLY {
        reply.push(token);
        md.forward(&mut st, &[token], 0, true).unwrap();
        token = top5(md, 0)[0].id;
    }
    (first, reply)
}

/// The greedy reply of `slot`, whose prompt has run: as the server's `Run::next` takes it.
fn slot_reply(md: &mut Model, slot: &mut Slot) -> ([Cand; 5], Vec<u32>) {
    let first = top5(md, slot.row);
    let mut reply = Vec::new();
    let mut token = first[0].id;
    for _ in 0..REPLY {
        reply.push(token);
        slot.next(md, token).unwrap();
        token = top5(md, slot.row)[0].id;
    }
    (first, reply)
}

#[test]
fn the_cache_resumes_and_drafted_replies_are_plain_replies() {
    let path = std::env::var("MOTE_TEST_GGUF").expect("MOTE_TEST_GGUF names the first shard of a Qwen4-35B-A3B pack");
    let mut md = Model::load(&path, Some(4096), true, None, Fit { conversations: crate::SLOTS, extra: 0 }).unwrap();
    assert!(md.hp.mtp, "the pack has no MTP head");
    let prompt = encode(&md, PROMPT);
    let other = encode(&md, OTHER);
    let (plain_first, plain) = plain_reply(&mut md, &prompt);

    let mut cache = Cache::new(&md);
    let interval = cache.interval;
    let (first, reply, made) = {
        let slot = cache.acquire(&mut md, &prompt).unwrap();
        assert!(slot.st.ids.len() == 0, "a new cache held {} tokens of the prompt", slot.st.ids.len());
        while slot.prefill(&mut md, &prompt, interval).unwrap() {}
        let (first, reply) = slot_reply(&mut md, slot);
        (first, reply, slot.made)
    };
    assert!(same(&first, &plain_first), "the slot's first token's top 5 differ from the plain forward's");
    assert!(made > 0, "no token was drafted in {} tokens of reply", REPLY);
    assert!(reply == plain, "the drafted reply differs from the plain one:\n  drafted {:?}\n  plain   {:?}", reply, plain);

    // Another conversation, in another slot.
    {
        let slot = cache.acquire(&mut md, &other).unwrap();
        assert!(slot.st.ids.len() == 0, "the other prompt shares {} tokens with the first", slot.st.ids.len());
        while slot.prefill(&mut md, &other, interval).unwrap() {}
        slot_reply(&mut md, slot);
    }

    // The first again: its slot holds it and the reply, and resumes a token before the prompt's end.
    let slot = cache.acquire(&mut md, &prompt).unwrap();
    assert!(slot.st.ids.len() == prompt.len() - 1, "the cache resumed at {} tokens, not {}", slot.st.ids.len(), prompt.len() - 1);
    while slot.prefill(&mut md, &prompt, interval).unwrap() {}
    let (again_first, again) = slot_reply(&mut md, slot);
    assert!(same(&again_first, &first), "the resumed prompt's first token's top 5 differ from the first run's");
    assert!(again == reply, "the resumed reply differs:\n  again {:?}\n  first {:?}", again, reply);
}
