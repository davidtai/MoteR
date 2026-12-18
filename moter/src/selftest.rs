//! `moter selftest <model.gguf> <oracle.json>`: replays tests/fixtures/oracle.json (tests/gen_oracle.py in mote).
//! Every text and conversation must tokenize to the ids that the release's own tokenizer and chat encoder produce.
//! mote's `selftest`, `sameIds` and `printDiff`. The oracle is read at run time, as mote reads it.

use chat::{Effort, Renderer};
use json::Value;
use tokenizer::Tokenizer;

use crate::{fail, out};

/// A member that the oracle always has, as Zig's `.object.get(key).?` read it.
fn member<'v>(v: &'v Value, key: &str) -> &'v Value {
    match v.get(key) {
        Some(m) => m,
        None => panic!("oracle.json: no `{}`", key),
    }
}

fn list<'v>(v: &'v Value, key: &str) -> &'v [Value] {
    match member(v, key).as_array() {
        Some(items) => items,
        None => panic!("oracle.json: `{}` is no list", key),
    }
}

fn text<'v>(v: &'v Value, key: &str) -> &'v str {
    match member(v, key).as_str() {
        Some(s) => s,
        None => panic!("oracle.json: `{}` is no string", key),
    }
}

/// An id of the oracle's, as Zig's `.integer` read it.
fn id_of(v: &Value) -> i64 {
    match v.as_i64() {
        Some(id) => id,
        None => panic!("oracle.json: an id that is no integer"),
    }
}

pub fn run(path: &str, oracle_path: &str) {
    let f = match gguf::File::open(path) {
        Ok(f) => f,
        Err(e) => fail(e),
    };
    let tok = match Tokenizer::new(&f) {
        Ok(tok) => tok,
        Err(e) => fail(e),
    };
    let bytes = match std::fs::read(oracle_path) {
        Ok(bytes) => bytes,
        Err(e) => fail(e),
    };
    let oracle = match json::parse(&bytes) {
        Ok(oracle) => oracle,
        Err(e) => fail(e),
    };
    let mut failed: usize = 0;
    let mut ids: Vec<u32> = Vec::new();

    let texts = list(&oracle, "texts");
    for i in 0..texts.len() {
        let t = &texts[i];
        let source = text(t, "text").as_bytes();
        let keys = ["ids", "ids_special"];
        let specials = [false, true];
        for k in 0..2 {
            ids.clear();
            if let Err(e) = tok.encode(source, specials[k], &mut ids) {
                fail(e);
            }
            let want = list(t, keys[k]);
            if !same_ids(&ids, want) {
                failed += 1;
                let shown = if source.len() < 60 { source.len() } else { 60 };
                out(format!("FAIL text {} ({}): ", i, keys[k]).as_bytes());
                out(&source[..shown]);
                out(b"\n");
                print_diff(&tok, &ids, want);
            }
        }
    }

    let cases = list(&oracle, "cases");
    for c in cases {
        ids.clear();
        let effort = match Effort::from_name(text(c, "effort")) {
            Some(effort) => effort,
            None => panic!("oracle.json: no such effort"),
        };
        let mut r = Renderer { tok: &tok, out: &mut ids, images: None };
        let rendered = r.render(list(c, "messages"), list(c, "tools"), effort);
        if let Err(e) = rendered {
            failed += 1;
            out(format!("FAIL case {}: {}\n", text(c, "id"), e.name()).as_bytes());
            continue;
        }
        let want = list(c, "ids");
        if !same_ids(&ids, want) {
            failed += 1;
            out(format!("FAIL case {}\n", text(c, "id")).as_bytes());
            print_diff(&tok, &ids, want);
        }
    }
    out(format!("selftest: {} texts, {} chat cases, {} failed\n", texts.len(), cases.len(), failed).as_bytes());
    if failed != 0 {
        std::process::exit(1);
    }
}

fn same_ids(got: &[u32], want: &[Value]) -> bool {
    if got.len() != want.len() {
        return false;
    }
    for i in 0..got.len() {
        if got[i] as i64 != id_of(&want[i]) {
            return false;
        }
    }
    true
}

/// The first few tokens from where the two sequences part, each with its token's bytes.
fn print_diff(tok: &Tokenizer, got: &[u32], want: &[Value]) {
    let mut i = 0;
    while i < got.len() && i < want.len() && got[i] as i64 == id_of(&want[i]) {
        i += 1;
    }
    out(format!("  at token {} (got {} tokens, want {})\n  got: ", i, got.len(), want.len()).as_bytes());
    let mut k = i;
    while k < got.len() && k < i + 8 {
        shown(tok, got[k] as i64);
        k += 1;
    }
    out(b"\n  want:");
    let mut k = i;
    while k < want.len() && k < i + 8 {
        shown(tok, id_of(&want[k]));
        k += 1;
    }
    out(b"\n");
}

/// ` id'bytes'`, the token's raw bytes as Zig's `{s}` printed them.
fn shown(tok: &Tokenizer, id: i64) {
    out(format!(" {}'", id).as_bytes());
    out(&tok.tokens()[id as usize]);
    out(b"'");
}
