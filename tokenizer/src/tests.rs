//! The texts half of mote's `selftest`: every text of tests/fixtures/oracle.json must tokenize to the ids that the
//! release's own tokenizer gives, with control tokens both ignored and recognized. It needs a real vocabulary, so
//! MOTE_TEST_GGUF names the first shard of a Qwen4-35B-A3B pack.

use crate::Tokenizer;

/// Prints where the two id lists part, as mote's `printDiff` does, and says whether they are equal.
fn same_ids(tok: &Tokenizer, index: usize, special: bool, got: &[u32], want: &[u32]) -> bool {
    if got == want {
        return true;
    }
    let mut i = 0;
    while i < got.len() && i < want.len() && got[i] == want[i] {
        i += 1;
    }
    eprintln!("FAIL text {} ({}): at token {} (got {} tokens, want {})", index, if special { "ids_special" } else { "ids" }, i, got.len(), want.len());
    eprintln!("  got: {}", shown(tok, got, i));
    eprintln!("  want:{}", shown(tok, want, i));
    false
}

/// Up to six ids from `from`, each with its token's bytes.
fn shown(tok: &Tokenizer, ids: &[u32], from: usize) -> String {
    let end = if ids.len() < from + 6 { ids.len() } else { from + 6 };
    let mut text = String::new();
    for k in from..end {
        text.push_str(&format!(" {}={:?}", ids[k], &tok.tokens()[ids[k] as usize][..]));
    }
    text
}

#[test]
fn oracle_texts_tokenize_as_the_release_does() {
    let path = std::env::var("MOTE_TEST_GGUF").expect("MOTE_TEST_GGUF names the first shard of a Qwen4-35B-A3B pack");
    let f = gguf::File::open(&path).unwrap();
    let tok = Tokenizer::new(&f).unwrap();
    let texts = oracle_texts::texts();
    let mut failed = 0;
    for i in 0..texts.len() {
        let t = &texts[i];
        let mut ids = Vec::new();
        tok.encode(&t.text, false, &mut ids).unwrap();
        if !same_ids(&tok, i, false, &ids, &t.ids) {
            failed += 1;
        }
        let mut ids_special = Vec::new();
        tok.encode(&t.text, true, &mut ids_special).unwrap();
        if !same_ids(&tok, i, true, &ids_special, &t.ids_special) {
            failed += 1;
        }
    }
    assert!(failed == 0, "{} of {} encodings differ from the oracle", failed, 2 * texts.len());
}
