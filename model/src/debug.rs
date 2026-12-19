//! Teacher forcing: mote's `logits` and `drafts` subcommands (src/main.zig `logits`), which tests/model.py reads. The
//! //moter binary's `logits` and `drafts` call `logits` here; the model's own GPU test calls `teacher_force`.

use std::time::Instant;

use crate::{Cand, Error, Fit, Model, State, MAX_ROWS};

/// The top 5 after the token at `at`: (id, log-probability).
pub struct Line {
    pub at: usize,
    pub token: u32,
    pub top: [(u32, f32); 5],
}

fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

/// Teacher-forces `ids` through the trunk on a new state, `rows` tokens a forward, and gives `each` the top 5
/// log-probabilities after every position, as tests/ref.py prints them. A forward of more than `MAX_ROWS` leaves no
/// logits: the ids then run as chunks up to the last 32, which run one by one. `drafts`: the top 5 are the MTP head's
/// for the token after the next, given the next, and only a forward's last token has a line. Each forward's time
/// goes to standard error.
pub fn teacher_force<F: FnMut(&Line)>(md: &mut Model, ids: &[u32], rows: usize, drafts: bool, mut each: F) -> Result<(), Error> {
    let mut st = State::new(md)?;
    let chunks = rows > MAX_ROWS;
    let printed = if chunks && ids.len() > 32 { 32 } else { ids.len() };
    let mut at = 0;
    while at < ids.len() {
        let left = ids.len() - at;
        let n = if left > printed {
            let mut n = rows;
            if md.chunk_rows < n {
                n = md.chunk_rows;
            }
            if left - printed < n {
                n = left - printed;
            }
            n
        } else if chunks {
            1
        } else if rows < left {
            rows
        } else {
            left
        };
        let t0 = Instant::now();
        md.forward(&mut st, &ids[at..at + n], 0, false)?;
        eprintln!("forward {} rows: {} ms", n, json::fixed64(ms_since(t0), 1));
        if left <= printed {
            for m in 0..n {
                if drafts {
                    if m != n - 1 || left == n {
                        continue;
                    }
                    md.draft(&st, ids[at + n], 0)?;
                }
                let mut cands = [Cand { id: 0, logit: 0.0 }; 5];
                let lse = md.top(if drafts { 0 } else { m }, &mut cands);
                let mut top = [(0u32, 0f32); 5];
                for i in 0..5 {
                    top[i] = (cands[i].id, cands[i].logit - lse);
                }
                each(&Line { at: at + m, token: ids[at + m], top });
            }
        }
        at += n;
    }
    Ok(())
}

/// The ids of `text`, separated by spaces, commas, newlines or tabs (Zig's `tokenizeAny(" ,\n\t")`).
fn parse_ids(text: &[u8]) -> Option<Vec<u32>> {
    let mut ids = Vec::new();
    let mut at = 0;
    while at < text.len() {
        while at < text.len() && is_separator(text[at]) {
            at += 1;
        }
        let start = at;
        while at < text.len() && !is_separator(text[at]) {
            at += 1;
        }
        if at > start {
            let word = std::str::from_utf8(&text[start..at]).ok()?;
            ids.push(word.parse::<u32>().ok()?);
        }
    }
    Some(ids)
}

fn is_separator(b: u8) -> bool {
    b == b' ' || b == b',' || b == b'\n' || b == b'\t'
}

/// `moter logits <model.gguf> <ids file> [rows]` (`drafts` false) and `moter drafts ..` (true): loads the model with
/// a context of the ids' length, teacher-forces them, and prints each line as `position token id:logprob ..` on
/// standard output, mote's format, then the profile if MOTE_PROFILE is set.
pub fn logits(path: &str, ids_path: &str, rows: usize, drafts: bool) -> Result<(), Error> {
    let text = match std::fs::read(ids_path) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("{}: {}", ids_path, e);
            return Err(Error::BadIds);
        }
    };
    let ids = match parse_ids(&text) {
        Some(ids) => ids,
        None => {
            eprintln!("{}: not a list of token ids", ids_path);
            return Err(Error::BadIds);
        }
    };
    let t0 = Instant::now();
    let mut md = Model::load(path, Some(ids.len()), drafts, None, Fit::default())?;
    eprintln!("load {} ms", json::fixed64(ms_since(t0), 0));
    teacher_force(&mut md, &ids, rows, drafts, |line| {
        let mut text = format!("{} {}", line.at, line.token);
        for i in 0..5 {
            text.push_str(&format!(" {}:{}", line.top[i].0, json::fixed32(line.top[i].1, 4)));
        }
        println!("{}", text);
    })?;
    md.report();
    Ok(())
}
