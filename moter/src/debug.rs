//! The commands that look inside a pack: `dump` (metadata and tensors), `weights` (the CPU reference decoder as a
//! service, for tests/vision.py), and `logits` and `drafts` (teacher-forced log-probabilities, for tests/model.py).
//! mote's `dump`, `weights` and `logits`.

use std::time::Instant;

use gguf::{Value, ValueType};
use model::{Cand, Fit, Model, State};

use crate::{fail, fail_named, out};

fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

/// Every metadata key, sorted, with its value; then every tensor, its dims, type, shard, offset and bytes.
pub fn dump(path: &str) {
    let f = match gguf::File::open(path) {
        Ok(f) => f,
        Err(e) => fail(e),
    };
    let mut keys = f.keys();
    keys.sort();
    for k in keys {
        let key = match std::str::from_utf8(k) {
            Ok(key) => key,
            Err(_) => continue,
        };
        let value = match f.get(key) {
            Some(value) => value,
            None => continue,
        };
        let mut line: Vec<u8> = Vec::new();
        line.extend_from_slice(key.as_bytes());
        line.extend_from_slice(b" = ");
        match value {
            Value::Uint(v) => line.extend_from_slice(format!("{}", v).as_bytes()),
            Value::Int(v) => line.extend_from_slice(format!("{}", v).as_bytes()),
            Value::Float(v) => line.extend_from_slice(format!("{}", v).as_bytes()),
            Value::Bool(v) => line.extend_from_slice(format!("{}", v).as_bytes()),
            Value::String(v) => {
                let shown = if v.len() < 100 { v.len() } else { 100 };
                line.push(b'"');
                line.extend_from_slice(&v[..shown]);
                line.push(b'"');
                if v.len() > 100 {
                    line.extend_from_slice(b"...");
                }
            }
            Value::Array(a) => {
                line.extend_from_slice(format!("[{} x {}]", a.len, a.elem_type.name()).as_bytes());
                // Zig read an array of arrays as numbers too; it has no scalar to read, so it is listed only.
                let listed = a.elem_type != ValueType::String && a.elem_type != ValueType::Bool && a.elem_type != ValueType::Array;
                if listed && a.len <= 64 {
                    for i in 0..a.len {
                        if a.elem_type == ValueType::F32 || a.elem_type == ValueType::F64 {
                            line.extend_from_slice(format!(" {}", a.float(i)).as_bytes());
                        } else {
                            line.extend_from_slice(format!(" {}", a.int(i)).as_bytes());
                        }
                    }
                }
            }
        }
        line.push(b'\n');
        out(&line);
    }
    for (name, t) in f.tensors() {
        let mut line: Vec<u8> = name.clone();
        line.extend_from_slice(b" [");
        for i in 0..t.n_dims as usize {
            if i > 0 {
                line.extend_from_slice(b", ");
            }
            line.extend_from_slice(format!("{}", t.dims[i]).as_bytes());
        }
        let ty = match t.ty() {
            Some(ty) => ty.name(),
            None => "?",
        };
        line.extend_from_slice(format!("] {} shard {} @{} {} bytes\n", ty, t.shard, t.offset, t.size).as_bytes());
        out(&line);
    }
}

/// The CPU reference decoder as a service: each stdin line `<tensor> <first row> <rows>` answers with u32 rows,
/// u32 row length, then the rows as f32. A row is `dims[0]` weights; later dims count rows.
pub fn weights(path: &str) {
    let f = match gguf::File::open(path) {
        Ok(f) => f,
        Err(e) => fail(e),
    };
    let mut line: Vec<u8> = Vec::new();
    let mut vals: Vec<f32> = Vec::new();
    loop {
        line.clear();
        loop {
            let mut ch = [0u8; 1];
            if sys::read_some(0, &mut ch) != 1 {
                return;
            }
            if ch[0] == b'\n' {
                break;
            }
            line.push(ch[0]);
        }
        let parts = words(&line, b" ");
        if parts.len() < 3 {
            fail_named("BadRequest");
        }
        let t = match std::str::from_utf8(parts[0]) {
            Ok(name) => match f.tensor(name) {
                Some(t) => *t,
                None => fail_named("UnknownTensor"),
            },
            Err(_) => fail_named("UnknownTensor"),
        };
        let first = number(parts[1]);
        let rows = number(parts[2]);
        let k = t.dims[0] as usize;
        let ty = match t.ty() {
            Some(ty) => ty,
            None => fail_named("UnsupportedTensorType"),
        };
        let row_bytes = kernels::row_bytes(ty, k);
        vals.clear();
        vals.resize(rows * k, 0.0);
        let data = f.data(&t);
        if let Err(e) = quants::dequantize(ty, &data[first * row_bytes..(first + rows) * row_bytes], &mut vals) {
            fail(e);
        }
        let mut answer: Vec<u8> = Vec::with_capacity(8 + 4 * vals.len());
        answer.extend_from_slice(&(rows as u32).to_le_bytes());
        answer.extend_from_slice(&(k as u32).to_le_bytes());
        for v in &vals {
            answer.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        out(&answer);
    }
}

/// The runs of `text` between bytes of `separators`, empty ones left out. Zig's `std.mem.tokenizeAny`.
fn words<'t>(text: &'t [u8], separators: &[u8]) -> Vec<&'t [u8]> {
    let mut found: Vec<&'t [u8]> = Vec::new();
    let mut start = 0;
    for i in 0..=text.len() {
        if i == text.len() || separators.contains(&text[i]) {
            if i > start {
                found.push(&text[start..i]);
            }
            start = i + 1;
        }
    }
    found
}

/// A decimal number of a request or an ids file, as Zig's `try std.fmt.parseInt` read it.
fn number(text: &[u8]) -> usize {
    match std::str::from_utf8(text) {
        Ok(t) => match t.parse::<usize>() {
            Ok(n) => n,
            Err(_) => fail_named("InvalidCharacter"),
        },
        Err(_) => fail_named("InvalidCharacter"),
    }
}

/// Teacher-forces the ids in `ids_path` (whitespace or comma separated) through the trunk, `rows` tokens a forward,
/// printing each position as tests/ref.py does: position, token, then the top 5 `id:logprob`. A forward of more
/// than `MAX_ROWS` leaves no logits: the ids then run as chunks up to the last 32, which run and print one by one.
/// `drafts`: the top 5 are the MTP head's for the token after the next, given the next, and only a forward's last
/// token has a line.
pub fn logits(path: &str, ids_path: &str, rows: usize, drafts: bool) {
    let text = match std::fs::read(ids_path) {
        Ok(text) => text,
        Err(e) => fail(e),
    };
    let mut ids: Vec<u32> = Vec::new();
    for word in words(&text, b" ,\n\t") {
        let id = number(word);
        if id > u32::MAX as usize {
            fail_named("Overflow");
        }
        ids.push(id as u32);
    }
    let mut t0 = Instant::now();
    let mut md: Box<Model> = match Model::load(path, Some(ids.len()), drafts, None, Fit { conversations: 1, extra: 0 }) {
        Ok(md) => md,
        Err(e) => fail(e),
    };
    let mut st = match State::new(&*md) {
        Ok(st) => st,
        Err(e) => fail(e),
    };
    eprint!("load {} ms\n", json::fixed64(ms_since(t0), 0));
    let chunks = rows > model::MAX_ROWS;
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
        t0 = Instant::now();
        if let Err(e) = md.forward(&mut st, &ids[at..at + n], 0, false) {
            fail(e);
        }
        eprint!("forward {} rows: {} ms\n", n, json::fixed64(ms_since(t0), 1));
        if left <= printed {
            for m in 0..n {
                if drafts {
                    if m != n - 1 || left == n {
                        continue;
                    }
                    if let Err(e) = md.draft(&st, ids[at + n], 0) {
                        fail(e);
                    }
                }
                let mut cands = [Cand { id: 0, logit: 0.0 }; 5];
                let lse = md.top(if drafts { 0 } else { m }, &mut cands);
                let mut line = format!("{} {}", at + m, ids[at + m]);
                for c in &cands {
                    line.push_str(&format!(" {}:{}", c.id, json::fixed32(c.logit - lse, 4)));
                }
                line.push('\n');
                out(line.as_bytes());
            }
        }
        at += n;
    }
    md.report();
}
