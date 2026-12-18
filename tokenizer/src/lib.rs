//! The Qwen4 tokenizer as the release defines it (tokenization_qwen4.py): tiktoken BPE over the GGUF vocabulary,
//! token id = merge rank, behind the `qwen4` pre-tokenizer split. Control tokens are recognized only where the
//! caller allows (`encode(.., allow_special)`), so message text can never inject one. Ported from mote's
//! src/tokenizer.zig.

mod unicode_tables;

#[cfg(test)]
mod tests;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use unicode_tables as uni;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTokenizer,
    UnsupportedTokenizer,
    BadToken,
    MissingControlToken,
    UnknownByte,
}

pub struct Tokenizer {
    /// Every token's raw bytes (a control token's are its text).
    tokens: Vec<Vec<u8>>,
    /// Ordinary token bytes -> id, which is also its BPE rank.
    ranks: HashMap<Vec<u8>, u32>,
    /// Control token text -> id. Every one reads `<...>` with no inner `>` (checked at load).
    specials: HashMap<Vec<u8>, u32>,
}

/// The rank of a pair that is no token.
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Part {
    start: u32,
    rank: u32,
}

impl Tokenizer {
    pub fn new(f: &gguf::File) -> Result<Tokenizer, Error> {
        let model = match f.get_string("tokenizer.ggml.model") {
            Some(model) => model,
            None => return Err(Error::MissingTokenizer),
        };
        let pre = f.get_string("tokenizer.ggml.pre").unwrap_or(&b""[..]);
        if model != &b"gpt2"[..] || pre != &b"qwen4"[..] {
            return Err(Error::UnsupportedTokenizer);
        }
        let toks = match f.get_array("tokenizer.ggml.tokens") {
            Some(toks) => toks,
            None => return Err(Error::MissingTokenizer),
        };
        let types = match f.get_array("tokenizer.ggml.token_type") {
            Some(types) => types,
            None => return Err(Error::MissingTokenizer),
        };
        if types.len != toks.len {
            return Err(Error::MissingTokenizer);
        }

        let mut t = Tokenizer {
            tokens: Vec::with_capacity(toks.len),
            ranks: HashMap::with_capacity(toks.len),
            specials: HashMap::new(),
        };
        let mut id: u32 = 0;
        for text in toks.strings() {
            let kind = types.int(id as usize);
            if kind == 1 {
                // normal: GPT-2's printable spelling of the bytes
                let mut raw: Vec<u8> = Vec::with_capacity(text.len());
                let mut i = 0;
                while i < text.len() {
                    let len = match utf8_sequence_length(text[i]) {
                        Some(len) => len,
                        None => return Err(Error::BadToken),
                    };
                    // Zig's slice past the end panicked here.
                    if i + len > text.len() {
                        return Err(Error::BadToken);
                    }
                    let cp = match utf8_decode(&text[i..i + len]) {
                        Some(cp) => cp,
                        None => return Err(Error::BadToken),
                    };
                    match unescape_byte(cp) {
                        Some(b) => raw.push(b),
                        None => return Err(Error::BadToken),
                    }
                    i += len;
                }
                t.ranks.insert(raw.clone(), id);
                t.tokens.push(raw);
            } else {
                t.tokens.push(text.to_vec());
                // control tokens only; unused pad slots never match
                if kind == 3 {
                    if text.len() < 2 || text[0] != b'<' || find_byte(text, 0, b'>') != Some(text.len() - 1) {
                        return Err(Error::BadToken);
                    }
                    t.specials.insert(text.to_vec(), id);
                }
            }
            id += 1;
        }
        Ok(t)
    }

    /// Every token's raw bytes, by id.
    pub fn tokens(&self) -> &[Vec<u8>] {
        &self.tokens
    }

    pub fn special(&self, text: &[u8]) -> Result<u32, Error> {
        match self.specials.get(text) {
            Some(&id) => Ok(id),
            None => Err(Error::MissingControlToken),
        }
    }

    /// Appends the ids of `text`. With `allow_special`, control-token strings in it become their ids.
    pub fn encode(&self, text: &[u8], allow_special: bool, out: &mut Vec<u32>) -> Result<(), Error> {
        if !allow_special {
            return self.encode_ordinary(text, out);
        }
        let mut start = 0;
        let mut i = 0;
        while let Some(lt) = find_byte(text, i, b'<') {
            let gt = match find_byte(text, lt, b'>') {
                Some(gt) => gt,
                None => break,
            };
            match self.specials.get(&text[lt..gt + 1]) {
                Some(&id) => {
                    self.encode_ordinary(&text[start..lt], out)?;
                    out.push(id);
                    start = gt + 1;
                    i = start;
                }
                None => i = lt + 1,
            }
        }
        self.encode_ordinary(&text[start..], out)
    }

    fn encode_ordinary(&self, text: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        let mut pos = 0;
        while pos < text.len() {
            let end = piece_end(text, pos);
            self.bpe(&text[pos..end], out)?;
            pos = end;
        }
        Ok(())
    }

    fn rank(&self, bytes: &[u8]) -> u32 {
        match self.ranks.get(bytes) {
            Some(&rank) => rank,
            None => NONE,
        }
    }

    fn push_token(&self, bytes: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        match self.ranks.get(bytes) {
            Some(&id) => {
                out.push(id);
                Ok(())
            }
            None => Err(Error::UnknownByte),
        }
    }

    /// tiktoken's byte_pair_encode: merge the adjacent pair of lowest rank (leftmost on ties) until none is a token.
    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        if let Some(&id) = self.ranks.get(piece) {
            out.push(id);
            return Ok(());
        }
        if piece.len() >= 128 {
            return self.bpe_long(piece, out);
        }
        // Part i is piece[parts[i].start..parts[i + 1].start]; `rank` is that of the pair (i, i + 1).
        let mut parts = [Part { start: 0, rank: NONE }; 129];
        let mut n = piece.len();
        for i in 0..n + 1 {
            let rank = if i + 2 <= n { self.rank(&piece[i..i + 2]) } else { NONE };
            parts[i] = Part { start: i as u32, rank };
        }
        loop {
            let mut at = 0;
            for i in 0..n {
                if parts[i].rank < parts[at].rank {
                    at = i;
                }
            }
            if parts[at].rank == NONE {
                break;
            }
            // Zig's copyForwards of parts[at + 2 .. n + 1] to parts[at + 1 .. n].
            for k in at + 1..n {
                parts[k] = parts[k + 1];
            }
            n -= 1;
            parts[at].rank = if at + 2 <= n {
                self.rank(&piece[parts[at].start as usize..parts[at + 2].start as usize])
            } else {
                NONE
            };
            if at > 0 {
                parts[at - 1].rank = self.rank(&piece[parts[at - 1].start as usize..parts[at + 1].start as usize]);
            }
        }
        for i in 0..n {
            self.push_token(&piece[parts[i].start as usize..parts[i + 1].start as usize], out)?;
        }
        Ok(())
    }

    /// The same merges for a long piece (a page of one repeated character would cost the scan above a quadratic
    /// pass): candidate pairs in a heap by (rank, position), stale ones skipped as they surface.
    fn bpe_long(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        // A pair is the parts [start, mid) and [mid, end); a part is named by its first byte, `next[start]` its end.
        // The heap orders pairs by (rank, start, mid, end). Zig's ordered by (rank, start) alone, but at most one pair
        // that starts at a byte is live at a time and a stale pair never comes back, so the merges are the same.
        let n = piece.len() as u32;
        let mut next: Vec<u32> = vec![0; piece.len() + 1];
        let mut prev: Vec<u32> = vec![0; piece.len()];
        for i in 0..n {
            next[i as usize] = i + 1;
            prev[i as usize] = if i == 0 { n } else { i - 1 }; // n: no part before the first
        }
        next[n as usize] = n;
        let mut heap: BinaryHeap<Reverse<(u32, u32, u32, u32)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(&r) = self.ranks.get(&piece[i as usize..i as usize + 2]) {
                heap.push(Reverse((r, i, i + 1, i + 2)));
            }
        }
        while let Some(Reverse((_rank, start, mid, end))) = heap.pop() {
            // Stale unless both parts still stand as recorded (a merged-away part's `next` is 0).
            if next[start as usize] != mid || next[mid as usize] != end {
                continue;
            }
            next[start as usize] = end;
            next[mid as usize] = 0;
            if end < n {
                prev[end as usize] = start;
                let after = next[end as usize];
                if let Some(&r) = self.ranks.get(&piece[start as usize..after as usize]) {
                    heap.push(Reverse((r, start, end, after)));
                }
            }
            let before = prev[start as usize];
            if before != n {
                if let Some(&r) = self.ranks.get(&piece[before as usize..end as usize]) {
                    heap.push(Reverse((r, before, start, end)));
                }
            }
        }
        let mut at: u32 = 0;
        while at < n {
            self.push_token(&piece[at as usize..next[at as usize] as usize], out)?;
            at = next[at as usize];
        }
        Ok(())
    }
}

/// GPT-2's bytes_to_unicode, inverted: printable Latin-1 stands for itself, the other 68 bytes for U+0100...
fn unescape_byte(cp: u32) -> Option<u8> {
    if cp < 256 {
        return if printable(cp as u8) { Some(cp as u8) } else { None };
    }
    let mut n: u32 = 256;
    for b in 0..256u32 {
        if printable(b as u8) {
            continue;
        }
        if n == cp {
            return Some(b as u8);
        }
        n += 1;
    }
    None
}

fn printable(b: u8) -> bool {
    (b >= b'!' && b <= b'~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE
}

/// Zig's `std.mem.indexOfScalarPos`.
fn find_byte(text: &[u8], from: usize, byte: u8) -> Option<usize> {
    let mut i = from;
    while i < text.len() {
        if text[i] == byte {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Zig's `std.unicode.utf8ByteSequenceLength`.
fn utf8_sequence_length(first: u8) -> Option<usize> {
    if first < 0x80 {
        Some(1)
    } else if first & 0xE0 == 0xC0 {
        Some(2)
    } else if first & 0xF0 == 0xE0 {
        Some(3)
    } else if first & 0xF8 == 0xF0 {
        Some(4)
    } else {
        None
    }
}

/// Zig's `std.unicode.utf8Decode` of a whole sequence: `None` for a bad continuation byte, an overlong form, a
/// surrogate half or a value past U+10FFFF.
fn utf8_decode(bytes: &[u8]) -> Option<u32> {
    for i in 1..bytes.len() {
        if bytes[i] & 0xC0 != 0x80 {
            return None;
        }
    }
    match bytes.len() {
        1 => Some(bytes[0] as u32),
        2 => {
            let cp = ((bytes[0] & 0x1F) as u32) << 6 | (bytes[1] & 0x3F) as u32;
            if cp < 0x80 { None } else { Some(cp) }
        }
        3 => {
            let cp = ((bytes[0] & 0x0F) as u32) << 12 | ((bytes[1] & 0x3F) as u32) << 6 | (bytes[2] & 0x3F) as u32;
            if cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF) { None } else { Some(cp) }
        }
        4 => {
            let cp = ((bytes[0] & 0x07) as u32) << 18
                | ((bytes[1] & 0x3F) as u32) << 12
                | ((bytes[2] & 0x3F) as u32) << 6
                | (bytes[3] & 0x3F) as u32;
            if cp < 0x10000 || cp > 0x10FFFF { None } else { Some(cp) }
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct Class {
    letter: bool,
    mark: bool,
    number: bool,
    space: bool,
}

impl Class {
    /// No letter, mark, number or space: Zig's `@bitCast(class) == 0`.
    fn is_none(self) -> bool {
        !(self.letter || self.mark || self.number || self.space)
    }
}

fn in_ranges(ranges: &[[u32; 2]], cp: u32) -> bool {
    let mut lo = 0;
    let mut hi = ranges.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if cp < ranges[mid][0] {
            hi = mid;
        } else if cp > ranges[mid][1] {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy)]
struct Char {
    cp: u32,
    len: usize,
    class: Class,
}

/// The class of an ASCII codepoint. Zig built this table while compiling.
fn ascii_class(cp: u32) -> Class {
    Class {
        letter: (cp >= b'a' as u32 && cp <= b'z' as u32) || (cp >= b'A' as u32 && cp <= b'Z' as u32),
        mark: false,
        number: cp >= b'0' as u32 && cp <= b'9' as u32,
        space: (cp >= 9 && cp <= 13) || cp == b' ' as u32,
    }
}

/// The codepoint at text[pos] (an invalid byte reads as U+FFFD, one byte long, as tiktoken's lossy decode sees it).
fn char_at(text: &[u8], pos: usize) -> Option<Char> {
    if pos >= text.len() {
        return None;
    }
    let mut cp: u32 = 0xFFFD;
    let mut len: usize = 1;
    if let Some(n) = utf8_sequence_length(text[pos]) {
        if pos + n <= text.len() {
            if let Some(c) = utf8_decode(&text[pos..pos + n]) {
                cp = c;
                len = n;
            }
        }
    }
    if cp < 0x80 {
        return Some(Char { cp, len: 1, class: ascii_class(cp) });
    }
    Some(Char {
        cp,
        len,
        class: Class {
            letter: in_ranges(&uni::LETTER, cp),
            mark: in_ranges(&uni::MARK, cp),
            number: in_ranges(&uni::NUMBER, cp),
            space: in_ranges(&uni::SPACE, cp),
        },
    })
}

fn is_newline(cp: u32) -> bool {
    cp == b'\r' as u32 || cp == b'\n' as u32
}

/// Simple case folding of the contraction letters: ASCII, plus the long s that folds to `s`.
fn lower(cp: u32) -> u32 {
    if cp >= b'A' as u32 && cp <= b'Z' as u32 {
        cp + 32
    } else if cp == 0x17F {
        b's' as u32
    } else {
        cp
    }
}

/// End of the pre-tokenizer piece starting at `pos`: the first alternative that matches of
///   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
///   | \s*[\r\n]+ | \s+(?!\S) | \s+
fn piece_end(text: &[u8], pos: usize) -> usize {
    let cur = char_at(text, pos).unwrap();
    let next = char_at(text, pos + cur.len);

    if cur.cp == b'\'' as u32 {
        if let Some(n1) = next {
            let c1 = lower(n1.cp);
            if c1 == b's' as u32 || c1 == b't' as u32 || c1 == b'm' as u32 || c1 == b'd' as u32 {
                return pos + 1 + n1.len;
            }
            if let Some(n2) = char_at(text, pos + 1 + n1.len) {
                let c2 = lower(n2.cp);
                if (c1 == b'r' as u32 && c2 == b'e' as u32)
                    || (c1 == b'v' as u32 && c2 == b'e' as u32)
                    || (c1 == b'l' as u32 && c2 == b'l' as u32)
                {
                    return pos + 1 + n1.len + n2.len;
                }
            }
        }
    }

    // An optional prefix that is no newline, letter or number, then letters and marks.
    let mut run: Option<usize> = None;
    if cur.class.letter || cur.class.mark {
        run = Some(pos + cur.len);
    } else if !is_newline(cur.cp) && !cur.class.number {
        if let Some(n1) = next {
            if n1.class.letter || n1.class.mark {
                run = Some(pos + cur.len + n1.len);
            }
        }
    }
    if let Some(r) = run {
        let mut p = r;
        while let Some(c) = char_at(text, p) {
            if !(c.class.letter || c.class.mark) {
                break;
            }
            p += c.len;
        }
        return p;
    }

    if cur.class.number {
        return pos + cur.len;
    }

    // An optional space, a run of anything but spaces, letters, marks and numbers, then newlines.
    {
        let mut p = pos;
        let mut c: Option<Char> = Some(cur);
        if cur.cp == b' ' as u32 {
            p += 1;
            c = next;
        }
        if let Some(first) = c {
            if first.class.is_none() {
                while let Some(ch) = char_at(text, p) {
                    if !ch.class.is_none() {
                        break;
                    }
                    p += ch.len;
                }
                while let Some(ch) = char_at(text, p) {
                    if !is_newline(ch.cp) {
                        break;
                    }
                    p += ch.len;
                }
                return p;
            }
        }
    }

    // A whitespace run: through its last newline; else all but its last character when text follows; else all.
    debug_assert!(cur.class.space);
    let mut p = pos;
    let mut last_newline_end: usize = 0;
    let mut last_start = pos;
    let mut count: usize = 0;
    while let Some(c) = char_at(text, p) {
        if !c.class.space {
            break;
        }
        last_start = p;
        if is_newline(c.cp) {
            last_newline_end = p + c.len;
        }
        count += 1;
        p += c.len;
    }
    if last_newline_end != 0 {
        return last_newline_end;
    }
    if count > 1 && p < text.len() {
        return last_start;
    }
    p
}
