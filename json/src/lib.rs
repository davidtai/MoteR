//! JSON as mote uses it. Zig's std.json was mote's reader; this crate is written for the port, to give the same
//! answers:
//!
//! - `parse` is `std.json.parseFromSliceLeaky(std.json.Value, .., .{})`: RFC 8259 with nothing extra, UTF-8 only, no
//!   unpaired surrogate in a `\u` escape, and a repeated key in one object is an error (`DuplicateField`). Objects
//!   keep their keys in document order.
//! - `validate` is `std.json.validate`: the same grammar, repeated keys allowed.
//! - A number keeps its text. `number` sorts it as Zig's `Value.parseFromNumberSlice` did: an integer that fits an
//!   `i64`, a finite float, or neither (Zig's `.number_string`).
//! - `py_dumps` is mote's `chat.pyDumps`: Python's `json.dumps(v, ensure_ascii=False)`, which the chat template
//!   needs byte for byte. Floats are written as Python's `repr` writes them.
//! - `write_string` is mote's `http.jsonString`, for the API's and the agent's own output.

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The text is not JSON. Zig's `error.SyntaxError`.
    SyntaxError,
    /// The text stops inside a value. Zig's `error.UnexpectedEndOfInput`.
    UnexpectedEndOfInput,
    /// An object names a key twice. Zig's `error.DuplicateField`.
    DuplicateField,
}

/// A JSON value. `Number` holds the number's text as the document wrote it.
#[derive(Clone, Debug)]
pub enum Value {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Value>),
    Object(Object),
}

/// An object's members in document order, with no key twice.
#[derive(Clone, Debug, Default)]
pub struct Object {
    entries: Vec<(String, Value)>,
}

impl Object {
    /// The value of `key`. Zig's `ObjectMap.get`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.get_bytes(key.as_bytes())
    }

    /// The value of a key given as bytes, which need not be UTF-8 (then nothing matches).
    pub fn get_bytes(&self, key: &[u8]) -> Option<&Value> {
        for (k, v) in &self.entries {
            if k.as_bytes() == key {
                return Some(v);
            }
        }
        None
    }

    /// The value of `key`, to change in place. Zig's `ObjectMap.getPtr`; the agent puts a cut tool result back
    /// with it, as Zig's `put` did.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        for (k, v) in self.entries.iter_mut() {
            if k.as_str() == key {
                return Some(v);
            }
        }
        None
    }

    /// The members, in document order: Zig's `keys()` and `values()` side by side.
    pub fn entries(&self) -> &[(String, Value)] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&Object> {
        match self {
            Value::Object(o) => Some(o),
            _ => None,
        }
    }

    /// The number, if Zig read it as `.integer`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Number(text) => match number(text) {
                Number::Integer(i) => Some(i),
                _ => None,
            },
            _ => None,
        }
    }

    /// A member of an object. `None` for a missing key, and for any value that is not an object.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(o) => o.get(key),
            _ => None,
        }
    }

    /// A member of an object, to change in place. `None` as for `get`.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        match self {
            Value::Object(o) => o.get_mut(key),
            _ => None,
        }
    }

    /// Moves the values that this one holds onto `stack`, so that it holds none.
    fn give_children(&mut self, stack: &mut Vec<Value>) {
        match self {
            Value::Array(items) => {
                while let Some(item) = items.pop() {
                    stack.push(item);
                }
            }
            Value::Object(o) => {
                while let Some((_, v)) = o.entries.pop() {
                    stack.push(v);
                }
            }
            _ => {}
        }
    }
}

/// Without this, dropping a deeply nested document would recurse once per level and could overflow the stack. Zig
/// freed an arena, which nests nothing.
impl Drop for Value {
    fn drop(&mut self) {
        let mut stack: Vec<Value> = Vec::new();
        self.give_children(&mut stack);
        while let Some(mut v) = stack.pop() {
            v.give_children(&mut stack);
        }
    }
}

/// What a number's text reads as. Zig's `Value.parseFromNumberSlice`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    Integer(i64),
    Float(f64),
    /// An integer past `i64`, or a float past `f64`'s range: Zig kept such a number as its text.
    Text,
}

/// Sorts a JSON number's text: with no `.`, `e` or `E` (and not `-0`) it is an integer, else a float.
pub fn number(text: &str) -> Number {
    let mut like_integer = text != "-0";
    for &b in text.as_bytes() {
        if b == b'.' || b == b'e' || b == b'E' {
            like_integer = false;
        }
    }
    if like_integer {
        return match text.parse::<i64>() {
            Ok(i) => Number::Integer(i),
            Err(_) => Number::Text,
        };
    }
    match text.parse::<f64>() {
        Ok(f) => {
            if f.is_finite() {
                Number::Float(f)
            } else {
                Number::Text
            }
        }
        // The scanner gives only valid numbers, which Zig's parseFloat always read.
        Err(_) => Number::Text,
    }
}

/// The value that `text` holds, which has to be the whole text (whitespace around it aside).
pub fn parse(text: &[u8]) -> Result<Value, Error> {
    let mut scanner = Scanner::new(text);
    // The containers that are open, the outermost first. Zig's parser kept the same stack.
    let mut open: Vec<Frame> = Vec::new();
    loop {
        let value = match scanner.next()? {
            Token::ObjectBegin => {
                open.push(Frame::Object(Vec::new(), None));
                continue;
            }
            Token::ArrayBegin => {
                open.push(Frame::Array(Vec::new()));
                continue;
            }
            Token::Key(key) => {
                if let Some(Frame::Object(_, pending)) = open.last_mut() {
                    *pending = Some(key);
                }
                continue;
            }
            Token::ObjectEnd => match open.pop() {
                Some(Frame::Object(entries, _)) => {
                    if has_repeated_key(&entries) {
                        return Err(Error::DuplicateField);
                    }
                    Value::Object(Object { entries })
                }
                // The scanner pairs every end with its begin.
                _ => return Err(Error::SyntaxError),
            },
            Token::ArrayEnd => match open.pop() {
                Some(Frame::Array(items)) => Value::Array(items),
                _ => return Err(Error::SyntaxError),
            },
            Token::String(s) => Value::String(s),
            Token::Number(n) => Value::Number(n),
            Token::True => Value::Bool(true),
            Token::False => Value::Bool(false),
            Token::Null => Value::Null,
            // Only after a whole value, which returns below.
            Token::End => return Err(Error::UnexpectedEndOfInput),
        };
        match open.last_mut() {
            None => {
                return match scanner.next()? {
                    Token::End => Ok(value),
                    _ => Err(Error::SyntaxError),
                };
            }
            Some(Frame::Array(items)) => items.push(value),
            Some(Frame::Object(entries, pending)) => match pending.take() {
                Some(key) => entries.push((key, value)),
                None => return Err(Error::SyntaxError),
            },
        }
    }
}

/// Whether `text` is one JSON value. Zig's `std.json.validate`: a repeated key is allowed here.
pub fn validate(text: &[u8]) -> bool {
    let mut scanner = Scanner::new(text);
    loop {
        match scanner.next() {
            Ok(Token::End) => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
    }
}

/// An open container while parsing: an array's items, or an object's members and the key that waits for its value.
enum Frame {
    Array(Vec<Value>),
    Object(Vec<(String, Value)>, Option<String>),
}

/// Zig checked each key as it came. A few keys are compared pairwise; more are sorted, so that a large object
/// costs no quadratic time.
fn has_repeated_key(entries: &[(String, Value)]) -> bool {
    if entries.len() <= 8 {
        for i in 0..entries.len() {
            for j in i + 1..entries.len() {
                if entries[i].0 == entries[j].0 {
                    return true;
                }
            }
        }
        return false;
    }
    let mut keys: Vec<&str> = Vec::with_capacity(entries.len());
    for (k, _) in entries {
        keys.push(k.as_str());
    }
    keys.sort();
    for i in 1..keys.len() {
        if keys[i - 1] == keys[i] {
            return true;
        }
    }
    false
}

enum Token {
    ObjectBegin,
    ObjectEnd,
    ArrayBegin,
    ArrayEnd,
    /// An object's key.
    Key(String),
    String(String),
    Number(String),
    True,
    False,
    Null,
    End,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Value,
    PostValue,
    ObjectStart,
    ObjectPostComma,
    ArrayStart,
}

/// Zig's `std.json.Scanner` over a complete input, one token at a time.
struct Scanner<'a> {
    input: &'a [u8],
    at: usize,
    state: State,
    /// The string just read was a key, so a `:` comes next.
    after_key: bool,
    /// The open containers: `true` for an object.
    open: Vec<bool>,
}

impl<'a> Scanner<'a> {
    fn new(input: &'a [u8]) -> Scanner<'a> {
        Scanner { input, at: 0, state: State::Value, after_key: false, open: Vec::new() }
    }

    fn peek(&self) -> Option<u8> {
        if self.at < self.input.len() { Some(self.input[self.at]) } else { None }
    }

    fn skip_whitespace(&mut self) {
        while let Some(c) = self.peek() {
            if c != b' ' && c != b'\t' && c != b'\r' && c != b'\n' {
                return;
            }
            self.at += 1;
        }
    }

    fn byte_after_whitespace(&mut self) -> Result<u8, Error> {
        self.skip_whitespace();
        match self.peek() {
            Some(c) => Ok(c),
            None => Err(Error::UnexpectedEndOfInput),
        }
    }

    fn next(&mut self) -> Result<Token, Error> {
        loop {
            match self.state {
                State::Value => {
                    let c = self.byte_after_whitespace()?;
                    return self.value(c);
                }
                State::PostValue => {
                    self.skip_whitespace();
                    let c = match self.peek() {
                        Some(c) => c,
                        None => {
                            return if self.open.is_empty() { Ok(Token::End) } else { Err(Error::UnexpectedEndOfInput) };
                        }
                    };
                    // Text after the document's value.
                    if self.open.is_empty() {
                        return Err(Error::SyntaxError);
                    }
                    if self.after_key {
                        self.after_key = false;
                        if c != b':' {
                            return Err(Error::SyntaxError);
                        }
                        self.at += 1;
                        self.state = State::Value;
                        continue;
                    }
                    match c {
                        b'}' => {
                            if self.open.pop() != Some(true) {
                                return Err(Error::SyntaxError);
                            }
                            self.at += 1;
                            return Ok(Token::ObjectEnd);
                        }
                        b']' => {
                            if self.open.pop() != Some(false) {
                                return Err(Error::SyntaxError);
                            }
                            self.at += 1;
                            return Ok(Token::ArrayEnd);
                        }
                        b',' => {
                            self.at += 1;
                            let in_object = self.open[self.open.len() - 1];
                            self.state = if in_object { State::ObjectPostComma } else { State::Value };
                            continue;
                        }
                        _ => return Err(Error::SyntaxError),
                    }
                }
                State::ObjectStart => {
                    let c = self.byte_after_whitespace()?;
                    if c == b'}' {
                        self.at += 1;
                        self.open.pop();
                        self.state = State::PostValue;
                        return Ok(Token::ObjectEnd);
                    }
                    return self.key(c);
                }
                State::ObjectPostComma => {
                    let c = self.byte_after_whitespace()?;
                    return self.key(c);
                }
                State::ArrayStart => {
                    let c = self.byte_after_whitespace()?;
                    if c == b']' {
                        self.at += 1;
                        self.open.pop();
                        self.state = State::PostValue;
                        return Ok(Token::ArrayEnd);
                    }
                    self.state = State::Value;
                }
            }
        }
    }

    fn key(&mut self, c: u8) -> Result<Token, Error> {
        if c != b'"' {
            return Err(Error::SyntaxError);
        }
        self.at += 1;
        let s = self.string()?;
        self.after_key = true;
        self.state = State::PostValue;
        Ok(Token::Key(s))
    }

    /// The value that starts with `c`, at `self.at`.
    fn value(&mut self, c: u8) -> Result<Token, Error> {
        match c {
            b'{' => {
                self.at += 1;
                self.open.push(true);
                self.state = State::ObjectStart;
                Ok(Token::ObjectBegin)
            }
            b'[' => {
                self.at += 1;
                self.open.push(false);
                self.state = State::ArrayStart;
                Ok(Token::ArrayBegin)
            }
            b'"' => {
                self.at += 1;
                let s = self.string()?;
                self.state = State::PostValue;
                Ok(Token::String(s))
            }
            b'-' | b'0'..=b'9' => {
                let n = self.number()?;
                self.state = State::PostValue;
                Ok(Token::Number(n))
            }
            b't' => {
                self.literal(b"true")?;
                self.state = State::PostValue;
                Ok(Token::True)
            }
            b'f' => {
                self.literal(b"false")?;
                self.state = State::PostValue;
                Ok(Token::False)
            }
            b'n' => {
                self.literal(b"null")?;
                self.state = State::PostValue;
                Ok(Token::Null)
            }
            _ => Err(Error::SyntaxError),
        }
    }

    fn literal(&mut self, word: &[u8]) -> Result<(), Error> {
        for &b in word {
            match self.peek() {
                Some(c) if c == b => self.at += 1,
                Some(_) => return Err(Error::SyntaxError),
                None => return Err(Error::UnexpectedEndOfInput),
            }
        }
        Ok(())
    }

    /// One or more digits must come next.
    fn digits(&mut self) -> Result<(), Error> {
        match self.peek() {
            Some(b'0'..=b'9') => {}
            Some(_) => return Err(Error::SyntaxError),
            None => return Err(Error::UnexpectedEndOfInput),
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.at += 1;
        }
        Ok(())
    }

    /// `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`. What follows is the next state's to judge, so `01`
    /// is the number `0` and then an error.
    fn number(&mut self) -> Result<String, Error> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        match self.peek() {
            Some(b'0') => self.at += 1,
            Some(b'1'..=b'9') => self.digits()?,
            Some(_) => return Err(Error::SyntaxError),
            None => return Err(Error::UnexpectedEndOfInput),
        }
        if self.peek() == Some(b'.') {
            self.at += 1;
            self.digits()?;
        }
        if self.peek() == Some(b'e') || self.peek() == Some(b'E') {
            self.at += 1;
            if self.peek() == Some(b'+') || self.peek() == Some(b'-') {
                self.at += 1;
            }
            self.digits()?;
        }
        let mut text = String::with_capacity(self.at - start);
        for &b in &self.input[start..self.at] {
            text.push(b as char);
        }
        Ok(text)
    }

    /// A string's content, after its opening quote, through its closing one.
    fn string(&mut self) -> Result<String, Error> {
        let mut bytes: Vec<u8> = Vec::new();
        loop {
            let c = match self.peek() {
                Some(c) => c,
                None => return Err(Error::UnexpectedEndOfInput),
            };
            self.at += 1;
            if c == b'"' {
                break;
            }
            if c == b'\\' {
                self.escape(&mut bytes)?;
            } else if c < 0x20 {
                // A bare control character.
                return Err(Error::SyntaxError);
            } else {
                bytes.push(c);
            }
        }
        // An escape writes whole characters, so the text is UTF-8 exactly when its raw bytes are, as Zig checked
        // byte by byte (no overlong form, no surrogate half, nothing past U+10FFFF).
        match String::from_utf8(bytes) {
            Ok(s) => Ok(s),
            Err(_) => Err(Error::SyntaxError),
        }
    }

    fn escape(&mut self, out: &mut Vec<u8>) -> Result<(), Error> {
        let c = match self.peek() {
            Some(c) => c,
            None => return Err(Error::UnexpectedEndOfInput),
        };
        self.at += 1;
        match c {
            b'"' | b'\\' | b'/' => out.push(c),
            b'b' => out.push(0x08),
            b'f' => out.push(0x0C),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'u' => {
                let first = self.hex4()?;
                let cp = if first >= 0xD800 && first <= 0xDBFF {
                    // A high surrogate half: the low half has to follow, also as `\u`.
                    self.expect(b'\\')?;
                    self.expect(b'u')?;
                    let second = self.hex4()?;
                    if second < 0xDC00 || second > 0xDFFF {
                        return Err(Error::SyntaxError);
                    }
                    0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
                } else if first >= 0xDC00 && first <= 0xDFFF {
                    return Err(Error::SyntaxError);
                } else {
                    first
                };
                push_utf8(out, cp);
            }
            _ => return Err(Error::SyntaxError),
        }
        Ok(())
    }

    fn expect(&mut self, b: u8) -> Result<(), Error> {
        match self.peek() {
            Some(c) if c == b => {
                self.at += 1;
                Ok(())
            }
            Some(_) => Err(Error::SyntaxError),
            None => Err(Error::UnexpectedEndOfInput),
        }
    }

    fn hex4(&mut self) -> Result<u32, Error> {
        let mut v: u32 = 0;
        for _ in 0..4 {
            let c = match self.peek() {
                Some(c) => c,
                None => return Err(Error::UnexpectedEndOfInput),
            };
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => return Err(Error::SyntaxError),
            };
            v = v * 16 + d as u32;
            self.at += 1;
        }
        Ok(v)
    }
}

/// UTF-8 of a scalar value (no surrogate half, at most U+10FFFF).
fn push_utf8(out: &mut Vec<u8>, cp: u32) {
    if cp < 0x80 {
        out.push(cp as u8);
    } else if cp < 0x800 {
        out.push(0xC0 | (cp >> 6) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    } else if cp < 0x10000 {
        out.push(0xE0 | (cp >> 12) as u8);
        out.push(0x80 | ((cp >> 6) & 0x3F) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    } else {
        out.push(0xF0 | (cp >> 18) as u8);
        out.push(0x80 | ((cp >> 12) & 0x3F) as u8);
        out.push(0x80 | ((cp >> 6) & 0x3F) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    }
}

const HEX: &[u8; 16] = b"0123456789abcdef";

/// `\u00XX` for a byte below 0x80, in lowercase as Zig's `{x:0>4}` and Python write it.
fn push_unicode_escape(out: &mut Vec<u8>, c: u8) {
    out.extend_from_slice(b"\\u00");
    out.push(HEX[(c >> 4) as usize]);
    out.push(HEX[(c & 0x0F) as usize]);
}

/// Python's `json.dumps(v, ensure_ascii=False)`: `, ` and `: ` separators, keys in document order. mote's
/// `chat.pyDumps`.
pub fn py_dumps(v: &Value, out: &mut Vec<u8>) {
    match v {
        Value::Null => out.extend_from_slice(b"null"),
        Value::Bool(true) => out.extend_from_slice(b"true"),
        Value::Bool(false) => out.extend_from_slice(b"false"),
        Value::Number(text) => match number(text) {
            Number::Float(f) => py_float(f, out),
            // Zig printed an `.integer` with `{d}`, which gives back a JSON integer's own text (JSON has no leading
            // zero or `+`, and `-0` is a float). A `.number_string` was its text.
            Number::Integer(_) | Number::Text => out.extend_from_slice(text.as_bytes()),
        },
        Value::String(s) => py_dumps_str(s.as_bytes(), out),
        Value::Array(items) => {
            out.push(b'[');
            for i in 0..items.len() {
                if i > 0 {
                    out.extend_from_slice(b", ");
                }
                py_dumps(&items[i], out);
            }
            out.push(b']');
        }
        Value::Object(o) => {
            out.push(b'{');
            let entries = o.entries();
            for i in 0..entries.len() {
                if i > 0 {
                    out.extend_from_slice(b", ");
                }
                py_dumps_str(entries[i].0.as_bytes(), out);
                out.extend_from_slice(b": ");
                py_dumps(&entries[i].1, out);
            }
            out.push(b'}');
        }
    }
}

/// A string as `py_dumps` writes it. Bytes from 0x80 up pass through as they are, valid UTF-8 or not, as in Zig.
pub fn py_dumps_str(s: &[u8], out: &mut Vec<u8>) {
    out.push(b'"');
    for &c in s {
        match c {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0C => out.extend_from_slice(b"\\f"),
            _ => {
                if c < 0x20 {
                    push_unicode_escape(out, c);
                } else {
                    out.push(c);
                }
            }
        }
    }
    out.push(b'"');
}

/// Python's float repr: the fewest digits that read back as `f`, in fixed notation for exponents in [-4, 16), else
/// as `d.ddde±XX`. `f` is finite. mote's `chat.pyFloat`, which started from Zig's `{e}`, as this starts from `{:e}`.
fn py_float(f: f64, out: &mut Vec<u8>) {
    let sci = format!("{:e}", f.abs()); // d[.ddd]e[-]x
    let bytes = sci.as_bytes();
    let mut e_at = 0;
    while e_at < bytes.len() && bytes[e_at] != b'e' {
        e_at += 1;
    }
    let exp: i32 = match sci[e_at + 1..].parse::<i32>() {
        Ok(exp) => exp,
        Err(_) => 0, // `{:e}` always writes a decimal exponent
    };
    let mut digits: Vec<u8> = Vec::with_capacity(e_at);
    for &c in &bytes[..e_at] {
        if c != b'.' {
            digits.push(c);
        }
    }
    // The fewest digits never end in a zero, but for 0 itself. Zig's `{e}` and Rust's `{:e}` both write it so; this
    // only keeps the layout below right if a formatter wrote `1.0e2`.
    while digits.len() > 1 && digits[digits.len() - 1] == b'0' {
        digits.pop();
    }
    let n = digits.len();
    if f.is_sign_negative() {
        out.push(b'-');
    }
    if exp < -4 || exp >= 16 {
        out.push(digits[0]);
        if n > 1 {
            out.push(b'.');
            out.extend_from_slice(&digits[1..n]);
        }
        out.push(b'e');
        out.push(if exp < 0 { b'-' } else { b'+' });
        let magnitude = exp.unsigned_abs();
        if magnitude < 10 {
            out.push(b'0');
        }
        out.extend_from_slice(magnitude.to_string().as_bytes());
    } else if exp < 0 {
        out.extend_from_slice(b"0.");
        for _ in 0..(-exp - 1) {
            out.push(b'0');
        }
        out.extend_from_slice(&digits[..n]);
    } else {
        let int_digits = (exp + 1) as usize;
        for i in 0..int_digits {
            out.push(if i < n { digits[i] } else { b'0' });
        }
        out.push(b'.');
        if n > int_digits {
            out.extend_from_slice(&digits[int_digits..n]);
        } else {
            out.push(b'0');
        }
    }
}

/// A JSON string of any bytes: control characters and DEL as `\u00XX`, and each byte that starts no valid UTF-8
/// character as U+FFFD. mote's `http.jsonString`, which the server and the agent use.
pub fn write_string(out: &mut Vec<u8>, s: &[u8]) {
    out.push(b'"');
    let mut i = 0;
    while i < s.len() {
        let ch = s[i];
        if ch < 0x80 {
            match ch {
                b'"' => out.extend_from_slice(b"\\\""),
                b'\\' => out.extend_from_slice(b"\\\\"),
                b'\n' => out.extend_from_slice(b"\\n"),
                b'\r' => out.extend_from_slice(b"\\r"),
                b'\t' => out.extend_from_slice(b"\\t"),
                _ => {
                    if ch < 0x20 || ch == 0x7F {
                        push_unicode_escape(out, ch);
                    } else {
                        out.push(ch);
                    }
                }
            }
            i += 1;
            continue;
        }
        let n = sequence_length(ch);
        if n != 0 && i + n <= s.len() && std::str::from_utf8(&s[i..i + n]).is_ok() {
            out.extend_from_slice(&s[i..i + n]);
            i += n;
        } else {
            out.extend_from_slice("\u{FFFD}".as_bytes());
            i += 1;
        }
    }
    out.push(b'"');
}

/// The length that a UTF-8 lead byte announces, 0 for a byte that leads nothing. Zig's
/// `std.unicode.utf8ByteSequenceLength`.
pub fn sequence_length(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first & 0xE0 == 0xC0 {
        2
    } else if first & 0xF0 == 0xE0 {
        3
    } else if first & 0xF8 == 0xF0 {
        4
    } else {
        0
    }
}
