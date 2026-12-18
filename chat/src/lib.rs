//! The Qwen4 chat protocol, straight to token ids: a port of the release's encoding_qwen4.py (`Qwen4ChatEncoder`),
//! not a string template. Scaffolding is tokenized with control tokens recognized, message data without, and every
//! segment boundary is a tokenizer boundary, exactly as the reference tokenizes its segment list. Ported from
//! mote's src/chat.zig.

#[cfg(test)]
mod tests;

use std::cmp::min;

use json::Value;
use tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Xhigh,
    High,
    Low,
    Off,
}

impl Effort {
    /// The effort that a name gives, as Zig's `std.meta.stringToEnum(Effort, name)`.
    pub fn from_name(name: &str) -> Option<Effort> {
        match name {
            "xhigh" => Some(Effort::Xhigh),
            "high" => Some(Effort::High),
            "low" => Some(Effort::Low),
            "off" => Some(Effort::Off),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadMessage,
    UnsupportedContent,
    BadToolArguments,
    /// The tokenizer's `UnknownByte` or `MissingControlToken`. Zig's error set merged their names into this one.
    Tokenizer(tokenizer::Error),
}

impl Error {
    /// The name that Zig's `@errorName` gave.
    pub fn name(self) -> &'static str {
        match self {
            Error::BadMessage => "BadMessage",
            Error::UnsupportedContent => "UnsupportedContent",
            Error::BadToolArguments => "BadToolArguments",
            Error::Tokenizer(e) => match e {
                tokenizer::Error::MissingTokenizer => "MissingTokenizer",
                tokenizer::Error::UnsupportedTokenizer => "UnsupportedTokenizer",
                tokenizer::Error::BadToken => "BadToken",
                tokenizer::Error::MissingControlToken => "MissingControlToken",
                tokenizer::Error::UnknownByte => "UnknownByte",
            },
        }
    }
}

const IMAGE_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

pub struct Renderer<'a> {
    pub tok: &'a Tokenizer,
    pub out: &'a mut Vec<u32>,
    /// Every image part in prompt order (its `image_url` / `image` value), for the vision splice.
    pub images: Option<&'a mut Vec<Value>>,
}

/// A piece of a message's content: data text, or (`special`) the image marker.
#[derive(Clone, Copy)]
struct Seg<'m> {
    text: &'m [u8],
    special: bool,
}

impl<'a> Renderer<'a> {
    fn encode(&mut self, text: &[u8], special: bool) -> Result<(), Error> {
        match self.tok.encode(text, special, &mut *self.out) {
            Ok(()) => Ok(()),
            Err(e) => Err(Error::Tokenizer(e)),
        }
    }

    /// Scaffolding: control tokens recognized.
    fn sp(&mut self, text: &str) -> Result<(), Error> {
        self.encode(text.as_bytes(), true)
    }

    /// Data: control-token look-alikes stay plain text.
    fn dt(&mut self, text: &[u8]) -> Result<(), Error> {
        self.encode(text, false)
    }

    /// The whole conversation, then the generation prompt (an open think block, closed when thinking is off).
    pub fn render(&mut self, messages: &[Value], tools: &[Value], effort: Effort) -> Result<(), Error> {
        let order = reorder_tool_results(messages)?;

        // The effort instruction is always the first system turn, and the tools render inside it.
        self.sp("<|im_start|>system\n")?;
        let instruction = match effort {
            Effort::Xhigh => "Reasoning effort is set to xhigh.",
            Effort::High => "Reasoning effort is set to high.",
            Effort::Low => "Reasoning effort is set to low.",
            Effort::Off => "Reasoning effort is set to off.",
        };
        self.dt(instruction.as_bytes())?;
        if !tools.is_empty() {
            self.sp("\n\n")?;
            self.tools_block(tools)?;
        }
        self.sp("<|im_end|>\n")?;

        for m in order {
            let role = match role_of(m) {
                Some(role) => role,
                None => return Err(Error::BadMessage),
            };
            let body = field(m, "content");
            match role {
                Role::System => {
                    self.sp("<|im_start|>system\n")?;
                    self.content(body)?;
                    self.sp("<|im_end|>\n")?;
                }
                Role::User => {
                    self.sp("<|im_start|>user\n")?;
                    self.content(body)?;
                    self.sp("<|im_end|>\n")?;
                }
                Role::Tool => {
                    self.sp("<|im_start|>tool\n")?;
                    self.content(body)?;
                    self.sp("\n<|im_end|>\n")?;
                }
                Role::Assistant => self.assistant(m)?,
            }
        }

        self.sp("<|im_start|>assistant\n")?;
        self.sp("<think>")?;
        if effort == Effort::Off {
            self.sp("</think>")?;
        }
        Ok(())
    }

    /// A message's content, emitted.
    fn content(&mut self, c: Option<&Value>) -> Result<(), Error> {
        let segs = self.segments(c)?;
        for s in &segs {
            self.encode(s.text, s.special)?;
        }
        Ok(())
    }

    /// A message's content as segments: a string, or parts (text as data, an image as its three control tokens).
    /// Zig emitted them as it went, or collected them for an assistant turn; the tokens are the same.
    fn segments<'m>(&mut self, c: Option<&'m Value>) -> Result<Vec<Seg<'m>>, Error> {
        let mut segs: Vec<Seg<'m>> = Vec::new();
        let v = match c {
            Some(v) => v,
            None => return Ok(segs),
        };
        match v {
            Value::Null => {}
            Value::String(s) => push_seg(&mut segs, s.as_bytes(), false),
            Value::Array(parts) => {
                for part in parts {
                    match part {
                        Value::String(s) => push_seg(&mut segs, s.as_bytes(), false),
                        Value::Object(_) => {
                            let ty = match str_of(field(part, "type")) {
                                Some(ty) => ty,
                                None => return Err(Error::UnsupportedContent),
                            };
                            if ty == "text" {
                                push_seg(&mut segs, str_of(field(part, "text")).unwrap_or("").as_bytes(), false);
                            } else if ty == "image_url" || ty == "image" {
                                // As in Zig, a part with no value under its type is refused only when images are
                                // collected.
                                if let Some(list) = &mut self.images {
                                    match field(part, ty) {
                                        Some(image) => list.push(image.clone()),
                                        None => return Err(Error::UnsupportedContent),
                                    }
                                }
                                push_seg(&mut segs, IMAGE_MARKER.as_bytes(), true);
                            } else {
                                return Err(Error::UnsupportedContent);
                            }
                        }
                        _ => return Err(Error::UnsupportedContent),
                    }
                }
            }
            _ => return Err(Error::UnsupportedContent),
        }
        Ok(segs)
    }

    fn assistant(&mut self, m: &Value) -> Result<(), Error> {
        self.sp("<|im_start|>assistant\n")?;
        let mut block = self.segments(field(m, "content"))?;
        // Only the outer data-text boundaries of the content are canonicalized, up to the first image: a turn
        // generated with leading or trailing whitespace re-encodes to the tokens the cache keyed on.
        for k in 0..block.len() {
            if block[k].special {
                break;
            }
            block[k].text = py_strip(block[k].text, Side::Left);
            if !block[k].text.is_empty() {
                break;
            }
        }
        let mut i = block.len();
        while i > 0 {
            let k = i - 1;
            if !block[k].text.is_empty() {
                if block[k].special {
                    break;
                }
                block[k].text = py_strip(block[k].text, Side::Right);
                if !block[k].text.is_empty() {
                    break;
                }
            }
            i -= 1;
        }

        // Every historical assistant turn has exactly one tight think block, empty when there was no reasoning.
        self.sp("<think>")?;
        let reasoning = reasoning_text(field(m, "reasoning_content").or(field(m, "reasoning")));
        self.dt(py_strip(py_strip(&reasoning, Side::Left), Side::Right))?;
        self.sp("</think>")?;
        for s in &block {
            self.encode(s.text, s.special)?;
        }

        if let Some(Value::Array(tcs)) = field(m, "tool_calls") {
            for tc in tcs {
                let f = match field(tc, "function") {
                    Some(fv) => {
                        if fv.as_object().is_some() {
                            fv
                        } else {
                            tc
                        }
                    }
                    None => tc,
                };
                // The whole body is one data segment: its ids are those of tokenizing the rendered text in one go.
                let mut body: Vec<u8> = Vec::new();
                body.extend_from_slice(b"<function=");
                body.extend_from_slice(str_of(field(f, "name")).unwrap_or("").as_bytes());
                body.extend_from_slice(b">\n");
                write_parameters(&mut body, field(f, "arguments"))?;
                body.extend_from_slice(b"</function>\n");
                self.sp("<tool_call>\n")?;
                self.dt(&body)?;
                self.sp("</tool_call>")?;
            }
        }
        self.sp("<|im_end|>")?;
        self.sp("\n")
    }

    fn tools_block(&mut self, tools: &[Value]) -> Result<(), Error> {
        self.sp(concat!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        ))?;
        for t in tools {
            let mut text: Vec<u8> = Vec::new();
            // {"type": "function", "function": ...}, a bare function schema wrapped the same way.
            let function = t.get("function");
            let typed = function.is_some() && str_of(t.get("type")) == Some("function");
            if typed {
                json::py_dumps(t, &mut text);
            } else {
                text.extend_from_slice(b"{\"type\": \"function\", \"function\": ");
                match function {
                    Some(f) => json::py_dumps(f, &mut text),
                    None => json::py_dumps(t, &mut text),
                }
                text.push(b'}');
            }
            self.dt(&text)?;
            self.sp("\n")?;
        }
        self.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n")?;
        self.sp("<tool_call>\n")?;
        self.dt(b"<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")?;
        self.sp("</tool_call>")
    }
}

fn push_seg<'m>(segs: &mut Vec<Seg<'m>>, text: &'m [u8], special: bool) {
    if !text.is_empty() {
        segs.push(Seg { text, special });
    }
}

/// A tool call's arguments as `<parameter=key>\nvalue\n</parameter>\n` each, in order: a JSON string (OpenAI), an
/// object, or a list of objects. Zig's `argumentPairs` and the loop over its pairs.
fn write_parameters(body: &mut Vec<u8>, v: Option<&Value>) -> Result<(), Error> {
    match v {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) => {
            let text = py_strip(py_strip(s.as_bytes(), Side::Left), Side::Right);
            if text.is_empty() {
                return Ok(());
            }
            match json::parse(text) {
                Ok(parsed) => write_pairs(body, &parsed),
                Err(_) => Err(Error::BadToolArguments),
            }
        }
        Some(args) => write_pairs(body, args),
    }
}

fn write_pairs(body: &mut Vec<u8>, args: &Value) -> Result<(), Error> {
    match args {
        Value::Object(o) => {
            for (k, val) in o.entries() {
                write_parameter(body, k, val);
            }
        }
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::Object(o) => {
                        for (k, val) in o.entries() {
                            write_parameter(body, k, val);
                        }
                    }
                    _ => return Err(Error::BadToolArguments),
                }
            }
        }
        _ => return Err(Error::BadToolArguments),
    }
    Ok(())
}

fn write_parameter(body: &mut Vec<u8>, key: &str, value: &Value) {
    body.extend_from_slice(b"<parameter=");
    body.extend_from_slice(key.as_bytes());
    body.extend_from_slice(b">\n");
    // A string verbatim, anything else as Python's json.dumps writes it.
    match value {
        Value::String(s) => body.extend_from_slice(s.as_bytes()),
        _ => json::py_dumps(value, body),
    }
    body.extend_from_slice(b"\n</parameter>\n");
}

/// A tool call as the API returns it: `arguments` is the text of a JSON object. Both are the model's bytes, which
/// need not be UTF-8.
#[derive(Clone, Debug)]
pub struct Call {
    pub name: Vec<u8>,
    pub arguments: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Reasoning,
    Content,
    Call,
}

/// A reply's tokens split into reasoning, content and tool calls: the inverse of `Renderer::assistant`. Text lands in
/// `reasoning` and `content` once it is final, so a stream can send whatever is new after each token: a segment's
/// outer whitespace never is (the renderer strips it too), nor a tail that may yet turn into a stop sequence or
/// complete a UTF-8 character.
pub struct Parser<'a> {
    tok: &'a Tokenizer,
    /// The request's tools: their schemas type the parameters of a call.
    tools: &'a [Value],
    stops: &'a [Vec<u8>],
    pub reasoning: Vec<u8>,
    pub content: Vec<u8>,
    pub calls: Vec<Call>,
    /// A stop sequence ended the content.
    pub stopped: bool,
    mode: Mode,
    /// The open segment's text that is not final yet; of a call, its whole body.
    held: Vec<u8>,
    /// Nothing of the open segment is out yet: its leading whitespace still drops.
    fresh: bool,
    think: u32,
    think_end: u32,
    call: u32,
    call_end: u32,
}

impl<'a> Parser<'a> {
    /// `thinking`: the prompt ended in an open think block.
    pub fn new(tok: &'a Tokenizer, tools: &'a [Value], stops: &'a [Vec<u8>], thinking: bool) -> Result<Parser<'a>, Error> {
        Ok(Parser {
            tok,
            tools,
            stops,
            reasoning: Vec::new(),
            content: Vec::new(),
            calls: Vec::new(),
            stopped: false,
            mode: if thinking { Mode::Reasoning } else { Mode::Content },
            held: Vec::new(),
            fresh: true,
            think: special(tok, "<think>")?,
            think_end: special(tok, "</think>")?,
            call: special(tok, "<tool_call>")?,
            call_end: special(tok, "</tool_call>")?,
        })
    }

    pub fn feed(&mut self, token: u32) {
        if token != self.think && token != self.think_end && token != self.call && token != self.call_end {
            let tok = self.tok;
            self.held.extend_from_slice(&tok.tokens()[token as usize]);
            if self.mode != Mode::Call {
                self.commit(false);
            }
            return;
        }
        // A control token closes the open segment and opens the next.
        if self.mode != Mode::Call {
            self.commit(true);
        } else if token == self.call_end {
            self.finish_call();
        }
        self.held.clear();
        self.fresh = true;
        self.mode = if token == self.think {
            Mode::Reasoning
        } else if token == self.call {
            Mode::Call
        } else {
            Mode::Content
        };
    }

    /// The reply is over: what was held back for more text is final now. An unclosed call is dropped.
    pub fn finish(&mut self) {
        if self.mode != Mode::Call {
            self.commit(true);
        }
    }

    /// Moves what is final of the held text out; all of it (but trailing whitespace) when the segment is `over`.
    fn commit(&mut self, over: bool) {
        let start = if self.fresh { self.held.len() - py_strip(&self.held, Side::Left).len() } else { 0 };
        let text = &self.held[start..];
        let mut n = utf8_ready(text);
        let mut keep = over;
        if self.mode == Mode::Content {
            let stops = self.stops;
            for stop in stops {
                if stop.is_empty() {
                    continue;
                }
                if let Some(at) = find(text, stop, 0) {
                    n = min(n, at);
                    self.stopped = true;
                    keep = true;
                } else if !over {
                    // A tail that begins a stop sequence waits for the rest of it.
                    let mut k = min(stop.len() - 1, text.len());
                    while k > 0 && !text.ends_with(&stop[..k]) {
                        k -= 1;
                    }
                    n = min(n, text.len() - k);
                }
            }
        }
        n = py_strip(&text[..n], Side::Right).len();
        if self.mode == Mode::Reasoning {
            self.reasoning.extend_from_slice(&text[..n]);
        } else {
            self.content.extend_from_slice(&text[..n]);
        }
        if n > 0 {
            self.fresh = false;
        }
        // What stays held: nothing once the segment is over or stopped, else what follows the part moved out.
        let from = if keep { self.held.len() } else { start + n };
        let len = self.held.len();
        for i in from..len {
            self.held[i - from] = self.held[i];
        }
        self.held.truncate(len - from);
    }

    fn finish_call(&mut self) {
        let call = parse_call(&self.held, self.tools);
        if let Some(call) = call {
            self.calls.push(call);
        }
    }
}

fn special(tok: &Tokenizer, text: &str) -> Result<u32, Error> {
    match tok.special(text.as_bytes()) {
        Ok(id) => Ok(id),
        Err(e) => Err(Error::Tokenizer(e)),
    }
}

/// The held body, `<function=name>` then `<parameter=key>\nvalue\n</parameter>` each, as a call. A value is a string
/// where the tool's schema says so (and a boolean where it says that: the model writes Python's `True` as readily
/// as JSON's), else whatever JSON it reads as, else a string. Zig's `Parser.finishCall`.
fn parse_call(body: &[u8], tools: &[Value]) -> Option<Call> {
    let open = b"<function=";
    let param = b"<parameter=";
    let close = b"</parameter>";
    let at = find(body, open, 0)?;
    let name_end = find_byte(body, at, b'>')?;
    let name = py_strip(py_strip(&body[at + open.len()..name_end], Side::Left), Side::Right).to_vec();
    let mut args: Vec<u8> = Vec::new();
    args.push(b'{');
    let mut rest = &body[name_end + 1..];
    while let Some(start) = find(rest, param, 0) {
        let key_end = match find_byte(rest, start, b'>') {
            Some(key_end) => key_end,
            None => break,
        };
        let key = py_strip(py_strip(&rest[start + param.len()..key_end], Side::Left), Side::Right);
        let end = find(rest, close, key_end).unwrap_or(rest.len());
        // The format's own newlines around the value are not the value's.
        let mut value = &rest[key_end + 1..end];
        if value.starts_with(b"\n") {
            value = &value[1..];
        }
        if value.ends_with(b"\n") {
            value = &value[..value.len() - 1];
        }
        if args.len() > 1 {
            args.push(b',');
        }
        json::py_dumps_str(key, &mut args);
        args.push(b':');
        let ty = declared(tools, &name, key).unwrap_or("");
        let truth = if value.eq_ignore_ascii_case(b"true") {
            Some(true)
        } else if value.eq_ignore_ascii_case(b"false") {
            Some(false)
        } else {
            None
        };
        if ty == "boolean" && truth.is_some() {
            args.extend_from_slice(if truth == Some(true) { "true".as_bytes() } else { "false".as_bytes() });
        } else if ty != "string" && json::validate(value) {
            args.extend_from_slice(value);
        } else {
            json::py_dumps_str(value, &mut args);
        }
        rest = &rest[min(end + close.len(), rest.len())..];
    }
    args.push(b'}');
    Some(Call { name, arguments: args })
}

/// The JSON type that tool `name` declares for parameter `key`: of several, "string" if it is one, else the first.
fn declared<'t>(tools: &'t [Value], name: &[u8], key: &[u8]) -> Option<&'t str> {
    for t in tools {
        let f = function_of(t);
        if str_of(field(f, "name")).unwrap_or("").as_bytes() != name {
            continue;
        }
        let props = field(field(f, "parameters")?, "properties")?;
        let ty = field(props.as_object()?.get_bytes(key)?, "type")?;
        return match ty {
            Value::Array(items) => {
                for item in items {
                    if item.as_str() == Some("string") {
                        return Some("string");
                    }
                }
                if items.is_empty() { None } else { items[0].as_str() }
            }
            _ => ty.as_str(),
        };
    }
    None
}

/// A tool's function: its `function` member if that is an object, else the tool itself.
fn function_of(t: &Value) -> &Value {
    match field(t, "function") {
        Some(fv) => {
            if fv.as_object().is_some() {
                fv
            } else {
                t
            }
        }
        None => t,
    }
}

/// How many leading bytes of `s` hold whole UTF-8 characters: all but a trailing incomplete sequence, which the
/// next token may complete.
fn utf8_ready(s: &[u8]) -> usize {
    let mut back = 0;
    while back < 3 && back < s.len() {
        let ch = s[s.len() - 1 - back];
        if ch & 0xC0 == 0x80 {
            // a continuation byte: its lead is further back
            back += 1;
            continue;
        }
        let need = json::sequence_length(ch);
        if need == 0 {
            return s.len();
        }
        return if need > back + 1 { s.len() - 1 - back } else { s.len() };
    }
    s.len()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

fn role_of(m: &Value) -> Option<Role> {
    match str_of(field(m, "role"))? {
        "developer" | "system" => Some(Role::System),
        "user" => Some(Role::User),
        "assistant" => Some(Role::Assistant),
        "tool" => Some(Role::Tool),
        _ => None,
    }
}

fn field<'v>(v: &'v Value, key: &str) -> Option<&'v Value> {
    v.get(key)
}

fn str_of(v: Option<&Value>) -> Option<&str> {
    match v {
        Some(Value::String(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// `reasoning_content` as the think block's inner text: a string, or parts whose text is concatenated.
fn reasoning_text(v: Option<&Value>) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    match v {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => out.extend_from_slice(s.as_bytes()),
        Some(Value::Array(parts)) => {
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.extend_from_slice(s.as_bytes());
                } else if p.as_object().is_some()
                    && (field(p, "type").is_none() || str_of(field(p, "type")).unwrap_or("") == "text")
                {
                    out.extend_from_slice(str_of(field(p, "text")).unwrap_or("").as_bytes());
                } else {
                    json::py_dumps(p, &mut out);
                }
            }
        }
        Some(x) => json::py_dumps(x, &mut out),
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

/// Python's str.strip on one side: the characters `str.isspace` accepts. It stops at a byte that is no UTF-8.
fn py_strip(s: &[u8], side: Side) -> &[u8] {
    let mut lo: usize = 0;
    let mut hi: usize = s.len();
    if side == Side::Left {
        while lo < hi {
            let n = json::sequence_length(s[lo]);
            if n == 0 || lo + n > hi {
                break;
            }
            match decode(&s[lo..lo + n]) {
                Some(cp) => {
                    if !py_space(cp) {
                        break;
                    }
                }
                None => break,
            }
            lo += n;
        }
    } else {
        while hi > lo {
            let mut at = hi - 1;
            while at > lo && s[at] & 0xC0 == 0x80 {
                at -= 1;
            }
            let n = json::sequence_length(s[at]);
            if n == 0 || at + n != hi {
                break;
            }
            match decode(&s[at..hi]) {
                Some(cp) => {
                    if !py_space(cp) {
                        break;
                    }
                }
                None => break,
            }
            hi = at;
        }
    }
    &s[lo..hi]
}

/// The one character that `bytes` encode, as Zig's `std.unicode.utf8Decode` (which refuses what UTF-8 does).
fn decode(bytes: &[u8]) -> Option<u32> {
    match std::str::from_utf8(bytes) {
        Ok(text) => match text.chars().next() {
            Some(c) => Some(c as u32),
            None => None,
        },
        Err(_) => None,
    }
}

fn py_space(cp: u32) -> bool {
    match cp {
        0x09..=0x0D | 0x1C..=0x20 | 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000 => {
            true
        }
        _ => false,
    }
}

/// Each run of consecutive tool messages in the order of the preceding assistant's tool_calls, matched by
/// `tool_call_id`; a run with a missing or unknown id keeps its input order.
fn reorder_tool_results(messages: &[Value]) -> Result<Vec<&Value>, Error> {
    let mut out: Vec<&Value> = Vec::with_capacity(messages.len());
    for m in messages {
        out.push(m);
    }
    let mut calls: Option<&Value> = None;
    let mut i = 0;
    while i < out.len() {
        let role = match role_of(out[i]) {
            Some(role) => role,
            None => return Err(Error::BadMessage),
        };
        if role == Role::Assistant {
            calls = field(out[i], "tool_calls");
        }
        if role != Role::Tool {
            i += 1;
            continue;
        }
        let mut end = i;
        while end < out.len() {
            match role_of(out[end]) {
                Some(Role::Tool) => end += 1,
                Some(_) => break,
                None => return Err(Error::BadMessage),
            }
        }
        let mut pos: Vec<usize> = Vec::with_capacity(end - i);
        let mut resolved = true;
        for k in i..end {
            let id = field(out[k], "tool_call_id").or(field(out[k], "id"));
            match call_position(calls, id) {
                Some(p) => pos.push(p),
                None => {
                    resolved = false;
                    break;
                }
            }
        }
        // A stable insertion sort by call position: runs are a handful of messages.
        if resolved {
            for j in 1..pos.len() {
                let mut k = j;
                while k > 0 && pos[k - 1] > pos[k] {
                    pos.swap(k - 1, k);
                    out.swap(i + k - 1, i + k);
                    k -= 1;
                }
            }
        }
        i = end;
    }
    Ok(out)
}

/// Position of the first call whose id is `id` in an assistant's tool_calls.
fn call_position(calls: Option<&Value>, id: Option<&Value>) -> Option<usize> {
    let want = str_of(id)?;
    let list = calls?.as_array()?;
    for i in 0..list.len() {
        if let Some(have) = str_of(field(&list[i], "id")) {
            if have == want {
                return Some(i);
            }
        }
    }
    None
}

/// The first `needle` in `hay` at or after `from`. Zig's `std.mem.indexOfPos`.
fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Zig's `std.mem.indexOfScalarPos`.
fn find_byte(hay: &[u8], from: usize, byte: u8) -> Option<usize> {
    let mut i = from;
    while i < hay.len() {
        if hay[i] == byte {
            return Some(i);
        }
        i += 1;
    }
    None
}
