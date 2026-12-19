//! A bare coding agent in this terminal, on the engine in this process. Its tools are pi's four (read, bash, edit,
//! write: their descriptions, parameters and replies) and its system prompt is pi's, less what is pi's own. The
//! conversation is a JSON array of OpenAI messages, rendered whole for every reply: the prefix cache makes that the
//! new tokens' work. On a terminal the messages are typed in a box at its bottom (`tui`); elsewhere a line of
//! stdin is one. Ported from mote's src/agent.zig.
//!
//! mote caught SIGINT with a handler. A Rattle function can't be one, so `listen` subscribes to SIGINT and SIGWINCH
//! through `std::signal::Signals` (before any thread starts) and a thread reads them: Ctrl-C at the prompt ends the
//! program, as mote's handler did, and during a reply or a command sets `INTERRUPTED`.

pub mod tui;

#[cfg(test)]
mod tests;

use std::signal::{Signal, Signals};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use chat::{Effort, Parser, Renderer};
use json::{write_string, Value};
use model::sample::{Rng, Sampler};
use server::{field, number, Fault, Server};

/// What a tool's reply holds at most: of a file its first lines, of a command's output its last.
const MAX_LINES: usize = 2000;
const MAX_BYTES: usize = 50 << 10;

/// A conversation over this share of the context is summarized before the next reply (`/compact` does it at once).
const COMPACT_AT: f64 = 0.75;
const SUMMARIZE: &str = "Summarize this conversation so that the work can go on from the summary alone: what the user asked for, what has been done (files read, changed or created, commands run and what came of them), decisions and findings, where things stand, and what is left to do. Keep exact file paths, names and anything else needed to continue. Write only the summary.";
const SUMMARIZED: &str = "The conversation so far, summarized (earlier messages were dropped to make room):\n\n";

/// The system prompt, the working directory between these two halves.
const SYSTEM_BEFORE: &str = concat!(
    "You are a coding assistant running inside Mote, a coding agent harness. Help users inspect files, run commands, and modify code.\n",
    "\n",
    "<tools>\n",
    "- read: Read file contents\n",
    "- bash: Execute bash commands (ls, grep, find, etc.)\n",
    "- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call\n",
    "- write: Create or overwrite files\n",
    "</tools>\n",
    "\n",
    "<rules>\n",
    "- Use bash for file operations like ls, rg, find\n",
    "- Use read to examine files instead of cat or sed.\n",
    "- Use edit for targeted changes. Batch changes to one file in a single call.\n",
    "- Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.\n",
    "- Use write only for new files or complete rewrites.\n",
    "- Be concise in your responses\n",
    "- Show file paths clearly when working with files\n",
    "</rules>\n",
    "\n",
    "<cwd>\n",
);
const SYSTEM_AFTER: &str = "\n</cwd>";

const TOOLS_JSON: &str = concat!(
    r#"[{"type":"function","function":{"name":"read","description":"Read the contents of a file. Output is truncated to 2000 lines or 50KB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file to read (relative or absolute)"},"offset":{"type":"number","description":"Line number to start reading from (1-indexed)"},"limit":{"type":"number","description":"Maximum number of lines to read"}},"required":["path"]}}},"#,
    "\n",
    r#"{"type":"function","function":{"name":"bash","description":"Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.","parameters":{"type":"object","properties":{"command":{"type":"string","description":"Shell command to execute"},"timeout":{"type":"number","description":"Timeout in seconds (optional, no default timeout)"}},"required":["command"]}}},"#,
    "\n",
    r#"{"type":"function","function":{"name":"edit","description":"Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file to edit (relative or absolute)"},"edits":{"type":"array","items":{"type":"object","properties":{"oldText":{"type":"string","description":"Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call."},"newText":{"type":"string","description":"Replacement text for this targeted edit."}},"required":["oldText","newText"]},"description":"One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead."}},"required":["path","edits"]}}},"#,
    "\n",
    r#"{"type":"function","function":{"name":"write","description":"Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file to write (relative or absolute)"},"content":{"type":"string","description":"Content to write to the file"}},"required":["path","content"]}}}]"#,
);

/// Ctrl-C stops the reply or the command under way; at the prompt it quits.
static BUSY: AtomicBool = AtomicBool::new(false);
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// What ends the agent. The names are Zig's.
#[derive(Debug)]
pub enum Error {
    NoWorkingDirectory,
    Json(json::Error),
    Fault(Fault),
}

impl Error {
    pub fn name(&self) -> String {
        match self {
            Error::NoWorkingDirectory => "NoWorkingDirectory".to_string(),
            Error::Json(e) => format!("{:?}", e),
            Error::Fault(f) => f.name(),
        }
    }
}

fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

/// Takes Ctrl-C and the window's changes from here on. It has to come before any thread starts (`Signals::new`
/// fails after one has), so before the pack search, the loading line and the model. If it fails, the signals keep
/// their usual effect: Ctrl-C ends the program at once.
pub fn listen() {
    let signals = match Signals::new(&[Signal::Interrupt, Signal::WindowChange]) {
        Ok(signals) => signals,
        Err(_) => return,
    };
    let _ = std::thread::Builder::new().spawn(move || watch(signals));
}

fn watch(signals: Signals) {
    loop {
        match signals.wait() {
            Ok(Signal::Interrupt) => {
                if !BUSY.load(Ordering::Relaxed) {
                    tui::close();
                    sys::exit_now(130);
                }
                INTERRUPTED.store(true, Ordering::Relaxed);
            }
            Ok(Signal::WindowChange) => tui::resized(),
            Ok(_) => {}
            Err(_) => return,
        }
    }
}

/// Before the model loads: the box, where there is a terminal, and a greeting. `pack` names the model.
pub fn greet(pack: &[u8]) {
    tui::open(pack);
    sys::out(b"Welcome to Mote\n");
}

fn say(parts: &[&[u8]]) {
    for part in parts {
        sys::out(part);
    }
}

/// Talks with whoever is at stdin until it ends.
pub fn run(server: &Server, pack: &[u8]) -> Result<(), Error> {
    let cwd: Vec<u8> = match std::env::current_dir() {
        Ok(dir) => dir.as_path().as_os_str().as_encoded_bytes().to_vec(),
        Err(_) => return Err(Error::NoWorkingDirectory),
    };
    let tty = sys::is_terminal(1);
    let tools_doc = match json::parse(TOOLS_JSON.as_bytes()) {
        Ok(doc) => doc,
        Err(e) => return Err(Error::Json(e)),
    };
    let tools: &[Value] = match tools_doc.as_array() {
        Some(items) => items,
        None => &[],
    };
    let mut agent = Agent {
        server,
        pack: pack.to_vec(),
        tools,
        messages: Vec::new(),
        head: 0,
        turns: 0,
        calls: 0,
        tokens: 0,
        floor: 0,
        prefill: 0.0,
        speed: 0.0,
        dim: if tty { "\x1b[2m" } else { "" },
        bold: if tty { "\x1b[1m" } else { "" },
        plain: if tty { "\x1b[0m" } else { "" },
    };
    let mut system: Vec<u8> = Vec::new();
    system.extend_from_slice(SYSTEM_BEFORE.as_bytes());
    system.extend_from_slice(&cwd);
    system.extend_from_slice(SYSTEM_AFTER.as_bytes());
    agent.messages.extend_from_slice(b"[{\"role\":\"system\",\"content\":");
    write_string(&mut agent.messages, &system);
    agent.messages.push(b'}');
    agent.head = agent.messages.len();
    let mut hello: Vec<u8> = Vec::new();
    hello.extend_from_slice(pack);
    hello.extend_from_slice(b" in ");
    hello.extend_from_slice(&cwd);
    hello.extend_from_slice(format!(", {}k token context\n", server.ctx / 1000).as_bytes());
    if tui::on() {
        hello.extend_from_slice(b"Ctrl-J breaks a line, ");
    }
    hello.extend_from_slice(b"Ctrl-C stops a reply, Ctrl-D quits, /compact summarizes the conversation.\n");
    sys::out(&hello);
    loop {
        let on = tui::on();
        if !on {
            sys::out(b"\n> ");
        }
        let typed = if on { tui::read(&agent.label()) } else { agent.line() };
        let typed = match typed {
            Some(typed) => typed,
            None => break,
        };
        let text = trim(&typed, b" \t\r\n");
        if text.is_empty() {
            continue;
        }
        INTERRUPTED.store(false, Ordering::Relaxed);
        BUSY.store(true, Ordering::Relaxed);
        if text == &b"/compact"[..] {
            agent.compact()?;
        } else {
            agent.messages.extend_from_slice(b",{\"role\":\"user\",\"content\":");
            write_string(&mut agent.messages, text);
            agent.messages.push(b'}');
            agent.turns += 1;
            while agent.reply()? {}
        }
        BUSY.store(false, Ordering::Relaxed);
    }
    if !tui::on() {
        sys::out(b"\n");
    }
    Ok(())
}

struct Agent<'a> {
    server: &'a Server,
    pack: Vec<u8>,
    tools: &'a [Value],
    /// The conversation: a JSON array's text, less its closing bracket. Its first `head` bytes are the system
    /// prompt's, and `turns` messages follow it.
    messages: Vec<u8>,
    head: usize,
    turns: usize,
    /// Tool calls so far: the next one's id.
    calls: usize,
    /// The conversation's tokens, the rate the last prompt of some length ran at and the rate the last reply came
    /// at: the box's border.
    tokens: usize,
    /// The conversation's tokens after the last compaction: it is compacted again once it has grown by a quarter
    /// of the context since, not sooner.
    floor: usize,
    prefill: f64,
    speed: f64,
    /// Escape sequences on a terminal, nothing elsewhere.
    dim: &'static str,
    bold: &'static str,
    plain: &'static str,
}

impl<'a> Agent<'a> {
    /// The next line of stdin, `None` at its end.
    fn line(&mut self) -> Option<Vec<u8>> {
        let mut input: Vec<u8> = Vec::new();
        let mut byte = [0u8; 1];
        while sys::read_some(0, &mut byte) == 1 {
            if byte[0] == b'\n' {
                return Some(input);
            }
            input.push(byte[0]);
        }
        if input.is_empty() {
            None
        } else {
            Some(input)
        }
    }

    /// What the box's border says: the pack, the context taken of all of it, and how fast the last prompt ran and
    /// the last reply came. The pack alone where that would take over 192 bytes, as Zig's buffer held.
    fn label(&self) -> Vec<u8> {
        let k = self.tokens as f64 / 1000.0;
        let ctx = self.server.ctx / 1000;
        let mut text: Vec<u8> = self.pack.clone();
        text.extend_from_slice(format!(" · {}k of {}k tokens", json::fixed64(k, 1), ctx).as_bytes());
        if self.speed != 0.0 {
            text.extend_from_slice(
                format!(" · prefill {} tok/s · {} tok/s", json::fixed64(self.prefill, 0), json::fixed64(self.speed, 1)).as_bytes(),
            );
        }
        if text.len() > 192 {
            return self.pack.clone();
        }
        text
    }

    /// The token ids of the conversation, with `extra` (a message's JSON) after it, and every tool's result cut to
    /// about its first `cut` bytes if that is not 0.
    fn render(&self, extra: &[u8], cut: usize) -> Result<Vec<u32>, Error> {
        let mut doc: Vec<u8> = self.messages.clone();
        doc.extend_from_slice(extra);
        doc.push(b']');
        let mut root = match json::parse(&doc) {
            Ok(root) => root,
            Err(e) => return Err(Error::Json(e)),
        };
        if cut > 0 {
            if let Value::Array(items) = &mut root {
                for m in items.iter_mut() {
                    let tool = field(m, "role").and_then(Value::as_str) == Some("tool");
                    let short = match field(m, "content").and_then(Value::as_str) {
                        Some(text) => {
                            if !tool || text.len() <= cut {
                                continue;
                            }
                            // Zig cut at byte `cut`; a JSON string is text, so the cut goes back to a character's
                            // start.
                            let mut end = cut;
                            while !text.is_char_boundary(end) {
                                end -= 1;
                            }
                            let mut short = text[..end].to_string();
                            short.push_str("\n[the rest of this result was read in full, and is left out here]");
                            short
                        }
                        None => continue,
                    };
                    if let Some(content) = m.get_mut("content") {
                        *content = Value::String(short);
                    }
                }
            }
        }
        let messages: &[Value] = match root.as_array() {
            Some(items) => items,
            None => &[],
        };
        let mut ids: Vec<u32> = Vec::new();
        let mut renderer = Renderer { tok: &self.server.tok, out: &mut ids, images: None };
        if let Err(e) = renderer.render(messages, self.tools, Effort::High) {
            return Err(Error::Fault(Fault::Chat(e)));
        }
        Ok(ids)
    }

    /// The model's reply to `ids`, printed as it comes, the border following it.
    fn generate(&mut self, ids: &[u32]) -> Result<Parser<'a>, Error> {
        let server = self.server;
        self.tokens = ids.len();
        tui::status(&self.label());
        let mut engine = server.engine.lock().unwrap();
        let sampler = Sampler {
            temperature: server.temperature,
            top_k: server.top_k,
            top_p: server.top_p,
            rng: Rng::new(server::clock_ns()),
        };
        let mut turn = match server.start(&mut *engine, ids, sampler, None) {
            Ok(Some(turn)) => turn,
            // Without a connection nobody can leave.
            Ok(None) => panic!("a prompt without a client was given up"),
            Err(e) => return Err(Error::Fault(e)),
        };
        // A prompt mostly cached says nothing of the prefill rate.
        if turn.prompt - turn.cached >= 64 {
            self.prefill = turn.prefill_rate;
        }
        let mut parser = match Parser::new(&server.tok, self.tools, &[], true) {
            Ok(parser) => parser,
            Err(e) => return Err(Error::Fault(Fault::Chat(e))),
        };
        let mut shown: [usize; 2] = [0, 0];
        let mut drawn = Instant::now();
        while !interrupted() {
            let token = match turn.next() {
                Ok(Some(token)) => token,
                Ok(None) => break,
                Err(e) => return Err(Error::Fault(e)),
            };
            parser.feed(token);
            self.show(&parser, &mut shown);
            if drawn.elapsed().as_secs_f64() * 1000.0 > 500.0 {
                self.tokens = turn.prompt + turn.made;
                self.speed = turn.speed();
                tui::status(&self.label());
                drawn = Instant::now();
            }
        }
        parser.finish();
        self.show(&parser, &mut shown);
        if shown[0] + shown[1] > 0 {
            say(&[self.plain.as_bytes(), b"\n"]);
        }
        self.tokens = turn.prompt + turn.made;
        self.speed = turn.speed();
        tui::status(&self.label());
        // The box's border has the numbers; without it they go to stderr.
        if !tui::on() {
            turn.log();
        }
        Ok(parser)
    }

    /// Replaces the conversation with the model's summary of it, one user message after the system prompt: what
    /// the next reply goes on from. Ctrl-C, or a conversation too long to summarize, leaves it as it was.
    fn compact(&mut self) -> Result<(), Error> {
        if self.turns == 0 {
            say(&[self.dim.as_bytes(), b"nothing to compact\n", self.plain.as_bytes()]);
            return Ok(());
        }
        let mut ask: Vec<u8> = Vec::new();
        ask.extend_from_slice(b",{\"role\":\"user\",\"content\":");
        write_string(&mut ask, SUMMARIZE.as_bytes());
        ask.push(b'}');
        let ctx = self.server.ctx;
        // A conversation that does not leave room for the summary is summarized with its tools' results cut.
        let mut ids = self.render(&ask, 0)?;
        let before = ids.len();
        if ids.len() + 512 >= ctx {
            ids = self.render(&ask, 2000)?;
        }
        if ids.len() + 512 >= ctx {
            sys::out(
                format!(
                    "the conversation is {} tokens, too long to summarize in the context of {} (--ctx): start again\n",
                    ids.len(),
                    ctx
                )
                .as_bytes(),
            );
            return Ok(());
        }
        say(&[self.dim.as_bytes(), b"compacting the conversation\n", self.plain.as_bytes()]);
        let parser = self.generate(&ids)?;
        let summary = trim(&parser.content, b" \n");
        if interrupted() || summary.is_empty() {
            say(&[self.dim.as_bytes(), b"not compacted: the conversation is as it was\n", self.plain.as_bytes()]);
            return Ok(());
        }
        let mut text: Vec<u8> = SUMMARIZED.as_bytes().to_vec();
        text.extend_from_slice(summary);
        self.messages.truncate(self.head);
        self.messages.extend_from_slice(b",{\"role\":\"user\",\"content\":");
        write_string(&mut self.messages, &text);
        self.messages.push(b'}');
        self.turns = 1;
        self.tokens = self.render(b"", 0)?.len();
        self.floor = self.tokens;
        tui::status(&self.label());
        sys::out(
            format!(
                "{}compacted: {}k tokens to {}k{}\n",
                self.dim,
                json::fixed64(before as f64 / 1000.0, 1),
                json::fixed64(self.tokens as f64 / 1000.0, 1),
                self.plain
            )
            .as_bytes(),
        );
        Ok(())
    }

    /// One reply of the model, printed as it comes, and its tool calls run: true when it made some, their results
    /// the next reply's to read. A conversation past `COMPACT_AT` of the context is summarized first.
    fn reply(&mut self) -> Result<bool, Error> {
        let ctx = self.server.ctx;
        let mut ids = self.render(b"", 0)?;
        if ids.len() as f64 > COMPACT_AT * ctx as f64 && ids.len() > self.floor + ctx / 4 && self.turns > 1 {
            self.compact()?;
            if interrupted() {
                return Ok(false);
            }
            ids = self.render(b"", 0)?;
        }
        if ids.len() >= ctx {
            sys::out(format!("the conversation is {} tokens, the context {} (--ctx): start again\n", ids.len(), ctx).as_bytes());
            return Ok(false);
        }
        let parser = self.generate(&ids)?;

        let m = &mut self.messages;
        m.extend_from_slice(b",{\"role\":\"assistant\",\"content\":");
        write_string(m, &parser.content);
        m.extend_from_slice(b",\"reasoning_content\":");
        write_string(m, &parser.reasoning);
        m.extend_from_slice(b",\"tool_calls\":[");
        for (i, call) in parser.calls.iter().enumerate() {
            let id = self.calls + i;
            if i > 0 {
                m.push(b',');
            }
            m.extend_from_slice(format!("{{\"id\":\"call_{}\",\"type\":\"function\",\"function\":{{\"name\":", id).as_bytes());
            write_string(m, &call.name);
            m.extend_from_slice(b",\"arguments\":");
            write_string(m, &call.arguments);
            m.extend_from_slice(b"}}");
        }
        m.extend_from_slice(b"]}");
        self.turns += 1 + parser.calls.len();

        for (i, call) in parser.calls.iter().enumerate() {
            let id = self.calls + i;
            let args = match json::parse(&call.arguments) {
                Ok(args) => args,
                Err(_) => Value::Null,
            };
            let named = match field(&args, "command") {
                Some(v) => Some(v),
                None => field(&args, "path"),
            };
            let what: &[u8] = match named.and_then(Value::as_str) {
                Some(text) => text.as_bytes(),
                None => &call.arguments,
            };
            let first_line = match find_byte(what, b'\n', 0) {
                Some(n) => &what[..n],
                None => what,
            };
            say(&[self.bold.as_bytes(), &call.name, self.plain.as_bytes(), b" ", first_line, b"\n"]);
            let result: Vec<u8> = if interrupted() {
                b"Operation aborted".to_vec()
            } else if call.name.as_slice() == &b"read"[..] {
                read(&args)
            } else if call.name.as_slice() == &b"bash"[..] {
                bash(&args)
            } else if call.name.as_slice() == &b"edit"[..] {
                edit(&args)
            } else if call.name.as_slice() == &b"write"[..] {
                write(&args)
            } else {
                let mut text = b"Tool ".to_vec();
                text.extend_from_slice(&call.name);
                text.extend_from_slice(b" not found");
                text
            };
            // The result's first lines, for whoever watches.
            let mut end = 0;
            for _ in 0..6 {
                end = match find_byte(&result, b'\n', end) {
                    Some(n) => n + 1,
                    None => result.len(),
                };
            }
            if end > 600 {
                end = 600;
            }
            let more: &[u8] = if end < result.len() { b" ..." } else { b"" };
            say(&[self.dim.as_bytes(), trim_end(&result[..end], b"\n"), more, self.plain.as_bytes(), b"\n"]);
            let m = &mut self.messages;
            m.extend_from_slice(format!(",{{\"role\":\"tool\",\"tool_call_id\":\"call_{}\",\"content\":", id).as_bytes());
            write_string(m, &result);
            m.push(b'}');
        }
        self.calls += parser.calls.len();
        Ok(!parser.calls.is_empty() && !interrupted())
    }

    /// Prints what the parser has that is new: the reasoning dim, then the content.
    fn show(&self, p: &Parser, shown: &mut [usize; 2]) {
        tui::fit();
        if p.reasoning.len() > shown[0] {
            let lead: &[u8] = if shown[0] == 0 { self.dim.as_bytes() } else { b"" };
            say(&[lead, &p.reasoning[shown[0]..]]);
            shown[0] = p.reasoning.len();
        }
        if p.content.len() > shown[1] {
            let lead: &[u8] = if shown[1] == 0 { self.plain.as_bytes() } else { b"" };
            let gap: &[u8] = if shown[1] == 0 && shown[0] > 0 { b"\n\n" } else { b"" };
            say(&[lead, gap, &p.content[shown[1]..]]);
            shown[1] = p.content.len();
        }
    }
}

/// A string argument of a tool call.
fn text_arg<'v>(args: &'v Value, key: &str) -> Option<&'v str> {
    field(args, key).and_then(Value::as_str)
}

fn message(text: String) -> Vec<u8> {
    text.into_bytes()
}

/// pi's read: the file's lines from `offset` (the first is 1), `limit` of them, as many as the caps allow.
pub fn read(args: &Value) -> Vec<u8> {
    let path = match text_arg(args, "path") {
        Some(path) => path,
        None => return b"read needs a path".to_vec(),
    };
    let text = match std::fs::read(path) {
        Ok(text) => text,
        Err(_) => return message(format!("Could not read {}", path)),
    };
    let first = match number(field(args, "offset")) {
        Some(n) => n.max(1.0) as usize,
        None => 1,
    };
    let limit = match number(field(args, "limit")) {
        Some(n) => n.max(1.0).min(MAX_LINES as f64) as usize,
        None => MAX_LINES,
    };
    let mut total = 0;
    for &b in &text {
        if b == b'\n' {
            total += 1;
        }
    }
    if !text.is_empty() && text[text.len() - 1] != b'\n' {
        total += 1;
    }
    if first > if total > 1 { total } else { 1 } {
        return message(format!("Offset {} is beyond end of file ({} lines total)", first, total));
    }
    let mut start = 0;
    for _ in 1..first {
        start = match find_byte(&text, b'\n', start) {
            Some(n) => n + 1,
            None => text.len(),
        };
    }
    let mut end = start;
    let mut lines = 0;
    while lines < limit && end < text.len() {
        let next = match find_byte(&text, b'\n', end) {
            Some(n) => n + 1,
            None => text.len(),
        };
        if next - start > MAX_BYTES {
            // A first line over the cap is cut in it.
            if lines > 0 {
                break;
            }
            end = start + MAX_BYTES;
            lines = 1;
            break;
        }
        end = next;
        lines += 1;
    }
    if end == text.len() {
        return text[start..].to_vec();
    }
    let mut out = text[start..end].to_vec();
    out.extend_from_slice(
        format!("\n[Showing lines {}-{} of {}. Use offset={} to continue.]", first, first + lines - 1, total, first + lines)
            .as_bytes(),
    );
    out
}

/// pi's write: the whole file, the directories above it made.
pub fn write(args: &Value) -> Vec<u8> {
    let path = match text_arg(args, "path") {
        Some(path) => path,
        None => return b"write needs a path".to_vec(),
    };
    let content = match text_arg(args, "content") {
        Some(content) => content,
        None => return b"write needs content".to_vec(),
    };
    if !save(path, content.as_bytes()) {
        return message(format!("Could not write {}", path));
    }
    message(format!("Successfully wrote {} bytes to {}", content.len(), path))
}

/// The file at `path` made `bytes`, and the directories above it: false if it could not be opened or closed. A
/// failed write goes unnoticed, as in mote.
fn save(path: &str, bytes: &[u8]) -> bool {
    if let Some(slash) = path.rfind('/') {
        if slash > 0 {
            let _ = std::fs::create_dir_all(&path[..slash]);
        }
    }
    let mut file = match std::fs::File::create(path) {
        Ok(file) => file,
        Err(_) => return false,
    };
    let _ = std::io::Write::write_all(&mut file, bytes);
    file.close().is_ok()
}

/// One replacement of an edit: where its old text is, and what replaces it.
struct Span<'v> {
    at: usize,
    old: &'v [u8],
    new: &'v [u8],
}

/// pi's edit: every `oldText` is found in the file as it is, exactly once and apart from the others, and replaced.
/// As pi does, one edit may come in place of the list, the list as its JSON text, or `oldText` and `newText`
/// beside the path.
pub fn edit(args: &Value) -> Vec<u8> {
    let path = match text_arg(args, "path") {
        Some(path) => path,
        None => return b"edit needs a path".to_vec(),
    };
    let listed = field(args, "edits");
    let parsed: Option<Value> = match listed {
        Some(Value::String(text)) => json::parse(text.as_bytes()).ok(),
        _ => None,
    };
    let list: Option<&Value> = match listed {
        Some(Value::String(_)) => parsed.as_ref(),
        other => other,
    };
    let mut edits: Vec<&Value> = Vec::new();
    if let Some(v) = list {
        match v {
            Value::Array(many) => {
                for e in many {
                    edits.push(e);
                }
            }
            Value::Object(_) => edits.push(v),
            _ => {}
        }
    }
    if field(args, "oldText").is_some() {
        edits.push(args);
    }
    if edits.is_empty() {
        return b"Edit tool input is invalid. edits must contain at least one replacement.".to_vec();
    }
    let text = match std::fs::read(path) {
        Ok(text) => text,
        Err(_) => return message(format!("Could not read {}", path)),
    };

    let mut spans: Vec<Span> = Vec::new();
    for (i, e) in edits.iter().enumerate() {
        let old: &[u8] = match text_arg(e, "oldText") {
            Some(old) => old.as_bytes(),
            None => b"",
        };
        let found = if !old.is_empty() { count(&text, old) } else { 0 };
        if found == 0 {
            return message(format!(
                "Could not find edits[{}] in {}. The oldText must match exactly including all whitespace and newlines.",
                i, path
            ));
        }
        if found > 1 {
            return message(format!(
                "Found {} occurrences of edits[{}] in {}. Each oldText must be unique. Please provide more context to make it unique.",
                found, i, path
            ));
        }
        let new: &[u8] = match text_arg(e, "newText") {
            Some(new) => new.as_bytes(),
            None => b"",
        };
        let at = match find(&text, old) {
            Some(at) => at,
            None => 0,
        };
        // In order of where they are: an insertion sort, stable as Zig's `std.mem.sort`.
        let mut place = spans.len();
        while place > 0 && spans[place - 1].at > at {
            place -= 1;
        }
        spans.insert(place, Span { at, old, new });
    }
    let mut out: Vec<u8> = Vec::new();
    let mut done = 0;
    for span in &spans {
        if span.at < done {
            return message(format!("Edits overlap in {}. Merge them into one edit or target disjoint regions.", path));
        }
        out.extend_from_slice(&text[done..span.at]);
        out.extend_from_slice(span.new);
        done = span.at + span.old.len();
    }
    out.extend_from_slice(&text[done..]);
    if out == text {
        return message(format!("No changes made to {}. The replacements produced identical content.", path));
    }
    if !save(path, &out) {
        return message(format!("Could not write {}", path));
    }
    message(format!("Successfully replaced {} block(s) in {}.", spans.len(), path))
}

/// pi's bash: the command under `bash -c` here, its output and errors as one stream, of which the reply holds the
/// end (all of it goes to a file then), and what it exited with when that is not 0. The command has a process group
/// of its own: a timeout or Ctrl-C kills all of it.
pub fn bash(args: &Value) -> Vec<u8> {
    let command = match text_arg(args, "command") {
        Some(command) => command,
        None => return b"bash needs a command".to_vec(),
    };
    let timeout = number(field(args, "timeout"));
    let child = match sys::Child::start("/bin/bash", &["bash".as_bytes(), "-c".as_bytes(), command.as_bytes()]) {
        Some(child) => child,
        None => return b"Could not start bash".to_vec(),
    };

    let t0 = Instant::now();
    let mut all: Vec<u8> = Vec::new();
    let mut status: i32 = 0;
    let mut exited = false;
    let mut killed: String = String::new();
    loop {
        // Once the shell is gone only what the pipe already holds is read: something it left running may keep
        // the pipe open.
        if sys::readable(child.output(), if exited { 0 } else { 100 }) {
            let mut chunk = [0u8; 4096];
            let n = sys::read_some(child.output(), &mut chunk);
            if n <= 0 {
                break;
            }
            all.extend_from_slice(&chunk[..n as usize]);
            continue;
        }
        if exited {
            break;
        }
        if killed.is_empty() {
            if interrupted() {
                killed = "Command aborted".to_string();
            } else if let Some(t) = timeout {
                if t0.elapsed().as_secs_f64() * 1000.0 > t * 1000.0 {
                    killed = format!("Command timed out after {} seconds", t);
                }
            }
            if !killed.is_empty() {
                child.kill_group();
            }
        }
        if let Some(s) = child.try_wait() {
            status = s;
            exited = true;
        }
    }
    if !exited {
        status = child.wait();
    }

    // The last lines that fit the caps, whole.
    let mut start = all.len().saturating_sub(MAX_BYTES);
    let mut lines = 0;
    let mut at = all.len().saturating_sub(1);
    while at > start {
        if all[at - 1] == b'\n' {
            lines += 1;
            if lines == MAX_LINES {
                start = at;
            }
        }
        at -= 1;
    }
    if start > 0 && all[start - 1] != b'\n' {
        if let Some(n) = find_byte(&all, b'\n', start) {
            start = n + 1;
        }
    }
    let mut text: Vec<u8> = if !all.is_empty() { all[start..].to_vec() } else { b"(no output)".to_vec() };
    if start > 0 {
        let path = format!("/tmp/mote-bash-{}.log", server::clock_ns());
        let _ = save(&path, &all);
        text.extend_from_slice(format!("\n\n[Showing the end of the output. Full output: {}]", path).as_bytes());
    }
    let code = sys::exit_code(status);
    if !killed.is_empty() {
        text.extend_from_slice(b"\n\n");
        text.extend_from_slice(killed.as_bytes());
    } else if code != 0 {
        text.extend_from_slice(format!("\n\nCommand exited with code {}", code).as_bytes());
    }
    text
}

/// Non-overlapping occurrences of `needle` in `hay`. Zig's `std.mem.count`.
fn count(hay: &[u8], needle: &[u8]) -> usize {
    let mut n = 0;
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            n += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    n
}

/// Where `needle` first starts in `hay`.
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Where `byte` first is in `hay` at or after `from`. Zig's `std.mem.indexOfScalarPos`.
fn find_byte(hay: &[u8], byte: u8, from: usize) -> Option<usize> {
    let mut i = from;
    while i < hay.len() {
        if hay[i] == byte {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn trim<'t>(s: &'t [u8], set: &[u8]) -> &'t [u8] {
    let mut start = 0;
    while start < s.len() && set.contains(&s[start]) {
        start += 1;
    }
    trim_end(&s[start..], set)
}

fn trim_end<'t>(s: &'t [u8], set: &[u8]) -> &'t [u8] {
    let mut end = s.len();
    while end > 0 && set.contains(&s[end - 1]) {
        end -= 1;
    }
    &s[..end]
}
