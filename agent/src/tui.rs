//! The agent's screen on a terminal: the talk scrolls above a box pinned to the bottom, where the next message is
//! typed. The terminal does the scrolling: its scroll region ends above the box, so whatever is written to stdout
//! stays over it and leaves by the top into the terminal's own scrollback. Output goes on in the region's last row.
//! Ported from mote's src/tui.zig.
//!
//! mote kept the screen in globals, which a signal handler and the loading line's thread also touched. Here the
//! screen is one `static` mutex, `Some` while the box is up, so the agent, the loading line's thread and the signal
//! watcher (which closes the screen on Ctrl-C at the prompt) take turns. mote's SIGWINCH handler set `resized` and
//! woke the blocking read of a key; here the agent's signal watcher sets `RESIZED` (`resized()`), and the key read
//! polls standard input in steps of 100 ms, looking at `RESIZED` between them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use sys::terminal::{Termios, ECHO, ICANON, ICRNL, IEXTEN, ISIG, IXON, VMIN, VTIME};

const DIM: &str = "\x1b[2m";
const PLAIN: &str = "\x1b[0m";

struct Screen {
    cooked: Termios,
    rows: usize,
    cols: usize,
    /// Lines of text the rows under the region have room for: the box's own, or more once it has shrunk.
    room: usize,
    /// Rows from the output's row down to the cursor, while it is in the box.
    below: usize,
    /// What the box's bottom border says, in parts with ` · ` between them.
    label: Vec<u8>,
}

/// Between `open` and `close`, where stdin and stdout are a terminal with room for the box.
static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);
static RESIZED: AtomicBool = AtomicBool::new(false);
/// Bytes read from the keyboard and how many of them are taken. Only `read` uses them, on the agent's thread.
static KEYS: Mutex<Keys> = Mutex::new(Keys { typed: [0; 256], have: 0, taken: 0 });

struct Keys {
    typed: [u8; 256],
    have: usize,
    taken: usize,
}

/// The window has changed: what the signal watcher calls on SIGWINCH.
pub fn resized() {
    RESIZED.store(true, Ordering::Relaxed);
}

/// Whether the box is up.
pub fn on() -> bool {
    SCREEN.lock().unwrap().is_some()
}

fn out(bytes: &[u8]) {
    sys::out(bytes);
}

/// Takes the terminal, if there is one: the box at the bottom, `what` in its border.
pub fn open(what: &[u8]) {
    if !sys::is_terminal(0) || !sys::is_terminal(1) {
        return;
    }
    let cooked = match Termios::get(0) {
        Some(t) => t,
        None => return,
    };
    let (rows, cols) = match sys::window_size(1) {
        Some(size) => size,
        None => (0, 0),
    };
    if rows < 8 || cols < 24 {
        return;
    }
    let mut guard = SCREEN.lock().unwrap();
    *guard = Some(Screen { cooked, rows, cols, room: 1, below: 0, label: what.to_vec() });
    if let Some(s) = guard.as_mut() {
        mode(s, true);
        // Pasted text comes marked.
        out(b"\x1b[?2004h");
        settle(s);
        out(format!("\x1b[{};1H", s.rows - 3).as_bytes());
    }
}

/// Gives the terminal back as it was, the box gone.
pub fn close() {
    let mut guard = SCREEN.lock().unwrap();
    let s = match guard.take() {
        Some(s) => s,
        None => return,
    };
    out(format!("\x1b[r\x1b[{};1H\x1b[J\x1b[?2004l", s.rows - s.room - 1).as_bytes());
    s.cooked.set(0);
}

/// One frame of the mark that turns on the loading line. Each is one column.
const MARKS: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Shown while the model loads, which is silent for seconds. On the agent's screen it is a line of the talk,
/// just above the box, and the mark turns; on a plain terminal the same words are a line rewritten in place;
/// piped, one line.
pub struct Loading {
    what: Vec<u8>,
    thread: Option<JoinHandle<()>>,
    stop_flag: Arc<AtomicBool>,
    /// A rewritten line, rather than the box.
    line: bool,
    shown: bool,
}

impl Loading {
    pub fn new() -> Loading {
        Loading { what: Vec::new(), thread: None, stop_flag: Arc::new(AtomicBool::new(false)), line: false, shown: false }
    }

    pub fn start(&mut self, pack: &[u8]) {
        self.what = pack.to_vec();
        let on = on();
        if !on && !sys::is_terminal(1) {
            out(b"loading ");
            out(pack);
            out(b"\n");
            return;
        }
        self.line = !on;
        self.shown = true;
        self.stop_flag.store(false, Ordering::Relaxed);
        show(&self.what, self.line, MARKS[0]);
        let what = self.what.clone();
        let line = self.line;
        let stop = self.stop_flag.clone();
        self.thread = match std::thread::Builder::new().spawn(move || turn(what, line, stop)) {
            Ok(handle) => Some(handle),
            Err(_) => None,
        };
    }

    /// The line goes away. Safe to call twice.
    pub fn stop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.stop_flag.store(true, Ordering::Relaxed);
            let _ = thread.join();
        }
        if !self.shown {
            return;
        }
        self.shown = false;
        out(b"\r\x1b[K");
        let mut guard = SCREEN.lock().unwrap();
        if let Some(s) = guard.as_mut() {
            draw(s, b"", None);
        }
    }
}

fn show(what: &[u8], line: bool, mark: &str) {
    let mut text: Vec<u8> = Vec::new();
    text.extend_from_slice(b"\r");
    text.extend_from_slice(mark.as_bytes());
    text.extend_from_slice(b" loading ");
    text.extend_from_slice(what);
    text.extend_from_slice(b"\x1b[K");
    out(&text);
    if !line {
        let mut guard = SCREEN.lock().unwrap();
        if let Some(s) = guard.as_mut() {
            draw(s, b"", None);
        }
    }
}

fn turn(what: Vec<u8>, line: bool, stop: Arc<AtomicBool>) {
    let mut at = 1;
    while !stop.load(Ordering::Relaxed) {
        if !line {
            fit();
        }
        show(&what, line, MARKS[at]);
        at = (at + 1) % MARKS.len();
        std::thread::sleep(Duration::from_millis(80));
    }
}

/// `what` in the box's border from now on, drawn at once: while a reply comes, the border shows how it goes.
pub fn status(what: &[u8]) {
    let mut guard = SCREEN.lock().unwrap();
    if let Some(s) = guard.as_mut() {
        s.label = what.to_vec();
        draw(s, b"", None);
    }
}

/// The box follows a window that changed, wherever the cursor is: asked while output flows and between keys.
pub fn fit() {
    let mut guard = SCREEN.lock().unwrap();
    let s = match guard.as_mut() {
        Some(s) => s,
        None => return,
    };
    if !RESIZED.swap(false, Ordering::Relaxed) {
        return;
    }
    if s.below > 0 {
        out(format!("\x1b[{}A\r", s.below).as_bytes());
    }
    s.below = 0;
    settle(s);
}

/// Keys come as they are typed and are not shown. `signals`: Ctrl-C interrupts, as a reply under way needs;
/// without them it is a key like any other.
fn mode(s: &Screen, signals: bool) {
    let mut t = s.cooked;
    t.lflag &= !(ICANON | ECHO | IEXTEN | ISIG);
    if signals {
        t.lflag |= ISIG;
    }
    t.iflag &= !(ICRNL | IXON);
    t.cc[VMIN] = 1;
    t.cc[VTIME] = 0;
    t.set(0);
}

fn size(s: &mut Screen) {
    if let Some((rows, cols)) = sys::window_size(1) {
        s.rows = rows;
        s.cols = cols;
    }
}

/// Lays the screen out for the window as it is now, the cursor where the output goes on: what is under it is
/// cleared, three rows are made there (the screen scrolls if it must), and the region ends above them. Setting
/// a region sends the cursor home: ESC 7 and ESC 8 keep it.
fn settle(s: &mut Screen) {
    size(s);
    s.room = 1;
    out(format!("\x1b7\x1b[r\x1b8\x1b[J\x1bD\x1bD\x1bD\x1b[3A\x1b7\x1b[1;{}r\x1b8", s.rows - 3).as_bytes());
    draw(s, b"", None);
}

/// Columns a character takes: none for one that joins the one before it, two for the wide ones of East Asia and
/// the emoji.
fn columns(cp: u32) -> usize {
    if (cp >= 0x300 && cp < 0x370) || (cp >= 0x200b && cp <= 0x200f) || (cp >= 0xfe00 && cp <= 0xfe0f) {
        return 0;
    }
    let wide = (cp >= 0x1100 && cp < 0x1160)
        || (cp >= 0x2e80 && cp < 0xa4d0)
        || (cp >= 0xac00 && cp < 0xd7a4)
        || (cp >= 0xf900 && cp < 0xfb00)
        || (cp >= 0xfe30 && cp < 0xfe50)
        || (cp >= 0xff00 && cp < 0xff61)
        || (cp >= 0xffe0 && cp < 0xffe7)
        || (cp >= 0x1f300 && cp < 0x1fb00)
        || (cp >= 0x20000 && cp < 0x40000);
    if wide {
        2
    } else {
        1
    }
}

/// Bytes of the character at the head of `s`: a byte that leads none is one.
fn step(s: &[u8]) -> usize {
    let n = json::sequence_length(s[0]);
    let n = if n == 0 { 1 } else { n };
    if n < s.len() {
        n
    } else {
        s.len()
    }
}

/// The character that `c` holds, `None` if it is no valid UTF-8 character. Zig's `std.unicode.utf8Decode`.
fn decode(c: &[u8]) -> Option<u32> {
    match std::str::from_utf8(c) {
        Ok(text) => match text.chars().next() {
            Some(ch) => Some(ch as u32),
            None => None,
        },
        Err(_) => None,
    }
}

fn width(s: &[u8]) -> usize {
    let mut w = 0;
    let mut at = 0;
    while at < s.len() {
        let n = step(&s[at..]);
        w += columns(match decode(&s[at..at + n]) {
            Some(cp) => cp,
            None => b' ' as u32,
        });
        at += n;
    }
    w
}

/// A text as the box shows it: broken at its line breaks and where a line is `wide` columns full. Each line comes
/// with the byte it starts at.
struct Lines<'t> {
    text: &'t [u8],
    wide: usize,
    at: usize,
    done: bool,
}

impl<'t> Lines<'t> {
    fn new(text: &'t [u8], wide: usize) -> Lines<'t> {
        Lines { text, wide, at: 0, done: false }
    }

    fn next(&mut self) -> Option<(usize, &'t [u8])> {
        if self.done {
            return None;
        }
        let text = self.text;
        let start = self.at;
        let mut w = 0;
        while self.at < text.len() {
            let n = step(&text[self.at..]);
            let ch = &text[self.at..self.at + n];
            if ch[0] == b'\n' {
                self.at += 1;
                return Some((start, &text[start..self.at - 1]));
            }
            w += width(ch);
            if w > self.wide {
                return Some((start, &text[start..self.at]));
            }
            self.at += n;
        }
        self.done = true;
        Some((start, &text[start..]))
    }
}

fn push(frame: &mut Vec<u8>, text: &str) {
    frame.extend_from_slice(text.as_bytes());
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

/// Draws the box around `shown`, as many of its lines as half the screen has room for, the cursor at byte `cursor`
/// of it. Without one the box is only looked at, and the cursor stays where the output goes on.
fn draw(s: &mut Screen, shown: &[u8], cursor: Option<usize>) {
    let mut frame: Vec<u8> = Vec::new();
    let wide = s.cols - 6;
    let mut lines = Lines::new(shown, wide);
    let mut count = 0;
    // The cursor's line and column: the first line it is in or at the end of.
    let mut at: Option<(usize, usize)> = None;
    while let Some((start, line)) = lines.next() {
        if let Some(byte) = cursor {
            if at.is_none() && byte >= start && byte <= start + line.len() {
                at = Some((count, width(&line[..byte - start])));
            }
        }
        count += 1;
    }
    let half = (s.rows - 4) / 2;
    let height = if count < half { count } else { half };
    let first = match at {
        Some((line, _)) => line.saturating_sub(height - 1),
        None => 0,
    };
    if cursor.is_none() {
        push(&mut frame, "\x1b7");
    }
    if height > s.room {
        // The talk moves up to make the rows: line feeds in its last row.
        push(&mut frame, &format!("\x1b[{};1H", s.rows - s.room - 2));
        for _ in s.room..height {
            frame.push(b'\n');
        }
        s.room = height;
        push(&mut frame, &format!("\x1b[1;{}r", s.rows - s.room - 2));
    }
    let top = s.rows - height - 1;
    push(&mut frame, &format!("\x1b[{};1H\x1b[J\x1b[{};1H{}╭", s.rows - s.room - 1, top, DIM));
    for _ in 0..s.cols - 2 {
        push(&mut frame, "─");
    }
    push(&mut frame, "╮");
    let mut lines = Lines::new(shown, wide);
    for _ in 0..first {
        let _ = lines.next();
    }
    for i in 0..height {
        let mark = if first + i == 0 { "❯" } else { " " };
        push(&mut frame, &format!("\x1b[{};1H{}│{} {} ", top + 1 + i, DIM, PLAIN, mark));
        // A tab or another control character takes a column as a space does.
        if let Some((_, line)) = lines.next() {
            for &byte in line {
                frame.push(if byte < b' ' || byte == 0x7f { b' ' } else { byte });
            }
        }
        push(&mut frame, &format!("\x1b[{};{}H{}│", top + 1 + i, s.cols, DIM));
    }
    // What the border has room for of the label: its parts from the first on go.
    let label = s.label.clone();
    let mut named: &[u8] = &label;
    while width(named) + 7 > s.cols {
        named = match find(named, " · ".as_bytes()) {
            Some(part) => &named[part + 4..],
            None => &named[named.len()..],
        };
    }
    push(&mut frame, &format!("\x1b[{};1H╰", s.rows));
    let dashes = if !named.is_empty() { s.cols - width(named) - 5 } else { s.cols - 2 };
    for _ in 0..dashes {
        push(&mut frame, "─");
    }
    if !named.is_empty() {
        frame.push(b' ');
        frame.extend_from_slice(named);
        push(&mut frame, " ─");
    }
    push(&mut frame, "╯");
    push(&mut frame, PLAIN);
    match at {
        Some((line, column)) => {
            s.below = top + 1 + line - first - (s.rows - s.room - 2);
            push(&mut frame, &format!("\x1b[{};{}H", s.rows - s.room - 2 + s.below, 5 + column));
        }
        None => push(&mut frame, "\x1b8"),
    }
    out(&frame);
}

/// The next byte typed. `None`: none came within `ms` milliseconds, or (with a negative `ms`, which waits as long
/// as it takes) the window changed, or stdin ended.
fn key(k: &mut Keys, ms: i32) -> Option<u8> {
    if k.taken == k.have {
        if ms >= 0 {
            if !sys::readable(0, ms) {
                return None;
            }
        } else {
            while !sys::readable(0, 100) {
                if RESIZED.load(Ordering::Relaxed) {
                    return None;
                }
            }
        }
        let n = sys::read_some(0, &mut k.typed);
        if n <= 0 {
            return None;
        }
        k.have = n as usize;
        k.taken = 0;
    }
    k.taken += 1;
    Some(k.typed[k.taken - 1])
}

/// The next message, typed in the box with `what` in its border: `None` when whoever types is done (Ctrl-D, or
/// Ctrl-C in an empty box). Enter sends it, and it joins the talk above; Ctrl-J or Alt-Enter breaks its line, as
/// the line breaks of pasted text do.
pub fn read(what: &[u8]) -> Option<Vec<u8>> {
    let mut keys = KEYS.lock().unwrap();
    {
        let mut guard = SCREEN.lock().unwrap();
        if let Some(s) = guard.as_mut() {
            s.label = what.to_vec();
            mode(s, false);
        }
    }
    let typed = edit(&mut keys);
    let mut guard = SCREEN.lock().unwrap();
    if let Some(s) = guard.as_mut() {
        if let Some(text) = &typed {
            // The box is one line again, and what was typed goes where the output went on: after an empty row,
            // and before one.
            let output = s.rows - s.room - 2;
            s.room = 1;
            out(format!("\x1b[1;{}r\x1b[{};1H\x1b[J\n\x1b[1m", s.rows - 3, output).as_bytes());
            let mut lines = Lines::new(text, s.cols - 6);
            let mut mark = "❯";
            while let Some((_, line)) = lines.next() {
                out(mark.as_bytes());
                out(b" ");
                out(line);
                out(b"\n");
                mark = " ";
            }
            out(format!("{}\n\x1b[{};1H", PLAIN, s.rows - 3).as_bytes());
            s.below = 0;
            draw(s, b"", None);
        }
        mode(s, true);
    }
    typed
}

/// The keys of one message, until Enter sends it (`Some`) or whoever types is done (`None`).
fn edit(keys: &mut Keys) -> Option<Vec<u8>> {
    let mut text: Vec<u8> = Vec::new();
    let mut cursor: usize = 0;
    let mut pasting = false;
    loop {
        fit();
        // A burst of bytes (a paste, a character's several) is drawn once.
        if keys.taken == keys.have {
            let mut guard = SCREEN.lock().unwrap();
            if let Some(s) = guard.as_mut() {
                draw(s, &text, Some(cursor));
            }
        }
        let byte = match key(keys, -1) {
            Some(byte) => byte,
            None => {
                if RESIZED.load(Ordering::Relaxed) {
                    continue;
                }
                return None;
            }
        };
        match byte {
            b'\r' => {
                if pasting {
                    insert(&mut text, &mut cursor, b'\n');
                } else if !trim(&text, b" \t\n").is_empty() {
                    return Some(text);
                }
            }
            b'\n' => insert(&mut text, &mut cursor, b'\n'),
            0x03 => {
                if text.is_empty() {
                    return None;
                }
                cursor = text.len();
                cut(&mut text, &mut cursor, 0);
            }
            0x04 => {
                if text.is_empty() {
                    return None;
                }
            }
            0x01 => cursor = 0,
            0x05 => cursor = text.len(),
            0x15 => cut(&mut text, &mut cursor, 0),
            // Ctrl-W: the word before the cursor, and the blanks after it.
            0x17 => {
                let before = trim_end(&text[..cursor], b" \n");
                let from = match last_of_any(before, b" \n") {
                    Some(blank) => blank + 1,
                    None => 0,
                };
                cut(&mut text, &mut cursor, from);
            }
            0x7f | 0x08 => {
                let from = back(&text, cursor);
                cut(&mut text, &mut cursor, from);
            }
            0x1b => {
                // An arrow, Home or End, or a mark around pasted text. Esc alone is no key here.
                let next = match key(keys, 20) {
                    Some(next) => next,
                    None => continue,
                };
                if next == b'\r' {
                    insert(&mut text, &mut cursor, b'\n');
                }
                if next != b'[' && next != b'O' {
                    continue;
                }
                let mut seq = [0u8; 8];
                let mut len = 0;
                while let Some(b) = key(keys, 20) {
                    if len < seq.len() {
                        seq[len] = b;
                    }
                    len += 1;
                    if b >= 0x40 && b <= 0x7e {
                        break;
                    }
                }
                let got = &seq[..if len < seq.len() { len } else { seq.len() }];
                if got == &b"D"[..] {
                    cursor = back(&text, cursor);
                } else if got == &b"C"[..] {
                    if cursor < text.len() {
                        cursor += step(&text[cursor..]);
                    }
                } else if got == &b"H"[..] || got == &b"1~"[..] {
                    cursor = 0;
                } else if got == &b"F"[..] || got == &b"4~"[..] {
                    cursor = text.len();
                } else if got == &b"200~"[..] || got == &b"201~"[..] {
                    pasting = got[2] == b'0';
                }
            }
            _ => {
                if byte >= b' ' || byte == b'\t' {
                    insert(&mut text, &mut cursor, byte);
                }
            }
        }
    }
}

fn insert(text: &mut Vec<u8>, cursor: &mut usize, byte: u8) {
    text.insert(*cursor, byte);
    *cursor += 1;
}

/// Takes out the text from byte `from` to the cursor.
fn cut(text: &mut Vec<u8>, cursor: &mut usize, from: usize) {
    let tail = text.split_off(*cursor);
    text.truncate(from);
    text.extend_from_slice(&tail);
    *cursor = from;
}

/// Where the character before byte `at` starts.
fn back(text: &[u8], at: usize) -> usize {
    let mut i = at;
    while i > 0 {
        i -= 1;
        if text[i] & 0xc0 != 0x80 {
            break;
        }
    }
    i
}

fn trim<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut start = 0;
    while start < s.len() && set.contains(&s[start]) {
        start += 1;
    }
    trim_end(&s[start..], set)
}

fn trim_end<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut end = s.len();
    while end > 0 && set.contains(&s[end - 1]) {
        end -= 1;
    }
    &s[..end]
}

/// Where the last byte of `set` is in `s`. Zig's `std.mem.lastIndexOfAny`.
fn last_of_any(s: &[u8], set: &[u8]) -> Option<usize> {
    let mut i = s.len();
    while i > 0 {
        i -= 1;
        if set.contains(&s[i]) {
            return Some(i);
        }
    }
    None
}
