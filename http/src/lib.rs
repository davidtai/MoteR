//! Blocking HTTP/1.1: one thread a connection, one request a connection (`Connection: close`), plain responses and
//! server-sent events. A local single-model server needs nothing beyond accept, read, write and poll. Ported from
//! mote's src/http.zig; its `jsonString` is `json::write_string`.

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::time::Duration;

/// What reading a request or listening can fail with. The names are Zig's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    HeaderTooLarge,
    BadRequest,
    LengthRequired,
    BodyTooLarge,
    ConnectionClosed,
    /// The port could not be bound and listened on.
    AddressInUse,
}

impl Error {
    /// The name that Zig's `@errorName` gave.
    pub fn name(self) -> &'static str {
        match self {
            Error::HeaderTooLarge => "HeaderTooLarge",
            Error::BadRequest => "BadRequest",
            Error::LengthRequired => "LengthRequired",
            Error::BodyTooLarge => "BodyTooLarge",
            Error::ConnectionClosed => "ConnectionClosed",
            Error::AddressInUse => "AddressInUse",
        }
    }
}

/// The head may take this many bytes before its end is found (Zig: `> 64 << 10`).
const MAX_HEAD: usize = 64 << 10;
/// The largest body taken.
const MAX_BODY: usize = 512 << 20;
/// Bytes asked of one read while the body comes: the buffer grows by this much at most each time.
const READ_STEP: usize = 1 << 20;

/// One request, in the buffer it was read into: Zig's `method`, `path` (the target before any `?`) and `body` were
/// slices of it.
pub struct Request {
    buf: Vec<u8>,
    method_len: usize,
    path_at: usize,
    path_len: usize,
    body_at: usize,
    body_len: usize,
}

impl Request {
    pub fn method(&self) -> &[u8] {
        &self.buf[..self.method_len]
    }

    pub fn path(&self) -> &[u8] {
        &self.buf[self.path_at..self.path_at + self.path_len]
    }

    pub fn body(&self) -> &[u8] {
        &self.buf[self.body_at..self.body_at + self.body_len]
    }
}

pub struct Conn {
    stream: TcpStream,
    /// Set once a send fails: the client is gone.
    pub dead: bool,
    /// An event stream is open: the response's status has gone out.
    pub streaming: bool,
}

impl Conn {
    pub fn new(stream: TcpStream) -> Conn {
        Conn { stream, dead: false, streaming: false }
    }

    /// Reads one request.
    pub fn read(&mut self) -> Result<Request, Error> {
        let mut buf: Vec<u8> = Vec::new();
        let head_end;
        loop {
            if let Some(i) = find(&buf, b"\r\n\r\n") {
                head_end = i + 4;
                break;
            }
            if buf.len() > MAX_HEAD {
                return Err(Error::HeaderTooLarge);
            }
            self.recv_into(&mut buf, 4096)?;
        }
        let head = &buf[..head_end];
        let first_end = match find(head, b"\r\n") {
            Some(n) => n,
            None => head.len(),
        };
        let first = &head[..first_end];
        // Zig's `splitScalar(first, ' ')`: the method is the first part, the target the second.
        let method_len = match find_byte(first, b' ', 0) {
            Some(n) => n,
            None => return Err(Error::BadRequest),
        };
        let target_at = method_len + 1;
        let target_end = match find_byte(first, b' ', target_at) {
            Some(n) => n,
            None => first.len(),
        };
        let target = &first[target_at..target_end];
        let path_len = match find_byte(target, b'?', 0) {
            Some(n) => n,
            None => target.len(),
        };
        let mut content_length: usize = 0;
        let mut expect_continue = false;
        let mut at = first_end;
        while at < head.len() {
            // The next line, after the "\r\n" that ends this one.
            let start = at + 2;
            if start > head.len() {
                break;
            }
            let end = match find(&head[start..], b"\r\n") {
                Some(n) => start + n,
                None => head.len(),
            };
            at = end;
            let line = &head[start..end];
            let colon = match find_byte(line, b':', 0) {
                Some(n) => n,
                None => continue,
            };
            let name = &line[..colon];
            let value = trim(&line[colon + 1..], b" \t");
            if same_text(name, b"content-length") {
                content_length = match std::str::from_utf8(value) {
                    Ok(text) => match text.parse::<usize>() {
                        Ok(n) => n,
                        Err(_) => return Err(Error::BadRequest),
                    },
                    Err(_) => return Err(Error::BadRequest),
                };
            }
            if same_text(name, b"transfer-encoding") {
                return Err(Error::LengthRequired);
            }
            if same_text(name, b"expect") && same_text(value, b"100-continue") {
                expect_continue = true;
            }
        }
        if content_length > MAX_BODY {
            return Err(Error::BodyTooLarge);
        }
        // curl waits a second for this before a large body.
        if expect_continue {
            self.send(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
        while buf.len() < head_end + content_length {
            let want = head_end + content_length - buf.len();
            self.recv_into(&mut buf, want)?;
        }
        Ok(Request {
            buf,
            method_len,
            path_at: target_at,
            path_len,
            body_at: head_end,
            body_len: content_length,
        })
    }

    /// One read of at most `want` bytes onto `buf`.
    fn recv_into(&mut self, buf: &mut Vec<u8>, want: usize) -> Result<(), Error> {
        let old = buf.len();
        let step = if want < READ_STEP { want } else { READ_STEP };
        buf.resize(old + step, 0);
        match self.stream.read(&mut buf[old..]) {
            Ok(n) => {
                buf.truncate(old + n);
                if n == 0 {
                    return Err(Error::ConnectionClosed);
                }
                Ok(())
            }
            Err(_) => {
                buf.truncate(old);
                Err(Error::ConnectionClosed)
            }
        }
    }

    /// All of `bytes`, unless the client is gone. Rattle's runtime ignores `SIGPIPE`, so a write to a closed socket
    /// fails (Zig passed `MSG_NOSIGNAL`).
    pub fn send(&mut self, bytes: &[u8]) {
        let mut done = 0;
        while !self.dead && done < bytes.len() {
            match self.stream.write(&bytes[done..]) {
                Ok(n) => {
                    if n == 0 {
                        self.dead = true;
                        return;
                    }
                    done += n;
                }
                Err(_) => {
                    self.dead = true;
                    return;
                }
            }
        }
    }

    /// A complete response.
    pub fn respond(&mut self, status: u16, content_type: &str, body: &[u8]) {
        let head = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            status,
            reason(status),
            content_type,
            body.len()
        );
        self.send(head.as_bytes());
        self.send(body);
    }

    /// Opens an event stream; follow with `event` calls. The stream ends when the connection closes.
    pub fn sse_start(&mut self) {
        self.streaming = true;
        self.send(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    }

    pub fn event(&mut self, data: &[u8]) {
        self.send(b"data: ");
        self.send(data);
        self.send(b"\n\n");
    }

    /// Whether the client hung up. It sends nothing after its request, so readable means closed or reset. The
    /// peek can't wait: `poll` has just said that the socket is readable.
    pub fn gone(&mut self) -> bool {
        if self.dead {
            return true;
        }
        if !sys::readable(self.stream.as_raw_fd(), 0) {
            return false;
        }
        let mut byte = [0u8; 1];
        match self.stream.peek(&mut byte) {
            Ok(n) => {
                if n == 0 {
                    self.dead = true;
                }
            }
            Err(_) => self.dead = true,
        }
        self.dead
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        _ => "Internal Server Error",
    }
}

/// Listens on 127.0.0.1:`port` and runs `handler(ctx, conn)` on a thread per connection. Returns only if it can't
/// listen. Rattle's `bind` sets `SO_REUSEADDR`, as Zig did, and has a backlog of 128 (Zig's was 64).
pub fn serve<T: Sync + 'static>(port: u16, ctx: &'static T, handler: fn(&T, &mut Conn)) -> Result<(), Error> {
    let listener = match TcpListener::bind(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 1), port)) {
        Ok(listener) => listener,
        Err(_) => return Err(Error::AddressInUse),
    };
    loop {
        let stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(_) => continue,
        };
        // A client that stops reading without hanging up must not hold the engine: its send fails instead.
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        // A refused thread drops the closure, and the connection with it, as Zig closed it. Dropping the handle
        // detaches the thread; the stream closes when its handler returns.
        let _ = std::thread::Builder::new().spawn(move || {
            let mut conn = Conn::new(stream);
            handler(ctx, &mut conn);
        });
    }
}

/// Where `needle` first starts in `hay`.
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.len() > hay.len() {
        return None;
    }
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Where `byte` first is in `hay` at or after `from`.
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

/// Whether `a` and `b` are the same text but for the case of ASCII letters. Zig's `std.ascii.eqlIgnoreCase`.
pub fn same_text(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if a[i].to_ascii_lowercase() != b[i].to_ascii_lowercase() {
            return false;
        }
    }
    true
}

/// `s` without the bytes of `set` at either end. Zig's `std.mem.trim`.
pub fn trim<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut start = 0;
    let mut end = s.len();
    while start < end && set.contains(&s[start]) {
        start += 1;
    }
    while end > start && set.contains(&s[end - 1]) {
        end -= 1;
    }
    &s[start..end]
}
