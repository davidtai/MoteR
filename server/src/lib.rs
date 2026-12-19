//! The OpenAI-compatible surface: `POST /v1/chat/completions` (stream and non-stream), `GET /v1/models`,
//! `GET /health`. One generation runs at a time; other requests wait on the engine's lock. Ported from mote's
//! src/api.zig.
//!
//! mote's `Server` held the model, the cache and the lock side by side, and a `Run` pointed back into it. Here what
//! a generation changes is an `Engine` behind the `Mutex`, and a `Run` borrows the model and its slot from the
//! engine that the caller has locked. What no generation changes (the tokenizer, the name, the sampling defaults,
//! the end tokens, the context) stays outside the lock.

mod base64;

use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use chat::{Call, Effort, Parser, Renderer};
use http::Conn;
use json::{write_string, Number, Value};
use model::sample::{Rng, Sampler, MAX_CANDS};
use model::{Cand, Image, Model};
use state::{Cache, Slot};
use tokenizer::Tokenizer;

/// `top_logprobs` at most (OpenAI's own limit).
const MAX_TOP_LOGPROBS: f64 = 20.0;
/// Images whose rows stay at hand: one more drops the one unused longest.
const IMAGES_KEPT: usize = 32;

/// An error that ends a request with a 500 (or, in the agent, the program). Its `name` is Zig's `@errorName`.
#[derive(Debug)]
pub enum Fault {
    Model(model::Error),
    Chat(chat::Error),
    Vision(vision::Error),
}

impl Fault {
    pub fn name(&self) -> String {
        match self {
            Fault::Model(e) => format!("{:?}", e),
            Fault::Chat(e) => e.name().to_string(),
            Fault::Vision(e) => format!("{:?}", e),
        }
    }
}

/// What a generation changes: the one lock guards all of it.
pub struct Engine {
    pub md: Box<Model>,
    pub cache: Cache,
    /// What makes an image the trunk's rows, where the server has the model's vision tower.
    pub tower: Option<vision::Tower>,
    pub requests: u64,
}

pub struct Server {
    pub tok: Tokenizer,
    pub model_name: Vec<u8>,
    /// Sampling where a request does not say: the model's own (GGUF `general.sampling.*`).
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// The tokens that end a reply.
    pub eos: [u32; 2],
    /// The model's context, `md.ctx`, which no generation changes.
    pub ctx: usize,
    pub engine: Mutex<Engine>,
}

impl Server {
    pub fn handle(&self, conn: &mut Conn) {
        let req = match conn.read() {
            Ok(req) => req,
            Err(e) => {
                return match e {
                    http::Error::ConnectionClosed => {}
                    http::Error::LengthRequired => fail(conn, 411, None, b"a Content-Length is required"),
                    http::Error::BodyTooLarge => fail(conn, 413, None, b"request body too large"),
                    _ => fail(conn, 400, None, b"malformed request"),
                };
            }
        };
        let get = req.method() == b"GET";
        if get && req.path() == b"/health" {
            return conn.respond(200, "application/json", b"{\"status\":\"ok\"}");
        }
        if get && req.path() == b"/v1/models" {
            let mut body: Vec<u8> = Vec::new();
            body.extend_from_slice(b"{\"object\":\"list\",\"data\":[{\"id\":");
            write_string(&mut body, &self.model_name);
            body.extend_from_slice(b",\"object\":\"model\",\"owned_by\":\"mote\"}]}");
            return conn.respond(200, "application/json", &body);
        }
        if req.path() == b"/v1/chat/completions" {
            if req.method() != b"POST" {
                return fail(conn, 405, None, b"use POST");
            }
            if let Err(e) = self.chat_completions(conn, req.body()) {
                fail(conn, 500, None, e.name().as_bytes());
            }
            return;
        }
        fail(conn, 404, None, b"no such endpoint");
    }

    fn chat_completions(&self, conn: &mut Conn, body: &[u8]) -> Result<(), Fault> {
        let root = match json::parse(body) {
            Ok(root) => root,
            Err(_) => return Ok(fail(conn, 400, None, b"request body is not valid JSON")),
        };
        if root.as_object().is_none() {
            return Ok(fail(conn, 400, None, b"request body must be a JSON object"));
        }
        let messages = match field(&root, "messages") {
            Some(m) => m,
            None => return Ok(fail(conn, 400, None, b"`messages` is required")),
        };
        let messages = match messages.as_array() {
            Some(items) => items,
            None => return Ok(fail(conn, 400, None, b"`messages` must be an array")),
        };
        // What Mote does not do is refused, not ignored: several choices, and output constrained to JSON.
        if or(number(field(&root, "n")), 1.0) != 1.0 {
            return Ok(fail(conn, 400, None, b"`n` must be 1"));
        }
        if let Some(format) = string(field_in(field(&root, "response_format"), "type")) {
            if format != b"text" {
                return Ok(fail(conn, 400, None, b"`response_format` is not supported"));
            }
        }
        let no_tools = string(field(&root, "tool_choice")) == Some(&b"none"[..]);
        let one_call = !boolean(field(&root, "parallel_tool_calls")).unwrap_or(true);
        let tools: &[Value] = match field(&root, "tools") {
            Some(t) => match t.as_array() {
                Some(items) => {
                    if no_tools {
                        &[]
                    } else {
                        items
                    }
                }
                None => &[],
            },
            None => &[],
        };
        let stream = boolean(field(&root, "stream")).unwrap_or(false);
        let include_usage = boolean(field_in(field(&root, "stream_options"), "include_usage")).unwrap_or(false);
        let effort = effort_of(&root);
        let asked = match number(field(&root, "max_completion_tokens")) {
            Some(n) => Some(n),
            None => number(field(&root, "max_tokens")),
        };
        let limit: usize = match asked {
            Some(n) => n.max(0.0) as usize,
            None => usize::MAX,
        };
        let top_logprobs: Option<usize> = if boolean(field(&root, "logprobs")).unwrap_or(false) {
            Some(or(number(field(&root, "top_logprobs")), 0.0).max(0.0).min(MAX_TOP_LOGPROBS) as usize)
        } else {
            None
        };
        let mut stops: Vec<Vec<u8>> = Vec::new();
        if let Some(s) = field(&root, "stop") {
            match s {
                Value::String(one) => stops.push(one.as_bytes().to_vec()),
                Value::Array(many) => {
                    for one in many {
                        if let Some(text) = one.as_str() {
                            stops.push(text.as_bytes().to_vec());
                        }
                    }
                }
                _ => {}
            }
        }

        let mut ids: Vec<u32> = Vec::new();
        let mut images: Vec<Value> = Vec::new();
        let mut renderer = Renderer { tok: &self.tok, out: &mut ids, images: Some(&mut images) };
        if let Err(e) = renderer.render(messages, tools, effort) {
            return Ok(fail(conn, 400, None, e.name().as_bytes()));
        }

        let mut guard = self.engine.lock().unwrap();
        let engine: &mut Engine = &mut *guard;
        if conn.gone() {
            return Ok(());
        }
        engine.requests += 1;
        let requests = engine.requests;
        if !images.is_empty() {
            match self.see(engine, &mut ids, &images) {
                Ok(()) => {}
                Err(Sight::Fault(e)) => return Err(e),
                Err(Sight::NoVisionTower) => {
                    return Ok(fail(conn, 400, None, b"images need the model's vision tower: start mote with --mmproj"));
                }
                Err(Sight::BadImage) => {
                    return Ok(fail(conn, 400, None, b"an image must be a base64 `data:` URL of a picture ImageIO reads"));
                }
            }
        }
        if ids.len() >= self.ctx {
            let text = format!("the prompt is {} tokens, the context {} (--ctx)", ids.len(), self.ctx);
            return Ok(fail(conn, 400, Some("context_length_exceeded"), text.as_bytes()));
        }
        let mut head: Vec<u8> = Vec::new();
        head.extend_from_slice(format!("\"id\":\"chatcmpl-{:08x}\",\"created\":{},\"model\":", requests, unix_time()).as_bytes());
        write_string(&mut head, &self.model_name);
        let mut reply = Reply {
            head,
            call_id: requests,
            stream,
            logprobs: Vec::new(),
            reasoning: 0,
            content: 0,
            calls: 0,
            buf: Vec::new(),
        };
        if stream {
            conn.sse_start();
            reply.chunk(conn, b"\"role\":\"assistant\",\"content\":\"\"", None);
        }

        let seed = match number(field(&root, "seed")) {
            Some(s) => s,
            None => (clock_ns() % (1 << 52)) as f64,
        };
        let sampler = Sampler {
            temperature: or(number(field(&root, "temperature")), self.temperature as f64) as f32,
            top_k: or(number(field(&root, "top_k")), self.top_k as f64).max(0.0) as usize,
            top_p: or(number(field(&root, "top_p")), self.top_p as f64) as f32,
            rng: Rng::new(seed.abs() as u64),
        };
        let mut run = match self.start(engine, &ids, sampler, Some(&mut *conn))? {
            Some(run) => run,
            None => return Ok(()),
        };
        let mut parser = Parser::new(&self.tok, tools, &stops, effort != Effort::Off).map_err(Fault::Chat)?;
        while run.made < limit {
            let token = match run.next()? {
                Some(token) => token,
                None => break,
            };
            parser.feed(token);
            if let Some(n) = top_logprobs {
                self.logprob(&mut reply.logprobs, &run.cands, run.lse, run.pick, n);
            }
            reply.send(conn, &parser);
            if parser.stopped || (one_call && !parser.calls.is_empty()) {
                run.ended = true;
                break;
            }
            if conn.gone() {
                return Ok(());
            }
        }
        parser.finish();
        let finish = if !run.ended {
            "length"
        } else if !parser.calls.is_empty() {
            "tool_calls"
        } else {
            "stop"
        };
        eprint!("request {}: ", requests);
        run.log();

        let usage = format!(
            "\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
            ids.len(),
            run.made,
            ids.len() + run.made,
            run.cached
        );
        reply.end(conn, &parser, finish, usage.as_bytes(), include_usage);
        if !stream {
            conn.respond(200, "application/json", &reply.buf);
        }
        Ok(())
    }

    /// Puts each image's tokens where `ids` has its `<|image_pad|>`: `images` are the prompt's, in order, as their
    /// message parts give them (a `data:` URL, or an object with one as `url`). An image's rows are the tower's
    /// work once, while the model keeps them.
    fn see(&self, engine: &mut Engine, ids: &mut Vec<u32>, images: &[Value]) -> Result<(), Sight> {
        let Engine { md, tower, requests, .. } = engine;
        let tower = match tower {
            Some(t) => t,
            None => return Err(Sight::NoVisionTower),
        };
        let requests = *requests;
        let image_pad = md.image_pad;
        let kept: &mut Vec<Image> = &mut md.images;
        let prompt = ids.clone();
        ids.clear();
        let mut next = 0;
        for id in prompt {
            if id != image_pad {
                ids.push(id);
                continue;
            }
            if next == images.len() {
                return Err(Sight::BadImage);
            }
            let url = match images[next].as_str() {
                Some(url) => url,
                None => match field(&images[next], "url").and_then(Value::as_str) {
                    Some(url) => url,
                    None => return Err(Sight::BadImage),
                },
            };
            next += 1;
            let marker = ";base64,";
            if !url.starts_with("data:") {
                return Err(Sight::BadImage);
            }
            let text = match url.find(marker) {
                Some(at) => &url[at + marker.len()..],
                None => return Err(Sight::BadImage),
            };
            let bytes = match base64::decode(text.as_bytes()) {
                Some(bytes) => bytes,
                None => return Err(Sight::BadImage),
            };
            let key = 1u32 << 31 | (fnv1a(&bytes) as u32);
            let mut found: Option<usize> = None;
            for (i, image) in kept.iter().enumerate() {
                if image.id == key {
                    found = Some(i);
                    break;
                }
            }
            let at = match found {
                Some(i) => i,
                None => {
                    let rows = match tower.embed(&bytes) {
                        Ok(rows) => rows,
                        Err(e) => return Err(Sight::of(e)),
                    };
                    // Room for it: the image unused longest goes, unless this prompt holds that one too.
                    let mut oldest = 0;
                    for (i, image) in kept.iter().enumerate() {
                        if image.used < kept[oldest].used {
                            oldest = i;
                        }
                    }
                    if kept.len() >= IMAGES_KEPT && kept[oldest].used != requests {
                        kept.swap_remove(oldest);
                    }
                    kept.push(Image { id: key, gh: rows.gh, gw: rows.gw, rows: rows.rows, used: 0 });
                    kept.len() - 1
                }
            };
            kept[at].used = requests;
            let count = (kept[at].gh * kept[at].gw) as usize;
            for _ in 0..count {
                ids.push(key);
            }
        }
        Ok(())
    }

    /// Runs the prompt `ids` in the slot that holds the most of it, for a reply whose tokens `sampler` picks.
    /// `None`: `conn`'s client left meanwhile.
    pub fn start<'e>(
        &self,
        engine: &'e mut Engine,
        ids: &[u32],
        sampler: Sampler,
        mut conn: Option<&mut Conn>,
    ) -> Result<Option<Run<'e>>, Fault> {
        let clock = Instant::now();
        let interval = engine.cache.interval;
        let Engine { md, cache, .. } = engine;
        let md: &'e mut Model = &mut **md;
        let slot: &'e mut Slot = cache.acquire(&mut *md, ids).map_err(Fault::Model)?;
        let cached = slot.st.ids.len();
        while slot.prefill(&mut *md, ids, interval).map_err(Fault::Model)? {
            if let Some(c) = &mut conn {
                if c.gone() {
                    return Ok(None);
                }
            }
        }
        let drafts = [slot.came, slot.made];
        Ok(Some(Run {
            md,
            slot,
            eos: self.eos,
            sampler,
            prompt: ids.len(),
            cached,
            prefill_rate: rate(ids.len() - cached, clock),
            clock: Instant::now(),
            drafts,
            made: 0,
            last: None,
            cands: [Cand { id: 0, logit: 0.0 }; MAX_CANDS],
            pick: 0,
            lse: 0.0,
            ended: false,
        }))
    }

    /// One token's entry of `logprobs.content`, comma-separated onto `out`: the pick, then the `n` likeliest.
    fn logprob(&self, out: &mut Vec<u8>, cands: &[Cand], lse: f32, pick: usize, n: usize) {
        if !out.is_empty() {
            out.push(b',');
        }
        out.push(b'{');
        self.token_logprob(out, cands[pick], lse);
        out.extend_from_slice(b",\"top_logprobs\":[");
        for i in 0..n {
            out.extend_from_slice(if i > 0 { b",{" } else { b"{" });
            self.token_logprob(out, cands[i], lse);
            out.push(b'}');
        }
        out.extend_from_slice(b"]}");
    }

    fn token_logprob(&self, out: &mut Vec<u8>, c: Cand, lse: f32) {
        let text = &self.tok.tokens()[c.id as usize];
        out.extend_from_slice(b"\"token\":");
        write_string(out, text);
        out.extend_from_slice(format!(",\"logprob\":{},\"bytes\":[", json::fixed32(c.logit - lse, 6)).as_bytes());
        for (i, b) in text.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(format!("{}", b).as_bytes());
        }
        out.push(b']');
    }
}

/// Why the images of a prompt could not be seen.
enum Sight {
    NoVisionTower,
    BadImage,
    Fault(Fault),
}

impl Sight {
    /// vision.zig's errors as api.zig sorted them: out of memory and a failed GPU command end the request with a
    /// 500, a missing tower and anything else are the request's fault.
    fn of(e: vision::Error) -> Sight {
        match e {
            vision::Error::NoVisionTower => Sight::NoVisionTower,
            vision::Error::OutOfMemory | vision::Error::GpuCommandFailed => Sight::Fault(Fault::Vision(e)),
            _ => Sight::BadImage,
        }
    }
}

/// A reply in the making: its prompt has run, and `next` gives its tokens.
pub struct Run<'e> {
    md: &'e mut Model,
    slot: &'e mut Slot,
    eos: [u32; 2],
    sampler: Sampler,
    /// The prompt's tokens, how many of them the slot already held, and the rate the others ran at.
    pub prompt: usize,
    pub cached: usize,
    pub prefill_rate: f64,
    /// When the prompt had run, and the slot's drafts (those that came, those made) by then.
    clock: Instant,
    drafts: [usize; 2],
    /// The reply's tokens so far; the last of them is run when the one after it is asked for.
    pub made: usize,
    last: Option<u32>,
    /// What the last token was picked from, which of them it is, and the log of the sum of every token's
    /// exponential.
    pub cands: [Cand; MAX_CANDS],
    pub pick: usize,
    pub lse: f32,
    /// The model ended the reply (or its caller did).
    pub ended: bool,
}

impl<'e> Run<'e> {
    /// The reply's next token: `None` once the model ends it (`ended`) or the context is full.
    pub fn next(&mut self) -> Result<Option<u32>, Fault> {
        if let Some(token) = self.last {
            self.slot.next(&mut *self.md, token).map_err(Fault::Model)?;
        }
        self.last = None;
        if self.slot.st.ids.len() >= self.md.ctx {
            return Ok(None);
        }
        self.lse = self.md.top(self.slot.row, &mut self.cands);
        self.pick = self.sampler.pick(&self.cands);
        let token = self.cands[self.pick].id;
        self.ended = token == self.eos[0] || token == self.eos[1];
        if self.ended {
            return Ok(None);
        }
        self.last = Some(token);
        self.made += 1;
        Ok(Some(token))
    }

    /// Tokens a second the reply has come at.
    pub fn speed(&self) -> f64 {
        rate(self.made, self.clock)
    }

    /// A line to stderr: what ran, and how fast.
    pub fn log(&mut self) {
        eprint!(
            "{} prompt tokens ({} cached) at {} tok/s, {} generated at {} tok/s, {} of {} drafts came\n",
            self.prompt,
            self.cached,
            json::fixed64(self.prefill_rate, 0),
            self.made,
            json::fixed64(self.speed(), 1),
            self.slot.came - self.drafts[0],
            self.slot.made - self.drafts[1]
        );
        self.md.report();
    }
}

/// A reply on its way out: as chunks while it is generated (`stream`), or as one body at the end.
struct Reply {
    /// `"id":..,"created":..,"model":..`: what every chunk and the body start with.
    head: Vec<u8>,
    call_id: u64,
    stream: bool,
    /// `logprobs.content` entries not sent yet (all of them, without a stream).
    logprobs: Vec<u8>,
    /// How much of the parser's output is sent.
    reasoning: usize,
    content: usize,
    calls: usize,
    buf: Vec<u8>,
}

impl Reply {
    /// A chunk whose delta object holds `delta`, with the pending logprobs. `finish`: the choice's last.
    fn chunk(&mut self, conn: &mut Conn, delta: &[u8], finish: Option<&str>) {
        self.buf.clear();
        self.buf.push(b'{');
        self.buf.extend_from_slice(&self.head);
        self.buf.extend_from_slice(b",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{");
        self.buf.extend_from_slice(delta);
        self.buf.push(b'}');
        if !self.logprobs.is_empty() {
            self.buf.extend_from_slice(b",\"logprobs\":{\"content\":[");
            self.buf.extend_from_slice(&self.logprobs);
            self.buf.extend_from_slice(b"]}");
        }
        self.logprobs.clear();
        match finish {
            Some(f) => {
                self.buf.extend_from_slice(b",\"finish_reason\":\"");
                self.buf.extend_from_slice(f.as_bytes());
                self.buf.extend_from_slice(b"\"}]}");
            }
            None => self.buf.extend_from_slice(b",\"finish_reason\":null}]}"),
        }
        conn.event(&self.buf);
    }

    /// Streams what the parser has that is new.
    fn send(&mut self, conn: &mut Conn, p: &Parser) {
        if !self.stream {
            return;
        }
        let mut delta: Vec<u8> = Vec::new();
        if p.reasoning.len() > self.reasoning {
            delta.extend_from_slice(b"\"reasoning_content\":");
            write_string(&mut delta, &p.reasoning[self.reasoning..]);
            self.reasoning = p.reasoning.len();
            self.chunk(conn, &delta, None);
        }
        if p.content.len() > self.content {
            delta.clear();
            delta.extend_from_slice(b"\"content\":");
            write_string(&mut delta, &p.content[self.content..]);
            self.content = p.content.len();
            self.chunk(conn, &delta, None);
        }
        while self.calls < p.calls.len() {
            delta.clear();
            delta.extend_from_slice(b"\"tool_calls\":[");
            self.call(&mut delta, &p.calls[self.calls], self.calls, true);
            delta.push(b']');
            self.chunk(conn, &delta, None);
            self.calls += 1;
        }
    }

    fn call(&self, out: &mut Vec<u8>, c: &Call, index: usize, indexed: bool) {
        out.push(b'{');
        if indexed {
            out.extend_from_slice(format!("\"index\":{},", index).as_bytes());
        }
        out.extend_from_slice(format!("\"id\":\"call_{:08x}{}\",\"type\":\"function\",\"function\":{{\"name\":", self.call_id, index).as_bytes());
        write_string(out, &c.name);
        out.extend_from_slice(b",\"arguments\":");
        write_string(out, &c.arguments);
        out.extend_from_slice(b"}}");
    }

    /// The reply's end: the last chunks of a stream, or the whole body into `buf`.
    fn end(&mut self, conn: &mut Conn, p: &Parser, finish: &str, usage: &[u8], include_usage: bool) {
        if self.stream {
            self.send(conn, p);
            self.chunk(conn, b"", Some(finish));
            if include_usage {
                self.buf.clear();
                self.buf.push(b'{');
                self.buf.extend_from_slice(&self.head);
                self.buf.extend_from_slice(b",\"object\":\"chat.completion.chunk\",\"choices\":[],");
                self.buf.extend_from_slice(usage);
                self.buf.push(b'}');
                conn.event(&self.buf);
            }
            return conn.event(b"[DONE]");
        }
        let mut out: Vec<u8> = Vec::new();
        out.push(b'{');
        out.extend_from_slice(&self.head);
        out.extend_from_slice(b",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        // As OpenAI: no content beside tool calls is null.
        if p.content.is_empty() && !p.calls.is_empty() {
            out.extend_from_slice(b"null");
        } else {
            write_string(&mut out, &p.content);
        }
        if !p.reasoning.is_empty() {
            out.extend_from_slice(b",\"reasoning_content\":");
            write_string(&mut out, &p.reasoning);
        }
        if !p.calls.is_empty() {
            out.extend_from_slice(b",\"tool_calls\":[");
            for (i, c) in p.calls.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                self.call(&mut out, c, i, false);
            }
            out.push(b']');
        }
        out.push(b'}');
        if !self.logprobs.is_empty() {
            out.extend_from_slice(b",\"logprobs\":{\"content\":[");
            out.extend_from_slice(&self.logprobs);
            out.extend_from_slice(b"]}");
        }
        out.extend_from_slice(b",\"finish_reason\":\"");
        out.extend_from_slice(finish.as_bytes());
        out.extend_from_slice(b"\"}],");
        out.extend_from_slice(usage);
        out.push(b'}');
        self.buf = out;
    }
}

/// OpenAI's `reasoning_effort` words (and the `enable_thinking` switch Qwen clients send) as Qwen4's four levels.
fn effort_of(root: &Value) -> Effort {
    let kwargs = field(root, "chat_template_kwargs");
    let thinking = match boolean(field(root, "enable_thinking")) {
        Some(on) => on,
        None => boolean(field_in(kwargs, "enable_thinking")).unwrap_or(true),
    };
    if !thinking {
        return Effort::Off;
    }
    let word = match string(field(root, "reasoning_effort")) {
        Some(word) => word,
        None => return Effort::High,
    };
    match word {
        b"off" | b"none" => Effort::Off,
        b"minimal" | b"low" => Effort::Low,
        b"xhigh" | b"max" => Effort::Xhigh,
        _ => Effort::High,
    }
}

/// A member of an object: `None` for a missing key, a `null`, or a value that is no object.
pub fn field<'v>(v: &'v Value, key: &str) -> Option<&'v Value> {
    match v.get(key) {
        Some(Value::Null) => None,
        found => found,
    }
}

/// `field` of a value that may be missing, as Zig's `field(x orelse .null, key)`.
fn field_in<'v>(v: Option<&'v Value>, key: &str) -> Option<&'v Value> {
    match v {
        Some(v) => field(v, key),
        None => None,
    }
}

/// The bytes of a string value.
pub fn string<'v>(v: Option<&'v Value>) -> Option<&'v [u8]> {
    match v {
        Some(Value::String(s)) => Some(s.as_bytes()),
        _ => None,
    }
}

pub fn boolean(v: Option<&Value>) -> Option<bool> {
    match v {
        Some(Value::Bool(b)) => Some(*b),
        _ => None,
    }
}

/// A number that Zig read as an integer or a float; `None` for one it kept as text (past `i64` or `f64`).
pub fn number(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(text)) => match json::number(text) {
            Number::Integer(i) => Some(i as f64),
            Number::Float(f) => Some(f),
            Number::Text => None,
        },
        _ => None,
    }
}

fn or(v: Option<f64>, default: f64) -> f64 {
    match v {
        Some(x) => x,
        None => default,
    }
}

/// Tokens a second since `t0`.
fn rate(tokens: usize, t0: Instant) -> f64 {
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    tokens as f64 * 1000.0 / ms.max(1e-3)
}

/// Seconds since the Unix epoch. mote's `os.unixTime`.
fn unix_time() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(_) => 0,
    }
}

/// Nanoseconds of the wall clock, for a seed that no request gave. mote read its monotonic clock, which only has to
/// differ from one request to the next.
pub fn clock_ns() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as u64,
        Err(_) => 0,
    }
}

/// FNV-1a over the bytes of an image: the key that tells it from another in the prefix cache. mote used Wyhash,
/// which Rattle's library lacks; the key need only be the same for the same bytes within one process.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// An OpenAI-shaped error: the response, or an event when the reply is already streaming.
fn fail(conn: &mut Conn, status: u16, code: Option<&str>, message: &[u8]) {
    let mut body: Vec<u8> = Vec::new();
    body.extend_from_slice(b"{\"error\":{\"message\":");
    write_string(&mut body, message);
    body.extend_from_slice(b",\"type\":\"");
    body.extend_from_slice(if status < 500 { b"invalid_request_error" } else { b"server_error" });
    body.extend_from_slice(b"\",\"code\":");
    match code {
        Some(c) => write_string(&mut body, c.as_bytes()),
        None => body.extend_from_slice(b"null"),
    }
    body.extend_from_slice(b"}}");
    if conn.streaming {
        conn.event(&body);
    } else {
        conn.respond(status, "application/json", &body);
    }
}
