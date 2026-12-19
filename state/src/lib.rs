//! Conversation slots and the prefix cache. A request runs in the slot that already holds the longest stretch of its
//! prompt. The per-token histories (attention keys and values, QSA keys) are append-only, so cutting them back is
//! free; the recurrent state (GatedDeltaNet, the n-gram conv's window) is not, so a slot keeps marks of it (copies
//! the GPU makes: tens of megabytes each): one every `interval` tokens, and two near the end of its last prompt. One
//! sits a token before the end, where the next turn of the same conversation (or a retry) picks up: the rendered
//! history of a turn never matches the tokens it was generated as. The other sits `TAIL` tokens earlier, for the same
//! context under another question. A forward ends where a mark goes, but for the tail's under a chunk forward, which
//! keeps a copy as it passes (up to a block of tokens earlier, and not within its first block). The prompt's last
//! token is always a forward of its own, on the state of the mark a token before the end: a retry resumes from that
//! mark and runs that same forward, so its reply is the first run's to the bit. (mote folded the last token into a
//! chunk forward that ran to the end, so a fresh prompt's first logits came from a chunk's row and a retry's from a
//! forward of one row, which round differently: tests/api.py's "a seed is reproducible".) Ported from mote's
//! src/state.zig.
//!
//! What differs from mote:
//! - mote's `Cache` held a pointer to the model, beside the server's own. Here the model is an argument of each
//!   method that needs it, as it already was of `Slot`'s, so that one `&mut Model` is all there is.
//! - A mark owns its two buffers, which a drop frees, where mote freed them by `deinit`.

#[cfg(test)]
mod tests;

use cuda::Buffer;
use model::{Model, Recurrent, State, GDN_BLOCK, MAX_ROWS};

pub use model::Error;

/// How far before a prompt's end its second mark goes: room for a closing question.
const TAIL: usize = 256;
/// What a draft costs, in forwards of one token: its pass of the MTP head and its row of the forward.
const DRAFT_COST: f32 = 0.4;
/// What a draft copied from the text costs where there are matrix units: only its row of the forward.
const COPY_COST: f32 = 0.3;
/// The shortest run of tokens that must repeat for the tokens after its earlier occurrence to be drafted, and how far
/// back the search looks.
const COPY_MATCH: usize = 3;
const COPY_WINDOW: usize = 8192;
/// How far back a run is followed, and the lengths its chances are told apart by: of 3 or 4 tokens, 5 to 7, 8 to 15,
/// more.
const COPY_FAR: usize = 32;
const COPY_BUCKETS: usize = 4;
/// The cost a draft is given on a GPU without dynamic caching (mote: Apple M1 and M2). Every GPU CUDA runs on has it.
const OLD_GPU_COST: f32 = 0.52;
/// Drafts a run may have: a token and its drafts fill `model::SLOTS` rows (copies of the recurrent state).
const DRAFTS: usize = model::SLOTS - 1;
/// Slots a cache keeps: conversations, not copies of the recurrent state (`model::SLOTS`).
pub const SLOTS: usize = 4;

/// A copy of the recurrent state after `pos` tokens.
struct Mark {
    pos: usize,
    periodic: bool,
    gdn: Buffer,
    hist: Buffer,
}

impl Mark {
    fn state(&self) -> Recurrent<'_> {
        Recurrent { gdn: &self.gdn, hist: &self.hist, gdn_at: 0, hist_at: 0 }
    }
}

/// How many tokens a run has with one source of drafts, and the tokens a forward's time that makes.
struct Plan {
    n: usize,
    rate: f32,
}

/// What `copied` found: how many tokens, and the bucket of the run's length.
struct Copied {
    n: usize,
    bucket: usize,
}

pub struct Slot {
    pub st: State,
    /// By position, ascending.
    marks: Vec<Mark>,
    /// When a request last ran here.
    pub used: u64,
    /// Decoding: the tokens the MTP head drafted behind the last one taken, which the last forward ran too, and how
    /// many of them have come since. Row `row` of that forward holds the next token's logits.
    drafts: [u32; DRAFTS],
    drafted: usize,
    pub row: usize,
    /// How often a draft has come when those before it did, by its place in a run: a moving average, of the MTP
    /// head's drafts and of those copied from the text. `copying`: the drafts of the last forward were copied.
    comes: [f32; DRAFTS],
    copy_comes: [[f32; DRAFTS]; COPY_BUCKETS],
    copying: bool,
    bucket: usize,
    /// Runs of drafts, drafts made and drafts that came, over the slot's life.
    runs: usize,
    pub made: usize,
    pub came: usize,
}

impl Slot {
    pub fn new(st: State) -> Slot {
        Slot {
            st,
            marks: Vec::new(),
            used: 0,
            drafts: [0; DRAFTS],
            drafted: 0,
            row: 0,
            comes: [0.8; DRAFTS],
            copy_comes: [[0.3; DRAFTS], [0.5; DRAFTS], [0.75; DRAFTS], [0.9; DRAFTS]],
            copying: false,
            bucket: 0,
            runs: 0,
            made: 0,
            came: 0,
        }
    }

    /// Runs the next tokens of `prompt` the slot does not hold yet, one forward's worth: false once it holds them all,
    /// the last of them a forward of its own, its logits the first new token's.
    pub fn prefill(&mut self, md: &mut Model, prompt: &[u32], interval: usize) -> Result<bool, Error> {
        let at = self.st.ids.len();
        if at == prompt.len() {
            return Ok(false);
        }
        self.drafted = 0;
        self.row = 0;
        // A forward ends where a mark goes: the next multiple of `interval`, a token before the end, and `TAIL` before
        // that unless it is a chunk forward, which keeps the state at its last block boundary up to there (none: no
        // mark, the forward's start being that close).
        let mut end = min(min(at + md.chunk_rows, (at / interval + 1) * interval), prompt.len());
        let last = prompt.len() - 1;
        if at < last {
            end = min(end, last);
        }
        let stop = last.saturating_sub(TAIL);
        let mut keep: usize = 0;
        if at < stop && stop < end {
            if end - at > MAX_ROWS {
                keep = (stop - at) / GDN_BLOCK * GDN_BLOCK;
            } else {
                end = stop;
            }
        }
        md.forward(&mut self.st, &prompt[at..end], keep, end == prompt.len())?;
        let md: &Model = md;
        if keep != 0 {
            mark(&mut self.marks, md, false, at + keep, &md.kept())?;
        }
        if end == last || end == stop || end % interval == 0 {
            let periodic = end % interval == 0 && end != last && end != stop;
            mark(&mut self.marks, md, periodic, end, &self.st.recurrent(md, self.st.cur as usize))?;
        }
        Ok(true)
    }

    /// Takes `token`, the next of the reply: row `row` of the model's logits is then the token's after it. With an MTP
    /// head, the head drafts the tokens to follow and one forward runs the token and its drafts; a token that then
    /// comes as drafted has been run, the state after it in the slot after.
    pub fn next(&mut self, md: &mut Model, token: u32) -> Result<(), Error> {
        if self.row < self.drafted {
            let came = self.drafts[self.row] == token;
            let row = self.row;
            let rate = if self.copying { &mut self.copy_comes[self.bucket][row] } else { &mut self.comes[row] };
            *rate += ((if came { 1.0 } else { 0.0 }) - *rate) / 16.0;
            if came {
                self.row += 1;
                self.came += 1;
                self.st.cur += 1;
                self.st.ids.push(token);
                return Ok(());
            }
        }
        let mut ids = [0u32; model::SLOTS];
        ids[0] = token;
        // The drafts come from the MTP head, or from the text where it repeats (an edit, a quote, a list): from
        // whichever makes more tokens a forward's time, the copy having no pass of the head to pay for.
        let mut copy = [0u32; DRAFTS];
        let found = copied(&self.st.ids, token, &mut copy);
        self.bucket = found.bucket;
        let room = min(md.slots, md.ctx - self.st.ids.len());
        let dynamic = md.dev.dynamic_caching();
        let by_head = if md.hp.mtp { plan(&self.comes, if dynamic { DRAFT_COST } else { OLD_GPU_COST }, room) } else { Plan { n: 1, rate: 1.0 } };
        let by_copy = plan(&self.copy_comes[self.bucket], if dynamic { COPY_COST } else { OLD_GPU_COST }, min(room, 1 + found.n));
        self.copying = by_copy.rate > by_head.rate;
        let mut n = if self.copying { by_copy.n } else { by_head.n };
        // Every so often one more is made all the same: its chance is only known from trying.
        self.runs += 1;
        let most = if self.copying {
            min(room, 1 + found.n)
        } else if md.hp.mtp {
            room
        } else {
            1
        };
        if self.runs % 16 == 0 && n < most {
            n += 1;
        }
        if self.copying {
            ids[1..n].copy_from_slice(&copy[..n - 1]);
        } else {
            for i in 1..n {
                ids[i] = md.draft(&self.st, ids[i - 1], i - 1)?;
            }
        }
        md.forward(&mut self.st, &ids[..n], 0, true)?;
        // The drafts stand once they come.
        let kept = self.st.ids.len() - (n - 1);
        self.st.ids.truncate(kept);
        self.st.cur = 0;
        self.drafts[..n - 1].copy_from_slice(&ids[1..n]);
        self.drafted = n - 1;
        self.made += n - 1;
        self.row = 0;
        Ok(())
    }

    /// Cuts the slot back to its last state at or before `keep` tokens, unless it holds no more than that.
    fn rewind(&mut self, md: &Model, keep: usize) {
        while self.marks.len() > 0 && self.marks[self.marks.len() - 1].pos > keep {
            // Dropping the mark frees its buffers, which only copies (which wait) have used.
            self.marks.pop();
        }
        if self.st.ids.len() <= keep {
            return;
        }
        match self.marks.last() {
            Some(m) => self.st.restore(md, Some(&m.state()), m.pos),
            None => self.st.restore(md, None, 0),
        }
    }
}

fn min(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

/// How many tokens a run has with a source of drafts that come as often as `comes` says (those before one too), each
/// costing `cost` forwards of one token, at most `limit` tokens: one more draft is worth its cost while the chance
/// that it comes beats the tokens a forward's time the run makes without it. And the tokens a forward's time that
/// makes.
fn plan(comes: &[f32; DRAFTS], cost: f32, limit: usize) -> Plan {
    let mut chance: f32 = 1.0;
    let mut tokens: f32 = 1.0;
    let mut time: f32 = 1.0;
    let mut n: usize = 1;
    while n < limit {
        chance *= comes[n - 1];
        if chance * time < cost * tokens {
            break;
        }
        tokens += chance;
        time += cost;
        n += 1;
    }
    Plan { n, rate: tokens / time }
}

/// The tokens that followed the longest earlier run of the text's last tokens (those of `ids` and `token`), the
/// latest of the longest, up to `out.len()` of them, into `out`: how many, and how long the run is, as the bucket its
/// chance of coming is kept in: a repeat of a few tokens is a phrase that happens, one of many is a quote.
fn copied(ids: &[u32], token: u32, out: &mut [u32; DRAFTS]) -> Copied {
    let len = ids.len();
    let mut best: usize = 0;
    let mut from: usize = 0;
    // The latest token has nothing after it yet: the earlier runs end before it.
    let mut at = len.saturating_sub(2);
    let stop = len.saturating_sub(COPY_WINDOW);
    // `ids[at]` would be the run's last token; the run goes back from it as far as the text before does.
    while at > stop && best < COPY_FAR {
        if ids[at - 1] == ids[len - 1] && ids[at] == token {
            let mut run: usize = 2;
            while run < COPY_FAR && at >= run && ids[at - run] == ids[len - run] {
                run += 1;
            }
            if run > best {
                best = run;
                from = at + 1;
            }
        }
        at -= 1;
    }
    if best < COPY_MATCH {
        return Copied { n: 0, bucket: 0 };
    }
    let n = min(len - from, out.len());
    out[..n].copy_from_slice(&ids[from..from + n]);
    let bucket = if best < 5 {
        0
    } else if best < 8 {
        1
    } else if best < 16 {
        2
    } else {
        3
    };
    Copied { n, bucket }
}

/// Keeps `state`, the recurrent state after `pos` tokens, among `marks`.
fn mark(marks: &mut Vec<Mark>, md: &Model, periodic: bool, pos: usize, state: &Recurrent) -> Result<(), Error> {
    if marks.len() > 0 && marks[marks.len() - 1].pos == pos {
        return Ok(());
    }
    // The marks near the end of the prompt before have served: the older one's memory goes to this one.
    let mut near: usize = 0;
    for old in marks.iter() {
        if !old.periodic {
            near += 1;
        }
    }
    let mut reused: Option<Mark> = None;
    if !periodic && near >= 2 {
        let mut at: Option<usize> = None;
        for i in 0..marks.len() {
            if at.is_none() && !marks[i].periodic {
                at = Some(i);
            }
        }
        if let Some(i) = at {
            reused = Some(marks.remove(i));
        }
    }
    let m = match reused {
        Some(old) => Mark { pos, periodic, gdn: old.gdn, hist: old.hist },
        None => Mark { pos, periodic, gdn: md.dev.buffer(md.hp.gdn_state())?, hist: md.dev.buffer(md.hp.hist_bytes())? },
    };
    md.copy_recurrent(&m.state(), state);
    marks.push(m);
    Ok(())
}

/// The longest prefix `a` and `b` share: Zig's `indexOfDiff`, or the length where they are equal.
fn shared_prefix(a: &[u32], b: &[u32]) -> usize {
    let n = min(a.len(), b.len());
    let mut i = 0;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

pub struct Cache {
    pub slots: [Option<Slot>; SLOTS],
    clock: u64,
    /// Tokens between periodic marks: 8,192, more where the context would take over 16 of them.
    pub interval: usize,
}

impl Cache {
    pub fn new(md: &Model) -> Cache {
        let sixteenth = md.ctx / 16;
        Cache { slots: [None, None, None, None], clock: 0, interval: if sixteenth > 8192 { sixteenth } else { 8192 } }
    }

    /// Runs the first `count` slots once, the first over a full forward: a slot's buffers, its marks' and the weights
    /// are slow the first time the GPU takes them, which is now rather than in a request. A slot left out takes its
    /// memory when a conversation first needs it.
    pub fn warm(&mut self, md: &mut Model, count: usize) -> Result<(), Error> {
        let mut ids: Vec<u32> = Vec::new();
        for i in 0..min(md.chunk_rows + 1, md.ctx) {
            ids.push((1000 + 7 * i) as u32);
        }
        let interval = self.interval;
        for i in 0..count {
            let mut slot = Slot::new(State::new(md)?);
            let prompt: &[u32] = if i == 0 { &ids } else { &ids[..2] };
            while slot.prefill(md, prompt, interval)? {}
            slot.rewind(md, 0);
            self.slots[i] = Some(slot);
        }
        Ok(())
    }

    /// The slot to run `prompt` in, cut back to the longest stretch of the prompt it can resume from: the one sharing
    /// the longest prefix when that is over half the prompt, else the one unused longest (a side request does not
    /// evict the conversation it interrupts).
    pub fn acquire(&mut self, md: &mut Model, prompt: &[u32]) -> Result<&mut Slot, Error> {
        let md: &Model = md;
        let mut shared = [0usize; SLOTS];
        let mut best: usize = 0;
        let mut oldest: usize = 0;
        for i in 0..SLOTS {
            shared[i] = match &self.slots[i] {
                Some(x) => shared_prefix(&x.st.ids, prompt),
                None => 0,
            };
            if shared[i] > shared[best] {
                best = i;
            }
            if used(&self.slots[i]) < used(&self.slots[oldest]) {
                oldest = i;
            }
        }
        let at = if 2 * shared[best] > prompt.len() { best } else { oldest };
        if self.slots[at].is_none() {
            self.slots[at] = Some(Slot::new(State::new(md)?));
        }
        self.clock += 1;
        let clock = self.clock;
        let slot = match &mut self.slots[at] {
            Some(slot) => slot,
            None => unreachable!(),
        };
        slot.used = clock;
        // A token is always left to run: its logits are the reply's first.
        slot.rewind(md, min(shared[at], prompt.len() - 1));
        Ok(slot)
    }
}

/// When a slot last ran a request: 0 for none.
fn used(slot: &Option<Slot>) -> u64 {
    match slot {
        Some(x) => x.used,
        None => 0,
    }
}
