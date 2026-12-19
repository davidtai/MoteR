//! Running the programs: mote's `forward`, `draft`, `run`, and the staging of a forward's inputs (the control
//! block, the n-gram table's rows and the token embedding's rows).

use cuda::{Buffer, Commands};

use crate::layout;
use crate::zmath;
use crate::program::{Program, Src, When};
use crate::{is_image, plain, Cand, Error, Hparams, Model, Pos, State, Timing, CHUNK, EARLY_STEPS, MAX_ROWS, NAX_SMALL_CHUNK_ROWS, QSA_SCORE_BLOCKS, QSA_SCORE_SGS, ROPE_PAIRS, SMALL_CHUNK_ROWS};

/// The most threads a copy of rows takes: mote's worker pool had `min(cpus, 16)`.
const COPY_THREADS: usize = 16;

/// Rope's cos and sin of a token at `at` into `f`, at word `cos` and `sin`: frequency i turning by the place on axis
/// i % 3. As the reference: the angle and its cos / sin in f32.
fn angles(f: &mut [f32], cos: usize, sin: usize, inv_freq: &[f32; ROPE_PAIRS], at: Pos) {
    for i in 0..ROPE_PAIRS {
        let a = at[i % 3] as f32;
        f[cos + i] = zmath::cos(a * inv_freq[i]);
        f[sin + i] = zmath::sin(a * inv_freq[i]);
    }
}

/// The words of row `m` of one of the control block's tables of angles.
fn row(table: usize, m: usize) -> usize {
    table + m * ROPE_PAIRS
}

/// Copies item i of `rows` (a row index of `src`) into `dst` at row i, `row` bytes each: over threads where
/// `parallel`, each taking a run of the items. mote's `parallelFor` callbacks did the same copy.
fn copy_rows(dst: &mut [u8], src: &[u8], rows: &[u64], row: usize, parallel: bool) {
    let items = rows.len();
    if items == 0 {
        return;
    }
    let dst = &mut dst[..items * row];
    if !parallel {
        for i in 0..items {
            let from = rows[i] as usize * row;
            dst[i * row..(i + 1) * row].copy_from_slice(&src[from..from + row]);
        }
        return;
    }
    let cpus = match std::thread::available_parallelism() {
        Ok(n) => n.get(),
        Err(_) => 1,
    };
    let threads = if cpus < COPY_THREADS { cpus } else { COPY_THREADS };
    let per = (items + threads - 1) / threads;
    std::thread::scope(|scope| {
        let mut first = 0;
        for part in dst.chunks_mut(per * row) {
            let mine = &rows[first..first + part.len() / row];
            first += mine.len();
            scope.spawn(move || {
                for i in 0..mine.len() {
                    let from = mine[i] as usize * row;
                    part[i * row..(i + 1) * row].copy_from_slice(&src[from..from + row]);
                }
            });
        }
    });
}

/// The n-gram table rows of `ids` (which follow `past`) into `ngrams`, a row per hash head: head h of order n hashes
/// the token with its n - 1 predecessors. Predecessors stop at the sequence start and behind an end-of-text, reading
/// as end-of-text from there back. The rows are copied in parallel: each is a random page of the table's mapping,
/// and one the warming thread has not reached yet is a fault, or a disk round trip. `rows` is the scratch for the
/// rows' indices.
fn stage_ngrams(hp: &Hparams, image_pad: u32, rows: &mut [u64], table: &[u8], row: usize, ngrams: &mut Buffer, past: &[u32], ids: &[u32]) {
    let per_order = hp.ple_heads / (hp.ngram - 1);
    for m in 0..ids.len() {
        let mut mixed: u64 = (plain(ids[m], image_pad) as u64).wrapping_mul(hp.mults[0]);
        let mut cut = false;
        for back in 1..hp.ngram {
            let at = past.len() + m;
            let mut prev: u32 = hp.eos;
            if !cut && at >= back {
                let p = if at - back < past.len() { past[at - back] } else { ids[at - back - past.len()] };
                prev = plain(p, image_pad);
            }
            cut = cut || prev == hp.eos;
            mixed ^= (prev as u64).wrapping_mul(hp.mults[back]);
            for head in (back - 1) * per_order..back * per_order {
                rows[m * hp.ple_heads + head] = mixed % hp.sizes[head] + hp.offsets[head];
            }
        }
    }
    let items = ids.len() * hp.ple_heads;
    // A decode step's few rows are copied sooner than threads start.
    copy_rows(ngrams.bytes_mut(), table, &rows[..items], row, ids.len() > 4);
}

/// The token embedding's rows of `ids` into `embd_rows`, the MTP head's half of it if `head`: an image's token has
/// none (`rows` leaves its row alone). Copied in parallel, as `stage_ngrams` does.
fn stage_embd(embd: &[u8], row: usize, chunk_rows: usize, embd_rows: &mut Buffer, ids: &[u32], head: bool) {
    let base = if head { chunk_rows * row } else { 0 };
    let to = &mut embd_rows.bytes_mut()[base..base + ids.len() * row];
    if ids.len() <= 4 {
        for i in 0..ids.len() {
            if !is_image(ids[i]) {
                let from = ids[i] as usize * row;
                to[i * row..(i + 1) * row].copy_from_slice(&embd[from..from + row]);
            }
        }
        return;
    }
    let cpus = match std::thread::available_parallelism() {
        Ok(n) => n.get(),
        Err(_) => 1,
    };
    let threads = if cpus < COPY_THREADS { cpus } else { COPY_THREADS };
    let per = (ids.len() + threads - 1) / threads;
    std::thread::scope(|scope| {
        let mut first = 0;
        for part in to.chunks_mut(per * row) {
            let mine = &ids[first..first + part.len() / row];
            first += mine.len();
            scope.spawn(move || {
                for i in 0..mine.len() {
                    if !is_image(mine[i]) {
                        let from = mine[i] as usize * row;
                        part[i * row..(i + 1) * row].copy_from_slice(&embd[from..from + row]);
                    }
                }
            });
        }
    });
}

impl Model {
    /// Sends the first `n` rows of control block `ctl` to the GPU.
    fn publish_ctl(&self, ctl: &Buffer, n: usize) {
        self.dev.publish(ctl, 0, (layout::IDS + n) * 4);
        let tables = [layout::COS, layout::SIN, layout::BLOCK_COS, layout::BLOCK_SIN];
        for i in 0..tables.len() {
            self.dev.publish(ctl, tables[i] * 4, n * ROPE_PAIRS * 4);
        }
    }

    /// Runs `ids` (at most `chunk_rows`) through the trunk on top of `st`, appending them to it. Of up to `MAX_ROWS`
    /// ids, row i's logits are then readable through `top`; of more, the last row's as row 0 if `logits`. A forward
    /// of more can leave the recurrent state as it stood ahead of row `keep` in `kept()` (0: no): within a block of
    /// `GDN_BLOCK` rows, at the cost of a block more of the recurrence.
    pub fn forward(&mut self, st: &mut State, ids: &[u32], keep: usize, logits: bool) -> Result<(), Error> {
        let pos = st.ids.len();
        assert!(ids.len() >= 1 && ids.len() <= self.chunk_rows && keep < ids.len() && (keep == 0 || ids.len() > MAX_ROWS));
        if pos + ids.len() > self.ctx {
            return Err(Error::ContextFull);
        }
        let mut which = Program::of(ids.len(), self.slots);
        let small_cap = if self.nax { NAX_SMALL_CHUNK_ROWS } else { SMALL_CHUNK_ROWS };
        if which == Program::Chunk && ids.len() <= small_cap {
            which = Program::ChunkSmall;
        }
        // A chunk starts from the first slot.
        if which.is_chunk() && st.cur != 0 {
            st.restore_current(self, pos);
        }

        let c = self.hp.compress;
        // The places first: they ask the images, which the control block's borrow would keep from being read.
        st.places.truncate(pos);
        for m in 0..ids.len() {
            let before = if m > 0 { Some(ids[m - 1]) } else { st.ids.last().copied() };
            let at = self.place(before, st.places.last().copied(), ids[m])?;
            st.places.push(at);
        }
        let inv_freq = self.inv_freq;
        {
            let words = self.ctl.u32s_mut();
            words[layout::POS] = pos as u32;
            words[layout::N] = ids.len() as u32;
            words[layout::KEEP] = (if keep == 0 { ids.len() } else { keep }) as u32;
            words[layout::CUR] = st.cur;
            words[layout::IDS..layout::IDS + ids.len()].copy_from_slice(ids);
        }
        {
            let f = self.ctl.f32s_mut();
            for m in 0..ids.len() {
                angles(f, row(layout::COS, m), row(layout::SIN, m), &inv_freq, st.places[pos + m]);
                // A row that completes a QSA block also needs the angles of the block's first token.
                if (pos + m) % c == c - 1 {
                    angles(f, row(layout::BLOCK_COS, m), row(layout::BLOCK_SIN, m), &inv_freq, st.places[pos + m + 1 - c]);
                }
            }
        }
        for m in 0..ids.len() {
            if is_image(ids[m]) {
                self.stage_image_row(ids[m], m, st.places[pos + m])?;
            }
        }
        let first = if pos == 0 { 1 } else { 0 };
        if self.hp.mtp {
            // The head's row of a token is the place of the token before it in the head's history, at the token's own
            // position: the first token of all has none.
            let rows = ids.len() - first;
            let head_pos = pos + first - 1;
            let mut head_ids: Vec<u32> = Vec::new();
            for i in first..ids.len() {
                head_ids.push(plain(ids[i], self.image_pad));
            }
            {
                let words = self.head_ctl.u32s_mut();
                words[layout::POS] = head_pos as u32;
                words[layout::N] = rows as u32;
                words[layout::IDS..layout::IDS + rows].copy_from_slice(&head_ids);
            }
            let row_bytes = kernels::row_bytes(self.embd_ty, self.hp.dim);
            stage_embd(self.file.data(&self.embd), row_bytes, self.chunk_rows, &mut self.scratch.embd_rows, &head_ids, true);
            let from = self.ctl.f32s();
            let to = self.head_ctl.f32s_mut();
            let tables = [layout::COS, layout::SIN];
            for t in 0..tables.len() {
                let table = tables[t];
                to[row(table, 0)..row(table, rows)].copy_from_slice(&from[row(table, first)..row(table, ids.len())]);
            }
            for r in 0..rows {
                let at = head_pos + r;
                if at % c == c - 1 {
                    angles(to, row(layout::BLOCK_COS, r), row(layout::BLOCK_SIN, r), &inv_freq, st.places[at + 2 - c]);
                }
            }
        }
        let table_row = kernels::row_bytes(self.table_ty, self.hp.ple_row);
        stage_ngrams(&self.hp, self.image_pad, &mut self.ngram_rows, self.file.data(&self.table), table_row, &mut self.scratch.ngrams, &st.ids, ids);
        self.dev.publish(&self.scratch.ngrams, 0, ids.len() * self.hp.ple_heads * table_row);
        let embd_row = kernels::row_bytes(self.embd_ty, self.hp.dim);
        stage_embd(self.file.data(&self.embd), embd_row, self.chunk_rows, &mut self.scratch.embd_rows, ids, false);
        self.dev.publish(&self.scratch.embd_rows, 0, ids.len() * embd_row);
        if self.hp.mtp {
            self.dev.publish(&self.scratch.embd_rows, self.chunk_rows * embd_row, (ids.len() - first) * embd_row);
        }
        self.publish_ctl(&self.ctl, ids.len());
        if self.hp.mtp {
            self.publish_ctl(&self.head_ctl, ids.len() - first);
        }
        self.run(which, st, pos, ids.len(), logits)?;
        st.ids.extend_from_slice(ids);
        let states = which.states(self.slots);
        st.cur = ((if ids.len() < states { ids.len() } else { states }) - 1) as u32;
        Ok(())
    }

    /// An image's token at row `m`, at place `at`: its row of the image in every stream, where `rows` leaves the row
    /// alone. Through `image_row` and device copies, in order with the launches.
    fn stage_image_row(&mut self, id: u32, m: usize, at: Pos) -> Result<(), Error> {
        let (dim, hc) = (self.hp.dim, self.hp.hc);
        let mut found: Option<usize> = None;
        for i in 0..self.images.len() {
            if found.is_none() && self.images[i].id == id {
                found = Some(i);
            }
        }
        let img = match found {
            Some(i) => &self.images[i],
            None => return Err(Error::UnknownImage),
        };
        let start = (((at[1] - at[0]) * img.gw + at[2] - at[0]) as usize) * dim;
        self.image_row.f32s_mut()[..dim].copy_from_slice(&img.rows[start..start + dim]);
        self.dev.publish(&self.image_row, 0, dim * 4);
        for s in 0..hc {
            self.dev.copy(&self.scratch.h, (m * hc + s) * dim * 4, &self.image_row, 0, dim * 4);
        }
        Ok(())
    }

    /// The MTP head's pick of the token after `token`, which follows the state's tokens and the `ahead` the head has
    /// drafted since the last forward (it has run each of those, in order).
    pub fn draft(&mut self, st: &State, token: u32, ahead: usize) -> Result<u32, Error> {
        let c = self.hp.compress;
        // The place in the head's history of the token before `token`.
        let at = st.ids.len() - 1 + ahead;
        // A reply is text: `token` is one place past the state's last, and past each draft before it.
        let n = st.ids.len();
        let next = self.place(None, Some(st.places[n - 1]), token)?[0] as usize;
        let inv_freq = self.inv_freq;
        {
            let words = self.head_ctl.u32s_mut();
            words[layout::POS] = at as u32;
            words[layout::N] = 1;
            // The streams before: the trunk's, in the state's slot, then the head's own, where it left them.
            words[layout::CUR] = if ahead == 0 { st.cur } else { 0 };
            words[layout::IDS] = token;
        }
        let embd_row = kernels::row_bytes(self.embd_ty, self.hp.dim);
        stage_embd(self.file.data(&self.embd), embd_row, self.chunk_rows, &mut self.scratch.embd_rows, &[token], true);
        self.dev.publish(&self.scratch.embd_rows, self.chunk_rows * embd_row, embd_row);
        {
            let f = self.head_ctl.f32s_mut();
            let p = (next + ahead) as u32;
            angles(f, row(layout::COS, 0), row(layout::SIN, 0), &inv_freq, [p, p, p]);
            if at % c == c - 1 {
                let first = at + 2 - c;
                let block = if first < n {
                    st.places[first]
                } else {
                    let q = (next + first - n) as u32;
                    [q, q, q]
                };
                angles(f, row(layout::BLOCK_COS, 0), row(layout::BLOCK_SIN, 0), &inv_freq, block);
            }
        }
        self.publish_ctl(&self.head_ctl, 1);
        self.run(if ahead == 0 { Program::Draft } else { Program::Chain }, st, at, 1, false)?;
        let mut best = [Cand { id: 0, logit: 0.0 }];
        self.top(0, &mut best);
        Ok(best[0].id)
    }

    /// Runs program `which` over `n` rows on top of `st`, the first at place `pos` of the histories, a chunk's readout
    /// too if `logits`.
    fn run(&mut self, which: Program, st: &State, pos: usize, n: usize, logits: bool) -> Result<(), Error> {
        self.build(which)?;
        let vocab = self.hp.vocab;
        let blocks = (pos + n) / self.hp.compress;
        let sparse = blocks > self.hp.budget / self.hp.compress;
        let profiling = self.profile.is_some();
        // (step, seconds) of each launch, MOTE_PROFILE only.
        let mut timed: Vec<(usize, f64)> = Vec::new();
        {
            let steps = match &self.programs[which.index()] {
                Some(steps) => steps,
                None => unreachable!(),
            };
            let mut cmds = self.dev.concurrent();
            // A step skipped is a launch less, not a barrier less: the next one waits in its place.
            let mut wait = false;
            let mut first: Option<Commands> = None;
            for i in 0..steps.len() {
                let step = &steps[i];
                if i == EARLY_STEPS && !profiling {
                    cmds.commit();
                    first = Some(cmds);
                    cmds = self.dev.concurrent();
                }
                wait = wait || step.wait;
                let mut groups = step.launch.groups;
                if step.when == When::Logits {
                    if !logits {
                        continue;
                    }
                } else if step.when != When::Always && !sparse {
                    continue;
                }
                if step.when == When::PerBlock {
                    let per = QSA_SCORE_SGS * QSA_SCORE_BLOCKS;
                    groups[0] = (blocks + per - 1) / per;
                }
                if let Some(r) = step.rows {
                    groups[r.axis] = (n * r.mul + r.per - 1) / r.per + r.plus;
                }
                cmds.set_pipeline(step.launch.pipeline);
                for b in step.binds.iter() {
                    let buf = match b.src {
                        Src::Fixed(f) => self.buffer(f),
                        Src::Slot(part) => st.buf(part),
                    };
                    cmds.set_buffer(buf, b.off, b.index as usize);
                }
                if wait {
                    cmds.barrier();
                }
                wait = false;
                // Each control block of this run has at most `n` rows: the trunk's has `n`, the head's fewer.
                cmds.dispatch(groups, step.launch.group, n as u64);
                if profiling {
                    cmds.commit();
                    cmds.wait()?;
                    timed.push((i, cmds.gpu_seconds()));
                    cmds = self.dev.concurrent();
                }
            }
            // The logits' rows, for `top`: a chunk's readout is one row, and none unless it was asked for.
            let out_rows = if which.is_chunk() { if logits { 1 } else { 0 } } else { n };
            self.dev.fetch(&self.scratch.stats, 0, out_rows * 2 * ((vocab + CHUNK - 1) / CHUNK) * 4);
            self.dev.fetch(&self.scratch.logits, 0, out_rows * vocab * 4);
            cmds.commit();
            if let Some(f) = &first {
                f.wait()?;
            }
            cmds.wait()?;
        }
        if profiling {
            let names: Vec<String> = match &self.programs[which.index()] {
                Some(steps) => {
                    let mut names = Vec::new();
                    for t in timed.iter() {
                        names.push(steps[t.0].name.clone());
                    }
                    names
                }
                None => Vec::new(),
            };
            if let Some(tables) = &mut self.profile {
                let table = &mut tables[which.index()];
                for k in 0..timed.len() {
                    let mut at: Option<usize> = None;
                    for j in 0..table.len() {
                        if at.is_none() && table[j].0 == names[k] {
                            at = Some(j);
                        }
                    }
                    let j = match at {
                        Some(j) => j,
                        None => {
                            table.push((names[k].clone(), Timing::default()));
                            table.len() - 1
                        }
                    };
                    table[j].1.seconds += timed[k].1;
                    table[j].1.calls += 1;
                }
            }
        }
        self.forwards[which.index()] += 1;
        Ok(())
    }
}
