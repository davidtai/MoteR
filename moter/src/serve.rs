//! The default command: the model at a path, or the one the pack search picks, as the agent's in this terminal or
//! behind the API on a port. mote's `serve` and `findTower`.

use std::sync::Mutex;
use std::time::Instant;

use agent::tui;
use server::{Engine, Server};
use tokenizer::Tokenizer;

use crate::{fail_named, out};

/// `port` `None`: the agent. `mmproj`: its vision tower, else one found near the model serves. `ple`: an n-gram
/// table GGUF in place of the pack's. `ctx` `None`: as long a context as the memory holds.
pub fn run(
    named: Option<&str>,
    port: Option<u16>,
    ctx: Option<usize>,
    mtp: bool,
    vision_on: bool,
    mmproj: Option<&str>,
    ple: Option<&str>,
) {
    let in_agent = port.is_none();
    // Ctrl-C and the window's changes are read from a descriptor, which has to be asked for before the first thread
    // starts: the pack search starts the GPU, the loading line has a thread, the model has its workers.
    if in_agent {
        agent::listen();
    }
    // A name that is not a .gguf file names a pack.
    let is_file = match named {
        Some(n) => n.ends_with(".gguf"),
        None => false,
    };
    let path: String = if is_file {
        named.unwrap_or("").to_string()
    } else {
        match packs::pick(named) {
            Ok(path) => path,
            Err(e) => crate::fail(e),
        }
    };
    // The pack's name: its first file's, less the shard count and the extension.
    let mut pack: &str = stem(&path);
    if let Some(at) = pack.find("-00001-of-") {
        pack = &pack[..at];
    }
    if in_agent {
        agent::greet(pack.as_bytes());
    }
    // The weights, the kernels and the first forward take seconds and print nothing.
    let mut loading = tui::Loading::new();
    loading.start(pack.as_bytes());
    let t0 = Instant::now();
    let server = match load(&path, pack, in_agent, ctx, mtp, vision_on, mmproj, ple) {
        Ok(server) => server,
        Err(name) => {
            loading.stop();
            tui::close();
            fail_named(&name);
        }
    };
    loading.stop();
    let on = match port {
        Some(on) => on,
        None => {
            let ran = agent::run(&server, pack.as_bytes());
            tui::close();
            if let Err(e) = ran {
                fail_named(&e.name());
            }
            return;
        }
    };
    let mut line: Vec<u8> = b"Mote: ".to_vec();
    line.extend_from_slice(&server.model_name);
    line.extend_from_slice(
        format!(
            " on http://127.0.0.1:{}/v1 ({} token context, {}, loaded in {} s)\n",
            on,
            server.ctx,
            if server.engine.lock().unwrap().tower.is_none() { "text only" } else { "text and images" },
            json::fixed64(t0.elapsed().as_secs_f64(), 1)
        )
        .as_bytes(),
    );
    out(&line);
    // The server lives as long as the process: every connection's thread borrows it.
    let server: &'static Server = Box::leak(Box::new(server));
    if let Err(e) = http::serve(on, server, Server::handle) {
        fail_named(e.name());
    }
}

/// The model, its tokenizer, its warm cache and its vision tower if one serves. Errors by Zig's names.
fn load(
    path: &str,
    pack: &str,
    in_agent: bool,
    ctx: Option<usize>,
    mtp: bool,
    vision_on: bool,
    mmproj: Option<&str>,
    ple: Option<&str>,
) -> Result<Server, String> {
    // The tower and the conversations kept (the agent's one, or one a slot of the API's) take memory the context
    // and the chunk are fitted around.
    let tower_file: Option<String> = if vision_on {
        match mmproj {
            Some(m) => Some(m.to_string()),
            None => find_tower(path),
        }
    } else {
        None
    };
    let conversations = if in_agent { 1 } else { state::SLOTS };
    let fit = model::Fit {
        conversations,
        extra: match &tower_file {
            Some(file) => file_size(file),
            None => 0,
        },
    };
    let mut md = match model::Model::load(path, ctx, mtp, ple, fit) {
        Ok(md) => md,
        Err(e) => return Err(format!("{:?}", e)),
    };
    if let Err(e) = md.warm() {
        return Err(format!("{:?}", e));
    }
    let tok = match Tokenizer::new(&md.file) {
        Ok(tok) => tok,
        Err(e) => return Err(token_error(e)),
    };
    let model_name: Vec<u8> = match md.file.get_string("general.name") {
        Some(name) => name.to_vec(),
        None => pack.as_bytes().to_vec(),
    };
    let temperature = md.file.get_float("general.sampling.temp").unwrap_or(1.0) as f32;
    let top_k = md.file.get_int("general.sampling.top_k").unwrap_or(0) as usize;
    let top_p = md.file.get_float("general.sampling.top_p").unwrap_or(1.0) as f32;
    let eos = [special(&tok, b"<|im_end|>")?, special(&tok, b"<|endoftext|>")?];
    // The agent's one conversation takes one slot; the API's clients may hold several.
    let mut cache = state::Cache::new(&*md);
    if let Err(e) = cache.warm(&mut *md, conversations) {
        return Err(format!("{:?}", e));
    }
    let mut tower: Option<vision::Tower> = None;
    if let Some(file) = &tower_file {
        let dim = md.hp.dim;
        let dev = md.dev;
        match vision::Tower::load(dev, &mut md.ker, file, dim) {
            Ok(t) => {
                tower = Some(t);
                md.image_pad = special(&tok, b"<|image_pad|>")?;
            }
            Err(e) => {
                // One that only lay near the model may be another model's.
                if mmproj.is_some() {
                    return Err(format!("{:?}", e));
                }
                eprint!("{}: not this model's vision tower ({:?})\n", file, e);
            }
        }
    }
    let ctx = md.ctx;
    Ok(Server {
        tok,
        model_name,
        temperature,
        top_k,
        top_p,
        eos,
        ctx,
        engine: Mutex::new(Engine { md, cache, tower, requests: 0 }),
    })
}

fn special(tok: &Tokenizer, text: &[u8]) -> Result<u32, String> {
    match tok.special(text) {
        Ok(id) => Ok(id),
        Err(e) => Err(token_error(e)),
    }
}

/// A tokenizer error's Zig name, which chat's error set holds.
fn token_error(e: tokenizer::Error) -> String {
    chat::Error::Tokenizer(e).name().to_string()
}

/// Bytes of the file at `path`, 0 if there is none. mote's `os.fileSize`.
fn file_size(path: &str) -> usize {
    match std::fs::metadata(path) {
        Ok(m) => m.len() as usize,
        Err(_) => 0,
    }
}

/// The first `mmproj*.gguf` in the model's directory or, as a repo ships it beside its quant folders, the one above.
fn find_tower(path: &str) -> Option<String> {
    let mut dir: String = match dirname(path) {
        Some(d) => d.to_string(),
        None => ".".to_string(),
    };
    for _ in 0..2 {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(_) => continue,
                };
                let name = match String::from_utf8(entry.file_name().into_encoded_bytes()) {
                    Ok(name) => name,
                    Err(_) => continue,
                };
                if name.starts_with("mmproj") && name.ends_with(".gguf") {
                    return Some(format!("{}/{}", dir, name));
                }
            }
        }
        dir = match dirname(&dir) {
            Some(d) => d.to_string(),
            None => return None,
        };
    }
    None
}

/// Zig's `std.fs.path.dirname` on POSIX: the path less its last component and the slashes before it; `None` for a
/// path of one component, or the root.
fn dirname(path: &str) -> Option<&str> {
    let p = path.as_bytes();
    if p.is_empty() {
        return None;
    }
    let mut end = p.len() - 1;
    while p[end] == b'/' {
        if end == 0 {
            return None;
        }
        end -= 1;
    }
    while p[end] != b'/' {
        if end == 0 {
            return None;
        }
        end -= 1;
    }
    if end == 0 && p[0] == b'/' {
        return Some(&path[..1]);
    }
    if end == 0 {
        return None;
    }
    Some(&path[..end])
}

/// Zig's `std.fs.path.stem`: the last component less its last extension.
fn stem(path: &str) -> &str {
    let name = match path.rfind('/') {
        Some(slash) => &path[slash + 1..],
        None => path,
    };
    match name.rfind('.') {
        Some(0) | None => name,
        Some(dot) => &name[..dot],
    }
}
