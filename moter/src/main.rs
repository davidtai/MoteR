//! MoteR: Qwen4-35B-A3B (GGUF arch `qwen4exp`) as a coding agent in the terminal, or behind an OpenAI
//! chat-completions endpoint. Ported from mote's src/main.zig. mote's `tower` command runs the macOS vision tower,
//! which this port leaves out.

mod debug;
mod selftest;
mod serve;

use std::fmt::Debug;

const USAGE: &str = concat!(
    "usage: moter [model.gguf | pack] [--ctx N] [--no-mtp] [--no-vision] [--mmproj <mmproj.gguf>] [--ple <ngram.gguf>] [--no-agent [--port N]]\n",
    "         a coding agent in this terminal, on Qwen4-35B-A3B: it reads, writes and edits files and runs commands\n",
    "         --no-agent: the OpenAI chat completions API instead, on port 8080 unless --port says otherwise\n",
    "         without a model: the best pack found on this machine, or one of unsloth's or ISTA-DASLab's GSQ-RCO, downloaded\n",
    "         a pack by name (UD-IQ2_XXS, GSQ-RCO-IQ3_S, ...): the one on this machine, or downloaded\n",
    "         --ctx: as many tokens as the memory holds unless given, 131072 at most\n",
    "         images need the model's vision tower: --mmproj, or an mmproj*.gguf beside the model or a directory up\n",
    "         --ple: optional override for a separate n-gram table (auto-resolved from ngram/Qwen4-35B-A3B-ngram-*.gguf)\n",
    "       moter models                     the packs: which this machine has, which it can hold; download one\n",
    "       moter dump <model.gguf>          list metadata and tensors\n",
    "       moter selftest <model.gguf> <oracle.json>   tokenizer and chat rendering against the reference ids\n",
    "       moter weights <model.gguf>       serve dequantized rows on stdin/stdout (tests/vision.py)\n",
    "       moter logits <model.gguf> <ids file> [rows]   top 5 log-probabilities after every token, `rows` a forward\n",
    "       moter drafts <model.gguf> <ids file> [rows]   the MTP head's top 5 for the token after the next, after every forward\n",
);

fn main() {
    let mut args: Vec<String> = Vec::new();
    let mut it = std::env::args();
    let _ = it.next();
    while let Some(a) = it.next() {
        args.push(a);
    }

    let cmd: &str = if !args.is_empty() { args[0].as_str() } else { "" };
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        return out(USAGE.as_bytes());
    }
    if cmd == "models" && args.len() == 1 {
        if let Err(e) = packs::list() {
            fail(e);
        }
        return;
    }
    if cmd == "dump" && args.len() == 2 {
        return debug::dump(&args[1]);
    }
    if cmd == "selftest" && args.len() == 3 {
        return selftest::run(&args[1], &args[2]);
    }
    if cmd == "weights" && args.len() == 2 {
        return debug::weights(&args[1]);
    }
    let drafts = cmd == "drafts";
    if (drafts || cmd == "logits") && args.len() >= 3 {
        let rows = if args.len() > 3 {
            match args[3].parse::<usize>() {
                Ok(n) => n,
                Err(_) => bad_number(&args[3]),
            }
        } else {
            1
        };
        return debug::logits(&args[1], &args[2], rows, drafts);
    }

    let mut path: Option<&str> = None;
    let mut ctx: Option<usize> = None;
    let mut mtp = true;
    let mut vision_on = true;
    let mut port: u16 = 8080;
    let mut in_agent = true;
    let mut mmproj: Option<&str> = None;
    let mut ple: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if path.is_none() && !arg.is_empty() && arg.as_bytes()[0] != b'-' {
            path = Some(arg);
        } else if arg == "--no-mtp" {
            mtp = false;
        } else if arg == "--no-vision" {
            vision_on = false;
        } else if arg == "--no-agent" {
            in_agent = false;
        } else {
            i += 1;
            if i == args.len() {
                return out(USAGE.as_bytes());
            }
            let value = args[i].as_str();
            if arg == "--port" {
                port = match value.parse::<u16>() {
                    Ok(n) => n,
                    Err(_) => bad_number(value),
                };
            } else if arg == "--ctx" {
                ctx = match value.parse::<usize>() {
                    Ok(n) => Some(n),
                    Err(_) => bad_number(value),
                };
            } else if arg == "--mmproj" {
                mmproj = Some(value);
            } else if arg == "--ple" {
                ple = Some(value);
            } else {
                return out(USAGE.as_bytes());
            }
        }
        i += 1;
    }
    serve::run(path, if in_agent { None } else { Some(port) }, ctx, mtp, vision_on, mmproj, ple)
}

/// Bytes to standard output, as they are: token text need not be UTF-8. mote's `os.out`, which also ignored a failed
/// write. Unbuffered, through //sys, as the agent and the TUI write, so that all output keeps its order.
pub fn out(bytes: &[u8]) {
    sys::out(bytes);
}

/// Ends the program as a Zig `main` that returns an error does: `error: <name>` and status 1.
pub fn fail<E: Debug>(e: E) -> ! {
    eprintln!("error: {:?}", e);
    std::process::exit(1);
}

/// Ends the program as a Zig `main` that returns the error named `name` does.
pub fn fail_named(name: &str) -> ! {
    eprintln!("error: {}", name);
    std::process::exit(1);
}

/// A number argument that isn't one. Zig's `try std.fmt.parseInt` returned its error from `main`.
fn bad_number(text: &str) -> ! {
    eprintln!("error: InvalidCharacter ({})", text);
    std::process::exit(1);
}
