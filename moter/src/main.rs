//! MoteR: Qwen4-35B-A3B (GGUF arch `qwen4exp`) as a coding agent in the terminal, or behind an OpenAI
//! chat-completions endpoint. Ported from mote's src/main.zig. Of its commands, this slice has `selftest`; the
//! others come with the slices that PLAN.md lists, at the places marked below.

mod selftest;

use std::fmt::Debug;
use std::io::Write;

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
    // Slice 6 adds `models`, `dump`, `weights`, `logits` and `drafts` here. mote's `tower` runs the
    // macOS vision tower, which this port leaves out.
    if cmd == "selftest" && args.len() == 3 {
        return selftest::run(&args[1], &args[2]);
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
    serve(path, if in_agent { None } else { Some(port) }, ctx, mtp, vision_on, mmproj, ple)
}

/// The model at `named`, or the one the pack search picks, as the agent's or behind the API on `port`. Slices 4 to 6
/// write it (model, server, packs, agent).
fn serve(
    named: Option<&str>,
    port: Option<u16>,
    ctx: Option<usize>,
    mtp: bool,
    vision_on: bool,
    mmproj: Option<&str>,
    ple: Option<&str>,
) {
    let _ = (named, port, ctx, mtp, vision_on, mmproj, ple);
    eprintln!("moter: the agent and the server are not ported yet; see PLAN.md");
    std::process::exit(2);
}

/// Bytes to standard output, as they are: token text need not be UTF-8. mote's `os.out`, which also ignored a failed
/// write.
pub fn out(bytes: &[u8]) {
    let _ = std::io::stdout().write_all(bytes);
}

/// Ends the program as a Zig `main` that returns an error does: `error: <name>` and status 1.
pub fn fail<E: Debug>(e: E) -> ! {
    eprintln!("error: {:?}", e);
    std::process::exit(1);
}

/// A number argument that isn't one. Zig's `try std.fmt.parseInt` returned its error from `main`.
fn bad_number(text: &str) -> ! {
    eprintln!("error: InvalidCharacter ({})", text);
    std::process::exit(1);
}
