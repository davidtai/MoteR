# MoteR

![MoteR: decode holds 277-311 tok/s from 1K to 128K context](docs/card.png)

MoteR is a port of [mote](https://github.com/ddalcu/mote) to [Rattle](https://github.com/anthropics/rattle). mote is
a small inference engine and terminal coding agent for Qwen4-35B-A3B, by David Dalcu. Rattle is Anthropic's Rust-like
language with machine-checked proofs, a research preview.

MoteR ports mote's Linux CUDA build, and the whole build is proved, including the `moter` binary. It gives the same
greedy output as mote, byte for byte. It runs mote's CUDA kernels, changed only by the router's NaN fix below. The
Metal backend is out of scope, because Rattle targets only x86-64 Linux.

This is an experiment. For real use, run [mote](https://github.com/ddalcu/mote) or
[MLX-Serve](https://mlxserve.com).

## What it does

- Serves Qwen4-35B-A3B from a GGUF pack, as an OpenAI-compatible API (`moter <pack> --no-agent`) or as mote's terminal
  coding agent (`moter`). MTP speculative decoding, the prefix cache, tool calls and reasoning work as in mote.
  Images do not: mote's Linux build has no vision tower.
- Gives the same greedy output as mote, byte for byte, with MTP on and off, on the standard 17.7K-token prompts.
  This needed Zig's own `cos`, `sin`, `exp`, `log`, `pow` and float printing, ported bit for bit. With Rattle's
  correctly rounded math, 264 of 2,405 positions picked another token.
- Passes mote's own tests: `tests/api.py` (46/46, unchanged), the chat and tokenizer oracle (`moter selftest`), and
  the quant, kernel, model and prefix-cache tests that MoteR ports.

## What is proved, and what is trusted

![The conversion: what is proved, what is trusted, and the bugs it found in mote](docs/conversion-card.png)

- **Proved:** every crate and the `moter` binary have no undefined behaviour, for any input and any thread schedule.
  Every launch of the 34 CUDA kernels is checked against the kernel's stated footprint, the bytes it may touch in
  each buffer, so a buffer too small for its kernel is refused. For example, mote's undersized `qx` buffer (below)
  no longer builds.
- **Axioms:** the 61 imports of libc (15) and of the CUDA driver and NVRTC (46); the footprint of each kernel; and the
  output ranges of 3 kernels whose results other kernels index by (router expert ids below 256, `moe_sort`'s order a
  permutation, attention's block picks distinct and in range).
- **Trusted, not proved:** what the GPU computes (it is tested), the CUDA driver, NVRTC, libc, the small C shims in
  `sys/c` and `cuda/c`, and Rattle's own trusted base. A proved crate can still panic or give a wrong answer.

[TRUST.md](TRUST.md) lists every crate, contract and axiom.

## Bugs found in mote

Porting found four bugs in mote, one of them by the proofs. Each fix is offered upstream:

| Bug | How it was found | Upstream |
|---|---|---|
| A NaN router logit left pick ids uninitialized, so the MoE kernels could index out of bounds (CUDA and Metal) | Writing the router's output-range axiom for the proofs | [#9](https://github.com/ddalcu/mote/pull/9) |
| The `qx` scratch buffer was half the size the MTP head writes: a 96 MiB overflow, CUDA error 700 at every MTP start | Running MTP on CUDA; a proof now refuses the old size | [#6](https://github.com/ddalcu/mote/pull/6) |
| A seeded request retried from the prefix cache gave another reply | mote's `tests/api.py` | [#7](https://github.com/ddalcu/mote/pull/7) |
| `./build.sh test` did not compile on Linux | Running mote's tests on Linux | [#8](https://github.com/ddalcu/mote/pull/8) |

## Results

Qwen4-35B-A3B GGUF Q8_0 (unsloth) on an NVIDIA RTX PRO 6000 Blackwell (96 GB), Linux. Code-context prompts, cold
prefill, MTP on, max_tokens 16,384, a fresh server per run. Each row is the mean of 4 runs: greedy (temperature 0) and
the model card's sampling (temperature 1.0, top_p 0.95, top_k 20), each with seeds 1234 and 4321. 128K ran with
`--ctx 146316`. No reply reached the cap.

| Size | Prompt tokens | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) |
|---|---|---|---|---|---|---|---|
| 1K | 1,014 | 6,295 | 311.0 | 0.19 | 6.45 | 79.7 | 63.98 |
| 2K | 1,996 | 6,564 | 287.4 | 0.34 | 10.58 | 80.5 | 64.62 |
| 4K | 4,008 | 8,772 | 285.2 | 0.46 | 14.23 | 77.3 | 65.30 |
| 8K | 8,083 | 7,930 | 287.3 | 1.04 | 15.36 | 78.0 | 66.14 |
| 16K | 16,258 | 8,216 | 304.4 | 1.99 | 14.30 | 79.5 | 67.21 |
| 32K | 32,407 | 7,927 | 283.5 | 4.10 | 25.24 | 78.9 | 68.29 |
| 64K | 64,970 | 7,372 | 285.5 | 8.83 | 22.05 | 81.7 | 68.12 |
| 128K | 129,932 | 6,310 | 276.6 | 20.60 | 23.48 | 80.2 | 69.58 |

- Peak memory is the GPU peak (56.1 to 58.6 GiB) plus host memory, mostly the n-gram table's resident pages.
- Prefill varies by up to about 37% between runs of the same size, and wall time follows the answer's length.
- Proofs on against the same build without proofs: identical text on every run; decode a paired median of -1.2%
  lower, inside the run-to-run spread (about 5% between two runs of the same text), so the cost is unresolved.

| Speed | Latency | Spec decode and memory |
|---|---|---|
| ![Prefill and decode](docs/chart-speed.png) | ![TTFT and wall time](docs/chart-latency.png) | ![Hit rate and peak memory](docs/chart-mtp-mem.png) |

## Build

You need x86-64 Linux with an NVIDIA GPU of compute capability 8 or later, the CUDA driver and NVRTC, Bazel, and a
built Rattle compiler in `../rattle/rattle` (see Rattle's README; the bootstrap takes hours).

```sh
bazel build //moter
MOTE_KERNELS=$PWD/kernels bazel-bin/moter/moter <pack-00001-of-0000N.gguf> --no-agent --port 8080
```

[PLAN.md](PLAN.md) has every test command, the port's design and its history.

## License

MIT, as mote. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
