# MoteR

MoteR is a port of [mote](https://github.com/ddalcu/mote) to [Rattle](https://github.com/anthropics/rattle). mote is
a small inference engine and terminal coding agent for Qwen4-35B-A3B. Rattle is Anthropic's Rust-like language with
machine-checked proofs.

MoteR ports mote's Linux CUDA build. It runs mote's CUDA kernels, changed only by the router's NaN fix below. The Metal backend is out of scope, because
Rattle targets only x86-64 Linux.

## What it does

- Serves Qwen4-35B-A3B from a GGUF pack: an OpenAI-compatible API (`moter <pack> --no-agent`) or the terminal coding
  agent (`moter`). MTP speculative decoding, a prefix cache, tool calls and reasoning work as in mote. Images do not:
  mote's Linux build has no vision tower.
- Gives the same greedy output as mote, byte for byte, with MTP on and off.
- Builds with proofs on, including the `moter` binary. See [TRUST.md](TRUST.md).

## What is proved, and what is trusted

- **Proved:** every crate and the binary have no undefined behaviour, for any input and any thread schedule. Every
  kernel launch is checked against the kernel's stated footprint (the bytes it may touch in each buffer), so a
  buffer that is too small for its kernel is refused. For example, mote's undersized `qx` buffer no longer builds.
- **Axioms:** the 61 imports of libc, the CUDA driver and NVRTC; the footprint of each of the 34 kernels; and the
  output ranges of 3 kernels whose results other kernels index by.
- **Trusted, not proved:** what the GPU computes (it is tested), the CUDA driver, NVRTC, libc, and Rattle's own
  trusted base. A proved crate can still panic or give a wrong answer.

## Results

On an NVIDIA RTX PRO 6000 Blackwell (96 GB), Linux, with Qwen4-35B-A3B Q8_0, MTP on:

| Prompt | Prefill tok/s | Decode tok/s | TTFT (s) |
|---|---|---|---|
| 1K | 6,295 | 311.0 | 0.19 |
| 16K | 8,216 | 304.4 | 1.99 |
| 128K | 6,310 | 276.6 | 20.60 |

Each figure is the mean of 4 runs (greedy and card sampling, seeds 1234 and 4321). [PLAN.md](PLAN.md) has the
complete sweep, the test results and the build history.

## Bugs found in mote

The port found four bugs in mote. Each fix is offered upstream:

| Bug | How it was found | Upstream |
|---|---|---|
| The `qx` scratch buffer was half the size the MTP head writes: CUDA error 700 at every MTP start | Running MTP on CUDA | [#6](https://github.com/ddalcu/mote/pull/6) |
| A seeded request retried from the prefix cache gave another reply | mote's `tests/api.py` | [#7](https://github.com/ddalcu/mote/pull/7) |
| `./build.sh test` did not compile on Linux | Running mote's tests on Linux | [#8](https://github.com/ddalcu/mote/pull/8) |
| A NaN router logit left pick ids uninitialized, so MoE kernels could index out of bounds | Writing the router's range axiom for the proofs | [#9](https://github.com/ddalcu/mote/pull/9) |

## Build

You need x86-64 Linux with an NVIDIA GPU of compute capability 8 or later, the CUDA driver and NVRTC, Bazel, and a
built Rattle compiler in `../rattle/rattle` (see Rattle's README; the bootstrap takes hours).

```sh
bazel build //moter
MOTE_KERNELS=$PWD/kernels bazel-bin/moter/moter <pack-00001-of-0000N.gguf> --no-agent --port 8080
```

[PLAN.md](PLAN.md) lists every test command.

## License

MIT, as mote. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
