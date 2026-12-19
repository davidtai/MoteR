# What is proved in MoteR, and what is trusted

This page says, for each crate, what Rattle proves, which contracts are axioms, and what you trust without a proof.
Paths that start with `rattle/` are in the Rattle clone beside this repository (commit `3237c149`).

## What "proved" means here

A crate without `proved = False` builds only if every proof of it checks. A proved crate in the Rust dialect
(`.rs` files, or `.rt` files with `#![dialect(Rust)]`) gets this theorem, given Rattle's trusted base:

- The crate has no undefined behaviour, for any input and any thread schedule (`rattle/rattle/docs/GUIDE.md`,
  "Starting without proofs"; `rattle/rattle/docs/THREAT_MODEL.md`, "What a verified build guarantees").
- It may still panic (an overflow or a bad index aborts the process), run forever, or give a wrong answer.
- Where a function has a contract (`requires`, `ensures`), the proof also shows the contract.

A crate's theorem depends on the contracts of the foreign functions that it calls. Those contracts are axioms. A
false axiom voids every guarantee, memory safety included (`THREAT_MODEL.md`, "With foreign code").

## Crates

| Crate | Proved | Contracts that the proof shows | Axioms | Not proved |
|---|---|---|---|---|
| `//quants` | Yes | None (safety only) | None | - |
| `//json` | Yes | None | None | - |
| `//tests/fixtures` (`quant_fixtures`, `oracle_texts`) | Yes | None | None | - |
| `//sys` | Yes | Each call meets its import's `requires` (`poll`: one `pollfd`; `ioctl`: only `TIOCGWINSZ`; `kill`: only `SIGKILL`) | The imports of `sys/src/c.rt` | - |
| `//gguf` | Yes | None | Through `//sys` | - |
| `//tokenizer` | Yes | None | Through `//sys` | - |
| `//chat` | Yes | None | Through `//sys` | - |
| `//http` | Yes | None | Through `//sys` | - |
| `//cuda` | Yes | `launch::fits` (each need is at most its room); every launch, through `Commands::dispatch`, meets the launch axiom's `requires` | The imports of `cuda/src/c.rt`; the footprints of `kernels/src/footprint.rs` | - |
| `//kernels` | Yes | None | Through `//cuda`; it states the footprints | - |
| `//vision` | Yes | None | Through `//cuda` | - |
| `//model` | Yes | `sizes::head_row`, `sizes::qx_row` (what `qx` holds a token, below) | Through `//cuda`, `//sys` | - |
| `//state`, `//server`, `//packs`, `//agent` | Yes | None | Through `//cuda`, `//sys` | - |
| `//moter` (the binary) | Yes, with a verdict | None | The 61 imports of `sys` (15) and `cuda` (46), listed in `bazel-bin/moter/moter.verdict.axioms` | - |

Every program gets a verdict, a theorem about the whole executable's MIR, conditional on the axioms that it prints:
`moter` and the harnesses of every test (`quants_test`, `json_test`: no axioms; `tokenizer_test`, `chat_test`:
`sys`; `kernels_test`: `cuda`; `model_test`, `state_test`, `agent_test`: `cuda` and `sys`). Nothing in MoteR is
built with `proved = False`, and no module is listed as unproved.

Proof-check times on the test box (64 cores), after Rattle's library is checked once (core 52 s, std 50 s): each MoteR
crate's theorem takes 0.9 to 4.8 s (`//model` the longest), and its contracts and typing about 2 s more. A clean
build of the 15 proved crates and the fixtures, the library included, takes about 2 minutes; the binary's verdict
and the harnesses' come on top.

## Axioms

### `//sys` (`sys/src/c.rt`)

libc's own functions take only numbers, references and slices, so the logic knows which memory each may touch:
what its arguments lend, for the call only.

| Import | Contract | Why it is true |
|---|---|---|
| `read(fd, &mut [u8])`, `write(fd, &[u8])` | `safe` | C's `(fd, buf, count)` is the slice's address and length |
| `poll(&mut PollFd, count, timeout)` | `requires count ≡ 1` | One `struct pollfd` is lent |
| `isatty`, `tcgetattr(fd, &mut Termios)`, `tcsetattr(fd, when, &Termios)`, `waitpid(pid, &mut c_int, options)` | `safe` | They write at most the value lent |
| `ioctl(fd, request, &mut WinSize)` | `requires request ≡ 21523` (`TIOCGWINSZ`) | That request writes one `struct winsize` |
| `kill(pid, signal)` | `requires signal ≡ 9` | `SIGKILL` is one of the signals that the threat model allows |
| `_exit(status) -> !` | `safe`, `#[unconfined]` | It ends the process |
| `moter_map(fd, len) -> usize` (`sys/c/sys.c`) | `safe` | A read-only private mapping at an address that Linux picks changes no memory |
| `moter_view(&Mapping) -> Bytes` | `safe` | Only `Mapping::read_only` makes a `Mapping` (its fields are private), from a start that `moter_map` gave, and only its drop unmaps it |
| `moter_unmap(&Mapping)` | `safe` | Called once, by the drop |
| `moter_free_bytes(&[u8], &mut u64)` | `safe` | C copies the path and adds the zero byte |
| `moter_spawn(path, args, env, out, &mut pid)` | `safe` | C builds the argument and environment vectors from the slices, and frees them before it returns |

### `//cuda` (`cuda/src/c.rt`)

Each import is a function of `cuda/c/cuda.c`, which calls the driver API or NVRTC through the table that
`moter_cuda_open` fills with `dlopen` and `dlsym`. What every axiom rests on:

- A handle (`usize`) is one that the driver or NVRTC gave, or 0. `Handle`'s field is private to `//cuda`, and it
  is made only from a call's result.
- A `Memory` is device memory from `cuMemAlloc` of its `len` bytes, with a pinned host copy from `cuMemHostAlloc`,
  or 0. Its fields are private to `//cuda`, set only from those results, and freed only by `Buffer`'s drop.
- `moter_cu_memset`, `moter_cu_publish`, `moter_cu_fetch`, `moter_cu_copy` and `moter_cu_upload` refuse a range
  that is not inside the buffer. The Rattle side asserts the same ranges first, so the C check never refuses in a
  correct run. (A device address past a buffer can be another buffer or, with unified addressing, host memory.)
- `moter_nvrtc_log` and `moter_nvrtc_cubin` write only if the slice holds the whole log or cubin.
- The host-copy views (`host_u8s` .. `host_u16s_mut`, `requires size ≡` the type's size) give the pinned copy as a
  slice of `len / size` values. Their truth rests on the protocol in "Trusted" below.
- `moter_cu_module_load(&mut module, &[u8])`: the driver reads the length that the cubin's ELF header states.
- `moter_cu_launch(..)`: five `requires`, each `specs.fits` (`cuda/specs/Lib.antt`): the need fits the room of each
  bound buffer, the grid fits the footprint's, the block its least and most, and the last position its most. The
  axiom about the kernel: the function is a `Pipeline`'s whose footprint gives that need at the launch's `rows` and
  `last`, the buffers bound are the ones it takes, the control block holds at most `rows` rows and a last position
  of at most `last`, and the values that other kernels computed are in their producers' ranges (below). Such a
  launch touches only `room[i]` bytes of device memory from each argument `i`.

### The kernels' footprints (`kernels/src/footprint.rs`)

A footprint is a kernel's contract, an axiom about its CUDA source: the buffer indices that it takes and, at a launch
whose control block holds at most `rows` rows and a last position of at most `last`, at most
`base[i] + per_row[i] * rows + per_pos[i] * last + per_block[i] * (last / block_div)` bytes at index `i`; for at most
`groups[a] + groups_per_row[a] * rows` blocks a grid axis, `least[a]` to `block[a]` threads a block axis, and a last
position of at most `last_most`. Each is a function of the macros the kernel is compiled with, and `Kernels::get`
attaches it to the pipeline. Each names the source lines that it rests on: an access guarded by the macros or by
the control block, clamped to the last row, or (where a grid axis or a thread index is not guarded) a bound on the
grid or the block.

Every kernel that MoteR launches has one, 34 in all:

| Family | Kernels |
|---|---|
| Quant and gemm | `quant_x`, `dequant`, `to_half`, `gemm`, `gemm_mma` |
| Row family, streams | `matvec` (every mode: DP4A, picks, pair, gate, conv), `hc_mix`, `hc`, `hc_tile` |
| GatedDeltaNet | `gdn_conv`, `gdn_gate`, `gdn_keep`, `gdn_prep`, `gdn_scan`, `gdn_step` |
| Attention, QSA | `attn_prep`, `attn_decode`, `attn_combine`, `attn_walk`, `attn_mma`, `qsa_prep`, `qsa_score`, `qsa_select` |
| MoE | `moe_route`, `moe_sort`, `moe_rows`, `moe_sum`, `moe_gather`, `moe_mma` |
| N-grams, MTP, embedding, logits | `ple_gate`, `ple_conv`, `ple_keep`, `mtp_in`, `mtp_keep`, `rows`, `logit_stats` |

`Commands::dispatch` launches only if the pipeline has a footprint, the buffers set are the kernel's
(`set == uses`), and each condition fits; the proof of `fits` is a loop invariant (`cuda/proofs/Invariants.antt`)
and one lemma (`cuda/proofs/Lib.antt`). A launch that fails a check prints why and launches nothing; nothing more
launches until `wait`, which returns `GpuCommandFailed`, since a later kernel may index by what the refused one
would have written.

`//model`'s `run` passes its row count `n` as `rows` and `pos + n - 1` as `last`: it writes `n` and `pos` into the
trunk's control block, and at most those into the head's (`forward`, `draft`).

### Producers' ranges

Three kernels compute values that others index by. Each one's output range is an axiom, stated at its footprint in
`kernels/src/footprint.rs` with the lines that guarantee it, and the consumers' footprints rest on it. A buffer that
no producer has written yet holds zeros (`Device::buffer`), which are in each range.

| Producer | Range | Lines | Consumers |
|---|---|---|---|
| `moe_route.cu` | Every pick's id is below N = 256, the experts: each round has a winner, whose id is its lane's `tid`, and the merge takes the least real id at the maximum. A NaN logit counts as -inf (MoteR's change, below). | :27, :30-36, :59-63, :71 | `moe_sort`, `matvec` (picks), `moe_gather`, `moe_mma` |
| `moe_sort.cu` | One block of at least EXPERTS threads over pairs = n PICKS: `runs[e]` for e <= EXPERTS the pairs of the experts below e (`runs[0]` = 0, `runs[EXPERTS]` = pairs, nondecreasing), `runs[EXPERTS + 1 + e]` their tiles of TR rows; `order` a permutation of [0, pairs), place i in [runs[e], runs[e + 1]) holding a pair of expert e | :16-19, :29-33, :37-39 | `moe_rows`, `moe_gather`, `moe_mma` |
| `qsa_select.cu` | A row m < n with blocks_m = (pos + m + 1) / RATIO > K gets K distinct, increasing block indices below blocks_m at sel[m K ..]; no other row is written, and nothing past them | :15, :19, :28-65, :88-90; model.cuh:70-71 | `attn_decode`, `attn_walk`, `attn_mma` (which read a row only when blocks_m > K, after the select of the same forward) |

### Changes to the kernels and the host for the footprints

- `kernels/cuda/moe_route.cu:27` reads `fmaxf(l[tid], NEG_INF)` where mote read `l[tid]`. With a NaN logit, mote's
  rounds found no winner, an id came from uninitialized shared memory, and `moe_sort` and the banks indexed by it out
  of bounds. For every logit that is not a NaN the value is the same.
- New macros that only footprints read: `EXPERTS` for the matvec's banks, `PICKS` for `moe_gather` and `moe_mma`,
  `SLOTS` for `ple_conv` and `mtp_in` (1 for a chain's `mtp_in`, whose `before` is `H`). They change the cubins'
  cache keys, not their code.
- `gdn_scan` is no longer given `GdnWork`, which it never took (gdn_scan.cu:8, :19). The buffer stays allocated, so
  that the memory a model takes, and the context fitted to the rest, are as before.

## The MTP `qx` defect class

mote's `qx` scratch held `hc * dim` values a token, and the MTP head's `eh_proj` quantized `hc * 2 * dim` into it,
then read them back. Three things now rule that out, the first when the crate is built:

1. **At build time.** `model/src/sizes.rt` states what `qx` holds a token: `qx_row(hp)` ensures `hc * dim ≤ result`
   and, with the MTP head, `hc * 2 * dim ≤ result` (`head_row`, the head's input row, which `Eh` holds and
   `eh_proj` quantizes). `alloc_scratch` sizes `qx` as `quant_x_bytes(chunk rows, qx_row(hp))`. With mote
   9958d8b's sizing put back (the streams only), `bazel build //model` fails:

       error: `sizes-qx_row` has goals that its tactic doesn't prove
           goal returns-clause-head, line 31 : ⟦hp.now.mtp ≡ true → hp.now.hc * 2 * hp.now.dim ≤ result⟧

   (`logs/proofs-qx/static-old-sizing.log` on the test box.)
2. **When a program is built.** `Builder::quantize` refuses rows wider than `qx_row` a token into `qx`
   (`UnsupportedModel`), so a gemm that `sizes.rt` doesn't list is an error at load, not a write past `qx`.
3. **At each launch.** `quant_x` (which writes `qx`) and `gemm_mma` (which reads it) have footprints, so
   `dispatch` refuses either launch if `qx` is smaller than it needs.

With mote 9958d8b's sizing in an unproved build (`proved = False` skips the proofs), layer 2 refuses at load:
`blk.40.: 4 rows of 4096 values a token, past qx's 8192` (`logs/proofs-qx/boot2.log`): the head
quantizes `hc` = 4 rows of `2 * dim` = 4096 a token.

What the proof does not connect: the widths that `sizes.rt` lists are a statement about the model's design, and
layer 2 checks the program against them at load. No proof follows each gemm's `K` from the GGUF file to the
contract: `K` is the file's tensor shape, known only at run time.

The first run of the old sizing, before `gemm_mma` had a footprint, refused the head's `quant_x` (needs
201,326,592 bytes, has 100,663,296) and then ended in CUDA error 700 from `gemm_mma`
(`logs/proofs-qx/boot.log`).

## Trusted, not proved

- **Rattle's trusted base**, as `rattle/rattle/docs/THREAT_MODEL.md` lists it: AnTT's kernel and elaborator, the
  front end, the definitions and the standard library's contracts, the x86 and Linux models, the driver, the
  `rattle` executable and its bootstrap, and Bazel and its caches. A program with foreign code is verified down to
  MIR only, so also the backend's handling of it, the linker, libc and everything else in the image.
- **The C** in `sys/c/sys.c` and `cuda/c/cuda.c` (about 560 lines), which is foreign code: its functions' contracts
  are the axioms above.
- **libc, the CUDA driver (`libcuda.so.1`), NVRTC, and the GPU's computation.** Each kernel's arithmetic, and that
  a kernel touches only its footprint, are assumptions.
- **The host-copy protocol.** A pinned host copy is not read or written by the host while a `publish` or `fetch` of
  it is in flight on the stream. mote's order keeps it: write, publish, launch, fetch, wait, read. Nothing checks
  this, and the views' axiom is false if it is broken.
- **The files.** A GGUF file is not written while it is mapped (`moter_view` says that the bytes do not change). A
  cached cubin in `~/.cache/moter` is whole (it is renamed into place only once written whole).
- **The control block.** A kernel that reads `ctl->n`, `pos`, `keep` or `cur` reads what the host wrote there
  before the launch (`//model`'s `forward` and `draft` write them, then `publish`), so `rows` and `last` bound `n`
  and `pos`, `keep` is at most `n`, and `cur` at most the kernel's `SLOTS - 1` (`forward` and `state` keep
  `st.cur` below the program's states; `State::cur` is public, so two crates keep that). Nothing proves the device
  copy's contents.
- **The footprints and the producers' ranges** are read from the CUDA sources (with the headers that they include,
  and the ggml decoders' block reads); no proof checks them.
- **The tensors' shapes.** A weight's or a norm's bytes are bounded by the room after its offset in its buffer, and
  the footprints by the shapes that the GGUF file and `Hparams` give. Nothing checks that a norm tensor has the
  `hc * dim` floats a footprint assumes, unless it is the last in its buffer; a shape that does not fit the scratch
  (for example `heads * hd` over `hc * dim`, or a draft past the context) is refused at the launch.

## Not proved, and why

- **Functional contracts.** Beyond `qx`'s size, the crates are proved safe only: no contract says what a parse, a
  decode or a forward computes. `decode(encode(x)) == x` depends on the vocabulary's contents (it holds only for a
  vocabulary with every byte's token), so it is a property of a pack, which `//tokenizer:tokenizer_test` tests
  against the release's tokenizer, and not one that a proof of the code can give.
- **The CUDA sources.** No proof reads them: the footprints and the producers' ranges are axioms (above).

Before these changes, `//cuda` called the driver through `extern "C" fn` pointers from `dlsym`. A proved crate can't
call through such a pointer: it has no generated proof, and a program that uses one gets no verdict
(`rattle/rattle/compiler/backend/abi/ffi/README.md:168`, `:172`). That is why the table is in C.

## Checking it yourself

On a Linux box with the Rattle compiler built (`PLAN.md`, "Build and test on a box"):

```sh
bazel build //...
bazel build //tokenizer:tokenizer_test //chat:chat_test //kernels:kernels_test
```

The first builds only if every proof checks. The second prints each harness's axioms, with their types, and writes
them to `bazel-bin/<pkg>/<name>_harness.verdict.axioms`.
