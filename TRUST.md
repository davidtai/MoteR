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
| `//cuda` | Yes, but for one module | `launch::fits` (each need is at most its room); every launch through `Commands::dispatch_within` meets the launch axiom's `requires` | The imports of `cuda/src/c.rt`; the footprints of `kernels/src/footprint.rs` | Module `unstated` (see below) |
| `//kernels` | Yes | None | Through `//cuda`; it states the footprints | - |
| `//vision` | Yes | None | Through `//cuda` | - |
| `//model` | Yes | `sizes::head_row`, `sizes::qx_row` (what `qx` holds a token, below) | Through `//cuda`, `//sys` | - |
| `//state`, `//server`, `//packs`, `//agent` | Yes | None | Through `//cuda`, `//sys` | - |
| `//moter` (the binary's own crate) | No (`proved = False`) | - | - | All of its code, and the binary has no verdict (see below) |

The test harnesses that get a verdict (a theorem about the whole test program, conditional on the axioms that it
prints): `quants_test`, `json_test`, `tokenizer_test`, `chat_test` (axioms: `sys`), `kernels_test` (axioms:
`cuda`). `model_test`, `state_test` and `agent_test` are unproved, and so is the `moter` binary: each needs cuda's
module `unstated` at run time, and a verdict refuses a program that needs a module that its crate's theorem leaves
out ("the program needs `cuda::unstated::impl-Commands::dispatch`, which is foreign or which its crate's theorem
leaves out"). The crates below them are proved.

Proof-check times on the test box (64 cores), after Rattle's library is checked once (core 52 s, std 50 s): each MoteR
crate's theorem takes 0.9 to 4.8 s (`//model` the longest), and its contracts and typing about 2 s more. A clean
build of the 15 proved crates and the fixtures, the library included, takes about 2 minutes.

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
- `moter_cu_launch(.., args, need, room)`: `requires specs.fits need.now room.now` (`cuda/specs/Lib.antt`). The
  axiom about the kernel: the function is a `Pipeline`'s whose footprint is `need`, the buffers bound are the ones
  it takes, and a launch at any grid whose argument `i` starts `room[i]` bytes of device memory touches only those
  bytes.

### The kernels' footprints (`kernels/src/footprint.rs`)

A footprint is a kernel's contract: the buffer indices that it takes, the bytes that it may read or write from the
start of each, and the largest grid that those hold for, as a function of the macros that it is compiled with.
`Kernels::get` attaches it to the pipeline. At a launch whose control block's row count (`ctl->n`) is at most `rows`,
the kernel touches at most `base[i] + per_row[i] * rows` bytes at index `i`.

| Kernel | Buffers | Bytes | Grid |
|---|---|---|---|
| `quant_x.cu` | 0 values, 1 records | 0: `((XR - 1) * XS + 32 * (K / 32))` values of 2 bytes (`XH`) or 4; 1: `quant_x_bytes(XR, K)` = `XR * (K / 32) * 48` | any |
| `dequant.cu` | 0 blocks, 1 out | 0: `K / block_elems(TY) * block_bytes(TY)`; 1: `K` values of 2 bytes (`HALF`) or 4 | any |
| `to_half.cu` | 0 x, 1 out, 2 control block | 0: `max(XS, K rounded up to 4) * 4` a row; 1: `(K rounded up to 4) * 2` a row; 2: 8 | any |
| `gemm.cu` | 0 a, 1 b, 2 out, 3 gate rows (ACT 2), 4 control block | 0: `PER * K * 2` a row; 1: `N * K * 2`; 2: `PER * N * size` a row, plus one value if `N` is odd; 3: the same in floats; 4: 8 | x at most `N / TN` rounded up |
| `gemm_mma.cu` | 0 records, 1 weight, 2 out, 3 gate rows (ACT 2), 4 control block | 0: `quant_x_bytes(PER, K)` a row; 1: `N * K / block_elems(TY) * block_bytes(TY)`; 2: `PER * N * size` a row; 3: `PER * N * 4` a row; 4: 8 | any |

Each entry names the source lines it rests on (each access is guarded by the macros or by `ctl->n`, or clamped to
the last row). `Commands::dispatch_within` launches only if the buffers set are the kernel's (`set == uses`), the
grid fits the footprint's, and the need fits each buffer's room; the proof of `fits` is a loop invariant
(`cuda/proofs/Invariants.antt`) and one lemma (`cuda/proofs/Lib.antt`). A launch that fails a check prints why and
launches nothing, and the next `wait` returns `GpuCommandFailed`.

`//model`'s `run` passes its row count `n` as `rows`: it writes `n` into the trunk's control block and at most `n`
into the head's (`forward`, `draft`). That the control block holds what the host wrote is trusted (below).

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
   `dispatch_within` refuses either launch if `qx` is smaller than it needs.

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
- **The control block.** A kernel that reads `ctl->n` reads what the host wrote there before the launch (`//model`'s
  `forward` and `draft` write the row count, then `publish` it), so `rows` bounds it. Nothing proves the device
  copy's contents.
- **The kernels with no stated footprint**, all but the five above: they launch through `cuda::unstated`, as mote
  launched them.

## Not proved, and why

- **`//cuda`'s module `unstated`** (`Commands::dispatch`, `Commands::launch`). Its import `unstated_launch` has no
  condition that a proof could meet without the kernel's footprint, so the module is listed in `unproved`
  (`cuda/BUILD.bazel`). `//model`'s run calls it for every launch; a pipeline with a footprint goes from there to
  `dispatch_within`, which is proved. A crate's theorem leaves out such a module, and a program that needs it at
  run time gets no verdict (`rattle/rattle/bazel/proofs.bzl:302`, `unproved`). So the `moter` binary and the
  harnesses of `model_test`, `state_test` and `agent_test` stay `proved = False`, and the binary's own crate with
  them.
- **The other kernels' footprints**, 30 or so. They can't be stated from what the host owns:
  - `moe_gather.cu`, `moe_mma.cu` (which also reads `qx`), `moe_rows.cu`, `moe_sum.cu` index rows by `order` and
    `runs`, which `moe_route.cu` and `moe_sort.cu` compute on the GPU from the router's scores.
  - `attn_decode.cu`, `attn_mma.cu`, `attn_walk.cu` and `qsa_*.cu` read the key and value cache at positions from
    `sel`, which `qsa_select.cu` computes on the GPU, and up to `ctl->pos`.
  - `matvec.cu` in its MoE mode (`PICKS`) reads the experts that `pick` names, which `moe_route.cu` computes on
    the GPU.
  - The rest (`matvec.cu`'s other modes, `hc*.cu`, `gdn_*.cu`, `ple_*.cu`, `mtp_*.cu`, `rows.cu`,
    `logit_stats.cu`, `attn_prep.cu`, `attn_combine.cu`) index by their macros and the control block (`n`, `pos`,
    `cur`, `ids`) as far as their head comments say. Each needs its own reading of its source before a footprint
    can be stated: that work is not done.
- **Functional contracts of the pure crates.** None is stated: these crates are proved safe only. `decode(encode(x))
  == x` depends on the vocabulary's contents (it holds only for a vocabulary with every byte's token), so it is a
  property of a pack, which `//tokenizer:tokenizer_test` tests against the release's tokenizer, and not one that a
  proof of the code can give.

Before these changes, `//cuda` called the driver through `extern "C" fn` pointers from `dlsym`. A proved crate can't
call through such a pointer: it has no generated proof, and a program that uses one gets no verdict
(`rattle/rattle/compiler/backend/abi/ffi/README.md:168`, `:172`). That is why the table is in C.

## Checking it yourself

On a Linux box with the Rattle compiler built (`PLAN.md`, "Build and test on a box"):

```sh
bazel build //quants //json //sys //gguf //tokenizer //chat //http //cuda //kernels //vision //model //state \
    //server //packs //agent //tests/fixtures:all
bazel build //tokenizer:tokenizer_test //chat:chat_test //kernels:kernels_test
```

The first builds only if every proof checks. The second prints each harness's axioms, with their types, and writes
them to `bazel-bin/<pkg>/<name>_harness.verdict.axioms`.
