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
| `//model`, `//state`, `//server`, `//packs`, `//agent`, `//moter` | No (`proved = False`) | - | - | All (see below) |

The test harnesses that get a verdict (a theorem about the whole test program, conditional on the axioms that it
prints): `quants_test`, `json_test`, `tokenizer_test`, `chat_test` (axioms: `sys`), `kernels_test` (axioms:
`cuda`). `agent_test`, `model_test` and `state_test` are unproved, since their crates are.

Proof-check times on the test box (64 cores), after Rattle's library is checked once (core 52 s, std 50 s): each MoteR
crate's theorem takes 0.9 to 2.5 s, and its contracts and typing about 1.5 s more. A clean build of the eleven
proved crates and the fixtures, the library included, takes about 90 s.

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

A footprint is a kernel's contract: the buffer indices that it takes and the bytes that it may read or write from
the start of each, as a function of the macros that it is compiled with. `Kernels::get` attaches it to the pipeline.
It is stated only for a kernel whose every access is guarded by its macros, so that it holds at any grid.

| Kernel | Buffers | Footprint |
|---|---|---|
| `kernels/cuda/quant_x.cu` | 0 the values, 1 the records | 0: `((XR - 1) * XS + 32 * (K / 32))` values of 2 bytes (`XH`) or 4; 1: `XR * (K / 32) * 48` bytes |
| `kernels/cuda/dequant.cu` | 0 the blocks, 1 out | 0: `K / block_elems(TY) * block_bytes(TY)` bytes; 1: `K` values of 2 bytes (`HALF`) or 4 |

`Commands::dispatch_within` launches only if the buffers set are the kernel's (`set == uses`) and
`fits(need, room)` returns true. The proof of `fits` is a loop invariant (`cuda/proofs/Invariants.antt`) and one
lemma (`cuda/proofs/Lib.antt`). A launch that fails the check prints the need and the room and launches nothing, and
the next `wait` returns `GpuCommandFailed`.

## The MTP `qx` defect class

mote's `qx` scratch held `hc * dim` values a token, and the MTP head's `eh_proj` quantized `hc * 2 * dim` into it.
`quant_x` has a footprint, so the check finds that write. With mote 9958d8b's sizing put back in `//model`
(`logs/proofs-qx`, MTP on), the boot prints

    cuda launch: a buffer is smaller than the kernel's footprint (needs [268435456, 201326592, 0, ..], has [268435456, 100663296, 0, ..])

at that launch. The proof is of the check, not of the sizes: no proof relates `//model`'s buffer sizes to its
launches, so the old sizing builds and fails at run time. The boot still ends in CUDA error 700, from a later
kernel that has no footprint (`gemm_mma`, which reads `qx` for `ctl->n` rows, a count in device memory). A static
proof that the sizes cover every launch needs contracts in `//model` (see "Not proved").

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
- **The kernels with no stated footprint**, which are all but `quant_x` and `dequant`: they launch through
  `cuda::unstated`, as mote launched them.

## Not proved, and why

- **`//cuda`'s module `unstated`** (`Commands::dispatch`, `Commands::launch`). Its import `unstated_launch` has no
  condition that a proof could meet without the kernel's footprint, so the module is listed in `unproved`
  (`cuda/BUILD.bazel`). Only `//model`, which is unproved, calls it. A pipeline with a footprint goes from
  `dispatch` to `dispatch_within`, which is proved. A crate's theorem leaves out such a module, and a program that
  needs it at run time gets no verdict (`rattle/rattle/bazel/proofs.bzl:302`, `unproved`).
- **`//model`, `//state`, `//server`**: on hold until the branch `fix/checks` merges into MoteR main, by the plan.
  `//packs`, `//agent` and `//moter` depend on `//model`, and a proved crate can't depend on an unproved one
  (`rattle/rattle/docs/GUIDE.md:33`). The binary also needs every crate below it proved to get a verdict.
- **The other kernels' footprints.** Most of them read a count from the control block in device memory (`ctl->n`,
  `ctl->pos`), so a footprint as a function of the macros alone is not true of them. Stating one needs a bound on
  the control block's values that `//model` proves where it writes them.
- **Functional contracts of the pure crates.** None is stated yet: these crates are proved safe only. `decode(encode(x))
  == x` depends on the vocabulary's contents (it holds only for a vocabulary with every byte's token), so it is a
  property of a pack, which `//tokenizer:tokenizer_test` tests against the release's tokenizer, and not one that a
  proof of the code can give.

Before these changes, `//cuda` called the driver through `extern "C" fn` pointers from `dlsym`. A proved crate can't
call through such a pointer: it has no generated proof, and a program that uses one gets no verdict
(`rattle/rattle/compiler/backend/abi/ffi/README.md:168`, `:172`). That is why the table is in C.

## Checking it yourself

On a Linux box with the Rattle compiler built (`PLAN.md`, "Build and test on a box"):

```sh
bazel build //quants //json //sys //gguf //tokenizer //chat //http //cuda //kernels //vision //tests/fixtures:all
bazel build //tokenizer:tokenizer_test //chat:chat_test //kernels:kernels_test
```

The first builds only if every proof checks. The second prints each harness's axioms, with their types, and writes
them to `bazel-bin/<pkg>/<name>_harness.verdict.axioms`.
