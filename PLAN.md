# MoteR: mote in Rattle

MoteR is the Rattle port of mote. Its binary is `moter`. "mote" in this repository means the original Zig engine.

> **Status: nothing has been compiled yet.** Every file in this repository was written on a laptop, against Rattle's
> documents and examples. No Bazel, Rattle, Zig or test run has checked it. The first box run will find errors.

## Goal

Port mote to Rattle. mote is a Zig inference engine and coding agent for Qwen4-35B-A3B (GGUF architecture
`qwen4exp`). It is about 6,850 lines of Zig.

- **Source:** mote at commit `e1a6e36`, in `../mote`.
- **Rattle:** commit `3237c149`, in `../rattle`. `MODULE.bazel` expects that clone at
  `../rattle`, beside this repository.
- **Target:** Rattle builds only for x86-64 Linux. So this port is mote's Linux build with CUDA. The Metal backend
  (`src/metal.zig`, `kernels/*.metal`) and the macOS vision tower (`src/vision.zig`) are out of scope.
- **Dialect:** the code starts in Rattle's Rust dialect, as `.rs` files, with `proved = False` in every Bazel rule.
  Proofs come later. To add contracts to a file, rename it to `.rt` and give it `#![dialect(Rust)]`.

## Build and test on a box

All builds and tests run on a Linux box with an NVIDIA GPU, never on the laptop. The box needs:

1. A Rattle clone at `../rattle` with its compiler built (`rattle/README.md`, "Building from source").
2. Bazel 9.3.1 (`.bazelversion`).
3. `python3` on the default `PATH`, for the genrule that writes the oracle texts.
4. For the GPU slices: the NVIDIA driver (`libcuda.so.1`) and NVRTC (`libnvrtc.so`).

```sh
bazel build //...
bazel test //quants:quants_test
bazel test //tokenizer:tokenizer_test --test_env=MOTE_TEST_GGUF=/path/to/pack-00001-of-0000N.gguf
bazel test //kernels:kernels_test --test_env=MOTE_KERNELS=$PWD/kernels --nocache_test_results
```

`kernels_test` needs the GPU. It is tagged `local`, so it runs outside Bazel's sandbox. Add
`--test_env=CUDA_PATH=<toolkit>` if `cuda_fp16.h` is not in `/usr/local/cuda/include`, `/opt/cuda/include`,
`/usr/include` or `/usr/lib/cuda/include`. Kernels compile into `$HOME/.cache/moter`. In a Bazel test, `HOME` is
the test's temporary folder, so each run compiles them again.

## Module map

Each mote file goes to one crate. A crate is one Bazel package, so that agents can work on different crates in
parallel without editing the same files.

| mote file | Lines | Crate | Module | Slice |
|---|---|---|---|---|
| `src/quants.zig` | 419 | `//quants` | `lib.rs` | 1 (done) |
| `src/iq_tables.zig` | 850 | `//quants` | `iq_tables.rs` | 1 (done) |
| `src/gguf.zig` | 370 | `//gguf` | `lib.rs` | 1 (done) |
| `src/tokenizer.zig` | 283 | `//tokenizer` | `lib.rs` | 1 (done) |
| `src/unicode_tables.zig` | 213 | `//tokenizer` | `unicode_tables.rs` | 1 (done) |
| `std.json` (Zig's library) | - | `//json` | `lib.rs` | 2 |
| `src/chat.zig` | 557 | `//chat` | `lib.rs` | 2 |
| `src/cuda.zig`, `src/gpu.zig` | 554 | `//cuda` | `lib.rs` | 3 (written) |
| `src/kernels.zig` (CUDA part), `kernels/cuda`, `kernels/blocks`, `kernels/tables`, `kernels/quant_types.h` | 513 | `//kernels` | `lib.rs`, the sources unchanged | 3 (written) |
| `src/model.zig`, `src/sample.zig` | 1,793 | `//model` | `lib.rs`, `program.rs`, `forward.rs`, `sample.rs`; the `logits` subcommand's core in `debug.rs` | 4 (written) |
| `src/state.zig` | 255 | `//state` | `lib.rs` | 4 (written) |
| `src/vision_none.zig` | 22 | `//vision` | `lib.rs` | 4 (written) |
| `src/http.zig` | 178 | `//http` | `lib.rs` | 5 |
| `src/api.zig` | 430 | `//server` | `lib.rs` | 5 |
| `src/models.zig` | 345 | `//packs` | `lib.rs` | 5 |
| `src/agent.zig`, `src/tui.zig` | 885 | `//agent` | `lib.rs`, `tui.rs` | 6 |
| `src/main.zig` | 340 | `//moter` | `main.rs` | 6 |
| `src/os.zig` | 216 | (split) | see below | each slice |
| `src/metal.zig`, `src/vision.zig`, `kernels/*.metal` | - | none | out of scope | - |
| libc imports of every file | - | `//sys` | `lib.rs` | each slice |

`src/os.zig` has no crate of its own. Each part goes to the Rattle library function that does the same work, at the
place that uses it:

| os.zig part | Replacement |
|---|---|
| `out`, `writeAll` | `std::io::Write` on `stdout` or a raw fd |
| `nowNs`, `msSince`, `unixTime` | `std::time::Instant`, `std::time::SystemTime` |
| `statSize`, `fileSize`, `readFile` | `std::fs::metadata`, `std::fs::read` |
| `makeDirs` | `std::fs::create_dir_all` |
| `exeDir` | `std::env::current_exe` and `canonicalize` |
| `Mutex` | `std::sync::Mutex` |
| `parallelFor` (worker pool) | `std::thread::scope` over chunks, in `//model` |

## Crates

| Crate | Depends on | Holds |
|---|---|---|
| `//sys` | std | The only `unsafe extern "C"` imports: `mmap`/`munmap`, `dlopen`/`dlsym` (`sys::Library`); later `fork`/`execve`/`pipe`/`dup2`/`waitpid`/`poll`/`_exit`, `tcgetattr`/`tcsetattr`/`ioctl`. Safe wrappers only. |
| `//quants` | std | `GgmlType`, block geometry, the CPU reference dequant, the IQ tables. |
| `//gguf` | quants, sys | The mapped GGUF reader. |
| `//tokenizer` | gguf | The Qwen4 BPE tokenizer and its Unicode classes. |
| `//json` | std | A JSON value type with mote's needs: object keys in their order, integers that don't fit `i64` kept as text. |
| `//chat` | tokenizer, json | The Qwen4 chat renderer and the reply parser. |
| `//cuda` | sys | The CUDA driver API and NVRTC through `dlopen`, behind the surface that `gpu.zig` gives. `cuda::Launch` is here, so that `Commands::launch` can take it. |
| `//kernels` | cuda, quants | Kernel sources read at run time, their macro specialisation, the pipeline cache, launch shapes. The package also holds mote's CUDA kernel sources (`:sources`). |
| `//model` | gguf, quants, cuda, kernels, sys | The Qwen4 trunk, the forward as data, the MTP head's drafts, CPU sampling, teacher forcing (`moter logits`, `moter drafts`). |
| `//state` | model, cuda | Conversation slots, the prefix cache, the drafted decode. |
| `//vision` | cuda, kernels | mote's `vision_none.zig`: no tower on Linux, so a request with an image is told so. |
| `//http` | sys, std | Blocking HTTP/1.1 with server-sent events. |
| `//server` | http, chat, json, model, state, tokenizer, vision | The OpenAI-compatible endpoints. |
| `//packs` | gguf, model, sys | The pack search and download. |
| `//agent` | chat, json, http, server, sys | The terminal coding agent and its TUI. |
| `//moter` | all of them | The `moter` binary: `rattle_binary` with `cc_deps = []` and `proved = False`. |
| `//tests/fixtures` | - | Test data, and the crates that genrules write from it. |

## Zig features with no Rattle equivalent

| Zig feature | Where | Workaround |
|---|---|---|
| `@embedFile` | `tests/quants.zig` | A genrule writes the fixtures as Rattle source at build time (`//tests/fixtures:quant_fixtures`). Nothing generated is checked in. |
| Kernel sources beside the executable | `kernels.zig` | No change: `//kernels` reads `kernels/cuda/*`, `kernels/blocks/*.h`, `kernels/tables/*.h` and `kernels/quant_types.h` at run time, as mote does (`MOTE_KERNELS` overrides the folder, else `kernels/` beside the executable). NVRTC compiles them. They are mote's files, unchanged, at mote's paths. `//kernels:sources` lists them, for the binary's package. `rattle_test` takes no `data`, so the test gets the folder by `--test_env=MOTE_KERNELS`. No genrule: the files are read by path, as mote reads them, and NVRTC resolves nothing itself, since `//kernels` inlines every `#include "..."`. |
| Tables generated into `.zig` | `iq_tables.zig`, `unicode_tables.zig` | Converted line by line into `.rs` constants. |
| `std.posix.mmap` | `gguf.zig` | `sys::Mapping`, over libc `mmap` (`os::linux` has no `mmap`). |
| `dlopen`, `dlsym` | `cuda.zig` | Imports in `//sys` (`sys::Library`). `//cuda` turns each address into an `unsafe extern "C" fn` of the function's type by `core::mem::transmute`, which in an unproved build checks only that the two sizes are equal (`library/core/src/mem/bytes.rt`). A call through such a pointer is a crossing of role `CallOfPointer` (`compiler/backend/abi/ffi/foreign/src/crossing.rt`), which calls C's convention. So no C file is needed. If the box refuses the `transmute`, the fallback is a small C file in `//cuda`'s `cc_deps` that holds the function table and exports one wrapper a function. |
| `comptime` reflection over a struct's fields | `cuda.zig` `openLibrary` | One `transmute(symbol(..)?)` line a function in `Driver::open` and `Nvrtc::open`. |
| `std.hash.Wyhash` | `cuda.zig` cache key | FNV-1a with 128 bits over the same inputs (source with macros, arch flag, NVRTC version). The cubins go to `~/.cache/moter`, apart from mote's `~/.cache/mote`, whose names come from the other hash. |
| Buffers copied by value, freed by `deinit` | `cuda.zig` | `cuda::Buffer` owns its memory and frees it on drop, after it makes its context current. Launches take `&Buffer`. As in mote, a buffer is dropped only after its last launch has finished. |
| `fork`, `execve`, `waitpid` | `agent.zig` (bash tool), `models.zig` (curl) | Imports in `//sys`. Rattle's std can't start a process. The child runs only `dup2`, `execve` and `_exit`, with `argv` and `envp` built before the `fork`, since another thread may hold the allocator. The child resets `SIGPIPE` and the signal mask before `execve` (FFI README). |
| Signal handlers (`signal`, `sigaction`) | `agent.zig` (SIGINT), `tui.zig` (SIGWINCH) | `std::signal::Signals`, which reads signals from a descriptor. A Rattle function can't be a signal handler. `Signals::new` has to run before the first thread starts. |
| Global `var` (no `static mut`) | `tui.zig` (`cooked`), `cuda.zig` (`init_lock`, the driver table) | The value moves into a struct that its user owns, or into a `static` `OnceLock` or `Mutex`. `//cuda` keeps its globals in one `Shared` that `Device::init` leaks once, and the device in `static DEVICE: Mutex<Option<Device>>` (`const_eval = True`). |
| `union(enum)` | `gguf.zig` `Value`, `std.json.Value` | Rust enums. |
| Non-exhaustive `enum(u32) { .., _ }` | `GgmlType`, `ValueType` | A Rust enum and `from_id(u32) -> Option<..>`. The tensor keeps its raw `type_id`. |
| `packed struct` and `@bitCast` | tokenizer `Class` | A struct of four `bool`s and `is_none()`. |
| `f16` | quants, model | `quants::f16_to_f32` converts the bits. Kernels keep their own halfs. |
| Error unions, `errdefer` | everywhere | `Result<T, Error>` with one `Error` enum per crate. Drops replace `errdefer`. |
| Arena allocators | everywhere | Owned `Vec` and `String`. |
| Slices into the maps inside `gguf.File` | gguf | The `File` keeps byte ranges, and its getters give views that borrow it (`Value<'_>`, `Array<'_>`, `File::data`). A struct can't borrow from itself, so `//model` copies the small arrays it keeps (`ple.*`) into `Vec`s. |
| `comptime`, `inline for` over types | quants test, kernels | Plain loops and one `#[test]` for each type. Kernel macros were run-time strings already. |
| `std.json` with `number_string` and ordered objects | chat, api, agent | `//json`, written for the port. `chat.pyDumps` and `pyFloat` need the exact text of Python's `json.dumps`, so the crate keeps numbers as their text. |
| `poll` on sockets and pipes | http, agent | Imports in `//sys`. |
| termios | tui | Imports in `//sys`. The cooked mode lives in the TUI's own struct. |

## Test plan

Tests run the real code on real data. No test checks source text, and no test fakes the engine.

1. **Quants (`//quants:quants_test`, done).** The CPU half of `tests/quants.zig`: one `#[test]` for each of the 19
   quantized types. Each dequantizes the blocks of `tests/fixtures/<type>.bin` and compares the result with
   ggml's own f32 output in the same file, to a relative 1e-5.
2. **Tokenizer (`//tokenizer:tokenizer_test`, done, manual).** The texts half of `moter selftest`: the 23 texts of
   `tests/fixtures/oracle.json`, each encoded with control tokens ignored and recognized, against the release
   tokenizer's ids. It needs a real vocabulary: `MOTE_TEST_GGUF` names a pack's first shard.
3. **Chat (slice 2).** The chat cases of `oracle.json`, through `mote selftest <gguf> tests/fixtures/oracle.json`.
   That command reads the file at run time with `//json`, as mote does.
4. **CUDA kernels (`//kernels:kernels_test`, written, manual, needs a GPU).** The GPU dequant test of
   `tests/quants.zig`: one `#[test]` for each of the 22 types. `kernels/cuda/dequant.cu` dequantizes 4096 weights
   on the card, and the result must equal `quants::dequantize` to a relative 1e-5. The weights are blocks picked
   at random from the same `tests/fixtures/*.bin` that `//quants` uses, or random floats for f32, f16 and bf16.
   mote ran its GPU tests on Metal only: they write weights through a buffer's bytes, which a CUDA `buffer` has no
   host copy of, and its expert gather test passes 7 arguments to `moeGather`, which takes 8. The port's test
   uses `host_buffer`, `publish` and `fetch`. Still to port, in the same way: matvec (1 to 8 rows, pairs), the
   expert gather and the real-tensor test (`MOTE_TEST_GGUF`). mote's qgemm test has no CUDA kernel to run.
5. **Model (slice 4).**
   - **`//model:model_test` (written, manual, needs a GPU and a pack with its MTP head).** The half of
     `tests/model.py` that needs no oracle, with its prompt and bars: a user turn of 2,380 tokens (past QSA's
     budget) in the chat template, then a greedy reply of 16 tokens (the trunk's own, where model.py's is
     mlx-serve's), teacher-forced at 1, 8 and 4096 rows a forward. Over the last 17 positions, 8 against 1 within
     0.001 (max) and 8 against 4096 within 0.1 (mean). The MTP head's pick is the token that came at more than 15%
     of positions, 1 against 8 rows within 0.001 (max), 1 against 4096 within 0.05 (median of the last 16). The
     text is source code, as model.py's was: the kernel sources under `MOTE_KERNELS`, tokenized by `//tokenizer`.
     The pack loads once, with its MTP head, for all of it.
   - **`//state:state_test` (written, manual, same needs).** mote has no test of `state.zig` but `tests/api.py`.
     This one runs `Cache::acquire`, `Slot::prefill` and `Slot::next` on a prompt of a few tokens: the drafted
     reply (MTP drafts and copied drafts, checked by forwards of several rows) equals the greedy reply of plain
     one-token forwards, token for token, and a prompt the cache holds resumes from its mark, after another
     conversation in another slot, with the first token's top 5 the same to the bit and the same reply.
   - **The oracle half.** `tests/model.py` and `tests/model.sh` against mlx-serve, as in mote, once `//moter` has
     `logits` and `drafts`: each calls `model::logits(path, ids_path, rows, drafts)`, which prints mote's lines.
     mlx-serve runs on a Mac, so the oracle's side of the run needs one on the network or its outputs saved.
6. **Server (slice 5).** `tests/api.py` and `tests/api.sh` run unchanged against the Rattle `mote serve`.

## Slices

1. **Done:** the Bazel module, `//sys` (mapping), `//quants`, `//gguf`, `//tokenizer`, the fixture crates and their
   tests. Next on a box: the first `bazel build //...` and `bazel test //quants:quants_test`.
2. `//json` and `//chat`, and `moter selftest` in a first `//moter` binary.
3. **Written:** `//cuda`, `//kernels`, mote's CUDA kernel sources and the GPU dequant test. Next on a box: the
   first build, and `bazel test //kernels:kernels_test`.
4. **Written:** `//model`, `//state`, `//vision` and their GPU tests. Next on a box, inside a GPU window: the
   first build, then `bazel test //model:model_test` and `//state:state_test` (see their BUILD files).
5. `//http`, `//server`, `//packs`, and `mote serve` under `tests/api.py`.
6. `//agent` with its TUI, and the rest of `//moter` (`models`, `dump`, `weights`, `logits`, `drafts`).
7. Proofs: rename the files to `.rt`, start with `//quants` and `//tokenizer`, and remove `proved = False` one
   crate at a time.

Slices 2 and 3 do not overlap and can run in parallel. Slice 4 needs 3.

## Open questions about Rattle

The slice-1 code depends on these points. The first box build answers them.

| Question | Where |
|---|---|
| Can a `rattle_library`'s `root` and `srcs` be a genrule's output? | `tests/fixtures/BUILD.bazel` |
| Does `self as u32` work on a fieldless enum with explicit discriminants, with no `repr`? | `quants/src/lib.rs` `GgmlType::id` |
| Do a `rattle_test`'s `cc_deps = []` and `proved = False` reach its harness? (`compiler/antt/tests` does this.) | `tokenizer/BUILD.bazel` |
| Does `HashMap<Vec<u8>, V>::get` take a `&[u8]`? | gguf, tokenizer |
| Does `format!("{:05}", n)` pad with zeros? | `gguf::File::open_with_ple` |
| Does `Value<'static>` coerce to `Value<'a>` (covariance) in `Stored::view`? | gguf |
| Does `OsString::to_str` exist? | `gguf::find_ple` |
| Do genrules have `python3`, `od` and `awk` on the box's `PATH` under `--incompatible_strict_action_env`? | `tests/fixtures/BUILD.bazel` |

### Slice 3 (`//cuda`, `//kernels`)

| Question | Where |
|---|---|
| Does `transmute` from `*mut c_void` to an `unsafe extern "C" fn(..)` compile and run in an unproved crate, with `To` inferred from a struct field? Both are one word. | `cuda/src/lib.rs` `Driver::open`, `Nvrtc::open` |
| Does a call through an `unsafe extern "C" fn` field, `(self.driver.cu_init)(0)`, go through C's convention when the address came from C? `crossing.rt` says that `CallOfPointer` does. | `cuda/src/lib.rs`, every driver call |
| Does the adapter handle `cuLaunchKernel`'s 11 arguments, 5 of them on the stack? The largest test, `tests/ffi/large_values`, has 8. | `cuda/src/lib.rs` `Commands::dispatch` |
| Are `dlopen` and `dlsym` found with `cc_deps = []`? They are in glibc's `libc.so.6` from 2.34 on. On an older glibc, `//sys` needs `-ldl`. | `sys/src/lib.rs` |
| Is the image dynamically linked, so that `dlopen` of `libcuda.so.1` works? `bazel/foreign.bzl` links it with `rust_binary`, which is dynamic on `x86_64-unknown-linux-gnu`. | `cuda/src/lib.rs` `Driver::open` |
| Are 2 MiB of foreign stack enough for NVRTC and the driver, and does `foreign_stack` reach the harness through `rattle_test`? `//moter` will need the same setting. | `kernels/BUILD.bazel` |
| Does Bazel pass `--test_env` through `bazel/run_tests.sh` to the harness, and does the `local` tag reach the test action? | `kernels/BUILD.bazel` |
| Do `unsafe impl Send` and `unsafe impl Sync` work on a `.rs` struct that holds raw pointers and fn pointers? | `cuda/src/lib.rs` `Handle`, `Shared`, `Buffer` |
| Does `static DEVICE: Mutex<Option<Device>> = Mutex::new(None)` build with `const_eval = True`? (`tests/library/values/const_calls.rs` does the same with other types.) | `cuda/src/lib.rs` |
| Does `Box::leak` coerce to `&'static Shared`? | `cuda/src/lib.rs` `Device::init` |
| Do `u128` arithmetic (`wrapping_mul`) and `format!("{:016x}")` work? | `cuda/src/lib.rs` `Fnv128`, `Device::library` |
| Does a `&mut c_int` argument coerce to the `*mut c_int` parameter of an `extern "C" fn` pointer? | `cuda/src/lib.rs`, every out-parameter |
| Does `String::from_utf8_lossy(..).to_string()` work on Rattle's `CowStr`? | `cuda/src/lib.rs` `Driver::fail`, `compile_program` |
| Does `HashMap<String, Pipeline>::get(&String)` work in the dialect's maps? | `kernels/src/lib.rs` `Kernels::get`, `source` |
| Does `self as i64` work on `Act`, which has explicit discriminants and no `repr`? (The same question as `GgmlType::id`.) | `kernels/src/lib.rs` `Act::id` |
| Does `&quant_fixtures::Q4_0` coerce from `&[u8; N]` to `&'static [u8]` in a `match` arm? | `kernels/src/tests.rs` `fixture` |
| Does `libcuda.so` of the CUDA 13.2 driver still export `cuEventElapsedTime`, `cuDeviceTotalMem_v2` and the other names of mote's table? mote uses the same names. | `cuda/src/lib.rs` `Driver::open` |

### Slice 4 (`//model`, `//state`, `//vision`)

**The API that `//moter` and `//server` call.** mote's names in Rust naming, with these signatures:

| Item | Signature |
|---|---|
| `model::Model::load` | `fn load(path: &str, ctx: Option<usize>, mtp: bool, ple: Option<&str>, fit: Fit) -> Result<Box<Model>, Error>` |
| `Model::warm`, `report` | `fn warm(&mut self) -> Result<(), Error>`, `fn report(&mut self)` |
| `Model::forward` | `fn forward(&mut self, st: &mut State, ids: &[u32], keep: usize, logits: bool) -> Result<(), Error>` |
| `Model::draft` | `fn draft(&mut self, st: &State, token: u32, ahead: usize) -> Result<u32, Error>` |
| `Model::top` | `fn top(&self, m: usize, out: &mut [Cand]) -> f32` |
| `Model::copy_recurrent`, `kept` | `fn copy_recurrent(&self, to: &Recurrent, from: &Recurrent)`, `fn kept(&self) -> Recurrent<'_>` |
| `Model` fields | `pub file`, `hp` (`Hparams`, all fields `pub`), `ctx`, `chunk_rows`, `dev` (`cuda::Device`, `Copy`), `ker`, `images: Vec<Image>`, `image_pad: u32`, `slots` |
| `model::State` | `fn new(md: &Model) -> Result<State, Error>` (Zig's `init`), `fn bytes(md: &Model) -> usize`, `pub ids: Vec<u32>`, `pub places: Vec<Pos>` (Zig's `where`), `pub cur: u32`, `recurrent`, `restore` |
| `model` types | `Cand { id, logit }` (`Copy`), `Image { id, gh, gw, rows: Vec<f32>, used }`, `Fit { conversations, extra }` (`Default`: 1, 0), `Pos = [u32; 3]`, `Recurrent<'a>`, `is_image` |
| `model` constants | `MAX_ROWS`, `MAX_CHUNK_ROWS`, `GDN_BLOCK`, `SLOTS` (6, copies of the recurrent state), `DEFAULT_CTX`, `WORKING_SET_SHARE` |
| `model::Error` | `{:?}` gives Zig's error name, also for an error of `//gguf`, `//cuda`, `//kernels` or `//quants` |
| `model::sample` | `Sampler { temperature, top_k, top_p, rng: Rng }`, `fn pick(&mut self, cands: &[Cand]) -> usize`, `Rng::new(seed: u64)` (Zig's `DefaultPrng.init`, the same numbers), `MAX_CANDS` |
| `model::logits` | `fn logits(path: &str, ids_path: &str, rows: usize, drafts: bool) -> Result<(), Error>`: all of `moter logits` and `moter drafts` but the argument parsing |
| `state::SLOTS` | 4, the length of `Cache::slots` (main.zig's `@typeInfo(..slots).array.len`) |
| `state::Cache` | `fn new(md: &Model) -> Cache`, `pub interval`, `pub slots`, `fn warm(&mut self, md: &mut Model, count: usize) -> Result<(), Error>`, `fn acquire(&mut self, md: &mut Model, prompt: &[u32]) -> Result<&mut Slot, Error>` |
| `state::Slot` | `pub st`, `row`, `came`, `made`, `used`; `fn prefill(&mut self, md: &mut Model, prompt: &[u32], interval: usize) -> Result<bool, Error>`, `fn next(&mut self, md: &mut Model, token: u32) -> Result<(), Error>` |
| `vision::Tower` | `fn load(dev: Device, ker: &mut Kernels, path: &str, width: usize) -> Result<Tower, Error>`, `fn embed(&self, bytes: &[u8]) -> Result<Rows, Error>`: both always `NoVisionTower` |
| `vision` types | `Rows { gh, gw, rows: Vec<f32> }`, `Error { NoVisionTower, OutOfMemory, GpuCommandFailed }` |

**What differs from mote, and why.** Each file's head comment has the full list.

- A launch's binding names its buffer (`Buf`, `Sc`, `Part`) and `run` looks it up: a `cuda::Buffer` owns its memory, so it can't be copied into every binding as mote's were.
- `Model::load` refuses a card below compute capability 8 (`UnsupportedGpu`). mote's short-chunk `qgemm` has no CUDA source, and its chunk kernels need sm_80 anyway. So `qgemm`, the split-K GEMM and `attn_tile` (Metal's) are left out.
- The pass that touched each weight page before the copy to the card is left out: `buffer_no_copy` reads every page.
- The n-gram table is warmed by a detached thread through a mapping of its own (the same page cache): a detached thread can't borrow the model.
- `parallelFor` is `std::thread::scope` over runs of rows, `min(cpus, 16)` threads, started per call (mote kept a pool waiting). Only forwards of more than 4 ids use threads.
- An image token's rows go into the streams through a pinned row and device copies (see "Latent defects").
- `Cache` takes the model as an argument where mote kept a pointer beside the server's. A mark owns its buffers.
- `model::logits` prints all lines after the run is over, where mote printed each as it came. The format is mote's.
- Rope's angles use Rattle's `cos`, `sin` and `powf`, which may differ from Zig's in the last bit.
- Negative metadata where a count belongs is `BadMetadata`, where Zig's `@intCast` panicked.

**Open questions about Rattle**, answered by the first build:

| Question | Where |
|---|---|
| Can a child module (`program.rs`, `forward.rs`) use the crate root's private items and fields through `use crate::{..}`, as Rust allows? | `model/src/program.rs:8`, `forward.rs:6-8` |
| Does struct update syntax (`..Mat::new(..)`, `..Lin::new()`) work, also with a non-`Copy` field (`Lin::pair: Option<Weight>`)? | `model/src/program.rs:364`, `:405` |
| Is a slice's `rotate_right` there, and `Vec::sort_by` with a closure over `cmp` and `partial_cmp`? | `program.rs:171`, `lib.rs:842`, `lib.rs:1315`, `tests.rs:111` |
| Does `std::thread::scope` with `move` closures over `chunks_mut` parts and shared `&[u8]`, `&[u64]` borrow-check in the dialect, and is `available_parallelism` there? | `model/src/forward.rs:43-60`, `:107-125` |
| Does `let _ = std::thread::spawn(move || ..)` detach the thread (the guide: dropping a `JoinHandle` detaches it)? | `model/src/lib.rs:1136` |
| Is `std::hint::black_box` there (core has `intrinsics::black_box`)? | `model/src/lib.rs:1027` |
| Is `slice::from_raw_parts` past a slice's end, into the rest of the mapping's last page, accepted in an unproved build? Linux maps whole pages, so the bytes are there. | `model/src/lib.rs:816` |
| Do f32 `cos`, `sin`, `powf`, `exp`, `ln`, `to_bits`, `from_bits`, `abs` and u64 `rotate_left`, `leading_zeros` have Rust's names? (`narrow.rt` has `cos`, `sin`, `powf`, `exp`, `ln`.) | `forward.rs:18`, `lib.rs:1076`, `sample.rs:36-60` |
| Does a hand `impl std::fmt::Debug` with `write!` work, and does a nested pattern `Error::Kernels(kernels::Error::Cuda(e))` match? | `model/src/lib.rs:162` |
| Does `[None, None, None, None]` build an array of `Option<Slot>`, which is not `Copy`? | `state/src/lib.rs:349` |
| Does `Instant::elapsed().as_secs_f64()` exist? | `model/src/debug.rs:16` |
| Does a generic `F: FnMut(&Line)` parameter, called with a closure that inserts into a `HashMap` it borrows, work? | `model/src/debug.rs:24`, `tests.rs:35` |
| Do `&mut Box<Model>` and `&Box<Model>` coerce to `&mut Model` and `&Model` at a call? | `model/src/tests.rs`, `state/src/tests.rs` |
| Are the spawned threads' 64 KiB stacks (the dialect's `Builder` minimum) and the 2 MiB foreign stack enough? The copy threads call no foreign code. | `forward.rs`, `model/BUILD.bazel` |

## Latent defects found in mote

- With a GPU of compute capability below 8 (Turing), `matrix_units` is false, and mote's `model.zig` takes the
  short-chunk `qgemm` path, which loads `kernels/cuda/qgemm.cu`. That file does not exist, so the forward fails.
  `//kernels` has no `qgemm`, and `//model` (slice 4) must not take that path on CUDA. the test box (sm_120) is not
  affected.
- `tests/quants.zig` can't run on CUDA (see the test plan, item 4).
- mote's `forward` writes an image token's rows into the streams through `scratch.h.as(f32)`, the host view of a
  buffer that has none on CUDA, so it would panic there. No image reaches it on Linux, where `vision_none.zig`
  refuses every picture. `//model` writes the rows through a pinned row and device copies (`stage_image_row`).
- mote's chunk kernels use `mma.sync.m16n8k16`, which needs sm_80, so on a card below compute capability 8 the
  whole chunk family fails, not only `qgemm`. `//model` refuses such a card at load (`Error::UnsupportedGpu`).

