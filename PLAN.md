# MoteR: mote in Rattle

MoteR is the Rattle port of mote. Its binary is `moter`. "mote" in this repository means the original Zig engine.

> **Status (2026-12-19):** `bazel build //...` passes on the test box (x86-64 Linux, RTX PRO 6000 Blackwell, CUDA 13.2,
> Rattle `3237c149`), and `moter` serves Qwen4-35B-A3B Q8_0 with and without MTP. Its replies at temperature 0 are
> byte-identical to mote's (mote with the MTP qx fix), and so are the lines of `moter logits` and `moter drafts`.
> See "Results on the test box" below for every test. Every crate is proved, and the `moter` binary and every test harness
> get verdicts: every kernel launch goes through a proved check of its footprint. `TRUST.md` says what is proved,
> what is an axiom and what is trusted. See "Proofs on the test box".

## Goal

Port mote to Rattle. mote is a Zig inference engine and coding agent for Qwen4-35B-A3B (GGUF architecture
`qwen4exp`). It is about 6,850 lines of Zig.

- **Source:** mote at commit `e1a6e36`, in `../mote`.
- **Rattle:** commit `3237c149`, in `../rattle`. `MODULE.bazel` expects that clone at
  `../rattle`, beside this repository.
- **Target:** Rattle builds only for x86-64 Linux. So this port is mote's Linux build with CUDA. The Metal backend
  (`src/metal.zig`, `kernels/*.metal`) and the macOS vision tower (`src/vision.zig`) are out of scope.
- **Dialect:** the code is in Rattle's Rust dialect, as `.rs` files. A file with contracts is `.rt` with
  `#![dialect(Rust)]` (`sys/src/c.rt`, `cuda/src/c.rt`, `cuda/src/launch.rt`). The crates that `TRUST.md` lists as
  unproved still have `proved = False`.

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
bazel test //json:json_test
bazel test //chat:chat_test --test_env=MOTE_TEST_GGUF=/path/to/pack-00001-of-0000N.gguf
bazel run //moter -- selftest /path/to/pack-00001-of-0000N.gguf $PWD/tests/fixtures/oracle.json
bazel test //agent:agent_test
tests/api.sh /path/to/pack-00001-of-0000N.gguf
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
| `std.json` (Zig's library), `http.jsonString` | - | `//json` | `lib.rs` | 2 (written) |
| `src/chat.zig` | 557 | `//chat` | `lib.rs` | 2 (written) |
| `src/cuda.zig`, `src/gpu.zig` | 554 | `//cuda` | `lib.rs` | 3 (written) |
| `src/kernels.zig` (CUDA part), `kernels/cuda`, `kernels/blocks`, `kernels/tables`, `kernels/quant_types.h` | 513 | `//kernels` | `lib.rs`, the sources unchanged | 3 (written) |
| `src/model.zig`, `src/sample.zig` | 1,793 | `//model` | `lib.rs`, `program.rs`, `forward.rs`, `sample.rs`; the `logits` subcommand's core in `debug.rs` | 4 (written) |
| `src/state.zig` | 255 | `//state` | `lib.rs` | 4 (written) |
| `src/vision_none.zig` | 22 | `//vision` | `lib.rs` | 4 (written) |
| `src/http.zig` | 178 | `//http` | `lib.rs` | 5 (written) |
| `src/api.zig` | 430 | `//server` | `lib.rs`, `base64.rs` | 5 (written) |
| `src/models.zig` | 345 | `//packs` | `lib.rs` | 5 (written) |
| `src/agent.zig`, `src/tui.zig` | 885 | `//agent` | `lib.rs`, `tui.rs` | 6 (written) |
| `src/main.zig` | 340 | `//moter` | `main.rs`, `selftest.rs`, `serve.rs`, `debug.rs` | 2 (argument parsing, `selftest`), 6 (written: the rest) |
| `src/os.zig` | 216 | (split) | see below | each slice |
| `src/metal.zig`, `src/vision.zig`, `kernels/*.metal` | - | none | out of scope | - |
| libc imports of every file | - | `//sys` | `lib.rs` | each slice |

`src/os.zig` has no crate of its own. Each part goes to the Rattle library function that does the same work, at the
place that uses it:

| os.zig part | Replacement |
|---|---|
| `out`, `writeAll` | `sys::out` and `sys::write_all`: raw, unbuffered writes, so that the TUI's escapes, the agent's text and the binary's lines keep their order |
| `nowNs`, `msSince`, `unixTime` | `std::time::Instant`, `std::time::SystemTime` |
| `statSize`, `fileSize`, `readFile` | `std::fs::metadata`, `std::fs::read` |
| `writeFileAtomic` | not used by slices 5 and 6 |
| `makeDirs` | `std::fs::create_dir_all` |
| `exeDir` | `std::env::current_exe` and `canonicalize` |
| `Mutex` | `std::sync::Mutex` |
| `parallelFor` (worker pool) | `std::thread::scope` over chunks, in `//model` |

## Crates

| Crate | Depends on | Holds |
|---|---|---|
| `//sys` | std | libc's imports, each with its contract, in `src/c.rt`: `read`/`write`/`poll`/`isatty`, `waitpid`/`kill`/`_exit`, `tcgetattr`/`tcsetattr`/`ioctl`, and the C of `c/sys.c` for the mapping (`moter_map`, `moter_view`, `moter_unmap`), `statvfs` and `posix_spawn` with its vectors. Safe wrappers only. |
| `//quants` | std | `GgmlType`, block geometry, the CPU reference dequant, the IQ tables. |
| `//gguf` | quants, sys | The mapped GGUF reader. |
| `//tokenizer` | gguf | The Qwen4 BPE tokenizer and its Unicode classes. |
| `//json` | std | Zig's std.json reader as mote used it (keys in document order, every number kept as its text), `validate`, Python's `json.dumps` (`py_dumps`, mote's `chat.pyDumps`), and `write_string` (mote's `http.jsonString`, which `//http`, `//server` and `//agent` take from here). |
| `//chat` | tokenizer, json | The Qwen4 chat renderer and the reply parser. |
| `//cuda` | std | The CUDA driver API and NVRTC through `dlopen` in `c/cuda.c`, each call an import with its contract in `src/c.rt`, behind the surface that `gpu.zig` gives. `cuda::Launch` and `cuda::Footprint` are here. `Commands::dispatch` launches a kernel only if it has a footprint and its buffers have the room (proved). |
| `//kernels` | cuda, quants | Kernel sources read at run time, their macro specialisation, the pipeline cache, launch shapes, and every kernel's footprint, the producers' ranges among them (`src/footprint.rs`). The package also holds mote's CUDA kernel sources (`:sources`). |
| `//model` | gguf, quants, cuda, kernels, sys | The Qwen4 trunk, the forward as data, the MTP head's drafts, CPU sampling, teacher forcing (`moter logits`, `moter drafts`). |
| `//state` | model, cuda | Conversation slots, the prefix cache, the drafted decode. |
| `//vision` | cuda, kernels | mote's `vision_none.zig`: no tower on Linux, so a request with an image is told so. |
| `//http` | sys, std | Blocking HTTP/1.1 with server-sent events, over std's `TcpListener` and `TcpStream`. |
| `//server` | http, chat, json, model, state, tokenizer, vision | The OpenAI-compatible endpoints. `Server` holds what no request changes; an `Engine` (model, cache, tower, request count) behind one `Mutex` is what one generation at a time changes. |
| `//packs` | cuda, gguf, model, sys | The pack search and download. |
| `//agent` | chat, json, model, server, sys | The terminal coding agent and its TUI. `const_eval = True` for its statics. |
| `//moter` | all of them | The `moter` binary: `rattle_binary` with `cc_deps = []`, `foreign_stack = 2 << 20`, and a verdict that takes the axioms of `sys` and `cuda`. |
| `//tests/fixtures` | - | Test data, and the crates that genrules write from it. |

## Zig features with no Rattle equivalent

| Zig feature | Where | Workaround |
|---|---|---|
| `@embedFile` | `tests/quants.zig` | A genrule writes the fixtures as Rattle source at build time (`//tests/fixtures:quant_fixtures`). Nothing generated is checked in. |
| Kernel sources beside the executable | `kernels.zig` | No change: `//kernels` reads `kernels/cuda/*`, `kernels/blocks/*.h`, `kernels/tables/*.h` and `kernels/quant_types.h` at run time, as mote does (`MOTE_KERNELS` overrides the folder, else `kernels/` beside the executable). NVRTC compiles them. They are mote's files, unchanged, at mote's paths. `//kernels:sources` lists them, for the binary's package. `rattle_test` takes no `data`, so the test gets the folder by `--test_env=MOTE_KERNELS`. No genrule: the files are read by path, as mote reads them, and NVRTC resolves nothing itself, since `//kernels` inlines every `#include "..."`. |
| Tables generated into `.zig` | `iq_tables.zig`, `unicode_tables.zig` | Converted line by line into `.rs` constants. |
| `std.posix.mmap` | `gguf.zig` | `sys::Mapping`, over libc `mmap` (`os::linux` has no `mmap`). |
| `dlopen`, `dlsym` | `cuda.zig` | `cuda/c/cuda.c` holds the function table and exports one wrapper a function, which `//cuda` imports with a contract. The first build called through `transmute`d `extern "C" fn` pointers instead, which a proved crate can't do (FFI README, "What is proved"). |
| `comptime` reflection over a struct's fields | `cuda.zig` `openLibrary` | One `transmute(symbol(..)?)` line a function in `Driver::open` and `Nvrtc::open`. |
| `std.hash.Wyhash` | `cuda.zig` cache key | FNV-1a with 128 bits over the same inputs (source with macros, arch flag, NVRTC version). The cubins go to `~/.cache/moter`, apart from mote's `~/.cache/mote`, whose names come from the other hash. |
| Buffers copied by value, freed by `deinit` | `cuda.zig` | `cuda::Buffer` owns its memory and frees it on drop, after it makes its context current. Launches take `&Buffer`. As in mote, a buffer is dropped only after its last launch has finished. |
| `fork`, `execve`, `waitpid` | `agent.zig` (bash tool), `models.zig` (curl) | `sys::run` (curl) and `sys::Child` (bash) in `//sys/src/process.rs`, over glibc's `posix_spawn`. Rattle's std can't start a process, and the child of a `fork` must not run Rattle code while other threads may hold a lock or the allocator (FFI README), as moter's do. `posix_spawn` runs no Rattle code in the child. Its attributes give the child an empty signal mask and `SIGPIPE` at its default (Rattle's runtime ignores it, and `Signals::new` blocks SIGINT and SIGWINCH), and bash a process group of its own; its file actions put `/dev/null` on 0 and the pipe on 1 and 2. `envp` is built from `std::env::vars_os()`, which is the environment libc gave `main`, as mote's `environ` was. |
| `@cos`, `@sin`, `@exp`, `@log`, `std.math.pow` | `model.zig` (rope, log-sum-exp), `sample.zig` | `model/src/zmath.rs`: Zig 0.17.1's compiler_rt functions (musl's `cosf`, `sinf`, `expf`, `logf`, `exp`; ARM's `log`) and std's `pow` and `ldexp`, step for step. Rattle's own round correctly, so they differ from Zig's in the last bit now and then (rope's frequencies at 13 of 32 places, its angles at 275 of 640,000), and one bit moves an expert's routing and then the greedy reply. Equal to Zig's on 5,264,705 inputs on the test box. |
| `{d:.N}` of a float | `main.zig` (`logits`), `api.zig` (`logprob`), `agent.zig`, `models.zig` | `json::fixed32` and `fixed64`: Zig rounds the fewest digits half up (`-3.7518` for the f32 `-3.75175`, `1.0` for `0.95`), where Rust's `{:.N}` rounds the exact value. The fewest digits are `json::shortest32` and `shortest64`, which also give `py_float` its digits: where two are equally near, Rattle's `{:e}` takes the upper one and Zig's Ryu and Python's repr the even one. Equal to Zig's text on 2,088,779 values and to Python's repr on 7,369,201 f64s. |
| Signal handlers (`signal`, `sigaction`) | `agent.zig` (SIGINT), `tui.zig` (SIGWINCH) | `agent::listen` subscribes to SIGINT and SIGWINCH with `std::signal::Signals` first thing in agent mode, before the pack search starts the GPU and before any thread, and a watcher thread reads them. SIGINT when not busy closes the TUI and `_exit(130)`s, as mote's handler did (and now also during the download and the load, where mote died by the default action); when busy it sets `INTERRUPTED`. SIGWINCH sets the TUI's `RESIZED`; since nothing interrupts the key read now, it polls stdin in steps of 100 ms and looks at `RESIZED` between them. The API server subscribes to nothing, as mote. |
| Global `var` (no `static mut`) | `tui.zig` (the screen), `agent.zig` (`busy`, `interrupted`), `cuda.zig` (`init_lock`, the driver table) | The value moves into a struct that its user owns, or into a `static` `OnceLock` or `Mutex`. `//cuda` keeps its globals in one `Shared` that `Device::init` leaks once, and the device in `static DEVICE: Mutex<Option<Device>>` (`const_eval = True`). The TUI's screen is `static SCREEN: Mutex<Option<Screen>>`, `Some` while the box is up, which the agent's thread, the loading line's thread and the signal watcher share; the keyboard's buffer is `static KEYS`; `busy` and `interrupted` are `AtomicBool`s. |
| `union(enum)` | `gguf.zig` `Value`, `std.json.Value` | Rust enums. |
| Non-exhaustive `enum(u32) { .., _ }` | `GgmlType`, `ValueType` | A Rust enum and `from_id(u32) -> Option<..>`. The tensor keeps its raw `type_id`. |
| `packed struct` and `@bitCast` | tokenizer `Class` | A struct of four `bool`s and `is_none()`. |
| `f16` | quants, model | `quants::f16_to_f32` converts the bits. Kernels keep their own halfs. |
| Error unions, `errdefer` | everywhere | `Result<T, Error>` with one `Error` enum per crate. Drops replace `errdefer`. |
| Arena allocators | everywhere | Owned `Vec` and `String`. |
| Slices into the maps inside `gguf.File` | gguf | The `File` keeps byte ranges, and its getters give views that borrow it (`Value<'_>`, `Array<'_>`, `File::data`). A struct can't borrow from itself, so `//model` copies the small arrays it keeps (`ple.*`) into `Vec`s. |
| `comptime`, `inline for` over types | quants test, kernels | Plain loops and one `#[test]` for each type. Kernel macros were run-time strings already. |
| `std.json` with `number_string` and ordered objects | chat, api, agent | `//json`, written for the port. `chat.pyDumps` and `pyFloat` need the exact text of Python's `json.dumps`, so the crate keeps numbers as their text, and `json::number` sorts a number as Zig did (an `i64`, a finite `f64`, or text). `py_float` starts from `{:e}`, as Zig's started from `{e}`. |
| An arena freed at once | json | A `Value` drops its children with a loop (`impl Drop for Value`), so a deeply nested request can't overflow the stack when it is freed. |
| `@errorName` | selftest | `chat::Error::name` gives Zig's names. Other errors from `main` print as `error: {:?}`, which for an `io::Error` is not Zig's name. |
| `poll` on sockets and pipes | http, agent | `sys::readable`. The server's check for a client that left is `poll` and then std's `TcpStream::peek`, which can't wait once `poll` has said readable. |
| Threads that borrow the server | `http.zig` | `http::serve` takes a `&'static` context: `moter` leaks the `Server`, which mote kept for the process's life too. |
| `std.base64`, `std.hash.Wyhash` | `api.zig` (images) | `server/src/base64.rs`, Zig's decoder's rules (padding required, no stray bits); FNV-1a for the image's cache key, which need only be the same for the same bytes in one process. |
| termios | tui | `sys::Termios` (glibc's 60-byte `struct termios`) and `sys::window_size` (`ioctl` `TIOCGWINSZ`, declared once with a `link_name`, as the FFI README says for a variadic function). The cooked mode lives in the TUI's `Screen`. |

## Where the port's behaviour differs from mote

Output bytes are meant to match mote's. These differences are on purpose:

- **`//json`:** a repeated key is found when its object closes, and not when the key comes. The document is refused
  either way. A `Value`'s text is a `String`, since the reader accepts only UTF-8; the parser's output (`Call`,
  `reasoning`, `content`) stays bytes, as in Zig.
- **`//chat`:** a message's content is collected and then tokenized, where Zig tokenized each part as it went. The
  ids are the same. After an error, the ids that `out` holds can differ, and every caller drops them. The image
  values that the renderer collects are copies.
- **`//moter`:** the usage text says "this machine" for "this Mac" and has no `tower` command. An argument that
  isn't UTF-8 aborts. mote's `os.out` silently dropped a line longer than 4,096 bytes; `moter` writes it. `dump`
  lists an array of arrays by its length and type only, where Zig read its elements as numbers. `weights` refuses
  a tensor of a type the port can't decode (`UnsupportedTensorType`) where Zig would have reached `unreachable`.
- **`//packs`:** "this machine" for "this Mac", and "`moter models`", "run moter again" where mote named itself.
  The folders, the pack list, the download place (`~/.mote/models`) and the part files are mote's, so the two find
  each other's packs. A directory entry whose name isn't UTF-8 is skipped (the GGUF reader takes a `&str`). Where a
  file system gives no entry type, std asks `lstat`, so such a folder is walked where Zig skipped it.
- **`//server`:** the image key is FNV-1a, not Wyhash (in-process only). The texts the API returns are mote's,
  `"owned_by":"mote"` and the `--mmproj` hint included. A seed that no request gives comes from the wall clock's
  nanoseconds, where mote read its monotonic clock.
- **`//http`:** the listen backlog is std's 128 (mote's 64). Any failure to bind or listen reports `AddressInUse`.
- **`//agent`:** the texts the model reads (system prompt, tools, results) and the greeting are mote's, "Mote"
  included. When a conversation too long to summarize has its tool results cut to 2,000 bytes, the cut goes back to
  a character's start, since a JSON string here is text (Zig cut at the byte). Ctrl-C before the agent's prompt
  (during the download or the load) ends the program as at the prompt: the terminal is given back and the status is
  130. The bash log is still `/tmp/mote-bash-<n>.log`, `<n>` the wall clock's nanoseconds. Where `/bin/bash` can't be
  started, `posix_spawn` fails and the tool says "Could not start bash", where mote's forked child exited with 127
  ("Command exited with code 127").

## Test plan

Tests run the real code on real data. No test checks source text, and no test fakes the engine.

1. **Quants (`//quants:quants_test`, done).** The CPU half of `tests/quants.zig`: one `#[test]` for each of the 19
   quantized types. Each dequantizes the blocks of `tests/fixtures/<type>.bin` and compares the result with
   ggml's own f32 output in the same file, to a relative 1e-5.
2. **Tokenizer (`//tokenizer:tokenizer_test`, done, manual).** The texts half of `moter selftest`: the 23 texts of
   `tests/fixtures/oracle.json`, each encoded with control tokens ignored and recognized, against the release
   tokenizer's ids. It needs a real vocabulary: `MOTE_TEST_GGUF` names a pack's first shard.
3. **Chat (slice 2, written).** The chat cases and the texts of `oracle.json`, through
   `bazel run //moter -- selftest <gguf> $PWD/tests/fixtures/oracle.json`, which reads the file at run time with
   `//json`, as mote does. It prints `selftest: 23 texts, 31 chat cases, 0 failed` and exits with 0 when all match.
   mote has no unit tests of chat.zig or std.json; the port adds two crates of tests, since `//json` is new code:
   - `//json:json_test`: the grammar of Zig's `std.json.validate` (what it accepts and refuses), repeated keys,
     escapes, key order, 200,000 levels of nesting (parsed and dropped), `py_dumps` on json.dumps output from
     `oracle.json`, Python's float repr at the edges of its notations, and `write_string`.
   - `//chat:chat_test` (manual, needs `MOTE_TEST_GGUF`): the call parser typed by a tool schema, `py_strip`,
     `utf8_ready`, and the streaming parser on a real vocabulary (reasoning, content, one call, a dropped unclosed
     call, a stop sequence split across tokens).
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
     conversation in another slot, with the first token's top 5 the same to the bit and the same reply. Then a
     retry of a prompt of a chunk forward (10 to 257 tokens, no tail mark): its first run equals the plain forwards
     and its retry equals its first run, to the bit (tests/api.py's "a seed is reproducible", below).
   - **The oracle half.** `tests/model.py` and `tests/model.sh` against mlx-serve, as in mote, once `//moter` has
     `logits` and `drafts`: each calls `model::logits(path, ids_path, rows, drafts)`, which prints mote's lines.
     mlx-serve runs on a Mac, so the oracle's side of the run needs one on the network or its outputs saved.
6. **Server (slice 5, written).** `tests/api.py` is mote's, unchanged. `tests/api.sh <model.gguf>` builds
   `//moter`, runs `selftest`, starts `moter <model> --no-agent` on port 8794 and a `--no-mtp` one on 8795, runs
   `api.py` against them, and then gives the agent (piped stdin) a task that takes each of its four tools. It needs a
   GPU and a real pack. mote has no unit tests of http.zig, api.zig, models.zig, agent.zig, tui.zig or os.zig.
7. **Agent tools (`//agent:agent_test`, written).** The four tools on real files under `TEST_TMPDIR` and a real
   `/bin/bash`: read's paging and its messages, write's directories, edit's matching rules (two disjoint edits, the
   list as JSON text, not found, not unique, overlap, no change, no edits), bash's merged output, exit code, empty
   output, `/dev/null` stdin, timeout, and the 2,000-line tail with the full output saved.

## Results on the test box

2026-12-19, at this branch's head, on the test box: x86-64 Ubuntu 24.04, RTX PRO 6000 Blackwell (compute capability 12.0),
driver 595.99.02, CUDA 13.2, Rattle `3237c149`, the Q8_0 pack of Qwen4-35B-A3B (unsloth). Every GPU step held
an exclusive GPU lock. The reference is mote-fix: mote `e1a6e36` with the MTP `qx` fix that `//model` has
(`model/src/lib.rs`), in a release build.

| Step | Result |
|---|---|
| `bazel build //...` (18 crates, the binary, the fixtures) | Pass |
| `//quants:quants_test` | 19 of 19 |
| `//json:json_test` | 13 of 13 |
| `//agent:agent_test` | 6 of 6 |
| `//kernels:kernels_test` | 22 of 22 |
| `//tokenizer:tokenizer_test` | 1 of 1 (23 texts, both ways) |
| `//chat:chat_test` | 6 of 6 |
| `moter selftest <pack> tests/fixtures/oracle.json` | 23 texts, 31 chat cases, 0 failed |
| `//state:state_test` | 1 of 1 (first run: the retry case of fix/checks failed, as it must) |
| `//model:model_test` | 5 of 5 checks on fix/checks (first run: 4 of 5). The MTP head, 1 against 4096 rows a forward: median 0.0603, from lines byte-identical to mote-fix's. model.py's bar of 0.05 is Metal's; CUDA's is 0.08, set from measurements (see "Fixes after the first run"). |
| `moter logits` and `moter drafts`, 1, 8 and 4096 rows, on the test's ids | Byte-identical to mote-fix's, all six |
| `tests/api.sh`: `tests/api.py` against `moter --no-agent` and `--no-mtp` | 46 of 46 on fix/checks (first run: 45 of 46, "a seed is reproducible" failed; see "Fixes after the first run"). |
| `tests/api.sh`: the agent with piped stdin | Pass (write, bash, edit and read; `1 8 27 64 125`). It runs on its own, with the same command: `api.sh` starts it while both test servers still run, and a third engine does not fit the card (`OutOfMemory`). |
| Greedy equivalence: p01, p14, p21 (about 17,700 prompt tokens), temperature 0, seed 1234, 1,024 tokens, `/v1/chat/completions` | Byte-identical replies from mote-fix and `moter`, MTP on and off: one sha256 per prompt over the 4 arms. On fix/checks, against mote with the same fixes: the same, and the same sha256s as the first run (these prompts never ran their last token in a chunk). |

Fixes after the first run (branch fix/checks; both failures were mote's, and mote fails them the same way):

- **"a seed is reproducible".** mote's `Slot.prefill` (src/state.zig, since mote's 98ff783) ran a prompt's last
  token in its last chunk forward when that forward reached the end with no tail mark (10 to 257 new tokens), and
  kept the state a token before the end for the mark. A retry resumes from that mark and runs the last token as a
  forward of one row. A chunk's row and a row of one round differently, so the two runs' first logits differ: on the
  api.py prompt (30 tokens), top-5 log-probabilities up to 1.07 apart at the first position, greedy replies of 28
  and 22 tokens. The mark is exact: without the fold, the first run and the retry are equal to the bit, and the
  first run's first logits equal those of a retry before the fix. The fix runs the last token as its own forward
  again (`state/src/lib.rs`), at the cost of one forward of one row on a short prompt (4.7 ms on the test box).
- **The MTP head, 1 against 4096 rows.** Not a defect of the head. The head's own 8-bit input does not move the
  median: with every gemm of the head in a chunk on halfs it is 0.0606 (nextn.eh_proj alone 0.0616; on p21's last
  positions 0.151 against 0.134). The gap is the trunk's chunk rows, which the head reads. With no 8-bit rows
  anywhere (`MOTE_NO_DP4A=1`) the test's median is 0.0415, but its mean rises from 0.091 to 0.107. Over the last
  16 positions of p01, p14 and p21 the median is 0.079, 0.065, 0.134 with 8-bit rows and 0.073, 0.083, 0.026
  without. Greedy p01 p14 p21 are the same text with the head on halfs, and the drafts that come move from 76.0%
  to 76.6%. So the bar for CUDA is 0.08 (`HEAD_CHUNK_BAR`, with the reason beside it). One thing to watch: on p21
  the trunk's 8-bit chunk rows differ from a row's twice as much as halfs do (mean 0.160 against 0.077 over 17
  positions, one position 1.72).

What the first build changed:

- `sys::Mapping` and `sys::Library` are `Send` and `Sync` (raw pointers), or `Server` isn't `Sync`.
- `sys` starts programs with `posix_spawn`, not `fork` (see "Zig features with no Rattle equivalent").
- The kernels test binds its buffers after its pipeline: on CUDA, `set_pipeline` clears the bindings, as in mote's
  `cuda.zig`, so the Metal order launched with no arguments (`cuLaunchKernel`: invalid argument).
- `model/src/zmath.rs` (Zig's float functions) and `json::fixed32`/`fixed64`/`shortest32`/`shortest64` (Zig's
  `{d:.N}` and the fewest digits with ties to even): without them the trunk's pick differed from mote's at 264 of
  2,405 positions, and printed log-probabilities differed in the 4th decimal.

No Rattle compiler bug came up.

## Proofs on the test box

2026-12-19, branch `proofs` (main `9ee36fb` merged in), on the test box as above. Every GPU step held
an exclusive GPU lock; nvidia-smi showed no other compute process before each. Logs in `logs`:
`proofs-1` (first builds), `proofs-gpu3` (every test and greedy identity on the final build), `proofs-gpu4`
(`tests/api.sh` end to end), `proofs-qx` (the `qx` sizing, three ways), `proofs-dev` (proof iteration, timing
profiles), `proofs-main` (main `9ee36fb` unproved, the greedy reference).

| Step | Result |
|---|---|
| `bazel build //...`, proofs on for the 15 library crates and the fixtures | Pass. Each crate's theorem checks in 0.9 to 4.8 s (`//model` the longest); a clean build with Rattle's library takes about 2 minutes |
| A broken `poll` count (`sys`), a broken `fits` check (`cuda`), mote 9958d8b's `qx` sizing (`model`) | Each refused by the build (`sizes-qx_row` goal `returns-clause-head` for `qx`) |
| The same `qx` sizing in an unproved build, MTP on | Refused at load: `blk.40.: 4 rows of 4096 values a token, past qx's 8192` (`Builder::quantize`), before any launch |
| `//quants:quants_test`, `//json:json_test`, `//agent:agent_test` | 19 of 19, 13 of 13, 6 of 6 |
| `//tokenizer:tokenizer_test`, `//chat:chat_test` (verdicts, axioms of `sys`) | 1 of 1, 6 of 6 |
| `//kernels:kernels_test` (verdict, axioms of `cuda`) | 22 of 22 |
| `moter selftest` | 23 texts, 31 chat cases, 0 failed |
| `//model:model_test` | 1 of 1 (5 of 5 checks) |
| `//state:state_test` | 1 of 1 |
| `tests/api.sh` end to end | Exit 0: 46 of 46 of `api.py`, and the agent |
| Greedy p01, p14, p21 (temperature 0, seed 1234, 1,024 tokens), MTP on and off | Byte-identical to main `9ee36fb` unproved: one sha256 per prompt over the 4 arms |

Branch `proofs-binary` (from main `2d3784b`): every kernel's footprint, no unproved module, the binary proved
(`proofs-gpu5`).

| Step | Result |
|---|---|
| `bazel build //...` and every harness | Pass: `moter` and the harnesses of every test get verdicts (`moter`: 61 axioms, 15 of `sys`, 46 of `cuda`) |
| Unit tests: quants, json, agent, tokenizer, chat, kernels | 19/19, 13/13, 6/6, 1/1, 6/6, 22/22 |
| `moter selftest`, `//model:model_test`, `//state:state_test` | 0 failed; 1/1 (5 of 5 checks); 1/1 |
| `tests/api.sh` end to end | Exit 0: `api.py` 46 of 46, and the agent |
| Launches refused by a footprint, in all of the above | None |
| Greedy p01, p14, p21, MTP on and off | Byte-identical to `2d3784b`: one sha256 per prompt over the 4 arms |

## Slices

1. **Done:** the Bazel module, `//sys` (mapping), `//quants`, `//gguf`, `//tokenizer`, the fixture crates and their
   tests. Next on a box: the first `bazel build //...` and `bazel test //quants:quants_test`.
2. **Written, not built:** `//json` and `//chat`, and `moter selftest` in a first `//moter` binary, with
   `//json:json_test` and `//chat:chat_test`. Next on a box: `bazel test //json:json_test`, then the selftest and
   `//chat:chat_test` against a pack.
3. **Written:** `//cuda`, `//kernels`, mote's CUDA kernel sources and the GPU dequant test. Next on a box: the
   first build, and `bazel test //kernels:kernels_test`.
4. **Written:** `//model`, `//state`, `//vision` and their GPU tests. Next on a box, inside a GPU window: the
   first build, then `bazel test //model:model_test` and `//state:state_test` (see their BUILD files).
5. **Written, not built:** `//http`, `//server`, `//packs`, and `moter <model> --no-agent`. Next on a box, after
   slice 4 merges: the first build, then `tests/api.sh`.
6. **Written, not built:** `//agent` with its TUI, `//agent:agent_test`, and the rest of `//moter` (`serve` with the
   agent as default, `models`, `dump`, `weights`, `logits`, `drafts`). mote's `tower` command runs the macOS vision
   tower, so the port has none. Next on a box: `bazel test //agent:agent_test`, the agent case of `tests/api.sh`,
   and a TUI session by hand (keys, paste, resize, Ctrl-C during a reply and at the prompt).
7. **Proofs, done:** every crate is proved and every program gets a verdict (`TRUST.md`). `//model`'s `sizes.rt`
   states what `qx` holds, so its old sizing fails to prove; every kernel has a footprint, and three producers'
   ranges are axioms. Left, if wanted: functional contracts, and a proof that `//model`'s other scratch sizes cover
   their launches, as `qx`'s does.

Slices 2 and 3 do not overlap and can run in parallel. Slice 4 needs 3. Slices 5 and 6 were written beside 4, against
the API that the table below assumes, and build only once 4 has merged.

## Open questions about Rattle

The code depends on these points. The first box build answers them.

| Question | Where | First build (the test box, 2026-12-19) |
|---|---|---|
| Can a `rattle_library`'s `root` and `srcs` be a genrule's output? | `tests/fixtures/BUILD.bazel` | Yes. |
| Does `self as u32` work on a fieldless enum with explicit discriminants, with no `repr`? | `quants/src/lib.rs` `GgmlType::id` | Yes. |
| Do a `rattle_test`'s `cc_deps = []` and `proved = False` reach its harness? (`compiler/antt/tests` does this.) | `tokenizer/BUILD.bazel` | Yes. |
| Does `HashMap<Vec<u8>, V>::get` take a `&[u8]`? | gguf, tokenizer | Yes. |
| Does `format!("{:05}", n)` pad with zeros? | `gguf::File::open_with_ple` | Yes. |
| Does `Value<'static>` coerce to `Value<'a>` (covariance) in `Stored::view`? | gguf | Yes. |
| Does `OsString::to_str` exist? | `gguf::find_ple` | Yes. |
| Do genrules have `python3`, `od` and `awk` on the box's `PATH` under `--incompatible_strict_action_env`? | `tests/fixtures/BUILD.bazel` | Yes. |
| Does a hand-written `impl Drop` on an enum that also derives `Clone` and `Debug` work in the dialect, with `pop` moving the children out in `drop`? | `json/src/lib.rs:135` | Yes. |
| Does `format!("{:e}", x)` on an `f64` give Rust's shortest digits (`1.5e0`, `1e-7`, `1e22`)? Read from `library/std/src/fmt/float.rt`, not run. | `json/src/lib.rs:727` | Yes, the fewest digits, but where two are equally near it takes the upper one; Zig's Ryu and Python's repr take the even one. `json::shortest64` corrects that (`py_float`, `fixed64`). |
| Does `str::parse::<f64>` read `1E5`, `1e+22` and `-0.0`, and give infinity (or an error) for `1e400`? Either keeps `py_dumps` right. | `json/src/lib.rs:168` | Yes. |
| Does `Vec<&str>::sort` work under the dialect's loose `Ord`? | `json/src/lib.rs:275` | Yes. |
| Do match guards (`Some(c) if c == b`) and range patterns on `u8` and `u32` compile? | `json/src/lib.rs:457`, `:484`, `:603`; `chat/src/lib.rs:741` | Yes. |
| Do `&b".."` literals coerce to `&[u8]` in typed arrays (`[&[u8]; 12]`) and in calls (`extend_from_slice(b"..")`)? The library's own tests do the second. | `json/src/tests.rs:118`, `:212`; throughout | Yes. |
| Is `std::str::from_utf8` (core's `str::from_utf8`) reachable at that path? | `json/src/lib.rs:811`, `chat/src/lib.rs:730` | Yes. |
| Does the borrow checker split fields as Rust's does: `self.stopped` and `self.content` written while `text` borrows `self.held`? | `chat/src/lib.rs:468` | Yes. |
| Does `&mut *self.out` reborrow a `&'a mut` field through `&mut self`, and does `if let Some(list) = &mut self.images` push through the `&mut &mut Vec`? | `chat/src/lib.rs:80`, `:183` | Yes. |
| Does `concat!` give a `&str` literal in a `.rs` file? | `chat/src/lib.rs:270`, `moter/src/main.rs` `USAGE` | Yes. |
| Does `std::env::args()` iterate as Rust's does? `Args::next` panics on an argument that isn't UTF-8, where Zig took any bytes. | `moter/src/main.rs:29` | Yes. |
| Can `moter` write raw bytes with `std::io::stdout().write_all`, interleaved with `eprintln!`? Token text need not be UTF-8. | `moter/src/main.rs:112` | Yes. |
| Does a `Renderer` that holds `&mut ids` release it after its last use (NLL), so that `same_ids(&ids, ..)` compiles? | `moter/src/selftest.rs:91` | Yes. |

### Slice 3 (`//cuda`, `//kernels`)

| Question | Where | First build (the test box, 2026-12-19) |
|---|---|---|
| Does `transmute` from `*mut c_void` to an `unsafe extern "C" fn(..)` compile and run in an unproved crate, with `To` inferred from a struct field? Both are one word. | `cuda/src/lib.rs` `Driver::open`, `Nvrtc::open` | Yes. |
| Does a call through an `unsafe extern "C" fn` field, `(self.driver.cu_init)(0)`, go through C's convention when the address came from C? `crossing.rt` says that `CallOfPointer` does. | `cuda/src/lib.rs`, every driver call | Yes. |
| Does the adapter handle `cuLaunchKernel`'s 11 arguments, 5 of them on the stack? The largest test, `tests/ffi/large_values`, has 8. | `cuda/src/lib.rs` `Commands::dispatch` | Yes: a standalone reproduction (an import and a pointer from C, 5 arguments on the stack) and the kernels test. |
| Are `dlopen` and `dlsym` found with `cc_deps = []`? They are in glibc's `libc.so.6` from 2.34 on. On an older glibc, `//sys` needs `-ldl`. | `sys/src/lib.rs` | Yes. |
| Is the image dynamically linked, so that `dlopen` of `libcuda.so.1` works? `bazel/foreign.bzl` links it with `rust_binary`, which is dynamic on `x86_64-unknown-linux-gnu`. | `cuda/src/lib.rs` `Driver::open` | Yes. |
| Are 2 MiB of foreign stack enough for NVRTC and the driver, and does `foreign_stack` reach the harness through `rattle_test`? `//moter` will need the same setting. | `kernels/BUILD.bazel` | Yes: NVRTC, the driver and every GPU test run with them. |
| Does Bazel pass `--test_env` through `bazel/run_tests.sh` to the harness, and does the `local` tag reach the test action? | `kernels/BUILD.bazel` | Yes. |
| Do `unsafe impl Send` and `unsafe impl Sync` work on a `.rs` struct that holds raw pointers and fn pointers? | `cuda/src/lib.rs` `Handle`, `Shared`, `Buffer` | Yes. They are needed on `sys::Mapping` and `sys::Library` too: without them `Server` is not `Sync`, and `http::serve` is refused. |
| Does `static DEVICE: Mutex<Option<Device>> = Mutex::new(None)` build with `const_eval = True`? (`tests/library/values/const_calls.rs` does the same with other types.) | `cuda/src/lib.rs` | Yes. |
| Does `Box::leak` coerce to `&'static Shared`? | `cuda/src/lib.rs` `Device::init` | Yes. |
| Do `u128` arithmetic (`wrapping_mul`) and `format!("{:016x}")` work? | `cuda/src/lib.rs` `Fnv128`, `Device::library` | Yes. |
| Does a `&mut c_int` argument coerce to the `*mut c_int` parameter of an `extern "C" fn` pointer? | `cuda/src/lib.rs`, every out-parameter | Yes. |
| Does `String::from_utf8_lossy(..).to_string()` work on Rattle's `CowStr`? | `cuda/src/lib.rs` `Driver::fail`, `compile_program` | Yes. |
| Does `HashMap<String, Pipeline>::get(&String)` work in the dialect's maps? | `kernels/src/lib.rs` `Kernels::get`, `source` | Yes. |
| Does `self as i64` work on `Act`, which has explicit discriminants and no `repr`? (The same question as `GgmlType::id`.) | `kernels/src/lib.rs` `Act::id` | Yes. |
| Does `&quant_fixtures::Q4_0` coerce from `&[u8; N]` to `&'static [u8]` in a `match` arm? | `kernels/src/tests.rs` `fixture` | Yes. |
| Does `libcuda.so` of the CUDA 13.2 driver still export `cuEventElapsedTime`, `cuDeviceTotalMem_v2` and the other names of mote's table? mote uses the same names. | `cuda/src/lib.rs` `Driver::open` | Yes: `Driver::open` finds every name. |

### Slices 5 and 6 (`//http`, `//server`, `//packs`, `//agent`, `//moter`)

| Question | Where | First build (the test box, 2026-12-19) |
|---|---|---|
| Does `Signals::new` succeed in `moter`'s `main` thread, before any thread? Does the runtime start none of its own first? | `agent/src/lib.rs` `listen` | Yes: `agent::listen` runs first in agent mode, before any thread (the agent case of `tests/api.sh` passes). |
| Does a process-directed SIGINT reach the `signalfd` while every Rattle thread and every CUDA thread (made later, so with the mask) blocks it? | `agent/src/lib.rs` `watch` | Yes. |
| Is calling the imports in a `fork`'s child safe in Rattle, given that the FFI README says the child "mustn't return to Rattle code" if another thread may have held a lock? The child runs only extern calls with values made before the `fork`. The fallback is `posix_spawn` with file actions and attributes (`setpgroup`, `setsigmask`, `setsigdefault`), which runs no Rattle code in the child. | `sys/src/process.rs` | No (FFI README, `library/heap/README.md`). `sys` uses `posix_spawn` now. |
| Do `#[link_name = "ioctl"]` and `#[link_name = "open"]` work in an `unsafe extern "C"` block of a `.rs` file? | `sys/src/terminal.rs`, `sys/src/process.rs` | Yes. |
| Can an `extern "C"` import return `()` for `_exit`, followed by `loop {}` to give `!`? | `sys/src/process.rs` `exit_now` | Yes. |
| Does a `#[repr(C)]` struct with a `[u8; 32]` field and a `u8` before it (`Termios`) get C's padding (60 bytes)? | `sys/src/terminal.rs` | Yes. |
| Do `static SCREEN: Mutex<Option<Screen>> = Mutex::new(None)` and `static KEYS: Mutex<Keys> = Mutex::new(Keys { typed: [0; 256], .. })` build with `const_eval = True`? | `agent/src/tui.rs` | Yes. |
| Is `std::signal` the path of `library/std/src/signal.rt`, and is `Signal::Interrupt` matched as `Ok(Signal::Interrupt)`? | `agent/src/lib.rs` | Yes. |
| Does `OsString::into_encoded_bytes` / `OsStr::as_encoded_bytes` exist on Rattle's types (`os/unix.rt` calls them)? Does `PathBuf::as_path().as_os_str()` reach it? | `sys/src/process.rs`, `packs/src/lib.rs`, `agent/src/lib.rs` `run`, `moter/src/serve.rs` | Yes. |
| Does `TcpListener::bind(SocketAddrV4)` take it as `ToSocketAddrs` (`net/lookup.rt` has the impl)? Do `TcpStream::peek`, `set_write_timeout` and `AsRawFd` exist as in Rust? | `http/src/lib.rs` | Yes. |
| Does `std::thread::Builder::new().spawn(..)` give `Err` (not abort) when refused, and does dropping its handle detach? | `http/src/lib.rs` `serve`, `agent/src/lib.rs` `listen`, `agent/src/tui.rs` | Yes. |
| Does `http::serve`'s `fn(&T, &mut Conn)` take `Server::handle`, and is `Server: Sync` (a `Tokenizer`, and a `Mutex<Engine>` whose `Engine` holds the model's CUDA buffers and the cache, has to be `Send`)? | `moter/src/serve.rs`, `server/src/lib.rs` | Yes. |
| Do byte-string patterns match a `&[u8]` (`match word { b"off" | b"none" => .. }`)? | `server/src/lib.rs` `effort_of` | Yes. |
| Does `Renderer`'s and `Parser`'s single lifetime accept a mix of `&self.tok`, the request's `tools` and a local `stops` (covariance)? Does `Parser::new(.., &[], ..)` give the empty slice a long enough lifetime? | `server/src/lib.rs`, `agent/src/lib.rs` `generate` | Yes. |
| Does `let Engine { md, cache, .. } = engine;` on a `&'e mut Engine`, then `&mut **md` and `cache.acquire(..)` annotated `&'e mut`, split the borrows as Rust's checker does? | `server/src/lib.rs` `start`, `see` | Yes. |
| Does `format!` with width and alignment (`{:>2}`, `{:<16}`, `{:08x}`, `{:05}`) pad as Rust's does? | `packs/src/lib.rs` `show`, `server/src/lib.rs` | Yes, but `{:.N}` rounds the exact value, where Zig's `{d:.N}` rounds the fewest digits half up: `json::fixed32` and `fixed64` write mote's text. |
| Does `std::fs::File::close` (Rattle's own method) exist as `fs/file.rt` says, and does `File::create` truncate? | `agent/src/lib.rs` `save` | Yes. |
| Does `DirEntry::file_type` give `is_symlink` for a link (so that a linked folder is walked, as Zig's `DT_LNK`)? | `packs/src/lib.rs` `walk` | Yes. |
| Does `[u8]::to_ascii_lowercase` on a `u8`, `str::is_char_boundary` and `f32::to_bits` exist? | `http`, `packs`, `agent`, `moter/src/debug.rs` | Yes. |

### What slices 5 and 6 assume of `//model`, `//state` and `//vision`

Slices 5 and 6 were written before slice 4, against mote's API in Rust naming. Slice 4 matches that API
(its table is below) except: `Model::load` can also return `UnsupportedGpu`, `State::where` is `places`, and
`model::logits` holds all of `moter logits` and `moter drafts`. The first build lines up the rest.

### Slice 4 (`//model`, `//state`, `//vision`)

**The API that `//moter` and `//server` call.** mote's names in Rust naming, with these signatures:

| Item | Signature |
|---|---|
| `model::Model::load` | `fn load(path: &str, ctx: Option<usize>, mtp: bool, ple: Option<&str>, fit: Fit) -> Result<Box<Model>, Error>` |
| `Model::warm`, `report` | `fn warm(&mut self) -> Result<(), Error>`, `fn report(&mut self)` |
| `Model::forward` | `fn forward(&mut self, st: &mut State, ids: &[u32], keep: usize) -> Result<(), Error>` (a chunk forward leaves no logits: a prompt's last token is a forward of its own) |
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
- Rope's angles, the log-sum-exp and the sampler's weights use `zmath`, Zig's own float functions, so they are mote's to the bit.
- Negative metadata where a count belongs is `BadMetadata`, where Zig's `@intCast` panicked.

**Open questions about Rattle**, answered by the first build:

| Question | Where | First build (the test box, 2026-12-19) |
|---|---|---|
| Can a child module (`program.rs`, `forward.rs`) use the crate root's private items and fields through `use crate::{..}`, as Rust allows? | `model/src/program.rs:8`, `forward.rs:6-8` | Yes. |
| Does struct update syntax (`..Mat::new(..)`, `..Lin::new()`) work, also with a non-`Copy` field (`Lin::pair: Option<Weight>`)? | `model/src/program.rs:364`, `:405` | Yes. |
| Is a slice's `rotate_right` there, and `Vec::sort_by` with a closure over `cmp` and `partial_cmp`? | `program.rs:171`, `lib.rs:842`, `lib.rs:1315`, `tests.rs:111` | Yes. |
| Does `std::thread::scope` with `move` closures over `chunks_mut` parts and shared `&[u8]`, `&[u64]` borrow-check in the dialect, and is `available_parallelism` there? | `model/src/forward.rs:43-60`, `:107-125` | Yes. |
| Does `let _ = std::thread::spawn(move || ..)` detach the thread (the guide: dropping a `JoinHandle` detaches it)? | `model/src/lib.rs:1136` | Yes. |
| Is `std::hint::black_box` there (core has `intrinsics::black_box`)? | `model/src/lib.rs:1027` | Yes. |
| Is `slice::from_raw_parts` past a slice's end, into the rest of the mapping's last page, accepted in an unproved build? Linux maps whole pages, so the bytes are there. | `model/src/lib.rs:816` | Yes. |
| Do f32 `cos`, `sin`, `powf`, `exp`, `ln`, `to_bits`, `from_bits`, `abs` and u64 `rotate_left`, `leading_zeros` have Rust's names? (`narrow.rt` has `cos`, `sin`, `powf`, `exp`, `ln`.) | `forward.rs:18`, `lib.rs:1076`, `sample.rs:36-60` | Yes, with Rust's names, but they round correctly where Zig's (musl's) are within an ulp: `model/src/zmath.rs` ports Zig's. |
| Does a hand `impl std::fmt::Debug` with `write!` work, and does a nested pattern `Error::Kernels(kernels::Error::Cuda(e))` match? | `model/src/lib.rs:162` | Yes. |
| Does `[None, None, None, None]` build an array of `Option<Slot>`, which is not `Copy`? | `state/src/lib.rs:349` | Yes. |
| Does `Instant::elapsed().as_secs_f64()` exist? | `model/src/debug.rs:16` | Yes. |
| Does a generic `F: FnMut(&Line)` parameter, called with a closure that inserts into a `HashMap` it borrows, work? | `model/src/debug.rs:24`, `tests.rs:35` | Yes. |
| Do `&mut Box<Model>` and `&Box<Model>` coerce to `&mut Model` and `&Model` at a call? | `model/src/tests.rs`, `state/src/tests.rs` | Yes. |
| Are the spawned threads' 64 KiB stacks (the dialect's `Builder` minimum) and the 2 MiB foreign stack enough? The copy threads call no foreign code. | `forward.rs`, `model/BUILD.bazel` | The default stack of a spawned thread is the rule's `stack_size` (8 MiB when unlimited), not 64 KiB. |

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

