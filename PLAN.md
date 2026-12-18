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
bazel test //json:json_test
bazel test //chat:chat_test --test_env=MOTE_TEST_GGUF=/path/to/pack-00001-of-0000N.gguf
bazel run //moter -- selftest /path/to/pack-00001-of-0000N.gguf $PWD/tests/fixtures/oracle.json
```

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
| `src/cuda.zig`, `src/gpu.zig` | 554 | `//cuda` | `lib.rs` | 3 |
| `src/kernels.zig` | 513 | `//kernels` | `lib.rs` | 3 |
| `src/model.zig`, `src/sample.zig` | 1,793 | `//model` | `lib.rs`, `sample.rs` | 4 |
| `src/state.zig` | 255 | `//state` | `lib.rs` | 4 |
| `src/http.zig` | 178 | `//http` | `lib.rs` | 5 |
| `src/api.zig`, `src/vision_none.zig` | 450 | `//server` | `lib.rs`, `vision.rs` | 5 |
| `src/models.zig` | 345 | `//packs` | `lib.rs` | 5 |
| `src/agent.zig`, `src/tui.zig` | 885 | `//agent` | `lib.rs`, `tui.rs` | 6 |
| `src/main.zig` | 340 | `//moter` | `main.rs`, `selftest.rs` | 2 (argument parsing, `selftest`), 6 (the rest) |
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
| `//sys` | std | The only `unsafe extern "C"` imports: `mmap`/`munmap` now; later `dlopen`/`dlsym`, `fork`/`execve`/`pipe`/`dup2`/`waitpid`/`poll`/`_exit`, `tcgetattr`/`tcsetattr`/`ioctl`. Safe wrappers only. |
| `//quants` | std | `GgmlType`, block geometry, the CPU reference dequant, the IQ tables. |
| `//gguf` | quants, sys | The mapped GGUF reader. |
| `//tokenizer` | gguf | The Qwen4 BPE tokenizer and its Unicode classes. |
| `//json` | std | Zig's std.json reader as mote used it (keys in document order, every number kept as its text), `validate`, Python's `json.dumps` (`py_dumps`, mote's `chat.pyDumps`), and `write_string` (mote's `http.jsonString`, which `//http`, `//server` and `//agent` take from here). |
| `//chat` | tokenizer, json | The Qwen4 chat renderer and the reply parser. |
| `//cuda` | sys | The CUDA driver API and NVRTC through `dlopen`, behind the surface that `gpu.zig` gives. |
| `//kernels` | cuda, quants | Kernel sources read at run time, their macro specialisation, the pipeline cache, launch shapes. |
| `//model` | gguf, quants, cuda, kernels | The Qwen4 trunk, the forward as data, CPU sampling. |
| `//state` | model | Conversation slots and the prefix cache. |
| `//http` | sys, std | Blocking HTTP/1.1 with server-sent events. |
| `//server` | http, chat, json, model, state, tokenizer | The OpenAI-compatible endpoints. |
| `//packs` | gguf, model, sys | The pack search and download. |
| `//agent` | chat, json, http, server, sys | The terminal coding agent and its TUI. |
| `//moter` | all of them | The `moter` binary: `rattle_binary` with `cc_deps = []` and `proved = False`. Now: chat, gguf, json, tokenizer. |
| `//tests/fixtures` | - | Test data, and the crates that genrules write from it. |

## Zig features with no Rattle equivalent

| Zig feature | Where | Workaround |
|---|---|---|
| `@embedFile` | `tests/quants.zig` | A genrule writes the fixtures as Rattle source at build time (`//tests/fixtures:quant_fixtures`). Nothing generated is checked in. |
| Kernel sources beside the executable | `kernels.zig` | No change: `//kernels` reads `kernels/cuda/*` and `kernels/tables/*.h` at run time, as mote does (`MOTE_KERNELS` overrides the folder). NVRTC compiles them. The CPU needs no kernel table. |
| Tables generated into `.zig` | `iq_tables.zig`, `unicode_tables.zig` | Converted line by line into `.rs` constants. |
| `std.posix.mmap` | `gguf.zig` | `sys::Mapping`, over libc `mmap` (`os::linux` has no `mmap`). |
| `dlopen`, `dlsym` | `cuda.zig` | Imports in `//sys`. A symbol becomes an `extern "C" fn` pointer by `core::mem::transmute`. If Rattle refuses that, a small C file in `cc_deps` holds the function table. |
| `fork`, `execve`, `waitpid` | `agent.zig` (bash tool), `models.zig` (curl) | Imports in `//sys`. Rattle's std can't start a process. The child runs only `dup2`, `execve` and `_exit`, with `argv` and `envp` built before the `fork`, since another thread may hold the allocator. The child resets `SIGPIPE` and the signal mask before `execve` (FFI README). |
| Signal handlers (`signal`, `sigaction`) | `agent.zig` (SIGINT), `tui.zig` (SIGWINCH) | `std::signal::Signals`, which reads signals from a descriptor. A Rattle function can't be a signal handler. `Signals::new` has to run before the first thread starts. |
| Global `var` (no `static mut`) | `tui.zig` (`cooked`), `cuda.zig` (`init_lock`, the driver table) | The value moves into a struct that its user owns, or into a `static` `OnceLock` or `Mutex`. |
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
| `poll` on sockets and pipes | http, agent | Imports in `//sys`. |
| termios | tui | Imports in `//sys`. The cooked mode lives in the TUI's own struct. |

## Where the port's behaviour differs from mote

Output bytes are meant to match mote's. These differences are on purpose:

- **`//json`:** a repeated key is found when its object closes, and not when the key comes. The document is refused
  either way. A `Value`'s text is a `String`, since the reader accepts only UTF-8; the parser's output (`Call`,
  `reasoning`, `content`) stays bytes, as in Zig.
- **`//chat`:** a message's content is collected and then tokenized, where Zig tokenized each part as it went. The
  ids are the same. After an error, the ids that `out` holds can differ, and every caller drops them. The image
  values that the renderer collects are copies.
- **`//moter`:** the usage text says "this machine" for "this Mac" and has no `tower` command. An argument that
  isn't UTF-8 aborts. mote's `os.out` silently dropped a line longer than 4,096 bytes; `moter` writes it.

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
4. **CUDA kernels (slice 3).** The GPU halves of `tests/quants.zig` on CUDA: dequant, matvec (1 to 8 rows, pairs),
   qgemm and the expert gather, against the CPU reference. Also the real-tensor test, through `MOTE_TEST_GGUF`.
5. **Model (slice 4).** `tests/model.py` and `tests/model.sh` against the mlx-serve oracle, as in mote.
6. **Server (slice 5).** `tests/api.py` and `tests/api.sh` run unchanged against the Rattle `mote serve`.

## Slices

1. **Done:** the Bazel module, `//sys` (mapping), `//quants`, `//gguf`, `//tokenizer`, the fixture crates and their
   tests. Next on a box: the first `bazel build //...` and `bazel test //quants:quants_test`.
2. **Written, not built:** `//json` and `//chat`, and `moter selftest` in a first `//moter` binary, with
   `//json:json_test` and `//chat:chat_test`. Next on a box: `bazel test //json:json_test`, then the selftest and
   `//chat:chat_test` against a pack.
3. `//cuda` and `//kernels`, with the CUDA kernel tests.
4. `//model` and `//state`.
5. `//http`, `//server`, `//packs`, and `mote serve` under `tests/api.py`.
6. `//agent` with its TUI, and the rest of `//moter` (`models`, `dump`, `weights`, `logits`, `drafts`), at the places
   that `moter/src/main.rs` marks. `serve` is a stub there that exits with 2. mote's `tower` command runs the macOS
   vision tower, so the port has none.
7. Proofs: rename the files to `.rt`, start with `//quants` and `//tokenizer`, and remove `proved = False` one
   crate at a time.

Slices 2 and 3 do not overlap and can run in parallel. Slice 4 needs 3.

## Open questions about Rattle

The code depends on these points. The first box build answers them.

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
| Does a hand-written `impl Drop` on an enum that also derives `Clone` and `Debug` work in the dialect, with `pop` moving the children out in `drop`? | `json/src/lib.rs:135` |
| Does `format!("{:e}", x)` on an `f64` give Rust's shortest digits (`1.5e0`, `1e-7`, `1e22`)? Read from `library/std/src/fmt/float.rt`, not run. | `json/src/lib.rs:727` |
| Does `str::parse::<f64>` read `1E5`, `1e+22` and `-0.0`, and give infinity (or an error) for `1e400`? Either keeps `py_dumps` right. | `json/src/lib.rs:168` |
| Does `Vec<&str>::sort` work under the dialect's loose `Ord`? | `json/src/lib.rs:275` |
| Do match guards (`Some(c) if c == b`) and range patterns on `u8` and `u32` compile? | `json/src/lib.rs:457`, `:484`, `:603`; `chat/src/lib.rs:741` |
| Do `&b".."` literals coerce to `&[u8]` in typed arrays (`[&[u8]; 12]`) and in calls (`extend_from_slice(b"..")`)? The library's own tests do the second. | `json/src/tests.rs:118`, `:212`; throughout |
| Is `std::str::from_utf8` (core's `str::from_utf8`) reachable at that path? | `json/src/lib.rs:811`, `chat/src/lib.rs:730` |
| Does the borrow checker split fields as Rust's does: `self.stopped` and `self.content` written while `text` borrows `self.held`? | `chat/src/lib.rs:468` |
| Does `&mut *self.out` reborrow a `&'a mut` field through `&mut self`, and does `if let Some(list) = &mut self.images` push through the `&mut &mut Vec`? | `chat/src/lib.rs:80`, `:183` |
| Does `concat!` give a `&str` literal in a `.rs` file? | `chat/src/lib.rs:270`, `moter/src/main.rs` `USAGE` |
| Does `std::env::args()` iterate as Rust's does? `Args::next` panics on an argument that isn't UTF-8, where Zig took any bytes. | `moter/src/main.rs:29` |
| Can `moter` write raw bytes with `std::io::stdout().write_all`, interleaved with `eprintln!`? Token text need not be UTF-8. | `moter/src/main.rs:112` |
| Does a `Renderer` that holds `&mut ids` release it after its last use (NLL), so that `same_ids(&ids, ..)` compiles? | `moter/src/selftest.rs:91` |
