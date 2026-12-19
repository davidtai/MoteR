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
| `src/model.zig`, `src/sample.zig` | 1,793 | `//model` | `lib.rs`, `sample.rs` | 4 |
| `src/state.zig` | 255 | `//state` | `lib.rs` | 4 |
| `src/http.zig` | 178 | `//http` | `lib.rs` | 5 (written) |
| `src/api.zig` | 430 | `//server` | `lib.rs`, `base64.rs` | 5 (written) |
| `src/vision_none.zig` | 20 | `//vision` | (slice 4's) | 4 |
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
| `//sys` | std | The only `unsafe extern "C"` imports: `mmap`/`munmap`, `dlopen`/`dlsym` (`sys::Library`); later `fork`/`execve`/`pipe`/`dup2`/`waitpid`/`poll`/`_exit`, `tcgetattr`/`tcsetattr`/`ioctl`. Safe wrappers only. |
| `//quants` | std | `GgmlType`, block geometry, the CPU reference dequant, the IQ tables. |
| `//gguf` | quants, sys | The mapped GGUF reader. |
| `//tokenizer` | gguf | The Qwen4 BPE tokenizer and its Unicode classes. |
| `//json` | std | Zig's std.json reader as mote used it (keys in document order, every number kept as its text), `validate`, Python's `json.dumps` (`py_dumps`, mote's `chat.pyDumps`), and `write_string` (mote's `http.jsonString`, which `//http`, `//server` and `//agent` take from here). |
| `//chat` | tokenizer, json | The Qwen4 chat renderer and the reply parser. |
| `//cuda` | sys | The CUDA driver API and NVRTC through `dlopen`, behind the surface that `gpu.zig` gives. `cuda::Launch` is here, so that `Commands::launch` can take it. |
| `//kernels` | cuda, quants | Kernel sources read at run time, their macro specialisation, the pipeline cache, launch shapes. The package also holds mote's CUDA kernel sources (`:sources`). |
| `//model` | gguf, quants, cuda, kernels | The Qwen4 trunk, the forward as data, CPU sampling. |
| `//state` | model | Conversation slots and the prefix cache. |
| `//http` | sys, std | Blocking HTTP/1.1 with server-sent events, over std's `TcpListener` and `TcpStream`. |
| `//server` | http, chat, json, model, state, tokenizer, vision | The OpenAI-compatible endpoints. `Server` holds what no request changes; an `Engine` (model, cache, tower, request count) behind one `Mutex` is what one generation at a time changes. |
| `//packs` | cuda, gguf, model, sys | The pack search and download. |
| `//agent` | chat, json, model, server, sys | The terminal coding agent and its TUI. `const_eval = True` for its statics. |
| `//moter` | all of them | The `moter` binary: `rattle_binary` with `cc_deps = []`, `foreign_stack = 2 << 20` and `proved = False`. |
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
| `fork`, `execve`, `waitpid` | `agent.zig` (bash tool), `models.zig` (curl) | `sys::run` (curl) and `sys::Child` (bash) in `//sys/src/process.rs`. Rattle's std can't start a process. The child calls only the imports (`setpgid`, `open`, `dup2`, `close`, `sigprocmask`, `signal`, `execve`, `_exit`), with every C string and pointer array built before the `fork`, since another thread may hold the allocator. It resets `SIGPIPE` and the signal mask before `execve` (FFI README). `envp` is built from `std::env::vars_os()`, which is the environment libc gave `main`, as mote's `environ` was. |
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
  130. The bash log is still `/tmp/mote-bash-<n>.log`, `<n>` the wall clock's nanoseconds.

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
5. **Model (slice 4).** `tests/model.py` and `tests/model.sh` against the mlx-serve oracle, as in mote.
6. **Server (slice 5, written).** `tests/api.py` is mote's, unchanged. `tests/api.sh <model.gguf>` builds
   `//moter`, runs `selftest`, starts `moter <model> --no-agent` on port 8794 and a `--no-mtp` one on 8795, runs
   `api.py` against them, and then gives the agent (piped stdin) a task that takes each of its four tools. It needs a
   GPU and a real pack. mote has no unit tests of http.zig, api.zig, models.zig, agent.zig, tui.zig or os.zig.
7. **Agent tools (`//agent:agent_test`, written).** The four tools on real files under `TEST_TMPDIR` and a real
   `/bin/bash`: read's paging and its messages, write's directories, edit's matching rules (two disjoint edits, the
   list as JSON text, not found, not unique, overlap, no change, no edits), bash's merged output, exit code, empty
   output, `/dev/null` stdin, timeout, and the 2,000-line tail with the full output saved.

## Slices

1. **Done:** the Bazel module, `//sys` (mapping), `//quants`, `//gguf`, `//tokenizer`, the fixture crates and their
   tests. Next on a box: the first `bazel build //...` and `bazel test //quants:quants_test`.
2. **Written, not built:** `//json` and `//chat`, and `moter selftest` in a first `//moter` binary, with
   `//json:json_test` and `//chat:chat_test`. Next on a box: `bazel test //json:json_test`, then the selftest and
   `//chat:chat_test` against a pack.
3. **Written:** `//cuda`, `//kernels`, mote's CUDA kernel sources and the GPU dequant test. Next on a box: the
   first build, and `bazel test //kernels:kernels_test`.
4. `//model` and `//state`.
5. **Written, not built:** `//http`, `//server`, `//packs`, and `moter <model> --no-agent`. Next on a box, after
   slice 4 merges: the first build, then `tests/api.sh`.
6. **Written, not built:** `//agent` with its TUI, `//agent:agent_test`, and the rest of `//moter` (`serve` with the
   agent as default, `models`, `dump`, `weights`, `logits`, `drafts`). mote's `tower` command runs the macOS vision
   tower, so the port has none. Next on a box: `bazel test //agent:agent_test`, the agent case of `tests/api.sh`,
   and a TUI session by hand (keys, paste, resize, Ctrl-C during a reply and at the prompt).
7. Proofs: rename the files to `.rt`, start with `//quants` and `//tokenizer`, and remove `proved = False` one
   crate at a time.

Slices 2 and 3 do not overlap and can run in parallel. Slice 4 needs 3. Slices 5 and 6 were written beside 4, against
the API that the table below assumes, and build only once 4 has merged.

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

### Slices 5 and 6 (`//http`, `//server`, `//packs`, `//agent`, `//moter`)

| Question | Where |
|---|---|
| Does `Signals::new` succeed in `moter`'s `main` thread, before any thread? Does the runtime start none of its own first? | `agent/src/lib.rs` `listen` |
| Does a process-directed SIGINT reach the `signalfd` while every Rattle thread and every CUDA thread (made later, so with the mask) blocks it? | `agent/src/lib.rs` `watch` |
| Is calling the imports in a `fork`'s child safe in Rattle, given that the FFI README says the child "mustn't return to Rattle code" if another thread may have held a lock? The child runs only extern calls with values made before the `fork`. The fallback is `posix_spawn` with file actions and attributes (`setpgroup`, `setsigmask`, `setsigdefault`), which runs no Rattle code in the child. | `sys/src/process.rs` |
| Do `#[link_name = "ioctl"]` and `#[link_name = "open"]` work in an `unsafe extern "C"` block of a `.rs` file? | `sys/src/terminal.rs`, `sys/src/process.rs` |
| Can an `extern "C"` import return `()` for `_exit`, followed by `loop {}` to give `!`? | `sys/src/process.rs` `exit_now` |
| Does a `#[repr(C)]` struct with a `[u8; 32]` field and a `u8` before it (`Termios`) get C's padding (60 bytes)? | `sys/src/terminal.rs` |
| Do `static SCREEN: Mutex<Option<Screen>> = Mutex::new(None)` and `static KEYS: Mutex<Keys> = Mutex::new(Keys { typed: [0; 256], .. })` build with `const_eval = True`? | `agent/src/tui.rs` |
| Is `std::signal` the path of `library/std/src/signal.rt`, and is `Signal::Interrupt` matched as `Ok(Signal::Interrupt)`? | `agent/src/lib.rs` |
| Does `OsString::into_encoded_bytes` / `OsStr::as_encoded_bytes` exist on Rattle's types (`os/unix.rt` calls them)? Does `PathBuf::as_path().as_os_str()` reach it? | `sys/src/process.rs`, `packs/src/lib.rs`, `agent/src/lib.rs` `run`, `moter/src/serve.rs` |
| Does `TcpListener::bind(SocketAddrV4)` take it as `ToSocketAddrs` (`net/lookup.rt` has the impl)? Do `TcpStream::peek`, `set_write_timeout` and `AsRawFd` exist as in Rust? | `http/src/lib.rs` |
| Does `std::thread::Builder::new().spawn(..)` give `Err` (not abort) when refused, and does dropping its handle detach? | `http/src/lib.rs` `serve`, `agent/src/lib.rs` `listen`, `agent/src/tui.rs` |
| Does `http::serve`'s `fn(&T, &mut Conn)` take `Server::handle`, and is `Server: Sync` (a `Tokenizer`, and a `Mutex<Engine>` whose `Engine` holds the model's CUDA buffers and the cache, has to be `Send`)? | `moter/src/serve.rs`, `server/src/lib.rs` |
| Do byte-string patterns match a `&[u8]` (`match word { b"off" | b"none" => .. }`)? | `server/src/lib.rs` `effort_of` |
| Does `Renderer`'s and `Parser`'s single lifetime accept a mix of `&self.tok`, the request's `tools` and a local `stops` (covariance)? Does `Parser::new(.., &[], ..)` give the empty slice a long enough lifetime? | `server/src/lib.rs`, `agent/src/lib.rs` `generate` |
| Does `let Engine { md, cache, .. } = engine;` on a `&'e mut Engine`, then `&mut **md` and `cache.acquire(..)` annotated `&'e mut`, split the borrows as Rust's checker does? | `server/src/lib.rs` `start`, `see` |
| Does `format!` with width and alignment (`{:>2}`, `{:<16}`, `{:08x}`, `{:05}`) pad as Rust's does? | `packs/src/lib.rs` `show`, `server/src/lib.rs` |
| Does `std::fs::File::close` (Rattle's own method) exist as `fs/file.rt` says, and does `File::create` truncate? | `agent/src/lib.rs` `save` |
| Does `DirEntry::file_type` give `is_symlink` for a link (so that a linked folder is walked, as Zig's `DT_LNK`)? | `packs/src/lib.rs` `walk` |
| Does `[u8]::to_ascii_lowercase` on a `u8`, `str::is_char_boundary` and `f32::to_bits` exist? | `http`, `packs`, `agent`, `moter/src/debug.rs` |

### What slices 5 and 6 assume of `//model`, `//state` and `//vision`

Written against mote's model.zig, state.zig, sample.zig and vision_none.zig in Rust naming, before slice 4 existed.
The merge has to line these up:

| Item | Assumed signature | Used in |
|---|---|---|
| `model::Model::load` | `fn load(path: &str, ctx: Option<usize>, mtp: bool, ple: Option<&str>, fit: Fit) -> Result<Box<Model>, model::Error>` | `moter` serve, logits |
| `Model::warm` | `fn warm(&mut self) -> Result<(), model::Error>` | serve |
| `Model::top` | `fn top(&self, m: usize, out: &mut [Cand]) -> f32` | server `Run::next`, logits |
| `Model::report` | `fn report(&mut self)` (or `&self`) | server `Run::log`, logits |
| `Model::forward` | `fn forward(&mut self, st: &mut State, ids: &[u32], keep: usize, logits: bool) -> Result<(), model::Error>` | logits |
| `Model::draft` | `fn draft(&mut self, st: &State, token: u32, ahead: usize) -> Result<u32, model::Error>` | drafts |
| `Model` fields | `pub ctx: usize`, `pub chunk_rows: usize`, `pub file: gguf::File`, `pub hp: Hparams` with `pub dim: usize`, `pub dev: cuda::Device` (Copy), `pub ker: kernels::Kernels`, `pub images: Vec<Image>`, `pub image_pad: u32` | serve, server |
| `model::State::new` | `fn new(md: &Model) -> Result<State, model::Error>` (Zig's `init`) | logits |
| `model::Cand` | `#[derive(Clone, Copy)] pub struct Cand { pub id: u32, pub logit: f32 }` | server, logits |
| `model::Image` | `pub struct Image { pub id: u32, pub gh: u32, pub gw: u32, pub rows: Vec<f32>, pub used: u64 }` | server `see` |
| `model::Fit` | `pub struct Fit { pub conversations: usize, pub extra: usize }` | serve, logits |
| `model::MAX_ROWS`, `model::WORKING_SET_SHARE` | `usize`, `f64` (0.8) | logits, packs |
| `model::Error` | `Debug`, its variants named as Zig's errors (their `{:?}` is the 500's message and `error: <name>`) | server `Fault`, moter |
| `model::sample::{Sampler, Rng, MAX_CANDS}` | `pub struct Sampler { pub temperature: f32, pub top_k: usize, pub top_p: f32, pub rng: Rng }`, `fn pick(&mut self, cands: &[Cand]) -> usize`, `Rng::new(seed: u64)` (Zig's `DefaultPrng.init`), `MAX_CANDS: usize = 64` | server, agent |
| `state::SLOTS` | `usize` = 4, the length of `Cache::slots` | serve |
| `state::Cache::new` | `fn new(md: &Model) -> Cache` (Zig's `init`), with `pub interval: usize` | serve, server |
| `Cache::warm` | `fn warm(&mut self, md: &mut Model, count: usize) -> Result<(), model::Error>` | serve |
| `Cache::acquire` | `fn acquire(&mut self, md: &mut Model, prompt: &[u32]) -> Result<&mut Slot, model::Error>` | server `start` |
| `state::Slot` | `pub st: model::State` with `pub ids: Vec<u32>`, `pub row: usize`, `pub came: usize`, `pub made: usize` | server |
| `Slot::prefill` | `fn prefill(&mut self, md: &mut Model, prompt: &[u32], interval: usize) -> Result<bool, model::Error>` | server `start` |
| `Slot::next` | `fn next(&mut self, md: &mut Model, token: u32) -> Result<(), model::Error>` | server `Run::next` |
| `vision::Tower::load` | `fn load(dev: cuda::Device, ker: &mut kernels::Kernels, path: &str, width: usize) -> Result<Tower, vision::Error>` | serve |
| `Tower::embed` | `fn embed(&mut self, bytes: &[u8]) -> Result<Rows, vision::Error>` (or `&self`) | server `see` |
| `vision::Rows` | `pub struct Rows { pub gh: u32, pub gw: u32, pub rows: Vec<f32> }` | server `see` |
| `vision::Error` | `Debug`, with variants `NoVisionTower`, `OutOfMemory`, `GpuCommandFailed` (others are a bad image) | server, serve |

## Latent defects found in mote

- With a GPU of compute capability below 8 (Turing), `matrix_units` is false, and mote's `model.zig` takes the
  short-chunk `qgemm` path, which loads `kernels/cuda/qgemm.cu`. That file does not exist, so the forward fails.
  `//kernels` has no `qgemm`, and `//model` (slice 4) must not take that path on CUDA. the test box (sm_120) is not
  affected.
- `tests/quants.zig` can't run on CUDA (see the test plan, item 4).

