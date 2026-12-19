//! Starting a program with glibc's `posix_spawn`, where mote's agent.zig (bash) and models.zig (curl) did `fork`
//! and then `execve` in the child.
//!
//! After a `fork`, the child of a process with other threads must not run Rattle code, since one of them may have held
//! a lock or been in the allocator (FFI README). moter has such threads by then (the signal watcher, the loading line,
//! the n-gram warmer, the HTTP threads). `posix_spawn` runs no Rattle code in the child: glibc sets it up from the
//! attributes and the file actions, which are made before the call. The attributes reset what Rattle's runtime set
//! and `execve` would keep: the ignored `SIGPIPE`, and the signals that `std::signal::Signals` blocked.

use std::ffi::{c_char, c_int, c_short, CString};

/// glibc's `posix_spawnattr_t` (336 bytes on x86-64), which only glibc reads or writes.
#[repr(C)]
struct SpawnAttributes {
    opaque: [u64; 64],
}

/// glibc's `posix_spawn_file_actions_t` (80 bytes on x86-64), which only glibc reads or writes.
#[repr(C)]
struct FileActions {
    opaque: [u64; 16],
}

unsafe extern "C" {
    fn posix_spawn(
        pid: *mut c_int,
        path: *const c_char,
        actions: *const FileActions,
        attributes: *const SpawnAttributes,
        argv: *const *const c_char,
        envp: *const *const c_char,
    ) -> c_int;
    fn posix_spawnattr_init(attributes: *mut SpawnAttributes) -> c_int;
    fn posix_spawnattr_destroy(attributes: *mut SpawnAttributes) -> c_int;
    fn posix_spawnattr_setflags(attributes: *mut SpawnAttributes, flags: c_short) -> c_int;
    fn posix_spawnattr_setpgroup(attributes: *mut SpawnAttributes, group: c_int) -> c_int;
    fn posix_spawnattr_setsigmask(attributes: *mut SpawnAttributes, set: *const u64) -> c_int;
    fn posix_spawnattr_setsigdefault(attributes: *mut SpawnAttributes, set: *const u64) -> c_int;
    fn posix_spawn_file_actions_init(actions: *mut FileActions) -> c_int;
    fn posix_spawn_file_actions_destroy(actions: *mut FileActions) -> c_int;
    fn posix_spawn_file_actions_addopen(
        actions: *mut FileActions,
        fd: c_int,
        path: *const c_char,
        flags: c_int,
        mode: u32,
    ) -> c_int;
    fn posix_spawn_file_actions_adddup2(actions: *mut FileActions, from: c_int, to: c_int) -> c_int;
    fn _exit(status: c_int);
    fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    fn kill(pid: c_int, signal: c_int) -> c_int;
    fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
    fn close(fd: c_int) -> c_int;
}

const WNOHANG: c_int = 1;
const SIGKILL: c_int = 9;
const SIGPIPE: c_int = 13;
const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0o2000000;
const POSIX_SPAWN_SETPGROUP: c_short = 0x02;
const POSIX_SPAWN_SETSIGDEF: c_short = 0x04;
const POSIX_SPAWN_SETSIGMASK: c_short = 0x08;
/// glibc's `sigset_t`: 1,024 bits.
const SIGSET_WORDS: usize = 16;

/// `bytes` as a C string. A zero byte ends it, as it would end the text that C sees.
fn c_string(bytes: &[u8]) -> CString {
    let mut end = 0;
    while end < bytes.len() && bytes[end] != 0 {
        end += 1;
    }
    match CString::new(bytes[..end].to_vec()) {
        Ok(text) => text,
        // There is no zero byte left in it.
        Err(_) => CString::new(Vec::new()).unwrap(),
    }
}

fn pointer(text: &CString) -> *const c_char {
    text.as_bytes_with_nul().as_ptr() as *const c_char
}

/// A program, its arguments and the environment, as `posix_spawn` takes them. The pointers point into the strings,
/// whose buffers stay where they are while this lives.
struct Exec {
    path: CString,
    _args: Vec<CString>,
    _env: Vec<CString>,
    argv: Vec<*const c_char>,
    envp: Vec<*const c_char>,
}

impl Exec {
    /// The environment is the one that libc gave `main` (mote passed `environ`, which nothing changed).
    fn new(path: &str, args: &[&[u8]]) -> Exec {
        let mut owned_args: Vec<CString> = Vec::new();
        for a in args {
            owned_args.push(c_string(a));
        }
        let mut env: Vec<CString> = Vec::new();
        for (name, value) in std::env::vars_os() {
            let mut entry = name.into_encoded_bytes();
            entry.push(b'=');
            entry.extend_from_slice(&value.into_encoded_bytes());
            env.push(c_string(&entry));
        }
        let mut argv: Vec<*const c_char> = Vec::new();
        for a in &owned_args {
            argv.push(pointer(a));
        }
        argv.push(std::ptr::null());
        let mut envp: Vec<*const c_char> = Vec::new();
        for e in &env {
            envp.push(pointer(e));
        }
        envp.push(std::ptr::null());
        Exec { path: c_string(path.as_bytes()), _args: owned_args, _env: env, argv, envp }
    }

    /// Starts the program with `actions` (or none) and `flags` added to the signal resets. The child's signals are
    /// as a new process has them: none blocked, `SIGPIPE` at its default. With `POSIX_SPAWN_SETPGROUP` it leads a
    /// process group of its own. Its pid, or `None` if glibc could not start it (the program included).
    fn spawn(&self, actions: Option<&FileActions>, flags: c_short) -> Option<c_int> {
        let mut attributes = SpawnAttributes { opaque: [0; 64] };
        let none: [u64; SIGSET_WORDS] = [0; SIGSET_WORDS];
        let mut pipe_only: [u64; SIGSET_WORDS] = [0; SIGSET_WORDS];
        pipe_only[0] = 1u64 << (SIGPIPE - 1);
        let mut pid: c_int = -1;
        let started = unsafe {
            if posix_spawnattr_init(&mut attributes) != 0 {
                return None;
            }
            let ready = posix_spawnattr_setflags(&mut attributes, flags | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF) == 0
                && posix_spawnattr_setsigmask(&mut attributes, none.as_ptr()) == 0
                && posix_spawnattr_setsigdefault(&mut attributes, pipe_only.as_ptr()) == 0
                && posix_spawnattr_setpgroup(&mut attributes, 0) == 0;
            let started = ready
                && posix_spawn(
                    &mut pid,
                    pointer(&self.path),
                    match actions {
                        Some(a) => a as *const FileActions,
                        None => std::ptr::null(),
                    },
                    &attributes,
                    self.argv.as_ptr(),
                    self.envp.as_ptr(),
                ) == 0;
            posix_spawnattr_destroy(&mut attributes);
            started
        };
        if started { Some(pid) } else { None }
    }
}

/// Runs `path` with `args` (the first is its name) on this process's standard streams, and waits for it to end.
/// Its wait status, or `None` if it could not be started. models.zig's curl.
pub fn run(path: &str, args: &[&[u8]]) -> Option<c_int> {
    let exec = Exec::new(path, args);
    let pid = exec.spawn(None, 0)?;
    let mut status: c_int = 1;
    unsafe {
        waitpid(pid, &mut status as *mut c_int, 0);
    }
    Some(status)
}

/// A program started by `Child::start`: in a process group of its own, standard input `/dev/null`, its output and
/// errors one pipe, whose read end this holds and closes on drop.
pub struct Child {
    pid: c_int,
    output: c_int,
}

impl Child {
    /// agent.zig's bash: `None` if the pipe or the start failed.
    pub fn start(path: &str, args: &[&[u8]]) -> Option<Child> {
        let exec = Exec::new(path, args);
        let null_device = c_string(b"/dev/null");
        let mut fds: [c_int; 2] = [-1, -1];
        // Close-on-exec, so that no other program started meanwhile holds the write end open. `dup2` clears the
        // flag on the child's 1 and 2.
        if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) } != 0 {
            return None;
        }
        let mut actions = FileActions { opaque: [0; 16] };
        let pid = unsafe {
            if posix_spawn_file_actions_init(&mut actions) != 0 {
                close(fds[0]);
                close(fds[1]);
                return None;
            }
            let ready = posix_spawn_file_actions_addopen(&mut actions, 0, pointer(&null_device), O_RDONLY, 0) == 0
                && posix_spawn_file_actions_adddup2(&mut actions, fds[1], 1) == 0
                && posix_spawn_file_actions_adddup2(&mut actions, fds[1], 2) == 0;
            let pid = if ready { exec.spawn(Some(&actions), POSIX_SPAWN_SETPGROUP) } else { None };
            posix_spawn_file_actions_destroy(&mut actions);
            close(fds[1]);
            pid
        };
        match pid {
            Some(pid) => Some(Child { pid, output: fds[0] }),
            None => {
                unsafe {
                    close(fds[0]);
                }
                None
            }
        }
    }

    /// The read end of its output.
    pub fn output(&self) -> c_int {
        self.output
    }

    /// Its wait status if it has ended, without waiting.
    pub fn try_wait(&self) -> Option<c_int> {
        let mut status: c_int = 0;
        if unsafe { waitpid(self.pid, &mut status as *mut c_int, WNOHANG) } == self.pid {
            return Some(status);
        }
        None
    }

    /// Waits for it to end: its wait status.
    pub fn wait(&self) -> c_int {
        let mut status: c_int = 0;
        unsafe {
            waitpid(self.pid, &mut status as *mut c_int, 0);
        }
        status
    }

    /// `SIGKILL` to its whole process group.
    pub fn kill_group(&self) {
        unsafe {
            kill(-self.pid, SIGKILL);
        }
    }
}

impl Drop for Child {
    fn drop(&mut self) {
        unsafe {
            close(self.output);
        }
    }
}

/// The code a wait status says: the exit code, or 128 and the signal's number for a program a signal ended.
/// mote's `if (W.IFEXITED(s)) W.EXITSTATUS(s) else 128 + (s & 0x7f)`.
pub fn exit_code(status: c_int) -> u32 {
    let s = status as u32;
    if s & 0x7f == 0 {
        (s >> 8) & 0xff
    } else {
        128 + (s & 0x7f)
    }
}

/// Ends the process at once, as C's `_exit`: no handler of C's or Rattle's runs. mote's `c._exit`.
pub fn exit_now(code: i32) -> ! {
    unsafe {
        _exit(code);
    }
    loop {}
}
