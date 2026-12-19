//! Starting a program with glibc's `posix_spawn`, where mote's agent.zig (bash) and models.zig (curl) did `fork`
//! and then `execve` in the child.
//!
//! After a `fork`, the child of a process with other threads must not run Rattle code, since one of them may have held
//! a lock or been in the allocator (FFI README). moter has such threads by then (the signal watcher, the loading line,
//! the n-gram warmer, the HTTP threads). `posix_spawn` runs no Rattle code in the child: glibc sets it up from the
//! attributes and the file actions, which `moter_spawn` (sys/c/sys.c) makes before the call. The attributes reset
//! what Rattle's runtime set and `execve` would keep: the ignored `SIGPIPE`, and the signals that
//! `std::signal::Signals` blocked. The argument and environment vectors are built in C from the strings here, so
//! no pointer into Rattle's memory outlives the call.

use std::ffi::c_int;
use std::io::PipeReader;
use std::os::fd::AsRawFd;

use crate::c;

const WNOHANG: c_int = 1;
const SIGKILL: c_int = 9;

/// The bytes of `text` up to its first zero byte, and then a zero byte: the string that C sees.
fn push_c_string(to: &mut Vec<u8>, text: &[u8]) {
    let mut end = 0;
    while end < text.len() && text[end] != 0 {
        end += 1;
    }
    to.extend_from_slice(&text[..end]);
    to.push(0);
}

/// A program, its arguments and the environment, as `moter_spawn` takes them: each string ended by a zero byte.
struct Exec {
    path: Vec<u8>,
    args: Vec<u8>,
    env: Vec<u8>,
}

impl Exec {
    /// The environment is the one that libc gave `main` (mote passed `environ`, which nothing changed).
    fn new(path: &str, args: &[&[u8]]) -> Exec {
        let mut all_args: Vec<u8> = Vec::new();
        for a in args {
            push_c_string(&mut all_args, a);
        }
        let mut env: Vec<u8> = Vec::new();
        for (name, value) in std::env::vars_os() {
            let mut entry = name.into_encoded_bytes();
            entry.push(b'=');
            entry.extend_from_slice(&value.into_encoded_bytes());
            push_c_string(&mut env, &entry);
        }
        // C takes the path with no zero byte in it, and adds one.
        let mut program: Vec<u8> = Vec::new();
        push_c_string(&mut program, path.as_bytes());
        program.pop();
        Exec { path: program, args: all_args, env }
    }

    /// Starts the program. The child's signals are as a new process has them: none blocked, `SIGPIPE` at its
    /// default. With `out`, it leads a process group of its own, reads /dev/null and writes to `out`. Its pid, or
    /// `None` if glibc could not start it (the program included).
    fn spawn(&self, out: Option<c_int>) -> Option<c_int> {
        let mut pid: c_int = -1;
        let out = match out {
            Some(fd) => fd,
            None => -1,
        };
        if c::moter_spawn(&self.path, &self.args, &self.env, out, &mut pid) != 0 {
            return None;
        }
        Some(pid)
    }
}

/// Runs `path` with `args` (the first is its name) on this process's standard streams, and waits for it to end.
/// Its wait status, or `None` if it could not be started. models.zig's curl.
pub fn run(path: &str, args: &[&[u8]]) -> Option<c_int> {
    let exec = Exec::new(path, args);
    let pid = exec.spawn(None)?;
    let mut status: c_int = 1;
    c::waitpid(pid, &mut status, 0);
    Some(status)
}

/// A program started by `Child::start`: in a process group of its own, standard input `/dev/null`, its output and
/// errors one pipe, whose read end this holds and closes on drop.
pub struct Child {
    pid: c_int,
    output: PipeReader,
}

impl Child {
    /// agent.zig's bash: `None` if the pipe or the start failed.
    pub fn start(path: &str, args: &[&[u8]]) -> Option<Child> {
        let exec = Exec::new(path, args);
        // Close-on-exec, so that no other program started meanwhile holds the write end open. `dup2` clears the
        // flag on the child's 1 and 2.
        let (output, input) = match std::io::pipe() {
            Ok(both) => both,
            Err(_) => return None,
        };
        let pid = exec.spawn(Some(input.as_raw_fd()));
        // The child has its own copy of the write end now.
        drop(input);
        match pid {
            Some(pid) => Some(Child { pid, output }),
            None => None,
        }
    }

    /// The read end of its output.
    pub fn output(&self) -> c_int {
        self.output.as_raw_fd()
    }

    /// Its wait status if it has ended, without waiting.
    pub fn try_wait(&self) -> Option<c_int> {
        let mut status: c_int = 0;
        if c::waitpid(self.pid, &mut status, WNOHANG) == self.pid {
            return Some(status);
        }
        None
    }

    /// Waits for it to end: its wait status.
    pub fn wait(&self) -> c_int {
        let mut status: c_int = 0;
        c::waitpid(self.pid, &mut status, 0);
        status
    }

    /// `SIGKILL` to its whole process group.
    pub fn kill_group(&self) {
        unsafe {
            c::kill(-self.pid, SIGKILL);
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
    c::_exit(code)
}
