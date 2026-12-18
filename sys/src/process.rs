//! Starting a program: `fork`, then `execve` in the child, as mote's agent.zig (bash) and models.zig (curl) do.
//!
//! Every C string and pointer array that the child needs is made before the `fork`. After it, the child calls only
//! the functions of this file's `extern` block, with those values: it allocates nothing and takes no lock, since
//! another thread may have held one when the `fork` came (FFI README). It resets what Rattle's runtime set and
//! `execve` would keep: the ignored `SIGPIPE`, and the signals that `std::signal::Signals` blocked.

use std::ffi::{c_char, c_int, CString};

unsafe extern "C" {
    fn fork() -> c_int;
    fn execve(path: *const c_char, argv: *const *const c_char, envp: *const *const c_char) -> c_int;
    fn _exit(status: c_int);
    fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    fn kill(pid: c_int, signal: c_int) -> c_int;
    fn setpgid(pid: c_int, group: c_int) -> c_int;
    fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
    fn dup2(from: c_int, to: c_int) -> c_int;
    fn close(fd: c_int) -> c_int;
    // `open` is variadic: declared once for the one list of arguments that is used.
    #[link_name = "open"]
    fn open_mode(path: *const c_char, flags: c_int, mode: u32) -> c_int;
    fn sigprocmask(how: c_int, set: *const u64, old: *mut u64) -> c_int;
    // The handler is a number here: `SIG_DFL` is 0.
    fn signal(number: c_int, handler: usize) -> usize;
}

const WNOHANG: c_int = 1;
const SIGKILL: c_int = 9;
const SIGPIPE: c_int = 13;
const SIG_DFL: usize = 0;
const SIG_SETMASK: c_int = 2;
const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0o2000000;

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

/// A program, its arguments and the environment, as `execve` takes them. The pointers point into the strings,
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

    /// In the child: the signals as a new process has them, then the program. Never returns.
    fn replace(&self) {
        let empty: [u64; 16] = [0; 16];
        unsafe {
            sigprocmask(SIG_SETMASK, empty.as_ptr(), std::ptr::null_mut());
            signal(SIGPIPE, SIG_DFL);
            execve(pointer(&self.path), self.argv.as_ptr(), self.envp.as_ptr());
            _exit(127);
        }
    }
}

/// Runs `path` with `args` (the first is its name) on this process's standard streams, and waits for it to end.
/// Its wait status, or `None` if the `fork` failed. models.zig's curl.
pub fn run(path: &str, args: &[&[u8]]) -> Option<c_int> {
    let exec = Exec::new(path, args);
    let pid = unsafe { fork() };
    if pid == 0 {
        exec.replace();
    }
    if pid < 0 {
        return None;
    }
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
    /// agent.zig's bash: `None` if the pipe or the `fork` failed.
    pub fn start(path: &str, args: &[&[u8]]) -> Option<Child> {
        let exec = Exec::new(path, args);
        let null_device = c_string(b"/dev/null");
        let mut fds: [c_int; 2] = [-1, -1];
        // Close-on-exec, so that no other program started meanwhile holds the write end open.
        if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) } != 0 {
            return None;
        }
        let pid = unsafe { fork() };
        if pid == 0 {
            unsafe {
                setpgid(0, 0);
                dup2(open_mode(pointer(&null_device), O_RDONLY, 0), 0);
                dup2(fds[1], 1);
                dup2(fds[1], 2);
                close(fds[0]);
                close(fds[1]);
            }
            exec.replace();
        }
        unsafe {
            close(fds[1]);
        }
        if pid < 0 {
            unsafe {
                close(fds[0]);
            }
            return None;
        }
        Some(Child { pid, output: fds[0] })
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
