//! The libc calls that Rattle's std doesn't have. This crate is the one owner of mote's `extern "C"` imports.
//!
//! - A read-only file mapping, for the GGUF reader, and `dlopen` and `dlsym`, for the CUDA driver and NVRTC.
//!
//! Every import is in `c.rt`, with its contract, and the C that some of them need is in `c/sys.c`.
//! - Raw reads and writes of a descriptor, `poll` and `isatty`: mote's `os.writeAll`, its key and line reads and
//!   the server's check for a client that left.
//! - termios and the window size, for the agent's TUI.
//! - `posix_spawn` and `waitpid`, for the agent's bash tool and the pack download's curl. Rattle's std can't
//!   start a process.
//! - `statvfs`, for the free space a download needs.

mod library;
mod process;
pub mod terminal;

pub use library::Library;
pub use process::{exit_code, exit_now, run, Child};
pub use terminal::{window_size, Termios};

use std::ffi::{c_int, c_short};
use std::fs::File;
use std::os::fd::AsRawFd;

mod c;

/// A private, read-only mapping of a whole file. It stays valid after the file is closed, and is unmapped on drop.
/// Only `read_only` makes one, from a start that `c::moter_map` gave: `c::moter_view`'s axiom rests on that.
#[repr(C)]
pub struct Mapping {
    start: usize,
    len: usize,
}

/// A `&[u8]` as C returns it in a struct: its address, then its length.
#[repr(C)]
struct Bytes<'a> {
    bytes: &'a [u8],
}

impl Mapping {
    /// Maps the first `len` bytes of `file`. `None` if Linux refuses, as it does for `len == 0`.
    pub fn read_only(file: &File, len: usize) -> Option<Mapping> {
        let start = c::moter_map(file.as_raw_fd(), len);
        if start == 0 {
            return None;
        }
        Some(Mapping { start, len })
    }

    pub fn bytes(&self) -> &[u8] {
        c::moter_view(self).bytes
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        c::moter_unmap(self);
    }
}

/// `struct pollfd`.
#[repr(C)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

const POLLIN: c_short = 1;

/// Whether `fd` has something to read (or has ended) within `ms` milliseconds; a negative `ms` waits as long as it
/// takes. mote's `c.poll(&fds, 1, ms) > 0`.
pub fn readable(fd: c_int, ms: c_int) -> bool {
    let mut one = PollFd { fd, events: POLLIN, revents: 0 };
    unsafe { c::poll(&mut one, 1, ms) > 0 }
}

/// One `read` into `buf`: the bytes read, 0 at the end, negative on an error.
pub fn read_some(fd: c_int, buf: &mut [u8]) -> isize {
    c::read(fd, buf)
}

/// All of `bytes` to `fd`, or as much as goes before a write fails. mote's `os.writeAll`.
pub fn write_all(fd: c_int, bytes: &[u8]) {
    let mut done = 0;
    while done < bytes.len() {
        let rest = &bytes[done..];
        let n = c::write(fd, rest);
        if n <= 0 {
            return;
        }
        done += n as usize;
    }
}

/// Bytes to standard output, unbuffered, as they are: token text need not be UTF-8. mote's `os.out` and
/// `os.writeAll(1, ..)`. Everything the binary prints goes through here, so that it keeps its order.
pub fn out(bytes: &[u8]) {
    write_all(1, bytes);
}

pub fn is_terminal(fd: c_int) -> bool {
    c::isatty(fd) != 0
}

/// Bytes free to an unprivileged user on the file system that holds `path`. `None` if `statvfs` fails, or if `path`
/// holds a zero byte.
pub fn free_bytes(path: &str) -> Option<u64> {
    let bytes = path.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == 0 {
            return None;
        }
    }
    let mut free: u64 = 0;
    if c::moter_free_bytes(bytes, &mut free) != 0 {
        return None;
    }
    Some(free)
}
