//! The libc calls that Rattle's std doesn't have. This crate is the one owner of mote's `extern "C"` imports.
//!
//! - A read-only file mapping, for the GGUF reader, and `dlopen` and `dlsym`, for the CUDA driver and NVRTC.
//! - Raw reads and writes of a descriptor, `poll` and `isatty`: mote's `os.writeAll`, its key and line reads and
//!   the server's check for a client that left.
//! - termios and the window size, for the agent's TUI.
//! - `fork`, `execve` and `waitpid`, for the agent's bash tool and the pack download's curl. Rattle's std can't
//!   start a process.
//! - `statvfs`, for the free space a download needs.

mod process;
pub mod terminal;

pub use process::{exit_code, exit_now, run, Child};
pub use terminal::{window_size, Termios};

use std::ffi::{c_char, c_int, c_short, c_void, CString};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::ptr;

unsafe extern "C" {
    fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
    // In glibc's libc.so.6 since 2.34, so an empty `cc_deps` links them.
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn poll(fds: *mut PollFd, count: u64, timeout: c_int) -> c_int;
    fn isatty(fd: c_int) -> c_int;
    fn statvfs(path: *const c_char, buf: *mut Statvfs) -> c_int;
}

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;
/// `MAP_FAILED`, which is `(void *)-1`.
const MAP_FAILED: usize = usize::MAX;

/// A private, read-only mapping of a whole file. It stays valid after the file is closed, and is unmapped on drop.
pub struct Mapping {
    start: *const u8,
    len: usize,
}

// The pages are read-only and owned by the mapping, so any thread may read them, as mote's threads did.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    /// Maps the first `len` bytes of `file`. `None` if Linux refuses, as it does for `len == 0`.
    pub fn read_only(file: &File, len: usize) -> Option<Mapping> {
        let start = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if start as usize == MAP_FAILED {
            return None;
        }
        Some(Mapping { start: start as *const u8, len })
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.start, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            munmap(self.start as *mut c_void, self.len);
        }
    }
}

const RTLD_NOW: c_int = 2;

/// A shared object opened with `dlopen`. Nothing closes it, so the addresses of its symbols stay valid until the
/// process ends.
#[derive(Clone, Copy)]
pub struct Library {
    handle: *mut c_void,
}

// `dlsym` may be called from any thread, and nothing closes the handle.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    /// `dlopen(path, RTLD_NOW)`. `None` if the loader can't find or load it, or if `path` holds a zero byte.
    pub fn open(path: &str) -> Option<Library> {
        let path = CString::new(path.as_bytes().to_vec()).ok()?;
        let handle = unsafe { dlopen(path.as_bytes_with_nul().as_ptr() as *const c_char, RTLD_NOW) };
        if handle.is_null() {
            return None;
        }
        Some(Library { handle })
    }

    /// The address of the symbol `name`, as `dlsym` gives it. `None` for a null address. The caller turns it into
    /// a pointer of the function's type, and so has to know that type.
    pub fn symbol(&self, name: &str) -> Option<*mut c_void> {
        let name = CString::new(name.as_bytes().to_vec()).ok()?;
        let address = unsafe { dlsym(self.handle, name.as_bytes_with_nul().as_ptr() as *const c_char) };
        if address.is_null() {
            return None;
        }
        Some(address)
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
    let mut fds = [PollFd { fd, events: POLLIN, revents: 0 }];
    unsafe { poll(fds.as_mut_ptr(), 1, ms) > 0 }
}

/// One `read` into `buf`: the bytes read, 0 at the end, negative on an error.
pub fn read_some(fd: c_int, buf: &mut [u8]) -> isize {
    unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) }
}

/// All of `bytes` to `fd`, or as much as goes before a write fails. mote's `os.writeAll`.
pub fn write_all(fd: c_int, bytes: &[u8]) {
    let mut done = 0;
    while done < bytes.len() {
        let rest = &bytes[done..];
        let n = unsafe { write(fd, rest.as_ptr() as *const c_void, rest.len()) };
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
    unsafe { isatty(fd) != 0 }
}

/// glibc's `struct statvfs` on x86-64, as far as the free space; the rest is its other fields.
#[repr(C)]
struct Statvfs {
    bsize: u64,
    frsize: u64,
    blocks: u64,
    bfree: u64,
    bavail: u64,
    rest: [u8; 256],
}

/// Bytes free to an unprivileged user on the file system that holds `path`. `None` if `statvfs` fails.
pub fn free_bytes(path: &str) -> Option<u64> {
    let path = CString::new(path.as_bytes().to_vec()).ok()?;
    let mut disk = Statvfs { bsize: 0, frsize: 0, blocks: 0, bfree: 0, bavail: 0, rest: [0; 256] };
    let answer = unsafe { statvfs(path.as_bytes_with_nul().as_ptr() as *const c_char, &mut disk as *mut Statvfs) };
    if answer != 0 {
        return None;
    }
    Some(disk.bavail * disk.frsize)
}
