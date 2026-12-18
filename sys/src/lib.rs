//! The libc calls that Rattle's std doesn't have. This crate is the one owner of mote's `extern "C"` imports, so
//! later slices add theirs here: fork, execve, pipe and waitpid for the agent's bash and the pack download,
//! termios for the TUI.
//!
//! It has a read-only file mapping, for the GGUF reader, and `dlopen` and `dlsym`, for the CUDA driver and NVRTC.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::ptr;

unsafe extern "C" {
    fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
    // In glibc's libc.so.6 since 2.34, so an empty `cc_deps` links them.
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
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
