//! The libc calls that Rattle's std doesn't have. This crate is the one owner of mote's `extern "C"` imports, so
//! later slices add theirs here: dlopen and dlsym for CUDA, fork, execve, pipe and waitpid for the agent's bash
//! and the pack download, termios for the TUI.
//!
//! For now it has a read-only file mapping, for the GGUF reader.

use std::ffi::{c_int, c_void};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::ptr;

unsafe extern "C" {
    fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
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
