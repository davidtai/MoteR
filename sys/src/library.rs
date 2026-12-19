//! `dlopen` and `dlsym`, for //cuda. This module is unproved (sys/BUILD.bazel): `dlsym` dereferences a handle that
//! the logic can't follow, and //cuda turns each address into a function pointer, which a proved crate can't call
//! (FFI README, "What is proved").

use std::ffi::{c_char, c_int, c_void, CString};

unsafe extern "C" {
    // In glibc's libc.so.6 since 2.34, so an empty `cc_deps` links them.
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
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

