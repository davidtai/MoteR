//! CUDA through the driver API and NVRTC, both opened with `dlopen` when the first device is asked for: nothing to
//! link, and a machine without them gets a message instead of a loader error. Ported from mote's src/cuda.zig. The
//! surface is that of mote's `gpu.zig`: a device, buffers, kernels compiled at run time from source specialised by
//! integer macros, and a command stream that launches them. A buffer is the GPU's alone: one that the host reads or
//! writes is a `host_buffer` (pinned memory beside the device copy), and `publish` / `fetch` move the part of it
//! that changed, in order with the launches.
//!
//! Compiled kernels are kept as cubins in ~/.cache/moter, named by a hash of their source, macros and the compiler.
//!
//! What differs from mote:
//! - mote kept the function tables, the flags and the counters in globals. Rattle has no `static mut`, so they are
//!   in one `Shared` that `Device::init` makes once and never frees. A `static` mutex holds the device.
//! - A `Buffer` owns its memory and frees it on drop, with its device's context made current first, since a drop
//!   may come on any thread. mote's buffers were copied by value and freed by `deinit`. Launches take `&Buffer`.
//!   As in mote, drop a buffer only after its last launch has finished.
//! - `publish` and `fetch` panic on a buffer with no host copy or a range past its end, where mote's `.?` panicked
//!   only on the first. A failed host allocation or upload frees what it took, where mote leaked it.
//! - The cache key is FNV-1a with 128 bits, and the folder is ~/.cache/moter: Rattle's library has no Wyhash.
//! - A cubin is renamed into the cache only if it was written whole.
//! - `dlsym` gives an address. `core::mem::transmute` turns it into an `unsafe extern "C" fn` of the function's
//!   type, which Rattle calls through a pointer crossing (FFI README, "Callbacks and exports").
//! - Metal's `Pool` and `release` do nothing on CUDA, so they are left out.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::mem::transmute;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use sys::Library;

/// A device address.
pub type Dptr = u64;
type CuResult = c_int;

/// `CUDA_ERROR_OUT_OF_MEMORY`.
const CUDA_ERROR_OUT_OF_MEMORY: CuResult = 2;
/// Device attributes (`CUdevice_attribute`).
const ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
/// `CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK`.
const FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
/// `CU_STREAM_NON_BLOCKING`.
const STREAM_NON_BLOCKING: c_uint = 1;
/// `CU_EVENT_DISABLE_TIMING`.
const EVENT_DISABLE_TIMING: c_uint = 2;

/// Memory kept back from the card for what the driver and the kernels' modules take: the working set is the rest.
const RESERVE_BYTES: usize = 768 << 20;
/// The staging buffers of `buffer_no_copy`.
const STAGE_CHUNK: usize = 32 << 20;
/// A launch's arguments are the device addresses of the buffers set, in the order of their indices.
const MAX_ARGS: usize = 16;

/// Zig's error set of cuda.zig, as one enum. The message that goes with an error is printed where it happens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// libcuda or libnvrtc can't be opened, or lacks a function.
    NoCudaDevice,
    /// A driver call failed.
    CudaFailed,
    OutOfMemory,
    KernelCompileFailed,
    KernelFunctionMissing,
    /// A launch was refused since the last `wait`.
    GpuCommandFailed,
}

/// An integer preprocessor macro, `#define name value`.
#[derive(Clone, Copy, Debug)]
pub struct Macro {
    pub name: &'static str,
    pub value: i64,
}

/// A handle that the driver or NVRTC gives (a context, stream, event, module or function). Each is used from any
/// thread, as mote does: the driver's handles may be.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Handle(*mut c_void);

unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

fn null() -> *mut c_void {
    ptr::null_mut()
}

/// What the driver API gives, by exported name. mote's table also had `cuFuncSetAttribute`, `cuStreamWaitEvent` and
/// the stream capture and graph functions, which nothing calls: they are left out, so a driver without them still
/// works.
struct Driver {
    cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> CuResult,
    cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> CuResult,
    cu_device_total_mem: unsafe extern "C" fn(*mut usize, c_int) -> CuResult,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> CuResult,
    cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut Dptr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(Dptr) -> CuResult,
    cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_memset_d8_async: unsafe extern "C" fn(Dptr, u8, usize, *mut c_void) -> CuResult,
    cu_memcpy_htod_async: unsafe extern "C" fn(Dptr, *const c_void, usize, *mut c_void) -> CuResult,
    cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, Dptr, usize, *mut c_void) -> CuResult,
    cu_memcpy_dtod_async: unsafe extern "C" fn(Dptr, Dptr, usize, *mut c_void) -> CuResult,
    cu_module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> CuResult,
    cu_module_get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CuResult,
    cu_func_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, *mut c_void) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cu_stream_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> CuResult,
    cu_stream_synchronize: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_event_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> CuResult,
    cu_event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> CuResult,
    cu_event_synchronize: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> CuResult,
    cu_get_error_string: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
}

const LIBCUDA: &str = "libcuda";
const LIBNVRTC: &str = "libnvrtc (the CUDA toolkit)";

/// The first of `names` that the loader opens.
fn open_first(names: &[&str], what: &str) -> Result<Library, Error> {
    for i in 0..names.len() {
        if let Some(library) = Library::open(names[i]) {
            return Ok(library);
        }
    }
    eprintln!("{}: not found (looked for {}); is the NVIDIA driver installed?", what, names[0]);
    Err(Error::NoCudaDevice)
}

/// The address of `name` in `library`, which is never null.
fn symbol(library: &Library, what: &str, name: &str) -> Result<*mut c_void, Error> {
    match library.symbol(name) {
        Some(address) => Ok(address),
        None => {
            eprintln!("{}: no symbol {}", what, name);
            Err(Error::NoCudaDevice)
        }
    }
}

impl Driver {
    fn open() -> Result<Driver, Error> {
        let l = open_first(&["libcuda.so.1", "libcuda.so"], LIBCUDA)?;
        let w = LIBCUDA;
        // Each address is the function of that name in the driver API, whose C type the field states. A pointer and
        // an `extern "C" fn` are both one address, so `transmute` only retypes it.
        unsafe {
            Ok(Driver {
                cu_init: transmute(symbol(&l, w, "cuInit")?),
                cu_device_get: transmute(symbol(&l, w, "cuDeviceGet")?),
                cu_device_get_name: transmute(symbol(&l, w, "cuDeviceGetName")?),
                cu_device_get_attribute: transmute(symbol(&l, w, "cuDeviceGetAttribute")?),
                cu_device_total_mem: transmute(symbol(&l, w, "cuDeviceTotalMem_v2")?),
                cu_device_primary_ctx_retain: transmute(symbol(&l, w, "cuDevicePrimaryCtxRetain")?),
                cu_ctx_set_current: transmute(symbol(&l, w, "cuCtxSetCurrent")?),
                cu_mem_alloc: transmute(symbol(&l, w, "cuMemAlloc_v2")?),
                cu_mem_free: transmute(symbol(&l, w, "cuMemFree_v2")?),
                cu_mem_get_info: transmute(symbol(&l, w, "cuMemGetInfo_v2")?),
                cu_mem_host_alloc: transmute(symbol(&l, w, "cuMemHostAlloc")?),
                cu_mem_free_host: transmute(symbol(&l, w, "cuMemFreeHost")?),
                cu_memset_d8_async: transmute(symbol(&l, w, "cuMemsetD8Async")?),
                cu_memcpy_htod_async: transmute(symbol(&l, w, "cuMemcpyHtoDAsync_v2")?),
                cu_memcpy_dtoh_async: transmute(symbol(&l, w, "cuMemcpyDtoHAsync_v2")?),
                cu_memcpy_dtod_async: transmute(symbol(&l, w, "cuMemcpyDtoDAsync_v2")?),
                cu_module_load_data: transmute(symbol(&l, w, "cuModuleLoadData")?),
                cu_module_get_function: transmute(symbol(&l, w, "cuModuleGetFunction")?),
                cu_func_get_attribute: transmute(symbol(&l, w, "cuFuncGetAttribute")?),
                cu_launch_kernel: transmute(symbol(&l, w, "cuLaunchKernel")?),
                cu_stream_create: transmute(symbol(&l, w, "cuStreamCreate")?),
                cu_stream_synchronize: transmute(symbol(&l, w, "cuStreamSynchronize")?),
                cu_event_create: transmute(symbol(&l, w, "cuEventCreate")?),
                cu_event_record: transmute(symbol(&l, w, "cuEventRecord")?),
                cu_event_synchronize: transmute(symbol(&l, w, "cuEventSynchronize")?),
                cu_event_elapsed_time: transmute(symbol(&l, w, "cuEventElapsedTime")?),
                cu_get_error_string: transmute(symbol(&l, w, "cuGetErrorString")?),
            })
        }
    }

    /// Prints what failed, with the driver's text for `r`, as mote's `fail` does.
    fn fail(&self, what: &str, r: CuResult) -> Error {
        let mut message: *const c_char = ptr::null();
        unsafe { (self.cu_get_error_string)(r, &mut message) };
        let text = if message.is_null() {
            String::from("?")
        } else {
            String::from_utf8_lossy(unsafe { CStr::from_ptr(message) }.to_bytes()).to_string()
        };
        eprintln!("cuda {}: {} ({})", what, text, r);
        Error::CudaFailed
    }

    fn check(&self, what: &str, r: CuResult) -> Result<(), Error> {
        if r != 0 {
            return Err(self.fail(what, r));
        }
        Ok(())
    }

    fn attribute(&self, what: &str, attribute: c_int, device: c_int) -> Result<c_int, Error> {
        let mut value: c_int = 0;
        self.check(what, unsafe { (self.cu_device_get_attribute)(&mut value, attribute, device) })?;
        Ok(value)
    }
}

/// What NVRTC gives, by exported name.
struct Nvrtc {
    version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int,
    create_program: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    compile_program: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    get_program_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_program_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    get_cubin_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_cubin: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    destroy_program: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
}

impl Nvrtc {
    fn open() -> Result<Nvrtc, Error> {
        let l = open_first(
            &[
                "libnvrtc.so",
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "/opt/cuda/lib64/libnvrtc.so",
                "/usr/local/cuda/lib64/libnvrtc.so",
            ],
            LIBNVRTC,
        )?;
        let w = LIBNVRTC;
        // As in `Driver::open`: each address is NVRTC's function of that name, of the field's C type.
        unsafe {
            Ok(Nvrtc {
                version: transmute(symbol(&l, w, "nvrtcVersion")?),
                create_program: transmute(symbol(&l, w, "nvrtcCreateProgram")?),
                compile_program: transmute(symbol(&l, w, "nvrtcCompileProgram")?),
                get_program_log_size: transmute(symbol(&l, w, "nvrtcGetProgramLogSize")?),
                get_program_log: transmute(symbol(&l, w, "nvrtcGetProgramLog")?),
                get_cubin_size: transmute(symbol(&l, w, "nvrtcGetCUBINSize")?),
                get_cubin: transmute(symbol(&l, w, "nvrtcGetCUBIN")?),
                destroy_program: transmute(symbol(&l, w, "nvrtcDestroyProgram")?),
            })
        }
    }
}

/// What mote kept in globals: made once by `Device::init`, and never freed.
struct Shared {
    driver: Driver,
    nvrtc: Nvrtc,
    /// `--gpu-architecture=sm_XY`, from the device's compute capability.
    arch_flag: CString,
    /// `-I` and the CUDA toolkit's include directory (for cuda_fp16.h), as NVRTC takes it.
    include_flag: CString,
    /// NVRTC's major and minor version, a part of the cache key.
    nvrtc_version: [c_int; 2],
    /// ~/.cache/moter, or `None` without a `HOME`.
    cache_dir: Option<String>,
    /// MOTE_PROFILE: the events that time a command buffer's launches.
    timing: Option<[Handle; 2]>,
    /// Bytes of device memory held through `buffer` and friends.
    allocated: AtomicUsize,
    /// A launch was refused since the last `wait`.
    failed: AtomicBool,
}

// The tables are addresses of code, the flags are not changed after `init`, and the counters are atomic.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// The device, once `Device::init` has made it.
static DEVICE: Mutex<Option<Device>> = Mutex::new(None);

#[derive(Clone, Copy)]
pub struct Device {
    shared: &'static Shared,
    ctx: Handle,
    stream: Handle,
    name_buf: [u8; 128],
    sms: usize,
    major: c_int,
    minor: c_int,
    total: usize,
    shared_optin: usize,
}

impl Device {
    /// The first device, made on the first call: later calls give the same one.
    pub fn init() -> Result<Device, Error> {
        let mut slot = DEVICE.lock().unwrap();
        if let Some(d) = *slot {
            return Ok(d);
        }
        let driver = Driver::open()?;
        let nvrtc = Nvrtc::open()?;
        driver.check("init", unsafe { (driver.cu_init)(0) })?;
        let mut dev: c_int = 0;
        driver.check("device", unsafe { (driver.cu_device_get)(&mut dev, 0) })?;
        let mut name_buf = [0u8; 128];
        driver.check("name", unsafe { (driver.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev) })?;
        let mut ctx = null();
        driver.check("context", unsafe { (driver.cu_device_primary_ctx_retain)(&mut ctx, dev) })?;
        driver.check("context", unsafe { (driver.cu_ctx_set_current)(ctx) })?;
        let mut stream = null();
        driver.check("stream", unsafe { (driver.cu_stream_create)(&mut stream, STREAM_NON_BLOCKING) })?;
        let sms = driver.attribute("sms", ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)?;
        let major = driver.attribute("major", ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)?;
        let minor = driver.attribute("minor", ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)?;
        let shared_optin = driver.attribute("shared", ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev)?;
        let mut total: usize = 0;
        driver.check("memory", unsafe { (driver.cu_device_total_mem)(&mut total, dev) })?;
        let (mut nvrtc_major, mut nvrtc_minor): (c_int, c_int) = (0, 0);
        unsafe { (nvrtc.version)(&mut nvrtc_major, &mut nvrtc_minor) };
        let arch_flag = format!("--gpu-architecture=sm_{}{}", major, minor);
        let include_flag = find_include();
        let timing = if std::env::var_os("MOTE_PROFILE").is_some() {
            let mut events = [null(), null()];
            for i in 0..2 {
                driver.check("event", unsafe { (driver.cu_event_create)(&mut events[i], 0) })?;
            }
            Some([Handle(events[0]), Handle(events[1])])
        } else {
            None
        };
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            driver,
            nvrtc,
            arch_flag: CString::new(arch_flag.into_bytes()).unwrap(),
            include_flag: CString::new(include_flag.into_bytes()).unwrap(),
            nvrtc_version: [nvrtc_major, nvrtc_minor],
            cache_dir: cache_dir(),
            timing,
            allocated: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
        }));
        let d = Device {
            shared,
            ctx: Handle(ctx),
            stream: Handle(stream),
            name_buf,
            sms: sms as usize,
            major,
            minor,
            total,
            shared_optin: shared_optin as usize,
        };
        *slot = Some(d);
        Ok(d)
    }

    fn driver(&self) -> &'static Driver {
        &self.shared.driver
    }

    /// Makes this device's context current on the calling thread: a thread other than the one that made the
    /// device has none.
    pub fn bind(&self) {
        unsafe { (self.driver().cu_ctx_set_current)(self.ctx.0) };
    }

    pub fn name(&self) -> &str {
        let mut end = 0;
        while end < self.name_buf.len() && self.name_buf[end] != 0 {
            end += 1;
        }
        std::str::from_utf8(&self.name_buf[..end]).unwrap_or("?")
    }

    /// Streaming multiprocessors, what Metal calls cores.
    pub fn cores(&self) -> usize {
        self.sms
    }

    /// CUDA has the tensor cores that the chunk family's kernels run on from Ampere on (mote: `major >= 8`); the
    /// row family is the same on all.
    pub fn matrix_units(&self) -> bool {
        self.major >= 8
    }

    /// There is no Apple GPU generation: a GPU with caching of its own, which is every one CUDA runs on.
    pub fn dynamic_caching(&self) -> bool {
        true
    }

    /// The opt-in limit of shared memory a block, in bytes.
    pub fn shared_memory_optin(&self) -> usize {
        self.shared_optin
    }

    pub fn max_buffer_length(&self) -> usize {
        self.total
    }

    /// The card's memory less what the driver keeps: what a model may take.
    pub fn recommended_max_working_set_size(&self) -> u64 {
        (self.total - RESERVE_BYTES) as u64
    }

    pub fn current_allocated_size(&self) -> usize {
        self.shared.allocated.load(Ordering::Relaxed)
    }

    /// Bytes of the card's memory not yet taken by anything.
    pub fn free_memory(&self) -> usize {
        self.bind();
        let mut free: usize = 0;
        let mut total: usize = 0;
        unsafe { (self.driver().cu_mem_get_info)(&mut free, &mut total) };
        free
    }

    /// Zero-filled device memory.
    pub fn buffer(&self, len: usize) -> Result<Buffer, Error> {
        let b = self.raw(len)?;
        let d = self.driver();
        d.check("memset", unsafe { (d.cu_memset_d8_async)(b.id, 0, b.len, self.stream.0) })?;
        d.check("memset", unsafe { (d.cu_stream_synchronize)(self.stream.0) })?;
        Ok(b)
    }

    fn raw(&self, len: usize) -> Result<Buffer, Error> {
        self.bind();
        let d = self.driver();
        let len = if len < 16 { 16 } else { len };
        let mut p: Dptr = 0;
        let r = unsafe { (d.cu_mem_alloc)(&mut p, len) };
        if r != 0 {
            if r == CUDA_ERROR_OUT_OF_MEMORY {
                return Err(Error::OutOfMemory);
            }
            return Err(d.fail("alloc", r));
        }
        self.shared.allocated.fetch_add(len, Ordering::Relaxed);
        Ok(Buffer { shared: self.shared, ctx: self.ctx, id: p, len, host: ptr::null_mut() })
    }

    /// A zeroed device buffer with a pinned copy beside it, which the host reads and writes (`bytes`, `f32s`, ..):
    /// `publish` sends what it wrote and `fetch` brings back what a kernel did.
    pub fn host_buffer(&self, len: usize) -> Result<Buffer, Error> {
        let mut b = self.buffer(len)?;
        let d = self.driver();
        let mut h = null();
        d.check("host alloc", unsafe { (d.cu_mem_host_alloc)(&mut h, b.len, 0) })?;
        b.host = h as *mut u8;
        let bytes = b.bytes_mut();
        for i in 0..bytes.len() {
            bytes[i] = 0;
        }
        Ok(b)
    }

    /// A device buffer holding `bytes` (Metal wraps them where they are; the card has memory of its own): copied
    /// through pinned staging buffers, a chunk transferring while the next is copied in.
    pub fn buffer_no_copy(&self, bytes: &[u8]) -> Result<Buffer, Error> {
        let b = self.raw(bytes.len())?;
        let mut stage = [null(), null()];
        let mut done = [null(), null()];
        let copied = self.stage_in(&b, bytes, &mut stage, &mut done);
        let d = self.driver();
        for i in 0..2 {
            if !stage[i].is_null() {
                unsafe { (d.cu_mem_free_host)(stage[i]) };
            }
        }
        copied?;
        Ok(b)
    }

    /// The copy of `buffer_no_copy`, into staging buffers that it allocates in `stage`.
    fn stage_in(&self, b: &Buffer, bytes: &[u8], stage: &mut [*mut c_void; 2], done: &mut [*mut c_void; 2]) -> Result<(), Error> {
        let d = self.driver();
        for i in 0..2 {
            d.check("stage", unsafe { (d.cu_mem_host_alloc)(&mut stage[i], STAGE_CHUNK, 0) })?;
            d.check("event", unsafe { (d.cu_event_create)(&mut done[i], EVENT_DISABLE_TIMING) })?;
        }
        let mut at: usize = 0;
        let mut i: usize = 0;
        while at < bytes.len() {
            let n = if bytes.len() - at < STAGE_CHUNK { bytes.len() - at } else { STAGE_CHUNK };
            let s = i % 2;
            if i >= 2 {
                d.check("event", unsafe { (d.cu_event_synchronize)(done[s]) })?;
            }
            // The staging buffer has STAGE_CHUNK bytes, and the event above says that its last copy is done.
            let staged = unsafe { std::slice::from_raw_parts_mut(stage[s] as *mut u8, n) };
            staged.copy_from_slice(&bytes[at..at + n]);
            let to = b.id + at as Dptr;
            d.check("copy", unsafe { (d.cu_memcpy_htod_async)(to, stage[s] as *const c_void, n, self.stream.0) })?;
            d.check("event", unsafe { (d.cu_event_record)(done[s], self.stream.0) })?;
            at += n;
            i += 1;
        }
        d.check("copy", unsafe { (d.cu_stream_synchronize)(self.stream.0) })
    }

    /// Bytes [off, off + len) of the host copy of `b` to the device, in order with the launches.
    pub fn publish(&self, b: &Buffer, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        assert!(!b.host.is_null() && off + len <= b.len, "publish: not a host buffer, or past its end");
        let from = unsafe { b.host.add(off) } as *const c_void;
        unsafe { (self.driver().cu_memcpy_htod_async)(b.id + off as Dptr, from, len, self.stream.0) };
    }

    /// Bytes [off, off + len) of the device copy of `b` to the host, in order with the launches: valid once `wait`
    /// returns.
    pub fn fetch(&self, b: &Buffer, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        assert!(!b.host.is_null() && off + len <= b.len, "fetch: not a host buffer, or past its end");
        let to = unsafe { b.host.add(off) } as *mut c_void;
        unsafe { (self.driver().cu_memcpy_dtoh_async)(to, b.id + off as Dptr, len, self.stream.0) };
    }

    /// Compiles `source` with integer preprocessor macros. `diag` receives the compiler's message on failure.
    pub fn library(&self, source: &[u8], macros: &[Macro], diag: &mut String) -> Result<Module, Error> {
        let mut text: Vec<u8> = Vec::new();
        for i in 0..macros.len() {
            text.extend_from_slice(format!("#define {} {}\n", macros[i].name, macros[i].value).as_bytes());
        }
        text.extend_from_slice(source);

        // The cache key: the source, the target and the compiler.
        let mut key = Fnv128::new();
        key.update(&text);
        key.update(self.shared.arch_flag.as_bytes());
        for i in 0..2 {
            key.update(&self.shared.nvrtc_version[i].to_le_bytes());
        }
        let hash = key.finish();
        let path = match &self.shared.cache_dir {
            Some(dir) => Some(format!("{}/{:016x}{:016x}.cubin", dir, (hash >> 64) as u64, hash as u64)),
            None => None,
        };
        let mut image: Vec<u8> = Vec::new();
        if let Some(p) = &path {
            if let Ok(cached) = std::fs::read(p.as_str()) {
                image = cached;
            }
        }
        if image.is_empty() {
            text.push(0);
            image = self.compile(&text, diag)?;
            if let Some(p) = &path {
                write_file_atomic(p, &image);
            }
        }
        self.bind();
        let d = self.driver();
        let mut module = null();
        d.check("module", unsafe { (d.cu_module_load_data)(&mut module, image.as_ptr() as *const c_void) })?;
        Ok(Module(Handle(module)))
    }

    /// The cubin of `source`, which ends with its zero byte.
    fn compile(&self, source: &[u8], diag: &mut String) -> Result<Vec<u8>, Error> {
        let n = &self.shared.nvrtc;
        let mut program = null();
        let name = b"kernel.cu\0";
        let made = unsafe {
            (n.create_program)(&mut program, source.as_ptr() as *const c_char, name.as_ptr() as *const c_char, 0, ptr::null(), ptr::null())
        };
        if made != 0 {
            return Err(Error::KernelCompileFailed);
        }
        let image = self.compile_program(program, diag);
        unsafe { (n.destroy_program)(&mut program) };
        image
    }

    fn compile_program(&self, program: *mut c_void, diag: &mut String) -> Result<Vec<u8>, Error> {
        let n = &self.shared.nvrtc;
        let options: [*const c_char; 5] = [
            self.shared.arch_flag.as_bytes_with_nul().as_ptr() as *const c_char,
            b"--std=c++17\0".as_ptr() as *const c_char,
            self.shared.include_flag.as_bytes_with_nul().as_ptr() as *const c_char,
            b"-default-device\0".as_ptr() as *const c_char,
            b"--fmad=true\0".as_ptr() as *const c_char,
        ];
        if unsafe { (n.compile_program)(program, options.len() as c_int, options.as_ptr()) } != 0 {
            let mut size: usize = 0;
            unsafe { (n.get_program_log_size)(program, &mut size) };
            let mut log = vec![0u8; size + 1];
            unsafe { (n.get_program_log)(program, log.as_mut_ptr() as *mut c_char) };
            // The log's size counts its zero byte.
            let mut end = size;
            while end > 0 && log[end - 1] == 0 {
                end -= 1;
            }
            *diag = String::from_utf8_lossy(&log[..end]).to_string();
            return Err(Error::KernelCompileFailed);
        }
        let mut size: usize = 0;
        if unsafe { (n.get_cubin_size)(program, &mut size) } != 0 || size == 0 {
            return Err(Error::KernelCompileFailed);
        }
        let mut image = vec![0u8; size];
        unsafe { (n.get_cubin)(program, image.as_mut_ptr() as *mut c_char) };
        Ok(image)
    }

    /// The function `function` of a library, with what a launch needs to know of it.
    pub fn pipeline(&self, lib: Module, function: &str) -> Result<Pipeline, Error> {
        self.bind();
        let d = self.driver();
        let name = match CString::new(function.as_bytes().to_vec()) {
            Ok(name) => name,
            Err(_) => return Err(Error::KernelFunctionMissing),
        };
        let mut f = null();
        if unsafe { (d.cu_module_get_function)(&mut f, lib.0 .0, name.as_bytes_with_nul().as_ptr() as *const c_char) } != 0 {
            return Err(Error::KernelFunctionMissing);
        }
        let mut max_threads: c_int = 0;
        d.check("attribute", unsafe { (d.cu_func_get_attribute)(&mut max_threads, FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f) })?;
        // Every buffer may be written: nothing tells the host which, and a launch is ordered after the one before.
        Ok(Pipeline { id: Handle(f), writes: u32::MAX, max_threads: max_threads as u32 })
    }

    /// `len` bytes of `to` at `to_at` = those of `from` at `from_at`, on the GPU.
    pub fn copy(&self, to: &Buffer, to_at: usize, from: &Buffer, from_at: usize, len: usize) {
        self.bind();
        let d = self.driver();
        unsafe { (d.cu_memcpy_dtod_async)(to.id + to_at as Dptr, from.id + from_at as Dptr, len, self.stream.0) };
        unsafe { (d.cu_stream_synchronize)(self.stream.0) };
    }

    /// The first `len` bytes of b = 0, on the GPU.
    pub fn zero(&self, b: &Buffer, len: usize) {
        self.bind();
        let d = self.driver();
        unsafe { (d.cu_memset_d8_async)(b.id, 0, len, self.stream.0) };
        unsafe { (d.cu_stream_synchronize)(self.stream.0) };
    }

    pub fn commands(&self) -> Commands {
        self.bind();
        Commands { shared: self.shared, stream: self.stream, func: Handle(null()), addr: [0; MAX_ARGS], set: 0, started: false }
    }

    /// `commands` whose launches may run alongside each other: the stream runs them in order, which is one way of
    /// obeying every `barrier`.
    pub fn concurrent(&self) -> Commands {
        self.commands()
    }
}

/// ~/.cache/moter, made if it isn't there. mote's folder is ~/.cache/mote; its cubins are named by another hash.
fn cache_dir() -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let dir = format!("{}/.cache/moter", home);
    // As in mote, a folder that can't be made only means that the writes fail and nothing is cached.
    let _ = std::fs::create_dir_all(dir.as_str());
    Some(dir)
}

fn file_size(path: &str) -> u64 {
    match std::fs::metadata(path) {
        Ok(m) => m.len(),
        Err(_) => 0,
    }
}

/// The CUDA toolkit's include directory (for cuda_fp16.h), as NVRTC's `-I` takes it: CUDA_PATH or else CUDA_HOME,
/// then the usual places.
fn find_include() -> String {
    let root = match std::env::var("CUDA_PATH") {
        Ok(root) => Some(root),
        Err(_) => std::env::var("CUDA_HOME").ok(),
    };
    if let Some(root) = root {
        if file_size(&format!("{}/include/cuda_fp16.h", root)) > 0 {
            return format!("-I{}/include", root);
        }
    }
    let candidates = ["/opt/cuda/include", "/usr/local/cuda/include", "/usr/include", "/usr/lib/cuda/include"];
    for i in 0..candidates.len() {
        if file_size(&format!("{}/cuda_fp16.h", candidates[i])) > 0 {
            return format!("-I{}", candidates[i]);
        }
    }
    String::from("-I/opt/cuda/include")
}

/// Writes `bytes` to a file beside `path` and renames it there, so a reader never sees half a file. Errors only
/// mean that nothing is cached.
fn write_file_atomic(path: &str, bytes: &[u8]) {
    let tmp = format!("{}.{}.tmp", path, std::process::id());
    if std::fs::write(tmp.as_str(), bytes).is_err() {
        let _ = std::fs::remove_file(tmp.as_str());
        return;
    }
    if std::fs::rename(tmp.as_str(), path).is_err() {
        let _ = std::fs::remove_file(tmp.as_str());
    }
}

/// FNV-1a with 128 bits, the cache key. mote used Zig's Wyhash, which Rattle's library doesn't have.
struct Fnv128 {
    state: u128,
}

impl Fnv128 {
    const OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
    const PRIME: u128 = 0x0000000001000000000000000000013b;

    fn new() -> Fnv128 {
        Fnv128 { state: Fnv128::OFFSET }
    }

    fn update(&mut self, bytes: &[u8]) {
        for i in 0..bytes.len() {
            self.state = (self.state ^ bytes[i] as u128).wrapping_mul(Fnv128::PRIME);
        }
    }

    fn finish(&self) -> u128 {
        self.state
    }
}

/// A compiled library (a CUDA module). It lives as long as the process, as in mote.
#[derive(Clone, Copy)]
pub struct Module(Handle);

/// Device memory, and for a `host_buffer` a pinned copy beside it. It is freed on drop, which has to come after its
/// last launch has finished.
pub struct Buffer {
    shared: &'static Shared,
    /// The device's context, which `drop` makes current: a drop may come on any thread.
    ctx: Handle,
    id: Dptr,
    len: usize,
    /// The pinned copy, or null.
    host: *mut u8,
}

// The pinned copy is the buffer's own, and lent only through `&self` and `&mut self`.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }

    /// The device address.
    pub fn address(&self) -> Dptr {
        self.id
    }

    /// What `==` on two buffers asks: the same device memory.
    pub fn key(&self) -> usize {
        self.id as usize
    }

    /// Whether this is a `host_buffer`.
    pub fn has_host_copy(&self) -> bool {
        !self.host.is_null()
    }

    /// The host copy of a `host_buffer`.
    pub fn bytes(&self) -> &[u8] {
        assert!(!self.host.is_null(), "not a host buffer");
        unsafe { std::slice::from_raw_parts(self.host, self.len) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(!self.host.is_null(), "not a host buffer");
        unsafe { std::slice::from_raw_parts_mut(self.host, self.len) }
    }

    /// The host copy as values of `T`, which cuMemHostAlloc aligns to a page. Zig's `as(T)`.
    fn view<T: Copy>(&self) -> &[T] {
        assert!(!self.host.is_null(), "not a host buffer");
        unsafe { std::slice::from_raw_parts(self.host as *const T, self.len / std::mem::size_of::<T>()) }
    }

    fn view_mut<T: Copy>(&mut self) -> &mut [T] {
        assert!(!self.host.is_null(), "not a host buffer");
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut T, self.len / std::mem::size_of::<T>()) }
    }

    pub fn f32s(&self) -> &[f32] {
        self.view::<f32>()
    }

    pub fn f32s_mut(&mut self) -> &mut [f32] {
        self.view_mut::<f32>()
    }

    pub fn u32s(&self) -> &[u32] {
        self.view::<u32>()
    }

    pub fn u32s_mut(&mut self) -> &mut [u32] {
        self.view_mut::<u32>()
    }

    pub fn i32s(&self) -> &[i32] {
        self.view::<i32>()
    }

    pub fn i32s_mut(&mut self) -> &mut [i32] {
        self.view_mut::<i32>()
    }

    /// Halfs, as their bits: Rattle has no `f16`.
    pub fn u16s(&self) -> &[u16] {
        self.view::<u16>()
    }

    pub fn u16s_mut(&mut self) -> &mut [u16] {
        self.view_mut::<u16>()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let d = &self.shared.driver;
        unsafe { (d.cu_ctx_set_current)(self.ctx.0) };
        if !self.host.is_null() {
            unsafe { (d.cu_mem_free_host)(self.host as *mut c_void) };
        }
        unsafe { (d.cu_mem_free)(self.id) };
        self.shared.allocated.fetch_sub(self.len, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy)]
pub struct Pipeline {
    id: Handle,
    /// The buffer indices its function may write, a bit each.
    pub writes: u32,
    pub max_threads: u32,
}

impl Pipeline {
    pub fn max_threads(&self) -> usize {
        self.max_threads as usize
    }
}

/// A pipeline and its grid, ready to dispatch (mote's kernels.zig `Launch`, here so that `Commands::launch` can
/// take it).
#[derive(Clone, Copy)]
pub struct Launch {
    pub pipeline: Pipeline,
    pub groups: [usize; 3],
    pub group: [usize; 3],
}

/// A grid size as the driver takes it. Zig's `@intCast` panics where it doesn't fit, and so does this.
fn dim(value: usize) -> c_uint {
    assert!(value <= u32::MAX as usize, "grid size {} doesn't fit a c_uint", value);
    value as c_uint
}

/// Launches on a stream, in order.
pub struct Commands {
    shared: &'static Shared,
    stream: Handle,
    func: Handle,
    addr: [Dptr; MAX_ARGS],
    set: u32,
    started: bool,
}

impl Commands {
    pub fn set_pipeline(&mut self, p: Pipeline) {
        self.func = p.id;
        self.set = 0;
    }

    pub fn set_buffer(&mut self, b: &Buffer, offset: usize, index: usize) {
        self.addr[index] = b.id + offset as Dptr;
        self.set |= 1u32 << index;
    }

    /// `groups` blocks of `group` threads each, per axis.
    pub fn dispatch(&mut self, groups: [usize; 3], group: [usize; 3]) {
        let d = &self.shared.driver;
        if let Some(ev) = self.shared.timing {
            if !self.started {
                self.started = true;
                unsafe { (d.cu_event_record)(ev[0].0, self.stream.0) };
            }
        }
        let mut args: [Dptr; MAX_ARGS] = [0; MAX_ARGS];
        let mut n = 0;
        let mut bits = self.set;
        while bits != 0 {
            args[n] = self.addr[bits.trailing_zeros() as usize];
            n += 1;
            bits &= bits - 1;
        }
        // cuLaunchKernel takes the address of each argument.
        let mut ptrs: [*mut c_void; MAX_ARGS] = [null(); MAX_ARGS];
        let base = args.as_mut_ptr();
        for i in 0..n {
            ptrs[i] = unsafe { base.add(i) } as *mut c_void;
        }
        let r = unsafe {
            (d.cu_launch_kernel)(
                self.func.0,
                dim(groups[0]),
                dim(groups[1]),
                dim(groups[2]),
                dim(group[0]),
                dim(group[1]),
                dim(group[2]),
                0,
                self.stream.0,
                ptrs.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if r != 0 {
            d.fail("launch", r);
            self.shared.failed.store(true, Ordering::Relaxed);
        }
    }

    /// The launches after this one wait for those before it: the stream's order already says so.
    pub fn barrier(&mut self) {}

    pub fn launch(&mut self, l: &Launch) {
        self.set_pipeline(l.pipeline);
        self.dispatch(l.groups, l.group);
    }

    /// The launches so far are all there is to run.
    pub fn commit(&mut self) {
        if let Some(ev) = self.shared.timing {
            unsafe { (self.shared.driver.cu_event_record)(ev[1].0, self.stream.0) };
        }
    }

    /// The seconds the GPU took over the launches (MOTE_PROFILE), once `wait` has returned.
    pub fn gpu_seconds(&self) -> f64 {
        let ev = match self.shared.timing {
            Some(ev) => ev,
            None => return 0.0,
        };
        let mut ms: f32 = 0.0;
        unsafe { (self.shared.driver.cu_event_elapsed_time)(&mut ms, ev[0].0, ev[1].0) };
        ms as f64 / 1000.0
    }

    pub fn wait(&self) -> Result<(), Error> {
        self.shared.driver.check("stream", unsafe { (self.shared.driver.cu_stream_synchronize)(self.stream.0) })?;
        if self.shared.failed.swap(false, Ordering::Relaxed) {
            return Err(Error::GpuCommandFailed);
        }
        Ok(())
    }
}
