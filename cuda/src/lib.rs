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
//! - The driver's and NVRTC's functions are called through C (`c/cuda.c`), which keeps their table: a proved crate
//!   can't call through a function pointer (FFI README, "What is proved"). Every import is in `c.rt`, with its
//!   contract. Handles are integers, and a buffer's memory is a `Memory` that C reads.
//! - `copy`, `zero`, `publish` and `fetch` panic on a range past the buffer's end, where mote's GPU wrote past it.
//! - A pipeline that //kernels gives a footprint (the bytes its kernel touches in each bound buffer) launches only if
//!   each bound buffer has that room (`Commands::dispatch_within`, proved). Others launch as in mote
//!   (`unstated.rs`, unproved).
//! - Metal's `Pool` and `release` do nothing on CUDA, so they are left out.


mod c;
mod launch;
mod unstated;

use std::ffi::{c_int, c_uint};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

pub use launch::{Footprint, MAX_ARGS};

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

/// Memory kept back from the card for what the driver and the kernels' modules take: the working set is the rest.
const RESERVE_BYTES: usize = 768 << 20;
/// The staging buffers of `buffer_no_copy`.
const STAGE_CHUNK: usize = 32 << 20;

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

/// A handle that the driver or NVRTC gives (a context, stream, event, module or function), or 0 for none. Each is
/// used from any thread, as mote does: the driver's handles may be. Only this crate makes one, from a call's result,
/// which the imports' axioms rest on.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Handle(usize);

/// Prints what failed, with the driver's text for `r`, as mote's `fail` does.
fn fail(what: &str, r: CuResult) -> Error {
    let mut text = [0u8; 1024];
    let n = c::moter_cu_error_string(r, &mut text);
    let message = if n < 0 { String::from("?") } else { String::from_utf8_lossy(&text[..n as usize]).to_string() };
    eprintln!("cuda {}: {} ({})", what, message, r);
    Error::CudaFailed
}

fn check(what: &str, r: CuResult) -> Result<(), Error> {
    if r != 0 {
        return Err(fail(what, r));
    }
    Ok(())
}

fn attribute(what: &str, attribute: c_int, device: c_int) -> Result<c_int, Error> {
    let mut value: c_int = 0;
    check(what, c::moter_cu_device_get_attribute(&mut value, attribute, device))?;
    Ok(value)
}

/// What mote kept in globals: made once by `Device::init`, and never freed.
struct Shared {
    /// `--gpu-architecture=sm_XY`, from the device's compute capability.
    arch_flag: String,
    /// `-I` and the CUDA toolkit's include directory (for cuda_fp16.h), as NVRTC takes it.
    include_flag: String,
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
        if c::moter_cuda_open() != 0 {
            return Err(Error::NoCudaDevice);
        }
        check("init", c::moter_cu_init(0))?;
        let mut dev: c_int = 0;
        check("device", c::moter_cu_device_get(&mut dev, 0))?;
        let mut name_buf = [0u8; 128];
        check("name", c::moter_cu_device_get_name(&mut name_buf, dev))?;
        let mut ctx: usize = 0;
        check("context", c::moter_cu_primary_ctx_retain(&mut ctx, dev))?;
        check("context", c::moter_cu_ctx_set_current(ctx))?;
        let mut stream: usize = 0;
        check("stream", c::moter_cu_stream_create(&mut stream, STREAM_NON_BLOCKING))?;
        let sms = attribute("sms", ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)?;
        let major = attribute("major", ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)?;
        let minor = attribute("minor", ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)?;
        let shared_optin = attribute("shared", ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev)?;
        let mut total: usize = 0;
        check("memory", c::moter_cu_device_total_mem(&mut total, dev))?;
        let (mut nvrtc_major, mut nvrtc_minor): (c_int, c_int) = (0, 0);
        c::moter_nvrtc_version(&mut nvrtc_major, &mut nvrtc_minor);
        let arch_flag = format!("--gpu-architecture=sm_{}{}", major, minor);
        let include_flag = find_include();
        let timing = if std::env::var_os("MOTE_PROFILE").is_some() {
            let mut events: [usize; 2] = [0, 0];
            for i in 0..2 {
                check("event", c::moter_cu_event_create(&mut events[i], 0))?;
            }
            Some([Handle(events[0]), Handle(events[1])])
        } else {
            None
        };
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            arch_flag,
            include_flag,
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

    /// Makes this device's context current on the calling thread: a thread other than the one that made the
    /// device has none.
    pub fn bind(&self) {
        c::moter_cu_ctx_set_current(self.ctx.0);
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
        c::moter_cu_mem_get_info(&mut free, &mut total);
        free
    }

    /// Zero-filled device memory.
    pub fn buffer(&self, len: usize) -> Result<Buffer, Error> {
        let b = self.raw(len)?;
        check("memset", c::moter_cu_memset(&b.mem, 0, b.mem.len, self.stream.0))?;
        check("memset", c::moter_cu_stream_synchronize(self.stream.0))?;
        Ok(b)
    }

    fn raw(&self, len: usize) -> Result<Buffer, Error> {
        self.bind();
        let len = if len < 16 { 16 } else { len };
        let mut p: Dptr = 0;
        let r = c::moter_cu_mem_alloc(&mut p, len);
        if r != 0 {
            if r == CUDA_ERROR_OUT_OF_MEMORY {
                return Err(Error::OutOfMemory);
            }
            return Err(fail("alloc", r));
        }
        self.shared.allocated.fetch_add(len, Ordering::Relaxed);
        Ok(Buffer { shared: self.shared, ctx: self.ctx, mem: Memory { id: p, len, host: 0 } })
    }

    /// A zeroed device buffer with a pinned copy beside it, which the host reads and writes (`bytes`, `f32s`, ..):
    /// `publish` sends what it wrote and `fetch` brings back what a kernel did.
    pub fn host_buffer(&self, len: usize) -> Result<Buffer, Error> {
        let mut b = self.buffer(len)?;
        // The host copy is zeroed by C.
        check("host alloc", c::moter_cu_host_alloc(&mut b.mem))?;
        Ok(b)
    }

    /// A device buffer holding `bytes` (Metal wraps them where they are; the card has memory of its own): copied
    /// through pinned staging buffers, a chunk transferring while the next is copied in.
    pub fn buffer_no_copy(&self, bytes: &[u8]) -> Result<Buffer, Error> {
        let b = self.raw(bytes.len())?;
        self.upload(&b, bytes)?;
        Ok(b)
    }

    /// `buffer_no_copy` of `len` bytes, of which `bytes` are the first and zeros the rest: the tail of a mapping's
    /// last page, which reads as zeros past the file's end.
    pub fn buffer_no_copy_padded(&self, bytes: &[u8], len: usize) -> Result<Buffer, Error> {
        assert!(bytes.len() <= len, "buffer_no_copy_padded: more bytes than the buffer holds");
        let b = self.raw(len)?;
        if len > bytes.len() {
            // In order before the upload's copies, on the same stream.
            check("memset", c::moter_cu_memset(&b.mem, 0, b.mem.len, self.stream.0))?;
        }
        self.upload(&b, bytes)?;
        Ok(b)
    }

    fn upload(&self, b: &Buffer, bytes: &[u8]) -> Result<(), Error> {
        let mut what: c_int = 0;
        let r = c::moter_cu_upload(&b.mem, bytes, STAGE_CHUNK, self.stream.0, &mut what);
        if r != 0 {
            return Err(fail(if what == 0 { "stage" } else if what == 1 { "event" } else { "copy" }, r));
        }
        Ok(())
    }

    /// Bytes [off, off + len) of the host copy of `b` to the device, in order with the launches.
    pub fn publish(&self, b: &Buffer, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        assert!(b.mem.host != 0 && off <= b.mem.len && len <= b.mem.len - off, "publish: not a host buffer, or past its end");
        c::moter_cu_publish(&b.mem, off, len, self.stream.0);
    }

    /// Bytes [off, off + len) of the device copy of `b` to the host, in order with the launches: valid once `wait`
    /// returns.
    pub fn fetch(&self, b: &Buffer, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        assert!(b.mem.host != 0 && off <= b.mem.len && len <= b.mem.len - off, "fetch: not a host buffer, or past its end");
        c::moter_cu_fetch(&b.mem, off, len, self.stream.0);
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
            image = self.compile(&text, diag)?;
            if let Some(p) = &path {
                write_file_atomic(p, &image);
            }
        }
        self.bind();
        let mut module: usize = 0;
        check("module", c::moter_cu_module_load(&mut module, &image))?;
        Ok(Module(Handle(module)))
    }

    /// The cubin of `source` (C adds its zero byte).
    fn compile(&self, source: &[u8], diag: &mut String) -> Result<Vec<u8>, Error> {
        let mut program: usize = 0;
        if c::moter_nvrtc_create(&mut program, source) != 0 {
            return Err(Error::KernelCompileFailed);
        }
        let image = self.compile_program(program, diag);
        c::moter_nvrtc_destroy(&mut program);
        image
    }

    fn compile_program(&self, program: usize, diag: &mut String) -> Result<Vec<u8>, Error> {
        if c::moter_nvrtc_compile(program, self.shared.arch_flag.as_bytes(), self.shared.include_flag.as_bytes()) != 0 {
            let mut size: usize = 0;
            c::moter_nvrtc_log_size(program, &mut size);
            let mut log = vec![0u8; size + 1];
            c::moter_nvrtc_log(program, &mut log);
            // The log's size counts its zero byte.
            let mut end = size;
            while end > 0 && log[end - 1] == 0 {
                end -= 1;
            }
            *diag = String::from_utf8_lossy(&log[..end]).to_string();
            return Err(Error::KernelCompileFailed);
        }
        let mut size: usize = 0;
        if c::moter_nvrtc_cubin_size(program, &mut size) != 0 || size == 0 {
            return Err(Error::KernelCompileFailed);
        }
        let mut image = vec![0u8; size];
        c::moter_nvrtc_cubin(program, &mut image);
        Ok(image)
    }

    /// The function `function` of a library, with what a launch needs to know of it. `footprint` is what its
    /// kernel touches, as //kernels states it, or `None` where nothing states it.
    pub fn pipeline(&self, lib: Module, function: &str, footprint: Option<Footprint>) -> Result<Pipeline, Error> {
        self.bind();
        let name = function.as_bytes();
        for i in 0..name.len() {
            if name[i] == 0 {
                return Err(Error::KernelFunctionMissing);
            }
        }
        let mut f: usize = 0;
        if c::moter_cu_module_get_function(&mut f, lib.0 .0, name) != 0 {
            return Err(Error::KernelFunctionMissing);
        }
        let mut max_threads: c_int = 0;
        check("attribute", c::moter_cu_func_get_attribute(&mut max_threads, FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f))?;
        // Every buffer may be written: nothing tells the host which, and a launch is ordered after the one before.
        Ok(Pipeline { id: Handle(f), writes: u32::MAX, max_threads: max_threads as u32, footprint })
    }

    /// `len` bytes of `to` at `to_at` = those of `from` at `from_at`, on the GPU.
    pub fn copy(&self, to: &Buffer, to_at: usize, from: &Buffer, from_at: usize, len: usize) {
        assert!(to_at <= to.mem.len && len <= to.mem.len - to_at && from_at <= from.mem.len && len <= from.mem.len - from_at, "copy: past a buffer's end");
        self.bind();
        c::moter_cu_copy(&to.mem, to_at, &from.mem, from_at, len, self.stream.0);
        c::moter_cu_stream_synchronize(self.stream.0);
    }

    /// The first `len` bytes of b = 0, on the GPU.
    pub fn zero(&self, b: &Buffer, len: usize) {
        assert!(len <= b.mem.len, "zero: past the buffer's end");
        self.bind();
        c::moter_cu_memset(&b.mem, 0, len, self.stream.0);
        c::moter_cu_stream_synchronize(self.stream.0);
    }

    pub fn commands(&self) -> Commands {
        self.bind();
        Commands {
            shared: self.shared,
            stream: self.stream,
            func: Handle(0),
            footprint: None,
            addr: [0; MAX_ARGS],
            room: [0; MAX_ARGS],
            set: 0,
            started: false,
        }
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

/// What C reads of a buffer: device memory that `moter_cu_mem_alloc` gave, its length, and the pinned host copy
/// that `moter_cu_host_alloc` gave, or 0. Only this crate sets the fields, from those results.
#[repr(C)]
struct Memory {
    id: Dptr,
    len: usize,
    host: usize,
}

/// Views of a host copy, as C returns them: one field, a slice.
#[repr(C)]
struct U8s<'a> {
    values: &'a [u8],
}
#[repr(C)]
struct U8sMut<'a> {
    values: &'a mut [u8],
}
#[repr(C)]
struct F32s<'a> {
    values: &'a [f32],
}
#[repr(C)]
struct F32sMut<'a> {
    values: &'a mut [f32],
}
#[repr(C)]
struct U32s<'a> {
    values: &'a [u32],
}
#[repr(C)]
struct U32sMut<'a> {
    values: &'a mut [u32],
}
#[repr(C)]
struct I32s<'a> {
    values: &'a [i32],
}
#[repr(C)]
struct I32sMut<'a> {
    values: &'a mut [i32],
}
#[repr(C)]
struct U16s<'a> {
    values: &'a [u16],
}
#[repr(C)]
struct U16sMut<'a> {
    values: &'a mut [u16],
}

/// Device memory, and for a `host_buffer` a pinned copy beside it. It is freed on drop, which has to come after its
/// last launch has finished.
pub struct Buffer {
    shared: &'static Shared,
    /// The device's context, which `drop` makes current: a drop may come on any thread.
    ctx: Handle,
    mem: Memory,
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.mem.len
    }

    /// The device address.
    pub fn address(&self) -> Dptr {
        self.mem.id
    }

    /// What `==` on two buffers asks: the same device memory.
    pub fn key(&self) -> usize {
        self.mem.id as usize
    }

    /// Whether this is a `host_buffer`.
    pub fn has_host_copy(&self) -> bool {
        self.mem.host != 0
    }

    /// The host copy of a `host_buffer`.
    pub fn bytes(&self) -> &[u8] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_u8s(&self.mem, 1) }.values
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_u8s_mut(&mut self.mem, 1) }.values
    }

    /// The host copy as values, which cuMemHostAlloc aligns to a page. Zig's `as(T)`.
    pub fn f32s(&self) -> &[f32] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_f32s(&self.mem, 4) }.values
    }

    pub fn f32s_mut(&mut self) -> &mut [f32] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_f32s_mut(&mut self.mem, 4) }.values
    }

    pub fn u32s(&self) -> &[u32] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_u32s(&self.mem, 4) }.values
    }

    pub fn u32s_mut(&mut self) -> &mut [u32] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_u32s_mut(&mut self.mem, 4) }.values
    }

    pub fn i32s(&self) -> &[i32] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_i32s(&self.mem, 4) }.values
    }

    pub fn i32s_mut(&mut self) -> &mut [i32] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_i32s_mut(&mut self.mem, 4) }.values
    }

    /// Halfs, as their bits: Rattle has no `f16`.
    pub fn u16s(&self) -> &[u16] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_u16s(&self.mem, 2) }.values
    }

    pub fn u16s_mut(&mut self) -> &mut [u16] {
        assert!(self.mem.host != 0, "not a host buffer");
        unsafe { c::host_u16s_mut(&mut self.mem, 2) }.values
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        c::moter_cu_ctx_set_current(self.ctx.0);
        c::moter_cu_host_free(&self.mem);
        c::moter_cu_mem_free(&self.mem);
        self.shared.allocated.fetch_sub(self.mem.len, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy)]
pub struct Pipeline {
    id: Handle,
    /// The buffer indices its function may write, a bit each.
    pub writes: u32,
    max_threads: u32,
    /// What its kernel touches, if //kernels states it.
    footprint: Option<Footprint>,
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
    footprint: Option<Footprint>,
    /// The device address bound at each index, and the bytes from there to the end of its buffer.
    addr: [Dptr; MAX_ARGS],
    room: [u64; MAX_ARGS],
    set: u32,
    started: bool,
}

impl Commands {
    pub fn set_pipeline(&mut self, p: Pipeline) {
        self.func = p.id;
        self.footprint = p.footprint;
        self.set = 0;
        self.room = [0; MAX_ARGS];
    }

    /// Binds `b` from `offset` on at `index`. An offset past its end leaves no room there.
    pub fn set_buffer(&mut self, b: &Buffer, offset: usize, index: usize) {
        self.addr[index] = b.mem.id + offset as Dptr;
        self.room[index] = if offset <= b.mem.len { (b.mem.len - offset) as u64 } else { 0 };
        self.set |= 1u32 << index;
    }

    /// The device addresses of the buffers set, in the order of their indices: a launch's arguments.
    fn args(&self) -> ([Dptr; MAX_ARGS], usize) {
        let mut args: [Dptr; MAX_ARGS] = [0; MAX_ARGS];
        let mut n = 0;
        let mut bits = self.set;
        while bits != 0 {
            args[n] = self.addr[bits.trailing_zeros() as usize];
            n += 1;
            bits &= bits - 1;
        }
        (args, n)
    }

    /// The first launch since `commit` starts the profile's clock.
    fn start_timing(&mut self) {
        if let Some(ev) = self.shared.timing {
            if !self.started {
                self.started = true;
                c::moter_cu_event_record(ev[0].0, self.stream.0);
            }
        }
    }

    /// Notes a launch that the driver or the footprint refused: `wait` then fails.
    fn refused(&self) {
        self.shared.failed.store(true, Ordering::Relaxed);
    }

    /// The launches after this one wait for those before it: the stream's order already says so.
    pub fn barrier(&mut self) {}

    /// The launches so far are all there is to run.
    pub fn commit(&mut self) {
        if let Some(ev) = self.shared.timing {
            c::moter_cu_event_record(ev[1].0, self.stream.0);
        }
    }

    /// The seconds the GPU took over the launches (MOTE_PROFILE), once `wait` has returned.
    pub fn gpu_seconds(&self) -> f64 {
        let ev = match self.shared.timing {
            Some(ev) => ev,
            None => return 0.0,
        };
        let mut ms: f32 = 0.0;
        c::moter_cu_event_elapsed_time(&mut ms, ev[0].0, ev[1].0);
        ms as f64 / 1000.0
    }

    pub fn wait(&self) -> Result<(), Error> {
        check("stream", c::moter_cu_stream_synchronize(self.stream.0))?;
        if self.shared.failed.swap(false, Ordering::Relaxed) {
            return Err(Error::GpuCommandFailed);
        }
        Ok(())
    }
}
