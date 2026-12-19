// The CUDA driver API and NVRTC for //cuda, opened with dlopen on the first call of moter_cuda_open, as mote's
// cuda.zig did. Rattle can't call through a function pointer in a proved crate (FFI README, "What is proved"), so
// the table of each library's functions is here, and each function below is one import of cuda/src/c.rt.
//
// Each function takes what Rattle can pass: numbers, handles as integers, references and slices (an address and a
// length). Where the driver or NVRTC would write or read host memory, the function checks that the slice or the
// buffer has the room, and refuses (CUDA_ERROR_INVALID_VALUE) where it hasn't. The contracts in c.rt are axioms of
// every program above //cuda (TRUST.md).

#include <dlfcn.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef unsigned long long CUdeviceptr;

// CUDA_ERROR_INVALID_VALUE: what a refused call returns.
#define REFUSED 1

// cuda::Memory: device memory, its length, and the pinned host copy of a host_buffer (0 for none).
struct moter_memory {
    CUdeviceptr id;
    size_t len;
    uintptr_t host;
};

// A Rattle `&[T]` or `&mut [T]` as a field: its address, then its length.
struct moter_slice {
    void *start;
    size_t len;
};

static struct {
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGet)(int *, int);
    CUresult (*cuDeviceGetName)(char *, int, int);
    CUresult (*cuDeviceGetAttribute)(int *, int, int);
    CUresult (*cuDeviceTotalMem)(size_t *, int);
    CUresult (*cuDevicePrimaryCtxRetain)(void **, int);
    CUresult (*cuCtxSetCurrent)(void *);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuMemHostAlloc)(void **, size_t, unsigned);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, void *);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, void *);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, void *);
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, void *);
    CUresult (*cuModuleLoadData)(void **, const void *);
    CUresult (*cuModuleGetFunction)(void **, void *, const char *);
    CUresult (*cuFuncGetAttribute)(int *, int, void *);
    CUresult (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *,
                               void **, void **);
    CUresult (*cuStreamCreate)(void **, unsigned);
    CUresult (*cuStreamSynchronize)(void *);
    CUresult (*cuEventCreate)(void **, unsigned);
    CUresult (*cuEventRecord)(void *, void *);
    CUresult (*cuEventSynchronize)(void *);
    CUresult (*cuEventElapsedTime)(float *, void *, void *);
    CUresult (*cuGetErrorString)(CUresult, const char **);
} cu;

static struct {
    int (*version)(int *, int *);
    int (*create_program)(void **, const char *, const char *, int, const char *const *, const char *const *);
    int (*compile_program)(void *, int, const char *const *);
    int (*get_program_log_size)(void *, size_t *);
    int (*get_program_log)(void *, char *);
    int (*get_cubin_size)(void *, size_t *);
    int (*get_cubin)(void *, char *);
    int (*destroy_program)(void **);
} nvrtc;

// The first of `names` that the loader opens, or NULL after mote's message.
static void *open_first(const char *const *names, size_t count, const char *what) {
    for (size_t i = 0; i < count; i++) {
        void *library = dlopen(names[i], RTLD_NOW);
        if (library) {
            return library;
        }
    }
    fprintf(stderr, "%s: not found (looked for %s); is the NVIDIA driver installed?\n", what, names[0]);
    return NULL;
}

// `*to` = the symbol `name` of `library`, or 0 after mote's message.
static int find(void *library, const char *what, const char *name, void *to) {
    void *address = dlsym(library, name);
    if (!address) {
        fprintf(stderr, "%s: no symbol %s\n", what, name);
        return 0;
    }
    memcpy(to, &address, sizeof address);
    return 1;
}

#define FIND(lib, what, field, name) \
    if (!find(lib, what, name, &field)) return -1

// Opens libcuda and NVRTC and finds each function. 0, or -1 after the message that says what is missing. The
// libraries are never closed, so the addresses stay valid.
int moter_cuda_open(void) {
    static const char *const cuda_names[] = {"libcuda.so.1", "libcuda.so"};
    static const char *const nvrtc_names[] = {
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/opt/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so",
    };
    const char *w = "libcuda";
    void *l = open_first(cuda_names, 2, w);
    if (!l) return -1;
    FIND(l, w, cu.cuInit, "cuInit");
    FIND(l, w, cu.cuDeviceGet, "cuDeviceGet");
    FIND(l, w, cu.cuDeviceGetName, "cuDeviceGetName");
    FIND(l, w, cu.cuDeviceGetAttribute, "cuDeviceGetAttribute");
    FIND(l, w, cu.cuDeviceTotalMem, "cuDeviceTotalMem_v2");
    FIND(l, w, cu.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    FIND(l, w, cu.cuCtxSetCurrent, "cuCtxSetCurrent");
    FIND(l, w, cu.cuMemAlloc, "cuMemAlloc_v2");
    FIND(l, w, cu.cuMemFree, "cuMemFree_v2");
    FIND(l, w, cu.cuMemGetInfo, "cuMemGetInfo_v2");
    FIND(l, w, cu.cuMemHostAlloc, "cuMemHostAlloc");
    FIND(l, w, cu.cuMemFreeHost, "cuMemFreeHost");
    FIND(l, w, cu.cuMemsetD8Async, "cuMemsetD8Async");
    FIND(l, w, cu.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
    FIND(l, w, cu.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
    FIND(l, w, cu.cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2");
    FIND(l, w, cu.cuModuleLoadData, "cuModuleLoadData");
    FIND(l, w, cu.cuModuleGetFunction, "cuModuleGetFunction");
    FIND(l, w, cu.cuFuncGetAttribute, "cuFuncGetAttribute");
    FIND(l, w, cu.cuLaunchKernel, "cuLaunchKernel");
    FIND(l, w, cu.cuStreamCreate, "cuStreamCreate");
    FIND(l, w, cu.cuStreamSynchronize, "cuStreamSynchronize");
    FIND(l, w, cu.cuEventCreate, "cuEventCreate");
    FIND(l, w, cu.cuEventRecord, "cuEventRecord");
    FIND(l, w, cu.cuEventSynchronize, "cuEventSynchronize");
    FIND(l, w, cu.cuEventElapsedTime, "cuEventElapsedTime");
    FIND(l, w, cu.cuGetErrorString, "cuGetErrorString");
    w = "libnvrtc (the CUDA toolkit)";
    l = open_first(nvrtc_names, 5, w);
    if (!l) return -1;
    FIND(l, w, nvrtc.version, "nvrtcVersion");
    FIND(l, w, nvrtc.create_program, "nvrtcCreateProgram");
    FIND(l, w, nvrtc.compile_program, "nvrtcCompileProgram");
    FIND(l, w, nvrtc.get_program_log_size, "nvrtcGetProgramLogSize");
    FIND(l, w, nvrtc.get_program_log, "nvrtcGetProgramLog");
    FIND(l, w, nvrtc.get_cubin_size, "nvrtcGetCUBINSize");
    FIND(l, w, nvrtc.get_cubin, "nvrtcGetCUBIN");
    FIND(l, w, nvrtc.destroy_program, "nvrtcDestroyProgram");
    return 0;
}

static void *handle(uintptr_t h) { return (void *)h; }

// The driver's text for `r`, as much as `text` holds: its length, or -1 if the driver has none.
long moter_cu_error_string(CUresult r, uint8_t *text, size_t len) {
    const char *message = NULL;
    cu.cuGetErrorString(r, &message);
    if (!message) return -1;
    size_t n = strlen(message);
    if (n > len) n = len;
    memcpy(text, message, n);
    return (long)n;
}

CUresult moter_cu_init(unsigned flags) { return cu.cuInit(flags); }

CUresult moter_cu_device_get(int *device, int ordinal) { return cu.cuDeviceGet(device, ordinal); }

CUresult moter_cu_device_get_name(uint8_t *name, size_t len, int device) {
    return cu.cuDeviceGetName((char *)name, len > INT_MAX ? INT_MAX : (int)len, device);
}

CUresult moter_cu_device_get_attribute(int *value, int attribute, int device) {
    return cu.cuDeviceGetAttribute(value, attribute, device);
}

CUresult moter_cu_device_total_mem(size_t *bytes, int device) { return cu.cuDeviceTotalMem(bytes, device); }

CUresult moter_cu_primary_ctx_retain(uintptr_t *ctx, int device) {
    void *c = NULL;
    CUresult r = cu.cuDevicePrimaryCtxRetain(&c, device);
    *ctx = (uintptr_t)c;
    return r;
}

CUresult moter_cu_ctx_set_current(uintptr_t ctx) { return cu.cuCtxSetCurrent(handle(ctx)); }

CUresult moter_cu_stream_create(uintptr_t *stream, unsigned flags) {
    void *s = NULL;
    CUresult r = cu.cuStreamCreate(&s, flags);
    *stream = (uintptr_t)s;
    return r;
}

CUresult moter_cu_stream_synchronize(uintptr_t stream) { return cu.cuStreamSynchronize(handle(stream)); }

CUresult moter_cu_event_create(uintptr_t *event, unsigned flags) {
    void *e = NULL;
    CUresult r = cu.cuEventCreate(&e, flags);
    *event = (uintptr_t)e;
    return r;
}

CUresult moter_cu_event_record(uintptr_t event, uintptr_t stream) {
    return cu.cuEventRecord(handle(event), handle(stream));
}

CUresult moter_cu_event_synchronize(uintptr_t event) { return cu.cuEventSynchronize(handle(event)); }

CUresult moter_cu_event_elapsed_time(float *ms, uintptr_t start, uintptr_t end) {
    return cu.cuEventElapsedTime(ms, handle(start), handle(end));
}

CUresult moter_cu_mem_get_info(size_t *free, size_t *total) { return cu.cuMemGetInfo(free, total); }

CUresult moter_cu_mem_alloc(CUdeviceptr *p, size_t len) { return cu.cuMemAlloc(p, len); }

CUresult moter_cu_mem_free(const struct moter_memory *m) { return cu.cuMemFree(m->id); }

// Pinned host memory of `len` bytes, zeroed, as the host copy of `m`.
CUresult moter_cu_host_alloc(struct moter_memory *m) {
    void *h = NULL;
    CUresult r = cu.cuMemHostAlloc(&h, m->len, 0);
    if (r == 0) {
        memset(h, 0, m->len);
        m->host = (uintptr_t)h;
    }
    return r;
}

CUresult moter_cu_host_free(const struct moter_memory *m) {
    return m->host ? cu.cuMemFreeHost(handle(m->host)) : 0;
}

// Whether [at, at + len) lies inside a buffer of `size` bytes.
static int inside(size_t at, size_t len, size_t size) { return at <= size && len <= size - at; }

// The first `len` bytes of `m` = `value`, on the stream.
CUresult moter_cu_memset(const struct moter_memory *m, unsigned char value, size_t len, uintptr_t stream) {
    if (!inside(0, len, m->len)) return REFUSED;
    return cu.cuMemsetD8Async(m->id, value, len, handle(stream));
}

// Bytes [at, at + len) of `m`'s host copy to the device, on the stream.
CUresult moter_cu_publish(const struct moter_memory *m, size_t at, size_t len, uintptr_t stream) {
    if (!m->host || !inside(at, len, m->len)) return REFUSED;
    return cu.cuMemcpyHtoDAsync(m->id + at, (const uint8_t *)m->host + at, len, handle(stream));
}

// Bytes [at, at + len) of `m` on the device to its host copy, on the stream.
CUresult moter_cu_fetch(const struct moter_memory *m, size_t at, size_t len, uintptr_t stream) {
    if (!m->host || !inside(at, len, m->len)) return REFUSED;
    return cu.cuMemcpyDtoHAsync((uint8_t *)m->host + at, m->id + at, len, handle(stream));
}

// `len` bytes of `to` at `to_at` = those of `from` at `from_at`, on the stream.
CUresult moter_cu_copy(const struct moter_memory *to, size_t to_at, const struct moter_memory *from, size_t from_at,
                       size_t len, uintptr_t stream) {
    if (!inside(to_at, len, to->len) || !inside(from_at, len, from->len)) return REFUSED;
    return cu.cuMemcpyDtoDAsync(to->id + to_at, from->id + from_at, len, handle(stream));
}

// buffer_no_copy's upload: `bytes` into the device memory of `m` at 0, through two pinned staging buffers of
// `chunk` bytes, a chunk transferring while the next is copied in. 0, or the failed call's result and in `*what`
// which step it was (0 stage, 1 event, 2 copy), as mote's messages name them.
CUresult moter_cu_upload(const struct moter_memory *m, const uint8_t *bytes, size_t len, size_t chunk,
                         uintptr_t stream, int *what) {
    if (!inside(0, len, m->len) || chunk == 0) {
        *what = 2;
        return REFUSED;
    }
    void *stage[2] = {NULL, NULL};
    void *done[2] = {NULL, NULL};
    CUresult r = 0;
    for (int i = 0; i < 2 && r == 0; i++) {
        r = cu.cuMemHostAlloc(&stage[i], chunk, 0);
        if (r != 0) {
            stage[i] = NULL;
            *what = 0;
            break;
        }
        r = cu.cuEventCreate(&done[i], 2 /* CU_EVENT_DISABLE_TIMING */);
        if (r != 0) *what = 1;
    }
    size_t at = 0;
    for (size_t i = 0; r == 0 && at < len; i++) {
        size_t n = len - at < chunk ? len - at : chunk;
        int s = (int)(i % 2);
        if (i >= 2 && (r = cu.cuEventSynchronize(done[s])) != 0) {
            *what = 1;
            break;
        }
        memcpy(stage[s], bytes + at, n);
        if ((r = cu.cuMemcpyHtoDAsync(m->id + at, stage[s], n, handle(stream))) != 0) {
            *what = 2;
            break;
        }
        if ((r = cu.cuEventRecord(done[s], handle(stream))) != 0) {
            *what = 1;
            break;
        }
        at += n;
    }
    if (r == 0 && (r = cu.cuStreamSynchronize(handle(stream))) != 0) *what = 2;
    for (int i = 0; i < 2; i++) {
        if (stage[i]) cu.cuMemFreeHost(stage[i]);
    }
    return r;
}

// The host copy of `m` as m->len / size values of `size` bytes each. With no host copy, or a size of 0, an empty
// slice at the address 16, which is aligned for every type a view has: a slice in a field can't be null.
struct moter_slice moter_host_view(const struct moter_memory *m, size_t size) {
    struct moter_slice view = {(void *)(uintptr_t)16, 0};
    if (m->host && size) {
        view.start = (void *)m->host;
        view.len = m->len / size;
    }
    return view;
}

// `name` with a zero byte after it, from malloc, or NULL.
static char *c_string(const uint8_t *bytes, size_t len) {
    char *text = malloc(len + 1);
    if (text) {
        memcpy(text, bytes, len);
        text[len] = 0;
    }
    return text;
}

CUresult moter_cu_module_load(uintptr_t *module, const uint8_t *image, size_t len) {
    if (len == 0) return REFUSED;
    void *mod = NULL;
    CUresult r = cu.cuModuleLoadData(&mod, image);
    *module = (uintptr_t)mod;
    return r;
}

CUresult moter_cu_module_get_function(uintptr_t *function, uintptr_t module, const uint8_t *name, size_t len) {
    char *text = c_string(name, len);
    if (!text) return REFUSED;
    void *f = NULL;
    CUresult r = cu.cuModuleGetFunction(&f, handle(module), text);
    free(text);
    *function = (uintptr_t)f;
    return r;
}

CUresult moter_cu_func_get_attribute(int *value, int attribute, uintptr_t function) {
    return cu.cuFuncGetAttribute(value, attribute, handle(function));
}

// A launch of `function` on the stream, its parameters the device addresses `args`, in order. `need`, `room`,
// `grid`, `most`, `threads`, `block`, `least`, `last`, `last_most` and `rows` are for the axiom's conditions, which Rattle proves (cuda/src/launch.rt).
CUresult moter_cu_launch(uintptr_t function, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                         unsigned bz, uintptr_t stream, const CUdeviceptr *args, size_t count, const uint64_t *need,
                         const uint64_t *room, const uint64_t *grid, const uint64_t *most,
                         const uint64_t *threads, const uint64_t *block, const uint64_t *least,
                         const uint64_t *last, const uint64_t *last_most, uint64_t rows) {
    (void)need;
    (void)room;
    (void)grid;
    (void)most;
    (void)threads;
    (void)block;
    (void)least;
    (void)last_most;
    (void)rows;
    (void)last;
    void *params[16];
    if (count > 16) return REFUSED;
    for (size_t i = 0; i < count; i++) params[i] = (void *)&args[i];
    return cu.cuLaunchKernel(handle(function), gx, gy, gz, bx, by, bz, 0, handle(stream), params, NULL);
}

void moter_nvrtc_version(int *major, int *minor) { nvrtc.version(major, minor); }

// An NVRTC program of `source` (C adds the zero byte), named kernel.cu, with no headers.
int moter_nvrtc_create(uintptr_t *program, const uint8_t *source, size_t len) {
    char *text = c_string(source, len);
    if (!text) return REFUSED;
    void *p = NULL;
    int r = nvrtc.create_program(&p, text, "kernel.cu", 0, NULL, NULL);
    free(text);
    *program = (uintptr_t)p;
    return r;
}

// Compiles with mote's options: the architecture flag and the include flag are moter's (no zero byte in either).
int moter_nvrtc_compile(uintptr_t program, const uint8_t *arch, size_t arch_len, const uint8_t *include,
                        size_t include_len) {
    char *a = c_string(arch, arch_len);
    char *i = c_string(include, include_len);
    int r = REFUSED;
    if (a && i) {
        const char *options[5] = {a, "--std=c++17", i, "-default-device", "--fmad=true"};
        r = nvrtc.compile_program(handle(program), 5, options);
    }
    free(a);
    free(i);
    return r;
}

int moter_nvrtc_log_size(uintptr_t program, size_t *size) { return nvrtc.get_program_log_size(handle(program), size); }

// The log into `log`, if it holds the whole log.
int moter_nvrtc_log(uintptr_t program, uint8_t *log, size_t len) {
    size_t size = 0;
    int r = nvrtc.get_program_log_size(handle(program), &size);
    if (r != 0) return r;
    if (size > len) return REFUSED;
    return nvrtc.get_program_log(handle(program), (char *)log);
}

int moter_nvrtc_cubin_size(uintptr_t program, size_t *size) { return nvrtc.get_cubin_size(handle(program), size); }

// The cubin into `cubin`, if it holds the whole cubin.
int moter_nvrtc_cubin(uintptr_t program, uint8_t *cubin, size_t len) {
    size_t size = 0;
    int r = nvrtc.get_cubin_size(handle(program), &size);
    if (r != 0) return r;
    if (size > len) return REFUSED;
    return nvrtc.get_cubin(handle(program), (char *)cubin);
}

int moter_nvrtc_destroy(uintptr_t *program) {
    void *p = handle(*program);
    int r = nvrtc.destroy_program(&p);
    *program = (uintptr_t)p;
    return r;
}
