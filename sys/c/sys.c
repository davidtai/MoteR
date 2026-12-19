// The libc calls of //sys that Rattle can't make with only numbers, references and slices: a file mapping, its
// bytes as a slice, statvfs of a path, and posix_spawn with its argument vectors. Each function takes a slice as an
// address and a length (FFI README, "C"), checks what it is given, and is safe at any arguments that Rattle can pass,
// so each import in sys/src/c.rt is `safe`. Their contracts are axioms of every program above //sys (TRUST.md).

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/statvfs.h>

// sys::Mapping: the start of a mapping from moter_map, and its length.
struct moter_mapping {
    uintptr_t start;
    size_t len;
};

// A Rattle `&[u8]` as a field: its address, then its length.
struct moter_bytes {
    const uint8_t *start;
    size_t len;
};

// A private, read-only mapping of the first `len` bytes of `fd`, at an address that Linux picks: 0 if it refuses,
// as it does for len 0. No other memory changes.
uintptr_t moter_map(int fd, size_t len) {
    void *start = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    return start == MAP_FAILED ? 0 : (uintptr_t)start;
}

// The bytes of a mapping that moter_map made and moter_unmap hasn't unmapped.
struct moter_bytes moter_view(const struct moter_mapping *m) {
    struct moter_bytes bytes = {(const uint8_t *)m->start, m->len};
    return bytes;
}

void moter_unmap(const struct moter_mapping *m) {
    munmap((void *)m->start, m->len);
}

// `bytes` with a zero byte after it, from malloc: NULL if there is no memory.
static char *c_string(const uint8_t *bytes, size_t len) {
    char *text = malloc(len + 1);
    if (text) {
        memcpy(text, bytes, len);
        text[len] = 0;
    }
    return text;
}

// The bytes free to an unprivileged user on the file system that holds the path `path` (with no zero byte in it).
// 0 if statvfs answered, -1 if not.
int moter_free_bytes(const uint8_t *path, size_t path_len, uint64_t *bytes) {
    char *text = c_string(path, path_len);
    if (!text) {
        return -1;
    }
    struct statvfs disk;
    int answer = statvfs(text, &disk);
    free(text);
    if (answer != 0) {
        return -1;
    }
    *bytes = (uint64_t)disk.f_bavail * (uint64_t)disk.f_frsize;
    return 0;
}

// The strings of `block`, each ended by a zero byte, as a vector that ends with NULL and points into `block`. Bytes
// after the last zero byte are not a string. NULL if there is no memory.
static char **strings(const uint8_t *block, size_t len) {
    size_t count = 0;
    for (size_t i = 0; i < len; i++) {
        count += block[i] == 0;
    }
    char **all = malloc((count + 1) * sizeof(char *));
    if (!all) {
        return NULL;
    }
    size_t n = 0, start = 0;
    for (size_t i = 0; i < len; i++) {
        if (block[i] == 0) {
            all[n++] = (char *)(block + start);
            start = i + 1;
        }
    }
    all[n] = NULL;
    return all;
}

// Starts the program at `path` with the arguments `args` and the environment `env` (strings each ended by a zero
// byte), with no signal blocked and SIGPIPE at its default. With `out` >= 0, the child leads a process group of its
// own, /dev/null is its standard input, and `out` its standard output and errors. 0 and the child's pid in `*pid` if
// it started, else not 0. Nothing that the call reads or writes outlives it.
int moter_spawn(const uint8_t *path, size_t path_len, const uint8_t *args, size_t args_len, const uint8_t *env,
                size_t env_len, int out, int *pid) {
    char *program = c_string(path, path_len);
    char **argv = strings(args, args_len);
    char **envp = strings(env, env_len);
    int failed = 1;
    if (program && argv && envp) {
        posix_spawnattr_t attributes;
        if (posix_spawnattr_init(&attributes) == 0) {
            sigset_t none, pipe_only;
            sigemptyset(&none);
            sigemptyset(&pipe_only);
            sigaddset(&pipe_only, SIGPIPE);
            short flags = POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF | (out >= 0 ? POSIX_SPAWN_SETPGROUP : 0);
            int ready = posix_spawnattr_setflags(&attributes, flags) == 0 &&
                        posix_spawnattr_setsigmask(&attributes, &none) == 0 &&
                        posix_spawnattr_setsigdefault(&attributes, &pipe_only) == 0 &&
                        posix_spawnattr_setpgroup(&attributes, 0) == 0;
            if (ready && out < 0) {
                failed = posix_spawn(pid, program, NULL, &attributes, argv, envp) != 0;
            } else if (ready) {
                posix_spawn_file_actions_t actions;
                if (posix_spawn_file_actions_init(&actions) == 0) {
                    if (posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0) == 0 &&
                        posix_spawn_file_actions_adddup2(&actions, out, 1) == 0 &&
                        posix_spawn_file_actions_adddup2(&actions, out, 2) == 0) {
                        failed = posix_spawn(pid, program, &actions, &attributes, argv, envp) != 0;
                    }
                    posix_spawn_file_actions_destroy(&actions);
                }
            }
            posix_spawnattr_destroy(&attributes);
        }
    }
    free(program);
    free(argv);
    free(envp);
    return failed;
}
