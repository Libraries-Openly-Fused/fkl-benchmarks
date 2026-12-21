/* NVRTC forwarding shim (E16-COMPOSE probe diagnostic, scratch only; coordinator 2026-12-21, option 1 after the diagnostic slot D1-D4).
 * A library with the soname libnvrtc.so.13 that forwards every function of the real NVRTC (path in NVRTC_SHIM_REAL) and writes to
 * NVRTC_SHIM_DIR/nvrtc-shim-<pid>.log, after each nvrtcCompileProgram: the return code and nvrtcGetErrorString, the options, the program name, the
 * program log, the length and SHA-256 of the source and of every header, and the attribute list of __nvrtcCPEx (kinds and the value pointers as numbers);
 * at nvrtcDestroyProgram of a program that was never compiled through the shim: the same, with its program log; at exit: the number of calls of every
 * forwarded function. The source and headers themselves go to NVRTC_SHIM_DIR/sources/<sha256> (scratch only: cuDNN's generated code is not for the
 * record).
 * Forwarding: the real library is loaded by its full path (dlopen RTLD_LAZY | RTLD_GLOBAL, as a DT_NEEDED library is loaded: lazily and in the global
 * scope; the shim, loaded first, stays the object that the name libnvrtc.so.13 and every nvrtc* symbol resolve to). Every exported function of the real
 * library (gen.py, from its dynamic symbol table) has a pointer filled here with dlsym; a function not wrapped below is a counting jump stub through its
 * pointer (trampolines.S), so its arguments and result are untouched. The constructor stops the process when the real library or any of its functions
 * is missing.
 * Wrapped (arguments passed to the real functions unchanged): nvrtcCreateProgram and __nvrtcCPEx (record name, source, headers and attributes per
 * program), nvrtcCompileProgram (calls the real one, then logs), nvrtcDestroyProgram (logs a program never compiled through the shim, then forgets it).
 * __nvrtcCPEx is NVRTC's internal extended create, not in nvrtc.h; its signature is read from the real 13.5.37 library's code (cpex.dis): the six
 * arguments of nvrtcCreateProgram, then (int n, const int *kinds, void *const *values) on the stack; the real nvrtcCreateProgram is a call to it with
 * n = 0 and two null pointers (that internal call does not pass through the shim). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <nvrtc.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

struct shim_entry { const char *name; void **ptr; unsigned long *count; };
extern const struct shim_entry shim_table[];
extern const size_t shim_table_size;
extern void *shim_real_nvrtcCreateProgram, *shim_real___nvrtcCPEx, *shim_real_nvrtcCompileProgram, *shim_real_nvrtcDestroyProgram,
    *shim_real_nvrtcGetErrorString, *shim_real_nvrtcGetProgramLogSize, *shim_real_nvrtcGetProgramLog, *shim_real_nvrtcVersion, *shim_real_nvrtcGetCUBINSize,
    *shim_real_nvrtcGetPTXSize;
extern unsigned long shim_count_nvrtcCreateProgram, shim_count___nvrtcCPEx, shim_count_nvrtcCompileProgram, shim_count_nvrtcDestroyProgram;

/* ---- SHA-256 (FIPS 180-4) ---- */
static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha256_block(uint32_t h[8], const unsigned char *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) { w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3]; }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t t1 = k + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        const uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        k = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
}
static void sha256_hex(const void *data, size_t len, char out[65]) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const unsigned char *p = (const unsigned char *)data;
    size_t left = len;
    while (left >= 64) { sha256_block(h, p); p += 64; left -= 64; }
    unsigned char tail[128] = {0};
    memcpy(tail, p, left);
    tail[left] = 0x80;
    const size_t blocks = left + 9 > 64 ? 2 : 1;
    const uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; ++i) { tail[blocks * 64 - 1 - i] = (unsigned char)(bits >> (8 * i)); }
    for (size_t i = 0; i < blocks; ++i) { sha256_block(h, tail + 64 * i); }
    for (int i = 0; i < 8; ++i) { snprintf(out + 8 * i, 9, "%08x", h[i]); }
}

/* ---- state ---- */
struct prog_rec {
    nvrtcProgram prog; const char *via; char *name; char *src; size_t len; int nh; char **hdr; char **inc; int nattr; int *kinds; uintptr_t *values;
    unsigned long compiled; struct prog_rec *next;
};
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static struct prog_rec *progs = NULL;
static FILE *shim_log = NULL;
static char dir[4096];
static unsigned long compiles = 0;

static char *dup_or_null(const char *s) { return s ? strdup(s) : NULL; }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static void save(const char *data, size_t len, const char *hex) {   /* the text itself: scratch only, named by its SHA-256 */
    char path[4352];
    snprintf(path, sizeof path, "%s/sources/%s", dir, hex);
    if (access(path, F_OK) == 0) { return; }
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(shim_log, "  (could not write %s: %s)\n", path, strerror(errno)); return; }
    fwrite(data, 1, len, f);
    fclose(f);
}

__attribute__((constructor)) static void shim_init(void) {
    const char *real = getenv("NVRTC_SHIM_REAL"), *d = getenv("NVRTC_SHIM_DIR");
    if (!real || !*real || !d || !*d) { fprintf(stderr, "nvrtc-shim: NVRTC_SHIM_REAL and NVRTC_SHIM_DIR must be set\n"); abort(); }
    snprintf(dir, sizeof dir, "%s", d);
    char path[4352];
    snprintf(path, sizeof path, "%s/sources", dir);
    mkdir(dir, 0755);
    mkdir(path, 0755);
    snprintf(path, sizeof path, "%s/nvrtc-shim-%d.log", dir, (int)getpid());
    shim_log = fopen(path, "a");
    if (!shim_log) { fprintf(stderr, "nvrtc-shim: cannot open %s: %s\n", path, strerror(errno)); abort(); }
    void *h = dlopen(real, RTLD_LAZY | RTLD_GLOBAL);
    if (!h) { fprintf(stderr, "nvrtc-shim: dlopen %s: %s\n", real, dlerror()); abort(); }
    for (size_t i = 0; i < shim_table_size; ++i) {
        void *p = dlsym(h, shim_table[i].name);
        if (!p) { fprintf(stderr, "nvrtc-shim: %s missing in %s\n", shim_table[i].name, real); abort(); }
        *shim_table[i].ptr = p;
    }
    Dl_info info = {0}, self = {0};
    dladdr(shim_real_nvrtcCompileProgram, &info);
    dladdr((void *)&shim_init, &self);
    int maj = 0, min = 0;
    ((nvrtcResult(*)(int *, int *))shim_real_nvrtcVersion)(&maj, &min);
    fprintf(shim_log, "# nvrtc-shim pid %d: shim %s; real %s (NVRTC_SHIM_REAL %s), NVRTC %d.%d; %zu functions forwarded\n", (int)getpid(),
            self.dli_fname ? self.dli_fname : "?", info.dli_fname ? info.dli_fname : "?", real, maj, min, shim_table_size);
    fflush(shim_log);
}

/* called with mu held, after a successful create */
static void record(nvrtcProgram prog, const char *via, const char *src, const char *name, int numHeaders, const char *const *headers,
                   const char *const *includeNames, int nattr, const int *kinds, void *const *values) {
    struct prog_rec *p = calloc(1, sizeof *p);
    p->prog = prog;
    p->via = via;
    p->name = dup_or_null(name);
    p->src = dup_or_null(src);
    p->len = src ? strlen(src) : 0;
    p->nh = numHeaders > 0 ? numHeaders : 0;
    if (p->nh) {
        p->hdr = calloc((size_t)p->nh, sizeof(char *));
        p->inc = calloc((size_t)p->nh, sizeof(char *));
        for (int i = 0; i < p->nh; ++i) {
            p->hdr[i] = dup_or_null(headers ? headers[i] : NULL);
            p->inc[i] = dup_or_null(includeNames ? includeNames[i] : NULL);
        }
    }
    p->nattr = nattr;
    if (nattr > 0) {
        p->kinds = calloc((size_t)nattr, sizeof(int));
        p->values = calloc((size_t)nattr, sizeof(uintptr_t));
        for (int i = 0; i < nattr; ++i) {
            p->kinds[i] = kinds ? kinds[i] : -1;
            p->values[i] = values ? (uintptr_t)values[i] : 0;
        }
    }
    p->next = progs;
    progs = p;
}

/* called with mu held */
static void describe(const struct prog_rec *p) {
    char hex[65];
    fprintf(shim_log, "program name: %s (created by %s)\n", p->name ? p->name : "(null)", p->via);
    if (p->src) {
        sha256_hex(p->src, p->len, hex);
        fprintf(shim_log, "source: %zu bytes, sha256 %s\n", p->len, hex);
        save(p->src, p->len, hex);
    } else {
        fprintf(shim_log, "source: (null)\n");
    }
    fprintf(shim_log, "headers: %d\n", p->nh);
    for (int i = 0; i < p->nh; ++i) {
        if (p->hdr[i]) {
            const size_t len = strlen(p->hdr[i]);
            sha256_hex(p->hdr[i], len, hex);
            fprintf(shim_log, "  header %d include name %s: %zu bytes, sha256 %s\n", i, p->inc[i] ? p->inc[i] : "(null)", len, hex);
            save(p->hdr[i], len, hex);
        } else {
            fprintf(shim_log, "  header %d include name %s: (null)\n", i, p->inc[i] ? p->inc[i] : "(null)");
        }
    }
    fprintf(shim_log, "__nvrtcCPEx attributes: %d\n", p->nattr);
    for (int i = 0; i < p->nattr; ++i) { fprintf(shim_log, "  attribute %d: kind %d, value 0x%" PRIxPTR "\n", i, p->kinds[i], p->values[i]); }
}

/* the program log as the real library returns it; called without mu */
static char *program_log(nvrtcProgram prog, size_t *size, nvrtcResult *rs, nvrtcResult *rl) {
    *size = 0;
    *rs = ((nvrtcResult(*)(nvrtcProgram, size_t *))shim_real_nvrtcGetProgramLogSize)(prog, size);
    *rl = NVRTC_SUCCESS;
    char *text = NULL;
    if (*rs == NVRTC_SUCCESS && *size > 0) {
        text = calloc(*size + 1, 1);
        *rl = ((nvrtcResult(*)(nvrtcProgram, char *))shim_real_nvrtcGetProgramLog)(prog, text);
    }
    return text;
}

static void print_log(size_t size, nvrtcResult rs, nvrtcResult rl, const char *text) {
    if (rs != NVRTC_SUCCESS) {
        fprintf(shim_log, "program log: nvrtcGetProgramLogSize returned %d\n", (int)rs);
    } else if (rl != NVRTC_SUCCESS) {
        fprintf(shim_log, "program log (%zu bytes): nvrtcGetProgramLog returned %d\n", size, (int)rl);
    } else {
        fprintf(shim_log, "program log (%zu bytes):\n%s\n", size, text ? text : "");
    }
}

nvrtcResult nvrtcCreateProgram(nvrtcProgram *prog, const char *src, const char *name, int numHeaders, const char *const *headers, const char *const *includeNames) {
    __atomic_fetch_add(&shim_count_nvrtcCreateProgram, 1, __ATOMIC_RELAXED);
    const nvrtcResult r = ((nvrtcResult(*)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *))shim_real_nvrtcCreateProgram)(
        prog, src, name, numHeaders, headers, includeNames);
    pthread_mutex_lock(&mu);
    if (r == NVRTC_SUCCESS && prog) {
        record(*prog, "nvrtcCreateProgram", src, name, numHeaders, headers, includeNames, 0, NULL, NULL);
    } else {
        fprintf(shim_log, "# nvrtcCreateProgram returned %d (name %s)\n", (int)r, name ? name : "(null)");
        fflush(shim_log);
    }
    pthread_mutex_unlock(&mu);
    return r;
}

nvrtcResult __nvrtcCPEx(nvrtcProgram *prog, const char *src, const char *name, int numHeaders, const char *const *headers, const char *const *includeNames,
                        int nattr, const int *kinds, void *const *values) {
    __atomic_fetch_add(&shim_count___nvrtcCPEx, 1, __ATOMIC_RELAXED);
    const nvrtcResult r = ((nvrtcResult(*)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *, int, const int *,
                                           void *const *))shim_real___nvrtcCPEx)(prog, src, name, numHeaders, headers, includeNames, nattr, kinds, values);
    pthread_mutex_lock(&mu);
    if (r == NVRTC_SUCCESS && prog) {
        record(*prog, "__nvrtcCPEx", src, name, numHeaders, headers, includeNames, nattr, kinds, values);
    } else {
        fprintf(shim_log, "# __nvrtcCPEx returned %d (name %s, %d attributes)\n", (int)r, name ? name : "(null)", nattr);
        fflush(shim_log);
    }
    pthread_mutex_unlock(&mu);
    return r;
}

nvrtcResult nvrtcCompileProgram(nvrtcProgram prog, int numOptions, const char *const *options) {
    __atomic_fetch_add(&shim_count_nvrtcCompileProgram, 1, __ATOMIC_RELAXED);
    const double t0 = now_ms();
    const nvrtcResult r = ((nvrtcResult(*)(nvrtcProgram, int, const char *const *))shim_real_nvrtcCompileProgram)(prog, numOptions, options);
    const double t1 = now_ms();
    size_t logSize; nvrtcResult rs, rl;
    char *text = program_log(prog, &logSize, &rs, &rl);
    const char *err = ((const char *(*)(nvrtcResult))shim_real_nvrtcGetErrorString)(r);
    pthread_mutex_lock(&mu);
    const unsigned long n = ++compiles;
    struct prog_rec *p = progs;
    while (p && p->prog != prog) { p = p->next; }
    fprintf(shim_log, "=== nvrtcCompileProgram #%lu pid %d tid %ld: result %d (%s), %.3f ms\n", n, (int)getpid(), (long)syscall(SYS_gettid), (int)r, err ? err : "?", t1 - t0);
    if (p) {
        ++p->compiled;
        describe(p);
    } else {
        fprintf(shim_log, "program: not created through this shim (no name, source or headers recorded)\n");
    }
    fprintf(shim_log, "options: %d\n", numOptions);
    for (int i = 0; i < numOptions; ++i) { fprintf(shim_log, "  [%d] %s\n", i, options && options[i] ? options[i] : "(null)"); }
    print_log(logSize, rs, rl, text);
    fprintf(shim_log, "=== end #%lu\n", n);
    fflush(shim_log);
    pthread_mutex_unlock(&mu);
    free(text);
    return r;
}

nvrtcResult nvrtcDestroyProgram(nvrtcProgram *prog) {
    __atomic_fetch_add(&shim_count_nvrtcDestroyProgram, 1, __ATOMIC_RELAXED);
    if (prog && *prog) {
        pthread_mutex_lock(&mu);
        struct prog_rec **pp = &progs;
        while (*pp && (*pp)->prog != *prog) { pp = &(*pp)->next; }
        struct prog_rec *p = *pp;
        if (p) { *pp = p->next; }
        pthread_mutex_unlock(&mu);
        if (!p || p->compiled == 0) {   /* a program never compiled through the shim: its log and output sizes before it goes */
            size_t logSize, cubin = 0, ptx = 0; nvrtcResult rs, rl;
            char *text = program_log(*prog, &logSize, &rs, &rl);
            const nvrtcResult rc = ((nvrtcResult(*)(nvrtcProgram, size_t *))shim_real_nvrtcGetCUBINSize)(*prog, &cubin);
            const nvrtcResult rp = ((nvrtcResult(*)(nvrtcProgram, size_t *))shim_real_nvrtcGetPTXSize)(*prog, &ptx);
            pthread_mutex_lock(&mu);
            fprintf(shim_log, "=== nvrtcDestroyProgram of a program not compiled through the shim, pid %d tid %ld\n", (int)getpid(), (long)syscall(SYS_gettid));
            if (p) { describe(p); } else { fprintf(shim_log, "program: not created through this shim\n"); }
            fprintf(shim_log, "nvrtcGetCUBINSize %d (%zu bytes), nvrtcGetPTXSize %d (%zu bytes)\n", (int)rc, cubin, (int)rp, ptx);
            print_log(logSize, rs, rl, text);
            fprintf(shim_log, "=== end of destroyed program\n");
            fflush(shim_log);
            pthread_mutex_unlock(&mu);
            free(text);
        }
        if (p) {
            for (int i = 0; i < p->nh; ++i) { free(p->hdr[i]); free(p->inc[i]); }
            free(p->hdr); free(p->inc); free(p->name); free(p->src); free(p->kinds); free(p->values); free(p);
        }
    }
    return ((nvrtcResult(*)(nvrtcProgram *))shim_real_nvrtcDestroyProgram)(prog);
}

__attribute__((destructor)) static void shim_fini(void) {
    pthread_mutex_lock(&mu);
    fprintf(shim_log, "# nvrtc-shim pid %d at exit: calls per forwarded function (%zu functions):\n", (int)getpid(), shim_table_size);
    for (size_t i = 0; i < shim_table_size; ++i) { fprintf(shim_log, "#   %s %lu\n", shim_table[i].name, __atomic_load_n(shim_table[i].count, __ATOMIC_RELAXED)); }
    fflush(shim_log);
    pthread_mutex_unlock(&mu);
}
