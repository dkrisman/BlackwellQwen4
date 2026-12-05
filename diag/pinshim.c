// LD_PRELOAD tracer for pinned host allocations (ours, 2026-12-04; diagnostic boots only).
// Logs cudaHostAlloc / cudaMallocHost / cudaHostRegister >= PIN_TRACE_MIN_MB with C and Python stacks to /pintrace.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

typedef int (*halloc_t)(void **, size_t, unsigned int);
typedef int (*mhost_t)(void **, size_t);
typedef int (*hreg_t)(void *, size_t, unsigned int);

static void trace(const char *kind, size_t n) {
  const char *m = getenv("PIN_TRACE_MIN_MB");
  size_t min = (size_t)(m ? atol(m) : 128) << 20;
  if (n < min) return;
  char path[128]; snprintf(path, sizeof path, "/pintrace/cuda.%d.log", getpid());
  int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (fd < 0) return;
  dprintf(fd, "== %s %.3f GiB pid %d\n", kind, n / 1073741824.0, getpid());
  void *bt[48]; int k = backtrace(bt, 48); backtrace_symbols_fd(bt, k, fd);
  int (*ens)(void) = dlsym(RTLD_DEFAULT, "PyGILState_Ensure");
  void (*rel)(int) = dlsym(RTLD_DEFAULT, "PyGILState_Release");
  int (*run)(const char *) = dlsym(RTLD_DEFAULT, "PyRun_SimpleString");
  int (*init)(void) = dlsym(RTLD_DEFAULT, "Py_IsInitialized");
  if (ens && rel && run && init && init()) {
    char code[256];
    snprintf(code, sizeof code,
             "import traceback\nwith open('%s','a') as _f: _f.write('-- python stack\\n'); traceback.print_stack(file=_f)\n", path);
    close(fd); int g = ens(); run(code); rel(g); fd = open(path, O_WRONLY | O_APPEND);
  }
  if (fd >= 0) { dprintf(fd, "\n"); close(fd); }
}

int cudaHostAlloc(void **p, size_t n, unsigned int f) {
  static halloc_t real; if (!real) real = (halloc_t)dlsym(RTLD_NEXT, "cudaHostAlloc");
  trace("cudaHostAlloc", n); return real(p, n, f);
}
int cudaMallocHost(void **p, size_t n) {
  static mhost_t real; if (!real) real = (mhost_t)dlsym(RTLD_NEXT, "cudaMallocHost");
  trace("cudaMallocHost", n); return real(p, n);
}
int cudaHostRegister(void *p, size_t n, unsigned int f) {
  static hreg_t real; if (!real) real = (hreg_t)dlsym(RTLD_NEXT, "cudaHostRegister");
  trace("cudaHostRegister", n); return real(p, n, f);
}
