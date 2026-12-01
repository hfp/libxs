/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include "libxs_main.h"
#include "libxs_mpi.h"
#include <libxs/libxs_cpuid.h>
#include <libxs/libxs_malloc.h>

#include <signal.h>
#if !defined(NDEBUG)
# include <errno.h>
#endif
#if !defined(_WIN32)
# if defined(__GNUC__) || defined(_CRAYC)
#   include <sys/time.h>
#   include <time.h>
# endif
# include <sys/types.h>
# include <sys/mman.h>
# include <sys/stat.h>
# include <fcntl.h>
# if defined(__linux__)
#   include <sys/prctl.h>
# endif
#endif
#if defined(__APPLE__)
# include <libkern/OSCacheControl.h>
/*# include <mach/mach_time.h>*/
# include <pthread.h>
#endif
#if defined(__powerpc64__)
# include <sys/platform/ppc.h>
#endif

/* used internally to re-implement certain exit-handler */
#if !defined(LIBXS_EXIT_SUCCESS)
# define LIBXS_EXIT_SUCCESS() exit(EXIT_SUCCESS)
#endif
#if !defined(LIBXS_HASH_SEED)
# define LIBXS_HASH_SEED 25071975
#endif
#if !defined(LIBXS_AUTOPIN) && 0
# define LIBXS_AUTOPIN
#endif
#if !defined(LIBXS_MAIN_DELIMS)
# define LIBXS_MAIN_DELIMS LIBXS_DELIMS
#endif

#define LIBXS_TIMER_DURATION_FDIV(A, B) ((double)(A) / (B))
#define LIBXS_TIMER_DURATION_IDIV(A, B) ((A) <= (B) \
  ? LIBXS_TIMER_DURATION_FDIV(A, B) \
  : ((A) / (B) + LIBXS_TIMER_DURATION_FDIV((A) % (B), B)))


/* definition of corresponding variables */
LIBXS_APIVAR_PRIVATE_DEF(struct libxs_malloc_pool_t* internal_libxs_default_pool);
LIBXS_APIVAR_PRIVATE_DEF(LIBXS_LOCK_TYPE(LIBXS_LOCK) libxs_lock_global);
LIBXS_APIVAR_PRIVATE_DEF(unsigned int libxs_thread_count);
LIBXS_APIVAR_PRIVATE_DEF(unsigned int libxs_ninit);
LIBXS_APIVAR_PRIVATE_DEF(double libxs_timer_scale);
LIBXS_APIVAR_PRIVATE_DEF(int libxs_stdio_handle);
LIBXS_APIVAR_PRIVATE_DEF(int libxs_verbosity);
LIBXS_APIVAR_PRIVATE_DEF(int libxs_se);
LIBXS_APIVAR_PRIVATE_DEF(int internal_libxs_pack_format);

/* handle of libxs_singleton_acquire plus one, hence zero (not acquired) before initialization */
#define INTERNAL_SINGLETON(HANDLE) (0 < (HANDLE))
LIBXS_APIVAR_DEFINE(int internal_libxs_singleton_handle);
LIBXS_APIVAR_DEFINE(char internal_libxs_stdio_fname[64]);
LIBXS_APIVAR_DEFINE(libxs_cpuid_t internal_libxs_cpuid_info);
LIBXS_APIVAR_DEFINE(const char* internal_libxs_build_state);

LIBXS_EXTERN_C typedef struct internal_libxs_sigentry_type {
  int signum; void (*signal)(int);
} internal_libxs_sigentry_type;
LIBXS_APIVAR_DEFINE(internal_libxs_sigentry_type internal_libxs_sigentries[2]);
/* thread reporting a signal (libxs_tid plus one), and whether the report is complete */
LIBXS_APIVAR_DEFINE(int internal_libxs_signal_owner);
LIBXS_APIVAR_DEFINE(int internal_libxs_signal_done);

#if defined(LIBXS_BUILD_STATE) && defined(LIBXS_INCBIN)
LIBXS_INCBIN(internal_libxs_build_state_data, LIBXS_BUILD_STATE, 1);
#endif


LIBXS_API_INTERN void* internal_libxs_scratch_malloc(size_t size, int* pool)
{
  void* result = libxs_malloc(internal_libxs_default_pool, size, LIBXS_MALLOC_AUTO);
  if (NULL != result) {
    *pool = 1;
  }
  else {
    *pool = 0;
    result = malloc(size);
  }
  return result;
}


LIBXS_API_INTERN void internal_libxs_scratch_free(void* ptr, int pool)
{
  if (0 != pool) libxs_free(ptr); else free(ptr);
}


LIBXS_API_INTERN void internal_libxs_dump_build_state(FILE* ostream);
LIBXS_API_INTERN void internal_libxs_dump_build_state(FILE* ostream)
{
#if defined(LIBXS_BUILD_STATE) && defined(LIBXS_INCBIN)
  const char* p = internal_libxs_build_state_data;
  const char* const end = internal_libxs_build_state_data_end;
  int active = 0;
  for (; p < end; ++p) {
    const char c = *p;
    if (0 == active) {
      if ('"' == c) active = 1;
    }
    else if ('\\' == c && p + 1 < end && 'n' == p[1]) {
      fputc('\n', ostream);
      ++p;
    }
    else if ('"' == c) {
      active = 0;
    }
    else {
      fputc(c, ostream);
    }
  }
#else
  fprintf(ostream, "%s\n", internal_libxs_build_state);
#endif
}


LIBXS_API_INTERN void internal_libxs_dump_files(FILE* ostream, const char* env_dump_files);
LIBXS_API_INTERN void internal_libxs_dump_files(FILE* ostream, const char* env_dump_files)
{
  const char* filename = env_dump_files;
  char token[1024];
  char buffer[1024];
  while (NULL != filename && '\0' != *filename) {
    const size_t length = strcspn(filename, LIBXS_MAIN_DELIMS);
    if (0 < length && sizeof(token) > length) {
      const char* dump_name = token;
      FILE* file;
      memcpy(token, filename, length);
      token[length] = '\0';
      file = fopen(token, "r");
      if (NULL == file) {
        const int seconds = atoi(token);
        if (0 == seconds) {
          const char *const pid = strstr(token, "PID");
          if (NULL != pid) {
            const int n = (int)(pid - token);
            const int m = LIBXS_SNPRINTF(buffer, sizeof(buffer), "%.*s%u%s",
              n, token, libxs_pid(), pid + 3);
            if (0 < m && (int)sizeof(buffer) > m) {
              file = fopen(buffer, "r");
              dump_name = buffer;
            }
          }
        }
        else {
          fprintf(stderr, "LIBXS INFO: PID=%u\n", libxs_pid());
          if (0 < seconds) {
#if defined(_WIN32)
            Sleep((DWORD)(1000 * seconds));
#else
            LIBXS_EXPECT(EXIT_SUCCESS == sleep(seconds));
#endif
          }
          else for (;;) LIBXS_SYNC_YIELD;
        }
      }
      if (NULL != file) {
        int c = fgetc(file);
        fprintf(ostream, "\n\nLIBXS_DUMP_FILE: %s\n", dump_name);
        while (EOF != c) {
          fputc(c, stdout);
          c = fgetc(file);
        }
        fputc('\n', stdout);
        fclose(file);
      }
    }
    filename += length;
    filename += strspn(filename, LIBXS_MAIN_DELIMS);
  }
}


LIBXS_API_INTERN LIBXS_ATTRIBUTE_NO_TRACE void internal_libxs_dump(FILE* ostream, int urgent);
LIBXS_API_INTERN void internal_libxs_dump(FILE* ostream, int urgent)
{
  const char *const env_dump_build = getenv("LIBXS_DUMP_BUILD");
  const char *const env_dump_files_var = getenv("LIBXS_DUMP_FILES");
  const char *const env_dump_files = (NULL != env_dump_files_var
    ? env_dump_files_var
    : getenv("LIBXS_DUMP_FILE"));
  LIBXS_ASSERT_MSG(INTERNAL_SINGLETON(internal_libxs_singleton_handle), "Invalid handle");
  if (NULL != env_dump_files && '\0' != *env_dump_files && 0 == urgent) {
    internal_libxs_dump_files(ostream, env_dump_files);
  }
  if  (NULL != env_dump_build && '\0' != *env_dump_build
#if !(defined(LIBXS_BUILD_STATE) && defined(LIBXS_INCBIN))
    && NULL != internal_libxs_build_state
#endif
  )
  {
    const int dump_build = atoi(env_dump_build);
    if (0 == urgent ? (0 < dump_build) : (0 > dump_build)) {
      fprintf(ostream, "\n\nBUILD_DATE=%i\n", LIBXS_BUILD_DATE);
      internal_libxs_dump_build_state(ostream);
    }
  }
}


LIBXS_API_INTERN double internal_libxs_timer_duration_rtc(libxs_timer_tick_t tick0, libxs_timer_tick_t tick1)
{
  const libxs_timer_tick_t delta = LIBXS_DELTA(tick0, tick1);
#if defined(_WIN32)
  LARGE_INTEGER frequency;
  QueryPerformanceFrequency(&frequency);
  return LIBXS_TIMER_DURATION_IDIV(delta, (libxs_timer_tick_t)frequency.QuadPart);
#elif defined(CLOCK_MONOTONIC)
# if defined(__APPLE__) && 0
  mach_timebase_info_data_t frequency;
  mach_timebase_info(&frequency);
  return LIBXS_TIMER_DURATION_IDIV(delta * frequency.numer, 1000000000ULL * frequency.denom);
# else
  return LIBXS_TIMER_DURATION_IDIV(delta, 1000000000ULL);
# endif
#else
  return LIBXS_TIMER_DURATION_IDIV(delta, 1000000ULL);
#endif
}


LIBXS_API_INTERN libxs_timer_tick_t internal_libxs_timer_tick_rtc(void)
{
#if defined(_WIN32)
  LARGE_INTEGER t;
  QueryPerformanceCounter(&t);
  return (libxs_timer_tick_t)t.QuadPart;
#elif defined(CLOCK_MONOTONIC)
# if defined(__APPLE__) && 0
  return mach_absolute_time();
# else
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return 1000000000ULL * t.tv_sec + t.tv_nsec;
# endif
#else
  struct timeval t;
  gettimeofday(&t, 0);
  return 1000000ULL * t.tv_sec + t.tv_usec;
#endif
}


LIBXS_API_INTERN libxs_timer_tick_t internal_libxs_timer_tick_tsc(void)
{
  libxs_timer_tick_t result;
#if defined(LIBXS_TIMER_RDTSC)
  LIBXS_TIMER_RDTSC(result);
#else
  result = internal_libxs_timer_tick_rtc();
#endif
  return result;
}


/* RTC with the midpoint of the TSC reads around it, of the try where these are closest */
LIBXS_API_INTERN void internal_libxs_timer_pair(libxs_timer_tick_t* rtc, libxs_timer_tick_t* tsc);
LIBXS_API_INTERN void internal_libxs_timer_pair(libxs_timer_tick_t* rtc, libxs_timer_tick_t* tsc)
{
  libxs_timer_tick_t skew = 0;
  int i;
  for (i = 0; i < 3; ++i) {
    const libxs_timer_tick_t t0 = internal_libxs_timer_tick_tsc();
    const libxs_timer_tick_t s = internal_libxs_timer_tick_rtc();
    const libxs_timer_tick_t t1 = internal_libxs_timer_tick_tsc();
    if (0 == i || (t1 - t0) < skew) {
      skew = t1 - t0;
      *rtc = s;
      *tsc = t0 + skew / 2;
    }
  }
}


LIBXS_API_INTERN void internal_libxs_finalize(void);
LIBXS_API_INTERN void internal_libxs_finalize(void)
{
  libxs_finalize();
#if (0 != LIBXS_SYNC)
  /* determine whether this instance is unique or not */
  if (INTERNAL_SINGLETON(internal_libxs_singleton_handle)) {
    internal_libxs_dump(stdout, 0/*urgent*/);
    libxs_singleton_release(internal_libxs_singleton_handle - 1);
    internal_libxs_singleton_handle = 0;
  }
  internal_libxs_slot_release();
#endif
  if (0 != libxs_verbosity) LIBXS_STDIO_RELEASE(); /* synchronize I/O */
#if (0 != LIBXS_SYNC)
# if !defined(_WIN32)
  if (0 < libxs_stdio_handle) {
    LIBXS_ASSERT('\0' != *internal_libxs_stdio_fname);
    unlink(internal_libxs_stdio_fname);
    close(libxs_stdio_handle - 1);
  }
# endif
  LIBXS_LOCK_DESTROY(LIBXS_LOCK, &libxs_lock_global);
#endif
}


LIBXS_API_INTERN void internal_libxs_signal(int /*signum*/);
LIBXS_API_INTERN void internal_libxs_signal(int signum)
{
  const int tid = (int)libxs_tid() + 1;
  int n = (int)(sizeof(internal_libxs_sigentries) / sizeof(*internal_libxs_sigentries)), i = 0;
  for (; i < n; ++i) {
    if (signum == internal_libxs_sigentries[i].signum) {
      int expected = 0;
      /* the first thread reports, whichever it is: returning re-raises a fault forever */
      if (LIBXS_ATOMIC_CMPSWP(&internal_libxs_signal_owner, expected, tid,
        LIBXS_ATOMIC_SEQ_CST))
      {
        libxs_verbosity = LIBXS_MAX(LIBXS_VERBOSITY_HIGH + 1, libxs_verbosity);
        internal_libxs_finalize();
        LIBXS_ATOMIC_STORE(&internal_libxs_signal_done, 1, LIBXS_ATOMIC_SEQ_CST);
      }
      else if (tid != (int)LIBXS_ATOMIC_LOAD(&internal_libxs_signal_owner,
        LIBXS_ATOMIC_SEQ_CST))
      {
        while (0 == LIBXS_ATOMIC_LOAD(&internal_libxs_signal_done, LIBXS_ATOMIC_SEQ_CST)) {
          LIBXS_SYNC_YIELD;
        }
      }
      signal(signum,
        (NULL == internal_libxs_sigentries[i].signal || SIG_ERR == internal_libxs_sigentries[i].signal)
          ? SIG_DFL : internal_libxs_sigentries[i].signal); /* restore */
      raise(signum);
    }
  }
}


LIBXS_API LIBXS_ATTRIBUTE_WEAK void __wrap__gfortran_runtime_warning_at(const char* /*where*/, const char* /*message*/, ...);
LIBXS_API LIBXS_ATTRIBUTE_WEAK void __wrap__gfortran_runtime_warning_at(const char* where, const char* message, ...)
{ /* link application with "-Wl,--wrap=_gfortran_runtime_warning_at" */
  LIBXS_UNUSED(message);
  LIBXS_UNUSED(where);
}


#if defined(LIBXS_INTERCEPT_DYNAMIC)
LIBXS_API LIBXS_ATTRIBUTE_WEAK void _gfortran_stop_string(const char* /*message*/, int /*len*/, int /*quiet*/);
LIBXS_API LIBXS_ATTRIBUTE_WEAK void _gfortran_stop_string(const char* message, int len, int quiet)
{ /* STOP termination handler for GNU Fortran runtime */
  static int once = 0;
  if (1 == LIBXS_ATOMIC_ADD_FETCH(&once, 1, LIBXS_ATOMIC_SEQ_CST)) {
    union { const void* dlsym; void (*ptr)(const char*, int, int); } stop;
    dlerror(); /* clear an eventual error status */
    stop.dlsym = dlsym(LIBXS_RTLD_NEXT, "_gfortran_stop_string");
    if (NULL != stop.dlsym) {
      stop.ptr(message, len, quiet);
    }
    else LIBXS_EXIT_SUCCESS(); /* statically linked runtime */
  }
}


LIBXS_API LIBXS_ATTRIBUTE_WEAK void for_stop_core(const char* /*message*/, int /*len*/);
LIBXS_API LIBXS_ATTRIBUTE_WEAK void for_stop_core(const char* message, int len)
{ /* STOP termination handler for Intel Fortran runtime */
  static int once = 0;
  if (1 == LIBXS_ATOMIC_ADD_FETCH(&once, 1, LIBXS_ATOMIC_SEQ_CST)) {
    union { const void* dlsym; void (*ptr)(const char*, int); } stop;
    dlerror(); /* clear an eventual error status */
    stop.dlsym = dlsym(LIBXS_RTLD_NEXT, "for_stop_core");
    if (NULL != stop.dlsym) {
      stop.ptr(message, len);
    }
    else LIBXS_EXIT_SUCCESS(); /* statically linked runtime */
  }
}


LIBXS_API LIBXS_ATTRIBUTE_WEAK void for_stop_core_quiet(void);
LIBXS_API LIBXS_ATTRIBUTE_WEAK void for_stop_core_quiet(void)
{ /* STOP termination handler for Intel Fortran runtime */
  static int once = 0;
  if (1 == LIBXS_ATOMIC_ADD_FETCH(&once, 1, LIBXS_ATOMIC_SEQ_CST)) {
    union { const void* dlsym; void (*ptr)(void); } stop;
    dlerror(); /* clear an eventual error status */
    stop.dlsym = dlsym(LIBXS_RTLD_NEXT, "for_stop_core_quiet");
    if (NULL != stop.dlsym) {
      stop.ptr();
    }
    else LIBXS_EXIT_SUCCESS(); /* statically linked runtime */
  }
}
#endif


#if defined(__SANITIZE_THREAD__) || __has_feature(thread_sanitizer)
/**
 * ThreadSanitizer reads both of these before main-function, and the environment
 * is parsed after them, so TSAN_OPTIONS still overrides whatever they return.
 * They carry what a run of this library needs rather than what a caller prefers,
 * and they are compiled in because an option that has to be remembered per
 * command line is an option that does not hold.
 *
 * Three ways this goes silently inert, all of them measured. The decoration
 * cannot be LIBXS_API, which header-only turns into "static inline" that the
 * runtime cannot look up. Weak is what lets header-only define it in every
 * translation unit rather than colliding, and it still wins over the runtime's
 * own weak definition; it is spelled out rather than taken from
 * LIBXS_ATTRIBUTE_WEAK, which is empty unless LIBXS_BUILD is defined and would
 * leave header-only with two strong definitions. The default visibility is what
 * puts it in the dynamic symbol table against -fvisibility=hidden. None of it
 * helps a shared-library build, where the runtime's definition is found first,
 * so that one needs the environment.
 */
LIBXS_EXTERN_C LIBXS_ATTRIBUTE(weak) LIBXS_VISIBILITY_PUBLIC
const char* __tsan_default_options(void);
LIBXS_EXTERN_C LIBXS_ATTRIBUTE(weak) LIBXS_VISIBILITY_PUBLIC
const char* __tsan_default_options(void)
{
  /* GNU libgomp carries no annotations and does not link pthread, so the fork
   * and join of every parallel region are invisible and each buffer handed in or
   * out is reported; those accesses are ours, hence nothing can suppress them */
  return "ignore_noninstrumented_modules=1";
}


LIBXS_EXTERN_C LIBXS_ATTRIBUTE(weak) LIBXS_VISIBILITY_PUBLIC
const char* __tsan_default_suppressions(void);
LIBXS_EXTERN_C LIBXS_ATTRIBUTE(weak) LIBXS_VISIBILITY_PUBLIC
const char* __tsan_default_suppressions(void)
{
  /* the spin in libxs_barrier_wait reads the epoch plainly, which is benign for
   * the reason libxs_sync.h gives beside it and is the one entry we defer */
  return "race:libxs_barrier_wait\n";
}
#endif


LIBXS_API_INTERN size_t internal_libxs_strlen(const char* /*cstr*/, size_t /*maxlen*/);
LIBXS_API_INTERN size_t internal_libxs_strlen(const char* cstr, size_t maxlen)
{
  size_t result = 0;
  if (NULL != cstr) {
    while ('\0' != cstr[result] && result < maxlen) ++result;
  }
  return result;
}


LIBXS_API_INTERN size_t internal_libxs_parse_nbytes(const char* /*nbytes*/, size_t /*ndefault*/, int* /*valid*/);
LIBXS_API_INTERN size_t internal_libxs_parse_nbytes(const char* nbytes, size_t ndefault, int* valid)
{
  size_t result = ndefault;
  if (NULL != nbytes && '\0' != *nbytes) {
    size_t u = internal_libxs_strlen(nbytes, 32) - 1;
    const char units[] = "kmgKMG";
    const char *const unit = ('\0' != nbytes[u] ? strchr(units, nbytes[u]) : NULL);
    char* end = NULL;
    /* take parsed value with increased type-width */
#if defined(__STDC_VERSION__) && (199901L <= __STDC_VERSION__)
    const long long int ibytes = strtoll(nbytes, &end, 10);
#else
    const long int ibytes = strtol(nbytes, &end, 10);
#endif
    if (NULL != end && ( /* no obvious error */
      /* must match allowed set of units */
      (NULL != unit && *unit == *end) ||
      /* value is given without unit */
      (NULL == unit && '\0' == *end)))
    {
      result = (size_t)ibytes;
      if ((size_t)LIBXS_UNLIMITED != result) {
        u = (NULL != unit ? ((unit - units) % 3) : 3);
        if (u < 3) result <<= (u + 1) * 10;
      }
      if (NULL != valid) *valid = 1;
    }
    else if (NULL != valid) *valid = 0;
  }
  else if (NULL != valid) {
    *valid = 0;
  }
  return result;
}


#if defined(LIBXS_INTERCEPT_DYNAMIC)
/**
 * A sequential OpenBLAS called from several threads corrupts results silently,
 * unless it was built with USE_LOCKING=1, which no symbol or configuration
 * string reveals. Global scope finds a provider loaded before this library,
 * but not a static one that exports nothing. The OpenMP runtime is looked up
 * but not called: as a constructor, this may run before the runtime set up
 * its thread count, which then reads as one.
 */
LIBXS_API_INTERN void internal_libxs_openblas_check(void);
LIBXS_API_INTERN void internal_libxs_openblas_check(void)
{
  typedef int (*internal_libxs_query_t)(void);
  const char *const env_nthreads = getenv("OMP_NUM_THREADS");
  internal_libxs_query_t parallel = NULL;
  void* dl;
  dlerror();
  dl = dlsym(LIBXS_RTLD_DEFAULT, "openblas_get_parallel");
  if (NULL == dlerror() && NULL != dl) {
    LIBXS_FPTR_FROM_VPTR(internal_libxs_query_t, parallel, dl);
  }
  if (NULL != parallel && 0 == parallel()
    && (NULL == env_nthreads || 0 == *env_nthreads || 1 < atoi(env_nthreads)))
  {
    dl = dlsym(LIBXS_RTLD_DEFAULT, "omp_get_max_threads");
    if (NULL == dlerror() && NULL != dl) {
      fprintf(stderr, "LIBXS WARNING: sequential OpenBLAS with OpenMP may be unsafe"
        " to call from several threads (unless built with USE_LOCKING=1)!\n");
    }
  }
}
#endif


LIBXS_API_INTERN LIBXS_ATTRIBUTE_NO_TRACE void internal_libxs_init(void);
LIBXS_API_INTERN void internal_libxs_init(void)
{
#if defined(LIBXS_INTERCEPT_DYNAMIC) && defined(LIBXS_AUTOPIN)
  const void *const dlmpi = internal_libxs_mpi_dlsym("MPI_Init");
#endif
  const char *const env_verbose = getenv("LIBXS_VERBOSE");
  /* setup verbosity as early as possible since below code may rely on verbose output */
  if (NULL != env_verbose) {
    libxs_verbosity = ('\0' != *env_verbose ? atoi(env_verbose) : 1);
  }
#if defined(_DEBUG)
  else {
    libxs_verbosity = INT_MAX; /* quiet -> verbose */
  }
#endif
#if defined(LIBXS_AUTOPIN)
# if defined(LIBXS_INTERCEPT_DYNAMIC)
  /* MPI: unwanted affinity can slow-down unrelated jobs (over-subscription), e.g., CP2K regtests */
  if (NULL == dlmpi)
# endif
  { /* setup some viable affinity if nothing else is present */
    const char *const gomp_cpu_affinity = getenv("GOMP_CPU_AFFINITY");
    const char *const kmp_affinity = getenv("KMP_AFFINITY");
    const char *const omp_proc_bind = getenv("OMP_PROC_BIND");
    if  ((NULL == gomp_cpu_affinity || 0 == *gomp_cpu_affinity)
      && (NULL == kmp_affinity || 0 == *kmp_affinity)
      && (NULL == omp_proc_bind || 0 == *omp_proc_bind))
    {
      static char affinity[] = "OMP_PROC_BIND=TRUE";
      LIBXS_EXPECT(EXIT_SUCCESS == LIBXS_PUTENV(affinity));
      if (LIBXS_VERBOSITY_HIGH < libxs_verbosity || 0 > libxs_verbosity) { /* library code is expected to be mute */
        fprintf(stderr, "LIBXS: prepared to pin threads.\n");
      }
    }
  }
# if defined(LIBXS_INTERCEPT_DYNAMIC) && 1
  else if (NULL == getenv("I_MPI_SHM_HEAP")) {
    static char shmheap[] = "I_MPI_SHM_HEAP=1";
    LIBXS_EXPECT(EXIT_SUCCESS == LIBXS_PUTENV(shmheap));
  }
# endif
#endif
#if !defined(_WIN32) && 0
  umask(S_IRUSR | S_IWUSR); /* setup default/secure file mask */
#endif
  internal_libxs_memory_init(libxs_cpuid(NULL));
  internal_libxs_gemm_init();
  internal_libxs_default_pool = libxs_malloc_pool(NULL, NULL);
#if defined(LIBXS_INTERCEPT_DYNAMIC)
  /* printed by default, since the defect is silent; only LIBXS_VERBOSE=0 mutes it */
  if (NULL == env_verbose || 0 != libxs_verbosity) internal_libxs_openblas_check();
#endif
}


LIBXS_API_CTOR void libxs_init(void)
{
  if (2 > LIBXS_ATOMIC_LOAD(&libxs_ninit, LIBXS_ATOMIC_SEQ_CST)) {
    static unsigned int counter = 0, gid = 0;
    const unsigned int tid = LIBXS_ATOMIC_ADD_FETCH(&counter, 1, LIBXS_ATOMIC_SEQ_CST);
    LIBXS_ASSERT(0 < tid);
    /* libxs_ninit (1: initialization started, 2: library initialized, higher: to invalidate code-TLS) */
    if (1 == tid) {
      libxs_timer_tick_t s0, t0;
      internal_libxs_timer_pair(&s0, &t0); /* start timing */
      { const unsigned int ninit = LIBXS_ATOMIC_ADD_FETCH(&libxs_ninit, 1, LIBXS_ATOMIC_SEQ_CST);
        LIBXS_UNUSED_NDEBUG(ninit);
        assert(1 == ninit); /* !LIBXS_ASSERT */
      }
      gid = tid; /* protect initialization */
      LIBXS_UNUSED_NDEBUG(gid);
#if (0 != LIBXS_SYNC)
      { /* construct and initialize locks */
        LIBXS_LOCK_ATTR_TYPE(LIBXS_LOCK) attr_global = { 0 };
        LIBXS_LOCK_ATTR_INIT(LIBXS_LOCK, &attr_global);
        LIBXS_LOCK_INIT(LIBXS_LOCK, &libxs_lock_global, &attr_global);
        LIBXS_LOCK_ATTR_DESTROY(LIBXS_LOCK, &attr_global);
      }
#endif
      { /* determine whether this instance is unique or not */
#if (0 != LIBXS_SYNC)
# if !defined(_WIN32)
        const unsigned int userid = (unsigned int)getuid();
        const int result_stdio = LIBXS_SNPRINTF(internal_libxs_stdio_fname, sizeof(internal_libxs_stdio_fname), "/tmp/.libxs.stdio.%u",
          /*rely on user id to avoid permission issues in case of left-over files*/userid);
# endif
        internal_libxs_singleton_handle = libxs_singleton_acquire("") + 1;
        internal_libxs_slot_acquire();
# if !defined(_WIN32)
        libxs_stdio_handle = ((0 < result_stdio && (int)sizeof(internal_libxs_stdio_fname) > result_stdio)
          ? (open(internal_libxs_stdio_fname, O_WRONLY | O_CREAT, S_IRUSR | S_IWUSR) + 1) : 0);
# endif  /* coverity[leaked_handle] */
#endif
      }
      { /* calibrate timer */
        int result_atexit = EXIT_SUCCESS;
        libxs_timer_tick_t s1, t1;
        internal_libxs_init(); /* must be first to initialize verbosity, etc. */
        if (INTERNAL_SINGLETON(internal_libxs_singleton_handle)) { /* after internal_libxs_init */
          internal_libxs_dump(stdout, 1/*urgent*/);
        }
        internal_libxs_timer_pair(&s1, &t1); /* mid-timing */
        /**
         * TSC calibration is Release-only: debug overhead would skew the measurement,
         * and the RTC fallback is accurate enough for development/testing.
         */
#if defined(NDEBUG)
        libxs_cpuid(&internal_libxs_cpuid_info);
        if (0 != internal_libxs_cpuid_info.constant_tsc && t0 < t1) {
          libxs_timer_scale = internal_libxs_timer_duration_rtc(s0, s1) / (t1 - t0);
        }
#endif
        { /* default: only intercept if diagnostics were requested (avoids masking host runtime handlers) */
          const char *const env_signal = getenv("LIBXS_SIGNAL");
          const int enable_signal = (NULL != env_signal && '\0' != *env_signal)
            ? atoi(env_signal) : (0 != libxs_verbosity);
          if (0 != enable_signal) {
            internal_libxs_sigentries[0].signal = signal(SIGABRT, internal_libxs_signal);
            internal_libxs_sigentries[0].signum = SIGABRT;
            internal_libxs_sigentries[1].signal = signal(SIGSEGV, internal_libxs_signal);
            internal_libxs_sigentries[1].signum = SIGSEGV;
          }
        }
#if defined(__linux__) && defined(PR_SET_PTRACER) && defined(PR_SET_PTRACER_ANY)
        { /* where only an ancestor may attach (Yama ptrace_scope=1), a hung process is otherwise out of a debugger's reach */
          const char *const env_ptrace = getenv("LIBXS_PTRACE");
          if (NULL != env_ptrace && 0 != atoi(env_ptrace)) {
            if (0 != prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0) && 0 != libxs_verbosity) {
              fprintf(stderr, "LIBXS WARNING: LIBXS_PTRACE requested but prctl(PR_SET_PTRACER) failed\n");
            }
          }
        }
#endif
        result_atexit = atexit(internal_libxs_finalize);
        internal_libxs_timer_pair(&s1, &t1); /* final timing */
        /* set timer-scale: the longer window is the better estimate, CPUID promised an invariant TSC */
        if (t0 < t1 && 0.0 < libxs_timer_scale) {
          const double scale = internal_libxs_timer_duration_rtc(s0, s1) / (t1 - t0);
          const double diff = LIBXS_DELTA(libxs_timer_scale, scale) / scale;
          if (1E-2 > diff) { /* a gross disagreement hints at a TSC that is not invariant after all */
            if (5E-4 <= diff && (LIBXS_VERBOSITY_WARN <= libxs_verbosity || 0 > libxs_verbosity)) {
              fprintf(stderr, "LIBXS WARNING: timer calibration differs by %.2f%%\n", 100.0 * diff);
            }
            libxs_timer_scale = scale;
          }
          else {
            libxs_timer_scale = 0;
          }
        }
        else {
          libxs_timer_scale = 0;
        }
        if (0 != libxs_verbosity) { /* library code is expected to be mute */
          if (EXIT_SUCCESS != result_atexit) {
            fprintf(stderr, "LIBXS ERROR: failed to register termination procedure!\n");
          }
#if defined(NDEBUG)
          if (0 == libxs_timer_scale && 0 == internal_libxs_cpuid_info.constant_tsc
            && (LIBXS_VERBOSITY_WARN <= libxs_verbosity || 0 > libxs_verbosity))
          {
            fprintf(stderr, "LIBXS WARNING: timer is maybe not cycle-accurate!\n");
          }
#endif
        }
      }
      LIBXS_EXPECT(0 < LIBXS_ATOMIC_ADD_FETCH(&libxs_ninit, 1, LIBXS_ATOMIC_SEQ_CST));
    }
    else /*if (gid != tid)*/ { /* avoid recursion */
      LIBXS_ASSERT(gid != tid);
      while (2 > LIBXS_ATOMIC_LOAD(&libxs_ninit, LIBXS_ATOMIC_SEQ_CST)) LIBXS_SYNC_YIELD;
      internal_libxs_init();
    }
  }
}


LIBXS_API LIBXS_ATTRIBUTE_NO_TRACE void libxs_finalize(void);
LIBXS_API_DTOR void libxs_finalize(void)
{
  internal_libxs_gemm_finalize();
  internal_libxs_memory_finalize();
  libxs_free_pool(internal_libxs_default_pool);
  internal_libxs_default_pool = NULL;
}


LIBXS_API int libxs_get_verbosity(void)
{
  /*LIBXS_INIT*/
  return libxs_verbosity;
}


LIBXS_API void libxs_set_verbosity(int level)
{
  /*LIBXS_INIT*/
  LIBXS_ATOMIC_STORE(&libxs_verbosity, level, LIBXS_ATOMIC_RELAXED);
}


LIBXS_API const char* libxs_version(int* major, int* minor, int* update, int* patch)
{
#if defined(LIBXS_VERSION)
  const char *const result = LIBXS_VERSION;
#else
  const char *const result = LIBXS_STRINGIFY(LIBXS_VERSION_MAJOR) "."
    LIBXS_STRINGIFY(LIBXS_VERSION_MINOR) "." LIBXS_STRINGIFY(LIBXS_VERSION_UPDATE);
#endif
  if (NULL != major) *major = LIBXS_VERSION_MAJOR;
  if (NULL != minor) *minor = LIBXS_VERSION_MINOR;
  if (NULL != update) *update = LIBXS_VERSION_UPDATE;
  if (NULL != patch) *patch = LIBXS_VERSION_PATCH;
  return result;
}


LIBXS_API const char* libxs_typename(libxs_data_t datatype)
{
  const char* result;
  switch (datatype) {
    case LIBXS_DATATYPE_F64:  result = "f64"; break;
    case LIBXS_DATATYPE_F32:  result = "f32"; break;
    case LIBXS_DATATYPE_I64:  result = "i64"; break;
    case LIBXS_DATATYPE_U64:  result = "u64"; break;
    case LIBXS_DATATYPE_I32:  result = "i32"; break;
    case LIBXS_DATATYPE_U32:  result = "u32"; break;
    case LIBXS_DATATYPE_I16:  result = "i16"; break;
    case LIBXS_DATATYPE_U16:  result = "u16"; break;
    case LIBXS_DATATYPE_I8:   result = "i8"; break;
    case LIBXS_DATATYPE_U8:   result = "u8"; break;
    case LIBXS_DATATYPE_BF16: result = "bf16"; break;
    case LIBXS_DATATYPE_C64:  result = "c64"; break;
    case LIBXS_DATATYPE_C32:  result = "c32"; break;
    default: result = "void";
  }
  return result;
}


LIBXS_API int libxs_dvalue(libxs_data_t datatype, const void* value, double* dvalue)
{
  int result = EXIT_SUCCESS;
  if (NULL != value) {
    LIBXS_ASSERT(NULL != dvalue);
    switch (datatype) {
      case LIBXS_DATATYPE_F64: *dvalue =         (*(const double             *)value); break;
      case LIBXS_DATATYPE_F32: *dvalue = (double)(*(const float              *)value); break;
      case LIBXS_DATATYPE_I64: *dvalue = (double)(*(const long long          *)value); break;
      case LIBXS_DATATYPE_U64: *dvalue = (double)(*(const unsigned long long *)value); break;
      case LIBXS_DATATYPE_I32: *dvalue = (double)(*(const int                *)value); break;
      case LIBXS_DATATYPE_U32: *dvalue = (double)(*(const unsigned int       *)value); break;
      case LIBXS_DATATYPE_I16: *dvalue = (double)(*(const short              *)value); break;
      case LIBXS_DATATYPE_U16: *dvalue = (double)(*(const unsigned short     *)value); break;
      case LIBXS_DATATYPE_I8:  *dvalue = (double)(*(const signed char        *)value); break;
      case LIBXS_DATATYPE_U8:  *dvalue = (double)(*(const unsigned char      *)value); break;
      case LIBXS_DATATYPE_BF16: { /* the upper half of a float */
        union { uint32_t u; float f; } cvt;
        cvt.u = (uint32_t)(*(const uint16_t*)value) << 16;
        *dvalue = (double)cvt.f;
      } break;
      default: result = EXIT_FAILURE;
    }
  }
  else result = EXIT_FAILURE;
  return result;
}


LIBXS_API_INTERN int libxs_dump(const char* title, const char* name, const void* data, size_t size, int unique, int overwrite)
{
  int result;
  if (NULL != name && '\0' != *name && NULL != data && 0 != size) {
    FILE* data_file = ((0 != unique || 0 == overwrite) ? fopen(name, "rb") : NULL);
    int diff = 0, result_close;
    if (NULL == data_file) { /* file does not exist */
      data_file = fopen(name, "wb");
      if (NULL != data_file) { /* dump data into a file */
        result = ((size == fwrite(data, 1, size, data_file)) ? EXIT_SUCCESS : EXIT_FAILURE);
        result_close = fclose(data_file);
        if (EXIT_SUCCESS == result) result = result_close;
      }
      else result = EXIT_FAILURE;
    }
    else if (0 != unique) { /* check existing file */
      const char* check_a = (const char*)data;
      char check_b[4096];
      size_t rest = size;
      do {
        const size_t n = fread(check_b, 1, LIBXS_MIN(sizeof(check_b), rest), data_file);
        if (0 == n) { diff = 1; break; } /* file shorter than expected */
        diff += memcmp(check_a, check_b, LIBXS_MIN(sizeof(check_b), n));
        check_a += n;
        rest -= n;
      } while (0 < rest && 0 == diff);
      result = fclose(data_file);
    }
    else {
      result = fclose(data_file);
    }
    if (EXIT_SUCCESS == result && NULL != title && '\0' != *title) {
      fprintf(stderr, "%s(ptr:file) %p : %s\n", title, data, name);
    }
    if (0 != diff) { /* overwrite existing dump and warn about erroneous condition */
      fprintf(stderr, "LIBXS DUMP: %s is not a unique filename!\n", name);
      data_file = (0 != overwrite ? fopen(name, "wb") : NULL);
      if (NULL != data_file) { /* dump data into a file */
        if (size != fwrite(data, 1, size, data_file)) result = EXIT_FAILURE;
        result_close = fclose(data_file);
        if (EXIT_SUCCESS == result) result = result_close;
      }
      if (EXIT_SUCCESS == result) result = EXIT_FAILURE;
    }
  }
  else {
    result = EXIT_FAILURE;
  }
  return result;
}


#if !defined(__linux__) && defined(__APPLE__)
LIBXS_EXTERN char*** _NSGetArgv(void);
LIBXS_EXTERN int* _NSGetArgc(void);
#endif


LIBXS_API_INTERN int internal_libxs_print_cmdline(void* buffer, size_t buffer_size, const char* prefix, const char* postfix)
{
  int result = 0;
#if defined(__linux__)
  FILE *const cmdline = fopen("/proc/self/cmdline", "r");
  if (NULL != cmdline) {
    char a, b;
    if (1 == fread(&a, 1, 1, cmdline) && '\0' != a) {
      if (NULL != prefix && '\0' != *prefix) {
        result = (0 == buffer_size ? fprintf((FILE*)buffer, "%s", prefix)
          : LIBXS_SNPRINTF((char*)buffer, buffer_size, "%s", prefix));
      }
      while (1 == fread(&b, 1, 1, cmdline)) {
        result += (0 == buffer_size ? fprintf((FILE*)buffer, "%c", a)
          : LIBXS_SNPRINTF((char*)buffer + result, buffer_size - result, "%c", a));
        a = ('\0' != b ? b : ' ');
      };
    }
    fclose(cmdline);
  }
#else
  char** argv = NULL;
  int argc = 0;
# if defined(_WIN32)
  argv = __argv;
  argc = __argc;
# elif defined(__APPLE__)
  argv = (NULL != _NSGetArgv() ? *_NSGetArgv() : NULL);
  argc = (NULL != _NSGetArgc() ? *_NSGetArgc() : 0);
# endif
  if (0 < argc && NULL != argv && NULL != argv[0]) {
    int i = 1;
    if (NULL != prefix && '\0' != *prefix) {
# if defined(_WIN32)
      const char *const cmd = strrchr(argv[0], '\\');
      const char *const exe = (NULL != cmd ? (cmd + 1) : argv[0]);
      result += (0 == buffer_size ? fprintf((FILE*)buffer, "%s%s", prefix, exe)
        : LIBXS_SNPRINTF((char*)buffer + result, buffer_size - result, "%s%s", prefix, exe));
# else
      result += (0 == buffer_size ? fprintf((FILE*)buffer, "%s%s", prefix, argv[0])
        : LIBXS_SNPRINTF((char*)buffer + result, buffer_size - result, "%s%s", prefix, argv[0]));
# endif
    }
    for (; i < argc; ++i) {
      result += (0 == buffer_size ? fprintf((FILE*)buffer, " %s", argv[i])
        : LIBXS_SNPRINTF((char*)buffer + result, buffer_size - result, " %s", argv[i]));
    }
  }
#endif
  if (0 < result && NULL != postfix && '\0' != *postfix) {
    result += (0 == buffer_size ? fprintf((FILE*)buffer, "%s", postfix)
      : LIBXS_SNPRINTF((char*)buffer + result, buffer_size - result, "%s", postfix));
  }
  return result;
}
