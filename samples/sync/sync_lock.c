/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_timer.h>
#include <libxs/libxs_sync.h>

#if defined(_OPENMP)
# include <omp.h>
#endif

/* measure non-contended latency of RO-lock */
#define MEASURE_LATENCY_RO(LOCK_KIND, LOCKPTR, NREPEAT) do { \
  const int nops_ = 4 * ((NREPEAT) / 4); \
  libxs_timer_tick_t latency_ = 0; \
  double duration_; \
  int i_; \
  for (i_ = 0; i_ < (NREPEAT) / 4; ++i_) { \
    const libxs_timer_tick_t tick_ = libxs_timer_tick(); \
    LIBXS_LOCK_ACQREAD(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_RELREAD(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_ACQREAD(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_RELREAD(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_ACQREAD(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_RELREAD(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_ACQREAD(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_RELREAD(LOCK_KIND, LOCKPTR); \
    latency_ += libxs_timer_ncycles(tick_, libxs_timer_tick()); \
  } \
  duration_ = libxs_timer_duration(0, latency_); \
  if (0 < duration_ && 0 < nops_) { \
    printf("\t%s ro-latency: %.0f ns (call/s %.0f MHz, %.0f cycles)\n", \
      LIBXS_STRINGIFY(LOCK_KIND), \
      duration_ / nops_ * 1e9, nops_ / (1e6 * duration_), (double)latency_ / nops_); \
  } \
} while(0)

/* measure non-contended latency of RW-lock */
#define MEASURE_LATENCY_RW(LOCK_KIND, LOCKPTR, NREPEAT) do { \
  const int nops_ = 4 * ((NREPEAT) / 4); \
  libxs_timer_tick_t latency_ = 0; \
  double duration_; \
  int i_; \
  for (i_ = 0; i_ < (NREPEAT) / 4; ++i_) { \
    const libxs_timer_tick_t tick_ = libxs_timer_tick(); \
    LIBXS_LOCK_ACQUIRE(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_RELEASE(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_ACQUIRE(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_RELEASE(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_ACQUIRE(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_RELEASE(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_ACQUIRE(LOCK_KIND, LOCKPTR); \
    LIBXS_LOCK_RELEASE(LOCK_KIND, LOCKPTR); \
    latency_ += libxs_timer_ncycles(tick_, libxs_timer_tick()); \
  } \
  duration_ = libxs_timer_duration(0, latency_); \
  if (0 < duration_ && 0 < nops_) { \
    printf("\t%s rw-latency: %.0f ns (call/s %.0f MHz, %.0f cycles)\n", \
      LIBXS_STRINGIFY(LOCK_KIND), \
      duration_ / nops_ * 1e9, nops_ / (1e6 * duration_), (double)latency_ / nops_); \
  } \
} while(0)

#if defined(_OPENMP)
# define MEASURE_THROUGHPUT_PARALLEL(NTHREADS) LIBXS_PRAGMA(omp parallel num_threads(NTHREADS))
# define MEASURE_THROUGHPUT_ATOMIC LIBXS_PRAGMA(omp atomic)
#else
# define MEASURE_THROUGHPUT_PARALLEL(NTHREADS)
# define MEASURE_THROUGHPUT_ATOMIC
#endif

#define MEASURE_THROUGHPUT(LOCK_KIND, LOCKPTR, NREPEAT, NTHREADS, WORK_R, WORK_W, NW, NT) do { \
  libxs_timer_tick_t throughput_ = 0; \
  double duration_; \
  /* Warmup: spawn threads and exercise lock paths (untimed). */ \
  MEASURE_THROUGHPUT_PARALLEL(NTHREADS) \
  { \
    int w_; \
    for (w_ = 0; w_ < LIBXS_MIN(NREPEAT, 64); ++w_) { \
      LIBXS_LOCK_ACQREAD(LOCK_KIND, LOCKPTR); \
      LIBXS_LOCK_RELREAD(LOCK_KIND, LOCKPTR); \
      LIBXS_LOCK_ACQUIRE(LOCK_KIND, LOCKPTR); \
      LIBXS_LOCK_RELEASE(LOCK_KIND, LOCKPTR); \
    } \
  } \
  MEASURE_THROUGHPUT_PARALLEL(NTHREADS) \
  { \
    int n_, nn_; \
    libxs_timer_tick_t t1_, t2_, d_ = 0; \
    const libxs_timer_tick_t t0_ = libxs_timer_tick(); \
    for (n_ = 0; n_ < (NREPEAT); n_ = nn_) { \
      nn_ = n_ + 1; \
      if (0 != (nn_ % (NW))) { /* read */ \
        LIBXS_LOCK_ACQREAD(LOCK_KIND, LOCKPTR); \
        t1_ = libxs_timer_tick(); \
        t2_ = work(t1_, WORK_R); \
        LIBXS_LOCK_RELREAD(LOCK_KIND, LOCKPTR); \
        d_ += libxs_timer_ncycles(t1_, t2_); \
      } \
      else { /* write */ \
        LIBXS_LOCK_ACQUIRE(LOCK_KIND, LOCKPTR); \
        t1_ = libxs_timer_tick(); \
        t2_ = work(t1_, WORK_W); \
        LIBXS_LOCK_RELEASE(LOCK_KIND, LOCKPTR); \
        d_ += libxs_timer_ncycles(t1_, t2_); \
      } \
    } \
    t1_ = libxs_timer_ncycles(t0_, libxs_timer_tick()); \
    MEASURE_THROUGHPUT_ATOMIC \
    throughput_ += t1_ - d_; \
  } \
  duration_ = libxs_timer_duration(0, throughput_); \
  if (0 < duration_) { \
    const double r_ = 1.0 / (NT); \
    printf("\t%s throughput: %.0f us (call/s %.0f kHz, %.0f cycles)\n", \
      LIBXS_STRINGIFY(LOCK_KIND), \
      duration_ * r_ * 1e6, (NT) / (1e3 * duration_), throughput_ * r_); \
  } \
} while(0)

#define BENCHMARK(LOCK_KIND, IMPL, NTHREADS, WORK_R, WORK_W, WRATIOPERC, NREPEAT_LAT, NREPEAT_TPT) do { \
  const int nw_ = 0 < (WRATIOPERC) ? (100 / (WRATIOPERC)) : ((NREPEAT_TPT) + 1); \
  const double nt_ = (double)(NREPEAT_TPT) * (NTHREADS); \
  LIBXS_LOCK_ATTR_TYPE(LOCK_KIND) attr_; \
  LIBXS_LOCK_TYPE(LOCK_KIND) lock_; \
  LIBXS_ASSERT(0 < nt_); \
  printf("Latency and throughput of \"%s\" (%s) for nthreads=%i wratio=%i%% work_r=%i work_w=%i nlat=%i ntpt=%i\n", \
    LIBXS_STRINGIFY(LOCK_KIND), IMPL, NTHREADS, WRATIOPERC, WORK_R, WORK_W, NREPEAT_LAT, NREPEAT_TPT); \
  LIBXS_LOCK_ATTR_INIT(LOCK_KIND, &attr_); \
  LIBXS_LOCK_INIT(LOCK_KIND, &lock_, &attr_); \
  LIBXS_LOCK_ATTR_DESTROY(LOCK_KIND, &attr_); \
  /* warmup: exercise both lock paths so the first timed measurement */ \
  /* does not include cold cache, branch predictor or lazy-init costs */ \
  { int w_; \
    for (w_ = 0; w_ < LIBXS_MIN(NREPEAT_LAT, 1024); ++w_) { \
      LIBXS_LOCK_ACQREAD(LOCK_KIND, &lock_); \
      LIBXS_LOCK_RELREAD(LOCK_KIND, &lock_); \
      LIBXS_LOCK_ACQUIRE(LOCK_KIND, &lock_); \
      LIBXS_LOCK_RELEASE(LOCK_KIND, &lock_); \
    } \
  } \
  MEASURE_LATENCY_RO(LOCK_KIND, &lock_, NREPEAT_LAT); \
  MEASURE_LATENCY_RW(LOCK_KIND, &lock_, NREPEAT_LAT); \
  MEASURE_THROUGHPUT(LOCK_KIND, &lock_, NREPEAT_TPT, NTHREADS, WORK_R, WORK_W, nw_, nt_); \
  LIBXS_LOCK_DESTROY(LOCK_KIND, &lock_); \
} while(0)


libxs_timer_tick_t work(libxs_timer_tick_t start, libxs_timer_tick_t duration);
libxs_timer_tick_t work(libxs_timer_tick_t start, libxs_timer_tick_t duration)
{
  const libxs_timer_tick_t end = start + duration;
  libxs_timer_tick_t tick = start;
  do {
    volatile libxs_timer_tick_t s = 0;
    libxs_timer_tick_t i;
    for (i = 0; i < ((end - tick) / 4); ++i) s += i;
    LIBXS_UNUSED(s); /* busy work */
    tick = libxs_timer_tick();
  }
  while(tick < end);
  return tick;
}


int main(int argc, char* argv[])
{
#if defined(_OPENMP)
  const int max_nthreads = omp_get_max_threads();
#else
  const int max_nthreads = 1;
#endif
  const int nthreads = LIBXS_MAX(1 < argc ? atoi(argv[1]) : max_nthreads, 1);
  const int wratioperc = LIBXS_CLMP(2 < argc ? atoi(argv[2]) : 5, 0, 100);
  const int work_r = LIBXS_MAX(3 < argc ? atoi(argv[3]) : 100, 1);
  const int work_w = LIBXS_MAX(4 < argc ? atoi(argv[4]) : (10 * work_r), 1);
  const int nlat = LIBXS_MAX(5 < argc ? atoi(argv[5]) : 2000000, 1);
  const int ntpt = LIBXS_MAX(6 < argc ? atoi(argv[6]) : 10000, 1);

  libxs_init();
  printf("LIBXS: default lock-kind \"%s\" (%s)\n", LIBXS_STRINGIFY(LIBXS_LOCK_DEFAULT),
#if defined(LIBXS_LOCK_SYSTEM_SPINLOCK)
    "OS-native");
#else
    "Other");
#endif
  /**
   * The pause budget is what a contended figure depends on most, so a run that
   * is going to be compared against another one has to say which it used.
   */
  printf("LIBXS: pauses before yielding %i (lock), %i (barrier)\n\n",
    (int)LIBXS_NPAUSE_LOCK, (int)LIBXS_NPAUSE_BARRIER);

  BENCHMARK(LIBXS_LOCK_DEFAULT, "default", nthreads, work_r, work_w, wratioperc, nlat, ntpt);
#if defined(LIBXS_LOCK_SYSTEM_SPINLOCK)
  BENCHMARK(LIBXS_LOCK_SPINLOCK, "OS-native", nthreads, work_r, work_w, wratioperc, nlat, ntpt);
#else
  BENCHMARK(LIBXS_LOCK_SPINLOCK, "Other", nthreads, work_r, work_w, wratioperc, nlat, ntpt);
#endif
#if defined(LIBXS_LOCK_SYSTEM_MUTEX)
  BENCHMARK(LIBXS_LOCK_MUTEX, "OS-native", nthreads, work_r, work_w, wratioperc, nlat, ntpt);
#else
  BENCHMARK(LIBXS_LOCK_MUTEX, "Other", nthreads, work_r, work_w, wratioperc, nlat, ntpt);
#endif
#if defined(LIBXS_LOCK_SYSTEM_RWLOCK)
  BENCHMARK(LIBXS_LOCK_RWLOCK, "OS-native", nthreads, work_r, work_w, wratioperc, nlat, ntpt);
#else
  BENCHMARK(LIBXS_LOCK_RWLOCK, "Other", nthreads, work_r, work_w, wratioperc, nlat, ntpt);
#endif
  libxs_finalize();

  return EXIT_SUCCESS;
}
