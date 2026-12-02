/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include "ozaki.h"
#include <signal.h>


OZAKI_APIVAR_PUBLIC_DEF(libxs_matdiff_t gemm_diff);
OZAKI_APIVAR_PUBLIC_DEF(gemm_function_t gemm_original);
OZAKI_APIVAR_PUBLIC_DEF(int ozaki_verbose);
OZAKI_APIVAR_PUBLIC_DEF(int ozaki_stat);
OZAKI_APIVAR_PUBLIC_DEF(int ozaki_scheme);
OZAKI_APIVAR_PUBLIC_DEF(int ozaki_complex);

OZAKI_APIVAR_PRIVATE_DEF(libxs_ozaki_t* ozaki_handle);
OZAKI_APIVAR_PRIVATE_DEF(volatile LIBXS_ATOMIC_LOCKTYPE gemm_lock);
OZAKI_APIVAR_PRIVATE_DEF(libxs_malloc_pool_t* gemm_pool);
OZAKI_APIVAR_PRIVATE_DEF(int ozaki_idx);
OZAKI_APIVAR_PRIVATE_DEF(double ozaki_eps);
OZAKI_APIVAR_PRIVATE_DEF(double ozaki_rsq);
OZAKI_APIVAR_PRIVATE_DEF(int ozaki_n);
OZAKI_APIVAR_PRIVATE_DEF(int ozaki_flags);
OZAKI_APIVAR_PRIVATE_DEF(int ozaki_trim);
OZAKI_APIVAR_PRIVATE_DEF(int ozaki_dump);
OZAKI_APIVAR_PRIVATE_DEF(int ozaki_exit);
OZAKI_APIVAR_PRIVATE_DEF(int gemm_threshold);
#if GEMM_IS_DOUBLE /* single definition across both precision builds */
LIBXS_TLS int gemm_nozaki;
#endif
#if defined(__LIBXSTREAM)
/* GEMM of LIBXSTREAM's device, behind ozaki_device_gemm if OZAKI_COMPLEX=1 */
static int (*ozaki_device_real)(void*, libxs_data_t, char, char, int, int, int,
  const void*, const void*, int, const void*, int, const void*, void*, int);
#endif


OZAKI_API_INTERN void gemm_atexit(void);
OZAKI_API_INTERN void gemm_atexit(void)
{
  static volatile sig_atomic_t once = 0;
  if (0 == once) {
    once = 1;
    if (0 != ozaki_verbose) {
      libxs_ozaki_info_t info;
      if (0 < gemm_diff.r) print_diff(stderr, NULL /*GEMM*/, ozaki_stat, &gemm_diff);
      libxs_ozaki_info(ozaki_handle, &info);
      if (0 < info.ncalls) {
        fprintf(stderr, "OZAKI " GEMM_LABEL ": scheme=%i calls=%lu complex=%lu", info.config.scheme,
          (unsigned long)info.ncalls, (unsigned long)info.ncomplex);
        if (NULL != info.device) {
          fprintf(stderr, " %s=%lu declined=%lu", info.device, (unsigned long)info.ndevice,
            (unsigned long)info.ndeclined);
          if (NULL != info.declined) fprintf(stderr, " (%s)", info.declined);
          if (0 != info.nhits || 0 != info.nmisses) {
            fprintf(stderr, " hits=%lu misses=%lu", (unsigned long)info.nhits, (unsigned long)info.nmisses);
          }
        }
        fprintf(stderr, "\n");
      }
    }
    libxs_ozaki_release(ozaki_handle);
    ozaki_handle = NULL;
#if defined(__LIBXSTREAM)
    libxstream_finalize();
#endif
    libxs_free_pool(gemm_pool);
    gemm_pool = NULL;
    libxs_finalize();
  }
}


#if defined(__LIBXSTREAM)
/* OZAKI_COMPLEX=1 asks for the host's block embedding: the device declines complex GEMMs (and still runs the real one) */
LIBXS_INLINE int ozaki_device_gemm(void* ctx, libxs_data_t datatype, char transa, char transb, int m, int n, int k,
  const void* alpha, const void* a, int lda, const void* b, int ldb, const void* beta, void* c, int ldc)
{
  const int iscomplex = (LIBXS_DATATYPE_C64 == datatype || LIBXS_DATATYPE_C32 == datatype);
  return (0 == iscomplex ? ozaki_device_real(ctx, datatype, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
                       : EXIT_FAILURE);
}
#endif


OZAKI_API_INTERN void gemm_signal_handler(int sig);
OZAKI_API_INTERN void gemm_signal_handler(int sig)
{
  gemm_atexit();
  signal(sig, SIG_DFL);
  raise(sig);
}


/**
 * Ozaki GEMM as the library computes it, then optionally the reference BLAS
 * on a copy of C and the difference (diff). If the library declines (e.g.,
 * out of memory), the original GEMM computes C.
 */
LIBXS_INLINE void gemm_oz_diff(GEMM_ARGDECL, libxs_matdiff_t* diff)
{
  GEMM_REAL_TYPE* c_ref = NULL;
  size_t c_size = 0;
  if (NULL != diff) { /* C before the Ozaki GEMM modifies it */
    c_size = (size_t)*ldc * (size_t)*n * sizeof(GEMM_REAL_TYPE);
    c_ref = (GEMM_REAL_TYPE*)libxs_malloc(gemm_pool, c_size, 0);
    if (NULL != c_ref) memcpy(c_ref, c, c_size);
  }
  if (EXIT_SUCCESS != libxs_ozaki_gemm(ozaki_handle, LIBXS_DATATYPE(GEMM_REAL_TYPE), *transa, *transb,
    (int)*m, (int)*n, (int)*k, alpha, a, (int)*lda, b, (int)*ldb, beta, c, (int)*ldc))
  {
    if (NULL != gemm_original) gemm_original(GEMM_ARGPASS);
    else GEMM_REAL(GEMM_ARGPASS);
  }
  if (NULL != c_ref) {
    ozaki_diff_reference(GEMM_ARGPASS, c_ref, c_size, diff);
    libxs_free(c_ref);
  }
}


OZAKI_API_INTERN void gemm_init(void)
{
  static volatile int gemm_initialized = 0;
  if (0 == gemm_initialized) {
    LIBXS_ATOMIC_ACQUIRE(&gemm_lock, LIBXS_NPAUSE_LOCK, LIBXS_ATOMIC_LOCKORDER);
    if (0 == gemm_initialized) {
      const char* const ozaki_env = getenv("OZAKI");
      const char* const ozaki_stat_env = getenv("OZAKI_STAT");
      const char* const ozaki_verbose_env = getenv("OZAKI_VERBOSE");
      const char* const ozaki_complex_env = getenv("OZAKI_COMPLEX");
      ozaki_scheme = (NULL == ozaki_env ? 3 /*adaptive*/ : atoi(ozaki_env));
      /**
       * OZAKI_COMPLEX: 0=original BLAS, 1=CPU, 2=GPU,
       * 3=original ZGEMM + lock out real GEMM during ZGEMM.
       * Default: 0 if OZAKI=0, else 2 (GPU preferred, CPU fallback).
       */
      ozaki_complex = (NULL != ozaki_complex_env ? atoi(ozaki_complex_env) : (0 != ozaki_scheme ? 2 : 0));
      if (NULL != ozaki_stat_env) ozaki_stat = atoi(ozaki_stat_env);
      if (NULL != ozaki_verbose_env) ozaki_verbose = atoi(ozaki_verbose_env);
      else if (0 != ozaki_stat) ozaki_verbose = 1;
      if (0 != ozaki_scheme) {
        const union {
          uint32_t raw;
          float value;
        } inf = {0x7F800000U};
        const char* const threshold_env = getenv("OZAKI_THRESHOLD");
        const char* const ozaki_dump_env = getenv("OZAKI_DUMP");
        const char* const ozaki_exit_env = getenv("OZAKI_EXIT");
        const char* const ozaki_flags_env = getenv("OZAKI_FLAGS");
        const char* const ozaki_trim_env = getenv("OZAKI_TRIM");
        const char* const ozaki_idx_env = getenv("OZAKI_IDX");
        const char* const ozaki_eps_env = getenv("OZAKI_EPS");
        const char* const ozaki_rsq_env = getenv("OZAKI_RSQ");
        const char* const ozaki_n_env = getenv("OZAKI_N");
        const char* const ozaki_maxk_env = getenv("OZAKI_MAXK");
        const char* const ozaki_groups_env = getenv("OZAKI_GROUPS");
        const char* const ozaki_tm_env = getenv("OZAKI_TM");
        const char* const ozaki_tn_env = getenv("OZAKI_TN");
        const char* const ozaki_bf16_env = getenv("OZAKI_BF16");
        const char* const ozaki_3m_env = getenv("OZAKI_COMPLEX_3M");
#if defined(__LIBXSTREAM)
        const char* const ozaki_ocl_env = getenv("OZAKI_OCL");
        const int ozaki_ocl = (NULL == ozaki_ocl_env ? 1 /*default*/ : atoi(ozaki_ocl_env));
        libxs_ozaki_device_t device;
#endif
        const libxs_ozaki_device_t* pdevice = NULL;
        libxs_ozaki_config_t config;
        libxs_init(); /*libxs_malloc_pool()*/
        libxs_matdiff_clear(&gemm_diff);
        gemm_pool = libxs_malloc_pool(NULL, NULL);
        /* consider threshold measured as arithmetic intensity */
        gemm_threshold = (NULL == threshold_env
#if defined(NDEBUG)
                            ? 12 /*default*/
#else
                            ? 0 /*default*/
#endif
                            : atoi(threshold_env));
        /**
         * -1 means auto: the library decides per call from the size. Only
         * 0 and 3 are correct, so a bare 1 or 2 falls back to auto rather than
         * silently computing the wrong product.
         */
        if (NULL == ozaki_flags_env) {
          ozaki_flags = -1;
        }
        else {
          ozaki_flags = atoi(ozaki_flags_env);
          if (0 != ozaki_flags && 3 != ozaki_flags) {
            fprintf(stderr, "OZAKI: OZAKI_FLAGS=%i is not a correct setting (0 or 3), ignored\n", ozaki_flags);
            ozaki_flags = -1;
          }
        }
        ozaki_trim = (NULL == ozaki_trim_env ? 0 /*exact*/ : atoi(ozaki_trim_env));
        ozaki_n = (NULL == ozaki_n_env ? 0 /*auto*/ : atoi(ozaki_n_env));
        ozaki_exit = (NULL == ozaki_exit_env ? 1 /*default*/ : atoi(ozaki_exit_env));
        ozaki_idx = (NULL == ozaki_idx_env ? 0 : atoi(ozaki_idx_env));
        if (NULL == ozaki_dump_env) ozaki_dump = 0;
        else {
          if (0 == ozaki_verbose) ozaki_verbose = 1;
          ozaki_dump = atoi(ozaki_dump_env);
        }
        if (NULL == ozaki_eps_env) ozaki_eps = inf.value;
        else {
          if (0 == ozaki_verbose) ozaki_verbose = 1;
          ozaki_eps = atof(ozaki_eps_env);
        }
        if (NULL == ozaki_rsq_env) ozaki_rsq = 0;
        else {
          if (0 == ozaki_verbose) ozaki_verbose = 1;
          ozaki_rsq = atof(ozaki_rsq_env);
        }
        memset(&config, 0, sizeof(config));
        config.scheme = ((1 == ozaki_scheme || 2 == ozaki_scheme) ? ozaki_scheme : 0 /*adaptive*/);
        config.ndecomp = LIBXS_MAX(ozaki_n, 0);
        config.triangular = (0 > ozaki_flags ? 0 : (0 != ozaki_flags ? 1 : -1));
        config.trim = ozaki_trim;
        config.groups = (NULL != ozaki_groups_env ? atoi(ozaki_groups_env) : 0);
        /* OZAKI_MAXK=0 is all of K at once, where the configuration's 0 is the default */
        if (NULL != ozaki_maxk_env) {
          const int maxk = atoi(ozaki_maxk_env);
          config.maxk = (0 < maxk ? maxk : -1);
        }
        config.tm = (NULL != ozaki_tm_env ? atoi(ozaki_tm_env) : 0);
        config.tn = (NULL != ozaki_tn_env ? atoi(ozaki_tn_env) : 0);
        if (NULL != ozaki_bf16_env && '\0' != *ozaki_bf16_env) {
          config.carrier = (0 != atoi(ozaki_bf16_env) ? LIBXS_DATATYPE_BF16 : LIBXS_DATATYPE_I8);
        }
        if (NULL != ozaki_3m_env && '\0' != *ozaki_3m_env) config.complex3m = (0 != atoi(ozaki_3m_env) ? 1 : -1);
        config.verbosity = ozaki_verbose;
#if defined(__LIBXSTREAM)
        if (0 != ozaki_ocl && 0 < ozaki_scheme && 3 >= ozaki_scheme
          && EXIT_SUCCESS == libxstream_ozaki_device(&config, &device))
        {
          if (1 == ozaki_complex) {
            ozaki_device_real = device.gemm;
            device.gemm = ozaki_device_gemm;
          }
          pdevice = &device;
        }
#endif
        /* otherwise the host only, not a device registered with LIBXS (libxs_ozaki_register) */
        if (NULL == pdevice) config.device = -1;
        ozaki_handle = libxs_ozaki_create(&config, pdevice);
        atexit(gemm_atexit);
        signal(SIGABRT, gemm_signal_handler);
        signal(SIGTERM, gemm_signal_handler);
        signal(SIGINT, gemm_signal_handler);
#if defined(SIGHUP)
        signal(SIGHUP, gemm_signal_handler);
#endif
      }
      gemm_initialized = 1;
    }
    LIBXS_ATOMIC_RELEASE(&gemm_lock, LIBXS_ATOMIC_LOCKORDER);
  }
}


/** Ozaki GEMM (library) with the original GEMM as fallback and for comparison. */
OZAKI_API_INTERN LIBXS_ATTRIBUTE_WEAK void GEMM_WRAP(const char* transa, const char* transb, const GEMM_INT_TYPE* m,
  const GEMM_INT_TYPE* n, const GEMM_INT_TYPE* k, const GEMM_REAL_TYPE* alpha, const GEMM_REAL_TYPE* a, const GEMM_INT_TYPE* lda,
  const GEMM_REAL_TYPE* b, const GEMM_INT_TYPE* ldb, const GEMM_REAL_TYPE* beta, GEMM_REAL_TYPE* c, const GEMM_INT_TYPE* ldc)
{
  int run_ozaki = 0;
  LIBXS_ASSERT(NULL != m && NULL != n && NULL != k);
  LIBXS_ASSERT(NULL != transa && NULL != transb);

  gemm_init();

  /**
   * Quick-return for degenerate dimensions (BLAS spec: valid no-op).
   * Pointers may be NULL when any dimension is zero.
   */
  if (*m > 0 && *n > 0 && *k > 0) {
    LIBXS_ASSERT(NULL != a && NULL != b && NULL != c);
    LIBXS_ASSERT(NULL != lda && NULL != ldb && NULL != ldc);
    /**
     * Bypass Ozaki: fall through to original BLAS.
     * Used when the reference ZGEMM may internally call sgemm_,
     * which --wrap redirects back into GEMM_WRAP. Without bypass,
     * the "reference" result would itself be Ozaki-approximate.
     */
    if (0 != gemm_nozaki) {
      if (NULL != gemm_original) {
        gemm_original(GEMM_ARGPASS);
      }
      else {
        GEMM_REAL(GEMM_ARGPASS);
      }
    }
    else {
      if (0 != ozaki_scheme && gemm_eligible(*m, *n, *k)) run_ozaki = ozaki_scheme;
      if (0 != run_ozaki) {
#if defined(OZAKI_TESTROOT) && defined(OZAKI_TEST_N) && GEMM_IS_DOUBLE
        if (1 == run_ozaki) {
          OZAKI_GEMM_WRAPPER(gemm_oz_test_diff, "OZTEST", 1)
        }
        else
#endif
        {
          OZAKI_GEMM_WRAPPER(gemm_oz_diff, GEMM_LABEL, 1)
        }
      }
      else { /* only run original GEMM right away */
        if (NULL != gemm_original) {
          gemm_original(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
        else {
          GEMM_REAL(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
        if (0 != ozaki_verbose && 0 > ozaki_stat) {
          LIBXS_ATOMIC_ACQUIRE(&gemm_lock, LIBXS_NPAUSE_LOCK, LIBXS_ATOMIC_LOCKORDER);
          if (1 < ozaki_verbose || 0 > ozaki_verbose) {
            const int nth = (0 < ozaki_verbose ? ozaki_verbose : 1);
            if (0 == (gemm_diff.r % nth)) {
              const int id = libxs_rid();
              fprintf(stderr, GEMM_LABEL "[%i|%i]: ", gemm_diff.r, id);
              print_gemm(stderr, 2 /*compact*/, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            }
          }
          LIBXS_ATOMIC_RELEASE(&gemm_lock, LIBXS_ATOMIC_LOCKORDER);
        }
        /**
         * Invalidate what a device retained of C: the original GEMM just wrote C,
         * so anything preprocessed and keyed by C's pointer is now stale
         * (C's address may be reused as A or B in a subsequent GEMM call).
         */
        libxs_ozaki_invalidate(ozaki_handle, c, c);
      }
    }
  }
}
