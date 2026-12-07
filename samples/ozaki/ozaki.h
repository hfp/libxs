/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include "gemm.h"
/* the driver declares the BLAS GEMMs itself, contradicting mkl.h (libxs_gemm.h with __MKL) */
#if defined(__MKL)
# undef __MKL
#endif
#include <libxs/libxs_ozaki.h>
#if defined(__LIBXSTREAM)
# include <libxstream/libxstream_ozaki.h>
#endif
#include <libxs/libxs_malloc.h>
#include <libxs/libxs_sync.h>
#if defined(__LIBXSMM)
# include <libxsmm.h> /* LIBXSMM's int8 kernels (libxs_ozaki_create) */
#endif

/**
 * A negative OZAKI_VERBOSE asks for diagnostics rather than statistics: the JIT lines name the
 * tile and cutoff that were selected, while the per-call reference GEMM stays out of the timed
 * loop, so a timed run can still say which kernel it measured.
 */
#define OZAKI_GEMM_WRAPPER(DIFF_FN, LABEL, NCOMP) \
  if (0 >= ozaki_verbose) { \
    DIFF_FN(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, NULL); \
  } \
  else { \
    libxs_matdiff_t diff_; \
    libxs_matdiff_clear(&diff_); \
    DIFF_FN(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, &diff_); \
    ozaki_post_diff(GEMM_ARGPASS, LABEL, NCOMP, &diff_); \
  }

/* Wrap/real symbol definitions for real GEMM */
#define GEMM_WRAP LIBXS_CONCATENATE(__wrap_, GEMM)
#define GEMM_REAL LIBXS_CONCATENATE(__real_, GEMM)

/* Wrap/real symbol definitions for complex GEMM */
#define ZGEMM_WRAP LIBXS_CONCATENATE(__wrap_, ZGEMM)
#define ZGEMM_REAL LIBXS_CONCATENATE(__real_, ZGEMM)

/**
 * Precision-specific names (e.g., gemm_original -> dgemm_original or sgemm_original),
 * so both precisions coexist in one binary.
 */
#define gemm_function_t LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_ftype_t)
#define zgemm_function_t LIBXS_CPREFIX(GEMM_REAL_TYPE, gemm_ftype_t)
#define gemm_original LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_original)
#define zgemm_original LIBXS_CPREFIX(GEMM_REAL_TYPE, gemm_original)
#define gemm_lock LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_lock)
#define ozaki_verbose LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_verbose)
#define ozaki_scheme LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_scheme)
#define ozaki_handle LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_handle)
#define ozaki_complex LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_complex)
#define ozaki_n LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_n)
#define ozaki_flags LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_flags)
#define ozaki_trim LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_trim)
#define ozaki_stat LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_stat)
#define ozaki_dump LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_dump)
#define ozaki_exit LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_exit)
#define ozaki_idx LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_idx)
#define ozaki_eps LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_eps)
#define ozaki_rsq LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_rsq)
#define gemm_init LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_init)
#define gemm_threshold LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_threshold)
#define gemm_eligible LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_eligible)
#define gemm_oz_diff LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_oz_diff)
#define gemm_dump_matrices LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_dump_mhd)
#define gemm_signal_handler LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_signal_handler)
#define gemm_atexit LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_atexit)
#define gemm_pool LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_pool)
#define ozaki_post_diff LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_post_diff)
#define ozaki_diff_exceeds LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_diff_exceeds)
#define ozaki_diff_reference LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_diff_reference)
#define ozaki_device_gemm LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_device_gemm)
#define ozaki_device_real LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_device_real)


/** Function type for complex GEMM (precision-specific). */
LIBXS_EXTERN_C typedef void (*zgemm_function_t)(GEMM_ARGDECL);

extern LIBXS_TLS int gemm_nozaki; /* not precision-prefixed: bypass must cover all precisions */

/** Function prototypes for wrapped / real / public GEMM and complex GEMM. */
OZAKI_API_INTERN void GEMM_WRAP(GEMM_ARGDECL);
OZAKI_API_INTERN void GEMM_REAL(GEMM_ARGDECL);
OZAKI_API_INTERN void ZGEMM_WRAP(GEMM_ARGDECL);
OZAKI_API_INTERN void ZGEMM_REAL(GEMM_ARGDECL);
OZAKI_API void ZGEMM(GEMM_ARGDECL);

#if defined(OZAKI_TESTROOT) && defined(OZAKI_TEST_N) && GEMM_IS_DOUBLE
#define gemm_oz_test_diff LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_oz_test_diff)
OZAKI_API_INTERN void gemm_oz_test_diff(GEMM_ARGDECL, libxs_matdiff_t* diff);
#endif

OZAKI_APIVAR_PUBLIC(gemm_function_t gemm_original);
OZAKI_APIVAR_PUBLIC(int ozaki_scheme);
OZAKI_APIVAR_PUBLIC(int ozaki_complex);
OZAKI_APIVAR_PUBLIC(int ozaki_verbose);
OZAKI_APIVAR_PUBLIC(int ozaki_stat);

OZAKI_APIVAR_PRIVATE(libxs_ozaki_t* ozaki_handle);
OZAKI_APIVAR_PRIVATE(volatile LIBXS_ATOMIC_LOCKTYPE gemm_lock);
OZAKI_APIVAR_PRIVATE(zgemm_function_t zgemm_original);
OZAKI_APIVAR_PRIVATE(libxs_malloc_pool_t* gemm_pool);
OZAKI_APIVAR_PRIVATE(int ozaki_idx);
OZAKI_APIVAR_PRIVATE(double ozaki_eps);
OZAKI_APIVAR_PRIVATE(double ozaki_rsq);
OZAKI_APIVAR_PRIVATE(int ozaki_n);
OZAKI_APIVAR_PRIVATE(int ozaki_flags);
OZAKI_APIVAR_PRIVATE(int ozaki_trim);
OZAKI_APIVAR_PRIVATE(int ozaki_dump);
OZAKI_APIVAR_PRIVATE(int ozaki_exit);
OZAKI_APIVAR_PRIVATE(int gemm_threshold);

OZAKI_API_INTERN void gemm_init(void);


/** Whether a GEMM has the arithmetic intensity (OZAKI_THRESHOLD) to be worth emulating. */
LIBXS_INLINE int gemm_eligible(GEMM_INT_TYPE m, GEMM_INT_TYPE n, GEMM_INT_TYPE k)
{
  const size_t size = (size_t)m * k + (size_t)k * n + (size_t)m * n;
  const size_t flops = (size_t)m * n * k * 2;
  return (sizeof(GEMM_REAL_TYPE) * size * LIBXS_MAX(gemm_threshold, 0)) <= flops;
}


/** Check whether a per-call diff exceeds configured thresholds. */
LIBXS_INLINE int ozaki_diff_exceeds(const libxs_matdiff_t* diff)
{
  return (NULL != diff && (diff->rsq < ozaki_rsq || (1 == ozaki_idx && ozaki_eps < diff->linf_abs) ||
                            (2 == ozaki_idx && ozaki_eps < diff->linf_rel) || (3 == ozaki_idx && ozaki_eps < diff->l2_rel) ||
                            ozaki_eps < libxs_matdiff_epsilon(diff)));
}


/** Run reference BLAS on c_ref, compute matdiff vs c, repair c if diff exceeds threshold. */
LIBXS_INLINE void ozaki_diff_reference(GEMM_ARGDECL, GEMM_REAL_TYPE* c_ref, size_t c_size, libxs_matdiff_t* diff)
{
  /* c_ref still holds C before the call */
  const double opnorm = gemm_opnorm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc, 1, 1);
  gemm_nozaki = 1;
  if (NULL != gemm_original) {
    gemm_original(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc);
  }
  else {
    GEMM_REAL(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc);
  }
  gemm_nozaki = 0;
  libxs_matdiff(diff, LIBXS_DATATYPE(GEMM_REAL_TYPE), *m, *n, c_ref, c, ldc, ldc);
  libxs_matdiff_opnorm(diff, opnorm);
  if (ozaki_diff_exceeds(diff)) memcpy(c, c_ref, c_size);
}


/**
 * Dump A and B matrices as MHD files.
 * Works for both real (ncomponents=1) and complex (ncomponents=2) matrices.
 * Uses gemm_diff.r as the dump ID and updates ozaki_eps/ozaki_rsq thresholds
 * to avoid repeated dumps.
 */
LIBXS_INLINE int gemm_dump_matrices(GEMM_ARGDECL, size_t ncomponents)
{
  char fname[64];
  const char* const env_slurm = getenv("SLURM_JOBID");
  const int slurm = (NULL == env_slurm ? -1 : atoi(env_slurm));
  const int rid = libxs_rid();
  int result = EXIT_SUCCESS;
  FILE* file;

  gemm_mhd_settings_t settings;
  settings.ozaki = ozaki_scheme;
  settings.ozn = ozaki_n;
  settings.ozflags = ozaki_flags; /* -1: by size (LIBXS_OZAKI_SYM_XOVER) */
  settings.oztrim = ozaki_trim;
  settings.ldc = *ldc;

  LIBXS_ATOMIC_ACQUIRE(&gemm_lock, LIBXS_NPAUSE_LOCK, LIBXS_ATOMIC_LOCKORDER);

  if (0 > slurm) LIBXS_SNPRINTF(fname, sizeof(fname), GEMM_LABEL "-%u-%i-a.mhd", rid, gemm_diff.r);
  else LIBXS_SNPRINTF(fname, sizeof(fname), GEMM_LABEL "-%i-%u-%i-a.mhd", slurm, rid, gemm_diff.r);
  file = fopen(fname, "rb");
  if (NULL == file) { /* Never overwrite an existing file */
    const int result_a = gemm_mhd_write(fname, a, *m, *k, *lda, *transa, alpha, ncomponents, &settings);
    if (EXIT_SUCCESS != result_a && 0 != ozaki_verbose) {
      fprintf(stderr, "ERROR: dumping A-matrix to %s failed!\n", fname);
    }
    result |= result_a;
  }
  else fclose(file);

  if (0 > slurm) LIBXS_SNPRINTF(fname, sizeof(fname), GEMM_LABEL "-%u-%i-b.mhd", rid, gemm_diff.r);
  else LIBXS_SNPRINTF(fname, sizeof(fname), GEMM_LABEL "-%i-%u-%i-b.mhd", slurm, rid, gemm_diff.r);
  file = fopen(fname, "rb");
  if (NULL == file) { /* Never overwrite an existing file */
    const int result_b = gemm_mhd_write(fname, b, *k, *n, *ldb, *transb, beta, ncomponents, &settings);
    if (EXIT_SUCCESS != result_b && 0 != ozaki_verbose) {
      fprintf(stderr, "ERROR: dumping B-matrix to %s failed!\n", fname);
    }
    result |= result_b;
  }
  else fclose(file);

  if (0 > ozaki_dump) {
    if (0 > slurm) LIBXS_SNPRINTF(fname, sizeof(fname), GEMM_LABEL "-%u-%i-c.mhd", rid, gemm_diff.r);
    else LIBXS_SNPRINTF(fname, sizeof(fname), GEMM_LABEL "-%i-%u-%i-c.mhd", slurm, rid, gemm_diff.r);
    file = fopen(fname, "rb");
    if (NULL == file) { /* Never overwrite an existing file */
      const GEMM_REAL_TYPE scale[] = {0, 0};
      const char transc = 'N';
      const int result_c = gemm_mhd_write(fname, c, *m, *n, *ldc, transc, scale, ncomponents, &settings);
      if (EXIT_SUCCESS != result_c && 0 != ozaki_verbose) {
        fprintf(stderr, "ERROR: dumping C-matrix to %s failed!\n", fname);
      }
      result |= result_c;
    }
    else fclose(file);
  }

  if (0 < ozaki_verbose) {
    fprintf(stderr, GEMM_LABEL "[%i|%i]: ", gemm_diff.r, rid);
    print_gemm(stderr, 2 /*compact*/, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  }

  if (EXIT_SUCCESS == result) { /* avoid repeated dumps */
    switch (ozaki_idx) {
      case 1: ozaki_eps = gemm_diff.linf_abs; break;
      case 2: ozaki_eps = gemm_diff.linf_rel; break;
      case 3: ozaki_eps = gemm_diff.l2_rel; break;
      default: ozaki_eps = libxs_matdiff_epsilon(&gemm_diff);
    }
    ozaki_rsq = gemm_diff.rsq;
  }

  LIBXS_ATOMIC_RELEASE(&gemm_lock, LIBXS_ATOMIC_LOCKORDER);
  return result;
}


/**
 * Post-diff processing: accumulate into global diff, verbose output,
 * matrix dumps, and conditional exit. Called after a _diff kernel returns.
 */
LIBXS_INLINE void ozaki_post_diff(GEMM_ARGDECL, const char* label, size_t ncomponents, libxs_matdiff_t* diff)
{
  libxs_matdiff_t call_diff = *diff;
  LIBXS_ATOMIC_ACQUIRE(&gemm_lock, LIBXS_NPAUSE_LOCK, LIBXS_ATOMIC_LOCKORDER);
  libxs_matdiff_reduce(&gemm_diff, diff);
  call_diff.r = gemm_diff.r;
  LIBXS_ATOMIC_RELEASE(&gemm_lock, LIBXS_ATOMIC_LOCKORDER);
  if (1 < ozaki_verbose || 0 > ozaki_verbose) {
    const int nth = (0 < ozaki_verbose ? ozaki_verbose : 1);
    if (0 == (call_diff.r % nth)) {
      if (0 <= ozaki_stat) print_diff(stderr, label, 0 /*detail*/, &call_diff);
      else {
        fprintf(stderr, "%s[%i|%i]: ", label, call_diff.r, libxs_rid());
        print_gemm(stderr, LIBXS_ABS(ozaki_stat), transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
      }
    }
  }
  if (ozaki_diff_exceeds(&call_diff) || -1 > ozaki_verbose || (-1 > ozaki_dump && call_diff.r == -ozaki_dump) ||
      (call_diff.r == ozaki_dump))
  {
    print_diff(stderr, label, 0 /*detail*/, &call_diff);
    {
      const int result = gemm_dump_matrices(GEMM_ARGPASS, ncomponents);
      if (0 != ozaki_exit) exit(EXIT_SUCCESS == result ? EXIT_FAILURE : result);
    }
  }
}
