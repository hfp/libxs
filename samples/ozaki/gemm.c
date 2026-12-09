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
#include <libxs/libxs_timer.h>
#include <libxs/libxs_rng.h>
#if defined(__LIBXSTREAM)
# include <libxstream/libxstream_opencl.h>
#endif

/**
 * Weak references: gemm-blas.x links without the Ozaki library,
 * so these symbols may be undefined. CHECK should not be used
 * with gemm-blas.x (the variables resolve to zero-address).
 */
LIBXS_PRAGMA_WEAK(gemm_original)
LIBXS_PRAGMA_WEAK(ozaki_verbose)
LIBXS_PRAGMA_WEAK(gemm_diff)
LIBXS_PRAGMA_WEAK(GEMM_REAL)
LIBXS_PRAGMA_WEAK(zgemm_reference)


static double gemm_duration(double* times, int nrepeat, double total);
static GEMM_INT_TYPE gemm_xrow(int s, int xrows, GEMM_INT_TYPE m);
static void* gemm_host_malloc(size_t nbytes, int hostmem);
static void gemm_host_free(void* ptr, int hostmem);


int main(int argc, char* argv[])
{
  const char* const nrepeat_env = getenv("NREPEAT");
  /* GEMM_HOSTMEM=1 uses the offload library's page-locked allocator instead
   * of malloc, separating the device-reach cost from the pinned-memory cost.
   * Default is 0: a real dgemm caller cannot choose the allocator, so 0
   * matches a drop-in replacement and 1 is the achievable ceiling. */
  const char* const env_hostmem = getenv("GEMM_HOSTMEM");
  const int hostmem = (NULL != env_hostmem && 0 != *env_hostmem) ? atoi(env_hostmem) : 0;
  const char* const env_check = getenv("CHECK");
  const char* const env_evil = getenv("EVIL");
  const double check = (NULL == env_check || 0 == *env_check) ? 0 : atof(env_check);
  const int evil_raw = (NULL != env_evil && 0 != *env_evil) ? atoi(env_evil) : 0;
  const int evil = evil_raw < 0 ? -evil_raw : evil_raw;
  const int evil_perelement = (evil_raw < 0);
  /**
   * TAME=n keeps n mantissa bits of the operands and clears the rest (24: data promoted from
   * single precision, 1: powers of two), the opposite axis of EVIL; zero leaves them untouched.
   * Not a cheat: bits that are already zero are what an implementation may exploit, so TAME=n
   * and TAME=0 answer different questions and both are exact.
   */
  const char* const env_tame = getenv("TAME");
  const int tame = (NULL != env_tame && 0 != *env_tame) ? atoi(env_tame) : 0;
  /**
   * SCALE=s multiplies both operands by 2^s after generation, which tests
   * whether the decomposition is invariant to the operands' scale. A power of
   * two is the case an exponent-based scaling must handle exactly: it shifts
   * every exponent by s and nothing else, so eps and rsq are expected to be
   * bit-identical across s. A scaling derived from a logarithm of a norm need
   * not be, and the published fast mode of the modular scheme is not.
   */
  const char* const env_scale = getenv("SCALE");
  const int scale_exp = (NULL != env_scale && 0 != *env_scale) ? atoi(env_scale) : 0;
  /**
   * SHIFT=1 with EVIL=e (e > 0) circularly shifts and permutes what EVIL spans, so that every
   * row and column has the same norm and no scaling of rows or columns narrows the span (see
   * the generation below). Real operands only.
   */
  const char* const env_shift = getenv("SHIFT");
  const int shift = (NULL != env_shift && 0 != *env_shift) ? atoi(env_shift) : 0;
  /**
   * GRADE applies the componentwise criterion of the graded BLAS accuracy tests,
   * |fl(AB) - AB| <= f(n) * u * (|alpha||A||B| + |beta||C|), with f(n) linear in n.
   * It answers a different question than CHECK: CHECK compares one scalar against a
   * fixed threshold (1e-10 for double), loose enough to pass results that are lossy but
   * not broken.
   * The bound here scales with the data, so it needs no per-case tuning, and rsq cannot
   * substitute for either: it is 1 - SS_res/SS_tot and saturates at 1 unless the output
   * degenerates. Costs one more reference GEMM and one m-by-n buffer.
   */
  const char* const env_grade = getenv("GRADE");
  /* Negative reports the grade without gating: a deliberately trimmed run gives up precision
   * on purpose, so the criterion it would be held to is not the one it claims. */
  const int grade = (NULL != env_grade && 0 != *env_grade) ? atoi(env_grade) : 0;
  double grade_max = -1.0;
  /**
   * XREF=r grades against a compensated reference (libxs_dot2_gemm) on r rows spread over C,
   * all rows if r is negative or at least m. A BLAS reference rounds as much as the
   * result it grades, so it cannot tell an exact product from a DGEMM, and an error read off
   * it is partly its own. Costs O(rnk) per call replayed, serial per row.
   */
  const char* const env_xref = getenv("XREF");
  const int xref = (NULL != env_xref && 0 != *env_xref) ? atoi(env_xref) : 0;
  double xgrade_max = -1.0;
  GEMM_REAL_TYPE* x_ref = NULL;
  int xrows = 0;
  const int nrep = (NULL == nrepeat_env ? 3 : atoi(nrepeat_env));
  const int nrepeat = (0 < nrep ? nrep : 1);
  GEMM_INT_TYPE m = (1 < argc ? atoi(argv[1]) : 257);
  GEMM_INT_TYPE n = (2 < argc ? atoi(argv[2]) : m);
  GEMM_INT_TYPE k = (3 < argc ? atoi(argv[3]) : m);
  const int ta = (4 < argc ? atoi(argv[4]) : 0);
  const int tb = (5 < argc ? atoi(argv[5]) : 0);
  GEMM_REAL_TYPE alpha = (6 < argc ? atof(argv[6]) : 1);
  GEMM_REAL_TYPE beta = (7 < argc ? atof(argv[7]) : 1);
  GEMM_INT_TYPE lda = (8 < argc ? atoi(argv[8]) : (0 == ta ? m : k));
  GEMM_INT_TYPE ldb = (9 < argc ? atoi(argv[9]) : (0 == tb ? k : n));
  GEMM_INT_TYPE ldc = (10 < argc ? atoi(argv[10]) : m);
  char transa = (0 == ta ? 'N' : 'T'), transb = (0 == tb ? 'N' : 'T');
  const GEMM_REAL_TYPE scale = (1 < nrepeat ? (1.0 / nrepeat) : 1);
  int result = EXIT_SUCCESS, file_input = 0, i;
#if defined(GEMM_COMPLEX)
  int complex_input = 1;
#else
  int complex_input = 0;
#endif
  GEMM_REAL_TYPE complex_alpha[2] = { 0 }, complex_beta[2] = { 0 };
  GEMM_REAL_TYPE *a = NULL, *b = NULL, *c = NULL, *c_ref = NULL, *c_bnd = NULL;
  GEMM_INT_TYPE a_rows, a_cols, b_rows, b_cols;
  size_t nc = 1;
  libxs_matdiff_t diff;

  libxs_init();
  libxs_matdiff_clear(&diff); /* diff.r reports whether the reference ran */

#if defined(GEMM_COMPLEX)
  /* Complex mode: alpha and beta are [real, imag] pairs */
  complex_alpha[0] = alpha;
  complex_alpha[1] = 0.0;
  complex_beta[0] = beta;
  complex_beta[1] = 0.0;
#endif

  if (2 < argc && 0 == m) { /* Indicate filename(s) */
    GEMM_REAL_TYPE scalar[2] = { 0 };
    GEMM_INT_TYPE dim0, dim1;
    size_t ncomp = 0;
    gemm_mhd_settings_t settings_a;
    if (EXIT_SUCCESS == gemm_mhd_read(argv[1], &dim0, &dim1, &transa, &lda, scalar, &ncomp, &settings_a, NULL)) {
      /* MHD stores physical layout: trans='N' is (m,k), trans='C'/'T' is (k,m) */
      if ('N' == transa || 'n' == transa) {
        m = dim0;
        if (3 >= argc) k = dim1;
        else k = atoi(argv[3]);
      }
      else {
        m = dim1;
        if (3 >= argc) k = dim0;
        else k = atoi(argv[3]);
      }
      if (4 >= argc) { /*transa from file*/
      }
      else transa = (0 == ta ? 'N' : 'T');
      if (6 >= argc) alpha = scalar[0];
      else alpha = atof(argv[6]);
      if (8 >= argc) { /*lda from file*/
      }
      else lda = atoi(argv[8]);
      if (10 >= argc) {
        ldc = (0 < settings_a.ldc) ? settings_a.ldc : m;
      }
      if (2 == ncomp) {
        complex_alpha[0] = scalar[0];
        complex_alpha[1] = scalar[1];
      }
      complex_input = (2 == ncomp);
      file_input |= 0x1;
    }
    if (0 == n) {
      size_t ncomp_b = 0;
      const int b_read = gemm_mhd_read(argv[2], &dim0, &dim1, &transb, &ldb, scalar, &ncomp_b, NULL, NULL);
      /* MHD stores physical layout: transb='N' is (k,n), transb='C'/'T' is (n,k) */
      if (EXIT_SUCCESS == b_read) {
        const GEMM_INT_TYPE bk = ('N' == transb || 'n' == transb) ? dim0 : dim1;
        const GEMM_INT_TYPE bn = ('N' == transb || 'n' == transb) ? dim1 : dim0;
        if (k == bk && ncomp_b == ncomp) {
          n = bn;
          if (5 >= argc) { /*transb from file*/
          }
          else transb = (0 == tb ? 'N' : 'T');
          if (7 >= argc) beta = scalar[0];
          else beta = atof(argv[7]);
          if (9 >= argc) { /*ldb from file*/
          }
          else ldb = atoi(argv[9]);
          if (2 == ncomp_b) {
            complex_beta[0] = scalar[0];
            complex_beta[1] = scalar[1];
          }
          file_input |= 0x2;
        }
        else {
          fprintf(stderr, "Mismatched files: A implies k=%i but B has k=%i\n", (int)k, (int)bk);
        }
      }
    }
  }

  a_rows = ('N' == transa || 'n' == transa) ? m : k;
  a_cols = ('N' == transa || 'n' == transa) ? k : m;
  b_rows = ('N' == transb || 'n' == transb) ? k : n;
  b_cols = ('N' == transb || 'n' == transb) ? n : k;

  if (1 > m || 1 > n || 1 > k || lda < a_rows || ldb < b_rows || ldc < m) {
    fprintf(stderr, "Invalid dimensions: m=%i n=%i k=%i lda=%i(>=%i) ldb=%i(>=%i) ldc=%i(>=%i)\n", (int)m, (int)n, (int)k, (int)lda,
      (int)a_rows, (int)ldb, (int)b_rows, (int)ldc, (int)m);
    result = EXIT_FAILURE;
  }

  /* Reals per element: the generators below must cover the whole buffer */
  nc = (0 != complex_input ? 2 : 1);

  if (EXIT_SUCCESS == result) {
    a = (GEMM_REAL_TYPE*)gemm_host_malloc(sizeof(GEMM_REAL_TYPE) * nc * lda * a_cols, hostmem);
    b = (GEMM_REAL_TYPE*)gemm_host_malloc(sizeof(GEMM_REAL_TYPE) * nc * ldb * b_cols, hostmem);
    c = (GEMM_REAL_TYPE*)gemm_host_malloc(sizeof(GEMM_REAL_TYPE) * nc * ldc * n, hostmem);
    c_ref = (GEMM_REAL_TYPE*)gemm_host_malloc(sizeof(GEMM_REAL_TYPE) * nc * ldc * n, hostmem);
    if (NULL != a && NULL != b && NULL != c && NULL != c_ref) {
      if (0 == file_input || 0 == beta) {
        LIBXS_MATRNG(GEMM_INT_TYPE, GEMM_REAL_TYPE, 0, c,
          (GEMM_INT_TYPE)(nc * m), n, (GEMM_INT_TYPE)(nc * ldc), scale);
      }
      else memset(c, 0, sizeof(GEMM_REAL_TYPE) * nc * ldc * n);
      memcpy(c_ref, c, sizeof(GEMM_REAL_TYPE) * nc * ldc * n);
      if (0 != xref) { /* the rows of C before any call, which is where the replay starts */
        xrows = (int)((0 < xref && xref < m) ? xref : m);
        x_ref = (GEMM_REAL_TYPE*)malloc(sizeof(GEMM_REAL_TYPE) * nc * xrows * n);
        if (NULL != x_ref) {
          GEMM_INT_TYPE xj;
          int xs;
          size_t xc;
          for (xj = 0; xj < n; ++xj) {
            for (xs = 0; xs < xrows; ++xs) {
              const size_t src = nc * ((size_t)xj * ldc + gemm_xrow(xs, xrows, m));
              for (xc = 0; xc < nc; ++xc) x_ref[nc * ((size_t)xj * xrows + xs) + xc] = c[src + xc];
            }
          }
        }
        else result = EXIT_FAILURE;
      }
      /* |C| has to be captured here: the reference GEMM overwrites c_ref and c. */
      if (0 != grade && 0 == complex_input) {
        c_bnd = (GEMM_REAL_TYPE*)gemm_host_malloc(sizeof(GEMM_REAL_TYPE) * ldc * n, hostmem);
        if (NULL != c_bnd) {
          size_t ti;
          for (ti = 0; ti < (size_t)ldc * n; ++ti) {
            c_bnd[ti] = (GEMM_REAL_TYPE)fabs((double)c[ti]);
          }
        }
      }
    }
    else result = EXIT_FAILURE;
  }

  print_gemm(stdout, 0, &transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);

  /**
   * Per-element exponent spread degrades componentwise accuracy steeply, and far below the
   * significand width, wherever one alignment per row and column is all there is. The cause
   * is the accumulated sum of partially aligned terms rather than any single element leaving
   * the window. eps does not show it, being dominated by the largest entries. The device
   * certificate (LIBXSTREAM_OZAKI_GRADE) adds exponent windows where its bound fails; other
   * paths do not, and the boundary rises with n, so GRADE decides the case.
   */
  if (0 != evil_perelement && 8 < evil) {
    fprintf(stderr, "WARNING: EVIL=-%i spreads exponents per element; without exponent windows"
                    " componentwise accuracy degrades steeply (check GRADE, not eps)\n", evil);
  }

  if (EXIT_SUCCESS == result) {
    if (0x1 & file_input) {
      result = gemm_mhd_read(argv[1], NULL, NULL, NULL, NULL, NULL, NULL, NULL, a);
    }
    else if (0 != evil && 0 != evil_perelement) {
      const int abs_evil = evil < 0 ? -evil : evil;
      const int sign_evil = evil < 0 ? -1 : 1;
      const size_t nelem = (size_t)lda * (size_t)a_cols;
      const size_t coprime = libxs_coprime2(nelem);
      GEMM_INT_TYPE ci, ri;
      LIBXS_MATRNG(GEMM_INT_TYPE, GEMM_REAL_TYPE, 0, a,
        (GEMM_INT_TYPE)(nc * a_rows), a_cols, (GEMM_INT_TYPE)(nc * lda), scale);
      for (ci = 0; ci < a_cols; ++ci) {
        for (ri = 0; ri < a_rows; ++ri) {
          const size_t idx = (size_t)ci * lda + ri;
          const int e = sign_evil * (int)(abs_evil * (coprime * idx % nelem) / nelem);
          a[idx] = (GEMM_REAL_TYPE)ldexp((double)a[idx], e);
        }
      }
    }
    else {
      LIBXS_MATRNG(GEMM_INT_TYPE, GEMM_REAL_TYPE, evil, a,
        (GEMM_INT_TYPE)(nc * a_rows), a_cols, (GEMM_INT_TYPE)(nc * lda), scale);
    }
  }

  if (EXIT_SUCCESS == result) {
    if (0x2 & file_input) {
      result = gemm_mhd_read(argv[2], NULL, NULL, NULL, NULL, NULL, NULL, NULL, b);
    }
    else if (0 != evil && 0 != evil_perelement) {
      const int abs_evil = evil < 0 ? -evil : evil;
      const int sign_evil = evil < 0 ? 1 : -1;
      const size_t nelem = (size_t)ldb * (size_t)b_cols;
      const size_t coprime = libxs_coprime2(nelem);
      GEMM_INT_TYPE ci, ri;
      LIBXS_MATRNG(GEMM_INT_TYPE, GEMM_REAL_TYPE, 0, b,
        (GEMM_INT_TYPE)(nc * b_rows), b_cols, (GEMM_INT_TYPE)(nc * ldb), scale);
      for (ci = 0; ci < b_cols; ++ci) {
        for (ri = 0; ri < b_rows; ++ri) {
          const size_t idx = (size_t)ci * ldb + ri;
          const int e = sign_evil * (int)(abs_evil * (coprime * idx % nelem) / nelem);
          b[idx] = (GEMM_REAL_TYPE)ldexp((double)b[idx], e);
        }
      }
    }
    else {
      LIBXS_MATRNG(GEMM_INT_TYPE, GEMM_REAL_TYPE, -evil, b,
        (GEMM_INT_TYPE)(nc * b_rows), b_cols, (GEMM_INT_TYPE)(nc * ldb), scale);
    }
  }

  /**
   * SHIFT: x in [1,2) and exponents d spaced evenly over [-e, e] along K. Row i of A is x * 2^d
   * circularly shifted right by i, column j of B is x * 2^-d shifted down by j, then the rows
   * and columns of both are permuted at random (along K by one permutation for both). Every
   * product is positive, so a GEMM in floating point computes each entry to high relative
   * accuracy, also the smallest ones (the diagonal before permuting), whose terms sit up to 2e
   * binades below the largest elements of their row and column.
   */
  if (EXIT_SUCCESS == result && 0 != shift && 0 == file_input && 0 == complex_input && 0 < evil_raw) {
    double* const x = (double*)malloc(sizeof(double) * (size_t)k);
    int* const d = (int*)malloc(sizeof(int) * (size_t)k);
    GEMM_INT_TYPE* const p1 = (GEMM_INT_TYPE*)malloc(sizeof(GEMM_INT_TYPE) * (size_t)m);
    GEMM_INT_TYPE* const p2 = (GEMM_INT_TYPE*)malloc(sizeof(GEMM_INT_TYPE) * (size_t)n);
    GEMM_INT_TYPE* const p3 = (GEMM_INT_TYPE*)malloc(sizeof(GEMM_INT_TYPE) * (size_t)k);
    if (NULL != x && NULL != d && NULL != p1 && NULL != p2 && NULL != p3) {
      const int na = ('N' == transa || 'n' == transa), nb = ('N' == transb || 'n' == transb);
      GEMM_INT_TYPE *perm[3], len[3], si, sj, sl, sr;
      int sp;
      perm[0] = p1; perm[1] = p2; perm[2] = p3;
      len[0] = m; len[1] = n; len[2] = k;
      libxs_rng_set_seed(1);
      for (sl = 0; sl < k; ++sl) {
        x[sl] = 1.0 + libxs_rng_f64();
        d[sl] = (int)LIBXS_ROUND(2.0 * evil_raw * sl / (1 < k ? (double)(k - 1) : 1.0)) - evil_raw;
      }
      for (sp = 0; sp < 3; ++sp) { /* Fisher-Yates */
        for (sl = 0; sl < len[sp]; ++sl) perm[sp][sl] = sl;
        for (sl = len[sp] - 1; 0 < sl; --sl) {
          const GEMM_INT_TYPE t = perm[sp][sl];
          sr = (GEMM_INT_TYPE)libxs_rng_u32((unsigned int)(sl + 1));
          perm[sp][sl] = perm[sp][sr];
          perm[sp][sr] = t;
        }
      }
      for (sl = 0; sl < k; ++sl) { /* A(p1[i], p3[l]) and B(p3[l], p2[j]) */
        for (si = 0; si < m; ++si) {
          const GEMM_INT_TYPE s0 = ((sl - si) % k + k) % k;
          const size_t idx = na ? ((size_t)p3[sl] * lda + p1[si]) : ((size_t)p1[si] * lda + p3[sl]);
          a[idx] = (GEMM_REAL_TYPE)ldexp(x[s0], d[s0]);
        }
        for (sj = 0; sj < n; ++sj) {
          const GEMM_INT_TYPE s0 = ((sl - sj) % k + k) % k;
          const size_t idx = nb ? ((size_t)p2[sj] * ldb + p3[sl]) : ((size_t)p3[sl] * ldb + p2[sj]);
          b[idx] = (GEMM_REAL_TYPE)ldexp(x[s0], -d[s0]);
        }
      }
    }
    else result = EXIT_FAILURE;
    free(x);
    free(d);
    free(p1);
    free(p2);
    free(p3);
  }
  else if (0 != shift && EXIT_SUCCESS == result) {
    fprintf(stderr, "WARNING: SHIFT=%i needs EVIL > 0 and real generated operands, ignored\n", shift);
  }

  /* Applied after both operands exist, so file input and every EVIL variant see it alike. */
  if (EXIT_SUCCESS == result && 0 < tame) {
    const int mant = (int)(sizeof(GEMM_REAL_TYPE) == sizeof(double) ? 53 : 24);
    const int drop = (tame < mant) ? (mant - tame) : 0;
    if (0 < drop) {
      const size_t na = (size_t)nc * lda * a_cols, nb = (size_t)nc * ldb * b_cols;
      size_t ti;
      if (sizeof(GEMM_REAL_TYPE) == sizeof(double)) {
        const unsigned long long mask = ~((1ULL << drop) - 1ULL);
        union { double d; unsigned long long u; } v;
        for (ti = 0; ti < na; ++ti) { v.d = (double)a[ti]; v.u &= mask; a[ti] = (GEMM_REAL_TYPE)v.d; }
        for (ti = 0; ti < nb; ++ti) { v.d = (double)b[ti]; v.u &= mask; b[ti] = (GEMM_REAL_TYPE)v.d; }
      }
      else {
        const unsigned int mask = ~((1U << drop) - 1U);
        union { float f; unsigned int u; } v;
        for (ti = 0; ti < na; ++ti) { v.f = (float)a[ti]; v.u &= mask; a[ti] = (GEMM_REAL_TYPE)v.f; }
        for (ti = 0; ti < nb; ++ti) { v.f = (float)b[ti]; v.u &= mask; b[ti] = (GEMM_REAL_TYPE)v.f; }
      }
    }
  }

  /* After TAME, so the mantissa mask sees the generated values and not scaled ones:
   * the two knobs are then independent and a sweep over one holds the other fixed. */
  if (EXIT_SUCCESS == result && 0 != scale_exp) {
    const GEMM_REAL_TYPE factor = (GEMM_REAL_TYPE)libxs_pow2(scale_exp);
    const size_t na = (size_t)nc * lda * a_cols, nb = (size_t)nc * ldb * b_cols;
    size_t ti;
    for (ti = 0; ti < na; ++ti) a[ti] *= factor;
    for (ti = 0; ti < nb; ++ti) b[ti] *= factor;
  }

  /* Stamped on every run: rows from different generators are otherwise indistinguishable. */
  if (EXIT_SUCCESS == result) {
    fprintf(stderr, "DATA: matrng=%i evil=%i tame=%i scale=%i%s\n",
      LIBXS_MATRNG_VERSION, evil_raw, tame, scale_exp, 0 != shift ? " shift=1" : "");
  }

  if (EXIT_SUCCESS == result) {
    const GEMM_REAL_TYPE* const ga = (0 != complex_input) ? complex_alpha : &alpha;
    const GEMM_REAL_TYPE* const gb = (0 != complex_input) ? complex_beta : &beta;
    const double gflops = (0 != complex_input ? 8.0 : 2.0) * m * n * k * 1E-9;
    double* const times = (double*)malloc((size_t)nrepeat * sizeof(double));
    libxs_timer_tick_t start;
    double duration;
    /* Warmup: untimed call to trigger lazy initialization (JIT, etc.) */
    if (0 != complex_input) ZGEMM(&transa, &transb, &m, &n, &k, ga, a, &lda, b, &ldb, gb, c, &ldc);
    else GEMM(&transa, &transb, &m, &n, &k, ga, a, &lda, b, &ldb, gb, c, &ldc);
    start = libxs_timer_tick();
    for (i = 0; i < nrepeat; ++i) {
      const libxs_timer_tick_t tick = libxs_timer_tick();
      if (0 != complex_input) ZGEMM(&transa, &transb, &m, &n, &k, ga, a, &lda, b, &ldb, gb, c, &ldc);
      else GEMM(&transa, &transb, &m, &n, &k, ga, a, &lda, b, &ldb, gb, c, &ldc);
      if (NULL != times) times[i] = libxs_timer_duration(tick, libxs_timer_tick());
    }
    duration = gemm_duration(times, nrepeat, libxs_timer_duration(start, libxs_timer_tick()));
    printf("OZAKI GEMM: %.3f ms (%.1f GFLOPS/s)", 1E3 * duration, gflops / duration);
    /* The spread is the point of the median: it is what an unpinned run shows. */
    if (NULL != times && 1 < nrepeat) {
      printf(" [%i calls %.3f-%.3f ms]", nrepeat, 1E3 * times[0], 1E3 * times[nrepeat-1]);
    }
    printf("\n");
    free(times);
  }

  /**
   * The reference replays the calls made above: with beta non-zero, C accumulates over the
   * warmup and every timed call, each rounded by the GEMM that made it, so the result being
   * graded is that sequence and not one product. A and B are intact only up to here.
   */
  if (EXIT_SUCCESS == result && NULL != x_ref) {
    const GEMM_REAL_TYPE* const ga = (0 != complex_input) ? complex_alpha : &alpha;
    const GEMM_REAL_TYPE* const gb = (0 != complex_input) ? complex_beta : &beta;
    const libxs_data_t dt = (0 != complex_input) ? (GEMM_IS_DOUBLE ? LIBXS_DATATYPE_C64 : LIBXS_DATATYPE_C32)
                                                 : LIBXS_DATATYPE(GEMM_REAL_TYPE);
    const int ncalls = (0 != gb[0] || (0 != complex_input && 0 != gb[1])) ? (nrepeat + 1) : 1;
    const int transposed = ('N' != transa && 'n' != transa);
    int xs, nfail = 0;
#if defined(_OPENMP)
#   pragma omp parallel for reduction(+:nfail) schedule(dynamic)
#endif
    for (xs = 0; xs < xrows; ++xs) {
      const GEMM_INT_TYPE row = gemm_xrow(xs, xrows, m);
      const GEMM_REAL_TYPE* const arow = a + nc * (0 == transposed ? (size_t)row : ((size_t)row * lda));
      int r;
      for (r = 0; r < ncalls; ++r) {
        if (EXIT_SUCCESS != libxs_dot2_gemm(dt, transa, transb, 1, (int)n, (int)k, ga, arow, (int)lda,
          b, (int)ldb, gb, x_ref + nc * xs, xrows))
        {
          ++nfail;
        }
      }
    }
    if (0 != nfail) {
      fprintf(stderr, "ERROR: XREF reference failed on %i row(s): arguments, or no compensation in this build\n", nfail);
      result = EXIT_FAILURE;
    }
  }

  if (EXIT_SUCCESS == result) {
    const GEMM_REAL_TYPE* const ga = (0 != complex_input) ? complex_alpha : &alpha;
    const GEMM_REAL_TYPE* const gb = (0 != complex_input) ? complex_beta : &beta;
    /* gemm_original: resolved via dlsym (LD_PRELOAD); GEMM_REAL: static --wrap */
    const gemm_function_t ref_gemm = (NULL != &gemm_original && NULL != gemm_original) ? gemm_original
                                                                                       : (NULL != &GEMM_REAL ? GEMM_REAL : NULL);
    /* ZGEMM is intercepted, so the complex reference has to be asked for by name */
    const gemm_function_t ref = (0 == complex_input) ? ref_gemm
                                                     : (NULL != &zgemm_reference ? zgemm_reference : NULL);
    if (NULL != ref) {
      const double gflops = (0 != complex_input ? 8.0 : 2.0) * m * n * k * 1E-9;
      double* const times = (double*)malloc((size_t)nrepeat * sizeof(double));
      /* c_ref still holds the original C, and the warmup counts as a call */
      const double opnorm = gemm_opnorm(&transa, &transb, &m, &n, &k, ga, a, &lda, b, &ldb, gb, c_ref, &ldc,
        (size_t)nc, nrepeat + 1);
      libxs_timer_tick_t start;
      double duration;
      /* Warmup */
      ref(&transa, &transb, &m, &n, &k, ga, a, &lda, b, &ldb, gb, c_ref, &ldc);
      start = libxs_timer_tick();
      for (i = 0; i < nrepeat; ++i) {
        const libxs_timer_tick_t tick = libxs_timer_tick();
        ref(&transa, &transb, &m, &n, &k, ga, a, &lda, b, &ldb, gb, c_ref, &ldc);
        if (NULL != times) times[i] = libxs_timer_duration(tick, libxs_timer_tick());
      }
      /* Same statistic on both sides, or the ratio is not a comparison. */
      duration = gemm_duration(times, nrepeat, libxs_timer_duration(start, libxs_timer_tick()));
      printf("BLAS GEMM:  %.3f ms (%.1f GFLOPS/s)", 1E3 * duration, gflops / duration);
      if (NULL != times && 1 < nrepeat) {
        printf(" [%i calls %.3f-%.3f ms]", nrepeat, 1E3 * times[0], 1E3 * times[nrepeat-1]);
      }
      printf("\n");
      free(times);
      {
        const libxs_data_t dt = (0 != complex_input) ? (GEMM_IS_DOUBLE ? LIBXS_DATATYPE_C64 : LIBXS_DATATYPE_C32)
                                                     : LIBXS_DATATYPE(GEMM_REAL_TYPE);
        /**
         * One driver or the other, never both: libxs_matdiff_grade fills what libxs_matdiff
         * fills, and a second call would clear the info again, including the reference count
         * set below. A and B are dead once the reference ran, so |A| and |B| are formed in
         * place to bound the exact result by |alpha||A||B| + |beta||C|.
         */
        if (NULL != c_bnd) {
          const GEMM_REAL_TYPE absa = (GEMM_REAL_TYPE)fabs((double)alpha);
          const GEMM_REAL_TYPE absb = (GEMM_REAL_TYPE)fabs((double)beta);
          const size_t na = (size_t)lda * a_cols, nb = (size_t)ldb * b_cols;
          size_t ti;
          for (ti = 0; ti < na; ++ti) a[ti] = (GEMM_REAL_TYPE)fabs((double)a[ti]);
          for (ti = 0; ti < nb; ++ti) b[ti] = (GEMM_REAL_TYPE)fabs((double)b[ti]);
          ref(&transa, &transb, &m, &n, &k, &absa, a, &lda, b, &ldb, &absb, c_bnd, &ldc);
          result = libxs_matdiff_grade(&diff, dt, m, n, c_ref, c, c_bnd, &ldc, &ldc, &ldc);
          if (EXIT_SUCCESS == result) grade_max = diff.grade;
        }
        else result = libxs_matdiff(&diff, dt, m, n, c_ref, c, &ldc, &ldc);
      }
      if (EXIT_SUCCESS == result) {
        libxs_matdiff_opnorm(&diff, opnorm);
        diff.r = nrepeat;
        print_diff(stdout, (0 != complex_input ? ZGEMM_LABEL : GEMM_LABEL), 0 /*detail*/, &diff);
      }
    }
    else { /* fallback: checksum only (no reference GEMM available) */
      const libxs_data_t dt = (0 != complex_input) ? (GEMM_IS_DOUBLE ? LIBXS_DATATYPE_C64 : LIBXS_DATATYPE_C32)
                                                   : LIBXS_DATATYPE(GEMM_REAL_TYPE);
      result = libxs_matdiff(&diff, dt, m, n, NULL /*ref*/, c /*tst*/, NULL /*ldref*/, &ldc);
      if (EXIT_SUCCESS == result) {
        printf("l1_tst=%f ncalls=%i\n", diff.l1_tst, nrepeat);
      }
    }
  }

  /**
   * Against the compensated reference: the Ozaki result, and the BLAS result where one ran, so
   * the two errors are measured on one scale rather than one against the other. The grade
   * reuses the bound the BLAS grade formed, gathered on the same rows.
   */
  if (EXIT_SUCCESS == result && NULL != x_ref) {
    const libxs_data_t dt = (0 != complex_input) ? (GEMM_IS_DOUBLE ? LIBXS_DATATYPE_C64 : LIBXS_DATATYPE_C32)
                                                 : LIBXS_DATATYPE(GEMM_REAL_TYPE);
    const int has_blas = (0 < diff.r);
    const size_t nx = nc * (size_t)xrows * n;
    GEMM_REAL_TYPE* const x_tst = (GEMM_REAL_TYPE*)malloc(sizeof(GEMM_REAL_TYPE) * nx * (NULL != c_bnd ? 3 : 2));
    if (NULL != x_tst) {
      GEMM_REAL_TYPE* const x_blas = x_tst + nx;
      GEMM_REAL_TYPE* const x_bnd = (NULL != c_bnd ? (x_blas + nx) : NULL);
      libxs_matdiff_t dx, db;
      GEMM_INT_TYPE xj;
      int xs, xresult;
      size_t xc;
      libxs_matdiff_clear(&dx);
      libxs_matdiff_clear(&db);
      for (xj = 0; xj < n; ++xj) {
        for (xs = 0; xs < xrows; ++xs) {
          const size_t src = (size_t)xj * ldc + gemm_xrow(xs, xrows, m), dst = (size_t)xj * xrows + xs;
          for (xc = 0; xc < nc; ++xc) {
            x_tst[nc * dst + xc] = c[nc * src + xc];
            x_blas[nc * dst + xc] = c_ref[nc * src + xc];
          }
          if (NULL != x_bnd) x_bnd[dst] = c_bnd[src];
        }
      }
      if (NULL != x_bnd) {
        xresult = libxs_matdiff_grade(&dx, dt, xrows, (int)n, x_ref, x_tst, x_bnd, &xrows, &xrows, &xrows);
        if (EXIT_SUCCESS == xresult && 0 != has_blas) {
          xresult = libxs_matdiff_grade(&db, dt, xrows, (int)n, x_ref, x_blas, x_bnd, &xrows, &xrows, &xrows);
        }
      }
      else {
        xresult = libxs_matdiff(&dx, dt, xrows, (int)n, x_ref, x_tst, &xrows, &xrows);
        if (EXIT_SUCCESS == xresult && 0 != has_blas) {
          xresult = libxs_matdiff(&db, dt, xrows, (int)n, x_ref, x_blas, &xrows, &xrows);
        }
      }
      /* Keys carry a prefix: a bare linf_rel= would be read as the BLAS-relative error. */
      if (EXIT_SUCCESS == xresult) {
        printf("XREF: rows=%i ozaki_linf_rel=%.17g ozaki_l2_rel=%.17g", xrows, dx.linf_rel, dx.l2_rel);
        if (NULL != x_bnd) printf(" ozaki_grade=%g", dx.grade);
        if (0 != has_blas) {
          printf(" blas_linf_rel=%.17g blas_l2_rel=%.17g", db.linf_rel, db.l2_rel);
          if (NULL != x_bnd) printf(" blas_grade=%g", db.grade);
        }
        printf("\n");
        if (NULL != x_bnd) xgrade_max = dx.grade;
      }
      else result = xresult;
      free(x_tst);
    }
    else result = EXIT_FAILURE;
  }

  if (EXIT_SUCCESS == result && 0 != check) {
    /**
     * The outer diff is end-to-end and costs nothing: the reference it needs is
     * already run to time BLAS. The inner gemm_diff is per-call and finer, but
     * exists only under OZAKI_VERBOSE, which puts a reference GEMM inside the
     * timed loop. Whichever ran decides, and both is the stricter answer.
     */
    const int outer = (0 < diff.r), inner = (NULL != &gemm_diff && 0 < gemm_diff.r);
    const double eps_outer = (0 != outer ? libxs_matdiff_epsilon(&diff) : 0);
    const double eps_inner = (0 != inner ? libxs_matdiff_epsilon(&gemm_diff) : 0);
    const double epsilon = LIBXS_MAX(eps_outer, eps_inner);
    const double threshold = (0 < check) ? check : (sizeof(double) == sizeof(GEMM_REAL_TYPE) ? 1.0E-10 : 1.0E-3);
    if (0 == outer && 0 == inner) { /* a check with nothing to measure is not a pass */
      fprintf(stderr, "CHECK: no reference available\n");
      result = EXIT_FAILURE;
    }
    else if (threshold < epsilon) {
      fprintf(stderr, "CHECK: eps=%g exceeds threshold=%g\n", epsilon, threshold);
      result = EXIT_FAILURE;
    }
    else {
      fprintf(stderr, "CHECK: eps=%g (threshold=%g)\n", epsilon, threshold);
    }
  }

  /* Linear growth is the most a componentwise-stable O(n^3) product may show. The grade is
   * reported even when CHECK already failed, since that is where it says the most. */
  if (0 <= grade_max) {
    /**
     * f counts the summed terms, so it is K: the output width says nothing about how much
     * rounding a dot product accumulated, and the two coincide only for a square GEMM. The
     * constant matters as much as the slope here, because a decomposition rounds a
     * size-independent number of times on top of the accumulation, so a bound of K alone
     * leaves no margin at small K and would fail a correct result. Grade A constrains the
     * growth, not the constant, so the floor carries the part that does not grow. The
     * constant is sized for the device path, whose hierarchical reconstruction grades higher
     * than the host's, and stays below a trimmed or broken result.
     */
    const double fn = (double)k + 1024.0;
    const int graded = (grade_max <= fn);
    /* the compensated grade decides when present: a BLAS reference may miss the bound */
    const int gate = (0 < grade && 0 > xgrade_max);
    fprintf(stderr, "GRADE: a=%g f(n)=%g (%s)\n", grade_max, fn,
      0 != graded ? "pass" : (0 != gate ? "FAIL" : "advisory"));
    if (0 == graded && 0 != gate) result = EXIT_FAILURE;
    /* the same criterion on the compensated reference, the one an exactness claim needs */
    if (0 <= xgrade_max) {
      const int xgraded = (xgrade_max <= fn);
      fprintf(stderr, "GRADE XREF: a=%g f(n)=%g (%s)\n", xgrade_max, fn,
        0 != xgraded ? "pass" : (0 < grade ? "FAIL" : "advisory"));
      if (0 == xgraded && 0 < grade) result = EXIT_FAILURE;
    }
  }

  libxs_finalize();
  free(x_ref);
  gemm_host_free(c_bnd, hostmem);
  gemm_host_free(c_ref, hostmem);
  gemm_host_free(c, hostmem);
  gemm_host_free(b, hostmem);
  gemm_host_free(a, hostmem);

  return result;
}


static void* gemm_host_malloc(size_t nbytes, int hostmem)
{
  void* result = NULL;
#if defined(__LIBXSTREAM)
  if (0 != hostmem) {
    /* The page-locked allocator exists only where a device does: with no context
     * the allocation falls back to host-pool memory that is not locked, and the
     * run would still be recorded as page-locked. Asked of the offload library
     * rather than of OZAKI_OCL, so the answer has one authority and this driver
     * keeps no copy of the library's policy. */
    int ndevices = 0;
    if (EXIT_SUCCESS != libxstream_device_count(&ndevices) || 0 >= ndevices) {
      /* Once per process: every operand takes this branch and the reason is the same. */
      static int reported = 0;
      if (0 == reported) {
        reported = 1;
        fprintf(stderr, "ERROR: GEMM_HOSTMEM=%i found no device to page-lock for.\n", hostmem);
      }
    }
    else if (0 != nbytes && EXIT_SUCCESS == libxstream_init()) {
      if (EXIT_SUCCESS != libxstream_mem_host_allocate(&result, nbytes, NULL)) result = NULL;
    }
  }
  else {
    result = malloc(nbytes);
    /* Declare the operand: the library cannot discover a caller's pointer on
     * its own, so pinning is the caller's contract (LIBXSTREAM_PIN decides
     * what happens with the range; doing nothing is a valid answer). No
     * libxstream_init here: a CPU-only run must not bring up a device. */
    if (NULL != result) {
      LIBXS_EXPECT(EXIT_SUCCESS == libxstream_mem_host_pin(result, nbytes));
    }
  }
#else
  /* Requested but unavailable is an error, not a fallback: silently using
   * malloc here would be recorded as page-locked when it is not. */
  if (0 != hostmem) {
    static int reported = 0;
    if (0 == reported) {
      reported = 1;
      fprintf(stderr, "ERROR: GEMM_HOSTMEM=%i needs a LIBXSTREAM-enabled build.\n", hostmem);
    }
  }
  else result = malloc(nbytes);
#endif
  return result;
}


static void gemm_host_free(void* ptr, int hostmem)
{
#if defined(__LIBXSTREAM)
  if (0 != hostmem) { if (NULL != ptr) LIBXS_EXPECT(EXIT_SUCCESS == libxstream_mem_host_deallocate(ptr, NULL)); }
  else {
    if (NULL != ptr) LIBXS_EXPECT(EXIT_SUCCESS == libxstream_mem_host_unpin(ptr));
    free(ptr);
  }
#else
  LIBXS_UNUSED(hostmem);
  free(ptr);
#endif
}


/* Row of C that the s-th of xrows samples grades: evenly spread, first row included. */
static GEMM_INT_TYPE gemm_xrow(int s, int xrows, GEMM_INT_TYPE m)
{
  return (GEMM_INT_TYPE)(((size_t)s * (size_t)m) / (size_t)(0 < xrows ? xrows : 1));
}


/**
 * Time of one call out of nrepeat: the median of the per-call durations rather
 * than the mean of their sum. A host GEMM's spread is dominated by thread
 * placement, so a single migrated call moves a mean that is then read as a rate,
 * and the figure stops being comparable with the device side, which reports a
 * per-kernel median of its own. The median needs the samples, which is why the
 * caller collects them; they are sorted in place, so times[0] and
 * times[nrepeat-1] are the extremes afterwards. A NULL times (allocation
 * failed) leaves the mean of total as the only figure available.
 */
static double gemm_duration(double* times, int nrepeat, double total)
{
  double result;
  if (NULL != times && 0 < nrepeat) {
    int i;
    for (i = 1; i < nrepeat; ++i) { /* insertion sort: nrepeat counts repetitions, i.e. tens */
      const double t = times[i];
      int j = i;
      for (; 0 < j && times[j-1] > t; --j) times[j] = times[j-1];
      times[j] = t;
    }
    result = (0 == (nrepeat % 2)) ? (0.5 * (times[nrepeat/2-1] + times[nrepeat/2])) : times[nrepeat/2];
  }
  else result = total / (0 < nrepeat ? nrepeat : 1);
  return result;
}
