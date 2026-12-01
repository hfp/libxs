/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Per precision, i.e., included by libxs_ozaki.c once per INTERNAL_OZAKI_REAL (no include guard). */

/**
 * Extract IEEE-754 biased exponent and full mantissa (with implicit bit)
 * into uint64_t. Returns sign (+1 or -1); for zero/subnormal/NaN/Inf
 * sets exp_biased=0 and mantissa=0, returns +1.
 *
 * Special-value detection is done entirely via the raw exponent field
 * after bit-extraction, avoiding the previous float cast which was
 * incorrect for double precision (finite doubles > ~3.4e38 overflow
 * to float-Inf, producing a false positive).
 */
LIBXS_API_INLINE int INTERNAL_OZAKI_FN(ozaki_extract)(INTERNAL_OZAKI_REAL value, int16_t* exp_biased, uint64_t* mantissa)
{
  uint64_t bits;
  uint64_t frac;
  uint16_t exp_raw;
  int sign = 1;

  /* Fast zero check avoids bit extraction for the common sparse case */
  if (value == (INTERNAL_OZAKI_REAL)0) {
    *exp_biased = 0;
    *mantissa = 0;
  }
  else {
    sign = (value < (INTERNAL_OZAKI_REAL)0) ? -1 : 1;
    if (value < (INTERNAL_OZAKI_REAL)0) value = -value;

#if INTERNAL_OZAKI_IS_DOUBLE
    {
      union {
        double d;
        uint64_t u;
      } cvt;
      cvt.d = value;
      bits = cvt.u;
    }
#else
    {
      union {
        float f;
        uint32_t u;
      } cvt;
      cvt.f = value;
      bits = cvt.u;
    }
#endif
    exp_raw = (uint16_t)((bits >> INTERNAL_OZAKI_MANT_BITS) & INTERNAL_OZAKI_EXP_MASK);
    frac = bits & ((1ULL << INTERNAL_OZAKI_MANT_BITS) - 1ULL);

    /**
     * exp_raw == 0: subnormal (treated as zero).
     * exp_raw == INTERNAL_OZAKI_EXP_MASK: Inf (frac==0) or NaN (frac!=0).
     */
    if (0 == exp_raw || exp_raw == (uint16_t)INTERNAL_OZAKI_EXP_MASK) {
      *exp_biased = 0;
      *mantissa = 0;
      if (0 != exp_raw) sign = 1; /* NaN/Inf: return 1 */
    }
    else {
      *exp_biased = (int16_t)exp_raw;
      *mantissa = (1ULL << INTERNAL_OZAKI_MANT_BITS) | frac;
    }
  }
  return sign;
}


/**
 * Split a (pre-aligned) mantissa into signed 7-bit digits.
 * The mantissa is expected to be in the same format as produced
 * by INTERNAL_OZAKI_FN(ozaki_extract) (implicit bit at position INTERNAL_OZAKI_MANT_BITS),
 * but may have been right-shifted for exponent alignment.
 */
LIBXS_API_INLINE void INTERNAL_OZAKI_FN(ozaki1_split)(uint64_t mantissa, int sign, int8_t digits[INTERNAL_OZAKI1_MAXSLICES],
  int nslices)
{
  int s;
  if (0 == mantissa) {
    memset(digits, 0, sizeof(int8_t) * nslices);
  }
  else {
    LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI1_MAXSLICES_CAP, INTERNAL_OZAKI1_NSLICES_AVG)
    for (s = 0; s < nslices; ++s) {
      const int high = INTERNAL_OZAKI_MANT_BITS - (7 * s);
      if (high < 0) {
        digits[s] = 0;
        continue;
      }
      {
        const int low = high - 6;
        uint64_t chunk;
        if (low >= 0) {
          chunk = (mantissa >> low) & 0x7FULL;
        }
        else {
          const int width = high + 1;
          chunk = mantissa & ((1ULL << width) - 1ULL);
        }
        digits[s] = (int8_t)(sign * (int64_t)chunk);
      }
    }
  }
}


LIBXS_API_INLINE void INTERNAL_OZAKI_FN(ozaki1_gemm)(const internal_libxs_ozaki_call_t* call,
  const char* transa, const char* transb, const int* m, const int* n, const int* k,
  const INTERNAL_OZAKI_REAL* alpha, const INTERNAL_OZAKI_REAL* a, const int* lda, const INTERNAL_OZAKI_REAL* b,
  const int* ldb, const INTERNAL_OZAKI_REAL* beta, INTERNAL_OZAKI_REAL* c, const int* ldc)
{
  const int tarch = call->tarch;
  int8_t slice_low_bit[INTERNAL_OZAKI1_MAXSLICES];
  double pow2_low[INTERNAL_OZAKI1_MAXSLICES];
  const int ta = (*transa != 'N' && *transa != 'n');
  const int tb = (*transb != 'N' && *transb != 'n');
  const int M = *m, N = *n, K = *k;
  const int ldcv = *ldc;
  const int nslices = LIBXS_CLMP(call->n, 1, INTERNAL_OZAKI1_MAXSLICES);
  /* once per call, not per tile: the loop below runs inside a parallel region */
  const int oz1_flags = call->flags;
  /**
   * The pair cutoff starts at the slices the significand needs rather than at the complete
   * product: a pair (i,j) contributes about 2^-((i+j)*w) of the result, so the rest lands
   * below its last bit. Measured bit-identical there at every K from 512 to 8192 and on the
   * device path alike; one level further is where it breaks. A negative trim buys the
   * remainder back, up to the complete product.
   */
  const int cutoff_full = 2 * (nslices - 1);
  const int cutoff_base = LIBXS_MIN(sizeof(double) == sizeof(INTERNAL_OZAKI_REAL) ? 8 : 4, cutoff_full);
  const int trim = LIBXS_CLMP(call->trim, cutoff_base - cutoff_full, cutoff_base);
  const int cutoff = cutoff_base - trim;
  int eff_cutoff = cutoff, sma = -1, smb = -1;
  const int K_grp_size = (0 < call->maxk ? call->maxk : K);
  const int K_grp_max = LIBXS_MIN(K_grp_size, K);
  const int K_grp_pad = LIBXS_UP(K_grp_max, LIBXS_OZAKI_BLOCK_K);
  int8_t* a_slices = NULL;
  int8_t* b_slices = NULL;
  int* k_perm = NULL;
  int32_t* b_packed = NULL;
  internal_libxs_ozaki_xsmm_t xsmm;
  int use_xsmm = 0;
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
  int use_amx = 0;
#endif
  int16_t* expa_raw = NULL;
  int16_t* expb_raw = NULL;
  double* expa_fp = NULL;
  double* expb_fp = NULL;
  int s;
  LIBXS_ASSERT(LIBXS_DATATYPE_F64 == LIBXS_DATATYPE(INTERNAL_OZAKI_REAL) || LIBXS_DATATYPE_F32 == LIBXS_DATATYPE(INTERNAL_OZAKI_REAL));
  LIBXS_UNUSED(tarch); /* without x86 kernels */

  LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI1_MAXSLICES_CAP, INTERNAL_OZAKI1_NSLICES_AVG)
  for (s = 0; s < nslices; ++s) {
    const int high = INTERNAL_OZAKI_MANT_BITS - (7 * s);
    const int low = (high >= 0) ? (high - 6) : 0;
    slice_low_bit[s] = (low > 0 ? low : 0);
  }
  for (s = 0; s < nslices; ++s) {
    pow2_low[s] = libxs_pow2((int)slice_low_bit[s]);
  }

  a_slices = (int8_t*)libxs_malloc(call->pool, (size_t)nslices * M * K_grp_pad, 0);
  b_slices = (int8_t*)libxs_malloc(call->pool, (size_t)nslices * N * K_grp_pad, 0);
  if (LIBXS_SORT_IDENTITY < call->decay) {
    k_perm = (int*)libxs_malloc(call->pool, (size_t)K_grp_max * sizeof(int), 0);
  }
  if (NULL != call->xdispatch) { /* LIBXSMM ahead of the built-in kernels */
    if (EXIT_SUCCESS == internal_libxs_ozaki_xsmm_init(call, &xsmm, INTERNAL_OZAKI_XSMM_I8, M, K_grp_pad, K_grp_pad, 2)) {
      b_packed = (int32_t*)libxs_malloc(call->pool, (size_t)nslices * LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N) * K_grp_pad * LIBXS_OZAKI_BLOCK_N, 0);
      use_xsmm = (NULL != b_packed);
    }
  }
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
  /* The packed-B path has no scalar counterpart: b_packed stays NULL without 512-bit VNNI. */
  if (0 == use_xsmm && INTERNAL_OZAKI_VNNI512) {
    const int N_blocks = LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N);
    b_packed = (int32_t*)libxs_malloc(call->pool, (size_t)nslices * N_blocks * (K_grp_pad / 4) * LIBXS_OZAKI_BLOCK_N * sizeof(int32_t), 0);
  }
#endif
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
  use_amx = (NULL != b_packed && 0 == use_xsmm && LIBXS_X86_AVX512_AMX <= tarch);
#endif
  expa_raw = (int16_t*)libxs_malloc(call->pool, (size_t)M * sizeof(int16_t), 0);
  expb_raw = (int16_t*)libxs_malloc(call->pool, (size_t)N * sizeof(int16_t), 0);
  expa_fp = (double*)libxs_malloc(call->pool, (size_t)M * sizeof(double), 0);
  expb_fp = (double*)libxs_malloc(call->pool, (size_t)N * sizeof(double), 0);

#if defined(_OPENMP)
# pragma omp parallel
#endif
  {
    int row, col, ib, jb, mi, nj, kb_grp;
    int slice_a, slice_b;
    /**
     * Phase 3: scale C by beta (once, before K-group loop).
     * Per BLAS spec, beta=0 must zero C unconditionally (NaN/Inf safe).
     */
#if defined(_OPENMP)
#   pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE
#endif
    for (jb = 0; jb < N; ++jb) {
      INTERNAL_OZAKI_REAL* const cj = c + jb * ldcv;
      if ((INTERNAL_OZAKI_REAL)0 != *beta) {
        for (ib = 0; ib < M; ++ib) cj[ib] *= *beta;
      }
      else {
        for (ib = 0; ib < M; ++ib) cj[ib] = (INTERNAL_OZAKI_REAL)0;
      }
    }

    /* K-group loop: process K in chunks of call->maxk */
    for (kb_grp = 0; kb_grp < K; kb_grp += K_grp_size) {
      const int K_len = LIBXS_MIN(K_grp_size, K - kb_grp);

      /**
       * Compute K-permutation for smoothness (single-threaded).
       * B is K_len rows x N cols in column-major (non-transposed).
       */
      if (NULL != k_perm) {
#if defined(_OPENMP)
#       pragma omp single
#endif
        libxs_sort_smooth((libxs_sort_t)call->decay, (int)K_len, (int)N,
          b + (0 == tb ? (size_t)kb_grp : (size_t)kb_grp * (*ldb)),
          (int)*ldb, LIBXS_DATATYPE(INTERNAL_OZAKI_REAL), k_perm);
      }

      /* Phase 1: preprocess rows of A for this K-group */
#if defined(_OPENMP)
#     pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE nowait
#endif
      for (row = 0; row < M; ++row) {
        int16_t row_max_exp = 0;
        int kk;
        int ss;
        for (ss = 0; ss < nslices; ++ss) {
          memset(a_slices + (long)ss * M * K_grp_pad + (long)row * K_grp_pad, 0, (size_t)K_grp_pad);
        }
        for (kk = 0; kk < K_len; ++kk) {
          const int ksrc = kb_grp + (NULL != k_perm ? k_perm[kk] : kk);
          int16_t e;
          uint64_t mt;
          INTERNAL_OZAKI_FN(ozaki_extract)(a[LIBXS_INDEX(ta, *lda, row, ksrc)], &e, &mt);
          if (e > row_max_exp) row_max_exp = e;
        }
        expa_raw[row] = row_max_exp;
        for (kk = 0; kk < K_len; ++kk) {
          const int ksrc = kb_grp + (NULL != k_perm ? k_perm[kk] : kk);
          int16_t e;
          uint64_t mt;
          int sign;
          sign = INTERNAL_OZAKI_FN(ozaki_extract)(a[LIBXS_INDEX(ta, *lda, row, ksrc)], &e, &mt);
          if (0 != mt) {
            int delta = (int)row_max_exp - (int)e;
            uint64_t aligned = (delta < 64) ? (mt >> delta) : 0;
            int8_t tmp[INTERNAL_OZAKI1_MAXSLICES];
            INTERNAL_OZAKI_FN(ozaki1_split)(aligned, sign, tmp, nslices);
            LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI1_MAXSLICES_CAP, INTERNAL_OZAKI1_NSLICES_AVG)
            for (ss = 0; ss < nslices; ++ss) {
              a_slices[(long)ss * M * K_grp_pad + (long)row * K_grp_pad + kk] = tmp[ss];
            }
          }
        }
      }

      /* Phase 2: preprocess columns of B for this K-group */
#if defined(_OPENMP)
#     pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE
#endif
      for (col = 0; col < N; ++col) {
        int16_t col_max_exp = 0;
        int kk;
        int ss;
        for (ss = 0; ss < nslices; ++ss) {
          memset(b_slices + (long)ss * N * K_grp_pad + (long)col * K_grp_pad, 0, (size_t)K_grp_pad);
        }
        for (kk = 0; kk < K_len; ++kk) {
          const int ksrc = kb_grp + (NULL != k_perm ? k_perm[kk] : kk);
          int16_t e;
          uint64_t mt;
          INTERNAL_OZAKI_FN(ozaki_extract)(b[LIBXS_INDEX(tb, *ldb, ksrc, col)], &e, &mt);
          if (e > col_max_exp) col_max_exp = e;
        }
        expb_raw[col] = col_max_exp;
        for (kk = 0; kk < K_len; ++kk) {
          const int ksrc = kb_grp + (NULL != k_perm ? k_perm[kk] : kk);
          int16_t e;
          uint64_t mt;
          int sign;
          sign = INTERNAL_OZAKI_FN(ozaki_extract)(b[LIBXS_INDEX(tb, *ldb, ksrc, col)], &e, &mt);
          if (0 != mt) {
            int delta = (int)col_max_exp - (int)e;
            uint64_t aligned = (delta < 64) ? (mt >> delta) : 0;
            int8_t tmp[INTERNAL_OZAKI1_MAXSLICES];
            INTERNAL_OZAKI_FN(ozaki1_split)(aligned, sign, tmp, nslices);
            LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI1_MAXSLICES_CAP, INTERNAL_OZAKI1_NSLICES_AVG)
            for (ss = 0; ss < nslices; ++ss) {
              b_slices[(long)ss * N * K_grp_pad + (long)col * K_grp_pad + kk] = tmp[ss];
            }
          }
        }
      } /* implicit barrier: preprocessing done */

      /**
       * Adaptive cutoff: find highest occupied slice per side.
       * Slices beyond the maximum non-zero index contribute nothing;
       * skipping them reduces the GEMM pair count quadratically. The bounds
       * are reset first, single ensuring visibility and the barrier.
       */
#if defined(_OPENMP)
#     pragma omp single
#endif
      sma = smb = -1;
#if defined(_OPENMP)
#     pragma omp for reduction(max : sma) INTERNAL_OZAKI_OMP_SCHEDULE nowait
#endif
      for (row = 0; row < M; ++row) {
        int si;
        for (si = nslices - 1; si >= 0; --si) {
          const int8_t* sl = a_slices + (long)si * M * K_grp_pad + (long)row * K_grp_pad;
          int kk;
          for (kk = 0; kk < K_len; ++kk) {
            if (0 != sl[kk]) { sma = LIBXS_MAX(sma, si); si = 0; break; }
          }
        }
      }
#if defined(_OPENMP)
#     pragma omp for reduction(max : smb) INTERNAL_OZAKI_OMP_SCHEDULE
#endif
      for (col = 0; col < N; ++col) {
        int si;
        for (si = nslices - 1; si >= 0; --si) {
          const int8_t* sl = b_slices + (long)si * N * K_grp_pad + (long)col * K_grp_pad;
          int kk;
          for (kk = 0; kk < K_len; ++kk) {
            if (0 != sl[kk]) { smb = LIBXS_MAX(smb, si); si = 0; break; }
          }
        }
      }
      /* barrier from smb reduction ensures all threads see the update */
#if defined(_OPENMP)
#     pragma omp single
#endif
      {
        eff_cutoff = (sma >= 0 && smb >= 0) ? LIBXS_MIN(cutoff, sma + smb) : -1;
      }

      /**
       * Forward-difference decay diagnostic (first K-group, verbose only).
       * Uses libxs_fprint (1D) on int8 slice buffers to report per-axis Linf
       * at each derivative order - characterizes exploitable smoothness.
       */
#if defined(_OPENMP)
#     pragma omp single nowait
#endif
      if (0 != call->decay && 0 == kb_grp) {
        const int forder = LIBXS_MIN(LIBXS_FPRINT_MAXORDER, nslices);
        /* B layout per slice: [N][K_grp_pad], A layout per slice: [M][K_grp_pad] */
        size_t bshp[2], bstr[2], ashp[2], astr[2];
        libxs_fprint_t fp_k, fp_m, fp_n, fp;
        int ss, dd;
        bshp[0] = (size_t)N; bshp[1] = (size_t)K_len;
        bstr[0] = (size_t)K_grp_pad; bstr[1] = 1;
        ashp[0] = (size_t)M; ashp[1] = (size_t)K_len;
        astr[0] = (size_t)K_grp_pad; astr[1] = 1;
        memset(&fp_k, 0, sizeof(fp_k));
        memset(&fp_m, 0, sizeof(fp_m));
        memset(&fp_n, 0, sizeof(fp_n));
        for (ss = 0; ss < nslices; ++ss) {
          libxs_fprint(&fp, LIBXS_DATATYPE_I8, b_slices + (long)ss * N * K_grp_pad,
            2, bshp, bstr, forder, 1 /*axis=K*/, 0, LIBXS_FPRINT_PERAXIS);
          for (dd = 0; dd <= fp.order; ++dd) {
            if (fp.linf[dd] > fp_k.linf[dd]) fp_k.linf[dd] = fp.linf[dd];
          }
          fp_k.order = LIBXS_MAX(fp_k.order, fp.order);
          fp_k.n = LIBXS_MAX(fp_k.n, fp.n);

          libxs_fprint(&fp, LIBXS_DATATYPE_I8, a_slices + (long)ss * M * K_grp_pad,
            2, ashp, astr, forder, 0 /*axis=M*/, 0, LIBXS_FPRINT_PERAXIS);
          for (dd = 0; dd <= fp.order; ++dd) {
            if (fp.linf[dd] > fp_m.linf[dd]) fp_m.linf[dd] = fp.linf[dd];
          }
          fp_m.order = LIBXS_MAX(fp_m.order, fp.order);
          fp_m.n = LIBXS_MAX(fp_m.n, fp.n);

          libxs_fprint(&fp, LIBXS_DATATYPE_I8, b_slices + (long)ss * N * K_grp_pad,
            2, bshp, bstr, forder, 0 /*axis=N*/, 0, LIBXS_FPRINT_PERAXIS);
          for (dd = 0; dd <= fp.order; ++dd) {
            if (fp.linf[dd] > fp_n.linf[dd]) fp_n.linf[dd] = fp.linf[dd];
          }
          fp_n.order = LIBXS_MAX(fp_n.order, fp.order);
          fp_n.n = LIBXS_MAX(fp_n.n, fp.n);
        }
        fprintf(stderr, "OZ1[%dx%dx%d] Delta-K:", (int)M, (int)N, (int)K_len);
        for (dd = 1; dd <= fp_k.order; ++dd) {
          fprintf(stderr, " d%d=%.0f", dd, libxs_fprint_raw(&fp_k, dd, fp_k.linf[dd]));
        }
        fprintf(stderr, "\nOZ1[%dx%dx%d] Delta-M:", (int)M, (int)N, (int)K_len);
        if (M > 1) {
          for (dd = 1; dd <= fp_m.order; ++dd) {
            fprintf(stderr, " d%d=%.0f", dd, libxs_fprint_raw(&fp_m, dd, fp_m.linf[dd]));
          }
        }
        else fprintf(stderr, " (M<=1, skipped)");
        fprintf(stderr, "\nOZ1[%dx%dx%d] Delta-N:", (int)M, (int)N, (int)K_len);
        if (N > 1) {
          for (dd = 1; dd <= fp_n.order; ++dd) {
            fprintf(stderr, " d%d=%.0f", dd, libxs_fprint_raw(&fp_n, dd, fp_n.linf[dd]));
          }
        }
        else fprintf(stderr, " (N<=1, skipped)");
        fprintf(stderr, "\n");
      }

      /* Phase 2b: compute FP exponent scale factors */
#if defined(_OPENMP)
#     pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE nowait
#endif
      for (row = 0; row < M; ++row) {
        expa_fp[row] = libxs_pow2((int)expa_raw[row] - INTERNAL_OZAKI_BIAS_PLUS_MANT);
      }
#if defined(_OPENMP)
#     pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE
#endif
      for (col = 0; col < N; ++col) {
        expb_fp[col] = libxs_pow2((int)expb_raw[col] - INTERNAL_OZAKI_BIAS_PLUS_MANT);
      }

      /* Phase 3: reformat B slices into VNNI layout for panel kernels. */
      if (0 != use_xsmm) {
        const int N_blocks = LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N);
        const size_t bp_bytes = (size_t)K_grp_pad * LIBXS_OZAKI_BLOCK_N;
# if defined(_OPENMP)
#       pragma omp for LIBXS_OPENMP_COLLAPSE(2) INTERNAL_OZAKI_OMP_SCHEDULE
# endif
        for (jb = 0; jb < N; jb += LIBXS_OZAKI_BLOCK_N) {
          for (slice_a = 0; slice_a < nslices; ++slice_a) {
            internal_libxs_ozaki_xsmm_pack(xsmm.pf, (const char*)(b_slices + (long)slice_a * N * K_grp_pad + (long)jb * K_grp_pad),
              K_grp_pad, LIBXS_MIN(LIBXS_OZAKI_BLOCK_N, N - jb), K_grp_pad,
              (char*)b_packed + ((size_t)slice_a * N_blocks + (size_t)(jb / LIBXS_OZAKI_BLOCK_N)) * bp_bytes);
          }
        }
      }
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
      if (NULL != b_packed && 0 == use_xsmm) {
        const int N_blocks = LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N);
        const int bp_stride = (K_grp_pad / 4) * LIBXS_OZAKI_BLOCK_N;
#if defined(_OPENMP)
#       pragma omp for LIBXS_OPENMP_COLLAPSE(2) INTERNAL_OZAKI_OMP_SCHEDULE
#endif
        for (jb = 0; jb < N; jb += LIBXS_OZAKI_BLOCK_N) {
          for (slice_a = 0; slice_a < nslices; ++slice_a) {
            const int jblk = LIBXS_MIN(LIBXS_OZAKI_BLOCK_N, N - jb);
            int32_t* const dst = b_packed + (long)slice_a * N_blocks * bp_stride + (long)(jb / LIBXS_OZAKI_BLOCK_N) * bp_stride;
            if (jblk == LIBXS_OZAKI_BLOCK_N) {
              int kb;
              for (kb = 0; kb < K_grp_pad; kb += LIBXS_OZAKI_BLOCK_K) {
                internal_libxs_ozaki_reformat_b(b_slices + (long)slice_a * N * K_grp_pad + (long)jb * K_grp_pad,
                  K_grp_pad, kb, dst + (kb / 4) * LIBXS_OZAKI_BLOCK_N);
              }
            }
            else {
              memset(dst, 0, (size_t)bp_stride * sizeof(int32_t));
            }
          }
        }
      }
#endif

      /**
       * Phase 4: tile-first GEMM + accumulate for this K-group.
       * Tiles outermost (single omp for): C stays in a local buffer
       * across all slice pairs - one load + one store per tile instead
       * of a read-modify-write per pair. Also eliminates per-pair
       * omp-for barriers (implicit barrier at end of tile loop suffices).
       */
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
      if (0 != use_amx) internal_libxs_ozaki_amx_configure((int)(K_grp_pad % 64)); /* per thread, not per panel call */
#endif
#if defined(_OPENMP)
#     pragma omp for LIBXS_OPENMP_COLLAPSE(2) INTERNAL_OZAKI_OMP_SCHEDULE
#endif
      for (jb = 0; jb < N; jb += LIBXS_OZAKI_BLOCK_N) {
        for (ib = 0; ib < M; ib += LIBXS_OZAKI_BLOCK_M) {
          const int iblk = LIBXS_MIN(LIBXS_OZAKI_BLOCK_M, M - ib);
          const int jblk = LIBXS_MIN(LIBXS_OZAKI_BLOCK_N, N - jb);
          INTERNAL_OZAKI_REAL* const cb = c + jb * ldcv + ib;
          LIBXS_ALIGNED(INTERNAL_OZAKI_REAL c_local[LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
          LIBXS_ALIGNED(int32_t c_acc[LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
          const int ldacc = (0 != use_xsmm ? LIBXS_OZAKI_BLOCK_N : jblk); /* LIBXSMM stores padded rows */

          /* Load current C tile into contiguous local buffer */
          for (nj = 0; nj < jblk; ++nj) {
            for (mi = 0; mi < iblk; ++mi) {
              c_local[mi * jblk + nj] = cb[mi + nj * ldcv];
            }
          }

          /* Accumulate all slice pairs into c_local */
          LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI1_MAXSLICES_CAP, INTERNAL_OZAKI1_NSLICES_AVG)
          for (slice_a = 0; slice_a < nslices && slice_a <= eff_cutoff; ++slice_a) {
            const int sb_start = (0 != (oz1_flags & INTERNAL_OZAKI1_TRIANGULAR)) ? slice_a : 0;
            const int sb_end = LIBXS_MIN(nslices, eff_cutoff + 1 - slice_a);
            for (slice_b = sb_start; slice_b < sb_end; ++slice_b) {
              const double pair_scale = (*alpha) * pow2_low[slice_a] * pow2_low[slice_b];
              const int do_mirror = (0 != (oz1_flags & INTERNAL_OZAKI1_SYMMETRIZE)) && (slice_a != slice_b);

              if (0 != use_xsmm) {
                const size_t bp_bytes = (size_t)K_grp_pad * LIBXS_OZAKI_BLOCK_N;
                const size_t bslice_bytes = (size_t)LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N) * bp_bytes;
                const char* const bp_jb = (const char*)b_packed + (size_t)(jb / LIBXS_OZAKI_BLOCK_N) * bp_bytes;
                const libxs_gemm_xfn_t* const kernel = (LIBXS_OZAKI_BLOCK_M == iblk ? xsmm.full : xsmm.edge);
                internal_libxs_ozaki_xsmm_call(kernel[0], bp_jb + (size_t)slice_b * bslice_bytes,
                  a_slices + (long)slice_a * M * K_grp_pad + (long)ib * K_grp_pad, c_acc);
                if (do_mirror) {
                  internal_libxs_ozaki_xsmm_call(kernel[1], bp_jb + (size_t)slice_a * bslice_bytes,
                    a_slices + (long)slice_b * M * K_grp_pad + (long)ib * K_grp_pad, c_acc);
                }
              }
              else
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
              if (NULL != b_packed && LIBXS_OZAKI_BLOCK_N == jblk) {
                const int N_blks = LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N);
                const int bps = (K_grp_pad / 4) * LIBXS_OZAKI_BLOCK_N;
                const int32_t* const bp_sb = b_packed + (long)slice_b * N_blks * bps + (long)(jb / LIBXS_OZAKI_BLOCK_N) * bps;
                const int32_t* const bp_sa = b_packed + (long)slice_a * N_blks * bps + (long)(jb / LIBXS_OZAKI_BLOCK_N) * bps;
                if (do_mirror) {
                  internal_libxs_ozaki_gemm_s8s8s32_packed_fused(tarch, iblk, K_grp_pad,
                    a_slices + (long)slice_a * M * K_grp_pad + (long)ib * K_grp_pad, K_grp_pad, bp_sb,
                    a_slices + (long)slice_b * M * K_grp_pad + (long)ib * K_grp_pad, K_grp_pad, bp_sa,
                    c_acc, LIBXS_OZAKI_BLOCK_N);
                }
                else {
                  internal_libxs_ozaki_gemm_s8s8s32_packed(tarch, iblk, K_grp_pad,
                    a_slices + (long)slice_a * M * K_grp_pad + (long)ib * K_grp_pad, K_grp_pad, bp_sb,
                    c_acc, LIBXS_OZAKI_BLOCK_N);
                }
              }
              else
#endif
              if (do_mirror) {
                internal_libxs_ozaki_gemm_s8s8s32_fused(tarch, iblk, jblk, K_grp_pad,
                  a_slices + (long)slice_a * M * K_grp_pad + (long)ib * K_grp_pad, K_grp_pad,
                  b_slices + (long)slice_b * N * K_grp_pad + (long)jb * K_grp_pad, K_grp_pad,
                  a_slices + (long)slice_b * M * K_grp_pad + (long)ib * K_grp_pad, K_grp_pad,
                  b_slices + (long)slice_a * N * K_grp_pad + (long)jb * K_grp_pad, K_grp_pad,
                  0, c_acc, jblk);
              }
              else {
                internal_libxs_ozaki_gemm_s8s8s32(tarch, 'N', 'T', iblk, jblk, K_grp_pad, a_slices + (long)slice_a * M * K_grp_pad + (long)ib * K_grp_pad,
                  K_grp_pad, b_slices + (long)slice_b * N * K_grp_pad + (long)jb * K_grp_pad, K_grp_pad, 0, c_acc, jblk);
              }

              for (mi = 0; mi < iblk; ++mi) {
                const double ea = pair_scale * expa_fp[ib + mi];
                for (nj = 0; nj < jblk; ++nj) {
                  if (0 != c_acc[mi * ldacc + nj]) {
                    c_local[mi * jblk + nj] += (INTERNAL_OZAKI_REAL)(ea * expb_fp[jb + nj] * (double)c_acc[mi * ldacc + nj]);
                  }
                }
              }
            }
          }

          /* Store c_local back to C */
          for (nj = 0; nj < jblk; ++nj) {
            for (mi = 0; mi < iblk; ++mi) {
              cb[mi + nj * ldcv] = c_local[mi * jblk + nj];
            }
          }
        }
      }
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
      if (0 != use_amx) internal_libxs_ozaki_amx_release();
#endif
    } /* end K-group loop */

  } /* end parallel */

  libxs_free(k_perm);
  libxs_free(a_slices);
  libxs_free(b_slices);
  libxs_free(b_packed);
  libxs_free(expa_raw);
  libxs_free(expb_raw);
  libxs_free(expa_fp);
  libxs_free(expb_fp);
}

LIBXS_API_INLINE void INTERNAL_OZAKI_FN(ozaki2_gemm)(const internal_libxs_ozaki_call_t* call,
  const char* transa, const char* transb, const int* m, const int* n, const int* k,
  const INTERNAL_OZAKI_REAL* alpha, const INTERNAL_OZAKI_REAL* a, const int* lda, const INTERNAL_OZAKI_REAL* b,
  const int* ldb, const INTERNAL_OZAKI_REAL* beta, INTERNAL_OZAKI_REAL* c, const int* ldc)
{
  const int tarch = call->tarch;
  uint8_t garner_inv[INTERNAL_OZAKI2_NMODULI_CAP][INTERNAL_OZAKI2_NMODULI_CAP];
  uint32_t hier_gprod[INTERNAL_OZAKI2_HIER_NGROUPS_MAX];
  uint64_t hier_l2_barrett[INTERNAL_OZAKI2_HIER_NGROUPS_MAX];
  uint32_t l2_garner_inv[INTERNAL_OZAKI2_HIER_NGROUPS_MAX * INTERNAL_OZAKI2_HIER_NGROUPS_MAX];
  /**
   * Max K per int32 accumulation pass: K_CHUNK * max_residue^2 < 2^31.
   * u8 (max 255): 255^2 * 32768 ~ 2.13e9 < 2^31. K_CHUNK = 32768.
   */
  enum { K_CHUNK = 32768 };
  const int ta = (*transa != 'N' && *transa != 'n');
  const int tb = (*transb != 'N' && *transb != 'n');
  const int M = *m, N = *n, K = *k;
  const int ldcv = *ldc;
  const int K_grp_size = (0 < call->maxk ? call->maxk : K);
  const int K_grp_max = LIBXS_MIN(K_grp_size, K);
  int K_grp_pad, nchunk, jstep;
  int32_t* a_rowsum = NULL;
  internal_libxs_ozaki2_res_t* a_res = NULL;
  internal_libxs_ozaki2_res_t* b_res = NULL;
  int32_t* b_packed = NULL;
  int16_t* expa_raw = NULL;
  int16_t* expb_raw = NULL;
  double* expa_fp = NULL;
  double* expb_fp = NULL;
  internal_libxs_ozaki_xsmm_t xsmm[2]; /* whole K_CHUNK, chunk tail */
  int use_xsmm = 0;
  int nmoduli = LIBXS_CLMP(call->n, 1, INTERNAL_OZAKI2_NMODULI_MAX);
  int oztrim_bits = 0, use_amx = 0;
  int i, j;
  LIBXS_ASSERT(LIBXS_DATATYPE_F64 == LIBXS_DATATYPE(INTERNAL_OZAKI_REAL) || LIBXS_DATATYPE_F32 == LIBXS_DATATYPE(INTERNAL_OZAKI_REAL));
  LIBXS_UNUSED(tarch); /* without x86 kernels */
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
  use_amx = (LIBXS_OZAKI_BLOCK_M <= M && LIBXS_OZAKI_BLOCK_N <= N && LIBXS_X86_AVX512_AMX <= tarch
             && (0 < call->amx || (double)INTERNAL_OZAKI2_AMX_MIN * INTERNAL_OZAKI2_AMX_MIN * INTERNAL_OZAKI2_AMX_MIN <= (double)M * N * K));
#endif
  if (NULL != call->xdispatch) { /* LIBXSMM ahead of the built-in kernels */
    const int kpad = LIBXS_UP(K_grp_max, LIBXS_OZAKI_BLOCK_K), ktail = (K_CHUNK < kpad ? kpad % K_CHUNK : 0);
    use_xsmm = (EXIT_SUCCESS == internal_libxs_ozaki_xsmm_init(call, &xsmm[0], INTERNAL_OZAKI_XSMM_U8, M, LIBXS_MIN(kpad, K_CHUNK), kpad, 1)
      && (0 == ktail || EXIT_SUCCESS == internal_libxs_ozaki_xsmm_init(call, &xsmm[1], INTERNAL_OZAKI_XSMM_U8, M, ktail, kpad, 1)));
    if (0 != use_xsmm) use_amx = 0;
  }
  K_grp_pad = LIBXS_UP(K_grp_max, 0 != use_amx ? 64 : LIBXS_OZAKI_BLOCK_K);
  nchunk = LIBXS_UPDIV(K_grp_pad, K_CHUNK);

  /**
   * Trim counts moduli, the unit of work, and the truncation follows from what those
   * moduli carry: a product of two b-bit significands summed over K terms needs
   * 2*b + ceil(log2(K)) + 1 bits, so asking for fewer bits than the moduli hold
   * loses accuracy at no saving. Same accounting as GPU Scheme 2 (internal_libxs_ozaki_crt_bits in
   * LIBXSTREAM), with the pass's own K rather than a declared bound, which is
   * tighter. A negative trim adds moduli and buys the precision back.
   */
  {
    const int sig = INTERNAL_OZAKI_IS_DOUBLE ? 53 : 24;
    static const int cumbits[20] = {8, 15, 23, 31, 39, 47, 55, 63, 71, 78, 86, 94, 101, 109, 116, 124, 131, 139, 146, 153};
    uint64_t kk = (uint64_t)K_grp_max - 1;
    int lgk = 1, avail;
    while (0 < kk) { ++lgk; kk >>= 1; }
    nmoduli = LIBXS_CLMP(nmoduli - call->trim, 2, INTERNAL_OZAKI2_NMODULI_MAX);
    avail = cumbits[nmoduli-1] - lgk;
    oztrim_bits = LIBXS_CLMP(sig - (0 < avail ? avail / 2 : 0), 0, sig - 1);
  }

  /* Precompute Garner modular inverse table */
  memset(garner_inv, 0, sizeof(garner_inv));
  for (i = 0; i < nmoduli; ++i) {
    for (j = i + 1; j < nmoduli; ++j) {
      garner_inv[i][j] = (uint8_t)libxs_mod_inverse_u32(internal_libxs_ozaki2_moduli[i] % internal_libxs_ozaki2_moduli[j], internal_libxs_ozaki2_moduli[j]);
    }
  }
  { const int ngroups = LIBXS_UPDIV(nmoduli, INTERNAL_OZAKI2_HIER_GS);
    for (i = 0; i < ngroups; ++i) {
      const int lo = i * INTERNAL_OZAKI2_HIER_GS;
      const int hi = (lo + INTERNAL_OZAKI2_HIER_GS <= nmoduli) ? (lo + INTERNAL_OZAKI2_HIER_GS) : nmoduli;
      uint32_t p = 1;
      for (j = lo; j < hi; ++j) p *= (uint32_t)internal_libxs_ozaki2_moduli[j];
      hier_gprod[i] = p;
      hier_l2_barrett[i] = (uint64_t)(-1) / (uint64_t)p; /* floor(2^64-1 / p) ~ floor(2^64/p) */
    }
    memset(l2_garner_inv, 0, sizeof(l2_garner_inv));
    for (i = 0; i < ngroups; ++i) {
      for (j = i + 1; j < ngroups; ++j) {
        l2_garner_inv[i * INTERNAL_OZAKI2_HIER_NGROUPS_MAX + j] = libxs_mod_inverse_u32(hier_gprod[i] % hier_gprod[j], hier_gprod[j]);
      }
    }
  }

  a_res = (internal_libxs_ozaki2_res_t*)libxs_malloc(call->pool, (size_t)nmoduli * M * K_grp_pad, 0);
  b_res = (internal_libxs_ozaki2_res_t*)libxs_malloc(call->pool, (size_t)nmoduli * N * K_grp_pad, 0);
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
  if (0 != use_amx) {
    const int N_blocks = LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N);
    b_packed = (int32_t*)libxs_malloc(call->pool,
      (size_t)nmoduli * N_blocks * (K_grp_pad / 4) * LIBXS_OZAKI_BLOCK_N * sizeof(int32_t), 0);
    if (NULL == b_packed) use_amx = 0;
  }
#endif
  /* AMX takes a unit of INTERNAL_OZAKI2_AMX_NACC column blocks per work item, the other paths one block */
  jstep = (0 != use_amx ? INTERNAL_OZAKI2_AMX_NACC * LIBXS_OZAKI_BLOCK_N : LIBXS_OZAKI_BLOCK_N);
  if (0 != use_xsmm) {
    b_packed = (int32_t*)libxs_malloc(call->pool, (size_t)nmoduli * LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N) * K_grp_pad * LIBXS_OZAKI_BLOCK_N, 0);
    if (NULL == b_packed) use_xsmm = 0;
  }
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && \
  (LIBXS_X86_AVX512 <= LIBXS_STATIC_TARGET_ARCH || LIBXS_X86_AVX512 <= LIBXS_MAX_STATIC_TARGET_ARCH)
  { /* VPDPBUSD is corrected by +128*row_sum(A), which depends on row, modulus, and K chunk but not on the tile */
    int biased = (LIBXS_X86_AVX512 <= tarch);
    biased = (biased && 0 == use_xsmm);
# if defined(INTERNAL_OZAKI2_BUUD)
    if (LIBXS_X86_AVX512_INT8 <= tarch) biased = 0;
# endif
    if (0 != biased) {
      a_rowsum = (int32_t*)libxs_malloc(call->pool, (size_t)nmoduli * M * nchunk * sizeof(int32_t), 0);
    }
  }
#endif
  expa_raw = (int16_t*)libxs_malloc(call->pool, (size_t)M * sizeof(int16_t), 0);
  expb_raw = (int16_t*)libxs_malloc(call->pool, (size_t)N * sizeof(int16_t), 0);
  expa_fp = (double*)libxs_malloc(call->pool, (size_t)M * sizeof(double), 0);
  expb_fp = (double*)libxs_malloc(call->pool, (size_t)N * sizeof(double), 0);

#if defined(_OPENMP)
# pragma omp parallel
#endif
  {
    int row, col, ib, jb, jw, mi, nj, kb, kb_grp;
    int pidx;
    /**
     * Phase 3: scale C by beta (once, before K-group loop).
     * Per BLAS spec, beta=0 must zero C unconditionally (NaN/Inf safe).
     */
#if defined(_OPENMP)
# pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE
#endif
    for (jb = 0; jb < N; ++jb) {
      INTERNAL_OZAKI_REAL* const cj = c + jb * ldcv;
      if ((INTERNAL_OZAKI_REAL)0 != *beta) {
        for (ib = 0; ib < M; ++ib) cj[ib] *= *beta;
      }
      else {
        for (ib = 0; ib < M; ++ib) cj[ib] = (INTERNAL_OZAKI_REAL)0;
      }
    }

    /* K-group loop: process K in chunks of call->maxk */
    for (kb_grp = 0; kb_grp < K; kb_grp += K_grp_size) {
      const int K_len = LIBXS_MIN(K_grp_size, K - kb_grp);

      /* Phase 1: preprocess rows of A for this K-group */
#if defined(_OPENMP)
# pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE nowait
#endif
      for (row = 0; row < M; ++row) {
        int16_t row_max_exp = 0;
        int kk;
        /* Zero this row's residue buffers */
        for (pidx = 0; pidx < nmoduli; ++pidx) {
          memset(a_res + (long)pidx * M * K_grp_pad + (long)row * K_grp_pad, 0, (size_t)K_grp_pad);
          if (NULL != a_rowsum) memset(a_rowsum + ((size_t)pidx * M + row) * nchunk, 0, (size_t)nchunk * sizeof(int32_t));
        }
        for (kk = kb_grp; kk < kb_grp + K_len; ++kk) {
          int16_t e;
          uint64_t mt;
          INTERNAL_OZAKI_FN(ozaki_extract)(a[LIBXS_INDEX(ta, *lda, row, kk)], &e, &mt);
          if (e > row_max_exp) row_max_exp = e;
        }
        expa_raw[row] = row_max_exp;
        for (kk = kb_grp; kk < kb_grp + K_len; kk += K_CHUNK) { /* local row sums: rows of two threads share lines */
          const int kend = LIBXS_MIN(kk + (int)K_CHUNK, kb_grp + K_len);
          int32_t rsum[INTERNAL_OZAKI2_NMODULI_CAP];
          int kc;
          memset(rsum, 0, sizeof(rsum));
          for (kc = kk; kc < kend; ++kc) {
            int16_t e;
            uint64_t mt;
            int sign;
            sign = INTERNAL_OZAKI_FN(ozaki_extract)(a[LIBXS_INDEX(ta, *lda, row, kc)], &e, &mt);
            if (0 != mt) {
              const int delta = (int)row_max_exp - (int)e + oztrim_bits;
              uint8_t tmp[INTERNAL_OZAKI2_NMODULI_CAP];
              internal_libxs_ozaki2_reduce(tarch, mt, delta, tmp, nmoduli);
              LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI2_NMODULI_CAP, INTERNAL_OZAKI2_NMODULI_AVG)
              for (pidx = 0; pidx < nmoduli; ++pidx) {
                const internal_libxs_ozaki2_res_t r = INTERNAL_OZAKI2_SIGN_FOLD(sign, tmp[pidx], pidx);
                a_res[(long)pidx * M * K_grp_pad + (long)row * K_grp_pad + (kc - kb_grp)] = r;
                rsum[pidx] += r;
              }
            }
          }
          if (NULL != a_rowsum) {
            for (pidx = 0; pidx < nmoduli; ++pidx) {
              a_rowsum[((size_t)pidx * M + row) * nchunk + (kk - kb_grp) / K_CHUNK] = rsum[pidx];
            }
          }
        }
      }

      /* Phase 2: preprocess columns of B for this K-group */
#if defined(_OPENMP)
# pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE
#endif
      for (col = 0; col < N; ++col) {
        int16_t col_max_exp = 0;
        int kk;
        /* Zero this column's residue buffers */
        for (pidx = 0; pidx < nmoduli; ++pidx) {
          memset(b_res + (long)pidx * N * K_grp_pad + (long)col * K_grp_pad, 0, (size_t)K_grp_pad);
        }
        for (kk = kb_grp; kk < kb_grp + K_len; ++kk) {
          int16_t e;
          uint64_t mt;
          INTERNAL_OZAKI_FN(ozaki_extract)(b[LIBXS_INDEX(tb, *ldb, kk, col)], &e, &mt);
          if (e > col_max_exp) col_max_exp = e;
        }
        expb_raw[col] = col_max_exp;
        for (kk = kb_grp; kk < kb_grp + K_len; ++kk) {
          int16_t e;
          uint64_t mt;
          int sign;
          sign = INTERNAL_OZAKI_FN(ozaki_extract)(b[LIBXS_INDEX(tb, *ldb, kk, col)], &e, &mt);
          if (0 != mt) {
            const int delta = (int)col_max_exp - (int)e + oztrim_bits;
            uint8_t tmp[INTERNAL_OZAKI2_NMODULI_CAP];
            internal_libxs_ozaki2_reduce(tarch, mt, delta, tmp, nmoduli);
            LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI2_NMODULI_CAP, INTERNAL_OZAKI2_NMODULI_AVG)
            for (pidx = 0; pidx < nmoduli; ++pidx) {
              b_res[(long)pidx * N * K_grp_pad + (long)col * K_grp_pad + (kk - kb_grp)] = INTERNAL_OZAKI2_SIGN_FOLD(sign, tmp[pidx], pidx);
            }
          }
        }
      } /* implicit barrier: preprocessing done */

#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
      if (0 != use_amx) {
        const int N_blocks = LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N);
        const int bp_stride = (K_grp_pad / 4) * LIBXS_OZAKI_BLOCK_N;
#if defined(_OPENMP)
#       pragma omp for LIBXS_OPENMP_COLLAPSE(2) INTERNAL_OZAKI_OMP_SCHEDULE
#endif
        for (jb = 0; jb < N; jb += LIBXS_OZAKI_BLOCK_N) {
          for (pidx = 0; pidx < nmoduli; ++pidx) {
            const int jblk = LIBXS_MIN(LIBXS_OZAKI_BLOCK_N, N - jb);
            if (LIBXS_OZAKI_BLOCK_N == jblk) {
              int32_t* const dst = b_packed + (long)pidx * N_blocks * bp_stride + (long)(jb / LIBXS_OZAKI_BLOCK_N) * bp_stride;
              for (kb = 0; kb < K_grp_pad; kb += LIBXS_OZAKI_BLOCK_K) {
                internal_libxs_ozaki_reformat_b(b_res + (long)pidx * N * K_grp_pad + (long)jb * K_grp_pad,
                  K_grp_pad, kb, dst + (kb / 4) * LIBXS_OZAKI_BLOCK_N);
              }
            }
          }
        }
      }
#endif
      if (0 != use_xsmm) {
        const int N_blocks = LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N);
        const size_t bp_bytes = (size_t)K_grp_pad * LIBXS_OZAKI_BLOCK_N;
# if defined(_OPENMP)
#       pragma omp for LIBXS_OPENMP_COLLAPSE(2) INTERNAL_OZAKI_OMP_SCHEDULE
# endif
        for (jb = 0; jb < N; jb += LIBXS_OZAKI_BLOCK_N) {
          for (pidx = 0; pidx < nmoduli; ++pidx) {
            internal_libxs_ozaki_xsmm_pack(xsmm[0].pf, (const char*)(b_res + (long)pidx * N * K_grp_pad + (long)jb * K_grp_pad),
              K_grp_pad, LIBXS_MIN(LIBXS_OZAKI_BLOCK_N, N - jb), K_grp_pad,
              (char*)b_packed + ((size_t)pidx * N_blocks + (size_t)(jb / LIBXS_OZAKI_BLOCK_N)) * bp_bytes);
          }
        }
      }

      /* Phase 2b: compute FP exponent scale factors */
#if defined(_OPENMP)
# pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE nowait
#endif
      for (row = 0; row < M; ++row) {
        expa_fp[row] = libxs_pow2((int)expa_raw[row] - INTERNAL_OZAKI_BIAS_PLUS_MANT + oztrim_bits);
      }
#if defined(_OPENMP)
# pragma omp for INTERNAL_OZAKI_OMP_SCHEDULE
#endif
      for (col = 0; col < N; ++col) {
        expb_fp[col] = libxs_pow2((int)expb_raw[col] - INTERNAL_OZAKI_BIAS_PLUS_MANT + oztrim_bits);
      }

      /**
       * Phase 4: CRT dot products + accumulate for this K-group.
       * K_CHUNK loop retained for int32 safety when LIBXS_OZAKI_KGROUP > K_CHUNK.
       */
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
      if (0 != use_amx) internal_libxs_ozaki2_amx_configure();
#endif
#if defined(_OPENMP)
# pragma omp for LIBXS_OPENMP_COLLAPSE(2) INTERNAL_OZAKI_OMP_SCHEDULE
#endif
      for (jw = 0; jw < N; jw += jstep) {
        for (ib = 0; ib < M; ib += LIBXS_OZAKI_BLOCK_M) {
          const int iblk = LIBXS_MIN(LIBXS_OZAKI_BLOCK_M, M - ib);
          const int jend = LIBXS_MIN(jw + jstep, N);
          int jamx = jw; /* columns [jw, jamx) are done by AMX */
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
          if (0 != use_amx && LIBXS_OZAKI_BLOCK_M == iblk) { /* edge rows stay on the per-tile path: a_res has no row padding */
            const int npanel = (int)((jend - jw) / LIBXS_OZAKI_BLOCK_N);
            if (0 < npanel) {
              const int N_blocks = LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N);
              const int bp_stride = (K_grp_pad / 4) * LIBXS_OZAKI_BLOCK_N;
              const size_t bmod_stride = (size_t)N_blocks * bp_stride;
              uint8_t amx_res[INTERNAL_OZAKI2_AMX_NACC][INTERNAL_OZAKI2_NMODULI_CAP][LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N];
              int panel;
              memset(amx_res, 0, sizeof(amx_res));
              for (pidx = 0; pidx < nmoduli; ++pidx) {
                for (kb = 0; kb < K_grp_pad; kb += K_CHUNK) {
                  const int chunk_k = ((int)K_CHUNK < K_grp_pad - kb) ? (int)K_CHUNK : (K_grp_pad - kb);
                  internal_libxs_ozaki2_amx_gemm(chunk_k, pidx, npanel,
                    a_res + (long)pidx * M * K_grp_pad + (long)ib * K_grp_pad + kb, K_grp_pad,
                    b_packed + (long)pidx * bmod_stride + (long)(jw / LIBXS_OZAKI_BLOCK_N) * bp_stride + (long)(kb / 4) * LIBXS_OZAKI_BLOCK_N,
                    LIBXS_OZAKI_BLOCK_N, bp_stride, amx_res);
                }
              }
              for (panel = 0; panel < npanel; ++panel) {
                INTERNAL_OZAKI_REAL* const amx_cb = c + (jw + panel * LIBXS_OZAKI_BLOCK_N) * ldcv + ib;
                for (mi = 0; mi < LIBXS_OZAKI_BLOCK_M; ++mi) {
                  const uint8_t* const batch_res = amx_res[panel][0] + mi * LIBXS_OZAKI_BLOCK_N;
                  double batch_val[LIBXS_OZAKI2_BATCH];
                  int bi;
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI2_BATCH
# if (LIBXS_X86_AVX512 <= LIBXS_STATIC_TARGET_ARCH)
                  internal_libxs_ozaki2_reconstruct_batch_avx512(batch_res, LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N, garner_inv,
                    l2_garner_inv, hier_gprod, hier_l2_barrett,
                    nmoduli, LIBXS_OZAKI2_BATCH, batch_val);
# else
                  if (LIBXS_X86_AVX512 <= tarch) {
                    internal_libxs_ozaki2_reconstruct_batch_avx512(batch_res, LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N, garner_inv,
                      l2_garner_inv, hier_gprod, hier_l2_barrett,
                      nmoduli, LIBXS_OZAKI2_BATCH, batch_val);
                  }
                  else {
                    internal_libxs_ozaki2_reconstruct_batch(batch_res, LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N, garner_inv,
                      l2_garner_inv, hier_gprod, hier_l2_barrett,
                      nmoduli, LIBXS_OZAKI2_BATCH, batch_val);
                  }
# endif
#else
                  internal_libxs_ozaki2_reconstruct_batch(batch_res, LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N, garner_inv,
                    l2_garner_inv, hier_gprod, hier_l2_barrett,
                    nmoduli, LIBXS_OZAKI2_BATCH, batch_val);
#endif
                  for (bi = 0; bi < LIBXS_OZAKI2_BATCH; ++bi) {
                    if (0.0 != batch_val[bi] && (INTERNAL_OZAKI_REAL)0 != *alpha) {
                      const double contrib = (*alpha) * batch_val[bi] * expa_fp[ib + mi] * expb_fp[jw + panel * LIBXS_OZAKI_BLOCK_N + bi];
                      amx_cb[mi + bi * ldcv] += (INTERNAL_OZAKI_REAL)contrib;
                    }
                  }
                }
              }
            }
            jamx = jw + npanel * LIBXS_OZAKI_BLOCK_N;
          }
#endif
          for (jb = jamx; jb < jend; jb += LIBXS_OZAKI_BLOCK_N) {
            const int jblk = LIBXS_MIN(LIBXS_OZAKI_BLOCK_N, N - jb);
            INTERNAL_OZAKI_REAL* const cb = c + jb * ldcv + ib;
            uint8_t tile_res[INTERNAL_OZAKI2_NMODULI_CAP][LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N];
            memset(tile_res, 0, sizeof(tile_res));

            if (0 != use_xsmm) {
              const size_t bp_bytes = (size_t)K_grp_pad * LIBXS_OZAKI_BLOCK_N;
              const char* const bp_jb = (const char*)b_packed + (size_t)(jb / LIBXS_OZAKI_BLOCK_N) * bp_bytes;
              const size_t bmod_bytes = (size_t)LIBXS_UPDIV(N, LIBXS_OZAKI_BLOCK_N) * bp_bytes;
              LIBXS_ALIGNED(int32_t partial[LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
              LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI2_NMODULI_CAP, INTERNAL_OZAKI2_NMODULI_AVG)
              for (pidx = 0; pidx < nmoduli; ++pidx) {
                for (kb = 0; kb < K_grp_pad; kb += K_CHUNK) {
                  const internal_libxs_ozaki_xsmm_t* const x = &xsmm[(0 == kb || K_CHUNK <= K_grp_pad - kb) ? 0 : 1];
                  internal_libxs_ozaki_xsmm_call(LIBXS_OZAKI_BLOCK_M == iblk ? x->full[0] : x->edge[0],
                    bp_jb + (size_t)pidx * bmod_bytes + (size_t)kb * LIBXS_OZAKI_BLOCK_N,
                    a_res + (long)pidx * M * K_grp_pad + (long)ib * K_grp_pad + kb, partial);
                  for (mi = 0; mi < iblk; ++mi) {
                    for (nj = 0; nj < jblk; ++nj) {
                      unsigned int r = internal_libxs_ozaki2_mod((uint32_t)partial[mi * LIBXS_OZAKI_BLOCK_N + nj], pidx);
                      r += tile_res[pidx][mi * jblk + nj];
                      if (r >= internal_libxs_ozaki2_moduli[pidx]) r -= internal_libxs_ozaki2_moduli[pidx];
                      tile_res[pidx][mi * jblk + nj] = (uint8_t)r;
                    }
                  }
                }
              }
            }
            else
            /**
             * Fused GEMM + mod-reduce: inline VNNI panel per modulus, Barrett-
             * reduce accumulators in-register, accumulate into tile_res.
             * Eliminates partial[] buffer and per-modulus function call overhead.
             */
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && \
    (LIBXS_X86_AVX512 <= LIBXS_STATIC_TARGET_ARCH || LIBXS_X86_AVX512 <= LIBXS_MAX_STATIC_TARGET_ARCH)
            if (LIBXS_OZAKI_BLOCK_N == jblk && LIBXS_X86_AVX512 <= tarch) {
              internal_libxs_ozaki2_tile_vnni512(tarch, nmoduli, a_res, b_res, M, N, K_grp_pad, ib, jb, iblk, K_CHUNK, a_rowsum, nchunk,
                tile_res);
            }
            else
#endif
            { /* Scalar fallback */
              for (kb = 0; kb < K_grp_pad; kb += K_CHUNK) {
                const int chunk_k = ((int)K_CHUNK < K_grp_pad - kb) ? (int)K_CHUNK : (K_grp_pad - kb);
                LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI2_NMODULI_CAP, INTERNAL_OZAKI2_NMODULI_AVG)
                for (pidx = 0; pidx < nmoduli; ++pidx) {
                  LIBXS_ALIGNED(int32_t partial[LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
                  internal_libxs_ozaki_gemm_u8u8s32('N', 'T', iblk, jblk, chunk_k,
                    (const uint8_t*)(a_res + (long)pidx * M * K_grp_pad + (long)ib * K_grp_pad + kb), K_grp_pad,
                    (const uint8_t*)(b_res + (long)pidx * N * K_grp_pad + (long)jb * K_grp_pad + kb), K_grp_pad, 0, partial, jblk);
                  for (mi = 0; mi < iblk; ++mi) {
                    for (nj = 0; nj < jblk; ++nj) {
                      const int32_t dot = partial[mi * jblk + nj];
                      unsigned int r = internal_libxs_ozaki2_mod((uint32_t)dot, pidx);
                      r += tile_res[pidx][mi * jblk + nj];
                      if (r >= internal_libxs_ozaki2_moduli[pidx]) r -= internal_libxs_ozaki2_moduli[pidx];
                      tile_res[pidx][mi * jblk + nj] = (uint8_t)r;
                    }
                  }
                }
              }
            }

            /* CRT reconstruct, scale, and accumulate to C */
            for (mi = 0; mi < iblk; ++mi) {
              for (nj = 0; nj < jblk; nj += LIBXS_OZAKI2_BATCH) {
                const int bsz = LIBXS_MIN(LIBXS_OZAKI2_BATCH, (int)(jblk - nj));
                const uint8_t* const batch_res = tile_res[0] + mi * jblk + nj;
                double batch_val[LIBXS_OZAKI2_BATCH];
                int bi;

#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI2_BATCH
# if (LIBXS_X86_AVX512 <= LIBXS_STATIC_TARGET_ARCH)
                internal_libxs_ozaki2_reconstruct_batch_avx512(batch_res, LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N, garner_inv,
                  l2_garner_inv, hier_gprod, hier_l2_barrett, nmoduli, (int)bsz, batch_val);
# else
                if (LIBXS_X86_AVX512 <= tarch) {
                  internal_libxs_ozaki2_reconstruct_batch_avx512(batch_res, LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N, garner_inv,
                    l2_garner_inv, hier_gprod, hier_l2_barrett, nmoduli, (int)bsz, batch_val);
                }
                else {
                  internal_libxs_ozaki2_reconstruct_batch(batch_res, LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N, garner_inv,
                    l2_garner_inv, hier_gprod, hier_l2_barrett, nmoduli, (int)bsz, batch_val);
                }
# endif
#else
                internal_libxs_ozaki2_reconstruct_batch(batch_res, LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N, garner_inv,
                  l2_garner_inv, hier_gprod, hier_l2_barrett, nmoduli, (int)bsz, batch_val);
#endif

                for (bi = 0; bi < (int)bsz; ++bi) {
                  if (0.0 != batch_val[bi] && (INTERNAL_OZAKI_REAL)0 != *alpha) {
                    const int jcol = nj + bi;
                    const double contrib = (*alpha) * batch_val[bi] * expa_fp[ib + mi] * expb_fp[jb + jcol];
                    cb[mi + jcol * ldcv] += (INTERNAL_OZAKI_REAL)contrib;
                  }
                }
              }
            }
          }
        }
      }
#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
      if (0 != use_amx) internal_libxs_ozaki2_amx_release();
#endif
    } /* end K-group loop */

  } /* end parallel */

  libxs_free(a_res);
  libxs_free(b_res);
  libxs_free(b_packed);
  libxs_free(a_rowsum);
  libxs_free(expa_raw);
  libxs_free(expb_raw);
  libxs_free(expa_fp);
  libxs_free(expb_fp);
}


/**
 * Construct block-augmented A_hat from interleaved complex A.
 *
 * For transa='N': A_hat = [Ar, -Ai; Ai, Ar]  (2*a_rows x 2*a_cols)
 * For transa='T': A_hat = [Ar, Ai; -Ai, Ar]  (2*a_rows x 2*a_cols)
 *
 * In both cases, op(A_hat) = [op(Ar), -op(Ai); op(Ai), op(Ar)]
 * so that op(A_hat) * [op(Br); op(Bi)] = [Re(C); Im(C)].
 */
LIBXS_API_INLINE void INTERNAL_OZAKI_FN(ozaki_block_a)(const INTERNAL_OZAKI_REAL* LIBXS_RESTRICT a, int lda,
  INTERNAL_OZAKI_REAL* LIBXS_RESTRICT a_hat, int a_rows, int a_cols, int ta)
{
  const int lda_hat = 2 * a_rows;
  int i, j;
  for (j = 0; j < a_cols; ++j) {
    const INTERNAL_OZAKI_REAL* aj = a + (size_t)j * lda * 2;
    INTERNAL_OZAKI_REAL* left = a_hat + (size_t)j * lda_hat;
    INTERNAL_OZAKI_REAL* right = a_hat + (size_t)(a_cols + j) * lda_hat;
    for (i = 0; i < a_rows; ++i) {
      const INTERNAL_OZAKI_REAL re = aj[2 * i];
      const INTERNAL_OZAKI_REAL im = aj[2 * i + 1];
      left[i] = re; /* Q1: Ar */
      left[a_rows + i] = ta ? -im : im; /* Q3: ta ? -Ai : Ai */
      right[i] = ta ? im : -im; /* Q2: ta ? Ai : -Ai */
      right[a_rows + i] = re; /* Q4: Ar */
    }
  }
}


/**
 * Construct block-augmented B_hat from interleaved complex B.
 *
 * For transb='N': B_hat = [Br; Bi]  (2*b_rows x b_cols), stacked vertically
 * For transb='T': B_hat = [Br, Bi]  (b_rows x 2*b_cols), placed side by side
 *
 * In both cases, op(B_hat) = [op(Br); op(Bi)] (2K x N).
 */
LIBXS_API_INLINE void INTERNAL_OZAKI_FN(ozaki_block_b)(const INTERNAL_OZAKI_REAL* LIBXS_RESTRICT b, int ldb,
  INTERNAL_OZAKI_REAL* LIBXS_RESTRICT b_hat, int b_rows, int b_cols, int tb, int conj)
{
  const INTERNAL_OZAKI_REAL sign_im = (0 != conj) ? (INTERNAL_OZAKI_REAL)-1 : (INTERNAL_OZAKI_REAL)1;
  int i, j;
  if (0 == tb) {
    /* transb='N': B_hat (2*b_rows x b_cols), ldb_hat = 2*b_rows */
    const int ldb_hat = 2 * b_rows;
    for (j = 0; j < b_cols; ++j) {
      const INTERNAL_OZAKI_REAL* bj = b + (size_t)j * ldb * 2;
      INTERNAL_OZAKI_REAL* hj = b_hat + (size_t)j * ldb_hat;
      for (i = 0; i < b_rows; ++i) {
        hj[i] = bj[2 * i]; /* top: Br */
        hj[b_rows + i] = sign_im * bj[2 * i + 1]; /* bottom: Bi (negated for 'C') */
      }
    }
  }
  else {
    /* transb='T'/'C': B_hat = [Br, Bi] (b_rows x 2*b_cols), ldb_hat = b_rows */
    const int ldb_hat = b_rows;
    for (j = 0; j < b_cols; ++j) {
      const INTERNAL_OZAKI_REAL* bj = b + (size_t)j * ldb * 2;
      INTERNAL_OZAKI_REAL* left = b_hat + (size_t)j * ldb_hat;
      INTERNAL_OZAKI_REAL* right = b_hat + (size_t)(b_cols + j) * ldb_hat;
      for (i = 0; i < b_rows; ++i) {
        left[i] = bj[2 * i]; /* Br (left half) */
        right[i] = sign_im * bj[2 * i + 1]; /* Bi (right half, negated for 'C') */
      }
    }
  }
}


/**
 * Extract Re/Im from block result C_hat (2M x N), apply complex alpha/beta,
 * write to interleaved complex output C.
 *
 * C_hat layout (2M x N, column-major, ldc_hat = 2*m):
 *   Rows 0..m-1   = Re(A*B)
 *   Rows m..2m-1  = Im(A*B)
 */
LIBXS_API_INLINE void INTERNAL_OZAKI_FN(ozaki_block_c)(INTERNAL_OZAKI_REAL* LIBXS_RESTRICT c, int ldc,
  const INTERNAL_OZAKI_REAL* LIBXS_RESTRICT c_hat, int m, int n, INTERNAL_OZAKI_REAL ar, INTERNAL_OZAKI_REAL ai,
  INTERNAL_OZAKI_REAL br, INTERNAL_OZAKI_REAL bi)
{
  const int ldc_hat = 2 * m;
  int i, j;
  for (j = 0; j < n; ++j) {
    INTERNAL_OZAKI_REAL* cj = c + (size_t)j * ldc * 2;
    const INTERNAL_OZAKI_REAL* hj = c_hat + (size_t)j * ldc_hat;
    if ((INTERNAL_OZAKI_REAL)0 != br || (INTERNAL_OZAKI_REAL)0 != bi) {
      for (i = 0; i < m; ++i) {
        const INTERNAL_OZAKI_REAL re_ab = hj[i];
        const INTERNAL_OZAKI_REAL im_ab = hj[m + i];
        const INTERNAL_OZAKI_REAL c_re = cj[2 * i];
        const INTERNAL_OZAKI_REAL c_im = cj[2 * i + 1];
        cj[2 * i] = ar * re_ab - ai * im_ab + br * c_re - bi * c_im;
        cj[2 * i + 1] = ar * im_ab + ai * re_ab + br * c_im + bi * c_re;
      }
    }
    else { /* beta == 0: do not read C (may contain NaN/Inf) */
      for (i = 0; i < m; ++i) {
        const INTERNAL_OZAKI_REAL re_ab = hj[i];
        const INTERNAL_OZAKI_REAL im_ab = hj[m + i];
        cj[2 * i] = ar * re_ab - ai * im_ab;
        cj[2 * i + 1] = ar * im_ab + ai * re_ab;
      }
    }
  }
}


/** GEMM on the host by scheme (1: slices, otherwise residues). */
LIBXS_API_INLINE void INTERNAL_OZAKI_FN(ozaki_host)(const internal_libxs_ozaki_call_t* call, int scheme,
  const char* transa, const char* transb, const int* m, const int* n, const int* k,
  const INTERNAL_OZAKI_REAL* alpha, const INTERNAL_OZAKI_REAL* a, const int* lda, const INTERNAL_OZAKI_REAL* b,
  const int* ldb, const INTERNAL_OZAKI_REAL* beta, INTERNAL_OZAKI_REAL* c, const int* ldc)
{
  if (1 == scheme) INTERNAL_OZAKI_FN(ozaki1_gemm)(call, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  else INTERNAL_OZAKI_FN(ozaki2_gemm)(call, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}


/**
 * Complex GEMM (interleaved, alpha and beta point to two values) as one real GEMM of the handle:
 * op(A_hat) = [op(Ar), -op(Ai); op(Ai), op(Ar)] times op(B_hat) = [op(Br); op(Bi)] gives
 * [Re; Im] (2M x N). Re and Im of a row or column share their exponent, which a split into
 * separate real products (3M) would not, and the cancellation between them is then exact.
 */
LIBXS_API_INLINE int INTERNAL_OZAKI_FN(ozaki_complex)(libxs_ozaki_t* ozaki,
  const char* transa, const char* transb, const int* m, const int* n, const int* k,
  const INTERNAL_OZAKI_REAL* alpha, const INTERNAL_OZAKI_REAL* a, const int* lda, const INTERNAL_OZAKI_REAL* b,
  const int* ldb, const INTERNAL_OZAKI_REAL* beta, INTERNAL_OZAKI_REAL* c, const int* ldc)
{
  const int M = *m, N = *n, K = *k;
  /* 'T' and 'C' both store the transpose; 'C' takes the sign pattern of 'N' as conjugation cancels the flip of 'T' */
  const int ca = ('C' == *transa || 'c' == *transa);
  const int cb = ('C' == *transb || 'c' == *transb);
  const int ta = (*transa != 'N' && *transa != 'n');
  const int tb = (*transb != 'N' && *transb != 'n');
  const int a_rows = ta ? K : M, a_cols = ta ? M : K;
  const int b_rows = tb ? N : K, b_cols = tb ? K : N;
  const size_t sz_a_hat = (size_t)(2 * a_rows) * (2 * a_cols);
  const size_t sz_b_hat = tb ? (size_t)b_rows * (2 * b_cols) : (size_t)(2 * b_rows) * b_cols;
  const size_t sz_c_hat = (size_t)(2 * M) * N;
  INTERNAL_OZAKI_REAL* const workspace = (INTERNAL_OZAKI_REAL*)libxs_malloc(ozaki->pool,
    sizeof(INTERNAL_OZAKI_REAL) * (sz_a_hat + sz_b_hat + sz_c_hat), 0 /*auto*/);
  int result = EXIT_FAILURE;
  if (NULL != workspace) {
    INTERNAL_OZAKI_REAL* const a_hat = workspace;
    INTERNAL_OZAKI_REAL* const b_hat = a_hat + sz_a_hat;
    INTERNAL_OZAKI_REAL* const c_hat = b_hat + sz_b_hat;
    const INTERNAL_OZAKI_REAL one = 1, zero = 0;
    INTERNAL_OZAKI_FN(ozaki_block_a)(a, *lda, a_hat, a_rows, a_cols, ta && !ca);
    INTERNAL_OZAKI_FN(ozaki_block_b)(b, *ldb, b_hat, b_rows, b_cols, tb, cb);
    result = internal_libxs_ozaki_real(ozaki, LIBXS_DATATYPE(INTERNAL_OZAKI_REAL), *transa, *transb,
      2 * M, N, 2 * K, &one, a_hat, 2 * a_rows, b_hat, tb ? b_rows : 2 * b_rows, &zero, c_hat, 2 * M);
    if (EXIT_SUCCESS == result) {
      INTERNAL_OZAKI_FN(ozaki_block_c)(c, *ldc, c_hat, M, N, alpha[0], alpha[1], beta[0], beta[1]);
    }
    libxs_free(workspace);
  }
  return result;
}
