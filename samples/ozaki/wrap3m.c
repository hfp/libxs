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

#define gemm_complex_diff LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_complex_diff)


OZAKI_APIVAR_PRIVATE_DEF(zgemm_function_t zgemm_original);


/**
 * Complex BLAS reached past our own wrapper, which is what a reference has to
 * do: calling ZGEMM runs the block embedding a second time and compares it
 * against itself. gemm_nozaki additionally keeps the real GEMMs a complex BLAS
 * may issue internally out of Ozaki, so the reference is BLAS throughout.
 *
 * Exported because the driver needs the same reference for its own validation,
 * and zgemm_original is private to this translation unit.
 */
OZAKI_API void zgemm_reference(GEMM_ARGDECL)
{
  gemm_nozaki = 1;
  if (NULL != zgemm_original) { /* dlsym (LD_PRELOAD) */
    zgemm_original(GEMM_ARGPASS);
  }
  else { /* static --wrap */
    ZGEMM_REAL(GEMM_ARGPASS);
  }
  gemm_nozaki = 0;
}


/**
 * Complex GEMM as the library computes it (a device, or the block embedding into one real
 * GEMM), then optionally the reference ZGEMM on a copy of C and the difference (diff).
 */
LIBXS_INLINE void gemm_complex_diff(GEMM_ARGDECL, libxs_matdiff_t* diff)
{
  const libxs_data_t datatype = (GEMM_IS_DOUBLE ? LIBXS_DATATYPE_C64 : LIBXS_DATATYPE_C32);
  GEMM_REAL_TYPE* c_ref = NULL;
  size_t c_size = 0;
  if (NULL != diff) { /* C before the Ozaki GEMM modifies it */
    c_size = 2 * (size_t)*ldc * (size_t)*n * sizeof(GEMM_REAL_TYPE);
    c_ref = (GEMM_REAL_TYPE*)libxs_malloc(gemm_pool, c_size, 0);
    if (NULL != c_ref) memcpy(c_ref, c, c_size);
  }
  if (EXIT_SUCCESS != libxs_ozaki_gemm(ozaki_handle, datatype, *transa, *transb,
    (int)*m, (int)*n, (int)*k, alpha, a, (int)*lda, b, (int)*ldb, beta, c, (int)*ldc))
  {
    if (NULL != zgemm_original) zgemm_original(GEMM_ARGPASS);
    else ZGEMM_REAL(GEMM_ARGPASS);
  }
  if (NULL != c_ref) { /* reference complex BLAS and diff */
    const double opnorm = gemm_opnorm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc, 2, 1);
    zgemm_reference(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc);
    libxs_matdiff(diff, datatype, *m, *n, c_ref, c, ldc, ldc);
    libxs_matdiff_opnorm(diff, opnorm);
    if (ozaki_diff_exceeds(diff)) memcpy(c, c_ref, c_size);
    libxs_free(c_ref);
  }
}


/**
 * Complex GEMM wrapper: dispatches based on OZAKI_COMPLEX env var.
 *   0 = pass through to original complex BLAS,
 *   1 = block embedding on the host (its real GEMM may run on a device),
 *   2 = on the device if there is one (block embedding on the host otherwise),
 *   3 = original ZGEMM, and the real GEMMs it issues stay BLAS too.
 * Default: follows OZAKI (0 if OZAKI=0, else 2). The arithmetic intensity
 * (OZAKI_THRESHOLD) is that of the embedded real GEMM.
 */
OZAKI_API_INTERN LIBXS_ATTRIBUTE_WEAK void ZGEMM_WRAP(GEMM_ARGDECL)
{
  gemm_init();
  if (*m > 0 && *n > 0 && *k > 0) {
    if (3 <= ozaki_complex) {
      zgemm_reference(GEMM_ARGPASS);
    }
    else if (0 != ozaki_complex && gemm_eligible(2 * *m, *n, 2 * *k)) {
      OZAKI_GEMM_WRAPPER(gemm_complex_diff, ZGEMM_LABEL, 2)
    }
    else { /* passthrough to original complex GEMM */
      if (NULL != zgemm_original) {
        zgemm_original(GEMM_ARGPASS);
      }
      else {
        ZGEMM_REAL(GEMM_ARGPASS);
      }
    }
  }
}
