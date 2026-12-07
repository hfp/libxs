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
#include <libxs/libxs_sync.h>


OZAKI_API void print_gemm(FILE* ostream, int compact, const char* transa, const char* transb, const GEMM_INT_TYPE* m,
  const GEMM_INT_TYPE* n, const GEMM_INT_TYPE* k, const GEMM_REAL_TYPE* alpha, const GEMM_REAL_TYPE* a, const GEMM_INT_TYPE* lda,
  const GEMM_REAL_TYPE* b, const GEMM_INT_TYPE* ldb, const GEMM_REAL_TYPE* beta, GEMM_REAL_TYPE* c, const GEMM_INT_TYPE* ldc)
{
  const char* const fname = LIBXS_STRINGIFY(LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm));
  if (1 == compact || 0 > compact) { /* compact (one line) */
    fprintf(ostream, "%s(trans=%c%c, mnk=%llix%llix%lli, ld=%llix%llix%lli, alpha=%g, beta=%g)\n", fname, *transa, *transb,
      (long long int)*m, (long long int)*n, (long long int)*k, (long long int)*lda, (long long int)*ldb, (long long int)*ldc,
      *alpha, *beta);
  }
  else if (2 == compact) { /* more compact */
    fprintf(ostream, "trans=%c%c mnk=%llix%llix%lli ld=%llix%llix%lli alpha=%g beta=%g\n", *transa, *transb, (long long int)*m,
      (long long int)*n, (long long int)*k, (long long int)*lda, (long long int)*ldb, (long long int)*ldc, *alpha, *beta);
  }
  else {
    fprintf(ostream,
      "%s('%c', '%c', %lli/*m*/, %lli/*n*/, %lli/*k*/,\n"
      "  %g/*alpha*/, %p/*a*/, %lli/*lda*/,\n"
      "              %p/*b*/, %lli/*ldb*/,\n"
      "   %g/*beta*/, %p/*c*/, %lli/*ldc*/)\n",
      fname, *transa, *transb, (long long int)*m, (long long int)*n, (long long int)*k, *alpha, (const void*)a, (long long int)*lda,
      (const void*)b, (long long int)*ldb, *beta, (const void*)c, (long long int)*ldc);
  }
}


OZAKI_API void print_diff(FILE* ostream, const char* label, int detail, const libxs_matdiff_t* diff)
{
  const char* const name = ((NULL != label && '\0' != *label) ? label : "GEMM");
  const double epsilon = libxs_matdiff_epsilon(diff);
  if (1E-6 <= epsilon || 0 != detail) {
    fprintf(ostream, "%s[%i|%i]: linf=%.17g linf_rel=%g l2_rel=%g normf_rel=%g normf_op=%g eps=%g rsq=%g -> %.17g != %.17g\n", name,
      diff->r, libxs_rid(), diff->linf_abs, diff->linf_rel, diff->l2_rel, diff->normf_rel, diff->normf_op, epsilon, diff->rsq,
      diff->v_ref, diff->v_tst);
  }
  else {
    fprintf(ostream, "%s[%i|%i]: linf=%.17g linf_rel=%g l2_rel=%g normf_rel=%g normf_op=%g eps=%g rsq=%g\n", name, diff->r,
      libxs_rid(), diff->linf_abs, diff->linf_rel, diff->l2_rel, diff->normf_rel, diff->normf_op, epsilon, diff->rsq);
  }
}
