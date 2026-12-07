/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_math.h>
#include <libxs/libxs_mhd.h>

/**
 * Sample-specific API macros: always EXPORT (regular object files),
 * independent of the LIBXS build-kind (which may be INLINE).
 */
#define OZAKI_BUILD_KIND LIBXS_APIKIND_EXPORT
#define OZAKI_API LIBXS_API_DECL(OZAKI_BUILD_KIND)
#define OZAKI_API_INTERN LIBXS_API_DECL_INTERN(OZAKI_BUILD_KIND)
#define OZAKI_APIVAR_PUBLIC(DECL) LIBXS_APIVAR_DECL_PUBLIC(DECL, OZAKI_BUILD_KIND)
#define OZAKI_APIVAR_PRIVATE(DECL) LIBXS_APIVAR_DECL_PRIVATE(DECL, OZAKI_BUILD_KIND)
/**
 * Variable definition helper: bypass LIBXS_APIVAR_DECL_ALIGNED to avoid the
 * empty macro argument that triggers a C90 pedantic warning (see C90 6.8.3).
 */
#define OZAKI_APIVAR_DEF(DECL, VIS) \
  LIBXS_ALIGNED(LIBXS_APIKIND_COMMON(OZAKI_BUILD_KIND) LIBXS_APIKIND_VIS(VIS, OZAKI_BUILD_KIND) DECL, LIBXS_ALIGNMENT)
#define OZAKI_APIVAR_PUBLIC_DEF(DECL) OZAKI_APIVAR_DEF(DECL, EXPORT)
#define OZAKI_APIVAR_PRIVATE_DEF(DECL) OZAKI_APIVAR_DEF(DECL, INTERN)

#if !defined(GEMM_REAL_TYPE)
# define GEMM_REAL_TYPE double
#endif
#if !defined(GEMM_INT_TYPE)
# define GEMM_INT_TYPE int
#endif

/**
 * Precision detection: GEMM_IS_DOUBLE expands to 1 for double, 0 for float.
 * Uses token-pasting to produce a preprocessor-evaluable integer constant,
 * since LIBXS_DATATYPE enum values are invisible to #if directives.
 */
#define GEMM_ISDOUBLE_double 1
#define GEMM_ISDOUBLE_float 0
#define GEMM_IS_DOUBLE LIBXS_CONCATENATE(GEMM_ISDOUBLE_, GEMM_REAL_TYPE)
/* Print labels for real and complex GEMM */
#if GEMM_IS_DOUBLE
# define GEMM_LABEL "DGEMM"
# define ZGEMM_LABEL "ZGEMM"
#else
# define GEMM_LABEL "SGEMM"
# define ZGEMM_LABEL "CGEMM"
#endif
/* GEMM symbol (dgemm_ for double, sgemm_ for float) */
#if !defined(GEMM)
# define GEMM LIBXS_FSYMBOL(LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm))
#endif
/* Complex GEMM symbol (zgemm_ for double, cgemm_ for float) */
#if !defined(ZGEMM)
# define ZGEMM LIBXS_FSYMBOL(LIBXS_CPREFIX(GEMM_REAL_TYPE, gemm))
#endif

/* Common GEMM argument list macros to reduce boilerplate */
#define GEMM_ARGDECL \
  const char *transa, const char *transb, const GEMM_INT_TYPE *m, const GEMM_INT_TYPE *n, const GEMM_INT_TYPE *k, \
    const GEMM_REAL_TYPE *alpha, const GEMM_REAL_TYPE *a, const GEMM_INT_TYPE *lda, const GEMM_REAL_TYPE *b, \
    const GEMM_INT_TYPE *ldb, const GEMM_REAL_TYPE *beta, GEMM_REAL_TYPE *c, const GEMM_INT_TYPE *ldc
#define GEMM_ARGPASS transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc

/* Precision-specific name redirects for public/driver-visible symbols */
#define gemm_function_t LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_ftype_t)
#define gemm_original LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_original)
#define zgemm_reference LIBXS_CPREFIX(GEMM_REAL_TYPE, gemm_reference)
#define gemm_diff LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_diff)
#define ozaki_scheme LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_scheme)
#define ozaki_stat LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_stat)
#define ozaki_verbose LIBXS_TPREFIX(GEMM_REAL_TYPE, ozaki_verbose)
#define print_gemm LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_print)
#define print_diff LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_print_diff)
#define gemm_mhd_read LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_mhd_read)
#define gemm_mhd_write LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_mhd_write)
#define gemm_normf LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_normf)
#define gemm_opnorm LIBXS_TPREFIX(GEMM_REAL_TYPE, gemm_opnorm)

/* Size of the serialized settings block */
#define GEMM_MHD_SETTINGS_SIZE (5 * (int)sizeof(int))

/** Original (unwrapped) real GEMM. */
#define GEMM_REAL LIBXS_CONCATENATE(__real_, GEMM)

/** Ozaki settings stored in MHD extension (optional). */
typedef struct gemm_mhd_settings_t {
  int ozaki, ozn, ozflags, oztrim, ldc;
} gemm_mhd_settings_t;

/** Function type for GEMM (precision-specific). */
LIBXS_EXTERN_C typedef void (*gemm_function_t)(GEMM_ARGDECL);

/** Real GEMM entry point (dgemm_ or sgemm_). */
LIBXS_EXTERN void GEMM(GEMM_ARGDECL);
/** Complex GEMM entry point (zgemm_ or cgemm_). */
LIBXS_EXTERN void ZGEMM(GEMM_ARGDECL);
LIBXS_EXTERN void GEMM_REAL(GEMM_ARGDECL);
/**
 * Original (unwrapped) complex GEMM, whether reached by --wrap or by dlsym.
 * A caller that wants a reference must use this rather than ZGEMM, which is
 * intercepted and would compare the block embedding against itself.
 */
OZAKI_API void zgemm_reference(GEMM_ARGDECL);

/** Print GEMM arguments. */
OZAKI_API void print_gemm(FILE* ostream, int compact, GEMM_ARGDECL);
/** Print statistics (label = "DGEMM", "ZGEMM", etc.). */
OZAKI_API void print_diff(FILE* ostream, const char* label, int detail, const libxs_matdiff_t* diff);


/** Frobenius norm of a column-major matrix, ncomponents values per element. */
LIBXS_INLINE double gemm_normf(const GEMM_REAL_TYPE* x, GEMM_INT_TYPE rows, GEMM_INT_TYPE cols, GEMM_INT_TYPE ld,
  size_t ncomponents)
{
  double sum = 0;
  if (NULL != x) {
    const size_t nr = (size_t)rows * ncomponents, stride = (size_t)ld * ncomponents;
    GEMM_INT_TYPE j;
    size_t i;
    for (j = 0; j < cols; ++j) {
      for (i = 0; i < nr; ++i) {
        const double v = (double)x[(size_t)j * stride + i];
        sum += v * v;
      }
    }
  }
  return sqrt(sum);
}


/**
 * Operand norm for libxs_matdiff_opnorm: |alpha| ||A||_F ||B||_F + |beta| ||C||_F, C before the
 * call. Over ncalls calls accumulating into C, the product term counts once per call, scaled by
 * the power of beta it has been carried through, and C by the power of all calls.
 */
LIBXS_INLINE double gemm_opnorm(GEMM_ARGDECL, size_t ncomponents, int ncalls)
{
  const int ta = ('N' != *transa && 'n' != *transa), tb = ('N' != *transb && 'n' != *transb);
  const double ar = (double)alpha[0], ai = (2 == ncomponents ? (double)alpha[1] : 0);
  const double br = (double)beta[0], bi = (2 == ncomponents ? (double)beta[1] : 0);
  const double abs_alpha = sqrt(ar * ar + ai * ai), abs_beta = sqrt(br * br + bi * bi);
  const double norm_a = gemm_normf(a, 0 == ta ? *m : *k, 0 == ta ? *k : *m, *lda, ncomponents);
  const double norm_b = gemm_normf(b, 0 == tb ? *k : *n, 0 == tb ? *n : *k, *ldb, ncomponents);
  const double norm_c = (0 != abs_beta ? gemm_normf(c, *m, *n, *ldc, ncomponents) : 0);
  double carried = 0, power = 1;
  int i;
  for (i = 0; i < ncalls; ++i) {
    carried += power;
    power *= abs_beta;
  }
  return abs_alpha * norm_a * norm_b * carried + power * norm_c;
}


/**
 * Read a GEMM matrix from an MHD file.
 * Extension: [trans:char][ld:int][scalar:ncomp*real][settings(opt)].
 * If data is NULL, reads header/extension only (info pass).
 * If data is non-NULL, also reads the matrix data.
 * If settings is non-NULL, fills it from extension (zeros if absent).
 * All output pointers may be NULL. Returns EXIT_SUCCESS on success.
 */
LIBXS_INLINE int gemm_mhd_read(const char* filename, GEMM_INT_TYPE* rows, GEMM_INT_TYPE* cols, char* trans, GEMM_INT_TYPE* ld,
  GEMM_REAL_TYPE scalar[2], size_t* ncomp, gemm_mhd_settings_t* settings, GEMM_REAL_TYPE* data)
{
  char ext[sizeof(char) + sizeof(GEMM_INT_TYPE) + 2 * sizeof(GEMM_REAL_TYPE) + GEMM_MHD_SETTINGS_SIZE];
  const size_t ext1 = sizeof(char) + sizeof(GEMM_INT_TYPE) + sizeof(GEMM_REAL_TYPE);
  const size_t ext2 = ext1 + sizeof(GEMM_REAL_TYPE);
  libxs_mhd_info_t info = {2, 0, LIBXS_DATATYPE_UNKNOWN, 0};
  size_t size[2], ext_size = sizeof(ext), base_size;
  GEMM_INT_TYPE file_ld;
  char data_filename[1024];
  int has_settings;
  int result;
  strncpy(data_filename, filename, sizeof(data_filename) - 1);
  data_filename[sizeof(data_filename) - 1] = '\0';
  result = libxs_mhd_read_header(filename, sizeof(data_filename) - 1, data_filename, &info, size, ext, &ext_size);
  if (EXIT_SUCCESS == result &&
      (2 != info.ndims || LIBXS_DATATYPE(GEMM_REAL_TYPE) != info.type || (1 != info.ncomponents && 2 != info.ncomponents)))
  {
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    base_size = (1 == info.ncomponents) ? ext1 : ext2;
    has_settings = (ext_size == base_size + GEMM_MHD_SETTINGS_SIZE);
    if (ext_size != base_size && 0 == has_settings) {
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) {
    memcpy(&file_ld, ext + sizeof(char), sizeof(GEMM_INT_TYPE));
    if (NULL != rows) *rows = (GEMM_INT_TYPE)size[0];
    if (NULL != cols) *cols = (GEMM_INT_TYPE)size[1];
    if (NULL != trans) *trans = *(const char*)ext;
    if (NULL != ld) *ld = file_ld;
    if (NULL != scalar) {
      memcpy(scalar, ext + sizeof(char) + sizeof(GEMM_INT_TYPE), info.ncomponents * sizeof(GEMM_REAL_TYPE));
      if (1 == info.ncomponents) scalar[1] = 0;
    }
    if (NULL != ncomp) *ncomp = info.ncomponents;
    if (NULL != settings) {
      if (0 != has_settings) {
        const char* p = ext + base_size;
        memcpy(&settings->ozaki, p, sizeof(int));
        p += sizeof(int);
        memcpy(&settings->ozn, p, sizeof(int));
        p += sizeof(int);
        memcpy(&settings->ozflags, p, sizeof(int));
        p += sizeof(int);
        memcpy(&settings->oztrim, p, sizeof(int));
        p += sizeof(int);
        memcpy(&settings->ldc, p, sizeof(int));
      }
      else memset(settings, 0, sizeof(*settings));
    }
    if (NULL != data) {
      size_t pitch[2];
      pitch[0] = file_ld;
      pitch[1] = size[1];
      result = libxs_mhd_read(data_filename, NULL /*offset*/, size, pitch, &info, data, NULL /*handler_info*/, NULL /*handler*/, NULL /*handler_context*/);
    }
  }
  return result;
}

/**
 * Write a GEMM matrix to an MHD file (with extension data).
 * Extension: [trans:char][ld:int][scalar:ncomp*real][settings(opt)].
 * If settings is non-NULL, the Ozaki settings are appended.
 */
LIBXS_INLINE int gemm_mhd_write(const char* filename, const GEMM_REAL_TYPE* data, GEMM_INT_TYPE rows, GEMM_INT_TYPE cols,
  GEMM_INT_TYPE ld, char trans, const GEMM_REAL_TYPE* scalar, size_t ncomp, const gemm_mhd_settings_t* settings)
{
  char ext[sizeof(char) + sizeof(GEMM_INT_TYPE) + 2 * sizeof(GEMM_REAL_TYPE) + GEMM_MHD_SETTINGS_SIZE];
  size_t ext_size = sizeof(char) + sizeof(GEMM_INT_TYPE) + ncomp * sizeof(GEMM_REAL_TYPE);
  libxs_mhd_info_t mhd_info;
  size_t size[2], pitch[2];
  char* p;
  mhd_info.type = LIBXS_DATATYPE(GEMM_REAL_TYPE);
  mhd_info.ncomponents = ncomp;
  mhd_info.header_size = 0;
  mhd_info.ndims = 2;
  if ('N' == trans || 'n' == trans) {
    size[0] = rows;
    size[1] = cols;
  }
  else {
    size[0] = cols;
    size[1] = rows;
  }
  pitch[0] = ld;
  pitch[1] = size[1];
  *(char*)ext = trans;
  memcpy(ext + sizeof(char), &ld, sizeof(GEMM_INT_TYPE));
  memcpy(ext + sizeof(char) + sizeof(GEMM_INT_TYPE), scalar, ncomp * sizeof(GEMM_REAL_TYPE));
  if (NULL != settings) {
    p = ext + ext_size;
    memcpy(p, &settings->ozaki, sizeof(int));
    p += sizeof(int);
    memcpy(p, &settings->ozn, sizeof(int));
    p += sizeof(int);
    memcpy(p, &settings->ozflags, sizeof(int));
    p += sizeof(int);
    memcpy(p, &settings->oztrim, sizeof(int));
    p += sizeof(int);
    memcpy(p, &settings->ldc, sizeof(int));
    ext_size += GEMM_MHD_SETTINGS_SIZE;
  }
  {
    libxs_mhd_write_info_t winfo;
    memset(&winfo, 0, sizeof(winfo));
    winfo.extension = ext;
    winfo.extension_size = ext_size;
    return libxs_mhd_write(filename, NULL /*offset*/, size, pitch, &mhd_info, data, &winfo);
  }
}


OZAKI_APIVAR_PUBLIC(gemm_function_t gemm_original);
OZAKI_APIVAR_PUBLIC(libxs_matdiff_t gemm_diff);
OZAKI_APIVAR_PUBLIC(int ozaki_scheme);
OZAKI_APIVAR_PUBLIC(int ozaki_verbose);
OZAKI_APIVAR_PUBLIC(int ozaki_stat);
