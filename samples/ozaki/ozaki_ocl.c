/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/

/**
 * Device of LIBXS' Ozaki (libxs_ozaki_device_t) by LIBXSTREAM's Ozaki (OpenCL).
 * Compiled once (precision-independent), so that ozaki.c needs no OpenCL or
 * LIBXSTREAM headers.
 */
#include "ozaki_opencl.h"
#include <libxs/libxs_ozaki.h>


typedef struct ozaki_ocl_handle_t {
  libxs_lock_t lock;
  ozaki_context_t ctx;
  libxstream_stream_t* stream;
  int use_double, complex_mode;
  const char* declined;
} ozaki_ocl_handle_t;


static void* ozaki_ocl_create(int use_double, int kind, int verbosity, int tm, int tn, int ndecomp, int ozflags, int oztrim, int ozgroups,
  int maxk)
{
  ozaki_ocl_handle_t* h = NULL;
  /**
   * Reason the handle could not be created, reported so that an explicit
   * OZAKI_OCL request never degrades to the CPU path unremarked: a silent
   * fallback looks like a working offload that is merely slow, which
   * misattributes both performance and any subsequent measurement.
   *
   * Classified as a warning rather than an error: the GEMM still computes a
   * correct result on the CPU, so nothing failed from the caller's point of
   * view - only the requested resource was unavailable. Reported at the
   * warning level (verbosity 2+, or any negative value) because this is
   * library code and must stay silent unless asked, whereas the successful
   * case is mere confirmation and belongs at the info level (3+).
   */
  const char* reason = NULL;
  const int warn = (0 > verbosity || 1 < verbosity);
  const int info = (0 > verbosity || 2 < verbosity);
  int ndevices = 0;
  if (EXIT_SUCCESS != libxstream_init()) {
    reason = "ACC/OpenCL initialization failed";
  }
  else if (EXIT_SUCCESS != libxstream_device_count(&ndevices)) {
    reason = "could not query the ACC/OpenCL device count";
  }
  /* MPI: avoid activating a particular device */
  else if (0 >= ndevices) {
    reason = "no ACC/OpenCL device found";
  }
  else {
    h = (ozaki_ocl_handle_t*)calloc(1, sizeof(*h));
    if (NULL == h) reason = "out of memory";
  }
  if (NULL != h) {
    if (EXIT_SUCCESS !=
        ozaki_init(&h->ctx, tm, tn, use_double, kind, verbosity, ndecomp, ozflags, oztrim, ozgroups, maxk))
    {
      free(h);
      h = NULL;
      reason = "kernel setup failed";
    }
    /**
     * Refuse the handle if fp64 was requested but the device only supports fp32.
     * Silently downgrading would cause a type mismatch: the host passes double
     * arrays while the OpenCL kernels operate on float, leading to wrong results
     * and potential memory corruption.
     */
    else if (use_double && !h->ctx.use_double) {
      ozaki_destroy(&h->ctx);
      free(h);
      h = NULL;
      reason = "FP64 requested but the device supports FP32 only";
    }
    else if (EXIT_SUCCESS != libxstream_stream_create(&h->stream, "ozaki_wrap", LIBXSTREAM_STREAM_DEFAULT)) {
      ozaki_destroy(&h->ctx);
      free(h);
      h = NULL;
      reason = "stream creation failed";
    }
  }
  if (NULL != h) {
    if (0 != info) fprintf(stderr, "INFO OZAKI: ACC/OpenCL offload enabled\n");
  }
  else if (0 != warn) {
    fprintf(stderr, "WARN OZAKI: OZAKI_OCL requested but %s; using the CPU implementation\n",
      NULL != reason ? reason : "the device is unavailable");
  }
  return h;
}


static void ozaki_ocl_release(void* handle)
{
  ozaki_ocl_handle_t* h = (ozaki_ocl_handle_t*)handle;
  if (NULL != h) {
    ozaki_destroy(&h->ctx);
    if (NULL != h->stream) libxstream_stream_destroy(h->stream);
    free(h);
  }
}


static int ozaki_ocl_gemm(void* handle, char transa, char transb, int M, int N, int K, double alpha, const void* a, int lda, const void* b,
  int ldb, double beta, void* c, int ldc)
{
  int result = EXIT_FAILURE;
  ozaki_ocl_handle_t* h = (ozaki_ocl_handle_t*)handle;
  if (NULL != h) {
    const unsigned int mxcsr = LIBXS_MXCSR_GET();
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, &h->lock);
    result = ozaki_gemm(&h->ctx, h->stream, transa, transb, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc, 0);
    /**
     * BLAS API is synchronous: caller expects result in c upon return.
     * Must sync all streams including persistent helper streams used
     * for preprocessing (stream_a, stream_b) to prevent race conditions.
     */
    libxstream_stream_sync(h->stream);
    if (NULL != h->ctx.stream_a) libxstream_stream_sync(h->ctx.stream_a);
    if (NULL != h->ctx.stream_b) libxstream_stream_sync(h->ctx.stream_b);
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, &h->lock);
    LIBXS_MXCSR_SET(mxcsr);
  }
  return result;
}


static int ozaki_ocl_gemm_complex(void* handle, char transa, char transb, int M, int N, int K, const double* alpha, const void* a, int lda,
  const void* b, int ldb, const double* beta, void* c, int ldc)
{
  int result = EXIT_FAILURE;
  ozaki_ocl_handle_t* h = (ozaki_ocl_handle_t*)handle;
  if (NULL != h) {
    const unsigned int mxcsr = LIBXS_MXCSR_GET();
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, &h->lock);
    result = ozaki_gemm_complex(&h->ctx, h->stream, transa, transb, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
    /**
     * BLAS API is synchronous: caller expects result in c upon return.
     * Must sync all streams including persistent helper streams used
     * for preprocessing (stream_a, stream_b) to prevent race conditions.
     */
    libxstream_stream_sync(h->stream);
    if (NULL != h->ctx.stream_a) libxstream_stream_sync(h->ctx.stream_a);
    if (NULL != h->ctx.stream_b) libxstream_stream_sync(h->ctx.stream_b);
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, &h->lock);
    LIBXS_MXCSR_SET(mxcsr);
  }
  return result;
}


static int ozaki_ocl_supports_gemm_complex(void* handle)
{
  const ozaki_ocl_handle_t* h = (const ozaki_ocl_handle_t*)handle;
  int result = 0;
  if (NULL != h && NULL != h->ctx.kern_zgemm_block_construct_a && NULL != h->ctx.kern_zgemm_block_construct_b_n &&
      NULL != h->ctx.kern_zgemm_block_construct_b_t && NULL != h->ctx.kern_zgemm_block_finalize)
  {
    result = 1;
  }
  return result;
}


static void ozaki_ocl_invalidate_cache(void* handle, const void* a, const void* b)
{
  ozaki_ocl_handle_t* h = (ozaki_ocl_handle_t*)handle;
  if (NULL != h) {
    ozaki_invalidate_cache(&h->ctx, a, b);
  }
}


void ozaki_ocl_finalize(void)
{
  libxstream_finalize();
}


static int ozaki_ocl_device_gemm(void* ctx, libxs_data_t datatype, char transa, char transb, int m, int n, int k,
  const void* alpha, const void* a, int lda, const void* b, int ldb, const void* beta, void* c, int ldc)
{
  ozaki_ocl_handle_t *const h = (ozaki_ocl_handle_t*)ctx;
  int result = EXIT_FAILURE;
  if ((LIBXS_DATATYPE_F64 == datatype && 0 != h->use_double) || (LIBXS_DATATYPE_F32 == datatype && 0 == h->use_double)) {
    const double alpha_d = (0 != h->use_double ? *(const double*)alpha : (double)*(const float*)alpha);
    const double beta_d = (0 != h->use_double ? *(const double*)beta : (double)*(const float*)beta);
    result = ozaki_ocl_gemm(h, transa, transb, m, n, k, alpha_d, a, lda, b, ldb, beta_d, c, ldc);
    if (EXIT_SUCCESS != result) h->declined = "real GEMM failed on the device";
  }
  else if ((LIBXS_DATATYPE_C64 == datatype && 0 != h->use_double) || (LIBXS_DATATYPE_C32 == datatype && 0 == h->use_double)) {
    /* OZAKI_COMPLEX=1 asks for the host's block embedding (its real GEMM may still run here) */
    if (2 <= h->complex_mode && 0 != ozaki_ocl_supports_gemm_complex(h)) {
      double alpha_d[2], beta_d[2];
      if (0 != h->use_double) {
        alpha_d[0] = ((const double*)alpha)[0];
        alpha_d[1] = ((const double*)alpha)[1];
        beta_d[0] = ((const double*)beta)[0];
        beta_d[1] = ((const double*)beta)[1];
      }
      else {
        alpha_d[0] = ((const float*)alpha)[0];
        alpha_d[1] = ((const float*)alpha)[1];
        beta_d[0] = ((const float*)beta)[0];
        beta_d[1] = ((const float*)beta)[1];
      }
      result = ozaki_ocl_gemm_complex(h, transa, transb, m, n, k, alpha_d, a, lda, b, ldb, beta_d, c, ldc);
      /**
       * Falling through to the host is correct but must not be quiet. A device
       * path that fails every call still returns the right answer, so the only
       * symptom is a slower one: an arena change once sent every launch back
       * to the host for a whole campaign, and the rows it produced looked
       * ordinary. Said once per process, since a wrapper sees every GEMM.
       */
      if (EXIT_SUCCESS != result) {
        if (NULL == h->declined) {
          fprintf(stderr, "WARN OZAKI: complex GEMM fell back to the host"
                          " (device path failed; set LIBXSTREAM_VERBOSE to see why)\n");
        }
        h->declined = "complex GEMM failed on the device";
      }
    }
    else if (2 <= h->complex_mode) {
      if (NULL == h->declined) {
        fprintf(stderr, "WARN OZAKI: OZAKI_COMPLEX=%i but the device path is unavailable,"
                        " using the host\n", h->complex_mode);
      }
      h->declined = "no complex GEMM on the device";
    }
  }
  return result;
}


static void ozaki_ocl_device_invalidate(void* ctx, const void* a, const void* b)
{
  ozaki_ocl_invalidate_cache(ctx, a, b);
}


static void ozaki_ocl_device_info(void* ctx, libxs_ozaki_info_t* info)
{
  const ozaki_ocl_handle_t *const h = (const ozaki_ocl_handle_t*)ctx;
  info->device = "OpenCL";
  info->declined = h->declined;
}


int ozaki_ocl_device(const libxs_ozaki_config_t* config, int use_double, int complex_mode, libxs_ozaki_device_t* device)
{
  int result = EXIT_FAILURE;
  if (NULL != config && NULL != device) {
    /* "automatic" is 0 in LIBXS' configuration, but -1 (scheme, flags) where ozaki_init asks */
    const int kind = (0 != config->scheme ? config->scheme : -1);
    const int ozflags = (0 < config->triangular ? 3 : (0 > config->triangular ? 0 : -1));
    ozaki_ocl_handle_t *const h = (ozaki_ocl_handle_t*)ozaki_ocl_create(use_double, kind, config->verbosity,
      config->tm, config->tn, config->ndecomp, ozflags, config->trim, config->groups, LIBXS_MAX(config->maxk, 0));
    memset(device, 0, sizeof(*device));
    if (NULL != h) {
      h->use_double = use_double;
      h->complex_mode = complex_mode;
      device->gemm = ozaki_ocl_device_gemm;
      device->invalidate = ozaki_ocl_device_invalidate;
      device->info = ozaki_ocl_device_info;
      device->release = ozaki_ocl_release;
      device->ctx = h;
      result = EXIT_SUCCESS;
    }
  }
  return result;
}
