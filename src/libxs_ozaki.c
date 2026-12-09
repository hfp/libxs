/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include "libxs_ozaki.h"
#include <libxs/libxs_cpuid.h>
#include <libxs/libxs_sync.h>


typedef int (*internal_libxs_ozaki_packfactor_t)(int datatype);

struct libxs_ozaki_t {
  libxs_ozaki_config_t config; /* as given, scheme resolved for the host */
  libxs_ozaki_device_t device;
  libxs_malloc_pool_t* pool;
  libxs_xgemm_dispatch_t xdispatch;
  int xpf, tarch, amx, decay, xover;
  unsigned int ncalls, ncomplex, ndevice, ndeclined, nnative;
};

/* provider of a device for handles created without one (libxs_ozaki_register) */
LIBXS_APIVAR_DEFINE(libxs_ozaki_provider_t internal_libxs_ozaki_provider);


#define INTERNAL_OZAKI_REAL double
#include "libxs_ozaki_real.h"
#undef INTERNAL_OZAKI_REAL
#define INTERNAL_OZAKI_REAL float
#include "libxs_ozaki_real.h"
#undef INTERNAL_OZAKI_REAL


LIBXS_API_INLINE void internal_libxs_ozaki_call(const libxs_ozaki_t* ozaki, int isdouble, int m, int n, int k,
  internal_libxs_ozaki_call_t* call)
{
  const int largest = LIBXS_MAX(LIBXS_MAX(m, n), k);
  call->pool = ozaki->pool;
  call->xdispatch = ozaki->xdispatch;
  call->xpf = ozaki->xpf;
  call->tarch = ozaki->tarch;
  call->amx = ozaki->amx;
  call->decay = ozaki->decay;
  if (0 < ozaki->config.ndecomp) call->n = ozaki->config.ndecomp;
  else if (1 == ozaki->config.scheme) call->n = (0 != isdouble ? 8 : 4);
  else call->n = (0 != isdouble ? 16 : 9);
  /* per call: a process sees a mix of sizes, and the first one must not decide for all */
  if (0 < ozaki->config.triangular) call->flags = INTERNAL_OZAKI1_DEFAULT;
  else if (0 > ozaki->config.triangular) call->flags = 0;
  else call->flags = (largest < ozaki->xover ? INTERNAL_OZAKI1_DEFAULT : 0);
  call->trim = ozaki->config.trim;
  call->maxk = (0 == ozaki->config.maxk ? LIBXS_OZAKI_KGROUP : LIBXS_MAX(ozaki->config.maxk, 0));
}


LIBXS_API_INLINE int internal_libxs_ozaki_device(libxs_ozaki_t* ozaki, libxs_data_t datatype, char transa, char transb,
  int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb,
  const void* beta, void* c, int ldc)
{
  int result = EXIT_FAILURE;
  if (NULL != ozaki->device.gemm) {
    result = ozaki->device.gemm(ozaki->device.ctx, datatype, transa, transb, m, n, k,
      alpha, a, lda, b, ldb, beta, c, ldc);
    if (EXIT_SUCCESS == result) LIBXS_ATOMIC_ADD_FETCH(&ozaki->ndevice, 1, LIBXS_ATOMIC_RELAXED);
    else if (LIBXS_OZAKI_NATIVE == result) LIBXS_ATOMIC_ADD_FETCH(&ozaki->nnative, 1, LIBXS_ATOMIC_RELAXED);
    else LIBXS_ATOMIC_ADD_FETCH(&ozaki->ndeclined, 1, LIBXS_ATOMIC_RELAXED);
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_ozaki_real(libxs_ozaki_t* ozaki, libxs_data_t datatype, char transa, char transb,
  int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb,
  const void* beta, void* c, int ldc)
{
  int result = internal_libxs_ozaki_device(ozaki, datatype, transa, transb, m, n, k,
    alpha, a, lda, b, ldb, beta, c, ldc);
  if (LIBXS_OZAKI_NATIVE == result) result = EXIT_FAILURE; /* the caller's native GEMM */
  else if (EXIT_SUCCESS != result) {
    internal_libxs_ozaki_call_t call;
    if (LIBXS_DATATYPE_F64 == datatype) {
      internal_libxs_ozaki_call(ozaki, 1, m, n, k, &call);
      internal_libxs_dozaki_host(&call, ozaki->config.scheme, &transa, &transb, &m, &n, &k,
        (const double*)alpha, (const double*)a, &lda, (const double*)b, &ldb, (const double*)beta, (double*)c, &ldc);
      result = EXIT_SUCCESS;
    }
    else if (LIBXS_DATATYPE_F32 == datatype) {
      internal_libxs_ozaki_call(ozaki, 0, m, n, k, &call);
      internal_libxs_sozaki_host(&call, ozaki->config.scheme, &transa, &transb, &m, &n, &k,
        (const float*)alpha, (const float*)a, &lda, (const float*)b, &ldb, (const float*)beta, (float*)c, &ldc);
      result = EXIT_SUCCESS;
    }
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_ozaki_target(libxs_ozaki_t* ozaki)
{
  const char *const env_amx = getenv("LIBXS_OZAKI_AMX");
  /* unset is automatic (-1): each scheme decides per call */
  ozaki->amx = (NULL == env_amx || '\0' == *env_amx) ? -1 : atoi(env_amx);
  ozaki->tarch = libxs_cpuid(NULL);
  if (0 != ozaki->amx) {
    const char* reason = NULL;
#if defined(LIBXS_INTRINSICS_AMX)
    if (LIBXS_X86_AVX512_AMX > ozaki->tarch) reason = "not supported by the CPU";
    else if (EXIT_SUCCESS != libxs_cpuid_amx_enable()) {
      ozaki->tarch = LIBXS_MIN(ozaki->tarch, LIBXS_X86_AVX512_AMX - 1);
      reason = "not permitted by the OS";
    }
#else
    reason = "not compiled in";
#endif
    /* say why an explicit request falls back: otherwise a VNNI run passes for an AMX one */
    if (NULL != reason && 0 < ozaki->amx) {
      fprintf(stderr, "LIBXS WARNING: LIBXS_OZAKI_AMX=%i has no effect, AMX is %s\n", ozaki->amx, reason);
    }
  }
  else if (LIBXS_X86_AVX512_AMX <= ozaki->tarch) {
    ozaki->tarch = LIBXS_X86_AVX512_AMX - 1;
  }
}


LIBXS_API_INLINE void internal_libxs_ozaki_xsmm(libxs_ozaki_t* ozaki, const libxs_gemm_backend_t* backend)
{
  const char *const env_xsmm = getenv("LIBXS_OZAKI_XSMM");
  if (NULL == env_xsmm || 0 != atoi(env_xsmm)) {
    ozaki->xdispatch = (NULL != backend && NULL != backend->xgemm_dispatch)
      ? backend->xgemm_dispatch : internal_libxs_xgemm_dispatch;
  }
  if (NULL != ozaki->xdispatch) {
#if defined(LIBXS_INTERCEPT_DYNAMIC)
    internal_libxs_ozaki_packfactor_t packfactor = NULL;
    void* dl;
    dlerror();
    dl = dlsym(LIBXS_RTLD_NEXT, "libxsmm_cpuid_dot_pack_factor");
    if (NULL == dlerror() && NULL != dl) {
      LIBXS_FPTR_FROM_VPTR(internal_libxs_ozaki_packfactor_t, packfactor, dl);
      ozaki->xpf = packfactor(INTERNAL_OZAKI_XSMM_I8);
    }
#endif
#if defined(LIBXS_PLATFORM_X86)
    /* a statically linked LIBXSMM is not found by name: x86 packs four bytes per dword */
    if (0 >= ozaki->xpf) ozaki->xpf = 4;
#endif
    if (0 >= ozaki->xpf) ozaki->xdispatch = NULL;
  }
}


LIBXS_API void libxs_ozaki_register(libxs_ozaki_provider_t provider)
{
  internal_libxs_ozaki_provider = provider;
}


LIBXS_API libxs_ozaki_t* libxs_ozaki_create_rt(const libxs_ozaki_config_t* config,
  const libxs_ozaki_device_t* device, const libxs_gemm_backend_t* backend)
{
  libxs_ozaki_t* result = NULL;
  libxs_malloc_pool_t* pool;
  libxs_init();
  /* the handle lives in its own pool: a release may follow libxs_finalize (atexit) */
  pool = libxs_malloc_pool(NULL, NULL);
  if (NULL != pool) {
    result = (libxs_ozaki_t*)libxs_malloc(pool, sizeof(libxs_ozaki_t), 0 /*auto*/);
    if (NULL == result) libxs_free_pool(pool);
  }
  if (NULL != result) {
    const char *const env_decay = getenv("LIBXS_OZAKI_DECAY");
    const char *const env_xover = getenv("LIBXS_OZAKI_SYM_XOVER");
    memset(result, 0, sizeof(*result));
    if (NULL != config) result->config = *config;
    if (NULL != device) result->device = *device;
    else if (0 <= result->config.device && NULL != internal_libxs_ozaki_provider) {
      const char *const env_device = getenv("LIBXS_OZAKI_DEVICE");
      /* the provider sees the configuration as given (before the host resolves it) */
      if ((NULL == env_device || 0 != atoi(env_device))
        && EXIT_SUCCESS != internal_libxs_ozaki_provider(&result->config, &result->device))
      {
        memset(&result->device, 0, sizeof(result->device)); /* no device, the host computes */
      }
    }
    result->pool = pool;
    result->decay = (NULL == env_decay ? 0 : atoi(env_decay));
    result->xover = (NULL == env_xover ? INTERNAL_OZAKI1_XOVER_DEFAULT : atoi(env_xover));
    internal_libxs_ozaki_target(result);
    internal_libxs_ozaki_xsmm(result, backend);
    if (1 != result->config.scheme && 2 != result->config.scheme) { /* adaptive on the host */
      /* slices once AMX is active, residues otherwise (also the more accurate scheme) */
      result->config.scheme = ((0 != result->decay || LIBXS_X86_AVX512_AMX <= result->tarch) ? 1 : 2);
    }
  }
  if (NULL == result && NULL != device && NULL != device->release) {
    device->release(device->ctx);
  }
  return result;
}


LIBXS_API int libxs_ozaki_gemm(libxs_ozaki_t* ozaki, libxs_data_t datatype, char transa, char transb,
  int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb,
  const void* beta, void* c, int ldc)
{
  int result = EXIT_FAILURE;
  if (NULL != ozaki && 0 < m && 0 < n && 0 < k && NULL != alpha && NULL != beta
    && NULL != a && NULL != b && NULL != c)
  {
    LIBXS_ATOMIC_ADD_FETCH(&ozaki->ncalls, 1, LIBXS_ATOMIC_RELAXED);
    if (LIBXS_DATATYPE_F64 == datatype || LIBXS_DATATYPE_F32 == datatype) {
      result = internal_libxs_ozaki_real(ozaki, datatype, transa, transb, m, n, k,
        alpha, a, lda, b, ldb, beta, c, ldc);
    }
    else if (LIBXS_DATATYPE_C64 == datatype || LIBXS_DATATYPE_C32 == datatype) {
      LIBXS_ATOMIC_ADD_FETCH(&ozaki->ncomplex, 1, LIBXS_ATOMIC_RELAXED);
      result = internal_libxs_ozaki_device(ozaki, datatype, transa, transb, m, n, k,
        alpha, a, lda, b, ldb, beta, c, ldc);
      if (LIBXS_OZAKI_NATIVE == result) result = EXIT_FAILURE; /* the caller's native GEMM */
      else if (EXIT_SUCCESS != result && LIBXS_DATATYPE_C64 == datatype) {
        result = internal_libxs_dozaki_complex(ozaki, &transa, &transb, &m, &n, &k,
          (const double*)alpha, (const double*)a, &lda, (const double*)b, &ldb, (const double*)beta, (double*)c, &ldc);
      }
      else if (EXIT_SUCCESS != result) {
        result = internal_libxs_sozaki_complex(ozaki, &transa, &transb, &m, &n, &k,
          (const float*)alpha, (const float*)a, &lda, (const float*)b, &ldb, (const float*)beta, (float*)c, &ldc);
      }
    }
  }
  return result;
}


LIBXS_API void libxs_ozaki_invalidate(libxs_ozaki_t* ozaki, const void* a, const void* b)
{
  if (NULL != ozaki && NULL != ozaki->device.invalidate) {
    ozaki->device.invalidate(ozaki->device.ctx, a, b);
  }
}


LIBXS_API void libxs_ozaki_info(const libxs_ozaki_t* ozaki, libxs_ozaki_info_t* info)
{
  if (NULL != info) {
    memset(info, 0, sizeof(*info));
    if (NULL != ozaki) {
      info->config = ozaki->config;
      info->ncalls = LIBXS_ATOMIC_LOAD(&ozaki->ncalls, LIBXS_ATOMIC_RELAXED);
      info->ncomplex = LIBXS_ATOMIC_LOAD(&ozaki->ncomplex, LIBXS_ATOMIC_RELAXED);
      info->ndevice = LIBXS_ATOMIC_LOAD(&ozaki->ndevice, LIBXS_ATOMIC_RELAXED);
      info->ndeclined = LIBXS_ATOMIC_LOAD(&ozaki->ndeclined, LIBXS_ATOMIC_RELAXED);
      info->nnative = LIBXS_ATOMIC_LOAD(&ozaki->nnative, LIBXS_ATOMIC_RELAXED);
      if (NULL != ozaki->device.info) ozaki->device.info(ozaki->device.ctx, info);
    }
  }
}


LIBXS_API void libxs_ozaki_release(libxs_ozaki_t* ozaki)
{
  if (NULL != ozaki) {
    libxs_malloc_pool_t *const pool = ozaki->pool;
    if (NULL != ozaki->device.release) ozaki->device.release(ozaki->device.ctx);
    libxs_free(ozaki);
    libxs_free_pool(pool);
  }
}
