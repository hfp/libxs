/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXS_OZAKI_H
#define LIBXS_OZAKI_H

#include "libxs_gemm.h"


/**
 * A device's answer that it declines a GEMM for accuracy, i.e., the emulation cannot meet
 * its target on these operands. Nothing is computed (C is untouched, or beta is zero), and
 * libxs_ozaki_gemm then returns EXIT_FAILURE rather than emulating on the host, which would
 * not do better: the caller's native GEMM computes C.
 */
#define LIBXS_OZAKI_NATIVE 2

/**
 * What an emulated GEMM promises. A zero-initialized configuration means
 * automatic throughout, and the defaults are resolved by libxs_ozaki_create.
 * scheme: 0 adaptive, 1 slices (Ozaki-1), 2 residues (Ozaki-2, CRT).
 * ndecomp: slices or moduli (0: by scheme and precision).
 * triangular: pairs of slices as a triangle with mirrors (0: by size, >0: on, <0: off).
 * trim: diagonals (Ozaki-1) or moduli (Ozaki-2) left out, negative adds them back.
 * groups: K-grouping of Ozaki-2 on a device (0: off).
 * maxk: K per preprocessing pass (0: default, <0: all of K).
 * carrier: LIBXS_DATATYPE_I8 or LIBXS_DATATYPE_BF16 (0: probe).
 * complex3m: complex 3M (0: by size, >0: on, <0: block embedding only).
 * tm, tn: tile of a device (0: automatic).
 * verbosity: diagnostics only, never statistics (see libxs_ozaki_info).
 * device: 0 the registered device if any (libxs_ozaki_register), <0 the host only.
 */
typedef struct libxs_ozaki_config_t {
  int scheme, ndecomp, triangular, trim, groups, maxk;
  int carrier, complex3m, tm, tn;
  int verbosity, device;
} libxs_ozaki_config_t;

/**
 * What a handle did (libxs_ozaki_info). The configuration is the one given,
 * with the scheme resolved (by the device if one is attached).
 * ncalls: calls of libxs_ozaki_gemm, and ncomplex of them complex.
 * ndevice: GEMMs computed by the device, ndeclined: declined and computed
 * by the host instead (declined names the reason of the last one), nnative:
 * declined for accuracy and left to the caller (LIBXS_OZAKI_NATIVE).
 * nhits, nmisses: preprocessed operands reused or not (device).
 */
typedef struct libxs_ozaki_info_t {
  libxs_ozaki_config_t config;
  const char* device;
  const char* declined;
  size_t ncalls, ncomplex, ndevice, ndeclined, nhits, nmisses, nnative;
} libxs_ozaki_info_t;

/**
 * Compute of GEMMs by someone else than the host, e.g., a device. gemm takes
 * host operands and completes before it returns: EXIT_SUCCESS, or EXIT_FAILURE
 * to decline (nothing computed), and then the host computes the GEMM, or
 * LIBXS_OZAKI_NATIVE to leave it to the caller's native GEMM. The
 * datatype is F64, F32, C64, or C32 (alpha and beta point to two values if
 * complex). invalidate drops what ctx retained of a and b (NULL for neither),
 * info adds what ctx knows (device, declined, config, nhits, nmisses), and
 * release is called by libxs_ozaki_release. Any function may be NULL but gemm.
 */
typedef struct libxs_ozaki_device_t {
  int (*gemm)(void* ctx, libxs_data_t datatype, char transa, char transb, int m, int n, int k,
    const void* alpha, const void* a, int lda, const void* b, int ldb,
    const void* beta, void* c, int ldc);
  void (*invalidate)(void* ctx, const void* a, const void* b);
  void (*info)(void* ctx, libxs_ozaki_info_t* info);
  void (*release)(void* ctx);
  void* ctx;
} libxs_ozaki_device_t;

/** Handle of GEMMs emulated by integer products (Ozaki scheme). */
typedef struct libxs_ozaki_t libxs_ozaki_t;

/** Provider of a device for a configuration (see libxs_ozaki_register). */
typedef int (*libxs_ozaki_provider_t)(const libxs_ozaki_config_t* config, libxs_ozaki_device_t* device);

/**
 * Register the provider of a device (NULL withdraws it), which libxs_ozaki_create
 * asks for each handle created without a device, e.g., LIBXSTREAM registers its own
 * when initialized. Unless config->device is negative or LIBXS_OZAKI_DEVICE=0, the
 * handle then computes on that device, and on the host what the device declines.
 */
LIBXS_API void libxs_ozaki_register(libxs_ozaki_provider_t provider);

/**
 * Create a handle (runtime, explicit backend selection). The configuration may
 * be NULL (automatic), and the device as well (the registered one, or the host).
 * The handle takes the device, i.e., releases it. The backend supplies LIBXSMM's
 * integer kernels (xgemm_dispatch), otherwise found at runtime if LIBXSMM is linked.
 */
LIBXS_API libxs_ozaki_t* libxs_ozaki_create_rt(const libxs_ozaki_config_t* config,
  const libxs_ozaki_device_t* device, const libxs_gemm_backend_t* backend);

/** Create a handle (libxs_ozaki_create_rt) with the backend of the caller's compile time. */
LIBXS_API_INLINE libxs_ozaki_t* libxs_ozaki_create(const libxs_ozaki_config_t* config,
  const libxs_ozaki_device_t* device)
{
  libxs_gemm_backend_t be;
  libxs_gemm_backend_init(&be);
  return libxs_ozaki_create_rt(config, device, &be);
}

/**
 * C := alpha*op(A)*op(B) + beta*C (column-major, host memory), op given by
 * transa and transb ('N', 'T', or 'C' if complex), datatype F64, F32, C64, or
 * C32 (alpha and beta point to a value of that type). The device computes it
 * if one is attached and accepts, the host otherwise. Returns EXIT_SUCCESS, or
 * EXIT_FAILURE if nothing was computed (e.g., datatype, m, n, or k not positive),
 * and then the caller computes otherwise. A handle may serve concurrent calls.
 */
LIBXS_API int libxs_ozaki_gemm(libxs_ozaki_t* ozaki, libxs_data_t datatype, char transa, char transb,
  int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb,
  const void* beta, void* c, int ldc);

/** a and b (either may be NULL) changed since a previous call (see libxs_ozaki_device_t). */
LIBXS_API void libxs_ozaki_invalidate(libxs_ozaki_t* ozaki, const void* a, const void* b);

/** What the handle did so far (see libxs_ozaki_info_t). */
LIBXS_API void libxs_ozaki_info(const libxs_ozaki_t* ozaki, libxs_ozaki_info_t* info);

/** Release a handle and its device. Safe to call with NULL. */
LIBXS_API void libxs_ozaki_release(libxs_ozaki_t* ozaki);

/* header-only: include implementation (deferred from libxs_macros.h) */
#if defined(LIBXS_SOURCE) && !defined(LIBXS_SOURCE_H) \
 && !defined(LIBXS_PREDICT_H)
# include "libxs_source.h"
#endif

#endif /*LIBXS_OZAKI_H*/
