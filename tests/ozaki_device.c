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
 * A registered provider of a device (libxs_ozaki_register) is asked for each handle
 * created without one: the device sees the calls, and the host computes what it
 * declines. A configuration with device < 0, or a withdrawn provider, keeps the host.
 */
#include <libxs/libxs_ozaki.h>

#define M 17
#define N 13
#define K 19


static int nprovided, nseen, nreleased;


static int fake_gemm(void* ctx, libxs_data_t datatype, char transa, char transb, int m, int n, int k,
  const void* alpha, const void* a, int lda, const void* b, int ldb, const void* beta, void* c, int ldc);
static int fake_gemm(void* ctx, libxs_data_t datatype, char transa, char transb, int m, int n, int k,
  const void* alpha, const void* a, int lda, const void* b, int ldb, const void* beta, void* c, int ldc)
{
  LIBXS_UNUSED(ctx); LIBXS_UNUSED(datatype); LIBXS_UNUSED(transa); LIBXS_UNUSED(transb);
  LIBXS_UNUSED(m); LIBXS_UNUSED(n); LIBXS_UNUSED(k); LIBXS_UNUSED(alpha); LIBXS_UNUSED(a);
  LIBXS_UNUSED(lda); LIBXS_UNUSED(b); LIBXS_UNUSED(ldb); LIBXS_UNUSED(beta); LIBXS_UNUSED(c);
  LIBXS_UNUSED(ldc);
  ++nseen;
  return EXIT_FAILURE; /* declined: the host computes */
}


static void fake_info(void* ctx, libxs_ozaki_info_t* info);
static void fake_info(void* ctx, libxs_ozaki_info_t* info)
{
  LIBXS_UNUSED(ctx);
  info->device = "fake";
}


static void fake_release(void* ctx);
static void fake_release(void* ctx)
{
  LIBXS_UNUSED(ctx);
  ++nreleased;
}


static int fake_provider(const libxs_ozaki_config_t* config, libxs_ozaki_device_t* device);
static int fake_provider(const libxs_ozaki_config_t* config, libxs_ozaki_device_t* device)
{
  LIBXS_UNUSED(config);
  memset(device, 0, sizeof(*device));
  device->gemm = fake_gemm;
  device->info = fake_info;
  device->release = fake_release;
  ++nprovided;
  return EXIT_SUCCESS;
}


/* one GEMM of the handle, compared with the plain product (tolerance of FP64) */
static int check(libxs_ozaki_t* ozaki);
static int check(libxs_ozaki_t* ozaki)
{
  double a[M * K], b[K * N], c[M * N];
  const double alpha = 1, beta = 0;
  int result = EXIT_SUCCESS, i, j, p;
  for (i = 0; i < M * K; ++i) a[i] = (double)((i * 7) % 11) / 11 - 0.5;
  for (i = 0; i < K * N; ++i) b[i] = (double)((i * 5) % 13) / 13 - 0.5;
  result = libxs_ozaki_gemm(ozaki, LIBXS_DATATYPE_F64, 'N', 'N', M, N, K, &alpha, a, M, b, K, &beta, c, M);
  for (j = 0; j < N && EXIT_SUCCESS == result; ++j) {
    for (i = 0; i < M && EXIT_SUCCESS == result; ++i) {
      double ref = 0;
      for (p = 0; p < K; ++p) ref += a[i + p * M] * b[p + j * K];
      if (1E-13 < LIBXS_ABS(c[i + j * M] - ref)) result = EXIT_FAILURE;
    }
  }
  return result;
}


int main(void)
{
  libxs_ozaki_config_t config;
  libxs_ozaki_info_t info;
  libxs_ozaki_t* ozaki;
  int result = EXIT_SUCCESS;
  memset(&config, 0, sizeof(config));
  libxs_ozaki_register(fake_provider);

  /* without a device: the registered one sees the call and declines, the host computes */
  ozaki = libxs_ozaki_create(&config, NULL);
  if (NULL == ozaki || 1 != nprovided) result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result) result = check(ozaki);
  if (EXIT_SUCCESS == result) {
    libxs_ozaki_info(ozaki, &info);
    if (1 != nseen || 1 != info.ndeclined || 0 != info.ndevice
      || NULL == info.device || 0 != strcmp("fake", info.device))
    {
      result = EXIT_FAILURE;
    }
  }
  libxs_ozaki_release(ozaki);
  if (EXIT_SUCCESS == result && 1 != nreleased) result = EXIT_FAILURE;

  /* device < 0: the host only, the provider is not asked */
  if (EXIT_SUCCESS == result) {
    config.device = -1;
    ozaki = libxs_ozaki_create(&config, NULL);
    if (NULL == ozaki || 1 != nprovided) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) result = check(ozaki);
    if (EXIT_SUCCESS == result && 1 != nseen) result = EXIT_FAILURE;
    libxs_ozaki_release(ozaki);
    config.device = 0;
  }

  /* withdrawn: the host only */
  if (EXIT_SUCCESS == result) {
    libxs_ozaki_register(NULL);
    ozaki = libxs_ozaki_create(&config, NULL);
    if (NULL == ozaki || 1 != nprovided) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) result = check(ozaki);
    if (EXIT_SUCCESS == result) {
      libxs_ozaki_info(ozaki, &info);
      if (NULL != info.device || 1 != nseen) result = EXIT_FAILURE;
    }
    libxs_ozaki_release(ozaki);
  }
  return result;
}
