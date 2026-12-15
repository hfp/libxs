/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_malloc.h>

#if !defined(NREP)
# define NREP 4
#endif
#define NSIZE 3

#if defined(_DEBUG)
# define FPRINTF(STREAM, ...) do { fprintf(STREAM, __VA_ARGS__); } while(0)
#else
# define FPRINTF(STREAM, ...) do {} while(0)
#endif


/** A limit of zero makes the pool retain nothing: a released chunk is returned at once. */
int main(void)
{
  /* the limit is read once per process, hence a program of its own and set before any pool */
  static char limit_zero[] = "LIBXS_MALLOC_LIMIT=0";
  /* below and above the size from which a chunk is otherwise considered for eviction */
  const size_t nbytes[NSIZE] = { 4096, (size_t)1 << 20, (size_t)18 << 20 };
  libxs_malloc_pool_info_t pinfo;
  libxs_malloc_pool_t *pool;
  int nerrors = 0, i, j;

  nerrors += (EXIT_SUCCESS != LIBXS_PUTENV(limit_zero));
  pool = libxs_malloc_pool(NULL, NULL);
  nerrors += (NULL == pool);
  for (j = 0; j < NSIZE && 0 == nerrors; ++j) {
    for (i = 0; i < NREP && 0 == nerrors; ++i) {
      void *const p = libxs_malloc(pool, nbytes[j], LIBXS_MALLOC_AUTO);
      if (NULL != p) {
        memset(p, 0xA5, LIBXS_MIN(nbytes[j], (size_t)4096));
        nerrors += (EXIT_SUCCESS != libxs_malloc_pool_info(pool, &pinfo));
        nerrors += (1 != pinfo.nactive || pinfo.size < nbytes[j]);
        libxs_free(p);
        /* nothing is cached once the chunk is released */
        nerrors += (EXIT_SUCCESS != libxs_malloc_pool_info(pool, &pinfo));
        nerrors += (0 != pinfo.nactive || 0 != pinfo.size);
      }
      else ++nerrors;
    }
  }
  /* the pool stays usable and keeps counting */
  nerrors += (0 == nerrors && (EXIT_SUCCESS != libxs_malloc_pool_info(pool, &pinfo)
    || (size_t)(NSIZE * NREP) > pinfo.nmallocs));
  libxs_free_pool(pool);

  if (0 != nerrors) {
    FPRINTF(stderr, "Errors: %i\n", nerrors);
  }
  return (0 == nerrors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
