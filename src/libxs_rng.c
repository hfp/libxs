/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_rng.h>
#include <libxs/libxs_mem.h>
#include <libxs/libxs_sync.h>


/** Per-thread PRNG state (TLS when available, otherwise single global). */
static LIBXS_TLS unsigned long long internal_libxs_rng_state = 1;


/**
 * SplitMix64 PRNG (Vigna, 2015). Period: 2^64.
 * Self-contained, no libc dependency, excellent statistical quality.
 */
LIBXS_API_INLINE unsigned long long internal_libxs_rng_splitmix64(
  unsigned long long* state)
{
  unsigned long long z = (*state += 0x9E3779B97F4A7C15uLL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9uLL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBuLL;
  return z ^ (z >> 31);
}


LIBXS_API void libxs_rng_set_seed(unsigned int/*uint32_t*/ seed)
{
  internal_libxs_rng_state = (unsigned long long)seed;
}


LIBXS_API unsigned int libxs_rng_u32(unsigned int n)
{
  unsigned int result = 0;
  if (1 < n) {
    /* 64-bit output covers any 32-bit range; use Lemire's fast method */
    const unsigned long long r = internal_libxs_rng_splitmix64(&internal_libxs_rng_state);
    unsigned long long m = (unsigned long long)(unsigned int)r * n;
    unsigned int leftover = (unsigned int)m;
    if (leftover < n) { /* rejection branch (rare for small n) */
      const unsigned int threshold = (0U - n) % n; /* = (2^32 - n) mod n */
      while (leftover < threshold) {
        m = (unsigned long long)(unsigned int)
          internal_libxs_rng_splitmix64(&internal_libxs_rng_state) * n;
        leftover = (unsigned int)m;
      }
    }
    result = (unsigned int)(m >> 32);
  }
  return result;
}


LIBXS_API void libxs_rng_seq(void* data, size_t nbytes)
{
  unsigned char* dst = (unsigned char*)data;
  unsigned char* end;
  if (NULL == data) return;
  end = dst + (nbytes & ~(size_t)7);
  for (; dst < end; dst += 8) {
    unsigned long long r = internal_libxs_rng_splitmix64(&internal_libxs_rng_state);
    LIBXS_MEMCPY(dst, &r, 8);
  }
  end = (unsigned char*)data + nbytes;
  if (dst < end) {
    unsigned long long r = internal_libxs_rng_splitmix64(&internal_libxs_rng_state);
    const size_t tail = (size_t)(end - dst);
    LIBXS_ASSERT(tail < sizeof(r));
    LIBXS_MEMCPY(dst, &r, tail);
  }
}


LIBXS_API double libxs_rng_f64(void)
{
  /* top 53 bits give the full double mantissa; the result is in [0, 1) */
  return (double)(internal_libxs_rng_splitmix64(&internal_libxs_rng_state) >> 11)
    * (1.0 / 9007199254740992.0); /* 1 / 2^53 */
}


LIBXS_API float libxs_rng_f32(void)
{
  /* top 24 bits give the full float mantissa; the result is in [0, 1) */
  return (float)(internal_libxs_rng_splitmix64(&internal_libxs_rng_state) >> 40)
    * (1.0f / 16777216.0f); /* 1 / 2^24 */
}
