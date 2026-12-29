/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_str.h>
#include <libxs/libxs_utils.h>
#include "libxs_main.h"


/**
 * Byte-wise ASCII case folding. The cast is not cosmetic: tolower accepts EOF or
 * a value representable as unsigned char, so passing a negative char is
 * undefined, which is what any byte above 0x7F is on a platform with signed
 * char - and text carrying UTF-8 punctuation or accents is full of them.
 */
LIBXS_API_INLINE int internal_libxs_strilower(char c)
{
  return tolower((unsigned char)c);
}


LIBXS_API int libxs_striequal(const char a[], size_t asize,
  const char b[], size_t bsize)
{
  int result = 0;
  if (NULL != a && NULL != b && asize == bsize) {
    size_t at = 0;
    while (at < asize
      && internal_libxs_strilower(a[at]) == internal_libxs_strilower(b[at]))
    {
      ++at;
    }
    result = (at == asize) ? 1 : 0;
  }
  return result;
}


LIBXS_API const char* libxs_strimem(const char a[], size_t asize,
  const char b[], size_t bsize)
{
  const char* result = NULL;
  if (NULL != a && NULL != b && 0 != bsize && bsize <= asize) {
    const size_t last = asize - bsize;
    size_t at = 0;
    while (at <= last && NULL == result) {
      size_t i = 0;
      while (i < bsize && internal_libxs_strilower(a[at + i])
        == internal_libxs_strilower(b[i]))
      {
        ++i;
      }
      if (i == bsize) result = a + at;
      ++at;
    }
  }
  return result;
}


LIBXS_API const char* libxs_stristrn(const char a[], const char b[], size_t maxlen)
{
  const char* result = NULL;
  if (NULL != a && NULL != b && 0 != maxlen) {
    size_t bsize = 0;
    while (bsize < maxlen && '\0' != b[bsize]) ++bsize;
    result = libxs_strimem(a, strlen(a), b, bsize);
  }
  return result;
}


LIBXS_API const char* libxs_stristr(const char a[], const char b[])
{
  return libxs_stristrn(a, b, (size_t)-1);
}


LIBXS_API const char* libxs_strtoken(const char str[],
  const char delims[], int index, int* length)
{
  const char* result = NULL;
  if (NULL != str) {
    const char* const sep = (NULL != delims && '\0' != *delims) ? delims : LIBXS_DELIMS;
    const char* p = str;
    int i = 0;
    while (i < index && '\0' != *p) {
      if (NULL != strchr(sep, *p)) ++i;
      ++p;
    }
    if (i == index && '\0' != *p) {
      const char* end;
      while (' ' == *p || '\t' == *p) ++p;
      end = p;
      while ('\0' != *end && NULL == strchr(sep, *end)) ++end;
      while (end > p && (' ' == end[-1] || '\t' == end[-1])) --end;
      result = p;
      if (NULL != length) *length = (int)(end - p);
    }
  }
  return result;
}


/**
 * Number of words in A with a word in B that one of the two begins. A word opens
 * at a word boundary: searching for its first character anywhere would let the
 * last letter of one word stand for another word ("A100" found in "NVIDIA").
 */
LIBXS_API_INLINE
int internal_libxs_strimatch(const char* a, const char* b, const char* sep, int* nwords)
{
  char s[2] = {'\0'};
  int result = 0, n = 0;
  for (;;) {
    const char* aend;
    while (*s = *a, NULL != strpbrk(s, sep)) ++a; /* left-trim */
    if ('\0' == *a || '[' == *a) break; /* no words past a device ID */
    aend = a;
    while ('\0' != *aend && (*s = *aend, NULL == strpbrk(s, sep))) ++aend;
    ++n;
    { const char* c = b;
      int found = 0;
      while (0 == found) {
        const char* cend;
        size_t m, i = 0;
        while (*s = *c, NULL != strpbrk(s, sep)) ++c; /* left-trim */
        if ('\0' == *c || '[' == *c) break;
        cend = c;
        while ('\0' != *cend && (*s = *cend, NULL == strpbrk(s, sep))) ++cend;
        m = LIBXS_MIN((size_t)(aend - a), (size_t)(cend - c));
        while (i < m && internal_libxs_strilower(a[i]) == internal_libxs_strilower(c[i])) ++i;
        if (i == m) found = 1;
        c = cend;
      }
      result += found;
    }
    a = aend;
  }
  *nwords = n;
  return result;
}


LIBXS_API int libxs_strimatch(const char a[], const char b[], const char delims[], int* count)
{
  int result = -1, na = 0, nb = 0;
  if (NULL != a && NULL != b && '\0' != *a && '\0' != *b) {
    const char* const sep = ((NULL == delims || '\0' == *delims) ? " \t;,:-" : delims);
    const int ab = internal_libxs_strimatch(a, b, sep, &na);
    const int ba = internal_libxs_strimatch(b, a, sep, &nb);
    result = LIBXS_MIN(ab, ba); /* symmetric, and bounded by either word count */
  }
  if (NULL != count) *count = LIBXS_MAX(na, nb);
  return result;
}


/**
 * Restricted Damerau-Levenshtein (optimal string alignment): a transposition of
 * adjacent characters costs one edit rather than the two Levenshtein charges it.
 *
 * That choice is not cosmetic, because transposition is the commonest single
 * typing error: under Levenshtein "teh" is two edits from "the" and therefore
 * further away than words it has nothing to do with, so any caller thresholding
 * at one edit ranks it wrong. Distances only ever shrink against Levenshtein, so
 * a tolerance that matched before still matches.
 *
 * What it gives up is the triangle inequality, which the restricted form does not
 * satisfy. Nothing here needs it: the callers threshold or take a minimum, and an
 * index that assumed a true metric (a BK-tree, say) would not be entitled to.
 *
 * Three rows are live because the transposition term reads the row before the
 * previous one; they rotate by pointer, so the row is never copied.
 */
LIBXS_API_INLINE
int internal_libxs_stridist(const char* a, int na, const char* b, int nb)
{
  int buffer[3][65], result, i, j, pool = 0;
  int *heap = NULL, *prev2 = buffer[0], *prev1 = buffer[1], *cur = buffer[2];
  if (0 >= na || 0 >= nb) result = (0 >= na) ? nb : na;
  else {
    if (na < nb) { /* ensure nb <= na for O(min) space */
      const char* t = a; a = b; b = t;
      i = na; na = nb; nb = i;
    }
    if (64 < nb) { /* rows longer than the stack buffer */
      heap = (int*)internal_libxs_scratch_malloc(3 * ((size_t)nb + 1) * sizeof(int), &pool);
      if (NULL != heap) {
        prev2 = heap; prev1 = heap + nb + 1; cur = heap + 2 * (nb + 1);
      }
    }
    if (64 < nb && NULL == heap) {
      result = na; /* no memory for the rows: the longer length bounds the distance */
    }
    else {
      for (j = 0; j <= nb; ++j) prev1[j] = j;
      for (i = 1; i <= na; ++i) {
        const int ca = internal_libxs_strilower(a[i - 1]);
        int* rotate;
        cur[0] = i;
        for (j = 1; j <= nb; ++j) {
          const int cb = internal_libxs_strilower(b[j - 1]);
          int val = prev1[j - 1] + (ca != cb); /* substitution */
          if (prev1[j] + 1 < val) val = prev1[j] + 1; /* deletion */
          if (cur[j - 1] + 1 < val) val = cur[j - 1] + 1; /* insertion */
          if (1 < i && 1 < j && prev2[j - 2] + 1 < val
            && ca == internal_libxs_strilower(b[j - 2])
            && internal_libxs_strilower(a[i - 2]) == cb)
          {
            val = prev2[j - 2] + 1; /* transposition */
          }
          cur[j] = val;
        }
        rotate = prev2;
        prev2 = prev1;
        prev1 = cur;
        cur = rotate;
      }
      result = prev1[nb];
    }
  }
  if (NULL != heap) internal_libxs_scratch_free(heap, pool);
  return result;
}


LIBXS_API int libxs_stridist(const char a[], const char b[])
{
  int result = -1;
  if (NULL != a && NULL != b) {
    result = internal_libxs_stridist(a, (int)strlen(a), b, (int)strlen(b));
  }
  return result;
}


LIBXS_API int libxs_strisimilar(const char a[], const char b[],
  const char delims[], libxs_strisimilar_t kind, int* order)
{
  int result = 0;
  if (NULL != a && NULL != b && '\0' != *a && '\0' != *b) {
    const char* const sep = ((NULL == delims || '\0' == *delims) ? " \t;,:-" : delims);
    const char* wa[64]; int la[64], na = 0;
    const char* wb[64]; int lb[64], nb = 0;
    int cost[64 * 64], used_a[64], used_b[64];
    int match_ia[64], match_ib[64], nmatched = 0;
    char s[2] = {'\0'};
    int i, j, nmax;
    { /* tokenize A */
      const char* p = a;
      for (;;) {
        while (*s = *p, NULL != strpbrk(s, sep)) ++p;
        if ('\0' == *p || '[' == *p || 64 <= na) break;
        wa[na] = p;
        while ('\0' != *p && (*s = *p, NULL == strpbrk(s, sep))) ++p;
        la[na] = (int)(p - wa[na]);
        ++na;
      }
    }
    { /* tokenize B */
      const char* p = b;
      for (;;) {
        while (*s = *p, NULL != strpbrk(s, sep)) ++p;
        if ('\0' == *p || '[' == *p || 64 <= nb) break;
        wb[nb] = p;
        while ('\0' != *p && (*s = *p, NULL == strpbrk(s, sep))) ++p;
        lb[nb] = (int)(p - wb[nb]);
        ++nb;
      }
    }
    for (i = 0; i < na; ++i) {
      for (j = 0; j < nb; ++j) {
        cost[i * nb + j] = internal_libxs_stridist(wa[i], la[i], wb[j], lb[j]);
      }
    }
    for (i = 0; i < na; ++i) used_a[i] = 0;
    for (j = 0; j < nb; ++j) used_b[j] = 0;
    nmax = LIBXS_MIN(na, nb);
    while (nmatched < nmax) { /* greedy minimum-cost matching */
      int best_i = 0, best_j = 0, best_c = (1 << 30);
      for (i = 0; i < na; ++i) {
        if (0 != used_a[i]) continue;
        for (j = 0; j < nb; ++j) {
          if (0 != used_b[j]) continue;
          if (cost[i * nb + j] < best_c) {
            best_c = cost[i * nb + j];
            best_i = i; best_j = j;
          }
        }
      }
      used_a[best_i] = 1; used_b[best_j] = 1;
      match_ia[nmatched] = best_i;
      match_ib[nmatched] = best_j;
      result += best_c;
      ++nmatched;
    }
    if (LIBXS_STRISIMILAR_TWOOPT <= kind) { /* 2-opt refinement */
      for (;;) {
        int improved = 0;
        for (i = 0; i < nmatched; ++i) {
          for (j = i + 1; j < nmatched; ++j) {
            const int old_c = cost[match_ia[i] * nb + match_ib[i]]
                            + cost[match_ia[j] * nb + match_ib[j]];
            const int new_c = cost[match_ia[i] * nb + match_ib[j]]
                            + cost[match_ia[j] * nb + match_ib[i]];
            if (new_c < old_c) {
              const int tmp = match_ib[i];
              match_ib[i] = match_ib[j];
              match_ib[j] = tmp;
              result += new_c - old_c;
              improved = 1;
            }
          }
        }
        if (0 == improved) break;
      }
    }
    for (i = 0; i < na; ++i) { /* unmatched words in A */
      if (0 == used_a[i]) result += la[i];
    }
    for (j = 0; j < nb; ++j) { /* unmatched words in B */
      if (0 == used_b[j]) result += lb[j];
    }
    if (NULL != order) { /* count inversions among matched pairs */
      int inv = 0;
      for (i = 0; i < nmatched; ++i) {
        for (j = i + 1; j < nmatched; ++j) {
          if ((match_ia[i] < match_ia[j]) != (match_ib[i] < match_ib[j])) ++inv;
        }
      }
      *order = inv;
    }
  }
  else {
    result = -1;
    if (NULL != order) *order = 0;
  }
  return result;
}


/**
 * Augmenting path of a bipartite matching: word i of the smaller string takes a
 * free partner, or a taken one if the word holding it finds another partner.
 */
LIBXS_API_INLINE
int internal_libxs_stridiff_augment(int i, int nl, const unsigned char* fits,
  unsigned char* seen, int* holder)
{
  int result = 0, j;
  for (j = 0; j < nl && 0 == result; ++j) {
    if (0 != fits[i * nl + j] && 0 == seen[j]) {
      seen[j] = 1;
      if (0 > holder[j]
        || 0 != internal_libxs_stridiff_augment(holder[j], nl, fits, seen, holder))
      {
        holder[j] = i;
        result = 1;
      }
    }
  }
  return result;
}


LIBXS_API int libxs_stridiff(const char a[], const char b[],
  const char delims[], int tolerance, int* count)
{
  int result = 0;
  if (NULL != a && NULL != b && '\0' != *a && '\0' != *b) {
    const char* const sep = ((NULL == delims || '\0' == *delims) ? " \t;,:-" : delims);
    const char* wa[64]; int la[64], na = 0;
    const char* wb[64]; int lb[64], nb = 0;
    unsigned char fits[64 * 64], seen[64];
    int holder[64];
    char s[2] = {'\0'};
    int i, j;
    const char** ws; int* ls; int ns;
    const char** wl; int* ll; int nl;
    { const char* p = a;
      for (;;) {
        while (*s = *p, NULL != strpbrk(s, sep)) ++p;
        if ('\0' == *p || 64 <= na) break;
        wa[na] = p;
        while ('\0' != *p && (*s = *p, NULL == strpbrk(s, sep))) ++p;
        la[na] = (int)(p - wa[na]);
        ++na;
      }
    }
    { const char* p = b;
      for (;;) {
        while (*s = *p, NULL != strpbrk(s, sep)) ++p;
        if ('\0' == *p || 64 <= nb) break;
        wb[nb] = p;
        while ('\0' != *p && (*s = *p, NULL == strpbrk(s, sep))) ++p;
        lb[nb] = (int)(p - wb[nb]);
        ++nb;
      }
    }
    if (na <= nb) { ws = wa; ls = la; ns = na; wl = wb; ll = lb; nl = nb; }
    else { ws = wb; ls = lb; ns = nb; wl = wa; ll = la; nl = na; }
    for (i = 0; i < ns; ++i) { /* pairs within the tolerance; lengths bound the distance */
      for (j = 0; j < nl; ++j) {
        const int gap = (ls[i] < ll[j] ? (ll[j] - ls[i]) : (ls[i] - ll[j]));
        fits[i * nl + j] = (unsigned char)((gap <= tolerance
          && internal_libxs_stridist(ws[i], ls[i], wl[j], ll[j]) <= tolerance) ? 1 : 0);
      }
    }
    for (j = 0; j < nl; ++j) holder[j] = -1;
    for (i = 0; i < ns; ++i) { /* as many pairs as possible, whatever the word order */
      for (j = 0; j < nl; ++j) seen[j] = 0;
      if (0 == internal_libxs_stridiff_augment(i, nl, fits, seen, holder)) ++result;
    }
    if (NULL != count) *count = LIBXS_MAX(na, nb);
  }
  else {
    result = -1;
    if (NULL != count) *count = 0;
  }
  return result;
}


LIBXS_API size_t libxs_utf8_size(const unsigned char text[], size_t size,
  size_t pos)
{
  size_t result = 1;
  if (NULL != text && pos < size) {
    const unsigned char lead = text[pos];
    if (0xC0u <= lead && lead < 0xE0u) result = 2;
    else if (0xE0u <= lead && lead < 0xF0u) result = 3;
    else if (0xF0u <= lead && lead < 0xF8u) result = 4;
    if (size - pos < result) result = size - pos;
  }
  return result;
}


LIBXS_API unsigned long libxs_utf8_decode(const unsigned char text[],
  size_t size, int* width)
{
  unsigned long result = 0;
  int span = 1;
  if (NULL != text && 0 < size) {
    unsigned long cp = 0, least = 0;
    int n = 1;
    result = text[0];
    if (0xC0u == (text[0] & 0xE0u)) { n = 2; cp = text[0] & 0x1Fu; least = 0x80ul; }
    else if (0xE0u == (text[0] & 0xF0u)) { n = 3; cp = text[0] & 0x0Fu; least = 0x800ul; }
    else if (0xF0u == (text[0] & 0xF8u)) { n = 4; cp = text[0] & 0x07u; least = 0x10000ul; }
    if (1 < n && (size_t)n <= size) {
      int i = 1;
      while (i < n && 0x80u == (text[i] & 0xC0u)) {
        cp = (cp << 6) | (unsigned long)(text[i] & 0x3Fu);
        ++i;
      }
      /* shortest form only, no surrogate, and nothing beyond U+10FFFF */
      if (i == n && least <= cp && 0x10FFFFul >= cp && (0xD800ul > cp || 0xDFFFul < cp)) {
        result = cp;
        span = n;
      }
    }
  }
  if (NULL != width) *width = span;
  return result;
}


LIBXS_API size_t libxs_base64_encode(char out[], size_t outsize,
  const void* data, size_t size)
{
  static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const unsigned char *const in = (const unsigned char*)data;
  const size_t result = (size + 2) / 3 * 4;
  if (NULL != out && result < outsize && (NULL != in || 0 == size)) {
    size_t i = 0, j = 0;
    for (; i < size; i += 3, j += 4) {
      const unsigned long b = ((unsigned long)in[i] << 16)
        | (i + 1 < size ? ((unsigned long)in[i + 1] << 8) : 0)
        | (i + 2 < size ? (unsigned long)in[i + 2] : 0);
      out[j + 0] = digits[(b >> 18) & 63];
      out[j + 1] = digits[(b >> 12) & 63];
      out[j + 2] = (i + 1 < size ? digits[(b >> 6) & 63] : '=');
      out[j + 3] = (i + 2 < size ? digits[b & 63] : '=');
    }
    out[j] = '\0';
  }
  return result;
}


LIBXS_API int libxs_getenv_int(const char name[], int fallback)
{
  const char *const env = (NULL != name ? getenv(name) : NULL);
  return (NULL != env && '\0' != *env) ? atoi(env) : fallback;
}


LIBXS_API size_t libxs_format_value(char buffer[],
  int buffer_size, size_t nbytes, const char scale[], const char* unit, int base)
{
  const int len = (NULL != scale ? ((int)strlen(scale)) : 0);
  const int m = LIBXS_INTRINSICS_BITSCANBWD64(nbytes) / LIBXS_MAX(base, 1), n = LIBXS_MIN(m, len);
  int i;
  buffer[0] = 0; /* clear */
  LIBXS_ASSERT(NULL != unit && 0 < base);
  for (i = 0; i < n; ++i) nbytes >>= base;
  LIBXS_SNPRINTF(buffer, buffer_size, "%lu %c%s",
    (unsigned long)nbytes, 0 < n ? scale[n-1] : *unit, 0 < n ? unit : "");
  return nbytes;
}
