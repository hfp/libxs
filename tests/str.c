/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_source.h>


static int check_decode(const char* what, const unsigned char* text,
  size_t size, unsigned long expect_cp, int expect_width)
{
  int result = EXIT_SUCCESS;
  int width = 0;
  const unsigned long cp = libxs_utf8_decode(text, size, &width);
  if (cp != expect_cp || width != expect_width) {
    fprintf(stderr, "decode %s: cp=U+%04lX width=%d, expected U+%04lX/%d\n",
      what, cp, width, expect_cp, expect_width);
    result = EXIT_FAILURE;
  }
  return result;
}


/** Well-formed sequences of every length must decode to the right code point. */
static int check_wellformed(void)
{
  int result = EXIT_SUCCESS;
  { const unsigned char a[] = { 'A' };
    result = check_decode("ascii", a, sizeof(a), 0x41, 1);
  }
  if (EXIT_SUCCESS == result) { /* U+00E4 a-umlaut */
    const unsigned char a[] = { 0xC3u, 0xA4u };
    result = check_decode("umlaut", a, sizeof(a), 0xE4, 2);
  }
  if (EXIT_SUCCESS == result) { /* U+2019 right single quote */
    const unsigned char a[] = { 0xE2u, 0x80u, 0x99u };
    result = check_decode("apostrophe", a, sizeof(a), 0x2019, 3);
  }
  if (EXIT_SUCCESS == result) { /* U+1F600 */
    const unsigned char a[] = { 0xF0u, 0x9Fu, 0x98u, 0x80u };
    result = check_decode("emoji", a, sizeof(a), 0x1F600, 4);
  }
  if (EXIT_SUCCESS == result) { /* U+0080, the smallest 2-byte value */
    const unsigned char a[] = { 0xC2u, 0x80u };
    result = check_decode("least-2byte", a, sizeof(a), 0x80, 2);
  }
  if (EXIT_SUCCESS == result) { /* U+0800, the smallest 3-byte value */
    const unsigned char a[] = { 0xE0u, 0xA0u, 0x80u };
    result = check_decode("least-3byte", a, sizeof(a), 0x800, 3);
  }
  if (EXIT_SUCCESS == result) { /* U+D7FF and U+E000 enclose the surrogates */
    const unsigned char a[] = { 0xEDu, 0x9Fu, 0xBFu }, b[] = { 0xEEu, 0x80u, 0x80u };
    result = check_decode("below-surrogates", a, sizeof(a), 0xD7FF, 3);
    if (EXIT_SUCCESS == result) {
      result = check_decode("above-surrogates", b, sizeof(b), 0xE000, 3);
    }
  }
  if (EXIT_SUCCESS == result) { /* U+10000 and U+10FFFF bound the 4-byte values */
    const unsigned char a[] = { 0xF0u, 0x90u, 0x80u, 0x80u };
    const unsigned char b[] = { 0xF4u, 0x8Fu, 0xBFu, 0xBFu };
    result = check_decode("least-4byte", a, sizeof(a), 0x10000, 4);
    if (EXIT_SUCCESS == result) result = check_decode("last", b, sizeof(b), 0x10FFFF, 4);
  }
  return result;
}


/**
 * The strict contract: a truncated or corrupt sequence yields the LEAD BYTE and
 * width 1. Returning a code point assembled from bytes that do not belong to it
 * would hand a caller a value it then tests properties of - and width 1 is what
 * keeps a scan advancing instead of standing still on the bad byte.
 */
static int check_malformed(void)
{
  int result = EXIT_SUCCESS;
  { const unsigned char a[] = { 0xC3u }; /* truncated 2-byte lead */
    result = check_decode("truncated", a, sizeof(a), 0xC3, 1);
  }
  if (EXIT_SUCCESS == result) { /* lead followed by a non-continuation byte */
    const unsigned char a[] = { 0xC3u, 'x' };
    result = check_decode("bad-continuation", a, sizeof(a), 0xC3, 1);
  }
  if (EXIT_SUCCESS == result) { /* stray continuation byte */
    const unsigned char a[] = { 0xA4u };
    result = check_decode("stray", a, sizeof(a), 0xA4, 1);
  }
  if (EXIT_SUCCESS == result) { /* 3-byte lead with only 2 bytes present */
    const unsigned char a[] = { 0xE2u, 0x80u };
    result = check_decode("short-3byte", a, sizeof(a), 0xE2, 1);
  }
  if (EXIT_SUCCESS == result) { /* '/' in two bytes: overlong */
    const unsigned char a[] = { 0xC0u, 0xAFu };
    result = check_decode("overlong-2byte", a, sizeof(a), 0xC0, 1);
  }
  if (EXIT_SUCCESS == result) { /* '/' in three bytes: overlong */
    const unsigned char a[] = { 0xE0u, 0x80u, 0xAFu };
    result = check_decode("overlong-3byte", a, sizeof(a), 0xE0, 1);
  }
  if (EXIT_SUCCESS == result) { /* U+20AC in four bytes: overlong */
    const unsigned char a[] = { 0xF0u, 0x82u, 0x82u, 0xACu };
    result = check_decode("overlong-4byte", a, sizeof(a), 0xF0, 1);
  }
  if (EXIT_SUCCESS == result) { /* U+D800, the first surrogate */
    const unsigned char a[] = { 0xEDu, 0xA0u, 0x80u };
    result = check_decode("surrogate", a, sizeof(a), 0xED, 1);
  }
  if (EXIT_SUCCESS == result) { /* U+110000, one beyond the last code point */
    const unsigned char a[] = { 0xF4u, 0x90u, 0x80u, 0x80u };
    result = check_decode("beyond", a, sizeof(a), 0xF4, 1);
  }
  if (EXIT_SUCCESS == result) {
    int width = 0;
    if (0 != libxs_utf8_decode(NULL, 4, &width) || 1 != width) {
      fprintf(stderr, "decode NULL did not report width 1\n");
      result = EXIT_FAILURE;
    }
  }
  return result;
}


/**
 * libxs_utf8_size is the LENIENT form: it reports the width the lead byte claims,
 * clamped to what remains. It deliberately differs from decode on malformed input
 * - asserted here so the difference cannot drift into an accident.
 */
static int check_size_is_lenient(void)
{
  int result = EXIT_SUCCESS;
  { const unsigned char a[] = { 0xC3u, 'x' }; /* claims 2, bytes are bad */
    if (2 != libxs_utf8_size(a, sizeof(a), 0)) {
      fprintf(stderr, "size did not honor the claimed width\n");
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) { /* claims 4 but only 2 remain: clamp */
    const unsigned char a[] = { 0xF0u, 0x9Fu };
    if (2 != libxs_utf8_size(a, sizeof(a), 0)) {
      fprintf(stderr, "size did not clamp to the remaining bytes\n");
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) { /* never zero, or a scan would not advance */
    const unsigned char a[] = { 0xF0u };
    if (1 > libxs_utf8_size(a, sizeof(a), 0)) {
      fprintf(stderr, "size reported less than one byte\n");
      result = EXIT_FAILURE;
    }
  }
  return result;
}


/**
 * On WELL-FORMED text the two entry points must agree, and a scan by either must
 * cover the string exactly once - the property every caller iterating text
 * depends on.
 */
static int check_agreement_and_coverage(void)
{
  /* "Maedchen ueber cafe" with real umlauts, plus a typographic apostrophe */
  static const unsigned char text[] = {
    'M', 0xC3u, 0xA4u, 'd', 'c', 'h', 'e', 'n', ' ',
    0xC3u, 0xBCu, 'b', 'e', 'r', ' ', 'c', 'a', 'f', 0xC3u, 0xA9u,
    0xE2u, 0x80u, 0x99u, 's'
  };
  const size_t size = sizeof(text);
  int result = EXIT_SUCCESS;
  size_t pos = 0;
  int ncp = 0;
  while (pos < size && EXIT_SUCCESS == result) {
    int width = 0;
    const size_t step = libxs_utf8_size(text, size, pos);
    libxs_utf8_decode(text + pos, size - pos, &width);
    if (step != (size_t)width) {
      fprintf(stderr, "size and decode disagree at %lu: %lu vs %d\n",
        (unsigned long)pos, (unsigned long)step, width);
      result = EXIT_FAILURE;
    }
    else if (0 == step) {
      fprintf(stderr, "zero step at %lu\n", (unsigned long)pos);
      result = EXIT_FAILURE;
    }
    else {
      pos += step;
      ++ncp;
    }
  }
  if (EXIT_SUCCESS == result && pos != size) {
    fprintf(stderr, "scan overran: %lu of %lu bytes\n",
      (unsigned long)pos, (unsigned long)size);
    result = EXIT_FAILURE;
  }
  /* 24 bytes, 4 of which are 2-byte letters and one a 3-byte quote */
  if (EXIT_SUCCESS == result && 19 != ncp) {
    fprintf(stderr, "counted %d code points, expected 19\n", ncp);
    result = EXIT_FAILURE;
  }
  return result;
}


static int check_diff(const char* a, const char* b, int tolerance,
  int expect, int expect_count)
{
  int result = EXIT_SUCCESS, count = -1;
  const int diff = libxs_stridiff(a, b, NULL, tolerance, &count);
  if (diff != expect || count != expect_count) {
    fprintf(stderr, "stridiff(\"%s\", \"%s\", %d): %d of %d, expected %d of %d\n",
      NULL != a ? a : "NULL", NULL != b ? b : "NULL", tolerance, diff, count,
      expect, expect_count);
    result = EXIT_FAILURE;
  }
  return result;
}


/**
 * Word difference: the tolerance, the count, and the two properties the result
 * must have whatever the words are - the order of the words and the order of the
 * arguments do not matter. "cat" may pair with "cart" or "bat" but "cart" only
 * with "cart", so a pass that lets the first word choose freely loses a pair.
 */
static int check_stridiff(void)
{
  static const char *const order[] = { "cat cart", "cart cat" };
  static const char *const other[] = { "cart bat", "bat cart" };
  int result = EXIT_SUCCESS, i, j;
  result = check_diff("thread pool", "threads pools queue", 1, 0, 3);
  if (EXIT_SUCCESS == result) result = check_diff("thread pool", "threads queue", 0, 2, 2);
  if (EXIT_SUCCESS == result) result = check_diff("Thread POOL", "pool thread", 0, 0, 2);
  if (EXIT_SUCCESS == result) result = check_diff("alpha;beta,gamma", "gamma alpha", 0, 0, 3);
  if (EXIT_SUCCESS == result) result = check_diff("alpha beta", "gamma delta epsilon", 1, 2, 3);
  if (EXIT_SUCCESS == result) result = check_diff("alpha alpha", "alpha beta", 0, 1, 2);
  if (EXIT_SUCCESS == result) { /* example of the documentation */
    result = check_diff("The cache stores frequently accessed data.",
      "Frequently accessed data is kept in memory.", 1, 3, 7);
  }
  for (i = 0; i < 2 && EXIT_SUCCESS == result; ++i) {
    for (j = 0; j < 2 && EXIT_SUCCESS == result; ++j) {
      result = check_diff(order[i], other[j], 1, 0, 2);
      if (EXIT_SUCCESS == result) result = check_diff(other[j], order[i], 1, 0, 2);
    }
  }
  if (EXIT_SUCCESS == result) { /* a chain of three: every word has to move on */
    result = check_diff("abc abd abe", "abd abe abf", 0, 1, 3);
    if (EXIT_SUCCESS == result) result = check_diff("aa ab bb", "ab bb bc", 1, 0, 3);
    if (EXIT_SUCCESS == result) result = check_diff("bb ab aa", "bc ab bb", 1, 0, 3);
  }
  if (EXIT_SUCCESS == result) result = check_diff(NULL, "alpha", 1, -1, 0);
  if (EXIT_SUCCESS == result) result = check_diff("alpha", "", 1, -1, 0);
  return result;
}


/* Base64 of the RFC 4648 test vectors, the length asked for, and a too small buffer left alone. */
static int check_base64(void)
{
  static const char *const plain[] = { "", "f", "fo", "foo", "foob", "fooba", "foobar" };
  static const char *const coded[] = { "", "Zg==", "Zm8=", "Zm9v", "Zm9vYg==", "Zm9vYmE=", "Zm9vYmFy" };
  char out[16];
  int result = EXIT_SUCCESS, i;
  for (i = 0; i < 7 && EXIT_SUCCESS == result; ++i) {
    const size_t size = strlen(plain[i]), n = libxs_base64_encode(out, sizeof(out), plain[i], size);
    if (n != strlen(coded[i]) || 0 != strcmp(out, coded[i]) || n != libxs_base64_encode(NULL, 0, plain[i], size)) {
      fprintf(stderr, "base64 of \"%s\": \"%s\", expected \"%s\"\n", plain[i], out, coded[i]);
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) { /* no room for the terminator: nothing written */
    out[0] = '\0';
    if (8 != libxs_base64_encode(out, 8, "foobar", 6) || '\0' != out[0]) {
      fprintf(stderr, "base64 wrote into a buffer without room\n");
      result = EXIT_FAILURE;
    }
  }
  return result;
}


int main(int argc, char* argv[])
{
  int result = EXIT_SUCCESS;
  LIBXS_UNUSED(argc); LIBXS_UNUSED(argv);
  if (EXIT_SUCCESS == result) result = check_wellformed();
  if (EXIT_SUCCESS == result) result = check_malformed();
  if (EXIT_SUCCESS == result) result = check_size_is_lenient();
  if (EXIT_SUCCESS == result) result = check_agreement_and_coverage();
  if (EXIT_SUCCESS == result) result = check_stridiff();
  if (EXIT_SUCCESS == result) result = check_base64();
  return result;
}
