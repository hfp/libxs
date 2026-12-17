/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_mhd.h>
#include <libxs/libxs_sync.h>
#include <string.h>


/* What libxs_term_write prints, as a string (NUL-terminated); returns its result. */
static int print(char out[], size_t size, const size_t shape[], size_t ncomponents, libxs_data_t type,
  const void* data, const libxs_term_info_t* info)
{
  FILE* const file = tmpfile();
  int result = -1;
  if (NULL != file) {
    size_t n;
    result = libxs_term_write(file, shape, NULL, ncomponents, type, data, info);
    rewind(file);
    n = fread(out, 1, size - 1, file);
    out[n] = '\0';
    fclose(file);
  }
  return result;
}


static int check(const char what[], const char got[], const char want[])
{
  const int result = (0 == strcmp(got, want) ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS != result) fprintf(stderr, "%s: unexpected output\n", what);
  return result;
}


int main(void)
{
  /* a gray image of 4x2 pixels: one row of four cells, each the average of its two halves */
  static const unsigned char gray[] = { 0, 255, 0, 255, 0, 255, 255, 0 };
  static const float grayf[] = { 0, 1, 0, 1, 0, 1, 1, 0 };
  /* red, green (top), blue, white (bottom) */
  static const unsigned char rgb[] = { 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255 };
  const size_t gshape[] = { 4, 2 }, cshape[] = { 2, 2 };
  libxs_term_info_t info;
  char out[512];
  int result = EXIT_SUCCESS;
  static char term[] = "LIBXS_TERM=", cell[] = "LIBXS_TERM_CELL=", cell20[] = "LIBXS_TERM_CELL=20";
  LIBXS_PUTENV(term); /* the caller's mode applies */
  LIBXS_PUTENV(cell); /* not a terminal: no cell height */
  memset(&info, 0, sizeof(info));
  info.columns = 4;
  info.mode = LIBXS_TERM_ASCII;
  if (1 != print(out, sizeof(out), gshape, 1, LIBXS_DATATYPE_U8, gray, &info)) result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result) result = check("ascii", out, " @==\n");
  /* the range of other types is found in the data */
  if (EXIT_SUCCESS == result && 1 != print(out, sizeof(out), gshape, 1, LIBXS_DATATYPE_F32, grayf, &info)) {
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) result = check("ascii (found range)", out, " @==\n");
  if (EXIT_SUCCESS == result) {
    info.columns = 2;
    info.rewind = 3;
    info.mode = LIBXS_TERM_RGB24;
    if (1 != print(out, sizeof(out), cshape, 3, LIBXS_DATATYPE_U8, rgb, &info)) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = check("rgb24", out, "\033[3A"
      "\033[38;2;255;0;0m\033[48;2;0;0;255m\342\226\200"
      "\033[38;2;0;255;0m\033[48;2;255;255;255m\342\226\200\033[0m\n");
  }
  if (EXIT_SUCCESS == result) { /* auto: not a terminal (not asked), hence no Sixel but 24-bit color */
    info.mode = LIBXS_TERM_AUTO;
    if (1 != print(out, sizeof(out), cshape, 3, LIBXS_DATATYPE_U8, rgb, &info)) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = check("auto", out, "\033[3A"
      "\033[38;2;255;0;0m\033[48;2;0;0;255m\342\226\200"
      "\033[38;2;0;255;0m\033[48;2;255;255;255m\342\226\200\033[0m\n");
  }
  if (EXIT_SUCCESS == result) {
    info.rewind = 0;
    info.mode = LIBXS_TERM_RGB256;
    if (1 != print(out, sizeof(out), cshape, 3, LIBXS_DATATYPE_U8, rgb, &info)) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = check("rgb256", out, "\033[38;5;196m\033[48;5;21m\342\226\200\033[38;5;46m\033[48;5;231m\342\226\200\033[0m\n");
  }
  if (EXIT_SUCCESS == result) { /* odd height at full resolution: the last half-cell is blank */
    static const unsigned char column[] = { 255, 0, 255 };
    const size_t shape[] = { 1, 3 }, pixel[] = { 1, 1 };
    info.columns = 4;
    info.rewind = 3; /* ASCII mode prints no escape sequence */
    info.mode = LIBXS_TERM_ASCII;
    if (2 != print(out, sizeof(out), shape, 1, LIBXS_DATATYPE_U8, column, &info)) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) result = check("ascii (odd height)", out, "=\n@\n");
    info.rewind = 0;
    info.mode = LIBXS_TERM_RGB24;
    if (EXIT_SUCCESS == result && 1 != print(out, sizeof(out), pixel, 3, LIBXS_DATATYPE_U8, rgb, &info)) {
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) result = check("rgb24 (odd height)", out, "\033[38;2;255;0;0m\033[49m\342\226\200\033[0m\n");
  }
  if (EXIT_SUCCESS == result) { /* alpha does not widen the range found in the data */
    static const float rgba[] = { 0, 0, 0, 1, 0.5f, 0.5f, 0.5f, 1 };
    const size_t shape[] = { 1, 2 };
    if (1 != print(out, sizeof(out), shape, 4, LIBXS_DATATYPE_F32, rgba, &info)) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) {
      result = check("rgba (range)", out, "\033[38;2;0;0;0m\033[48;2;255;255;255m\342\226\200\033[0m\n");
    }
  }
  if (EXIT_SUCCESS == result) { /* a non-finite value shows as the low end of the range */
    volatile float zero = 0;
    float values[4];
    const size_t shape[] = { 1, 4 };
    values[0] = zero / zero; values[1] = 0; values[2] = 1; values[3] = 1 / zero;
    info.mode = LIBXS_TERM_ASCII;
    if (2 != print(out, sizeof(out), shape, 1, LIBXS_DATATYPE_F32, values, &info)) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) result = check("ascii (non-finite)", out, " \n=\n");
  }
  if (EXIT_SUCCESS == result) { /* repeated colors are written once per row (the reset ends a row) */
    static const unsigned char white[] = { 255, 255, 255, 255, 255, 255, 255, 255 };
    const size_t shape[] = { 2, 4 };
    info.columns = 2;
    info.mode = LIBXS_TERM_RGB24;
    if (2 != print(out, sizeof(out), shape, 1, LIBXS_DATATYPE_U8, white, &info)) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) {
      result = check("rgb24 (repeated)", out,
        "\033[38;2;255;255;255m\033[48;2;255;255;255m\342\226\200\342\226\200\033[0m\n"
        "\033[38;2;255;255;255m\033[48;2;255;255;255m\342\226\200\342\226\200\033[0m\n");
    }
    info.mode = LIBXS_TERM_RGB256;
    if (EXIT_SUCCESS == result && 2 != print(out, sizeof(out), shape, 1, LIBXS_DATATYPE_U8, white, &info)) {
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      result = check("rgb256 (repeated)", out,
        "\033[38;5;231m\033[48;5;231m\342\226\200\342\226\200\033[0m\n"
        "\033[38;5;231m\033[48;5;231m\342\226\200\342\226\200\033[0m\n");
    }
  }
  if (EXIT_SUCCESS == result) { /* Sixel: one pixel per image pixel, colors declared once (the cube on even steps) */
    static const unsigned char black[] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const size_t row[] = { 8, 1 };
    info.columns = 0; /* all pixels */
    info.mode = LIBXS_TERM_SIXEL;
    if (0 != print(out, sizeof(out), cshape, 3, LIBXS_DATATYPE_U8, rgb, &info)) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) {
      result = check("sixel", out, "\033P0;1;0q\"1;1;2;2"
        "#21;2;0;0;100#21A$#46;2;0;100;0#46?@$#196;2;100;0;0#196@$#231;2;100;100;100#231?A$\033\\\n");
    }
    /* a run of equal sixels is written with a repeat count */
    if (EXIT_SUCCESS == result && 0 != print(out, sizeof(out), row, 1, LIBXS_DATATYPE_U8, black, &info)) {
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) result = check("sixel (repeat)", out, "\033P0;1;0q\"1;1;8;1#16;2;0;0;0#16!8@$\033\\\n");
    /* with a known cell height: rows reserved, cursor saved, image, cursor below it */
    LIBXS_PUTENV(cell20);
    info.rewind = 1;
    if (EXIT_SUCCESS == result && 1 != print(out, sizeof(out), row, 1, LIBXS_DATATYPE_U8, black, &info)) {
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      result = check("sixel (rewind)", out, "\033[1A\n\033[1A\0337\033P0;1;0q\"1;1;8;1#16;2;0;0;0#16!8@$\033\\\0338\033[1B\r");
    }
    LIBXS_PUTENV(cell);
  }
  if (EXIT_SUCCESS == result) { /* kitty: 24-bit pixels in base64, an image id of this process (replaced by a frame) */
    static char big[8192];
    const unsigned int pid = (libxs_pid() & 0xFFFFu) << 16;
    const size_t wide[] = { 1100, 1 };
    unsigned char* const black = (unsigned char*)calloc(1100, 1);
    char want[512];
    size_t n;
    info.columns = 0; /* all pixels */
    info.rewind = 0;
    info.mode = LIBXS_TERM_KITTY;
    if (0 != print(out, sizeof(out), cshape, 3, LIBXS_DATATYPE_U8, rgb, &info)) result = EXIT_FAILURE;
    sprintf(want, "\033_Ga=T,f=24,s=2,v=2,i=%u,q=2,m=0;/wAAAP8AAAD/////\033\\\n", pid | 1);
    if (EXIT_SUCCESS == result) result = check("kitty", out, want);
    LIBXS_PUTENV(cell20);
    info.rewind = 1;
    if (EXIT_SUCCESS == result && 1 != print(out, sizeof(out), cshape, 3, LIBXS_DATATYPE_U8, rgb, &info)) {
      result = EXIT_FAILURE;
    }
    sprintf(want, "\033[1A\n\033[1A\0337\033_Ga=T,f=24,s=2,v=2,i=%u,q=2,m=0;/wAAAP8AAAD/////\033\\\0338\033[1B\r",
      pid | 1);
    if (EXIT_SUCCESS == result) result = check("kitty (frame)", out, want);
    LIBXS_PUTENV(cell);
    info.rewind = 0; /* 3300 bytes: chunks of 4096 characters (m=1: more follow) */
    if (EXIT_SUCCESS == result && (NULL == black || 0 != print(big, sizeof(big), wide, 1, LIBXS_DATATYPE_U8, black, &info))) {
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      n = (size_t)sprintf(want, "\033_Ga=T,f=24,s=1100,v=1,i=%u,q=2,m=1;", pid | 2);
      if (0 != strncmp(big, want, n) || 4096 != strspn(big + n, "A") || 0 != strncmp(big + n + 4096, "\033\\\033_Gm=0;", 9)
        || 304 != strspn(big + n + 4105, "A") || 0 != strcmp(big + n + 4409, "\033\\\n"))
      {
        fprintf(stderr, "kitty (chunks): unexpected output\n");
        result = EXIT_FAILURE;
      }
    }
    free(black);
  }
  /* two channels are not an image */
  if (EXIT_SUCCESS == result && 0 <= print(out, sizeof(out), cshape, 2, LIBXS_DATATYPE_U8, rgb, NULL)) {
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
