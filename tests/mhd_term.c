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
  if (EXIT_SUCCESS == result) {
    info.rewind = 0;
    info.mode = LIBXS_TERM_RGB256;
    if (1 != print(out, sizeof(out), cshape, 3, LIBXS_DATATYPE_U8, rgb, &info)) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = check("rgb256", out, "\033[38;5;196m\033[48;5;21m\342\226\200\033[38;5;46m\033[48;5;231m\342\226\200\033[0m\n");
  }
  /* two channels are not an image */
  if (EXIT_SUCCESS == result && 0 <= print(out, sizeof(out), cshape, 2, LIBXS_DATATYPE_U8, rgb, NULL)) {
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
