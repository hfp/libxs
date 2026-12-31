/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_predict.h>

#define NENTRY 900
#define NTRAIN 600
#define NINPUT 6
/** A class, a quantity in steps (best cuts), and a smooth one (random cuts). */
#define NKIND 3


/** Uniform values, the same sequence for every call with the same state. */
static double draw(unsigned int* state)
{
  *state = *state * 1664525U + 1013904223U;
  return (double)(*state >> 8) / 16777216.0;
}


static double absent(void)
{
  static const volatile double zero = 0;
  return zero / zero;
}


/** Continuous inputs, one of few values, some absent; the last is constant. */
static void fill(double inputs[], double* out, int i, int kind, double last)
{
  unsigned int state = 77U + 7919U * (unsigned int)i;
  double x[NINPUT];
  int j;
  for (j = 0; j < 3; ++j) draw(&state);
  for (j = 0; j < NINPUT; ++j) x[j] = draw(&state);
  x[1] = (double)(int)(x[1] * 5.0);
  if (2 == kind) *out = x[0] + 0.4 * x[1] * x[2] + x[3] * x[3];
  else {
    *out = (double)((0.6 < x[0]) + (2.0 < x[1]) + (0.3 < x[2]));
    if (0 != kind) *out = *out * 1.7 + 0.01 * x[3];
  }
  for (j = 0; j < NINPUT; ++j) inputs[j] = (0.05 > draw(&state)) ? absent() : x[j];
  inputs[NINPUT - 1] = last;
}


/**
 * A forest is grown over the ranks of its inputs unless an input is infinite. An
 * input of one value splits nothing, so whether that value is finite must not
 * change the forest, and with it whether the inputs were ranked. The classes are
 * the same to the last bit. Of a quantity, cuts that divide a node alike differ in
 * their score by the order of a sum, hence a few trees may take the other cut.
 */
int main(void)
{
  static double predicted[2][NENTRY - NTRAIN];
  int result = EXIT_SUCCESS, kind, k, i;
  for (kind = 0; kind < NKIND && EXIT_SUCCESS == result; ++kind) {
    double lo = 1e30, hi = -1e30, sum = 0, most = 0;
    for (k = 0; k < 2 && EXIT_SUCCESS == result; ++k) {
      const double last = (0 != k) ? HUGE_VAL : 0.0;
      libxs_predict_t* const model = libxs_predict_create(NINPUT, 1);
      double inputs[NINPUT], out;
      if (NULL == model) result = EXIT_FAILURE;
      else {
        libxs_predict_set_decompose(model, LIBXS_PREDICT_RF);
        for (i = 0; i < NTRAIN; ++i) {
          fill(inputs, &out, i, kind, last);
          libxs_predict_push(NULL, model, inputs, &out);
        }
        result = libxs_predict_build(model, 0, 0, 0);
        for (i = NTRAIN; i < NENTRY && EXIT_SUCCESS == result; ++i) {
          fill(inputs, &out, i, kind, last);
          libxs_predict_eval(NULL, model, inputs, &out, NULL, 1);
          predicted[k][i - NTRAIN] = out;
          lo = LIBXS_MIN(lo, out); hi = LIBXS_MAX(hi, out);
        }
        libxs_predict_destroy(model);
      }
    }
    for (i = 0; i < NENTRY - NTRAIN; ++i) {
      const double diff = LIBXS_FABS(predicted[0][i] - predicted[1][i]);
      if (!(diff <= most)) most = diff; /* negated, for a value that is no number */
      sum += diff;
    }
    if (EXIT_SUCCESS == result && (!(lo < hi)
      || !((0 == kind) ? (0 == most) : (sum <= 0.001 * (hi - lo) * (NENTRY - NTRAIN)))))
    {
      fprintf(stderr, "kind %i: answers %f to %f, over ranks and values %f apart, %f at most\n",
        kind, lo, hi, sum / (NENTRY - NTRAIN), most);
      result = EXIT_FAILURE;
    }
  }
  return result;
}
