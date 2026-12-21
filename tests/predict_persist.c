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
#include <math.h>

#define NSTEP 1600
#define NTRAIN 1200
#define WINDOW 24
#define HORIZON 3


/* deterministic noise in [-1, 1] */
static double noise(int t, unsigned int seed)
{
  const unsigned int s = (unsigned int)(t * 2654435761u + seed) * 1103515245u + 12345u;
  return (double)((s >> 8) & 0xffff) / 32768.0 - 1.0;
}


/* a walk, whose next value is its last one plus noise, or a period of 12 with little noise */
static double value(int t, int walk)
{
  double result = 0;
  if (0 != walk) {
    int i;
    for (i = 0; i <= t; ++i) result += noise(i, 3);
  }
  else {
    result = 10.0 * sin(2.0 * 3.14159265358979 * t / 12.0) + 0.1 * noise(t, 5);
  }
  return 100.0 + result;
}


static libxs_predict_t* build_model(const double series[], int walk)
{
  libxs_predict_t* result = libxs_predict_create(WINDOW, HORIZON);
  int t, ok = (NULL != result) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == ok) {
    libxs_predict_set_mode(result, LIBXS_PREDICT_TEMPORAL);
    libxs_predict_set_series(result, 1, WINDOW);
    if (0 != walk) libxs_predict_set_diff(result, 0);
  }
  for (t = 0; t < NTRAIN && EXIT_SUCCESS == ok; ++t) {
    ok = libxs_predict_push(NULL, result, &series[t], NULL);
  }
  if (EXIT_SUCCESS == ok) ok = libxs_predict_build(result, 0, 2, 0.0);
  if (EXIT_SUCCESS != ok) {
    libxs_predict_destroy(result);
    result = NULL;
  }
  return result;
}


/* mean absolute error over the held-out steps of the model, and of the forecast of no change */
static double error(const libxs_predict_t* model, const double series[], double* still)
{
  double sum = 0, sum_still = 0;
  int t, n = 0;
  for (t = NTRAIN; t + HORIZON <= NSTEP; ++t) {
    double outputs[HORIZON];
    int j;
    libxs_predict_eval(NULL, model, series + t - WINDOW, outputs, NULL, 1);
    for (j = 0; j < HORIZON; ++j) {
      sum += fabs(outputs[j] - series[t + j]);
      sum_still += fabs(series[t - 1] - series[t + j]);
      ++n;
    }
  }
  if (NULL != still) *still = sum_still / n;
  return sum / n;
}


/* the forecasts of a model and of the same model saved and loaded agree */
static int same_loaded(const libxs_predict_t* model, const double series[])
{
  size_t size = 0;
  int result = libxs_predict_save(model, NULL, &size);
  void* const buffer = (EXIT_SUCCESS == result) ? malloc(size) : NULL;
  libxs_predict_t* loaded = NULL;
  if (NULL != buffer && EXIT_SUCCESS == libxs_predict_save(model, buffer, &size)) {
    loaded = libxs_predict_load(buffer, size);
  }
  result = (NULL != loaded) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    int t;
    for (t = NTRAIN; t + HORIZON <= NSTEP && EXIT_SUCCESS == result; ++t) {
      double a[HORIZON], b[HORIZON];
      int j;
      libxs_predict_eval(NULL, model, series + t - WINDOW, a, NULL, 1);
      libxs_predict_eval(NULL, loaded, series + t - WINDOW, b, NULL, 1);
      for (j = 0; j < HORIZON; ++j) if (a[j] != b[j]) result = EXIT_FAILURE;
    }
  }
  libxs_predict_destroy(loaded);
  free(buffer);
  return result;
}


/**
 * A series forecast is drawn toward the last value as far as the held-back
 * folds of the build say it should be. On a walk the forecast of no change is
 * the one to beat and the model may not do worse than it, by more than the
 * folds can tell apart from the held-out steps; on a series its window does
 * predict, the model keeps its own forecast and stays well ahead of it. The
 * weight is part of the model, so a loaded one forecasts the same.
 */
int main(void)
{
  double* const walk = (double*)malloc(NSTEP * sizeof(double));
  double* const wave = (double*)malloc(NSTEP * sizeof(double));
  libxs_predict_t *mwalk = NULL, *mwave = NULL;
  int result = (NULL != walk && NULL != wave) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    int t;
    for (t = 0; t < NSTEP; ++t) {
      walk[t] = value(t, 1);
      wave[t] = value(t, 0);
    }
    mwalk = build_model(walk, 1);
    mwave = build_model(wave, 0);
    if (NULL == mwalk || NULL == mwave) {
      fprintf(stderr, "a model failed to build\n");
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) {
    double still = 0;
    const double err = error(mwalk, walk, &still);
    if (err > 1.02 * still) {
      fprintf(stderr, "walk: error %f, no change %f\n", err, still);
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) {
    double still = 0;
    const double err = error(mwave, wave, &still);
    if (2.0 * err > still) {
      fprintf(stderr, "period: error %f, no change %f\n", err, still);
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result && (EXIT_SUCCESS != same_loaded(mwalk, walk)
    || EXIT_SUCCESS != same_loaded(mwave, wave)))
  {
    fprintf(stderr, "a loaded model forecasts differently\n");
    result = EXIT_FAILURE;
  }
  libxs_predict_destroy(mwave);
  libxs_predict_destroy(mwalk);
  free(wave);
  free(walk);
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
