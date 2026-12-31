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
#if defined(_OPENMP)
# include <omp.h>
#endif

#define NSTEP 1600
#define NTRAIN 1200
#define WINDOW 32
#define HORIZON 4
#define NCASE 6


/* noise in [-1, 1), the same on every platform */
static double noise(unsigned int* state)
{
  *state = (*state * 1103515245u + 12345u) & 0x7FFFFFFFu;
  return (double)(*state >> 8) / (double)(1u << 22) - 1;
}


/**
 * Cycles that never coincide the same way twice, and noise. Neighbours find no
 * window like the one they are asked for, but what follows is linear in it. The
 * second series is of another size and runs three steps ahead of the first.
 */
static double value(int t, int series, unsigned int* state)
{
  const double at = (0 != series) ? (t + 3) : t;
  const double result = 60 + 9 * sin(at * 0.1684) + 7 * sin(at * 0.5371) + 5 * sin(at * 0.9113);
  return (0 != series) ? (1E-3 * result) : (result + noise(state));
}


/* 0: as is, 1: two series, 2: logarithm, 3: differenced, 4: an ensemble, 5: any mode */
static libxs_predict_t* build(const double series[], int kind, int ntasks, int lines)
{
  const int s = (1 == kind) ? 2 : 1;
  libxs_predict_t* result = libxs_predict_create(s * WINDOW, HORIZON);
  int t, ok = (NULL != result) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == ok) {
    libxs_predict_set_mode(result, LIBXS_PREDICT_TEMPORAL);
    libxs_predict_set_series(result, s, WINDOW);
    libxs_predict_set_decompose(result, (5 == kind)
      ? LIBXS_PREDICT_AUTO_DECOMPOSE : LIBXS_PREDICT_RAW);
    libxs_predict_set_diff(result, (3 == kind) ? 1 : -1);
    if (2 == kind) libxs_predict_set_transform(result, -1, LIBXS_PREDICT_LOG);
    if (4 == kind) libxs_predict_set_series_ensemble(result, 3);
    libxs_predict_set_series_lines(result, lines);
  }
  for (t = 0; t < NTRAIN && EXIT_SUCCESS == ok; ++t) {
    ok = libxs_predict_push(NULL, result, series + 2 * t, NULL);
  }
  if (EXIT_SUCCESS == ok) {
    if (1 >= ntasks) ok = libxs_predict_build(result, 0, 2, 0.0);
    else {
#if defined(_OPENMP)
#     pragma omp parallel num_threads(ntasks)
      { const int r = libxs_predict_build_task(result, 0, 2, 0.0,
          omp_get_thread_num(), omp_get_num_threads());
        if (EXIT_SUCCESS != r) {
#         pragma omp critical
          ok = r;
        }
      }
#else
      ok = libxs_predict_build(result, 0, 2, 0.0);
#endif
    }
  }
  if (EXIT_SUCCESS != ok) {
    libxs_predict_destroy(result);
    result = NULL;
  }
  return result;
}


static libxs_predict_t* reload(const libxs_predict_t* model)
{
  size_t size = 0;
  libxs_predict_t* result = NULL;
  void* const buffer = (EXIT_SUCCESS == libxs_predict_save(model, NULL, &size))
    ? malloc(size) : NULL;
  if (NULL != buffer && EXIT_SUCCESS == libxs_predict_save(model, buffer, &size)) {
    result = libxs_predict_load(buffer, size);
    /* a file cut short is no model */
    if (NULL != result) {
      libxs_predict_t* const part = libxs_predict_load(buffer, size - 8);
      if (NULL != part) {
        libxs_predict_destroy(part);
        libxs_predict_destroy(result);
        result = NULL;
      }
    }
  }
  free(buffer);
  return result;
}


/* mean absolute error over the steps held out; negative if the loaded model answers otherwise */
static double error(const libxs_predict_t* model, const libxs_predict_t* loaded,
  const double series[], int s)
{
  double result = 0;
  int t, n = 0;
  for (t = NTRAIN; t + HORIZON <= NSTEP && 0 <= result; ++t) {
    double inputs[2 * WINDOW], a[HORIZON], b[HORIZON];
    int i, j;
    for (i = 0; i < WINDOW; ++i) {
      for (j = 0; j < s; ++j) inputs[j * WINDOW + i] = series[2 * (t - WINDOW + i) + j];
    }
    libxs_predict_eval(NULL, model, inputs, a, NULL, 1);
    libxs_predict_eval(NULL, loaded, inputs, b, NULL, 1);
    for (j = 0; j < HORIZON && 0 <= result; ++j) {
      result += LIBXS_FABS(a[j] - series[2 * (t + j)]);
      ++n;
      if (a[j] != b[j]) result = -1;
    }
  }
  return (0 > result) ? result : (result / n);
}


/**
 * What follows a window is linear in it, and a model that recalls the past alone
 * misses it by more than the limits. The lines read more than one series, the
 * transform and the series as given where the model differences it, a loaded model
 * has them, and a team builds them as well. Without noise they forecast alone, and
 * the mode chosen by trial is then not the forest, which would be grown for nothing.
 */
int main(void)
{
  static const double limit[NCASE] = { 1.5, 0.6, 1.5, 1.6, 1.7, 5E-4 };
  double* const series = (double*)malloc(2 * NSTEP * sizeof(double));
  int result = (NULL != series) ? EXIT_SUCCESS : EXIT_FAILURE;
  unsigned int state = 1;
  int kind, ntasks, t;
  for (t = 0; t < NSTEP && EXIT_SUCCESS == result; ++t) {
    series[2 * t] = value(t, 0, &state);
    series[2 * t + 1] = value(t, 1, &state);
  }
  for (kind = 0; kind < NCASE && EXIT_SUCCESS == result; ++kind) {
    for (ntasks = 1; ntasks <= 3 && EXIT_SUCCESS == result; ntasks += 2) {
      const double* const from = series + ((5 == kind) ? 1 : 0);
      libxs_predict_t* const model = build(from, kind, ntasks, 1);
      libxs_predict_t* const loaded = (NULL != model) ? reload(model) : NULL;
      if (NULL != loaded) {
        const double err = error(model, loaded, from, (1 == kind) ? 2 : 1);
        libxs_predict_query_t q;
        libxs_predict_query(model, &q);
        if (LIBXS_PREDICT_RAW != q.decompose) {
          fprintf(stderr, "case %d, %d tasks: mode %d\n", kind, ntasks, q.decompose);
          result = EXIT_FAILURE;
        }
        if (0 > err || limit[kind] < err) {
          fprintf(stderr, "case %d, %d tasks: error %f\n", kind, ntasks, err);
          result = EXIT_FAILURE;
        }
      }
      else {
        fprintf(stderr, "case %d, %d tasks: no model\n", kind, ntasks);
        result = EXIT_FAILURE;
      }
      libxs_predict_destroy(loaded);
      libxs_predict_destroy(model);
    }
  }
  if (EXIT_SUCCESS == result) { /* the limit tells a model with lines from one without */
    libxs_predict_t* const model = build(series, 0, 1, 0);
    if (NULL == model || limit[0] >= error(model, model, series, 1)) {
      fprintf(stderr, "lines although they are off\n");
      result = EXIT_FAILURE;
    }
    libxs_predict_destroy(model);
  }
  free(series);
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
