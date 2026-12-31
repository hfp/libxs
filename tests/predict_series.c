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

#define NSTEP 1500
#define NTRAIN 1200
#define WINDOW 8
#define HORIZON 2
#define LAG 2
#define SPAN 16
#define NLONG 300


/* deterministic noise in [-1, 1] */
static double noise(int t, unsigned int seed)
{
  const unsigned int s = (unsigned int)(t * 2654435761u + seed) * 1103515245u + 12345u;
  return (double)((s >> 8) & 0xffff) / 32768.0 - 1.0;
}


/**
 * Two series: the second is noise, and the first is the sign of the second LAG
 * steps earlier. A mode that finds the one input deciding the answer beats a
 * neighbour search over every input, which sees mostly noise.
 */
static void step(int t, double values[2])
{
  values[1] = noise(t, 0);
  values[0] = ((0 < noise(t - LAG, 0)) ? 1.0 : -1.0) + 0.05 * noise(t, 7);
}


/* A cycle and a faster one, forecast further ahead than the mode trial has steps. */
static void step_long(int t, double values[2])
{
  values[0] = sin(0.05 * t) + 0.4 * sin(0.31 * t) + 0.05 * noise(t, 7);
  values[1] = noise(t, 0);
}


static libxs_predict_t* build_model(int decompose, int horizon)
{
  libxs_predict_t* result = libxs_predict_create(2 * WINDOW, horizon);
  const int ntrain = (HORIZON < horizon) ? NLONG : NTRAIN;
  int t, ok = (NULL != result) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == ok) {
    libxs_predict_set_mode(result, LIBXS_PREDICT_TEMPORAL);
    libxs_predict_set_series(result, 2, WINDOW);
    libxs_predict_set_target(result, 0);
    libxs_predict_set_decompose(result, decompose);
  }
  for (t = 0; t < ntrain && EXIT_SUCCESS == ok; ++t) {
    double values[2];
    if (HORIZON < horizon) step_long(t, values);
    else step(t, values);
    ok = libxs_predict_push(NULL, result, values, NULL);
  }
  if (EXIT_SUCCESS == ok) ok = libxs_predict_build(result, 0, 2, 0.0);
  if (EXIT_SUCCESS != ok) {
    libxs_predict_destroy(result);
    result = NULL;
  }
  return result;
}


/* mean absolute error over the held-out steps; a query holds a window per series */
static double error(const libxs_predict_t* model)
{
  double sum = 0;
  int t, n = 0;
  for (t = NTRAIN; t + HORIZON <= NSTEP; ++t) {
    double inputs[2 * WINDOW], outputs[HORIZON], values[2];
    int i, j;
    for (i = 0; i < WINDOW; ++i) {
      step(t - WINDOW + i, values);
      inputs[i] = values[0];
      inputs[WINDOW + i] = values[1];
    }
    libxs_predict_eval(NULL, model, inputs, outputs, NULL, 1);
    for (j = 0; j < HORIZON; ++j) {
      step(t + j, values);
      sum += (outputs[j] < values[0]) ? (values[0] - outputs[j]) : (outputs[j] - values[0]);
      ++n;
    }
  }
  return sum / n;
}


/**
 * A long forecast is judged by some of its steps, which leaves the model it
 * chooses as it is: every step is forecast, and as if the mode had been named.
 */
static int check_long(void)
{
  libxs_predict_t* const chosen = build_model(LIBXS_PREDICT_AUTO_DECOMPOSE, SPAN);
  libxs_predict_t* named = NULL;
  int result = (NULL != chosen) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    libxs_predict_query_t q;
    libxs_predict_query(chosen, &q);
    named = build_model(q.decompose, SPAN);
    if (NULL == named) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    double sum = 0, still = 0;
    int t, i, j;
    for (t = NLONG; t + SPAN <= 2 * NLONG; ++t) {
      double inputs[2 * WINDOW], a[SPAN], b[SPAN], values[2];
      for (i = 0; i < WINDOW; ++i) {
        step_long(t - WINDOW + i, values);
        inputs[i] = values[0];
        inputs[WINDOW + i] = values[1];
      }
      libxs_predict_eval(NULL, chosen, inputs, a, NULL, 1);
      libxs_predict_eval(NULL, named, inputs, b, NULL, 1);
      for (j = 0; j < SPAN; ++j) {
        step_long(t + j, values);
        sum += fabs(a[j] - values[0]);
        still += fabs(inputs[WINDOW - 1] - values[0]);
        if (a[j] != b[j]) result = EXIT_FAILURE;
      }
    }
    if (EXIT_SUCCESS != result) {
      fprintf(stderr, "a chosen mode forecasts unlike the named one\n");
    }
    if (0.9 * still <= sum) {
      fprintf(stderr, "error over %i steps: %f, the last value %f\n", SPAN, sum, still);
      result = EXIT_FAILURE;
    }
  }
  libxs_predict_destroy(named);
  libxs_predict_destroy(chosen);
  return result;
}


/**
 * The trial that chooses the mode scores each candidate on windows it assembles
 * itself, which have to be laid out as the build lays them out: one series after
 * the other. Laid out step by step instead, every candidate reads noise, and the
 * trial picks by accident rather than by the lead the right mode has.
 */
int main(void)
{
  libxs_predict_t* const chosen = build_model(LIBXS_PREDICT_AUTO_DECOMPOSE, HORIZON);
  libxs_predict_t* const raw = build_model(LIBXS_PREDICT_RAW, HORIZON);
  int result = EXIT_SUCCESS;
  if (NULL == chosen || NULL == raw) {
    fprintf(stderr, "a model failed to build\n");
    result = EXIT_FAILURE;
  }
  else {
    libxs_predict_query_t q;
    libxs_predict_query(chosen, &q);
    if (2 * error(chosen) >= error(raw)) {
      fprintf(stderr, "the trial chose mode %i: error %f, neighbours over all inputs %f\n",
        q.decompose, error(chosen), error(raw));
      result = EXIT_FAILURE;
    }
  }
  libxs_predict_destroy(raw);
  libxs_predict_destroy(chosen);
  if (EXIT_SUCCESS == result) result = check_long();
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
