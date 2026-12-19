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

#define NSTEP 1500
#define NTRAIN 1200
#define WINDOW 8
#define HORIZON 2
#define LAG 2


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


static libxs_predict_t* build_model(int decompose)
{
  libxs_predict_t* result = libxs_predict_create(2 * WINDOW, HORIZON);
  int t, ok = (NULL != result) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == ok) {
    libxs_predict_set_mode(result, LIBXS_PREDICT_TEMPORAL);
    libxs_predict_set_series(result, 2, WINDOW);
    libxs_predict_set_target(result, 0);
    libxs_predict_set_decompose(result, decompose);
  }
  for (t = 0; t < NTRAIN && EXIT_SUCCESS == ok; ++t) {
    double values[2];
    step(t, values);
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
 * The trial that chooses the mode scores each candidate on windows it assembles
 * itself, which have to be laid out as the build lays them out: one series after
 * the other. Laid out step by step instead, every candidate reads noise, and the
 * trial picks by accident rather than by the lead the right mode has.
 */
int main(void)
{
  libxs_predict_t* const chosen = build_model(LIBXS_PREDICT_AUTO_DECOMPOSE);
  libxs_predict_t* const raw = build_model(LIBXS_PREDICT_RAW);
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
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
