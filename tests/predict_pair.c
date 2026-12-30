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

#define NENTRY 2000
#define NTEST 500
#define NFEAT 6
/** Errors allowed: a tenth of what cuts along either input leave, and few wrong classes. */
#define LIMIT_VALUE 0.5
#define LIMIT_CLASS 0.05


/** Uniform in [0,1) and the same on every platform. */
static double draw(unsigned int* state)
{
  *state = (*state * 1103515245u + 12345u) & 0x7FFFFFFFu;
  return (double)(*state >> 8) / (double)(1u << 23);
}


/**
 * What is owed against what is owned: the output steps where the difference of the
 * first two inputs changes its sign, which cuts along either input only follow with
 * a staircase. A tenth of the second input is absent. The noise of the output has a
 * variance of 1/12.
 */
static void fill(unsigned int* state, double inputs[], double* out, int classes)
{
  const double scale = 100 * draw(state);
  double y;
  int i;
  for (i = 0; i < NFEAT; ++i) inputs[i] = draw(state);
  inputs[0] = scale + 4 * inputs[0];
  inputs[1] = scale + 4 * inputs[1];
  y = ((inputs[0] > inputs[1]) ? 5 : 0) + inputs[2] + draw(state);
  if (0.1 > draw(state)) {
    const double inf = HUGE_VAL;
    inputs[1] = inf - inf;
  }
  *out = (0 != classes) ? ((y < 3.5) ? 0 : 1) : y;
}


static libxs_predict_t* build(int classes, int ntasks)
{
  libxs_predict_t* model = libxs_predict_create(NFEAT, 1);
  unsigned int state = 1;
  int result = (NULL != model) ? EXIT_SUCCESS : EXIT_FAILURE, i;
  if (EXIT_SUCCESS == result) libxs_predict_set_decompose(model, LIBXS_PREDICT_RF);
  for (i = 0; i < NENTRY && EXIT_SUCCESS == result; ++i) {
    double inputs[NFEAT], out;
    fill(&state, inputs, &out, classes);
    result = libxs_predict_push(NULL, model, inputs, &out);
  }
  if (EXIT_SUCCESS == result) {
#if defined(_OPENMP)
#   pragma omp parallel num_threads(ntasks) reduction(|:result)
    result |= libxs_predict_build_task(model, 0, 1, 0.0,
      omp_get_thread_num(), omp_get_num_threads());
#else
    LIBXS_UNUSED(ntasks);
    result = libxs_predict_build(model, 0, 1, 0.0);
#endif
  }
  if (EXIT_SUCCESS != result) {
    fprintf(stderr, "the model did not build (classes=%i)\n", classes);
    libxs_predict_destroy(model);
    model = NULL;
  }
  return model;
}


/** Saves a model into a buffer the caller releases. */
static void* save(const libxs_predict_t* model, size_t* size)
{
  void* result = NULL;
  *size = 0;
  if (NULL != model && EXIT_SUCCESS == libxs_predict_save(model, NULL, size)) {
    result = malloc(*size);
  }
  if (NULL != result && EXIT_SUCCESS != libxs_predict_save(model, result, size)) {
    free(result);
    result = NULL;
  }
  return result;
}


/** Errors of rows the model has not seen: a mean square, or a share of wrong classes. */
static int check_accuracy(const libxs_predict_t* model, int classes)
{
  const double limit = (0 != classes) ? LIMIT_CLASS : LIMIT_VALUE;
  unsigned int state = 4711;
  double loss = 0;
  int result = EXIT_SUCCESS, n = 0, i;
  for (i = 0; i < NTEST; ++i) {
    double inputs[NFEAT], out, value = 0;
    fill(&state, inputs, &out, classes);
    if (LIBXS_NOTNAN(inputs[1])) {
      libxs_predict_eval(NULL, model, inputs, &value, NULL, 0);
      loss += (value - out) * (value - out);
      ++n;
    }
  }
  if (limit < loss / n) {
    fprintf(stderr, "error %g exceeds %g (classes=%i)\n", loss / n, limit, classes);
    result = EXIT_FAILURE;
  }
  return result;
}


/** A loaded model and a batch answer as the built one, also with an absent input. */
static int check_loaded(const libxs_predict_t* model, int classes)
{
  static double batch[NTEST * NFEAT], answer[NTEST];
  size_t size = 0, resize = 0;
  void *const buffer = save(model, &size);
  libxs_predict_t* const loaded = (NULL != buffer) ? libxs_predict_load(buffer, size) : NULL;
  void* const again = save(loaded, &resize);
  int result = EXIT_SUCCESS, i;
  if (NULL == again || size != resize || 0 != memcmp(buffer, again, size)) {
    fprintf(stderr, "the model does not save as it was loaded (classes=%i)\n", classes);
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    unsigned int state = 1; /* stored rows first, then new ones */
    for (i = 0; i < NTEST; ++i) {
      double out;
      if (NTEST / 2 == i) state = 4711;
      fill(&state, batch + i * NFEAT, &out, classes);
    }
    libxs_predict_eval_batch(loaded, batch, answer, NTEST, 0);
    for (i = 0; i < NTEST && EXIT_SUCCESS == result; ++i) {
      double a = 0, b = 0;
      libxs_predict_eval(NULL, model, batch + i * NFEAT, &a, NULL, 0);
      libxs_predict_eval(NULL, loaded, batch + i * NFEAT, &b, NULL, 0);
      if (a != b || a != answer[i]) {
        fprintf(stderr, "row %i: built %g, loaded %g, batch %g\n", i, a, b, answer[i]);
        result = EXIT_FAILURE;
      }
    }
  }
  libxs_predict_destroy(loaded);
  free(again);
  free(buffer);
  return result;
}


/** The model does not depend on the number of tasks that built it. */
static int check_tasks(const libxs_predict_t* model, int classes)
{
  libxs_predict_t* const other = build(classes, 3);
  size_t size = 0, resize = 0;
  void *const a = save(model, &size), *const b = save(other, &resize);
  int result = EXIT_SUCCESS;
  if (NULL == a || NULL == b || size != resize || 0 != memcmp(a, b, size)) {
    fprintf(stderr, "three tasks build another model than one (classes=%i)\n", classes);
    result = EXIT_FAILURE;
  }
  libxs_predict_destroy(other);
  free(a);
  free(b);
  return result;
}


int main(void)
{
  int result = EXIT_SUCCESS, classes;
  for (classes = 0; classes < 2 && EXIT_SUCCESS == result; ++classes) {
    libxs_predict_t* const model = build(classes, 1);
    if (NULL == model) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) result = check_accuracy(model, classes);
    if (EXIT_SUCCESS == result) result = check_loaded(model, classes);
    if (EXIT_SUCCESS == result) result = check_tasks(model, classes);
    libxs_predict_destroy(model);
  }
  return result;
}
