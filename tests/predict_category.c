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

#define NENTRY 1500
#define NTEST 400
#define NFEAT 5
#define NNAME 60


/** Uniform in [0,1) and the same on every platform. */
static double draw(unsigned int* state)
{
  *state = (*state * 1103515245u + 12345u) & 0x7FFFFFFFu;
  return (double)(*state >> 8) / (double)(1u << 23);
}


/** How common a name is, without regard to its neighbours. */
static double common(int name)
{
  unsigned int state = 77u + 7919u * (unsigned int)name;
  draw(&state);
  draw(&state);
  return (draw(&state) < 0.5) ? 0.1 : 1.0;
}


/**
 * Inputs 0 and 1 are categories: seven codes with an effect each, and sixty names
 * whose effect is how common they are. The others are not, although two of them are
 * whole numbers: five steps of equal effect, and a number up to two hundred.
 */
static void fill(unsigned int* state, double inputs[], double* out, int classes)
{
  static const double effect[] = { 0, 6, 1, 7, -2, 5, -1 };
  double y;
  int name;
  do name = (int)(NNAME * draw(state)); while (draw(state) >= common(name));
  inputs[0] = floor(7 * draw(state));
  inputs[1] = name;
  inputs[2] = draw(state);
  inputs[3] = floor(5 * draw(state));
  inputs[4] = floor(200 * draw(state));
  y = effect[(int)inputs[0]] + 6 * common(name) + 3 * inputs[2] + inputs[3]
    + 0.01 * inputs[4] + 2 * draw(state);
  *out = (0 != classes) ? ((y < 12) ? 0 : 1) : y;
}


/** request: negative by signal, 0 no categories, positive those of fill by name. */
static libxs_predict_t* build(int classes, int request)
{
  libxs_predict_t* model = libxs_predict_create(NFEAT, 1);
  unsigned int state = 1;
  int result = (NULL != model) ? EXIT_SUCCESS : EXIT_FAILURE, i;
  if (EXIT_SUCCESS == result) {
    libxs_predict_set_decompose(model, LIBXS_PREDICT_RF);
    if (0 <= request) libxs_predict_set_category(model, -1, 0);
    if (0 < request) {
      libxs_predict_set_category(model, 0, 1);
      libxs_predict_set_category(model, 1, 1);
    }
  }
  for (i = 0; i < NENTRY && EXIT_SUCCESS == result; ++i) {
    double inputs[NFEAT], out;
    fill(&state, inputs, &out, classes);
    result = libxs_predict_push(NULL, model, inputs, &out);
  }
  if (EXIT_SUCCESS == result) result = libxs_predict_build(model, 0, 1, 0.0);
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
  if (EXIT_SUCCESS == libxs_predict_save(model, NULL, size)) result = malloc(*size);
  if (NULL != result && EXIT_SUCCESS != libxs_predict_save(model, result, size)) {
    free(result);
    result = NULL;
  }
  return result;
}


/** The signal finds the two categories and nothing else: the models are the same. */
static int check_found(const libxs_predict_t* model, int classes)
{
  libxs_predict_t* const named = build(classes, 1);
  size_t size = 0, size_named = 0;
  void* const a = save(model, &size);
  void* const b = (NULL != named) ? save(named, &size_named) : NULL;
  int result = EXIT_SUCCESS;
  if (NULL == a || NULL == b || size != size_named || 0 != memcmp(a, b, size)) {
    fprintf(stderr, "found categories are not the named ones (classes=%i)\n", classes);
    result = EXIT_FAILURE;
  }
  libxs_predict_destroy(named);
  free(a);
  free(b);
  return result;
}


/** Mean squared error of rows the model has not seen. */
static double loss(const libxs_predict_t* model)
{
  unsigned int state = 4711;
  double result = 0;
  int i;
  for (i = 0; i < NTEST; ++i) {
    double inputs[NFEAT], out, value = 0;
    fill(&state, inputs, &out, 0);
    libxs_predict_eval(NULL, model, inputs, &value, NULL, 0);
    result += (value - out) * (value - out);
  }
  return result / NTEST;
}


/** Knowing the categories is worth something. */
static int check_accuracy(const libxs_predict_t* model)
{
  libxs_predict_t* const plain = build(0, 0);
  int result = EXIT_FAILURE;
  if (NULL != plain) {
    const double a = loss(model), b = loss(plain);
    if (a < 0.95 * b) result = EXIT_SUCCESS;
    else fprintf(stderr, "with categories %g, without %g\n", a, b);
  }
  libxs_predict_destroy(plain);
  return result;
}


/** A loaded model and a batch answer as the built one, also to names never seen. */
static int check_loaded(const libxs_predict_t* model, int classes)
{
  static double batch[NTEST * NFEAT], answer[NTEST];
  size_t size = 0, resize = 0;
  void *const buffer = save(model, &size), *again = NULL;
  libxs_predict_t* const loaded = (NULL != buffer)
    ? libxs_predict_load(buffer, size) : NULL;
  int result = EXIT_SUCCESS, i;
  if (NULL != loaded) again = save(loaded, &resize);
  if (NULL == again || size != resize || 0 != memcmp(buffer, again, size)) {
    fprintf(stderr, "the model does not save as it was loaded (classes=%i)\n", classes);
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    unsigned int state = 1; /* stored rows first, then new ones */
    for (i = 0; i < NTEST; ++i) {
      double *const inputs = batch + i * NFEAT, out;
      if (NTEST / 2 == i) state = 4711;
      fill(&state, inputs, &out, classes);
      if (NTEST / 2 < i && 0 == i % 5) inputs[i % 2] += 1000;
    }
    libxs_predict_eval_batch(loaded, batch, answer, NTEST, 0);
    for (i = 0; i < NTEST && EXIT_SUCCESS == result; ++i) {
      double a = 0, b = 0;
      libxs_predict_eval(NULL, model, batch + i * NFEAT, &a, NULL, 0);
      libxs_predict_eval(NULL, loaded, batch + i * NFEAT, &b, NULL, 0);
      if (a != b || a != answer[i] || 100 < LIBXS_FABS(a)) {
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


int main(void)
{
  int result = EXIT_SUCCESS, classes;
  for (classes = 0; classes < 2 && EXIT_SUCCESS == result; ++classes) {
    libxs_predict_t* const model = build(classes, -1);
    if (NULL == model) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) result = check_found(model, classes);
    if (EXIT_SUCCESS == result && 0 == classes) result = check_accuracy(model);
    if (EXIT_SUCCESS == result) result = check_loaded(model, classes);
    libxs_predict_destroy(model);
  }
  return result;
}
