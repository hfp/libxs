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

#define NENTRY 1200
#define NTEST 400
#define NFEAT 5
#define NCLASS 3


/** Uniform in [0,1) and the same on every platform. */
static double draw(unsigned int* state)
{
  *state = (*state * 1103515245u + 12345u) & 0x7FFFFFFFu;
  return (double)(*state >> 8) / (double)(1u << 23);
}


/**
 * A smooth function of the inputs, which the steps of an averaged forest follow
 * less closely than trees grown on what is still wrong. As classes it is cut into
 * three, and every eighth label is drawn at random.
 */
static void fill(unsigned int* state, double inputs[], double* out, int classes)
{
  double y;
  int i;
  for (i = 0; i < NFEAT; ++i) inputs[i] = draw(state);
  y = 10 * sin(3.14159265358979 * inputs[0] * inputs[1])
    + 20 * (inputs[2] - 0.5) * (inputs[2] - 0.5) + 10 * inputs[3] + 5 * inputs[4];
  if (0 != classes) {
    const double u = draw(state), v = draw(state);
    y = (u < 0.125) ? floor(v * NCLASS) : ((y < 12) ? 0 : ((y < 17) ? 1 : 2));
  }
  *out = y;
}


static libxs_predict_t* build(int classes, int ntrees)
{
  libxs_predict_t* model = libxs_predict_create(NFEAT, 1);
  unsigned int state = 1;
  int result = (NULL != model) ? EXIT_SUCCESS : EXIT_FAILURE, i;
  if (EXIT_SUCCESS == result) {
    libxs_predict_set_decompose(model, LIBXS_PREDICT_RF);
    if (0 < ntrees) libxs_predict_set_forest(model, ntrees, 0);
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


/** Probability of class c, or -1 if the classes do not share all there is. */
static double share(const libxs_predict_t* model, const double inputs[], int c)
{
  double values[NCLASS] = { 0 }, probs[NCLASS] = { 0 }, sum = 0, result = 0;
  const int n = libxs_predict_prob_observe(NULL, model, NULL, inputs, 0, NULL,
    values, probs, NCLASS, NULL, NULL, NCLASS, 0);
  int i;
  for (i = 0; i < LIBXS_MIN(n, NCLASS); ++i) {
    if (c == (int)values[i]) result = probs[i];
    sum += probs[i];
  }
  return (1E-9 > LIBXS_FABS(sum - 1)) ? result : -1;
}


/** Error of rows the model has not seen: squared, or the log-loss of classes. */
static double loss(const libxs_predict_t* model, int classes)
{
  unsigned int state = 4711;
  double result = 0;
  int i;
  for (i = 0; i < NTEST; ++i) {
    double inputs[NFEAT], out, value = 0;
    fill(&state, inputs, &out, classes);
    if (0 != classes) {
      value = share(model, inputs, (int)out);
      result -= log(LIBXS_MAX(value, 1E-15));
    }
    else {
      libxs_predict_eval(NULL, model, inputs, &value, NULL, 0);
      result += (value - out) * (value - out);
    }
  }
  return result / NTEST;
}


/** Boosted trees answer unless the caller names the size of the forest. */
static int check_accuracy(const libxs_predict_t* model, int classes)
{
  libxs_predict_t* const forest = build(classes, 64);
  int result = EXIT_FAILURE;
  if (NULL != forest) {
    const double a = loss(model, classes), b = loss(forest, classes);
    if (a < ((0 != classes) ? 1.0 : 0.8) * b) result = EXIT_SUCCESS;
    else {
      fprintf(stderr, "boosted trees lose %g, the forest %g (classes=%i)\n",
        a, b, classes);
    }
  }
  libxs_predict_destroy(forest);
  return result;
}


/** No two rows of the corpus share their inputs: a stored quantity comes back. */
static int check_stored(const libxs_predict_t* model)
{
  unsigned int state = 1;
  int result = EXIT_SUCCESS, i;
  for (i = 0; i < NENTRY && EXIT_SUCCESS == result; ++i) {
    double inputs[NFEAT], out, value = 0;
    fill(&state, inputs, &out, 0);
    libxs_predict_eval(NULL, model, inputs, &value, NULL, 0);
    if (1E-9 * LIBXS_MAX(1, LIBXS_FABS(out)) < LIBXS_FABS(value - out)) {
      fprintf(stderr, "stored entry %i answers %g rather than %g\n", i, value, out);
      result = EXIT_FAILURE;
    }
  }
  return result;
}


/** A loaded model and a batch answer as the model that was built. */
static int check_loaded(const libxs_predict_t* model, int classes)
{
  static double batch[NTEST * NFEAT], answer[NTEST];
  libxs_predict_t* loaded = NULL;
  void *buffer = NULL, *again = NULL;
  size_t size = 0, resize = 0;
  int result = libxs_predict_save(model, NULL, &size);
  if (EXIT_SUCCESS == result) {
    buffer = malloc(size);
    again = malloc(size);
    result = (NULL != buffer && NULL != again)
      ? libxs_predict_save(model, buffer, &size) : EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    loaded = libxs_predict_load(buffer, size);
    if (NULL == loaded) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) result = libxs_predict_save(loaded, NULL, &resize);
  if (EXIT_SUCCESS == result && size == resize) {
    result = libxs_predict_save(loaded, again, &resize);
  }
  if (EXIT_SUCCESS != result || size != resize || 0 != memcmp(buffer, again, size)) {
    fprintf(stderr, "the model does not save as it was loaded (classes=%i)\n", classes);
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    unsigned int state = 1; /* stored rows first, then new ones */
    int i;
    for (i = 0; i < NTEST; ++i) {
      double out;
      if (NTEST / 2 == i) state = 4711;
      fill(&state, batch + i * NFEAT, &out, classes);
    }
    libxs_predict_eval_batch(loaded, batch, answer, NTEST, 0);
    for (i = 0; i < NTEST && EXIT_SUCCESS == result; ++i) {
      const double *const inputs = batch + i * NFEAT;
      double a = 0, b = 0, p = 0, q = 0;
      libxs_predict_eval(NULL, model, inputs, &a, NULL, 0);
      libxs_predict_eval(NULL, loaded, inputs, &b, NULL, 0);
      if (0 != classes) {
        p = share(model, inputs, i % NCLASS);
        q = share(loaded, inputs, i % NCLASS);
      }
      if (a != b || p != q || 0 > p || a != answer[i]) {
        fprintf(stderr, "row %i: built %g (%g), loaded %g (%g), batch %g\n",
          i, a, p, b, q, answer[i]);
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
  int result = EXIT_SUCCESS, i;
  for (i = 0; i < 4 && EXIT_SUCCESS == result; ++i) {
    const int classes = i & 1, named = i & 2; /* a named size has no boosted trees */
    libxs_predict_t* const model = build(classes, (0 != named) ? 16 : 0);
    if (NULL == model) result = EXIT_FAILURE;
    if (0 == named) {
      if (EXIT_SUCCESS == result) result = check_accuracy(model, classes);
      if (EXIT_SUCCESS == result && 0 == classes) result = check_stored(model);
    }
    if (EXIT_SUCCESS == result) result = check_loaded(model, classes);
    libxs_predict_destroy(model);
  }
  return result;
}
