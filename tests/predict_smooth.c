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

#define NENTRY 400
#define NTEST 500
#define NFEAT 6
#define NCLASS 3
/** Errors allowed. Trees and lines alone miss by more, as no input tells by itself. */
#define LIMIT_VALUE 1.0
#define LIMIT_CLASS 0.23
#define LIMIT_THREE 0.64


/** Uniform in [0,1) and the same on every platform. */
static double draw(unsigned int* state)
{
  *state = (*state * 1103515245u + 12345u) & 0x7FFFFFFFu;
  return (double)(*state >> 8) / (double)(1u << 23);
}


/**
 * The output sums products of two inputs, hence no input tells about it alone. One
 * input is of another size than the others, one is a code of three levels which has
 * no order, and a tenth of another is absent, which tells about the output as well.
 */
static void fill(unsigned int* state, double inputs[], double* out, int classes)
{
  static const double level[] = { 1, -2, 1 };
  double y = 0;
  int i;
  for (i = 0; i < NFEAT; ++i) inputs[i] = 2 * draw(state) - 1;
  for (i = 0; i < 4; ++i) y += ((0 != (i & 1)) ? 5 : -5) * inputs[i] * inputs[i+1];
  i = (int)(1.5 * (inputs[NFEAT-1] + 1));
  y += level[i];
  inputs[NFEAT-1] = i;
  inputs[3] = 1E6 * inputs[3] - 1E9;
  if (0.1 > draw(state)) {
    const double inf = HUGE_VAL;
    inputs[4] = inf - inf;
    y += 1;
  }
  *out = (0 == classes) ? (1000 + y)
    : ((2 == classes) ? ((0 < y) ? 1 : 0) : ((-1.5 > y) ? 0 : ((1.5 > y) ? 1 : 2)));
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


/** A model's answer: the quantity, or the probability of each class. */
static int answer(const libxs_predict_t* model, const double inputs[], double out[NCLASS],
  int classes)
{
  int result = EXIT_SUCCESS;
  if (0 == classes) libxs_predict_eval(NULL, model, inputs, out, NULL, 0);
  else {
    double label[NCLASS];
    if (classes != libxs_predict_prob_observe(NULL, model, NULL, inputs, 0, NULL,
      label, out, NCLASS, NULL, NULL, classes, 0))
    {
      fprintf(stderr, "no distribution (classes=%i)\n", classes);
      result = EXIT_FAILURE;
    }
  }
  return result;
}


/** Errors of rows the model has not seen: a mean square, or a class's log-loss. */
static int check_accuracy(const libxs_predict_t* model, int classes)
{
  const double limit = (0 == classes) ? LIMIT_VALUE
    : ((2 == classes) ? LIMIT_CLASS : LIMIT_THREE);
  unsigned int state = 4711;
  double loss = 0;
  int result = EXIT_SUCCESS, i;
  for (i = 0; i < NTEST && EXIT_SUCCESS == result; ++i) {
    double inputs[NFEAT], value[NCLASS], out;
    fill(&state, inputs, &out, classes);
    result = answer(model, inputs, value, classes);
    if (EXIT_SUCCESS != result) loss = NTEST * limit;
    else if (0 == classes) loss += (value[0] - out) * (value[0] - out);
    else loss -= log(LIBXS_MAX(value[(int)out], 1E-15));
  }
  if (EXIT_SUCCESS == result && NTEST * limit < loss) {
    fprintf(stderr, "error %g exceeds %g (classes=%i)\n", loss / NTEST, limit, classes);
    result = EXIT_FAILURE;
  }
  return result;
}


/** A loaded model and a batch answer as the built one, also with an absent input. */
static int check_loaded(const libxs_predict_t* model, int classes)
{
  static double batch[NTEST * NFEAT], single[NTEST];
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
    libxs_predict_eval_batch(loaded, batch, single, NTEST, 0);
    for (i = 0; i < NTEST && EXIT_SUCCESS == result; ++i) {
      const double* const inputs = batch + i * NFEAT;
      double a[NCLASS] = { 0 }, b[NCLASS] = { 0 }, c = 0;
      libxs_predict_eval(NULL, model, inputs, &c, NULL, 0);
      if (EXIT_SUCCESS != answer(model, inputs, a, classes)
        || EXIT_SUCCESS != answer(loaded, inputs, b, classes)
        || 0 != memcmp(a, b, sizeof(a)) || c != single[i])
      {
        fprintf(stderr, "row %i: built %g, loaded %g, batch %g instead of %g\n",
          i, a[0], b[0], single[i], c);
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
  for (classes = 0; classes <= 3 && EXIT_SUCCESS == result; classes += (0 == classes) ? 2 : 1) {
    libxs_predict_t* const model = build(classes, 1);
    if (NULL == model) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) result = check_accuracy(model, classes);
    if (EXIT_SUCCESS == result) result = check_loaded(model, classes);
    if (EXIT_SUCCESS == result) result = check_tasks(model, classes);
    libxs_predict_destroy(model);
  }
  return result;
}
