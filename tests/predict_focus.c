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
#include <string.h>

#define NENTRY 600
#define NINPUT 3
#define NOUTPUT 2
#define NQUERY 300
#define NCLUSTER 8


/**
 * Three inputs on a coarse grid. The first label follows the first input alone,
 * through a map with no order in it, so the nearest entries by all inputs mostly
 * hold other labels while the entries sharing that input hold the right one. The
 * second label follows all three inputs and is why a focus must stay per output.
 */
static void fill(double inputs[], double outputs[], int i)
{
  unsigned int s = (unsigned int)(i * 2654435761u) + 1u;
  int v[NINPUT], j;
  for (j = 0; j < NINPUT; ++j) {
    s = s * 1103515245u + 12345u;
    v[j] = (int)((s >> 8) % 24u);
    inputs[j] = (double)v[j];
  }
  outputs[0] = (double)((v[0] * 7 + 3) % 5);
  outputs[1] = (double)((v[0] + v[1] + v[2]) / 18);
}


static libxs_predict_t* build_model(int focus, int reach)
{
  libxs_predict_t* result = libxs_predict_create(NINPUT, NOUTPUT);
  int i, ok = (NULL != result) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == ok) {
    libxs_predict_set_decompose(result, LIBXS_PREDICT_RAW);
    libxs_predict_set_focus(result, focus);
    libxs_predict_set_reach(result, reach);
  }
  for (i = 0; i < NENTRY && EXIT_SUCCESS == ok; ++i) {
    double inputs[NINPUT], outputs[NOUTPUT];
    fill(inputs, outputs, i);
    ok = libxs_predict_push(NULL, result, inputs, outputs);
  }
  if (EXIT_SUCCESS == ok) ok = libxs_predict_build(result, NCLUSTER, 1, 0.0);
  if (EXIT_SUCCESS != ok) {
    libxs_predict_destroy(result);
    result = NULL;
  }
  return result;
}


/** Off-corpus queries whose label j the model misses, at the given blend. */
static int misses(const libxs_predict_t* model, int j, int nblend)
{
  int i, result = 0;
  for (i = 0; i < NQUERY; ++i) {
    double inputs[NINPUT], outputs[NOUTPUT], predicted[NOUTPUT];
    fill(inputs, outputs, NENTRY + i);
    libxs_predict_eval(NULL, model, inputs, predicted, NULL, nblend);
    if (predicted[j] != outputs[j]) ++result;
  }
  return result;
}


/** Off-corpus queries the two models answer or score differently, in output only or (negative) in any. */
static int differ_at(const libxs_predict_t* a, const libxs_predict_t* b, int only)
{
  int i, j, result = 0;
  for (i = 0; i < NQUERY; ++i) {
    double inputs[NINPUT], outputs[NOUTPUT], pa[NOUTPUT], pb[NOUTPUT];
    double ca[NOUTPUT] = { 0 };
    libxs_predict_info_t info;
    int same = 1;
    fill(inputs, outputs, NENTRY + i);
    memset(&info, 0, sizeof(info));
    libxs_predict_eval(NULL, a, inputs, pa, &info, 1);
    for (j = 0; j < NOUTPUT && NULL != info.confidence; ++j) ca[j] = info.confidence[j];
    memset(&info, 0, sizeof(info));
    libxs_predict_eval(NULL, b, inputs, pb, &info, 1);
    for (j = 0; j < NOUTPUT; ++j) {
      if ((0 > only || j == only)
        && (pa[j] != pb[j] || NULL == info.confidence || ca[j] != info.confidence[j]))
      {
        same = 0;
      }
    }
    if (0 == same) ++result;
  }
  return result;
}


static int differ(const libxs_predict_t* a, const libxs_predict_t* b)
{
  return differ_at(a, b, -1);
}


/** A saved model reloaded, or NULL. */
static libxs_predict_t* reload(const libxs_predict_t* model)
{
  libxs_predict_t* result = NULL;
  size_t size = 0;
  if (EXIT_SUCCESS == libxs_predict_save(model, NULL, &size) && 0 < size) {
    unsigned char* buffer = (unsigned char*)malloc(size);
    if (NULL != buffer) {
      size_t written = size;
      if (EXIT_SUCCESS == libxs_predict_save(model, buffer, &written)) {
        result = libxs_predict_load(buffer, written);
      }
      free(buffer);
    }
  }
  return result;
}


int main(void)
{
  libxs_predict_t* none = build_model(LIBXS_PREDICT_FOCUS_NONE, 0);
  libxs_predict_t* tried = build_model(0, 0);
  int result = (NULL != none && NULL != tried) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    libxs_predict_query_t qn, qt;
    memset(&qn, 0, sizeof(qn));
    memset(&qt, 0, sizeof(qt));
    libxs_predict_query(none, &qn);
    libxs_predict_query(tried, &qt);
    /* the label of one input gets a focus, the label of all three does not */
    if (0 != qn.nfocus || 1 != qt.nfocus) {
      fprintf(stderr, "focus on %i and %i outputs, expected 0 and 1\n",
        qn.nfocus, qt.nfocus);
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result && 2 * misses(tried, 0, 1) >= misses(none, 0, 1)) {
    fprintf(stderr, "the focus misses %i of %i, all inputs %i\n",
      misses(tried, 0, 1), NQUERY, misses(none, 0, 1));
    result = EXIT_FAILURE;
  }
  /* an output without a focus votes as it did */
  if (EXIT_SUCCESS == result && misses(tried, 1, 1) != misses(none, 1, 1)) {
    fprintf(stderr, "the output without a focus answers differently (%i, %i)\n",
      misses(tried, 1, 1), misses(none, 1, 1));
    result = EXIT_FAILURE;
  }
  /* a discrete output is voted and not averaged, at whatever count is asked for */
  if (EXIT_SUCCESS == result && (misses(none, 0, 1) != misses(none, 0, -1)
    || misses(none, 0, 3) != misses(none, 0, -1)))
  {
    fprintf(stderr, "a blend changed a discrete answer (%i, %i, %i)\n",
      misses(none, 0, -1), misses(none, 0, 1), misses(none, 0, 3));
    result = EXIT_FAILURE;
  }
  /* the focus is saved, and setting none on a loaded model drops it */
  if (EXIT_SUCCESS == result) {
    libxs_predict_t* const t = reload(tried);
    libxs_predict_t* const n = reload(none);
    if (NULL == t || NULL == n) {
      fprintf(stderr, "a model failed to reload\n");
      result = EXIT_FAILURE;
    }
    else if (0 != differ(tried, t) || 0 != differ(none, n)) {
      fprintf(stderr, "a reloaded model answers differently (%i, %i)\n",
        differ(tried, t), differ(none, n));
      result = EXIT_FAILURE;
    }
    else {
      libxs_predict_set_focus(t, LIBXS_PREDICT_FOCUS_NONE);
      if (0 != differ(none, t)) {
        fprintf(stderr, "a focus dropped on a loaded model still applies\n");
        result = EXIT_FAILURE;
      }
    }
    libxs_predict_destroy(n);
    libxs_predict_destroy(t);
  }
  /**
   * A focused output reads the corpus's nearest whatever the reach is capped
   * at, as its distance is not bounded by clusters of all inputs: one further
   * cluster or all of them, the answers and their scores are the same, while
   * the output reading all inputs depends on the cap.
   */
  if (EXIT_SUCCESS == result) {
    libxs_predict_t* const one = build_model(0, 1);
    libxs_predict_t* const all = build_model(0, NCLUSTER - 1);
    libxs_predict_query_t qo, qa;
    memset(&qo, 0, sizeof(qo));
    memset(&qa, 0, sizeof(qa));
    if (NULL != one) libxs_predict_query(one, &qo);
    if (NULL != all) libxs_predict_query(all, &qa);
    if (NULL == one || NULL == all || 1 != qo.nfocus || 1 != qa.nfocus) {
      fprintf(stderr, "a model with a pinned reach failed to build or to focus\n");
      result = EXIT_FAILURE;
    }
    else if (0 != differ_at(one, all, 0)) {
      fprintf(stderr, "the cap changed %i answers of the focused output\n",
        differ_at(one, all, 0));
      result = EXIT_FAILURE;
    }
    else if (0 == differ_at(one, all, 1)) {
      fprintf(stderr, "the cap changed nothing for the output reading all inputs\n");
      result = EXIT_FAILURE;
    }
    else {
      libxs_predict_t* const again = reload(one);
      if (NULL == again || 0 != differ(one, again)) {
        fprintf(stderr, "a reloaded model with a pinned reach answers differently\n");
        result = EXIT_FAILURE;
      }
      libxs_predict_destroy(again);
    }
    libxs_predict_destroy(all);
    libxs_predict_destroy(one);
  }
  libxs_predict_destroy(tried);
  libxs_predict_destroy(none);
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
