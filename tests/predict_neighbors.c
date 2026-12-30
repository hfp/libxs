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

#define NENTRY 900
#define NINPUT 4
#define NOUTPUT 3
#define NGRID 30
#define NBLOCK 3
#define NWITNESS 32
#define NSTEP 400
#define WINDOW 8
#define HORIZON 2


/**
 * Two labels of the inputs and one continuous function of them.  What is
 * asserted is that a requested count reaches the vote and survives a round
 * trip, not which count wins: that is a measurement and belongs to the corpus.
 */
static void fill(double inputs[], double outputs[], int i)
{
  unsigned int s = (unsigned int)(i * 2654435761u);
  int j;
  for (j = 0; j < NINPUT; ++j) {
    s = s * 1103515245u + 12345u;
    inputs[j] = (double)((s >> 16) & 0x3f);
  }
  outputs[0] = (double)((int)(inputs[0] + inputs[1]) % 5);
  outputs[1] = (double)((int)inputs[2] % 3);
  outputs[2] = inputs[0] * 0.5 + inputs[3];
}


static int build_model(libxs_predict_t* model)
{
  int i, result = EXIT_SUCCESS;
  for (i = 0; i < NENTRY && EXIT_SUCCESS == result; ++i) {
    double inputs[NINPUT], outputs[NOUTPUT];
    fill(inputs, outputs, i);
    result = libxs_predict_push(NULL, model, inputs, outputs);
  }
  if (EXIT_SUCCESS == result) {
    result = libxs_predict_build(model, 0, 2, 0.0);
  }
  return result;
}


/**
 * Non-zero if the two models answer the same queries the same way. The queries
 * are drawn past the corpus: a stored point is answered by its own value
 * whatever the count, so only a query the vote decides can show the count.
 */
static int agree(const libxs_predict_t* a, const libxs_predict_t* b)
{
  int i, j, result = 1;
  for (i = 0; i < 64; ++i) {
    double inputs[NINPUT], outputs[NOUTPUT];
    double pa[NOUTPUT], pb[NOUTPUT];
    fill(inputs, outputs, NENTRY + i * 7 + 3);
    libxs_predict_eval(NULL, a, inputs, pa, NULL, 1);
    libxs_predict_eval(NULL, b, inputs, pb, NULL, 1);
    for (j = 0; j < NOUTPUT; ++j) {
      if (pa[j] != pb[j]) result = 0;
    }
  }
  return result;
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


/**
 * The count the trial selects for one label on a full grid of two inputs. A
 * label by blocks of the grid is what its nearest cells hold and not what a
 * wide neighbourhood averages to, so a small count wins by far more than the
 * trial's margin; a label that says nothing about the inputs is missed alike at
 * every count, and what the counts then differ by is noise. Returns zero if the
 * model cannot be built.
 */
static int selected_count(int noise)
{
  libxs_predict_t* const model = libxs_predict_create(2, 1);
  int result = 0, ok = (NULL != model) ? EXIT_SUCCESS : EXIT_FAILURE, i;
  if (EXIT_SUCCESS == ok) {
    libxs_predict_set_decompose(model, LIBXS_PREDICT_RAW);
    libxs_predict_set_neighbors(model, -1);
  }
  for (i = 0; i < NGRID * NGRID && EXIT_SUCCESS == ok; ++i) {
    const int x = i % NGRID, y = i / NGRID;
    unsigned int s = (unsigned int)i + 1u;
    double inputs[2], output;
    /* a mixed bit: a multiplicative step alone leaves a period along the grid */
    s ^= s >> 16; s *= 0x7feb352du;
    s ^= s >> 15; s *= 0x846ca68bu;
    s ^= s >> 16;
    inputs[0] = (double)x;
    inputs[1] = (double)y;
    output = (0 != noise) ? (double)(s & 1u)
      : (double)(((x / NBLOCK) + (y / NBLOCK)) & 1);
    ok = libxs_predict_push(NULL, model, inputs, &output);
  }
  if (EXIT_SUCCESS == ok) ok = libxs_predict_build(model, 0, 2, 0.0);
  if (EXIT_SUCCESS == ok) {
    libxs_predict_query_t query;
    memset(&query, 0, sizeof(query));
    libxs_predict_query(model, &query);
    result = query.neighbors;
  }
  libxs_predict_destroy(model);
  return result;
}


/**
 * Non-zero if the entries named for a query are what it is read from. Stored
 * inputs name entries of these inputs, the entry itself among them; a reloaded
 * model has lost where an entry was pushed, so that only the first is asked of
 * it (positions == 0). Inputs past the corpus name distinct entries by falling
 * weight, of which a smaller request gets the first.
 */
static int witnesses(const libxs_predict_t* model, int positions)
{
  int result = 1, i, j, k;
  for (i = 0; i < 64 && 0 != result; ++i) {
    const int at = (i * 13) % NENTRY;
    double inputs[NINPUT], outputs[NOUTPUT], stored[NINPUT], weights[NWITNESS];
    int indexes[NWITNESS], first = -1, itself = 0, n;
    fill(inputs, outputs, at);
    n = libxs_predict_neighbors(NULL, model, inputs, 0, indexes, weights, NWITNESS);
    if (0 >= n) result = 0;
    for (k = 0; k < n && 0 != result; ++k) {
      if (0 > indexes[k] || NENTRY <= indexes[k]) result = 0;
      else {
        libxs_predict_get(model, indexes[k], stored, NULL);
        for (j = 0; j < NINPUT; ++j) if (stored[j] != inputs[j]) result = 0;
        if (at == indexes[k]) itself = 1;
      }
    }
    if (0 != positions && 0 == itself) result = 0;
    fill(inputs, outputs, NENTRY + i * 7 + 3);
    n = libxs_predict_neighbors(NULL, model, inputs, 0, indexes, weights, NWITNESS);
    if (0 >= n || NWITNESS < n) result = 0;
    for (k = 0; k < n && 0 != result; ++k) {
      if (0 > indexes[k] || NENTRY <= indexes[k] || 0 >= weights[k]) result = 0;
      if (0 < k && weights[k - 1] < weights[k]) result = 0;
      for (j = 0; j < k; ++j) if (indexes[j] == indexes[k]) result = 0;
    }
    if (0 != result
      && (1 != libxs_predict_neighbors(NULL, model, inputs, 0, &first, NULL, 1)
        || indexes[0] != first))
    {
      result = 0;
    }
  }
  return result;
}


/* a series of which no window repeats */
static double series(int t)
{
  unsigned int s = (unsigned int)t * 2654435761u + 17u;
  s = (s ^ (s >> 15)) * 2246822519u;
  s ^= s >> 13;
  return 0.01 * t + (double)(s & 0xffff) / 65536.0;
}


/**
 * Non-zero if a window of the series names the timestep it begins at, whether
 * or not the model differences the series: the entries of a differenced model
 * are windows of the differences, which begin at the same timestep.
 */
static int series_witnesses(int diff)
{
  libxs_predict_t* const model = libxs_predict_create(WINDOW, HORIZON);
  int result = (NULL != model) ? 1 : 0, ok = EXIT_SUCCESS, t;
  double values[NSTEP];
  for (t = 0; t < NSTEP; ++t) values[t] = series(t);
  if (0 != result) {
    libxs_predict_set_mode(model, LIBXS_PREDICT_TEMPORAL);
    libxs_predict_set_series(model, 1, WINDOW);
    libxs_predict_set_decompose(model, LIBXS_PREDICT_RAW);
    libxs_predict_set_diff(model, diff);
    for (t = 0; t < NSTEP && EXIT_SUCCESS == ok; ++t) {
      ok = libxs_predict_push(NULL, model, values + t, NULL);
    }
    if (EXIT_SUCCESS == ok) ok = libxs_predict_build(model, 0, 2, 0.0);
    if (EXIT_SUCCESS != ok) result = 0;
  }
  for (t = 3; t < NSTEP - WINDOW - HORIZON && 0 != result; t += 41) {
    double inputs[WINDOW];
    int index = -1, i;
    for (i = 0; i < WINDOW; ++i) inputs[i] = values[t + i];
    if (1 != libxs_predict_neighbors(NULL, model, inputs, 0, &index, NULL, 1)
      || t != index)
    {
      result = 0;
    }
  }
  libxs_predict_destroy(model);
  return result;
}


int main(void)
{
  libxs_predict_t* derived = libxs_predict_create(NINPUT, NOUTPUT);
  libxs_predict_t* pinned = libxs_predict_create(NINPUT, NOUTPUT);
  libxs_predict_t* selected = libxs_predict_create(NINPUT, NOUTPUT);
  int result = (NULL != derived && NULL != pinned && NULL != selected)
    ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) result = build_model(derived);
  if (EXIT_SUCCESS == result) {
    libxs_predict_set_neighbors(pinned, 1);
    result = build_model(pinned);
  }
  if (EXIT_SUCCESS == result) {
    libxs_predict_set_neighbors(selected, -1);
    result = build_model(selected);
  }
  /* a pinned count changes what the vote answers, or it never arrived */
  if (EXIT_SUCCESS == result && 0 != agree(derived, pinned)) {
    fprintf(stderr, "pinning the neighbour count changed nothing\n");
    result = EXIT_FAILURE;
  }
  /* every model answers the same after a round trip, counts included */
  if (EXIT_SUCCESS == result) {
    libxs_predict_t* a = reload(derived);
    libxs_predict_t* b = reload(pinned);
    libxs_predict_t* c = reload(selected);
    if (NULL == a || NULL == b || NULL == c) {
      fprintf(stderr, "a model with neighbour counts failed to reload\n");
      result = EXIT_FAILURE;
    }
    else if (0 == agree(derived, a) || 0 == agree(pinned, b)
      || 0 == agree(selected, c))
    {
      fprintf(stderr, "a reloaded model votes differently\n");
      result = EXIT_FAILURE;
    }
    else if (0 == witnesses(a, 0)) {
      fprintf(stderr, "a reloaded model names entries its answers are not read from\n");
      result = EXIT_FAILURE;
    }
    libxs_predict_destroy(c);
    libxs_predict_destroy(b);
    libxs_predict_destroy(a);
  }
  if (EXIT_SUCCESS == result && (0 == witnesses(derived, 1) || 0 == witnesses(pinned, 1))) {
    fprintf(stderr, "the entries named for a query are not what it is read from\n");
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && (0 == series_witnesses(-1) || 0 == series_witnesses(1))) {
    fprintf(stderr, "a window of a series does not name its timestep\n");
    result = EXIT_FAILURE;
  }
  /* a request larger than the cluster is clamped rather than refused */
  if (EXIT_SUCCESS == result) {
    libxs_predict_t* huge = libxs_predict_create(NINPUT, NOUTPUT);
    if (NULL != huge) {
      libxs_predict_set_neighbors(huge, 100000);
      if (EXIT_SUCCESS != build_model(huge)) {
        fprintf(stderr, "an oversized neighbour count was refused\n");
        result = EXIT_FAILURE;
      }
      libxs_predict_destroy(huge);
    }
    else result = EXIT_FAILURE;
  }
  /**
   * The trial keeps a count that wins by more than noise, and where none does
   * it takes the widest: the least misses alone are then a pick of noise, which
   * cost held-out accuracy on tables whose counts hardly differ.
   */
  if (EXIT_SUCCESS == result) {
    const int blocks = selected_count(0), noise = selected_count(1);
    if (0 >= blocks || 8 < blocks) {
      fprintf(stderr, "a label by blocks selected %i neighbours\n", blocks);
      result = EXIT_FAILURE;
    }
    else if (32 != noise) {
      fprintf(stderr, "a label of noise selected %i neighbours\n", noise);
      result = EXIT_FAILURE;
    }
  }
  libxs_predict_destroy(selected);
  libxs_predict_destroy(pinned);
  libxs_predict_destroy(derived);
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
