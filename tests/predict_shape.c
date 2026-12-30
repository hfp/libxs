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
#include <string.h>

#define NSTEP 600
#define NTRAIN 480
#define WINDOW 16
#define HORIZON 3


/**
 * A cycle on a rising level. The held-out steps lie above every level the
 * training steps had, so a neighbour found by the values of its window brings
 * a level that is too low, while one found by the shape of its window fits.
 */
static double value(int t)
{
  const unsigned int s = (unsigned int)(t * 2654435761u) * 1103515245u + 12345u;
  return 0.05 * t + 3.0 * sin(6.28318530717958648 * t / 12.0)
    + 0.1 * ((double)((s >> 8) & 0xff) / 256.0 - 0.5);
}


static libxs_predict_t* build_model(int nlevel, int pyramid, int nbank, int nens)
{
  libxs_predict_t* result = libxs_predict_create(WINDOW, HORIZON);
  int t, ok = (NULL != result) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == ok) {
    libxs_predict_set_mode(result, LIBXS_PREDICT_TEMPORAL);
    libxs_predict_set_decompose(result, LIBXS_PREDICT_RAW);
    libxs_predict_set_series(result, 1, WINDOW);
    libxs_predict_set_series_level(result, nlevel);
    libxs_predict_set_series_pyramid(result, pyramid);
    libxs_predict_set_series_bank(result, nbank);
    libxs_predict_set_series_ensemble(result, nens);
    libxs_predict_set_series_lines(result, 0); /* they continue a rising level without its help */
  }
  for (t = 0; t < NTRAIN && EXIT_SUCCESS == ok; ++t) {
    const double v = value(t);
    ok = libxs_predict_push(NULL, result, &v, NULL);
  }
  if (EXIT_SUCCESS == ok) ok = libxs_predict_build(result, 0, 2, 0.0);
  if (EXIT_SUCCESS != ok) {
    libxs_predict_destroy(result);
    result = NULL;
  }
  return result;
}


/** Mean absolute error over the held-out steps, or how far two models differ there. */
static double error(const libxs_predict_t* model, const libxs_predict_t* other)
{
  double result = 0;
  int t, h, n = 0;
  for (t = NTRAIN; t + HORIZON <= NSTEP; ++t) {
    double inputs[WINDOW], out[HORIZON], ref[HORIZON];
    for (h = 0; h < WINDOW; ++h) inputs[h] = value(t - WINDOW + h);
    libxs_predict_eval(NULL, model, inputs, out, NULL, 1);
    if (NULL != other) libxs_predict_eval(NULL, other, inputs, ref, NULL, 1);
    for (h = 0; h < HORIZON; ++h) {
      result += fabs(out[h] - ((NULL != other) ? ref[h] : value(t + h)));
      ++n;
    }
  }
  return result / n;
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
  libxs_predict_t* plain = build_model(-1, -1, 1, 1);
  libxs_predict_t* level = build_model(1, -1, 1, 1);
  libxs_predict_t* both = build_model(1, 1, 1, 1);
  libxs_predict_t* tried = build_model(0, 0, 1, 1);
  libxs_predict_t* views = build_model(1, -1, 2, 1);
  libxs_predict_t* ens = build_model(0, 0, 1, 4);
  int result = (NULL != plain && NULL != level && NULL != both && NULL != tried
    && NULL != views && NULL != ens) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    libxs_predict_query_t qp, ql, qb;
    memset(&qp, 0, sizeof(qp));
    memset(&ql, 0, sizeof(ql));
    memset(&qb, 0, sizeof(qb));
    libxs_predict_query(plain, &qp);
    libxs_predict_query(level, &ql);
    libxs_predict_query(both, &qb);
    /* sixteen values as a pyramid: four as they are, a block of four, a block of eight */
    if (0 != qp.series_level || 0 != qp.series_pyramid || WINDOW != qp.ninputs
      || 1 != ql.series_level || 0 != ql.series_pyramid || WINDOW != ql.ninputs
      || 1 != qb.series_level || 1 != qb.series_pyramid || 6 != qb.ninputs
      || WINDOW != qb.window)
    {
      fprintf(stderr, "shape not in effect as set (%i %i %i, %i %i %i, %i %i %i)\n",
        qp.series_level, qp.series_pyramid, qp.ninputs, ql.series_level,
        ql.series_pyramid, ql.ninputs, qb.series_level, qb.series_pyramid, qb.ninputs);
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result && (2 * error(level, NULL) >= error(plain, NULL)
    || 2 * error(both, NULL) >= error(plain, NULL)))
  {
    fprintf(stderr, "error with a level %f, with a pyramid too %f, without %f\n",
      error(level, NULL), error(both, NULL), error(plain, NULL));
    result = EXIT_FAILURE;
  }
  /* left to the build, the shape is one of those tried and the level is found */
  if (EXIT_SUCCESS == result) {
    libxs_predict_query_t qt;
    memset(&qt, 0, sizeof(qt));
    libxs_predict_query(tried, &qt);
    if (1 != qt.series_level || 2 * error(tried, NULL) >= error(plain, NULL)) {
      fprintf(stderr, "the trial took level %i and pyramid %i: error %f, without %f\n",
        qt.series_level, qt.series_pyramid, error(tried, NULL), error(plain, NULL));
      result = EXIT_FAILURE;
    }
  }
  /* window views are saved with the model: a loaded one averages the same views */
  if (EXIT_SUCCESS == result) {
    libxs_predict_t* const v = reload(views);
    libxs_predict_query_t qv, qr;
    memset(&qv, 0, sizeof(qv));
    memset(&qr, 0, sizeof(qr));
    libxs_predict_query(views, &qv);
    if (NULL != v) libxs_predict_query(v, &qr);
    if (2 != qv.nbank || 0 == error(views, level)) {
      fprintf(stderr, "a second view was not built or changed nothing (%i views)\n", qv.nbank);
      result = EXIT_FAILURE;
    }
    else if (NULL == v || qv.nbank != qr.nbank || 0 != error(views, v)) {
      fprintf(stderr, "a reloaded model lost its window views (%i of %i)\n",
        qr.nbank, qv.nbank);
      result = EXIT_FAILURE;
    }
    libxs_predict_destroy(v);
  }
  /* an ensemble keeps the window a query holds, finds the level, and is saved whole */
  if (EXIT_SUCCESS == result) {
    libxs_predict_t* const e = reload(ens);
    libxs_predict_query_t qe;
    memset(&qe, 0, sizeof(qe));
    libxs_predict_query(ens, &qe);
    if (WINDOW != qe.window || 2 * error(ens, NULL) >= error(plain, NULL)) {
      fprintf(stderr, "an ensemble read window %i: error %f, without a level %f\n",
        qe.window, error(ens, NULL), error(plain, NULL));
      result = EXIT_FAILURE;
    }
    else if (0 == error(ens, tried)) { /* the model alone is what the trial builds */
      fprintf(stderr, "the members of an ensemble changed nothing\n");
      result = EXIT_FAILURE;
    }
    else if (NULL == e || 0 != error(ens, e)) {
      fprintf(stderr, "a reloaded ensemble forecasts differently\n");
      result = EXIT_FAILURE;
    }
    libxs_predict_destroy(e);
  }
  /* the shape is saved: a loaded model reads its windows as the built one did */
  if (EXIT_SUCCESS == result) {
    libxs_predict_t* const l = reload(level);
    libxs_predict_t* const b = reload(both);
    if (NULL == l || NULL == b) {
      fprintf(stderr, "a model failed to reload\n");
      result = EXIT_FAILURE;
    }
    else if (0 != error(level, l) || 0 != error(both, b)) {
      fprintf(stderr, "a reloaded model forecasts differently (%f, %f)\n",
        error(level, l), error(both, b));
      result = EXIT_FAILURE;
    }
    libxs_predict_destroy(b);
    libxs_predict_destroy(l);
  }
  libxs_predict_destroy(ens);
  libxs_predict_destroy(views);
  libxs_predict_destroy(tried);
  libxs_predict_destroy(both);
  libxs_predict_destroy(level);
  libxs_predict_destroy(plain);
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
