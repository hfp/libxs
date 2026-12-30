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
#include <libxs/libxs_math.h>
#include <libxs/libxs_mem.h>
#include "predict_args.h"


enum { WINDOW_DEF = 12, HORIZON = 6, NSERIES = 2, WMAX = 120 };


static const char* mode_name(int decompose);
static int load_noaa_slp(const char* filename, double** values, int* count);
static void evaluate_forecast(const libxs_predict_t* model,
  const double* tahiti, const double* darwin, int total, int train_end,
  int window, const char* label);


int main(int argc, char* argv[])
{
  const char* tahiti_file = (argc > 1) ? argv[1] : NULL;
  const char* darwin_file = (argc > 2) ? argv[2] : NULL;
  const char* wenv = getenv("WINDOW");
  const int window_req = (NULL != wenv) ? atoi(wenv) : LIBXS_PREDICT_AUTO_WINDOW;
  /**
   * Multi-series models abstain to the caller's window budget; cap it at
   * the tuned WINDOW_DEF so auto recovers the calibrated cross-series
   * window rather than an arbitrary array bound.
   */
  const int ninputs = ((0 < window_req) ? window_req : WINDOW_DEF) * NSERIES;
  int window = window_req;
  int decompose = LIBXS_PREDICT_AUTO_DECOMPOSE;
  double quality = 0, consistency = 0;
  double split = 0.8;
  int argi, npos = 0, bad = 0, result = EXIT_FAILURE;
  double *tahiti = NULL, *darwin = NULL;
  int ntahiti = 0, ndarwin = 0;

  libxs_init();

  /* whole words, as predict_args.h requires: matching the first letter read
   * any argument starting with 'r' as the forest and with 'c' as compression */
  for (argi = 3; argi < argc; ++argi) {
    const char* arg = argv[argi];
    if (0 != predict_isnum(arg)) {
      if (0 == npos) split = atof(arg);
      else bad = argi;
      ++npos;
    }
    else if (0 != predict_keyval(arg, "consist", 0.9, &consistency)
      || 0 != predict_keyval(arg, "compress", 0.9, &quality))
    {
      /* the keyword that matched has already assigned its own value */
    }
    else if (0 != predict_iskey(arg, "spread")) decompose = LIBXS_PREDICT_SPREAD;
    else if (0 != predict_iskey(arg, "hknn")) decompose = LIBXS_PREDICT_HKNN;
    else if (0 != predict_iskey(arg, "rf")) decompose = LIBXS_PREDICT_RF;
    else bad = argi;
  }
  if (0 != bad) {
    fprintf(stderr, "Unrecognized argument \"%s\".\n", argv[bad]);
  }
  if (NULL == tahiti_file || NULL == darwin_file || 0 != bad
    || 0 == predict_split_ok(split))
  {
    fprintf(stdout,
      "Usage: %s <tahiti_file> <darwin_file> [train_fraction]"
      " [compress[Q]] [consist[C]] [spread|hknn|rf]\n"
      "  SOI prediction from anti-correlated Tahiti/Darwin SLP.\n"
      "  The decomposition is selected at build unless named;\n"
      "  spread names the sum/diff modes of the two series.\n"
      "  Input: NOAA CPC fixed-width monthly SLP files.\n"
      "  Default train_fraction: 0.8\n", argv[0]);
  }
  else if (0 < load_noaa_slp(tahiti_file, &tahiti, &ntahiti)
    && 0 < load_noaa_slp(darwin_file, &darwin, &ndarwin))
  {
    const int total = LIBXS_MIN(ntahiti, ndarwin);
    const int train_end = LIBXS_MAX((int)(total * split + 0.5), WMAX + 1);
    libxs_predict_t* model = libxs_predict_create(ninputs, HORIZON);
    fprintf(stdout, "Loaded %d monthly values (Tahiti=%d, Darwin=%d)\n",
      total, ntahiti, ndarwin);
    if (NULL != model) {
      int t;
      libxs_predict_set_mode(model, LIBXS_PREDICT_TEMPORAL);
      libxs_predict_set_series(model, NSERIES, window_req);
      { const char* kenv = getenv("BANK");
        if (NULL != kenv) libxs_predict_set_series_bank(model, atoi(kenv));
      }
      libxs_predict_set_target(model, 0);
      libxs_predict_set_decompose(model, decompose);
      if (0.0 != consistency) libxs_predict_set_consistency(model, consistency);
      for (t = 0; t < train_end; ++t) {
        double vals[2];
        vals[0] = tahiti[t];
        vals[1] = darwin[t];
        libxs_predict_push(NULL, model, vals, NULL);
      }
      if (EXIT_SUCCESS == libxs_predict_build(model, 0, 2, quality)) {
        libxs_predict_query_t qi;
        LIBXS_MEMZERO(&qi);
        libxs_predict_query(model, &qi);
        window = qi.window;
        fprintf(stdout, "Window=%d, Horizon=%d, Train=%d, Test=%d\n",
          window, HORIZON, qi.nentries, total - train_end);
        fprintf(stdout, "Built: %d clusters, %.1fx compression, order=%d\n",
          qi.nclusters, qi.compression, qi.order);
        fprintf(stdout, "Decomposition: %s (%s)\n", mode_name(qi.decompose),
          (LIBXS_PREDICT_AUTO_DECOMPOSE == decompose)
            ? "selected at build" : "requested");
        fprintf(stdout, "\n--- %s decomposition (both series) ---\n",
          mode_name(qi.decompose));
        evaluate_forecast(model, tahiti, darwin, total, train_end, window, "both");
        result = EXIT_SUCCESS;
      }
      libxs_predict_destroy(model);
      { libxs_predict_t* raw_model = libxs_predict_create(ninputs, HORIZON);
        if (NULL != raw_model) {
          libxs_predict_set_mode(raw_model, LIBXS_PREDICT_TEMPORAL);
          libxs_predict_set_series(raw_model, NSERIES, window_req);
          libxs_predict_set_target(raw_model, 0);
          libxs_predict_set_decompose(raw_model, LIBXS_PREDICT_RAW);
          for (t = 0; t < train_end; ++t) {
            double vals[2];
            vals[0] = tahiti[t];
            vals[1] = darwin[t];
            libxs_predict_push(NULL, raw_model, vals, NULL);
          }
          if (EXIT_SUCCESS == libxs_predict_build(raw_model, 0, 2, quality)) {
            libxs_predict_query_t rqi;
            LIBXS_MEMZERO(&rqi);
            libxs_predict_query(raw_model, &rqi);
            fprintf(stdout, "\n--- RAW concatenation (baseline, W=%d) ---\n",
              rqi.window);
            evaluate_forecast(raw_model, tahiti, darwin, total, train_end,
              rqi.window, "raw");
          }
          libxs_predict_destroy(raw_model);
        }
      }
      { libxs_predict_t* solo_model = libxs_predict_create(
          (0 < window_req) ? window_req : WMAX, HORIZON);
        if (NULL != solo_model) {
          libxs_predict_set_mode(solo_model, LIBXS_PREDICT_TEMPORAL);
          libxs_predict_set_series(solo_model, 1, window_req);
          /* the sum/diff modes need two series: one alone is read as it is */
          libxs_predict_set_decompose(solo_model, (LIBXS_PREDICT_SPREAD == decompose)
            ? LIBXS_PREDICT_RAW : decompose);
          for (t = 0; t < train_end; ++t) {
            libxs_predict_push(NULL, solo_model, &tahiti[t], NULL);
          }
          if (EXIT_SUCCESS == libxs_predict_build(solo_model, 0, 2, quality)) {
            libxs_predict_query_t sqi;
            LIBXS_MEMZERO(&sqi);
            libxs_predict_query(solo_model, &sqi);
            fprintf(stdout, "\n--- Tahiti-only (single series, W=%d, %s) ---\n",
              sqi.window, mode_name(sqi.decompose));
            evaluate_forecast(solo_model, tahiti, darwin, total, train_end,
              sqi.window, "tahiti");
          }
          libxs_predict_destroy(solo_model);
        }
      }
    }
    free(tahiti);
    free(darwin);
  }
  else {
    fprintf(stderr, "Failed to load SLP data\n");
  }

  libxs_finalize();

  return result;
}


static const char* mode_name(int decompose)
{
  static const char* names[] = { "RAW", "SPREAD", "PCA", "SETDIFF", "FISHER",
    "RF", "hKNN" };
  return (0 <= decompose && 7 > decompose) ? names[decompose] : "?";
}


static int load_noaa_slp(const char* filename, double** values, int* count)
{
  int result = 0;
  FILE* file = fopen(filename, "r");
  if (NULL != file) {
    char line[256];
    int capacity = 2048;
    double* data = (double*)malloc((size_t)capacity * sizeof(double));
    int n = 0, header_lines = 0;
    if (NULL != data) {
      while (NULL != fgets(line, (int)sizeof(line), file)) {
        if (header_lines < 4) { ++header_lines; continue; }
        { char* p = line;
          char* endptr = NULL;
          int col = 0, valid = 1;
          double row[12];
          double year_val = strtod(p, &endptr);
          if (endptr == p) {
            /* the tables that follow repeat the months, as anomalies */
            if (0 < n) break;
            continue;
          }
          LIBXS_UNUSED(year_val);
          p = endptr;
          for (col = 0; col < 12; ++col) {
            row[col] = strtod(p, &endptr);
            if (endptr == p || row[col] <= -999.0) { valid = 0; break; }
            p = endptr;
          }
          if (0 != valid) {
            for (col = 0; col < 12; ++col) {
              if (n >= capacity) {
                capacity *= 2;
                data = (double*)realloc(data, (size_t)capacity * sizeof(double));
                if (NULL == data) { n = 0; break; }
              }
              if (NULL != data) data[n++] = row[col];
            }
          }
        }
      }
      *values = data;
      *count = n;
      result = n;
    }
    fclose(file);
  }
  return result;
}


static void evaluate_forecast(const libxs_predict_t* model,
  const double* tahiti, const double* darwin, int total, int train_end,
  int window, const char* label)
{
  double sum_err[HORIZON] = { 0 }, max_err[HORIZON] = { 0 };
  double sum_conf = 0;
  int neval = 0, t, h;
  for (t = train_end; t <= total - HORIZON; ++t) {
    double inputs[NSERIES * WMAX], outputs[HORIZON];
    libxs_predict_info_t info;
    int i;
    for (i = 0; i < window; ++i) {
      inputs[i] = tahiti[t - window + i];
      inputs[window + i] = darwin[t - window + i];
    }
    libxs_predict_eval(NULL, model, inputs, outputs, &info, 1);
    for (h = 0; h < HORIZON; ++h) {
      const double err = LIBXS_FABS(outputs[h] - tahiti[t + h]);
      predict_error(label, t, h + 1, outputs[h] - tahiti[t + h]);
      sum_err[h] += err;
      if (err > max_err[h]) max_err[h] = err;
    }
    sum_conf += info.confidence[0];
    ++neval;
  }
  if (0 < neval) {
    fprintf(stdout, "Forecast quality (%d test windows):\n", neval);
    fprintf(stdout, "  step   avg-err   max-err\n");
    for (h = 0; h < HORIZON; ++h) {
      fprintf(stdout, "  t+%-2d  %8.2f  %8.2f\n",
        h + 1, sum_err[h] / neval, max_err[h]);
    }
    fprintf(stdout, "  avg confidence: %.3f\n", sum_conf / neval);
  }
}
