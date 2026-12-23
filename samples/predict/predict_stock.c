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
#include <libxs/libxs_timer.h>
#include <libxs/libxs_math.h>
#include <libxs/libxs_mem.h>
#include "predict_args.h"

#if defined(_OPENMP)
# include <omp.h>
#endif

#define STOCK_MAXCOLS 16


enum { WINDOW = 20, HORIZON = 5 };
/* vol: the squared returns are read as ratios to their mean over this many days
 * before (a year of trading days), which follows a change of regime that the 20
 * days of a window would take for a spike; every forecast is multiplied back */
enum { VOLLEVEL = 250 };

/* A variance forecast over the horizon: its squared error and QLIKE, and the
 * price interval it implies at 80% and 95% (coverage, width, interval score) */
typedef struct horizon_t {
  double sq, ql, cover[2], width[2], score[2];
  int nbad;
} horizon_t;


static void build_inputs(const libxs_predict_t* source,
  int t, int series, int nseries, double* inputs);
static void get_values(const libxs_predict_t* source, int t, int nseries,
  const double* lev, double* vals);
static void evaluate_still(const libxs_predict_t* source, int total,
  int train_end, int nseries, const double* ret, const double* lev,
  const char (*names)[32]);
static void evaluate_forecast(
  const libxs_predict_t* const split_models[],
  const libxs_predict_t* const full_models[],
  const libxs_predict_t* source, int total, int train_end,
  int nseries, int joint, const double* ret, const double* lev,
  const char (*names)[32], const char* label);
static void horizon_add(horizon_t* hz, double forecast, double actual, double move);
static void horizon_print(const char* label, int nseries, int neval,
  const horizon_t hz[], const char (*names)[32]);


int main(int argc, char* argv[])
{
  const char* filename = (argc > 1) ? argv[1] : NULL;
  const char* colspec = (argc > 2) ? argv[2] : "1,2";
  int decompose_arg = -1, vol = 0;
  /* vol: the signed daily log returns (percent), and the level of their squares
   * before each day (see VOLLEVEL), by day and series */
  double* ret = NULL;
  double* lev = NULL;
  double quality = 0, consistency = 0;
  double split = 0.8;
  int argi, npos = 0, bad = 0, result = EXIT_FAILURE;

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
    else if (0 != predict_iskey(arg, "hknn")) {
      decompose_arg = LIBXS_PREDICT_HKNN;
    }
    else if (0 != predict_iskey(arg, "rf")) decompose_arg = LIBXS_PREDICT_RF;
    else if (0 != predict_iskey(arg, "vol")) vol = 1;
    else bad = argi;
  }
  if (0 != bad) {
    fprintf(stderr, "Unrecognized argument \"%s\".\n", argv[bad]);
  }
  if (NULL == filename || 0 != bad || 0 == predict_split_ok(split)) {
    fprintf(stderr,
      "Usage: %s <csv_file> [columns] [train_fraction]"
      " [compress[Q]] [consist[C]] [hknn|rf] [vol]\n"
      "  Multi-stock timeseries prediction with auto-differencing.\n"
      "  columns: comma-separated 0-based column indices (default: 1,2).\n"
      "  Uses PCA decomposition for 3+ series, SPREAD for 2.\n", argv[0]);
    fprintf(stderr,
      "  vol: forecast squared daily log returns (percent squared) instead of prices,\n"
      "       as the neighbours' mean, without differencing and without the\n"
      "       blend with the last value, as ratios to their mean over the 250\n"
      "       days before. Each variance also gives the 80%% and 95%% price\n"
      "       interval it implies (coverage, width, interval score).\n"
      "  Default train_fraction=0.8\n");
  }
  else {
    int cols[STOCK_MAXCOLS], nseries = 0;
    char inputs_spec[256], target_spec[16];
    libxs_predict_t* source;
    int total;
    { int pos = 0;
      while (nseries < STOCK_MAXCOLS && colspec[pos] != '\0') {
        char* end = NULL;
        cols[nseries++] = (int)strtol(colspec + pos, &end, 10);
        pos = (int)(end - colspec);
        if (',' == colspec[pos]) ++pos;
      }
    }
    if (nseries < 1) {
      fprintf(stderr, "No columns specified\n");
    }
    else {
      int ninputs = nseries * WINDOW, s, t;
      int decompose = (0 <= decompose_arg) ? decompose_arg
        : ((nseries >= 2) ? LIBXS_PREDICT_SPREAD : LIBXS_PREDICT_RAW);
      { char* wp = inputs_spec;
        for (s = 0; s < nseries; ++s) {
          if (s > 0) *wp++ = ',';
          LIBXS_SNPRINTF(wp, sizeof(inputs_spec) - (size_t)(wp - inputs_spec),
            "%d", cols[s]);
          wp += strlen(wp);
        }
        *wp = '\0';
      }
      LIBXS_SNPRINTF(target_spec, sizeof(target_spec), "%d", cols[0]);
      { char csv_header[1024], delim = ',';
        csv_header[0] = '\0';
        source = libxs_predict_create(nseries, 1);
        total = (NULL != source)
          ? libxs_predict_load_csv(source, filename, NULL,
              inputs_spec, target_spec,
              csv_header, (int)sizeof(csv_header), &delim)
          : 0;
      if (0 != vol && 1 < total) { /* squared log returns in percent squared */
        libxs_predict_t* const returns = libxs_predict_create(nseries, 1);
        double prev[STOCK_MAXCOLS], run[STOCK_MAXCOLS] = { 0 };
        ret = (double*)malloc((size_t)(total - 1) * nseries * sizeof(double));
        lev = (double*)malloc((size_t)total * nseries * sizeof(double));
        libxs_predict_get(source, 0, prev, NULL);
        for (t = 1; NULL != returns && NULL != ret && NULL != lev && t < total; ++t) {
          const int u = t - 1, nrun = LIBXS_MIN(u, VOLLEVEL);
          double vals[STOCK_MAXCOLS], r2[STOCK_MAXCOLS];
          libxs_predict_get(source, t, vals, NULL);
          for (s = 0; s < nseries; ++s) {
            const double r = 100.0 * log(vals[s] / prev[s]);
            const size_t i = (size_t)u * nseries + s;
            /* no days before (the first): the day itself, or one where it did not move */
            lev[i] = (0 < nrun && 0 < run[s]) ? run[s] / nrun : ((0 < r * r) ? r * r : 1.0);
            ret[i] = r;
            r2[s] = r * r / lev[i];
            run[s] += r * r;
            if (VOLLEVEL <= u) {
              const double old = ret[(size_t)(u - VOLLEVEL) * nseries + s];
              run[s] -= old * old;
            }
            prev[s] = vals[s];
          }
          libxs_predict_push(NULL, returns, r2, r2);
        }
        for (s = 0; NULL != lev && s < nseries; ++s) { /* the level of the forecast past the end */
          lev[(size_t)(total - 1) * nseries + s] = run[s] / LIBXS_MAX(LIBXS_MIN(total - 1, VOLLEVEL), 1);
        }
        libxs_predict_destroy(source);
        source = returns;
        total = (NULL != returns && NULL != ret && NULL != lev) ? (total - 1) : 0;
      }
      if (0 < total) {
        const int train_end = LIBXS_MAX(
          (int)(total * split + 0.5), WINDOW + 1);
        char names_buf[STOCK_MAXCOLS][32];
        const char (*names)[32] = (const char (*)[32])names_buf;
        { char sep[2];
          sep[0] = delim; sep[1] = '\0';
          for (s = 0; s < nseries; ++s) {
            int len = 0;
            const char* tok = libxs_strtoken(csv_header, sep, cols[s], &len);
            if (NULL != tok && len > 0 && len < 32) {
              memcpy(names_buf[s], tok, (size_t)len);
              names_buf[s][len] = '\0';
            }
            else {
              LIBXS_SNPRINTF(names_buf[s], 32, "%d", cols[s]);
            }
          }
        }
        fprintf(stdout, "Loaded %d rows from %s (%d series:",
          total, filename, nseries);
        for (s = 0; s < nseries; ++s) {
          fprintf(stdout, " %s", names[s]);
        }
        fprintf(stdout, ")\n");
        fprintf(stdout, "Window=%d, Horizon=%d, Train=%d, Test=%d\n",
          WINDOW, HORIZON, train_end - WINDOW, total - train_end);
        evaluate_still(source, total, train_end, nseries, ret, lev, names);
        { libxs_predict_t** split_m = (libxs_predict_t**)calloc(
            (size_t)nseries, sizeof(*split_m));
          libxs_predict_t** full_m = (libxs_predict_t**)calloc(
            (size_t)nseries, sizeof(*full_m));
          int ok = 1;
          if (NULL != split_m && NULL != full_m) {
            for (s = 0; s < nseries; ++s) {
              split_m[s] = libxs_predict_create(ninputs, HORIZON);
              full_m[s] = libxs_predict_create(ninputs, HORIZON);
              if (NULL != split_m[s] && NULL != full_m[s]) {
                libxs_predict_set_mode(split_m[s], LIBXS_PREDICT_TEMPORAL);
                libxs_predict_set_diff(split_m[s], (0 != vol) ? -1 : 0);
                libxs_predict_set_series(split_m[s], nseries, WINDOW);
                if (0 != vol) { /* the mean of a variance, and the last squared return is no forecast of it */
                  libxs_predict_set_central(split_m[s], 2);
                  libxs_predict_set_series_persist(split_m[s], 0);
                }
                libxs_predict_set_target(split_m[s], s);
                libxs_predict_set_decompose(split_m[s], decompose);
                if (0.0 != consistency) libxs_predict_set_consistency(split_m[s], consistency);
                libxs_predict_set_mode(full_m[s], LIBXS_PREDICT_TEMPORAL);
                libxs_predict_set_diff(full_m[s], (0 != vol) ? -1 : 0);
                libxs_predict_set_series(full_m[s], nseries, WINDOW);
                if (0 != vol) { /* the mean of a variance, and the last squared return is no forecast of it */
                  libxs_predict_set_central(full_m[s], 2);
                  libxs_predict_set_series_persist(full_m[s], 0);
                }
                libxs_predict_set_target(full_m[s], s);
                libxs_predict_set_decompose(full_m[s], decompose);
                if (0.0 != consistency) libxs_predict_set_consistency(full_m[s], consistency);
                for (t = 0; t < total; ++t) {
                  double vals[STOCK_MAXCOLS];
                  libxs_predict_get(source, t, vals, NULL);
                  if (t < train_end) {
                    libxs_predict_push(NULL, split_m[s], vals, NULL);
                  }
                  libxs_predict_push(NULL, full_m[s], vals, NULL);
                }
                if (EXIT_SUCCESS != libxs_predict_build(split_m[s], 0, 2, quality)) {
                  ok = 0;
                }
                if (EXIT_SUCCESS != libxs_predict_build(full_m[s], 0, 2, quality)) {
                  ok = 0;
                }
              }
              else {
                ok = 0;
              }
            }
            if (0 != ok) {
              libxs_predict_query_t qi;
              LIBXS_MEMZERO(&qi);
              libxs_predict_query(split_m[0], &qi);
              fprintf(stdout, "Built: %d clusters, %.1fx compression,"
                " order=%d, diff=%d\n",
                qi.nclusters, qi.compression, qi.order, qi.diff_order);
              { const char* const dname = (LIBXS_PREDICT_SPREAD == decompose) ? "SPREAD"
                  : ((LIBXS_PREDICT_PCA == decompose) ? "PCA"
                  : ((LIBXS_PREDICT_HKNN == decompose) ? "hKNN"
                  : ((LIBXS_PREDICT_RF == decompose) ? "RF" : "RAW")));
                fprintf(stdout, "\n--- %s decomposition ---\n", dname);
                evaluate_forecast(
                  (const libxs_predict_t* const*)split_m,
                  (const libxs_predict_t* const*)full_m,
                  source, total, train_end, nseries, 1, ret, lev, names, dname);
              }
              result = EXIT_SUCCESS;
            }
            for (s = 0; s < nseries; ++s) {
              if (NULL != split_m[s]) libxs_predict_destroy(split_m[s]);
              if (NULL != full_m[s]) libxs_predict_destroy(full_m[s]);
            }
          }
          free(split_m);
          free(full_m);
        }
        { libxs_predict_t** split_m = (libxs_predict_t**)calloc(
            (size_t)nseries, sizeof(*split_m));
          libxs_predict_t** full_m = (libxs_predict_t**)calloc(
            (size_t)nseries, sizeof(*full_m));
          int ok = 1;
          if (NULL != split_m && NULL != full_m) {
            for (s = 0; s < nseries; ++s) {
              split_m[s] = libxs_predict_create(ninputs, HORIZON);
              full_m[s] = libxs_predict_create(ninputs, HORIZON);
              if (NULL != split_m[s] && NULL != full_m[s]) {
                libxs_predict_set_mode(split_m[s], LIBXS_PREDICT_TEMPORAL);
                libxs_predict_set_diff(split_m[s], (0 != vol) ? -1 : 0);
                libxs_predict_set_series(split_m[s], nseries, WINDOW);
                if (0 != vol) { /* the mean of a variance, and the last squared return is no forecast of it */
                  libxs_predict_set_central(split_m[s], 2);
                  libxs_predict_set_series_persist(split_m[s], 0);
                }
                libxs_predict_set_target(split_m[s], s);
                if (0 <= decompose_arg) {
                  libxs_predict_set_decompose(split_m[s], decompose_arg);
                }
                libxs_predict_set_mode(full_m[s], LIBXS_PREDICT_TEMPORAL);
                libxs_predict_set_diff(full_m[s], (0 != vol) ? -1 : 0);
                libxs_predict_set_series(full_m[s], nseries, WINDOW);
                if (0 != vol) { /* the mean of a variance, and the last squared return is no forecast of it */
                  libxs_predict_set_central(full_m[s], 2);
                  libxs_predict_set_series_persist(full_m[s], 0);
                }
                libxs_predict_set_target(full_m[s], s);
                if (0 <= decompose_arg) {
                  libxs_predict_set_decompose(full_m[s], decompose_arg);
                }
                for (t = 0; t < total; ++t) {
                  double vals[STOCK_MAXCOLS];
                  libxs_predict_get(source, t, vals, NULL);
                  if (t < train_end) {
                    libxs_predict_push(NULL, split_m[s], vals, NULL);
                  }
                  libxs_predict_push(NULL, full_m[s], vals, NULL);
                }
                if (EXIT_SUCCESS != libxs_predict_build(split_m[s], 0, 2, quality)) {
                  ok = 0;
                }
                if (EXIT_SUCCESS != libxs_predict_build(full_m[s], 0, 2, quality)) {
                  ok = 0;
                }
              }
              else {
                ok = 0;
              }
            }
            if (0 != ok) {
              fprintf(stdout, "\n--- RAW concatenation (baseline) ---\n");
              evaluate_forecast(
                (const libxs_predict_t* const*)split_m,
                (const libxs_predict_t* const*)full_m,
                source, total, train_end, nseries, 1, ret, lev, names, "RAW");
            }
            for (s = 0; s < nseries; ++s) {
              if (NULL != split_m[s]) libxs_predict_destroy(split_m[s]);
              if (NULL != full_m[s]) libxs_predict_destroy(full_m[s]);
            }
          }
          free(split_m);
          free(full_m);
        }
        { libxs_predict_t** split_m = (libxs_predict_t**)calloc(
            (size_t)nseries, sizeof(*split_m));
          libxs_predict_t** full_m = (libxs_predict_t**)calloc(
            (size_t)nseries, sizeof(*full_m));
          int ok = 1;
          if (NULL != split_m && NULL != full_m) {
            for (s = 0; s < nseries; ++s) {
              split_m[s] = libxs_predict_create(WINDOW, HORIZON);
              full_m[s] = libxs_predict_create(WINDOW, HORIZON);
              if (NULL != split_m[s] && NULL != full_m[s]) {
                libxs_predict_set_mode(split_m[s], LIBXS_PREDICT_TEMPORAL);
                libxs_predict_set_diff(split_m[s], (0 != vol) ? -1 : 0);
                libxs_predict_set_series(split_m[s], 1, WINDOW);
                if (0 != vol) { /* the mean of a variance, and the last squared return is no forecast of it */
                  libxs_predict_set_central(split_m[s], 2);
                  libxs_predict_set_series_persist(split_m[s], 0);
                }
                if (0 <= decompose_arg) {
                  libxs_predict_set_decompose(split_m[s], decompose_arg);
                }
                libxs_predict_set_mode(full_m[s], LIBXS_PREDICT_TEMPORAL);
                libxs_predict_set_diff(full_m[s], (0 != vol) ? -1 : 0);
                libxs_predict_set_series(full_m[s], 1, WINDOW);
                if (0 != vol) { /* the mean of a variance, and the last squared return is no forecast of it */
                  libxs_predict_set_central(full_m[s], 2);
                  libxs_predict_set_series_persist(full_m[s], 0);
                }
                if (0 <= decompose_arg) {
                  libxs_predict_set_decompose(full_m[s], decompose_arg);
                }
                for (t = 0; t < total; ++t) {
                  double vals[STOCK_MAXCOLS];
                  libxs_predict_get(source, t, vals, NULL);
                  if (t < train_end) {
                    libxs_predict_push(NULL, split_m[s], &vals[s], NULL);
                  }
                  libxs_predict_push(NULL, full_m[s], &vals[s], NULL);
                }
                if (EXIT_SUCCESS != libxs_predict_build(split_m[s], 0, 2, quality)) {
                  ok = 0;
                }
                if (EXIT_SUCCESS != libxs_predict_build(full_m[s], 0, 2, quality)) {
                  ok = 0;
                }
              }
              else {
                ok = 0;
              }
            }
            if (0 != ok) {
              fprintf(stdout, "\n--- Single-series (independent) ---\n");
              evaluate_forecast(
                (const libxs_predict_t* const*)split_m,
                (const libxs_predict_t* const*)full_m,
                source, total, train_end, nseries, 0, ret, lev, names, "single");
            }
            for (s = 0; s < nseries; ++s) {
              if (NULL != split_m[s]) libxs_predict_destroy(split_m[s]);
              if (NULL != full_m[s]) libxs_predict_destroy(full_m[s]);
            }
          }
          free(split_m);
          free(full_m);
        }
      }
      else {
        fprintf(stderr, "Failed to load data from %s\n", filename);
      }
      if (NULL != source) libxs_predict_destroy(source);
      free(ret);
      free(lev);
      }
    }
  }

  libxs_finalize();

  return result;
}


static void build_inputs(const libxs_predict_t* source,
  int t, int series, int nseries, double* inputs)
{
  int i;
  if (series < 0) {
    int si;
    for (si = 0; si < nseries; ++si) {
      for (i = 0; i < WINDOW; ++i) {
        double vals[STOCK_MAXCOLS];
        libxs_predict_get(source, t - WINDOW + i, vals, NULL);
        inputs[si * WINDOW + i] = vals[si];
      }
    }
  }
  else {
    for (i = 0; i < WINDOW; ++i) {
      double vals[STOCK_MAXCOLS];
      libxs_predict_get(source, t - WINDOW + i, vals, NULL);
      inputs[i] = vals[series];
    }
  }
}


/* The values of day t as the series holds them, times their level (vol). */
static void get_values(const libxs_predict_t* source, int t, int nseries,
  const double* lev, double* vals)
{
  int s;
  libxs_predict_get(source, t, vals, NULL);
  for (s = 0; NULL != lev && s < nseries; ++s) vals[s] *= lev[(size_t)t * nseries + s];
}


static void evaluate_forecast(
  const libxs_predict_t* const split_models[],
  const libxs_predict_t* const full_models[],
  const libxs_predict_t* source, int total, int train_end,
  int nseries, int joint, const double* ret, const double* lev,
  const char (*names)[32], const char* label)
{
  /* the variance over the whole horizon, the sum of the steps */
  horizon_t hz[STOCK_MAXCOLS];
  double sum_err[STOCK_MAXCOLS][HORIZON] = {{ 0 }};
  double max_err[STOCK_MAXCOLS][HORIZON] = {{ 0 }};
  double forecast[STOCK_MAXCOLS][HORIZON];
  /* direction: the forecast and the price both move away from the last price */
  int nmove[STOCK_MAXCOLS][HORIZON] = {{ 0 }}, nhit[STOCK_MAXCOLS][HORIZON] = {{ 0 }};
  double sum_conf = 0, fc_conf = 0;
  int neval = 0, h, s, t;
  memset(hz, 0, sizeof(hz));
  for (t = train_end; t <= total - HORIZON; ++t) {
    double inputs[STOCK_MAXCOLS * WINDOW], outputs[HORIZON];
    libxs_predict_info_t info;
    for (s = 0; s < nseries; ++s) {
      double fsum = 0, asum = 0, move = 0;
      build_inputs(source, t, (0 != joint) ? -1 : s, nseries, inputs);
      libxs_predict_eval(NULL, split_models[s], inputs, outputs, &info, 1);
      for (h = 0; h < HORIZON; ++h) {
        double vals[STOCK_MAXCOLS], last[STOCK_MAXCOLS], actual;
        get_values(source, t + h, nseries, lev, vals);
        get_values(source, t - 1, nseries, lev, last);
        if (NULL != lev) outputs[h] *= lev[(size_t)t * nseries + s];
        actual = vals[s];
        fsum += outputs[h];
        asum += actual;
        if (NULL != ret) move += ret[(size_t)(t + h) * nseries + s];
        if (NULL == ret) {
          char tag[64];
          LIBXS_SNPRINTF(tag, sizeof(tag), "%s:%s", label, names[s]);
          predict_error(tag, t, h + 1, outputs[h] - actual);
        }
        { const double err = LIBXS_FABS(outputs[h] - actual);
          const double up = outputs[h] - last[s], move = actual - last[s];
          sum_err[s][h] += err;
          if (err > max_err[s][h]) max_err[s][h] = err;
          if (0 != up && 0 != move) {
            ++nmove[s][h];
            if ((0 < up) == (0 < move)) ++nhit[s][h];
          }
        }
      }
      horizon_add(&hz[s], fsum, asum, move);
      if (NULL != ret) { /* the variance over the horizon, one line per window */
        char tag[64];
        LIBXS_SNPRINTF(tag, sizeof(tag), "%s:%s", label, names[s]);
        predict_forecast(tag, t, HORIZON, fsum, asum);
      }
      if (0 == s) sum_conf += info.confidence[0];
    }
    ++neval;
  }
  for (s = 0; s < nseries; ++s) {
    double inputs[STOCK_MAXCOLS * WINDOW];
    libxs_predict_info_t info;
    build_inputs(source, total, (0 != joint) ? -1 : s, nseries, inputs);
    libxs_predict_eval(NULL, full_models[s], inputs, forecast[s], &info, 1);
    for (h = 0; NULL != lev && h < HORIZON; ++h) forecast[s][h] *= lev[(size_t)total * nseries + s];
    fc_conf = info.confidence[0];
  }
  if (0 < neval) {
    fprintf(stdout, "Quality (%d windows) and forecast (confidence %.3f):\n",
      neval, fc_conf);
    fprintf(stdout, "  step");
    for (s = 0; s < nseries; ++s) {
      fprintf(stdout, "   avg-err   max-err  %6s", names[s]);
    }
    fprintf(stdout, "\n");
    for (h = 0; h < HORIZON; ++h) {
      fprintf(stdout, "  t+%-2d", h + 1);
      for (s = 0; s < nseries; ++s) {
        fprintf(stdout, "  %8.4f  %8.4f  %8.4f",
          sum_err[s][h] / neval, max_err[s][h], forecast[s][h]);
      }
      fprintf(stdout, "\n");
    }
    fprintf(stdout, "  avg confidence: %.3f\n", sum_conf / neval);
    if (NULL != ret) {
      horizon_print("horizon", nseries, neval, hz, names);
    }
    else {
      /* the share of right directions, where the forecast and the price both moved (of how many) */
      fprintf(stdout, "  direction");
      for (s = 0; s < nseries; ++s) fprintf(stdout, "  %16s", names[s]);
      fprintf(stdout, "\n");
      for (h = 0; h < HORIZON; ++h) {
        fprintf(stdout, "  t+%-7d", h + 1);
        for (s = 0; s < nseries; ++s) {
          if (0 < nmove[s][h]) {
            fprintf(stdout, "  %6.1f%% of %6d", 100.0 * nhit[s][h] / nmove[s][h], nmove[s][h]);
          }
          else fprintf(stdout, "  %16s", "no move");
        }
        fprintf(stdout, "\n");
      }
    }
  }
}


/* The forecast of no change, the last price for every step: the one to beat. */
static void evaluate_still(const libxs_predict_t* source, int total,
  int train_end, int nseries, const double* ret, const double* lev,
  const char (*names)[32])
{
  double sum_err[STOCK_MAXCOLS][HORIZON] = {{ 0 }};
  /* horizon variance: the last value for every step, and the window's mean */
  horizon_t last_hz[STOCK_MAXCOLS], mean_hz[STOCK_MAXCOLS];
  int neval = 0, h, i, s, t;
  memset(last_hz, 0, sizeof(last_hz));
  memset(mean_hz, 0, sizeof(mean_hz));
  for (t = train_end; t <= total - HORIZON; ++t) {
    double last[STOCK_MAXCOLS], vals[STOCK_MAXCOLS];
    double asum[STOCK_MAXCOLS] = { 0 }, wsum[STOCK_MAXCOLS] = { 0 };
    double move[STOCK_MAXCOLS] = { 0 };
    get_values(source, t - 1, nseries, lev, last);
    for (h = 0; h < HORIZON; ++h) {
      get_values(source, t + h, nseries, lev, vals);
      for (s = 0; s < nseries; ++s) {
        sum_err[s][h] += LIBXS_FABS(vals[s] - last[s]);
        if (NULL == ret) {
          char tag[64];
          LIBXS_SNPRINTF(tag, sizeof(tag), "nochange:%s", names[s]);
          predict_error(tag, t, h + 1, last[s] - vals[s]);
        }
        asum[s] += vals[s];
        if (NULL != ret) move[s] += ret[(size_t)(t + h) * nseries + s];
      }
    }
    for (i = 0; i < WINDOW; ++i) {
      get_values(source, t - WINDOW + i, nseries, lev, vals);
      for (s = 0; s < nseries; ++s) wsum[s] += vals[s];
    }
    for (s = 0; s < nseries; ++s) {
      horizon_add(&last_hz[s], HORIZON * last[s], asum[s], move[s]);
      horizon_add(&mean_hz[s], HORIZON * wsum[s] / WINDOW, asum[s], move[s]);
      if (NULL != ret) {
        char tag[64];
        LIBXS_SNPRINTF(tag, sizeof(tag), "last:%s", names[s]);
        predict_forecast(tag, t, HORIZON, HORIZON * last[s], asum[s]);
        LIBXS_SNPRINTF(tag, sizeof(tag), "mean:%s", names[s]);
        predict_forecast(tag, t, HORIZON, HORIZON * wsum[s] / WINDOW, asum[s]);
      }
    }
    ++neval;
  }
  if (0 < neval) {
    fprintf(stdout, "\n--- No change (last value) ---\n");
    fprintf(stdout, "Quality (%d windows), avg-err:\n", neval);
    fprintf(stdout, "  step");
    for (s = 0; s < nseries; ++s) fprintf(stdout, "  %8s", names[s]);
    fprintf(stdout, "\n");
    for (h = 0; h < HORIZON; ++h) {
      fprintf(stdout, "  t+%-2d", h + 1);
      for (s = 0; s < nseries; ++s) fprintf(stdout, "  %8.4f", sum_err[s][h] / neval);
      fprintf(stdout, "\n");
    }
    if (NULL != ret) {
      horizon_print("horizon, last value", nseries, neval, last_hz, names);
      horizon_print("horizon, window mean", nseries, neval, mean_hz, names);
    }
  }
}


/**
 * Squared error and QLIKE (Patton 2011) of a variance forecast over the horizon,
 * and the price interval it implies: the horizon's log return move taken as
 * zero-mean, inside +-z times the forecast's root, which is last price times
 * exp(+-z sqrt(forecast) / 100). Scored by coverage, width, and the interval
 * score (Gneiting and Raftery 2007), which charges a miss 2/alpha its excess.
 */
static void horizon_add(horizon_t* hz, double forecast, double actual, double move)
{
  static const double level[2] = { 0.8, 0.95 };
  static const double z[2] = { 1.2815515655446004, 1.959963984540054 };
  const double root = sqrt(LIBXS_MAX(forecast, 0.0));
  int i;
  hz->sq += (forecast - actual) * (forecast - actual);
  if (0 < forecast && 0 < actual) {
    const double ratio = actual / forecast;
    hz->ql += ratio - log(ratio) - 1;
  }
  else ++hz->nbad;
  for (i = 0; i < 2; ++i) {
    const double half = z[i] * root, miss = LIBXS_FABS(move) - half;
    if (0 >= miss) hz->cover[i] += 1;
    hz->width[i] += 2 * half;
    hz->score[i] += 2 * half + ((0 < miss) ? (2 / (1 - level[i]) * miss) : 0);
  }
}


static void horizon_print(const char* label, int nseries, int neval,
  const horizon_t hz[], const char (*names)[32])
{
  int s;
  fprintf(stdout, "  %s (%d steps):", label, HORIZON);
  for (s = 0; s < nseries; ++s) {
    fprintf(stdout, "  %s MSE %.2f QLIKE %.4f", names[s], hz[s].sq / neval,
      (hz[s].nbad < neval) ? hz[s].ql / (neval - hz[s].nbad) : 0.0);
    if (0 < hz[s].nbad) fprintf(stdout, " (%d not positive)", hz[s].nbad);
  }
  fprintf(stdout, "\n    interval 80%%/95%%:");
  for (s = 0; s < nseries; ++s) {
    fprintf(stdout, "  %s cover %.1f%%/%.1f%% width %.2f/%.2f score %.2f/%.2f", names[s],
      100.0 * hz[s].cover[0] / neval, 100.0 * hz[s].cover[1] / neval,
      hz[s].width[0] / neval, hz[s].width[1] / neval,
      hz[s].score[0] / neval, hz[s].score[1] / neval);
  }
  fprintf(stdout, "\n");
}
