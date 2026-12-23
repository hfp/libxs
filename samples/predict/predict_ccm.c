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

#include "predict_args.h"

#define CCM_MAXLEN 100000
#define CCM_MAXE 16
#define CCM_NLIB 8
#define CCM_NREP 4


/* Convergent cross mapping (Sugihara et al., Science 2012). The history of Y,
 * as a window of E lagged values, is a shadow of the system that drives Y. If
 * X drives Y, the shadow carries X too, and the nearest windows of Y estimate X
 * the better the more windows there are: "Y xmap X" converges. Here the nearest
 * windows are the library's neighbours, the library grows over the first half
 * of the series and the second half is predicted. */
static double ccm_skill(const double* src, const double* dst, int n, int E,
  int tau, int nlib, int rep, int* ncount)
{
  const int first = (E - 1) * tau, half = first + (n - first) / 2;
  const int avail = half - first, stride = (0 < nlib) ? avail / nlib : 0;
  double result = 0;
  *ncount = 0;
  if (0 < stride && rep < stride) {
    libxs_predict_t* const model = libxs_predict_create(E, 1);
    if (NULL != model) {
      double in[CCM_MAXE], out, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
      int i, j, t, m = 0;
      libxs_predict_set_mode(model, LIBXS_PREDICT_CLASSIFY);
      libxs_predict_set_central(model, 2);
      libxs_predict_set_neighbors(model, E + 1);
      for (i = 0; i < nlib; ++i) {
        t = first + rep + i * stride;
        for (j = 0; j < E; ++j) in[j] = src[t - j * tau];
        out = dst[t];
        libxs_predict_push(NULL, model, in, &out);
      }
      if (EXIT_SUCCESS == libxs_predict_build(model, 0, 0, 0)) {
        for (t = half; t < n; ++t) {
          double y = 0;
          for (j = 0; j < E; ++j) in[j] = src[t - j * tau];
          libxs_predict_eval(NULL, model, in, &y, NULL, 0);
          sx += y; sy += dst[t];
          sxx += y * y; syy += dst[t] * dst[t]; sxy += y * dst[t];
          ++m;
        }
      }
      libxs_predict_destroy(model);
      if (1 < m) {
        const double vx = sxx - sx * sx / m, vy = syy - sy * sy / m;
        const double cov = sxy - sx * sy / m;
        result = (0 < vx && 0 < vy) ? cov / sqrt(vx * vy) : 0;
        *ncount = m;
      }
    }
  }
  return result;
}


/* Reads two numeric columns (0-based, header and other rows skipped). */
static int ccm_load(const char* filename, int colx, int coly,
  double* x, double* y)
{
  int n = 0;
  FILE* const file = fopen(filename, "r");
  if (NULL != file) {
    char line[4096];
    while (n < CCM_MAXLEN && NULL != fgets(line, (int)sizeof(line), file)) {
      char *p = line, *end;
      double vx = 0, vy = 0;
      int col = 0, got = 0;
      while ('\0' != *p && 2 > got) {
        if (col == colx || col == coly) {
          const double v = strtod(p, &end);
          if (end == p) break;
          if (col == colx) vx = v;
          if (col == coly) vy = v;
          got += (colx == coly) ? 2 : 1;
          p = end;
        }
        while ('\0' != *p && ',' != *p) ++p;
        if (',' == *p) ++p;
        ++col;
      }
      if (2 == got) {
        x[n] = vx; y[n] = vy; ++n;
      }
    }
    fclose(file);
  }
  return n;
}


/* X(t+1) = X(t) (rx - rx X(t) - bxy Y(t)), likewise Y with byx X(t). */
static void ccm_logistic(double bxy, double byx, int n, double* x, double* y)
{
  int t;
  x[0] = 0.4; y[0] = 0.2;
  for (t = 1; t < n; ++t) {
    x[t] = x[t - 1] * (3.8 - 3.8 * x[t - 1] - bxy * y[t - 1]);
    y[t] = y[t - 1] * (3.5 - 3.5 * y[t - 1] - byx * x[t - 1]);
  }
}


static void ccm_table(const char* title, const char* xname, const char* yname,
  const double* x, const double* y, int n, int E, int tau)
{
  const int avail = (n - (E - 1) * tau) / 2;
  int i, lib[CCM_NLIB], nl = 0;
  double rho_x[CCM_NLIB], rho_y[CCM_NLIB];
  fprintf(stdout, "\n--- %s (E=%i, tau=%i, %i points) ---\n", title, E, tau, n);
  fprintf(stdout, "  library  %5s xmap %-5s  %5s xmap %-5s  (correlation)\n",
    yname, xname, xname, yname);
  for (i = 0; i < CCM_NLIB; ++i) {
    const int L = (int)(10.0 * pow(avail / 10.0, (double)i / (CCM_NLIB - 1)) + 0.5);
    if (0 == nl || L > lib[nl - 1]) lib[nl++] = L;
  }
  for (i = 0; i < nl; ++i) {
    double sx = 0, sy = 0;
    int r, nr = 0, m;
    for (r = 0; r < CCM_NREP; ++r) {
      const double a = ccm_skill(y, x, n, E, tau, lib[i], r, &m);
      const double b = ccm_skill(x, y, n, E, tau, lib[i], r, &m);
      if (0 < m) { sx += a; sy += b; ++nr; }
    }
    rho_x[i] = (0 < nr) ? sx / nr : 0;
    rho_y[i] = (0 < nr) ? sy / nr : 0;
    fprintf(stdout, "  %7i  %16.3f  %16.3f\n", lib[i], rho_x[i], rho_y[i]);
  }
  if (1 < nl) {
    fprintf(stdout, "  %s drives %s: %s xmap %s rises %+.3f (%.3f -> %.3f)\n",
      xname, yname, yname, xname, rho_x[nl - 1] - rho_x[0], rho_x[0], rho_x[nl - 1]);
    fprintf(stdout, "  %s drives %s: %s xmap %s rises %+.3f (%.3f -> %.3f)\n",
      yname, xname, xname, yname, rho_y[nl - 1] - rho_y[0], rho_y[0], rho_y[nl - 1]);
  }
}


int main(int argc, char* argv[])
{
  const char* const filename = (1 < argc && 0 == predict_isnum(argv[1])) ? argv[1] : NULL;
  const int base = (NULL != filename) ? 4 : 1;
  const int colx = (NULL != filename && 2 < argc) ? atoi(argv[2]) : 0;
  const int coly = (NULL != filename && 3 < argc) ? atoi(argv[3]) : 1;
  const int E = (base < argc) ? atoi(argv[base]) : 2;
  const int tau = (base + 1 < argc) ? atoi(argv[base + 1]) : 1;
  const int nsyn = (base + 2 < argc) ? atoi(argv[base + 2]) : 1000;
  double* const x = (double*)malloc(CCM_MAXLEN * sizeof(double));
  double* const y = (double*)malloc(CCM_MAXLEN * sizeof(double));
  int result = EXIT_FAILURE;

  libxs_init();
  if (NULL == x || NULL == y || 1 > E || CCM_MAXE < E || 1 > tau
    || 0 > colx || 0 > coly || colx == coly
    || (NULL == filename && (100 > nsyn || CCM_MAXLEN < nsyn)))
  {
    fprintf(stdout,
      "Usage: %s [csvfile colx coly] [E] [tau] [n]\n"
      "  Convergent cross mapping with the library's nearest neighbours:\n"
      "  windows of E values, tau apart, of one series estimate the other.\n"
      "  A skill that grows with the library says the estimated series\n"
      "  drives the one whose windows are read.\n"
      "  Without a file: two coupled logistic maps of n points, once with\n"
      "  both couplings and once with X driving Y only.\n"
      "  colx, coly: 0-based CSV columns (rows that do not parse are skipped).\n",
      argv[0]);
  }
  else if (NULL == filename) {
    ccm_logistic(0.02, 0.1, nsyn, x, y);
    ccm_table("coupled logistic maps, X->Y 0.1 and Y->X 0.02",
      "X", "Y", x, y, nsyn, E, tau);
    ccm_logistic(0.0, 0.1, nsyn, x, y);
    ccm_table("coupled logistic maps, X->Y 0.1 only",
      "X", "Y", x, y, nsyn, E, tau);
    result = EXIT_SUCCESS;
  }
  else {
    const int n = ccm_load(filename, colx, coly, x, y);
    if ((E - 1) * tau + 40 < n) {
      char xname[16], yname[16];
      sprintf(xname, "col%i", colx);
      sprintf(yname, "col%i", coly);
      ccm_table(filename, xname, yname, x, y, n, E, tau);
      result = EXIT_SUCCESS;
    }
    else {
      fprintf(stderr, "ERROR: %s gave %i rows of columns %i and %i\n",
        filename, n, colx, coly);
    }
  }
  free(x);
  free(y);
  return result;
}
