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
#define CCM_MAXE 8
#define CCM_NLIB 8
#define CCM_NREP 4
#define CCM_NSURR 99


/* Correlation of the library's estimate and the truth: windows of E values,
 * tau apart, of src at nlib times lib0 + i * stride are the library, dst tp
 * steps later the output; times q0 <= t < q1 are queried. */
static double ccm_rho(const double* src, const double* dst, int E, int tau,
  int tp, int lib0, int nlib, int stride, int q0, int q1, int* ncount)
{
  libxs_predict_t* const model = libxs_predict_create(E, 1);
  double result = 0;
  *ncount = 0;
  if (NULL != model) {
    double in[CCM_MAXE], out, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    int i, j, t, m = 0;
    libxs_predict_set_mode(model, LIBXS_PREDICT_CLASSIFY);
    libxs_predict_set_central(model, 2);
    libxs_predict_set_neighbors(model, E + 1);
    for (i = 0; i < nlib; ++i) {
      t = lib0 + i * stride;
      for (j = 0; j < E; ++j) in[j] = src[t - j * tau];
      out = dst[t + tp];
      libxs_predict_push(NULL, model, in, &out);
    }
    if (EXIT_SUCCESS == libxs_predict_build(model, 0, 0, 0)) {
      for (t = q0; t < q1; ++t) {
        double v = 0;
        const double w = dst[t + tp];
        for (j = 0; j < E; ++j) in[j] = src[t - j * tau];
        libxs_predict_eval(NULL, model, in, &v, NULL, 0);
        sx += v; sy += w;
        sxx += v * v; syy += w * w; sxy += v * w;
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
  return result;
}


/* Convergent cross mapping (Sugihara et al., Science 2012). The history of Y,
 * as a window of E lagged values, is a shadow of the system that drives Y. If
 * X drives Y, the shadow carries X too, and the nearest windows of Y estimate X
 * the better the more windows there are: "Y xmap X" converges. The library is
 * nlib windows spread over the first half (offset rep), the second half is
 * estimated. */
static double ccm_skill(const double* src, const double* dst, int n, int E,
  int tau, int nlib, int rep, int* ncount)
{
  const int first = (E - 1) * tau, half = first + (n - first) / 2;
  const int stride = (0 < nlib) ? (half - first) / nlib : 0;
  double result = 0;
  *ncount = 0;
  if (0 < stride && rep < stride) {
    result = ccm_rho(src, dst, E, tau, 0, first + rep, nlib, stride,
      half, n, ncount);
  }
  return result;
}


/* E and tau by how well the windows of src forecast src one step ahead
 * (simplex projection), within the first half only: two thirds of it are the
 * library, the rest is forecast. A larger window must gain 0.001 to win. E
 * starts at 2: one value may forecast its own series best, but it cannot be
 * the shadow of another. A fixed E or tau (non-zero) is kept. */
static double ccm_choose(const double* src, int n, int* E, int* tau)
{
  static const int taus[] = { 1, 2, 3, 4, 6, 8, 12, 24 };
  const int ntaus = (int)(sizeof(taus) / sizeof(*taus));
  const int efix = *E, tfix = *tau;
  double best = -2;
  int e, k, m;
  for (e = 2; e <= CCM_MAXE; ++e) {
    if (0 != efix && e != efix) continue;
    for (k = 0; k < ntaus; ++k) {
      const int t = (0 != tfix) ? tfix : taus[k];
      const int first = (e - 1) * t, half = first + (n - first) / 2;
      const int cut = first + 2 * (half - first) / 3;
      if (0 != tfix && 0 < k) break;
      if (first <= n / 20 && first + 20 < cut && cut + 20 < half) {
        const double r = ccm_rho(src, src, e, t, 1, first, cut - first, 1,
          cut, half - 1, &m);
        if (0 < m && r > best + 0.001) {
          best = r; *E = e; *tau = t;
        }
      }
    }
  }
  return best;
}


/* Skill at the whole library against the same skill for dst shifted in time
 * (cyclically, by 10% to 90% of its length): a shift keeps what each series
 * holds on its own, periods included, and loses only their alignment. */
static double ccm_surrogate(const double* src, const double* dst, int n,
  int E, int tau, int nlib, double rho, double* q95)
{
  double* const shifted = (double*)malloc((size_t)n * sizeof(double));
  double null[CCM_NSURR], result = 1;
  unsigned int state = 2463534242U;
  int i, j, m, nge = 0;
  *q95 = 0;
  if (NULL != shifted) {
    for (i = 0; i < CCM_NSURR; ++i) {
      int s;
      state ^= state << 13; state ^= state >> 17; state ^= state << 5;
      s = n / 10 + (int)(state % (unsigned int)(n - 2 * (n / 10)));
      for (j = 0; j < n; ++j) shifted[j] = dst[(j + s) % n];
      null[i] = ccm_skill(src, shifted, n, E, tau, nlib, 0, &m);
      if (null[i] >= rho) ++nge;
    }
    for (i = 1; i < CCM_NSURR; ++i) {
      const double v = null[i];
      for (j = i; 0 < j && null[j - 1] > v; --j) null[j] = null[j - 1];
      null[j] = v;
    }
    *q95 = null[(95 * CCM_NSURR) / 100];
    result = (double)(1 + nge) / (1 + CCM_NSURR);
    free(shifted);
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


/* Prices into squared daily log returns (percent squared), in place: one fewer. */
static int ccm_squared(double* v, int n)
{
  int t;
  for (t = 0; t + 1 < n; ++t) {
    const double r = (0 < v[t] && 0 < v[t + 1]) ? 100.0 * log(v[t + 1] / v[t]) : 0;
    v[t] = r * r;
  }
  return (0 < n) ? (n - 1) : 0;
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
  const double* x, const double* y, int n, int efix, int tfix)
{
  int E[2], tau[2], d, i, lib[CCM_NLIB], nl = 0, avail;
  double self[2], rho[2][CCM_NLIB];
  E[0] = E[1] = efix; tau[0] = tau[1] = tfix;
  self[0] = ccm_choose(y, n, E + 0, tau + 0);
  self[1] = ccm_choose(x, n, E + 1, tau + 1);
  avail = (n - LIBXS_MAX((E[0] - 1) * tau[0], (E[1] - 1) * tau[1])) / 2;
  fprintf(stdout, "\n--- %s (%i points) ---\n", title, n);
  for (d = 0; d < 2; ++d) {
    fprintf(stdout, "  %s windows: E=%i tau=%i (one-step forecast %.3f%s)\n",
      0 == d ? yname : xname, E[d], tau[d], self[d],
      (0 != efix && 0 != tfix) ? ", as given" : "");
  }
  fprintf(stdout, "  library  %5s xmap %-5s  %5s xmap %-5s  (correlation)\n",
    yname, xname, xname, yname);
  for (i = 0; i < CCM_NLIB; ++i) {
    const int L = (int)(10.0 * pow(avail / 10.0, (double)i / (CCM_NLIB - 1)) + 0.5);
    if (0 == nl || L > lib[nl - 1]) lib[nl++] = L;
  }
  for (i = 0; i < nl; ++i) {
    for (d = 0; d < 2; ++d) {
      double sum = 0;
      int r, nr = 0, m;
      for (r = 0; r < CCM_NREP; ++r) {
        const double a = (0 == d) ? ccm_skill(y, x, n, E[d], tau[d], lib[i], r, &m)
                                  : ccm_skill(x, y, n, E[d], tau[d], lib[i], r, &m);
        if (0 < m) { sum += a; ++nr; }
      }
      rho[d][i] = (0 < nr) ? sum / nr : 0;
    }
    fprintf(stdout, "  %7i  %16.3f  %16.3f\n", lib[i], rho[0][i], rho[1][i]);
  }
  for (d = 0; 1 < nl && d < 2; ++d) {
    const char* const src = (0 == d) ? yname : xname;
    const char* const dst = (0 == d) ? xname : yname;
    const double last = rho[d][nl - 1], rise = last - rho[d][0];
    double q95;
    const double p = (0 == d)
      ? ccm_surrogate(y, x, n, E[d], tau[d], lib[nl - 1], last, &q95)
      : ccm_surrogate(x, y, n, E[d], tau[d], lib[nl - 1], last, &q95);
    fprintf(stdout, "  %s xmap %s %.3f (shifted %s: 95%% %.3f, p %.2f), rises %+.3f -> %s%s drives %s\n",
      src, dst, last, dst, q95, p, rise,
      (0.05 >= p && 0 < rise) ? "" : "no evidence that ", dst, src);
  }
}


int main(int argc, char* argv[])
{
  /* r2 (last): the columns are prices, read as their squared daily log returns */
  const int r2 = (2 < argc && 0 != predict_iskey(argv[argc - 1], "r2")) ? 1 : 0;
  const int nargs = argc - r2;
  const char* const filename = (1 < nargs && 0 == predict_isnum(argv[1])) ? argv[1] : NULL;
  const int base = (NULL != filename) ? 4 : 1;
  const int colx = (NULL != filename && 2 < nargs) ? atoi(argv[2]) : 0;
  const int coly = (NULL != filename && 3 < nargs) ? atoi(argv[3]) : 1;
  const int E = (base < nargs) ? atoi(argv[base]) : 0;
  const int tau = (base + 1 < nargs) ? atoi(argv[base + 1]) : 0;
  const int nsyn = (base + 2 < nargs) ? atoi(argv[base + 2]) : 1000;
  double* const x = (double*)malloc(CCM_MAXLEN * sizeof(double));
  double* const y = (double*)malloc(CCM_MAXLEN * sizeof(double));
  int result = EXIT_FAILURE;

  libxs_init();
  if (NULL == x || NULL == y || 0 > E || CCM_MAXE < E || 0 > tau
    || 0 > colx || 0 > coly || colx == coly
    || (NULL == filename && (100 > nsyn || CCM_MAXLEN < nsyn)))
  {
    fprintf(stdout,
      "Usage: %s [csvfile colx coly] [E] [tau] [n] [r2]\n"
      "  Convergent cross mapping with the library's nearest neighbours:\n"
      "  windows of E values, tau apart, of one series estimate the other.\n"
      "  A skill that grows with the library, and beats the same skill\n"
      "  for the other series shifted in time, says the estimated series\n"
      "  drives the one whose windows are read.\n", argv[0]);
    fprintf(stdout,
      "  E, tau: 0 (default) chooses them per series by how well its\n"
      "  windows forecast it one step ahead.\n"
      "  Without a file: two coupled logistic maps of n points, once with\n"
      "  both couplings and once with X driving Y only.\n"
      "  colx, coly: 0-based CSV columns (rows that do not parse are skipped).\n"
      "  r2: the columns are prices, cross-mapped as squared daily log returns.\n");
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
    int n = ccm_load(filename, colx, coly, x, y);
    if (0 != r2) {
      ccm_squared(y, n);
      n = ccm_squared(x, n);
    }
    if (LIBXS_MAX(E - 1, 0) * tau + 100 < n) {
      char xname[16], yname[16];
      sprintf(xname, (0 != r2) ? "r2_%i" : "col%i", colx);
      sprintf(yname, (0 != r2) ? "r2_%i" : "col%i", coly);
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
