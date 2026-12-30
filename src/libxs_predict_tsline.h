/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/

/**
 * Lines of a series: a linear forecast that answers beside the model.
 *
 * Neighbours and trees answer with futures the series has had. A line carries on
 * what the window shows, a trend or a cycle, and errs elsewhere than they do, so
 * that a share of it lowers the error even where it is the worse forecast. The
 * share is decided on the splits that decide the weight of the last value, each
 * with a line fitted to what precedes the split.
 *
 * A line reads the window of the model, or its most recent half or quarter, as
 * given or relative to a level, with shrinkage towards no slope at all. Level and
 * shrinkage are chosen on the latest part of the data before the split, once per
 * length, and the lengths are averaged. All of this is linear in the window, and
 * what remains is one coefficient per value of the window and step.
 */

/** Values of a window, all series together, beyond which there are no lines. */
#if !defined(LIBXS_PREDICT_TSLINE_MAX)
#  define LIBXS_PREDICT_TSLINE_MAX 1024
#endif
/** Windows that level and shrinkage are chosen on, at most. */
#if !defined(LIBXS_PREDICT_TSLINE_NHOLD)
#  define LIBXS_PREDICT_TSLINE_NHOLD 256
#endif
/** Splits with a line of their own (as many as the trial has), lengths, levels, shrinkages. */
#define INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD 3
#define INTERNAL_LIBXS_PREDICT_TSLINE_NLEN 3
#define INTERNAL_LIBXS_PREDICT_TSLINE_NLEVEL 3
#define INTERNAL_LIBXS_PREDICT_TSLINE_NRIDGE 5
#define INTERNAL_LIBXS_PREDICT_TSLINE_NJOB \
  ((INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD + 1) * INTERNAL_LIBXS_PREDICT_TSLINE_NLEN)

typedef struct internal_libxs_predict_tsline_t {
  float* coef; /* noutputs values per row: the level, then a row per value of the window */
  double share; /* of the lines in the forecast */
  /* what the build holds in addition */
  double *raw, *z; /* the series as given, and standardized (the target transformed) */
  double *mean, *scale; /* per series */
  double* fold; /* coefficients per split, the last being all of the data */
  double* job; /* coefficients per split and length */
  int done[INTERNAL_LIBXS_PREDICT_TSLINE_NJOB];
  int cut[INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD + 1];
  int n;
} internal_libxs_predict_tsline_t;


/** Releases what only the build needs. */
LIBXS_API_INLINE void internal_libxs_predict_tsline_trim(internal_libxs_predict_tsline_t* line)
{
  free(line->raw);
  free(line->z);
  free(line->mean);
  free(line->fold);
  free(line->job);
  line->raw = line->z = line->mean = line->scale = line->fold = line->job = NULL;
}


LIBXS_API_INLINE void internal_libxs_predict_tsline_free(internal_libxs_predict_tsline_t* line)
{
  if (NULL != line) {
    internal_libxs_predict_tsline_trim(line);
    free(line->coef);
    free(line);
  }
}


/** Coefficients of one forecast, which are the level's and the window's. */
LIBXS_API_INLINE size_t internal_libxs_predict_tsline_size(const libxs_predict_t* model)
{
  return ((size_t)model->nseries * model->window + 1) * model->noutputs;
}


/**
 * Takes the series as given, which the expansion may difference in place, once
 * the window is known. No lines: model->ts_line remains NULL.
 */
LIBXS_API_INLINE void internal_libxs_predict_tsline_begin(libxs_predict_t* model)
{
  const char* const env = getenv("LIBXS_PREDICT_LINES");
  const int s = model->nseries, w = model->window, h = model->noutputs, n = model->nts;
  const int wtrial = (0 < model->nmember && 0 < model->ens_wtrial) ? model->ens_wtrial : w;
  const int nwin = n - wtrial - h + 1;
  const int nval = LIBXS_CLMP(nwin / 5, 1, 256); /* as the trial splits */
  const int first = n - INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD * nval;
  internal_libxs_predict_tsline_t* line = NULL;
  internal_libxs_predict_tsline_free(model->ts_line);
  model->ts_line = NULL;
  if ((NULL == env || 0 != atoi(env)) && 0 == model->line_mode && 1 < w && 0 < s
    && LIBXS_PREDICT_TSLINE_MAX >= (size_t)s * w && 8 <= nwin
    && w + h + 32 <= first - first / 5 && 2 * h <= first / 5)
  {
    line = (internal_libxs_predict_tsline_t*)calloc(1, sizeof(internal_libxs_predict_tsline_t));
  }
  if (NULL != line) {
    const size_t size = internal_libxs_predict_tsline_size(model);
    const int tf = (NULL != model->transforms) ? model->transforms[model->target] : 0;
    int ok, si, i;
    line->n = n;
    line->raw = (double*)malloc((size_t)n * s * sizeof(double));
    line->z = (double*)malloc((size_t)n * s * sizeof(double));
    line->mean = (double*)calloc((size_t)s * 2, sizeof(double));
    line->fold = (double*)calloc(
      size * (INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD + 1), sizeof(double));
    line->job = (double*)calloc(size * INTERNAL_LIBXS_PREDICT_TSLINE_NJOB, sizeof(double));
    line->coef = (float*)malloc(size * sizeof(float));
    ok = (NULL != line->raw && NULL != line->z && NULL != line->mean && NULL != line->fold
      && NULL != line->job && NULL != line->coef) ? 1 : 0;
    if (0 != ok) {
      line->scale = line->mean + s;
      memcpy(line->raw, model->ts_buf, (size_t)n * s * sizeof(double));
    }
    for (si = 0; si < s && 0 != ok; ++si) { /* a series is contiguous */
      double* const z = line->z + (size_t)si * n;
      double sum = 0, sqr = 0;
      for (i = 0; i < n; ++i) {
        z[i] = internal_libxs_predict_fwd((si == model->target) ? tf : 0,
          model->ts_buf[(size_t)i * s + si]);
        sum += z[i] / n;
      }
      for (i = 0; i < n; ++i) sqr += (z[i] - sum) * (z[i] - sum) / n;
      if (0 <= sqr && HUGE_VAL > sqr) {
        const double scale = (0 < sqr) ? sqrt(sqr) : 1;
        line->mean[si] = sum;
        line->scale[si] = scale;
        for (i = 0; i < n; ++i) z[i] = (z[i] - sum) / scale;
      }
      else ok = 0; /* a value is absent */
    }
    for (i = 0; i <= INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD; ++i) {
      line->cut[i] = n - (INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD - i) * nval;
    }
    if (0 == ok) internal_libxs_predict_tsline_free(line);
    else model->ts_line = line;
  }
}


/**
 * Moments of the windows that end before t with begin <= t < end, about their
 * mean: a (m x m) among the values of the windows, c (m x h) between them and what
 * follows; mx and my are the means. Neighbouring entries along a diagonal differ
 * by the first and the last window, so the cost is not that of a matrix product.
 */
LIBXS_API_INLINE void internal_libxs_predict_tsline_moments(
  const internal_libxs_predict_tsline_t* line, int s, int target, int w, int h,
  int begin, int end, double* a, double* c, double* mx, double* my, double* row)
{
  const int m = s * w, count = end - begin;
  int sa, sb, i, j, t;
  for (sa = 0; sa < s; ++sa) {
    const double* const xa = line->z + (size_t)sa * line->n;
    for (i = 0; i < w; ++i) {
      double sum = 0;
      for (t = begin; t < end; ++t) sum += xa[t - w + i];
      mx[sa * w + i] = sum / count;
    }
    for (j = 0; j < h && sa == target; ++j) {
      double sum = 0;
      for (t = begin; t < end; ++t) sum += xa[t + j];
      my[j] = sum / count;
    }
  }
  for (sa = 0; sa < s; ++sa) {
    for (sb = 0; sb < s; ++sb) {
      const double* const xa = line->z + (size_t)sa * line->n;
      const double* const xb = line->z + (size_t)sb * line->n;
      const int len = (sb == target) ? (w + h) : w;
      for (i = 0; i < w; ++i) {
        double* const ai = a + (size_t)(sa * w + i) * m + (size_t)sb * w;
        double* const ci = c + (size_t)(sa * w + i) * h;
        const double mi = mx[sa * w + i] * count;
        if (0 == i) {
          for (j = 0; j < len; ++j) {
            double sum = 0;
            LIBXS_PRAGMA_SIMD_REDUCTION(+:sum)
            for (t = begin; t < end; ++t) sum += xa[t - w] * xb[t - w + j];
            row[j] = sum;
          }
        }
        else {
          const double last = xa[end - w + i - 1], first = xa[begin - w + i - 1];
          double sum = 0;
          for (j = len - 1; 0 < j; --j) {
            row[j] = row[j - 1] + last * xb[end - w + j - 1] - first * xb[begin - w + j - 1];
          }
          LIBXS_PRAGMA_SIMD_REDUCTION(+:sum)
          for (t = begin; t < end; ++t) sum += xa[t - w + i] * xb[t - w];
          row[0] = sum;
        }
        for (j = 0; j < w; ++j) ai[j] = row[j] - mi * mx[sb * w + j];
        for (j = w; j < len; ++j) ci[j - w] = row[j] - mi * my[j - w];
      }
    }
  }
}


/**
 * Solves (a + ridge) x = c by Cholesky, x being m x h; f takes the factor. The
 * lower half of a is read. EXIT_FAILURE if a is not positive.
 */
LIBXS_API_INLINE int internal_libxs_predict_tsline_solve(
  const double* a, const double* c, double ridge, int m, int h, double* f, double* x)
{
  int result = EXIT_SUCCESS, i, j, k;
  for (i = 0; i < m && EXIT_SUCCESS == result; ++i) {
    double* const fi = f + (size_t)i * m;
    double* const xi = x + (size_t)i * h;
    double d;
    for (j = 0; j <= i; ++j) {
      const double* const fj = f + (size_t)j * m;
      double sum = 0;
      LIBXS_PRAGMA_SIMD_REDUCTION(+:sum)
      for (k = 0; k < j; ++k) sum += fi[k] * fj[k];
      fi[j] = a[(size_t)i * m + j] - sum;
      if (j < i) fi[j] *= fj[j]; /* the diagonal holds the inverse */
    }
    d = fi[i] + ridge;
    if (0 < d && HUGE_VAL > d) {
      fi[i] = 1.0 / sqrt(d);
      memcpy(xi, c + (size_t)i * h, (size_t)h * sizeof(double));
      for (j = 0; j < i; ++j) {
        const double* const xj = x + (size_t)j * h;
        const double v = fi[j];
        LIBXS_PRAGMA_SIMD
        for (k = 0; k < h; ++k) xi[k] -= v * xj[k];
      }
      for (k = 0; k < h; ++k) xi[k] *= fi[i];
    }
    else result = EXIT_FAILURE;
  }
  for (i = m - 1; 0 <= i && EXIT_SUCCESS == result; --i) {
    double* const xi = x + (size_t)i * h;
    for (j = i + 1; j < m; ++j) {
      const double* const xj = x + (size_t)j * h;
      const double v = f[(size_t)j * m + i];
      LIBXS_PRAGMA_SIMD
      for (k = 0; k < h; ++k) xi[k] -= v * xj[k];
    }
    for (k = 0; k < h; ++k) xi[k] *= f[(size_t)i * m + i];
  }
  return result;
}


/** Values the level is the mean of, zero for none. */
LIBXS_API_INLINE int internal_libxs_predict_tsline_level(int i, int w)
{
  return (0 == i) ? 0 : ((1 == i) ? 1 : w);
}


/**
 * The moments of windows relative to their level, which is the mean of the latest
 * nl values of each series; what follows is relative to the target's. A level is
 * linear in the window, so the windows are not read again.
 */
LIBXS_API_INLINE void internal_libxs_predict_tsline_relative(int s, int target, int w, int h,
  int nl, const double* a, const double* c, double* al, double* cl, double* tmp)
{
  const int m = s * w;
  double *const u = tmp, *const v = u + (size_t)m * s, *const q = v + (size_t)s * h;
  int i, j, k, sa, sb;
  memset(tmp, 0, ((size_t)m * s + (size_t)s * h + (size_t)s * s) * sizeof(double));
  for (i = 0; i < m && 0 < nl; ++i) {
    for (sb = 0; sb < s; ++sb) {
      const double* const row = a + (size_t)i * m + (size_t)sb * w;
      for (j = w - nl; j < w; ++j) u[i * s + sb] += row[j] / nl;
    }
    if (i % w >= w - nl) {
      for (k = 0; k < h; ++k) v[(i / w) * h + k] += c[(size_t)i * h + k] / nl;
    }
  }
  for (i = 0; i < m && 0 < nl; ++i) {
    for (sb = 0; sb < s && i % w >= w - nl; ++sb) q[(i / w) * s + sb] += u[i * s + sb] / nl;
  }
  for (i = 0; i < m; ++i) {
    sa = i / w;
    for (j = 0; j < m; ++j) {
      sb = j / w;
      al[(size_t)i * m + j] = a[(size_t)i * m + j]
        - u[j * s + sa] - u[i * s + sb] + q[sa * s + sb];
    }
    for (k = 0; k < h; ++k) {
      cl[(size_t)i * h + k] = c[(size_t)i * h + k]
        - ((0 < nl) ? (u[i * s + target] + v[sa * h + k] - q[sa * s + target]) : 0);
    }
  }
}


/** Rewrites x, slopes of windows relative to their level, for the windows themselves. */
LIBXS_API_INLINE void internal_libxs_predict_tsline_absolute(int s, int target, int w, int h,
  int nl, double* x)
{
  int sa, i, k;
  for (sa = 0; sa < s && 0 < nl; ++sa) {
    double* const block = x + (size_t)sa * w * h;
    for (k = 0; k < h; ++k) {
      double sum = (sa == target) ? -1 : 0;
      for (i = 0; i < w; ++i) sum += block[(size_t)i * h + k];
      for (i = w - nl; i < w; ++i) block[(size_t)i * h + k] -= sum / nl;
    }
  }
}


/** Error of slopes x over windows spread over begin <= t < end. */
LIBXS_API_INLINE double internal_libxs_predict_tsline_error(const libxs_predict_t* model,
  int w, int begin, int end, const double* x, const double* mx, const double* my, double* y)
{
  const internal_libxs_predict_tsline_t* const line = model->ts_line;
  const int s = model->nseries, h = model->noutputs, target = model->target;
  const int tf = (NULL != model->transforms) ? model->transforms[target] : 0;
  const int count = LIBXS_MIN(end - begin, LIBXS_PREDICT_TSLINE_NHOLD);
  double result = 0;
  int i, k, r, sa;
  for (r = 0; r < count; ++r) {
    const int t = begin + (int)((size_t)r * (end - begin) / count);
    memcpy(y, my, (size_t)h * sizeof(double));
    for (sa = 0; sa < s; ++sa) {
      const double* const z = line->z + (size_t)sa * line->n + (t - w);
      for (i = 0; i < w; ++i) {
        const double* const xi = x + (size_t)(sa * w + i) * h;
        const double v = z[i] - mx[sa * w + i];
        LIBXS_PRAGMA_SIMD
        for (k = 0; k < h; ++k) y[k] += v * xi[k];
      }
    }
    for (k = 0; k < h; ++k) {
      const double v = internal_libxs_predict_inv(tf,
        line->mean[target] + line->scale[target] * y[k]);
      result += internal_libxs_predict_ts_loss(model,
        v - line->raw[(size_t)(t + k) * s + target]) / ((double)count * h);
    }
  }
  return result;
}


/** The line for a split and a length: level and shrinkage first, and then all rows. */
LIBXS_API_INLINE void internal_libxs_predict_tsline_job(libxs_predict_t* model, int job)
{
  static const double ridge[] = { 1E-4, 1E-2, 1E-1, 1, 10 };
  internal_libxs_predict_tsline_t* const line = model->ts_line;
  const int nfold = INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD + 1;
  const int s = model->nseries, h = model->noutputs, target = model->target;
  const int w = model->window >> (job / nfold), m = s * w;
  const int cut = line->cut[job % nfold], split = cut - cut / 5;
  const size_t msz = (size_t)m * m, csz = (size_t)m * h;
  int pool = 0;
  double* const buf = (1 >= w) ? NULL : (double*)LIBXS_PREDICT_MALLOC((3 * msz + 3 * csz
    + (size_t)m * (s + 1) + (size_t)s * (h + s) + (size_t)w + 3 * h) * sizeof(double), pool);
  if (NULL != buf) {
    double *const a = buf, *const al = a + msz, *const f = al + msz;
    double *const c = f + msz, *const cl = c + csz, *const x = cl + csz;
    double *const tmp = x + csz, *const mx = tmp + (size_t)m * s + (size_t)s * (h + s);
    double *const my = mx + m, *const y = my + h, *const row = y + h;
    double least = HUGE_VAL, trace;
    int level = -1, shrink = 0, i, k, r;
    internal_libxs_predict_tsline_moments(line, s, target, w, h, w, split - h + 1,
      a, c, mx, my, row);
    for (i = 0; i < INTERNAL_LIBXS_PREDICT_TSLINE_NLEVEL; ++i) {
      const int nl = internal_libxs_predict_tsline_level(i, w);
      internal_libxs_predict_tsline_relative(s, target, w, h, nl, a, c, al, cl, tmp);
      for (k = 0, trace = 0; k < m; ++k) trace += al[(size_t)k * m + k] / m;
      for (r = 0; r < INTERNAL_LIBXS_PREDICT_TSLINE_NRIDGE; ++r) {
        if (EXIT_SUCCESS == internal_libxs_predict_tsline_solve(
          al, cl, ridge[r] * trace, m, h, f, x))
        {
          double error;
          internal_libxs_predict_tsline_absolute(s, target, w, h, nl, x);
          error = internal_libxs_predict_tsline_error(
            model, w, split, cut - h + 1, x, mx, my, y);
          if (error < least) {
            least = error;
            level = i;
            shrink = r;
          }
        }
      }
    }
    if (0 <= level) {
      const int nl = internal_libxs_predict_tsline_level(level, w);
      internal_libxs_predict_tsline_moments(line, s, target, w, h, w, cut - h + 1,
        a, c, mx, my, row);
      internal_libxs_predict_tsline_relative(s, target, w, h, nl, a, c, al, cl, tmp);
      for (k = 0, trace = 0; k < m; ++k) trace += al[(size_t)k * m + k] / m;
      if (EXIT_SUCCESS == internal_libxs_predict_tsline_solve(
        al, cl, ridge[shrink] * trace, m, h, f, x))
      { /* in units of the series, at the latest values of the model's window */
        double* const out = line->job + internal_libxs_predict_tsline_size(model) * job;
        internal_libxs_predict_tsline_absolute(s, target, w, h, nl, x);
        for (k = 0; k < h; ++k) out[k] = line->mean[target] + line->scale[target] * my[k];
        for (i = 0; i < m; ++i) {
          const int sa = i / w, at = sa * model->window + (model->window - w) + i % w;
          const double unit = line->scale[target] / line->scale[sa];
          for (k = 0; k < h; ++k) {
            const double v = x[(size_t)i * h + k] * unit;
            out[(size_t)(at + 1) * h + k] = v;
            out[k] -= v * (line->mean[sa] + line->scale[sa] * mx[i]);
          }
        }
        line->done[job] = 1;
      }
    }
    LIBXS_PREDICT_FREE(buf, pool);
  }
}


/** Fits the lines, one per split; every task of the team takes part. */
LIBXS_API_INLINE void internal_libxs_predict_tsline_fit(libxs_barrier_t* team,
  libxs_predict_t* model, int tid, int ntasks)
{
  internal_libxs_predict_tsline_t* const line = model->ts_line;
  if (NULL != line) {
    int i, j;
    for (i = tid; i < INTERNAL_LIBXS_PREDICT_TSLINE_NJOB; i += ntasks) {
      internal_libxs_predict_tsline_job(model, i);
    }
    libxs_barrier_wait(team);
    if (0 == tid) {
      const size_t size = internal_libxs_predict_tsline_size(model);
      const int nfold = INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD + 1;
      size_t k;
      for (i = 0; i < nfold; ++i) {
        double* const out = line->fold + size * i;
        int count = 0;
        for (j = i; j < INTERNAL_LIBXS_PREDICT_TSLINE_NJOB; j += nfold) count += line->done[j];
        for (j = i; j < INTERNAL_LIBXS_PREDICT_TSLINE_NJOB; j += nfold) {
          const double* const in = line->job + size * j;
          for (k = 0; k < size && 0 != line->done[j]; ++k) out[k] += in[k] / count;
        }
        if (0 == count) line->cut[i] = -1; /* no line for this split */
      }
      free(line->job);
      line->job = NULL;
      for (k = 0; k < size; ++k) line->coef[k] = (float)line->fold[size * (nfold - 1) + k];
    }
    libxs_barrier_wait(team);
  }
}


/**
 * The lines' forecast from a window as a query holds it, series after series. With
 * fold NULL by the coefficients the model keeps, and else by those given.
 */
LIBXS_API_INLINE void internal_libxs_predict_tsline_eval(const libxs_predict_t* model,
  const double* fold, const double inputs[], double outputs[])
{
  const int h = model->noutputs, m = model->nseries * model->window;
  const int first = model->target * model->window;
  const int tf = (NULL != model->transforms) ? model->transforms[model->target] : 0;
  const float* const coef = model->ts_line->coef;
  int i, k;
  for (k = 0; k < h; ++k) outputs[k] = (NULL != fold) ? fold[k] : coef[k];
  for (i = 0; i < m; ++i) {
    const double x = internal_libxs_predict_fwd(
      (first <= i && i < first + model->window) ? tf : 0, inputs[i]);
    const size_t at = (size_t)(i + 1) * h;
    if (NULL != fold) {
      LIBXS_PRAGMA_SIMD
      for (k = 0; k < h; ++k) outputs[k] += x * fold[at + k];
    }
    else {
      LIBXS_PRAGMA_SIMD
      for (k = 0; k < h; ++k) outputs[k] += x * coef[at + k];
    }
  }
  if (0 != tf) {
    for (k = 0; k < h; ++k) {
      outputs[k] = internal_libxs_predict_inv(tf,
        (LIBXS_PREDICT_SQRT == tf) ? LIBXS_MAX(outputs[k], 0) : outputs[k]);
    }
  }
}


/** Coefficients of the split at cut (in the series as given), or NULL. */
LIBXS_API_INLINE const double* internal_libxs_predict_tsline_fold(
  const libxs_predict_t* model, int fold, int nfold, int cut)
{
  const internal_libxs_predict_tsline_t* const line = model->ts_line;
  return (NULL != line && INTERNAL_LIBXS_PREDICT_TSLINE_NFOLD == nfold
      && line->cut[fold] == cut && model->window <= cut)
    ? (line->fold + internal_libxs_predict_tsline_size(model) * fold) : NULL;
}
