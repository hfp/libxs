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
 * Lines: a linear model that answers beside the trees.
 *
 * A tree spends its cuts on a staircase where the output rises steadily along an
 * input, and a small and noisy table has not the rows for many cuts. A straight
 * line needs few rows and errs elsewhere than the trees, so that a share of it
 * lowers the error even where it is the worse model by itself. Where the outputs
 * do not follow lines, the held-back rows leave it no share.
 *
 * A class has the log-odds against the others along a line, a quantity follows a
 * line itself. Inputs are clipped at their outermost percent, since a line runs
 * on where a tree stops. The fit takes Newton steps, each solved by conjugate
 * gradients: products with the rows are all it needs, and no matrix of the
 * inputs. Sums run over a fixed number of blocks of rows, which makes the result
 * independent of the number of tasks.
 */

/** Rows' worth of shrinkage towards no slope at all. */
#if !defined(LIBXS_PREDICT_LINE_RIDGE)
#  define LIBXS_PREDICT_LINE_RIDGE 10.0
#endif
/** Rows the lines are fitted to, and values these rows may have together. */
#if !defined(LIBXS_PREDICT_LINE_SAMPLE)
#  define LIBXS_PREDICT_LINE_SAMPLE 32768
#endif
#if !defined(LIBXS_PREDICT_LINE_VALUES)
#  define LIBXS_PREDICT_LINE_VALUES 16777216
#endif
/** Part that is taken of the share the held-back rows like best: some of it is luck. */
#if !defined(LIBXS_PREDICT_LINE_PART)
#  define LIBXS_PREDICT_LINE_PART 0.5
#endif
/** Standard errors by which the held-back rows have to gain, or the output has no lines. */
#if !defined(LIBXS_PREDICT_LINE_Z)
#  define LIBXS_PREDICT_LINE_Z 1.0
#endif
/** Newton steps, and products of the rows per step, at most. */
#define INTERNAL_LIBXS_PREDICT_LINE_NSTEP 12
#define INTERNAL_LIBXS_PREDICT_LINE_NCG 100
/** Blocks of rows that are summed separately. */
#define INTERNAL_LIBXS_PREDICT_LINE_NBLOCK 32
/** Steps of the share. */
#define INTERNAL_LIBXS_PREDICT_LINE_NSHARE 20

/** The rows the lines of every output are fitted to. */
typedef struct internal_libxs_predict_line_ctx_t {
  float* z; /* ncol standardized values per row, the last of them one */
  double *mean, *scale; /* per input: the value, and then whether it is absent */
  double* clip; /* per input: least and largest value */
  int *row, *col; /* rows of the corpus; per column the input, plus m for its absence */
  int n, ncol, m;
  volatile int failed;
} internal_libxs_predict_line_ctx_t;

/** What fitting one line needs. */
typedef struct internal_libxs_predict_line_fit_t {
  double *coef, *beta; /* ncol per line, and those of the line being fitted */
  double *last, *grad, *step, *rest, *conj, *image; /* ncol each */
  double *part, *loss; /* per block: ncol sums, and the loss */
  double *y, *weight, *curv; /* per row: the target, zero weight if held back */
  double sum;
} internal_libxs_predict_line_fit_t;


LIBXS_API_INLINE void internal_libxs_predict_line_free(internal_libxs_predict_line_ctx_t* c)
{
  if (NULL != c) {
    free(c->z);
    free(c->mean);
    free(c->scale);
    free(c->clip);
    free(c->row);
    free(c->col);
    free(c);
  }
}


/** Room for m inputs of p rows. NULL: there are no lines. */
LIBXS_API_INLINE internal_libxs_predict_line_ctx_t* internal_libxs_predict_line_begin(
  const libxs_predict_t* model)
{
  const char* const env = getenv("LIBXS_PREDICT_LINES");
  const int p = model->nentries, m = model->ninputs;
  internal_libxs_predict_line_ctx_t* result = NULL;
  if ((NULL == env || 0 != atoi(env)) && 0 < m && LIBXS_PREDICT_LINE_VALUES / 128 > m) {
    result = (internal_libxs_predict_line_ctx_t*)calloc(
      1, sizeof(internal_libxs_predict_line_ctx_t));
  }
  if (NULL != result) {
    const size_t coprime = libxs_coprime2((size_t)p);
    int i;
    result->m = m;
    result->n = LIBXS_MIN(LIBXS_PREDICT_LINE_SAMPLE, LIBXS_PREDICT_LINE_VALUES / m);
    result->n = LIBXS_MIN(result->n, p);
    result->mean = (double*)calloc((size_t)m * 2, sizeof(double));
    result->scale = (double*)calloc((size_t)m * 2, sizeof(double));
    result->clip = (double*)calloc((size_t)m * 2, sizeof(double));
    result->row = (int*)malloc((size_t)result->n * sizeof(int));
    result->col = (int*)malloc(((size_t)m * 2 + 1) * sizeof(int));
    if (NULL == result->mean || NULL == result->scale || NULL == result->clip
      || NULL == result->row || NULL == result->col)
    {
      internal_libxs_predict_line_free(result);
      result = NULL;
    }
    else for (i = 0; i < result->n; ++i) {
      result->row[i] = (p == result->n) ? i
        : (int)LIBXS_SHUFFLE_INDEX((size_t)i, (size_t)p, coprime, model->rf->seed);
    }
  }
  return result;
}


/** Range, mean and spread of input j over the rows; v takes a value per row. */
LIBXS_API_INLINE void internal_libxs_predict_line_input(
  const libxs_predict_t* model, internal_libxs_predict_line_ctx_t* c, int j, double* v)
{
  double lo, hi, sum = 0, sqr = 0;
  int n = 0, i;
  for (i = 0; i < c->n; ++i) {
    const double x = model->entries[c->row[i]].inputs[j];
    if (LIBXS_NOTNAN(x)) v[n++] = x;
  }
  if (0 < n) {
    libxs_sort(v, n, sizeof(double), libxs_cmp_f64, NULL);
    lo = v[(n - 1) / 100];
    hi = v[(n - 1) - (n - 1) / 100];
    if (lo >= hi) { /* nearly all rows agree: the others are what there is to tell */
      lo = v[0];
      hi = v[n - 1];
    }
    if (lo < hi && -HUGE_VAL < lo && HUGE_VAL > hi) {
      const double gone = (double)(c->n - n) / c->n;
      const double mid = 0.5 * lo + 0.5 * hi; /* of the size of what is summed */
      for (i = 0; i < n; ++i) {
        const double x = LIBXS_CLMP(v[i], lo, hi) - mid;
        sum += x / n;
        sqr += x * x / n;
      }
      c->clip[2 * j] = lo;
      c->clip[2 * j + 1] = hi;
      c->mean[j] = mid + sum;
      /* over every row, the absent ones being at the mean */
      c->scale[j] = sqrt(LIBXS_MAX(sqr - sum * sum, 0) * (1 - gone));
    }
  }
  if (0 < n && c->n > n) {
    const double gone = (double)(c->n - n) / c->n;
    c->mean[c->m + j] = gone;
    c->scale[c->m + j] = sqrt(gone * (1 - gone));
  }
}


/** Prepares the rows; every task of the team takes part. */
LIBXS_API_INLINE void internal_libxs_predict_line_prepare(libxs_barrier_t* team,
  const libxs_predict_t* model, internal_libxs_predict_line_ctx_t* c, int tid, int ntasks)
{
  int pool = 0, begin, end, i, j;
  double* const v = (double*)LIBXS_PREDICT_MALLOC((size_t)c->n * sizeof(double), pool);
  if (NULL == v) LIBXS_ATOMIC_STORE(&c->failed, 1, LIBXS_ATOMIC_SEQ_CST);
  else {
    internal_libxs_predict_split(c->m, tid, ntasks, &begin, &end);
    for (j = begin; j < end; ++j) internal_libxs_predict_line_input(model, c, j, v);
  }
  LIBXS_PREDICT_FREE(v, pool);
  libxs_barrier_wait(team);
  if (0 == tid) {
    for (j = 0; j < 2 * c->m; ++j) if (0 < c->scale[j]) c->col[c->ncol++] = j;
    c->col[c->ncol++] = -1;
    c->z = (float*)malloc((size_t)c->n * c->ncol * sizeof(float));
    if (NULL == c->z || 2 > c->ncol) c->failed = 1;
  }
  libxs_barrier_wait(team);
  if (0 == c->failed) {
    internal_libxs_predict_split(c->n, tid, ntasks, &begin, &end);
    for (i = begin; i < end; ++i) {
      const double* const inputs = model->entries[c->row[i]].inputs;
      float* const z = c->z + (size_t)i * c->ncol;
      for (j = 0; j < c->ncol - 1; ++j) {
        const int k = c->col[j], in = (c->m > k) ? k : (k - c->m);
        const int there = LIBXS_NOTNAN(inputs[in]) ? 1 : 0;
        if (c->m <= k) z[j] = (float)((1 - there - c->mean[k]) / c->scale[k]);
        else if (0 == there) z[j] = 0;
        else {
          z[j] = (float)((LIBXS_CLMP(inputs[in], c->clip[2 * k], c->clip[2 * k + 1])
            - c->mean[k]) / c->scale[k]);
        }
      }
      z[j] = 1;
    }
  }
  libxs_barrier_wait(team);
}


LIBXS_API_INLINE void internal_libxs_predict_line_fit_free(internal_libxs_predict_line_fit_t* f)
{
  if (NULL != f) {
    free(f->coef);
    free(f->last);
    free(f->part);
    free(f->y);
    free(f);
  }
}


LIBXS_API_INLINE internal_libxs_predict_line_fit_t* internal_libxs_predict_line_fit(
  const internal_libxs_predict_line_ctx_t* c, int kn)
{
  const size_t m = (size_t)c->ncol, n = (size_t)c->n;
  internal_libxs_predict_line_fit_t* result = (internal_libxs_predict_line_fit_t*)calloc(
    1, sizeof(internal_libxs_predict_line_fit_t));
  if (NULL != result) {
    result->coef = (double*)calloc(kn * m, sizeof(double));
    result->last = (double*)malloc(6 * m * sizeof(double));
    result->part = (double*)malloc(
      (m + 1) * INTERNAL_LIBXS_PREDICT_LINE_NBLOCK * sizeof(double));
    result->y = (double*)malloc(3 * n * sizeof(double));
    if (NULL != result->coef && NULL != result->last && NULL != result->part
      && NULL != result->y)
    {
      result->beta = result->coef;
      result->grad = result->last + m;
      result->step = result->grad + m;
      result->rest = result->step + m;
      result->conj = result->rest + m;
      result->image = result->conj + m;
      result->loss = result->part + m * INTERNAL_LIBXS_PREDICT_LINE_NBLOCK;
      result->weight = result->y + n;
      result->curv = result->weight + n;
    }
    else {
      internal_libxs_predict_line_fit_free(result);
      result = NULL;
    }
  }
  return result;
}


/**
 * One pass over the rows. With curve zero the loss and its negative gradient at
 * x, which leaves every row's curvature behind, and else the curvature's product
 * with x. The sums are in out, and the loss in fit->sum, once the task zero is back.
 */
LIBXS_API_INLINE void internal_libxs_predict_line_pass(libxs_barrier_t* team,
  const internal_libxs_predict_line_ctx_t* c, internal_libxs_predict_line_fit_t* f,
  const double* x, double* out, int regress, int curve, int tid, int ntasks)
{
  const int nblock = INTERNAL_LIBXS_PREDICT_LINE_NBLOCK, m = c->ncol;
  int first, last, b, i, j;
  internal_libxs_predict_split(nblock, tid, ntasks, &first, &last);
  for (b = first; b < last; ++b) {
    double* const part = f->part + (size_t)b * m;
    double loss = 0;
    int begin, end;
    internal_libxs_predict_split(c->n, b, nblock, &begin, &end);
    memset(part, 0, (size_t)m * sizeof(double));
    for (i = begin; i < end; ++i) if (0 < f->weight[i]) {
      const float* const z = c->z + (size_t)i * m;
      double s = 0, r;
      LIBXS_PRAGMA_SIMD_REDUCTION(+:s)
      for (j = 0; j < m; ++j) s += z[j] * x[j];
      if (0 != curve) r = f->curv[i] * s;
      else if (0 != regress) {
        r = f->y[i] - s;
        loss += 0.5 * f->weight[i] * r * r;
        r *= f->weight[i];
        f->curv[i] = f->weight[i];
      }
      else {
        const double q = 1.0 / (1.0 + exp(-s));
        /* log(1 + exp(s)) - y * s, for either sign of s */
        loss += f->weight[i] * (LIBXS_MAX(s, 0) - f->y[i] * s + log(1.0 + exp(-LIBXS_FABS(s))));
        r = f->weight[i] * (f->y[i] - q);
        f->curv[i] = f->weight[i] * q * (1.0 - q);
      }
      LIBXS_PRAGMA_SIMD
      for (j = 0; j < m; ++j) part[j] += r * z[j];
    }
    f->loss[b] = loss;
  }
  libxs_barrier_wait(team);
  if (0 == tid) {
    const double sign = (0 != curve) ? LIBXS_PREDICT_LINE_RIDGE : -LIBXS_PREDICT_LINE_RIDGE;
    double norm = 0;
    memcpy(out, f->part, (size_t)m * sizeof(double));
    f->sum = f->loss[0];
    for (b = 1; b < nblock; ++b) {
      const double* const part = f->part + (size_t)b * m;
      for (j = 0; j < m; ++j) out[j] += part[j];
      f->sum += f->loss[b];
    }
    for (j = 0; j < m - 1; ++j) { /* the last is the level, which does not shrink */
      out[j] += sign * x[j];
      norm += x[j] * x[j];
    }
    f->sum += 0.5 * LIBXS_PREDICT_LINE_RIDGE * norm;
  }
}


/** Minimizes the loss from fit->beta on; every task of the team takes part. */
LIBXS_API_INLINE void internal_libxs_predict_line_solve(libxs_barrier_t* team,
  const internal_libxs_predict_line_ctx_t* c, internal_libxs_predict_line_fit_t* f,
  int regress, int tid, int ntasks)
{
  const double accuracy = (0 != regress) ? 1E-12 : 1E-6;
  const int m = c->ncol;
  double least = HUGE_VAL, length = 1, rho = 0, goal = 0;
  int nstep = 0, todo = 1, k, j;
  while (0 != todo) {
    internal_libxs_predict_line_pass(team, c, f, f->beta, f->grad, regress, 0, tid, ntasks);
    if (0 == tid) {
      if (f->sum <= least + 1E-9 * LIBXS_FABS(least) || HUGE_VAL == least) {
        for (j = 0, rho = 0; j < m; ++j) {
          f->last[j] = f->beta[j];
          f->step[j] = 0;
          f->rest[j] = f->conj[j] = f->grad[j];
          rho += f->grad[j] * f->grad[j];
        }
        least = f->sum;
        goal = rho * accuracy;
        length = 1;
        todo = (INTERNAL_LIBXS_PREDICT_LINE_NSTEP > nstep && 0 < rho && HUGE_VAL > rho) ? 1 : 0;
        ++nstep;
      }
      else { /* past the minimum: half the way */
        length *= 0.5;
        todo = (1E-3 < length) ? 2 : 0;
        for (j = 0; j < m; ++j) {
          f->beta[j] = f->last[j] + ((0 != todo) ? (length * f->step[j]) : 0);
        }
      }
    }
    todo = libxs_barrier_bcast(team, tid, 0, todo);
    for (k = 0; 1 == todo && k < INTERNAL_LIBXS_PREDICT_LINE_NCG; ++k) {
      int more = 0;
      internal_libxs_predict_line_pass(team, c, f, f->conj, f->image, regress, 1, tid, ntasks);
      if (0 == tid) {
        double dot = 0, next = 0;
        for (j = 0; j < m; ++j) dot += f->conj[j] * f->image[j];
        if (0 < dot) {
          for (j = 0; j < m; ++j) {
            f->step[j] += rho / dot * f->conj[j];
            f->rest[j] -= rho / dot * f->image[j];
            next += f->rest[j] * f->rest[j];
          }
          for (j = 0; j < m; ++j) f->conj[j] = f->rest[j] + next / rho * f->conj[j];
          rho = next;
          more = (goal < rho) ? 1 : 0;
        }
      }
      if (0 == libxs_barrier_bcast(team, tid, 0, more)) k = INTERNAL_LIBXS_PREDICT_LINE_NCG;
    }
    if (1 == todo) {
      if (0 == tid) {
        double gain = 0;
        for (j = 0; j < m; ++j) {
          f->beta[j] += f->step[j];
          gain += 0.5 * f->grad[j] * f->step[j];
        }
        /* a quadratic loss is done, and so is one with less to gain than matters */
        if (0 != regress || 1E-3 > gain) todo = 0;
      }
      todo = libxs_barrier_bcast(team, tid, 0, todo);
    }
  }
}


/** Writes fit->beta in units of the inputs: level, then slope and absent value of each. */
LIBXS_API_INLINE void internal_libxs_predict_line_store(
  const internal_libxs_predict_line_ctx_t* c, const internal_libxs_predict_line_fit_t* f,
  double scale, double mean, float* coef)
{
  double level = f->beta[c->ncol - 1];
  int j;
  memset(coef, 0, ((size_t)c->m * 2 + 1) * sizeof(float));
  for (j = 0; j < c->ncol - 1; ++j) {
    const int k = c->col[j], in = (c->m > k) ? k : (k - c->m);
    const double slope = f->beta[j] / c->scale[k];
    level -= slope * c->mean[k];
    if (c->m > k) {
      coef[1 + 2 * in] = (float)(scale * slope);
      coef[2 + 2 * in] += (float)(scale * slope * c->mean[k]); /* as if at the mean */
    }
    else coef[2 + 2 * in] += (float)(scale * slope);
  }
  coef[0] = (float)(scale * level + mean);
}


/** The answer of kn lines over m inputs: nc class shares, or a quantity. */
LIBXS_API_INLINE void internal_libxs_predict_line_read(const double* clip, const float* coef,
  int m, int kn, int regress, const double* inputs, double* dist)
{
  double sum = 0;
  int j, k;
  for (k = 0; k < kn; ++k) {
    const float* const a = coef + (size_t)k * (2 * (size_t)m + 1);
    double s = a[0];
    for (j = 0; j < m; ++j) {
      const double x = inputs[j];
      s += LIBXS_NOTNAN(x) ? (a[1 + 2 * j] * LIBXS_CLMP(x, clip[2 * j], clip[2 * j + 1]))
        : a[2 + 2 * j];
    }
    dist[k] = (0 != regress) ? s : (1.0 / (1.0 + exp(-s)));
    sum += dist[k];
  }
  if (0 == regress) {
    if (1 == kn) {
      dist[1] = dist[0];
      dist[0] = 1.0 - dist[1];
    }
    else for (k = 0; k < kn; ++k) dist[k] = (0 < sum) ? (dist[k] / sum) : (1.0 / kn);
  }
}
