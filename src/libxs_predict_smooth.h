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
 * Smoother: stored rows answer together, each by its likeness to the query.
 *
 * Trees cut one input at a time, and a small table has not the rows to follow an
 * output that turns steadily with several inputs at once. Here every row has a
 * coefficient per score, and the answer is their sum weighed by exp(-distance)
 * (kernel ridge regression). Where an output does not follow its neighborhood
 * smoothly, the held-back rows leave the smoother no share.
 *
 * An input counts by its deviation and by its rank, and with few levels also by
 * being on another level. What the trees derive from inputs is not read: a product
 * of inputs is nothing new to a distance. The coefficients are found by conjugate
 * gradients, which yield the answers for every ridge from the products one of them
 * needs. Folds over the rows that are not held back tell the width, the ridge, and
 * how steeply the scores turn into class shares. The sums of a row belong to one
 * task, which makes the result independent of the number of tasks.
 */

/** Rows that answer at most, and values these rows may have together: each query reads them. */
#if !defined(LIBXS_PREDICT_SMOOTH_NROWS)
#  define LIBXS_PREDICT_SMOOTH_NROWS 4096
#endif
#if !defined(LIBXS_PREDICT_SMOOTH_VALUES)
#  define LIBXS_PREDICT_SMOOTH_VALUES 1048576
#endif
/** Least number of rows, and most classes, for which there is a smoother. */
#if !defined(LIBXS_PREDICT_SMOOTH_MINROWS)
#  define LIBXS_PREDICT_SMOOTH_MINROWS 64
#endif
#if !defined(LIBXS_PREDICT_SMOOTH_NCLASS)
#  define LIBXS_PREDICT_SMOOTH_NCLASS 32
#endif
/** Rows that try every width; more rows then try the best and the next smaller one. */
#if !defined(LIBXS_PREDICT_SMOOTH_NTRIAL)
#  define LIBXS_PREDICT_SMOOTH_NTRIAL 1024
#endif
/** Square of what may be left of the targets, and steps of the conjugate gradients at most. */
#if !defined(LIBXS_PREDICT_SMOOTH_ACCURACY)
#  define LIBXS_PREDICT_SMOOTH_ACCURACY 1E-8
#endif
#if !defined(LIBXS_PREDICT_SMOOTH_NCG)
#  define LIBXS_PREDICT_SMOOTH_NCG 128
#endif
#define INTERNAL_LIBXS_PREDICT_SMOOTH_NFOLD 4
#define INTERNAL_LIBXS_PREDICT_SMOOTH_NWIDTH 6
#define INTERNAL_LIBXS_PREDICT_SMOOTH_NRIDGE 6
#define INTERNAL_LIBXS_PREDICT_SMOOTH_NSLOPE 6
#define INTERNAL_LIBXS_PREDICT_SMOOTH_NQUANT 500
#define INTERNAL_LIBXS_PREDICT_SMOOTH_NLEVEL 12
/**
 * Rows that are the unit of work. Distances and likeness of all rows (one after the
 * other) to a block of them are a contiguous strip, which is read from begin to end.
 */
#define INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK 128
#define INTERNAL_LIBXS_PREDICT_SMOOTH_NBLOCK(N) \
  (((N) + INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK - 1) / INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK)
#define INTERNAL_LIBXS_PREDICT_SMOOTH_STRIP(CTX, BLOCK) \
  ((size_t)(BLOCK) * (CTX)->n * INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK)
/** Stands for an absent value, any other being clamped to half of it. */
#define INTERNAL_LIBXS_PREDICT_SMOOTH_ABSENT FLT_MAX
/** How an input counts. */
#define INTERNAL_LIBXS_PREDICT_SMOOTH_NUMBER 1
#define INTERNAL_LIBXS_PREDICT_SMOOTH_LEVEL 2

/** The rows that answer, and the scales of their inputs; shared by the outputs. */
typedef struct internal_libxs_predict_smooth_t {
  int *input, *kind, *whole; /* per column; whole: no row lacks the value */
  float *mid, *inv; /* per column: the median and the inverse of the deviation */
  float* quant; /* nquant per column */
  float *value, *dev, *score; /* column by column, n each: the value, deviation, and rank */
  int n, m, nquant;
} internal_libxs_predict_smooth_t;

/** What fitting the smoother of any output reads. */
typedef struct internal_libxs_predict_smooth_ctx_t {
  internal_libxs_predict_smooth_t* rows;
  int *row, *fold; /* rows of the corpus, those not held back first, and their fold */
  float* dist; /* squared distances, strip by strip */
  double unit; /* the median of them */
  int n, nfit; /* rows, and those not held back */
  volatile int failed;
} internal_libxs_predict_smooth_ctx_t;

/** What fitting one output needs. */
typedef struct internal_libxs_predict_smooth_fit_t {
  float* like; /* as the distances are arranged */
  float *target, *root; /* n per score, and the root of each row's weight */
  /* ld per score and system: solutions and directions by ridge, what is left, a product */
  double *x, *p, *rest, *image;
  double *now, *last; /* per ridge, score, and system: how it follows the first ridge */
  double *rho, *alpha, *beta, *goal, *level; /* per score and system */
  double* part; /* per block of rows, ridge, and slope: the loss */
  double loss, scale, ridge, slope; /* the least, and what it was with */
  int* live; /* per score and system: not solved yet */
  int ld, top; /* rows a vector has room for, and the width of the least loss */
  volatile int failed;
} internal_libxs_predict_smooth_fit_t;


/** Replaces values, none above zero, by their exponential. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_exp(float* x, int n)
{
  union { float f[64]; int i[64]; } pow2;
  int i, j;
  for (i = 0; i < n; i += 64) {
    const int m = LIBXS_MIN(64, n - i);
    float* const LIBXS_RESTRICT y = x + i;
    LIBXS_PRAGMA_SIMD
    for (j = 0; j < m; ++j) {
      const float v = LIBXS_MAX(y[j], -87.f);
      const int k = (int)(v * 1.44269504f - 0.5f);
      const float r = (v - k * 0.693359375f) + k * 2.12194440e-4f;
      const float p = ((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r
        + 4.1665795894e-2f) * r + 1.6666665459e-1f) * r + 5.0000001201e-1f;
      pow2.i[j] = (k + 127) << 23;
      y[j] = p * r * r + r + 1.f;
    }
    LIBXS_PRAGMA_SIMD
    for (j = 0; j < m; ++j) y[j] *= pow2.f[j];
  }
}


/** Quantile of the standard normal distribution (P. J. Acklam's approximation). */
LIBXS_API_INLINE double internal_libxs_predict_smooth_normal(double p)
{
  const double u = LIBXS_MIN(p, 1 - p);
  double result;
  if (0 >= u) result = -8;
  else if (0.02425 > u) {
    const double q = sqrt(-2 * log(u));
    result = (((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q
      - 2.400758277161838e+00) * q - 2.549732539343734e+00) * q
      + 4.374664141464968e+00) * q + 2.938163982698783e+00)
      / ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q
      + 2.445134137142996e+00) * q + 3.754408661907416e+00) * q + 1);
  }
  else {
    const double q = u - 0.5, r = q * q;
    result = (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r
      - 2.759285104469687e+02) * r + 1.383577518672690e+02) * r
      - 3.066479806614716e+01) * r + 2.506628277459239e+00) * q
      / (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r
      - 1.556989798598866e+02) * r + 6.680131188771972e+01) * r
      - 1.328068155288572e+01) * r + 1);
  }
  return (0.5 < p) ? -result : result;
}


/** The position of a value among the quantiles of an input, as a normal score. */
LIBXS_API_INLINE float internal_libxs_predict_smooth_score(const float quant[], int n, float x)
{
  int lo = 0, hi = n;
  double result;
  while (lo < hi) { /* quantiles below the value */
    const int mid = lo + (hi - lo) / 2;
    if (quant[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  for (hi = lo; hi < n && quant[hi] == x; ++hi);
  if (0 == lo && lo == hi) result = 0;
  else if (n == lo) result = 1;
  else if (lo < hi) result = 0.5 * (lo + hi - 1) / (n - 1);
  else {
    result = (lo - 1 + ((double)x - quant[lo - 1]) / ((double)quant[lo] - quant[lo - 1]))
      / (n - 1);
  }
  result = internal_libxs_predict_smooth_normal(result);
  return (float)LIBXS_CLMP(result, -3.5, 3.5);
}


LIBXS_API_INLINE float internal_libxs_predict_smooth_value(double x)
{
  const double limit = 0.5 * INTERNAL_LIBXS_PREDICT_SMOOTH_ABSENT;
  return LIBXS_NOTNAN(x) ? (float)LIBXS_CLMP(x, -limit, limit)
    : INTERNAL_LIBXS_PREDICT_SMOOTH_ABSENT;
}


/** Deviation and rank of a value of column j; an absent one is as the median. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_read(
  const internal_libxs_predict_smooth_t* s, int j, float value, float* dev, float* score)
{
  *dev = *score = 0;
  if (0 != (INTERNAL_LIBXS_PREDICT_SMOOTH_NUMBER & s->kind[j])
    && INTERNAL_LIBXS_PREDICT_SMOOTH_ABSENT != value)
  {
    const double z = ((double)value - s->mid[j]) * s->inv[j];
    *dev = (float)LIBXS_CLMP(z, -5, 5);
    *score = internal_libxs_predict_smooth_score(
      s->quant + (size_t)j * s->nquant, s->nquant, value);
  }
}


/** Adds to the squared distances of n rows from begin on what column j tells of a query. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_add(
  const internal_libxs_predict_smooth_t* s, int j, float value, float dev, float score,
  int begin, int n, float* LIBXS_RESTRICT dist)
{
  const float absent = INTERNAL_LIBXS_PREDICT_SMOOTH_ABSENT;
  const size_t at = (size_t)j * s->n + begin;
  const float* const LIBXS_RESTRICT v = s->value + at;
  int i;
  if (0 != (INTERNAL_LIBXS_PREDICT_SMOOTH_NUMBER & s->kind[j])) {
    const float* const LIBXS_RESTRICT a = s->dev + at;
    const float* const LIBXS_RESTRICT b = s->score + at;
    LIBXS_PRAGMA_SIMD
    for (i = 0; i < n; ++i) {
      const float da = a[i] - dev, db = b[i] - score;
      dist[i] += da * da + db * db;
    }
  }
  if (0 != (INTERNAL_LIBXS_PREDICT_SMOOTH_LEVEL & s->kind[j])) {
    LIBXS_PRAGMA_SIMD
    for (i = 0; i < n; ++i) dist[i] += (v[i] == value) ? 0.f : 2.f;
  }
  else if (absent == value) {
    LIBXS_PRAGMA_SIMD
    for (i = 0; i < n; ++i) dist[i] += (v[i] == absent) ? 0.f : 1.f;
  }
  else if (0 == s->whole[j]) {
    LIBXS_PRAGMA_SIMD
    for (i = 0; i < n; ++i) dist[i] += (v[i] == absent) ? 1.f : 0.f;
  }
}


LIBXS_API_INLINE void internal_libxs_predict_smooth_free(internal_libxs_predict_smooth_t* s)
{
  if (NULL != s) {
    free(s->input);
    free(s->mid);
    free(s->quant);
    free(s->value);
    free(s);
  }
}


/** Room for n rows of m columns with nquant quantiles each. */
LIBXS_API_INLINE internal_libxs_predict_smooth_t* internal_libxs_predict_smooth_alloc(
  int n, int m, int nquant)
{
  internal_libxs_predict_smooth_t* result = (internal_libxs_predict_smooth_t*)calloc(
    1, sizeof(internal_libxs_predict_smooth_t));
  if (NULL != result) {
    const size_t size = (size_t)n * m;
    result->n = n;
    result->m = m;
    result->nquant = nquant;
    result->input = (int*)calloc((size_t)m * 3, sizeof(int));
    result->mid = (float*)calloc((size_t)m * 2, sizeof(float));
    result->quant = (float*)malloc((size_t)m * nquant * sizeof(float));
    result->value = (float*)malloc(3 * size * sizeof(float));
    if (NULL != result->input && NULL != result->mid && NULL != result->quant
      && NULL != result->value)
    {
      result->kind = result->input + m;
      result->whole = result->kind + m;
      result->inv = result->mid + m;
      result->dev = result->value + size;
      result->score = result->dev + size;
    }
    else {
      internal_libxs_predict_smooth_free(result);
      result = NULL;
    }
  }
  return result;
}


/** Deviations and ranks of the rows, in the columns [begin, end). */
LIBXS_API_INLINE void internal_libxs_predict_smooth_rows(
  const internal_libxs_predict_smooth_t* s, int begin, int end)
{
  int i, j;
  for (j = begin; j < end; ++j) {
    const size_t at = (size_t)j * s->n;
    s->whole[j] = 1;
    for (i = 0; i < s->n; ++i) {
      if (INTERNAL_LIBXS_PREDICT_SMOOTH_ABSENT == s->value[at + i]) s->whole[j] = 0;
      internal_libxs_predict_smooth_read(
        s, j, s->value[at + i], s->dev + at + i, s->score + at + i);
    }
  }
}


/** Answer of n rows' coefficients: nc class shares, or a quantity. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_answer(
  const internal_libxs_predict_smooth_t* s, const float* coef, int n, double scale,
  double slope, int kn, int regress, const double* inputs, double* dist)
{
  float d[LIBXS_PREDICT_SMOOTH_NROWS];
  int i, j, k;
  memset(d, 0, (size_t)n * sizeof(float));
  for (j = 0; j < s->m; ++j) {
    const float value = internal_libxs_predict_smooth_value(inputs[s->input[j]]);
    float dev, score;
    internal_libxs_predict_smooth_read(s, j, value, &dev, &score);
    internal_libxs_predict_smooth_add(s, j, value, dev, score, 0, n, d);
  }
  { const float by = (float)-scale;
    LIBXS_PRAGMA_SIMD
    for (i = 0; i < n; ++i) d[i] *= by;
  }
  internal_libxs_predict_smooth_exp(d, n);
  for (k = 0; k < kn; ++k) { /* a score's level follows its coefficients */
    const float* const a = coef + (size_t)k * (n + 1);
    double sum = a[n];
    LIBXS_PRAGMA_SIMD_REDUCTION(+:sum)
    for (i = 0; i < n; ++i) sum += a[i] * d[i];
    dist[k] = sum;
  }
  if (0 == regress) {
    if (1 == kn) {
      dist[1] = 1.0 / (1.0 + exp(-slope * (2 * dist[0] - 1)));
      dist[0] = 1.0 - dist[1];
    }
    else {
      double top = dist[0], sum = 0;
      for (k = 1; k < kn; ++k) top = LIBXS_MAX(top, dist[k]);
      for (k = 0; k < kn; ++k) {
        dist[k] = exp(slope * (dist[k] - top));
        sum += dist[k];
      }
      for (k = 0; k < kn; ++k) dist[k] /= sum;
    }
  }
}


LIBXS_API_INLINE void internal_libxs_predict_smooth_ctx_free(
  internal_libxs_predict_smooth_ctx_t* c)
{
  if (NULL != c) {
    internal_libxs_predict_smooth_free(c->rows);
    free(c->row);
    free(c->fold);
    free(c->dist);
    free(c);
  }
}


/** Picks the rows, those not in hold first. NULL: there is no smoother. */
LIBXS_API_INLINE internal_libxs_predict_smooth_ctx_t* internal_libxs_predict_smooth_begin(
  const libxs_predict_t* model, const unsigned char* hold)
{
  const char* const env = getenv("LIBXS_PREDICT_SMOOTH");
  const int p = model->nentries, m = model->rf->nraw;
  internal_libxs_predict_smooth_ctx_t* result = NULL;
  int limit = LIBXS_MIN(LIBXS_PREDICT_SMOOTH_NROWS, LIBXS_PREDICT_SMOOTH_VALUES / m);
  while (4.0 * LIBXS_PREDICT_SMOOTH_NROWS * LIBXS_PREDICT_SMOOTH_NROWS
    < (double)limit * limit * model->rf->noutputs)
  { /* several outputs at once need their share of memory */
    limit /= 2;
  }
  if ((NULL == env || 0 != atoi(env)) && LIBXS_PREDICT_SMOOTH_MINROWS <= limit) {
    result = (internal_libxs_predict_smooth_ctx_t*)calloc(
      1, sizeof(internal_libxs_predict_smooth_ctx_t));
  }
  if (NULL != result) {
    const int* const rep = model->input_rep;
    const size_t coprime = libxs_coprime2((size_t)p);
    int held, i;
    limit = LIBXS_MIN(limit, p);
    result->row = (int*)malloc((size_t)limit * sizeof(int));
    result->fold = (int*)malloc((size_t)limit * sizeof(int));
    result->dist = (float*)malloc((size_t)limit * sizeof(float)
      * INTERNAL_LIBXS_PREDICT_SMOOTH_NBLOCK(limit) * INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK);
    if (NULL != result->row && NULL != result->fold && NULL != result->dist) {
      for (held = 0; held < 2; ++held) {
        for (i = 0; i < p && result->n < limit; ++i) {
          const int row = (p == limit) ? i
            : (int)LIBXS_SHUFFLE_INDEX((size_t)i, (size_t)p, coprime, model->rf->seed);
          if (((0 != hold[row]) ? 1 : 0) == held) {
            /* equal inputs are in the same fold */
            const uint64_t u = ((uint64_t)((NULL != rep) ? rep[row] : row) + 1)
              * 0x9E3779B97F4A7C15uLL;
            result->fold[result->n] = (int)((u >> 32) % INTERNAL_LIBXS_PREDICT_SMOOTH_NFOLD);
            result->row[result->n++] = row;
          }
        }
        if (0 == held) result->nfit = result->n;
      }
    }
    if (LIBXS_PREDICT_SMOOTH_MINROWS > result->nfit) {
      internal_libxs_predict_smooth_ctx_free(result);
      result = NULL;
    }
  }
  return result;
}


/**
 * Scales of input j over the rows, and how it counts (zero: it is constant); v has
 * room for a value per row and quant for the quantiles.
 */
LIBXS_API_INLINE int internal_libxs_predict_smooth_input(const libxs_predict_t* model,
  const internal_libxs_predict_smooth_ctx_t* c, int j, int nquant, double* v,
  float* mid, float* inv, float* quant)
{
  int result = 0, n = 0, nlevel = 0, i;
  for (i = 0; i < c->n; ++i) {
    const float x = internal_libxs_predict_smooth_value(model->entries[c->row[i]].inputs[j]);
    if (INTERNAL_LIBXS_PREDICT_SMOOTH_ABSENT != x) v[n++] = x;
  }
  if (0 < n) {
    double mean = 0, var = 0;
    libxs_sort(v, n, sizeof(double), libxs_cmp_f64, NULL);
    for (i = 0; i < n; ++i) {
      if (0 == i || v[i - 1] < v[i]) ++nlevel;
      mean += v[i] / n;
    }
    for (i = 0; i < n; ++i) var += (v[i] - mean) * (v[i] - mean) / n;
    *mid = (float)(0.5 * v[(n - 1) / 2] + 0.5 * v[n / 2]);
    /* over every row, the absent ones being at the median */
    var = (var + (mean - *mid) * (mean - *mid)) * n / c->n;
    mean = (mean - *mid) * n / c->n;
    var -= mean * mean;
    *inv = (float)((0 < var) ? (1.0 / sqrt(var)) : 0);
    for (i = 0; i < nquant; ++i) {
      const double at = (double)i * (n - 1) / (nquant - 1);
      const int k = (int)at;
      quant[i] = (float)(v[k] + ((n - 1 > k) ? ((at - k) * (v[k + 1] - v[k])) : 0));
    }
    if (2 < nlevel && INTERNAL_LIBXS_PREDICT_SMOOTH_NLEVEL >= nlevel) {
      result |= INTERNAL_LIBXS_PREDICT_SMOOTH_LEVEL;
    }
    if (1 < nlevel && 0 < *inv) result |= INTERNAL_LIBXS_PREDICT_SMOOTH_NUMBER;
    if (0 == result && c->n > n) result = INTERNAL_LIBXS_PREDICT_SMOOTH_LEVEL;
  }
  return result;
}


/** Prepares the rows and their distances; every task of the team takes part. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_prepare(libxs_barrier_t* team,
  const libxs_predict_t* model, internal_libxs_predict_smooth_ctx_t* c, int tid, int ntasks)
{
  const int m = model->rf->nraw, nquant = LIBXS_MIN(c->n, INTERNAL_LIBXS_PREDICT_SMOOTH_NQUANT);
  internal_libxs_predict_smooth_t* s;
  const int nblock = INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK;
  int pool = 0, begin, end, b, i, j;
  double* const v = (double*)LIBXS_PREDICT_MALLOC((size_t)c->n * sizeof(double), pool);
  if (NULL == v) LIBXS_ATOMIC_STORE(&c->failed, 1, LIBXS_ATOMIC_SEQ_CST);
  if (0 == tid) {
    c->rows = internal_libxs_predict_smooth_alloc(c->n, m, nquant);
    if (NULL == c->rows) LIBXS_ATOMIC_STORE(&c->failed, 1, LIBXS_ATOMIC_SEQ_CST);
  }
  libxs_barrier_wait(team);
  s = c->rows;
  if (0 == c->failed) {
    internal_libxs_predict_split(m, tid, ntasks, &begin, &end);
    for (j = begin; j < end; ++j) {
      s->input[j] = j;
      s->kind[j] = internal_libxs_predict_smooth_input(model, c, j, nquant, v,
        s->mid + j, s->inv + j, s->quant + (size_t)j * nquant);
    }
    libxs_barrier_wait(team);
    if (0 == tid) { /* the columns that tell something */
      int k = 0;
      for (j = 0; j < m; ++j) if (0 != s->kind[j]) {
        s->input[k] = j;
        s->kind[k] = s->kind[j];
        s->mid[k] = s->mid[j];
        s->inv[k] = s->inv[j];
        memmove(s->quant + (size_t)k * nquant, s->quant + (size_t)j * nquant,
          (size_t)nquant * sizeof(float));
        ++k;
      }
      s->m = k;
      if (0 == k) c->failed = 1;
    }
    libxs_barrier_wait(team);
  }
  if (0 == c->failed) {
    internal_libxs_predict_split(s->m, tid, ntasks, &begin, &end);
    for (j = begin; j < end; ++j) {
      float* const value = s->value + (size_t)j * s->n;
      for (i = 0; i < s->n; ++i) {
        value[i] = internal_libxs_predict_smooth_value(
          model->entries[c->row[i]].inputs[s->input[j]]);
      }
    }
    internal_libxs_predict_smooth_rows(s, begin, end);
    libxs_barrier_wait(team);
    internal_libxs_predict_split(
      INTERNAL_LIBXS_PREDICT_SMOOTH_NBLOCK(c->n), tid, ntasks, &begin, &end);
    for (b = begin; b < end; ++b) {
      const int first = b * nblock, n = LIBXS_MIN(nblock, c->n - first);
      float* d = c->dist + INTERNAL_LIBXS_PREDICT_SMOOTH_STRIP(c, b);
      memset(d, 0, (size_t)c->n * nblock * sizeof(float));
      for (i = 0; i < c->n; ++i, d += nblock) {
        for (j = 0; j < s->m; ++j) {
          const size_t at = (size_t)j * s->n + i;
          internal_libxs_predict_smooth_add(
            s, j, s->value[at], s->dev[at], s->score[at], first, n, d);
        }
      }
    }
    libxs_barrier_wait(team);
    if (0 == tid) { /* the median over pairs of rows, as many as v has room for */
      int n = 0;
      for (i = 0; i < c->n; ++i) {
        const int k = (int)(((uint64_t)(i + 1) * 0x9E3779B1u >> 8) % c->n);
        const float d = c->dist[INTERNAL_LIBXS_PREDICT_SMOOTH_STRIP(c, k / nblock)
          + (size_t)i * nblock + k % nblock];
        if (0 < d) v[n++] = d;
      }
      if (0 < n) {
        libxs_sort(v, n, sizeof(double), libxs_cmp_f64, NULL);
        c->unit = v[n / 2];
      }
      else c->failed = 1;
    }
  }
  LIBXS_PREDICT_FREE(v, pool);
  libxs_barrier_wait(team);
}


LIBXS_API_INLINE void internal_libxs_predict_smooth_fit_free(
  internal_libxs_predict_smooth_fit_t* f)
{
  if (NULL != f) {
    free(f->like);
    free(f->target);
    free(f->x);
    free(f->now);
    free(f->live);
    free(f);
  }
}


/** Room to fit kn scores. */
LIBXS_API_INLINE internal_libxs_predict_smooth_fit_t* internal_libxs_predict_smooth_fit(
  const internal_libxs_predict_smooth_ctx_t* c, int kn)
{
  const size_t n = (size_t)c->n, nr = INTERNAL_LIBXS_PREDICT_SMOOTH_NRIDGE;
  const size_t ld = (n / 8 + 2) * 8; /* vectors start at different places of a page */
  const size_t ncol = (size_t)kn * (INTERNAL_LIBXS_PREDICT_SMOOTH_NFOLD + 1);
  const size_t nblock = INTERNAL_LIBXS_PREDICT_SMOOTH_NBLOCK(n);
  internal_libxs_predict_smooth_fit_t* result = (internal_libxs_predict_smooth_fit_t*)calloc(
    1, sizeof(internal_libxs_predict_smooth_fit_t));
  if (NULL != result) {
    result->like = (float*)malloc(
      n * nblock * INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK * sizeof(float));
    result->target = (float*)malloc(n * (kn + 1) * sizeof(float));
    result->x = (double*)malloc(ld * ncol * (2 * nr + 2) * sizeof(double));
    result->now = (double*)malloc((ncol * (2 * nr + 5)
      + nblock * nr * INTERNAL_LIBXS_PREDICT_SMOOTH_NSLOPE) * sizeof(double));
    result->live = (int*)malloc(ncol * sizeof(int));
    if (NULL != result->like && NULL != result->target && NULL != result->x
      && NULL != result->now && NULL != result->live)
    {
      result->root = result->target + n * kn;
      result->p = result->x + ld * ncol * nr;
      result->rest = result->p + ld * ncol * nr;
      result->image = result->rest + ld * ncol;
      result->last = result->now + ncol * nr;
      result->rho = result->last + ncol * nr;
      result->alpha = result->rho + ncol;
      result->beta = result->alpha + ncol;
      result->goal = result->beta + ncol;
      result->level = result->goal + ncol;
      result->part = result->level + ncol;
      result->loss = HUGE_VAL;
      result->ld = (int)ld;
    }
    else {
      internal_libxs_predict_smooth_fit_free(result);
      result = NULL;
    }
  }
  return result;
}


/** Products of a strip of the likeness with the live of ncol vectors (n values, ld apart). */
LIBXS_API_INLINE void internal_libxs_predict_smooth_mul(const float* strip, const double* x,
  const int* live, int ld, int n, int ncol, double* out)
{
  const int nblock = INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK;
  int i, j, k;
  memset(out, 0, (size_t)ncol * nblock * sizeof(double));
  for (j = 0; j + 3 < n; j += 4) {
    const float* const LIBXS_RESTRICT a = strip + (size_t)j * nblock;
    for (k = 0; k < ncol; ++k) if (NULL == live || 0 != live[k]) {
      const double* const v = x + (size_t)k * ld + j;
      const double v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
      double* const LIBXS_RESTRICT y = out + (size_t)k * nblock;
      LIBXS_PRAGMA_SIMD
      for (i = 0; i < INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK; ++i) {
        y[i] += v0 * a[i] + v1 * a[i + INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK]
          + v2 * a[i + 2 * INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK]
          + v3 * a[i + 3 * INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK];
      }
    }
  }
  for (; j < n; ++j) {
    const float* const LIBXS_RESTRICT a = strip + (size_t)j * nblock;
    for (k = 0; k < ncol; ++k) if (NULL == live || 0 != live[k]) {
      const double v0 = x[(size_t)k * ld + j];
      double* const LIBXS_RESTRICT y = out + (size_t)k * nblock;
      LIBXS_PRAGMA_SIMD
      for (i = 0; i < INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK; ++i) y[i] += v0 * a[i];
    }
  }
}


/** A vector's product with the matrix is known: next solution, rest, and directions. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_step(internal_libxs_predict_smooth_fit_t* f,
  const double ridge[], int nridge, int n, int ncol, int col)
{
  const size_t size = (size_t)f->ld * ncol, at = (size_t)f->ld * col;
  double* const LIBXS_RESTRICT rest = f->rest + at;
  const double* const LIBXS_RESTRICT image = f->image + at;
  const double* const step = f->p + at;
  double dot = 0, next = 0;
  int i, r;
  LIBXS_PRAGMA_SIMD_REDUCTION(+:dot)
  for (i = 0; i < n; ++i) dot += step[i] * image[i];
  if (0 < dot) {
    const double alpha = f->rho[col] / dot;
    double beta;
    LIBXS_PRAGMA_SIMD_REDUCTION(+:next)
    for (i = 0; i < n; ++i) {
      rest[i] -= alpha * image[i];
      next += rest[i] * rest[i];
    }
    beta = next / f->rho[col];
    for (r = 0; r < nridge; ++r) { /* those of the other ridges are multiples */
      double* const LIBXS_RESTRICT x = f->x + size * r + at;
      double* const LIBXS_RESTRICT p = f->p + size * r + at;
      const double now = f->now[r * ncol + col], last = f->last[r * ncol + col];
      if (1E-30 < now) {
        const double follow = now * last * f->alpha[col]
          / (alpha * f->beta[col] * (last - now)
            + last * f->alpha[col] * (1 + (ridge[r] - ridge[0]) * alpha));
        const double ratio = follow / now, ar = alpha * ratio, br = beta * ratio * ratio;
        LIBXS_PRAGMA_SIMD
        for (i = 0; i < n; ++i) {
          x[i] += ar * p[i];
          p[i] = follow * rest[i] + br * p[i];
        }
        f->last[r * ncol + col] = now;
        f->now[r * ncol + col] = follow;
      }
    }
    f->alpha[col] = alpha;
    f->beta[col] = beta;
    f->rho[col] = next;
  }
  if (0 >= dot || next <= f->goal[col]) f->live[col] = 0;
}


/** Starts a system: the rows of its fold do not take part (negative: all of them do). */
LIBXS_API_INLINE void internal_libxs_predict_smooth_start(
  const internal_libxs_predict_smooth_ctx_t* c, internal_libxs_predict_smooth_fit_t* f,
  const float* y, int fold, int nridge, int n, int ncol, int col)
{
  const size_t size = (size_t)f->ld * ncol, at = (size_t)f->ld * col;
  double* const rest = f->rest + at;
  double sum = 0, weight = 0, rho = 0;
  int i, r;
  for (i = 0; i < n; ++i) if (fold != c->fold[i]) {
    const double w = (double)f->root[i] * f->root[i];
    sum += w * y[i];
    weight += w;
  }
  f->level[col] = (0 < weight) ? (sum / weight) : 0;
  for (i = 0; i < n; ++i) {
    rest[i] = (fold != c->fold[i]) ? (f->root[i] * (y[i] - f->level[col])) : 0;
    rho += rest[i] * rest[i];
  }
  for (r = 0; r < nridge; ++r) {
    memset(f->x + size * r + at, 0, (size_t)n * sizeof(double));
    memcpy(f->p + size * r + at, rest, (size_t)n * sizeof(double));
    f->now[r * ncol + col] = f->last[r * ncol + col] = 1;
  }
  f->alpha[col] = 1;
  f->beta[col] = 0;
  f->rho[col] = rho;
  f->goal[col] = LIBXS_PREDICT_SMOOTH_ACCURACY * rho;
  f->live[col] = (0 < rho) ? 1 : 0;
}


/**
 * Solves (likeness + ridge) * x = target for the first n rows, every ridge (ascending)
 * and score, and with several systems once more without the rows of each fold; out has
 * room for a block per score and system. Every task of the team takes part.
 */
LIBXS_API_INLINE void internal_libxs_predict_smooth_solve(libxs_barrier_t* team,
  const internal_libxs_predict_smooth_ctx_t* c, internal_libxs_predict_smooth_fit_t* f,
  const double ridge[], int nridge, int kn, int nsys, int n, double* out, int tid, int ntasks)
{
  const int nblock = INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK, ncol = kn * nsys;
  int first, last, step, col, i;
  for (col = tid; col < ncol; col += ntasks) {
    internal_libxs_predict_smooth_start(c, f, f->target + (size_t)(col % kn) * c->n,
      (1 < nsys) ? (col / kn) : -1, nridge, n, ncol, col);
  }
  libxs_barrier_wait(team);
  internal_libxs_predict_split(
    INTERNAL_LIBXS_PREDICT_SMOOTH_NBLOCK(n), tid, ntasks, &first, &last);
  for (step = 0; step < LIBXS_PREDICT_SMOOTH_NCG; ++step) {
    int live = 0, b;
    for (col = 0; col < ncol; ++col) live += f->live[col];
    if (0 == live) step = LIBXS_PREDICT_SMOOTH_NCG;
    else {
      for (b = first; b < last; ++b) {
        const int begin = b * nblock, end = LIBXS_MIN(begin + nblock, n);
        internal_libxs_predict_smooth_mul(f->like + INTERNAL_LIBXS_PREDICT_SMOOTH_STRIP(c, b),
          f->p, f->live, f->ld, n, ncol, out);
        for (col = 0; col < ncol; ++col) if (0 != f->live[col]) {
          const double* const LIBXS_RESTRICT p = f->p + (size_t)col * f->ld + begin;
          const double* const LIBXS_RESTRICT y = out + (size_t)col * nblock;
          double* const LIBXS_RESTRICT v = f->image + (size_t)col * f->ld + begin;
          const int fold = (1 < nsys) ? (col / kn) : -1;
          for (i = 0; i < end - begin; ++i) {
            v[i] = (fold != c->fold[begin + i]) ? (y[i] + ridge[0] * p[i]) : 0;
          }
        }
      }
      libxs_barrier_wait(team);
      for (col = tid; col < ncol; col += ntasks) if (0 != f->live[col]) {
        internal_libxs_predict_smooth_step(f, ridge, nridge, n, ncol, col);
      }
      libxs_barrier_wait(team);
    }
  }
}


/** The likeness exp(-scale * distance) of the first n rows, by the roots of their weights. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_like(libxs_barrier_t* team,
  const internal_libxs_predict_smooth_ctx_t* c, internal_libxs_predict_smooth_fit_t* f,
  double scale, int n, int tid, int ntasks)
{
  const int nblock = INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK;
  const float by = (float)-scale;
  int first, last, b, i, j;
  internal_libxs_predict_split(
    INTERNAL_LIBXS_PREDICT_SMOOTH_NBLOCK(n), tid, ntasks, &first, &last);
  for (b = first; b < last; ++b) {
    const size_t at = INTERNAL_LIBXS_PREDICT_SMOOTH_STRIP(c, b);
    const float* const LIBXS_RESTRICT root = f->root + (size_t)b * nblock;
    const int nrows = LIBXS_MIN(nblock, c->n - b * nblock);
    for (i = 0; i < n; ++i) {
      const float* const LIBXS_RESTRICT d = c->dist + at + (size_t)i * nblock;
      float* const LIBXS_RESTRICT a = f->like + at + (size_t)i * nblock;
      LIBXS_PRAGMA_SIMD
      for (j = 0; j < INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK; ++j) a[j] = by * d[j];
      internal_libxs_predict_smooth_exp(a, INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK);
      LIBXS_PRAGMA_SIMD
      for (j = 0; j < nrows; ++j) a[j] *= f->root[i] * root[j];
    }
  }
  libxs_barrier_wait(team);
}


/** What the left-out rows of block b lose, added to loss by ridge and slope. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_loss(
  const internal_libxs_predict_smooth_ctx_t* c, const internal_libxs_predict_smooth_fit_t* f,
  const double slope[], int nslope, int kn, int nsys, int regress, int n, int b, double* out,
  double* loss)
{
  const int nblock = INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK, ncol = kn * nsys;
  const int begin = b * nblock, end = LIBXS_MIN(begin + nblock, n);
  int r, i, j, k;
  for (r = 0; r < INTERNAL_LIBXS_PREDICT_SMOOTH_NRIDGE; ++r, loss += nslope) {
    internal_libxs_predict_smooth_mul(f->like + INTERNAL_LIBXS_PREDICT_SMOOTH_STRIP(c, b),
      f->x + (size_t)f->ld * ncol * r, NULL, f->ld, n,
      kn * INTERNAL_LIBXS_PREDICT_SMOOTH_NFOLD, out);
    for (i = begin; i < end; ++i) if (0 < f->root[i]) {
      const double weight = (double)f->root[i] * f->root[i];
      double q[LIBXS_PREDICT_SMOOTH_NCLASS];
      double y = f->target[i], top = -HUGE_VAL;
      for (k = 0; k < kn; ++k) {
        const int col = c->fold[i] * kn + k;
        q[k] = out[(size_t)col * nblock + i - begin] / f->root[i] + f->level[col];
        if (1 < kn && 0 < f->target[(size_t)k * c->n + i]) y = q[k];
        top = LIBXS_MAX(top, q[k]);
      }
      if (0 != regress) loss[0] += weight * (y - q[0]) * (y - q[0]);
      else for (j = 0; j < nslope; ++j) {
        if (1 == kn) { /* log(1 + exp(s)) - y * s, for either sign of s */
          const double s = slope[j] * (2 * q[0] - 1);
          loss[j] += weight * (LIBXS_MAX(s, 0) - y * s + log(1.0 + exp(-LIBXS_FABS(s))));
        }
        else {
          double sum = 0;
          for (k = 0; k < kn; ++k) sum += exp(slope[j] * (q[k] - top));
          loss[j] += weight * (log(sum) - slope[j] * (y - top));
        }
      }
    }
  }
}


/** Reads an output: y holds a label or a quantity per row of the corpus. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_target(const libxs_predict_t* model,
  const internal_libxs_predict_smooth_ctx_t* c, internal_libxs_predict_smooth_fit_t* f,
  const float* y, int kn, int regress)
{
  double sum = 0;
  int i, k;
  for (i = 0; i < c->n; ++i) {
    const int row = c->row[i];
    const double w = (0 != model->has_eweight) ? model->entries[row].weight : 1.0;
    f->root[i] = (float)sqrt(LIBXS_MAX(w, 0));
    sum += w / c->n;
    for (k = 0; k < kn; ++k) {
      f->target[(size_t)k * c->n + i] = (0 != regress) ? y[row]
        : ((((1 == kn) ? 1 : k) == (int)y[row]) ? 1.f : 0.f);
    }
  }
  if (0 != model->has_eweight && 0 < sum) { /* a ridge is in units of a row of weight one */
    for (i = 0; i < c->n; ++i) f->root[i] = (float)(f->root[i] / sqrt(sum));
  }
}


/** The coefficients of n rows and the level in the output's units, score by score. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_store(
  const internal_libxs_predict_smooth_fit_t* f, const double* x, const double* level,
  int kn, int n, double scale, double mean, float* coef)
{
  int i, k;
  for (k = 0; k < kn; ++k, x += f->ld, coef += n + 1) {
    for (i = 0; i < n; ++i) coef[i] = (float)(scale * f->root[i] * x[i]);
    coef[n] = (float)(scale * level[k] + mean);
  }
}


/**
 * Tries a width on the first n rows with every ridge and slope, and if the folds lose
 * less than before keeps those and the coefficients. Every task of the team takes part.
 */
LIBXS_API_INLINE void internal_libxs_predict_smooth_trial(libxs_barrier_t* team,
  const internal_libxs_predict_smooth_ctx_t* c, internal_libxs_predict_smooth_fit_t* f,
  int width, int kn, int regress, int n, float* coef, double* out, int tid, int ntasks)
{
  static const double ridge[INTERNAL_LIBXS_PREDICT_SMOOTH_NRIDGE] = {
    1E-4, 1E-3, 1E-2, 1E-1, 1, 10 };
  static const double slope[INTERNAL_LIBXS_PREDICT_SMOOTH_NSLOPE] = { 1, 2, 4, 8, 16, 32 };
  static const double widths[INTERNAL_LIBXS_PREDICT_SMOOTH_NWIDTH] = { 0.1, 0.3, 1, 3, 10, 30 };
  const double scale = 1.0 / (widths[width] * c->unit);
  const int nridge = INTERNAL_LIBXS_PREDICT_SMOOTH_NRIDGE;
  const int nslope = (0 != regress) ? 1 : INTERNAL_LIBXS_PREDICT_SMOOTH_NSLOPE;
  const int nfold = INTERNAL_LIBXS_PREDICT_SMOOTH_NFOLD, nsys = nfold + 1;
  const int nblock = INTERNAL_LIBXS_PREDICT_SMOOTH_NBLOCK(n);
  int first, last, b, j;
  internal_libxs_predict_split(nblock, tid, ntasks, &first, &last);
  internal_libxs_predict_smooth_like(team, c, f, scale, n, tid, ntasks);
  internal_libxs_predict_smooth_solve(
    team, c, f, ridge, nridge, kn, nsys, n, out, tid, ntasks);
  for (b = first; b < last; ++b) {
    double* const part = f->part + (size_t)b * nridge * nslope;
    memset(part, 0, (size_t)nridge * nslope * sizeof(double));
    internal_libxs_predict_smooth_loss(
      c, f, slope, nslope, kn, nsys, regress, n, b, out, part);
  }
  libxs_barrier_wait(team);
  if (0 == tid) {
    int top = -1;
    for (j = 0; j < nridge * nslope; ++j) {
      double loss = 0;
      for (b = 0; b < nblock; ++b) loss += f->part[(size_t)b * nridge * nslope + j];
      if (loss < f->loss) {
        f->loss = loss;
        top = j;
      }
    }
    if (0 <= top) {
      f->top = width;
      f->scale = scale;
      f->ridge = ridge[top / nslope];
      f->slope = slope[top % nslope];
      internal_libxs_predict_smooth_store(f, f->x
        + (size_t)f->ld * kn * (nsys * (top / nslope) + nfold), f->level + kn * nfold,
        kn, n, 1, 0, coef);
    }
  }
  libxs_barrier_wait(team);
}


/**
 * Finds width, ridge and slope by folds over the rows that are not held back, and the
 * coefficients of these rows. Every task of the team takes part.
 */
LIBXS_API_INLINE void internal_libxs_predict_smooth_search(libxs_barrier_t* team,
  const internal_libxs_predict_smooth_ctx_t* c, internal_libxs_predict_smooth_fit_t* f,
  int kn, int regress, float* coef, double* out, int tid, int ntasks)
{
  const int n = LIBXS_MIN(c->nfit, LIBXS_PREDICT_SMOOTH_NTRIAL);
  int w;
  for (w = 0; w < INTERNAL_LIBXS_PREDICT_SMOOTH_NWIDTH; ++w) {
    internal_libxs_predict_smooth_trial(
      team, c, f, w, kn, regress, n, coef, out, tid, ntasks);
  }
  if (n < c->nfit) { /* more rows suit a smaller width */
    const int top = f->top;
    libxs_barrier_wait(team);
    if (0 == tid) f->loss = HUGE_VAL;
    libxs_barrier_wait(team);
    for (w = top; w >= LIBXS_MAX(top - 1, 0); --w) {
      internal_libxs_predict_smooth_trial(
        team, c, f, w, kn, regress, c->nfit, coef, out, tid, ntasks);
    }
  }
}


/** The coefficients of every row with what was found; the whole team takes part. */
LIBXS_API_INLINE void internal_libxs_predict_smooth_final(libxs_barrier_t* team,
  const internal_libxs_predict_smooth_ctx_t* c, internal_libxs_predict_smooth_fit_t* f,
  int kn, double scale, double mean, float* coef, double* out, int tid, int ntasks)
{
  internal_libxs_predict_smooth_like(team, c, f, f->scale, c->n, tid, ntasks);
  internal_libxs_predict_smooth_solve(
    team, c, f, &f->ridge, 1, kn, 1, c->n, out, tid, ntasks);
  if (0 == tid) {
    internal_libxs_predict_smooth_store(f, f->x, f->level, kn, c->n, scale, mean, coef);
  }
  libxs_barrier_wait(team);
}
