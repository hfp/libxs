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
 * Pairs: sums and differences of two inputs, offered to the boosted trees.
 *
 * A tree cuts one input at a time and needs a staircase of cuts where the border
 * runs along the sum or the difference of two of them (what is owed against what
 * is owned). Every pair of the inputs that tell the outputs best is judged by how
 * much of the outputs' variance its histogram explains beyond the better of the
 * two alone, and the best pairs that do not order the rows alike are candidates.
 *
 * Whether they help is not visible in that measure: on 40 tables the candidates
 * lowered the error of 14 and raised it for 17. The rows held back from the
 * boosting decide per output (libxs_predict_gbt.h), and the candidates are chosen
 * without those rows. The forest does not read them.
 */

/** Rows the pairs are judged by, inputs that are paired, and pairs kept, at most. */
#if !defined(LIBXS_PREDICT_PAIR_SAMPLE)
#  define LIBXS_PREDICT_PAIR_SAMPLE 4096
#endif
#if !defined(LIBXS_PREDICT_PAIR_INPUTS)
#  define LIBXS_PREDICT_PAIR_INPUTS 48
#endif
#if !defined(LIBXS_PREDICT_PAIR_MAX)
#  define LIBXS_PREDICT_PAIR_MAX 16
#endif
/** Bins of a histogram, beside the one of absent values. */
#if !defined(LIBXS_PREDICT_PAIR_BINS)
#  define LIBXS_PREDICT_PAIR_BINS 32
#endif
/** Rows two pairs are compared by, and the correlation of their ranks that is too much. */
#if !defined(LIBXS_PREDICT_PAIR_RANKS)
#  define LIBXS_PREDICT_PAIR_RANKS 1024
#endif
#if !defined(LIBXS_PREDICT_PAIR_ALIKE)
#  define LIBXS_PREDICT_PAIR_ALIKE 0.95
#endif
/** Standard errors the held-back loss must fall by for an output to read the pairs. */
#if !defined(LIBXS_PREDICT_PAIR_Z)
#  define LIBXS_PREDICT_PAIR_Z 2.0
#endif
/** Rows below which a histogram says nothing. */
#define INTERNAL_LIBXS_PREDICT_PAIR_LEAST 64

/** A pair of paired inputs and what it explains beyond either. */
typedef struct internal_libxs_predict_pair_cand_t {
  double gain;
  int a, b, index;
} internal_libxs_predict_pair_cand_t;

/** What the team shares while it judges the pairs. */
typedef struct internal_libxs_predict_pair_ctx_t {
  double *y, *total; /* per output: centred quantities or labels, and their variance */
  double *gain, *x; /* what an input explains, and the values of the paired ones */
  int *row, input[LIBXS_PREDICT_PAIR_INPUTS];
  unsigned char* rank; /* bins of the first rows, per candidate */
  double kept[LIBXS_PREDICT_PAIR_MAX][LIBXS_PREDICT_PAIR_RANKS]; /* centred, of unit length */
  internal_libxs_predict_pair_cand_t* cand;
  int n, ninput, ncand;
  volatile int failed;
} internal_libxs_predict_pair_ctx_t;


/** Best first; the order of the candidates settles a tie. */
LIBXS_API_INLINE int internal_libxs_predict_pair_cmp(const void* a, const void* b, void* ctx)
{
  const internal_libxs_predict_pair_cand_t* const x =
    (const internal_libxs_predict_pair_cand_t*)a;
  const internal_libxs_predict_pair_cand_t* const y =
    (const internal_libxs_predict_pair_cand_t*)b;
  LIBXS_UNUSED(ctx);
  return (x->gain != y->gain) ? ((x->gain < y->gain) ? 1 : -1) : (x->index - y->index);
}


/**
 * Share of the outputs' variance that a histogram of v explains, less what chance
 * would, averaged over the outputs. Leaves the bin of every row in bin and tells
 * the number of distinct values; sorted takes n values.
 */
LIBXS_API_INLINE double internal_libxs_predict_pair_gain(const internal_libxs_predict_rf_t* rf,
  const internal_libxs_predict_pair_ctx_t* c, const double* v, double* sorted,
  unsigned char* bin, int* distinct)
{
  const int absent = LIBXS_PREDICT_PAIR_BINS, n = c->n;
  double edge[LIBXS_PREDICT_PAIR_BINS], result = 0;
  int count[LIBXS_PREDICT_PAIR_BINS + 1] = { 0 };
  int nedge = 0, npresent = 0, nbins, i, j, k, oi;
  for (i = 0; i < n; ++i) if (LIBXS_NOTNAN(v[i])) sorted[npresent++] = v[i];
  libxs_sort(sorted, npresent, sizeof(double), libxs_cmp_f64, NULL);
  for (i = 0, *distinct = 0; i < npresent; ++i) {
    if (0 == i || sorted[i] != sorted[i - 1]) ++*distinct;
  }
  for (j = 1; j < LIBXS_PREDICT_PAIR_BINS && 0 < npresent; ++j) {
    const double e = sorted[(size_t)j * npresent / LIBXS_PREDICT_PAIR_BINS];
    if (((0 < nedge) ? edge[nedge - 1] : sorted[0]) < e) edge[nedge++] = e;
  }
  for (i = 0; i < n; ++i) {
    int lo = 0, hi = nedge;
    if (0 == LIBXS_NOTNAN(v[i])) lo = absent;
    else while (lo < hi) { /* the edges at or below the value */
      const int mid = (lo + hi) / 2;
      if (edge[mid] <= v[i]) lo = mid + 1;
      else hi = mid;
    }
    bin[i] = (unsigned char)lo;
    ++count[lo];
  }
  nbins = nedge + 1 + ((0 < count[absent]) ? 1 : 0);
  for (oi = 0; oi < rf->noutputs && INTERNAL_LIBXS_PREDICT_PAIR_LEAST <= npresent; ++oi) {
    const double* const y = c->y + (size_t)oi * n;
    double share = 0;
    if (0 != rf->regress[oi]) {
      double sum[LIBXS_PREDICT_PAIR_BINS + 1] = { 0 };
      for (i = 0; i < n; ++i) sum[bin[i]] += y[i];
      for (j = 0; j <= absent; ++j) if (0 < count[j]) share += sum[j] * sum[j] / count[j];
    }
    else {
      const int nc = LIBXS_MIN(rf->nclass[oi], 128);
      int hits[LIBXS_PREDICT_PAIR_BINS + 1][128];
      memset(hits, 0, sizeof(hits));
      for (i = 0; i < n; ++i) ++hits[bin[i]][(int)y[i]];
      for (k = 0; k < nc; ++k) {
        double all = 0;
        for (j = 0; j <= absent; ++j) if (0 < hits[j][k]) {
          share += (double)hits[j][k] * hits[j][k] / count[j];
          all += hits[j][k];
        }
        share -= all * all / n;
      }
    }
    if (0 < c->total[oi]) {
      result += (share / c->total[oi] - (double)(nbins - 1) / n) / rf->noutputs;
    }
  }
  return result;
}


/** The rows that judge, none of them held back, and their outputs. */
LIBXS_API_INLINE internal_libxs_predict_pair_ctx_t* internal_libxs_predict_pair_begin(
  const libxs_predict_t* model, const unsigned char* hold)
{
  const char* const env = getenv("LIBXS_PREDICT_PAIRS");
  const internal_libxs_predict_rf_t* const rf = model->rf;
  const int p = model->nentries, m = rf->nraw, no = rf->noutputs;
  internal_libxs_predict_pair_ctx_t* result = NULL;
  /* a series has none: its inputs are the lags of a quantity, and its view differences them */
  if ((NULL == env || 0 != atoi(env)) && 1 < m && 0 >= model->nseries && 0 >= model->nts
    && NULL == model->decompose_mat
    && LIBXS_PREDICT_RF_MISSMAX > model->ninputs + LIBXS_PREDICT_PAIR_MAX)
  {
    result = (internal_libxs_predict_pair_ctx_t*)calloc(
      1, sizeof(internal_libxs_predict_pair_ctx_t));
  }
  if (NULL != result) {
    const size_t coprime = libxs_coprime2((size_t)p), ns = LIBXS_PREDICT_PAIR_SAMPLE;
    int i, oi;
    result->row = (int*)malloc(ns * sizeof(int));
    result->y = (double*)malloc(ns * no * sizeof(double));
    result->total = (double*)malloc((size_t)no * sizeof(double));
    result->gain = (double*)malloc((size_t)m * sizeof(double));
    if (NULL == result->row || NULL == result->y || NULL == result->total
      || NULL == result->gain)
    {
      result->failed = 1;
    }
    for (i = 0; i < p && LIBXS_PREDICT_PAIR_SAMPLE > result->n && 0 == result->failed; ++i) {
      const int row = (int)LIBXS_SHUFFLE_INDEX((size_t)i, (size_t)p, coprime, rf->seed);
      if (0 == hold[row]) result->row[result->n++] = row;
    }
    for (oi = 0; oi < no && 0 == result->failed; ++oi) {
      double* const y = result->y + (size_t)oi * result->n;
      double mean = 0, total = 0;
      if (0 != rf->regress[oi]) {
        for (i = 0; i < result->n; ++i) {
          y[i] = model->entries[result->row[i]].outputs[oi];
          mean += y[i] / result->n;
        }
        for (i = 0; i < result->n; ++i) {
          y[i] -= mean;
          total += y[i] * y[i];
        }
      }
      else {
        double hits[128] = { 0 };
        total = result->n;
        for (i = 0; i < result->n; ++i) {
          const int k = LIBXS_ROUNDX(int, model->entries[result->row[i]].outputs[oi])
            + rf->label_offset[oi];
          y[i] = LIBXS_CLMP(k, 0, LIBXS_MIN(rf->nclass[oi], 128) - 1);
          hits[(int)y[i]] += 1;
        }
        for (i = 0; i < 128; ++i) total -= hits[i] * hits[i] / result->n;
      }
      /* nothing to explain in a constant, and nothing to trust in what is not finite */
      result->total[oi] = (0 < total && HUGE_VAL > total) ? total : 0;
    }
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_predict_pair_end(internal_libxs_predict_pair_ctx_t* c)
{
  if (NULL != c) {
    free(c->row);
    free(c->y);
    free(c->total);
    free(c->gain);
    free(c->x);
    free(c->rank);
    free(c->cand);
    free(c);
  }
}


/** The inputs to pair, those that explain most first, and every sum and difference. */
LIBXS_API_INLINE void internal_libxs_predict_pair_inputs(
  const libxs_predict_t* model, internal_libxs_predict_pair_ctx_t* c)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  const int m = rf->nraw;
  int i, j, k;
  for (i = 0; i < rf->ncat; ++i) c->gain[rf->cat[i].input] = -HUGE_VAL; /* names have no sum */
  for (j = 0; j < m; ++j) if (-HUGE_VAL < c->gain[j]) {
    for (i = c->ninput; 0 < i && c->gain[c->input[i - 1]] < c->gain[j]; --i) {
      if (LIBXS_PREDICT_PAIR_INPUTS > i) c->input[i] = c->input[i - 1];
    }
    if (LIBXS_PREDICT_PAIR_INPUTS > i) c->input[i] = j;
    if (LIBXS_PREDICT_PAIR_INPUTS > c->ninput) ++c->ninput;
  }
  c->ncand = c->ninput * (c->ninput - 1);
  if (0 < c->ncand) {
    c->x = (double*)malloc((size_t)c->ninput * c->n * sizeof(double));
    c->rank = (unsigned char*)malloc((size_t)c->ncand * LIBXS_PREDICT_PAIR_RANKS);
    c->cand = (internal_libxs_predict_pair_cand_t*)malloc(
      (size_t)c->ncand * sizeof(internal_libxs_predict_pair_cand_t));
    if (NULL == c->x || NULL == c->rank || NULL == c->cand) c->failed = 1;
  }
  if (0 < c->ncand && 0 == c->failed) {
    int n = 0;
    for (i = 0; i < c->ninput; ++i) {
      double* const x = c->x + (size_t)i * c->n;
      for (k = 0; k < c->n; ++k) x[k] = model->entries[c->row[k]].inputs[c->input[i]];
      for (j = i + 1; j < c->ninput; ++j) {
        for (k = 0; k < 2; ++k) { /* the difference, and then the sum */
          c->cand[n].a = i;
          c->cand[n].b = j;
          c->cand[n].index = n;
          ++n;
        }
      }
    }
  }
}


/** Keeps the best candidates, one of several that order the rows alike. */
LIBXS_API_INLINE int internal_libxs_predict_pair_keep(
  internal_libxs_predict_pair_ctx_t* c, internal_libxs_predict_cat_t* pair)
{
  const int nr = LIBXS_MIN(c->n, LIBXS_PREDICT_PAIR_RANKS);
  /* what chance leaves beyond the expected share, at two standard deviations */
  const double least = 2 * sqrt(2.0 * LIBXS_PREDICT_PAIR_BINS) / c->n;
  int result = 0, i, j, k;
  libxs_sort(c->cand, c->ncand, sizeof(*c->cand), internal_libxs_predict_pair_cmp, NULL);
  for (i = 0; i < c->ncand && LIBXS_PREDICT_PAIR_MAX > result
    && least < c->cand[i].gain; ++i)
  {
    const internal_libxs_predict_pair_cand_t* const cand = c->cand + i;
    const unsigned char* const bin = c->rank + (size_t)cand->index * LIBXS_PREDICT_PAIR_RANKS;
    double* const r = c->kept[result];
    double mean = 0, norm = 0;
    int alike = 0;
    for (k = 0; k < nr; ++k) {
      r[k] = (LIBXS_PREDICT_PAIR_BINS > bin[k]) ? bin[k] : 0;
      mean += r[k] / nr;
    }
    for (k = 0; k < nr; ++k) {
      r[k] -= mean;
      norm += r[k] * r[k];
    }
    norm = (0 < norm) ? (1 / sqrt(norm)) : 0;
    for (k = 0; k < nr; ++k) r[k] *= norm;
    for (j = 0; j < result && 0 == alike; ++j) {
      double dot = 0;
      for (k = 0; k < nr; ++k) dot += c->kept[j][k] * r[k];
      if (LIBXS_PREDICT_PAIR_ALIKE <= LIBXS_FABS(dot)) alike = 1;
    }
    if (0 == alike) {
      pair[result].level = NULL;
      pair[result].nlevel = 0;
      pair[result].input = c->input[cand->a];
      pair[result].other = c->input[cand->b];
      pair[result].value = (0 != (cand->index & 1)) ? 1 : -1;
      ++result;
    }
  }
  return result;
}


/**
 * Chooses up to LIBXS_PREDICT_PAIR_MAX pairs by the rows that are not held back
 * and returns their number. Every task of the team takes part, and the choice
 * does not depend on their number. Without memory there are no pairs.
 */
LIBXS_API_INLINE int internal_libxs_predict_pair_pick(libxs_barrier_t* team,
  const libxs_predict_t* model, const unsigned char* hold,
  internal_libxs_predict_pair_ctx_t** shared, internal_libxs_predict_cat_t* pair,
  int tid, int ntasks)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  internal_libxs_predict_pair_ctx_t* c;
  int result = 0;
  if (0 == tid) *shared = internal_libxs_predict_pair_begin(model, hold);
  libxs_barrier_wait(team);
  c = *shared;
  if (NULL != c) {
    double* const v = (double*)malloc(2 * (size_t)LIBXS_PREDICT_PAIR_SAMPLE * sizeof(double));
    unsigned char* const bin = (unsigned char*)malloc(LIBXS_PREDICT_PAIR_SAMPLE);
    int begin, end, distinct, i, j;
    if (NULL == v || NULL == bin) LIBXS_ATOMIC_STORE(&c->failed, 1, LIBXS_ATOMIC_SEQ_CST);
    libxs_barrier_wait(team);
    if (0 == c->failed) {
      internal_libxs_predict_split(rf->nraw, tid, ntasks, &begin, &end);
      for (j = begin; j < end; ++j) {
        for (i = 0; i < c->n; ++i) v[i] = model->entries[c->row[i]].inputs[j];
        c->gain[j] = internal_libxs_predict_pair_gain(rf, c, v, v + c->n, bin, &distinct);
        if (LIBXS_PREDICT_CAT_FEW >= distinct) c->gain[j] = -HUGE_VAL; /* steps, not a scale */
      }
      libxs_barrier_wait(team);
      if (0 == tid) internal_libxs_predict_pair_inputs(model, c);
      libxs_barrier_wait(team);
    }
    if (0 == c->failed) {
      internal_libxs_predict_split(c->ncand, tid, ntasks, &begin, &end);
      for (j = begin; j < end; ++j) {
        internal_libxs_predict_pair_cand_t* const cand = c->cand + j;
        const double *const a = c->x + (size_t)cand->a * c->n;
        const double *const b = c->x + (size_t)cand->b * c->n;
        const double ga = c->gain[c->input[cand->a]], gb = c->gain[c->input[cand->b]];
        const double sign = (0 != (j & 1)) ? 1 : -1;
        for (i = 0; i < c->n; ++i) v[i] = a[i] + sign * b[i];
        cand->gain = internal_libxs_predict_pair_gain(rf, c, v, v + c->n, bin, &distinct)
          - LIBXS_MAX(ga, gb);
        memcpy(c->rank + (size_t)j * LIBXS_PREDICT_PAIR_RANKS, bin,
          (size_t)LIBXS_MIN(c->n, LIBXS_PREDICT_PAIR_RANKS));
      }
    }
    libxs_barrier_wait(team);
    if (0 == tid) {
      if (0 == c->failed && 0 < c->ncand) result = internal_libxs_predict_pair_keep(c, pair);
      internal_libxs_predict_pair_end(c);
      *shared = NULL;
    }
    free(bin);
    free(v);
  }
  return libxs_barrier_bcast(team, tid, 0, result);
}
