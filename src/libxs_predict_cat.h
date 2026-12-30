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
 * Categories: inputs whose values are names rather than magnitudes.
 *
 * A tree cuts an input at a threshold, which presumes that its order means
 * something. The codes of a category are in an arbitrary order, so a tree spends
 * one cut after another to isolate a level. The forest is therefore given further
 * inputs, derived from such an input and beside it: for few levels one per level
 * (the row holds it or not), for many levels how many rows of the corpus hold the
 * row's level. Neither reads the outputs, so that rows with equal inputs stay
 * equal. The mean of an output per level, computed out of fold, was worth no more
 * on 37 tables and raised the error by a fifth and more on two of them, where it
 * was a quantity that had been taken for a category.
 *
 * Only the forest reads the derived inputs. It is grown over widened entries that
 * take the place of the model's for the stages that grow it, and a query is
 * widened where it enters the forest, so the stored rows, the neighbour modes and
 * the caller all keep the inputs as given.
 *
 * A category is found by signal unless the caller names it. With many levels the
 * rows per level tell: over neighbouring values of a quantity they change smoothly,
 * over names they jump, which is what the fingerprint's decay measures. With few
 * levels there is no profile to read, and what counts is whether a straight line
 * over the levels explains the outputs, where the order serves the trees as it is.
 */

/** Most levels an input has a derived input for each of. */
#if !defined(LIBXS_PREDICT_CAT_FEW)
# define LIBXS_PREDICT_CAT_FEW 12
#endif
/** Rows an input is judged by. */
#if !defined(LIBXS_PREDICT_CAT_SAMPLE)
# define LIBXS_PREDICT_CAT_SAMPLE 65536
#endif
/** Standard normal quantile few levels must beat a straight line at (one percent). */
#if !defined(LIBXS_PREDICT_CAT_Z)
# define LIBXS_PREDICT_CAT_Z 2.326
#endif


/** A probe takes over what the caller said about the inputs of its model. */
LIBXS_API_INLINE void internal_libxs_predict_cat_request(
  libxs_predict_t* probe, const libxs_predict_t* model)
{
  if (NULL != model->category && probe->ninputs == model->ninputs) {
    const size_t size = (size_t)model->ninputs * sizeof(int);
    free(probe->category);
    probe->category = (int*)malloc(size);
    if (NULL != probe->category) memcpy(probe->category, model->category, size);
  }
}


/** Releases the widened entries; the model must hold its own (cat_swap). */
LIBXS_API_INLINE void internal_libxs_predict_cat_release(internal_libxs_predict_rf_t* rf)
{
  LIBXS_PREDICT_FREE(rf->wide, rf->wide_pool);
  LIBXS_PREDICT_FREE(rf->wide_arena, rf->arena_pool);
  rf->wide = NULL;
  rf->wide_arena = NULL;
}


/** Exchanges the model's entries for the widened ones, and back. */
LIBXS_API_INLINE void internal_libxs_predict_cat_swap(
  libxs_predict_t* model, internal_libxs_predict_rf_t* rf)
{
  if (NULL != rf && NULL != rf->wide) {
    internal_libxs_predict_entry_t* const entries = model->entries;
    model->entries = rf->wide;
    rf->wide = entries;
    model->ninputs = (rf->nraw == model->ninputs) ? (rf->nraw + rf->ncat) : rf->nraw;
  }
}


/** Value of a pair: the first input and the second times the sign. */
LIBXS_API_INLINE double internal_libxs_predict_pair_value(
  const internal_libxs_predict_cat_t* pair, const double* inputs)
{
  return inputs[pair->input] + pair->value * inputs[pair->other];
}


/** The inputs the forest reads, nraw + ncat of them, from those of the table. */
LIBXS_API_INLINE void internal_libxs_predict_cat_expand(
  const internal_libxs_predict_rf_t* rf, const double* inputs, double* wide)
{
  int i;
  memcpy(wide, inputs, (size_t)rf->nraw * sizeof(double));
  for (i = 0; i < rf->ncat; ++i) {
    const internal_libxs_predict_cat_t* const cat = rf->cat + i;
    const double v = inputs[cat->input];
    double r = 0; /* an absent value, or a level the corpus has not */
    if (0 <= cat->other) r = internal_libxs_predict_pair_value(cat, inputs);
    else if (0 == cat->nlevel) r = (v == cat->value) ? 1 : 0;
    else if (LIBXS_NOTNAN(v)) {
      int lo = 0, hi = cat->nlevel - 1;
      while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (cat->level[mid] < v) lo = mid + 1;
        else hi = mid;
      }
      if (v == cat->level[lo]) r = cat->level[cat->nlevel + lo];
    }
    wide[rf->nraw + i] = r;
  }
}


/** Distinct values of the sorted v (in place) and their counts; returns their number. */
LIBXS_API_INLINE int internal_libxs_predict_cat_levels(double* v, int n, double* count)
{
  int result = 0, i;
  for (i = 0; i < n; ++i) {
    if (0 == result || v[i] != v[result - 1]) {
      v[result] = v[i];
      count[result++] = 0;
    }
    count[result - 1] += 1;
  }
  return result;
}


/** Whether the rows per level jump from one level to the next, as they do over names. */
LIBXS_API_INLINE int internal_libxs_predict_cat_jumps(
  const double* level, const double* count, int n, double* buf)
{
  int result = 0;
  /* values that leave most of their range open are magnitudes */
  if (0.5 * (level[n - 1] - level[0] + 1) <= n) {
    const size_t shape = (size_t)n;
    double mean = 0, jump = 0;
    libxs_fprint_t fp;
    int i;
    for (i = 0; i < n; ++i) {
      buf[i] = sqrt(count[i]); /* chance then varies every count by a quarter */
      mean += buf[i] / n;
    }
    for (i = 1; i < n; ++i) jump += (buf[i] - buf[i - 1]) * (buf[i] - buf[i - 1]);
    for (i = 0; i < n; ++i) buf[i] -= mean;
    /* twice what chance alone makes neighbours differ by, and no smoother than noise */
    if (1.0 <= jump / (n - 1) && EXIT_SUCCESS == libxs_fprint(
      &fp, LIBXS_DATATYPE_F64, buf, 1, &shape, NULL, 1, 0, 0, 0))
    {
      const double decay = libxs_fprint_decay(&fp);
      result = (1.0 <= decay && 1e30 > decay) ? 1 : 0;
    }
  }
  return result;
}


/** Lack of fit of a line through the levels' means, in units of the variance within. */
LIBXS_API_INLINE double internal_libxs_predict_cat_misfit(const double* level,
  const double* count, const double* sum, int n, double within, double total)
{
  double x0 = 0, y0 = 0, xx = 0, xy = 0, rest = 0;
  int i;
  for (i = 0; i < n; ++i) {
    x0 += count[i] * level[i] / total;
    y0 += sum[i] / total;
  }
  for (i = 0; i < n; ++i) {
    const double dx = level[i] - x0;
    xx += count[i] * dx * dx;
    xy += dx * (sum[i] - count[i] * y0);
  }
  for (i = 0; i < n; ++i) {
    const double d = sum[i] / count[i] - y0 - ((0 < xx) ? (xy / xx) : 0) * (level[i] - x0);
    rest += count[i] * d * d;
  }
  return (0 < within && total > n) ? ((rest / (n - 2)) / (within / (total - n))) : 0;
}


/** Whether any output depends on the few levels of input j other than along a line. */
LIBXS_API_INLINE int internal_libxs_predict_cat_bends(const libxs_predict_t* model,
  const internal_libxs_predict_rf_t* rf, int j, int step, const double* level,
  const double* count, int n)
{
  const int p = model->nentries;
  double total = 0, z = 0, crit;
  int result = 0, oi, i, k, l;
  for (l = 0; l < n; ++l) total += count[l];
  for (oi = 0; oi < rf->noutputs; ++oi) {
    z += (0 != rf->regress[oi] || 3 > rf->nclass[oi]) ? 1 : rf->nclass[oi];
  }
  /* quantile of F for many rows (Wilson and Hilferty), z raised for the number of tests */
  z = sqrt(LIBXS_PREDICT_CAT_Z * LIBXS_PREDICT_CAT_Z + 2 * log(z));
  crit = 1 - 2.0 / (9 * (n - 2)) + z * sqrt(2.0 / (9 * (n - 2)));
  crit = crit * crit * crit;
  for (oi = 0; oi < rf->noutputs && 0 == result; ++oi) {
    const int nc = (0 != rf->regress[oi]) ? 1 : LIBXS_MIN(rf->nclass[oi], 128);
    double sum[128 * LIBXS_PREDICT_CAT_FEW], mean = 0, square = 0;
    memset(sum, 0, sizeof(sum));
    if (0 != rf->regress[oi]) { /* centred, for the sake of the squares */
      for (i = 0; i < p; i += step) mean += model->entries[i].outputs[oi] * step / p;
    }
    for (i = 0; i < p; i += step) {
      const double v = model->entries[i].inputs[j], y = model->entries[i].outputs[oi];
      for (l = 0; l < n && v != level[l]; ++l);
      if (l < n) {
        if (0 != rf->regress[oi]) {
          sum[l] += y - mean;
          square += (y - mean) * (y - mean);
        }
        else {
          k = LIBXS_ROUNDX(int, y) + rf->label_offset[oi];
          sum[LIBXS_CLMP(k, 0, nc - 1) * LIBXS_PREDICT_CAT_FEW + l] += 1;
        }
      }
    }
    for (k = (2 == nc) ? 1 : 0; k < nc && 0 == result; ++k) {
      const double* const s = sum + (size_t)k * LIBXS_PREDICT_CAT_FEW;
      double within = (0 != rf->regress[oi]) ? square : 0;
      for (l = 0; l < n; ++l) {
        within += ((0 != rf->regress[oi]) ? 0 : s[l]) - s[l] * s[l] / count[l];
      }
      if (crit < internal_libxs_predict_cat_misfit(level, count, s, n, within, total)) {
        result = 1;
      }
    }
  }
  return result;
}


/** Adds what input j derives, if it is a category; v and count hold a value per row each. */
LIBXS_API_INLINE int internal_libxs_predict_cat_input(const libxs_predict_t* model,
  internal_libxs_predict_rf_t* rf, int j, int request, double* v, double* count, double* buf)
{
  const int p = model->nentries, step = 1 + (p - 1) / LIBXS_PREDICT_CAT_SAMPLE;
  int result = EXIT_SUCCESS, n = 0, whole = 1, i, nadd = 0;
  for (i = 0; i < p && (0 != whole || 0 < request); i += step) {
    const double x = model->entries[i].inputs[j];
    if (LIBXS_NOTNAN(x)) {
      if (x != floor(x)) whole = 0;
      v[n++] = x;
    }
  }
  if (0 != whole || 0 < request) {
    libxs_sort(v, n, sizeof(double), libxs_cmp_f64, NULL);
    n = internal_libxs_predict_cat_levels(v, n, count);
    if (3 > n) nadd = 0; /* two values are told apart by one cut */
    else if (LIBXS_PREDICT_CAT_FEW >= n) {
      nadd = (0 < request || 0 != internal_libxs_predict_cat_bends(
        model, rf, j, step, v, count, n)) ? n : 0;
    }
    else if (0 < request || 0 != internal_libxs_predict_cat_jumps(v, count, n, buf)) {
      nadd = 1;
    }
  }
  if (0 < nadd && LIBXS_PREDICT_RF_MISSMAX > rf->nraw + rf->ncat + nadd) {
    internal_libxs_predict_cat_t* const cat = (internal_libxs_predict_cat_t*)realloc(
      rf->cat, (size_t)(rf->ncat + nadd) * sizeof(internal_libxs_predict_cat_t));
    if (NULL != cat) {
      rf->cat = cat;
      memset(cat + rf->ncat, 0, (size_t)nadd * sizeof(*cat));
      if (LIBXS_PREDICT_CAT_FEW < n) {
        if (1 < step) { /* the judgement took a sample, the counts take every row */
          for (i = 0, n = 0; i < p; ++i) {
            if (LIBXS_NOTNAN(model->entries[i].inputs[j])) v[n++] = model->entries[i].inputs[j];
          }
          libxs_sort(v, n, sizeof(double), libxs_cmp_f64, NULL);
          n = internal_libxs_predict_cat_levels(v, n, count);
        }
        cat[rf->ncat].level = (double*)malloc((size_t)n * 2 * sizeof(double));
        if (NULL != cat[rf->ncat].level) {
          memcpy(cat[rf->ncat].level, v, (size_t)n * sizeof(double));
          memcpy(cat[rf->ncat].level + n, count, (size_t)n * sizeof(double));
          cat[rf->ncat].nlevel = n;
        }
        else result = EXIT_FAILURE;
      }
      for (i = 0; i < nadd; ++i) {
        cat[rf->ncat + i].input = j;
        cat[rf->ncat + i].other = -1;
        cat[rf->ncat + i].value = v[i];
      }
      if (EXIT_SUCCESS == result) rf->ncat += nadd;
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


/**
 * Finds the categories among the inputs and prepares the widened entries. The
 * forest's outputs are typed already (regress, nclass). A series has none: its
 * inputs are the lags of a quantity. Without memory the forest does without.
 */
LIBXS_API_INLINE void internal_libxs_predict_cat_fit(
  const libxs_predict_t* model, internal_libxs_predict_rf_t* rf)
{
  const char* const env = getenv("LIBXS_PREDICT_CATEGORY");
  const int find = (NULL == env || 0 != atoi(env)) ? -1 : 0;
  const int p = model->nentries, m = model->ninputs;
  int i, j, result = EXIT_SUCCESS;
  rf->nraw = m;
  if (0 >= model->nseries && NULL == model->decompose_mat) {
    int pool = 0;
    double* const v = (double*)LIBXS_PREDICT_MALLOC((size_t)p * 3 * sizeof(double), pool);
    if (NULL == v) result = EXIT_FAILURE;
    for (j = 0; j < m && EXIT_SUCCESS == result; ++j) {
      const int request = (NULL != model->category && 0 <= model->category[j])
        ? model->category[j] : find;
      if (0 != request) {
        result = internal_libxs_predict_cat_input(model, rf, j, request,
          v, v + p, v + 2 * (size_t)p);
      }
    }
    LIBXS_PREDICT_FREE(v, pool);
  }
  if (EXIT_SUCCESS == result && 0 < rf->ncat) {
    const size_t width = (size_t)m + rf->ncat;
    rf->wide = (internal_libxs_predict_entry_t*)LIBXS_PREDICT_MALLOC(
      (size_t)p * sizeof(internal_libxs_predict_entry_t), rf->wide_pool);
    rf->wide_arena = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)p * width * sizeof(double), rf->arena_pool);
    if (NULL != rf->wide && NULL != rf->wide_arena) {
      for (i = 0; i < p; ++i) {
        rf->wide[i] = model->entries[i];
        rf->wide[i].inputs = rf->wide_arena + (size_t)i * width;
        internal_libxs_predict_cat_expand(rf, model->entries[i].inputs, rf->wide[i].inputs);
      }
    }
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS != result) {
    internal_libxs_predict_cat_release(rf);
    for (i = 0; i < rf->ncat; ++i) free(rf->cat[i].level);
    rf->ncat = 0;
  }
}
