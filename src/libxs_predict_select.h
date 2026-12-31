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
 * Selection of the decomposition mode by trial.
 *
 * The mode decides more than any other build-time knob and nothing but a build
 * says which one to take: a forest wins by 39 to 51% on the crystal corpus and
 * loses to hierarchical kNN on earthquakes, so a fixed default costs about 22%
 * on average against the mode a caller should have picked. Every candidate is
 * built on part of the corpus and scored on a part held back, which is the same
 * regime for all of them and the only one in which they are comparable.
 *
 * Leave-one-out over stored points would be cheaper and is not admissible here.
 * It is optimistic by an amount that varies with how much near-duplicate
 * structure a corpus has, and the modes differ in exactly how they exploit that
 * structure, so the bias does not cancel between them.
 *
 * More candidates turned out to be safer rather than riskier. The wrong picks
 * are all near-ties, where the validation slice cannot separate two modes and
 * the arbitrary choice costs nearly nothing; adding a mode that wins by a real
 * margin gives the slice something it can resolve. Shortlisting therefore
 * guards a risk that is only large where it does not matter, at the price of
 * excluding the mode that would have won.
 *
 * That holds between two modes of like strength. The forest with its boosted
 * trees is the strongest on most tables, and there the slice errs one way: the
 * trial left it on eleven of 50 tables, and none of them gained. A mode other
 * than the forest is therefore charged LIBXS_PREDICT_TRIALZ standard errors of
 * its difference from the forest, entry by entry, so that it wins by a margin
 * the slice resolves or not at all. A series is scored without the charge.
 */

#if !defined(LIBXS_PREDICT_NDECOMPOSE)
# define LIBXS_PREDICT_NDECOMPOSE 7
#endif
#if !defined(LIBXS_PREDICT_NNEIGHBORS)
# define LIBXS_PREDICT_NNEIGHBORS 9
#endif
/**
 * Entries a candidate is fitted on while it is being ranked.
 *
 * The trial does not need the model the caller asked for, only the ORDER of the
 * candidates, and an order survives on far less data than an error does: on a
 * 60k-row corpus every cap from 1000 up selects the same mode as the whole of
 * it, at a hundred and sixty-ninth of the cost.
 *
 * The cap is nevertheless the largest of those rather than the cheapest, because
 * the saving is not free where the candidates are close. On a corpus whose
 * modes sit within 7% of each other the ranking only settled at 8000; below that
 * the trial named a different winner at every size, which is a subsample
 * resolving noise rather than a margin. Promoting only the candidates that are
 * still close would beat a fixed cap on both counts and is not implemented here.
 */
#if !defined(LIBXS_PREDICT_TRIALCAP)
# define LIBXS_PREDICT_TRIALCAP 8192
#endif
/** Standard errors a mode must beat the forest by in the trial of a table. */
#if !defined(LIBXS_PREDICT_TRIALZ)
# define LIBXS_PREDICT_TRIALZ 2.0
#endif
#if !defined(LIBXS_PREDICT_BRIERCAP)
# define LIBXS_PREDICT_BRIERCAP 64
#endif
/* Candidates: the modes, then the two a score applies to again with one. */
#define LIBXS_PREDICT_NCAND (LIBXS_PREDICT_NDECOMPOSE + 2)
#if (LIBXS_PREDICT_NCAND > LIBXS_PREDICT_NTRIAL)
# error "LIBXS_PREDICT_NTRIAL is too small for the candidates of the mode trial"
#endif


/**
 * Candidate by index, ordered so that a prefix is a sensible shortlist. The
 * forest is the first, since the others are measured against it.
 */
LIBXS_API_INLINE int internal_libxs_predict_decompose_cand(int i)
{
  int result;
  switch (i) {
    case 0: result = LIBXS_PREDICT_RF; break;
    case 1: result = LIBXS_PREDICT_RAW; break;
    case 2: result = LIBXS_PREDICT_FISHER; break;
    case 3: result = LIBXS_PREDICT_HKNN; break;
    case 4: result = LIBXS_PREDICT_PCA; break;
    case 5: result = LIBXS_PREDICT_SETDIFF; break;
    default: result = LIBXS_PREDICT_SPREAD;
  }
  return result;
}


/**
 * Non-zero if the mode can apply to this model at all. SPREAD without a second
 * series is RAW under another name, and a mode that cannot carry a gap has
 * nothing to say about a corpus that has one, so building either would spend a
 * build to learn what the model already knows.
 */
LIBXS_API_INLINE int internal_libxs_predict_decompose_ok(
  const libxs_predict_t* model, int mode)
{
  int result = 1;
  if (LIBXS_PREDICT_SPREAD == mode && 2 > model->nseries) {
    result = 0;
  }
  /**
   * Both weighting modes derive their scores from a single output's classes and
   * assign no weights at all unless there is exactly one output, which leaves
   * the model bit-identical to RAW. Building them anyway is how four of seven
   * candidates came to produce the same score to four decimals on every tuning
   * corpus: the trial was not measuring a near-tie, it was measuring one model
   * four times.
   */
  else if ((LIBXS_PREDICT_FISHER == mode || LIBXS_PREDICT_SETDIFF == mode)
    && (1 != model->noutputs || 0 != model->quantity))
  {
    result = 0;
  }
  else if (0 != model->has_missing
    && 0 == internal_libxs_predict_gaps_ok(mode))
  {
    result = 0;
  }
  return result;
}


/* Mode of a candidate: the modes in order, then those a score applies to. */
LIBXS_API_INLINE int internal_libxs_predict_cand_mode(int c)
{
  int result;
  if (c < LIBXS_PREDICT_NDECOMPOSE) {
    result = internal_libxs_predict_decompose_cand(c);
  }
  else {
    result = (LIBXS_PREDICT_NDECOMPOSE == c)
      ? LIBXS_PREDICT_RAW : LIBXS_PREDICT_HKNN;
  }
  return result;
}


/**
 * Non-zero if a candidate places its inputs by score: a twin always, a mode
 * itself only where the caller asked for the score and it can apply.
 */
LIBXS_API_INLINE int internal_libxs_predict_cand_score(
  const libxs_predict_t* model, int c)
{
  return (LIBXS_PREDICT_NDECOMPOSE <= c
    || (LIBXS_PREDICT_SCORE == model->coord && 0 < model->coord_ok
      && 0 != internal_libxs_predict_score_mode(
        internal_libxs_predict_cand_mode(c)))) ? 1 : 0;
}


/**
 * Non-zero if a candidate takes part. A mode the caller named admits only
 * itself and its twin, which is how a named neighbour mode still has its
 * coordinate chosen; a twin needs the coordinate left open and enough inputs
 * for a score to be worth a build.
 */
LIBXS_API_INLINE int internal_libxs_predict_cand_ok(
  const libxs_predict_t* model, int c)
{
  const int mode = internal_libxs_predict_cand_mode(c);
  int result = internal_libxs_predict_decompose_ok(model, mode);
  if (0 <= model->decompose && mode != model->decompose) {
    result = 0;
  }
  else if (LIBXS_PREDICT_NDECOMPOSE <= c
    && (LIBXS_PREDICT_AUTO_COORD != model->coord || 0 >= model->coord_ok
      || LIBXS_PREDICT_SCOREMIN > model->ninputs))
  {
    result = 0;
  }
  return result;
}


/* Non-zero if a named mode still leaves its coordinate to a trial. */
LIBXS_API_INLINE int internal_libxs_predict_coord_trial(
  const libxs_predict_t* model)
{
  return (0 <= model->decompose && LIBXS_PREDICT_AUTO_COORD == model->coord
    && 0 < model->coord_ok && LIBXS_PREDICT_SCOREMIN <= model->ninputs
    && 0 != internal_libxs_predict_score_mode(model->decompose)) ? 1 : 0;
}


/**
 * Resolve mode and coordinate from the winning candidate. Where nothing was
 * scored the caller is left where one who never asked would be: a named mode
 * is kept, an open one falls back to the default, and the coordinate is the
 * one requested wherever it can apply.
 */
LIBXS_API_INLINE void internal_libxs_predict_cand_apply(
  libxs_predict_t* model, int c)
{
  if (0 <= c) {
    model->decompose = internal_libxs_predict_cand_mode(c);
    model->coord_sel = internal_libxs_predict_cand_score(model, c);
    model->ts_cand_won = c + 1;
  }
  else {
    if (0 > model->decompose) model->decompose = LIBXS_PREDICT_RAW;
    model->coord_sel = (LIBXS_PREDICT_SCORE == model->coord
      && 0 < model->coord_ok
      && 0 != internal_libxs_predict_score_mode(model->decompose)) ? 1 : 0;
  }
}


/**
 * Per-output error kind and scale, taken from the fit slice alone.
 *
 * Outputs are scored together and do not share a unit, so each contributes a
 * dimensionless number: a discrete output the Brier score of the probe's class
 * distribution (halved, so a sure miss costs one), a continuous one its absolute
 * error over its own mean absolute deviation. The miss rate it replaced cannot
 * tell modes apart where a rare class is what matters: every mode names the
 * common class and they tie, so the first candidate won on bankruptcy and
 * readmission tables a forest ranks far better. A discrete output's kind is its
 * number of classes, which the distribution is asked over. The threshold on
 * distinct values is the one the cluster refit uses to decide the same question;
 * an output of integers is discrete up to LIBXS_PREDICT_TRIALMAXK values.
 */
LIBXS_API_INLINE void internal_libxs_predict_decompose_kind(
  const libxs_predict_t* model, const char role[], int kind[], double mad[],
  double* buf)
{
  const int n = model->noutputs;
  int j;
  for (j = 0; j < n; ++j) {
    double sum = 0;
    int i, nfit = 0, ndistinct = 1;
    for (i = 0; i < model->nentries; ++i) {
      if (0 == role[i]) {
        buf[nfit++] = model->entries[i].outputs[j];
        sum += model->entries[i].outputs[j];
      }
    }
    kind[j] = 0;
    mad[j] = 1.0;
    if (0 < nfit) {
      const double mean = sum / nfit;
      libxs_sort(buf, nfit, sizeof(double), libxs_cmp_f64, NULL);
      for (i = 1; i < nfit; ++i) {
        if (buf[i] != buf[i - 1]) ++ndistinct;
      }
      kind[j] = (ndistinct <= (int)(sqrt((double)nfit) + 0.5)) ? ndistinct : 0;
      if (0 == kind[j] && ndistinct <= LIBXS_PREDICT_TRIALMAXK) {
        int integral = 1;
        for (i = 0; i < nfit && 0 != integral; ++i) {
          if (buf[i] != floor(buf[i])) integral = 0;
        }
        kind[j] = (0 != integral) ? ndistinct : 0;
      }
      if (0 != model->quantity) kind[j] = 0; /* declared: scored by its error */
      sum = 0;
      for (i = 0; i < model->nentries; ++i) {
        if (0 == role[i]) {
          sum += LIBXS_FABS(model->entries[i].outputs[j] - mean);
        }
      }
      if (0 < sum) mad[j] = sum / nfit;
    }
  }
}


/**
 * A probe for one mode: the fitted entries of the split and the settings of the
 * model that change what a prediction is, none of the timeseries state. A
 * series model reaches its trial through the window probe instead, because its
 * bank of window views is itself mode-dependent and would not be reproduced by
 * a model fed the expanded entries. That path is also why the trial cap is not
 * applied there: a series cannot be thinned without changing what the next step
 * means.
 */
LIBXS_API_INLINE libxs_predict_t* internal_libxs_predict_decompose_make(
  const libxs_predict_t* model, int mode, int score, const char role[])
{
  libxs_predict_t* probe = libxs_predict_create(model->ninputs, model->noutputs);
  if (NULL != probe) {
    int nfit = 0, stride, seen = 0, i;
    probe->eval_mode = model->eval_mode;
    probe->decompose = mode;
    /* told its coordinate, the probe's own build holds no trial of it */
    probe->coord = (0 != score) ? LIBXS_PREDICT_SCORE : LIBXS_PREDICT_RANK;
    probe->central = model->central;
    probe->loss = model->loss;
    probe->closs = model->closs;
    probe->quantity = model->quantity;
    probe->consistency = model->consistency;
    probe->smooth = model->smooth;
    probe->floor = model->floor;
    probe->refine = model->refine;
    probe->missing_mode = model->missing_mode;
    probe->rf_ntrees = model->rf_ntrees;
    probe->rf_depth = model->rf_depth;
    internal_libxs_predict_cat_request(probe, model);
    /**
     * The neighbour count reaches the probe too. Without it every count-bearing
     * mode was scored at the derived count while the model it stands for
     * resolves its own, and a forest, having no count, was the only candidate
     * measured as it would be built.
     */
    probe->kreq = model->kreq;
    /**
     * A neighbour mode is scored as it would be built: with the reach and the
     * focus its own trials settle, where the model's are still open. Scored
     * without them, it was a candidate no build produces, and it lost to a
     * forest on tables where the built one matches as many parameters.
     */
    if (0 != model->reach_done) {
      probe->reach = (0 < model->reach_eff) ? model->reach_eff : LIBXS_PREDICT_REACH_NONE;
      probe->reach_eff = model->reach_eff;
    }
    else {
      libxs_predict_set_reach(probe, model->reach);
    }
    probe->focus = model->focus;
    for (i = 0; i < model->nentries; ++i) {
      if (0 == role[i]) ++nfit;
    }
    /**
     * Every stride-th entry rather than a prefix: a corpus may be ordered by
     * anything at all, and the prefix of one sorted by problem size is a
     * different distribution rather than a smaller sample of the same one.
     */
    stride = (LIBXS_PREDICT_TRIALCAP < nfit)
      ? ((nfit + LIBXS_PREDICT_TRIALCAP - 1) / LIBXS_PREDICT_TRIALCAP) : 1;
    for (i = 0; i < model->nentries; ++i) {
      if (0 == role[i]) {
        if (0 == (seen % stride)) {
          libxs_predict_push(NULL, probe, model->entries[i].inputs,
            model->entries[i].outputs);
        }
        ++seen;
      }
    }
  }
  return probe;
}


/**
 * Score one mode on entries held back from the build, the same score on every
 * task of the team.
 *
 * The probe is built by the whole team, as an ensemble's members are, and the
 * held-back entries are dealt across the tasks. Tasks took whole candidates
 * before, each building its probe alone: a large table left the team waiting
 * on whichever candidate's build was slowest, the probe's own trials included.
 * Each task leaves its partial on the model and every task sums them in task
 * order, so the tasks agree without a broadcast; a different team sums in a
 * different order, which can tip a near-tie, as in the mean/median trial.
 *
 * The forest leaves its error per entry, and any mode scored after it is charged
 * for the uncertainty of the difference (LIBXS_PREDICT_TRIALZ).
 *
 * Returns a large value if the mode cannot be built, which is how a candidate
 * that fails on this corpus takes itself out of the running.
 */
LIBXS_API_INLINE double internal_libxs_predict_decompose_probe(
  libxs_barrier_t* barrier, libxs_predict_t* model, int mode, int score,
  const char role[], const int kind[], const double mad[], int tid, int ntasks)
{
  const int n = model->noutputs;
  double result = 1e30;
  int ok = 0;
  if (0 == tid) {
    libxs_predict_t* probe = internal_libxs_predict_decompose_make(model, mode,
      score, role);
    model->sync_partial = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)ntasks * 3 * sizeof(double), model->sync_partial_pool);
    if (LIBXS_PREDICT_RF == mode && NULL == model->sync_forest) {
      model->sync_forest = (double*)LIBXS_PREDICT_MALLOC(
        (size_t)model->nentries * sizeof(double), model->sync_forest_pool);
      if (NULL != model->sync_forest) {
        memset(model->sync_forest, 0, (size_t)model->nentries * sizeof(double));
      }
    }
    if (NULL == model->sync_partial || NULL == probe || 0 >= probe->nentries) {
      libxs_predict_destroy(probe);
      probe = NULL;
    }
    model->sync_probe = probe;
    ok = (NULL != probe) ? 1 : 0;
  }
  ok = libxs_barrier_bcast(barrier, tid, 0, ok);
  if (0 != ok) {
    libxs_predict_t* const probe = model->sync_probe;
    int built, nval = 0, i, j;
    libxs_predict_build_task(probe, 0, 2, 0.0, tid, ntasks);
    libxs_barrier_wait(barrier); /* every task reads the verdict of one build */
    built = probe->built;
    if (0 != built) {
      int pred_pool = 0, dist_pool = 0;
      double* pred = (double*)LIBXS_PREDICT_MALLOC(
        (size_t)n * sizeof(double), pred_pool);
      /* a class output's distribution: values, then masses */
      double* dist = (double*)LIBXS_PREDICT_MALLOC(
        (size_t)2 * LIBXS_PREDICT_BRIERCAP * sizeof(double), dist_pool);
      double err = (NULL != pred) ? 0.0 : 1e30, diff = 0, square = 0;
      for (i = 0; i < model->nentries; ++i) {
        if (1 == role[i]) {
          if (NULL != pred && tid == nval % ntasks) {
            const double before = err;
            libxs_predict_eval(NULL, probe, model->entries[i].inputs, pred,
              NULL, 1);
            for (j = 0; j < n; ++j) {
              const double actual = model->entries[i].outputs[j];
              if (0 != kind[j]) {
                const int ns = (NULL != dist && kind[j] <= LIBXS_PREDICT_BRIERCAP)
                  ? libxs_predict_prob_observe(NULL, probe, NULL,
                    model->entries[i].inputs, j, NULL, dist,
                    dist + LIBXS_PREDICT_BRIERCAP, LIBXS_PREDICT_BRIERCAP,
                    NULL, NULL, kind[j], 0) : 0;
                const int closs = internal_libxs_predict_closs(model, kind[j]);
                if (0 < ns && ns <= LIBXS_PREDICT_BRIERCAP
                  && LIBXS_PREDICT_LOSS_MISS != closs)
                {
                  double sq = 0, pt = 0;
                  int k;
                  for (k = 0; k < ns; ++k) {
                    const double q = dist[LIBXS_PREDICT_BRIERCAP + k];
                    sq += q * q;
                    if (LIBXS_ROUNDX(int, dist[k]) == LIBXS_ROUNDX(int, actual)) pt = q;
                  }
                  if (LIBXS_PREDICT_LOSS_LOGLOSS == closs) {
                    /* in units of a uniform guess; a class held at nothing costs a half-row's worth */
                    err += -log(LIBXS_MAX(pt, 0.5 / probe->nentries))
                      / log((double)LIBXS_MAX(kind[j], 2));
                  }
                  else { /* Brier score, halved to the range of a miss */
                    err += 0.5 * (1.0 - 2.0 * pt + sq);
                  }
                }
                else {
                  err += (LIBXS_ROUNDX(int, pred[j]) == LIBXS_ROUNDX(int, actual))
                    ? 0.0 : 1.0;
                }
              }
              else {
                err += internal_libxs_predict_loss(model, (pred[j] - actual) / mad[j]);
              }
            }
            if (NULL == model->sync_forest) diff = 0;
            else if (LIBXS_PREDICT_RF == mode) model->sync_forest[nval] = err - before;
            else {
              const double d = err - before - model->sync_forest[nval];
              diff += d;
              square += d * d;
            }
          }
          ++nval;
        }
      }
      LIBXS_PREDICT_FREE(dist, dist_pool);
      LIBXS_PREDICT_FREE(pred, pred_pool);
      model->sync_partial[tid * 3 + 0] = err;
      model->sync_partial[tid * 3 + 1] = diff;
      model->sync_partial[tid * 3 + 2] = square;
    }
    libxs_barrier_wait(barrier);
    if (0 != built && 0 < nval) {
      double err = 0, diff = 0, square = 0;
      for (i = 0; i < ntasks; ++i) {
        err += model->sync_partial[i * 3 + 0];
        diff += model->sync_partial[i * 3 + 1];
        square += model->sync_partial[i * 3 + 2];
      }
      square -= diff * diff / nval; /* nval times the variance of a difference */
      if (0 < square) err += LIBXS_PREDICT_TRIALZ * sqrt(square);
      result = err / ((double)nval * n);
    }
    libxs_barrier_wait(barrier); /* every task has read the partials */
    if (0 == tid) {
      if (LIBXS_PREDICT_RF == mode && 0 == built) { /* nothing to measure others against */
        LIBXS_PREDICT_FREE(model->sync_forest, model->sync_forest_pool);
        model->sync_forest = NULL;
      }
      libxs_predict_destroy(probe);
      model->sync_probe = NULL;
    }
  }
  if (0 == tid) {
    LIBXS_PREDICT_FREE(model->sync_partial, model->sync_partial_pool);
    model->sync_partial = NULL;
  }
  return result;
}


/**
 * Score the candidates, accumulating into total[].
 *
 * A timeseries candidate is one build of a window probe and shares nothing with
 * the others, so tasks take those round-robin and write only their own slots. A
 * table's candidates are taken in turn, each probe built by the whole team; the
 * builder alone writes total[], every task holding the same score. Either way
 * the result does not depend on who finishes first.
 *
 * barrier: the team's rendezvous, NULL for a single task.
 * folds: number of folds to score, or zero to take the default for the kind.
 */
LIBXS_API_INLINE void internal_libxs_predict_decompose_score(
  libxs_barrier_t* barrier, libxs_predict_t* model, int folds, int tid,
  int ntasks, double total[])
{
  const int series = (0 < model->nts && 0 < model->nseries) ? 1 : 0;
  const int nfold = (0 < folds) ? folds : ((0 != series) ? 3 : 1);
  int c;
  if (0 != series) {
    /* an ensemble's model holds the longest window, its decomposition is chosen where one model would be */
    const int wtrial = (0 < model->nmember && 0 < model->ens_wtrial)
      ? model->ens_wtrial : model->window;
    const int nout = internal_libxs_predict_ts_trialsteps(model);
    double* const persist = model->ts_cand_persist;
    /* the team builds each candidate, as for a table: a forest alone outlasts all the others */
    for (c = 0; c < LIBXS_PREDICT_NCAND; ++c) {
      double err[INTERNAL_LIBXS_PREDICT_NBLEND] = { 0 };
      const double s = (0 != internal_libxs_predict_cand_ok(model, c))
        ? internal_libxs_predict_ts_window_probe_ex(barrier, model, model, wtrial, nfold,
          internal_libxs_predict_cand_mode(c), nout, (NULL != persist) ? err : NULL,
          0, tid, ntasks)
        : 1e30;
      if (0 == tid) {
        total[c] = s;
        /* in its own slot: the weights of the winner then need no build of their own */
        if (NULL != persist) {
          memcpy(persist + (size_t)c * INTERNAL_LIBXS_PREDICT_NBLEND, err, sizeof(err));
        }
      }
    }
  }
  else if (0 < model->nentries) {
    const int p = model->nentries;
    const int n = model->noutputs;
    int role_pool = 0, kind_pool = 0, mad_pool = 0, buf_pool = 0, ok;
    char* role = (char*)LIBXS_PREDICT_MALLOC((size_t)p, role_pool);
    int* kind = (int*)LIBXS_PREDICT_MALLOC((size_t)n * sizeof(int), kind_pool);
    double* mad = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)n * sizeof(double), mad_pool);
    double* buf = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)p * sizeof(double), buf_pool);
    /* the tasks agree to score or not, since scoring is a rendezvous per candidate */
    if (0 == tid) model->sync_failed = 0;
    libxs_barrier_wait(barrier);
    if (NULL == role || NULL == kind || NULL == mad || NULL == buf) {
      LIBXS_ATOMIC_STORE(&model->sync_failed, 1, LIBXS_ATOMIC_SEQ_CST);
    }
    libxs_barrier_wait(barrier);
    ok = (0 == LIBXS_ATOMIC_LOAD(&model->sync_failed, LIBXS_ATOMIC_SEQ_CST));
    if (0 == tid) {
      for (c = 0; c < LIBXS_PREDICT_NCAND; ++c) total[c] = (0 != ok) ? 0 : 1e30;
    }
    if (0 != ok) {
      const size_t co = libxs_coprime2((size_t)p);
      const int nfit = (int)(p * 0.8 + 0.5);
      int f, i;
      /**
       * Every task derives the same split rather than sharing one, which costs
       * a scan of the corpus per task and removes the only thing they would
       * otherwise have to agree about.
       */
      for (f = 0; f < nfold; ++f) {
        for (i = 0; i < p; ++i) {
          role[LIBXS_SHUFFLE_INDEX(i, p, co, (unsigned)f)] =
            (char)((i < nfit) ? 0 : 1);
        }
        /* an input is fitted or held back as a whole: its first entry decides */
        if (NULL != model->input_rep) {
          for (i = 0; i < p; ++i) role[i] = role[model->input_rep[i]];
        }
        internal_libxs_predict_decompose_kind(model, role, kind, mad, buf);
        for (c = 0; c < LIBXS_PREDICT_NCAND; ++c) {
          const double s = (0 != internal_libxs_predict_cand_ok(model, c))
            ? internal_libxs_predict_decompose_probe(barrier, model,
              internal_libxs_predict_cand_mode(c),
              internal_libxs_predict_cand_score(model, c), role, kind, mad,
              tid, ntasks)
            : 1e30;
          if (0 == tid) total[c] += s;
        }
        libxs_barrier_wait(barrier); /* the forest's errors are this fold's */
        if (0 == tid) {
          LIBXS_PREDICT_FREE(model->sync_forest, model->sync_forest_pool);
          model->sync_forest = NULL;
        }
        libxs_barrier_wait(barrier);
      }
    }
    /* the verdict is read before a later stage zeroes it again */
    libxs_barrier_wait(barrier);
    LIBXS_PREDICT_FREE(buf, buf_pool);
    LIBXS_PREDICT_FREE(mad, mad_pool);
    LIBXS_PREDICT_FREE(kind, kind_pool);
    LIBXS_PREDICT_FREE(role, role_pool);
  }
  else {
    for (c = tid; c < LIBXS_PREDICT_NCAND; c += ntasks) total[c] = 1e30;
  }
}


/**
 * The candidate with the lowest total, or -1 where nothing was scoreable (see
 * internal_libxs_predict_cand_apply). Taken in candidate order by one task, so
 * the answer does not depend on how the scoring was distributed.
 *
 * Where the lines are to forecast alone (see internal_libxs_predict_ts_blend), the
 * mode has no part in the answer and the plain one is taken: a forest would be
 * grown for every step to no effect. Ranking the modes by the blend each ends up
 * in was measured as well, and gained nothing on held-out data.
 */
LIBXS_API_INLINE int internal_libxs_predict_decompose_reduce(
  const libxs_predict_t* model, const double total[])
{
  double best = 1e30;
  int c, result = -1;
  for (c = 0; c < LIBXS_PREDICT_NCAND; ++c) {
    if (total[c] < best) {
      best = total[c];
      result = c;
    }
  }
  if (0 <= result && NULL != model->ts_cand_persist) {
    const int blend = internal_libxs_predict_ts_blend(model,
      model->ts_cand_persist + (size_t)result * INTERNAL_LIBXS_PREDICT_NBLEND);
    if (LIBXS_PREDICT_LINEGRID - 1 == blend / LIBXS_PREDICT_PERSISTGRID) {
      for (c = 0; c < LIBXS_PREDICT_NCAND; ++c) {
        if (LIBXS_PREDICT_RAW == internal_libxs_predict_cand_mode(c) && 1e30 > total[c]) {
          result = c;
          break;
        }
      }
    }
  }
  return result;
}


/**
 * Choose the candidate, a mode and its coordinate, for
 * internal_libxs_predict_cand_apply to resolve. That falls back to the default
 * rather than to a mode no measurement supported: an empty or unscoreable
 * corpus has to leave the caller where a caller who never asked would have been.
 *
 * A timeseries is scored on rolling cuts and a table on one split. The cut
 * walks forward for the same reason the window trial's does, and there is more
 * than one of them because a single held-out tail was measured to reverse the
 * sign of a distance-scaling result on the discharge corpus. A table has no
 * such direction, and one shuffled split of it costs one build per candidate
 * instead of three.
 *
 * Serial form: one task scores everything, then reduces.
 *
 * folds: number of folds to score, or zero to take the default for the kind.
 */
LIBXS_API_INLINE int internal_libxs_predict_decompose_select(
  libxs_predict_t* model, int folds)
{
  double total[LIBXS_PREDICT_NCAND];
  internal_libxs_predict_decompose_score(NULL, model, folds, 0, 1, total);
  return internal_libxs_predict_decompose_reduce(model, total);
}


/** Neighbour counts to try, ordered; the cap at 32 makes the grid exhaustive. */
LIBXS_API_INLINE int internal_libxs_predict_neighbors_cand(int i)
{
  int result;
  switch (i) {
    case 0: result = 1; break;
    case 1: result = 2; break;
    case 2: result = 3; break;
    case 3: result = 5; break;
    case 4: result = 8; break;
    case 5: result = 12; break;
    case 6: result = 18; break;
    case 7: result = 25; break;
    default: result = LIBXS_PREDICT_KNN;
  }
  return result;
}


/* release what prep allocated, whichever part of it exists */
LIBXS_API_INLINE void internal_libxs_predict_neighbors_free(
  internal_libxs_predict_ktrial_t* trial)
{
  if (NULL != trial) {
    libxs_predict_destroy(trial->probe);
    LIBXS_PREDICT_FREE(trial->pair, trial->pool[4]);
    LIBXS_PREDICT_FREE(trial->part, trial->pool[3]);
    LIBXS_PREDICT_FREE(trial->held, trial->pool[2]);
    LIBXS_PREDICT_FREE(trial->mad, trial->pool[1]);
    LIBXS_PREDICT_FREE(trial->kind, trial->pool[0]);
    free(trial);
  }
}


/**
 * Resolve one neighbour count per output, writing model->k_sel. The trial runs
 * in three stages - prep and finish are the builder's, the scoring between
 * them the team's - and its state lives on the model while it runs.
 *
 * The count changes nothing about the model, only how many neighbours the vote
 * reads, so one model serves the whole grid. That is what makes choosing this
 * per output affordable where choosing the mode per output was not, and the grid
 * being ordered is what makes it work: a pick one step off the optimum is one
 * step off, not a different model.
 *
 * The model scored is the one being built, every entry predicted with itself
 * held out. The header of this file refuses leave-one-out for the mode, whose
 * candidates exploit near-duplicates differently; the count does not, and it
 * measured so. Against a probe fitted on four fifths and scored on the rest it
 * picked the same count on every configuration of the crystal and earthquake
 * corpora where the count reaches the answer, with identical accuracy, and its
 * error curve came out flatter rather than tilted toward small counts: an exact
 * duplicate is answered by the match at every count and so favours none. It
 * saves a second build, partition included - about half of a large one.
 *
 * A timeseries keeps the probe, fitted on the leading four fifths and scored on
 * the tail. Overlapping windows share timesteps, so a window held out alone would
 * leave its own history in the corpus that predicts it, and every candidate
 * would look equally good.
 */
LIBXS_API_INLINE internal_libxs_predict_ktrial_t*
internal_libxs_predict_neighbors_prep(libxs_predict_t* model, int ntasks)
{
  const int p = model->nentries;
  const int n = model->noutputs;
  const int nfit = (int)(p * 0.8 + 0.5);
  internal_libxs_predict_ktrial_t* trial = NULL;
  int role_pool = 0, buf_pool = 0;
  char* role = (char*)LIBXS_PREDICT_MALLOC((size_t)p, role_pool);
  double* buf = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)p * sizeof(double), buf_pool);
  if (NULL != role && NULL != buf && 8 < p && NULL == model->k_sel) {
    trial = (internal_libxs_predict_ktrial_t*)calloc(1, sizeof(*trial));
  }
  if (NULL != trial) {
    const int series = (0 < model->nts && 0 < model->nseries) ? 1 : 0;
    const size_t npart = (size_t)3 * LIBXS_PREDICT_NNEIGHBORS * n;
    int i, ok;
    trial->kind = (int*)LIBXS_PREDICT_MALLOC(
      (size_t)n * sizeof(int), trial->pool[0]);
    trial->mad = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)n * sizeof(double), trial->pool[1]);
    trial->part = (double*)LIBXS_PREDICT_MALLOC(
      npart * ntasks * sizeof(double), trial->pool[3]);
    if (0 != series) {
      trial->probe = libxs_predict_create(model->ninputs, n);
      trial->held = (int*)LIBXS_PREDICT_MALLOC(
        (size_t)p * sizeof(int), trial->pool[2]);
    }
    else {
      trial->pair = (double*)LIBXS_PREDICT_MALLOC((size_t)ntasks * n
        * LIBXS_PREDICT_NNEIGHBORS * LIBXS_PREDICT_NNEIGHBORS * sizeof(double),
        trial->pool[4]);
    }
    ok = (NULL != trial->kind && NULL != trial->mad && NULL != trial->part
      && ((0 == series) ? (NULL != trial->pair)
        : (NULL != trial->probe && NULL != trial->held)))
      ? 1 : 0;
    if (0 != ok) {
      /* every entry is scored without a probe, so every entry sets the scale */
      for (i = 0; i < p; ++i) {
        role[i] = (char)((0 != series && i >= nfit) ? 1 : 0);
      }
      internal_libxs_predict_decompose_kind(model, role, trial->kind,
        trial->mad, buf);
    }
    if (0 != ok && 0 != series) {
      libxs_predict_t* probe = trial->probe;
      probe->eval_mode = model->eval_mode;
      probe->decompose = model->decompose;
      probe->central = model->central;
      probe->loss = model->loss;
      probe->closs = model->closs;
      probe->quantity = model->quantity;
      probe->consistency = model->consistency;
      probe->smooth = model->smooth;
      probe->floor = model->floor;
      probe->refine = model->refine;
      probe->reach = (0 < model->reach_eff) ? model->reach_eff : LIBXS_PREDICT_REACH_NONE;
      probe->reach_eff = model->reach_eff;
      probe->focus = LIBXS_PREDICT_FOCUS_NONE;
      probe->missing_mode = model->missing_mode;
      probe->rf_ntrees = model->rf_ntrees;
      probe->rf_depth = model->rf_depth;
      internal_libxs_predict_cat_request(probe, model);
      /* ascending, so each task's strided share keeps the scan's order */
      for (i = 0; i < p; ++i) {
        if (0 == role[i]) {
          libxs_predict_push(NULL, probe, model->entries[i].inputs,
            model->entries[i].outputs);
        }
        else trial->held[trial->nheld++] = i;
      }
      if (0 >= probe->nentries) ok = 0;
    }
    if (0 == ok) {
      internal_libxs_predict_neighbors_free(trial);
      trial = NULL;
    }
  }
  LIBXS_PREDICT_FREE(buf, buf_pool);
  LIBXS_PREDICT_FREE(role, role_pool);
  return trial;
}


/**
 * One task's share of the scoring without a probe: the clusters it takes, every
 * entry held out in turn. Each entry's neighbourhood is gathered once, to the
 * widest count on the grid, and every smaller count reads the nearest prefix of
 * it, so the grid costs one scan per entry rather than one per count. Ties in
 * distance are broken by position in the cluster, which is the order the scan
 * admits them in. An exact duplicate answers by the match whatever the count,
 * and it is never settled here: the entry is held out, not queried.
 *
 * The mean is scored and not the median, because the choice between the two is
 * made after the count and reads it. The probe made that choice for itself.
 *
 * pair receives, per discrete output and pair of counts, the entries the first
 * count answers and the second misses: the totals of two counts differ by less
 * than their own noise long before the entries they disagree on do.
 */
LIBXS_API_INLINE void internal_libxs_predict_neighbors_loo(
  const libxs_predict_t* model, const internal_libxs_predict_ktrial_t* trial,
  int tid, int ntasks, double* err, double* cmin, double* cmax, double* pair)
{
  const int n = model->noutputs;
  int c;
  for (c = tid; c < model->nclusters; c += ntasks) {
    const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
    if (0 != internal_libxs_predict_loo_ok(cl)) {
      int e;
      for (e = 0; e < cl->nentries; ++e) {
        internal_libxs_predict_scan_t scan;
        double cand[LIBXS_PREDICT_KNN], dist[LIBXS_PREDICT_KNN];
        double iw[LIBXS_PREDICT_KNN];
        int order[LIBXS_PREDICT_KNN], t, u, j, ci;
        /* one scan for every output, so through no output's focus */
        internal_libxs_predict_loo_scan(model, cl, e, 0, LIBXS_PREDICT_KNN,
          model->reach_eff, NULL, &scan);
        for (t = 0; t < scan.nfound; ++t) {
          for (u = t; 0 < u && (scan.dists[order[u - 1]] > scan.dists[t]
            || (scan.dists[order[u - 1]] == scan.dists[t]
              && (scan.cls[order[u - 1]] > scan.cls[t]
                || (scan.cls[order[u - 1]] == scan.cls[t]
                  && scan.idx[order[u - 1]] > scan.idx[t])))); --u)
          {
            order[u] = order[u - 1];
          }
          order[u] = t;
        }
        for (t = 0; t < scan.nfound; ++t) {
          dist[t] = scan.dists[order[t]];
          iw[t] = scan.iw[order[t]];
        }
        for (j = 0; j < n; ++j) {
          const double actual = cl->raw_outputs[(size_t)e * n + j];
          const double best = (0 <= scan.exact_idx)
            ? cl->raw_outputs[(size_t)scan.exact_idx * n + j]
            : cl->raw_outputs[j];
          int miss[LIBXS_PREDICT_NNEIGHBORS];
          for (t = 0; t < scan.nfound; ++t) {
            cand[t] = internal_libxs_predict_scan_value(model, cl, &scan,
              order[t], n, j);
          }
          for (ci = 0; ci < LIBXS_PREDICT_NNEIGHBORS; ++ci) {
            const int kc = LIBXS_MIN(internal_libxs_predict_neighbors_cand(ci),
              scan.nfound);
            const size_t at = (size_t)ci * n + j;
            double conf = 1.0;
            const double pred = internal_libxs_predict_vote(cl, j, n,
              cl->ndistinct[j], 0, 0, cand, dist, iw, kc, scan.exact, 0,
              best, &conf, NULL, 0, NULL, NULL);
            if (1e30 <= err[at]) err[at] = 0;
            if (conf < cmin[at]) cmin[at] = conf;
            if (conf > cmax[at]) cmax[at] = conf;
            miss[ci] = (LIBXS_ROUNDX(int, pred) == LIBXS_ROUNDX(int, actual))
              ? 0 : 1;
            err[at] += (0 != trial->kind[j]) ? (double)miss[ci]
              : internal_libxs_predict_loss(model, (pred - actual) / trial->mad[j]);
          }
          if (0 != trial->kind[j]) {
            double* const pj = pair + (size_t)j
              * LIBXS_PREDICT_NNEIGHBORS * LIBXS_PREDICT_NNEIGHBORS;
            int cj;
            for (ci = 0; ci < LIBXS_PREDICT_NNEIGHBORS; ++ci) {
              for (cj = 0; cj < LIBXS_PREDICT_NNEIGHBORS && 0 == miss[ci]; ++cj) {
                pj[ci * LIBXS_PREDICT_NNEIGHBORS + cj] += (double)miss[cj];
              }
            }
          }
        }
      }
    }
  }
}


/**
 * One task's share of the scoring with a probe. The probe is built by the whole
 * team, and each candidate count is then applied by the builder and scored by
 * the team, every task taking a strided share of the held-back entries into its
 * own partials and its own evaluation buffer - the model's is shared, and info
 * points into it.
 */
LIBXS_API_INLINE void internal_libxs_predict_neighbors_probe(
  libxs_barrier_t* barrier, const libxs_predict_t* model,
  const internal_libxs_predict_ktrial_t* trial, int tid, int ntasks,
  double* err, double* cmin, double* cmax)
{
  libxs_predict_t* probe = trial->probe;
  const int n = model->noutputs;
  int eval_pool = 0, pred_pool = 0;
  double* evalbuf = (double*)LIBXS_PREDICT_MALLOC(
    INTERNAL_LIBXS_PREDICT_EVALBYTES(n), eval_pool);
  double* pred = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)n * sizeof(double), pred_pool);
  int c;
  /* collective, so every task sees the same verdict in probe->built */
  libxs_predict_build_task(probe, 0, 2, 0.0, tid, ntasks);
  for (c = 0; c < LIBXS_PREDICT_NNEIGHBORS; ++c) {
    if (0 == tid && 0 != probe->built) {
      probe->kreq = internal_libxs_predict_neighbors_cand(c);
      internal_libxs_predict_kapply(probe);
    }
    libxs_barrier_wait(barrier);
    if (0 != probe->built && NULL != evalbuf && NULL != pred
      && 0 < trial->nheld)
    {
      int t, j;
      for (j = 0; j < n; ++j) err[c * n + j] = 0;
      for (t = tid; t < trial->nheld; t += ntasks) {
        const int i = trial->held[t];
        libxs_predict_info_t info;
        memset(&info, 0, sizeof(info));
        internal_libxs_predict_eval_scratch(NULL, probe,
          model->entries[i].inputs, pred, &info, 1, evalbuf);
        for (j = 0; j < n; ++j) {
          const double actual = model->entries[i].outputs[j];
          const double cf = (NULL != info.confidence)
            ? info.confidence[j] : 1.0;
          if (cf < cmin[c * n + j]) cmin[c * n + j] = cf;
          if (cf > cmax[c * n + j]) cmax[c * n + j] = cf;
          err[c * n + j] += (0 != trial->kind[j])
            ? ((LIBXS_ROUNDX(int, pred[j])
              == LIBXS_ROUNDX(int, actual)) ? 0.0 : 1.0)
            : internal_libxs_predict_loss(model, (pred[j] - actual) / trial->mad[j]);
        }
      }
    }
    /* the builder moves the count only once every task has scored this one */
    libxs_barrier_wait(barrier);
  }
  LIBXS_PREDICT_FREE(pred, pred_pool);
  LIBXS_PREDICT_FREE(evalbuf, eval_pool);
}


/**
 * One task's share of the trial, into its own partials. With one task the sums
 * run in the order the serial trial took; across tasks the reduction reorders
 * the error of a many-valued output, so a count within rounding of the next can
 * fall the other way. A miss count is an integer and cannot.
 */
LIBXS_API_INLINE void internal_libxs_predict_neighbors_task(
  libxs_barrier_t* barrier, libxs_predict_t* model, int tid, int ntasks)
{
  const internal_libxs_predict_ktrial_t* trial = model->sync_ktrial;
  const size_t nn = (size_t)LIBXS_PREDICT_NNEIGHBORS * model->noutputs;
  double* err = trial->part + (size_t)tid * 3 * nn;
  double* cmin = err + nn;
  double* cmax = cmin + nn;
  size_t k;
  /**
   * Every slot starts unreachable, because a candidate that finds nothing to
   * score leaves its slots untouched, and a zero there reads as a perfect score
   * that would win the reduction outright.
   */
  for (k = 0; k < nn; ++k) {
    err[k] = 1e30;
    cmin[k] = 1e30;
    cmax[k] = -1e30;
  }
  if (NULL == trial->probe) {
    double* const pair = trial->pair + (size_t)tid * nn * LIBXS_PREDICT_NNEIGHBORS;
    for (k = 0; k < nn * LIBXS_PREDICT_NNEIGHBORS; ++k) pair[k] = 0;
    internal_libxs_predict_neighbors_loo(model, trial, tid, ntasks,
      err, cmin, cmax, pair);
  }
  else {
    internal_libxs_predict_neighbors_probe(barrier, model, trial, tid, ntasks,
      err, cmin, cmax);
  }
  /* the builder reduces what every task wrote */
  libxs_barrier_wait(barrier);
}


/**
 * The builder's close of the trial: sum the tasks' errors, take the extremes of
 * their confidences, and settle one count per output.
 */
LIBXS_API_INLINE void internal_libxs_predict_neighbors_finish(
  libxs_predict_t* model, int ntasks)
{
  internal_libxs_predict_ktrial_t* trial = model->sync_ktrial;
  const int n = model->noutputs;
  const size_t nn = (size_t)LIBXS_PREDICT_NNEIGHBORS * n;
  if (NULL == trial->probe || 0 != trial->probe->built) {
    double* err = trial->part;
    double* cmin = err + nn;
    double* cmax = cmin + nn;
    size_t k;
    int t, c, j;
    for (t = 1; t < ntasks; ++t) {
      const double* terr = trial->part + (size_t)t * 3 * nn;
      const double* tmin = terr + nn;
      const double* tmax = tmin + nn;
      for (k = 0; k < nn; ++k) {
        /* a candidate no task scored stays unreachable rather than summing */
        if (1e30 > terr[k]) err[k] = (1e30 > err[k]) ? (err[k] + terr[k]) : terr[k];
        if (tmin[k] < cmin[k]) cmin[k] = tmin[k];
        if (tmax[k] > cmax[k]) cmax[k] = tmax[k];
      }
    }
    model->k_sel = (int*)malloc((size_t)n * sizeof(int));
    if (NULL != model->k_sel) {
      /**
       * A count whose confidence never moves is refused rather than traded
       * against: one neighbour votes unanimously whatever it holds, so the
       * confidence is 1.0 everywhere and carries no information, and a gate
       * reading it selects every query. Scoring the confidence instead (a
       * Brier score over the reported value) was measured and is worse in
       * the other direction, taking the crystal corpus to the widest count
       * in the grid and 57.2% where the miss rate alone reaches 68.2%:
       * calibration improves with a wide neighbourhood and accuracy does
       * not. Excluding the degenerate end costs nothing that carries
       * information.
       */
      for (c = 0; c < LIBXS_PREDICT_NNEIGHBORS; ++c) {
        for (j = 0; j < n; ++j) {
          if (0 != trial->kind[j] && cmax[c * n + j] <= cmin[c * n + j]) {
            err[c * n + j] = 1e30;
          }
        }
      }
      for (j = 0; j < n; ++j) {
        int best = 0;
        /**
         * A tie goes to the larger count. A strict comparison kept the
         * first candidate, which is one neighbour, and a corpus of
         * near-duplicate inputs ties often enough that the grid order
         * decided the count rather than the evidence.
         */
        for (c = 1; c < LIBXS_PREDICT_NNEIGHBORS; ++c) {
          if (err[c * n + j] <= err[best * n + j]) best = c;
        }
        /**
         * The least misses are a noisy pick where counts hardly differ: one
         * GPU-tuning table of 1078 entries missed 434 at 18 neighbours and 444
         * at 32, and across eight such tables the pick was 60.2% exact on
         * held-out shapes where 32 pinned was 61.0%. So the largest count that
         * is not told apart from the best one is taken, judged by the entries
         * the two answer differently (a of them only the best gets right, b
         * only the other): apart means a - b above twice sqrt(a + b), the
         * margin a focus is accepted by. This is the tie above with its noise
         * accounted for, and a wide neighbourhood is the better default for
         * the reason a tie goes to it. It reached 60.9% on the tables, while
         * crystal systems, where two neighbours win by far more than the
         * margin, kept two.
         */
        if (NULL != trial->pair && 0 != trial->kind[j]) {
          const int np = LIBXS_PREDICT_NNEIGHBORS;
          int found = 0;
          for (c = np - 1; best < c && 0 == found; --c) {
            if (1e30 > err[c * n + j]) {
              double a = 0, b = 0;
              for (t = 0; t < ntasks; ++t) {
                const double* const pj = trial->pair + ((size_t)t * n + j) * np * np;
                a += pj[best * np + c];
                b += pj[c * np + best];
              }
              if (a - b <= 2.0 * sqrt(a + b)) {
                best = c;
                found = 1;
              }
            }
          }
        }
        model->k_sel[j] = internal_libxs_predict_neighbors_cand(best);
        /**
         * A discrete output answers by vote, and a vote of one is
         * unanimous whatever the neighbourhood holds: it pins the
         * confidence at 1.0, which leaves a gate nothing to select on,
         * and it makes the compression test vacuous (see
         * libxs_predict_compress.h). Three is the fewest that leaves
         * room for a minority. The count is still chosen by the trial;
         * this only refuses the degenerate end of the grid.
         */
      }
    }
  }
  internal_libxs_predict_neighbors_free(trial);
  model->sync_ktrial = NULL;
}
