/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/

/* bins per input for split finding; one byte holds the index */
#if !defined(LIBXS_PREDICT_RF_NBINS)
#  define LIBXS_PREDICT_RF_NBINS 256
#endif
/**
 * Rows a node must hold before its split is found over the bins instead of over
 * the sorted column. It is a crossover and not a preference: the histogram costs
 * one gather over the subset plus a scan of NBINS candidates, and the sorted
 * search costs a sort plus a scan of as many candidates as the subset has
 * distinct values, so below a few rows per bin the fixed scan is the larger of
 * the two and the bins are mostly empty besides.
 */
#if !defined(LIBXS_PREDICT_RF_BINMIN)
#  define LIBXS_PREDICT_RF_BINMIN 1024
#endif
/**
 * Rows a corpus must hold before it is binned at all. The node crossover above is
 * about which search is cheaper; this is about whether to approximate a search at
 * all, and below this size the answer is no: the sorted search over a corpus this
 * small is seconds of the build, so there is nothing to buy, and an approximation
 * that buys nothing can still cost.
 *
 * Binning EVERY node was tried before and withdrawn for costing accuracy, and the
 * node crossover above is what answers the cause: the bins are global, so a DEEP
 * node spanning a few of them has a few candidate thresholds where the sorted
 * search over its own rows had one per distinct value it holds. Neither edge
 * placement nor bin count accounted for the loss.
 *
 * So this is the size regime the histogram is FOR rather than a measured
 * crossover. Every corpus tuned before the bins existed is under it and is split
 * exactly at every node, which is what keeps them answering as they did.
 */
#if !defined(LIBXS_PREDICT_RF_BINROWS)
#  define LIBXS_PREDICT_RF_BINROWS 262144
#endif
/**
 * Rows the bin edges are placed from. Hundreds per bin is ample for a quantile,
 * and a bound rather than a share keeps the sort off the corpus size.
 */
#if !defined(LIBXS_PREDICT_RF_SKETCH)
#  define LIBXS_PREDICT_RF_SKETCH 65536
#endif
/**
 * Bytes of histogram one split may hold. It buys the width of the accumulating
 * pass, so it wants to be a cache the pass stays inside of.
 */
#if !defined(LIBXS_PREDICT_RF_HISTMAX)
#  define LIBXS_PREDICT_RF_HISTMAX 65536
#endif
/** Values (rows times inputs) up to which a forest is grown over ranks. */
#if !defined(LIBXS_PREDICT_RF_RANKMAX)
#  define LIBXS_PREDICT_RF_RANKMAX (((size_t)1) << 27)
#endif
/**
 * Step of a correction to the leaves of a forest that answers alone (for boosted
 * trees, libxs_predict_gbt.h). There regression uses it by default. A folded
 * vote share is already unbiased, so folded outputs attempt corrections only when
 * the RF_RATE environment variable is set explicitly.
 */
#if !defined(LIBXS_PREDICT_RF_RATE)
#  define LIBXS_PREDICT_RF_RATE 0.1
#endif
/**
 * Consecutive stages allowed not to improve before boosting stops. Each stage
 * scores on its own tree's out-of-bag rows, a different subset every time, so
 * a single stage that fails to improve is noise rather than a trend.
 */
#if !defined(LIBXS_PREDICT_RF_PATIENCE)
#  define LIBXS_PREDICT_RF_PATIENCE 3
#endif
/**
 * One row in this many is held back from every stage's leaf means. Half select
 * corrections; half calibrate and train the other folds of ordinary trees.
 */
#if !defined(LIBXS_PREDICT_RF_HOLD)
#  define LIBXS_PREDICT_RF_HOLD 5
#endif
#if !defined(LIBXS_PREDICT_RF_SEED)
#  define LIBXS_PREDICT_RF_SEED 1013
#endif
/* odd multipliers that spread a seed's offset from the default over draws */
#define INTERNAL_LIBXS_PREDICT_RF_BOOTMIX 0x9E3779B9u
#define INTERNAL_LIBXS_PREDICT_RF_NODEMIX 0x85EBCA6Bu
/* smallest parent worth splitting; a finer one buys capacity, and costs it */
#if !defined(LIBXS_PREDICT_RF_MINLEAF)
#  define LIBXS_PREDICT_RF_MINLEAF 3
#endif
/**
 * Nodes a tree may hold. This is a memory bound and nothing else: a task builds
 * one tree at a time into a scratch of this many nodes, so the peak is one such
 * scratch per task. It is fixed rather than derived from the machine, so that a
 * corpus yields the same forest whatever the thread count.
 *
 * It used to be 32767 because a saved node index was a signed 16-bit number, and
 * it kept that value after the index was widened. That mattered more than a stale
 * constant usually does, because the budget is what sets leaf_floor
 * (2*nentries/MAXNODES): a fixed budget forces coarser trees as the corpus grows,
 * which is why accuracy stopped improving with data. A finer budget than this one
 * still buys a little accuracy, and stops being worth the memory.
 *
 * The budget raises the leaf floor rather than truncating growth: growth is
 * depth-first, so hitting the ceiling leaves the first subtree grown and every
 * later one a stub, worth 9 points on a million rows.
 */
#if !defined(LIBXS_PREDICT_RF_MAXNODES)
#  define LIBXS_PREDICT_RF_MAXNODES 524287
#endif
/**
 * Trees per output. Against 100, 64 cost crystal 0.1 points and HIGGS 0.08, and
 * a forecast 0.5% of its error, for a model a third smaller; at 48 the HIGGS
 * gate answered 8.7 points fewer queries and a forecast's trial chose kNN.
 */
#if !defined(LIBXS_PREDICT_RF_NTREES)
#  define LIBXS_PREDICT_RF_NTREES 64
#endif
/** Concurrent tree working sets when caller tasks outnumber trees. */
#if !defined(LIBXS_PREDICT_RF_BUILD_TEAMS)
#  define LIBXS_PREDICT_RF_BUILD_TEAMS 100
#endif
/**
 * Units of a tree per member of its build team. One each leaves the team waiting
 * on the largest; several, taken largest first, let the members that finish early
 * take what is left.
 */
#if !defined(LIBXS_PREDICT_RF_BUILD_UNITS)
#  define LIBXS_PREDICT_RF_BUILD_UNITS 4
#endif
/**
 * Trees per candidate while scoring depth: enough to average out the
 * bootstrap, few enough that trying four depths is not four full builds.
 */
#if !defined(LIBXS_PREDICT_RF_PROBE)
#  define LIBXS_PREDICT_RF_PROBE 12
#endif
/**
 * Bins over native RF confidence, each carrying its empirical correctness.
 * Few enough that every bin is populated on a modest corpus.
 */
#if !defined(LIBXS_PREDICT_RF_CALIB)
#  define LIBXS_PREDICT_RF_CALIB 16
#endif
/**
 * Rows used to fit the automatic OOB curve. Hundreds per bin are enough, and
 * a fixed bound keeps calibration independent of corpus size.
 */
#if !defined(LIBXS_PREDICT_RF_CALIB_SAMPLE)
#  define LIBXS_PREDICT_RF_CALIB_SAMPLE 8192
#endif
/**
 * How many standard errors a fitted power must gain over a power of one, on the
 * calibration rows, to be kept. Below that its gain is the noise of a few
 * hundred rows, and the forest keeps the distribution its trees cast.
 */
#if !defined(LIBXS_PREDICT_RF_POWER_Z)
#  define LIBXS_PREDICT_RF_POWER_Z 2.0
#endif
/** Calibration rows are divided over this many disjoint groups of trees. */
#if !defined(LIBXS_PREDICT_RF_CALIB_FOLDS)
#  define LIBXS_PREDICT_RF_CALIB_FOLDS 4
#endif
/** Queries advanced together through one packed tree. */
#if !defined(LIBXS_PREDICT_RF_PACKET)
#  define LIBXS_PREDICT_RF_PACKET 16
#endif
/**
 * Rows a batch runs through one tree before the next. A packet that walks every
 * tree in turn has evicted a tree's upper levels by the time it returns to it;
 * a block keeps them, and its own inputs, in cache for all of its rows.
 */
#if !defined(LIBXS_PREDICT_RF_BLOCK)
#  define LIBXS_PREDICT_RF_BLOCK 512
#endif
/**
 * Trees one query descends together, a level at a time: each tree's next node
 * is a load that does not wait for another tree's, so the descents overlap
 * where one after the other they wait on every level of every tree.
 */
#if !defined(LIBXS_PREDICT_RF_LOCKSTEP)
#  define LIBXS_PREDICT_RF_LOCKSTEP 32
#endif


LIBXS_API_INLINE int internal_libxs_predict_rf_pair_cmp(
  const void* a, const void* b, void* ctx)
{
  const double va = ((const internal_libxs_predict_rf_pair_t*)a)->val;
  const double vb = ((const internal_libxs_predict_rf_pair_t*)b)->val;
  LIBXS_UNUSED(ctx);
  return (va > vb) - (va < vb);
}


/**
 * Feature a node tries at its trial: a permutation of the features keyed by the
 * node's seed (cycle-walked Feistel rounds). A fixed-step walk would leave only
 * as many candidate sets as there are features; this draws any subset.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_feat(int trial, int nfeat, size_t seed)
{
  int result = 0;
  if (1 < nfeat) {
    const unsigned int key = (unsigned int)(seed ^ (seed >> 32)) * 0x9E3779B1u;
    unsigned int h = 1, mask, x = (unsigned int)trial;
    while ((1u << (2 * h)) < (unsigned int)nfeat) ++h;
    mask = (1u << h) - 1;
    do { /* walk the cycle until the value names a feature */
      unsigned int l = x >> h, r = x & mask, round;
      for (round = 0; round < 4; ++round) {
        const unsigned int t = r;
        unsigned int f = (r ^ (key + round * 0x85EBCA6Bu)) * 0xC2B2AE35u;
        f ^= f >> 15; f *= 0x27D4EB2Fu; f ^= f >> 13;
        r = (l ^ f) & mask; l = t;
      }
      x = (l << h) | r;
    } while (x >= (unsigned int)nfeat);
    result = (int)x;
  }
  return result;
}


/**
 * Split of a node found over the sorted column: every distinct value the subset
 *  holds is a candidate, and the subset is sorted once per candidate feature.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_split_sort(
  const internal_libxs_predict_entry_t* entries,
  const int* subset, int nsub, int nfeat, int nfeatsub,
  internal_libxs_predict_rf_build_node_t* node, size_t seed,
  int output_idx, int label_off, int regress, int min_leaf, int nclass,
  double* values_scratch, int* index_scratch)
{
  /**
   * The fold is as wide as the corpus has classes, not as wide as it can be:
   * sweeping all 128 at every candidate was most of the split's own cost
   */
  const int ncls = (0 < nclass && 128 >= nclass) ? nclass : 128;
  int result = 0;
  /** Negative until a candidate is seen: unlike impurity, a sum of squares has
   *  no upper bound that could serve as the initial best. */
  double best_score = -1.0;
  double mu = 0;
  int trial, i;
  int keys_pool = 0, ord_pool = 0;
  /* sorting an order over one column reaches the radix path in libxs_sort,
   * which a value/index pair cannot: its comparator is not recognized */
  double* keys = values_scratch;
  int* ord = index_scratch;
  if (NULL == keys) {
    keys = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)nsub * sizeof(double), keys_pool);
  }
  if (NULL == ord) {
    ord = (int*)LIBXS_PREDICT_MALLOC((size_t)nsub * sizeof(int), ord_pool);
  }
  node->feature = -1;
  node->miss_left = 0;
  node->label = -1;
  if (NULL != keys && NULL != ord) {
    /**
     * Deviations are taken about the subset mean rather than about zero: the
     * sums of squares of an output that is large and narrow differ in their
     * trailing digits only, and a split's improvement is lost in the
     * cancellation. Subtracting the mean first puts that improvement in the
     * leading digits.
     */
    if (0 != regress && 0 < nsub) {
      for (i = 0; i < nsub; ++i) mu += entries[subset[i]].outputs[output_idx];
      mu /= nsub;
    }
    for (trial = 0; trial < nfeatsub; ++trial) {
      const int f = internal_libxs_predict_rf_feat(trial, nfeat, seed);
      int nleft, nright, nmiss = 0, both;
      for (i = 0; i < nsub; ++i) {
        const double v = entries[subset[i]].inputs[f];
        /* an absent value sorts last, where a cut below it sends it right */
        if (0 != LIBXS_NOTNAN(v)) keys[i] = v;
        else { keys[i] = HUGE_VAL; ++nmiss; }
        ord[i] = i;
      }
      libxs_sort(ord, nsub, sizeof(*ord), libxs_cmp_f64_idx, keys);
      /* absent values are also scored on the left of every cut between two
       * present ones, which the split then records (miss_left) */
      both = (0 < nmiss) ? 1 : 0;
      if (0 != regress) {
        double sum_l = 0, sqr_l = 0, sum_t = 0, sqr_t = 0, sum_m = 0, sqr_m = 0;
        for (i = 0; i < nsub; ++i) {
          const internal_libxs_predict_entry_t* const e = &entries[subset[ord[i]]];
          const double d = e->outputs[output_idx] - mu;
          sum_t += d;
          sqr_t += d * d;
          if (0 == LIBXS_NOTNAN(e->inputs[f])) { sum_m += d; sqr_m += d * d; }
        }
        nright = nsub; nleft = 0;
        for (i = 0; i < nsub - 1; ++i) {
          const double d = entries[subset[ord[i]]].outputs[output_idx] - mu;
          sum_l += d; sqr_l += d * d; ++nleft;
          --nright;
          if (keys[ord[i]] == keys[ord[i + 1]]) continue;
          /** A leaf below the floor is what makes the node count unbounded: the
           *  floor is otherwise only a reason not to split a parent, so a parent
           *  just above it splits off a single entry and the tree grows a leaf per
           *  entry. Honouring it on both sides is what makes 2*nsub/min_leaf the
           *  bound the caller sizes the node budget from. The right side is the
           *  total less the left rather than a second running sum: subtracting
           *  each element in turn would accumulate the cancellation of every
           *  step, and the right side ends near zero.
           */
          if (nleft >= min_leaf && nright >= min_leaf) {
            const double sum_r = sum_t - sum_l;
            const double sqr_r = sqr_t - sqr_l;
            const double sse = LIBXS_MAX(0.0, (sqr_l - sum_l * sum_l / nleft)
              + (sqr_r - sum_r * sum_r / nright));
            if (0 > best_score || sse < best_score) {
              best_score = sse;
              node->feature = f;
              node->miss_left = 0;
              node->threshold = 0.5 * (keys[ord[i]] + keys[ord[i + 1]]);
            }
          }
          if (0 != both && HUGE_VAL > keys[ord[i + 1]]
            && nleft + nmiss >= min_leaf && nright - nmiss >= min_leaf)
          {
            const int nl = nleft + nmiss, nr = nright - nmiss;
            const double sl = sum_l + sum_m, ql = sqr_l + sqr_m;
            const double sr = sum_t - sl, qr = sqr_t - ql;
            const double sse = LIBXS_MAX(0.0, (ql - sl * sl / nl) + (qr - sr * sr / nr));
            if (0 > best_score || sse < best_score) {
              best_score = sse;
              node->feature = f;
              node->miss_left = 1;
              node->threshold = 0.5 * (keys[ord[i]] + keys[ord[i + 1]]);
            }
          }
        }
      }
      else {
        int left_counts[128], right_counts[128], miss_counts[128];
        int k;
        memset(right_counts, 0, (size_t)ncls * sizeof(int));
        memset(miss_counts, 0, (size_t)ncls * sizeof(int));
        nright = nsub; nleft = 0;
        for (i = 0; i < nsub; ++i) {
          const internal_libxs_predict_entry_t* const e = &entries[subset[ord[i]]];
          int lab = (LIBXS_ROUNDX(int, e->outputs[output_idx]) + label_off) & 127;
          if (lab >= ncls) lab = ncls - 1;
          ++right_counts[lab];
          if (0 == LIBXS_NOTNAN(e->inputs[f])) ++miss_counts[lab];
        }
        memset(left_counts, 0, (size_t)ncls * sizeof(int));
        for (i = 0; i < nsub - 1; ++i) {
          int label = (LIBXS_ROUNDX(int, entries[subset[ord[i]]].outputs[output_idx]) + label_off) & 127;
          if (label >= ncls) label = ncls - 1;
          ++left_counts[label]; ++nleft;
          --right_counts[label]; --nright;
          if (keys[ord[i]] == keys[ord[i + 1]]) continue;
          if (nleft >= min_leaf && nright >= min_leaf) {
            double gini_l = 1.0, gini_r = 1.0, gini;
            for (k = 0; k < ncls; ++k) {
              if (left_counts[k] > 0) {
                double p = (double)left_counts[k] / nleft;
                gini_l -= p * p;
              }
              if (right_counts[k] > 0) {
                double p = (double)right_counts[k] / nright;
                gini_r -= p * p;
              }
            }
            gini = ((double)nleft * gini_l + (double)nright * gini_r) / nsub;
            if (0 > best_score || gini < best_score) {
              best_score = gini;
              node->feature = f;
              node->miss_left = 0;
              node->threshold = 0.5 * (keys[ord[i]] + keys[ord[i + 1]]);
            }
          }
          if (0 != both && HUGE_VAL > keys[ord[i + 1]]
            && nleft + nmiss >= min_leaf && nright - nmiss >= min_leaf)
          {
            const int nl = nleft + nmiss, nr = nright - nmiss;
            double gini_l = 1.0, gini_r = 1.0, gini;
            for (k = 0; k < ncls; ++k) {
              const int cl = left_counts[k] + miss_counts[k];
              const int cr = right_counts[k] - miss_counts[k];
              if (cl > 0) {
                const double p = (double)cl / nl;
                gini_l -= p * p;
              }
              if (cr > 0) {
                const double p = (double)cr / nr;
                gini_r -= p * p;
              }
            }
            gini = ((double)nl * gini_l + (double)nr * gini_r) / nsub;
            if (0 > best_score || gini < best_score) {
              best_score = gini;
              node->feature = f;
              node->miss_left = 1;
              node->threshold = 0.5 * (keys[ord[i]] + keys[ord[i + 1]]);
            }
          }
        }
      }
    }
  }
  if (NULL == index_scratch) LIBXS_PREDICT_FREE(ord, ord_pool);
  if (NULL == values_scratch) LIBXS_PREDICT_FREE(keys, keys_pool);
  result = (node->feature >= 0) ? 1 : 0;
  return result;
}


/**
 * Values per input of a split's histogram, with a slot past the last bin for
 * absent ones, and how many inputs (nfused) one pass over the rows fills. The
 * scratch a split is given has this size as well.
 */
LIBXS_API_INLINE size_t internal_libxs_predict_rf_hist(int nbins, int width,
  int nfeatsub, int* nfused)
{
  const size_t result = (size_t)(nbins + 1) * width;
  const int fit = (int)(LIBXS_PREDICT_RF_HISTMAX / (result * sizeof(double)));
  *nfused = LIBXS_MAX(LIBXS_MIN(fit, nfeatsub), 1);
  return result;
}


/**
 * Split of a node found over the binned inputs: one pass over the subset
 * accumulates a histogram per candidate feature, and the candidates are then the
 * bin edges rather than every distinct value the subset holds. No sort, and a
 * scan whose length is the number of bins instead of the size of the subset.
 *
 * The partition it scores is exactly the one the caller re-forms from the bin
 * reported in `bin_out`, and the one the descent re-forms from the raw column,
 * because a row is binned into the first bin whose upper edge holds it: "bin at
 * most b" and "value at most edge[b+1]" are then the same set, and edge[b+1] is
 * what the threshold is set to. Nothing here may loosen that.
 *
 * The features of a group are accumulated in one pass rather than one at a time.
 * The subset is scattered over the corpus, so the pass is a gather and its cost
 * is the walk, not the arithmetic: one walk feeding every histogram of the group
 * costs what one walk feeding a single histogram costs. The group is as wide as
 * the histogram budget allows - every candidate feature of a corpus that folds to
 * few classes, one feature of a corpus that folds to many.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_split_hist(
  const internal_libxs_predict_entry_t* entries,
  const unsigned char* bins, int stride, int label_at,
  const double* bin_edge, int nbins,
  const int* subset, int nsub, int nfeat, int nfeatsub,
  internal_libxs_predict_rf_build_node_t* node, int* bin_out, size_t seed,
  int output_idx, int label_off, int regress, int min_leaf, int nclass,
  double* values_scratch, int* index_scratch)
{
  /** As in the sorted search, the fold is as wide as the corpus has classes. */
  const int ncls = (0 != regress) ? 1
    : ((0 < nclass && 128 >= nclass) ? nclass : 128);
  /** Count, sum and sum of squares per bin for a quantity, a count per class for
   *  a label: one array serves both read-outs at two widths. */
  const int width = (0 != regress) ? 3 : ncls;
  int nfused;
  const size_t per = internal_libxs_predict_rf_hist(nbins, width, nfeatsub, &nfused);
  double best_score = -1.0, mu = 0;
  int acc_pool = 0, fsel_pool = 0;
  double* acc = values_scratch;
  int* fsel = index_scratch;
  int base, i, j, k, b, result;
  if (NULL == acc) {
    acc = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)nfused * per * sizeof(double), acc_pool);
  }
  if (NULL == fsel) {
    fsel = (int*)LIBXS_PREDICT_MALLOC(
      (size_t)nfeatsub * sizeof(int), fsel_pool);
  }
  node->feature = -1;
  node->miss_left = 0;
  node->label = -1;
  if (NULL != acc && NULL != fsel) {
    /* the same draw the sorted search makes, so the two paths differ in the
     * resolution of the candidates and in nothing else */
    for (i = 0; i < nfeatsub; ++i) {
      fsel[i] = internal_libxs_predict_rf_feat(i, nfeat, seed);
    }
    if (0 != regress) {
      for (i = 0; i < nsub; ++i) mu += entries[subset[i]].outputs[output_idx];
      if (0 < nsub) mu /= nsub;
    }
    for (base = 0; base < nfeatsub; base += nfused) {
      const int nf = LIBXS_MIN(nfused, nfeatsub - base);
      memset(acc, 0, (size_t)nf * per * sizeof(double));
      for (i = 0; i < nsub; ++i) {
        const int row = subset[i];
        const unsigned char* const bin = bins + (size_t)row * stride;
        if (0 != regress) {
          const double d = entries[row].outputs[output_idx] - mu;
          for (j = 0; j < nf; ++j) {
            double* const h = acc
              + ((size_t)j * (nbins + 1) + bin[fsel[base + j]]) * width;
            h[0] += 1.0;
            h[1] += d;
            h[2] += d * d;
          }
        }
        else {
          int lab = (0 <= label_at) ? bin[label_at] : ((LIBXS_ROUNDX(int,
            entries[row].outputs[output_idx]) + label_off) & 127);
          if (lab >= ncls) lab = ncls - 1;
          for (j = 0; j < nf; ++j) {
            acc[((size_t)j * (nbins + 1) + bin[fsel[base + j]]) * width + lab] += 1.0;
          }
        }
      }
      for (j = 0; j < nf; ++j) {
        const double* const hist = acc + (size_t)j * per;
        const double* const edge = bin_edge
          + (size_t)fsel[base + j] * (nbins + 1);
        if (0 != regress) {
          const double* const hm = hist + (size_t)nbins * width;
          double tot_n = 0, tot_s = 0, tot_q = 0, nl = 0, sl = 0, ql = 0;
          int last;
          for (b = 0; b <= nbins; ++b) {
            const double* const h = hist + (size_t)b * width;
            tot_n += h[0];
            tot_s += h[1];
            tot_q += h[2];
          }
          /* with absent values, the last bin can cut them off from the rest */
          last = (0 < hm[0]) ? nbins : (nbins - 1);
          for (b = 0; b < last; ++b) {
            const double* const h = hist + (size_t)b * width;
            /* an empty bin would score the partition its predecessor scored */
            if (0 >= h[0]) continue;
            nl += h[0];
            sl += h[1];
            ql += h[2];
            /** The right side is the total less the left, as in the sorted
             *  search: a second running sum ends near zero and collects the
             *  cancellation of every step it took to get there. */
            { const double nr = tot_n - nl;
              if (nl >= min_leaf && nr >= min_leaf) {
                const double sr = tot_s - sl, qr = tot_q - ql;
                const double sse = LIBXS_MAX(0.0, (ql - sl * sl / nl) + (qr - sr * sr / nr));
                if (0 > best_score || sse < best_score) {
                  best_score = sse;
                  node->feature = fsel[base + j];
                  node->miss_left = 0;
                  /* past the top edge, every present value goes left */
                  node->threshold = (b + 1 < nbins) ? edge[b + 1] : HUGE_VAL;
                  *bin_out = b;
                }
              }
            }
            if (0 < hm[0] && b + 1 < nbins) {
              const double nl2 = nl + hm[0], nr2 = tot_n - nl2;
              if (nl2 >= min_leaf && nr2 >= min_leaf && 0 < nr2) {
                const double sl2 = sl + hm[1], ql2 = ql + hm[2];
                const double sr = tot_s - sl2, qr = tot_q - ql2;
                const double sse = LIBXS_MAX(0.0, (ql2 - sl2 * sl2 / nl2) + (qr - sr * sr / nr2));
                if (0 > best_score || sse < best_score) {
                  best_score = sse;
                  node->feature = fsel[base + j];
                  node->miss_left = 1;
                  node->threshold = edge[b + 1];
                  *bin_out = b;
                }
              }
            }
          }
        }
        else {
          const double* const hm = hist + (size_t)nbins * width;
          double tot[128], cl[128];
          double tot_n = 0, nl = 0, nm = 0;
          int last;
          for (k = 0; k < ncls; ++k) {
            tot[k] = 0;
            cl[k] = 0;
          }
          for (b = 0; b <= nbins; ++b) {
            const double* const h = hist + (size_t)b * width;
            for (k = 0; k < ncls; ++k) tot[k] += h[k];
          }
          for (k = 0; k < ncls; ++k) { tot_n += tot[k]; nm += hm[k]; }
          /* with absent values, the last bin can cut them off from the rest */
          last = (0 < nm) ? nbins : (nbins - 1);
          for (b = 0; b < last; ++b) {
            const double* const h = hist + (size_t)b * width;
            double nb = 0;
            for (k = 0; k < ncls; ++k) {
              cl[k] += h[k];
              nb += h[k];
            }
            if (0 >= nb) continue;
            nl += nb;
            { const double nr = tot_n - nl;
              if (nl >= min_leaf && nr >= min_leaf) {
                double gini_l = 1.0, gini_r = 1.0, gini;
                for (k = 0; k < ncls; ++k) {
                  const double cr = tot[k] - cl[k];
                  if (0 < cl[k]) {
                    const double q = cl[k] / nl;
                    gini_l -= q * q;
                  }
                  if (0 < cr) {
                    const double q = cr / nr;
                    gini_r -= q * q;
                  }
                }
                gini = (nl * gini_l + nr * gini_r) / nsub;
                if (0 > best_score || gini < best_score) {
                  best_score = gini;
                  node->feature = fsel[base + j];
                  node->miss_left = 0;
                  /* past the top edge, every present value goes left */
                  node->threshold = (b + 1 < nbins) ? edge[b + 1] : HUGE_VAL;
                  *bin_out = b;
                }
              }
            }
            if (0 < nm && b + 1 < nbins) {
              const double nl2 = nl + nm, nr2 = tot_n - nl2;
              if (nl2 >= min_leaf && nr2 >= min_leaf && 0 < nr2) {
                double gini_l = 1.0, gini_r = 1.0, gini;
                for (k = 0; k < ncls; ++k) {
                  const double cl2 = cl[k] + hm[k], cr = tot[k] - cl2;
                  if (0 < cl2) {
                    const double q = cl2 / nl2;
                    gini_l -= q * q;
                  }
                  if (0 < cr) {
                    const double q = cr / nr2;
                    gini_r -= q * q;
                  }
                }
                gini = (nl2 * gini_l + nr2 * gini_r) / nsub;
                if (0 > best_score || gini < best_score) {
                  best_score = gini;
                  node->feature = fsel[base + j];
                  node->miss_left = 1;
                  node->threshold = edge[b + 1];
                  *bin_out = b;
                }
              }
            }
          }
        }
      }
    }
  }
  if (NULL == index_scratch) LIBXS_PREDICT_FREE(fsel, fsel_pool);
  if (NULL == values_scratch) LIBXS_PREDICT_FREE(acc, acc_pool);
  result = (node->feature >= 0) ? 1 : 0;
  return result;
}


/**
 * Split of a quantity at a random point: each candidate feature is cut at a point
 * drawn uniformly within the node's range of it, and the cut that leaves the
 * smallest sum of squares is kept (extremely randomized trees). Averaged over
 * the trees, the random cuts describe a smooth response by many small steps
 * where the best cuts all land on the same few. Every feature is a candidate,
 * since the randomness is in the point; one pass per feature and no sort.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_split_random(
  const internal_libxs_predict_entry_t* entries,
  const int* subset, int nsub, int nfeat, int nfeatsub,
  internal_libxs_predict_rf_build_node_t* node, size_t seed,
  int output_idx, int min_leaf)
{
  double best = -1.0, mu = 0;
  int trial, i;
  node->feature = -1;
  node->miss_left = 0;
  node->label = -1;
  for (i = 0; i < nsub; ++i) mu += entries[subset[i]].outputs[output_idx];
  if (0 < nsub) mu /= nsub;
  for (trial = 0; trial < nfeatsub; ++trial) {
    const int f = internal_libxs_predict_rf_feat(trial, nfeat, seed);
    double lo = HUGE_VAL, hi = -HUGE_VAL;
    for (i = 0; i < nsub; ++i) { /* an absent value fails both */
      const double v = entries[subset[i]].inputs[f];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (lo < hi) {
      /* a uniform point inside the node's range of this input (splitmix64) */
      unsigned long long h = (unsigned long long)seed * 0x9E3779B97F4A7C15ULL
        + (unsigned long long)(trial + 1) * 0xBF58476D1CE4E5B9ULL;
      double t, sl = 0, ql = 0, sr = 0, qr = 0, sm = 0, qm = 0;
      int nl = 0, nr = 0, nm = 0;
      h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
      h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
      h ^= h >> 31;
      t = lo + (double)(h >> 11) * (1.0 / 9007199254740992.0) * (hi - lo);
      if (!(t < hi)) t = lo;
      for (i = 0; i < nsub; ++i) {
        const internal_libxs_predict_entry_t* const e = &entries[subset[i]];
        const double d = e->outputs[output_idx] - mu;
        if (e->inputs[f] <= t) { sl += d; ql += d * d; ++nl; }
        else {
          sr += d; qr += d * d; ++nr;
          if (0 == LIBXS_NOTNAN(e->inputs[f])) { sm += d; qm += d * d; ++nm; }
        }
      }
      if (nl >= min_leaf && nr >= min_leaf) {
        const double sse = LIBXS_MAX(0.0, (ql - sl * sl / nl) + (qr - sr * sr / nr));
        if (0 > best || sse < best) {
          best = sse;
          node->feature = f;
          node->miss_left = 0;
          node->threshold = t;
        }
      }
      /* the absent values on the left of the same point instead */
      if (0 < nm && nl + nm >= min_leaf && nr - nm >= min_leaf && 0 < nr - nm) {
        const double sl2 = sl + sm, ql2 = ql + qm, sr2 = sr - sm, qr2 = qr - qm;
        const double sse = LIBXS_MAX(0.0, (ql2 - sl2 * sl2 / (nl + nm))
          + (qr2 - sr2 * sr2 / (nr - nm)));
        if (0 > best || sse < best) {
          best = sse;
          node->feature = f;
          node->miss_left = 1;
          node->threshold = t;
        }
      }
    }
  }
  return (0 <= node->feature) ? 1 : 0;
}


/**
 * Orders `n` keys whose upper half is a rank below `nrank`: insertion for a few,
 * otherwise counting passes over the ranks' bits only. `tmp` holds n keys, and
 * the result is in the array returned. Equal ranks keep their order.
 */
LIBXS_API_INLINE unsigned long long* internal_libxs_predict_rf_rank_sort(
  unsigned long long* key, unsigned long long* tmp, int n, int nrank)
{
  unsigned long long* result = key;
  int i, j;
  if (24 >= n) {
    for (i = 1; i < n; ++i) {
      const unsigned long long k = key[i];
      for (j = i; 0 < j && k < key[j - 1]; --j) key[j] = key[j - 1];
      key[j] = k;
    }
  }
  else {
    int nbits = 1, width = 4, shift = 0;
    while (nbits < 31 && (1 << nbits) < nrank) ++nbits;
    while (width < 10 && (2 << width) <= n) ++width;
    width = (nbits + (nbits + width - 1) / width - 1) / ((nbits + width - 1) / width);
    for (; shift < nbits; shift += width) {
      const int nb = 1 << width, mask = nb - 1, at = 32 + shift;
      int count[1024], sum = 0;
      memset(count, 0, (size_t)nb * sizeof(int));
      for (i = 0; i < n; ++i) ++count[(int)(result[i] >> at) & mask];
      for (j = 0; j < nb; ++j) { const int c = count[j]; count[j] = sum; sum += c; }
      for (i = 0; i < n; ++i) tmp[count[(int)(result[i] >> at) & mask]++] = result[i];
      { unsigned long long* const t = tmp; tmp = result; result = t; }
    }
  }
  return result;
}


/** Weighted impurity of a cut, `move` being the classes that change the side. */
LIBXS_API_INLINE double internal_libxs_predict_rf_gini(
  const int* left, const int* right, const int* move, int ncls, int nl, int nr)
{
  double gini_l = 1.0, gini_r = 1.0;
  int k;
  for (k = 0; k < ncls; ++k) {
    const int m = (NULL != move) ? move[k] : 0;
    const int cl = left[k] + m, cr = right[k] - m;
    if (cl > 0) { const double p = (double)cl / nl; gini_l -= p * p; }
    if (cr > 0) { const double p = (double)cr / nr; gini_r -= p * p; }
  }
  return ((double)nl * gini_l + (double)nr * gini_r) / (nl + nr);
}


/**
 * internal_libxs_predict_rf_split_sort over the ranks: the same candidates and
 * the same scores, but a node orders small integers instead of the values. Where
 * an input has no more distinct values than the node has room for, its rows are
 * summed by rank and nothing is ordered at all. `scratch` holds three values per
 * row of the node.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_split_rank(
  const internal_libxs_predict_rf_grow_t* g, const int* subset, int nsub,
  internal_libxs_predict_rf_build_node_t* node, size_t seed, double* scratch)
{
  const int ncls = (0 < g->nclass && 128 >= g->nclass) ? g->nclass : 128;
  const int regress = g->regress, min_leaf = g->leaf_floor;
  double* const dev = scratch;
  int* const lab = (int*)scratch;
  double best_score = -1.0, mu = 0;
  int best_a = 0, best_b = 0, trial, i;
  node->feature = -1;
  node->miss_left = 0;
  node->label = -1;
  if (0 != regress) {
    for (i = 0; i < nsub; ++i) mu += g->rank_out[subset[i]];
    if (0 < nsub) mu /= nsub;
    for (i = 0; i < nsub; ++i) dev[i] = g->rank_out[subset[i]] - mu;
  }
  else {
    for (i = 0; i < nsub; ++i) {
      const int c = (int)g->rank_out[subset[i]];
      lab[i] = (c < ncls) ? c : (ncls - 1);
    }
  }
  for (trial = 0; trial < g->nfeatsub; ++trial) {
    const int f = internal_libxs_predict_rf_feat(trial, g->nfeat, seed);
    const int* const rank = g->rank + (size_t)f * g->nrows;
    const int nrank = g->nrank[f], nall = nrank + 1; /* and the absent values */
    const int wide = (0 != regress) ? (3 * (size_t)nall <= 2 * (size_t)nsub)
      : ((size_t)nall * ncls <= 4 * (size_t)nsub);
    int nleft = 0, nmiss = 0, prev = -1;
    double sum_l = 0, sum_t = 0, sqr_t = 0, sum_m = 0;
    double* const acc = scratch + nsub; /* count, sum, and sum of squares by rank */
    int* const cnt = (int*)acc; /* classes by rank */
    const unsigned long long* order = NULL;
    int left[128], right[128], miss[128], n = 0, k;
    if (0 == regress) {
      memset(left, 0, (size_t)ncls * sizeof(int));
      memset(right, 0, (size_t)ncls * sizeof(int));
      memset(miss, 0, (size_t)ncls * sizeof(int));
    }
    if (0 != wide) {
      n = nall;
      if (0 != regress) {
        memset(acc, 0, (size_t)nall * 3 * sizeof(double));
        for (i = 0; i < nsub; ++i) {
          double* const a = acc + (size_t)rank[subset[i]] * 3;
          a[0] += 1.0; a[1] += dev[i]; a[2] += dev[i] * dev[i];
        }
        for (i = 0; i < nall; ++i) { sum_t += acc[i * 3 + 1]; sqr_t += acc[i * 3 + 2]; }
        nmiss = (int)acc[(size_t)nrank * 3];
        sum_m = acc[(size_t)nrank * 3 + 1];
      }
      else {
        memset(cnt, 0, (size_t)nall * ncls * sizeof(int));
        for (i = 0; i < nsub; ++i) {
          ++cnt[(size_t)rank[subset[i]] * ncls + lab[i]]; ++right[lab[i]];
        }
        for (k = 0; k < ncls; ++k) {
          miss[k] = cnt[(size_t)nrank * ncls + k]; nmiss += miss[k];
        }
      }
    }
    else {
      unsigned long long* const key = (unsigned long long*)acc;
      int same = 1;
      n = nsub;
      for (i = 0; i < nsub; ++i) {
        const int r = rank[subset[i]];
        key[i] = ((unsigned long long)r << 32) | (unsigned int)i;
        same &= (r == (int)(key[0] >> 32));
      }
      if (0 != same) continue;
      order = internal_libxs_predict_rf_rank_sort(key, key + nsub, nsub, nall);
      for (i = 0; i < nsub; ++i) {
        const int at = (int)(order[i] & 0xFFFFFFFFU), r = (int)(order[i] >> 32);
        if (0 != regress) {
          const double d = dev[at];
          sum_t += d; sqr_t += d * d;
          if (nrank <= r) { sum_m += d; ++nmiss; }
        }
        else {
          ++right[lab[at]];
          if (nrank <= r) { ++miss[lab[at]]; ++nmiss; }
        }
      }
    }
    for (i = 0; i < n; ++i) {
      int r = i, c = 0;
      if (NULL != order) r = (int)(order[i] >> 32);
      else if (0 != regress) c = (int)acc[(size_t)i * 3];
      else for (k = 0; k < ncls; ++k) c += cnt[(size_t)i * ncls + k];
      if (NULL == order && 0 == c) continue;
      if (0 <= prev && r != prev) { /* a cut between the ranks prev and r */
        const int nright = nsub - nleft;
        int side;
        for (side = 0; side < 2; ++side) { /* absent values right, then left */
          const int nl = nleft + ((0 != side) ? nmiss : 0);
          const int nr = nright - ((0 != side) ? nmiss : 0);
          if (0 != side && (0 == nmiss || nrank <= r)) break;
          if (nl >= min_leaf && nr >= min_leaf) {
            double score;
            if (0 != regress) {
              const double sl = (0 != side) ? (sum_l + sum_m) : sum_l;
              const double sr = sum_t - sl;
              score = LIBXS_MAX(sqr_t - sl * sl / nl - sr * sr / nr, 0.0);
            }
            else {
              score = internal_libxs_predict_rf_gini(left, right,
                (0 != side) ? miss : NULL, ncls, nl, nr);
            }
            if (0 > best_score || score < best_score) {
              best_score = score;
              node->feature = f;
              node->miss_left = side;
              best_a = prev; best_b = r;
            }
          }
        }
      }
      prev = r;
      if (NULL != order) {
        const int at = (int)(order[i] & 0xFFFFFFFFU);
        if (0 != regress) sum_l += dev[at];
        else { ++left[lab[at]]; --right[lab[at]]; }
        ++nleft;
      }
      else {
        if (0 != regress) sum_l += acc[(size_t)i * 3 + 1];
        else for (k = 0; k < ncls; ++k) {
          left[k] += cnt[(size_t)i * ncls + k]; right[k] -= cnt[(size_t)i * ncls + k];
        }
        nleft += c;
      }
    }
  }
  if (0 <= node->feature) {
    const double* const val = g->rank_val + (size_t)node->feature * g->nrows;
    const int nrank = g->nrank[node->feature];
    node->threshold = 0.5 * (val[best_a] + ((best_b < nrank) ? val[best_b] : HUGE_VAL));
  }
  return (0 <= node->feature) ? 1 : 0;
}


/** Space for the ranks (internal_libxs_predict_rf_ranks), if the table is not too large. */
LIBXS_API_INLINE void internal_libxs_predict_rf_ranks_alloc(libxs_predict_t* model)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  const size_t p = (size_t)model->nentries, m = (size_t)model->ninputs;
  int f, any = 0;
  if (NULL != rf && 0 < p && 0 < m && LIBXS_PREDICT_RF_RANKMAX / p >= m) {
    rf->rank = (int*)LIBXS_PREDICT_MALLOC(p * m * sizeof(int), rf->rank_pool);
    rf->nrank = (int*)LIBXS_PREDICT_MALLOC(m * sizeof(int), rf->nrank_pool);
    rf->rank_val = (double*)LIBXS_PREDICT_MALLOC(p * m * sizeof(double), rf->rank_val_pool);
    rf->rank_out = (double*)LIBXS_PREDICT_MALLOC(
      p * (size_t)model->noutputs * sizeof(double), rf->rank_out_pool);
    for (f = 0; f < model->noutputs; ++f) any |= rf->regress[f];
    if (0 != any) { /* only a quantity splits at random points */
      rf->rank_row = (int*)LIBXS_PREDICT_MALLOC(p * m * sizeof(int), rf->rank_row_pool);
    }
    if (NULL == rf->rank || NULL == rf->nrank || NULL == rf->rank_val
      || NULL == rf->rank_out || (0 != any && NULL == rf->rank_row))
    {
      internal_libxs_predict_rf_ranks_free(model->rf);
    }
  }
}


/** Ranks the inputs, one column per unit of work, and lays out the outputs. */
LIBXS_API_INLINE void internal_libxs_predict_rf_ranks(
  libxs_predict_t* model, int tid, int ntasks)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  const int p = model->nentries, m = model->ninputs, no = model->noutputs;
  if (NULL != rf && NULL != rf->rank) {
    int key_pool = 0, ord_pool = 0, f, i;
    double* const key = (double*)LIBXS_PREDICT_MALLOC((size_t)p * sizeof(double), key_pool);
    int* const ord = (int*)LIBXS_PREDICT_MALLOC((size_t)p * sizeof(int), ord_pool);
    for (f = tid; f < m; f += ntasks) {
      int* const rank = rf->rank + (size_t)f * p;
      double* const val = rf->rank_val + (size_t)f * p;
      int nrank = 0;
      if (NULL != key && NULL != ord) {
        int n = 0;
        for (i = 0; i < p; ++i) {
          const double v = model->entries[i].inputs[f];
          key[i] = v;
          if (0 != LIBXS_NOTNAN(v)) {
            if (HUGE_VAL <= v || -HUGE_VAL >= v) nrank = -1;
            ord[n++] = i;
          }
        }
        if (0 <= nrank) {
          libxs_sort(ord, n, sizeof(*ord), libxs_cmp_f64_idx, key);
          for (i = 0; i < n; ++i) {
            const double v = key[ord[i]];
            if (0 == i || val[nrank - 1] < v) val[nrank++] = v;
            rank[ord[i]] = nrank - 1;
          }
          for (i = 0; i < p; ++i) if (0 == LIBXS_NOTNAN(key[i])) rank[i] = nrank;
        }
      }
      else nrank = -1;
      rf->nrank[f] = nrank;
    }
    for (f = tid; f < no; f += ntasks) {
      double* const out = rf->rank_out + (size_t)f * p;
      for (i = 0; i < p; ++i) {
        const double v = model->entries[i].outputs[f];
        out[i] = (0 != rf->regress[f]) ? v
          : (double)((LIBXS_ROUNDX(int, v) + rf->label_offset[f]) & 127);
      }
    }
    LIBXS_PREDICT_FREE(ord, ord_pool);
    LIBXS_PREDICT_FREE(key, key_pool);
  }
}


/** Lays the ranks out by row, once every column is ranked. */
LIBXS_API_INLINE void internal_libxs_predict_rf_ranks_row(
  libxs_predict_t* model, int tid, int ntasks)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  if (NULL != rf && NULL != rf->rank_row) {
    const int p = model->nentries, m = model->ninputs;
    int begin, end, i, f;
    internal_libxs_predict_split(p, tid, ntasks, &begin, &end);
    for (; begin < end; begin += 64) {
      const int stop = LIBXS_MIN(begin + 64, end);
      for (f = 0; f < m; ++f) {
        const int* const rank = rf->rank + (size_t)f * p;
        for (i = begin; i < stop; ++i) rf->rank_row[(size_t)i * m + f] = rank[i];
      }
    }
  }
}


/** An input that could not be ranked (infinite values) leaves the table without. */
LIBXS_API_INLINE void internal_libxs_predict_rf_ranks_check(libxs_predict_t* model)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  if (NULL != rf && NULL != rf->rank) {
    int f, ok = 1;
    for (f = 0; f < model->ninputs; ++f) if (0 > rf->nrank[f]) ok = 0;
    if (0 == ok) internal_libxs_predict_rf_ranks_free(model->rf);
  }
}


/**
 * internal_libxs_predict_rf_split_random over the ranks: every input is a
 * candidate, hence the rows are passed one by one with all their inputs side by
 * side. A cut's score follows from the sum and the count left of it. `scratch`
 * holds three values per row, and five per input past these.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_split_random_rank(
  const internal_libxs_predict_rf_grow_t* g, const int* subset, int nsub,
  internal_libxs_predict_rf_build_node_t* node, size_t seed, double* scratch)
{
  const int min_leaf = g->leaf_floor, m = g->nfeat;
  double* const LIBXS_RESTRICT point = scratch + (size_t)nsub * 3;
  double* const LIBXS_RESTRICT suml = point + m;
  double* const LIBXS_RESTRICT summ = suml + m;
  int* const LIBXS_RESTRICT lo = (int*)(summ + m);
  int* const LIBXS_RESTRICT hi = lo + m; /* then the rank of the cut */
  int* const LIBXS_RESTRICT cntl = hi + m;
  int* const LIBXS_RESTRICT cntm = cntl + m;
  const int* const LIBXS_RESTRICT nrank = g->nrank;
  double best = -1.0, mu = 0, sum = 0, sqr = 0;
  int trial, i, f;
  node->feature = -1;
  node->miss_left = 0;
  node->label = -1;
  for (i = 0; i < nsub; ++i) mu += g->rank_out[subset[i]];
  if (0 < nsub) mu /= nsub;
  for (f = 0; f < m; ++f) { lo[f] = nrank[f]; hi[f] = -1; }
  if (0 == g->has_missing) {
    for (i = 0; i < nsub; ++i) {
      const int* const LIBXS_RESTRICT row = g->rank_row + (size_t)subset[i] * m;
      LIBXS_PRAGMA_SIMD
      for (f = 0; f < m; ++f) {
        lo[f] = LIBXS_MIN(lo[f], row[f]); hi[f] = LIBXS_MAX(hi[f], row[f]);
      }
    }
  }
  else {
    for (i = 0; i < nsub; ++i) { /* an absent value is past the last rank */
      const int* const LIBXS_RESTRICT row = g->rank_row + (size_t)subset[i] * m;
      LIBXS_PRAGMA_SIMD
      for (f = 0; f < m; ++f) {
        const int h = (row[f] < nrank[f]) ? row[f] : -1;
        lo[f] = LIBXS_MIN(lo[f], row[f]); hi[f] = LIBXS_MAX(hi[f], h);
      }
    }
  }
  for (trial = 0; trial < g->nfeatsub; ++trial) {
    f = internal_libxs_predict_rf_feat(trial, m, seed);
    if (lo[f] < hi[f]) { /* a uniform point inside the node's range (splitmix64) */
      const double* const val = g->rank_val + (size_t)f * g->nrows;
      unsigned long long h = (unsigned long long)seed * 0x9E3779B97F4A7C15ULL
        + (unsigned long long)(trial + 1) * 0xBF58476D1CE4E5B9ULL;
      int at = lo[f], end = hi[f];
      double t;
      h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
      h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
      h ^= h >> 31;
      t = val[at] + (double)(h >> 11) * (1.0 / 9007199254740992.0) * (val[end] - val[at]);
      if (!(t < val[end])) t = val[at];
      point[f] = t;
      while (at + 1 < end) { /* the last rank whose value is not above t */
        const int mid = at + (end - at) / 2;
        if (val[mid] <= t) at = mid; else end = mid;
      }
      hi[f] = at;
    }
    else hi[f] = -1;
  }
  for (f = 0; f < m; ++f) { suml[f] = 0; summ[f] = 0; cntl[f] = 0; cntm[f] = 0; }
  for (i = 0; i < nsub; ++i) {
    const int* const LIBXS_RESTRICT row = g->rank_row + (size_t)subset[i] * m;
    const double d = g->rank_out[subset[i]] - mu;
    sum += d; sqr += d * d;
    LIBXS_PRAGMA_SIMD
    for (f = 0; f < m; ++f) {
      suml[f] += (row[f] <= hi[f]) ? d : 0.0;
      cntl[f] += (row[f] <= hi[f]) ? 1 : 0;
    }
    if (0 != g->has_missing) {
      LIBXS_PRAGMA_SIMD
      for (f = 0; f < m; ++f) {
        summ[f] += (row[f] >= nrank[f]) ? d : 0.0;
        cntm[f] += (row[f] >= nrank[f]) ? 1 : 0;
      }
    }
  }
  for (trial = 0; trial < g->nfeatsub; ++trial) {
    f = internal_libxs_predict_rf_feat(trial, m, seed);
    if (0 <= hi[f]) {
      const int nm = cntm[f];
      int side;
      for (side = 0; side < ((0 < nm) ? 2 : 1); ++side) { /* absent values right, then left */
        const int nl = cntl[f] + ((0 != side) ? nm : 0), nr = nsub - nl;
        if (nl >= min_leaf && nr >= min_leaf && 0 < nr) {
          const double sl = suml[f] + ((0 != side) ? summ[f] : 0.0), sr = sum - sl;
          const double sse = LIBXS_MAX(sqr - sl * sl / nl - sr * sr / nr, 0.0);
          if (0 > best || sse < best) {
            best = sse;
            node->feature = f;
            node->miss_left = side;
            node->threshold = point[f];
          }
        }
      }
    }
  }
  return (0 <= node->feature) ? 1 : 0;
}


/**
 * A wide node is split over the bins and a narrow one over the sorted column,
 * because each is the cheaper of the two where it is used. The crossover is what
 * confines the approximation to the top of a tree: the coarse splits, where 256
 * quantiles resolve more than the split needs, and where the sort the histogram
 * replaces was costing the whole subset. Deeper down nothing changes, and a
 * corpus under BINROWS rows is never binned, so it is split exactly throughout.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_split(
  const internal_libxs_predict_rf_grow_t* g,
  const internal_libxs_predict_entry_t* entries,
  const unsigned char* bins, int stride, int label_at,
  const double* bin_edge, int nbins,
  const int* subset, int nsub, int nfeat, int nfeatsub,
  internal_libxs_predict_rf_build_node_t* node, int* bin_out, size_t seed,
  int output_idx, int label_off, int regress, int min_leaf, int nclass,
  double* values_scratch, int* index_scratch, int random)
{
  int result;
  *bin_out = -1;
  if (NULL != g->rank && NULL != values_scratch
    && (NULL == bins || LIBXS_PREDICT_RF_BINMIN > nsub))
  {
    result = (0 != regress && 0 != random)
      ? internal_libxs_predict_rf_split_random_rank(g, subset, nsub, node, seed, values_scratch)
      : internal_libxs_predict_rf_split_rank(g, subset, nsub, node, seed, values_scratch);
  }
  else if (0 != regress && 0 != random) {
    result = internal_libxs_predict_rf_split_random(entries, subset, nsub,
      nfeat, nfeatsub, node, seed, output_idx, min_leaf);
  }
  else if (NULL != bins && NULL != bin_edge && 0 < nbins
    && LIBXS_PREDICT_RF_BINMIN <= nsub)
  {
    result = internal_libxs_predict_rf_split_hist(entries, bins, stride,
      label_at, bin_edge, nbins, subset, nsub, nfeat, nfeatsub, node, bin_out,
      seed, output_idx, label_off, regress, min_leaf, nclass, values_scratch,
      index_scratch);
  }
  else {
    result = internal_libxs_predict_rf_split_sort(entries, subset, nsub, nfeat,
      nfeatsub, node, seed, output_idx, label_off, regress, min_leaf, nclass,
      values_scratch, index_scratch);
  }
  return result;
}


/**
 * Features a split samples: the square root of what there is for a class, which
 * is the choice that makes a forest a forest, and half of them for a quantity.
 * A mean over a leaf needs the split that separates its values more than a vote
 * does: on twelve regression tables, half moved the error by -22% to +1.3% (8
 * better, 3 worse); every feature won more where there are few of them and lost
 * on the wider tables. Here rather than at each caller so they agree.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_nfeatsub(int nfeat, int regress)
{
  int result = (0 != regress) ? ((nfeat + 1) / 2) : (int)(sqrt((double)nfeat) + 0.5);
  if (1 > result) result = 1;
  return result;
}


/**
 * Moves the pending unit with the most rows to the top of the stack if `largest`
 * is set, and returns the top. Ties keep the unit pushed last, as depth-first does.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_stack_top(
  internal_libxs_predict_rf_unit_t* stack, int sp, int largest)
{
  const int result = sp - 1;
  if (0 != largest) {
    int best = result, i;
    for (i = result - 1; 0 <= i; --i) {
      if (stack[best].nc < stack[i].nc) best = i;
    }
    if (best != result) {
      const internal_libxs_predict_rf_unit_t tmp = stack[best];
      stack[best] = stack[result];
      stack[result] = tmp;
    }
  }
  return result;
}


/**
 * Grows a subtree from one unit of work into `nodes`, whose entry 0 is that unit's
 * own node whatever `unit->node` says. The unit gives the rows it covers as a range
 * into `subset`, and how deep it already sits. Growth is depth-first, as it has
 * always been, except while a frontier is cut.
 *
 * `frontier` bounds the pending stack. Reaching it stops the loop and leaves the
 * pending units in `fr`, which serves as the stack and holds 64 units. That is how
 * several tasks take work from one tree: a
 * pending unit is a node that exists and has not been grown, and the rows of any
 * two of them are disjoint ranges of `subset`, so growing them shares nothing.
 * Zero grows the subtree whole and writes no frontier, which is what a caller that
 * wants one tree in one task passes. A frontier is cut by growing the pending unit
 * with the most rows first: depth-first, the units left pending lie along one path
 * and the first of them holds about half the rows. Either order grows each node
 * from the same rows, so the tree is the same.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_build_part(
  const internal_libxs_predict_rf_grow_t* g, int* subset,
  const internal_libxs_predict_rf_unit_t* unit,
  internal_libxs_predict_rf_build_node_t* nodes, int max_nodes,
  int frontier, internal_libxs_predict_rf_unit_t* fr, int* fr_count)
{
  const internal_libxs_predict_entry_t* entries = g->entries;
  const unsigned char* bins = g->bins;
  const double* bin_edge = g->bin_edge;
  const int stride = g->bin_stride, label_at = g->label_at;
  const int nbins = g->nbins, nfeat = g->nfeat, nfeatsub = g->nfeatsub;
  const int max_depth = g->max_depth, min_leaf = g->min_leaf;
  const int leaf_floor = g->leaf_floor, output_idx = g->output_idx;
  const int label_off = g->label_off, regress = g->regress, nclass = g->nclass;
  internal_libxs_predict_rf_unit_t local[64];
  internal_libxs_predict_rf_unit_t* const stack = (NULL != fr) ? fr : local;
  int sp = 0, nnodes = 0;
  stack[0] = *unit;
  stack[0].node = nnodes++;
  nodes[0].feature = -1;
  nodes[0].miss_left = 0;
  nodes[0].left = -1;
  nodes[0].right = -1;
  nodes[0].label = 0;
  nodes[0].value = 0;
  nodes[0].threshold = 0;
  nodes[0].leafp = 0.f;
  sp = 1;
  while (sp > 0 && nnodes < max_nodes - 2 && (0 == frontier || sp < frontier)) {
    const int top = internal_libxs_predict_rf_stack_top(stack, sp, frontier);
    const int si = stack[top].si, nc = stack[top].nc;
    const int depth = stack[top].depth, ni = stack[top].node;
    int best_label = 0, best_count = 0, pure = 0, split_bin = -1, k;
    double mean = 0, dev = 0;
    internal_libxs_predict_rf_build_node_t split;
    LIBXS_MEMZERO(&split);
    sp = top;
    if (0 != regress) {
      for (k = 0; k < nc; ++k) {
        mean += entries[subset[si + k]].outputs[output_idx];
      }
      if (0 < nc) mean /= nc;
      for (k = 0; k < nc; ++k) {
        const double d = entries[subset[si + k]].outputs[output_idx] - mean;
        dev += d * d;
      }
      /** A constant subset has nothing left to split on; without this the
       *  best split of no variance is still taken and grows dead nodes. */
      pure = (0 == dev) ? 1 : 0;
    }
    else {
      int counts[128] = { 0 };
      for (k = 0; k < nc; ++k) {
        const int row = subset[si + k];
        ++counts[(0 <= label_at) ? bins[(size_t)row * stride + label_at]
          : ((LIBXS_ROUNDX(int, entries[row].outputs[output_idx]) + label_off) & 127)];
      }
      for (k = 0; k < 128; ++k) {
        if (counts[k] > best_count) { best_count = counts[k]; best_label = k; }
      }
      mean = (double)best_label;
      pure = (best_count == nc) ? 1 : 0;
    }
    nodes[ni].label = best_label;
    nodes[ni].value = mean;
    /* what this read-out would be worth if the node ends as a leaf; a folded
     * output only, since a real-valued one reports no share to begin with */
    nodes[ni].leafp = (0 == regress && 0 < nc)
      ? (float)((best_count + 1.0) / (nc + ((0 < nclass) ? nclass : 1)))
      : 0.f;
    if (depth >= max_depth || nc <= min_leaf || 0 != pure
      || 0 == internal_libxs_predict_rf_split(g, entries, bins, stride,
        label_at, bin_edge, nbins, subset + si, nc, nfeat, nfeatsub,
        &split, &split_bin,
        /* candidates differ by tree, for a best split as for a random one */
        (size_t)si * 2654435761u + (size_t)nc
          + (size_t)g->tree * 0x51ED27u + g->seed,
        output_idx,
        label_off, regress, leaf_floor, nclass, g->values_scratch,
        g->index_scratch, g->random))
    {
      nodes[ni].feature = -1;
      continue;
    }
    { int* sub = subset + si;
      int i, nleft = 0, nright = 0, part_pool = 0;
      int* part = g->index_scratch;
      nodes[ni].feature = split.feature;
      nodes[ni].miss_left = split.miss_left;
      nodes[ni].threshold = split.threshold;
      if (NULL == part) {
        part = (int*)LIBXS_PREDICT_MALLOC((size_t)nc * sizeof(int), part_pool);
      }
      if (NULL == part) { nodes[ni].feature = -1; continue; }
      /**
       * One stable pass: a left row moves down in place, never ahead of where
       * it is read, and a right row waits in `part`. A split found over the bins
       * reads its byte rather than the raw input, which selects the same rows.
       */
      for (i = 0; i < nc; ++i) {
        const int row = sub[i];
        if ((0 <= split_bin)
          ? (bins[(size_t)row * stride + split.feature] <= split_bin
            || (0 != split.miss_left
              && nbins == bins[(size_t)row * stride + split.feature]))
          : (entries[row].inputs[split.feature] <= split.threshold
            || (0 != split.miss_left
              && 0 == LIBXS_NOTNAN(entries[row].inputs[split.feature]))))
        {
          sub[nleft++] = row;
        }
        else part[nright++] = row;
      }
      if (0 < nleft && 0 < nright) {
        memcpy(sub + nleft, part, (size_t)nright * sizeof(int));
      }
      if (NULL == g->index_scratch) LIBXS_PREDICT_FREE(part, part_pool);
      if (0 == nleft || 0 == nright) { nodes[ni].feature = -1; continue; }
      /**
       * A child is created before it is known whether the stack has room to
       * process it. Its read-out must be initialized here: when sp saturates
       * the node is never popped, and eval reads it unconditionally at a leaf.
       * Left uninitialized it takes whatever the scratch allocator returned,
       * which varies with allocation history and thread count - the cause of
       * run-to-run differences in RF results. The parent's own read-out is
       * the correct fallback, being what a leaf at this point would predict.
       */
      for (k = 0; k < 2; ++k) { /* the left child, then the right */
        if (0 == k) nodes[ni].left = nnodes;
        else nodes[ni].right = nnodes;
        nodes[nnodes].feature = -1;
        nodes[nnodes].miss_left = 0;
        nodes[nnodes].left = -1;
        nodes[nnodes].right = -1;
        nodes[nnodes].label = best_label;
        nodes[nnodes].value = mean;
        /* a node that stays a leaf is never given one, and it is written out */
        nodes[nnodes].threshold = 0;
        nodes[nnodes].leafp = nodes[ni].leafp;
        if (sp < 64) {
          stack[sp].si = (0 == k) ? si : (si + nleft);
          stack[sp].nc = (0 == k) ? nleft : nright;
          stack[sp].depth = depth + 1; stack[sp].node = nnodes;
          ++sp;
        }
        ++nnodes;
      }
    }
  }
  /* what is left pending is the frontier: nodes that exist and are not grown */
  if (NULL != fr_count) *fr_count = sp;
  return nnodes;
}


/** Orders the units of a frontier by their rows, largest first. */
LIBXS_API_INLINE int internal_libxs_predict_rf_unit_cmp(
  const void* a, const void* b, void* ctx)
{
  const int na = ((const internal_libxs_predict_rf_unit_t*)a)->nc;
  const int nb = ((const internal_libxs_predict_rf_unit_t*)b)->nc;
  LIBXS_UNUSED(ctx);
  return (na < nb) - (na > nb);
}


/**
 * Whole tree in one task: the unit is the root, covering every row, and nothing is
 * left pending. Kept as its own entry point because that is what most callers want
 * and it is the shape the depth probe needs.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_build_tree(
  const internal_libxs_predict_rf_grow_t* g, int* subset, int nsub,
  internal_libxs_predict_rf_build_node_t* nodes, int max_nodes)
{
  internal_libxs_predict_rf_unit_t root;
  root.si = 0; root.nc = nsub; root.depth = 0; root.node = 0;
  return internal_libxs_predict_rf_build_part(g, subset, &root,
    nodes, max_nodes, 0, NULL, NULL);
}


/**
 * Renumbers a grown tree into the order one task growing it alone would produce.
 * The numbering follows the SHAPE and nothing else - a split takes both children
 * at once, then the right is descended first - and the shape does not depend on
 * who grew which part of it. That is what lets a tree assembled from separately
 * grown subtrees serialize byte for byte like a tree grown in one piece. Nodes the
 * assembly left unreachable are dropped, so it also compacts.
 *
 * `map` is scratch of `nsrc` entries. Returns the count written to `dst`, or zero
 * if the tree is deeper than the traversal holds, which is the bound growth has.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_relabel(
  const internal_libxs_predict_rf_build_node_t* src, int nsrc, int root,
  int* map, internal_libxs_predict_rf_build_node_t* dst)
{
  int stack[64], sp = 0, next = 1, i, result = 0;
  for (i = 0; i < nsrc; ++i) map[i] = -1;
  if (0 < nsrc && 0 <= root && root < nsrc) {
    int ok = 1;
    map[root] = 0;
    stack[sp++] = root;
    while (0 < sp && 0 != ok) {
      const int ni = stack[--sp];
      if (0 <= src[ni].feature && 0 <= src[ni].left && 0 <= src[ni].right) {
        map[src[ni].left] = next++;
        map[src[ni].right] = next++;
        /* both children are taken before either is descended, so the pending
         * count grows by one per split exactly as it does while growing */
        if (62 >= sp) {
          stack[sp++] = src[ni].left;
          stack[sp++] = src[ni].right;
        }
        else ok = 0;
      }
    }
    if (0 != ok) {
      for (i = 0; i < nsrc; ++i) {
        if (0 <= map[i]) {
          dst[map[i]] = src[i];
          if (0 <= src[i].feature && 0 <= src[i].left && 0 <= src[i].right) {
            dst[map[i]].left = map[src[i].left];
            dst[map[i]].right = map[src[i].right];
          }
        }
      }
      result = next;
    }
  }
  return result;
}


/**
 * Grows a whole tree through the frontier decomposition: the top is grown until
 * `frontier` units are pending, each pending unit is grown on its own, and the
 * result is renumbered into the tree a single pass would have built.
 *
 * The units cover DISJOINT ranges of `subset`, which is what will let them go to
 * different tasks. Here they are grown in order, so that the decomposition can be
 * verified against the undecomposed build before any task holds one.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_build_tree_parts(
  const internal_libxs_predict_rf_grow_t* g, int* subset, int nsub,
  internal_libxs_predict_rf_build_node_t* nodes, int max_nodes, int frontier)
{
  internal_libxs_predict_rf_unit_t fr[64];
  int fc = 0, result, i;
  fr[0].si = 0; fr[0].nc = nsub; fr[0].depth = 0; fr[0].node = 0;
  result = internal_libxs_predict_rf_build_part(g, subset, fr,
    nodes, max_nodes, frontier, fr, &fc);
  for (i = 0; i < fc && 0 < result; ++i) {
    const int base = result;
    const int room = max_nodes - base;
    if (2 < room) {
      const int np = internal_libxs_predict_rf_build_part(g, subset,
        fr + i, nodes + base, room, 0, NULL, NULL);
      int j;
      /* the unit grew into its own range and numbered from zero within it */
      for (j = 0; j < np; ++j) {
        if (0 <= nodes[base + j].left) nodes[base + j].left += base;
        if (0 <= nodes[base + j].right) nodes[base + j].right += base;
      }
      /* the unit's node already exists in the top, so its grown form replaces it
       * and the copy at `base` is left for the renumbering to drop */
      nodes[fr[i].node] = nodes[base];
      result = base + np;
    }
    else result = 0;
  }
  if (0 < fc && 0 < result) {
    int map_pool = 0, dst_pool = 0;
    int* map = (int*)LIBXS_PREDICT_MALLOC(
      (size_t)result * sizeof(int), map_pool);
    internal_libxs_predict_rf_build_node_t* dst =
      (internal_libxs_predict_rf_build_node_t*)LIBXS_PREDICT_MALLOC(
        (size_t)result * sizeof(internal_libxs_predict_rf_build_node_t),
        dst_pool);
    if (NULL != map && NULL != dst) {
      const int n = internal_libxs_predict_rf_relabel(nodes, result, 0, map, dst);
      if (0 < n) {
        memcpy(nodes, dst,
          (size_t)n * sizeof(internal_libxs_predict_rf_build_node_t));
        result = n;
      }
      else result = 0;
    }
    else result = 0;
    if (NULL != dst) LIBXS_PREDICT_FREE(dst, dst_pool);
    if (NULL != map) LIBXS_PREDICT_FREE(map, map_pool);
  }
  return result;
}


/** The forest's seed: LIBXS_PREDICT_RF_SEED in the environment, else compiled. */
LIBXS_API_INLINE size_t internal_libxs_predict_rf_seed(void)
{
  const char* const env = getenv("LIBXS_PREDICT_RF_SEED");
  return (NULL != env && '\0' != *env) ? (size_t)strtoul(env, NULL, 10)
    : (size_t)LIBXS_PREDICT_RF_SEED;
}


/** Calibration fold of one row, or -1 where the row fits corrections. */
LIBXS_API_INLINE int internal_libxs_predict_rf_calib_fold(
  int row, int p, size_t hold_inv, size_t seed)
{
  int result = -1;
  if (0 < hold_inv && 0 <= row && row < p) {
    const size_t h = LIBXS_UNSHUFFLE_INDEX((size_t)row, (size_t)p,
      hold_inv, seed);
    if (h < (size_t)(p / LIBXS_PREDICT_RF_HOLD) && 0 != (h & 1)) {
      result = (int)((h / 2) % LIBXS_PREDICT_RF_CALIB_FOLDS);
    }
  }
  return result;
}


/** The row a tree's i-th bootstrap draw lands on. */
LIBXS_API_INLINE int internal_libxs_predict_rf_draw(size_t i, size_t boot_n,
  size_t coprime, size_t seed, int p)
{
  return (int)(LIBXS_SHUFFLE_INDEX(i, boot_n, coprime, seed) % (size_t)p);
}


/** Draws per bootstrap: units of weight (rf->unit_end), or one per row. */
LIBXS_API_INLINE int internal_libxs_predict_rf_nunits(
  const internal_libxs_predict_rf_t* rf, int p)
{
  return (NULL != rf->unit_end) ? rf->nunits : p;
}


/** The row a tree's i-th draw lands on: the row holding that unit of weight. */
LIBXS_API_INLINE int internal_libxs_predict_rf_boot_draw(
  const internal_libxs_predict_rf_t* rf, size_t i, size_t boot_n,
  size_t coprime, size_t tree, int p)
{
  int result = internal_libxs_predict_rf_draw(i, boot_n, coprime, tree * 7 + 13
      + (rf->seed - LIBXS_PREDICT_RF_SEED) * INTERNAL_LIBXS_PREDICT_RF_BOOTMIX,
    internal_libxs_predict_rf_nunits(rf, p));
  if (NULL != rf->unit_end) {
    const int unit = result;
    int lo = 0, hi = p - 1;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (rf->unit_end[mid] > unit) hi = mid;
      else lo = mid + 1;
    }
    result = lo;
  }
  return result;
}


/**
 * The row of a tree's i-th draw, moved past the rows of the tree's calibration
 * fold (rf->calib_fold), or -1 where that fold holds every row.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_boot_row(
  const internal_libxs_predict_rf_t* rf, size_t i, size_t boot_n,
  size_t coprime, int tree, int p)
{
  int result = internal_libxs_predict_rf_boot_draw(rf, i, boot_n, coprime,
    (size_t)tree, p);
  if (NULL != rf->calib_fold) {
    const int fold = tree % LIBXS_PREDICT_RF_CALIB_FOLDS;
    int probed = 0;
    while (probed < p && 1 + fold == rf->calib_fold[result]) {
      result = (result + 1 < p) ? (result + 1) : 0;
      ++probed;
    }
    if (p <= probed) result = -1;
  }
  return result;
}


/**
 * Marks oob (p bytes) with the rows a tree's bootstrap left out. The bootstrap
 * is regenerated rather than stored: it is a pure function of the tree index,
 * and holding p indices per tree to avoid recomputing them would cost more
 * than the forest. An input is in bag or out as a whole (rep, may be NULL).
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_oob(
  const internal_libxs_predict_rf_t* rf, unsigned char* oob, const int* rep,
  int tree, size_t boot_n, size_t coprime, int nb, int p)
{
  int i;
  memset(oob, 1, (size_t)p);
  for (i = 0; i < nb; ++i) {
    const int row = internal_libxs_predict_rf_boot_row(rf, (size_t)i, boot_n,
      coprime, tree, p);
    if (0 <= row) oob[(NULL != rep) ? rep[row] : row] = 0;
  }
}


/**
 * Puts a bootstrap in row order, counting into `count` (p entries). The draw
 * decides which rows a tree sees and how often; the order decides nothing a split
 * counts, and the partition is stable, so every node's rows become a rising run of
 * the corpus and the gathers read the bins and inputs front to back. A regression
 * tree adds its sums in another order and agrees to rounding.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_boot_sort(int* bootstrap, int n,
  int p, int* count)
{
  int i, row, k = 0;
  memset(count, 0, (size_t)p * sizeof(int));
  for (i = 0; i < n; ++i) ++count[bootstrap[i]];
  for (row = 0; row < p; ++row) {
    for (i = count[row]; 0 < i; --i) bootstrap[k++] = row;
  }
}


/**
 * Error of a small forest grown to max_depth over the first ntrain entries,
 * measured on the rest: the misclassification rate of a folded output, the mean
 * absolute error of a real-valued one. The two are never compared against each
 * other, only across the candidates of one output: its depths, or a quantity's
 * split kind (random, see internal_libxs_predict_rf_split_random). Depth is
 * scored rather than derived because the derived 2*log2(p) is a function of the
 * corpus size alone: it says 20 for a corpus of 1339 whether that corpus has three
 * features or three hundred, and a tree that deep on three features is fitting
 * the sample.
 */
LIBXS_API_INLINE double internal_libxs_predict_rf_score(libxs_barrier_t* barrier,
  libxs_predict_t* model, int p, int m,
  int output_idx, int label_off, int max_depth, int min_leaf, int ntrain,
  int regress, int nclass, int random, int tid, int ntasks)
{
  const internal_libxs_predict_entry_t* const entries = model->entries;
  const int* const input_rep = model->input_rep;
  const size_t seed = internal_libxs_predict_rf_seed() - LIBXS_PREDICT_RF_SEED;
  const int nt = LIBXS_PREDICT_RF_PROBE;
  /* the probe holds every one of its trees at once, so it is bounded by the
   * same budget divided among them rather than by one of its own */
  const int max_nodes = LIBXS_MIN(ntrain / min_leaf * 2 + 1,
    LIBXS_MAX(LIBXS_PREDICT_RF_MAXNODES / LIBXS_PREDICT_RF_PROBE, 1));
  const size_t nodes_size = (size_t)nt * (size_t)max_nodes
    * sizeof(internal_libxs_predict_rf_build_node_t);
  int block_pool = 0, part_pool = 0, boot_pool = 0;
  int values_pool = 0, index_pool = 0, ok = 0;
  /* the trees and the tree sizes in one block, and a partial per task */
  char* block = NULL;
  double* part = NULL;
  double result = 1.0;
  if (0 == tid) {
    block = (char*)LIBXS_PREDICT_MALLOC(nodes_size + (size_t)nt * sizeof(int),
      block_pool);
    part = (double*)LIBXS_PREDICT_MALLOC((size_t)ntasks * 2 * sizeof(double),
      part_pool);
    ok = (NULL != block && NULL != part) ? 1 : 0;
    if (1 < ntasks) {
      model->sync_rf = block;
      model->sync_partial = part;
    }
  }
  if (1 < ntasks) {
    ok = libxs_barrier_bcast(barrier, tid, 0, ok);
    block = (char*)model->sync_rf;
    part = model->sync_partial;
  }
  if (0 != ok) {
    internal_libxs_predict_rf_build_node_t* const nodes =
      (internal_libxs_predict_rf_build_node_t*)block;
    int* const nn = (int*)(block + nodes_size);
    int* bootstrap = (int*)LIBXS_PREDICT_MALLOC((size_t)ntrain * sizeof(int),
      boot_pool);
    double* values_scratch = (double*)LIBXS_PREDICT_MALLOC(
      ((size_t)ntrain * 3 + (size_t)m * 5) * sizeof(double), values_pool);
    int* index_scratch = (int*)LIBXS_PREDICT_MALLOC(
      (size_t)ntrain * sizeof(int), index_pool);
    const size_t boot_n = (size_t)ntrain * 2 + 1;
    const size_t boot_coprime = libxs_coprime2(boot_n);
    int t, i, wrong = 0, scored = 0;
    double err = 0;
    /* the trees are dealt across the tasks; a tree depends on its index alone */
    for (t = tid; t < nt; t += ntasks) {
      nn[t] = 0;
      if (NULL == bootstrap || NULL == values_scratch || NULL == index_scratch) {
        continue;
      }
      for (i = 0; i < ntrain; ++i) {
        bootstrap[i] = internal_libxs_predict_rf_draw((size_t)i, boot_n,
          boot_coprime, (size_t)t * 7 + 13
            + seed * INTERNAL_LIBXS_PREDICT_RF_BOOTMIX, ntrain);
      }
      /* the probe splits exactly: it runs before the bins are filled, and it
       * ranks depths against each other rather than reporting an error */
      { internal_libxs_predict_rf_grow_t g;
        g.entries = entries; g.bins = NULL; g.bin_edge = NULL; g.nbins = 0;
        g.bin_stride = 0; g.label_at = -1; g.rank = NULL;
        if (NULL != model->rf && NULL != model->rf->rank) {
          const internal_libxs_predict_rf_t* const rf = model->rf;
          g.rank = rf->rank; g.nrank = rf->nrank; g.rank_row = rf->rank_row;
          g.has_missing = model->has_missing; g.rank_val = rf->rank_val;
          g.rank_out = rf->rank_out + (size_t)output_idx * model->nentries;
          g.nrows = model->nentries;
        }
        g.values_scratch = values_scratch; g.index_scratch = index_scratch;
        g.nfeat = m; g.random = (0 != regress) ? random : 0;
        g.nfeatsub = (0 != g.random) ? m : internal_libxs_predict_rf_nfeatsub(m, regress);
        g.max_depth = max_depth; g.min_leaf = min_leaf; g.leaf_floor = min_leaf;
        g.output_idx = output_idx; g.label_off = label_off; g.tree = t;
        g.seed = seed * INTERNAL_LIBXS_PREDICT_RF_NODEMIX;
        g.regress = regress; g.nclass = nclass;
        nn[t] = internal_libxs_predict_rf_build_tree(&g, bootstrap, ntrain,
          nodes + (size_t)t * max_nodes, max_nodes);
      }
    }
    LIBXS_PREDICT_FREE(index_scratch, index_pool);
    LIBXS_PREDICT_FREE(values_scratch, values_pool);
    LIBXS_PREDICT_FREE(bootstrap, boot_pool);
    libxs_barrier_wait(barrier); /* every tree is grown before any is read */
    /* and the held-out entries are dealt across the tasks */
    for (i = ntrain + tid; i < p; i += ntasks) {
      const double* inputs = entries[i].inputs;
      const int label =
        (LIBXS_ROUNDX(int, entries[i].outputs[output_idx]) + label_off) & 127;
      int votes[128], best_label = 0, best_count = 0, k, nvalid = 0;
      double sum = 0;
      /* an input the fitted part holds is not held out */
      if (NULL != input_rep && input_rep[i] < ntrain) continue;
      memset(votes, 0, sizeof(votes));
      for (t = 0; t < nt; ++t) {
        const internal_libxs_predict_rf_build_node_t* tn =
          nodes + (size_t)t * max_nodes;
        int ni = 0;
        if (0 >= nn[t]) continue;
        while (ni >= 0 && ni < nn[t] && tn[ni].feature >= 0) {
          ni = (inputs[tn[ni].feature] <= tn[ni].threshold
            || (0 != tn[ni].miss_left && 0 == LIBXS_NOTNAN(inputs[tn[ni].feature])))
            ? tn[ni].left : tn[ni].right;
        }
        if (ni >= 0 && ni < nn[t]) {
          if (0 != regress) { sum += tn[ni].value; ++nvalid; }
          else ++votes[tn[ni].label & 127];
        }
      }
      if (0 != regress) {
        if (0 < nvalid) {
          err += LIBXS_FABS(sum / nvalid - entries[i].outputs[output_idx]);
        }
      }
      else {
        for (k = 0; k < 128; ++k) {
          if (votes[k] > best_count) { best_count = votes[k]; best_label = k; }
        }
        if (best_label != label) ++wrong;
      }
      ++scored;
    }
    part[2 * tid + 0] = (0 != regress) ? err : (double)wrong;
    part[2 * tid + 1] = (double)scored;
    libxs_barrier_wait(barrier);
    /* every task sums the partials in task order, and so agrees with the rest */
    { double total = 0, count = 0;
      for (i = 0; i < ntasks; ++i) {
        total += part[2 * i + 0];
        count += part[2 * i + 1];
      }
      if (0 < count) result = total / count;
    }
    libxs_barrier_wait(barrier); /* every task has read the partials */
  }
  if (0 == tid) {
    if (1 < ntasks) {
      model->sync_rf = NULL;
      model->sync_partial = NULL;
    }
    LIBXS_PREDICT_FREE(part, part_pool);
    LIBXS_PREDICT_FREE(block, block_pool);
  }
  return result;
}


/**
 * Places the bin edges at quantiles of each input and allocates the bins the
 * inputs are about to be sorted into, a row of them per entry followed by the
 * entry's labels. The quantiles are taken from a strided
 * sample rather than from the whole corpus: 65536 rows put hundreds in each of
 * 256 bins, which is what a quantile needs, and it keeps the sort off a size that
 * grows. Nothing is binned here - that is one binary search per value and the
 * corpus holds nentries*ninputs of them, so it is a task stage of its own.
 *
 * Declines where no node can reach the width that reads the bins, so a corpus
 * split exactly at every node does not allocate a byte per value to prove it.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_edges(libxs_predict_t* model)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  const int p = model->nentries;
  const int m = model->ninputs;
  if (NULL != rf && LIBXS_PREDICT_RF_BINROWS <= p && 0 < m) {
    /* a corpus with absent inputs gives up one bin to hold them (a byte each) */
    const int nb = LIBXS_PREDICT_RF_NBINS - ((0 != model->has_missing) ? 1 : 0);
    const int stride = m + model->noutputs;
    int bins_pool = 0, edge_pool = 0;
    unsigned char* const bins = (unsigned char*)LIBXS_PREDICT_MALLOC(
      (size_t)p * (size_t)stride, bins_pool);
    double* const edge = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)m * (size_t)(nb + 1) * sizeof(double), edge_pool);
    if (NULL != bins && NULL != edge) {
      const int nsamp = LIBXS_MIN(p, LIBXS_PREDICT_RF_SKETCH);
      const int step = LIBXS_MAX(p / nsamp, 1);
      int spool = 0;
      double* sv = (double*)LIBXS_PREDICT_MALLOC(
        (size_t)nsamp * sizeof(double), spool);
      int i, j, k;
      for (j = 0; j < m && NULL != sv; ++j) {
        double* const ej = edge + (size_t)j * (nb + 1);
        int ns = 0;
        for (i = 0; i < p && ns < nsamp; i += step) {
          const double v = model->entries[i].inputs[j];
          if (0 != LIBXS_NOTNAN(v)) sv[ns++] = v;
        }
        if (0 == ns) { /* an input with no value to sort has one bin */
          for (k = 0; k <= nb; ++k) ej[k] = 0;
          continue;
        }
        libxs_sort(sv, ns, sizeof(*sv), libxs_cmp_f64, NULL);
        for (k = 0; k <= nb; ++k) {
          int at = (int)((size_t)k * ns / nb);
          if (at >= ns) at = ns - 1;
          ej[k] = sv[at];
        }
      }
      if (NULL != sv) { /* nothing was placed if the sample could not be held */
        rf->bins = bins;
        rf->bin_stride = stride;
        rf->bin_edge = edge;
        rf->bins_pool = bins_pool;
        rf->edge_pool = edge_pool;
        rf->nbins = nb;
      }
      LIBXS_PREDICT_FREE(sv, spool);
    }
    if (0 >= rf->nbins) { /* the sorted search needs none of it */
      LIBXS_PREDICT_FREE(bins, bins_pool);
      LIBXS_PREDICT_FREE(edge, edge_pool);
    }
  }
}


/**
 * Sorts every input of every entry into its bin and writes the entry's labels
 * after them. Split across the tasks because it is one search per value, and read
 * by every task afterwards, so it has to be complete before the first tree rather
 * than filled as the trees need it.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_bins_tasks(
  libxs_predict_t* model, int tid, int ntasks)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  if (NULL != rf && NULL != rf->bins && NULL != rf->bin_edge && 0 < rf->nbins) {
    const int m = model->ninputs;
    const int nb = rf->nbins;
    int begin, end, i, j;
    internal_libxs_predict_split(model->nentries, tid, ntasks, &begin, &end);
    for (i = begin; i < end; ++i) {
      const double* const inputs = model->entries[i].inputs;
      unsigned char* const bin = rf->bins + (size_t)i * rf->bin_stride;
      for (j = 0; j < m; ++j) {
        const double* const edge = rf->bin_edge + (size_t)j * (nb + 1);
        const double v = inputs[j];
        int lo = 0, hi = nb - 1;
        /** A value that is not a number is not ordered against the edges. It
         *  takes the bin past the last, which only a corpus with absent inputs
         *  has (see internal_libxs_predict_rf_edges), so a split can score it
         *  on either side. */
        if (0 == LIBXS_NOTNAN(v)) lo = nb;
        else while (lo < hi) { /* first bin whose upper edge holds v */
          const int mid = (lo + hi) / 2;
          if (v <= edge[mid + 1]) hi = mid; else lo = mid + 1;
        }
        bin[j] = (unsigned char)lo;
      }
      /* the label a folded output votes with, as the splits fold it */
      for (j = 0; j < rf->noutputs; ++j) {
        bin[m + j] = (unsigned char)((0 == rf->regress[j]) ? ((LIBXS_ROUNDX(int,
          model->entries[i].outputs[j]) + rf->label_offset[j]) & 127) : 0);
      }
    }
  }
}


/**
 * Releases the bins once the forest is grown: split finding is what read them,
 * and boosting and the calibration descend the raw inputs.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_bins_free(libxs_predict_t* model)
{
  if (NULL != model->rf) {
    internal_libxs_predict_rf_ranks_free(model->rf);
    LIBXS_PREDICT_FREE(model->rf->bins, model->rf->bins_pool);
    LIBXS_PREDICT_FREE(model->rf->bin_edge, model->rf->edge_pool);
    model->rf->bins = NULL;
    model->rf->bin_stride = 0;
    model->rf->bin_edge = NULL;
    model->rf->bins_pool = 0;
    model->rf->edge_pool = 0;
    model->rf->nbins = 0;
  }
}


LIBXS_API_INLINE void internal_libxs_predict_rf_build(libxs_predict_t* model)
{
  const int p = model->nentries;
  const int n = model->noutputs;
  const int ntrees = (0 < model->rf_ntrees)
    ? model->rf_ntrees : LIBXS_PREDICT_RF_NTREES;
  internal_libxs_predict_rf_t* rf =
    (internal_libxs_predict_rf_t*)calloc(1, sizeof(internal_libxs_predict_rf_t));
  if (NULL != rf) {
    rf->trees = (internal_libxs_predict_rf_tree_t*)calloc(
      (size_t)ntrees * (size_t)n, sizeof(internal_libxs_predict_rf_tree_t));
    rf->label_offset = (int*)malloc((size_t)n * sizeof(int));
    rf->regress = (int*)malloc((size_t)n * sizeof(int));
    rf->nclass = (int*)malloc((size_t)n * sizeof(int));
    rf->depth = (int*)malloc((size_t)n * sizeof(int));
    rf->random = (int*)calloc((size_t)n, sizeof(int));
    rf->seed = internal_libxs_predict_rf_seed();
    rf->ntrees = ntrees;
    rf->noutputs = n;
    if (NULL != rf->trees && NULL != rf->label_offset && NULL != rf->depth
      && NULL != rf->regress && NULL != rf->nclass)
    {
      const int derived = (int)(2.0 * log((double)p) / log(2.0));
      const int min_leaf = 5;
      const int ntrain = (int)(p * 0.8 + 0.5);
      int oi, i;
      /**
       * An output is a class only if it is written like one: every value
       * integral, and the whole range representable in the 128 labels the
       * folding leaves. Everything else is a quantity, split on variance and
       * read out as a mean. Both halves of the test matter. Without the
       * first, a magnitude of 4.5 is answered as 5 and the forest cannot beat
       * its own rounding. Without the second, an integral output spanning more
       * than the fold wraps two distant values onto one label and the forest is
       * left predicting a class it invented.
       */
      for (oi = 0; oi < n; ++oi) {
        double vmin = model->entries[0].outputs[oi];
        double vmax = vmin;
        int integral = 1;
        for (i = 0; i < p; ++i) {
          const double v = model->entries[i].outputs[oi];
          if (0 != LIBXS_NOTNAN(v)) {
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
          }
          /** Rounding is only defined over the range of the integer it goes
           *  through; beyond it the value is a quantity in any case. */
          if (0 != integral && (0 == LIBXS_NOTNAN(v)
            || 2147483647.0 < LIBXS_FABS(v)
            || 0.0 != v - (double)LIBXS_ROUNDX(long long, v)))
          {
            integral = 0;
          }
        }
        rf->regress[oi] = (0 == integral || 127.0 < vmax - vmin
          || 0 != model->quantity) ? 1 : 0;
        /** Only a class has an offset, and only a class is in range for it. */
        rf->label_offset[oi] = (0 == rf->regress[oi])
          ? -LIBXS_ROUNDX(int, vmin) : 0;
        rf->nclass[oi] = (0 == rf->regress[oi])
          ? (LIBXS_ROUNDX(int, vmax) - LIBXS_ROUNDX(int, vmin) + 1) : 1;
      }
      internal_libxs_predict_cat_fit(model, rf);
      internal_libxs_predict_cat_swap(model, rf); /* until the forest is set up */
      if (0 < model->rf_depth) {
        for (oi = 0; oi < n; ++oi) rf->depth[oi] = model->rf_depth;
      }
      /**
       * Scoring is opt-in (a negative request), not the default, because it was
       * measured not to pay: on the shipped tuning corpus it moved exact match
       * over sixteen outputs by half a point and made the absolute error of the
       * widest three outputs worse, while costing several times the build.
       * It is kept because it is the only way to find out for a corpus
       * where the derived depth is wrong, and because there was previously no
       * way to ask at all.
       */
      else if (0 == model->rf_depth || ntrain <= min_leaf || ntrain >= p) {
        for (oi = 0; oi < n; ++oi) rf->depth[oi] = derived;
      }
      else for (oi = 0; oi < n; ++oi) {
        /**
         * Scored per output, not once for the model: outputs of one corpus
         * differ in how much structure there is to fit, and the shallow
         * candidates exist because the derived depth is the overfitting end of
         * the range on a small corpus with few features.
         */
        int cand[4];
        double best_err = -1.0;
        int best = derived, ci;
        cand[0] = 3;
        cand[1] = 6;
        cand[2] = derived / 2;
        cand[3] = derived;
        for (ci = 0; ci < 4; ++ci) {
          const int d = (3 > cand[ci]) ? 3 : cand[ci];
          if (0 < ci && d == ((3 > cand[ci-1]) ? 3 : cand[ci-1])) continue;
          { const double err = internal_libxs_predict_rf_score(NULL, model,
              p, model->ninputs, oi, rf->label_offset[oi], d, min_leaf, ntrain,
              rf->regress[oi], rf->nclass[oi], 0, 0, 1);
            if (0 > best_err || err < best_err) { best_err = err; best = d; }
          }
        }
        rf->depth[oi] = best;
      }
      model->rf = rf;
      rf->calib_fold = (unsigned char*)LIBXS_PREDICT_MALLOC(
        (size_t)p, rf->fold_pool);
      if (NULL != rf->calib_fold) {
        const int ncalib = (p / LIBXS_PREDICT_RF_HOLD) / 2;
        const int nsample = LIBXS_MIN(ncalib, LIBXS_PREDICT_RF_CALIB_SAMPLE);
        const int step = LIBXS_MAX(
          (ncalib + nsample - 1) / LIBXS_MAX(nsample, 1), 1);
        const size_t hold_coprime = libxs_coprime2((size_t)p);
        const size_t hold_inv = (1 < p)
          ? libxs_mod_inverse(hold_coprime, (size_t)p) : 0;
        const int* const rep = model->input_rep;
        int ci, row;
        memset(rf->calib_fold, 0, (size_t)p);
        for (ci = 0; ci < ncalib; ci += step) {
          const int h = ci * 2 + 1;
          row = (int)LIBXS_SHUFFLE_INDEX((size_t)h, (size_t)p,
            hold_coprime, rf->seed);
          /* an input's fold is its first entry's, and goes to every entry of it */
          if (NULL == rep || row == rep[row]) {
            rf->calib_fold[row] = (unsigned char)(1
              + internal_libxs_predict_rf_calib_fold(row, p, hold_inv, rf->seed));
          }
        }
        if (NULL != rep) {
          int count[LIBXS_PREDICT_RF_CALIB_FOLDS + 1] = { 0 };
          for (row = 0; row < p; ++row) {
            rf->calib_fold[row] = rf->calib_fold[rep[row]];
            ++count[rf->calib_fold[row]];
          }
          /* a fold holding every row leaves its trees nothing to draw (the
           * bootstraps skip the fold's rows), so such a fold is dropped */
          for (ci = 1; ci <= LIBXS_PREDICT_RF_CALIB_FOLDS; ++ci) {
            if (p <= count[ci]) {
              for (row = 0; row < p; ++row) {
                if (ci == rf->calib_fold[row]) rf->calib_fold[row] = 0;
              }
            }
          }
        }
      }
      /* a bootstrap draws by weight where entries carry one, rounded to units */
      rf->unit_end = NULL;
      rf->nunits = p;
      if (0 != model->has_eweight) {
        rf->unit_end = (int*)malloc((size_t)p * sizeof(int));
        if (NULL != rf->unit_end) {
          double cum = 0;
          int row;
          for (row = 0; row < p; ++row) {
            cum += model->entries[row].weight;
            rf->unit_end[row] = LIBXS_ROUNDX(int, cum);
          }
          rf->nunits = rf->unit_end[p - 1];
          if (1 > rf->nunits) {
            free(rf->unit_end);
            rf->unit_end = NULL;
            rf->nunits = p;
          }
        }
      }
      /* last, and after the depth probe rather than before it: the probe splits
       * exactly, and the bins are read by the trees the tasks grow */
      internal_libxs_predict_rf_edges(model);
      internal_libxs_predict_cat_swap(model, rf);
    }
    else internal_libxs_predict_rf_free(rf);
  }
}


/**
 * A quantity's split kind is scored: a random point fits a smooth response
 * better and the best cut a response that steps. On thirteen regression
 * tables the random point won nine (airfoil noise 2.18 to 1.73, concrete
 * 6.12 to 5.34), and on two of the four it lost it lost 4%, which the
 * score avoids. LIBXS_PREDICT_RF_RANDOM=0 or 1 settles it without a score.
 *
 * Every task of the team enters once the builder has set the forest up, and
 * each probe's trees and held-out entries are dealt across the tasks: the
 * builder scoring both kinds alone left the team waiting on it.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_random_trial(libxs_barrier_t* barrier,
  libxs_predict_t* model, int tid, int ntasks)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  const char* const xenv = getenv("LIBXS_PREDICT_RF_RANDOM");
  const int p = model->nentries;
  const int min_leaf = 5;
  const int ntrain = (int)(p * 0.8 + 0.5);
  int oi;
  for (oi = 0; NULL != rf->random && oi < rf->noutputs; ++oi) {
    if (0 == rf->regress[oi]) continue;
    if (NULL != xenv) {
      if (0 == tid) rf->random[oi] = (0 != atoi(xenv)) ? 1 : 0;
    }
    else if (min_leaf < ntrain && ntrain < p) {
      const double eb = internal_libxs_predict_rf_score(barrier, model, p,
        model->ninputs, oi, 0, rf->depth[oi], min_leaf, ntrain, 1, 1, 0,
        tid, ntasks);
      const double er = internal_libxs_predict_rf_score(barrier, model, p,
        model->ninputs, oi, 0, rf->depth[oi], min_leaf, ntrain, 1, 1, 1,
        tid, ntasks);
      if (0 == tid) rf->random[oi] = (er < eb) ? 1 : 0;
    }
  }
}


LIBXS_API_INLINE int internal_libxs_predict_rf_pack_part(
  const internal_libxs_predict_rf_build_node_t src[], int nsrc, int si,
  internal_libxs_predict_rf_node_t dst[], int* next)
{
  int result = EXIT_FAILURE;
  if (0 <= si && si < nsrc && *next < nsrc) {
    const internal_libxs_predict_rf_build_node_t* const sn = src + si;
    const int di = (*next)++;
    internal_libxs_predict_rf_node_t* const dn = dst + di;
    if (UINT16_MAX <= sn->feature) result = EXIT_FAILURE;
    else {
      dn->feature = (0 <= sn->feature) ? (uint16_t)sn->feature : UINT16_MAX;
      dn->miss = (uint8_t)((0 <= sn->feature && 0 != sn->miss_left) ? 1 : 0);
      dn->value = (0 <= sn->feature) ? sn->threshold : sn->value;
      dn->label = (uint8_t)sn->label;
      if (0 > sn->feature) {
        dn->data.leafp = sn->leafp;
        result = EXIT_SUCCESS;
      }
      else if (0 <= sn->left && sn->left < nsrc
        && 0 <= sn->right && sn->right < nsrc)
      {
        dn->data.right = 0;
        result = internal_libxs_predict_rf_pack_part(
          src, nsrc, sn->left, dst, next);
        if (EXIT_SUCCESS == result) {
          dn->data.right = *next - di;
          result = internal_libxs_predict_rf_pack_part(
            src, nsrc, sn->right, dst, next);
        }
      }
    }
  }
  return result;
}


/**
 * Memory for a packed tree. A descent is a chain of loads through every level,
 * and a large tree in small pages adds a page walk to most of them, so on Linux
 * a tree of at least one huge page is aligned to one and asks for them. The
 * kernel may decline; either way the memory is released by free.
 */
LIBXS_API_INLINE void* internal_libxs_predict_rf_nodes_malloc(size_t size)
{
  void* result = NULL;
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(_POSIX_C_SOURCE) \
  && (200112L <= _POSIX_C_SOURCE)
  const size_t huge = (size_t)2 << 20;
  if (huge <= size && 0 != posix_memalign(&result, huge, size)) result = NULL;
  if (NULL != result) madvise(result, size, MADV_HUGEPAGE);
#endif
  if (NULL == result) result = malloc(size);
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_rf_pack_tree(
  const internal_libxs_predict_rf_build_node_t src[], int nsrc,
  internal_libxs_predict_rf_node_t** packed)
{
  int result = 0;
  *packed = NULL;
  if (0 < nsrc) {
    internal_libxs_predict_rf_node_t* const dst =
      (internal_libxs_predict_rf_node_t*)internal_libxs_predict_rf_nodes_malloc(
        (size_t)nsrc * sizeof(internal_libxs_predict_rf_node_t));
    if (NULL != dst) {
      int next = 0;
      if (EXIT_SUCCESS == internal_libxs_predict_rf_pack_part(
        src, nsrc, 0, dst, &next))
      {
        *packed = dst;
        result = next;
      }
      else free(dst);
    }
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_rf_team_prepare(
  libxs_predict_t* model, int ntasks)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  int result = EXIT_SUCCESS;
  if (NULL != rf) {
    const int total_trees = rf->ntrees * rf->noutputs;
    const int nteams = LIBXS_MIN(total_trees, LIBXS_PREDICT_RF_BUILD_TEAMS);
    if (ntasks > nteams && 0 < nteams
      && INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX * nteams >= ntasks)
    {
      int team;
      rf->build_team = (internal_libxs_predict_rf_team_t*)calloc(
        (size_t)nteams, sizeof(internal_libxs_predict_rf_team_t));
      if (NULL != rf->build_team) {
        rf->build_nteams = nteams;
        for (team = 0; team < nteams; ++team) {
          int begin, end;
          internal_libxs_predict_split(ntasks, team, nteams, &begin, &end);
          libxs_barrier_init(&rf->build_team[team].barrier, end - begin);
        }
      }
      else result = EXIT_FAILURE;
    }
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_predict_rf_team_release(
  libxs_predict_t* model)
{
  if (NULL != model->rf) {
    free(model->rf->build_team);
    model->rf->build_team = NULL;
    model->rf->build_nteams = 0;
  }
}


/** What a tree of `output` grows with, over the bins where the model has them. */
LIBXS_API_INLINE void internal_libxs_predict_rf_grow_init(
  internal_libxs_predict_rf_grow_t* g, const libxs_predict_t* model,
  int output, int leaf_floor, double* values_scratch, int* index_scratch)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  const int m = model->ninputs;
  g->entries = model->entries;
  g->bins = rf->bins; g->bin_edge = rf->bin_edge; g->nbins = rf->nbins;
  g->bin_stride = rf->bin_stride;
  g->rank_row = rf->rank_row; g->has_missing = model->has_missing;
  g->rank = rf->rank; g->nrank = rf->nrank; g->rank_val = rf->rank_val;
  g->rank_out = (NULL != rf->rank_out)
    ? (rf->rank_out + (size_t)output * model->nentries) : NULL;
  g->nrows = model->nentries;
  g->label_at = (NULL != rf->bins && 0 == rf->regress[output])
    ? (m + output) : -1;
  g->values_scratch = values_scratch; g->index_scratch = index_scratch;
  g->nfeat = m;
  g->random = (NULL != rf->random && 0 != rf->regress[output]) ? rf->random[output] : 0;
  g->nfeatsub = (0 != g->random) ? m : internal_libxs_predict_rf_nfeatsub(m, rf->regress[output]);
  g->max_depth = rf->depth[output]; g->min_leaf = LIBXS_PREDICT_RF_MINLEAF;
  g->leaf_floor = leaf_floor; g->output_idx = output;
  g->label_off = rf->label_offset[output]; g->regress = rf->regress[output];
  g->tree = 0;
  g->seed = (rf->seed - LIBXS_PREDICT_RF_SEED) * INTERNAL_LIBXS_PREDICT_RF_NODEMIX;
  g->nclass = rf->nclass[output];
}


LIBXS_API_INLINE size_t internal_libxs_predict_rf_values_count(
  const internal_libxs_predict_rf_t* rf, int output, int nfeat, int nrows)
{
  size_t result = (NULL != rf->bins)
    ? LIBXS_PREDICT_RF_BINMIN : (size_t)nrows;
  if (NULL != rf->rank) result = result * 3 + (size_t)nfeat * 5;
  if (NULL != rf->bins) {
    const int ncls = (0 != rf->regress[output]) ? 1
      : ((0 < rf->nclass[output] && 128 >= rf->nclass[output])
        ? rf->nclass[output] : 128);
    const int width = (0 != rf->regress[output]) ? 3 : ncls;
    int nfused;
    const size_t per = internal_libxs_predict_rf_hist(rf->nbins, width,
      internal_libxs_predict_rf_nfeatsub(nfeat, rf->regress[output]), &nfused);
    result = LIBXS_MAX(result, nfused * per);
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_rf_build_tasks_independent(
  libxs_predict_t* model, int tid, int ntasks)
{
  const internal_libxs_predict_rf_t* rf = model->rf;
  int result = EXIT_FAILURE;
  if (NULL != rf) {
    const int p = model->nentries;
    const int m = model->ninputs;
    const int n = rf->noutputs;
    const int ntrees = rf->ntrees;
    const int total_trees = ntrees * n;
    const int min_leaf = LIBXS_PREDICT_RF_MINLEAF;
    /* the draws a tree sees, which are the rows unless entries carry weights */
    const int nb = internal_libxs_predict_rf_nunits(rf, p);
    /* a node's rows, or the inputs a split draws */
    const int nscratch = LIBXS_MAX(LIBXS_MAX(nb, p), m);
    /**
     * Two floors, because they answer different questions. min_leaf is the
     * parent too small to be worth splitting. leaf_floor is what the node
     * budget requires of a child, and only where the budget binds: constraining
     * a child where it does not costs a small corpus accuracy, and leaving it
     * unconstrained where it does costs a large one much more.
     */
    const int leaf_floor = (LIBXS_PREDICT_RF_MAXNODES < nb * 2 / min_leaf)
      ? LIBXS_MAX(1, (nb * 2 + LIBXS_PREDICT_RF_MAXNODES - 2)
        / (LIBXS_PREDICT_RF_MAXNODES - 1)) : 1;
    const int max_nodes = LIBXS_MIN(nb / leaf_floor * 2 + 1,
      LIBXS_PREDICT_RF_MAXNODES);
    const size_t boot_n = (size_t)nb * 2 + 1;
    const size_t boot_coprime = libxs_coprime2(boot_n);
    size_t values_count = (NULL != rf->bins)
      ? LIBXS_PREDICT_RF_BINMIN : (size_t)nscratch;
    int begin, end, bootstrap_pool = 0, values_pool = 0, index_pool = 0;
    int* bootstrap = NULL;
    double* values_scratch = NULL;
    int* index_scratch = NULL;
    int output;
    for (output = 0; output < n; ++output) { /* the widest output's need */
      values_count = LIBXS_MAX(values_count,
        internal_libxs_predict_rf_values_count(rf, output, m, nscratch));
    }
    internal_libxs_predict_split(total_trees, tid, ntasks, &begin, &end);
    result = EXIT_SUCCESS;
    if (begin < end) {
      bootstrap = (int*)LIBXS_PREDICT_MALLOC(
        (size_t)nb * sizeof(int), bootstrap_pool);
      values_scratch = (double*)LIBXS_PREDICT_MALLOC(
        values_count * sizeof(double), values_pool);
      index_scratch = (int*)LIBXS_PREDICT_MALLOC(
        (size_t)nscratch * sizeof(int), index_pool);
      if (NULL == bootstrap || NULL == values_scratch
        || NULL == index_scratch)
      {
        result = EXIT_FAILURE;
      }
    }
    if (NULL != bootstrap && NULL != values_scratch && NULL != index_scratch) {
      int ti;
      for (ti = begin; ti < end && EXIT_SUCCESS == result; ++ti) {
        const int oi = ti / ntrees;
        const int max_depth = rf->depth[oi];
        int nodes_pool = 0;
        internal_libxs_predict_rf_build_node_t* nodes;
        int i, nn;
        if (NULL != rf->trees[ti].nodes) continue;
        nodes = (internal_libxs_predict_rf_build_node_t*)LIBXS_PREDICT_MALLOC(
            (size_t)max_nodes
              * sizeof(internal_libxs_predict_rf_build_node_t), nodes_pool);
        for (i = 0; i < nb; ++i) {
          bootstrap[i] = internal_libxs_predict_rf_boot_row(rf, (size_t)i,
            boot_n, boot_coprime, ti, p);
          if (0 > bootstrap[i]) { /* nothing left to draw */
            bootstrap[i] = 0;
            result = EXIT_FAILURE;
          }
        }
        internal_libxs_predict_rf_boot_sort(bootstrap, nb, p, index_scratch);
        if (NULL != nodes) {
          internal_libxs_predict_rf_grow_t g;
          internal_libxs_predict_rf_grow_init(&g, model, oi, leaf_floor,
            values_scratch, index_scratch);
          g.tree = ti;
          /* the decomposition must answer as the single pass does, so it is
           * selectable and off by default until a task actually holds a unit */
          { const char* fenv = getenv("LIBXS_PREDICT_RF_FRONTIER");
            const int fr = (NULL != fenv) ? atoi(fenv) : 0;
            nn = (0 < fr && 63 > max_depth)
              ? internal_libxs_predict_rf_build_tree_parts(&g, bootstrap, nb,
                  nodes, max_nodes, LIBXS_MIN(fr, 64))
              : internal_libxs_predict_rf_build_tree(&g, bootstrap, nb,
                  nodes, max_nodes);
          }
          rf->trees[ti].nnodes = internal_libxs_predict_rf_pack_tree(
            nodes, nn, &rf->trees[ti].nodes);
          if (0 >= rf->trees[ti].nnodes) result = EXIT_FAILURE;
          LIBXS_PREDICT_FREE(nodes, nodes_pool);
        }
        else result = EXIT_FAILURE;
      }
    }
    LIBXS_PREDICT_FREE(index_scratch, index_pool);
    LIBXS_PREDICT_FREE(values_scratch, values_pool);
    LIBXS_PREDICT_FREE(bootstrap, bootstrap_pool);
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_rf_build_tree_team(
  libxs_predict_t* model, int tree, int rank, int team_size,
  internal_libxs_predict_rf_team_t* ctx)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  const int p = model->nentries;
  const int m = model->ninputs;
  const int min_leaf = LIBXS_PREDICT_RF_MINLEAF;
  /* the draws a tree sees, which are the rows unless entries carry weights */
  const int nb = internal_libxs_predict_rf_nunits(rf, p);
  const int nscratch = LIBXS_MAX(LIBXS_MAX(nb, p), m);
  const int leaf_floor = (LIBXS_PREDICT_RF_MAXNODES < nb * 2 / min_leaf)
    ? LIBXS_MAX(1, (nb * 2 + LIBXS_PREDICT_RF_MAXNODES - 2)
      / (LIBXS_PREDICT_RF_MAXNODES - 1)) : 1;
  const int max_nodes = LIBXS_MIN(nb / leaf_floor * 2 + 1,
    LIBXS_PREDICT_RF_MAXNODES);
  const size_t boot_n = (size_t)nb * 2 + 1;
  const size_t boot_coprime = libxs_coprime2(boot_n);
  const int output = tree / rf->ntrees;
  int result;
  /* the units this rank grew, freed here once the tree is assembled */
  internal_libxs_predict_rf_build_node_t* mine[INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX];
  int mine_pool[INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX], nmine = 0;
  double* values_scratch = NULL;
  int* index_scratch = NULL;
  /* this rank's scratch, then the team's, which rank zero owns */
  int values_pool = 0, index_pool = 0;
  int boot_pool = 0, tvalues_pool = 0, tindex_pool = 0, nodes_pool = 0;
  if (0 == rank) {
    const size_t values_count = internal_libxs_predict_rf_values_count(
      rf, output, m, nscratch);
    int i;
    ctx->failed = 0;
    ctx->top_n = 0;
    ctx->nfrontier = 0;
    for (i = 0; i < INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX; ++i) {
      ctx->part[i] = NULL;
      ctx->part_n[i] = 0;
    }
    ctx->bootstrap = (int*)LIBXS_PREDICT_MALLOC(
      (size_t)nb * sizeof(int), boot_pool);
    ctx->values_scratch = (double*)LIBXS_PREDICT_MALLOC(
      values_count * sizeof(double), tvalues_pool);
    ctx->index_scratch = (int*)LIBXS_PREDICT_MALLOC(
      (size_t)nscratch * sizeof(int), tindex_pool);
    ctx->nodes = (internal_libxs_predict_rf_build_node_t*)LIBXS_PREDICT_MALLOC(
      (size_t)(max_nodes + INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX)
        * sizeof(internal_libxs_predict_rf_build_node_t), nodes_pool);
    if (NULL == ctx->bootstrap || NULL == ctx->values_scratch
      || NULL == ctx->index_scratch || NULL == ctx->nodes)
    {
      LIBXS_ATOMIC_STORE(&ctx->failed, 1, LIBXS_ATOMIC_SEQ_CST);
    }
  }
  libxs_barrier_wait(&ctx->barrier);
  if (0 == LIBXS_ATOMIC_LOAD(&ctx->failed, LIBXS_ATOMIC_SEQ_CST)) {
    int begin, end, i;
    internal_libxs_predict_split(nb, rank, team_size, &begin, &end);
    for (i = begin; i < end; ++i) {
      ctx->bootstrap[i] = internal_libxs_predict_rf_boot_row(rf, (size_t)i,
        boot_n, boot_coprime, tree, p);
      if (0 > ctx->bootstrap[i]) { /* nothing left to draw */
        ctx->bootstrap[i] = 0;
        LIBXS_ATOMIC_STORE(&ctx->failed, 1, LIBXS_ATOMIC_SEQ_CST);
      }
    }
  }
  libxs_barrier_wait(&ctx->barrier);
  if (0 == rank
    && 0 == LIBXS_ATOMIC_LOAD(&ctx->failed, LIBXS_ATOMIC_SEQ_CST))
  {
    internal_libxs_predict_rf_grow_t g;
    internal_libxs_predict_rf_boot_sort(ctx->bootstrap, nb, p,
      ctx->index_scratch);
    internal_libxs_predict_rf_grow_init(&g, model, output, leaf_floor,
      ctx->values_scratch, ctx->index_scratch);
    g.tree = tree;
    ctx->fr[0].si = 0; ctx->fr[0].nc = nb; ctx->fr[0].depth = 0;
    ctx->top_n = internal_libxs_predict_rf_build_part(&g, ctx->bootstrap,
      ctx->fr, ctx->nodes, max_nodes, LIBXS_MIN(team_size
        * LIBXS_PREDICT_RF_BUILD_UNITS, INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX),
      ctx->fr, &ctx->nfrontier);
    if (0 >= ctx->top_n || max_nodes < ctx->top_n
      || INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX < ctx->nfrontier)
    {
      LIBXS_ATOMIC_STORE(&ctx->failed, 1, LIBXS_ATOMIC_SEQ_CST);
    }
    else {
      /* taken largest first, the last units to go are the small ones */
      libxs_sort(ctx->fr, ctx->nfrontier, sizeof(*ctx->fr),
        internal_libxs_predict_rf_unit_cmp, NULL);
    }
    LIBXS_ATOMIC_STORE(&ctx->next, 0, LIBXS_ATOMIC_SEQ_CST);
  }
  libxs_barrier_wait(&ctx->barrier);
  if (0 < ctx->nfrontier
    && 0 == LIBXS_ATOMIC_LOAD(&ctx->failed, LIBXS_ATOMIC_SEQ_CST))
  {
    /* the first unit is the largest, so its scratch serves any unit taken */
    const int ncmax = ctx->fr[0].nc;
    int u = LIBXS_ATOMIC_FETCH_ADD(&ctx->next, 1, LIBXS_ATOMIC_SEQ_CST);
    internal_libxs_predict_rf_grow_t g;
    if (u < ctx->nfrontier) {
      values_scratch = (double*)LIBXS_PREDICT_MALLOC(
        internal_libxs_predict_rf_values_count(rf, output, m, ncmax)
          * sizeof(double), values_pool);
      index_scratch = (int*)LIBXS_PREDICT_MALLOC(
        (size_t)LIBXS_MAX(ncmax, m) * sizeof(int), index_pool);
      if (NULL == values_scratch || NULL == index_scratch) {
        LIBXS_ATOMIC_STORE(&ctx->failed, 1, LIBXS_ATOMIC_SEQ_CST);
      }
    }
    internal_libxs_predict_rf_grow_init(&g, model, output, leaf_floor,
      values_scratch, index_scratch);
    g.tree = tree;
    while (u < ctx->nfrontier
      && 0 == LIBXS_ATOMIC_LOAD(&ctx->failed, LIBXS_ATOMIC_SEQ_CST))
    {
      const int nc = ctx->fr[u].nc;
      const int part_cap = LIBXS_MIN(
        LIBXS_MAX(nc / leaf_floor * 2 + 1, 3), max_nodes);
      mine[nmine] = (internal_libxs_predict_rf_build_node_t*)
        LIBXS_PREDICT_MALLOC((size_t)part_cap
          * sizeof(internal_libxs_predict_rf_build_node_t), mine_pool[nmine]);
      if (NULL != mine[nmine]) {
        ctx->part[u] = mine[nmine];
        ctx->part_n[u] = internal_libxs_predict_rf_build_part(&g,
          ctx->bootstrap, ctx->fr + u, mine[nmine], part_cap, 0, NULL, NULL);
        if (0 >= ctx->part_n[u]) {
          LIBXS_ATOMIC_STORE(&ctx->failed, 1, LIBXS_ATOMIC_SEQ_CST);
        }
        ++nmine;
      }
      else LIBXS_ATOMIC_STORE(&ctx->failed, 1, LIBXS_ATOMIC_SEQ_CST);
      u = LIBXS_ATOMIC_FETCH_ADD(&ctx->next, 1, LIBXS_ATOMIC_SEQ_CST);
    }
  }
  libxs_barrier_wait(&ctx->barrier);
  if (0 == rank
    && 0 == LIBXS_ATOMIC_LOAD(&ctx->failed, LIBXS_ATOMIC_SEQ_CST))
  {
    int assembled = ctx->top_n;
    int frontier;
    for (frontier = 0; frontier < ctx->nfrontier; ++frontier) {
      const int base = assembled;
      const int np = ctx->part_n[frontier];
      int j;
      if (max_nodes + INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX < assembled + np) {
        LIBXS_ATOMIC_STORE(&ctx->failed, 1, LIBXS_ATOMIC_SEQ_CST);
        break;
      }
      memcpy(ctx->nodes + base, ctx->part[frontier],
        (size_t)np * sizeof(internal_libxs_predict_rf_build_node_t));
      for (j = 0; j < np; ++j) {
        if (0 <= ctx->nodes[base + j].left) {
          ctx->nodes[base + j].left += base;
        }
        if (0 <= ctx->nodes[base + j].right) {
          ctx->nodes[base + j].right += base;
        }
      }
      ctx->nodes[ctx->fr[frontier].node] = ctx->nodes[base];
      assembled += np;
    }
    if (0 == LIBXS_ATOMIC_LOAD(&ctx->failed, LIBXS_ATOMIC_SEQ_CST)) {
      rf->trees[tree].nnodes = internal_libxs_predict_rf_pack_tree(
        ctx->nodes, assembled, &rf->trees[tree].nodes);
      if (0 >= rf->trees[tree].nnodes) {
        LIBXS_ATOMIC_STORE(&ctx->failed, 1, LIBXS_ATOMIC_SEQ_CST);
      }
    }
  }
  libxs_barrier_wait(&ctx->barrier);
  result = (0 == LIBXS_ATOMIC_LOAD(&ctx->failed, LIBXS_ATOMIC_SEQ_CST))
    ? EXIT_SUCCESS : EXIT_FAILURE;
  for (; 0 < nmine; --nmine) {
    LIBXS_PREDICT_FREE(mine[nmine - 1], mine_pool[nmine - 1]);
  }
  LIBXS_PREDICT_FREE(index_scratch, index_pool);
  LIBXS_PREDICT_FREE(values_scratch, values_pool);
  if (0 == rank) {
    LIBXS_PREDICT_FREE(ctx->nodes, nodes_pool);
    LIBXS_PREDICT_FREE(ctx->index_scratch, tindex_pool);
    LIBXS_PREDICT_FREE(ctx->values_scratch, tvalues_pool);
    LIBXS_PREDICT_FREE(ctx->bootstrap, boot_pool);
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_rf_build_tasks_team(
  libxs_predict_t* model, int tid, int ntasks)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  /* read once and checked here, so no team context handed out can be NULL */
  internal_libxs_predict_rf_team_t* const teams = rf->build_team;
  const int total_trees = rf->ntrees * rf->noutputs;
  int team = 0, task_begin = 0, task_end = 0;
  int rank, team_size, tree, result = EXIT_SUCCESS;
  while (team < rf->build_nteams) {
    internal_libxs_predict_split(ntasks, team, rf->build_nteams,
      &task_begin, &task_end);
    if (task_begin <= tid && tid < task_end) break;
    ++team;
  }
  if (NULL == teams || rf->build_nteams <= team) result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    rank = tid - task_begin;
    team_size = task_end - task_begin;
    for (tree = team; tree < total_trees && EXIT_SUCCESS == result;
      tree += rf->build_nteams)
    {
      result = internal_libxs_predict_rf_build_tree_team(model, tree,
        rank, team_size, teams + team);
    }
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_rf_build_tasks(
  libxs_predict_t* model, int tid, int ntasks)
{
  int result;
  if (NULL != model->rf && NULL != model->rf->build_team
    && 0 < model->rf->build_nteams)
  {
    result = internal_libxs_predict_rf_build_tasks_team(model, tid, ntasks);
  }
  else {
    result = internal_libxs_predict_rf_build_tasks_independent(
      model, tid, ntasks);
  }
  return result;
}


/**
 * Index of the leaf the inputs descend to, or negative if the tree is empty
 * or a relative jump leaves the packed preorder array.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_leafof(
  const internal_libxs_predict_rf_tree_t* tree, const double* inputs)
{
  int result = 0;
  if (NULL == tree->nodes || 0 == tree->nnodes) {
    result = -1;
  }
  else {
    while (0 <= result && result < tree->nnodes
      && UINT16_MAX != tree->nodes[result].feature)
    {
      const internal_libxs_predict_rf_node_t* nd = &tree->nodes[result];
      result += INTERNAL_LIBXS_PREDICT_RF_LEFT(nd, inputs) ? 1 : nd->data.right;
    }
    if (result >= tree->nnodes) result = -1;
  }
  return result;
}


/**
 * Leaves of nt trees (at most LIBXS_PREDICT_RF_LOCKSTEP), descended together.
 * On entry leaf holds zero for a tree to read and -1 for one to skip, and on
 * return the node reached, or -1 where there is none.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_leaves(
  const internal_libxs_predict_rf_tree_t* trees, int nt, const double* inputs,
  int* leaf)
{
  int active = 1, v;
  for (v = 0; v < nt; ++v) {
    if (NULL == trees[v].nodes || 0 >= trees[v].nnodes) leaf[v] = -1;
  }
  while (0 != active) {
    active = 0;
    for (v = 0; v < nt; ++v) {
      const int at = leaf[v];
      if (0 <= at && at < trees[v].nnodes && UINT16_MAX != trees[v].nodes[at].feature) {
        const internal_libxs_predict_rf_node_t* const nd = &trees[v].nodes[at];
        leaf[v] = at + (INTERNAL_LIBXS_PREDICT_RF_LEFT(nd, inputs) ? 1 : nd->data.right);
        active = 1;
      }
    }
  }
  for (v = 0; v < nt; ++v) {
    if (leaf[v] >= trees[v].nnodes) leaf[v] = -1;
  }
}


/**
 * Held-back score of the read-out as it currently stands: how many rows it gets
 * wrong, and how far its scores sit from the truth. The count is what the
 * read-out promises, so it decides; the distance breaks its ties, so a stage
 * that sharpens the scores without yet flipping any row still counts as
 * progress. A real-valued output has no rows to get wrong and is judged on the
 * distance alone, which is its absolute error.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_hold_score(
  const internal_libxs_predict_entry_t* entries, int p, int output_idx,
  const unsigned char* hold, const double* pred, int nclass, int label_off,
  int regress, int* miss, double* dist)
{
  int i, n = 0;
  *miss = 0;
  *dist = 0;
  for (i = 0; i < p; ++i) {
    if (1 == hold[i]) {
      if (0 != regress) {
        *dist += LIBXS_FABS(entries[i].outputs[output_idx] - pred[i]);
      }
      else {
        const int lab = (LIBXS_ROUNDX(int,
          entries[i].outputs[output_idx]) + label_off) & 127;
        const double* row = pred + (size_t)i * nclass;
        int best = 0, c;
        for (c = 1; c < nclass; ++c) {
          if (row[c] > row[best]) best = c;
        }
        if (best != lab) ++*miss;
        for (c = 0; c < nclass; ++c) {
          const double d = ((c == lab) ? 1.0 : 0.0) - row[c];
          *dist += d * d;
        }
      }
      ++n;
    }
  }
  if (0 < n) *dist /= n;
}


/**
 * Measure what native RF confidence is worth as empirical correctness.
 *
 * The score is read out-of-bag: a row is voted on only by trees whose bootstrap
 * left it out, exactly as the boosting stages are judged. That makes the score
 * a few trees' worth noisier than the one eval computes over the whole forest,
 * so the bins are wide enough to absorb it rather than model the noise.
 *
 * The curve is forced non-decreasing. It is a statement about evidence - more
 * trees agreeing cannot mean a worse answer - and a bin that dips below its
 * predecessor is reading a sampling accident, which is what pooling it away
 * says. Bins nothing landed in inherit the value below them for the same
 * reason: they carry no evidence of their own.
 *
 * The bin a score falls in, as one rule: the curve is filled, read and refitted
 * in separate places and they have to agree on where a value belongs.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_calib_bin(double score, int nbin)
{
  const int bin = (int)(score * nbin);
  return LIBXS_CLMP(bin, 0, nbin - 1);
}


/**
 * Pool adjacent violators: where a bin scores below the one under it, the two
 * are merged and the merged block re-checked against what is under IT, so a dip
 * is averaged away against the evidence that contradicts it. Clamping the dip up
 * to its predecessor instead looks like the same thing and is not - one thinly
 * populated low bin that happens to score well then propagates its value through
 * every bin above, which flattens the curve to a single number and reports one
 * confidence for every query.
 *
 * The result is monotone, which is what makes the mapping safe to apply after
 * the fact: it reorders no query, so a coverage stays the coverage it was.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_isotonic(
  const double hit[], const double cnt[], int nbin, double curve[])
{
  double wsum[LIBXS_PREDICT_RF_CALIB], vsum[LIBXS_PREDICT_RF_CALIB];
  int at[LIBXS_PREDICT_RF_CALIB], nblock = 0, b, k;
  LIBXS_ASSERT(0 < nbin && LIBXS_PREDICT_RF_CALIB >= nbin);
  for (b = 0; b < nbin; ++b) {
    if (0 >= cnt[b]) continue; /* no evidence of its own */
    wsum[nblock] = cnt[b];
    vsum[nblock] = hit[b];
    at[nblock] = b;
    ++nblock;
    while (1 < nblock && vsum[nblock - 1] / wsum[nblock - 1]
      < vsum[nblock - 2] / wsum[nblock - 2])
    {
      wsum[nblock - 2] += wsum[nblock - 1];
      vsum[nblock - 2] += vsum[nblock - 1];
      --nblock;
    }
  }
  { /* every bin takes the block that covers it, and a bin below the first block
     * or above the last takes the nearest one */
    double prev = (0 < nblock) ? (vsum[0] / wsum[0]) : 0.0;
    k = 0;
    for (b = 0; b < nbin; ++b) {
      while (k + 1 < nblock && at[k + 1] <= b) ++k;
      if (0 < nblock && at[k] <= b) prev = vsum[k] / wsum[k];
      curve[b] = prev;
    }
  }
}


/**
 * Fits the additive read-out over the partitions the forest already grew.
 *
 * The two read-outs combine rather than compete: eval answers with the bagged
 * read-out plus the sum of the corrections, so the stages correct a
 * variance-reduced base instead of rebuilding it. Nothing here grows a tree,
 * and eval pays one array lookup per descent it was making anyway.
 *
 * Real-valued and folded outputs are the same procedure at two widths. A
 * real-valued output carries one score, the leaf mean, and its correction is
 * the mean residual. A folded one carries a score per class, the share of the
 * trees voting for it, and its correction is the mean residual of each class
 * indicator. Setting nclass to one for the former makes the second case the
 * general one and the first its degenerate width, so there is a single fit, a
 * single stopping rule, and a single stored correction.
 *
 * One choice carries the honesty of the whole fit: what the residual is taken
 * against. It has to be the out-of-bag forest read-out, averaging each row
 * over only the trees whose bootstrap left that row out. The tempting
 * alternative is the full forest read-out, on the grounds that it is exactly
 * what eval starts from and the corrections ought to be fitted against the base
 * they will be added to. That is wrong, and measurably so: on a training row
 * the forest is nearly unbiased because most of its trees memorized that row,
 * so the leaf means come out as noise rather than as bias, and summing a
 * hundred stages of noise is a random walk that degrades the read-out in
 * proportion to the learning rate. The out-of-bag read-out is a few trees'
 * worth noisier than the one eval uses but carries the same bias, and bias is
 * the only thing the stages can correct.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_boost(libxs_predict_t* model)
{
  internal_libxs_predict_rf_t* rf = model->rf;
  if (NULL != rf && 0 < model->nentries && NULL != rf->regress
    && NULL != rf->nclass)
  {
    const internal_libxs_predict_entry_t* entries = model->entries;
    const int p = model->nentries;
    const int ntrees = rf->ntrees;
    const char* renv = getenv("LIBXS_PREDICT_RF_RATE");
    const double configured_rate = (NULL != renv)
      ? atof(renv) : LIBXS_PREDICT_RF_RATE;
    int maxn = 0, ncmax = 1, enabled = (NULL != renv) ? 1 : 0, ti;
    for (ti = 0; ti < ntrees * rf->noutputs; ++ti) {
      if (maxn < rf->trees[ti].nnodes) maxn = rf->trees[ti].nnodes;
    }
    for (ti = 0; ti < rf->noutputs; ++ti) {
      if (ncmax < rf->nclass[ti]) ncmax = rf->nclass[ti];
      if (0 != rf->regress[ti]) enabled = 1;
    }
    if (0 < maxn && 0 < configured_rate && 0 != enabled) {
      int pred_pool = 0, sum_pool = 0, cnt_pool = 0;
      int oob_pool = 0, cover_pool = 0, hold_pool = 0;
      double* pred = (double*)LIBXS_PREDICT_MALLOC(
        (size_t)p * ncmax * sizeof(double), pred_pool);
      double* sum = (double*)LIBXS_PREDICT_MALLOC(
        (size_t)maxn * ncmax * sizeof(double), sum_pool);
      int* cnt = (int*)LIBXS_PREDICT_MALLOC(
        (size_t)maxn * ncmax * sizeof(int), cnt_pool);
      unsigned char* oob = (unsigned char*)LIBXS_PREDICT_MALLOC(
        (size_t)p, oob_pool);
      int* cover = (int*)LIBXS_PREDICT_MALLOC(
        (size_t)p * sizeof(int), cover_pool);
      unsigned char* hold = (unsigned char*)LIBXS_PREDICT_MALLOC(
        (size_t)p, hold_pool);
      if (NULL != pred && NULL != sum && NULL != cnt && NULL != oob
        && NULL != cover && NULL != hold)
      {
        const int nb = internal_libxs_predict_rf_nunits(rf, p);
        const size_t boot_n = (size_t)nb * 2 + 1;
        const size_t boot_coprime = libxs_coprime2(boot_n);
        /* an input is held out or in bag as a whole: its first entry decides */
        const int* const rep = model->input_rep;
        const size_t hold_coprime = libxs_coprime2((size_t)p);
        int oi, h;
        /** Spread over the corpus by the shuffle rather than taken as a block,
         *  except for a series, which holds back its latest rows as the mode
         *  trial does. Even positions select corrections; odd positions
         *  calibrate later. Neither role fits a correction, while both still
         *  train RF trees. */
        memset(hold, 0, (size_t)p);
        if (0 < model->nts && 0 < model->nseries) {
          const int nh = p / LIBXS_PREDICT_RF_HOLD;
          for (h = 0; h < nh; ++h) hold[p - nh + h] = (unsigned char)(1 + (h & 1));
        }
        else for (h = 0; h < p / LIBXS_PREDICT_RF_HOLD; ++h) {
          hold[(int)LIBXS_SHUFFLE_INDEX((size_t)h, (size_t)p, hold_coprime,
            rf->seed)] = (unsigned char)(1 + (h & 1));
        }
        if (NULL != rep) {
          for (h = 0; h < p; ++h) hold[h] = hold[rep[h]];
        }
        for (oi = 0; oi < rf->noutputs; ++oi) {
          const int tbase = oi * ntrees;
          const int nc = rf->nclass[oi];
          const int reg = rf->regress[oi];
          const int loff = rf->label_offset[oi];
          const double rate = (NULL != renv || 0 != reg)
            ? configured_rate : 0;
          int stale = 0, miss0 = 0, miss1 = 0, t, i, k, c;
          double dist0 = 0, dist1 = 0;
          if (1 > nc || 0 >= rate) continue;
          memset(pred, 0, (size_t)p * nc * sizeof(double));
          for (i = 0; i < p; ++i) cover[i] = 0;
          for (t = 0; t < ntrees; ++t) {
            const internal_libxs_predict_rf_tree_t* tr = &rf->trees[tbase + t];
            if (NULL == tr->nodes || 0 == tr->nnodes) continue;
            internal_libxs_predict_rf_oob(rf, oob, rep, tbase + t, boot_n,
              boot_coprime, nb, p);
            for (i = 0; i < p; ++i) {
              if (0 != oob[(NULL != rep) ? rep[i] : i]) {
                const int li = internal_libxs_predict_rf_leafof(tr,
                  entries[i].inputs);
                if (0 <= li) {
                  if (0 != reg) pred[i] += tr->nodes[li].value;
                  else {
                    const int lc = tr->nodes[li].label & 127;
                    if (lc < nc) pred[(size_t)i * nc + lc] += 1.0;
                  }
                  ++cover[i];
                }
              }
            }
          }
          for (i = 0; i < p; ++i) {
            if (0 < cover[i]) {
              for (c = 0; c < nc; ++c) pred[(size_t)i * nc + c] /= cover[i];
            }
          }
          for (t = 0; t < ntrees; ++t) {
            internal_libxs_predict_rf_tree_t* tr = &rf->trees[tbase + t];
            if (NULL == tr->nodes || 0 == tr->nnodes) continue;
            internal_libxs_predict_rf_oob(rf, oob, rep, tbase + t, boot_n,
              boot_coprime, nb, p);
            /**
             * Judged on the held-back rows alone. Judging on this tree's
             * out-of-bag rows instead looks natural and is worthless: those
             * rows were fitted by every earlier stage that had them out of
             * bag, roughly a third of them, so the score falls whether or not
             * the stages generalize and the rule never fires.
             */
            internal_libxs_predict_rf_hold_score(entries, p, oi, hold, pred,
              nc, loff, reg, &miss0, &dist0);
            memset(sum, 0, (size_t)tr->nnodes * nc * sizeof(double));
            memset(cnt, 0, (size_t)tr->nnodes * nc * sizeof(int));
            for (i = 0; i < p; ++i) {
              if (0 != oob[(NULL != rep) ? rep[i] : i] && 0 == hold[i]) {
                const int li = internal_libxs_predict_rf_leafof(tr,
                  entries[i].inputs);
                if (0 <= li) {
                  if (0 != reg) {
                    sum[li] += entries[i].outputs[oi] - pred[i];
                    ++cnt[li];
                  }
                  else {
                    const int lab = (LIBXS_ROUNDX(int,
                      entries[i].outputs[oi]) + loff) & 127;
                    for (c = 0; c < nc; ++c) {
                      sum[(size_t)li * nc + c] += ((c == lab) ? 1.0 : 0.0)
                        - pred[(size_t)i * nc + c];
                      ++cnt[(size_t)li * nc + c];
                    }
                  }
                }
              }
            }
            tr->incr = (double*)calloc((size_t)tr->nnodes * nc, sizeof(double));
            if (NULL == tr->incr) break;
            for (k = 0; k < tr->nnodes * nc; ++k) {
              if (0 < cnt[k]) tr->incr[k] = rate * sum[k] / cnt[k];
            }
            /** Carried into the score for every row, not only the ones that
             *  fitted it: the next stage sees what this one actually left. */
            for (i = 0; i < p; ++i) {
              const int li = internal_libxs_predict_rf_leafof(tr,
                entries[i].inputs);
              if (0 <= li) {
                for (c = 0; c < nc; ++c) {
                  pred[(size_t)i * nc + c] += tr->incr[(size_t)li * nc + c];
                }
              }
            }
            internal_libxs_predict_rf_hold_score(entries, p, oi, hold, pred,
              nc, loff, reg, &miss1, &dist1);
            /**
             * A stage is fitted before it is judged, and discarded unless it
             * improved the held-back rows. Deciding in advance cannot work -
             * whether a correction generalizes is not knowable until it has
             * been made - and letting an unhelpful stage stand while waiting
             * for a later one to redeem it is how the read-out came to degrade
             * in proportion to the learning rate. Discarding instead makes the
             * combined read-out no worse than the bagged one it corrects.
             */
            if (miss1 < miss0 || (miss1 == miss0 && dist1 < dist0)) {
              stale = 0;
            }
            else {
              for (i = 0; i < p; ++i) {
                const int li = internal_libxs_predict_rf_leafof(tr,
                  entries[i].inputs);
                if (0 <= li) {
                  for (c = 0; c < nc; ++c) {
                    pred[(size_t)i * nc + c] -= tr->incr[(size_t)li * nc + c];
                  }
                }
              }
              free(tr->incr);
              tr->incr = NULL;
              if (LIBXS_PREDICT_RF_PATIENCE <= ++stale) break;
            }
          }
        }
      }
      LIBXS_PREDICT_FREE(hold, hold_pool);
      LIBXS_PREDICT_FREE(cover, cover_pool);
      LIBXS_PREDICT_FREE(oob, oob_pool);
      LIBXS_PREDICT_FREE(cnt, cnt_pool);
      LIBXS_PREDICT_FREE(sum, sum_pool);
      LIBXS_PREDICT_FREE(pred, pred_pool);
    }
  }
}


/**
 * Forest read-out for one output: the mean of the leaves reached for a
 * real-valued output, the majority of the labels reached for a folded one.
 * Both descend the same trees, so the read-out is a choice of what to
 * accumulate rather than a second traversal, and the boosted correction rides
 * along on the same descent again.
 */
LIBXS_API_INLINE double internal_libxs_predict_rf_eval_output_impl(
  const internal_libxs_predict_rf_t* rf, int output_idx,
  const double* inputs, double* confidence, double* variance,
  int calib_fold, int* evidence)
{
  const int regress = (NULL != rf->regress) ? rf->regress[output_idx] : 0;
  const int nc = (NULL != rf->nclass) ? rf->nclass[output_idx] : 1;
  const int base = output_idx * rf->ntrees;
  int votes[128], leaf[LIBXS_PREDICT_RF_LOCKSTEP];
  double bscore[128], lscore[128];
  int best_label = 0, best_count = 0, nvalid = 0, t, k;
  double sum = 0, sqr = 0, boost = 0, result, scale = 1.0;
  if (0 == regress) {
    memset(votes, 0, sizeof(votes));
    memset(bscore, 0, sizeof(bscore));
    memset(lscore, 0, sizeof(lscore));
  }
  for (t = 0; t < rf->ntrees; ++t) {
    const internal_libxs_predict_rf_tree_t* tree = &rf->trees[base + t];
    const int u = t % LIBXS_PREDICT_RF_LOCKSTEP;
    int ni;
    /* the leaves of the next group of trees, found together and read in order */
    if (0 == u) {
      const int nt = LIBXS_MIN(LIBXS_PREDICT_RF_LOCKSTEP, rf->ntrees - t);
      int v;
      for (v = 0; v < nt; ++v) {
        leaf[v] = (0 > calib_fold || calib_fold == ((base + t + v)
          % LIBXS_PREDICT_RF_CALIB_FOLDS)) ? 0 : -1;
      }
      internal_libxs_predict_rf_leaves(tree, nt, inputs, leaf);
    }
    if (0 <= calib_fold
      && calib_fold != ((base + t) % LIBXS_PREDICT_RF_CALIB_FOLDS))
    {
      continue;
    }
    ni = leaf[u];
    if (0 <= ni) {
      if (0 != regress) {
        const double v = tree->nodes[ni].value;
        sum += v;
        sqr += v * v;
        ++nvalid;
        if (NULL != tree->incr) boost += tree->incr[ni];
      }
      else {
        const int lab = tree->nodes[ni].label & 127;
        ++votes[lab];
        lscore[lab] += tree->nodes[ni].data.leafp;
        ++nvalid;
        if (NULL != tree->incr) {
          for (k = 0; k < nc && k < 128; ++k) {
            bscore[k] += tree->incr[(size_t)ni * nc + k];
          }
        }
      }
    }
  }
  if (0 <= calib_fold && 0 < nvalid) scale = (double)rf->ntrees / nvalid;
  if (0 != regress) {
    const double mean = (0 < nvalid) ? (sum / nvalid) : 0.0;
    result = mean + scale * boost;
    if (NULL != variance) {
      /**
       * The spread of the trees about their own mean, not about the boosted
       * result: the correction is one deterministic quantity added to every
       * tree alike, so it shifts the read-out without telling us anything
       * about how much the trees disagreed. Clamped because the closed form
       * can fall below zero by rounding when they agree closely.
       */
      const double v = (0 < nvalid) ? (sqr / nvalid - mean * mean) : 0.0;
      *variance = (0 < v) ? v : 0.0;
    }
    /**
     * The spread across trees is reported as variance and not folded into the
     * confidence: a dispersion-derived confidence was measured to be worse than
     * a pinned one, and callers gate on the variance instead.
     */
    if (NULL != confidence) *confidence = 1.0;
  }
  else {
    /**
     * The class score is the share of the trees that voted for it plus the
     * corrections the stages fitted. With no stages the corrections are zero
     * and the shares rank exactly as the raw counts do, so the answer is the
     * majority vote unchanged.
     */
    double best_score = 0;
    for (k = 0; k < 128; ++k) {
      const double s = ((0 < nvalid) ? ((double)votes[k] / nvalid) : 0.0)
        + scale * ((k < nc) ? bscore[k] : 0.0);
      if (0 == k || s > best_score) {
        best_score = s;
        best_label = k;
      }
    }
    best_count = votes[best_label];
    if (NULL != confidence) {
      /**
       * What the trees that voted for the answer were worth, rather than how
       * many of them there were. The count alone cannot separate the queries
       * every tree agrees on - a third of a corpus arrives there and is handed
       * one number - and those are exactly the queries a high gate keeps. The
       * per-leaf estimate does separate them, because it reads how many rows
       * stood behind each of those agreeing leaves.
       *
       * Bounded above by the share, since no leaf is worth more than one vote,
       * and it falls back TO the share where the estimates are absent (a model
       * saved before they were recorded), so an older model keeps answering as
       * it did.
       *
       * A RANKING still, on its own scale: libxs_predict_recalibrate_prob
       * is what makes it a rate. The decision above is untouched - it is the
       * same majority vote - so this changes what is reported and not what is
       * answered.
       */
      const double share = (0 < nvalid)
        ? (double)best_count / nvalid : 0.0;
      const double soft = (0 < nvalid)
        ? (lscore[best_label] / nvalid) : 0.0;
      *confidence = (0 < soft) ? soft : share;
    }
    if (NULL != variance) *variance = 0;
    result = (double)(best_label - rf->label_offset[output_idx]);
  }
  if (NULL != evidence) *evidence = nvalid;
  return result;
}


/**
 * Class distribution of a folded output, indexed by label (dist has 128 slots).
 * Each tree adds what its leaf was worth - the smoothed majority share it holds
 * (leafp) - to the class it voted for, the stages' corrections are added as in
 * the read-out, and one pseudo-vote spread over the classes keeps every class
 * above zero. Weighting by the leaf rather than counting votes is what lets a
 * vote cast by a pure, well-populated leaf outweigh one cast by a mixed leaf,
 * the same reading the confidence takes; the pseudo-vote is what keeps a class
 * no tree chose from a zero that log-loss punishes without bound.
 * With calib_fold non-negative, only that fold's trees are read, and stand for
 * the whole forest as in the read-out; power is applied before normalizing.
 * Returns the number of trees reached.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_dist_impl(
  const internal_libxs_predict_rf_t* rf, int output_idx, const double* inputs,
  double dist[128], int calib_fold, double power)
{
  const int nc = LIBXS_CLMP((NULL != rf->nclass) ? rf->nclass[output_idx] : 1, 1, 128);
  const int base = output_idx * rf->ntrees;
  double bscore[128], scale = 1.0;
  int leaf[LIBXS_PREDICT_RF_LOCKSTEP], nvalid = 0, t, k;
  memset(bscore, 0, sizeof(bscore));
  memset(dist, 0, 128 * sizeof(double));
  for (t = 0; t < rf->ntrees; ++t) {
    const internal_libxs_predict_rf_tree_t* const tree = &rf->trees[base + t];
    const int u = t % LIBXS_PREDICT_RF_LOCKSTEP;
    int ni;
    if (0 == u) {
      const int nt = LIBXS_MIN(LIBXS_PREDICT_RF_LOCKSTEP, rf->ntrees - t);
      for (k = 0; k < nt; ++k) {
        leaf[k] = (0 > calib_fold || calib_fold == ((base + t + k)
          % LIBXS_PREDICT_RF_CALIB_FOLDS)) ? 0 : -1;
      }
      internal_libxs_predict_rf_leaves(tree, nt, inputs, leaf);
    }
    ni = leaf[u];
    if (0 <= ni) {
      const double lp = tree->nodes[ni].data.leafp;
      dist[tree->nodes[ni].label & 127] += (0 < lp) ? lp : 1.0;
      if (NULL != tree->incr) {
        for (k = 0; k < nc; ++k) bscore[k] += tree->incr[(size_t)ni * nc + k];
      }
      ++nvalid;
    }
  }
  if (0 <= calib_fold && 0 < nvalid) scale = (double)rf->ntrees / nvalid;
  { double total = 0;
    for (k = 0; k < 128; ++k) {
      double d = (k < nc) ? ((scale * dist[k] + 1.0 / nc)
        / (scale * nvalid + 1.0) + scale * bscore[k]) : 0.0;
      if (0 < d) {
        if (1.0 != power) d = pow(d, power);
      }
      else d = 0;
      dist[k] = d;
      total += dist[k];
    }
    for (k = 0; k < 128; ++k) {
      dist[k] = (0 < total) ? (dist[k] / total) : ((k < nc) ? (1.0 / nc) : 0.0);
    }
  }
  return nvalid;
}


/** Weighted log-loss of the distributions in lnd (m rows of nc) raised to a power. */
LIBXS_API_INLINE double internal_libxs_predict_rf_power_loss(const double* lnd,
  const int* label, const double* weight, int m, int nc, double power, double* gain)
{
  double result = 0, sw = 0, s1 = 0, s2 = 0;
  int i, k;
  for (i = 0; i < m; ++i) {
    const double* const li = lnd + (size_t)i * nc;
    double sp = 0, loss;
    for (k = 0; k < nc; ++k) sp += exp(power * li[k]);
    loss = log(sp) - power * li[label[i]];
    result += weight[i] * loss;
    if (NULL != gain) { /* at a power of one a row sums to one, and its loss is -li[label] */
      const double g = -li[label[i]] - loss;
      sw += weight[i]; s1 += weight[i] * g; s2 += weight[i] * g * g;
    }
  }
  if (NULL != gain) { /* the mean gain in standard errors */
    const double mean = (0 < sw) ? (s1 / sw) : 0.0;
    const double var = (0 < sw) ? LIBXS_MAX(s2 / sw - mean * mean, 0.0) : 0.0;
    *gain = (0 < var) ? (mean / sqrt(var / m)) : 0.0;
  }
  return result;
}


/**
 * The power that makes a folded output's class distribution least surprising on
 * the calibration rows, each read from the trees whose bootstrap left it out.
 * Trees that agree are not right as often as their agreement says on some data,
 * and more often on other data; one number per output corrects that, and is
 * kept only where it beats a power of one by LIBXS_PREDICT_RF_POWER_Z standard
 * errors. The loss is convex in the power, so a golden section finds it. It
 * has a minimum only where some calibration row's label is not its most likely
 * class: where every label is, the loss falls toward zero as the power grows,
 * and the rows can neither size the power nor show what it costs the rows they
 * lack. On a small table with a rare class that ran the power into its bound.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_power_fit(libxs_predict_t* model)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  const int p = model->nentries, n = rf->noutputs;
  int oi, row, m = 0, lnd_pool = 0, label_pool = 0, weight_pool = 0;
  double *lnd = NULL, *weight = NULL;
  int* label = NULL;
  for (row = 0; row < p; ++row) m += (0 < rf->calib_fold[row]) ? 1 : 0;
  if (0 < m && NULL == rf->power) rf->power = (double*)malloc((size_t)n * sizeof(double));
  if (NULL != rf->power) {
    lnd = (double*)LIBXS_PREDICT_MALLOC((size_t)m * 128 * sizeof(double), lnd_pool);
    label = (int*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(int), label_pool);
    weight = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), weight_pool);
    for (oi = 0; oi < n; ++oi) rf->power[oi] = 1.0;
  }
  for (oi = 0; NULL != lnd && NULL != label && NULL != weight && oi < n; ++oi) {
    const int nc = rf->nclass[oi];
    if (0 == rf->regress[oi] && 1 < nc && 128 >= nc) {
      double dist[128];
      int mm = 0, nmiss = 0, k;
      for (row = 0; row < p; ++row) {
        const int fold = (int)rf->calib_fold[row] - 1;
        const int lab = LIBXS_ROUNDX(int, model->entries[row].outputs[oi])
          + rf->label_offset[oi];
        if (0 <= fold && 0 <= lab && lab < nc
          && LIBXS_MAX(rf->ntrees / 10, 3) <= internal_libxs_predict_rf_dist_impl(
            rf, oi, model->entries[row].inputs, dist, fold, 1.0))
        {
          int missed = 0;
          for (k = 0; k < nc; ++k) {
            lnd[(size_t)mm * nc + k] = log(LIBXS_MAX(dist[k], 1E-300));
            if (k != lab && dist[lab] <= dist[k]) missed = 1;
          }
          nmiss += missed;
          label[mm] = lab;
          weight[mm] = model->entries[row].weight;
          ++mm;
        }
      }
      if (5 * nc <= mm && 0 < nmiss) {
        const double phi = 0.6180339887498949;
        double lo = 0.1, hi = 10.0, gain = 0;
        double a = hi - phi * (hi - lo), b = lo + phi * (hi - lo);
        double fa = internal_libxs_predict_rf_power_loss(lnd, label, weight, mm, nc, a, NULL);
        double fb = internal_libxs_predict_rf_power_loss(lnd, label, weight, mm, nc, b, NULL);
        int it;
        for (it = 0; it < 48; ++it) {
          if (fa < fb) {
            hi = b; b = a; fb = fa; a = hi - phi * (hi - lo);
            fa = internal_libxs_predict_rf_power_loss(lnd, label, weight, mm, nc, a, NULL);
          }
          else {
            lo = a; a = b; fa = fb; b = lo + phi * (hi - lo);
            fb = internal_libxs_predict_rf_power_loss(lnd, label, weight, mm, nc, b, NULL);
          }
        }
        internal_libxs_predict_rf_power_loss(lnd, label, weight, mm, nc,
          0.5 * (lo + hi), &gain);
        if (LIBXS_PREDICT_RF_POWER_Z < gain) rf->power[oi] = 0.5 * (lo + hi);
      }
    }
  }
  LIBXS_PREDICT_FREE(weight, weight_pool);
  LIBXS_PREDICT_FREE(label, label_pool);
  LIBXS_PREDICT_FREE(lnd, lnd_pool);
}


LIBXS_API_INLINE int internal_libxs_predict_rf_batchable(
  const internal_libxs_predict_rf_t* rf)
{
  int result = (NULL != rf && NULL != rf->regress) ? 1 : 0;
  int i;
  for (i = 0; 0 != result && i < rf->noutputs; ++i) {
    if (0 != rf->regress[i]) result = 0;
  }
  for (i = 0; 0 != result && i < rf->ntrees * rf->noutputs; ++i) {
    if (NULL == rf->trees[i].nodes || 0 >= rf->trees[i].nnodes
      || NULL != rf->trees[i].incr)
    {
      result = 0;
    }
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_predict_rf_eval_batch_folded(
  const internal_libxs_predict_rf_t* rf, const double inputs[], int ninputs,
  double outputs[], int noutputs, int begin, int end)
{
  int local[LIBXS_PREDICT_RF_PACKET * 128];
  int ncmax = 1, nblock = LIBXS_PREDICT_RF_BLOCK, votes_pool = 0;
  int *votes, first, output;
  for (output = 0; output < noutputs; ++output) {
    const int nc = rf->nclass[output];
    ncmax = LIBXS_MAX(ncmax, (0 < nc && 128 >= nc) ? nc : 128);
  }
  votes = (int*)LIBXS_PREDICT_MALLOC((size_t)nblock * ncmax * sizeof(int),
    votes_pool);
  /* without the block's counts the rows go a packet at a time, as they fit */
  if (NULL == votes) {
    votes = local;
    nblock = LIBXS_PREDICT_RF_PACKET;
  }
  for (first = begin; first < end; first += nblock) {
    const int nrows = LIBXS_MIN(nblock, end - first);
    for (output = 0; output < noutputs; ++output) {
      const int base = output * rf->ntrees;
      const int nc = rf->nclass[output];
      const int ncls = (0 < nc && 128 >= nc) ? nc : 128;
      int tree, row;
      memset(votes, 0, (size_t)nrows * ncls * sizeof(int));
      for (tree = 0; tree < rf->ntrees; ++tree) {
        const internal_libxs_predict_rf_tree_t* const tr =
          rf->trees + base + tree;
        int packet;
        for (packet = 0; packet < nrows; packet += LIBXS_PREDICT_RF_PACKET) {
          const int lanes = LIBXS_MIN(LIBXS_PREDICT_RF_PACKET, nrows - packet);
          const double* const block = inputs
            + (size_t)(first + packet) * ninputs;
          int node[LIBXS_PREDICT_RF_PACKET];
          int active = lanes, lane;
          for (lane = 0; lane < lanes; ++lane) node[lane] = 0;
          while (0 < active) {
            active = 0;
            LIBXS_PRAGMA_SIMD_REDUCTION(+:active)
            for (lane = 0; lane < lanes; ++lane) {
              const int ni = node[lane];
              if (0 <= ni && ni < tr->nnodes
                && UINT16_MAX != tr->nodes[ni].feature)
              {
                const internal_libxs_predict_rf_node_t* const nd =
                  tr->nodes + ni;
                const double* const input = block + (size_t)lane * ninputs;
                node[lane] = ni
                  + (INTERNAL_LIBXS_PREDICT_RF_LEFT(nd, input) ? 1 : nd->data.right);
                ++active;
              }
            }
          }
          for (lane = 0; lane < lanes; ++lane) {
            const int ni = node[lane];
            if (0 <= ni && ni < tr->nnodes) {
              const int label = tr->nodes[ni].label & 127;
              if (label < ncls) ++votes[(size_t)(packet + lane) * ncls + label];
            }
          }
        }
      }
      for (row = 0; row < nrows; ++row) {
        const int* const v = votes + (size_t)row * ncls;
        int best = 0, count = 0, label;
        for (label = 0; label < ncls; ++label) {
          if (count < v[label]) {
            count = v[label];
            best = label;
          }
        }
        outputs[(size_t)(first + row) * noutputs + output] =
          (double)(best - rf->label_offset[output]);
      }
    }
  }
  if (local != votes) LIBXS_PREDICT_FREE(votes, votes_pool);
}

/**
 * Fit P(final hybrid prediction is correct | native RF confidence) from rows
 * excluded from correction fitting and selection. Every such row still trains
 * ordinary RF trees; its score uses only trees whose bootstrap omitted it and
 * rescales their additive sum to the full forest that deployment evaluates.
 */
LIBXS_API_INLINE void internal_libxs_predict_rf_calibrate_oob(
  libxs_predict_t* model)
{
  internal_libxs_predict_rf_t* rf = model->rf;
  const int p = model->nentries;
  const int nhold = p / LIBXS_PREDICT_RF_HOLD;
  const int ncalib = nhold / 2;
  const int nsample = LIBXS_MIN(ncalib, LIBXS_PREDICT_RF_CALIB_SAMPLE);
  if (NULL != rf && NULL != rf->calib_fold
    && 0 < nsample && 0 < rf->ntrees)
  {
    const int nbin = LIBXS_PREDICT_RF_CALIB;
    const int n = rf->noutputs;
    int hit_pool = 0, cnt_pool = 0;
    double* hit = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)n * nbin * sizeof(double), hit_pool);
    double* cnt = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)n * nbin * sizeof(double), cnt_pool);
    /* kept: it becomes the forest's curve */
    double* curve = (double*)malloc((size_t)n * nbin * sizeof(double));
    if (NULL != hit && NULL != cnt && NULL != curve) {
      int row, oi, any = 0;
      memset(hit, 0, (size_t)n * nbin * sizeof(double));
      memset(cnt, 0, (size_t)n * nbin * sizeof(double));
      /**
       * The rows rf_build marked, every entry of a marked input included, each
       * counted by its weight. Without repeated inputs or weights this is the
       * sample rf_build drew, in another order that the counts do not see.
       */
      for (row = 0; row < p; ++row) {
        const int fold = (int)rf->calib_fold[row] - 1;
        const double w = model->entries[row].weight;
        if (0 > fold) continue;
        for (oi = 0; oi < n; ++oi) {
          if (0 == rf->regress[oi] && 1 < rf->nclass[oi]
            && 128 >= rf->nclass[oi])
          {
            double confidence = 0;
            int evidence = 0;
            const double predicted = internal_libxs_predict_rf_eval_output_impl(
              rf, oi, model->entries[row].inputs, &confidence, NULL,
              fold, &evidence);
            if (evidence >= LIBXS_MAX(rf->ntrees / 10, 3)) {
              const int b = internal_libxs_predict_rf_calib_bin(
                confidence, nbin);
              cnt[(size_t)oi * nbin + b] += w;
              if (LIBXS_ROUNDX(int, predicted) == LIBXS_ROUNDX(int,
                model->entries[row].outputs[oi]))
              {
                hit[(size_t)oi * nbin + b] += w;
              }
            }
          }
        }
      }
      for (oi = 0; oi < n; ++oi) {
        double total = 0;
        int b;
        for (b = 0; b < nbin; ++b) total += cnt[(size_t)oi * nbin + b];
        if (5 * nbin <= total) {
          internal_libxs_predict_rf_isotonic(hit + (size_t)oi * nbin,
            cnt + (size_t)oi * nbin, nbin, curve + (size_t)oi * nbin);
          any = 1;
        }
        else for (b = 0; b < nbin; ++b) {
          curve[(size_t)oi * nbin + b] = -1.0;
        }
      }
      if (0 != any) {
        free(rf->calib);
        rf->calib = curve;
        curve = NULL;
      }
    }
    free(curve);
    LIBXS_PREDICT_FREE(cnt, cnt_pool);
    LIBXS_PREDICT_FREE(hit, hit_pool);
  }
  if (NULL != rf && NULL != rf->calib_fold && 0 < nsample && 0 < rf->ntrees) {
    internal_libxs_predict_rf_power_fit(model);
  }
  if (NULL != rf) {
    LIBXS_PREDICT_FREE(rf->calib_fold, rf->fold_pool);
    rf->calib_fold = NULL;
    rf->fold_pool = 0;
  }
}
