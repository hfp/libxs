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
#include <libxs/libxs_perm.h>
#include <libxs/libxs_str.h>
#include <libxs/libxs_malloc.h>
#include <libxs/libxs_gemm.h>
#include <libxs/libxs_hash.h>
#include <libxs/libxs_pack.h>
#include "libxs_main.h"
#include <locale.h>
#if defined(__linux__)
# include <sys/mman.h>
#endif

#if !defined(LIBXS_PREDICT_MAXITER)
#  define LIBXS_PREDICT_MAXITER 100
#endif
#if !defined(LIBXS_PREDICT_MAGIC)
#  define LIBXS_PREDICT_MAGIC 0x58535052U /* "XSPR" */
#endif
#if !defined(LIBXS_PREDICT_MAGIC_HKNN)
#  define LIBXS_PREDICT_MAGIC_HKNN 0x58534B4EU /* "XSKN" */
#endif
/** Bytes a CSV is read in at a time; a longer line grows the buffer. */
#if !defined(LIBXS_PREDICT_CSV_CHUNK)
#  define LIBXS_PREDICT_CSV_CHUNK (4 << 20)
#endif

#define INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX 64

/**
 * Serialization format version. Bumped whenever the on-disk layout changes at
 * a release boundary; libxs_predict_load accepts every released version down to
 * 1 (v1.0.0), so the reader gates each field on the version it appeared in.
 */
#if !defined(LIBXS_PREDICT_VERSION)
#  define LIBXS_PREDICT_VERSION 3
#endif
#if !defined(LIBXS_PREDICT_KNN)
#  define LIBXS_PREDICT_KNN 32
#endif
/* the reach the build weighs against none when the caller asked for nothing */
#if !defined(LIBXS_PREDICT_REACH_DEFAULT)
#  define LIBXS_PREDICT_REACH_DEFAULT 4
#endif
/* Recent values a pyramid window keeps as they are; older ones enter as means over blocks doubling from this length. */
#if !defined(LIBXS_PREDICT_PYRAMID)
#  define LIBXS_PREDICT_PYRAMID 4
#endif
/* Windows a series ensemble takes at most (see libxs_predict_set_series_ensemble). */
#if !defined(LIBXS_PREDICT_ENSMAX)
#  define LIBXS_PREDICT_ENSMAX 16
#endif
/* Weights of the last value against a series forecast that the build tries (see ts_persist_trial). */
#if !defined(LIBXS_PREDICT_PERSISTGRID)
#  define LIBXS_PREDICT_PERSISTGRID 5
#endif
/* Least relative gain on held-back data for which a weight of the last value is taken. */
#if !defined(LIBXS_PREDICT_PERSISTMARGIN)
#  define LIBXS_PREDICT_PERSISTMARGIN 0.01
#endif
/* Shares of the lines in a series forecast that the build tries (see libxs_predict_tsline.h). */
#if !defined(LIBXS_PREDICT_LINEGRID)
#  define LIBXS_PREDICT_LINEGRID 5
#endif
/* Least relative gain the lines need beside an ensemble, whose median betters the single model that is scored. */
#if !defined(LIBXS_PREDICT_LINEMARGIN)
#  define LIBXS_PREDICT_LINEMARGIN 0.05
#endif
/**
 * Steps of a longer forecast that the mode trial and a forest's probes learn and
 * score, spread evenly from the first to the last. A forest grows its trees per
 * step, so its share of a trial grows with them.
 */
#if !defined(LIBXS_PREDICT_TRIALSTEPS)
#  define LIBXS_PREDICT_TRIALSTEPS 12
#endif
/* Blends of a series forecast: per share of the lines the weights of the last value. */
#define INTERNAL_LIBXS_PREDICT_NBLEND (LIBXS_PREDICT_LINEGRID * LIBXS_PREDICT_PERSISTGRID)
/* Trees of a member's forest where the caller asked for no count: the median over members stands in for the rest. */
#if !defined(LIBXS_PREDICT_ENSTREES)
#  define LIBXS_PREDICT_ENSTREES 8
#endif
/* Groups of inputs a focus is chosen among, a mask of them being one byte. */
#define LIBXS_PREDICT_FOCUSGROUPS 8
/* What an input outside an output's focus keeps of its squared difference: a tie-break. */
#if !defined(LIBXS_PREDICT_FOCUSEPS)
#  define LIBXS_PREDICT_FOCUSEPS (1.0 / 256)
#endif
/* Entries the focus trial holds out at most. */
#if !defined(LIBXS_PREDICT_FOCUSMAX)
#  define LIBXS_PREDICT_FOCUSMAX 65536
#endif
/* Work of a focus round beyond which its held-out entries are thinned (see focus_prep). */
#if !defined(LIBXS_PREDICT_FOCUSWORK)
#  define LIBXS_PREDICT_FOCUSWORK 4294967296.0
#endif
/* Inputs beyond which no focus is tried: grouping them is quadratic in their count. */
#if !defined(LIBXS_PREDICT_FOCUSDIMS)
#  define LIBXS_PREDICT_FOCUSDIMS 256
#endif
/* Entries the inputs' correlation is read from when they are grouped. */
#if !defined(LIBXS_PREDICT_FOCUSSAMPLE)
#  define LIBXS_PREDICT_FOCUSSAMPLE 4096
#endif
/**
 * Values an integer output may take and still be discrete: scored by its misses
 * in the trial, and answered by the vote at any count of distinct values. A tuned
 * tile size is one choice among a few dozen and is judged by whether it is the
 * one; its error over its spread hardly separates a mode that places a jump
 * from one that blurs it, and on eight GPU tables the trial kept kNN on five,
 * where a forest matched 7 to 28 points more of these parameters. A count with
 * more values than this stays a regression.
 */
#if !defined(LIBXS_PREDICT_TRIALMAXK)
#  define LIBXS_PREDICT_TRIALMAXK 64
#endif
/* Cluster mode of a discrete output (see internal_libxs_predict_cluster_t). */
#define LIBXS_PREDICT_MODE_DISCRETE 2
/**
 * Fewest neighbours a vote needs to carry information: below this a
 * neighbourhood is unanimous by construction, so its confidence is 1.0
 * whatever it holds. The neighbour-count trial refuses such a count outright
 * (see libxs_predict_select.h); compression uses this as the point at which a
 * cluster stops giving entries up.
 */
#if !defined(LIBXS_PREDICT_KMIN)
#  define LIBXS_PREDICT_KMIN 3
#endif
/* Quantile knots per input axis when the rank coordinate is in use. */
#if !defined(LIBXS_PREDICT_KNOTS)
#  define LIBXS_PREDICT_KNOTS 256
#endif
/* Equal-population bins over an input's rank that the score coordinate places. */
#if !defined(LIBXS_PREDICT_SCOREBINS)
#  define LIBXS_PREDICT_SCOREBINS 16
#endif
/* Non-zero: a score is interpolated between bin centres rather than constant per bin. */
#if !defined(LIBXS_PREDICT_SCORELERP)
#  define LIBXS_PREDICT_SCORELERP 1
#endif
/* Score coordinates one input spans at most (three of six on seven classes). */
#if !defined(LIBXS_PREDICT_SCOREDIMS)
#  define LIBXS_PREDICT_SCOREDIMS 3
#endif
/**
 * Share of an input's signal above chance its coordinates must carry (1: all).
 * A coordinate that is real but weak adds more noise to a distance than it
 * separates: keeping all of them cost accuracy against 0.9 and spent a third
 * more coordinates, while shares from 0.85 to 1 were level within the noise.
 */
#if !defined(LIBXS_PREDICT_SCORESHARE)
#  define LIBXS_PREDICT_SCORESHARE 0.9
#endif
/* Score table entries per input: every coordinate it may span, every bin. */
#define LIBXS_PREDICT_SCORESIZE (LIBXS_PREDICT_SCOREDIMS * LIBXS_PREDICT_SCOREBINS)
/* Inputs below which the coordinate trial leaves the rank alone. */
#if !defined(LIBXS_PREDICT_SCOREMIN)
#  define LIBXS_PREDICT_SCOREMIN 8
#endif
/* Classes a score coordinate is fitted for at most. */
#if !defined(LIBXS_PREDICT_SCOREMAXK)
#  define LIBXS_PREDICT_SCOREMAXK 64
#endif
/* Set in the stored knot count when the score table follows the knots. */
#define LIBXS_PREDICT_SCOREFLAG 0x8000
/* Candidates a decomposition trial holds at most (see libxs_predict_select.h). */
#define LIBXS_PREDICT_NTRIAL 16
/* Outputs a window bank can average without allocating (see libxs_predict_eval). */
#if !defined(LIBXS_PREDICT_HMAX)
#  define LIBXS_PREDICT_HMAX 128
#endif
#if !defined(LIBXS_PREDICT_LSQ_NOISE)
#  define LIBXS_PREDICT_LSQ_NOISE 0.05
#endif
#if !defined(LIBXS_PREDICT_LSQ_MINRATIO)
#  define LIBXS_PREDICT_LSQ_MINRATIO 2
#endif
#if !defined(LIBXS_PREDICT_BLEND_CONF)
#  define LIBXS_PREDICT_BLEND_CONF 0.7
#endif
#if !defined(LIBXS_PREDICT_BLEND_N)
#  define LIBXS_PREDICT_BLEND_N 3
#endif

#define LIBXS_PREDICT_MALLOC(SIZE, POOL) internal_libxs_scratch_malloc(SIZE, &(POOL))
#define LIBXS_PREDICT_FREE(PTR, POOL) internal_libxs_scratch_free(PTR, POOL)

/**
 * Which evidence served an output, as reported by the internal eval. BLEND and
 * RF carry no single source cluster: a scoring rule must either handle them
 * explicitly or abstain rather than fall back to the primary cluster, which
 * would silently score against evidence the prediction did not use.
 */
#define LIBXS_PREDICT_SRC_NONE     (-1)
#define LIBXS_PREDICT_SRC_CLASSIFY 0
#define LIBXS_PREDICT_SRC_INTERP   1
#define LIBXS_PREDICT_SRC_BLEND    2
#define LIBXS_PREDICT_SRC_RF       3

/**
 * Escape-rate experts for the probability escape. The mixing weight that beats
 * the local evidence alone was measured to range 0.10..0.80 across datasets -
 * an order of magnitude, and far above any novelty frequency - so no single
 * default is defensible and no build-time estimate of it succeeded (LOO
 * under-measures novelty 6-40x, coverage bins are flat). A causal fixed-share
 * bank over candidate rates lands within 0.03 bits of the per-dataset oracle
 * rate without being told it, which is why the rate is learned per query from
 * realized log loss rather than configured.
 */
#define LIBXS_PREDICT_NESCAPE 13
#define LIBXS_PREDICT_ESCAPE_ETA 0.5
#define LIBXS_PREDICT_ESCAPE_SHARE 0.01
#define LIBXS_PREDICT_ESCAPE_RELMIN 1e-12
/**
 * Half-width of the window internal_libxs_predict_local_error reads around a
 * position to estimate how much the output varies there. The buffer it fills is
 * 2*R+1 wide, so the two must move together - they were the same constant
 * written twice, which is a way for one to be changed and the other not.
 *
 * The value is not derived from anything: it is neither tied to the neighbor
 * count nor to the cluster size beyond the tiny-cluster clamp. Points adjacent
 * in this order are adjacent in space (the entries are Hilbert-sorted), so a
 * wider window reaches further spatially - but a Hilbert curve leaves a
 * subsquare from time to time, and across such a break adjacency in the order
 * stops implying adjacency in space. A width chosen against that structure
 * would be a change in behaviour and wants its own measurement.
 */
#define LIBXS_PREDICT_LOCAL_RADIUS 4
#define LIBXS_PREDICT_CTX_MAGIC 0x58535043U /* "XSPC" */

/**
 * Bytes taken by N ints inside a carved-up block, padded so that whatever
 * follows is still aligned. An odd noutputs makes an unpadded group of three
 * leave the cursor at four modulo eight, and the pointer or double array behind
 * it is then misaligned: undefined, and silently fine on x86 until it is not.
 * Every int group is sized with this, so appending to the layout stays safe.
 */
#define INTERNAL_LIBXS_PREDICT_NBINT(N) LIBXS_UP2((size_t)(N) * sizeof(int), sizeof(double))
/* what one evaluation writes: six arrays of doubles per output and the flags */
#define INTERNAL_LIBXS_PREDICT_EVALBYTES(N) \
  ((size_t)(N) * 6 * sizeof(double) + INTERNAL_LIBXS_PREDICT_NBINT(N))

/**
 * Where a stored split sends an input: left at or below the threshold, right
 * above it, and an absent value the way the split learned (right unless miss).
 */
#define INTERNAL_LIBXS_PREDICT_RF_LEFT(ND, X) ((X)[(ND)->feature] <= (ND)->value \
  || (0 != (ND)->miss && 0 == LIBXS_NOTNAN((X)[(ND)->feature])))


/** Lines of a file read through one large buffer rather than one call each. */
typedef struct internal_libxs_predict_lines_t {
  FILE* file;
  char* buf;
  size_t cap, len, pos;
  int pool, eof;
} internal_libxs_predict_lines_t;

/** Distinct rows by value (a load's unique, a build's input groups): width doubles each. */
typedef struct internal_libxs_predict_seen_t {
  double* rows;
  unsigned int* hash;
  /* the caller's value per row: the entry it became, or -1 */
  int* tag;
  /* open addressing over row indices, -1 where empty; nslot is a power of two */
  int* slot;
  int width, nrows, cap, nslot;
} internal_libxs_predict_seen_t;

typedef struct internal_libxs_predict_entry_t {
  double* inputs;
  double* outputs;
  /** Relative say this entry has in a vote; 1 unless push_weighted set it. */
  double weight;
} internal_libxs_predict_entry_t;

typedef struct internal_libxs_predict_cluster_t {
  double* centroid;
  double* coeffs;
  double* errors;
  double* out_rms;
  double* kd_pts;
  double* raw_outputs;
  double* out_mean;
  double* out_var;
  int* order;
  int* interpolated;
  /** Per column: 0 interpolates, non-zero classifies, and LIBXS_PREDICT_MODE_DISCRETE
   *  classifies a discrete output, which the vote answers at any count. */
  int* mode;
  int* ndistinct;
  /** Neighbour count per output. Replaces one k_eff chosen by a majority vote
   *  over the outputs' modes, which gave an interpolating output the formula
   *  picked for its classifying neighbours. Derived at build and again at load,
   *  so it costs nothing in the file. */
  int* k_out;
  /** Entry weights in kd order, parallel to kd_pts; NULL when all are 1. */
  double* eweight;
  /** Hashes of the entries' inputs in kd order, parallel to kd_pts, where a
   *  distance of zero is not the same inputs (internal_libxs_predict_coincide);
   *  NULL otherwise, and in a cluster loaded from a file that has none. */
  uint64_t* ihash;
  int* sorted_idx;
  double* sorted_dist;
  double dmax;
  double fprint_sig;
  int nentries;
  int maxorder;
  int k_eff;
} internal_libxs_predict_cluster_t;

/**
 * One window view: the distance reads only the most recent w lags of each of
 * s series, out of full lags stored per series. NULL or w == full means the
 * whole window, which is the only view a non-series model has. fac, where it
 * is not NULL, is an output's focus instead: a factor per coordinate on its
 * squared difference, and the window fields are then zero.
 */
typedef struct internal_libxs_predict_view_t {
  int w, s, full;
  const double* fac;
} internal_libxs_predict_view_t;

/**
 * The search tree of one focus: of every stored point the coordinates the focus
 * reads at full weight (dims), as a k-d tree, and where each point is stored.
 * The clusters partition all inputs, so they do not bound a distance that reads
 * few of them, and a scan capped at a few clusters missed the nearest by the
 * focus: crystal systems 80.3% accurate against 81.8% with every cluster read.
 */
typedef struct internal_libxs_predict_ftree_t {
  double* pts;
  int *idx, *cluster, *entry, *dims;
  int np, nd;
  unsigned char mask;
} internal_libxs_predict_ftree_t;

/* One query of a focus tree: the k nearest by the view so far, ascending, equal distances by point. */
typedef struct internal_libxs_predict_fquery_t {
  const libxs_predict_t* model;
  const internal_libxs_predict_ftree_t* tree;
  const internal_libxs_predict_view_t* view;
  const double* inputs;
  double d2[LIBXS_PREDICT_KNN];
  int point[LIBXS_PREDICT_KNN];
  int k, count;
} internal_libxs_predict_fquery_t;

/**
 * One gathered neighbourhood, kept by index as well as by value so that every
 * output reading it to the same depth can take its own column rather than
 * gather again. The values are the column of whichever output filled it last.
 */
typedef struct internal_libxs_predict_scan_t {
  double candidates[LIBXS_PREDICT_KNN];
  double dists[LIBXS_PREDICT_KNN];
  double iw[LIBXS_PREDICT_KNN];
  int idx[LIBXS_PREDICT_KNN];
  /* the cluster a neighbour came from, -1 for the scanned cluster itself */
  int cls[LIBXS_PREDICT_KNN];
  double best;
  int nfound, exact, settled, exact_idx;
} internal_libxs_predict_scan_t;

/**
 * The nearest windows of a whole series for one query, ascending to the cap:
 * cluster (o) and entry (e) of each, with its distance. Every output of the
 * query takes the prefix of its own count, which is what one scan of that count
 * would have kept, since the order (distance, then scan) does not depend on it.
 * nfound -1: nothing gathered yet.
 */
typedef struct internal_libxs_predict_gscan_t {
  const double* inputs;
  const internal_libxs_predict_view_t* view;
  const double* fac;
  double d[LIBXS_PREDICT_KNN];
  int o[LIBXS_PREDICT_KNN], e[LIBXS_PREDICT_KNN];
  int nfound, ntot, extrapolate;
} internal_libxs_predict_gscan_t;

/**
 * The neighbour-count trial while it runs: per task the error and the
 * confidence extremes of every candidate count for every output, and for a
 * timeseries the probe fitted on the leading four fifths with the held-back
 * tail by index. Without a probe the trial scores the model itself, and then
 * also counts per task, output and pair of counts the entries the first count
 * answers and the second misses (pair), which is what tells two counts apart.
 */
typedef struct internal_libxs_predict_ktrial_t {
  libxs_predict_t* probe;
  int* kind;
  double* mad;
  int* held;
  double* part;
  double* pair;
  int nheld;
  /* how kind, mad, held, part and pair were allocated, in that order */
  int pool[5];
} internal_libxs_predict_ktrial_t;

/**
 * The focus trial while it runs. Per output: the groups taken so far, the best
 * set seen, whether another round is due, and the misses of the last round, of
 * the best set and of all inputs. A round adds one group to every running output.
 */
typedef struct internal_libxs_predict_ftrial_t {
  unsigned char *cur, *best, *active;
  double *prev, *besterr, *base;
  /* every stride-th member of a cluster is held out */
  int round, stride;
} internal_libxs_predict_ftrial_t;

typedef struct internal_libxs_predict_rf_build_node_t {
  int feature;
  /** Non-zero where an absent input goes left (right otherwise); it fills the
   *  padding ahead of the threshold. */
  int miss_left;
  double threshold;
  /** Leaf read-out. Carries the subset mean for a real-valued output and the
   *  majority label for a folded one, so a leaf serves either read-out. */
  double value;
  int left, right;
  int label;
  /**
   * What a leaf's read-out is worth: the Laplace estimate of the majority share,
   * (hits + 1) / (rows + nclass), and zero where a node is not a leaf.
   *
   * The share of trees that agree cannot separate the queries every tree agrees
   * on, and a leaf's PURITY cannot either, because growth stops at purity and so
   * almost every leaf is pure. What differs between two pure leaves is how many
   * rows stood behind them, which is what the smoothing reads: three rows give
   * 4/(3+nclass) where fifty give 51/(50+nclass).
   *
   * A float, and placed here, because the struct is padded to eight after
   * `label` and this occupies that hole rather than growing every node.
   */
  float leafp;
} internal_libxs_predict_rf_build_node_t;

/** Packed preorder node: left is the next node and right is a relative jump. */
typedef struct internal_libxs_predict_rf_node_t {
  double value;
  union {
    int right;
    float leafp;
  } data;
  uint16_t feature;
  uint8_t label;
  /** Non-zero where an absent input goes left; the struct's last padding byte. */
  uint8_t miss;
} internal_libxs_predict_rf_node_t;

/**
 * What growing a node needs and what never changes while a tree is grown: the
 * corpus, the bins a split may be found over, and the limits the shape is held to.
 * Passed as one pointer so that a unit of work stays the four numbers it is - the
 * rows it covers, how deep it sits, and the node it fills - and can therefore be
 * handed to another task.
 */
typedef struct internal_libxs_predict_rf_grow_t {
  const internal_libxs_predict_entry_t* entries;
  const unsigned char* bins;
  const double* bin_edge;
  /** The table's ranks (internal_libxs_predict_rf_ranks), or NULL to split over
   *  the inputs themselves, and this output's values by row. */
  const int *rank, *nrank, *rank_row;
  const double *rank_val, *rank_out;
  int nrows, has_missing;
  /** Bytes per row of the bins, and where in it this output's label sits, or
   *  negative where the label is read from the entry (a real-valued output). */
  int bin_stride, label_at;
  /** Reused by mutually exclusive split and partition phases. */
  double* values_scratch;
  int* index_scratch;
  int nbins, nfeat, nfeatsub;
  int max_depth, min_leaf, leaf_floor;
  int output_idx, label_off, regress, nclass;
  /** The tree grown, and non-zero where its splits take a random point. */
  int tree, random;
  /** Added to every node's seed: zero for the default forest seed. */
  size_t seed;
} internal_libxs_predict_rf_grow_t;

typedef struct internal_libxs_predict_rf_tree_t {
  internal_libxs_predict_rf_node_t* nodes;
  /**
   * Boosted correction per node, fitted after the tree was grown, on the rows
   * this tree's bootstrap left out. Kept beside the nodes rather than in them:
   * it is a second read-out over the same partition, read only where boosting
   * ran, and the descent should not carry it through cache. NULL where the
   * output is folded without an explicit RF_RATE, or where the stopping rule
   * ended the stages first.
   */
  double* incr;
  int nnodes;
} internal_libxs_predict_rf_tree_t;

/** A node that exists and is not grown: its rows as a range of the subset, its
 *  depth, and its index among the nodes grown so far. */
typedef struct internal_libxs_predict_rf_unit_t {
  int si, nc, depth, node;
} internal_libxs_predict_rf_unit_t;

typedef struct internal_libxs_predict_rf_team_t {
  libxs_barrier_t barrier;
  int* bootstrap;
  double* values_scratch;
  int* index_scratch;
  internal_libxs_predict_rf_build_node_t* nodes;
  internal_libxs_predict_rf_build_node_t*
    part[INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX];
  int part_n[INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX];
  internal_libxs_predict_rf_unit_t fr[INTERNAL_LIBXS_PREDICT_RF_TEAM_MAX];
  int top_n, nfrontier;
  /* the next unit of the frontier a rank takes */
  volatile int next;
  volatile int failed;
} internal_libxs_predict_rf_team_t;

/** The boosted trees of one output, and how its answer is composed. */
typedef struct internal_libxs_predict_gbt_t {
  /** Round by round one tree per score: class by class, or a single one for two
   *  classes (the log-odds of the second) and for a quantity. */
  internal_libxs_predict_rf_tree_t* trees;
  double bias[128];
  /** Share of the boosted trees in the answer; the rest is the forest's. */
  double weight;
  /** Rows the answer counts for beside stored rows that equal the query, or
   *  negative where these get no vote. */
  double prior;
  /** Share of the lines (libxs_predict_line.h) in what forest and boosted trees
   *  answer, and per score the level and then two coefficients per input. */
  double share;
  float* line;
  /** Share of the smoother (libxs_predict_smooth.h) in what these answer, what turns
   *  a distance into likeness, and the steepness of the class shares; and per score the
   *  coefficients of the rows and then the level. */
  double bend, scale, slope;
  float* coef;
  int ntrees, kn;
} internal_libxs_predict_gbt_t;

/** An input derived from those of the table (libxs_predict_cat.h, libxs_predict_pair.h). */
typedef struct internal_libxs_predict_cat_t {
  /** Every level in ascending order, then the rows that hold each; NULL for a single level. */
  double* level;
  /** The single level the input is compared with, or the sign of the other input. */
  double value;
  /** The input that is added to or subtracted from the first, negative for a category. */
  int input, other, nlevel;
} internal_libxs_predict_cat_t;

typedef struct internal_libxs_predict_seen_row_t {
  uint64_t hash;
  int row;
} internal_libxs_predict_seen_row_t;

typedef struct internal_libxs_predict_rf_t {
  internal_libxs_predict_rf_tree_t* trees;
  /** Build-only calibration fold per corpus row, encoded as fold+1 or zero. */
  unsigned char* calib_fold;
  /**
   * Each input binned to one byte, a row of bin_stride bytes per entry, and the
   * nbins+1 edges those bins are cut at, per input. A row's inputs are followed
   * by one label byte per output, so a node's rows are read from the bins alone. A wide node then accumulates counts per bin over
   * its subset and scores nbins candidate thresholds, instead of sorting the
   * subset once per candidate feature and scoring every distinct value it holds.
   * Build scratch only: NULL once the forest is grown, and never serialized.
   *
   * The edges are quantiles of the input rather than an equal division of its
   * range, so that a bin holds a comparable number of rows whatever the shape of
   * the input. Measured, the two placements answer alike (0.2 of a point apart on
   * alike; quantiles are kept because bounding the occupancy of a bin is what
   * the candidate thresholds are chosen from.
   */
  unsigned char* bins;
  double* bin_edge;
  int bin_stride;
  /* how calib_fold, bins and bin_edge were allocated, being build scratch */
  int fold_pool, bins_pool, edge_pool;
  /**
   * Per input a column of ranks among the input's distinct values, the count of
   * these, and the values by rank; an absent value ranks past the last. Then a
   * column of values per output. Build scratch as the bins are.
   */
  int *rank, *nrank, *rank_row; /* the last by row instead of by column */
  double *rank_val, *rank_out;
  int rank_pool, nrank_pool, rank_row_pool, rank_val_pool, rank_out_pool;
  /** Offset added to a rounded output to bring its labels to zero. Only a
   *  folded output has one, and only a folded output is in range for it. */
  int* label_offset;
  /**
   * Per-output read-out: non-zero where the output is real-valued and the
   * forest averages leaf means, zero where it folds to a class label and the
   * forest takes a majority vote. Decided once at build from the corpus: an
   * output all of whose values are integral and whose range fits the fold is a
   * class, anything else is a quantity. Without this every output was a class,
   * which capped a continuous output at the resolution of its own rounding.
   */
  int* regress;
  /**
   * Score width per output: the number of classes a folded output votes over,
   * one for a real-valued output. It is the stride of the boosted correction,
   * and making the real-valued case a width of one leaves a single fit and a
   * single stored form rather than two of each.
   */
  int* nclass;
  /** Per-output tree depth, chosen at build. Not serialized: the stored nodes
   *  already encode the depth they were grown to, and nothing reads it again. */
  int* depth;
  /** Per-output split kind, chosen at build (non-zero: a random point). Not
   *  serialized: the stored nodes hold their thresholds whichever way. */
  int* random;
  /** Seed of the bootstraps, the split trials and the held-back rows (build
   *  only, not serialized): LIBXS_PREDICT_RF_SEED unless the environment says. */
  size_t seed;
  /**
   * What native RF confidence is worth as the probability that the final hybrid
   * class is right: noutputs * LIBXS_PREDICT_RF_CALIB bins, cross-fitted at
   * build. NULL where the measurement could not be made; the native ranking is
   * still reported unchanged by eval either way.
   */
  double* calib;
  /**
   * Per output, the power a folded output's class distribution is raised to
   * before it is normalized, fitted at build on the calibration rows. NULL,
   * or one, leaves the distribution as the trees cast it.
   */
  double* power;
  /** Build-only contexts where caller tasks outnumber trees. */
  internal_libxs_predict_rf_team_t* build_team;
  int build_nteams;
  /**
   * Build-only: a bootstrap draws nunits units of weight, and unit u lands on
   * the first row whose unit_end exceeds u. NULL (nunits = rows) where every
   * entry weighs one.
   */
  int* unit_end;
  int nunits;
  int ntrees;
  int noutputs;
  /** Inputs of the table, and those derived from them which follow in a widened row. */
  int nraw, ncat;
  internal_libxs_predict_cat_t* cat;
  /** Build-only: the widened entries, or the model's own while these take their place. */
  internal_libxs_predict_entry_t* wide;
  double* wide_arena;
  int wide_pool, arena_pool;
  /** Bins per input, zero where the corpus is too small for any node to reach
   *  the width that makes a histogram cheaper than a sorted search. */
  int nbins;
  /** Per output, NULL where the forest answers alone. */
  internal_libxs_predict_gbt_t* gbt;
  /** Least and largest value of each input the lines read, NULL without lines. */
  double* clip;
  int nline;
  /** The rows of the smoother, NULL without it. */
  struct internal_libxs_predict_smooth_t* smooth;
  /**
   * The rows built from: the hash of their nraw inputs, ascending, and beside
   * it their outputs and weight. Boosted trees smooth over the rows they were
   * fitted to, where a forest's leaves hold them. NULL where no output asks.
   */
  uint64_t* seen;
  double* seen_out;
  int nseen;
  /** Build-only: what the tasks boosting the outputs share. */
  struct internal_libxs_predict_gbt_ctx_t* gbt_ctx;
} internal_libxs_predict_rf_t;

typedef struct {
  double val;
  int idx;
} internal_libxs_predict_rf_pair_t;

/**
 * The tree an hKNN output's partition grew, as libxs_kdtree_partition wrote it
 * (preorder): a split's left child is the next node and next holds its right
 * child; a leaf has dim -1 and next holds its per-output cluster. Kept so that a
 * query descends to its own leaf.
 */
typedef struct internal_libxs_predict_hknn_tree_t {
  libxs_kdtree_node_t* nodes;
  int nnodes;
} internal_libxs_predict_hknn_tree_t;

LIBXS_EXTERN_C struct libxs_predict_t {
  internal_libxs_predict_entry_t* entries;
  internal_libxs_predict_cluster_t* clusters;
  int* assignments;
  int* hknn_assignments;
  int** hknn_po_assignments;
  int* hknn_po_nclusters;
  int* hknn_po_groups;
  int hknn_ngroups;
  internal_libxs_predict_cluster_t** hknn_po_clusters;
  /** Per group, the tree its partition grew (nnodes zero where none is known). */
  internal_libxs_predict_hknn_tree_t* hknn_po_trees;
  double* eval_buf;
  /**
   * Normalized inputs for every entry, shared by the tasks of the partition and
   * released when it ends: nothing after the partition reads them. Scratch, so
   * how it was allocated is kept beside it.
   */
  double* norm_pts;
  int norm_pts_pool;
  /**
   * Partition scratch, and the shared token that gates taking part. Both live
   * only inside the partition step that allocates them, which also keeps their
   * pool flags.
   */
  double* norm_cen;
  /* Hamerly bounds: upper/lower per entry, then drift, separation, old centroids */
  double* norm_bnd;
  /**
   * One block holding every entry's inputs and outputs, ninputs+noutputs
   * apart. The entry pointers address it rather than owning separate
   * allocations: a corpus of millions of rows would otherwise pay two
   * allocations per row, and a single output rounds up to the allocator's
   * minimum chunk, which costs four times what it stores. Scattered pages
   * also leave no way to place them, so first touch cannot be controlled.
   */
  double* arena;
  int arena_capacity;
  double* input_min;
  double* input_rng;
  double* input_knot;
  /**
   * Score coordinates per input, coordinate and rank bin, NULL where the rank
   * is used, and how many of them each input spans: zero drops an input whose
   * bins say nothing about the classes that chance would not.
   */
  double* input_score;
  int* input_sdim;
  double* weights;
  int* transforms;
  double* ts_buf;
  double* aux_buf;
  double* decompose_mat;
  internal_libxs_predict_rf_t* rf;
  libxs_lock_t lock;
  int order;
  int ninputs, noutputs;
  /** Coordinates a normalized point has: ninputs unless a score reshapes them. */
  int ncoord;
  int nentries, capacity;
  int nclusters;
  int hknn_nclusters;
  int built;
  int eval_mode;
  int iterations;
  int nseries, window, target, decompose;
  /**
   * Non-zero when the caller named the decomposition rather than leaving it to
   * the selector. The build then owes nothing to the methods that were not
   * asked for, see libxs_predict_set_decompose.
   */
  int decompose_fixed;
  int naux, nderiv;
  int nts, ts_capacity;
  /** Window views: nbank requested, bank_w[] lags each view reads. */
  int nbank;
  int* bank_w;
  /* Series ensemble: windows requested (zero in a member), the members besides the model. */
  int nens, nmember;
  libxs_predict_t** member;
  /* The window a single model would hold, where an ensemble's decomposition is chosen: the request until the search resolves it. */
  int ens_wtrial;
  /* Weight of the last value against a series forecast (see ts_persist_trial): 0 for none. */
  double ts_persist;
  /* 0 tries the weights at build, negative never (a probe, a member). */
  int persist_mode;
  /* The lines that share in a series forecast, NULL for none; never where the mode is negative (a probe, a member). */
  struct internal_libxs_predict_tsline_t* ts_line;
  int line_mode;
  /* Per decomposition candidate, the blends' errors its trial measured: NULL for none. */
  double* ts_cand_persist;
  /* The candidate the decomposition trial chose, plus one: 0 for none. */
  int ts_cand_won;
  /**
   * Shape of a series window (see set_series_level, set_series_pyramid): the
   * requests (positive: as given, zero: the build's trial decides, negative:
   * off), and what the expansion of the series settled on, which is what every
   * later reader goes by and what is saved.
   */
  int ts_level, ts_pyramid, ts_level_eff, ts_pyramid_eff;
  int diff_mode, diff_order;
  /* steps ahead a probe forecasts, its outputs evenly spread among them (0: an output per step) */
  int ts_span;
  int refine;
  /** Absent inputs accepted (set_missing), and whether any is actually present.
   *  The second is derived - from the entries at build, from the stored points
   *  at load - so it holds for a loaded model that never saw the setter. */
  int missing_mode, has_missing;
  /** Non-zero once any pushed entry carries a weight other than 1. */
  int has_eweight;
  /**
   * Build-only: per entry the first entry with equal inputs, so that a hold-out
   * takes or leaves every entry of one input together. NULL where no input
   * repeats, which leaves every hold-out as it was.
   */
  int* input_rep;
  /** Requested forest size and depth (0: decide at build). */
  int rf_ntrees, rf_depth;
  /** Per input: a category (1), not one (0), or found by signal (-1); NULL for the last. */
  int* category;
  /**
   * Requested neighbour count (see set_neighbors): positive pins it, zero
   * derives it, negative selects it by trial. The resolved per-output counts
   * live in k_sel and are saved with the model, because the derived formula
   * would otherwise reassert itself at load.
   */
  int kreq;
  int* k_sel;
  /**
   * Further clusters a flat vote gathers from (see set_reach): the request,
   * the reach in effect (the request, or the trial's choice once it ran), and
   * whether the trial ran. The reach in effect is saved with the model.
   */
  int reach, reach_eff, reach_done;
  /**
   * Inputs an output votes through (see set_focus): the request and whether the
   * trial ran; the group of every input and their count; per output the groups
   * it reads, zero for all inputs; and per output and coordinate the factor on a
   * squared difference, NULL where no output has a focus. Groups and masks are
   * saved with the model, the factors derived from them.
   */
  int focus, focus_done, focus_ngroups;
  unsigned char* focus_group;
  unsigned char* focus_mask;
  double* focus_fac;
  /* One search tree per distinct focus, derived from the clusters as built or loaded; NULL for none. */
  internal_libxs_predict_ftree_t* ftree;
  int nftree;
  /**
   * Requested coordinate (see set_coordinate), and the build's resolution of
   * it: negative until resolved, then non-zero where the score is fitted. The
   * resolution is the build's own, so the order search inside one build does
   * not repeat the trial, while the next build starts it again.
   */
  int coord, coord_sel;
  /** Classes the score would be fitted for, or zero where it cannot apply. */
  int coord_ok;
  /** Requested central tendency (0/negative: decide per output at build). */
  int central;
  /** Error the build's trials are decided by (2: squared, else absolute). */
  int loss;
  /** Error a class output is scored by in the decomposition trial (libxs_predict_loss_t). */
  int closs;
  /** Non-zero: every output is a quantity, whatever values it holds. */
  int quantity;
  /** Per-output resolved choice, noutputs entries, NULL until built. */
  int* central_out;
  /** A choice handed over instead of tried (an ensemble's member takes the model's), NULL for the trial. */
  int* central_keep;
  /** Per output, non-zero where it is discrete (see internal_libxs_predict_discrete_all). */
  int* discrete;
  double smooth;
  /** Compression threshold at build; see libxs_predict_build. */
  double quality;
  /**
   * Confidence floor at eval: every rescaling pulls confidence toward this
   * rather than toward the compression threshold. The two were one number,
   * which meant asking for compression silently moved a runtime knob that
   * decides how many clusters a query blends - worth more accuracy on a
   * categorical output than the compression itself was.
   */
  double floor;
  double consistency;
  /** Serialization version: the file's for a loaded model, current otherwise. */
  int version;
  double quantile;
  /**
   * Per-output conformal correction for the prediction interval, and whether one
   * was fitted. Additive on both edges, which is the split-conformal form and
   * carries its coverage guarantee: the model's edges already widen with the
   * confidence, so a uniform shift corrects the level without flattening that.
   * A negative value narrows, which is the case where the raw interval was too
   * wide - what the measurement found.
   */
  double* qconform;
  int qconform_ok;
  /** Per-output sorted distinct values and counts: the exact support the
   *  probability normalizes over. Derived from raw_outputs at build/load, so
   *  the serialization format is unchanged. */
  double** sup_vals;
  double** sup_freq;
  int* sup_n;
  int* sup_tot;
  /** Frozen escape weights, noutputs * LIBXS_PREDICT_NESCAPE. Written by
   *  load, read when scoring without a context. */
  double* escape_w;
  /** Incremented by every build, so a scoring context can tell that the
   *  model it was sized for is no longer the model in front of it. */
  int nbuild;
  /**
   * The rendezvous a collective build falls back on when the caller supplies
   * none. It is PER MODEL and not per translation unit, because two teams
   * building two models would otherwise arrive at one counter: with teams of the
   * same size nothing detects it, and each team is released when the other is
   * half way there. Per model that cannot happen, since a build already has the
   * model to itself.
   *
   * It needs no lock and no lazy initialization. The model is calloc'd, and a
   * zeroed barrier is an initialized barrier in every field but the task count,
   * so publishing the count is the whole of it - and every task publishes the
   * same count before its own first wait, which makes the write idempotent
   * rather than racing.
   */
  libxs_barrier_t sync;
  /**
   * Set by any task whose slice moved, so the tasks agree on convergence. This
   * is a reduction rather than a publication: every task may write it and every
   * task reads it, which is why it stays a field of its own where the builder's
   * verdicts became broadcasts through the barrier.
   */
  volatile int sync_moved;
  /* Set by any task whose RF tree slice could not be built. */
  volatile int sync_failed;
  /* Per-candidate scores of a collective trial, indexed by candidate. */
  double sync_score[LIBXS_PREDICT_NTRIAL];
  /**
   * Per-task partial errors of the mean/median trial, 2*noutputs per task. It is
   * a pointer and not a fixed array because the width is the output count, and
   * it is the model's because the tasks need the builder's allocation: a stage
   * long enough to be worth splitting is also one whose scratch outlives no part
   * of it, so the builder allocates before the rendezvous that releases the team
   * and frees after the one that collects it.
   */
  double* sync_partial;
  int sync_partial_pool;
  /* The neighbour-count trial between its prep and its finish, likewise. */
  internal_libxs_predict_ktrial_t* sync_ktrial;
  /* The focus trial between its prep and its finish, likewise. */
  internal_libxs_predict_ftrial_t* sync_ftrial;
  /* The team scoring the nodes of the hierarchical partition, likewise. */
  struct internal_libxs_predict_hknn_team_t* sync_hknn;
  /* A probe of the mode trial between the builder's making and unmaking of it. */
  libxs_predict_t* sync_probe;
  /* The forest's error per held-back entry of the mode trial, NULL before it was scored. */
  double* sync_forest;
  int sync_forest_pool;
  /* The trees of the forest's probe between the builder's making and unmaking of them. */
  void* sync_rf;
};

/**
 * Layout of a caller-owned scoring context. Everything a call mutates lives
 * here rather than in the model, so concurrent streams cannot interfere and the
 * model stays read-only while scoring. The escape weights are per output
 * because the rate that suits one output does not suit another: within a single
 * model the best rate was measured at 0.55, 0.80 and 0.20 for three of its
 * outputs, and one shared bank can only converge to a compromise none of them
 * wants.
 */
typedef struct internal_libxs_predict_ctx_t {
  uint32_t magic;
  /**
   * Which model and which build this context was sized for. The size depends
   * on the largest support, which grows when a model is rebuilt after more
   * entries are pushed, so a context outliving a rebuild is undersized rather
   * than merely stale. Stamping both lets scoring refuse it instead of
   * re-initializing into a buffer that is too small.
   */
  const void* model;
  int nbuild;
  int noutputs;
  int maxsup;
  /* followed by: escape weights [n * NESCAPE], dist p, norm scratch,
   * local evidence, the per-output reporting arrays, the int arrays, then the
   * per-call dispatch buffers */
} internal_libxs_predict_ctx_t;

/**
 * The dispatch buffers of one probability call (internal_libxs_predict_pbuf): in
 * the context, or without one in a scratch block that also holds local, the
 * distribution and its normalization scratch.
 */
typedef struct internal_libxs_predict_pbuf_t {
  const internal_libxs_predict_cluster_t** src;
  double *vals, *local, *evalbuf;
  int *smode, *sout, *snout;
  int pool;
} internal_libxs_predict_pbuf_t;


/** Candidate rates of the escape-rate bank; see LIBXS_PREDICT_NESCAPE. */
static const double internal_libxs_predict_escape_rate[
  LIBXS_PREDICT_NESCAPE] =
{
  0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02,
  0.05, 0.10, 0.20, 0.35, 0.55, 0.80
};

LIBXS_API_INLINE int internal_libxs_predict_support_all(libxs_predict_t* model);
LIBXS_API_INLINE void internal_libxs_predict_missing_all(libxs_predict_t* model);
LIBXS_API_INLINE void internal_libxs_predict_central_all(libxs_predict_t* model);
LIBXS_API_INLINE int internal_libxs_predict_central_prep(libxs_predict_t* model);
LIBXS_API_INLINE void internal_libxs_predict_reach_task(
  const libxs_predict_t* model, int tid, int ntasks, double* err);
LIBXS_API_INLINE void internal_libxs_predict_reach_reduce(
  libxs_predict_t* model, const double* err, int ntasks);
LIBXS_API_INLINE void internal_libxs_predict_central_task(
  const libxs_predict_t* model, int tid, int ntasks, double* err);
LIBXS_API_INLINE void internal_libxs_predict_central_reduce(
  libxs_predict_t* model, const double* err, int ntasks);
LIBXS_API_INLINE void internal_libxs_predict_rms_task(
  libxs_predict_t* model, int tid, int ntasks);
LIBXS_API_INLINE void internal_libxs_predict_neighbors_free(
  internal_libxs_predict_ktrial_t* trial);
LIBXS_API_INLINE void internal_libxs_predict_hknn_team_free(
  libxs_predict_t* model);
LIBXS_API_INLINE void internal_libxs_predict_normpts_free(
  libxs_predict_t* model);
LIBXS_API_INLINE int internal_libxs_predict_loo_ok(
  const internal_libxs_predict_cluster_t* cl);
LIBXS_API_INLINE void internal_libxs_predict_loo_gather(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  int e, int g, int depth, internal_libxs_predict_scan_t* scan);
LIBXS_API_INLINE void internal_libxs_predict_loo_scan(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  int e, int g, int depth, int reach, const internal_libxs_predict_view_t* view,
  internal_libxs_predict_scan_t* scan);
LIBXS_API_INLINE int internal_libxs_predict_focus_prep(libxs_predict_t* model,
  int ntasks);
LIBXS_API_INLINE void internal_libxs_predict_focus_task(
  const libxs_predict_t* model, int tid, int ntasks, double* miss);
LIBXS_API_INLINE int internal_libxs_predict_focus_reduce(
  libxs_predict_t* model, const double* miss, int ntasks);
LIBXS_API_INLINE void internal_libxs_predict_focus_finish(libxs_predict_t* model);
LIBXS_API_INLINE int internal_libxs_predict_focus_apply(libxs_predict_t* model);
LIBXS_API_INLINE void internal_libxs_predict_ftree_free(libxs_predict_t* model);
LIBXS_API_INLINE int internal_libxs_predict_ftree_build(libxs_predict_t* model);
LIBXS_API_INLINE double internal_libxs_predict_scan_value(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  const internal_libxs_predict_scan_t* scan, int t, int n, int j);
LIBXS_API_INLINE void internal_libxs_predict_eval_scratch(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], double outputs[],
  libxs_predict_info_t* info, int nblend, double* scratch);
LIBXS_API_INLINE void internal_libxs_predict_keff_all(libxs_predict_t* model);
LIBXS_API_INLINE void internal_libxs_predict_kapply(libxs_predict_t* model);
LIBXS_API_INLINE int internal_libxs_predict_build_impl(libxs_barrier_t* barrier,
  libxs_predict_t* model, int nclusters, int order, double quality,
  int tid, int ntasks);
LIBXS_API_INLINE void internal_libxs_predict_bank_all(libxs_predict_t* model);
LIBXS_API_INLINE void internal_libxs_predict_ens_free(libxs_predict_t* model);
LIBXS_API_INLINE void internal_libxs_predict_smooth_free(
  struct internal_libxs_predict_smooth_t* s);
LIBXS_API_INLINE void internal_libxs_predict_tsline_free(
  struct internal_libxs_predict_tsline_t* line);


/** Releases what one cluster holds (not the cluster itself). */
LIBXS_API_INLINE void internal_libxs_predict_cluster_free(
  internal_libxs_predict_cluster_t* cl)
{
  free(cl->centroid);
  free(cl->coeffs);
  free(cl->errors);
  free(cl->out_rms);
  free(cl->kd_pts);
  free(cl->raw_outputs);
  free(cl->out_mean);
  free(cl->out_var);
  free(cl->order);
  free(cl->interpolated);
  free(cl->mode);
  free(cl->ndistinct);
  free(cl->k_out);
  free(cl->eweight);
  free(cl->ihash);
  free(cl->sorted_idx);
  free(cl->sorted_dist);
}


/** Releases what trees are grown over (internal_libxs_predict_rf_ranks). */
LIBXS_API_INLINE void internal_libxs_predict_rf_ranks_free(internal_libxs_predict_rf_t* rf)
{
  LIBXS_PREDICT_FREE(rf->rank, rf->rank_pool);
  LIBXS_PREDICT_FREE(rf->nrank, rf->nrank_pool);
  LIBXS_PREDICT_FREE(rf->rank_row, rf->rank_row_pool);
  LIBXS_PREDICT_FREE(rf->rank_val, rf->rank_val_pool);
  LIBXS_PREDICT_FREE(rf->rank_out, rf->rank_out_pool);
  rf->rank = NULL; rf->nrank = NULL; rf->rank_row = NULL;
  rf->rank_val = NULL; rf->rank_out = NULL;
}


/** Releases a forest and everything it holds; NULL is accepted. */
LIBXS_API_INLINE void internal_libxs_predict_rf_free(internal_libxs_predict_rf_t* rf)
{
  if (NULL != rf) {
    if (NULL != rf->trees) {
      const int total_trees = rf->ntrees * rf->noutputs;
      int ti;
      for (ti = 0; ti < total_trees; ++ti) {
        free(rf->trees[ti].nodes);
        free(rf->trees[ti].incr);
      }
      free(rf->trees);
    }
    LIBXS_PREDICT_FREE(rf->calib_fold, rf->fold_pool);
    /* normally released with the last tree; here for a build that gave up */
    internal_libxs_predict_rf_ranks_free(rf);
    LIBXS_PREDICT_FREE(rf->bins, rf->bins_pool);
    LIBXS_PREDICT_FREE(rf->bin_edge, rf->edge_pool);
    free(rf->label_offset);
    free(rf->regress);
    free(rf->nclass);
    free(rf->depth);
    free(rf->random);
    free(rf->calib);
    free(rf->power);
    free(rf->build_team);
    free(rf->unit_end);
    LIBXS_PREDICT_FREE(rf->wide, rf->wide_pool);
    LIBXS_PREDICT_FREE(rf->wide_arena, rf->arena_pool);
    if (NULL != rf->cat) {
      int i;
      for (i = 0; i < rf->ncat; ++i) free(rf->cat[i].level);
      free(rf->cat);
    }
    if (NULL != rf->gbt) {
      int i, t;
      for (i = 0; i < rf->noutputs; ++i) {
        for (t = 0; t < rf->gbt[i].ntrees; ++t) free(rf->gbt[i].trees[t].nodes);
        free(rf->gbt[i].trees);
        free(rf->gbt[i].line);
        free(rf->gbt[i].coef);
      }
      free(rf->gbt);
    }
    free(rf->clip);
    internal_libxs_predict_smooth_free(rf->smooth);
    free(rf->seen);
    free(rf->seen_out);
    free(rf);
  }
}


LIBXS_API_INLINE void internal_libxs_predict_free_clusters(libxs_predict_t* model)
{
  /* the trees address the clusters' entries */
  internal_libxs_predict_ftree_free(model);
  if (NULL != model->clusters) {
    int c;
    for (c = 0; c < model->nclusters; ++c) {
      internal_libxs_predict_cluster_free(&model->clusters[c]);
    }
    free(model->clusters);
    model->clusters = NULL;
  }
  free(model->assignments);
  model->assignments = NULL;
  free(model->eval_buf);
  model->eval_buf = NULL;
  internal_libxs_predict_normpts_free(model);
  /* the support cache is derived from raw_outputs and must not outlive it */
  if (NULL != model->sup_vals) {
    int j;
    for (j = 0; j < model->noutputs; ++j) {
      free(model->sup_vals[j]);
      free(model->sup_freq[j]);
    }
    free(model->sup_vals);
    free(model->sup_freq);
    free(model->sup_n);
    free(model->sup_tot);
    model->sup_vals = NULL;
    model->sup_freq = NULL;
    model->sup_n = NULL;
    model->sup_tot = NULL;
  }
  free(model->central_out);
  model->central_out = NULL;
  /* the fit describes the model that was replaced, so a rebuild invalidates it */
  free(model->qconform);
  model->qconform = NULL;
  model->qconform_ok = 0;
  model->nclusters = 0;
  model->built = 0;
}


/**
 * Squared distance that omits the coordinates either side is missing, scaled by
 * the count it did read so entries with different absences stay comparable.
 *
 * The missing flag is the model's, constant for the life of a build, so a model
 * without absences takes the same call it always did: this is the hot path for
 * every query and a per-coordinate NaN test on it would be paid by everyone to
 * serve the few models that need it.
 */
LIBXS_API_INLINE double internal_libxs_predict_dist2(const double* a,
  const double* b, int m, int missing)
{
  double result;
  if (0 == missing) {
    result = libxs_dist2(a, b, m);
  }
  else {
    int i, used = 0;
    result = 0;
    for (i = 0; i < m; ++i) {
      if (LIBXS_NOTNAN(a[i]) && LIBXS_NOTNAN(b[i])) {
        const double d = a[i] - b[i];
        result += d * d;
        ++used;
      }
    }
    /* no shared coordinate is no evidence, which must not read as coincident */
    result = (0 < used) ? (result * m / used) : (double)m;
  }
  return result;
}


/**
 * A quiet NaN, standing for "no value here". C89 has no NAN macro, and a
 * literal 0.0/0.0 is a constant expression the compiler is entitled to fold or
 * diagnose, so the zero is read through volatile.
 */
LIBXS_API_INLINE double internal_libxs_predict_absent(void)
{
  static const volatile double zero = 0;
  return zero / zero;
}


/** Non-zero if any coordinate of the vector is absent. */
LIBXS_API_INLINE int internal_libxs_predict_incomplete(const double* v, int m)
{
  int i, result = 0;
  for (i = 0; i < m && 0 == result; ++i) {
    if (LIBXS_ISNAN(v[i])) result = 1;
  }
  return result;
}


/**
 * Non-zero if the mode can carry an absent input.
 *
 * The distance answers a gap by skipping the coordinate and rescaling by the
 * ones it did use, so anything that reads coordinates independently can express
 * "not known here". A rotation cannot: every output component is a combination
 * of every input, so one absent coordinate contaminates the whole vector rather
 * than one place in it, and no rescaling undoes that. The hKNN partition is
 * refused for the reason given at its build site; a forest learns a side.
 */
LIBXS_API_INLINE int internal_libxs_predict_gaps_ok(int mode)
{
  return (LIBXS_PREDICT_PCA != mode && LIBXS_PREDICT_SPREAD != mode
    && LIBXS_PREDICT_HKNN != mode) ? 1 : 0;
}


/**
 * Position of a value in its own axis distribution: the empirical CDF, sampled
 * at LIBXS_PREDICT_KNOTS uniform probabilities and interpolated between them.
 * A degenerate axis carries knot[last] == knot[0] and every caller must fall
 * back to the extent, because the position is not defined without a spread.
 */
LIBXS_API_INLINE double internal_libxs_predict_rank(const double* knot, double v)
{
  const int last = LIBXS_PREDICT_KNOTS - 1;
  double result;
  if (v <= knot[0]) result = 0;
  else if (v >= knot[last]) result = 1;
  else {
    int lo = 0, hi = last;
    while (lo + 1 < hi) {
      const int mid = (lo + hi) / 2;
      if (v < knot[mid]) hi = mid;
      else lo = mid;
    }
    result = (knot[hi] > knot[lo])
      ? ((lo + (v - knot[lo]) / (knot[hi] - knot[lo])) / last)
      : ((double)lo / last);
  }
  return result;
}


/** Inverse of internal_libxs_predict_rank. */
LIBXS_API_INLINE double internal_libxs_predict_unrank(const double* knot, double u)
{
  const int last = LIBXS_PREDICT_KNOTS - 1;
  double result;
  if (u <= 0) result = knot[0];
  else if (u >= 1) result = knot[last];
  else {
    const double t = u * last;
    const int lo = (int)t;
    const int hi = (lo < last) ? (lo + 1) : last;
    result = knot[lo] + (t - lo) * (knot[hi] - knot[lo]);
  }
  return result;
}


/** Knots of one axis, or NULL where the extent is to be used instead. */
LIBXS_API_INLINE const double* internal_libxs_predict_knot(
  const libxs_predict_t* model, int j)
{
  const double* result = NULL;
  if (NULL != model->input_knot) {
    const double* knot = model->input_knot + (size_t)j * LIBXS_PREDICT_KNOTS;
    if (knot[LIBXS_PREDICT_KNOTS - 1] > knot[0]) result = knot;
  }
  return result;
}


/* Score coordinate t of input j at rank u: the value of the bin u falls into. */
LIBXS_API_INLINE double internal_libxs_predict_score(
  const libxs_predict_t* model, int j, int t, double u)
{
  const double* const score = model->input_score
    + ((size_t)j * LIBXS_PREDICT_SCOREDIMS + t) * LIBXS_PREDICT_SCOREBINS;
#if (0 != LIBXS_PREDICT_SCORELERP)
  /**
   * A bin's score belongs to its centre, and a rank between two centres takes
   * the line between their scores: constant per bin, every input of a bin was
   * one point, and a query found a crowd of stored entries at distance zero.
   */
  const double x = u * LIBXS_PREDICT_SCOREBINS - 0.5;
  double result;
  if (x <= 0) result = score[0];
  else if (x >= LIBXS_PREDICT_SCOREBINS - 1) result = score[LIBXS_PREDICT_SCOREBINS - 1];
  else {
    const int lo = (int)x;
    const double w = x - lo;
    result = (1 - w) * score[lo] + w * score[lo + 1];
  }
  return result;
#else
  const int bin = LIBXS_CLMP((int)(u * LIBXS_PREDICT_SCOREBINS), 0,
    LIBXS_PREDICT_SCOREBINS - 1);
  return score[bin];
#endif
}


/* Coordinates input j spans, by the same rule internal_libxs_predict_normalize writes them. */
LIBXS_API_INLINE int internal_libxs_predict_width(
  const libxs_predict_t* model, int j)
{
  return (NULL != model->input_score && NULL != internal_libxs_predict_knot(model, j))
    ? model->input_sdim[j] : 1;
}


/* The coordinate count follows the maps: set wherever they are fitted, loaded or dropped. */
LIBXS_API_INLINE void internal_libxs_predict_coords(libxs_predict_t* model)
{
  int j, nc = 0;
  for (j = 0; j < model->ninputs; ++j) nc += internal_libxs_predict_width(model, j);
  model->ncoord = nc;
}


LIBXS_API_INLINE void internal_libxs_predict_normalize(
  const libxs_predict_t* model, const double* inputs, double* norm)
{
  const int m = model->ninputs;
  int i, c = 0, t;
  for (i = 0; i < m; ++i) {
    const double* knot = internal_libxs_predict_knot(model, i);
    const double v = inputs[i];
    const double w = (NULL != model->weights) ? model->weights[i] : 1.0;
    if (NULL != knot && NULL != model->input_score) {
      const int width = model->input_sdim[i];
      if (LIBXS_NOTNAN(v)) {
        const double u = internal_libxs_predict_rank(knot, v);
        for (t = 0; t < width; ++t) {
          norm[c + t] = internal_libxs_predict_score(model, i, t, u) * w;
        }
      }
      else {
        for (t = 0; t < width; ++t) norm[c + t] = v;
      }
      c += width;
    }
    else {
      if (NULL != knot && LIBXS_NOTNAN(v)) {
        norm[c] = internal_libxs_predict_rank(knot, v);
      }
      else {
        norm[c] = (NULL != model->input_rng && model->input_rng[i] > 0)
          ? (v - model->input_min[i]) / model->input_rng[i] : v;
      }
      norm[c] *= w;
      ++c;
    }
  }
}


/**
 * Inverse of internal_libxs_predict_normalize. Kept adjacent to it so the two
 * cannot drift apart. A zero weight is not invertible (feature selection drops
 * the coordinate), which callers must check before relying on the result. A
 * score is not invertible either, since every value of a bin maps to one
 * point; such an input comes back absent rather than as a plausible value.
 */
LIBXS_API_INLINE void internal_libxs_predict_denormalize(
  const libxs_predict_t* model, const double* norm, double* inputs)
{
  const int m = model->ninputs;
  int i, c = 0;
  for (i = 0; i < m; ++i) {
    const double* knot = internal_libxs_predict_knot(model, i);
    if (NULL != knot && NULL != model->input_score) {
      inputs[i] = internal_libxs_predict_absent();
      c += model->input_sdim[i];
    }
    else {
      double v = norm[c++];
      if (NULL != model->weights && 0 != model->weights[i]) v /= model->weights[i];
      if (NULL != knot && LIBXS_NOTNAN(v)) {
        inputs[i] = internal_libxs_predict_unrank(knot, v);
      }
      else {
        inputs[i] = (NULL != model->input_rng && model->input_rng[i] > 0)
          ? (v * model->input_rng[i] + model->input_min[i]) : v;
      }
    }
  }
}


/**
 * Fits the per-axis quantile knots the rank coordinate reads. Absent values are
 * excluded rather than sorted: a NaN compares false against everything, so it
 * would land wherever the sort happens to leave it and displace every knot
 * after it. An axis without a spread is zeroed, which internal_libxs_predict_knot
 * reports as "use the extent".
 */
LIBXS_API_INLINE int internal_libxs_predict_fit_knots(libxs_predict_t* model)
{
  const int m = model->ninputs, p = model->nentries;
  const int last = LIBXS_PREDICT_KNOTS - 1;
  int scratch_pool = 0;
  double* scratch = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)p * sizeof(double), scratch_pool);
  int result = EXIT_SUCCESS;
  free(model->input_knot);
  model->input_knot = (double*)malloc(
    (size_t)m * LIBXS_PREDICT_KNOTS * sizeof(double));
  if (NULL != scratch && NULL != model->input_knot) {
    int i, j, k;
    for (j = 0; j < m; ++j) {
      double* knot = model->input_knot + (size_t)j * LIBXS_PREDICT_KNOTS;
      int nval = 0;
      for (i = 0; i < p; ++i) {
        const double v = model->entries[i].inputs[j];
        if (LIBXS_NOTNAN(v)) scratch[nval++] = v;
      }
      /* ties order freely: a knot between -0 and +0 comes out +0 either way */
      libxs_sort(scratch, nval, sizeof(double), libxs_cmp_f64, NULL);
      if (1 < nval && scratch[nval - 1] > scratch[0]) {
        for (k = 0; k <= last; ++k) {
          const double t = (double)k * (nval - 1) / last;
          const int lo = (int)t;
          const int hi = (lo < nval - 1) ? (lo + 1) : (nval - 1);
          knot[k] = scratch[lo] + (t - lo) * (scratch[hi] - scratch[lo]);
        }
      }
      else {
        for (k = 0; k <= last; ++k) knot[k] = 0;
      }
    }
  }
  else {
    free(model->input_knot);
    model->input_knot = NULL;
    result = EXIT_FAILURE;
  }
  LIBXS_PREDICT_FREE(scratch, scratch_pool);
  return result;
}


/**
 * Per-dimension extent, which is what internal_libxs_predict_normalize scales
 * by. Releases the rank coordinate and the normalized corpus with it: both are
 * expressed in the normalization this replaces and cannot be carried over.
 */
LIBXS_API_INLINE void internal_libxs_predict_extent(libxs_predict_t* model)
{
  const int m = model->ninputs;
  const int p = model->nentries;
  free(model->input_min); free(model->input_rng);
  free(model->input_knot); model->input_knot = NULL;
  free(model->input_score); model->input_score = NULL;
  free(model->input_sdim); model->input_sdim = NULL;
  model->ncoord = m;
  internal_libxs_predict_normpts_free(model);
  model->input_min = (double*)malloc((size_t)m * sizeof(double));
  model->input_rng = (double*)malloc((size_t)m * sizeof(double));
  if (NULL != model->input_min && NULL != model->input_rng) {
    int i, j;
    /**
     * An absent value must not seed the extent: it compares false against
     * everything, so a NaN in the first entry would leave the whole dimension
     * NaN and silently un-normalize every later comparison on it. A dimension
     * that is absent throughout keeps a zero range, which
     * internal_libxs_predict_normalize already treats as "do not scale".
     */
    for (j = 0; j < m; ++j) {
      model->input_min[j] = HUGE_VAL;
      model->input_rng[j] = -HUGE_VAL;
    }
    /* one pass over the entries rather than one per input: a pass walks every
     * entry's pointer, and the extent does not depend on the order */
    for (i = 0; i < p; ++i) {
      const double* const inputs = model->entries[i].inputs;
      for (j = 0; j < m; ++j) {
        const double v = inputs[j];
        if (LIBXS_NOTNAN(v)) {
          if (v < model->input_min[j]) model->input_min[j] = v;
          if (v > model->input_rng[j]) model->input_rng[j] = v;
        }
      }
    }
    for (j = 0; j < m; ++j) { /* a maximum below the minimum saw no value */
      if (model->input_rng[j] < model->input_min[j]) {
        model->input_min[j] = 0;
        model->input_rng[j] = 0;
      }
      else model->input_rng[j] -= model->input_min[j];
    }
  }
}


/* normalized inputs for every entry; NULL means the partition cannot run */
LIBXS_API_INLINE double* internal_libxs_predict_normpts(libxs_predict_t* model)
{
  const int m = model->ncoord; /* coordinates, not inputs */
  const int p = model->nentries;
  if (NULL == model->norm_pts && 0 < p && 0 < m) {
    model->norm_pts = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)p * (size_t)m * sizeof(double), model->norm_pts_pool);
    if (NULL != model->norm_pts) {
      int i;
      for (i = 0; i < p; ++i) {
        internal_libxs_predict_normalize(model,
          model->entries[i].inputs, model->norm_pts + (size_t)i * m);
      }
    }
  }
  return model->norm_pts;
}


LIBXS_API_INLINE void internal_libxs_predict_normpts_free(libxs_predict_t* model)
{
  LIBXS_PREDICT_FREE(model->norm_pts, model->norm_pts_pool);
  model->norm_pts = NULL;
  model->norm_pts_pool = 0;
}


/**
 * A partition by recursive median, filling model->assignments and returning the
 * number of clusters it found (zero if it could not run).
 *
 * Every alternative here is quadratic in a way this is not. Seeding by farthest
 * point walks the corpus once per centroid and a Lloyd pass compares every entry
 * against every centroid, so both are nentries * nclusters * ninputs, which at
 * the default nclusters = sqrt(nentries) is the nentries^1.5 term that dominated
 * a large build. A median split costs one pass over the node, and the tree is
 * log(nclusters) levels deep, so the whole partition is nentries * log(nclusters).
 * The kd-tree split that LIBXS_PREDICT_HKNN uses sits between the two: it is not
 * quadratic either, but it sorts every dimension at every node to make the leaves
 * pure in the outputs, which is precision a forest does not read.
 */
LIBXS_API_INLINE int internal_libxs_predict_kdpart(libxs_predict_t* model,
  int nclusters)
{
  const int m = model->ncoord; /* coordinates, not inputs */
  const int p = model->nentries;
  const double* pts = internal_libxs_predict_normpts(model);
  int pool_idx = 0, result = 0;
  int* idx = (int*)LIBXS_PREDICT_MALLOC((size_t)p * sizeof(int), pool_idx);
  if (NULL != pts && NULL != idx && 0 < nclusters) {
    libxs_kdtree_config_t config;
    int i;
    for (i = 0; i < p; ++i) idx[i] = i;
    /**
     * Every leaf sits at the same depth, so the count is a power of two and the
     * request is met by rounding up rather than down: asking for the occupancy
     * keeps a cluster at or below the mean the caller asked for. Rounding down
     * instead lets the occupancy grow linearly with the corpus between two
     * powers of two, and the steps that are quadratic in a cluster then grow as
     * the square of the corpus rather than as its 1.5 power.
     */
    config.min_leaf = LIBXS_MAX(p / nclusters, 1);
    config.split = NULL;
    config.ctx = NULL;
    config.nodes = NULL;
    result = libxs_kdtree_partition(pts, idx, p, m, m,
      model->assignments, &config);
  }
  LIBXS_PREDICT_FREE(idx, pool_idx);
  return result;
}


/**
 * The mean of each cluster's members, for a partition that assigned before it
 * knew where the clusters sit (the kd-tree ones; Lloyd carries its centroids
 * along). set_count also stores the member counts. EXIT_FAILURE without scratch.
 */
LIBXS_API_INLINE int internal_libxs_predict_centroids(libxs_predict_t* model,
  internal_libxs_predict_cluster_t* clusters, const int* assign, int nclusters,
  int set_count)
{
  const int p = model->nentries;
  const int m = model->ncoord; /* coordinates, not inputs */
  int counts_pool = 0, norm_pool = 0, i, c, j, result = EXIT_FAILURE;
  int* counts = (int*)LIBXS_PREDICT_MALLOC(
    (size_t)nclusters * sizeof(int), counts_pool);
  double* norm = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)m * sizeof(double), norm_pool);
  if (NULL != counts && NULL != norm) {
    memset(counts, 0, (size_t)nclusters * sizeof(int));
    for (c = 0; c < nclusters; ++c) {
      memset(clusters[c].centroid, 0, (size_t)m * sizeof(double));
    }
    for (i = 0; i < p; ++i) {
      const int ci = assign[i];
      internal_libxs_predict_normalize(model, model->entries[i].inputs, norm);
      for (j = 0; j < m; ++j) clusters[ci].centroid[j] += norm[j];
      ++counts[ci];
    }
    for (c = 0; c < nclusters; ++c) {
      if (0 != set_count) clusters[c].nentries = counts[c];
      if (counts[c] > 0) {
        for (j = 0; j < m; ++j) clusters[c].centroid[j] /= counts[c];
      }
    }
    result = EXIT_SUCCESS;
  }
  LIBXS_PREDICT_FREE(norm, norm_pool);
  LIBXS_PREDICT_FREE(counts, counts_pool);
  return result;
}


/* assignment is split across tasks, moving the centroids is the builder's */
LIBXS_API_INLINE void internal_libxs_predict_kmeans(libxs_barrier_t* barrier,
  libxs_predict_t* model, int nclusters, int tid, int ntasks)
{
  const int m = model->ncoord; /* coordinates, not inputs */
  const int p = model->nentries;
  const int missing = model->has_missing;
  int pool_comp = 0, pool_cnt = 0, pool_dist = 0;
  int pool_dcnt = 0, pool_cen = 0, pool_bnd = 0;
  const double* pts;
  double* centroids;
  double* comp = NULL;
  int* counts = NULL;
  double* dists = NULL;
  int* dcounts = NULL;
  if (0 == tid) {
    /**
     * Built by the builder, not per task: it is one buffer on the model, and
     * tasks racing to create it each fill a copy the others then read.
     */
    internal_libxs_predict_normpts(model);
    LIBXS_ASSERT(NULL == model->norm_cen && NULL == model->norm_bnd);
    model->norm_cen = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)nclusters * (size_t)m * sizeof(double), pool_cen);
    comp = (double*)LIBXS_PREDICT_MALLOC((size_t)nclusters * (size_t)m * sizeof(double), pool_comp);
    counts = (int*)LIBXS_PREDICT_MALLOC((size_t)nclusters * sizeof(int), pool_cnt);
    dists = (double*)LIBXS_PREDICT_MALLOC((size_t)p * sizeof(double), pool_dist);
    /* per-dimension counts: a centroid averages only the values actually present */
    dcounts = (0 == missing) ? NULL : (int*)LIBXS_PREDICT_MALLOC(
      (size_t)nclusters * (size_t)m * sizeof(int), pool_dcnt);
    model->norm_bnd = (double*)LIBXS_PREDICT_MALLOC(((size_t)p * 2
      + (size_t)nclusters * 2 + 1 + (size_t)nclusters * (size_t)m)
      * sizeof(double), pool_bnd);
    model->sync_moved = 0;
    if (NULL == model->norm_cen || NULL == comp || NULL == counts
      || NULL == dists || NULL == model->norm_bnd
      || (0 != missing && NULL == dcounts))
    { /* every task tests norm_cen below, so releasing it declines the step */
      LIBXS_PREDICT_FREE(model->norm_cen, pool_cen);
      model->norm_cen = NULL;
    }
  }
  libxs_barrier_wait(barrier);
  pts = model->norm_pts;
  centroids = model->norm_cen;
  if (NULL != pts && NULL != centroids) {
    int c, i, j, iter;
    if (0 == tid) {
      const size_t seed = (0 == (model->eval_mode & LIBXS_PREDICT_TEMPORAL))
        ? LIBXS_SHUFFLE_INDEX(0, (size_t)p, libxs_coprime2((size_t)p), 0)
        : 0;
      memcpy(centroids, pts + seed * m, (size_t)m * sizeof(double));
      /**
       * Seeding by farthest point walks the corpus once per centroid, which at
       * sqrt(nentries) clusters is a nentries^1.5 term. Seeding cheaply instead
       * is not the saving it looks like: it measured slower
       * to build and twice as slow to evaluate, because the balance the walk
       * produces is what keeps the per-cluster assembly and the neighbour scan
       * cheap. A mode that does not read the partition takes the median tree,
       * see internal_libxs_predict_kdpart.
       */
      for (i = 0; i < p; ++i) dists[i] = DBL_MAX;
      for (c = 1; c < nclusters; ++c) {
        int farthest = 0;
        double maxd = 0;
        for (i = 0; i < p; ++i) {
          const double d = internal_libxs_predict_dist2(
            pts + (size_t)i * m, centroids + (size_t)(c - 1) * m, m, missing);
          /**
           * A NaN distance compares false against everything, so a point that
           * produces one keeps the initial DBL_MAX and is then the farthest point
           * from every centroid there will ever be. Seeding copies it into all of
           * them, Lloyd finds one distinct centroid, and every entry lands in the
           * same cluster: the partition collapses to one and the model still
           * reports success. Such a point is excluded from seeding instead, which
           * costs one candidate centroid and cannot cost the partition.
           */
          if (LIBXS_NOTNAN(d)) {
            if (d < dists[i]) dists[i] = d;
            if (dists[i] > maxd && dists[i] < DBL_MAX) {
              maxd = dists[i];
              farthest = i;
            }
          }
          else dists[i] = 0;
        }
        memcpy(centroids + (size_t)c * m, pts + (size_t)farthest * m,
          (size_t)m * sizeof(double));
      }
    } /* seeding is the builder's: it walks the centroids in order */
    libxs_barrier_wait(barrier);
    /* Lloyd iterations with Kahan-compensated centroid accumulation */
    { const int bounded = (0 == missing); /* an absent value has no drift */
      double* const ub = model->norm_bnd;
      double* const lb = ub + p;
      double* const drift = lb + p;
      double* const sep = drift + nclusters + 1;
      double* const oldcen = sep + nclusters;
      const int maxiter = LIBXS_PREDICT_MAXITER;
      for (iter = 0; iter < maxiter; ++iter) {
        int changed = 0;
        /**
         * Cleared before the pass, not after the verdict: a task that has yet
         * to read the flag sees zero, judges the partition converged, and
         * leaves the loop while the others continue against the rendezvous.
         */
        if (0 == tid) {
          model->sync_moved = 0;
          /* half the way to the nearest other centroid */
          if (0 != bounded) for (c = 0; c < nclusters; ++c) {
            double near = DBL_MAX;
            int c2;
            for (c2 = 0; c2 < nclusters; ++c2) {
              if (c2 != c) {
                const double d = internal_libxs_predict_dist2(
                  centroids + (size_t)c * m, centroids + (size_t)c2 * m,
                  m, missing);
                if (d < near) near = d;
              }
            }
            sep[c] = (DBL_MAX != near) ? (0.5 * sqrt(near)) : 0.0;
          }
        }
        libxs_barrier_wait(barrier);
        for (i = tid; i < p; i += ntasks) {
          const int ai = model->assignments[i];
          int rescan = 1;
          if (0 != bounded && 0 < iter) {
            /* absorb the movement of the previous pass into the bounds */
            double bound = sep[ai];
            ub[i] += drift[ai];
            lb[i] -= drift[nclusters];
            if (lb[i] < 0) lb[i] = 0;
            if (lb[i] > bound) bound = lb[i];
            if (ub[i] <= bound) rescan = 0;
            else { /* tighten before paying for the scan: often enough alone */
              ub[i] = sqrt(internal_libxs_predict_dist2(
                pts + (size_t)i * m, centroids + (size_t)ai * m, m, missing));
              if (ub[i] <= bound) rescan = 0;
            }
          }
          if (0 != rescan) {
            double best = internal_libxs_predict_dist2(
              pts + (size_t)i * m, centroids, m, missing);
            double second = DBL_MAX;
            int bestc = 0;
            for (c = 1; c < nclusters; ++c) {
              const double d = internal_libxs_predict_dist2(
                pts + (size_t)i * m, centroids + (size_t)c * m, m, missing);
              if (d < best) { second = best; best = d; bestc = c; }
              else if (d < second) second = d;
            }
            if (0 != bounded) {
              ub[i] = sqrt(best);
              lb[i] = (DBL_MAX != second) ? sqrt(second) : 0.0;
            }
            if (model->assignments[i] != bestc) {
              model->assignments[i] = bestc;
              changed = 1;
            }
          }
        }
        if (0 != changed) {
          LIBXS_ATOMIC_STORE(&model->sync_moved, 1, LIBXS_ATOMIC_SEQ_CST);
        }
        libxs_barrier_wait(barrier);
        /* one verdict, read by every task after the same rendezvous */
        changed = (int)LIBXS_ATOMIC_LOAD(&model->sync_moved, LIBXS_ATOMIC_SEQ_CST);
        if (0 == changed) iter = maxiter;
        else {
          if (0 == tid) {
            if (0 != bounded) {
              memcpy(oldcen, centroids,
                (size_t)nclusters * (size_t)m * sizeof(double));
            }
            memset(centroids, 0, (size_t)nclusters * (size_t)m * sizeof(double));
            memset(comp, 0, (size_t)nclusters * (size_t)m * sizeof(double));
            memset(counts, 0, (size_t)nclusters * sizeof(int));
            if (0 != missing) {
              memset(dcounts, 0, (size_t)nclusters * (size_t)m * sizeof(int));
            }
            for (i = 0; i < p; ++i) {
              const int ci = model->assignments[i];
              double* cen = centroids + (size_t)ci * m;
              double* cmp = comp + (size_t)ci * m;
              for (j = 0; j < m; ++j) {
                const double v = pts[(size_t)i * m + j];
                if (0 == missing) {
                  libxs_kahan_sum(v, &cen[j], &cmp[j]);
                }
                else if (LIBXS_NOTNAN(v)) {
                  libxs_kahan_sum(v, &cen[j], &cmp[j]);
                  ++dcounts[(size_t)ci * m + j];
                }
              }
              ++counts[ci];
            }
            for (c = 0; c < nclusters; ++c) {
              if (0 < counts[c]) {
                double* cen = centroids + (size_t)c * m;
                if (0 == missing) {
                  for (j = 0; j < m; ++j) cen[j] /= counts[c];
                }
                else for (j = 0; j < m; ++j) {
                  const int n = dcounts[(size_t)c * m + j];
                  /* absent throughout the cluster: the centroid has no value here,
                   * and saying so lets the distance omit it rather than read a 0 */
                  cen[j] = (0 < n) ? (cen[j] / n)
                    : internal_libxs_predict_absent();
                }
              }
            }
            if (0 != bounded) {
              double maxd = 0;
              for (c = 0; c < nclusters; ++c) {
                const double d = sqrt(internal_libxs_predict_dist2(
                  centroids + (size_t)c * m, oldcen + (size_t)c * m, m, missing));
                drift[c] = d;
                if (d > maxd) maxd = d;
              }
              drift[nclusters] = maxd;
            }
          } /* moving the centroids is the builder's */
          libxs_barrier_wait(barrier);
        }
      }
    } /* end of the bounded assignment */
    if (0 == tid) for (c = 0; c < nclusters; ++c) {
      memcpy(model->clusters[c].centroid, centroids + (size_t)c * m, (size_t)m * sizeof(double));
    }
  }
  if (0 == tid) {
    LIBXS_PREDICT_FREE(dcounts, pool_dcnt);
    LIBXS_PREDICT_FREE(dists, pool_dist);
    LIBXS_PREDICT_FREE(comp, pool_comp);
    LIBXS_PREDICT_FREE(counts, pool_cnt);
    LIBXS_PREDICT_FREE(model->norm_cen, pool_cen);
    model->norm_cen = NULL;
    LIBXS_PREDICT_FREE(model->norm_bnd, pool_bnd);
    model->norm_bnd = NULL;
  }
  /* the partition is complete for every task, not just the one that closed it */
  libxs_barrier_wait(barrier);
}


LIBXS_API_INLINE double internal_libxs_predict_local_error(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  int pos, int output_j)
{
  double result = cl->errors[output_j];
  const int nc = cl->nentries;
  const int radius = LIBXS_MIN(LIBXS_PREDICT_LOCAL_RADIUS, nc / 2);
  if (radius >= 2 && NULL != model->entries && NULL != cl->sorted_idx) {
    const int lo = LIBXS_MAX(pos - radius, 0);
    const int hi = LIBXS_MIN(pos + radius, nc - 1);
    const int len = hi - lo + 1;
    if (len >= 3) {
      double local[2 * LIBXS_PREDICT_LOCAL_RADIUS + 1];
      libxs_fprint_t fp;
      const size_t shape = (size_t)len;
      int k;
      for (k = 0; k < len; ++k) {
        local[k] = model->entries[cl->sorted_idx[lo + k]].outputs[output_j];
      }
      if (EXIT_SUCCESS == libxs_fprint(&fp, LIBXS_DATATYPE_F64, local,
        1, &shape, NULL, LIBXS_MIN(2, len - 1), 0, 0, 0))
      {
        const double raw1 = libxs_fprint_raw(&fp, 1, fp.linf[1]);
        result = LIBXS_MIN(result, raw1);
      }
    }
  }
  return result;
}


LIBXS_API_INLINE double internal_libxs_predict_position(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  const double* inputs)
{
  const int nc = cl->nentries;
  const int m = model->ncoord; /* coordinates, not inputs */
  /* linear scan: clusters are small (sqrt(P) entries typically) */
  double best = DBL_MAX;
  int best_k = 0, k;
  for (k = 0; k < nc; ++k) {
    const double d = internal_libxs_predict_dist2(inputs,
      cl->kd_pts + (size_t)k * m, m, model->has_missing);
    if (d < best) { best = d; best_k = k; }
  }
  return (double)best_k;
}


LIBXS_API_INLINE void internal_libxs_predict_lsq_fit(
  const double* y, int nc, int order, double* coeffs, double* error)
{
  const int m = order + 1;
  double a[(LIBXS_FPRINT_MAXORDER + 1) * (LIBXS_FPRINT_MAXORDER + 1)];
  double g[LIBXS_FPRINT_MAXORDER + 1];
  int i, p, q;
  for (p = 0; p < m; ++p) {
    g[p] = 0;
    for (q = 0; q < m; ++q) a[p * m + q] = 0;
  }
  for (i = 0; i < nc; ++i) {
    double phi[LIBXS_FPRINT_MAXORDER + 1];
    for (p = 0; p < m; ++p) phi[p] = libxs_binom((double)i, p);
    for (p = 0; p < m; ++p) {
      g[p] += phi[p] * y[i];
      for (q = 0; q < m; ++q) a[p * m + q] += phi[p] * phi[q];
    }
  }
  for (p = 0; p < m; ++p) {
    int piv = p;
    for (q = p + 1; q < m; ++q) {
      if (LIBXS_FABS(a[q * m + p]) > LIBXS_FABS(a[piv * m + p])) piv = q;
    }
    if (piv != p) {
      for (q = 0; q < m; ++q) {
        const double t = a[p * m + q];
        a[p * m + q] = a[piv * m + q];
        a[piv * m + q] = t;
      }
      { const double t = g[p]; g[p] = g[piv]; g[piv] = t; }
    }
    { const double d = a[p * m + p];
      if (LIBXS_FABS(d) > 1e-300) {
        for (q = p + 1; q < m; ++q) {
          const double f = a[q * m + p] / d;
          for (i = p; i < m; ++i) a[q * m + i] -= f * a[p * m + i];
          g[q] -= f * g[p];
        }
      }
    }
  }
  for (p = m - 1; p >= 0; --p) {
    double s = g[p];
    for (q = p + 1; q < m; ++q) s -= a[p * m + q] * coeffs[q];
    coeffs[p] = (LIBXS_FABS(a[p * m + p]) > 1e-300) ? s / a[p * m + p] : 0;
  }
  { double emax = 0;
    for (i = 0; i < nc; ++i) {
      double pred = 0, r;
      int k;
      for (k = 0; k < m; ++k) pred += coeffs[k] * libxs_binom((double)i, k);
      r = pred - y[i];
      if (r < 0) r = -r;
      if (r > emax) emax = r;
    }
    *error = emax;
  }
}


/**
 * What a blend of a temporal model weighs its clusters by: the mean of the
 * outputs' fit errors. Derived from what a file holds, so it is taken after a
 * refit and again after a load: left at zero there, a loaded model blended
 * with other weights than the one it was saved from.
 */
LIBXS_API_INLINE void internal_libxs_predict_cluster_sig(
  internal_libxs_predict_cluster_t* cl, int n)
{
  double sum = 0;
  int j;
  for (j = 0; j < n && NULL != cl->errors; ++j) sum += cl->errors[j];
  cl->fprint_sig = (0 < n) ? (sum / n) : 0.0;
}


LIBXS_API_INLINE void internal_libxs_predict_cluster_refit(
  internal_libxs_predict_cluster_t* cl, int n, int use_fprint, const int discrete[])
{
  const int nc = cl->nentries;
  const int ndistinct_thresh = (int)(sqrt((double)nc) + 0.5);
  int j, k;
  int buf_pool = 0;
  double* buf = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)nc * sizeof(double), buf_pool);
  if (NULL != buf) {
    for (j = 0; j < n; ++j) {
      int ndistinct = 0, d;
      double prev, fnoise = 0;
      for (k = 0; k < nc; ++k) buf[k] = cl->raw_outputs[(size_t)k * n + j];
      libxs_sort(buf, nc, sizeof(double), libxs_cmp_f64, NULL);
      prev = buf[0]; ndistinct = 1;
      for (k = 1; k < nc; ++k) {
        if (buf[k] != prev) { ++ndistinct; prev = buf[k]; }
      }
      cl->ndistinct[j] = ndistinct;
      for (k = 0; k < nc; ++k) buf[k] = cl->raw_outputs[(size_t)k * n + j];
      if (0 != use_fprint) {
        const size_t shape = (size_t)nc;
        const size_t stride = (size_t)n;
        libxs_fprint_t fp;
        int decay_order = 0;
        libxs_fprint(&fp, LIBXS_DATATYPE_F64, cl->raw_outputs + j,
          1, &shape, &stride, LIBXS_FPRINT_MAXORDER, 0, 0, 0);
        cl->order[j] = cl->maxorder;
        cl->interpolated[j] = 0;
        if (0 < fp.l2[0]) {
          for (d = 1; d <= fp.order; ++d) {
            if (fp.l2[d] < fp.l2[d - 1]) ++decay_order;
            else d = fp.order + 1;
          }
          fnoise = fp.l2[decay_order] / fp.l2[0];
        }
        if (ndistinct <= ndistinct_thresh || decay_order < 2) {
          cl->mode[j] = 1;
        }
        else {
          cl->mode[j] = 0;
          cl->interpolated[j] = 1;
          cl->order[j] = LIBXS_MIN(decay_order, cl->maxorder);
        }
      }
      else {
        if (ndistinct <= ndistinct_thresh) {
          cl->mode[j] = 1;
          cl->interpolated[j] = 0;
        }
      }
      if (NULL != discrete && 0 != discrete[j]) {
        cl->mode[j] = LIBXS_PREDICT_MODE_DISCRETE;
        cl->interpolated[j] = 0;
      }
      { const int trunc_order = LIBXS_MIN(cl->order[j], cl->maxorder);
        double* cj = cl->coeffs + (size_t)j * (cl->maxorder + 1);
        const int use_lsq = (0 == cl->mode[j])
          && (fnoise > LIBXS_PREDICT_LSQ_NOISE)
          && (nc >= LIBXS_PREDICT_LSQ_MINRATIO * (trunc_order + 1));
        cl->order[j] = LIBXS_MIN(trunc_order, nc - 1);
        if (0 != use_lsq) {
          internal_libxs_predict_lsq_fit(buf, nc, cl->order[j], cj,
            &cl->errors[j]);
        }
        else {
          cj[0] = buf[0];
          for (d = 1; d <= cl->order[j] && d < nc; ++d) {
            for (k = 0; k < nc - d; ++k) buf[k] = buf[k + 1] - buf[k];
            cj[d] = buf[0];
          }
          if (cl->order[j] < nc - 1) {
            double emax = 0;
            for (k = 0; k < nc - cl->order[j] - 1; ++k) {
              buf[k] = buf[k + 1] - buf[k];
            }
            for (k = 0; k < nc - cl->order[j] - 1; ++k) {
              const double a = buf[k] < 0 ? -buf[k] : buf[k];
              if (a > emax) emax = a;
            }
            cl->errors[j] = emax;
          }
          else {
            cl->errors[j] = 0;
          }
        }
        if (NULL != cl->out_rms && 0 == cl->mode[j]) {
          const int od = cl->order[j];
          double sse = 0;
          int ki;
          for (ki = 0; ki < nc; ++ki) {
            double pred = 0, actual, res;
            int di;
            for (di = 0; di <= od; ++di) {
              pred += cj[di] * libxs_binom((double)ki, di);
            }
            actual = cl->raw_outputs[(size_t)ki * n + j];
            res = pred - actual;
            sse += res * res;
          }
          cl->out_rms[j] = sqrt(sse / nc);
        }
      }
    }
    LIBXS_PREDICT_FREE(buf, buf_pool);
  }
  { int nclassify = 0;
    for (j = 0; j < n; ++j) nclassify += cl->mode[j];
    internal_libxs_predict_cluster_sig(cl, n);
    cl->k_eff = (nclassify > n / 2)
      ? LIBXS_MIN(LIBXS_MAX(5, nc / 3), LIBXS_PREDICT_KNN)
      : LIBXS_MIN(LIBXS_MAX(3, (int)(sqrt((double)nc) + 0.5)),
          LIBXS_PREDICT_KNN);
  }
}


LIBXS_API_INLINE double internal_libxs_predict_quantile_z(double q)
{
  const double p = 1.0 - q;
  const double t = sqrt(-2.0 * log(1.0 - p));
  const double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
  const double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
  return t - (c0 + c1 * t + c2 * t * t)
    / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t);
}


LIBXS_API_INLINE double internal_libxs_predict_coverage(
  int nentries, int total_entries, int nclusters)
{
  const double expected = (double)total_entries / nclusters;
  const double ratio = (expected > 0) ? (double)nentries / expected : 1.0;
  return ratio < 1.0 ? ratio : 1.0;
}


/**
 * Squared distance restricted to a window view: the full distance less the
 * coordinates the view does not read. Subtracting the terms is what a zero
 * weight would have done, and it needs no second copy of the points.
 */
LIBXS_API_INLINE double internal_libxs_predict_viewdist2(const double* a,
  const double* b, int m, const internal_libxs_predict_view_t* view,
  int missing)
{
  double result;
  if (NULL != view && NULL != view->fac) {
    int i, used = 0;
    result = 0;
    for (i = 0; i < m; ++i) {
      if (0 == missing || (LIBXS_NOTNAN(a[i]) && LIBXS_NOTNAN(b[i]))) {
        const double d = a[i] - b[i];
        result += view->fac[i] * d * d;
        ++used;
      }
    }
    /* as internal_libxs_predict_dist2 scales what it could read */
    if (0 != missing) result = (0 < used) ? (result * m / used) : (double)m;
  }
  else {
    result = internal_libxs_predict_dist2(a, b, m, missing);
    if (NULL != view && view->w < view->full && 0 < view->s) {
      int si, li;
      for (si = 0; si < view->s; ++si) {
        for (li = 0; li < view->full - view->w; ++li) {
          const int c = si * view->full + li;
          const double d = a[c] - b[c];
          result -= d * d;
        }
      }
      if (0 > result) result = 0;
    }
  }
  return result;
}


/**
 * The view output j votes through: the caller's window view where there is one,
 * else the output's focus (store receives it), else NULL. A series has window
 * views and no focus, so the two never meet.
 */
LIBXS_API_INLINE const internal_libxs_predict_view_t* internal_libxs_predict_oview(
  const libxs_predict_t* model, int j, const internal_libxs_predict_view_t* view,
  internal_libxs_predict_view_t* store)
{
  const internal_libxs_predict_view_t* result = view;
  if (NULL == view && NULL != model && NULL != model->focus_fac
    && NULL != model->focus_mask && 0 != model->focus_mask[j])
  {
    store->w = 0;
    store->s = 0;
    store->full = 0;
    store->fac = model->focus_fac + (size_t)j * model->ncoord;
    result = store;
  }
  return result;
}


/**
 * How deep this output reads its neighbourhood. k_eff sizes the caller's arrays
 * and on a loaded model comes from a file byte, so the bound is clamped here
 * rather than assumed: the loaders reject an out-of-range value, but keeping the
 * clamp in one place means no caller can exceed the arrays whatever it passed,
 * and the grouping that shares a scan derives the same number as the scan.
 */
LIBXS_API_INLINE int internal_libxs_predict_depth(
  const internal_libxs_predict_cluster_t* cl, int output_j)
{
  const int kreq = (NULL != cl->k_out) ? cl->k_out[output_j] : cl->k_eff;
  return (kreq < LIBXS_PREDICT_KNN)
    ? ((0 < kreq) ? kreq : 1) : LIBXS_PREDICT_KNN;
}


/**
 * Non-zero if a distance of zero means the same inputs, which is what lets an
 * exact match answer for its neighbourhood. A score folds an input's ranks, so
 * that two ranks can take one score, and a zero weight drops its input: under
 * either, distinct inputs coincide, and a match must also carry the query's
 * input hash.
 */
LIBXS_API_INLINE int internal_libxs_predict_coincide(const libxs_predict_t* model)
{
  int result = (NULL == model->input_score) ? 1 : 0, i;
  for (i = 0; i < model->ninputs && 0 != result && NULL != model->weights; ++i) {
    if (0 == model->weights[i]) result = 0;
  }
  return result;
}


/**
 * The bits a value hashes and compares by: zero has one sign and an absent value
 * one pattern. Decided on the bits, as a fast floating-point model may fold a
 * comparison that tells -0 from 0 or a NaN from a number.
 */
LIBXS_API_INLINE uint64_t internal_libxs_predict_canon(double value)
{
  uint64_t result;
  memcpy(&result, &value, sizeof(result));
  if (0 == (result << 1)) result = 0;
  else if (0x7FF0000000000000uLL < (result & 0x7FFFFFFFFFFFFFFFuLL)) {
    result = 0x7FF8000000000000uLL;
  }
  return result;
}


/** Hash of m inputs (libxs_hash64): inputs that compare equal hash equal. */
LIBXS_API_INLINE uint64_t internal_libxs_predict_ihash(const double* inputs, int m)
{
  uint64_t result = 0;
  int i;
  for (i = 0; i < m; ++i) {
    const uint64_t bits = internal_libxs_predict_canon(inputs[i]);
    result = libxs_hash64(&bits, sizeof(bits), result);
  }
  return result;
}


/* the input hashes of a built cluster, wherever internal_libxs_predict_coincide asks for them */
LIBXS_API_INLINE int internal_libxs_predict_cluster_ihash(const libxs_predict_t* model,
  internal_libxs_predict_cluster_t* cl)
{
  int result = EXIT_SUCCESS, k;
  free(cl->ihash);
  cl->ihash = NULL;
  if (0 == internal_libxs_predict_coincide(model) && 0 < cl->nentries
    && NULL != cl->sorted_idx && NULL != model->entries)
  {
    cl->ihash = (uint64_t*)malloc((size_t)cl->nentries * sizeof(uint64_t));
    if (NULL != cl->ihash) {
      for (k = 0; k < cl->nentries; ++k) {
        cl->ihash[k] = internal_libxs_predict_ihash(
          model->entries[cl->sorted_idx[k]].inputs, model->ninputs);
      }
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


/* the hash an exact match of stored entry e must carry, NULL where its distance says enough */
LIBXS_API_INLINE const uint64_t* internal_libxs_predict_ehash(const libxs_predict_t* model,
  const internal_libxs_predict_cluster_t* cl, int e)
{
  return (0 == internal_libxs_predict_coincide(model) && NULL != cl->ihash)
    ? (cl->ihash + e) : NULL;
}


/**
 * The local evidence a query draws on for one output: the k nearest neighbors
 * within the cluster, their output values and distances, plus whether the query
 * coincides with a stored point. Every scoring rule in this file reads this
 * same object - the kNN vote reduces it to a winner, a probability reads it at
 * an arbitrary value - so the scan lives here once rather than being repeated
 * per rule, where the per-output group filter and recency weighting would have
 * to be kept in step by hand.
 */
LIBXS_API_INLINE void internal_libxs_predict_evidence(
  const internal_libxs_predict_cluster_t* cl,
  int m, const double* inputs, int output_j, int nouts,
  int extrapolate, int skip_local, const char* skip_set,
  const int* po_groups, int query_group,
  double* candidates, double* dists, int* out_nfound,
  int* out_exact, int* out_settled, double* out_best,
  const internal_libxs_predict_view_t* view, int missing, const uint64_t* qhash,
  double* out_iw, int* out_idx, int* out_exact_idx, int depth)
{
  const double* kd_pts = cl->kd_pts;
  const int nc = cl->nentries;
  /* the output's own count unless the caller asks for a deeper scan */
  const int k = (0 < depth) ? LIBXS_MIN(depth, LIBXS_PREDICT_KNN)
    : internal_libxs_predict_depth(cl, output_j);
  int nfound = 0, exact = 0, settled = 0, i, max_idx = 0, ntie = 0;
  double tie_d = -1;
  /* recency weighting needs sorted_idx, which a loaded flat model lacks */
  if (NULL == cl->sorted_idx) extrapolate = 0;
  if (0 != extrapolate) {
    for (i = 0; i < nc; ++i) {
      if (cl->sorted_idx[i] > max_idx) max_idx = cl->sorted_idx[i];
    }
  }
  for (i = 0; i < nc; ++i) {
    double d2;
    if (i == skip_local) continue;
    if (NULL != skip_set && 0 != skip_set[i]) continue;
    /* a view reads only the most recent lags of each series, and keeps the
     * corpus, the partition and the neighbor index shared */
    d2 = internal_libxs_predict_viewdist2(inputs, kd_pts + (size_t)i * m, m,
      view, missing);
    if (0 != extrapolate && max_idx > 0) {
      const double age = 1.0 - (double)cl->sorted_idx[i] / (double)max_idx;
      d2 *= 1.0 + 0.5 * age;
    }
    if (NULL != po_groups && NULL != cl->sorted_idx && query_group >= 0
      && po_groups[cl->sorted_idx[i]] != query_group)
    {
      continue;
    }
    /**
     * An exact match is authoritative for the value wherever the scan finds it,
     * not only when it happens to be admitted first, and only where it is one:
     * given qhash, a point at distance zero must also have the query's inputs
     * (internal_libxs_predict_coincide). A cluster without hashes, as a file
     * written before them carries, keeps the distance as its only test.
     */
    if (0.0 == d2 && 0 == exact
      && (NULL == qhash || NULL == cl->ihash || *qhash == cl->ihash[i]))
    {
      *out_best = cl->raw_outputs[(size_t)i * nouts + output_j];
      if (NULL != out_exact_idx) *out_exact_idx = i;
      exact = 1;
    }
    if (nfound < k) {
      candidates[nfound] = cl->raw_outputs[(size_t)i * nouts + output_j];
      dists[nfound] = sqrt(d2);
      if (NULL != out_iw) {
        out_iw[nfound] = (NULL != cl->eweight) ? cl->eweight[i] : 1.0;
      }
      if (NULL != out_idx) out_idx[nfound] = i;
      ++nfound;
    }
    else {
      const double d = sqrt(d2);
      int worst = 0, slot = -1, wi;
      for (wi = 1; wi < nfound; ++wi) {
        if (dists[wi] > dists[worst]) worst = wi;
      }
      if (d < dists[worst]) slot = worst;
      else if (d == dists[worst]) {
        /**
         * A tie at the farthest kept distance. The members there are kept as a
         * uniform sample of every point tied so far (reservoir sampling, drawn
         * from the point's index so a scan repeats), not as the first scanned:
         * the storage order makes those neighbours of each other, and where a
         * coordinate lumps inputs together they agreed whatever the rest held.
         */
        int nat = 0;
        for (wi = 0; wi < nfound; ++wi) nat += (dists[wi] == d) ? 1 : 0;
        if (d != tie_d) {
          tie_d = d;
          ntie = nat;
        }
        ++ntie;
        { int r = (int)(libxs_hash64(&i, sizeof(i), (uint64_t)ntie) % (uint64_t)ntie);
          for (wi = 0; wi < nfound && r < nat && 0 > slot; ++wi) {
            if (dists[wi] == d && 0 == r--) slot = wi;
          }
        }
      }
      if (0 <= slot) {
        candidates[slot] = cl->raw_outputs[(size_t)i * nouts + output_j];
        dists[slot] = d;
        if (NULL != out_iw) {
          out_iw[slot] = (NULL != cl->eweight) ? cl->eweight[i] : 1.0;
        }
        if (NULL != out_idx) out_idx[slot] = i;
      }
    }
  }
  /**
   * Whether the match also settles the spread depends on who asks, not on the
   * match. A query coinciding with a stored point is answered by it, so the
   * answer has no spread; leaving one pulled a verbatim answer toward the
   * cluster mean (the variance shrink in eval), which got 40 of 1071 attested
   * rows of a GPU-tuning table wrong. A stored entry scored with itself held out -
   * compression, the build-time trials - asks whether its neighbourhood
   * reproduces it, and a duplicate is part of that neighbourhood rather than a
   * verdict: settling there zeroed the variance the compression criterion keeps
   * duplicates by, and crystal fell from 68.3% to 41.2%. The flag used to be
   * "the first point scanned is at distance zero", which fell between the two
   * by scan order: crystal+compress scored 74.1% with it, 74.2% with this, and
   * 71.1% when every match settled.
   */
  settled = (0 != exact && 0 > skip_local && NULL == skip_set) ? 1 : 0;
  *out_nfound = nfound;
  *out_exact = exact;
  *out_settled = settled;
}


LIBXS_API_INLINE int internal_libxs_predict_central(
  const libxs_predict_t* model, int output_j)
{
  int result = model->central;
  if (0 >= result) {
    result = (NULL != model->central_out && 0 <= output_j
      && output_j < model->noutputs) ? model->central_out[output_j] : 0;
  }
  /* 2 selects the mean explicitly; the vote only tests for non-zero. */
  return (2 != result) ? result : 0;
}


/* Releases the search trees of the focused views. */
LIBXS_API_INLINE void internal_libxs_predict_ftree_free(libxs_predict_t* model)
{
  int t;
  for (t = 0; t < model->nftree && NULL != model->ftree; ++t) {
    free(model->ftree[t].pts);
    free(model->ftree[t].idx);
    free(model->ftree[t].cluster);
    free(model->ftree[t].entry);
    free(model->ftree[t].dims);
  }
  free(model->ftree);
  model->ftree = NULL;
  model->nftree = 0;
}


/**
 * Builds one search tree per distinct focus over the clusters as they stand:
 * at the end of a build and after a load, never on a first query, which would
 * make scoring write to shared state. EXIT_FAILURE leaves no tree, and the
 * scan of the clusters answers as it does for a view without one.
 *
 * Equal distances order by point number, so the numbers must not follow the
 * storage order: stored neighbours are neighbours of each other, and where a
 * coordinate lumps inputs together the first stored agreed whatever the rest
 * held. Stepping through the storage by a stride coprime to the count (about
 * 0.618 of it) spreads consecutive numbers across the whole corpus.
 */
LIBXS_API_INLINE int internal_libxs_predict_ftree_build(libxs_predict_t* model)
{
  const int n = model->noutputs, m = model->ncoord;
  int result = EXIT_SUCCESS, np = 0, nt = 0, c, j, jj;
  internal_libxs_predict_ftree_free(model);
  if (NULL != model->focus_fac && NULL != model->focus_mask
    && NULL != model->clusters && 0 == model->has_missing
    && 0 == (model->eval_mode & LIBXS_PREDICT_TEMPORAL))
  {
    int usable = 1;
    for (c = 0; c < model->nclusters; ++c) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      if (0 < cl->nentries && (NULL == cl->kd_pts || NULL == cl->raw_outputs)) {
        usable = 0;
      }
      np += cl->nentries;
    }
    for (j = 0; j < n && 0 != usable; ++j) {
      int first = (0 != model->focus_mask[j]) ? 1 : 0;
      for (jj = 0; jj < j; ++jj) {
        if (model->focus_mask[jj] == model->focus_mask[j]) first = 0;
      }
      nt += first;
    }
  }
  if (0 < np && 0 < nt) {
    uint64_t stride = (uint64_t)(0.6180339887498949 * np) | 1;
    uint64_t a = stride, b = (uint64_t)np;
    while (0 != b) { /* the next odd stride that shares no factor with np */
      const uint64_t r = a % b;
      a = b;
      b = r;
      if (0 == b && 1 != a) {
        stride += 2;
        a = stride;
        b = (uint64_t)np;
      }
    }
    model->ftree = (internal_libxs_predict_ftree_t*)calloc((size_t)nt,
      sizeof(internal_libxs_predict_ftree_t));
    if (NULL == model->ftree) result = EXIT_FAILURE;
    for (j = 0; j < n && EXIT_SUCCESS == result; ++j) {
      const double* const fac = model->focus_fac + (size_t)j * m;
      int first = (0 != model->focus_mask[j]) ? 1 : 0, nd = 0, i;
      for (jj = 0; jj < j; ++jj) {
        if (model->focus_mask[jj] == model->focus_mask[j]) first = 0;
      }
      for (i = 0; i < m; ++i) nd += (1.0 <= fac[i]) ? 1 : 0;
      if (0 != first && 0 < nd) {
        internal_libxs_predict_ftree_t* const tree = &model->ftree[model->nftree++];
        tree->mask = model->focus_mask[j];
        tree->np = np;
        tree->nd = nd;
        tree->pts = (double*)malloc((size_t)np * nd * sizeof(double));
        tree->idx = (int*)malloc((size_t)np * sizeof(int));
        tree->cluster = (int*)malloc((size_t)np * sizeof(int));
        tree->entry = (int*)malloc((size_t)np * sizeof(int));
        tree->dims = (int*)malloc((size_t)nd * sizeof(int));
        if (NULL != tree->pts && NULL != tree->idx && NULL != tree->cluster
          && NULL != tree->entry && NULL != tree->dims)
        {
          uint64_t at = 0;
          int e, t;
          for (i = 0, t = 0; i < m; ++i) {
            if (1.0 <= fac[i]) tree->dims[t++] = i;
          }
          for (c = 0; c < model->nclusters; ++c) {
            const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
            for (e = 0; e < cl->nentries; ++e, ++at) {
              const int point = (int)((at * stride) % (uint64_t)np);
              tree->cluster[point] = c;
              tree->entry[point] = e;
              for (t = 0; t < nd; ++t) {
                tree->pts[(size_t)point * nd + t]
                  = cl->kd_pts[(size_t)e * m + tree->dims[t]];
              }
            }
          }
          for (i = 0; i < np; ++i) tree->idx[i] = i;
          libxs_kdtree_build(tree->pts, tree->idx, np, nd, nd, NULL);
        }
        else result = EXIT_FAILURE;
      }
    }
    if (EXIT_SUCCESS != result) internal_libxs_predict_ftree_free(model);
  }
  return result;
}


/* The tree of the focus output j votes through; NULL where the view is not that focus or has no tree. */
LIBXS_API_INLINE const internal_libxs_predict_ftree_t* internal_libxs_predict_ftree_of(
  const libxs_predict_t* model, const internal_libxs_predict_view_t* view, int j)
{
  const internal_libxs_predict_ftree_t* result = NULL;
  if (NULL != view && NULL != view->fac && NULL != model->ftree
    && NULL != model->focus_fac && NULL != model->focus_mask
    && 0 <= j && j < model->noutputs
    && view->fac == model->focus_fac + (size_t)j * model->ncoord)
  {
    int t;
    for (t = 0; t < model->nftree && NULL == result; ++t) {
      if (model->ftree[t].mask == model->focus_mask[j]) result = &model->ftree[t];
    }
  }
  return result;
}


/* libxs_kdtree_visit_t: keeps the k nearest by the view, and bounds the walk by the k-th once it has them */
LIBXS_API_INLINE double internal_libxs_predict_ftree_visit(int point,
  double max_dist2, void* ctx)
{
  internal_libxs_predict_fquery_t* const q = (internal_libxs_predict_fquery_t*)ctx;
  const internal_libxs_predict_cluster_t* const cl
    = &q->model->clusters[q->tree->cluster[point]];
  const int m = q->model->ncoord;
  const double d2 = internal_libxs_predict_viewdist2(q->inputs,
    cl->kd_pts + (size_t)q->tree->entry[point] * m, m, q->view, 0);
  double result = max_dist2;
  if (q->count < q->k || d2 < q->d2[q->count - 1]
    || (d2 == q->d2[q->count - 1] && point < q->point[q->count - 1]))
  {
    int at = (q->count < q->k) ? q->count++ : (q->k - 1);
    while (0 < at && (q->d2[at - 1] > d2
      || (q->d2[at - 1] == d2 && q->point[at - 1] > point)))
    {
      q->d2[at] = q->d2[at - 1];
      q->point[at] = q->point[at - 1];
      --at;
    }
    q->d2[at] = d2;
    q->point[at] = point;
  }
  if (q->count == q->k) result = q->d2[q->k - 1];
  return result;
}


/**
 * The corpus's k nearest by a focus, from its tree, in the form the scan of
 * cluster c leaves them: values of output_j, distances, weights, and where
 * each neighbour is stored (cls -1: cluster c). Returns how many, 0 where the
 * tree could not be searched.
 */
LIBXS_API_INLINE int internal_libxs_predict_ftree_gather(const libxs_predict_t* model,
  const internal_libxs_predict_ftree_t* tree,
  const internal_libxs_predict_view_t* view, const double* inputs, int c,
  int output_j, int nouts, int k, double* candidates, double* dists,
  double* iw, int* idx, int* cls)
{
  int result = 0, q_pool = 0, t;
  double* const query = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)tree->nd * sizeof(double), q_pool);
  if (NULL != query) {
    internal_libxs_predict_fquery_t fq;
    fq.model = model;
    fq.tree = tree;
    fq.view = view;
    fq.inputs = inputs;
    fq.k = LIBXS_MIN(k, LIBXS_PREDICT_KNN);
    fq.count = 0;
    for (t = 0; t < tree->nd; ++t) query[t] = inputs[tree->dims[t]];
    libxs_kdtree_visit(tree->pts, tree->idx, tree->np, tree->nd, tree->nd,
      query, DBL_MAX, internal_libxs_predict_ftree_visit, &fq);
    for (t = 0; t < fq.count; ++t) {
      const int pc = tree->cluster[fq.point[t]], pe = tree->entry[fq.point[t]];
      const internal_libxs_predict_cluster_t* const src = &model->clusters[pc];
      candidates[t] = src->raw_outputs[(size_t)pe * nouts + output_j];
      dists[t] = sqrt(fq.d2[t]);
      iw[t] = (NULL != src->eweight) ? src->eweight[pe] : 1.0;
      idx[t] = pe;
      cls[t] = (pc != c) ? pc : -1;
    }
    result = fq.count;
  }
  LIBXS_PREDICT_FREE(query, q_pool);
  return result;
}


/* Whether a series query searches the whole series (LIBXS_PREDICT_GLOBAL=0: its cluster). */
LIBXS_API_INLINE int internal_libxs_predict_global(void)
{
  static int env = -1; /* not read yet */
  if (0 > env) {
    const char* const value = getenv("LIBXS_PREDICT_GLOBAL");
    env = (NULL != value) ? ((0 != atoi(value)) ? 1 : 0) : 1;
  }
  return env;
}


/**
 * Gathers into g the nearest windows of the whole series to the cap. Clusters
 * are visited nearest bound first (the centroid's distance minus the radius),
 * and the scan stops where no cluster left can hold a nearer window: the
 * recency factor only lengthens a distance, so the bound holds through it. The
 * age is one over the series, the newest window of any cluster being age zero.
 */
LIBXS_API_INLINE void internal_libxs_predict_gscan(const libxs_predict_t* model,
  int m, const double* inputs, const internal_libxs_predict_view_t* view,
  int extrapolate, internal_libxs_predict_gscan_t* g)
{
  const int nc = model->nclusters, k = LIBXS_PREDICT_KNN;
  int lb_pool = 0, ord_pool = 0, gmax = 0, o, oi, e, t;
  double* lb = (double*)LIBXS_PREDICT_MALLOC((size_t)nc * sizeof(double), lb_pool);
  int* ord = (int*)LIBXS_PREDICT_MALLOC((size_t)nc * sizeof(int), ord_pool);
  g->inputs = inputs;
  g->view = view;
  g->fac = (NULL != view) ? view->fac : NULL;
  g->extrapolate = extrapolate;
  g->nfound = -1;
  g->ntot = 0;
  for (o = 0; o < nc; ++o) {
    const internal_libxs_predict_cluster_t* cl = &model->clusters[o];
    g->ntot += cl->nentries;
    for (e = 0; e < cl->nentries && NULL != cl->sorted_idx; ++e) {
      if (cl->sorted_idx[e] > gmax) gmax = cl->sorted_idx[e];
    }
  }
  if (NULL != lb && NULL != ord) {
    g->nfound = 0;
    for (o = 0; o < nc; ++o) {
      int at = o;
      lb[o] = sqrt(internal_libxs_predict_viewdist2(inputs,
        model->clusters[o].centroid, m, view, 0)) - model->clusters[o].dmax;
      while (0 < at && lb[ord[at - 1]] > lb[o]) {
        ord[at] = ord[at - 1];
        --at;
      }
      ord[at] = o;
    }
    for (oi = 0; oi < nc; ++oi) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[ord[oi]];
      if (k == g->nfound && 0 < lb[ord[oi]] && lb[ord[oi]] * lb[ord[oi]] >= g->d[k - 1]) break;
      for (e = 0; e < cl->nentries; ++e) {
        double d2 = internal_libxs_predict_viewdist2(inputs,
          cl->kd_pts + (size_t)e * m, m, view, 0);
        int at;
        if (0 != extrapolate && NULL != cl->sorted_idx && 0 < gmax) {
          d2 *= 1.0 + 0.5 * (1.0 - (double)cl->sorted_idx[e] / (double)gmax);
        }
        if (k == g->nfound && d2 >= g->d[k - 1]) continue;
        at = (g->nfound < k) ? g->nfound++ : (k - 1);
        while (0 < at && g->d[at - 1] > d2) {
          g->d[at] = g->d[at - 1];
          g->o[at] = g->o[at - 1];
          g->e[at] = g->e[at - 1];
          --at;
        }
        g->d[at] = d2;
        g->o[at] = ord[oi];
        g->e[at] = e;
      }
    }
    for (t = 0; t < g->nfound; ++t) g->d[t] = sqrt(g->d[t]);
  }
  LIBXS_PREDICT_FREE(ord, ord_pool);
  LIBXS_PREDICT_FREE(lb, lb_pool);
}


/**
 * The evidence of cluster c widened by a reach: the scan of c, then of further
 * clusters by the least distance any of their members can have (the centroid's
 * minus the cluster radius), keeping the k nearest of all. The scan stops once
 * that bound reaches the k-th distance kept, since no cluster left can then hold
 * a nearer entry, and after reach clusters at most. out_cls says where each kept
 * neighbour came from (-1: cluster c), and an exact match, settling and
 * skip_local/skip_set remain cluster c's. Without a reach and where c is
 * negative (a per-output cluster), this is the scan of cl alone. A timeseries
 * has no reach: its query searches the whole series instead (gscan), as below.
 *
 * A query through a focus that has a search tree takes the corpus's k nearest
 * from the tree instead of the further clusters, whatever the cap: the bound
 * above is of all inputs and rules out no cluster by a few of them. An entry
 * held out keeps the scan, and so do the build's trials.
 */
LIBXS_API_INLINE void internal_libxs_predict_gather(const libxs_predict_t* model,
  int reach_req, int c, const internal_libxs_predict_cluster_t* cl,
  int m, const double* inputs, int output_j, int nouts,
  int extrapolate, int skip_local, const char* skip_set,
  const int* po_groups, int query_group,
  double* candidates, double* dists, int* out_nfound,
  int* out_exact, int* out_settled, double* out_best,
  const internal_libxs_predict_view_t* view, int missing, const uint64_t* qhash,
  double* out_iw, int* out_idx, int* out_cls, int* out_exact_idx, int depth,
  internal_libxs_predict_gscan_t* gscan)
{
  int reach = (NULL != model && 0 <= c && 0 == extrapolate
    && 0 == (model->eval_mode & LIBXS_PREDICT_TEMPORAL))
    ? LIBXS_MIN(reach_req, model->nclusters - 1) : 0;
  double iw[LIBXS_PREDICT_KNN];
  int idx[LIBXS_PREDICT_KNN], cls[LIBXS_PREDICT_KNN];
  int nfound = 0, t;
  internal_libxs_predict_evidence(cl, m, inputs, output_j, nouts, extrapolate,
    skip_local, skip_set, po_groups, query_group, candidates, dists, &nfound,
    out_exact, out_settled, out_best, view, missing, qhash, iw, idx,
    out_exact_idx, depth);
  for (t = 0; t < nfound; ++t) cls[t] = -1;
  if (0 < reach && 0 > skip_local && NULL == skip_set && 0 == missing
    && (NULL == po_groups || 0 > query_group))
  {
    const internal_libxs_predict_ftree_t* const tree
      = internal_libxs_predict_ftree_of(model, view, output_j);
    if (NULL != tree && 0 == *out_exact) {
      const int ntree = internal_libxs_predict_ftree_gather(model, tree, view,
        inputs, c, output_j, nouts, (0 < depth) ? depth
          : internal_libxs_predict_depth(cl, output_j),
        candidates, dists, iw, idx, cls);
      if (0 < ntree) {
        nfound = ntree;
        reach = 0;
      }
    }
    else if (NULL != tree) reach = 0; /* the match answers, whatever the neighbours */
  }
  /**
   * A series query reads the nearest windows of the whole series rather than of
   * its cluster: a cluster holds a few dozen windows and confined both the count
   * and the windows it could find, so that a turbulent day could be answered by
   * calm ones. Searched whole, the 5-day variance of a stock came out 13% lower
   * in squared error, the sunspot forecast 0.6% and ETT's 0.9%. An entry held
   * out keeps the scan of its cluster.
   */
  if (NULL != model && 0 <= c && 1 < model->nclusters
    && 0 != (model->eval_mode & LIBXS_PREDICT_TEMPORAL)
    && 0 != internal_libxs_predict_global()
    && 0 > skip_local && NULL == skip_set && 0 == missing
    && (NULL == po_groups || 0 > query_group) && 0 == *out_exact)
  {
    internal_libxs_predict_gscan_t own;
    internal_libxs_predict_gscan_t* const g = (NULL != gscan) ? gscan : &own;
    if (NULL == gscan || 0 > g->nfound || g->inputs != inputs || g->view != view
      || g->fac != ((NULL != view) ? view->fac : NULL) || g->extrapolate != extrapolate)
    {
      internal_libxs_predict_gscan(model, m, inputs, view, extrapolate, g);
    }
    if (0 < g->nfound) {
      const int ksel = (NULL != model->k_sel) ? model->k_sel[output_j] : model->kreq;
      const int k = LIBXS_MIN((0 < depth) ? depth : ((0 < ksel) ? ksel
        : LIBXS_MAX(3, (int)(sqrt((double)g->ntot) + 0.5))), g->nfound);
      for (t = 0; t < k; ++t) {
        const internal_libxs_predict_cluster_t* const src = &model->clusters[g->o[t]];
        candidates[t] = src->raw_outputs[(size_t)g->e[t] * nouts + output_j];
        dists[t] = g->d[t];
        iw[t] = (NULL != src->eweight) ? src->eweight[g->e[t]] : 1.0;
        idx[t] = g->e[t];
        cls[t] = (g->o[t] != c) ? g->o[t] : -1;
      }
      nfound = k;
      reach = 0;
    }
  }
  if (0 < reach) {
    const int k = (0 < depth) ? LIBXS_MIN(depth, LIBXS_PREDICT_KNN)
      : internal_libxs_predict_depth(cl, output_j);
    int lb_pool = 0, o, step;
    double* lb = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)model->nclusters * sizeof(double), lb_pool);
    if (NULL != lb) {
      double last = -DBL_MAX;
      int last_o = -1;
      for (o = 0; o < model->nclusters; ++o) {
        lb[o] = sqrt(internal_libxs_predict_viewdist2(inputs,
          model->clusters[o].centroid, m, view, missing))
          - model->clusters[o].dmax;
      }
      for (step = 0; step < reach; ++step) {
        const internal_libxs_predict_cluster_t* ncl;
        double ncand[LIBXS_PREDICT_KNN], ndist[LIBXS_PREDICT_KNN];
        double niw[LIBXS_PREDICT_KNN], nbest = 0, worst_d = DBL_MAX;
        int nidx[LIBXS_PREDICT_KNN], nn = 0, nex = 0, nst = 0, i, next = -1;
        /* the next cluster in (bound, index) order, without marking any */
        for (o = 0; o < model->nclusters; ++o) {
          if (o != c && 0 < model->clusters[o].nentries
            && (lb[o] > last || (lb[o] == last && o > last_o))
            && (0 > next || lb[o] < lb[next]))
          {
            next = o;
          }
        }
        if (k <= nfound) {
          worst_d = dists[0];
          for (i = 1; i < nfound; ++i) if (dists[i] > worst_d) worst_d = dists[i];
        }
        /* an absent input leaves the triangle inequality unproven, so no stop */
        if (0 > next || (0 == missing && k <= nfound && lb[next] >= worst_d)) break;
        last = lb[next];
        last_o = next;
        ncl = &model->clusters[next];
        internal_libxs_predict_evidence(ncl, m, inputs, output_j, nouts, 0, -1,
          NULL, po_groups, query_group, ncand, ndist, &nn, &nex, &nst, &nbest,
          view, missing, qhash, niw, nidx, NULL, k);
        for (i = 0; i < nn; ++i) {
          int slot = -1;
          if (nfound < k) slot = nfound++;
          else {
            int worst = 0, w;
            for (w = 1; w < nfound; ++w) if (dists[w] > dists[worst]) worst = w;
            if (ndist[i] < dists[worst]) slot = worst;
          }
          if (0 <= slot) {
            candidates[slot] = ncand[i];
            dists[slot] = ndist[i];
            iw[slot] = niw[i];
            idx[slot] = nidx[i];
            cls[slot] = next;
          }
        }
      }
      LIBXS_PREDICT_FREE(lb, lb_pool);
    }
  }
  for (t = 0; t < nfound; ++t) {
    if (NULL != out_iw) out_iw[t] = iw[t];
    if (NULL != out_idx) out_idx[t] = idx[t];
    if (NULL != out_cls) out_cls[t] = cls[t];
  }
  *out_nfound = nfound;
}


/**
 * Whether column j is answered as many-valued, by an average snapped to an
 * attested value, rather than by the vote: more distinct values than the root of
 * the cluster's size. A discrete output is always voted, since an average of two
 * of its values names a third that was never measured.
 */
LIBXS_API_INLINE int internal_libxs_predict_many(
  const internal_libxs_predict_cluster_t* cl, int j, int ndistinct)
{
  return ((NULL == cl->mode || LIBXS_PREDICT_MODE_DISCRETE != cl->mode[j])
    && ndistinct > (int)(sqrt((double)cl->nentries) + 0.5)) ? 1 : 0;
}


/**
 * Turn one gathered neighbourhood into this output's answer. Split from the
 * gather so a scan can be read by more than one output: the distances do not
 * depend on the output, only the depth they are taken to and the column the
 * values come from, which is what the leave-one-out stages exploit.
 */
LIBXS_API_INLINE double internal_libxs_predict_vote(
  const internal_libxs_predict_cluster_t* cl, int output_j, int nouts,
  int ndistinct, int extrapolate, int central,
  const double* candidates, const double* dists, const double* iw,
  int nfound, int exact, int settled, double best_val,
  double* confidence, double* out_variance,
  double quantile, double* out_lower, double* out_upper)
{
  const int nc = cl->nentries;
  const int interval = (NULL != out_lower && NULL != out_upper
    && quantile > 0) ? 1 : 0;
  int i;
  if (NULL != out_variance) {
    if (0 != settled || nfound <= 1) {
      *out_variance = 0;
    }
    else {
      double mean = 0, v = 0;
      for (i = 0; i < nfound; ++i) mean += candidates[i];
      mean /= nfound;
      for (i = 0; i < nfound; ++i) {
        const double d = candidates[i] - mean;
        v += d * d;
      }
      *out_variance = v / nfound;
    }
  }
  if (0 != interval && nfound > 1 && 0 == settled) {
    /**
     * Zero-initialized because nfound arrives through a pointer from the
     * evidence scan: nothing at this point proves it positive, so a reader
     * cannot see that the first element was written. The loops below are
     * bounded by nfound in any case, but leaving the arrays indeterminate
     * makes the code depend on that proof holding, which it does not across
     * the extraction boundary.
     */
    double weights[LIBXS_PREDICT_KNN] = { 0 };
    double sorted_v[LIBXS_PREDICT_KNN] = { 0 };
    double sorted_w[LIBXS_PREDICT_KNN] = { 0 };
    const int nq = (nfound < LIBXS_PREDICT_KNN)
      ? nfound : LIBXS_PREDICT_KNN;
    double wsum = 0;
    int si, sj;
    for (i = 0; i < nq; ++i) {
      weights[i] = iw[i] * ((dists[i] > 0.0) ? (1.0 / dists[i]) : 1e30);
      wsum += weights[i];
    }
    for (i = 0; i < nq; ++i) {
      sorted_v[i] = candidates[i];
      sorted_w[i] = weights[i] / wsum;
    }
    for (si = 0; si < nq - 1; ++si) {
      for (sj = si + 1; sj < nq; ++sj) {
        if (sorted_v[sj] < sorted_v[si]) {
          double tv = sorted_v[si], tw = sorted_w[si];
          sorted_v[si] = sorted_v[sj]; sorted_w[si] = sorted_w[sj];
          sorted_v[sj] = tv; sorted_w[sj] = tw;
        }
      }
    }
    { double cum = 0;
      *out_lower = sorted_v[0];
      for (i = 0; i < nq; ++i) {
        cum += sorted_w[i];
        if (cum >= quantile) { *out_lower = sorted_v[i]; break; }
      }
    }
    { double cum = 0;
      *out_upper = sorted_v[nq - 1];
      for (i = nq - 1; i >= 0; --i) {
        cum += sorted_w[i];
        if (cum >= quantile) { *out_upper = sorted_v[i]; break; }
      }
    }
  }
  if (0 == exact && nfound > 0) {
    if (0 != internal_libxs_predict_many(cl, output_j, ndistinct)) {
      double wsum = 0, wavg = 0;
      for (i = 0; i < nfound; ++i) {
        const double wi = iw[i] * ((dists[i] > 0.0) ? (1.0 / dists[i]) : 1e30);
        wavg += wi * candidates[i];
        wsum += wi;
      }
      wavg = (wsum > 0.0) ? wavg / wsum : candidates[0];
      /**
       * A right-skewed neighborhood pulls the weighted average off the bulk
       * of its own evidence, and absolute error is minimized by the median
       * rather than the mean. The median is unweighted on purpose: distance
       * weighting measured worse than none (earthquake MAE 0.241 vs 0.236),
       * because it re-concentrates the estimate on the few nearest neighbors
       * and gives up the robustness the median was chosen for.
       */
      if (0 != central && nfound > 1) {
        double sorted[LIBXS_PREDICT_KNN];
        int si, sj;
        for (i = 0; i < nfound; ++i) sorted[i] = candidates[i];
        for (si = 0; si < nfound - 1; ++si) {
          for (sj = si + 1; sj < nfound; ++sj) {
            if (sorted[sj] < sorted[si]) {
              const double t = sorted[si];
              sorted[si] = sorted[sj];
              sorted[sj] = t;
            }
          }
        }
        wavg = (0 == (nfound & 1))
          ? (0.5 * (sorted[nfound / 2 - 1] + sorted[nfound / 2]))
          : sorted[nfound / 2];
      }
      /**
       * The mean is snapped to the nearest value the cluster attests, because
       * an average of attested values need not be one. A median of an odd
       * count already is one, and snapping it would search the whole cluster
       * and can only move it off the neighborhood it summarizes, so the
       * median is reported as computed.
       */
      if (0 != extrapolate || (0 != central && nfound > 1)) {
        best_val = wavg;
      }
      else {
        double best_dist = DBL_MAX;
        for (i = 0; i < nc; ++i) {
          const double v = cl->raw_outputs[(size_t)i * nouts + output_j];
          const double d = (v > wavg) ? (v - wavg) : (wavg - v);
          if (d < best_dist) { best_dist = d; best_val = v; }
        }
      }
      if (NULL != confidence) {
        /**
         * A many-valued output has no vote fraction, so it reports 1.0 and
         * callers read info->variance for the neighborhood spread. Folding
         * that spread into the confidence instead was measured and removed:
         * it lowered quality wherever it applied once the blended-cluster
         * count was derived from the confidence rather than fixed.
         */
        *confidence = 1.0;
      }
    }
    else {
      double best_weight = 0;
      for (i = 0; i < nfound; ++i) {
        double ws = 0;
        int ii;
        for (ii = 0; ii < nfound; ++ii) {
          if (candidates[ii] == candidates[i]) {
            ws += iw[ii] * ((dists[ii] > 0.0) ? (1.0 / dists[ii]) : 1e30);
          }
        }
        if (ws > best_weight) { best_weight = ws; best_val = candidates[i]; }
      }
      if (NULL != confidence) {
        double total_weight = 0;
        for (i = 0; i < nfound; ++i) {
          total_weight += iw[i]
            * ((dists[i] > 0.0) ? (1.0 / dists[i]) : 1e30);
        }
        *confidence = (total_weight > 0.0) ? best_weight / total_weight : 1.0;
      }
    }
  }
  else if (NULL != confidence) {
    *confidence = 1.0;
  }
  /**
   * No spread to read - an exact match, or a single neighbour - is still a
   * measurement: the interval is the answer itself, which the calibration then
   * widens. Leaving it unwritten reported [0, 0] beside an answer of 7.3, and a
   * blend averaged those zeros into its bounds.
   */
  if (0 != interval && (nfound <= 1 || 0 != settled)) {
    *out_lower = best_val;
    *out_upper = best_val;
  }
  return best_val;
}


/**
 * The vote among the stored rows of the query's inputs: rows of the same inputs
 * can hold different values, and the first one scanned speaks for none of the
 * others. The rows are found by a scan of their own, by hash as well as by
 * distance: coordinates can coincide where the inputs do not, and the nearest
 * the neighbour scan keeps are then a sample of the tied points that need not
 * hold any of them (internal_libxs_predict_coincide). Returns the number of
 * rows, with the value of the largest weight among them and its share.
 */
LIBXS_API_INLINE int internal_libxs_predict_matches(
  const internal_libxs_predict_cluster_t* cl, int m, const double* inputs,
  int output_j, int nouts, const int* po_groups, int query_group,
  const internal_libxs_predict_view_t* view, int missing, const uint64_t* qhash,
  double* value, double* share)
{
  double vals[LIBXS_PREDICT_KNN], wgts[LIBXS_PREDICT_KNN], total = 0;
  int nvals = 0, result = 0, i, v;
  for (i = 0; i < cl->nentries; ++i) {
    if ((NULL == po_groups || NULL == cl->sorted_idx || 0 > query_group
        || po_groups[cl->sorted_idx[i]] == query_group)
      && (NULL == qhash || NULL == cl->ihash || *qhash == cl->ihash[i])
      && 0.0 == internal_libxs_predict_viewdist2(inputs,
        cl->kd_pts + (size_t)i * m, m, view, missing))
    {
      const double vi = cl->raw_outputs[(size_t)i * nouts + output_j];
      const double wi = (NULL != cl->eweight) ? cl->eweight[i] : 1.0;
      v = 0;
      while (v < nvals && vals[v] != vi) ++v;
      /* a value beyond the capacity counts in the total only */
      if (v < nvals) wgts[v] += wi;
      else if (nvals < LIBXS_PREDICT_KNN) {
        vals[nvals] = vi;
        wgts[nvals] = wi;
        ++nvals;
      }
      total += wi;
      ++result;
    }
  }
  if (0 < nvals && 0 < total) {
    int top = 0;
    for (v = 1; v < nvals; ++v) {
      if (wgts[v] > wgts[top]) top = v;
    }
    *value = vals[top];
    *share = wgts[top] / total;
  }
  else result = 0;
  return result;
}


LIBXS_API_INLINE double internal_libxs_predict_classify2(
  const libxs_predict_t* model, int c, const internal_libxs_predict_cluster_t* cl,
  int m, const double* inputs, int output_j, int nouts,
  int ndistinct, int extrapolate, int skip_local, const char* skip_set,
  const int* po_groups, int query_group,
  double* confidence, double* out_variance,
  double quantile, double* out_lower, double* out_upper,
  int central, const internal_libxs_predict_view_t* view, int missing,
  const uint64_t* qhash, internal_libxs_predict_gscan_t* gscan)
{
  const int nc = cl->nentries;
  double candidates[LIBXS_PREDICT_KNN];
  double dists[LIBXS_PREDICT_KNN];
  double iw[LIBXS_PREDICT_KNN];
  double best_val = 0.0;
  int nfound = 0, exact = 0, settled = 0, nmatch = 0;
  if (NULL != confidence) *confidence = 0.0;
  if (NULL != out_variance) *out_variance = 0.0;
  if (nc > 0 && NULL != cl->raw_outputs) {
    double share = 1.0;
    best_val = cl->raw_outputs[output_j];
    internal_libxs_predict_gather(model, (NULL != model) ? model->reach_eff : 0,
      c, cl, m, inputs, output_j, nouts, extrapolate, skip_local, skip_set,
      po_groups, query_group,
      candidates, dists, &nfound, &exact, &settled, &best_val, view,
      missing, qhash, iw, NULL, NULL, NULL, 0, gscan);
    /* an entry held out is not settled and keeps the first of its duplicates */
    if (0 != settled && 0 < nfound
      && 0 == internal_libxs_predict_many(cl, output_j, ndistinct))
    {
      nmatch = internal_libxs_predict_matches(cl, m, inputs, output_j, nouts,
        po_groups, query_group, view, missing, qhash, &best_val, &share);
    }
    if (0 < nmatch) {
      /**
       * The share first, then the size of the group, which is what tells one
       * stored row from many that agree. The band lies above the one a vote of
       * neighbours at a distance breaks its ties in: sharing it ranked a
       * unanimous neighbourhood among the unanimous matches.
       */
      if (NULL != confidence) {
        *confidence = (1.0 - 1E-6) * share
          + 1E-6 * (0.5 + 0.5 * nmatch / (nmatch + 1.0));
      }
      if (NULL != out_lower && NULL != out_upper && quantile > 0) {
        *out_lower = best_val;
        *out_upper = best_val;
      }
    }
    else {
      best_val = internal_libxs_predict_vote(cl, output_j, nouts, ndistinct,
        extrapolate, central, candidates, dists, iw, nfound, exact,
        settled, best_val, confidence, out_variance, quantile,
        out_lower, out_upper);
    }
    /**
     * A unanimous vote reads 1 however far its voters are, so among the many
     * queries a dense corpus answers unanimously the share cannot say which to
     * trust. A query breaks that tie by how near its neighbours are, weighted
     * so that it reorders no shares more than a millionth apart and stays below
     * 1. Ranked so, crystal systems were 92.2% precise over the most confident
     * half of the queries against 85.6%, and GPU-tuning tables moved by under a
     * point. An entry held out (leave-one-out, compression) keeps the share.
     */
    if (NULL != confidence && 0 > skip_local && NULL == skip_set && 0 == exact
      && 0 < nfound && 0 == internal_libxs_predict_many(cl, output_j, ndistinct))
    {
      double mean = 0;
      int i;
      for (i = 0; i < nfound; ++i) mean += dists[i];
      *confidence = (1.0 - 1E-6) * *confidence + 0.5E-6 / (1.0 + mean / nfound);
    }
  }
  else if (NULL != out_lower && NULL != out_upper && quantile > 0) {
    *out_lower = best_val;
    *out_upper = best_val;
  }
  return best_val;
}


LIBXS_API_INLINE double internal_libxs_predict_classify(
  const libxs_predict_t* model, int c, const internal_libxs_predict_cluster_t* cl,
  int m, const double* inputs, int output_j, int nouts,
  int ndistinct, int extrapolate, int skip_local,
  double* confidence, double* out_variance, int central,
  const internal_libxs_predict_view_t* view, int missing, const uint64_t* qhash)
{
  return internal_libxs_predict_classify2(model, c, cl, m, inputs,
    output_j, nouts, ndistinct, extrapolate, skip_local, NULL,
    NULL, -1, confidence, out_variance, 0, NULL, NULL, central, view,
    missing, qhash, NULL);
}


LIBXS_API libxs_predict_t* libxs_predict_create(int ninputs, int noutputs)
{
  libxs_predict_t* model = NULL;
  if (0 < ninputs && 0 < noutputs) {
    model = (libxs_predict_t*)calloc(1, sizeof(libxs_predict_t));
    if (NULL != model) {
      model->ninputs = ninputs;
      model->ncoord = ninputs;
      model->noutputs = noutputs;
      model->version = LIBXS_PREDICT_VERSION;
      model->eval_mode = LIBXS_PREDICT_AUTO;
      model->diff_mode = -1;
      model->coord_sel = -1;
      model->nbank = 1;
      model->nens = 1;
    }
  }
  return model;
}


LIBXS_API void libxs_predict_destroy(libxs_predict_t* model)
{
  if (NULL != model) {
    const int ng = (model->hknn_ngroups > 0) ? model->hknn_ngroups : model->noutputs;
    int gi;
    free(model->central_keep);
    free(model->ts_cand_persist);
    free(model->escape_w);
    /* the trial's partials, which only a build that failed mid-tail still holds */
    LIBXS_PREDICT_FREE(model->sync_partial, model->sync_partial_pool);
    internal_libxs_predict_neighbors_free(model->sync_ktrial);
    internal_libxs_predict_hknn_team_free(model);
    /* also the support cache and the central outputs derived from the clusters */
    internal_libxs_predict_free_clusters(model);
    free(model->discrete);
    /* the entries address the arena and own nothing of their own */
    free(model->entries);
    free(model->arena);
    free(model->input_min);
    free(model->input_rng);
    free(model->input_knot);
    free(model->input_score);
    free(model->input_sdim);
    free(model->weights);
    free(model->transforms);
    free(model->ts_buf);
    free(model->aux_buf);
    free(model->bank_w);
    free(model->k_sel);
    free(model->focus_group);
    free(model->focus_mask);
    free(model->focus_fac);
    free(model->sync_ftrial);
    free(model->decompose_mat);
    free(model->hknn_assignments);
    if (NULL != model->hknn_po_assignments) {
      for (gi = 0; gi < ng; ++gi) free(model->hknn_po_assignments[gi]);
      free(model->hknn_po_assignments);
    }
    if (NULL != model->hknn_po_trees) {
      for (gi = 0; gi < ng; ++gi) free(model->hknn_po_trees[gi].nodes);
      free(model->hknn_po_trees);
    }
    if (NULL != model->hknn_po_clusters) {
      for (gi = 0; gi < ng; ++gi) {
        if (NULL != model->hknn_po_clusters[gi]) {
          const int nc = (NULL != model->hknn_po_nclusters)
            ? model->hknn_po_nclusters[gi] : 0;
          int ci;
          for (ci = 0; ci < nc; ++ci) {
            internal_libxs_predict_cluster_free(&model->hknn_po_clusters[gi][ci]);
          }
          free(model->hknn_po_clusters[gi]);
        }
      }
      free(model->hknn_po_clusters);
    }
    free(model->hknn_po_nclusters);
    free(model->hknn_po_groups);
    internal_libxs_predict_rf_free(model->rf);
    free(model->category);
    free(model->input_rep);
    internal_libxs_predict_ens_free(model);
    internal_libxs_predict_tsline_free(model->ts_line);
    free(model);
  }
}


LIBXS_API libxs_lock_t* libxs_predict_lock(libxs_predict_t* model)
{
  return (NULL != model) ? &model->lock : NULL;
}


LIBXS_API void libxs_predict_set_mode(libxs_predict_t* model, int mode)
{
  LIBXS_ASSERT(NULL != model);
  model->eval_mode = mode;
}


LIBXS_API void libxs_predict_set_central(libxs_predict_t* model, int mode)
{
  LIBXS_ASSERT(NULL != model);
  model->central = mode;
}


LIBXS_API void libxs_predict_set_loss(libxs_predict_t* model, int loss)
{
  LIBXS_ASSERT(NULL != model);
  if (LIBXS_PREDICT_LOSS_MISS <= loss && LIBXS_PREDICT_LOSS_LOGLOSS >= loss) {
    model->closs = loss;
  }
  else {
    model->loss = loss;
    if (LIBXS_PREDICT_LOSS_AUTO == loss) model->closs = LIBXS_PREDICT_LOSS_AUTO;
  }
}


LIBXS_API void libxs_predict_set_quantity(libxs_predict_t* model, int quantity)
{
  LIBXS_ASSERT(NULL != model);
  model->quantity = (0 != quantity) ? 1 : 0;
}


LIBXS_API void libxs_predict_set_series_persist(libxs_predict_t* model, int enable)
{
  LIBXS_ASSERT(NULL != model);
  model->persist_mode = (0 != enable) ? 0 : -1;
}


LIBXS_API void libxs_predict_set_series_lines(libxs_predict_t* model, int enable)
{
  LIBXS_ASSERT(NULL != model);
  model->line_mode = (0 != enable) ? 0 : -1;
}


LIBXS_API void libxs_predict_set_refine(libxs_predict_t* model, int iterations)
{
  LIBXS_ASSERT(NULL != model);
  model->refine = iterations;
}


LIBXS_API void libxs_predict_set_smooth(libxs_predict_t* model, double amount)
{
  LIBXS_ASSERT(NULL != model);
  model->smooth = amount;
}


LIBXS_API void libxs_predict_set_consistency(
  libxs_predict_t* model, double amount)
{
  LIBXS_ASSERT(NULL != model);
  model->consistency = amount;
}


LIBXS_API void libxs_predict_set_quantile(
  libxs_predict_t* model, double quantile)
{
  LIBXS_ASSERT(NULL != model);
  model->quantile = (quantile > 0 && quantile < 0.5) ? quantile : 0;
}


LIBXS_API void libxs_predict_set_weights(libxs_predict_t* model, const double weights[])
{
  LIBXS_ASSERT(NULL != model);
  if (NULL == weights) {
    free(model->weights);
    model->weights = NULL;
  }
  else {
    const int m = model->ninputs;
    if (NULL == model->weights) {
      model->weights = (double*)malloc((size_t)m * sizeof(double));
    }
    if (NULL != model->weights) {
      memcpy(model->weights, weights, (size_t)m * sizeof(double));
    }
  }
}


LIBXS_API void libxs_predict_set_transform(libxs_predict_t* model, int output, int transform)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL == model->transforms) {
    model->transforms = (int*)calloc((size_t)model->noutputs, sizeof(int));
  }
  if (NULL != model->transforms) {
    if (0 > output) {
      int j;
      for (j = 0; j < model->noutputs; ++j) model->transforms[j] = transform;
    }
    else if (output < model->noutputs) {
      model->transforms[output] = transform;
    }
  }
}


/* The error of d by which the build's trials decide (libxs_predict_set_loss). */
LIBXS_API_INLINE double internal_libxs_predict_loss(const libxs_predict_t* model, double d)
{
  static int env = -2; /* not read yet; -1: not set */
  int loss = model->loss;
  if (-2 == env) {
    const char* const value = getenv("LIBXS_PREDICT_LOSS");
    env = (NULL != value) ? LIBXS_MAX(atoi(value), 0) : -1;
  }
  if (0 <= env && LIBXS_PREDICT_LOSS_MISS > env) loss = env;
  return (2 == loss) ? (d * d) : LIBXS_FABS(d);
}


/* The error of d by which the blends of a series forecast are chosen: squared where the caller asks for a mean. */
LIBXS_API_INLINE double internal_libxs_predict_ts_loss(const libxs_predict_t* model, double d)
{
  return (2 == model->central) ? (d * d) : internal_libxs_predict_loss(model, d);
}


/* The kind a class output of nclass classes is scored by (libxs_predict_set_loss). */
LIBXS_API_INLINE int internal_libxs_predict_closs(const libxs_predict_t* model, int nclass)
{
  static int env = -2; /* not read yet; -1: not set */
  int result = model->closs;
  if (-2 == env) {
    const char* const value = getenv("LIBXS_PREDICT_LOSS");
    env = (NULL != value) ? LIBXS_MAX(atoi(value), 0) : -1;
  }
  if (LIBXS_PREDICT_LOSS_MISS <= env && LIBXS_PREDICT_LOSS_LOGLOSS >= env) result = env;
  else if (0 == env) result = LIBXS_PREDICT_LOSS_AUTO;
  if (LIBXS_PREDICT_LOSS_MISS > result || LIBXS_PREDICT_LOSS_LOGLOSS < result) {
    result = (2 >= nclass) ? LIBXS_PREDICT_LOSS_BRIER : LIBXS_PREDICT_LOSS_LOGLOSS;
  }
  return result;
}


LIBXS_API_INLINE double internal_libxs_predict_fwd(int transform, double v)
{
  double result = v;
  switch (transform) {
    case LIBXS_PREDICT_LOG: result = log(v + 1.0); break;
    case LIBXS_PREDICT_SQRT: result = sqrt(v > 0 ? v : 0); break;
    default: break;
  }
  return result;
}


LIBXS_API_INLINE double internal_libxs_predict_inv(int transform, double v)
{
  double result = v;
  switch (transform) {
    case LIBXS_PREDICT_LOG: result = exp(v) - 1.0; break;
    case LIBXS_PREDICT_SQRT: result = v * v; break;
    default: break;
  }
  return result;
}


LIBXS_API void libxs_predict_set_series(libxs_predict_t* model, int nseries, int window)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model && 0 < nseries
    && (0 >= window || nseries * window <= model->ninputs))
  {
    model->nseries = nseries;
    model->window = window;
  }
}


LIBXS_API void libxs_predict_set_series_bank(libxs_predict_t* model, int nbank)
{
  LIBXS_ASSERT(NULL != model);
  model->nbank = (1 < nbank) ? nbank : 1;
}


LIBXS_API void libxs_predict_set_series_ensemble(libxs_predict_t* model, int nwindow)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) model->nens = LIBXS_CLMP(nwindow, 1, LIBXS_PREDICT_ENSMAX);
}


LIBXS_API void libxs_predict_set_series_level(libxs_predict_t* model, int nlevel)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) model->ts_level = nlevel;
}


LIBXS_API void libxs_predict_set_series_pyramid(libxs_predict_t* model, int enable)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) model->ts_pyramid = enable;
}


LIBXS_API void libxs_predict_set_series_aux(libxs_predict_t* model, int naux)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model && 0 <= naux) {
    model->naux = naux;
  }
}


LIBXS_API void libxs_predict_set_series_deriv(libxs_predict_t* model, int nderiv)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model && 0 <= nderiv) {
    model->nderiv = nderiv;
  }
}


LIBXS_API void libxs_predict_set_target(libxs_predict_t* model, int target)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model && 0 <= target && target < model->nseries) {
    model->target = target;
  }
}


LIBXS_API void libxs_predict_set_decompose(libxs_predict_t* model, int decompose)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) {
    model->decompose = decompose;
    /**
     * Recorded here rather than derived at build, where the selector has already
     * written its choice into decompose and the two are no longer distinguishable.
     */
    model->decompose_fixed = (0 <= decompose) ? 1 : 0;
  }
}


LIBXS_API void libxs_predict_set_diff(libxs_predict_t* model, int order)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) {
    model->diff_mode = order;
  }
}


/**
 * Derive has_missing from whatever the model actually holds. A loaded model has
 * no setter call behind it and may have kept only the clustered points, so the
 * flag is recovered from the values rather than stored, which is what keeps the
 * serialization format unchanged.
 */
LIBXS_API_INLINE void internal_libxs_predict_missing_all(libxs_predict_t* model)
{
  const int m = model->ninputs, mc = model->ncoord;
  int i;
  model->has_missing = 0;
  if (NULL != model->entries) {
    for (i = 0; i < model->nentries && 0 == model->has_missing; ++i) {
      if (0 != internal_libxs_predict_incomplete(model->entries[i].inputs, m)) {
        model->has_missing = 1;
      }
    }
  }
  else if (NULL != model->clusters) {
    int c;
    for (c = 0; c < model->nclusters && 0 == model->has_missing; ++c) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      if (NULL != cl->kd_pts) {
        for (i = 0; i < cl->nentries && 0 == model->has_missing; ++i) {
          if (0 != internal_libxs_predict_incomplete(
            cl->kd_pts + (size_t)i * mc, mc))
          {
            model->has_missing = 1;
          }
        }
      }
    }
  }
}


LIBXS_API void libxs_predict_set_floor(libxs_predict_t* model, double floor)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model && 0 <= floor && 1 >= floor) {
    model->floor = floor;
  }
}


LIBXS_API void libxs_predict_set_missing(libxs_predict_t* model, int enable)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) {
    model->missing_mode = enable;
  }
}


LIBXS_API void libxs_predict_set_category(libxs_predict_t* model,
  int input, int enable)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model && model->ninputs > input) {
    const int m = model->ninputs;
    int j;
    if (NULL == model->category) {
      model->category = (int*)malloc((size_t)m * sizeof(int));
      for (j = 0; j < m && NULL != model->category; ++j) model->category[j] = -1;
    }
    for (j = LIBXS_MAX(input, 0); j < m && NULL != model->category; ++j) {
      if (0 > input || j == input) model->category[j] = enable;
    }
  }
}


LIBXS_API void libxs_predict_set_forest(libxs_predict_t* model,
  int ntrees, int max_depth)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) {
    model->rf_ntrees = ntrees;
    model->rf_depth = max_depth;
  }
}


LIBXS_API void libxs_predict_set_neighbors(libxs_predict_t* model, int k)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) {
    model->kreq = k;
    /* a later request replaces an earlier resolution rather than joining it */
    free(model->k_sel);
    model->k_sel = NULL;
  }
}


LIBXS_API void libxs_predict_set_reach(libxs_predict_t* model, int nclusters)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) {
    model->reach = nclusters;
    /* a trial's choice is the build's to make; until then nothing is reached */
    model->reach_eff = LIBXS_MAX(nclusters, 0);
    model->reach_done = 0;
  }
}


/**
 * The reach a build's trial weighs against none, 0 where the request asks for
 * no trial: a negative request names it, and none (0) asks for the default.
 */
LIBXS_API_INLINE int internal_libxs_predict_reach_trial(const libxs_predict_t* model)
{
  const int r = (0 == model->reach) ? -LIBXS_PREDICT_REACH_DEFAULT : model->reach;
  return (0 > r && LIBXS_PREDICT_REACH_NONE != r) ? -r : 0;
}


LIBXS_API void libxs_predict_set_focus(libxs_predict_t* model, int focus)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) {
    model->focus = focus;
    /* a trial's choice is the build's to make; until then every input is read */
    model->focus_done = 0;
    if (NULL != model->focus_mask) {
      memset(model->focus_mask, 0, (size_t)model->noutputs);
    }
    free(model->focus_fac);
    model->focus_fac = NULL;
    internal_libxs_predict_ftree_free(model);
  }
}


LIBXS_API void libxs_predict_set_coordinate(libxs_predict_t* model,
  int coordinate)
{
  LIBXS_ASSERT(NULL != model);
  if (NULL != model) model->coord = coordinate;
}


LIBXS_API_INLINE void internal_libxs_predict_decompose_apply(
  const libxs_predict_t* model, const double* raw, double* out)
{
  const int m = model->ninputs;
  if (NULL != model->decompose_mat) {
    const double alpha = 1.0, beta = 0.0;
    const libxs_gemm_config_t *const gemm = libxs_gemm_dispatch(
      LIBXS_DATATYPE_F64, 'N', 'N', m, 1, m, m, m, m,
      &alpha, &beta, NULL);
    libxs_gemm_call(gemm, model->decompose_mat, raw, out);
  }
  else {
    memcpy(out, raw, (size_t)m * sizeof(double));
  }
}


LIBXS_API_INLINE void internal_libxs_predict_decompose_inverse(
  const libxs_predict_t* model, const double* modes, double* raw)
{
  const int m = model->ninputs;
  if (NULL != model->decompose_mat) {
    const double alpha = 1.0, beta = 0.0;
    const libxs_gemm_config_t *const gemm = libxs_gemm_dispatch(
      LIBXS_DATATYPE_F64, 'T', 'N', m, 1, m, m, m, m,
      &alpha, &beta, NULL);
    libxs_gemm_call(gemm, model->decompose_mat, modes, raw);
  }
  else {
    memcpy(raw, modes, (size_t)m * sizeof(double));
  }
}


/* sqrt(a*a + b*b) without overflow or underflow in the squares */
LIBXS_API_INLINE double internal_libxs_predict_hypot(double a, double b)
{
  const double x = LIBXS_FABS(a), y = LIBXS_FABS(b);
  const double hi = LIBXS_MAX(x, y), lo = LIBXS_MIN(x, y);
  double result = hi;
  if (0 < hi) {
    const double r = lo / hi;
    result = hi * sqrt(1.0 + r * r);
  }
  return result;
}


/**
 * Eigenvalues and eigenvectors of the symmetric m-by-m matrix a (row-major):
 * eval[j] in descending order, evec[k * m + j] the k-th component of the j-th
 * vector. The matrix is overwritten.
 *
 * Householder reduction to tridiagonal form, then the implicit QL iteration
 * (tred2 and tql2 of EISPACK, by way of JAMA): one pass of O(m^3). It replaced
 * classical Jacobi, which searched the whole off-diagonal before each rotation
 * and stopped after 100 m rotations. Diagonalizing takes on the order of m^2
 * rotations, so beyond a few dozen inputs that cap returned a basis that was
 * not yet diagonal, and at 1776 inputs (Bioresponse) one decomposition took
 * most of a build on one task.
 *
 * Without workspace the vectors are the identity and the values the diagonal.
 */
LIBXS_API_INLINE void internal_libxs_predict_eigen(
  double* a, int m, double* evec, double* eval)
{
  int e_pool = 0, i, j, k, l;
  double* const e = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)LIBXS_MAX(m, 1) * sizeof(double), e_pool);
  /* V[r][c] = v[c * m + r]: every O(m^3) loop below walks a column of V,
   * which is a row here, and a row here is a vector of the QL iteration */
  double* const v = evec;
  double* const d = eval;
  if (NULL == e || 1 >= m) {
    for (j = 0; j < m; ++j) {
      d[j] = a[j * m + j];
      for (k = 0; k < m; ++k) evec[j * m + k] = (j == k) ? 1.0 : 0.0;
    }
  }
  else {
    memcpy(v, a, (size_t)m * m * sizeof(double)); /* symmetric: V = A^T */
    /* Householder reduction to tridiagonal form */
    for (j = 0; j < m; ++j) d[j] = v[j * m + m - 1];
    for (i = m - 1; i > 0; --i) {
      double scale = 0, h = 0;
      for (k = 0; k < i; ++k) scale += LIBXS_FABS(d[k]);
      if (0 == scale) {
        e[i] = d[i - 1];
        for (j = 0; j < i; ++j) {
          d[j] = v[j * m + i - 1];
          v[j * m + i] = 0;
          v[i * m + j] = 0;
        }
      }
      else {
        double f, g, hh;
        for (k = 0; k < i; ++k) {
          d[k] /= scale;
          h += d[k] * d[k];
        }
        f = d[i - 1];
        g = sqrt(h);
        if (f > 0) g = -g;
        e[i] = scale * g;
        h -= f * g;
        d[i - 1] = f - g;
        for (j = 0; j < i; ++j) e[j] = 0;
        for (j = 0; j < i; ++j) {
          const double* const vj = v + (size_t)j * m;
          f = d[j];
          v[i * m + j] = f;
          g = e[j] + vj[j] * f;
          for (k = j + 1; k <= i - 1; ++k) {
            g += vj[k] * d[k];
            e[k] += vj[k] * f;
          }
          e[j] = g;
        }
        f = 0;
        for (j = 0; j < i; ++j) {
          e[j] /= h;
          f += e[j] * d[j];
        }
        hh = f / (h + h);
        for (j = 0; j < i; ++j) e[j] -= hh * d[j];
        for (j = 0; j < i; ++j) {
          double* const vj = v + (size_t)j * m;
          f = d[j];
          g = e[j];
          for (k = j; k <= i - 1; ++k) vj[k] -= (f * e[k] + g * d[k]);
          d[j] = vj[i - 1];
          vj[i] = 0;
        }
      }
      d[i] = h;
    }
    /* accumulate the transformations */
    for (i = 0; i < m - 1; ++i) {
      const double h = d[i + 1];
      double* const vi1 = v + (size_t)(i + 1) * m;
      v[i * m + m - 1] = v[i * m + i];
      v[i * m + i] = 1;
      if (0 != h) {
        for (k = 0; k <= i; ++k) d[k] = vi1[k] / h;
        for (j = 0; j <= i; ++j) {
          double* const vj = v + (size_t)j * m;
          double g = 0;
          for (k = 0; k <= i; ++k) g += vi1[k] * vj[k];
          for (k = 0; k <= i; ++k) vj[k] -= g * d[k];
        }
      }
      for (k = 0; k <= i; ++k) vi1[k] = 0;
    }
    for (j = 0; j < m; ++j) {
      d[j] = v[j * m + m - 1];
      v[j * m + m - 1] = 0;
    }
    v[(m - 1) * m + m - 1] = 1;
    e[0] = 0;
    /* implicit QL iteration on the tridiagonal matrix */
    for (i = 1; i < m; ++i) e[i - 1] = e[i];
    e[m - 1] = 0;
    { double f = 0, tst1 = 0;
      for (l = 0; l < m; ++l) {
        int n = l, iter = 0;
        tst1 = LIBXS_MAX(tst1, LIBXS_FABS(d[l]) + LIBXS_FABS(e[l]));
        while (n < m - 1 && LIBXS_FABS(e[n]) > DBL_EPSILON * tst1) ++n;
        /* a NaN fails these comparisons, and the cap bounds a slow convergence */
        while (n > l && LIBXS_FABS(e[l]) > DBL_EPSILON * tst1 && iter < 64) {
          double g = d[l], p = (d[l + 1] - g) / (2.0 * e[l]);
          double r = internal_libxs_predict_hypot(p, 1.0), dl1, h;
          double c = 1, c2 = 1, c3 = 1, el1 = e[l + 1], s = 0, s2 = 0;
          ++iter;
          if (p < 0) r = -r;
          d[l] = e[l] / (p + r);
          d[l + 1] = e[l] * (p + r);
          dl1 = d[l + 1];
          h = g - d[l];
          for (i = l + 2; i < m; ++i) d[i] -= h;
          f += h;
          p = d[n];
          for (i = n - 1; i >= l; --i) {
            double* const vi = v + (size_t)i * m;
            double* const vi1 = vi + m;
            c3 = c2;
            c2 = c;
            s2 = s;
            g = c * e[i];
            h = c * p;
            r = internal_libxs_predict_hypot(p, e[i]);
            e[i + 1] = s * r;
            s = e[i] / r;
            c = p / r;
            p = c * d[i] - s * g;
            d[i + 1] = h + s * (c * g + s * d[i]);
            for (k = 0; k < m; ++k) {
              const double t = vi1[k];
              vi1[k] = s * vi[k] + c * t;
              vi[k] = c * vi[k] - s * t;
            }
          }
          p = -s * s2 * c3 * el1 * e[l] / dl1;
          e[l] = s * p;
          d[l] = c * p;
        }
        d[l] += f;
        e[l] = 0;
      }
    }
    for (j = 0; j < m; ++j) { /* the vectors as columns */
      for (k = j + 1; k < m; ++k) {
        const double t = v[j * m + k];
        v[j * m + k] = v[k * m + j];
        v[k * m + j] = t;
      }
    }
  }
  LIBXS_PREDICT_FREE(e, e_pool);
  for (j = 0; j < m - 1; ++j) {
    int best = j;
    for (k = j + 1; k < m; ++k) {
      if (eval[k] > eval[best]) best = k;
    }
    if (best != j) {
      { double tmp = eval[j]; eval[j] = eval[best]; eval[best] = tmp; }
      for (k = 0; k < m; ++k) {
        double tmp = evec[k * m + j];
        evec[k * m + j] = evec[k * m + best];
        evec[k * m + best] = tmp;
      }
    }
  }
}


LIBXS_API_INLINE void internal_libxs_predict_symeig(
  const internal_libxs_predict_entry_t* entries, const double* pts,
  int npts, int m, double* mean, double* cov, double* evec, double* eval)
{
  const size_t msz = (size_t)m * (size_t)m;
  int i, j, k;
  memset(mean, 0, (size_t)m * sizeof(double));
  memset(cov, 0, msz * sizeof(double));
  for (i = 0; i < npts; ++i) {
    const double* inp = (NULL != entries) ? entries[i].inputs : (pts + (size_t)i * m);
    for (j = 0; j < m; ++j) mean[j] += inp[j];
  }
  for (j = 0; j < m; ++j) mean[j] /= npts;
  for (i = 0; i < npts; ++i) {
    const double* inp = (NULL != entries) ? entries[i].inputs : (pts + (size_t)i * m);
    for (j = 0; j < m; ++j) {
      const double dj = inp[j] - mean[j];
      for (k = j; k < m; ++k) {
        cov[j * m + k] += dj * (inp[k] - mean[k]);
      }
    }
  }
  for (j = 0; j < m; ++j) {
    for (k = j; k < m; ++k) {
      cov[j * m + k] /= npts;
      cov[k * m + j] = cov[j * m + k];
    }
  }
  internal_libxs_predict_eigen(cov, m, evec, eval);
}


LIBXS_API_INLINE void internal_libxs_predict_pca_build(libxs_predict_t* model)
{
  const int p = model->nentries;
  const int m = model->ninputs;
  const size_t msz = (size_t)m * (size_t)m;
  int pool_mean = 0, pool_cov = 0, pool_evec = 0, pool_eval = 0;
  double* mean = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), pool_mean);
  double* cov = (double*)LIBXS_PREDICT_MALLOC(msz * sizeof(double), pool_cov);
  double* evec = (double*)LIBXS_PREDICT_MALLOC(msz * sizeof(double), pool_evec);
  double* eval = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), pool_eval);
  if (NULL != mean && NULL != cov && NULL != evec && NULL != eval) {
    internal_libxs_predict_symeig(model->entries, NULL, p, m, mean, cov, evec, eval);
    { int i, j, k;
      free(model->decompose_mat);
      model->decompose_mat = (double*)malloc(msz * sizeof(double));
      if (NULL != model->decompose_mat) {
        double total_var = 0, cum_var = 0;
        int npc = m;
        for (j = 0; j < m; ++j) total_var += (eval[j] > 0 ? eval[j] : 0);
        for (j = 0; j < m; ++j) {
          for (k = 0; k < m; ++k) {
            model->decompose_mat[j * m + k] = evec[k * m + j];
          }
        }
        for (j = 0; j < m; ++j) {
          cum_var += (eval[j] > 0 ? eval[j] : 0);
          if (cum_var >= 0.95 * total_var && npc == m) npc = j + 1;
        }
        if (npc < m && LIBXS_PREDICT_PCA == model->decompose) {
          if (NULL == model->weights) {
            model->weights = (double*)malloc((size_t)m * sizeof(double));
          }
          if (NULL != model->weights) {
            for (j = 0; j < m; ++j) model->weights[j] = (j < npc) ? 1.0 : 0.0;
          }
        }
        { int xmat_pool = 0, ymat_pool = 0;
          double* xmat = (double*)LIBXS_PREDICT_MALLOC(
            (size_t)p * (size_t)m * sizeof(double), xmat_pool);
          double* ymat = (double*)LIBXS_PREDICT_MALLOC(
            (size_t)p * (size_t)m * sizeof(double), ymat_pool);
          if (NULL != xmat && NULL != ymat) {
            { const double alpha = 1.0, beta = 0.0;
              const libxs_gemm_config_t *const gemm = libxs_gemm_dispatch(
                LIBXS_DATATYPE_F64, 'N', 'N', m, p, m, m, m, m,
                &alpha, &beta, NULL);
              for (i = 0; i < p; ++i) {
                memcpy(xmat + (size_t)i * m, model->entries[i].inputs,
                  (size_t)m * sizeof(double));
              }
              libxs_gemm_call(gemm, model->decompose_mat, xmat, ymat);
            }
            for (i = 0; i < p; ++i) {
              memcpy(model->entries[i].inputs, ymat + (size_t)i * m,
                (size_t)m * sizeof(double));
            }
          }
          LIBXS_PREDICT_FREE(ymat, ymat_pool);
          LIBXS_PREDICT_FREE(xmat, xmat_pool);
        }
      }
    }
  }
  LIBXS_PREDICT_FREE(mean, pool_mean);
  LIBXS_PREDICT_FREE(cov, pool_cov);
  LIBXS_PREDICT_FREE(evec, pool_evec);
  LIBXS_PREDICT_FREE(eval, pool_eval);
}


LIBXS_API_INLINE void internal_libxs_predict_fisher_build(libxs_predict_t* model)
{
  const int p = model->nentries;
  const int m = model->ninputs;
  int nclasses = 0, j, i, ci;
  int class_id[128], class_count[128];
  /**
   * Present values per class and per dimension. A class count alone cannot
   * normalize a mean here: missingness need not be spread evenly over the
   * classes, and dividing a partial sum by the full count would report a
   * discriminant that shrinks with how much of the column is absent. The
   * tables span every input rather than a fixed 128: a wider table
   * (APSFailure's 170 inputs) overran them on the stack once the mode trial
   * tried this mode on any classifier. Without the tables nothing is scored
   * (np is zero) and the model keeps no weights, as with a single class.
   */
  int dn_pool = 0, mean_pool = 0, var_pool = 0, score_pool = 0;
  int *const class_dn = (int*)LIBXS_PREDICT_MALLOC(
    (size_t)128 * (size_t)m * sizeof(int), dn_pool);
  double *const class_mean = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)128 * (size_t)m * sizeof(double), mean_pool);
  double *const class_var = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)128 * (size_t)m * sizeof(double), var_pool);
  double *const scores = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)2 * (size_t)m * sizeof(double), score_pool);
  const int np = (NULL != class_dn && NULL != class_mean && NULL != class_var
    && NULL != scores) ? p : 0;
  memset(class_count, 0, sizeof(class_count));
  if (0 < np) {
    memset(class_dn, 0, (size_t)128 * (size_t)m * sizeof(int));
    memset(class_mean, 0, (size_t)128 * (size_t)m * sizeof(double));
    memset(class_var, 0, (size_t)128 * (size_t)m * sizeof(double));
    memset(scores, 0, (size_t)2 * (size_t)m * sizeof(double));
  }
  for (i = 0; i < np; ++i) {
    const int label = LIBXS_ROUNDX(int, model->entries[i].outputs[0]);
    int found = 0;
    for (ci = 0; ci < nclasses; ++ci) {
      if (class_id[ci] == label) { found = 1; break; }
    }
    if (0 == found && nclasses < 128) { class_id[nclasses] = label; ci = nclasses++; }
    if (ci < 128) {
      ++class_count[ci];
      for (j = 0; j < m; ++j) {
        const double v = model->entries[i].inputs[j];
        if (LIBXS_NOTNAN(v)) {
          class_mean[ci * m + j] += v;
          ++class_dn[ci * m + j];
        }
      }
    }
  }
  for (ci = 0; ci < nclasses; ++ci) {
    for (j = 0; j < m; ++j) {
      if (0 < class_dn[ci * m + j]) class_mean[ci * m + j] /= class_dn[ci * m + j];
    }
  }
  for (i = 0; i < np; ++i) {
    const int label = LIBXS_ROUNDX(int, model->entries[i].outputs[0]);
    for (ci = 0; ci < nclasses; ++ci) {
      if (class_id[ci] == label) {
        for (j = 0; j < m; ++j) {
          const double v = model->entries[i].inputs[j];
          if (LIBXS_NOTNAN(v)) {
            const double d = v - class_mean[ci * m + j];
            class_var[ci * m + j] += d * d;
          }
        }
        break;
      }
    }
  }
  if (nclasses >= 2 && 1 == model->noutputs) {
    double *const sorted_scores = scores + m, thr;
    for (j = 0; j < m; ++j) {
      double between = 0, within = 0, grand_mean = 0;
      int total_n = 0;
      for (ci = 0; ci < nclasses; ++ci) {
        if (0 < class_dn[ci * m + j]) {
          grand_mean += class_mean[ci * m + j] * class_dn[ci * m + j];
          total_n += class_dn[ci * m + j];
          within += class_var[ci * m + j];
        }
      }
      if (0 < total_n) grand_mean /= total_n;
      for (ci = 0; ci < nclasses; ++ci) {
        if (0 < class_dn[ci * m + j]) {
          const double d = class_mean[ci * m + j] - grand_mean;
          between += class_dn[ci * m + j] * d * d;
        }
      }
      scores[j] = (within > 0 ? (between / within) : 0.0);
    }
    memcpy(sorted_scores, scores, (size_t)m * sizeof(double));
    libxs_sort(sorted_scores, m, sizeof(double), libxs_cmp_f64, NULL);
    thr = sorted_scores[m / 2];
    if (NULL == model->weights) {
      model->weights = (double*)malloc((size_t)m * sizeof(double));
    }
    if (NULL != model->weights) {
      for (j = 0; j < m; ++j) {
        model->weights[j] = (scores[j] >= thr ? sqrt(scores[j]) : 0.0);
      }
    }
  }
  LIBXS_PREDICT_FREE(scores, score_pool);
  LIBXS_PREDICT_FREE(class_var, var_pool);
  LIBXS_PREDICT_FREE(class_mean, mean_pool);
  LIBXS_PREDICT_FREE(class_dn, dn_pool);
}


/**
 * Classes of the single output in ascending order, or zero where a score
 * cannot apply: more than one output, a series, or an output with more
 * distinct values than the trial would read as discrete (sqrt of the entries,
 * as in internal_libxs_predict_decompose_kind) or than LIBXS_PREDICT_SCOREMAXK.
 */
LIBXS_API_INLINE int internal_libxs_predict_score_classes(
  const libxs_predict_t* model, int label[])
{
  const int p = model->nentries;
  const int kmax = LIBXS_MIN(LIBXS_PREDICT_SCOREMAXK,
    (int)(sqrt((double)p) + 0.5));
  int nk = 0, i, k;
  if (1 == model->noutputs && 0 >= model->nseries && 0 < model->ninputs
    && 0 == model->quantity)
  {
    for (i = 0; i < p && 0 <= nk; ++i) {
      const double v = model->entries[i].outputs[0];
      if (LIBXS_NOTNAN(v)) {
        const int y = LIBXS_ROUNDX(int, v);
        k = nk;
        while (0 < k && label[k - 1] > y) --k;
        if (0 == k || label[k - 1] != y) {
          if (nk < kmax) {
            memmove(label + k + 1, label + k, (size_t)(nk - k) * sizeof(int));
            label[k] = y;
            ++nk;
          }
          else nk = -1;
        }
      }
    }
  }
  return (2 <= nk) ? nk : 0;
}


/**
 * Modes a score applies to. Fisher is not one: its weights come from the raw
 * inputs and multiply a score that already carries what they measure, so the
 * inputs it keeps were weighed twice and the ones it drops lost their score,
 * which cost 1.4 to 3.7 points on the crystal corpus against its rank.
 */
LIBXS_API_INLINE int internal_libxs_predict_score_mode(int decompose)
{
  return (LIBXS_PREDICT_RAW == decompose || LIBXS_PREDICT_HKNN == decompose)
    ? 1 : 0;
}


/**
 * Fits the score coordinates over the rank knots: per input, the entries are
 * counted into equal-population bins of their rank by class, and a bin is
 * placed by the leading principal coordinates of a correspondence analysis of
 * that table. Principal rather than standard coordinates keep the inertia, so
 * an axis that separates the classes is long and one that does not is short.
 *
 * One coordinate cannot hold more than two classes apart: with several classes
 * of similar weight the leading eigenvalues tie, and any one direction in their
 * span merges some of them. An input therefore spans every coordinate whose
 * eigenvalue rises above what chance gives a table of its shape, at most
 * LIBXS_PREDICT_SCOREDIMS, and none where nothing does. The chance level is the
 * edge of the eigenvalue spectrum of an independent table, (sqrt(B-1) +
 * sqrt(K-1))^2 / n for B bins and K classes, so nothing about it is tuned.
 *
 * The table is fitted on every entry and the corpus is placed with it, which
 * is safe here and would not be for a learner fitting on the placed values:
 * a neighbour distance passes stored entries and queries through the same
 * function, whereas a tree splitting on such a column finds the label each
 * entry put into its own bin. A forest reads raw inputs and never sees this.
 */
LIBXS_API_INLINE int internal_libxs_predict_fit_scores(libxs_predict_t* model)
{
  const int m = model->ninputs, p = model->nentries;
  const int nb = LIBXS_PREDICT_SCOREBINS;
  /* one pseudo-entry spread by the prior keeps an empty bin at the prior */
  const double alpha = 1.0;
  int label[LIBXS_PREDICT_SCOREMAXK];
  double prior[LIBXS_PREDICT_SCOREMAXK];
  int cls_pool = 0, tab_pool = 0, result = EXIT_SUCCESS;
  const int nk = internal_libxs_predict_score_classes(model, label);
  const int nd = LIBXS_PREDICT_SCOREDIMS;
  int* cls = (int*)LIBXS_PREDICT_MALLOC((size_t)p * sizeof(int), cls_pool);
  /* counts and shares (nb x nk), cross product and eigenvectors (nb x nb),
   * eigenvalues, masses and bin populations (nb each) */
  double* tab = (double*)LIBXS_PREDICT_MALLOC(((size_t)2 * nb * nk
    + (size_t)2 * nb * nb + (size_t)3 * nb) * sizeof(double), tab_pool);
  free(model->input_score);
  free(model->input_sdim);
  model->input_score = (double*)malloc((size_t)m * nd * nb * sizeof(double));
  model->input_sdim = (int*)malloc((size_t)m * sizeof(int));
  if (0 < nk && NULL != cls && NULL != tab && NULL != model->input_score
    && NULL != model->input_sdim && NULL != model->input_knot)
  {
    double* const cnt = tab;
    double* const shr = cnt + (size_t)nb * nk;
    double* const cross = shr + (size_t)nb * nk;
    double* const evec = cross + (size_t)nb * nb;
    double* const eval = evec + (size_t)nb * nb;
    double* const mass = eval + nb;
    double* const pop = mass + nb;
    int nlab = 0, nkept = 0, jbest = -1, i, j, k, b, c, t;
    double lbest = 0;
    for (k = 0; k < nk; ++k) prior[k] = 0;
    for (i = 0; i < p; ++i) {
      const double v = model->entries[i].outputs[0];
      cls[i] = -1;
      if (LIBXS_NOTNAN(v)) {
        const int y = LIBXS_ROUNDX(int, v);
        k = 0;
        while (k < nk && label[k] != y) ++k;
        if (k < nk) {
          cls[i] = k;
          prior[k] += 1;
          ++nlab;
        }
      }
    }
    for (k = 0; k < nk; ++k) prior[k] /= nlab;
    for (j = 0; j < m; ++j) {
      const double* knot = internal_libxs_predict_knot(model, j);
      double* const score = model->input_score + (size_t)j * nd * nb;
      double total = 0;
      for (b = 0; b < nd * nb; ++b) score[b] = 0;
      model->input_sdim[j] = 0;
      if (NULL != knot) {
        memset(cnt, 0, (size_t)nb * nk * sizeof(double));
        memset(pop, 0, (size_t)nb * sizeof(double));
        for (i = 0; i < p; ++i) {
          const double v = model->entries[i].inputs[j];
          if (0 <= cls[i] && LIBXS_NOTNAN(v)) {
            const double u = internal_libxs_predict_rank(knot, v);
            b = LIBXS_CLMP((int)(u * nb), 0, nb - 1);
            cnt[(size_t)b * nk + cls[i]] += 1;
            pop[b] += 1;
          }
        }
        for (b = 0; b < nb; ++b) total += pop[b] + alpha;
        for (b = 0; b < nb; ++b) {
          const double r = (pop[b] + alpha) / total;
          mass[b] = r;
          for (k = 0; k < nk; ++k) {
            const double share = (cnt[(size_t)b * nk + k] + alpha * prior[k])
              / (pop[b] + alpha);
            shr[(size_t)b * nk + k] = sqrt(r) * (share - prior[k])
              / sqrt(prior[k]);
          }
        }
        for (b = 0; b < nb; ++b) {
          for (c = 0; c < nb; ++c) {
            double s = 0;
            for (k = 0; k < nk; ++k) {
              s += shr[(size_t)b * nk + k] * shr[(size_t)c * nk + k];
            }
            cross[(size_t)b * nb + c] = s;
          }
        }
        internal_libxs_predict_eigen(cross, nb, evec, eval);
        { const double nval = total - nb * alpha;
          const double edge = sqrt((double)nb - 1) + sqrt((double)nk - 1);
          const double chance = (0 < nval) ? (edge * edge / nval) : DBL_MAX;
          const int tmax = LIBXS_MIN(nd, LIBXS_MIN(nk - 1, nb));
          for (t = 0; t < tmax; ++t) {
            double* const st = score + (size_t)t * nb;
            double top = 0;
            for (b = 0; b < nb; ++b) {
              st[b] = evec[(size_t)b * nb + t] * sqrt(LIBXS_MAX(eval[t], 0.0))
                / sqrt(mass[b]);
              if (LIBXS_FABS(st[b]) > LIBXS_FABS(top)) top = st[b];
            }
            /* an eigenvector's sign is arbitrary; fixing it makes a rebuild exact */
            if (0 > top) {
              for (b = 0; b < nb; ++b) st[b] = -st[b];
            }
            if (eval[t] > chance && t == model->input_sdim[j]) {
              ++model->input_sdim[j];
            }
          }
          /* the fewest leading coordinates that carry the share asked for */
          if (LIBXS_PREDICT_SCORESHARE < 1.0 && 1 < model->input_sdim[j]) {
            const int width = model->input_sdim[j];
            double signal = 0, cum = 0;
            int keep = 0;
            for (t = 0; t < width; ++t) signal += eval[t] - chance;
            while (keep < width && cum < LIBXS_PREDICT_SCORESHARE * signal) {
              cum += eval[keep] - chance;
              ++keep;
            }
            model->input_sdim[j] = keep;
          }
          if (eval[0] > lbest || 0 > jbest) {
            lbest = eval[0];
            jbest = j;
          }
          nkept += model->input_sdim[j];
        }
      }
    }
    /* a space of no dimension answers nothing; the strongest input is kept */
    if (0 == nkept && 0 <= jbest) model->input_sdim[jbest] = 1;
    internal_libxs_predict_coords(model);
  }
  else {
    free(model->input_score);
    free(model->input_sdim);
    model->input_score = NULL;
    model->input_sdim = NULL;
    model->ncoord = m;
    result = EXIT_FAILURE;
  }
  LIBXS_PREDICT_FREE(tab, tab_pool);
  LIBXS_PREDICT_FREE(cls, cls_pool);
  return result;
}


LIBXS_API_INLINE void internal_libxs_predict_setdiff_build(libxs_predict_t* model)
{
  const int p = model->nentries;
  const int m = model->ninputs;
  const int n = model->noutputs;
  int nclasses = 0, j, i, a, b;
  int class_id[128], class_count[128];
  /* scores span every input; without them nothing is scored (np is zero) */
  int score_pool = 0;
  double *const scores = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)2 * (size_t)m * sizeof(double), score_pool);
  double *const sorted_scores = (NULL != scores) ? (scores + m) : NULL;
  const int np = (NULL != scores) ? p : 0;
  double thr;
  memset(class_count, 0, sizeof(class_count));
  if (0 < np) memset(scores, 0, (size_t)2 * (size_t)m * sizeof(double));
  for (i = 0; i < np; ++i) {
    const int label = LIBXS_ROUNDX(int, model->entries[i].outputs[0]);
    int found = 0, ci;
    for (ci = 0; ci < nclasses; ++ci) {
      if (class_id[ci] == label) { ++class_count[ci]; found = 1; break; }
    }
    if (0 == found && nclasses < 128) {
      class_id[nclasses] = label;
      class_count[nclasses] = 1;
      ++nclasses;
    }
  }
  if (nclasses >= 2 && 1 == n) {
  for (j = 0; j < m; ++j) {
    double score = 0;
    int npairs = 0;
    { double fmin = 0, fmax = 0, frange;
      int seen = 0;
      /* the range spans the values present, so a gap widens nothing */
      for (i = 0; i < p; ++i) {
        const double v = model->entries[i].inputs[j];
        if (LIBXS_NOTNAN(v)) {
          if (0 == seen) { fmin = v; fmax = v; seen = 1; }
          else {
            if (v < fmin) fmin = v;
            if (v > fmax) fmax = v;
          }
        }
      }
      frange = fmax - fmin;
      if (frange <= 0) frange = 1.0;
      for (a = 0; a < nclasses; ++a) {
        for (b = a + 1; b < nclasses; ++b) {
          int ca_pool = 0, cb_pool = 0;
          double* va = (double*)LIBXS_PREDICT_MALLOC(
            (size_t)class_count[a] * sizeof(double), ca_pool);
          double* vb = (double*)LIBXS_PREDICT_MALLOC(
            (size_t)class_count[b] * sizeof(double), cb_pool);
          if (NULL != va && NULL != vb) {
            int na = 0, nb = 0;
            for (i = 0; i < p; ++i) {
              const int label = LIBXS_ROUNDX(int, model->entries[i].outputs[0]);
              const double v = model->entries[i].inputs[j];
              /* an absent value separates nothing, so it joins neither side */
              if (LIBXS_NOTNAN(v)) {
                if (label == class_id[a]) va[na++] = v;
                else if (label == class_id[b]) vb[nb++] = v;
              }
            }
            if (0 < na && 0 < nb) {
              const int sd = libxs_setdiff(LIBXS_DATATYPE_F64,
                va, na, vb, nb, frange * 0.05);
              score += (double)sd / LIBXS_MAX(na, nb);
              ++npairs;
            }
          }
          LIBXS_PREDICT_FREE(vb, cb_pool);
          LIBXS_PREDICT_FREE(va, ca_pool);
        }
      }
    }
      scores[j] = (npairs > 0) ? score / npairs : 0.0;
    }
    memcpy(sorted_scores, scores, (size_t)m * sizeof(double));
    libxs_sort(sorted_scores, m, sizeof(double), libxs_cmp_f64, NULL);
    thr = sorted_scores[m / 2];
    if (NULL == model->weights) {
      model->weights = (double*)malloc((size_t)m * sizeof(double));
    }
    if (NULL != model->weights) {
      for (j = 0; j < m; ++j) {
        model->weights[j] = (scores[j] >= thr) ? scores[j] : 0.0;
      }
    }
  }
  LIBXS_PREDICT_FREE(scores, score_pool);
}


/**
 * Contiguous partition of count items over ntasks, balanced to within one.
 *
 * Ceiling division gives every task the same rounded-up share and leaves the
 * remainder to the last one, which is the task that then decides when everybody
 * is finished: at 100 trees over 16 tasks it hands fourteen tasks seven trees,
 * one task two, and the last none at all. Spreading the remainder over the
 * leading tasks instead costs one item of imbalance at most, keeps each task's
 * range contiguous, and leaves no task idle while another still works.
 */
LIBXS_API_INLINE void internal_libxs_predict_split(int count, int tid,
  int ntasks, int* begin, int* end)
{
  const int base = (0 < ntasks) ? (count / ntasks) : count;
  const int rem = (0 < ntasks) ? (count % ntasks) : 0;
  const int lo = tid * base + LIBXS_MIN(tid, rem);
  *begin = LIBXS_MIN(lo, count);
  *end = LIBXS_MIN(lo + base + ((tid < rem) ? 1 : 0), count);
}


/**
 * Assembles one cluster from its members, which sorted_idx lists and centroid
 * summarizes: the members in Hilbert order with their normalized points, weights,
 * radius and input hashes, and per output column the values, their mean
 * and variance, and the fit internal_libxs_predict_cluster_refit chooses. outs maps
 * a column to the output it holds, NULL for all nout outputs in order: a flat
 * cluster holds every output, an hKNN per-output cluster those of its group. One
 * assembly for both, so a per-output cluster answers with what a flat one has.
 */
LIBXS_API_INLINE int internal_libxs_predict_cluster_assemble(
  const libxs_predict_t* model, internal_libxs_predict_cluster_t* cl,
  int order, const int outs[], int nout)
{
  const int nc = cl->nentries, m = model->ninputs, mc = model->ncoord;
  int result = EXIT_SUCCESS, j, k, maxorder;
  cl->sorted_dist = (double*)malloc((size_t)nc * sizeof(double));
  cl->order = (int*)malloc((size_t)nout * sizeof(int));
  cl->interpolated = (int*)malloc((size_t)nout * sizeof(int));
  cl->mode = (int*)malloc((size_t)nout * sizeof(int));
  cl->ndistinct = (int*)malloc((size_t)nout * sizeof(int));
  if (NULL == cl->sorted_dist
    || NULL == cl->order || NULL == cl->interpolated
    || NULL == cl->mode || NULL == cl->ndistinct)
  {
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    int pool_inmat = 0, pool_perm = 0, pool_emap = 0;
    double *const inmat = (double*)LIBXS_PREDICT_MALLOC((size_t)nc * (size_t)m * sizeof(double), pool_inmat);
    int *const sort_perm = (int*)LIBXS_PREDICT_MALLOC((size_t)nc * sizeof(int), pool_perm);
    /* the sort permutes sorted_idx into itself, hence a copy to read from */
    int *const entry_map = (int*)LIBXS_PREDICT_MALLOC((size_t)nc * sizeof(int), pool_emap);
    if (NULL == inmat || NULL == sort_perm || NULL == entry_map) {
      result = EXIT_FAILURE;
    }
    else {
      int ki;
      memcpy(entry_map, cl->sorted_idx, (size_t)nc * sizeof(int));
      for (ki = 0; ki < nc; ++ki) {
        const double *const src = model->entries[entry_map[ki]].inputs;
        for (k = 0; k < m; ++k) {
          inmat[(size_t)k * nc + ki] = src[k];
        }
      }
      libxs_sort_smooth(LIBXS_SORT_HILBERT, nc, m, inmat, nc,
        LIBXS_DATATYPE_F64, sort_perm);
      for (k = 0; k < nc; ++k) {
        cl->sorted_idx[k] = entry_map[sort_perm[k]];
      }
      cl->kd_pts = (double*)malloc((size_t)nc * (size_t)mc * sizeof(double));
      if (0 != model->has_eweight && NULL == cl->eweight) {
        cl->eweight = (double*)malloc((size_t)nc * sizeof(double));
      }
      /* a build failure: without the points the cluster cannot be
       * searched, and without the weights it would answer unweighted */
      if (NULL == cl->kd_pts
        || (0 != model->has_eweight && NULL == cl->eweight))
      {
        result = EXIT_FAILURE;
      }
      else {
        cl->dmax = 0;
        for (k = 0; k < nc; ++k) {
          internal_libxs_predict_normalize(model,
            model->entries[cl->sorted_idx[k]].inputs,
            cl->kd_pts + (size_t)k * mc);
          if (NULL != cl->eweight) {
            cl->eweight[k] = model->entries[cl->sorted_idx[k]].weight;
          }
          /* normalized, as the centroid and every distance compared with
           * dmax are; the raw inputs measured against it mixed units */
          cl->sorted_dist[k] = sqrt(internal_libxs_predict_dist2(
            cl->kd_pts + (size_t)k * mc, cl->centroid, mc,
            model->has_missing));
          if (cl->sorted_dist[k] > cl->dmax) cl->dmax = cl->sorted_dist[k];
        }
        if (cl->dmax <= 0.0) cl->dmax = 1.0;
        result = internal_libxs_predict_cluster_ihash(model, cl);
      }
    }
    LIBXS_PREDICT_FREE(entry_map, pool_emap);
    LIBXS_PREDICT_FREE(sort_perm, pool_perm);
    LIBXS_PREDICT_FREE(inmat, pool_inmat);
  }
  if (EXIT_SUCCESS == result) {
    maxorder = LIBXS_MIN(nc - 1, order);
    maxorder = LIBXS_MIN(maxorder, LIBXS_FPRINT_MAXORDER);
    if (maxorder < 1) maxorder = 1;
    cl->maxorder = maxorder;
    cl->coeffs = (double*)calloc((size_t)nout * (size_t)(maxorder + 1), sizeof(double));
    cl->errors = (double*)calloc((size_t)nout, sizeof(double));
    cl->out_rms = (double*)calloc((size_t)nout, sizeof(double));
    cl->raw_outputs = (double*)malloc((size_t)nc * (size_t)nout * sizeof(double));
    cl->out_mean = (double*)calloc((size_t)nout, sizeof(double));
    cl->out_var = (double*)calloc((size_t)nout, sizeof(double));
    if (NULL == cl->coeffs || NULL == cl->errors || NULL == cl->out_rms
      || NULL == cl->raw_outputs
      || NULL == cl->out_mean || NULL == cl->out_var)
    {
      result = EXIT_FAILURE;
    }
    else {
      for (k = 0; k < nc; ++k) {
        for (j = 0; j < nout; ++j) {
          cl->raw_outputs[(size_t)k * nout + j] =
            model->entries[cl->sorted_idx[k]].outputs[(NULL != outs) ? outs[j] : j];
          cl->out_mean[j] += model->entries[cl->sorted_idx[k]].outputs[(NULL != outs) ? outs[j] : j];
        }
      }
      for (j = 0; j < nout; ++j) cl->out_mean[j] /= nc;
      for (k = 0; k < nc; ++k) {
        for (j = 0; j < nout; ++j) {
          const double d = cl->raw_outputs[(size_t)k * nout + j] - cl->out_mean[j];
          cl->out_var[j] += d * d;
        }
      }
      for (j = 0; j < nout; ++j) cl->out_var[j] /= nc;
    }
  }
  if (EXIT_SUCCESS == result) {
    int disc_pool = 0;
    int* const disc = (NULL != model->discrete) ? (int*)LIBXS_PREDICT_MALLOC(
      (size_t)nout * sizeof(int), disc_pool) : NULL;
    for (j = 0; j < nout && NULL != disc; ++j) {
      disc[j] = model->discrete[(NULL != outs) ? outs[j] : j];
    }
    internal_libxs_predict_cluster_refit(cl, nout, 1, disc);
    LIBXS_PREDICT_FREE(disc, disc_pool);
  }
  return result;
}


/**
 * Decide once per build which outputs are discrete: every value the corpus holds
 * is an integer, and there are at most LIBXS_PREDICT_TRIALMAXK of them, the rule
 * the trial scores by misses. Deciding it per cluster from the distinct count
 * alone sent a tile size with more values than the root of its cluster to the
 * average; voting such outputs instead matched 1.4 points more of the tuned
 * parameters of GPU kernels, and none of a real-valued case. An integral count is
 * what separates a choice from a quantised quantity: a magnitude in tenths has
 * as few values but is no category, and voting it cost an earthquake case 11%.
 */
LIBXS_API_INLINE int internal_libxs_predict_discrete_all(libxs_predict_t* model)
{
  const int p = model->nentries, n = model->noutputs;
  int result = EXIT_SUCCESS, i, j;
  free(model->discrete);
  model->discrete = (int*)calloc((size_t)n, sizeof(int));
  if (NULL == model->discrete) result = EXIT_FAILURE;
  for (j = 0; j < n && EXIT_SUCCESS == result; ++j) {
    /* a set and not a sort: either test fails early, and a label has few values */
    double seen[LIBXS_PREDICT_TRIALMAXK];
    int nd = 0, discrete = (0 < p && 0 == model->quantity) ? 1 : 0, k;
    for (i = 0; i < p && 0 != discrete; ++i) {
      const double v = model->entries[i].outputs[j];
      if (v != floor(v)) discrete = 0;
      else {
        for (k = 0; k < nd && seen[k] != v; ++k);
        if (k == nd) {
          if (nd < LIBXS_PREDICT_TRIALMAXK) seen[nd++] = v;
          else discrete = 0;
        }
      }
    }
    model->discrete[j] = discrete;
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_seen_equal(
  const double a[], const double b[], int width)
{
  int i = 0;
  while (i < width
    && internal_libxs_predict_canon(a[i]) == internal_libxs_predict_canon(b[i]))
  {
    ++i;
  }
  return (i == width) ? 1 : 0;
}


/* room for one more row, the slots kept at most half full */
LIBXS_API_INLINE int internal_libxs_predict_seen_grow(
  internal_libxs_predict_seen_t* seen)
{
  int result = EXIT_SUCCESS;
  if (seen->nrows == seen->cap) {
    const int cap = (0 < seen->cap) ? (2 * seen->cap) : 1024;
    double* rows = (double*)realloc(seen->rows,
      (size_t)cap * (size_t)seen->width * sizeof(double));
    unsigned int* hash = NULL;
    int* tag = NULL;
    if (NULL != rows) {
      seen->rows = rows;
      hash = (unsigned int*)realloc(seen->hash, (size_t)cap * sizeof(unsigned int));
    }
    if (NULL != hash) {
      seen->hash = hash;
      tag = (int*)realloc(seen->tag, (size_t)cap * sizeof(int));
    }
    if (NULL != tag) {
      seen->tag = tag;
      seen->cap = cap;
    }
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && seen->nslot < 2 * (seen->nrows + 1)) {
    const int nslot = (0 < seen->nslot) ? (2 * seen->nslot) : 2048;
    int* slot = (int*)malloc((size_t)nslot * sizeof(int));
    if (NULL != slot) {
      int i, s;
      for (s = 0; s < nslot; ++s) slot[s] = -1;
      for (i = 0; i < seen->nrows; ++i) {
        s = (int)(seen->hash[i] & (unsigned int)(nslot - 1));
        while (0 <= slot[s]) s = (s + 1) & (nslot - 1);
        slot[s] = i;
      }
      free(seen->slot);
      seen->slot = slot;
      seen->nslot = nslot;
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


/**
 * 1 if the row is new and now recorded, 0 if an earlier row had it, -1 if out of
 * memory. at receives the index of the recorded row either way (its tag -1 when new).
 */
LIBXS_API_INLINE int internal_libxs_predict_seen_admit(
  internal_libxs_predict_seen_t* seen, const double row[], int* at)
{
  const int width = seen->width;
  /* hashed as equality reads it (internal_libxs_predict_ihash) */
  const uint64_t h64 = internal_libxs_predict_ihash(row, width);
  const unsigned int h = (unsigned int)(h64 ^ (h64 >> 32));
  int result = (EXIT_SUCCESS == internal_libxs_predict_seen_grow(seen)) ? 1 : -1;
  *at = -1;
  if (0 < result) {
    int s = (int)(h & (unsigned int)(seen->nslot - 1));
    while (0 <= seen->slot[s] && 0 < result) {
      const int r = seen->slot[s];
      if (h == seen->hash[r] && 0 != internal_libxs_predict_seen_equal(
        seen->rows + (size_t)r * width, row, width))
      {
        *at = r;
        result = 0;
      }
      else s = (s + 1) & (seen->nslot - 1);
    }
    if (0 < result) {
      memcpy(seen->rows + (size_t)seen->nrows * width, row,
        (size_t)width * sizeof(double));
      seen->hash[seen->nrows] = h;
      seen->tag[seen->nrows] = -1;
      *at = seen->nrows;
      seen->slot[s] = seen->nrows++;
    }
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_predict_seen_free(
  internal_libxs_predict_seen_t* seen)
{
  free(seen->rows);
  free(seen->hash);
  free(seen->tag);
  free(seen->slot);
}


/**
 * Sets model->input_rep for a table whose inputs repeat (NULL otherwise, or for a
 * series, whose windows overlap by construction). Absent inputs compare equal.
 */
LIBXS_API_INLINE void internal_libxs_predict_input_groups(libxs_predict_t* model)
{
  const int p = model->nentries;
  free(model->input_rep);
  model->input_rep = NULL;
  if (1 < p && 0 >= model->nseries && 0 >= model->nts) {
    int* rep = (int*)malloc((size_t)p * sizeof(int));
    internal_libxs_predict_seen_t seen;
    int i, nrep = 0, ok = (NULL != rep) ? 1 : 0;
    memset(&seen, 0, sizeof(seen));
    seen.width = model->ninputs;
    for (i = 0; i < p && 0 != ok; ++i) {
      int at;
      const int admit = internal_libxs_predict_seen_admit(&seen,
        model->entries[i].inputs, &at);
      if (0 < admit) { seen.tag[at] = i; rep[i] = i; }
      else if (0 == admit) { rep[i] = seen.tag[at]; ++nrep; }
      else ok = 0;
    }
    internal_libxs_predict_seen_free(&seen);
    if (0 != ok && 0 < nrep) model->input_rep = rep;
    else free(rep);
  }
}


#include "libxs_predict_cat.h"
#include "libxs_predict_rf.h"
#include "libxs_predict_pair.h"
#include "libxs_predict_line.h"
#include "libxs_predict_smooth.h"
#include "libxs_predict_gbt.h"
#include "libxs_predict_hknn.h"
#include "libxs_predict_tsline.h"


LIBXS_API_INLINE int internal_libxs_predict_grow(libxs_predict_t* model)
{
  int result = EXIT_SUCCESS;
  if (model->nentries >= model->capacity) {
    const int newcap = (0 < model->capacity) ? (model->capacity * 2) : 64;
    internal_libxs_predict_entry_t* ne = (internal_libxs_predict_entry_t*)realloc(
      model->entries, (size_t)newcap * sizeof(internal_libxs_predict_entry_t));
    if (NULL != ne) {
      memset(ne + model->capacity, 0,
        (size_t)(newcap - model->capacity) * sizeof(internal_libxs_predict_entry_t));
      model->entries = ne;
      model->capacity = newcap;
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


/**
 * Address of entry i in the arena, growing it first. Every pointer into the
 * arena is re-seated afterwards, because realloc is free to move the block and
 * the entries hold addresses into it rather than offsets.
 */
LIBXS_API_INLINE double* internal_libxs_predict_slot(
  libxs_predict_t* model, int index)
{
  const size_t stride = (size_t)model->ninputs + model->noutputs;
  double* result = NULL;
  if (0 <= index && index >= model->arena_capacity) {
    const int grown = (0 < model->arena_capacity)
      ? (model->arena_capacity * 2) : 64;
    /* doubling alone does not reach an index that was jumped to */
    const int newcap = (grown > index) ? grown : (index + 1);
    double* na = (double*)realloc(model->arena,
      (size_t)newcap * stride * sizeof(double));
    if (NULL != na) {
      int i;
      model->arena = na;
      model->arena_capacity = newcap;
      for (i = 0; i < model->nentries; ++i) {
        model->entries[i].inputs = na + (size_t)i * stride;
        model->entries[i].outputs = na + (size_t)i * stride + model->ninputs;
      }
    }
  }
  if (NULL != model->arena && index < model->arena_capacity) {
    result = model->arena + (size_t)index * stride;
  }
  return result;
}


/* Coordinates a series window of w values takes (internal_libxs_predict_ts_shape). */
LIBXS_API_INLINE int internal_libxs_predict_ts_width(
  const libxs_predict_t* model, int w)
{
  int result = w;
  if (0 != model->ts_pyramid_eff && 2 * LIBXS_PREDICT_PYRAMID <= w) {
    int used = LIBXS_PREDICT_PYRAMID, b = LIBXS_PREDICT_PYRAMID;
    result = LIBXS_PREDICT_PYRAMID;
    while (used + b <= w) {
      used += b;
      b *= 2;
      ++result;
    }
  }
  return result;
}


/**
 * Values a caller hands over per query: the windows as given and what follows
 * them for a series, the inputs otherwise. A series stores fewer coordinates
 * than that once it is differenced, extended by differences, or read as a
 * pyramid, and rows of queries are laid out by what the caller holds.
 */
LIBXS_API_INLINE int internal_libxs_predict_rowsize(const libxs_predict_t* model)
{
  return (0 < model->nseries && 0 < model->window)
    ? (model->nseries * model->window + model->naux) : model->ninputs;
}


/* Non-zero where a window is not read as it is given. */
LIBXS_API_INLINE int internal_libxs_predict_ts_shaped(
  const libxs_predict_t* model, int w)
{
  return (0 < model->ts_level_eff
    || w != internal_libxs_predict_ts_width(model, w)) ? 1 : 0;
}


/* The transform the target's window is read through: its output transform where the window is assembled. */
LIBXS_API_INLINE int internal_libxs_predict_ts_transform(
  const libxs_predict_t* model)
{
  return (NULL != model->transforms && (0 < model->naux || 0 < model->nderiv))
    ? model->transforms[model->target] : 0;
}


/* What a future of output j is stored relative to, given the target's level. */
LIBXS_API_INLINE double internal_libxs_predict_ts_offset(
  const libxs_predict_t* model, int j, double level)
{
  return (0 >= model->ts_level_eff) ? 0.0 : ((NULL != model->transforms)
    ? internal_libxs_predict_fwd(model->transforms[j], level) : level);
}


/**
 * Shapes the windows of the series (w values each, oldest first) into the
 * coordinates the distance reads, written to out, which is not lags: each
 * series relative to its level, the mean of its last ts_level_eff values, and
 * as a pyramid where that is in effect - the recent values as they are, older
 * ones as means over blocks that double in length going back, oldest first.
 * What is older than the last whole block is not read. The target's values and
 * its level pass through the transform its window is read through, so that
 * internal_libxs_predict_ts_assemble finds them transformed. Returns the
 * target's level as given: the stored futures are relative to it (see
 * internal_libxs_predict_ts_offset), and a forecast is given it back.
 */
LIBXS_API_INLINE double internal_libxs_predict_ts_shape(
  const libxs_predict_t* model, int w, const double* lags, double* out)
{
  const int s = model->nseries;
  const int wf = internal_libxs_predict_ts_width(model, w);
  const int nl = LIBXS_MIN(model->ts_level_eff, w);
  double result = 0;
  int si, i;
  for (si = 0; si < s; ++si) {
    const int tf = (si == model->target)
      ? internal_libxs_predict_ts_transform(model) : 0;
    const double* const x = lags + (size_t)si * w;
    double* const f = out + (size_t)si * wf;
    double level = 0, base;
    for (i = 0; i < nl; ++i) level += x[w - 1 - i];
    if (0 < nl) level /= nl;
    if (si == model->target) result = level;
    base = (0 < nl) ? internal_libxs_predict_fwd(tf, level) : 0.0;
    if (wf == w) {
      for (i = 0; i < w; ++i) f[i] = internal_libxs_predict_fwd(tf, x[i]) - base;
    }
    else {
      int at = w - LIBXS_PREDICT_PYRAMID, b = LIBXS_PREDICT_PYRAMID;
      int c = wf - LIBXS_PREDICT_PYRAMID;
      for (i = 0; i < LIBXS_PREDICT_PYRAMID; ++i) {
        f[c + i] = internal_libxs_predict_fwd(tf, x[at + i]) - base;
      }
      while (0 < c) {
        double sum = 0;
        at -= b;
        for (i = 0; i < b; ++i) sum += internal_libxs_predict_fwd(tf, x[at + i]);
        f[--c] = sum / b - base;
        b *= 2;
      }
    }
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_ts_diff_order(
  const libxs_predict_t* model)
{
  const int s = model->nseries;
  const int n = model->nts;
  const int tgt = model->target;
  const size_t shape = (size_t)n;
  const size_t stride = (size_t)s;
  libxs_fprint_t fp;
  int result = 0;
  if (n >= 4 && EXIT_SUCCESS == libxs_fprint(&fp, LIBXS_DATATYPE_F64,
    model->ts_buf + tgt, 1, &shape, &stride,
    LIBXS_MIN(3, n - 1), 0, 1, 0))
  {
    const double decay = libxs_fprint_decay(&fp);
    if (decay == decay && decay < 1.0) {
      result = 1;
    }
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_predict_ts_assemble(
  const libxs_predict_t* model, int w, const double* lags,
  const double* aux, double* out, int shaped)
{
  const int s = model->nseries;
  const int tgt = model->target;
  /* a shaped window arrives transformed (internal_libxs_predict_ts_shape) */
  const int tf = (NULL != model->transforms && 0 == shaped)
    ? model->transforms[tgt] : 0;
  int si, i, k;
  for (si = 0; si < s; ++si) {
    const int t = (si == tgt) ? tf : 0;
    for (i = 0; i < w; ++i) {
      out[si * w + i] = internal_libxs_predict_fwd(t, lags[si * w + i]);
    }
  }
  for (k = 0; k < model->nderiv; ++k) {
    const double* tl = out + (size_t)tgt * w;
    out[s * w + k] = (w - 2 - k >= 0)
      ? (tl[w - 1 - k] - tl[w - 2 - k]) : 0;
  }
  for (i = 0; i < model->naux; ++i) {
    out[s * w + model->nderiv + i] = (NULL != aux) ? aux[i] : 0;
  }
}


LIBXS_API_INLINE int internal_libxs_predict_ts_window_cap(
  const libxs_predict_t* model, int wmax)
{
  const int s = model->nseries;
  const int n = model->nts;
  const int aux_deriv = model->naux + model->nderiv;
  int wcap = (wmax > 0) ? (wmax - aux_deriv) / (s > 0 ? s : 1) : 0;
  const int wlim = n / 4;
  if (wcap <= 0) wcap = wlim;
  else if (wcap > wlim) wcap = wlim;
  return wcap;
}


LIBXS_API_INLINE int internal_libxs_predict_ts_window_acf(
  const libxs_predict_t* model, int wcap)
{
  const int s = model->nseries;
  const int n = model->nts;
  const int tgt = model->target;
  int best_w = 0, result = 0;
  int acf_pool = 0;
  double* acf;
  int maxlag;
  if (4 <= wcap) {
    maxlag = wcap + 1;
    acf = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)(maxlag + n) * sizeof(double), acf_pool);
    if (NULL != acf) {
      double* cx = acf + maxlag;
      double mean = 0;
      int i;
      for (i = 0; i < n; ++i) mean += model->ts_buf[i * s + tgt];
      mean /= n;
      for (i = 0; i < n; ++i) cx[i] = model->ts_buf[i * s + tgt] - mean;
      internal_libxs_autocorr(cx, n, 1, acf, maxlag);
      if (0 < acf[0]) {
        const double thresh = 1.0 / 2.71828182845904523536;
        int lag, found = 0;
        for (lag = 1; 0 == found && lag < maxlag; ++lag) {
          if (acf[lag] / acf[0] < thresh) { best_w = lag; found = 1; }
        }
        if (0 == found) {
          double prev = acf[1] / acf[0];
          for (lag = 2; 0 == found && lag < maxlag; ++lag) {
            const double r = acf[lag] / acf[0];
            if (r > prev) { best_w = lag - 1; found = 1; }
            prev = r;
          }
        }
        if (0 == best_w) best_w = wcap;
      }
      LIBXS_PREDICT_FREE(acf, acf_pool);
    }
    if (best_w < 4) best_w = (wcap >= 4) ? 4 : wcap;
    else if (best_w > wcap) best_w = wcap;
    result = best_w;
  }
  return result;
}


/* The features of the window starting at step t and the target's level; raw holds 2 * s * w values. */
LIBXS_API_INLINE double internal_libxs_predict_ts_window_feat(
  const libxs_predict_t* model, int w, int t, double* raw, double* feat)
{
  const int s = model->nseries;
  const int wf = internal_libxs_predict_ts_width(model, w);
  const double* lags = raw;
  double result = 0;
  int si, i;
  for (si = 0; si < s; ++si) {
    for (i = 0; i < w; ++i) {
      raw[si * w + i] = model->ts_buf[(t + i) * s + si];
    }
  }
  if (0 != internal_libxs_predict_ts_shaped(model, w)) {
    result = internal_libxs_predict_ts_shape(model, w, raw, raw + (size_t)s * w);
    lags = raw + (size_t)s * w;
  }
  if (model->naux > 0 || model->nderiv > 0) {
    const double* aux = (NULL != model->aux_buf)
      ? model->aux_buf + (size_t)(t + w) * model->naux : NULL;
    internal_libxs_predict_ts_assemble(model, wf, lags, aux, feat, (lags != raw) ? 1 : 0);
  }
  else {
    memcpy(feat, lags, (size_t)s * wf * sizeof(double));
  }
  return result;
}


LIBXS_API_INLINE double internal_libxs_predict_ts_window_score(
  const libxs_predict_t* model, int w)
{
  const int s = model->nseries;
  const int h = model->noutputs;
  const int tgt = model->target;
  const int nts = model->nts;
  const int m = s * internal_libxs_predict_ts_width(model, w)
    + model->nderiv + model->naux;
  const int nwin = nts - w - h + 1;
  double result = 1e30;
  /**
   * The proxy scores the first step only. Scoring the whole horizon instead
   * was available as a switch and is not kept: it moves the selected window
   * (14 to 20 on the monthly sunspot series) and recovers 0.1 of the 2.8
   * points that window selection costs at six steps
   * (Section 5, "What Automatic Selection Costs" in the paper), so the
   * objective was never what made the proxy prefer short windows. A switch
   * that changes the model and buys nothing is worse than no switch.
   */
  const int nsteps = 1;
  const int nval = (nwin / 5 > 256) ? 256 : (nwin / 5 > 0 ? nwin / 5 : 1);
  const int ntrain = nwin - nval;
  if (nwin >= 8 && 0 < m && ntrain >= 4) {
    int f_pool = 0, o_pool = 0, mn_pool = 0, rg_pool = 0, rw_pool = 0;
    double* feat = (double*)LIBXS_PREDICT_MALLOC((size_t)nwin * m * sizeof(double), f_pool);
    double* outs = (double*)LIBXS_PREDICT_MALLOC((size_t)nwin * h * sizeof(double), o_pool);
    double* mn = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), mn_pool);
    double* rg = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), rg_pool);
    double* raw = (double*)LIBXS_PREDICT_MALLOC((size_t)2 * s * w * sizeof(double), rw_pool);
    if (NULL != feat && NULL != outs && NULL != mn && NULL != rg && NULL != raw) {
      const int kk = (LIBXS_PREDICT_KNN < ntrain) ? LIBXS_PREDICT_KNN : ntrain;
      double err_sum = 0;
      int t, i, j, vi;
      for (t = 0; t < nwin; ++t) {
        const double level = internal_libxs_predict_ts_window_feat(model, w, t,
          raw, feat + (size_t)t * m);
        for (j = 0; j < h; ++j) {
          const double o = model->ts_buf[(t + w + j) * s + tgt];
          outs[(size_t)t * h + j] = ((NULL != model->transforms)
            ? internal_libxs_predict_fwd(model->transforms[j], o) : o)
            - internal_libxs_predict_ts_offset(model, j, level);
        }
      }
      for (j = 0; j < m; ++j) { mn[j] = feat[j]; rg[j] = feat[j]; }
      for (i = 1; i < ntrain; ++i) {
        for (j = 0; j < m; ++j) {
          const double v = feat[(size_t)i * m + j];
          if (v < mn[j]) mn[j] = v;
          if (v > rg[j]) rg[j] = v;
        }
      }
      for (j = 0; j < m; ++j) rg[j] -= mn[j];
      for (t = 0; t < nwin; ++t) {
        double* f = feat + (size_t)t * m;
        for (j = 0; j < m; ++j) {
          f[j] = (rg[j] > 0) ? (f[j] - mn[j]) / rg[j] : f[j];
          if (NULL != model->weights) f[j] *= model->weights[j];
        }
      }
      for (vi = ntrain; vi < nwin; ++vi) {
        const double* q = feat + (size_t)vi * m;
        double dist[LIBXS_PREDICT_KNN];
        int idx[LIBXS_PREDICT_KNN];
        int nfound = 0, worst = 0, step;
        for (i = 0; i < ntrain; ++i) {
          const double d = libxs_dist2(q, feat + (size_t)i * m, m);
          if (nfound < kk) {
            dist[nfound] = d; idx[nfound] = i;
            if (d > dist[worst]) worst = nfound;
            ++nfound;
          }
          else if (d < dist[worst]) {
            int wi;
            dist[worst] = d; idx[worst] = i;
            worst = 0;
            for (wi = 1; wi < kk; ++wi) {
              if (dist[wi] > dist[worst]) worst = wi;
            }
          }
        }
        for (step = 0; step < nsteps; ++step) {
          double wsum = 0, vsum = 0, pred = 0;
          int exact = 0;
          for (i = 0; i < nfound; ++i) {
            const double ov = outs[(size_t)idx[i] * h + step];
            if (dist[i] <= 0) { pred = ov; exact = 1; break; }
            { const double wgt = 1.0 / sqrt(dist[i]);
              wsum += wgt; vsum += wgt * ov;
            }
          }
          if (0 == exact) pred = (wsum > 0) ? (vsum / wsum) : 0;
          err_sum += internal_libxs_predict_loss(model, pred - outs[(size_t)vi * h + step]);
        }
      }
      result = err_sum / ((double)nval * nsteps);
    }
    LIBXS_PREDICT_FREE(raw, rw_pool);
    LIBXS_PREDICT_FREE(rg, rg_pool);
    LIBXS_PREDICT_FREE(mn, mn_pool);
    LIBXS_PREDICT_FREE(outs, o_pool);
    LIBXS_PREDICT_FREE(feat, f_pool);
  }
  return result;
}


/* The step ahead (from zero) that output i forecasts. */
LIBXS_API_INLINE int internal_libxs_predict_ts_step(const libxs_predict_t* model, int i)
{
  const int n = model->noutputs;
  return (1 < n && n < model->ts_span)
    ? (int)(((size_t)i * (model->ts_span - 1) + (n - 1) / 2) / (n - 1)) : i;
}


/**
 * Score one window by building the model the caller will actually get.
 *
 * Each fold trains on a prefix of the pushed timesteps and is scored on the
 * tail that follows it, so no validation window is ever in the corpus that
 * predicts it. One contiguous tail is one stretch of the series and for a
 * long cycle that is not a sample of it - the bare sunspot model ranked four
 * lags above nine on its last two cycles and the opposite way on the held-out
 * years - so the cut point walks forward and later cuts weigh more, the model
 * being built to predict what follows the data it has. Interleaving the folds
 * instead would leave the exact window in the training set for the neighbor
 * search to find, which reads as near-perfect accuracy for every candidate.
 *
 * A team builds each fold's probe together and deals the scored windows across
 * its tasks; shared is then the model whose fields carry the team's state, as
 * in the mode trial. A single task passes NULL for barrier and shared.
 *
 * With fewer outputs than the model has steps (nout), the probe learns that many
 * steps, evenly spread, and is scored on them.
 *
 * Returns the weighted mean absolute error over the horizon, or a large value
 * if the window cannot be scored.
 */
LIBXS_API_INLINE double internal_libxs_predict_ts_window_probe_ex(
  libxs_barrier_t* barrier, libxs_predict_t* shared, const libxs_predict_t* model,
  int w, int nfold, int decompose, int nout, double* persist, int cum, int tid,
  int ntasks)
{
  const int s = model->nseries;
  const int a = model->naux;
  const int h = model->noutputs;
  const int nts = model->nts;
  const int nwin = nts - w - h + 1;
  const int nval = (nwin / 5 > 256) ? 256 : ((nwin / 5 > 0) ? (nwin / 5) : 1);
  /* a task's partial: the error, the windows scored, and each blend's error */
  const int npart = 2 + INTERNAL_LIBXS_PREDICT_NBLEND;
  double result = 1e30;
  if (nwin >= 8) {
    double own[2 + INTERNAL_LIBXS_PREDICT_NBLEND];
    double fold_err = 0, fold_wsum = 0, *part = own;
    int f, ok = 1;
    if (1 < ntasks) {
      if (0 == tid) {
        shared->sync_partial = (double*)LIBXS_PREDICT_MALLOC(
          (size_t)ntasks * npart * sizeof(double), shared->sync_partial_pool);
        ok = (NULL != shared->sync_partial) ? 1 : 0;
      }
      ok = libxs_barrier_bcast(barrier, tid, 0, ok);
      if (0 != ok) part = shared->sync_partial + (size_t)tid * npart;
    }
    for (f = 0; f < nfold && 0 != ok; ++f) {
      const int cut = nts - (nfold - f) * nval;
      const double fw = (double)(f + 1);
      libxs_predict_t* probe = NULL;
      int built = 0;
      if (cut <= w + h) continue; /* the same verdict on every task */
      if (0 == tid) {
        probe = libxs_predict_create(s * w + a + model->nderiv, nout);
        if (NULL != probe) {
          int step_pool = 0;
          double* step = (double*)LIBXS_PREDICT_MALLOC(
            (size_t)(s + a) * sizeof(double), step_pool);
          if (NULL != step) {
            int t, j;
            /* one model is scored: the probe plans no ensemble, not even when the variable asks */
            probe->nens = 0;
            probe->ts_span = h;
            probe->persist_mode = -1;
            probe->line_mode = -1;
            probe->eval_mode = model->eval_mode;
            probe->decompose = decompose;
            probe->target = model->target;
            /* a buffer differenced already is not differenced again */
            probe->diff_mode = (0 != cum) ? -1 : model->diff_mode;
            probe->consistency = model->consistency;
            probe->smooth = model->smooth;
            probe->central = model->central;
            probe->loss = model->loss;
            probe->closs = model->closs;
            probe->quantity = model->quantity;
            probe->nbank = model->nbank;
            /* the shape as settled: a probe holds no trial of its own */
            probe->ts_level = (0 < model->ts_level_eff) ? model->ts_level_eff : -1;
            probe->ts_pyramid = (0 != model->ts_pyramid_eff) ? 1 : -1;
            probe->nderiv = model->nderiv;
            probe->naux = a;
            probe->nseries = s;
            probe->window = w;
            if (NULL != model->transforms) {
              int o;
              for (o = 0; o < nout; ++o) {
                libxs_predict_set_transform(probe, o,
                  model->transforms[internal_libxs_predict_ts_step(probe, o)]);
              }
            }
            for (t = 0; t < cut; ++t) {
              for (j = 0; j < s; ++j) step[j] = model->ts_buf[(size_t)t * s + j];
              for (j = 0; j < a; ++j) {
                step[s + j] = model->aux_buf[(size_t)t * a + j];
              }
              libxs_predict_push(NULL, probe, step, NULL);
            }
            LIBXS_PREDICT_FREE(step, step_pool);
          }
          else {
            libxs_predict_destroy(probe);
            probe = NULL;
          }
        }
        if (1 < ntasks) shared->sync_probe = probe;
      }
      if (1 < ntasks) {
        built = libxs_barrier_bcast(barrier, tid, 0, (NULL != probe) ? 1 : 0);
        probe = shared->sync_probe;
      }
      else built = (NULL != probe) ? 1 : 0;
      if (0 != built) {
        /* a single task builds as it always has; a team builds the probe together */
        if (1 < ntasks) {
          libxs_predict_build_task(probe, 0, 2, 0.0, tid, ntasks);
          libxs_barrier_wait(barrier); /* every task reads the verdict of one build */
          built = probe->built;
        }
        else built = (EXIT_SUCCESS == libxs_predict_build(probe, 0, 2, 0.0)) ? 1 : 0;
      }
      if (0 != built) {
        /* the lines read the series as given, which precedes the differenced one by cum */
        const double* const fold = (NULL != persist)
          ? internal_libxs_predict_tsline_fold(model, f, nfold, cut + cum) : NULL;
        int x_pool = 0, y_pool = 0, g;
        double* x = (double*)LIBXS_PREDICT_MALLOC(LIBXS_MAX((size_t)s * model->window,
          (size_t)(s * w + a + model->nderiv)) * sizeof(double), x_pool);
        double* y = (double*)LIBXS_PREDICT_MALLOC(
          (size_t)2 * h * sizeof(double), y_pool);
        libxs_predict_query_t qi;
        int t, j, k = 0;
        for (g = 0; g < npart; ++g) part[g] = 0;
        LIBXS_MEMZERO(&qi);
        libxs_predict_query(probe, &qi);
        for (t = cut; t + h <= cut + nval && t + h <= nts; ++t) {
          const int we = qi.window;
          /* the scored windows are dealt across the tasks */
          if (t >= we && tid == (k++) % ntasks && NULL != x && NULL != y) {
            int si;
            /* one series after the other, as the build lays out its windows */
            for (si = 0; si < s; ++si) {
              for (j = 0; j < we; ++j) {
                x[si * we + j] = model->ts_buf[(size_t)(t - we + j) * s + si];
              }
            }
            /* sampled at the first forecast step, as the build samples them */
            for (j = 0; j < a; ++j) {
              x[we * s + j] = model->aux_buf[(size_t)t * a + j];
            }
            libxs_predict_eval(NULL, probe, x, y, NULL, 1);
            for (j = 0; j < nout; ++j) {
              const double d = y[j] - model->ts_buf[
                (size_t)(t + internal_libxs_predict_ts_step(probe, j)) * s + model->target];
              part[0] += internal_libxs_predict_loss(model, d);
            }
            if (NULL != persist) { /* the same forecasts drawn toward the last value */
              const double last = model->ts_buf[(size_t)(t - 1) * s + model->target];
              double* const line = y + h;
              double cy = 0, ct = 0;
              if (NULL != fold) {
                const int lw = model->window;
                for (si = 0; si < s; ++si) {
                  for (j = 0; j < lw; ++j) {
                    x[si * lw + j] = model->ts_line->raw[(size_t)(t + cum - lw + j) * s + si];
                  }
                }
                internal_libxs_predict_tsline_eval(model, fold, x, line);
              }
              for (j = 0; j < nout; ++j) {
                const int ahead = internal_libxs_predict_ts_step(probe, j);
                const double truth = model->ts_buf[(size_t)(t + ahead) * s + model->target];
                /* changes add up to the values, in which the last one cancels */
                if (0 != cum) { cy += y[j]; ct += truth; }
                for (g = 0; g < LIBXS_PREDICT_PERSISTGRID; ++g) {
                  const double wg = (double)g / (LIBXS_PREDICT_PERSISTGRID - 1);
                  const double d = (0 != cum) ? ((1.0 - wg) * cy - ct)
                    : (y[j] + wg * (last - y[j]) - truth);
                  int b;
                  part[2 + g] += internal_libxs_predict_ts_loss(model, d);
                  for (b = 1; b < LIBXS_PREDICT_LINEGRID && NULL != fold; ++b) {
                    const double wb = (double)b / (LIBXS_PREDICT_LINEGRID - 1);
                    const double e = line[ahead] - model->ts_line->raw[
                      (size_t)(t + cum + ahead) * s + model->target];
                    part[2 + b * LIBXS_PREDICT_PERSISTGRID + g] += internal_libxs_predict_ts_loss(
                      model, d + wb * (e - d));
                  }
                }
              }
            }
            part[1] += 1.0;
          }
        }
        if (NULL != persist && NULL == fold) { /* a split without a line decides against them */
          for (g = LIBXS_PREDICT_PERSISTGRID; g < INTERNAL_LIBXS_PREDICT_NBLEND; ++g) {
            part[2 + g] = HUGE_VAL;
          }
        }
        /* a buffer that could not be had fails the fold on every task */
        if (NULL == x || NULL == y) part[1] = -1e30;
        LIBXS_PREDICT_FREE(y, y_pool);
        LIBXS_PREDICT_FREE(x, x_pool);
      }
      if (1 < ntasks) {
        /* every task sums the partials in task order, and so agrees with the rest */
        libxs_barrier_wait(barrier);
        if (0 != built) {
          int i, g;
          for (g = 0; g < npart; ++g) own[g] = 0;
          for (i = 0; i < ntasks; ++i) {
            for (g = 0; g < npart; ++g) {
              own[g] += shared->sync_partial[(size_t)i * npart + g];
            }
          }
        }
        libxs_barrier_wait(barrier); /* every task has read the partials */
      }
      if (0 != built && 0 < own[1]) {
        const double nsc = own[1];
        fold_err += fw * own[0] / (nsc * nout);
        fold_wsum += fw;
        if (NULL != persist) { /* a fold's errors weigh as its error does */
          int g;
          for (g = 0; g < INTERNAL_LIBXS_PREDICT_NBLEND; ++g) {
            persist[g] += fw * own[2 + g] / (nsc * nout);
          }
        }
      }
      if (0 == tid) {
        libxs_predict_destroy(probe);
        if (1 < ntasks) shared->sync_probe = NULL;
      }
    }
    if (0 == tid && 1 < ntasks) {
      LIBXS_PREDICT_FREE(shared->sync_partial, shared->sync_partial_pool);
      shared->sync_partial = NULL;
    }
    if (0 < fold_wsum) result = fold_err / fold_wsum;
  }
  return result;
}


/**
 * Outputs of the mode trial's probes: every step of a short forecast, else evenly
 * spread ones. A differenced model needs each step, as its changes add up.
 */
LIBXS_API_INLINE int internal_libxs_predict_ts_trialsteps(const libxs_predict_t* model)
{
  return (0 > model->diff_mode && LIBXS_PREDICT_TRIALSTEPS < model->noutputs)
    ? LIBXS_PREDICT_TRIALSTEPS : model->noutputs;
}


/* Outputs of the probes that score a mode by itself: only a forest pays per step. */
LIBXS_API_INLINE int internal_libxs_predict_ts_probesteps(
  const libxs_predict_t* model, int decompose)
{
  return (LIBXS_PREDICT_RF == decompose)
    ? internal_libxs_predict_ts_trialsteps(model) : model->noutputs;
}


LIBXS_API_INLINE double internal_libxs_predict_ts_window_probe(
  const libxs_predict_t* model, int w, int nfold, int decompose)
{
  return internal_libxs_predict_ts_window_probe_ex(NULL, NULL, model, w, nfold,
    decompose, internal_libxs_predict_ts_probesteps(model, decompose), NULL, 0, 0, 1);
}


LIBXS_API_INLINE int internal_libxs_predict_ts_persist_on(const libxs_predict_t* model)
{
  const char* const env = getenv("LIBXS_PREDICT_PERSIST");
  return (0 == model->persist_mode && 0 < model->nts
    && (NULL == env || 0 != atoi(env))) ? 1 : 0;
}


/**
 * The blend of a series forecast that its held-back errors earn, as an index into
 * err: the weight of the last value, and per share of the lines each such weight.
 */
LIBXS_API_INLINE int internal_libxs_predict_ts_blend(
  const libxs_predict_t* model, const double err[])
{
  const int ng = (0 != internal_libxs_predict_ts_persist_on(model))
    ? LIBXS_PREDICT_PERSISTGRID : 1;
  int g, result = 0;
  for (g = 1; g < ng; ++g) if (err[g] < err[result]) result = g;
  /* a gain the folds cannot tell from noise leaves the forecast as it is */
  if (err[result] > (1.0 - LIBXS_PREDICT_PERSISTMARGIN) * err[0]) result = 0;
  if (NULL != model->ts_line) { /* the lines have to gain on that, with any weight */
    const double margin = (0 < model->nmember)
      ? LIBXS_PREDICT_LINEMARGIN : LIBXS_PREDICT_PERSISTMARGIN;
    int with = LIBXS_PREDICT_PERSISTGRID;
    for (g = with + 1; g < INTERNAL_LIBXS_PREDICT_NBLEND; ++g) {
      if (g % LIBXS_PREDICT_PERSISTGRID < ng && err[g] < err[with]) with = g;
    }
    if (err[with] < (1.0 - margin) * err[result]) result = with;
  }
  return result;
}


/**
 * How far to draw a series forecast toward the last value. The model as built
 * is scored on the held-back folds of the window trial, and with it each blend
 * of its forecast and the last value on a grid of weights; the least error over
 * the horizon wins, the forecast itself on a tie. A weight of one forecasts no
 * change, which a model has to beat to be worth its forecast: where a series
 * moves on what its window does not hold, as a price does on news, that is the
 * forecast to beat. One weight serves every step: a weight per step was
 * measured as well, and the freedom chose weights on the folds that did not
 * hold on the sunspot series.
 *
 * Where the decomposition trial built this model on these folds already, its
 * errors are taken from there and nothing is built, unless it scored fewer steps
 * than this trial does: a mode then blends alike, named or chosen. A differenced
 * model is scored on its changes, which add up to the values it forecasts.
 *
 * Every task of the team enters, and each fold's probe is built by all of them
 * with its windows dealt across the tasks. The builder alone used to build the
 * folds while the rest of the team had returned, which was most of the build
 * on a long series. A different team sums the errors in a different order,
 * which can tip a near-tie, as in the mean/median trial.
 */
LIBXS_API_INLINE void internal_libxs_predict_ts_persist_trial(libxs_barrier_t* barrier,
  libxs_predict_t* model, int tid, int ntasks)
{
  /* the buffer holds the series differenced as built, of which one order is undone */
  const int cum = (0 < model->diff_order) ? model->diff_order : 0;
  const int last = internal_libxs_predict_ts_persist_on(model);
  if (0 < model->window && 1 >= cum && (0 != last || NULL != model->ts_line)) {
    /* the builder's verdict: the candidates' errors are freed by it below */
    const int nout = internal_libxs_predict_ts_probesteps(model, model->decompose);
    const int reuse = libxs_barrier_bcast(barrier, tid, 0,
      (NULL != model->ts_cand_persist && 0 < model->ts_cand_won
        && nout == internal_libxs_predict_ts_trialsteps(model)) ? 1 : 0);
    double own[INTERNAL_LIBXS_PREDICT_NBLEND] = { 0 };
    /* only the builder reads the candidates' errors, which it frees afterwards */
    double* const err = (0 != reuse && 0 == tid)
      ? (model->ts_cand_persist + (size_t)(model->ts_cand_won - 1) * INTERNAL_LIBXS_PREDICT_NBLEND)
      : own;
    double score = 0;
    if (0 == reuse) {
      const int w = (0 < model->nmember && 0 < model->ens_wtrial)
        ? model->ens_wtrial : model->window;
      const char* const fe = getenv("LIBXS_PREDICT_WINDOW_FOLDS");
      const int nfold = (NULL != fe) ? LIBXS_MAX(atoi(fe), 1) : 3;
      score = internal_libxs_predict_ts_window_probe_ex(barrier, model,
        model, w - cum, nfold, model->decompose, nout, err, cum, tid, ntasks);
    }
    if (0 == tid && 1e30 > score) {
      const int best = internal_libxs_predict_ts_blend(model, err);
      if (LIBXS_PREDICT_PERSISTGRID <= best) {
        model->ts_line->share = (double)(best / LIBXS_PREDICT_PERSISTGRID)
          / (LIBXS_PREDICT_LINEGRID - 1);
      }
      model->ts_persist = (double)(best % LIBXS_PREDICT_PERSISTGRID)
        / (LIBXS_PREDICT_PERSISTGRID - 1);
    }
  }
  if (0 == tid && NULL != model->ts_line) {
    if (0 < model->ts_line->share) internal_libxs_predict_tsline_trim(model->ts_line);
    else {
      internal_libxs_predict_tsline_free(model->ts_line);
      model->ts_line = NULL;
    }
  }
  if (0 == tid) {
    free(model->ts_cand_persist);
    model->ts_cand_persist = NULL;
  }
}


/**
 * Window selection by measurement rather than by proxy.
 *
 * The cheap path scores a flat kNN over the window features, which is biased
 * toward short windows: its error grows with the feature count for a reason the
 * built model does not share, since that one partitions and sizes its own
 * neighborhood. On the monthly sunspot series the proxy score rises
 * monotonically, so its minimum is always the shortest candidate and the choice
 * falls to a tolerance rather than to a measurement. This path removes the
 * proxy instead of correcting it, and needs no tolerance.
 *
 * It walks the same geometric grid and stops after two candidates fail to
 * improve: the measured error against window is unimodal only up to noise - it
 * wiggles by 0.07 around its minimum on one of the cases here - so two rises is
 * the weaker claim that does hold, where a bracketing search could descend into
 * the wiggle. A golden-section search was measured against this and rejected:
 * reaching unit precision over the same span costs about as many builds as the
 * grid has points, spent resolving differences smaller than the noise.
 * Bisection does not apply at all, locating a root rather than a minimum.
 *
 * Two ways to spend fewer builds were measured and only one kept. Searching
 * between the winner's neighbors added three candidates and changed the
 * selected window on none of the three series measured - the grid is already
 * finer than the curve near its minimum - so it is gone, and with it a third
 * of the cost. Abandoning a candidate that trails the incumbent on the
 * cheapest fold would save another quarter, but it selected a worse window on
 * one series of three: the fold that is cheapest to build is also the one
 * trained on the least data, and it ranked two windows in the opposite order
 * from the full set. A margin would only move the arbitrariness into the
 * margin, so all folds are scored for every candidate the walk reaches.
 *
 * The cost is one build per fold per candidate, roughly an order of magnitude
 * more build time than the proxy, which is why a negative window has to ask
 * for it.
 */
LIBXS_API_INLINE int internal_libxs_predict_ts_window_exact(
  const libxs_predict_t* model, int wcap, int guess)
{
  const char* fe = getenv("LIBXS_PREDICT_WINDOW_FOLDS");
  const int nfold = (NULL != fe) ? LIBXS_MAX(atoi(fe), 1) : 3;
  int grid[32], ngrid = 0, result = 0;
  double wf = 4.0;
  while ((int)(wf + 0.5) <= wcap && ngrid < 30) {
    const int cw = (int)(wf + 0.5);
    if (0 == ngrid || cw != grid[ngrid - 1]) grid[ngrid++] = cw;
    wf *= 1.5;
  }
  if (0 == ngrid || grid[ngrid - 1] != wcap) grid[ngrid++] = wcap;
  if (4 <= guess && guess <= wcap && ngrid < 32) {
    int k = 0;
    while (k < ngrid && grid[k] != guess) ++k;
    if (k == ngrid) grid[ngrid++] = guess;
  }
  { double best = 1e30;
    int i, nrise = 0;
    for (i = 0; i < ngrid && nrise < 2; ++i) {
      /**
       * The window is resolved before the mode is, so a model that asked for
       * both is searched one after the other rather than jointly: the joint
       * grid costs the product of the two and the window is the coarser knob.
       */
      const double score = internal_libxs_predict_ts_window_probe(
        model, grid[i], nfold, (0 > model->decompose)
          ? LIBXS_PREDICT_RAW : model->decompose);
      if (score < best) {
        best = score;
        result = grid[i];
        nrise = 0;
      }
      else if (score < 1e29) {
        ++nrise;
      }
    }
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_ts_window(
  const libxs_predict_t* model, int wmax)
{
  const int wcap = internal_libxs_predict_ts_window_cap(model, wmax);
  int result = 0;
  if (4 <= wcap) {
    /**
     * The held-out kNN proxy is faithful only for low-dimensional
     * (single-series) feature spaces. For multi-series inputs the proxy
     * is floor-biased and the real pipeline (decomposition, per-channel
     * structure) typically needs a longer window; the library abstains
     * and returns the caller's budgeted upper bound (wcap) rather than
     * risk shrinking below the forecast-optimal window.
     */
    const int can_score = (model->nseries <= 1);
    if (0 != can_score) {
      const double eps = 0.12;
      int grid[32];
      double score[32];
      double wf = 4.0;
      int ngrid = 0, best_i = 0, i;
      score[0] = 1e30;
      while ((int)(wf + 0.5) <= wcap && ngrid < 31) {
        const int cw = (int)(wf + 0.5);
        if (0 == ngrid || cw != grid[ngrid - 1]) grid[ngrid++] = cw;
        wf *= 1.5;
      }
      if (0 == ngrid || grid[ngrid - 1] != wcap) grid[ngrid++] = wcap;
      for (i = 0; i < ngrid; ++i) {
        score[i] = internal_libxs_predict_ts_window_score(model, grid[i]);
        if (score[i] < score[best_i]) best_i = i;
      }
      if (score[best_i] < 1e29) {
        if (0 == best_i) {
          const double tol = score[0] * (1.0 + eps);
          int j = 0;
          while (j + 1 < ngrid && score[j + 1] <= tol) ++j;
          best_i = j;
        }
        if (4 <= grid[best_i]) result = grid[best_i];
      }
    }
    else {
      result = wcap;
    }
    if (result < 4) result = internal_libxs_predict_ts_window_acf(model, wcap);
  }
  return result;
}


/**
 * Settles the shape of a series window. What the caller fixed is taken where it
 * can apply: a differenced series has no level left to remove, and a rotation
 * of several series lays its coordinates out by the window's length, which a
 * pyramid changes. What was left to the build is tried for a single series:
 * each combination sizes its own window where that is the build's too, and is
 * scored by the held-back error of the window sizer; the least wins, and of
 * equals the plainer one. The level tried is the last value. The sizer's first
 * step is the score on purpose: taken over the whole horizon, it left out a
 * level that takes 30% off the error of a daily river series.
 */
LIBXS_API_INLINE void internal_libxs_predict_ts_shape_trial(libxs_predict_t* model)
{
  const int level_ok = (0 > model->diff_mode) ? 1 : 0;
  const int pyramid_ok = (2 > model->nseries
    || LIBXS_PREDICT_RAW == model->decompose
    || LIBXS_PREDICT_HKNN == model->decompose
    || LIBXS_PREDICT_RF == model->decompose) ? 1 : 0;
  const int try_level = (0 == model->ts_level && 0 != level_ok
    && 1 >= model->nseries) ? 1 : 0;
  const int try_pyramid = (0 == model->ts_pyramid && 0 != pyramid_ok
    && 1 >= model->nseries) ? 1 : 0;
  int level = (0 < model->ts_level && 0 != level_ok) ? model->ts_level : 0;
  int pyramid = (0 < model->ts_pyramid && 0 != pyramid_ok) ? 1 : 0;
  if (0 != try_level || 0 != try_pyramid) {
    const int fixed_level = level, fixed_pyramid = pyramid;
    double best = DBL_MAX;
    int il, ip;
    for (il = 0; il <= try_level; ++il) {
      for (ip = 0; ip <= try_pyramid; ++ip) {
        double score = DBL_MAX;
        int w;
        model->ts_level_eff = (0 != try_level) ? il : fixed_level;
        model->ts_pyramid_eff = (0 != try_pyramid) ? ip : fixed_pyramid;
        w = (0 < model->window) ? model->window
          : internal_libxs_predict_ts_window(model, model->ninputs);
        if (0 < w) score = internal_libxs_predict_ts_window_score(model, w);
        if (score < best) {
          best = score;
          level = model->ts_level_eff;
          pyramid = model->ts_pyramid_eff;
        }
      }
    }
  }
  model->ts_level_eff = level;
  model->ts_pyramid_eff = pyramid;
}


/**
 * Differences s series of n steps d times in place, element (step i, series si)
 * at buf[i * ldt + si * lds]: each pass leaves one step fewer at the front.
 */
LIBXS_API_INLINE void internal_libxs_predict_ts_diff_apply(
  double* buf, int n, int s, int d, int ldt, int lds)
{
  int dd, i, si;
  for (dd = 0; dd < d; ++dd) {
    for (i = 0; i < n - 1 - dd; ++i) {
      for (si = 0; si < s; ++si) {
        double* const v = buf + (size_t)i * ldt + (size_t)si * lds;
        v[0] = v[ldt] - v[0];
      }
    }
  }
}


/**
 * Period of the target: the first lag at which the autocorrelation of its steps
 * peaks above noise, confirmed by a peak again within one lag of twice it. A lag
 * that merely stands out once is not a period, and a level that many values long
 * then reads the series wrongly. Zero where there is none.
 */
LIBXS_API_INLINE int internal_libxs_predict_ts_period(
  const libxs_predict_t* model, int wcap)
{
  const int s = model->nseries;
  const int n = model->nts - 1;
  const int tgt = model->target;
  const int maxlag = LIBXS_MIN(2 * wcap + 2, n / 2);
  int result = 0;
  if (8 <= wcap && 8 <= maxlag) {
    int acf_pool = 0;
    double* const acf = (double*)LIBXS_PREDICT_MALLOC(
      ((size_t)maxlag + n) * sizeof(double), acf_pool);
    if (NULL != acf) {
      double* const dx = acf + maxlag;
      const int kmax = LIBXS_MIN(wcap + 1, maxlag - 1);
      double mean = 0;
      int i, k, done = 0;
      for (i = 0; i < n; ++i) {
        dx[i] = model->ts_buf[(size_t)(i + 1) * s + tgt] - model->ts_buf[(size_t)i * s + tgt];
        mean += dx[i];
      }
      mean /= n;
      for (i = 0; i < n; ++i) dx[i] -= mean;
      internal_libxs_autocorr(dx, n, 1, acf, maxlag);
      if (0 < acf[0]) {
        const double bound = 2.0 / sqrt((double)n) * acf[0];
        double top = 0;
        for (k = 2; k < kmax; ++k) {
          if (acf[k] > acf[k - 1] && acf[k] >= acf[k + 1] && acf[k] > top) top = acf[k];
        }
        for (k = 2; 0 == done && bound < top && k < kmax; ++k) {
          if (acf[k] > acf[k - 1] && acf[k] >= acf[k + 1]
            && acf[k] > bound && 2 * acf[k] >= top)
          {
            for (i = 2 * k - 1; i <= 2 * k + 1 && i < maxlag - 1; ++i) {
              if (acf[i] > acf[i - 1] && acf[i] >= acf[i + 1] && acf[i] > bound) result = k;
            }
            done = 1;
          }
        }
      }
      LIBXS_PREDICT_FREE(acf, acf_pool);
    }
  }
  return result;
}


/**
 * A member of a series ensemble: configured as the model, with its own window and
 * level, and pushed the series as the model holds it before expanding it.
 */
LIBXS_API_INLINE libxs_predict_t* internal_libxs_predict_ens_member(
  const libxs_predict_t* model, int w, int level)
{
  const int s = model->nseries, a = model->naux, n = model->noutputs;
  const int m = s * w + model->nderiv + a;
  libxs_predict_t* result = libxs_predict_create(m, n);
  int ok = (NULL != result && s + a <= LIBXS_PREDICT_HMAX) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == ok) {
    result->nens = 0;
    result->persist_mode = -1;
    result->line_mode = -1;
    result->eval_mode = model->eval_mode;
    result->central = model->central;
    result->loss = model->loss;
    result->closs = model->closs;
    result->quantity = model->quantity;
    result->refine = model->refine;
    result->smooth = model->smooth;
    result->consistency = model->consistency;
    result->quantile = model->quantile;
    result->floor = model->floor;
    result->decompose = model->decompose;
    result->decompose_fixed = model->decompose_fixed;
    result->nseries = s;
    result->window = w;
    result->target = model->target;
    result->naux = a;
    result->nderiv = model->nderiv;
    result->nbank = model->nbank;
    result->ts_level = level;
    result->ts_pyramid = model->ts_pyramid;
    result->diff_mode = model->diff_mode;
    result->missing_mode = model->missing_mode;
    result->rf_ntrees = (0 != model->rf_ntrees) ? model->rf_ntrees : LIBXS_PREDICT_ENSTREES;
    result->rf_depth = model->rf_depth;
    result->kreq = model->kreq;
    result->coord = model->coord;
    libxs_predict_set_reach(result, model->reach);
    libxs_predict_set_focus(result, model->focus);
    if (NULL != model->transforms) {
      result->transforms = (int*)malloc((size_t)n * sizeof(int));
      if (NULL != result->transforms) {
        memcpy(result->transforms, model->transforms, (size_t)n * sizeof(int));
      }
      else ok = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == ok && NULL != model->weights) {
    /* per series the most recent lags of the model's weights, then what follows the windows */
    const int tail = model->nderiv + a, b = (model->ninputs - tail) / s;
    result->weights = (double*)malloc((size_t)m * sizeof(double));
    if (NULL != result->weights && w <= b) {
      int si;
      for (si = 0; si < s; ++si) {
        memcpy(result->weights + (size_t)si * w, model->weights + (size_t)si * b + (b - w),
          (size_t)w * sizeof(double));
      }
      memcpy(result->weights + (size_t)s * w, model->weights + (size_t)s * b,
        (size_t)tail * sizeof(double));
    }
    else ok = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == ok) {
    double row[LIBXS_PREDICT_HMAX];
    int t;
    for (t = 0; t < model->nts && EXIT_SUCCESS == ok; ++t) {
      memcpy(row, model->ts_buf + (size_t)t * s, (size_t)s * sizeof(double));
      if (0 < a) memcpy(row + s, model->aux_buf + (size_t)t * a, (size_t)a * sizeof(double));
      ok = libxs_predict_push(NULL, result, row, NULL);
    }
  }
  if (EXIT_SUCCESS != ok) {
    libxs_predict_destroy(result);
    result = NULL;
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_predict_ens_free(libxs_predict_t* model)
{
  int i;
  for (i = 0; i < model->nmember; ++i) libxs_predict_destroy(model->member[i]);
  free(model->member);
  model->member = NULL;
  model->nmember = 0;
}


/**
 * Decides the members of a series ensemble (see libxs_predict_set_series_ensemble)
 * and pushes them the series. Called before the series is expanded, which
 * differences it in place, and it builds nothing: the model becomes the member
 * with the longest window, which is the cap, so that a window set by the caller
 * remains what a query holds.
 */
LIBXS_API_INLINE void internal_libxs_predict_ens_plan(libxs_predict_t* model)
{
  const char* const env = getenv("LIBXS_PREDICT_ENSEMBLE");
  if (NULL != env && 0 < model->nens) libxs_predict_set_series_ensemble(model, atoi(env));
  internal_libxs_predict_ens_free(model);
  if (1 < model->nens && 0 < model->nseries && 0 < model->nts) {
    const int nwin = model->nens;
    const int wcap = (0 < model->window) ? model->window
      : internal_libxs_predict_ts_window_cap(model, model->ninputs);
    const int vary = (1 == model->nseries && 0 > model->diff_mode
      && 0 == model->ts_level) ? 1 : 0;
    const int period = (0 != vary) ? internal_libxs_predict_ts_period(model, wcap) : 0;
    int level[2], win[LIBXS_PREDICT_ENSMAX], nlevel = 1, nw = 0, k, i;
    level[0] = (0 != vary) ? 1 : model->ts_level;
    if (0 != vary) level[nlevel++] = (0 < period) ? period : -1;
    for (k = 0; k < nwin - 1; ++k) { /* evenly in the logarithm from an eighth of the cap */
      const double v = wcap * pow(8.0, (double)k / (nwin - 1) - 1.0);
      const int w = (0 < period)
        ? (LIBXS_MAX(LIBXS_ROUNDX(int, v / period), 1) * period) : LIBXS_ROUNDX(int, v);
      if (2 <= w && w < wcap && (0 == nw || w != win[nw - 1])) win[nw++] = w;
    }
    win[nw++] = wcap;
    if (2 <= wcap && 1 < nw * nlevel) {
      model->member = (libxs_predict_t**)calloc(
        (size_t)nw * nlevel - 1, sizeof(libxs_predict_t*));
      for (k = 0; k < nw && NULL != model->member; ++k) {
        for (i = 0; i < nlevel; ++i) {
          if (k != nw - 1 || 0 != i) {
            libxs_predict_t* const member = internal_libxs_predict_ens_member(
              model, win[k], level[i]);
            if (NULL != member) model->member[model->nmember++] = member;
          }
        }
      }
      model->ens_wtrial = model->window;
      model->window = wcap;
      model->ts_level = level[0];
    }
  }
}


LIBXS_API_INLINE void internal_libxs_predict_ts_expand(libxs_predict_t* model)
{
  const int s = model->nseries;
  const int h = model->noutputs;
  const int span = LIBXS_MAX(model->ts_span, h);
  int nts = model->nts, diff_d, w, m, nwindows;
  int raw_pool = 0, in_pool = 0, out_pool = 0, wf;
  const char* const lenv = getenv("LIBXS_PREDICT_LEVEL");
  const char* const penv = getenv("LIBXS_PREDICT_PYRAMID");
  double* raw;
  double* inputs;
  double* outputs;
  int t;
  if (NULL != lenv) model->ts_level = atoi(lenv);
  if (NULL != penv) model->ts_pyramid = atoi(penv);
  /* before the series is differenced in place, from which the members are pushed */
  internal_libxs_predict_ens_plan(model);
  /* before the window is sized, whose trial reads the shape */
  internal_libxs_predict_ts_shape_trial(model);
  if (0 < model->nmember && 0 >= model->ens_wtrial) {
    const int guess = -model->ens_wtrial;
    model->ens_wtrial = (0 == guess)
      ? internal_libxs_predict_ts_window(model, model->ninputs)
      : internal_libxs_predict_ts_window_exact(model,
          internal_libxs_predict_ts_window_cap(model, model->ninputs), guess);
  }
  if (0 >= model->window) {
    const int guess = -model->window;
    const int wcap = internal_libxs_predict_ts_window_cap(model, model->ninputs);
    model->window = (0 == guess)
      ? internal_libxs_predict_ts_window(model, model->ninputs)
      : internal_libxs_predict_ts_window_exact(model, wcap, guess);
    if (0 >= model->window) return;
  }
  internal_libxs_predict_tsline_begin(model); /* the series as given */
  if (model->diff_mode > 0) {
    model->diff_order = model->diff_mode;
  }
  else if (0 == model->diff_mode) {
    model->diff_order = internal_libxs_predict_ts_diff_order(model);
  }
  diff_d = model->diff_order;
  if (diff_d > 0) {
    internal_libxs_predict_ts_diff_apply(model->ts_buf, nts, s, diff_d, s, 1);
    nts -= diff_d;
    model->nts = nts;
  }
  w = model->window - diff_d;
  wf = internal_libxs_predict_ts_width(model, w);
  m = s * wf + model->nderiv + model->naux;
  if (m != model->ninputs) {
    model->ninputs = m;
  }
  nwindows = nts - w - span + 1;
  raw = (double*)LIBXS_PREDICT_MALLOC((size_t)2 * s * w * sizeof(double), raw_pool);
  /**
   * One pair of window buffers for the whole scan rather than a pair per
   * window: the values are copied into the entry arena, so nothing outlives an
   * iteration, and a long series would otherwise allocate twice per timestep.
   */
  inputs = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), in_pool);
  outputs = (double*)LIBXS_PREDICT_MALLOC((size_t)h * sizeof(double), out_pool);
  if (NULL != raw && NULL != inputs && NULL != outputs && nwindows > 0) {
    for (t = 0; t < nwindows; ++t) {
      const double* lags = raw;
      double level = 0;
      int si, i;
      for (si = 0; si < s; ++si) {
        for (i = 0; i < w; ++i) {
          raw[si * w + i] = model->ts_buf[(t + i) * s + si];
        }
      }
      if (0 != internal_libxs_predict_ts_shaped(model, w)) {
        level = internal_libxs_predict_ts_shape(model, w, raw, raw + (size_t)s * w);
        lags = raw + (size_t)s * w;
      }
      if (model->naux > 0 || model->nderiv > 0) {
        const double* aux = (NULL != model->aux_buf)
          ? model->aux_buf + (size_t)(t + w) * model->naux : NULL;
        internal_libxs_predict_ts_assemble(model, wf, lags, aux, inputs,
          (lags != raw) ? 1 : 0);
      }
      else if (LIBXS_PREDICT_RAW != model->decompose && s >= 2) {
        internal_libxs_predict_decompose_apply(model, lags, inputs);
      }
      else {
        memcpy(inputs, lags, (size_t)m * sizeof(double));
      }
      for (i = 0; i < h; ++i) {
        outputs[i] = model->ts_buf[
          (t + w + internal_libxs_predict_ts_step(model, i)) * s + model->target];
      }
      if (EXIT_SUCCESS == internal_libxs_predict_grow(model)) {
        double* slot = internal_libxs_predict_slot(model, model->nentries);
        internal_libxs_predict_entry_t* e = &model->entries[model->nentries];
        if (NULL != model->transforms) {
          int j;
          for (j = 0; j < h; ++j) {
            outputs[j] = internal_libxs_predict_fwd(model->transforms[j], outputs[j]);
          }
        }
        for (i = 0; i < h; ++i) {
          outputs[i] -= internal_libxs_predict_ts_offset(model, i, level);
        }
        if (NULL != slot) {
          e->inputs = slot;
          e->outputs = slot + m;
          memcpy(e->inputs, inputs, (size_t)m * sizeof(double));
          memcpy(e->outputs, outputs, (size_t)h * sizeof(double));
          ++model->nentries;
        }
      }
    }
  }
  LIBXS_PREDICT_FREE(outputs, out_pool);
  LIBXS_PREDICT_FREE(inputs, in_pool);
  LIBXS_PREDICT_FREE(raw, raw_pool);
  /* a decomposition trial on the values as they are measures the weights with its own builds */
  model->ts_persist = 0;
  model->ts_cand_won = 0;
  free(model->ts_cand_persist);
  model->ts_cand_persist = (0 >= model->diff_order
    && (0 != internal_libxs_predict_ts_persist_on(model) || NULL != model->ts_line))
    ? (double*)calloc((size_t)LIBXS_PREDICT_NTRIAL * INTERNAL_LIBXS_PREDICT_NBLEND, sizeof(double))
    : NULL;
}


/**
 * The weight travels as an argument rather than as model state: push takes an
 * optional lock so that threads may push concurrently, and a field set around
 * the call would be written outside it.
 */
LIBXS_API_INLINE int internal_libxs_predict_push_impl(
  libxs_lock_t* lock, libxs_predict_t* model, const double inputs[],
  const double outputs[], double weight)
{
  int result = EXIT_SUCCESS;
  if (NULL == model || NULL == inputs) {
    result = EXIT_FAILURE;
  }
  else if (NULL == outputs && 0 < model->nseries) {
    const int s = model->nseries;
    const int a = model->naux;
    if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
    if (model->nts >= model->ts_capacity) {
      const int newcap = (0 < model->ts_capacity) ? (model->ts_capacity * 2) : 256;
      double* nb = (double*)realloc(model->ts_buf, (size_t)newcap * (size_t)s * sizeof(double));
      double* na = (a > 0)
        ? (double*)realloc(model->aux_buf, (size_t)newcap * (size_t)a * sizeof(double))
        : model->aux_buf;
      if (NULL != nb && (a <= 0 || NULL != na)) {
        model->ts_buf = nb;
        model->aux_buf = na;
        model->ts_capacity = newcap;
      }
      else result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      memcpy(model->ts_buf + (size_t)model->nts * s, inputs, (size_t)s * sizeof(double));
      if (a > 0) {
        memcpy(model->aux_buf + (size_t)model->nts * a, inputs + s,
          (size_t)a * sizeof(double));
      }
      ++model->nts;
    }
    if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
  }
  else if (NULL == outputs) {
    result = EXIT_FAILURE;
  }
  else {
    const int m = model->ninputs, n = model->noutputs;
    if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
    result = internal_libxs_predict_grow(model);
    if (EXIT_SUCCESS == result) {
      double* slot = internal_libxs_predict_slot(model, model->nentries);
      internal_libxs_predict_entry_t* e = &model->entries[model->nentries];
      e->inputs = slot;
      e->outputs = (NULL != slot) ? (slot + m) : NULL;
      if (NULL != e->inputs && NULL != e->outputs) {
        e->weight = weight;
        if (1.0 != weight) model->has_eweight = 1;
        memcpy(e->inputs, inputs, (size_t)m * sizeof(double));
        if (NULL != model->transforms) {
          int j;
          for (j = 0; j < n; ++j) {
            e->outputs[j] = internal_libxs_predict_fwd(model->transforms[j], outputs[j]);
          }
        }
        else {
          memcpy(e->outputs, outputs, (size_t)n * sizeof(double));
        }
        ++model->nentries;
      }
      else {
        e->inputs = NULL;
        e->outputs = NULL;
        result = EXIT_FAILURE;
      }
    }
    if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
  }
  return result;
}


LIBXS_API int libxs_predict_push(
  libxs_lock_t* lock, libxs_predict_t* model, const double inputs[],
  const double outputs[])
{
  return internal_libxs_predict_push_impl(lock, model, inputs, outputs, 1.0);
}


LIBXS_API int libxs_predict_push_weighted(
  libxs_lock_t* lock, libxs_predict_t* model, const double inputs[],
  const double outputs[], double weight)
{
  int result = EXIT_FAILURE;
  if (NULL != model && 0 < weight && weight == weight) {
    /**
     * A weighted timestep has nothing to attach to: series mode turns the
     * pushed timesteps into overlapping windows at build, so one timestep
     * contributes to many entries and no entry corresponds to one push.
     */
    if (1.0 == weight || 0 >= model->nseries) {
      result = internal_libxs_predict_push_impl(lock, model, inputs, outputs,
        weight);
    }
  }
  return result;
}


/* whether any cluster fits any output with a polynomial */
LIBXS_API_INLINE int internal_libxs_predict_interpolates(
  const libxs_predict_t* model)
{
  int result = 0, c;
  for (c = 0; c < model->nclusters && 0 == result; ++c) {
    const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
    if (NULL != cl->interpolated) {
      int j;
      for (j = 0; j < model->noutputs && 0 == result; ++j) {
        if (0 != cl->interpolated[j]) result = 1;
      }
    }
  }
  return result;
}


/**
 * Held-out error of the model as built, every entry scored by the polynomial
 * path. The team splits the entries; each task leaves its partial on the model
 * and every task sums all of them in task order, so the tasks agree on the
 * total without a broadcast. A different team sums in a different order, which
 * can tip a near-tie between two orders: the caveat the mean/median trial has.
 */
LIBXS_API_INLINE int internal_libxs_predict_order_err(libxs_barrier_t* barrier,
  libxs_predict_t* model, int tid, int ntasks, double* err)
{
  const int p = model->nentries, n = model->noutputs;
  int saved_decompose = 0, ok = 1, i, j;
  if (0 == tid) {
    model->sync_partial = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)ntasks * sizeof(double), model->sync_partial_pool);
    ok = (NULL != model->sync_partial) ? 1 : 0;
    saved_decompose = model->decompose;
    model->decompose = LIBXS_PREDICT_RAW;
  }
  ok = libxs_barrier_bcast(barrier, tid, 0, ok);
  if (0 != ok) {
    double partial = 0;
    for (i = tid; i < p; i += ntasks) {
      double outputs[128];
      libxs_predict_eval(NULL, model, model->entries[i].inputs, outputs, NULL, 1);
      for (j = 0; j < n; ++j) {
        partial += LIBXS_DELTA(outputs[j], model->entries[i].outputs[j]);
      }
    }
    model->sync_partial[tid] = partial;
    libxs_barrier_wait(barrier);
    *err = 0;
    for (i = 0; i < ntasks; ++i) *err += model->sync_partial[i];
  }
  libxs_barrier_wait(barrier); /* every task has read the partials */
  if (0 == tid) {
    LIBXS_PREDICT_FREE(model->sync_partial, model->sync_partial_pool);
    model->sync_partial = NULL;
    model->decompose = saved_decompose;
  }
  return (0 != ok) ? EXIT_SUCCESS : EXIT_FAILURE;
}


#include "libxs_predict_select.h"
#include "libxs_predict_compress.h"


/**
 * barrier: the rendezvous every stage of this call ends at, and NULL where the
 * call is a single task's. It travels WITH the call rather than living on the
 * model, which is what lets a single task's build inside a team's (a probe of
 * the mode trial) be a build of its own: it takes no barrier, and therefore
 * cannot arrive at a rendezvous the outer build's tasks are waiting at. A
 * barrier on the model could not express that, and the collision it allowed
 * was a hang. The order search's candidates are the team's builds instead.
 *
 * ntasks is still separate from the barrier's own count, because it also divides
 * the work of a stage; libxs_predict_build_task refuses a pair that disagrees.
 */
LIBXS_API_INLINE int internal_libxs_predict_build_impl(libxs_barrier_t* barrier,
  libxs_predict_t* model, int nclusters, int order, double quality,
  int tid, int ntasks)
{
  int result = EXIT_SUCCESS, rf_new = 0;
  /**
   * A count without a corpus is refused rather than built on. A loaded model
   * carries nentries from the file but recovers the entries themselves only
   * from the per-cluster storage, so a file written without a partition - or a
   * version-1 flat file, or one whose feature selection zeroed a coordinate -
   * arrives here with the count set and nothing behind it. Building then reads
   * entry inputs through a NULL, which is how "evaluate a stored model by
   * another method" crashed instead of declining.
   */
  if (NULL != model && 0 < model->nentries && NULL == model->entries
    && 0 >= model->nts)
  {
    /* every task evaluates this for itself, so there is nothing to hand over */
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && NULL != model) {
    const char* renv = getenv("LIBXS_PREDICT_REFINE");
    const char* reach = getenv("LIBXS_PREDICT_REACH");
    if (NULL != renv) model->refine = atoi(renv);
    if (NULL != reach) {
      const int r = (0 == strcmp("none", reach)) ? LIBXS_PREDICT_REACH_NONE
        : atoi(reach);
      /* a rebuild keeps a trial's choice for the request it already answered */
      if (r != model->reach) libxs_predict_set_reach(model, r);
    }
  }
  /* the builder's alone: it rewrites the corpus and resolves what follows.
   * Every task tested the same state above, so the verdict is already shared */
  if (0 == tid && EXIT_SUCCESS == result) {
    const char* const focus = (NULL != model) ? getenv("LIBXS_PREDICT_FOCUS") : NULL;
    int rewrote = 0;
    if (NULL != focus) { /* the builder's: the setter releases what a focus derived */
      const int f = (0 == strcmp("none", focus)) ? LIBXS_PREDICT_FOCUS_NONE
        : atoi(focus);
      if (f != model->focus) libxs_predict_set_focus(model, f);
    }
    /**
     * The entries were scanned for gaps by the public build before it came here,
     * and the order search re-enters over the same entries. A series expanded
     * here is new, and the decomposition below rescans what it rewrites.
     */
    if (NULL != model && 0 < model->nts && 0 == model->nentries) {
      internal_libxs_predict_ts_expand(model);
      internal_libxs_predict_tsline_fit(NULL, model, 0, 1);
      internal_libxs_predict_missing_all(model);
    }
    if (NULL != model && 0 < model->nentries) {
      /* a property of the corpus, read by the partition and every cluster */
      result = internal_libxs_predict_discrete_all(model);
      /**
       * Absent inputs are known by now and the window, if it was requested by
       * sentinel, is resolved, so a mode that cannot apply can be ruled out
       * before any of them is built.
       */
      if (0 > model->coord_sel) {
        int label[LIBXS_PREDICT_SCOREMAXK];
        model->coord_ok = internal_libxs_predict_score_classes(model, label);
      }
      if (0 > model->decompose
        || (0 > model->coord_sel
          && 0 != internal_libxs_predict_coord_trial(model)))
      {
        const char* fenv = getenv("LIBXS_PREDICT_DECOMPOSE_FOLDS");
        internal_libxs_predict_cand_apply(model,
          internal_libxs_predict_decompose_select(model,
            (NULL != fenv) ? atoi(fenv) : 0));
      }
      else if (0 > model->coord_sel) {
        internal_libxs_predict_cand_apply(model, -1);
      }
      /**
       * The hKNN partition reads one coordinate per node and has nowhere to
       * record which way an absent one should go, so it would sort NaN into an
       * arbitrary side. A forest learns and serializes that direction per split.
       * A rotation is refused for a different reason, given at
       * internal_libxs_predict_gaps_ok. Refusing is the only option here that
       * cannot mislead: the alternative is a model that silently answers from a
       * coordinate it never had.
       */
      if (0 != model->has_missing
        && 0 == internal_libxs_predict_gaps_ok(model->decompose))
      {
        result = EXIT_FAILURE;
      }
    }
    if (EXIT_SUCCESS == result
      && NULL != model && 0 < model->nentries && NULL == model->decompose_mat
      && (LIBXS_PREDICT_PCA == model->decompose
        || (LIBXS_PREDICT_SPREAD == model->decompose && model->nseries >= 2)))
    {
      internal_libxs_predict_pca_build(model);
      rewrote = 1;
    }
    /**
     * The scan ran before the decomposition rewrote the entries, so it cannot
     * speak for what they hold now. A mode that reached this point is one that
     * carries gaps, and a gap it was given survives as a gap; a NaN that appears
     * here instead was manufactured, and the distance must be told either way
     * rather than treating it as a coordinate.
     */
    if (0 != rewrote && EXIT_SUCCESS == result && 0 < model->nentries) {
      internal_libxs_predict_missing_all(model);
    }
    if (NULL != model && 0 < model->nentries && NULL == model->weights) {
      if (LIBXS_PREDICT_SETDIFF == model->decompose) {
        internal_libxs_predict_setdiff_build(model);
      }
      else if (LIBXS_PREDICT_FISHER == model->decompose) {
        internal_libxs_predict_fisher_build(model);
      }
    }
  } /* end of the builder's preparation of the corpus */
  /* the builder's verdict on a stage no task could form for itself, handed over
   * as the rendezvous releases */
  result = libxs_barrier_bcast(barrier, tid, 0, result);
  { /**
     * The builder's verdict, handed over rather than tested by every task: the
     * test reads what the stage itself fills, so a task arriving late would see
     * the hierarchy already derived, skip the stage, and miss the rendezvous
     * the builder's partition holds for it.
     */
    const int hknn = libxs_barrier_bcast(barrier, tid, 0,
      (EXIT_SUCCESS == result && NULL != model && 0 < model->nentries
        && LIBXS_PREDICT_HKNN == model->decompose
        && NULL == model->hknn_assignments) ? 1 : 0);
    if (0 != hknn) {
      int team = 0;
      /**
       * Deriving the hierarchy is the builder's, the tree being grown node by
       * node in an order the split reads (its score floor counts the leaves
       * made so far), so subtrees cannot go to the tasks without changing the
       * tree. What the tasks take is the scoring inside a node: each sorts and
       * scans a share of the features, which is most of the work and leaves
       * the tree exactly as the builder alone would have grown it.
       */
      if (0 == tid) {
        model->hknn_assignments = (int*)calloc((size_t)model->nentries,
          sizeof(int));
        if (NULL != model->hknn_assignments && 1 < ntasks) {
          team = internal_libxs_predict_hknn_team_create(model, ntasks);
        }
      }
      team = libxs_barrier_bcast(barrier, tid, 0, team);
      if (0 == tid) {
        if (NULL != model->hknn_assignments) {
          model->hknn_nclusters = 0;
          internal_libxs_predict_hknn_partition(model, &model->hknn_nclusters,
            barrier);
          if (model->hknn_nclusters < 1) model->hknn_nclusters = 1;
        }
        if (0 != team) { /* releases the workers into their exit */
          LIBXS_ATOMIC_STORE(&model->sync_hknn->op, 2, LIBXS_ATOMIC_SEQ_CST);
          libxs_barrier_wait(barrier);
        }
      }
      else if (0 != team) {
        internal_libxs_predict_hknn_work(barrier, model, tid);
      }
    }
  }
  libxs_barrier_wait(barrier);
  /* past the rendezvous, so no worker still reads the team */
  if (0 == tid) internal_libxs_predict_hknn_team_free(model);
  if (EXIT_SUCCESS == result && NULL != model && 0 < model->nentries
    && LIBXS_PREDICT_RF == model->decompose && NULL == model->rf)
  {
    /* the trees grow after the build (rf_grow), so a model does not depend on
     * how many tasks built it: what follows here sees no tree either way */
    if (0 == tid) {
      internal_libxs_predict_rf_build(model);
      if (NULL == model->rf) result = EXIT_FAILURE;
      else rf_new = 1;
    }
  }
  /* as above: the test reads model->rf, which the stage itself sets */
  result = libxs_barrier_bcast(barrier, tid, 0, result);
  if (0 != libxs_barrier_bcast(barrier, tid, 0, rf_new)) {
    if (0 == tid) {
      internal_libxs_predict_cat_swap(model, model->rf);
      internal_libxs_predict_rf_ranks_alloc(model);
    }
    libxs_barrier_wait(barrier);
    internal_libxs_predict_rf_ranks(model, tid, ntasks);
    libxs_barrier_wait(barrier); /* every column is ranked before any is read */
    if (0 == tid) internal_libxs_predict_rf_ranks_check(model);
    libxs_barrier_wait(barrier);
    internal_libxs_predict_rf_ranks_row(model, tid, ntasks);
    libxs_barrier_wait(barrier);
    internal_libxs_predict_rf_random_trial(barrier, model, tid, ntasks);
    libxs_barrier_wait(barrier);
    if (0 == tid) internal_libxs_predict_cat_swap(model, model->rf);
    libxs_barrier_wait(barrier);
  }
  if (EXIT_SUCCESS != result || NULL == model || 0 >= model->nentries) {
    result = EXIT_FAILURE;
  }
  else if (order <= 0) {
    /**
     * Every candidate is a build of the whole team, and its held-out scoring
     * is split as well. The builder searched alone before, building and scoring
     * each order serially while the team waited, then the team built the chosen
     * order again: a classifier, where nothing interpolates and order 1 is the
     * only candidate, paid for two full builds, one of them on a single task.
     * Now order 1 is built once by the team and is the answer wherever nothing
     * interpolates. The candidates are built without compression, as before,
     * so a quality asks for the final build even of the order last built.
     */
    const int max_ord = (order < 0) ? -order : LIBXS_FPRINT_MAXORDER;
    const double q0 = (0 < quality) ? 0.0 : quality;
    int best_ord = 1, built = 1, more = 0, ord;
    double best_err = 1e30;
    result = internal_libxs_predict_build_impl(barrier, model, nclusters, 1, q0,
      tid, ntasks);
    /* order 1 first: where nothing interpolates the rest score identically */
    if (0 == tid && EXIT_SUCCESS == result && 1 < max_ord) {
      more = internal_libxs_predict_interpolates(model);
    }
    more = libxs_barrier_bcast(barrier, tid, 0, more);
    if (0 != more) {
      result = internal_libxs_predict_order_err(barrier, model, tid, ntasks,
        &best_err);
      for (ord = 2; ord <= max_ord && EXIT_SUCCESS == result; ++ord) {
        result = internal_libxs_predict_build_impl(barrier, model, nclusters,
          ord, q0, tid, ntasks);
        if (EXIT_SUCCESS == result) {
          double err = 1e30;
          built = ord;
          result = internal_libxs_predict_order_err(barrier, model, tid, ntasks,
            &err);
          /* every task summed the same partials in the same order */
          if (err < best_err) { best_err = err; best_ord = ord; }
        }
      }
    }
    if (EXIT_SUCCESS == result && (best_ord != built || 0 < quality)) {
      result = internal_libxs_predict_build_impl(barrier, model, nclusters,
        best_ord, quality, tid, ntasks);
    }
    /* the last order searched, as the serial search recorded it */
    if (0 == tid && EXIT_SUCCESS == result) model->iterations = (0 != more) ? max_ord : 1;
  }
  else if (LIBXS_PREDICT_RF == model->decompose
    && 0 != model->decompose_fixed)
  {
    /**
     * A forest answers from the trees and reads no part of what follows. The
     * partition, the per-cluster assembly and the normalization that feeds them
     * are built so that a stored model can be evaluated by a method other than
     * the one it was built with, and a caller who named the method has given
     * that up: what is skipped here is about a quarter of the build and most of
     * the resident memory at a large corpus.
     *
     * The model that results carries no clusters, so libxs_predict_prob has no
     * support to score against and yields nothing, libxs_predict_query reports
     * no partition, and libxs_predict_set_floor and libxs_predict_set_quantile
     * have no nearest cluster to read. libxs_predict_inverse still answers while the
     * model is in memory; saved and loaded again it abstains, a loaded corpus
     * being reconstructed from exactly the storage this model does not carry.
     * Under LIBXS_PREDICT_AUTO_DECOMPOSE none of this applies.
     */
    if (0 == tid) {
      const int n = model->noutputs;
      internal_libxs_predict_free_clusters(model);
      /**
       * The extent stays: it is one pass, it is what the stored model carries as
       * its normalization, and the serialized form has a place for nothing else.
       * The rank coordinate does not, being m sorts of the whole corpus for a
       * distance this model never takes.
       */
      internal_libxs_predict_extent(model);
      model->order = (order > LIBXS_FPRINT_MAXORDER)
        ? LIBXS_FPRINT_MAXORDER : order;
      model->quality = quality;
      model->eval_buf = (double*)malloc((size_t)n * 6 * sizeof(double)
        + (size_t)n * sizeof(int));
      if (NULL == model->eval_buf) result = EXIT_FAILURE;
      else {
        /* resolves a requested window bank to the one view a forest can use;
         * skipping it left the request standing and eval took the bank path */
        internal_libxs_predict_bank_all(model);
        model->built = 1;
        ++model->nbuild;
      }
    }
    result = libxs_barrier_bcast(barrier, tid, 0, result);
  }
  else {
    const int p = model->nentries;
    const int n = model->noutputs;
    int c, i;
    int pool_cursor = 0;
    int* cursor = NULL;
    /* laying out the corpus is the builder's; its verdict is published below */
    if (0 == tid) {
      if (order > LIBXS_FPRINT_MAXORDER) order = LIBXS_FPRINT_MAXORDER;
      model->order = order;
      model->quality = quality;
      internal_libxs_predict_free_clusters(model);
      internal_libxs_predict_extent(model);
      if (NULL != model->input_min && NULL != model->input_rng) {
        /**
         * The rank coordinate is for axes that measure different quantities. A
         * window feeds lags of one series, which share a scale by construction,
         * and ranking each lag on its own distribution discards exactly the level
         * relationship that makes two windows comparable.
         */
        if (0 >= model->nseries) {
          internal_libxs_predict_fit_knots(model);
          if (0 < model->coord_sel) internal_libxs_predict_fit_scores(model);
        }
      }
      /* a focus kept from an earlier build spans the coordinates fitted just now */
      if (NULL != model->focus_fac
        && EXIT_SUCCESS != internal_libxs_predict_focus_apply(model))
      {
        result = EXIT_FAILURE;
      }
      if (0 >= nclusters) {
        nclusters = (int)(sqrt((double)p) + 0.5);
        if (nclusters < 1) nclusters = 1;
      }
      if (nclusters > p) nclusters = p;
      model->assignments = (int*)calloc((size_t)p, sizeof(int));
      model->eval_buf = (double*)malloc((size_t)n * 6 * sizeof(double) + (size_t)n * sizeof(int));
      if (NULL == model->assignments || NULL == model->eval_buf) {
        result = EXIT_FAILURE;
      }
      if (EXIT_SUCCESS == result && LIBXS_PREDICT_HKNN == model->decompose
        && NULL != model->hknn_assignments && model->hknn_nclusters > 0)
      {
        memcpy(model->assignments, model->hknn_assignments,
          (size_t)p * sizeof(int));
        nclusters = model->hknn_nclusters;
      }
      else if (EXIT_SUCCESS == result && LIBXS_PREDICT_RF == model->decompose) {
        /* the count the median tree settles on, which cannot exceed the request */
        const int nleaves = internal_libxs_predict_kdpart(model, nclusters);
        if (0 < nleaves) nclusters = nleaves;
        else result = EXIT_FAILURE;
      }
      model->clusters = (internal_libxs_predict_cluster_t*)calloc(
        (size_t)nclusters, sizeof(internal_libxs_predict_cluster_t));
      if (NULL == model->clusters) {
        result = EXIT_FAILURE;
      }
      if (EXIT_SUCCESS == result) {
        model->nclusters = nclusters;
        for (c = 0; c < nclusters && EXIT_SUCCESS == result; ++c) {
          model->clusters[c].centroid = (double*)malloc((size_t)model->ncoord * sizeof(double));
          if (NULL == model->clusters[c].centroid) result = EXIT_FAILURE;
        }
      }
    } /* end of the builder's layout */
    result = libxs_barrier_bcast(barrier, tid, 0, result);
    if (EXIT_SUCCESS == result) {
      /* the count the builder settled on, which the local one need not match */
      const int pnc = model->nclusters;
      if (LIBXS_PREDICT_HKNN == model->decompose) {
        if (0 == tid) {
          internal_libxs_predict_centroids(model, model->clusters,
            model->assignments, pnc, 0);
        }
        libxs_barrier_wait(barrier);
        internal_libxs_predict_hknn_refine(barrier, model, pnc, tid, ntasks);
      }
      else if (LIBXS_PREDICT_RF == model->decompose) {
        /* the tree assigned above; what remains is where the clusters sit */
        if (0 == tid) {
          internal_libxs_predict_centroids(model, model->clusters,
            model->assignments, pnc, 0);
        }
        libxs_barrier_wait(barrier);
      }
      else {
        internal_libxs_predict_kmeans(barrier, model, pnc, tid, ntasks);
      }
    }
    libxs_barrier_wait(barrier);
    /* the partition was their only reader, and every task is past it */
    if (0 == tid) internal_libxs_predict_normpts_free(model);
    if (0 == tid && EXIT_SUCCESS == result) {
      for (i = 0; i < p; ++i) {
        ++model->clusters[model->assignments[i]].nentries;
      }
      { int dst = 0, has_empty = 0;
        for (c = 0; c < nclusters; ++c) {
          if (0 >= model->clusters[c].nentries) { has_empty = 1; break; }
        }
        if (0 != has_empty) {
          /* gaps preceding each cluster, so renumbering stays linear in p */
          int pool_gap = 0;
          int* gaps = (int*)LIBXS_PREDICT_MALLOC(
            (size_t)nclusters * sizeof(int), pool_gap);
          if (NULL == gaps) result = EXIT_FAILURE;
          else {
            int gap = 0;
            for (c = 0; c < nclusters; ++c) {
              gaps[c] = gap;
              if (0 >= model->clusters[c].nentries) ++gap;
            }
            for (i = 0; i < p; ++i) {
              model->assignments[i] -= gaps[model->assignments[i]];
            }
            LIBXS_PREDICT_FREE(gaps, pool_gap);
          }
          for (c = 0; c < nclusters; ++c) {
            if (model->clusters[c].nentries > 0) {
              if (dst != c) {
                model->clusters[dst] = model->clusters[c];
                memset(&model->clusters[c], 0,
                  sizeof(internal_libxs_predict_cluster_t));
              }
              ++dst;
            }
            else {
              free(model->clusters[c].centroid);
              memset(&model->clusters[c], 0,
                sizeof(internal_libxs_predict_cluster_t));
            }
          }
          nclusters = dst;
          model->nclusters = nclusters;
        }
      }
      /**
       * Each cluster's members are collected by a counting sort rather than by a
       * scan over all entries per cluster (that scan made build O(p*nclusters),
       * hence superlinear at the default nclusters = sqrt(p)). The map lands in
       * the cluster's own sorted_idx and not in one index shared across
       * clusters, which is what lets the assembly below be split: a task then
       * reads the entries and writes its own clusters, and nothing else.
       */
      if (EXIT_SUCCESS == result) {
        cursor = (int*)LIBXS_PREDICT_MALLOC(
          (size_t)nclusters * sizeof(int), pool_cursor);
        if (NULL == cursor) result = EXIT_FAILURE;
        for (c = 0; c < nclusters && EXIT_SUCCESS == result; ++c) {
          const int nc = model->clusters[c].nentries;
          cursor[c] = 0;
          if (0 < nc) {
            model->clusters[c].sorted_idx = (int*)malloc((size_t)nc * sizeof(int));
            if (NULL == model->clusters[c].sorted_idx) result = EXIT_FAILURE;
          }
        }
        if (EXIT_SUCCESS == result) {
          /* ascending entry order within each cluster, as the scan it replaced */
          for (i = 0; i < p; ++i) {
            const int a = model->assignments[i];
            model->clusters[a].sorted_idx[cursor[a]++] = i;
          }
        }
        LIBXS_PREDICT_FREE(cursor, pool_cursor);
      }
      /* zeroed before the rendezvous that releases the team, so the reduction
       * below cannot read a verdict left by an earlier stage */
      model->sync_failed = 0;
    } /* end of the builder's layout of the clusters */
    result = libxs_barrier_bcast(barrier, tid, 0, result);
    /**
     * The clusters are independent - each of the steps below reads the corpus
     * and writes one cluster - so they are assembled by the whole team and not
     * by the builder alone. Strided rather than contiguous because the clusters
     * are unequal in size, so a block of indices need not be a block of work.
     *
     * This is not where a large build spends its time - the partition is - so
     * the gain here is modest. What made the builder alone the wrong owner is
     * that every other task spent the stage waiting at the rendezvous.
     */
    if (EXIT_SUCCESS == result) {
      /* the count the builder settled on; the local one had no part in the
       * compaction above and is only the request */
      const int anc = model->nclusters;
      int cres = EXIT_SUCCESS;
      for (c = tid; c < anc && EXIT_SUCCESS == cres; c += ntasks) {
        internal_libxs_predict_cluster_t* cl = &model->clusters[c];
        if (0 >= cl->nentries) continue;
        cres = internal_libxs_predict_cluster_assemble(model, cl, order, NULL, n);
      }
      if (EXIT_SUCCESS != cres) {
        LIBXS_ATOMIC_STORE(&model->sync_failed, 1, LIBXS_ATOMIC_SEQ_CST);
      }
    }
    /* a task that failed reports it here and not through the broadcast: every
     * task may write this verdict, where a broadcast carries the builder's */
    libxs_barrier_wait(barrier);
    if (0 != LIBXS_ATOMIC_LOAD(&model->sync_failed, LIBXS_ATOMIC_SEQ_CST)) {
      result = EXIT_FAILURE;
    }
    if (0 == tid) {
      if (EXIT_SUCCESS == result) {
        model->built = 1;
        ++model->nbuild;
        /**
         * The probability support is built here rather than on first use: a lazy
         * cache would make the first scoring call in every stream a write to
         * shared state, which is exactly what the context exists to avoid.
         */
        internal_libxs_predict_support_all(model);
        internal_libxs_predict_keff_all(model);
        /**
         * The trial runs once and its result is kept: an order search rebuilds
         * this model many times, and re-resolving the count on every pass would
         * pay for it again without asking a different question.
         */
        if (0 != model->kreq && NULL == model->k_sel) {
          if (0 > model->kreq) { /* scored by the team, below */
            model->sync_ktrial = internal_libxs_predict_neighbors_prep(model,
              ntasks);
          }
          else {
            /**
             * A pinned count is resolved here too, rather than applied on the
             * way past, so that it reaches the file: a loaded model derives its
             * own counts and would otherwise quietly discard the caller's.
             */
            model->k_sel = (int*)malloc((size_t)n * sizeof(int));
            if (NULL != model->k_sel) {
              int kj;
              for (kj = 0; kj < n; ++kj) model->k_sel[kj] = model->kreq;
            }
          }
        }
      }
      else {
        internal_libxs_predict_free_clusters(model);
      }
    }
    result = libxs_barrier_bcast(barrier, tid, 0, result);
    /**
     * The neighbour-count trial builds a model of its own and scores every
     * candidate count on the entries it held back. Fitted by the builder alone
     * it was most of a large build - a whole partition, single-task, while the
     * rest of the team waited here - so the probe is built by the team and the
     * scoring split across it.
     */
    if (EXIT_SUCCESS == result && NULL != model->sync_ktrial) {
      internal_libxs_predict_neighbors_task(barrier, model, tid, ntasks);
    }
    if (0 == tid && EXIT_SUCCESS == result) {
      if (NULL != model->sync_ktrial) {
        internal_libxs_predict_neighbors_finish(model, ntasks);
      }
      internal_libxs_predict_kapply(model);
      /**
       * The reach trial's partials, which the tasks fill; none without a trial.
       * hKNN answers from its per-output clusters, which read no reach, so the
       * trial would cost a build without deciding anything it uses.
       */
      if (0 < internal_libxs_predict_reach_trial(model) && 0 == model->reach_done
        && NULL == model->rf && 1 < model->nclusters
        && (LIBXS_PREDICT_HKNN != model->decompose || 1 >= n))
      {
        model->sync_partial = (double*)LIBXS_PREDICT_MALLOC(
          (size_t)2 * n * ntasks * sizeof(double), model->sync_partial_pool);
      }
    }
    result = libxs_barrier_bcast(barrier, tid, 0, result);
    /**
     * Whether the vote reads beyond its cluster is decided after the counts, which
     * the bound reads (the k-th distance), and before the mean/median trial, which
     * scores the vote the model will use. Each member is answered both ways, so
     * the stage costs two scans per member and is the team's.
     */
    if (EXIT_SUCCESS == result && NULL != model->sync_partial) {
      internal_libxs_predict_reach_task(model, tid, ntasks,
        model->sync_partial + (size_t)tid * 2 * n);
    }
    libxs_barrier_wait(barrier);
    if (0 == tid) {
      if (NULL != model->sync_partial) {
        if (EXIT_SUCCESS == result) {
          internal_libxs_predict_reach_reduce(model, model->sync_partial, ntasks);
        }
        LIBXS_PREDICT_FREE(model->sync_partial, model->sync_partial_pool);
        model->sync_partial = NULL;
      }
    }
    /**
     * Which inputs a discrete output votes through is decided after the reach,
     * which the trial gathers with, and before the mean/median trial and the
     * calibration, which score the vote the model will use. A round is the
     * team's, its reduction the builder's, and how many rounds there are is
     * the builder's verdict, broadcast so that every task leaves the loop at
     * the same rendezvous.
     */
    { int more = 0;
      if (0 == tid && EXIT_SUCCESS == result) {
        more = (EXIT_SUCCESS == internal_libxs_predict_focus_prep(model, ntasks))
          ? 1 : 0;
      }
      more = libxs_barrier_bcast(barrier, tid, 0, more);
      while (0 != more) {
        internal_libxs_predict_focus_task(model, tid, ntasks, model->sync_partial
          + (size_t)tid * n * (LIBXS_PREDICT_FOCUSGROUPS + 1));
        libxs_barrier_wait(barrier);
        if (0 == tid) {
          more = internal_libxs_predict_focus_reduce(model, model->sync_partial,
            ntasks);
          if (0 == more) internal_libxs_predict_focus_finish(model);
        }
        more = libxs_barrier_bcast(barrier, tid, 0, more);
      }
    }
    if (0 == tid) {
      /* the partials of the stage below, whose slices the tasks fill. A model
       * that wants no trial allocates none, which is what that stage tests */
      if (EXIT_SUCCESS == result && 0 >= model->central && NULL == model->rf
        && NULL != model->central_keep
        && EXIT_SUCCESS == internal_libxs_predict_central_prep(model))
      { /* handed over, so no trial and no partials */
        memcpy(model->central_out, model->central_keep, (size_t)n * sizeof(int));
      }
      else if (EXIT_SUCCESS == result && 0 >= model->central && NULL == model->rf
        && EXIT_SUCCESS == internal_libxs_predict_central_prep(model))
      {
        model->sync_partial = (double*)LIBXS_PREDICT_MALLOC(
          (size_t)2 * n * ntasks * sizeof(double), model->sync_partial_pool);
      }
    }
    result = libxs_barrier_bcast(barrier, tid, 0, result);
    /**
     * Choosing between the mean and the median scores both over every member of
     * every cluster, and each score scans the member's whole cluster, so the step
     * is nentries * nentries / nclusters: the nentries^1.5 term that dominated a
     * large build, which is why it is the team's and not the builder's. A forest
     * answers from the trees and asks the cluster only whether it is non-empty,
     * so it never reads the choice, exactly as it never reads the compression
     * below. A model saved here and loaded to be evaluated by another method
     * makes the choice on load, where there is no team to spread it over.
     *
     * The neighbour counts must be settled before this runs, hence a stage of its
     * own and not part of the assembly: the trial scores the aggregation the
     * model will actually use, and kapply above is what fixes that.
     */
    if (EXIT_SUCCESS == result && NULL != model->sync_partial) {
      internal_libxs_predict_central_task(model, tid, ntasks,
        model->sync_partial + (size_t)tid * 2 * n);
    }
    libxs_barrier_wait(barrier);
    /* the builder's, the calibration below reading what it settles */
    if (0 == tid && EXIT_SUCCESS == result && NULL != model->sync_partial) {
      internal_libxs_predict_central_reduce(model, model->sync_partial, ntasks);
      LIBXS_PREDICT_FREE(model->sync_partial, model->sync_partial_pool);
      model->sync_partial = NULL;
    }
    libxs_barrier_wait(barrier);
    /* per cluster and per output like the trial, hence the team again */
    if (EXIT_SUCCESS == result && model->quantile > 0) {
      internal_libxs_predict_rms_task(model, tid, ntasks);
    }
    libxs_barrier_wait(barrier);
    if (0 == tid && EXIT_SUCCESS == result) {
      /* the builder's again: what follows reads every cluster at once */
      internal_libxs_predict_bank_all(model);
      if (model->smooth < 0) {
        int nsmooth = 0, ntotal_modes = 0, j;
        for (c = 0; c < nclusters; ++c) {
          const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
          if (NULL != cl->mode) {
            for (j = 0; j < n; ++j) {
              if (0 == cl->mode[j]) ++nsmooth;
              ++ntotal_modes;
            }
          }
        }
        model->smooth = (ntotal_modes > 0)
          ? 0.5 * (double)nsmooth / ntotal_modes : 0.0;
      }
      if (LIBXS_PREDICT_HKNN == model->decompose && n > 1
        && NULL == model->hknn_po_clusters)
      {
        internal_libxs_predict_hknn_build_po(model, order);
        /* their counts, which the derivation above ran too early to see */
        internal_libxs_predict_keff_all(model);
        internal_libxs_predict_kapply(model);
      }
      if (quality > 0 && NULL == model->rf
        && NULL != model->entries && NULL != model->assignments)
      {
        internal_libxs_predict_compress(model, order, quality);
        /* the counts of the clusters compression left, as a load derives them */
        internal_libxs_predict_keff_all(model);
        internal_libxs_predict_kapply(model);
      }
      /* last, over the entries compression left: the trials above scan the clusters */
      internal_libxs_predict_ftree_build(model);
    } /* end of the builder's tail: the assembly and the trial are the team's */
  }
  return result;
}


/**
 * Grows the trees of a forest the build allocated, then boosts and calibrates
 * them. A stage of its own after the build and for every team size, one task
 * included: the build's later stages run before any tree exists, and growing
 * the trees inside the build for a single task made its model differ from the
 * model a team builds (same predictions, different bytes).
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_grow(libxs_barrier_t* team,
  libxs_predict_t* model, int tid, int ntasks)
{
  int result = EXIT_SUCCESS, ungrown = 0;
  /* a forest a file brought (all trees grown, no bins) is not grown again */
  if (NULL != model->rf && NULL != model->rf->trees) {
    const int total = model->rf->ntrees * model->rf->noutputs;
    int t;
    for (t = 0; t < total && 0 == ungrown; ++t) {
      if (NULL == model->rf->trees[t].nodes) ungrown = 1;
    }
  }
  if (0 != ungrown) {
    if (0 == tid) {
      model->sync_failed = 0;
      internal_libxs_predict_cat_swap(model, model->rf);
      internal_libxs_predict_rf_team_prepare(model, ntasks);
    }
    libxs_barrier_wait(team);
    internal_libxs_predict_rf_bins_tasks(model, tid, ntasks);
    /* every task reads every row of the bins, so the fill is a stage of its own
     * rather than something a task does to the rows it happens to need */
    libxs_barrier_wait(team);
    if (EXIT_SUCCESS != internal_libxs_predict_rf_build_tasks(
      model, tid, ntasks))
    {
      LIBXS_ATOMIC_STORE(&model->sync_failed, 1, LIBXS_ATOMIC_SEQ_CST);
    }
    /**
     * The stages are sequential by construction - each fits what the previous
     * one left - so this is the builder's alone, and it needs every tree to
     * exist before the first residual can be taken.
     */
    libxs_barrier_wait(team);
    if (0 == tid) {
      internal_libxs_predict_rf_team_release(model);
      internal_libxs_predict_rf_bins_free(model);
      if (0 == LIBXS_ATOMIC_LOAD(
        &model->sync_failed, LIBXS_ATOMIC_SEQ_CST))
      {
        if (0 >= internal_libxs_predict_gbt_rate(model)) internal_libxs_predict_rf_boost(model);
        internal_libxs_predict_rf_calibrate_oob(model);
      }
      else model->built = 0;
    }
    libxs_barrier_wait(team);
    if (0 != LIBXS_ATOMIC_LOAD(
      &model->sync_failed, LIBXS_ATOMIC_SEQ_CST))
    {
      result = EXIT_FAILURE;
    }
    else internal_libxs_predict_gbt_build(team, model, tid, ntasks);
    libxs_barrier_wait(team);
    if (0 == tid) {
      internal_libxs_predict_cat_swap(model, model->rf);
      internal_libxs_predict_cat_release(model->rf);
    }
    libxs_barrier_wait(team);
  }
  return result;
}


/**
 * Builds the members of a series ensemble, every task taking part in each one as
 * in the model's own build. A member takes the decomposition the model settled
 * on rather than selecting its own, which would cost every member the folds of
 * the selection; one that fails is dropped.
 */
LIBXS_API_INLINE void internal_libxs_predict_ens_build(libxs_barrier_t* team,
  libxs_predict_t* model, int nclusters, int order, double quality,
  int tid, int ntasks)
{
  int i, k = 0;
  for (i = 0; i < model->nmember; ++i) {
    libxs_predict_t* const member = model->member[i];
    if (0 == tid) {
      const int n = model->noutputs;
      if (0 == member->decompose_fixed) {
        member->decompose = model->decompose;
        member->decompose_fixed = 1;
      }
      /**
       * The trials the model ran answer for its members too, which differ from
       * it in window and level only: the reach, the neighbour counts and the
       * mean or median. Re-running them per member was most of a member's
       * build where no forest is grown.
       */
      member->reach_eff = model->reach_eff;
      member->reach_done = model->reach_done;
      if (NULL != model->k_sel && NULL == member->k_sel) {
        member->k_sel = (int*)malloc((size_t)n * sizeof(int));
        if (NULL != member->k_sel) memcpy(member->k_sel, model->k_sel, (size_t)n * sizeof(int));
      }
      if (NULL != model->central_out && NULL == member->central_keep) {
        member->central_keep = (int*)malloc((size_t)n * sizeof(int));
        if (NULL != member->central_keep) {
          memcpy(member->central_keep, model->central_out, (size_t)n * sizeof(int));
        }
      }
    }
    libxs_barrier_wait(team);
    libxs_predict_build_task(member, nclusters, order, quality, tid, ntasks);
  }
  libxs_barrier_wait(team);
  if (0 == tid) {
    for (i = 0; i < model->nmember; ++i) {
      if (0 != model->member[i]->built) model->member[k++] = model->member[i];
      else libxs_predict_destroy(model->member[i]);
    }
    model->nmember = k;
  }
  libxs_barrier_wait(team);
}


LIBXS_API int libxs_predict_build(libxs_predict_t* model,
  int nclusters, int order, double quality)
{
  int result;
  /* a build resolves the coordinate afresh; the order search inside it does not */
  if (NULL != model) {
    model->coord_sel = -1;
    /* as libxs_predict_build_task does: the corpus is scanned once per build */
    if (0 < model->nentries) internal_libxs_predict_missing_all(model);
    internal_libxs_predict_input_groups(model);
  }
  /* one task, so no rendezvous is needed and none is required of the caller */
  result = internal_libxs_predict_build_impl(NULL, model, nclusters, order,
    quality, 0, 1);
  if (EXIT_SUCCESS == result) {
    result = internal_libxs_predict_rf_grow(NULL, model, 0, 1);
  }
  if (NULL != model) {
    free(model->input_rep);
    model->input_rep = NULL;
  }
  if (EXIT_SUCCESS == result) {
    internal_libxs_predict_ens_build(NULL, model, nclusters, order, quality, 0, 1);
    internal_libxs_predict_ts_persist_trial(NULL, model, 0, 1);
  }
  return result;
}


LIBXS_API int libxs_predict_build_task(libxs_predict_t* model,
  int nclusters, int order, double quality, int tid, int ntasks)
{
  /**
   * The rendezvous is the model's, and a team needs nothing from the caller to
   * use it: the count is the only field a zeroed barrier lacks, and every task
   * writes the same count before its own first wait, which makes that write
   * idempotent rather than racing. A single task rendezvouses with no one and
   * takes none, so nothing is written at all.
   *
   * Per model and not per translation unit, because two teams building two
   * models would otherwise arrive at one counter, and with teams of the same
   * size nothing would detect it: each would be released when the other was half
   * way there. Per model that cannot happen, a build already having the model to
   * itself.
   */
  libxs_barrier_t* team = NULL;
  int result = EXIT_SUCCESS;
  LIBXS_ASSERT(NULL != model);
  if (1 < ntasks) {
    LIBXS_ATOMIC_STORE(&model->sync.ntasks, ntasks, LIBXS_ATOMIC_SEQ_CST);
    team = &model->sync;
  }
  /**
   * The build is a sequence of collective stages rather than one serial block
   * with a parallel tail. A stage is either the builder's alone or split across
   * the tasks, and every stage ends at the same rendezvous, so adding one costs a
   * barrier rather than another meaning for a shared word.
   */
  if (0 == tid) { /* the corpus exists before a candidate can be scored */
    int label[LIBXS_PREDICT_SCOREMAXK];
    if (0 < model->nts && 0 == model->nentries) {
      internal_libxs_predict_ts_expand(model);
    }
    if (0 < model->nentries) internal_libxs_predict_missing_all(model);
    internal_libxs_predict_input_groups(model);
    model->coord_sel = -1;
    model->coord_ok = internal_libxs_predict_score_classes(model, label);
  }
  libxs_barrier_wait(team);
  /* before the decomposition trial, which scores the lines' share along */
  internal_libxs_predict_tsline_fit(team, model, tid, ntasks);
  if ((0 > model->decompose || 0 != internal_libxs_predict_coord_trial(model))
    && 0 < model->nentries)
  {
    const char* fenv = getenv("LIBXS_PREDICT_DECOMPOSE_FOLDS");
    internal_libxs_predict_decompose_score(team, model,
      (NULL != fenv) ? atoi(fenv) : 0, tid, ntasks, model->sync_score);
    libxs_barrier_wait(team);
    if (0 == tid) {
      internal_libxs_predict_cand_apply(model,
        internal_libxs_predict_decompose_reduce(model, model->sync_score));
    }
    libxs_barrier_wait(team);
  }
  /* every task enters: the partition inside is split across them */
  result = internal_libxs_predict_build_impl(team, model, nclusters, order,
    quality, tid, ntasks);
  libxs_barrier_wait(team);
  if (0 != tid) result = (0 != model->built) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    result = internal_libxs_predict_rf_grow(team, model, tid, ntasks);
  }
  /* past the stage's last rendezvous, so no task still reads the groups */
  if (0 == tid) {
    free(model->input_rep);
    model->input_rep = NULL;
  }
  if (EXIT_SUCCESS == result) {
    internal_libxs_predict_ens_build(team, model, nclusters, order, quality, tid, ntasks);
    internal_libxs_predict_ts_persist_trial(team, model, tid, ntasks);
  }
  return result;
}


/**
 * Evaluation with optional reporting of which evidence served each output.
 * Deciding that is what most of this function does - flat versus per-output
 * hKNN cluster, classify versus interpolate, blended or not - and a scoring
 * rule that needs the same decision must not re-derive it. src[j] receives the
 * cluster the value came from and src_mode[j] whether it was a kNN vote, so a
 * probability can read the identical evidence this dispatch selected. Both are
 * optional; passing NULL yields exactly the public eval behavior.
 */
LIBXS_API_INLINE void internal_libxs_predict_eval_ex(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], double outputs[],
  libxs_predict_info_t* info, int nblend,
  const internal_libxs_predict_cluster_t** src, int* src_mode,
  int* src_out, int* src_nout, const internal_libxs_predict_view_t* view,
  double* scratch, double* norm_out)
{
  LIBXS_ASSERT(NULL != model && 0 != model->built && NULL != inputs);
  {
    const int m = model->ninputs, mc = model->ncoord, n = model->noutputs;
    /* a match must be the same inputs where a distance of zero is not */
    const uint64_t* qhash = NULL;
    uint64_t qhash_value = 0;
    const int mode = model->eval_mode;
    const int diff_d = (model->diff_mode >= 0) ? model->diff_order : 0;
    /**
     * A query missing a coordinate takes the kNN vote even where the output
     * interpolates. The polynomial is fitted over rank rather than over the
     * coordinates, so it would return a finite value - but it reports confidence
     * 1.0 unconditionally, which would advertise a query that supplied less
     * information as the most certain kind there is. The vote reads the same
     * neighbours through a distance that omits the absent coordinate and reports
     * what the neighbourhood actually supports, so it is the honest path here
     * and overrides a caller's INTERPOLATE for that reason alone.
     */
    const int incomplete = (0 != model->has_missing)
      && (0 != internal_libxs_predict_incomplete(inputs, model->ninputs));
    const int force_classify =
      (0 != incomplete || 0 != (mode & LIBXS_PREDICT_CLASSIFY)) ? 1 : 0;
    const int force_interp = (0 == incomplete
      && 0 != (mode & LIBXS_PREDICT_INTERPOLATE)) ? 1 : 0;
    const int extrapolate_mode = (0 != (mode & LIBXS_PREDICT_TEMPORAL)) ? 1 : 0;
    /* a negative count is the caller's request for the nearest cluster alone:
     * 0 and 1 both reach the adaptive gate below, so without it there is no
     * value that keeps a query out of the blending path */
    const int pinned = (nblend < 0) ? 1 : 0;
    const double* raw_inputs = inputs;
    int extrapolate = 0;
    int norm_pool = 0, decomp_pool = 0, diff_pool = 0;
    double* decomp_inputs = NULL;
    double* diff_inputs = NULL;
    double* norm_inputs = (double*)LIBXS_PREDICT_MALLOC((size_t)mc * sizeof(double), norm_pool);
    double local_buf[256];
    double *vals, *errs, *conf, *var, *lo, *hi, best_dist = 0;
    double* shape_inputs = NULL;
    double level = 0;
    /* a series query's nearest windows, gathered once for all its outputs */
    internal_libxs_predict_gscan_t gscan;
    int *rels, c, j, best_c = 0, voted = 0, shape_pool = 0, vals_pool = 0;
    double* vals_own = NULL;
    gscan.nfound = -1;
    if (NULL != src || NULL != src_mode || NULL != src_out
      || NULL != src_nout)
    {
      for (j = 0; j < n; ++j) {
        if (NULL != src) src[j] = NULL;
        if (NULL != src_mode) src_mode[j] = LIBXS_PREDICT_SRC_NONE;
        if (NULL != src_out) src_out[j] = j;
        if (NULL != src_nout) src_nout[j] = n;
      }
    }
    if (0 < model->nseries && 0 >= diff_d
      && 0 != internal_libxs_predict_ts_shaped(model, model->window))
    { /* as the stored windows were shaped; what follows the windows moves up */
      const int s = model->nseries, w = model->window;
      const int wf = internal_libxs_predict_ts_width(model, w);
      shape_inputs = (double*)LIBXS_PREDICT_MALLOC(
        ((size_t)s * wf + model->naux) * sizeof(double), shape_pool);
      if (NULL != shape_inputs) {
        level = internal_libxs_predict_ts_shape(model, w, inputs, shape_inputs);
        for (j = 0; j < model->naux; ++j) {
          shape_inputs[(size_t)s * wf + j] = inputs[(size_t)s * w + j];
        }
        inputs = shape_inputs;
      }
    }
    if ((model->naux > 0 || model->nderiv > 0) && model->nseries > 0) {
      const int w = internal_libxs_predict_ts_width(model, model->window);
      const double* aux = (model->naux > 0)
        ? inputs + (size_t)model->nseries * w : NULL;
      diff_inputs = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), diff_pool);
      if (NULL != diff_inputs) {
        internal_libxs_predict_ts_assemble(model, w, inputs, aux, diff_inputs,
          (NULL != shape_inputs) ? 1 : 0);
        inputs = diff_inputs;
      }
    }
    else if (diff_d > 0 && model->nseries > 0) {
      const int raw_w = model->window;
      const int s = model->nseries;
      const int raw_m = s * raw_w;
      const int dw = raw_w - diff_d;
      int i, si;
      diff_inputs = (double*)LIBXS_PREDICT_MALLOC(
        (size_t)raw_m * sizeof(double), diff_pool);
      if (NULL != diff_inputs) {
        memcpy(diff_inputs, inputs, (size_t)raw_m * sizeof(double));
        internal_libxs_predict_ts_diff_apply(diff_inputs, raw_w, s, diff_d,
          1, raw_w);
        for (si = 1; si < s; ++si) {
          for (i = 0; i < dw; ++i) {
            diff_inputs[si * dw + i] = diff_inputs[si * raw_w + i];
          }
        }
        inputs = diff_inputs;
      }
    }
    if (LIBXS_PREDICT_RAW != model->decompose
      && (model->nseries >= 2 || NULL != model->decompose_mat))
    {
      decomp_inputs = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), decomp_pool);
      internal_libxs_predict_decompose_apply(model, inputs, decomp_inputs);
      inputs = decomp_inputs;
    }
    if (0 != extrapolate_mode) {
      extrapolate = 1;
    }
    else if (model->nseries > 0
      && NULL != model->input_min && NULL != model->input_rng)
    {
      for (j = 0; j < m && 0 == extrapolate; ++j) {
        if (inputs[j] < model->input_min[j]
          || (model->input_rng[j] > 0
            && inputs[j] > model->input_min[j] + model->input_rng[j]))
        {
          extrapolate = 1;
        }
      }
    }
    if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
    internal_libxs_predict_normalize(model, inputs, norm_inputs);
    /* the query as the stored coordinates read it, for a caller scoring the
     * same neighbours (libxs_predict_prob): the raw inputs are not that */
    if (NULL != norm_out) memcpy(norm_out, norm_inputs, (size_t)mc * sizeof(double));
    if (0 == internal_libxs_predict_coincide(model)) {
      qhash_value = internal_libxs_predict_ihash(inputs, m);
      qhash = &qhash_value;
    }
    /**
     * The model's buffer is the last resort, because it is shared: info points
     * into whichever buffer this picks, so two callers writing the model's at
     * once read each other's results. A caller evaluating concurrently without
     * a lock brings its own (EVALBYTES), which is what makes it safe. A call
     * asking for no info is concurrent by contract and gets a buffer of its own
     * at any output count: past the stack's, the model's was taken, and a
     * series forecasting 96 steps returned its neighbours' forecasts.
     */
    if (NULL != scratch) {
      vals = scratch;
    }
    else if (NULL == lock && NULL == info && NULL != outputs
      && n * 6 + n <= 256)
    {
      vals = local_buf;
    }
    else if (NULL == lock && NULL == info && NULL != outputs) {
      vals_own = (double*)LIBXS_PREDICT_MALLOC(
        INTERNAL_LIBXS_PREDICT_EVALBYTES(n), vals_pool);
      vals = (NULL != vals_own) ? vals_own : model->eval_buf;
    }
    else {
      vals = model->eval_buf;
    }
    errs = vals + n;
    conf = errs + n;
    var = conf + n;
    lo = var + n;
    hi = lo + n;
    rels = (int*)(hi + n);
    /* absent, not zero: zero is a bound an interval can have, and reading it as
     * "no interval" dropped the calibration from any interval that met it */
    for (j = 0; j < n; ++j) {
      lo[j] = internal_libxs_predict_absent();
      hi[j] = lo[j];
    }
    if (nblend < 0) nblend = 0;
    if (nblend > model->nclusters) nblend = model->nclusters;
    /**
     * A view routes the query by the lags it reads, not by the whole window:
     * the partition is shared, but which cluster serves a short view is its own
     * decision, and forcing the full-window choice on it was measured to give
     * up most of the bank's gain (sunspots, six months ahead: 21.2 against
     * 20.2). internal_libxs_predict_viewdist2 removes the older lags from the
     * distance exactly as the neighbor scan does.
     *
     * The forest below discards the cluster this chooses, and choosing it costs
     * one distance per cluster against a traversal of ntrees nodes: at a corpus
     * where nclusters is in the thousands it is the larger half of an evaluation
     * that never reads it. The confidence floor and the quantile calibration are
     * the two readers that still want the nearest cluster, so asking for either
     * keeps the scan.
     */
    if (NULL != model->clusters && (NULL == model->rf
      || model->floor > 0 || model->quantile > 0))
    {
      best_dist = internal_libxs_predict_viewdist2(norm_inputs,
        model->clusters[0].centroid, mc, view, model->has_missing);
      for (c = 1; c < model->nclusters; ++c) {
        const double d = internal_libxs_predict_viewdist2(norm_inputs,
          model->clusters[c].centroid, mc, view, model->has_missing);
        if (d < best_dist && model->clusters[c].nentries > 0) {
          best_dist = d; best_c = c;
        }
      }
      if (model->clusters[best_c].nentries <= 0) {
        for (c = 0; c < model->nclusters; ++c) {
          if (model->clusters[c].nentries > 0) { best_c = c; break; }
        }
      }
    }
    if (NULL != model->rf) {
      const double* x = inputs;
      double* wide = NULL;
      int wide_pool = 0;
      if (0 < model->rf->ncat) {
        wide = (double*)LIBXS_PREDICT_MALLOC(
          (size_t)(model->rf->nraw + model->rf->ncat) * sizeof(double), wide_pool);
        LIBXS_ASSERT(NULL != wide);
        internal_libxs_predict_cat_expand(model->rf, inputs, wide);
        x = wide;
      }
      for (j = 0; j < n; ++j) {
        double rf_conf = 0, rf_var = 0;
        vals[j] = internal_libxs_predict_rf_eval_output(
          model->rf, j, x, &rf_conf, &rf_var);
        conf[j] = rf_conf;
        var[j] = rf_var;
        errs[j] = 0;
        rels[j] = 0;
        if (NULL != src) src[j] = NULL;
        if (NULL != src_mode) src_mode[j] = LIBXS_PREDICT_SRC_RF;
      }
      LIBXS_PREDICT_FREE(wide, wide_pool);
      if (NULL != info) {
        info->cluster = -1;
        info->distance = 0;
      }
      nblend = 0;
    }
    else if (NULL == model->clusters
      || model->clusters[best_c].nentries <= 0)
    {
      nblend = 0;
    }
    else if (nblend <= 1) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[best_c];
      const int nearest = (int)internal_libxs_predict_position(model, cl, norm_inputs);
      const double qi = (NULL != info && model->quantile > 0) ? model->quantile : 0;
      voted = 1;
      for (j = 0; j < n; ++j) {
        { const int use_classify = (0 != force_classify)
            ? 1 : ((0 != force_interp) ? 0 : cl->mode[j]);
          internal_libxs_predict_view_t focus;
          /**
           * The per-output cluster the nearest flat member belongs to answers,
           * as a flat cluster would: by its own mode, with its own vote and
           * confidence. Its column of the output is lj, among gsz in its group.
           */
          const internal_libxs_predict_cluster_t* pcl = NULL;
          int gsz = 0, lj = 0;
          if (NULL != model->hknn_po_clusters && NULL != model->hknn_po_assignments) {
            const int pg = (NULL != model->hknn_po_groups)
              ? model->hknn_po_groups[j] : j;
            if (pg < model->hknn_ngroups && NULL != cl->sorted_idx
              && NULL != model->hknn_po_clusters[pg]
              && NULL != model->hknn_po_assignments[pg])
            {
              const int nn_entry = cl->sorted_idx[
                (nearest < cl->nentries) ? nearest : 0];
              const int po_c = internal_libxs_predict_hknn_route(model, pg,
                (0 == extrapolate_mode) ? inputs : NULL, nn_entry);
              int oi;
              pcl = &model->hknn_po_clusters[pg][po_c];
              for (oi = 0; oi < n; ++oi) {
                if ((NULL != model->hknn_po_groups && model->hknn_po_groups[oi] == pg)
                  || (NULL == model->hknn_po_groups && oi == pg))
                {
                  if (oi == j) lj = gsz;
                  ++gsz;
                }
              }
              if (0 >= pcl->nentries || NULL == pcl->kd_pts || NULL == pcl->mode
                || NULL == pcl->coeffs || 0 >= gsz)
              {
                pcl = NULL;
              }
            }
          }
          if (NULL != pcl) {
            const int po_classify = (0 != force_classify)
              ? 1 : ((0 != force_interp) ? 0 : pcl->mode[lj]);
            if (0 != po_classify) {
              vals[j] = internal_libxs_predict_classify2(
                model, -1, pcl, mc, norm_inputs, lj, gsz, pcl->ndistinct[lj], extrapolate,
                -1, NULL, NULL, -1, &conf[j], &var[j], qi, &lo[j], &hi[j],
                internal_libxs_predict_central(model, j), view,
                model->has_missing, qhash, NULL);
              errs[j] = 0;
              rels[j] = 0;
              if (NULL != src_mode) src_mode[j] = LIBXS_PREDICT_SRC_CLASSIFY;
            }
            else {
              const int pnearest = (int)internal_libxs_predict_position(model, pcl,
                norm_inputs);
              const double t = (0 != extrapolate)
                ? (double)pcl->nentries : (double)pnearest;
              const int d = pcl->order[lj];
              const double* cj = pcl->coeffs + (size_t)lj * (pcl->maxorder + 1);
              double val = 0;
              int k;
              for (k = 0; k <= d; ++k) val += cj[k] * libxs_binom(t, k);
              vals[j] = val;
              errs[j] = pcl->errors[lj];
              conf[j] = 1.0;
              var[j] = 0;
              rels[j] = 1;
              if (NULL != src_mode) src_mode[j] = LIBXS_PREDICT_SRC_INTERP;
            }
            if (NULL != src) src[j] = pcl;
            if (NULL != src_out) src_out[j] = lj;
            if (NULL != src_nout) src_nout[j] = gsz;
          }
          else if (0 != use_classify) {
            vals[j] = internal_libxs_predict_classify2(
              model, best_c, cl, mc, norm_inputs, j, n,
              cl->ndistinct[j], extrapolate, -1, NULL, NULL, -1,
              &conf[j], &var[j], qi, &lo[j], &hi[j],
              internal_libxs_predict_central(model, j),
              internal_libxs_predict_oview(model, j, view, &focus),
              model->has_missing, qhash, &gscan);
            errs[j] = 0;
            rels[j] = 0;
            if (NULL != src) src[j] = cl;
            if (NULL != src_out) src_out[j] = j;
            if (NULL != src_nout) src_nout[j] = n;
            if (NULL != src_mode) src_mode[j] = LIBXS_PREDICT_SRC_CLASSIFY;
          }
          else {
            const double t = (0 != extrapolate)
              ? (double)cl->nentries : (double)nearest;
            const int d = cl->order[j];
            const double* cj = cl->coeffs + (size_t)j * (cl->maxorder + 1);
            double val = 0;
            int k;
            for (k = 0; k <= d; ++k) val += cj[k] * libxs_binom(t, k);
            vals[j] = val;
            errs[j] = (NULL != info)
              ? internal_libxs_predict_local_error(model, cl, nearest, j)
              : cl->errors[j];
            conf[j] = 1.0;
            var[j] = 0;
            rels[j] = 1;
            if (NULL != src) src[j] = cl;
            if (NULL != src_out) src_out[j] = j;
            if (NULL != src_nout) src_nout[j] = n;
            if (NULL != src_mode) src_mode[j] = LIBXS_PREDICT_SRC_INTERP;
          }
        }
      }
      if (model->floor > 0) {
        const double cov_inter = internal_libxs_predict_coverage(
          cl->nentries, model->nentries, model->nclusters);
        const double d_rel = sqrt(best_dist) / cl->dmax;
        const double cov_intra = 1.0 / (1.0 + d_rel);
        const double cov = cov_inter * cov_intra;
        for (j = 0; j < n; ++j) {
          conf[j] = model->floor + cov * (conf[j] - model->floor);
        }
      }
      if (0 == pinned && model->nclusters > 1) {
        double avg_conf = 0;
        int nvote = 0;
        /**
         * Averaged over the outputs whose confidence is a vote fraction, i.e.
         * the few-valued ones answered by the vote. An interpolating output and
         * a many-valued one report 1.0 as a placeholder, so averaging those in
         * let the number of smooth outputs a model happens to carry decide
         * whether a categorical output blends at all. A query with no vote to
         * read counts as confident, which is what keeps a window corpus out of
         * the blending path: forced to blend, a timeseries went from 17.7 to
         * 80.2 next-step error. Deciding the reach per output instead moved the
         * measured errors 0.01 either way and was not taken; this average is a
         * wash on every corpus measured (25 of 27 configurations identical, the
         * other two 2e-4 apart in opposite directions), so it removes the
         * coupling rather than buying accuracy.
         */
        for (j = 0; j < n; ++j) {
          const int use_classify = (0 != force_classify)
            ? 1 : ((0 != force_interp) ? 0 : cl->mode[j]);
          if (0 != use_classify && LIBXS_PREDICT_MODE_DISCRETE != cl->mode[j]
            && 0 == internal_libxs_predict_many(cl, j, cl->ndistinct[j]))
          {
            avg_conf += conf[j];
            ++nvote;
          }
        }
        avg_conf = (0 < nvote) ? (avg_conf / nvote) : 1.0;
        /**
         * How many clusters to average is read from the confidence rather than
         * fixed: the vote's own agreement says how far the evidence reaches.
         * A committed vote needs one cluster, and the count grows as agreement
         * falls, because a query whose neighborhood disagrees is one whose
         * regime the partition split. Measured on the earthquake case, where
         * confidence averages 0.45: three clusters give MAE 0.256 and the
         * curve only flattens near 0.243, so the former fixed 3 was leaving
         * most of the blending gain unclaimed.
         */
        if (avg_conf < LIBXS_PREDICT_BLEND_CONF) {
          /**
           * Only a many-valued output benefits from reaching further: its
           * estimate is an average, so more clusters average more evidence.
           * A few-valued output reports the winning vote fraction instead, and
           * additional clusters dilute the argmax rather than sharpen it -
           * measured on the GPU-tuning table, where growing the count cost AL
           * 1.5 points of gated precision. The distinction is the one the
           * vote itself already makes.
           */
          int nmany = 0;
          for (j = 0; j < n; ++j) {
            if (0 != internal_libxs_predict_many(cl, j, cl->ndistinct[j])) ++nmany;
          }
          if (nmany > n / 2) {
            const double reach = (LIBXS_PREDICT_BLEND_CONF - avg_conf)
              / LIBXS_PREDICT_BLEND_CONF;
            const int nb = LIBXS_PREDICT_BLEND_N
              + (int)(reach * reach * model->nclusters + 0.5);
            nblend = LIBXS_MIN(nb, model->nclusters);
          }
          else {
            nblend = LIBXS_MIN(LIBXS_PREDICT_BLEND_N, model->nclusters);
          }
        }
        else if (model->smooth > 0) {
          const double radius = sqrt(best_dist) * (1.0 + model->smooth);
          int nb = 1;
          for (c = 0; c < model->nclusters; ++c) {
            if (c != best_c) {
              const double d = sqrt(internal_libxs_predict_dist2(
                norm_inputs, model->clusters[c].centroid, mc,
                model->has_missing));
              if (d <= radius) ++nb;
            }
          }
          nblend = LIBXS_MIN(nb, model->nclusters);
        }
      }
      if (nblend <= 1 && NULL != info) {
        info->cluster = best_c;
        info->distance = (cl->dmax > 0.0)
          ? sqrt(best_dist) / cl->dmax : 0.0;
      }
    }
    if (nblend > 1) {
      typedef struct { double dist; int idx; } dc_t;
      const double conf_thr = 0.7;
      int dc_pool = 0;
      dc_t* dists = (dc_t*)LIBXS_PREDICT_MALLOC(
        (size_t)model->nclusters * sizeof(dc_t), dc_pool);
      int b;
      LIBXS_ASSERT(NULL != dists);
      for (c = 0; c < model->nclusters; ++c) {
        dists[c].dist = sqrt(internal_libxs_predict_dist2(norm_inputs,
          model->clusters[c].centroid, mc, model->has_missing));
        dists[c].idx = c;
      }
      for (b = 0; b < nblend; ++b) {
        int minj = b;
        for (c = b + 1; c < model->nclusters; ++c) {
          if (dists[c].dist < dists[minj].dist) minj = c;
        }
        if (minj != b) { dc_t tmp = dists[b]; dists[b] = dists[minj]; dists[minj] = tmp; }
      }
      { const double qi = (NULL != info && model->quantile > 0)
          ? model->quantile : 0;
        for (j = 0; j < n; ++j) {
          { const internal_libxs_predict_cluster_t* cl_primary = &model->clusters[dists[0].idx];
            const int use_classify = (0 != force_classify)
              ? 1 : ((0 != force_interp) ? 0 : cl_primary->mode[j]);
            double blend_val = 0, blend_conf = 0, blend_var = 0, blend_err = 0;
            double blend_lo = 0, blend_hi = 0, wsum = 0;
            int blend_rel = 0;
            /**
             * A discrete output keeps the nearest cluster's vote: a blend averages
             * the clusters' answers, and the average of two labels is a third
             * that no neighbour holds. Models of one discrete output, which blend
             * whenever that output is unsure, matched 5 to 9 points fewer of the
             * tuned parameters of GPU kernels than their nearest cluster alone.
             */
            if (0 != use_classify
              && LIBXS_PREDICT_MODE_DISCRETE == cl_primary->mode[j])
            {
              if (0 == voted) {
                internal_libxs_predict_view_t focus;
                vals[j] = internal_libxs_predict_classify2(
                  model, dists[0].idx, cl_primary, mc, norm_inputs, j, n,
                  cl_primary->ndistinct[j], extrapolate, -1, NULL, NULL, -1,
                  &conf[j], &var[j], qi, &lo[j], &hi[j],
                  internal_libxs_predict_central(model, j),
                  internal_libxs_predict_oview(model, j, view, &focus),
                  model->has_missing, qhash, &gscan);
                errs[j] = 0;
                rels[j] = 0;
                if (NULL != src) src[j] = cl_primary;
                if (NULL != src_mode) src_mode[j] = LIBXS_PREDICT_SRC_CLASSIFY;
              }
              continue;
            }
            /* a count the caller named blends whatever an earlier query left here */
            if (0 != voted && conf[j] >= conf_thr
              && (0.0 >= model->smooth || 0 != use_classify))
            {
              continue;
            }
            for (b = 0; b < nblend; ++b) {
              const int ci = dists[b].idx;
              const internal_libxs_predict_cluster_t* cl2 = &model->clusters[ci];
              double w = (dists[b].dist > 0) ? (1.0 / dists[b].dist) : 1e30;
              if (0 != extrapolate && cl_primary->fprint_sig > 0) {
                const double sim = 1.0 / (1.0
                  + LIBXS_FABS(cl2->fprint_sig - cl_primary->fprint_sig)
                  / cl_primary->fprint_sig);
                w *= sim;
              }
              if (0 != use_classify) {
                double cj_conf = 1.0, cj_var = 0, cj_lo = 0, cj_hi = 0;
                const double v = internal_libxs_predict_classify2(
                  model, ci, cl2, mc, norm_inputs, j, n,
                  cl2->ndistinct[j], extrapolate, -1, NULL, NULL, -1,
                  &cj_conf, &cj_var, qi, &cj_lo, &cj_hi,
                  internal_libxs_predict_central(model, j), view,
                  model->has_missing, qhash, &gscan);
                blend_val += w * v;
                blend_conf += w * cj_conf;
                blend_var += w * cj_var;
                blend_lo += w * cj_lo;
                blend_hi += w * cj_hi;
              }
              else {
                const int nearest2 = (int)internal_libxs_predict_position(model, cl2, norm_inputs);
                const double t = (0 != extrapolate)
                  ? (double)cl2->nentries : (double)nearest2;
                const int d = cl2->order[j];
                const double* cj = cl2->coeffs + (size_t)j * (cl2->maxorder + 1);
                double val = 0;
                int k;
                for (k = 0; k <= d; ++k) val += cj[k] * libxs_binom(t, k);
                blend_val += w * val;
                blend_err += w * cl2->errors[j];
                blend_conf += w;
                blend_rel = 1;
              }
              wsum += w;
            }
            if (wsum > 0) {
              if (NULL != src) src[j] = NULL;
              if (NULL != src_mode) src_mode[j] = LIBXS_PREDICT_SRC_BLEND;
              vals[j] = blend_val / wsum;
              conf[j] = blend_conf / wsum;
              var[j] = blend_var / wsum;
              errs[j] = blend_err / wsum;
              rels[j] = blend_rel;
              if (0 == blend_rel) {
                lo[j] = blend_lo / wsum;
                hi[j] = blend_hi / wsum;
              }
            }
          }
        }
      }
      if (NULL != info) {
        const internal_libxs_predict_cluster_t* cl0 = &model->clusters[dists[0].idx];
        info->cluster = -1;
        info->distance = (cl0->dmax > 0.0)
          ? dists[0].dist / cl0->dmax : 0.0;
      }
      LIBXS_PREDICT_FREE(dists, dc_pool);
    }
    if (0 != extrapolate && n > 2) {
      int k;
      for (k = 1; k < n - 1; ++k) {
        const double avg = 0.5 * (vals[k - 1] + vals[k + 1]);
        vals[k] = 0.75 * vals[k] + 0.25 * avg;
      }
    }
    /**
     * The shrink reads a cluster's spread, so it applies to what a cluster
     * answered. A forest's variance is its trees' disagreement, and pulling its
     * answer toward a partition it never read cost GFLOPS 26 to 76% of its
     * error on GPU tuning tables, against the same forest named. A discrete
     * output is left as voted: pulled toward the mean it named a value no entry
     * holds, and without the pull the held-out shapes of GPU tuning tables
     * matched 0.2 to 0.7 points more often at the same gated coverage.
     */
    if (0 == extrapolate && NULL != model->clusters && NULL == model->rf) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[best_c];
      for (j = 0; j < n; ++j) {
        if (var[j] > 0 && 0 != cl->mode[j]
          && LIBXS_PREDICT_MODE_DISCRETE != cl->mode[j])
        {
          double mean = 0, global_var = 0;
          int k;
          for (k = 0; k < cl->nentries; ++k) {
            mean += cl->raw_outputs[(size_t)k * n + j];
          }
          mean /= cl->nentries;
          for (k = 0; k < cl->nentries; ++k) {
            const double d = cl->raw_outputs[(size_t)k * n + j] - mean;
            global_var += d * d;
          }
          global_var /= cl->nentries;
          if (global_var > 0) {
            const double ratio = var[j] / global_var;
            if (ratio > 1.5) {
              const double alpha = LIBXS_MIN((ratio - 1.5) * 0.1, 0.3);
              vals[j] = (1.0 - alpha) * vals[j] + alpha * mean;
            }
          }
        }
      }
    }
    { double min_conf = 1.0;
      /* consistency needs this pass, so asking for it still runs the round trip */
      const int gated = (0 > model->refine)
        || (0 == model->refine && 0 < model->consistency);
      int iter_count = 0, max_iter = (0 < model->refine)
        ? model->refine : ((0 != gated) ? 1 : 0);
      for (j = 0; j < n; ++j) {
        if (conf[j] < min_conf) min_conf = conf[j];
      }
      if (0 != gated && min_conf >= 0.9) max_iter = 0;
      /**
       * A forest answers from the raw inputs, and this pass would replace that
       * answer with a cluster's on a comparison between a vote over ntrees and
       * a vote over k neighbours. The second reaches 1.0 whenever the neighbors
       * agree, which a hundred trees over seven classes rarely does, so the
       * substitution is close to unconditional: it cost a classifying corpus
       * accuracy, and made the gated precision worse too.
       * It also made a forest depend on the input coordinate, which it reads
       * none of, because the point inverted here is re-normalized to find it.
       */
      if (NULL != model->rf) max_iter = 0;
      for (; iter_count < max_iter && NULL != model->entries; ++iter_count) {
        double target[128];
        int canon_pool = 0;
        double* canon = (double*)LIBXS_PREDICT_MALLOC(
          (size_t)m * sizeof(double), canon_pool);
        if (NULL != canon) {
          for (j = 0; j < n; ++j) {
            /**
             * The inverse reads the whole output vector to recover one set of
             * inputs, so whatever it is given for output j reaches every other
             * output's re-prediction. It is therefore given the vote's mean
             * even where the model reports the median: the median is the
             * better answer for j, but substituting it here moves the inputs
             * that j's neighbors are refined from, which measured as a real
             * loss on them (GPU-tuning AL: 99.4% gated precision to 97.9%)
             * for no gain on j. What the caller receives is unaffected -
             * only the point the refinement pass inverts through.
             */
            const double vj = (0 == internal_libxs_predict_central(model, j))
              ? vals[j]
              : internal_libxs_predict_classify(model, best_c,
                  &model->clusters[best_c], mc, norm_inputs, j, n,
                  model->clusters[best_c].ndistinct[j], extrapolate, -1,
                  NULL, NULL, 0, view, model->has_missing, qhash);
            target[j] = (NULL != model->transforms)
              ? internal_libxs_predict_inv(model->transforms[j], vj)
              : vj;
          }
          libxs_predict_inverse(NULL, model, target, canon, NULL);
          { double refined[128], rconf[128];
            int rpool = 0;
            double* rnorm = (double*)LIBXS_PREDICT_MALLOC(
              (size_t)mc * sizeof(double), rpool);
            if (NULL != rnorm) {
              int decomp2_pool = 0;
              double* dcinp = NULL;
              const double* eval_inp = canon;
              if (LIBXS_PREDICT_RAW != model->decompose
                && (model->nseries >= 2 || NULL != model->decompose_mat))
              {
                dcinp = (double*)LIBXS_PREDICT_MALLOC(
                  (size_t)m * sizeof(double), decomp2_pool);
                if (NULL != dcinp) {
                  internal_libxs_predict_decompose_apply(model, canon, dcinp);
                  eval_inp = dcinp;
                }
              }
              internal_libxs_predict_normalize(model, eval_inp, rnorm);
              { const int rc = best_c;
                const internal_libxs_predict_cluster_t* rcl = &model->clusters[rc];
                const double rt_dist = sqrt(internal_libxs_predict_dist2(
                  norm_inputs, rnorm, mc, model->has_missing));
                if (rt_dist <= rcl->dmax) {
                  for (j = 0; j < n; ++j) {
                    if (conf[j] >= 0.9) continue;
                    { const int use_classify = (0 != force_classify)
                        ? 1 : ((0 != force_interp) ? 0 : rcl->mode[j]);
                      if (0 != use_classify) {
                        internal_libxs_predict_view_t focus;
                        double rc_conf = 0;
                        refined[j] = internal_libxs_predict_classify(
                          model, rc, rcl, mc, rnorm, j, n,
                          rcl->ndistinct[j], extrapolate, -1, &rc_conf, NULL,
                          internal_libxs_predict_central(model, j),
                          internal_libxs_predict_oview(model, j, view, &focus),
                          model->has_missing, qhash);
                        rconf[j] = rc_conf;
                      }
                      else {
                        refined[j] = vals[j];
                        rconf[j] = conf[j];
                      }
                    }
                  }
                  for (j = 0; j < n; ++j) {
                    if (conf[j] >= 0.9) continue;
                    if (rconf[j] > conf[j]) {
                      vals[j] = refined[j];
                      conf[j] = rconf[j];
                    }
                  }
                }
                else if (model->consistency > 0) {
                  const double q = model->floor;
                  const double s = 1.0
                    / (1.0 + model->consistency * rt_dist / rcl->dmax);
                  for (j = 0; j < n; ++j) {
                    conf[j] = q + s * (conf[j] - q);
                  }
                }
              }
              if (NULL != dcinp) LIBXS_PREDICT_FREE(dcinp, decomp2_pool);
              LIBXS_PREDICT_FREE(rnorm, rpool);
            }
          }
          LIBXS_PREDICT_FREE(canon, canon_pool);
        }
      }
    }
    if (model->floor > 0 && 0 == extrapolate && NULL != model->clusters) {
      const internal_libxs_predict_cluster_t* mcl = &model->clusters[best_c];
      if (NULL != mcl->out_var && mcl->nentries > 1) {
        double maha = 0;
        int nv = 0;
        for (j = 0; j < n; ++j) {
          if (mcl->out_var[j] > 0 && 0 != mcl->mode[j]) {
            const double d = vals[j] - mcl->out_mean[j];
            maha += d * d / mcl->out_var[j];
            ++nv;
          }
        }
        if (nv > 0) {
          const double maha_norm = sqrt(maha / nv);
          if (maha_norm > 1.5) {
            const double penalty = 1.5 / maha_norm;
            for (j = 0; j < n; ++j) {
              conf[j] = model->floor
                + penalty * (conf[j] - model->floor);
            }
          }
        }
      }
    }
    if (NULL != shape_inputs && 0 < model->ts_level_eff) {
      for (j = 0; j < n; ++j) { /* the stored futures are relative to their window's level */
        const double offset = internal_libxs_predict_ts_offset(model, j, level);
        vals[j] += offset;
        if (model->quantile > 0 && LIBXS_NOTNAN(lo[j])) {
          lo[j] += offset;
          hi[j] += offset;
        }
      }
    }
    if (NULL != model->transforms) {
      for (j = 0; j < n; ++j) {
        vals[j] = internal_libxs_predict_inv(model->transforms[j], vals[j]);
        if (model->quantile > 0 && LIBXS_NOTNAN(lo[j])) {
          lo[j] = internal_libxs_predict_inv(model->transforms[j], lo[j]);
          hi[j] = internal_libxs_predict_inv(model->transforms[j], hi[j]);
        }
      }
    }
    if (diff_d > 0 && model->nseries > 0) {
      const int tgt = model->target;
      const int raw_w = model->window;
      int dd;
      for (dd = diff_d - 1; dd >= 0; --dd) {
        double base = raw_inputs[tgt * raw_w + raw_w - 1];
        double base_lo, base_hi;
        int k;
        for (k = 0; k < dd; ++k) {
          base = base - raw_inputs[tgt * raw_w + raw_w - 2 - k];
        }
        base_lo = base; base_hi = base;
        for (j = 0; j < n; ++j) {
          base += vals[j];
          vals[j] = base;
          if (model->quantile > 0 && LIBXS_NOTNAN(lo[j])) {
            base_lo += lo[j]; lo[j] = base_lo;
            base_hi += hi[j]; hi[j] = base_hi;
          }
        }
      }
    }
    if (NULL != outputs) {
      memcpy(outputs, vals, (size_t)n * sizeof(double));
    }
    if (NULL != info) {
      if (model->quantile > 0 && NULL != model->clusters) {
        const double z = internal_libxs_predict_quantile_z(model->quantile);
        const internal_libxs_predict_cluster_t* icl = &model->clusters[best_c];
        for (j = 0; j < n; ++j) {
          if (LIBXS_NOTNAN(lo[j])) {
            const double c_inv = (conf[j] > 0) ? (1.0 / conf[j]) : 1.0;
            const double mid = vals[j];
            double hw_lo = (mid - lo[j]) * c_inv;
            double hw_hi = (hi[j] - mid) * c_inv;
            if (NULL != icl->out_rms && icl->out_rms[j] > 0) {
              const double cal_hw = icl->out_rms[j] * z * c_inv;
              if (cal_hw > hw_lo) hw_lo = cal_hw;
              if (cal_hw > hw_hi) hw_hi = cal_hw;
            }
            lo[j] = mid - hw_lo;
            hi[j] = mid + hw_hi;
          }
          else if (0 != rels[j] && NULL != icl->out_rms
            && icl->out_rms[j] > 0)
          {
            const double c_inv = (conf[j] > 0) ? (1.0 / conf[j]) : 1.0;
            const double sigma = (NULL != icl->out_var && icl->out_var[j] > 0)
              ? sqrt(icl->out_var[j]) : icl->out_rms[j];
            const double hw = sigma * z * c_inv;
            lo[j] = vals[j] - hw;
            hi[j] = vals[j] + hw;
          }
          else if (0 != rels[j] && errs[j] > 0) {
            const double c_inv = (conf[j] > 0) ? (1.0 / conf[j]) : 1.0;
            lo[j] = vals[j] - errs[j] * c_inv;
            hi[j] = vals[j] + errs[j] * c_inv;
          }
          else { /* nothing measured an uncertainty: the answer alone */
            lo[j] = vals[j];
            hi[j] = vals[j];
          }
        }
        info->lower = lo;
        info->upper = hi;
      }
      else {
        info->lower = NULL;
        info->upper = NULL;
      }
      info->values = vals;
      info->error = errs;
      info->confidence = conf;
      info->variance = var;
      info->interpolated = rels;
      info->noutputs = n;
    }
    LIBXS_PREDICT_FREE(norm_inputs, norm_pool);
    if (NULL != decomp_inputs) LIBXS_PREDICT_FREE(decomp_inputs, decomp_pool);
    if (NULL != diff_inputs) LIBXS_PREDICT_FREE(diff_inputs, diff_pool);
    if (NULL != shape_inputs) LIBXS_PREDICT_FREE(shape_inputs, shape_pool);
    if (NULL != vals_own) LIBXS_PREDICT_FREE(vals_own, vals_pool);
    if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
  }
}


/* One model's evaluation, averaging its window views where it has them. */
LIBXS_API_INLINE void internal_libxs_predict_eval_views(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], double outputs[],
  libxs_predict_info_t* info, int nblend, double* scratch)
{
  LIBXS_ASSERT(NULL != model);
  if (1 >= model->nbank || NULL == model->bank_w || NULL == outputs) {
    internal_libxs_predict_eval_ex(lock, model, inputs, outputs, info, nblend,
      NULL, NULL, NULL, NULL, NULL, scratch, NULL);
  }
  else {
    /**
     * Every view queries the same corpus, the same partition and the same
     * neighbor index; they differ only in how many of the most recent lags the
     * distance reads. info describes the first view, the one that reads the
     * whole window, so a caller reading confidence sees the primary model
     * rather than an average of incomparable numbers.
     */
    const int n = model->noutputs;
    if (n > LIBXS_PREDICT_HMAX) {
      internal_libxs_predict_eval_ex(lock, model, inputs, outputs, info, nblend,
        NULL, NULL, NULL, NULL, NULL, scratch, NULL);
    }
    else {
      /**
       * The views after the first write a buffer of their own. Past the stack
       * bound they took the model's, which is where info already pointed, so a
       * model of more than 36 outputs reported the last view's values while
       * documenting the first.
       */
      int view_pool = 0;
      double* view_buf = (n * 6 + n <= 256) ? NULL
        : (double*)LIBXS_PREDICT_MALLOC(INTERNAL_LIBXS_PREDICT_EVALBYTES(n),
          view_pool);
      double acc[LIBXS_PREDICT_HMAX];
      int b, j, nacc = 0;
      for (j = 0; j < n; ++j) acc[j] = 0;
      for (b = 0; b < model->nbank; ++b) {
        internal_libxs_predict_view_t view;
        view.w = model->bank_w[b];
        view.s = model->nseries;
        view.full = model->bank_w[0];
        view.fac = NULL;
        internal_libxs_predict_eval_ex(lock, model, inputs, outputs,
          (0 == b) ? info : NULL, nblend, NULL, NULL, NULL, NULL,
          (0 == b) ? NULL : &view, (0 == b) ? scratch : view_buf, NULL);
        for (j = 0; j < n; ++j) acc[j] += outputs[j];
        ++nacc;
      }
      for (j = 0; j < n; ++j) outputs[j] = acc[j] / nacc;
      LIBXS_PREDICT_FREE(view_buf, view_pool);
    }
  }
}


/**
 * The median over the members of a series ensemble. Each member reads the most
 * recent values of the window the query holds, which is the model's and the
 * longest. info describes the model itself: the members' confidences and
 * intervals are their own scales and do not combine into one.
 */
LIBXS_API_INLINE void internal_libxs_predict_eval_ens(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], double outputs[],
  libxs_predict_info_t* info, int nblend, double* scratch)
{
  const int n = model->noutputs, s = model->nseries, w = model->window;
  const int a = model->naux, nm = model->nmember + 1;
  int pool = 0;
  /* the forecasts of every member, one column of them, one query row, one evaluation */
  double* const buf = (double*)LIBXS_PREDICT_MALLOC(
    ((size_t)nm * n + nm + (size_t)s * w + a) * sizeof(double)
      + INTERNAL_LIBXS_PREDICT_EVALBYTES(n), pool);
  if (NULL != buf) {
    double* const col = buf + (size_t)nm * n;
    double* const row = col + nm;
    double* const evs = row + (size_t)s * w + a;
    int i, j, k, si;
    internal_libxs_predict_eval_views(lock, model, inputs, buf, info, nblend, scratch);
    for (i = 1; i < nm; ++i) {
      const libxs_predict_t* const member = model->member[i - 1];
      const int mw = member->window;
      for (si = 0; si < s; ++si) {
        memcpy(row + (size_t)si * mw, inputs + (size_t)si * w + (w - mw),
          (size_t)mw * sizeof(double));
      }
      if (0 < a) {
        memcpy(row + (size_t)s * mw, inputs + (size_t)s * w, (size_t)a * sizeof(double));
      }
      internal_libxs_predict_eval_views(NULL, member, row, buf + (size_t)i * n, NULL,
        nblend, evs);
    }
    for (j = 0; j < n; ++j) {
      for (i = 0; i < nm; ++i) { /* insertion: a few members */
        const double v = buf[(size_t)i * n + j];
        for (k = i; 0 < k && v < col[k - 1]; --k) col[k] = col[k - 1];
        col[k] = v;
      }
      outputs[j] = (0 != (nm & 1)) ? col[nm / 2] : (0.5 * (col[nm / 2 - 1] + col[nm / 2]));
    }
    LIBXS_PREDICT_FREE(buf, pool);
  }
  else internal_libxs_predict_eval_views(lock, model, inputs, outputs, info, nblend, scratch);
}


/**
 * The public evaluation with the buffer made explicit: scratch, when given,
 * receives what info points into (EVALBYTES), so callers evaluating one model
 * concurrently without a lock can each read their own results.
 */
LIBXS_API_INLINE void internal_libxs_predict_eval_scratch(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], double outputs[],
  libxs_predict_info_t* info, int nblend, double* scratch)
{
  LIBXS_ASSERT(NULL != model);
  if (0 < model->nmember && NULL != outputs) {
    internal_libxs_predict_eval_ens(lock, model, inputs, outputs, info, nblend, scratch);
  }
  else {
    internal_libxs_predict_eval_views(lock, model, inputs, outputs, info, nblend, scratch);
  }
  /* toward the last value; info describes the model's own forecast, as it does for an ensemble */
  if (0 != model->ts_persist && NULL != outputs) {
    const double a = model->ts_persist;
    const double last = inputs[(size_t)model->target * model->window + (model->window - 1)];
    int j;
    for (j = 0; j < model->noutputs; ++j) outputs[j] += a * (last - outputs[j]);
  }
  /* and toward the lines */
  if (NULL != model->ts_line && NULL != outputs) {
    int pool = 0, j;
    double* const line = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)model->noutputs * sizeof(double), pool);
    if (NULL != line) {
      internal_libxs_predict_tsline_eval(model, NULL, inputs, line);
      for (j = 0; j < model->noutputs; ++j) {
        const double d = line[j] - outputs[j];
        if (-HUGE_VAL < d && d < HUGE_VAL) outputs[j] += model->ts_line->share * d;
      }
      LIBXS_PREDICT_FREE(line, pool);
    }
  }
}


LIBXS_API void libxs_predict_eval(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], double outputs[],
  libxs_predict_info_t* info, int nblend)
{
  internal_libxs_predict_eval_scratch(lock, model, inputs, outputs, info,
    nblend, NULL);
}


LIBXS_API int libxs_predict_shape(const libxs_predict_t* model,
  int* ninputs, int* noutputs)
{
  int result = EXIT_FAILURE;
  if (NULL != model) {
    if (NULL != ninputs) *ninputs = internal_libxs_predict_rowsize(model);
    if (NULL != noutputs) *noutputs = model->noutputs;
    result = EXIT_SUCCESS;
  }
  return result;
}


LIBXS_API void libxs_predict_eval_flat(const libxs_predict_t* model,
  const double inputs[], double outputs[], double confidence[],
  double variance[], double lower[], double upper[])
{
  if (NULL != model && NULL != inputs) {
    const int n = model->noutputs;
    /* info points into this call's own scratch, so concurrent calls on one model are safe */
    double local[64];
    const size_t nbytes = INTERNAL_LIBXS_PREDICT_EVALBYTES(n);
    int pool = 0, j;
    double* const scratch = (nbytes <= sizeof(local)) ? local
      : (double*)LIBXS_PREDICT_MALLOC(nbytes, pool);
    libxs_predict_info_t info;
    memset(&info, 0, sizeof(info));
    internal_libxs_predict_eval_scratch(NULL, model, inputs, outputs, &info, 0, scratch);
    for (j = 0; j < n; ++j) {
      const double value = (NULL != info.values) ? info.values[j]
        : ((NULL != outputs) ? outputs[j] : 0.0);
      if (NULL != confidence) {
        confidence[j] = (NULL != info.confidence) ? info.confidence[j] : 0.0;
      }
      if (NULL != variance) {
        variance[j] = (NULL != info.variance) ? info.variance[j] : 0.0;
      }
      if (NULL != lower) {
        lower[j] = (NULL != info.lower && LIBXS_NOTNAN(info.lower[j]))
          ? info.lower[j] : value;
      }
      if (NULL != upper) {
        upper[j] = (NULL != info.upper && LIBXS_NOTNAN(info.upper[j]))
          ? info.upper[j] : value;
      }
    }
    if (NULL != scratch && scratch != local) LIBXS_PREDICT_FREE(scratch, pool);
  }
}


LIBXS_API int libxs_predict_recalibrate_prob(libxs_predict_t* model,
  const double* inputs, const double* outputs, int nentries)
{
  int result = EXIT_FAILURE;
  if (NULL != model && NULL != model->rf && NULL != inputs && NULL != outputs
    && 0 < nentries && NULL != model->rf->nclass && NULL != model->rf->regress)
  {
    internal_libxs_predict_rf_t* rf = model->rf;
    const int nbin = LIBXS_PREDICT_RF_CALIB, n = rf->noutputs;
    const int m = internal_libxs_predict_rowsize(model), nout = model->noutputs;
    int hit_pool = 0, cnt_pool = 0;
    double* hit = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)n * nbin * sizeof(double), hit_pool);
    double* cnt = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)n * nbin * sizeof(double), cnt_pool);
    /* kept: it becomes the model's curve */
    double* curve = (double*)malloc((size_t)n * nbin * sizeof(double));
    if (NULL != hit && NULL != cnt && NULL != curve) {
      int i, j;
      memset(hit, 0, (size_t)n * nbin * sizeof(double));
      memset(cnt, 0, (size_t)n * nbin * sizeof(double));
      for (i = 0; i < nentries; ++i) {
        libxs_predict_info_t info;
        libxs_predict_eval(NULL, model, inputs + (size_t)i * m, NULL, &info, 1);
        if (NULL == info.confidence || NULL == info.values) continue;
        for (j = 0; j < n && j < nout; ++j) {
          /* a real-valued output reports no share, see rf_eval_output */
          if (0 == rf->regress[j] && 1 < rf->nclass[j] && 128 >= rf->nclass[j]) {
            const int b = internal_libxs_predict_rf_calib_bin(
              info.confidence[j], nbin);
            const double expect = outputs[(size_t)i * nout + j];
            cnt[(size_t)j * nbin + b] += 1.0;
            if (LIBXS_ROUNDX(int, info.values[j]) == LIBXS_ROUNDX(int, expect)) {
              hit[(size_t)j * nbin + b] += 1.0;
            }
          }
        }
      }
      for (j = 0; j < n; ++j) {
        internal_libxs_predict_rf_isotonic(hit + (size_t)j * nbin,
          cnt + (size_t)j * nbin, nbin, curve + (size_t)j * nbin);
      }
      free(rf->calib);
      rf->calib = curve;
      curve = NULL;
      result = EXIT_SUCCESS;
    }
    free(curve);
    LIBXS_PREDICT_FREE(cnt, cnt_pool);
    LIBXS_PREDICT_FREE(hit, hit_pool);
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_score_cmp(
  const void* a, const void* b)
{
  const double x = *(const double*)a, y = *(const double*)b;
  return (x < y) ? -1 : ((y < x) ? 1 : 0);
}


LIBXS_API int libxs_predict_recalibrate_interval(libxs_predict_t* model,
  const double* inputs, const double* outputs, int nentries)
{
  int result = EXIT_FAILURE;
  if (NULL != model && 0 != model->built && 0 < model->quantile
    && NULL != inputs && NULL != outputs && 0 < nentries)
  {
    const int m = internal_libxs_predict_rowsize(model), n = model->noutputs;
    double* fit = (double*)malloc((size_t)n * sizeof(double));
    /* one eval yields every output, so the scores are gathered in one pass and
     * the per-output quantile is taken afterwards */
    double* score = (double*)malloc((size_t)n * nentries * sizeof(double));
    int* nscore = (int*)malloc((size_t)n * sizeof(int));
    if (NULL != fit && NULL != score && NULL != nscore) {
      /**
       * The conformity score of split-conformal quantile regression: how far
       * outside its own interval the truth fell, negative where it fell inside.
       * The correction is the score's own (1-alpha) quantile with the (n+1) term,
       * which is what makes the corrected interval cover at least 1-alpha on an
       * exchangeable draw rather than approximately.
       */
      const double alpha = 2.0 * model->quantile;
      int i, j, nfit = 0;
      memset(nscore, 0, (size_t)n * sizeof(int));
      for (i = 0; i < nentries; ++i) {
        libxs_predict_info_t info;
        libxs_predict_eval(NULL, model, inputs + (size_t)i * m, NULL, &info, 1);
        if (NULL == info.lower || NULL == info.upper) continue;
        for (j = 0; j < n; ++j) {
          if (LIBXS_NOTNAN(info.lower[j]) && LIBXS_NOTNAN(info.upper[j])) {
            const double y = outputs[(size_t)i * n + j];
            const double below = info.lower[j] - y, above = y - info.upper[j];
            score[(size_t)j * nentries + nscore[j]] = LIBXS_MAX(below, above);
            ++nscore[j];
          }
        }
      }
      for (j = 0; j < n; ++j) {
        if (0 < nscore[j]) {
          /* rank counts from one, and a level the sample cannot resolve takes
           * the largest score rather than reading past the end */
          const double rank = ceil((nscore[j] + 1) * (1.0 - alpha));
          const int k = (int)LIBXS_CLMP(rank, 1, nscore[j]);
          qsort(score + (size_t)j * nentries, (size_t)nscore[j],
            sizeof(double), internal_libxs_predict_score_cmp);
          fit[j] = score[(size_t)j * nentries + k - 1];
          ++nfit;
        }
        else fit[j] = 0.0;
      }
      if (0 < nfit) {
        free(model->qconform);
        model->qconform = fit;
        model->qconform_ok = 1;
        fit = NULL;
        result = EXIT_SUCCESS;
      }
    }
    free(nscore);
    free(score);
    free(fit);
  }
  return result;
}


LIBXS_API int libxs_predict_interval(const libxs_predict_t* model, int output,
  double lower, double upper, double* lower_out, double* upper_out)
{
  int result = EXIT_FAILURE;
  if (NULL != lower_out && NULL != upper_out) {
    /* the raw interval whether or not a fit exists, so a caller reading the
     * outputs without the return value is wrong rather than unfed */
    *lower_out = lower;
    *upper_out = upper;
    if (NULL != model && 0 != model->qconform_ok && NULL != model->qconform
      && 0 <= output && output < model->noutputs)
    {
      const double e = model->qconform[output];
      /* a correction that would invert the interval leaves it a point: the fit
       * asked for less width than the interval has, not for a negative one */
      if ((upper + e) >= (lower - e)) {
        *lower_out = lower - e;
        *upper_out = upper + e;
      }
      else {
        const double mid = 0.5 * (lower + upper);
        *lower_out = mid;
        *upper_out = mid;
      }
      result = EXIT_SUCCESS;
    }
  }
  return result;
}


LIBXS_API int libxs_predict_probability(const libxs_predict_t* model,
  int output, double confidence, double* probability)
{
  int result = EXIT_FAILURE;
  if (NULL != probability) {
    *probability = confidence;
    if (NULL != model && NULL != model->rf && NULL != model->rf->calib
      && 0 <= output && output < model->rf->noutputs
      && NULL != model->rf->regress && 0 == model->rf->regress[output])
    {
      const int nbin = LIBXS_PREDICT_RF_CALIB;
      const int b = internal_libxs_predict_rf_calib_bin(confidence, nbin);
      const double calibrated = model->rf->calib[(size_t)output * nbin + b];
      if (0 <= calibrated) {
        *probability = calibrated;
        result = EXIT_SUCCESS;
      }
    }
  }
  return result;
}


LIBXS_API void libxs_predict_eval_batch_task(
  const libxs_predict_t* model,
  const double inputs_batch[], double outputs_batch[],
  int count, int nblend, int tid, int ntasks)
{
  const int m = internal_libxs_predict_rowsize(model), n = model->noutputs;
  int begin, end, i;
  internal_libxs_predict_split(count, tid, ntasks, &begin, &end);
  LIBXS_ASSERT(NULL != model && 0 != model->built);
  LIBXS_ASSERT(NULL != inputs_batch && NULL != outputs_batch);
  if (NULL != model->rf && 0 == model->eval_mode && 0 == model->nseries
    && NULL == model->decompose_mat && 1 >= model->nbank
    && NULL == model->transforms && 0 >= model->floor
    && 0 >= model->quantile
    && (NULL != model->rf->gbt || 0 != internal_libxs_predict_rf_batchable(model->rf)))
  {
    const internal_libxs_predict_rf_t* const rf = model->rf;
    const int w = (0 < rf->ncat) ? (rf->nraw + rf->ncat) : m;
    const int step = (0 < rf->ncat) ? LIBXS_PREDICT_RF_BLOCK : LIBXS_MAX(end - begin, 1);
    int wide_pool = 0, first;
    double* const wide = (0 < rf->ncat) ? (double*)LIBXS_PREDICT_MALLOC(
      (size_t)step * w * sizeof(double), wide_pool) : NULL;
    LIBXS_ASSERT(NULL != wide || 0 == rf->ncat);
    for (first = begin; first < end; first += step) {
      const int nrows = LIBXS_MIN(step, end - first);
      const double* x = inputs_batch + (size_t)first * m;
      for (i = 0; i < nrows && NULL != wide; ++i) {
        internal_libxs_predict_cat_expand(rf, x + (size_t)i * m, wide + (size_t)i * w);
      }
      if (NULL != wide) x = wide;
      if (NULL != rf->gbt) {
        internal_libxs_predict_gbt_eval_batch(rf, x, w,
          outputs_batch + (size_t)first * n, 0, nrows);
      }
      else {
        internal_libxs_predict_rf_eval_batch_folded(rf, x, w,
          outputs_batch + (size_t)first * n, n, 0, nrows);
      }
    }
    LIBXS_PREDICT_FREE(wide, wide_pool);
  }
  else {
    for (i = begin; i < end; ++i) {
      libxs_predict_eval(NULL, model,
        inputs_batch + (size_t)i * m,
        outputs_batch + (size_t)i * n,
        NULL, nblend);
    }
  }
}


LIBXS_API void libxs_predict_eval_batch(
  const libxs_predict_t* model,
  const double inputs_batch[], double outputs_batch[],
  int count, int nblend)
{
  libxs_predict_eval_batch_task(model, inputs_batch, outputs_batch,
    count, nblend, 0, 1);
}


/**
 * The entry whose outputs are closest to the target (squared distance in best).
 * Strict: an entry is refused where a classified output differs, which needs the
 * clusters to tell which outputs are classified. best is DBL_MAX if none qualified.
 */
LIBXS_API_INLINE int internal_libxs_predict_inverse_scan(
  const libxs_predict_t* model, const double target_outputs[], int strict,
  double* best)
{
  const int n = model->noutputs;
  int result = 0, i, j;
  *best = DBL_MAX;
  for (i = 0; i < model->nentries; ++i) {
    const double* eout = model->entries[i].outputs;
    const internal_libxs_predict_cluster_t* cl = (0 != strict)
      ? &model->clusters[model->assignments[i]] : NULL;
    double score = 0;
    int disqualified = 0;
    for (j = 0; j < n && 0 == disqualified; ++j) {
      const double target = (NULL != model->transforms)
        ? internal_libxs_predict_fwd(model->transforms[j], target_outputs[j])
        : target_outputs[j];
      if (NULL != cl && 0 != cl->mode[j]) {
        if (target != eout[j]) disqualified = 1;
      }
      else {
        const double d = target - eout[j];
        score += d * d;
      }
    }
    if (0 == disqualified && score < *best) {
      *best = score;
      result = i;
    }
  }
  return result;
}


LIBXS_API void libxs_predict_inverse(libxs_lock_t* lock,
  const libxs_predict_t* model,
  const double target_outputs[], double inputs[],
  libxs_predict_info_t* info)
{
  int cluster = -1;
  double distance = DBL_MAX;
  LIBXS_ASSERT(NULL != model && 0 != model->built && NULL != target_outputs && NULL != inputs);
  if (NULL == model->entries) {
    memset(inputs, 0, (size_t)model->ninputs * sizeof(double));
  }
  else {
    const int m = model->ninputs;
    /* a forest whose method was named keeps no clusters, hence no output modes */
    const int strict = (NULL != model->assignments && NULL != model->clusters);
    double best_score = DBL_MAX;
    int best_i = 0;
    if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
    if (0 != strict) {
      best_i = internal_libxs_predict_inverse_scan(model, target_outputs, 1,
        &best_score);
    }
    if (best_score >= DBL_MAX) {
      best_i = internal_libxs_predict_inverse_scan(model, target_outputs, 0,
        &best_score);
    }
    if (LIBXS_PREDICT_RAW != model->decompose
      && (model->nseries >= 2 || NULL != model->decompose_mat))
    {
      int inv_pool = 0;
      double* raw = (double*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(double), inv_pool);
      internal_libxs_predict_decompose_inverse(model, model->entries[best_i].inputs, raw);
      memcpy(inputs, raw, (size_t)m * sizeof(double));
      LIBXS_PREDICT_FREE(raw, inv_pool);
    }
    else {
      memcpy(inputs, model->entries[best_i].inputs, (size_t)m * sizeof(double));
    }
    if (NULL != model->assignments) cluster = model->assignments[best_i];
    distance = sqrt(best_score);
    if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
  }
  if (NULL != info) {
    info->noutputs = model->noutputs;
    info->cluster = cluster;
    info->distance = distance;
    info->values = NULL;
    info->error = NULL;
    info->confidence = NULL;
    info->lower = NULL;
    info->upper = NULL;
    info->interpolated = NULL;
  }
}


/**
 * Sorted distinct values and counts for one output, built from the clusters'
 * raw_outputs so a loaded model works without entries. This is the support the
 * probability normalizes over: exact values, never tolerance balls, because
 * independently placed balls can overlap or leave gaps and the masses would
 * then not sum to one. Derived state only - the serialized format is
 * unchanged.
 */
LIBXS_API_INLINE int internal_libxs_predict_support(libxs_predict_t* model,
  int j)
{
  int result = EXIT_SUCCESS;
  const int n = model->noutputs;
  if (NULL == model->sup_vals) {
    model->sup_vals = (double**)calloc((size_t)n, sizeof(double*));
    model->sup_freq = (double**)calloc((size_t)n, sizeof(double*));
    model->sup_n = (int*)calloc((size_t)n, sizeof(int));
    model->sup_tot = (int*)calloc((size_t)n, sizeof(int));
    /* all four or none: the release and the lookups test sup_vals alone */
    if (NULL == model->sup_vals || NULL == model->sup_freq
      || NULL == model->sup_n || NULL == model->sup_tot)
    {
      free(model->sup_vals);
      free(model->sup_freq);
      free(model->sup_n);
      free(model->sup_tot);
      model->sup_vals = NULL;
      model->sup_freq = NULL;
      model->sup_n = NULL;
      model->sup_tot = NULL;
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result && NULL == model->sup_vals[j]) {
    int total = 0, c;
    for (c = 0; c < model->nclusters; ++c) {
      if (NULL != model->clusters[c].raw_outputs) {
        total += model->clusters[c].nentries;
      }
    }
    if (0 < total) {
      int all_pool = 0;
      double* all = (double*)LIBXS_PREDICT_MALLOC(
        (size_t)total * sizeof(double), all_pool);
      if (NULL != all) {
        int at = 0, i, nd = 1;
        for (c = 0; c < model->nclusters; ++c) {
          const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
          if (NULL != cl->raw_outputs) {
            for (i = 0; i < cl->nentries; ++i) {
              all[at++] = cl->raw_outputs[(size_t)i * n + j];
            }
          }
        }
        libxs_sort(all, at, sizeof(double), libxs_cmp_f64, NULL);
        for (i = 1; i < at; ++i) {
          if (all[i] != all[i - 1]) ++nd;
        }
        model->sup_vals[j] = (double*)malloc((size_t)nd * sizeof(double));
        model->sup_freq[j] = (double*)calloc((size_t)nd, sizeof(double));
        if (NULL != model->sup_vals[j] && NULL != model->sup_freq[j]) {
          int k = 0;
          model->sup_vals[j][0] = all[0];
          model->sup_freq[j][0] = 1;
          for (i = 1; i < at; ++i) {
            if (all[i] != all[i - 1]) model->sup_vals[j][++k] = all[i];
            model->sup_freq[j][k] += 1;
          }
          for (i = 0; i < nd; ++i) model->sup_freq[j][i] /= at;
          model->sup_n[j] = nd;
          model->sup_tot[j] = at;
        }
        else result = EXIT_FAILURE;
        LIBXS_PREDICT_FREE(all, all_pool);
      }
      else result = EXIT_FAILURE;
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_support_index(
  const double vals[], int n, double v)
{
  int lo = 0, hi = n - 1, result = -1;
  while (lo <= hi && 0 > result) {
    const int mid = lo + (hi - lo) / 2;
    if (vals[mid] < v) lo = mid + 1;
    else if (vals[mid] > v) hi = mid - 1;
    else result = mid;
  }
  return result;
}


/**
 * Normalize to sum exactly 1.0. Dividing by a compensated total is not
 * sufficient: the quotients round individually. The residual is placed on the
 * largest element, where the relative perturbation is smallest, and then
 * corrected once more in the same order the verification sums, so the element
 * absorbs precisely the error the accumulation makes.
 */
LIBXS_API_INLINE void internal_libxs_predict_prob_norm(double p[], int n,
  double scratch[])
{
  if (0 < n) {
    const double total = libxs_sum2(p, n);
    int i, imax = 0;
    if (0 < total) {
      for (i = 0; i < n; ++i) p[i] /= total;
    }
    else {
      for (i = 0; i < n; ++i) p[i] = 1.0 / n;
    }
    for (i = 1; i < n; ++i) {
      if (p[i] > p[imax]) imax = i;
    }
    for (i = 0; i < n; ++i) {
      if (i != imax) scratch[i - (i > imax ? 1 : 0)] = p[i];
    }
    { const double rest = (1 < n) ? libxs_sum2(scratch, n - 1) : 0.0;
      double dev;
      p[imax] = 1.0 - rest;
      dev = libxs_sum2(p, n) - 1.0;
      if (0 != dev) p[imax] -= dev;
    }
  }
}


/**
 * One causal fixed-share step over the escape-rate experts: multiplicative
 * log-loss update toward the experts that beat the mixture, then a uniform
 * share redistributed so an expert that was wrong for a stretch can recover.
 * Scored strictly after the reported probability is committed, so no target
 * information enters it. The ratio is floored only where exactly zero, which
 * would otherwise zero an expert permanently - the uniform recovery term only
 * reaches slots that still hold mass.
 */
LIBXS_API_INLINE void internal_libxs_predict_escape_update(double weight[],
  const double plik[], double mixture)
{
  double total = 0;
  int i;
  for (i = 0; i < LIBXS_PREDICT_NESCAPE; ++i) {
    double relative = (mixture > 0) ? (plik[i] / mixture) : 1.0;
    if (!(relative > 0.0)) relative = LIBXS_PREDICT_ESCAPE_RELMIN;
    weight[i] *= pow(relative, LIBXS_PREDICT_ESCAPE_ETA);
    total += weight[i];
  }
  if (0 < total) {
    const double uniform = 1.0 / LIBXS_PREDICT_NESCAPE;
    for (i = 0; i < LIBXS_PREDICT_NESCAPE; ++i) {
      weight[i] = (1.0 - LIBXS_PREDICT_ESCAPE_SHARE) * weight[i] / total
        + LIBXS_PREDICT_ESCAPE_SHARE * uniform;
    }
  }
}


/**
 * The neighbours a class distribution reads, with the weight each carries in
 * the prediction's vote (entry weight over distance), gathered exactly as the
 * vote gathers them, reaching into neighbouring clusters where the model does.
 * Reading only the source cluster instead left the distribution's top class
 * disagreeing with the prediction for about a tenth of crystal queries. An
 * exact match narrows the evidence to the points at distance zero, all of them
 * rather than the one value the vote settles on: identical inputs can carry
 * different classes, and a distribution collapsed onto one of them ranks badly
 * (blood-transfusion's AUC). Returns the neighbour count.
 */
LIBXS_API_INLINE int internal_libxs_predict_dist_evidence(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  const double* norm_inputs, int j, int out_j, int nouts, int extrapolate,
  double candidates[], double vw[])
{
  double dists[LIBXS_PREDICT_KNN], iw[LIBXS_PREDICT_KNN];
  internal_libxs_predict_view_t focus;
  double best = (0 < cl->nentries && NULL != cl->raw_outputs)
    ? cl->raw_outputs[out_j] : 0;
  int nfound = 0, exact = 0, settled = 0, c = -1, i;
  /* a flat model's cluster can reach its neighbours; a per-output one cannot */
  for (i = 0; i < model->nclusters && 0 > c; ++i) {
    if (cl == &model->clusters[i]) c = i;
  }
  internal_libxs_predict_gather(model, model->reach_eff, c, cl, model->ncoord,
    norm_inputs, out_j, nouts, extrapolate, -1, NULL, NULL, -1, candidates,
    dists, &nfound, &exact, &settled, &best,
    (0 <= c) ? internal_libxs_predict_oview(model, j, NULL, &focus) : NULL,
    model->has_missing, NULL, iw, NULL, NULL, NULL, 0, NULL);
  if (0 != exact) { /* every point at distance zero, with its entry weight */
    int m = 0;
    for (i = 0; i < nfound; ++i) {
      if (dists[i] <= 0.0) {
        candidates[m] = candidates[i];
        vw[m] = iw[i];
        ++m;
      }
    }
    if (0 == m) {
      candidates[0] = best;
      vw[0] = 1;
      m = 1;
    }
    nfound = m;
  }
  else {
    for (i = 0; i < nfound; ++i) {
      vw[i] = iw[i] * ((dists[i] > 0.0) ? (1.0 / dists[i]) : 1e30);
    }
  }
  return nfound;
}


/**
 * Distribution over one discrete output at the query. Each escape-rate expert
 * mixes the local kNN evidence with the global frequency prior at its own rate;
 * the reported distribution is the bank-weighted average of the experts, and the
 * bank weights are then updated from how well each expert scored the value the
 * caller actually asked about. A single default rate is not available: the
 * best rate was measured to range 0.10..0.80 across datasets.
 *
 * p receives ns+1 entries - the support followed by the aggregate mass of
 * everything outside it. With vocabulary > ns that trailing mass is what each
 * unattested value shares; with vocabulary == 0 it is reported as-is via
 * out_novel and the support masses sum to 1 - novel.
 */
LIBXS_API_INLINE int internal_libxs_predict_dist(
  const libxs_predict_t* model, const double* weight,
  const internal_libxs_predict_cluster_t* cl, const double* norm_inputs,
  int j, int out_j, int nouts, int extrapolate, int vocabulary,
  double* p, double* scratch, int stride, double* out_entropy)
{
  const int ns = model->sup_n[j];
  const double* sv = model->sup_vals[j];
  const double* sf = model->sup_freq[j];
  double candidates[LIBXS_PREDICT_KNN];
  double vw[LIBXS_PREDICT_KNN];
  double* local = scratch + stride;
  double wsum, ent = 0;
  int i, e;
  int result = EXIT_SUCCESS;
  const int nvoc = (vocabulary > ns) ? vocabulary : ns;
  const int outside = nvoc - ns;
  const int nfound = internal_libxs_predict_dist_evidence(model, cl,
    norm_inputs, j, out_j, nouts, extrapolate, candidates, vw);
  for (i = 0; i < ns; ++i) local[i] = 0;
  for (i = 0; i < nfound; ++i) {
    const int si = internal_libxs_predict_support_index(sv, ns, candidates[i]);
    if (0 <= si) local[si] += vw[i];
  }
  wsum = libxs_sum2(local, ns);
  if (0 < wsum) {
    for (i = 0; i < ns; ++i) local[i] /= wsum;
  }
  else { /* no local evidence: the prior is all there is */
    for (i = 0; i < ns; ++i) local[i] = sf[i];
  }
  /**
   * An expert with rate r puts (1-r) on the local evidence and r on the escape.
   * The escape is the frequency prior smoothed over the declared vocabulary by
   * add-one, so every value the caller considers possible keeps positive mass:
   * an attested value the neighborhood happens to miss must not be scored
   * impossible, and neither must an unattested one. Without a vocabulary the
   * escape is the prior over the attested support and the novel atom stays
   * empty, because mass for values the caller has not enumerated would make the
   * total meaningless.
   */
  for (i = 0; i <= ns; ++i) p[i] = 0;
  { const double tot = (double)model->sup_tot[j];
    const double den = tot + (double)nvoc;
    for (e = 0; e < LIBXS_PREDICT_NESCAPE; ++e) {
      const double w = weight[e];
      const double r = internal_libxs_predict_escape_rate[e];
      for (i = 0; i < ns; ++i) {
        const double esc = (0 < outside)
          ? ((sf[i] * tot + 1.0) / den) : sf[i];
        p[i] += w * ((1.0 - r) * local[i] + r * esc);
      }
      if (0 < outside) p[ns] += w * r * (double)outside / den;
      if (0 < w) ent -= w * log(w) / log(2.0);
    }
  }
  internal_libxs_predict_prob_norm(p, ns + 1, scratch);
  if (NULL != out_entropy) *out_entropy = ent;
  if (!(libxs_sum2(p, ns + 1) > 0)) result = EXIT_FAILURE;
  return result;
}


/**
 * Mass of ONE value, without enumerating the support.
 *
 * The distribution routine costs NESCAPE * ns per call because it writes every
 * support entry. It does not have to: local evidence reaches at most KNN
 * entries, so all but those carry pure escape mass, which is a closed-form
 * function of the frequency prior. Writing
 *
 *   A = sum_e w_e (1 - r_e),  B = sum_e w_e r_e
 *
 * every entry is A * local[i] + B * esc(i), and the normalizer follows from
 * sum_i esc(i) == (tot + ns) / den, because the stored frequencies sum to one.
 * So the total needs the KNN-bounded evidence set explicitly and the remaining
 * ns - |set| entries in closed form.
 *
 * This is EXACT, not an approximation: no mass is truncated and no tail is
 * folded into the escape. It is the same quantity the distribution reports,
 * computed in O(KNN log ns) instead of O(NESCAPE * ns). A top-k truncation was
 * the plan until the KNN bound on local evidence made an exact form available;
 * an approximation would have needed its own error budget and a separate name,
 * and this needs neither.
 *
 * Returns EXIT_SUCCESS and writes *out_prob (the mass at value v, or the
 * per-value share of the novel mass when v is outside the support) plus
 * *out_novel (the aggregate novel mass).
 */
LIBXS_API_INLINE int internal_libxs_predict_point(
  const libxs_predict_t* model, const double* weight,
  const internal_libxs_predict_cluster_t* cl, const double* norm_inputs,
  int j, int out_j, int nouts, int extrapolate, int vocabulary, double v,
  double* out_prob, double* out_novel, int* out_attested, double* out_local)
{
  const int ns = model->sup_n[j];
  const double* sv = model->sup_vals[j];
  const double* sf = model->sup_freq[j];
  double candidates[LIBXS_PREDICT_KNN];
  double vw[LIBXS_PREDICT_KNN];
  double local[LIBXS_PREDICT_KNN];
  int index[LIBXS_PREDICT_KNN];
  double wsum = 0, a = 0, b = 0, esc_sum = 0, mass, novel;
  int nlocal = 0, i, e;
  int result = EXIT_SUCCESS;
  const int nvoc = (vocabulary > ns) ? vocabulary : ns;
  const int outside = nvoc - ns;
  const double tot = (double)model->sup_tot[j];
  const double den = tot + (double)nvoc;
  const int si = internal_libxs_predict_support_index(sv, ns, v);
  const int nfound = internal_libxs_predict_dist_evidence(model, cl,
    norm_inputs, j, out_j, nouts, extrapolate, candidates, vw);
  /* Accumulate evidence per DISTINCT support entry, as the dense path does by
   * indexing into local[]; a value can be returned by several neighbors. */
  for (i = 0; i < nfound; ++i) {
    const int k = internal_libxs_predict_support_index(sv, ns, candidates[i]);
    if (0 <= k) {
      const double d = vw[i];
      int at = -1, q;
      for (q = 0; q < nlocal && 0 > at; ++q) {
        if (index[q] == k) at = q;
      }
      if (0 <= at) local[at] += d;
      else if (nlocal < LIBXS_PREDICT_KNN) {
        index[nlocal] = k;
        local[nlocal] = d;
        ++nlocal;
      }
      wsum += d;
    }
  }
  for (e = 0; e < LIBXS_PREDICT_NESCAPE; ++e) {
    const double r = internal_libxs_predict_escape_rate[e];
    a += weight[e] * (1.0 - r);
    b += weight[e] * r;
  }
  /**
   * With no local evidence the dense path falls back to the prior over the whole
   * support, which is not sparse - but then local[i] == sf[i], so the entry
   * value collapses to (a + b * scale) * sf[i] and the total is still closed.
   */
  for (i = 0; i < nlocal; ++i) {
    const int k = index[i];
    esc_sum += (0 < outside) ? ((sf[k] * tot + 1.0) / den) : sf[k];
  }
  { /* mass at v, and the totals needed to normalize */
    const double all_esc = (0 < outside) ? ((tot + (double)ns) / den) : 1.0;
    const double tail = b * (all_esc - esc_sum);
    double head = 0, at_v = 0;
    if (0 < wsum) {
      for (i = 0; i < nlocal; ++i) {
        const int k = index[i];
        const double le = local[i] / wsum;
        const double es = (0 < outside) ? ((sf[k] * tot + 1.0) / den) : sf[k];
        const double pk = a * le + b * es;
        head += pk;
        if (k == si) at_v = pk;
      }
      if (0 <= si && 0 == at_v) { /* attested, but no neighbor voted for it */
        at_v = b * ((0 < outside) ? ((sf[si] * tot + 1.0) / den) : sf[si]);
      }
    }
    else { /* prior-only: every entry is (a + b*scale) * sf[i] */
      head = 0;
      if (0 <= si) {
        const double es = (0 < outside)
          ? ((sf[si] * tot + 1.0) / den) : sf[si];
        at_v = a * sf[si] + b * es;
      }
    }
    novel = (0 < outside) ? (b * (double)outside / den) : 0.0;
    { /* the same total the dense path divides by */
      const double total = (0 < wsum)
        ? (head + tail + novel)
        : (a + b * ((0 < outside) ? (tot + (double)ns) / den : 1.0) + novel);
      if (total > 0) {
        mass = (0 <= si) ? (at_v / total)
          : ((0 < outside) ? ((novel / total) / (double)outside) : 0.0);
        novel /= total;
      }
      else {
        mass = 0;
        novel = 0;
        result = EXIT_FAILURE;
      }
    }
  }
  if (NULL != out_prob) *out_prob = mass;
  if (NULL != out_novel) *out_novel = novel;
  if (NULL != out_attested) {
    int a_flag = 0;
    for (i = 0; i < nlocal && 0 == a_flag; ++i) {
      if (index[i] == si && local[i] > 0) a_flag = 1;
    }
    *out_attested = a_flag;
  }
  /**
   * The normalized local evidence AT THE OBSERVED VALUE, which is the only
   * element of the dense local[] array the bank update ever reads. Returning
   * it lets an adaptive stream skip the dense pass as well: the update needs one
   * scalar, not a distribution.
   */
  if (NULL != out_local) {
    double le = 0;
    if (0 <= si) {
      if (0 < wsum) {
        for (i = 0; i < nlocal; ++i) {
          if (index[i] == si) le = local[i] / wsum;
        }
      }
      else le = sf[si]; /* prior-only fallback, as the dense path */
    }
    *out_local = le;
  }
  return result;
}


/**
 * Score the observed value under every expert and advance the bank. Kept apart
 * from the distribution so the reported probability is fully committed before
 * any weight moves: the update is causal, and a caller that scores the same
 * query twice must get the same answer the first time. Only the local evidence
 * AT THE TRUTH is read, which is what lets the sparse scoring path adapt without
 * materializing a distribution.
 */
LIBXS_API_INLINE void internal_libxs_predict_dist_learn_at(
  const libxs_predict_t* model, double* weight, int j, double local_truth,
  int truth, int vocabulary)
{
  const int ns = model->sup_n[j];
  const double* sf = model->sup_freq[j];
  const int outside = ((vocabulary > ns) ? vocabulary : ns) - ns;
  double plik[LIBXS_PREDICT_NESCAPE];
  double mix = 0;
  int e;
  { const int nvoc = (vocabulary > ns) ? vocabulary : ns;
    const double tot = (double)model->sup_tot[j];
    const double den = tot + (double)nvoc;
    for (e = 0; e < LIBXS_PREDICT_NESCAPE; ++e) {
      const double r = internal_libxs_predict_escape_rate[e];
      if (0 <= truth && truth < ns) {
        const double esc = (0 < outside)
          ? ((sf[truth] * tot + 1.0) / den) : sf[truth];
        plik[e] = (1.0 - r) * local_truth + r * esc;
      }
      else {
        plik[e] = (0 < outside) ? (r / den) : 0.0;
      }
      mix += weight[e] * plik[e];
    }
  }
  internal_libxs_predict_escape_update(weight, plik, mix);
}


/**
 * Layout of one context. Within a region the pointer and double arrays precede
 * the int arrays, hence no member relies on the padding NBINT adds to be
 * aligned.
 */
LIBXS_API_INLINE size_t internal_libxs_predict_ctx_size(int n, int maxsup)
{
  const size_t stride = (size_t)maxsup + 2;
  size_t bytes = sizeof(internal_libxs_predict_ctx_t);
  bytes += (size_t)n * LIBXS_PREDICT_NESCAPE * sizeof(double);
  bytes += 3 * stride * sizeof(double);  /* p, norm scratch, local */
  bytes += 4 * (size_t)n * sizeof(double); /* prob, logprob, zscore, novel */
  bytes += INTERNAL_LIBXS_PREDICT_NBINT(3 * n); /* kind, attested, support */
  /**
   * The dispatch buffers eval_ex fills, and the values it writes, live here
   * too: they are noutputs-sized with a lifetime of one call, so allocating
   * them per call would put a malloc/free pair on every scored position.
   */
  bytes += (size_t)n * sizeof(void*);   /* src */
  bytes += (size_t)n * sizeof(double);  /* vals */
  bytes += INTERNAL_LIBXS_PREDICT_NBINT(3 * n); /* smode, sout, snout */
  /* what eval_ex writes, which otherwise lands in the model's shared buffer */
  bytes += INTERNAL_LIBXS_PREDICT_EVALBYTES(n);
  return bytes;
}


/**
 * Resolve the window views once the effective window is known. Each view
 * halves the lags of the one before it and keeps the most recent, stopping
 * before a view would read fewer than two lags. Only the lag count is stored:
 * a view is applied by zeroing the weight of the lags it does not read, so the
 * corpus, the partition and the neighbor index are shared.
 */
LIBXS_API_INLINE void internal_libxs_predict_bank_all(libxs_predict_t* model)
{
  const int nreq = model->nbank;
  model->nbank = 1;
  /**
   * A view drops the oldest lags of each series, which presumes the inputs are
   * still lags. A rotation (PCA) or a mode decomposition (SPREAD) replaces them
   * with combinations spanning the whole window, where dropping a coordinate
   * removes a mode rather than a span of history. Such a model keeps the
   * single view it would have had.
   */
  if (1 < nreq && 0 < model->nseries && 0 < model->window
    && 0 == model->ts_pyramid_eff
    && (LIBXS_PREDICT_RAW == model->decompose
      || LIBXS_PREDICT_HKNN == model->decompose))
  {
    const int w = internal_libxs_predict_ts_width(model,
      model->window - ((0 < model->diff_order) ? model->diff_order : 0));
    if (3 < w) {
      int* wv = (int*)malloc((size_t)nreq * sizeof(int));
      if (NULL != wv) {
        int i = 0;
        wv[0] = w;
        for (i = 1; i < nreq; ++i) {
          const int half = (wv[i - 1] + 1) / 2;
          if (half < 2) break;
          wv[i] = half;
        }
        if (1 < i) {
          free(model->bank_w);
          model->bank_w = wv;
          model->nbank = i;
        }
        else {
          free(wv);
        }
      }
    }
  }
}


/** The two formulas the single k_eff chose between, now applied per output. */
LIBXS_API_INLINE int internal_libxs_predict_keff_mode(int nc, int classify)
{
  const int k = (0 != classify)
    ? LIBXS_MAX(5, nc / 3)
    : LIBXS_MAX(3, (int)(sqrt((double)nc) + 0.5));
  return LIBXS_MIN(LIBXS_MIN(k, nc), LIBXS_PREDICT_KNN);
}


/* The output column lj of an hKNN group g holds, or -1 past the group's last. */
LIBXS_API_INLINE int internal_libxs_predict_group_output(
  const libxs_predict_t* model, int g, int lj)
{
  int result = -1, seen = 0, oi;
  for (oi = 0; oi < model->noutputs && 0 > result; ++oi) {
    if ((NULL != model->hknn_po_groups && model->hknn_po_groups[oi] == g)
      || (NULL == model->hknn_po_groups && oi == g))
    {
      if (seen == lj) result = oi;
      ++seen;
    }
  }
  return result;
}


/**
 * Per-output neighbour count from each output's own mode. Runs at build and at
 * load so a loaded model behaves as the built one did, which is why the derived
 * form reaches no file. A count the caller pinned or the trial resolved does
 * reach one, because this formula would otherwise overwrite it at load; see
 * internal_libxs_predict_kapply, which runs straight after.
 */
LIBXS_API_INLINE void internal_libxs_predict_keff_all(libxs_predict_t* model)
{
  const int n = model->noutputs;
  int c;
  if (NULL != model->clusters) for (c = 0; c < model->nclusters; ++c) {
    internal_libxs_predict_cluster_t* cl = &model->clusters[c];
    if (NULL == cl->k_out) {
      cl->k_out = (int*)malloc((size_t)n * sizeof(int));
    }
    if (NULL != cl->k_out) {
      int j;
      for (j = 0; j < n; ++j) {
        const int classify = (NULL != cl->mode) ? cl->mode[j] : 1;
        cl->k_out[j] = internal_libxs_predict_keff_mode(cl->nentries, classify);
      }
    }
  }
  /* a per-output cluster by the same rule, for the columns it holds */
  if (NULL != model->hknn_po_clusters && NULL != model->hknn_po_nclusters) {
    const int ng = (0 < model->hknn_ngroups) ? model->hknn_ngroups : n;
    int g;
    for (g = 0; g < ng; ++g) {
      int gsz = 0, ci;
      while (0 <= internal_libxs_predict_group_output(model, g, gsz)) ++gsz;
      for (ci = 0; NULL != model->hknn_po_clusters[g]
        && ci < model->hknn_po_nclusters[g] && 0 < gsz; ++ci)
      {
        internal_libxs_predict_cluster_t* const pcl = model->hknn_po_clusters[g] + ci;
        int j;
        if (NULL == pcl->k_out) pcl->k_out = (int*)malloc((size_t)gsz * sizeof(int));
        for (j = 0; j < gsz && NULL != pcl->k_out; ++j) {
          pcl->k_out[j] = internal_libxs_predict_keff_mode(pcl->nentries,
            (NULL != pcl->mode) ? pcl->mode[j] : 1);
        }
      }
    }
  }
}


/**
 * Override the derived neighbour count with the caller's, or with the one the
 * trial resolved. Runs after the formula rather than instead of it, so a
 * cluster too small for the request still votes with what it has.
 */
LIBXS_API_INLINE void internal_libxs_predict_kapply(libxs_predict_t* model)
{
  const int n = model->noutputs;
  int c;
  if (NULL != model->clusters && (NULL != model->k_sel || 0 < model->kreq)) {
    for (c = 0; c < model->nclusters; ++c) {
      internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      if (NULL != cl->k_out) {
        int j;
        for (j = 0; j < n; ++j) {
          const int k = (NULL != model->k_sel)
            ? model->k_sel[j] : model->kreq;
          if (0 < k) {
            cl->k_out[j] = LIBXS_MIN(LIBXS_MIN(k, cl->nentries),
              LIBXS_PREDICT_KNN);
          }
        }
      }
    }
    /* and a per-output cluster's, by the output each of its columns holds */
    if (NULL != model->hknn_po_clusters && NULL != model->hknn_po_nclusters) {
      const int ng = (0 < model->hknn_ngroups) ? model->hknn_ngroups : n;
      int g;
      for (g = 0; g < ng; ++g) {
        int ci;
        for (ci = 0; NULL != model->hknn_po_clusters[g]
          && ci < model->hknn_po_nclusters[g]; ++ci)
        {
          internal_libxs_predict_cluster_t* const pcl = model->hknn_po_clusters[g] + ci;
          int lj, oi;
          for (lj = 0; NULL != pcl->k_out
            && 0 <= (oi = internal_libxs_predict_group_output(model, g, lj)); ++lj)
          {
            const int k = (NULL != model->k_sel) ? model->k_sel[oi] : model->kreq;
            if (0 < k) {
              pcl->k_out[lj] = LIBXS_MIN(LIBXS_MIN(k, pcl->nentries),
                LIBXS_PREDICT_KNN);
            }
          }
        }
      }
    }
  }
}


/**
 * The representative of each output's scan group: the first output that reads
 * the neighbourhood to the same depth and through the same focus. Both depend
 * on the cluster and the output and not on the entry held out, so the grouping
 * is settled once per cluster and every entry of it reuses it.
 */
LIBXS_API_INLINE void internal_libxs_predict_loo_groups(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  int n, int* rep)
{
  const unsigned char* const focus = (NULL != model->focus_fac)
    ? model->focus_mask : NULL;
  int j, jj;
  for (j = 0; j < n; ++j) {
    const int depth = internal_libxs_predict_depth(cl, j);
    rep[j] = j;
    for (jj = 0; jj < j && rep[j] == j; ++jj) {
      if (internal_libxs_predict_depth(cl, jj) == depth
        && (NULL == focus || focus[jj] == focus[j]))
      {
        rep[j] = rep[jj];
      }
    }
  }
}


/**
 * Gather entry e's neighbourhood with e held out, reading the column of output
 * g through the given view. What the gather keeps depends on the distances and
 * the depth alone - the eviction never compares values - so an output of the
 * same depth and view rereading it with loo_reread gets exactly what a gather of
 * its own would have kept, in the same order. A positive depth replaces the
 * output's own, for a scan that serves several counts at once.
 */
LIBXS_API_INLINE void internal_libxs_predict_loo_scan(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  int e, int g, int depth, int reach, const internal_libxs_predict_view_t* view,
  internal_libxs_predict_scan_t* scan)
{
  const int n = model->noutputs;
  const int m = model->ncoord; /* coordinates, not inputs */
  scan->best = cl->raw_outputs[g];
  scan->exact_idx = -1;
  /* cl is one of model->clusters, which is what lets the scan reach beyond it */
  internal_libxs_predict_gather(model, reach, (int)(cl - model->clusters), cl,
    m, cl->kd_pts + (size_t)e * m, g, n, 0, e, NULL, NULL, -1, scan->candidates,
    scan->dists, &scan->nfound, &scan->exact, &scan->settled, &scan->best, view,
    model->has_missing, internal_libxs_predict_ehash(model, cl, e), scan->iw,
    scan->idx, scan->cls, &scan->exact_idx, depth, NULL);
}


/* the scan of output g's group (internal_libxs_predict_loo_groups), through its focus */
LIBXS_API_INLINE void internal_libxs_predict_loo_gather_reach(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  int e, int g, int depth, int reach, internal_libxs_predict_scan_t* scan)
{
  internal_libxs_predict_view_t focus;
  internal_libxs_predict_loo_scan(model, cl, e, g, depth, reach,
    internal_libxs_predict_oview(model, g, NULL, &focus), scan);
}


/* entry e's neighbourhood with e held out, gathered at the reach in effect */
LIBXS_API_INLINE void internal_libxs_predict_loo_gather(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  int e, int g, int depth, internal_libxs_predict_scan_t* scan)
{
  internal_libxs_predict_loo_gather_reach(model, cl, e, g, depth,
    model->reach_eff, scan);
}


/* the value of output j at neighbour t of a scan, from the cluster holding it */
LIBXS_API_INLINE double internal_libxs_predict_scan_value(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  const internal_libxs_predict_scan_t* scan, int t, int n, int j)
{
  const internal_libxs_predict_cluster_t* src = (0 > scan->cls[t])
    ? cl : &model->clusters[scan->cls[t]];
  return src->raw_outputs[(size_t)scan->idx[t] * n + j];
}


/* output j's column out of a scan its group's representative gathered */
LIBXS_API_INLINE void internal_libxs_predict_loo_reread(
  const libxs_predict_t* model, const internal_libxs_predict_cluster_t* cl,
  int j, int n, internal_libxs_predict_scan_t* scan)
{
  int t;
  for (t = 0; t < scan->nfound; ++t) {
    scan->candidates[t] = internal_libxs_predict_scan_value(model, cl, scan, t, n, j);
  }
  scan->best = (0 <= scan->exact_idx)
    ? cl->raw_outputs[(size_t)scan->exact_idx * n + j]
    : cl->raw_outputs[j];
}


/* one held-out prediction of output j from a scan that already reads its column */
LIBXS_API_INLINE double internal_libxs_predict_loo_vote(
  const internal_libxs_predict_cluster_t* cl, int j, int n, int central,
  const internal_libxs_predict_scan_t* scan)
{
  return internal_libxs_predict_vote(cl, j, n, cl->ndistinct[j], 0, central,
    scan->candidates, scan->dists, scan->iw, scan->nfound, scan->exact,
    scan->settled, scan->best, NULL, NULL, 0, NULL, NULL);
}


/**
 * Whether a cluster carries what a leave-one-out scan reads. Both scans ask it,
 * and the trial's reduction asks it again to count what was scored, rather than
 * each counting for itself.
 */
LIBXS_API_INLINE int internal_libxs_predict_loo_ok(
  const internal_libxs_predict_cluster_t* cl)
{
  return (cl->nentries > 2 && NULL != cl->kd_pts && NULL != cl->raw_outputs
    && NULL != cl->ndistinct) ? 1 : 0;
}


/**
 * One task's share of the mean/median trial: the clusters it takes, scored for
 * every output into err, which holds the absolute error of the mean in its first
 * noutputs entries and of the median in the next. The sums stay the caller's
 * because the decision is over all clusters and no task can form it from its own
 * share.
 *
 * The clusters are strided rather than blocked: the score is quadratic in a
 * cluster's size, so equal counts of indices are not equal amounts of work.
 * Within one output the summation order over (cluster, entry) is what a single
 * task walks, hence a one-task call is bit-identical to the serial form; across
 * tasks the reduction reorders the sum, and a trial whose two errors lie within
 * rounding of each other can therefore fall the other way. A tie keeps the mean.
 */
LIBXS_API_INLINE void internal_libxs_predict_central_task(
  const libxs_predict_t* model, int tid, int ntasks, double* err)
{
  const int n = model->noutputs;
  int rep_pool = 0, c, j;
  int* rep = (int*)LIBXS_PREDICT_MALLOC((size_t)n * sizeof(int), rep_pool);
  for (j = 0; j < 2 * n; ++j) err[j] = 0;
  if (NULL != model->clusters && NULL != rep) {
    for (c = tid; c < model->nclusters; c += ntasks) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      if (0 != internal_libxs_predict_loo_ok(cl)) {
        const int nc = cl->nentries;
        int e, g;
        internal_libxs_predict_loo_groups(model, cl, n, rep);
        for (e = 0; e < nc; ++e) {
          for (g = 0; g < n; ++g) {
            if (rep[g] == g) {
              internal_libxs_predict_scan_t scan;
              internal_libxs_predict_loo_gather(model, cl, e, g, 0, &scan);
              for (j = g; j < n; ++j) {
                if (rep[j] == g) {
                  const double actual = cl->raw_outputs[(size_t)e * n + j];
                  double a, d;
                  if (j != g) internal_libxs_predict_loo_reread(model, cl, j, n, &scan);
                  a = internal_libxs_predict_loo_vote(cl, j, n, 0, &scan);
                  d = internal_libxs_predict_loo_vote(cl, j, n, 1, &scan);
                  err[j] += internal_libxs_predict_loss(model, a - actual);
                  err[n + j] += internal_libxs_predict_loss(model, d - actual);
                }
              }
            }
          }
        }
      }
    }
  }
  LIBXS_PREDICT_FREE(rep, rep_pool);
}


/**
 * One task's share of the reach trial: each member of the clusters it takes is
 * held out and answered twice, from its own cluster and with the requested
 * reach, for every output the vote answers. err holds the first answer's error
 * per output in its first noutputs entries and the second's in the next: a miss
 * for a discrete output, the absolute error otherwise. The held-out members
 * are dealt to the tasks one by one across all clusters, not cluster by
 * cluster: a cluster's members cost a scan each, and one large cluster held by
 * a single task kept fifteen of sixteen waiting at the rendezvous (APSFailure).
 */
LIBXS_API_INLINE void internal_libxs_predict_reach_task(
  const libxs_predict_t* model, int tid, int ntasks, double* err)
{
  const int n = model->noutputs, reach = internal_libxs_predict_reach_trial(model);
  int rep_pool = 0, q = 0, c, j;
  int* rep = (int*)LIBXS_PREDICT_MALLOC((size_t)n * sizeof(int), rep_pool);
  for (j = 0; j < 2 * n; ++j) err[j] = 0;
  if (NULL != model->clusters && NULL != rep) {
    for (c = 0; c < model->nclusters; ++c) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      if (0 != internal_libxs_predict_loo_ok(cl) && NULL != cl->mode) {
        int e, g;
        internal_libxs_predict_loo_groups(model, cl, n, rep);
        for (e = 0; e < cl->nentries; ++e, ++q) {
          for (g = 0; g < n && tid == q % ntasks; ++g) {
            if (rep[g] == g) {
              internal_libxs_predict_scan_t own, wide;
              internal_libxs_predict_loo_gather_reach(model, cl, e, g, 0, 0, &own);
              internal_libxs_predict_loo_gather_reach(model, cl, e, g, 0, reach,
                &wide);
              for (j = g; j < n; ++j) {
                if (rep[j] == g && 0 != cl->mode[j]) {
                  const double actual = cl->raw_outputs[(size_t)e * n + j];
                  const int central = internal_libxs_predict_central(model, j);
                  double a, b;
                  if (j != g) {
                    internal_libxs_predict_loo_reread(model, cl, j, n, &own);
                    internal_libxs_predict_loo_reread(model, cl, j, n, &wide);
                  }
                  a = internal_libxs_predict_loo_vote(cl, j, n, central, &own);
                  b = internal_libxs_predict_loo_vote(cl, j, n, central, &wide);
                  if (LIBXS_PREDICT_MODE_DISCRETE == cl->mode[j]) {
                    err[j] += (LIBXS_ROUNDX(int, a) != LIBXS_ROUNDX(int, actual))
                      ? 1.0 : 0.0;
                    err[n + j] += (LIBXS_ROUNDX(int, b) != LIBXS_ROUNDX(int, actual))
                      ? 1.0 : 0.0;
                  }
                  else {
                    err[j] += internal_libxs_predict_loss(model, a - actual);
                    err[n + j] += internal_libxs_predict_loss(model, b - actual);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  LIBXS_PREDICT_FREE(rep, rep_pool);
}


/**
 * Settle the reach from the tasks' shares: taken when the outputs' errors favour
 * it on average, each output by its relative difference so that none weighs by
 * its unit or its scale. A tie keeps the routed cluster alone, the cheaper.
 */
LIBXS_API_INLINE void internal_libxs_predict_reach_reduce(
  libxs_predict_t* model, const double* err, int ntasks)
{
  const int n = model->noutputs;
  double sum = 0;
  int nscored = 0, j, t;
  for (j = 0; j < n; ++j) {
    double own = 0, wide = 0;
    for (t = 0; t < ntasks; ++t) {
      own += err[(size_t)t * 2 * n + j];
      wide += err[(size_t)t * 2 * n + n + j];
    }
    if (0 < own + wide) {
      sum += (wide - own) / (wide + own);
      ++nscored;
    }
  }
  model->reach_eff = (0 < nscored && 0 > sum)
    ? internal_libxs_predict_reach_trial(model) : 0;
  model->reach_done = 1;
}


/* Non-zero where a build may focus its discrete outputs: voted from flat clusters, on the inputs as pushed. */
LIBXS_API_INLINE int internal_libxs_predict_focus_ok(const libxs_predict_t* model)
{
  return (0 <= model->focus && NULL == model->rf && NULL != model->clusters
    && NULL != model->discrete && NULL != model->entries
    && 0 >= model->nseries && NULL == model->decompose_mat
    && 0 == (model->eval_mode & LIBXS_PREDICT_INTERPOLATE)
    && 1 < model->ninputs && LIBXS_PREDICT_FOCUSDIMS >= model->ninputs
    && (LIBXS_PREDICT_HKNN != model->decompose || 1 >= model->noutputs))
    ? 1 : 0;
}


/**
 * Groups the inputs a focus is chosen among: each its own up to
 * LIBXS_PREDICT_FOCUSGROUPS, beyond that merged by the average correlation of
 * their ranks until that many are left, so that an input and its near copies
 * are read or left together. A group is labelled by its lowest input while
 * merging, and the groups are numbered in that order.
 */
LIBXS_API_INLINE int internal_libxs_predict_focus_groups(libxs_predict_t* model)
{
  const int m = model->ninputs, p = model->nentries;
  int result = EXIT_SUCCESS, a, b;
  if (NULL == model->focus_group) {
    model->focus_group = (unsigned char*)malloc((size_t)m);
  }
  if (NULL == model->focus_group) result = EXIT_FAILURE;
  else if (LIBXS_PREDICT_FOCUSGROUPS >= m) {
    for (a = 0; a < m; ++a) model->focus_group[a] = (unsigned char)a;
    model->focus_ngroups = m;
  }
  else {
    const int step = LIBXS_MAX(p / LIBXS_PREDICT_FOCUSSAMPLE, 1);
    const int ns = (p + step - 1) / step;
    int x_pool = 0, corr_pool = 0, grp_pool = 0;
    double* x = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)ns * m * sizeof(double), x_pool);
    double* corr = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)m * m * sizeof(double), corr_pool);
    int* grp = (int*)LIBXS_PREDICT_MALLOC((size_t)m * sizeof(int), grp_pool);
    if (NULL != x && NULL != corr && NULL != grp) {
      int s, u, v, ng = m, next = 0;
      for (a = 0; a < m; ++a) { /* centred unit columns of ranks, an absent value at the mean */
        const double* const knot = internal_libxs_predict_knot(model, a);
        double mean = 0, norm = 0;
        int cnt = 0;
        for (s = 0; s < ns; ++s) {
          const double val = model->entries[(size_t)s * step].inputs[a];
          double* const xv = x + (size_t)s * m + a;
          *xv = (NULL != knot && LIBXS_NOTNAN(val))
            ? internal_libxs_predict_rank(knot, val) : val;
          if (LIBXS_NOTNAN(*xv)) {
            mean += *xv;
            ++cnt;
          }
        }
        if (0 < cnt) mean /= cnt;
        for (s = 0; s < ns; ++s) {
          double* const xv = x + (size_t)s * m + a;
          *xv = LIBXS_NOTNAN(*xv) ? (*xv - mean) : 0.0;
          norm += *xv * *xv;
        }
        norm = sqrt(norm);
        for (s = 0; s < ns && 0 < norm; ++s) x[(size_t)s * m + a] /= norm;
        grp[a] = a;
      }
      for (a = 0; a < m; ++a) {
        for (b = a; b < m; ++b) {
          double dot = 0;
          for (s = 0; s < ns; ++s) dot += x[(size_t)s * m + a] * x[(size_t)s * m + b];
          corr[(size_t)a * m + b] = LIBXS_FABS(dot);
          corr[(size_t)b * m + a] = LIBXS_FABS(dot);
        }
      }
      while (LIBXS_PREDICT_FOCUSGROUPS < ng) {
        double best = -1;
        int ga = 0, gb = 1;
        for (a = 0; a < m; ++a) {
          for (b = a + 1; b < m && grp[a] == a; ++b) {
            if (grp[b] == b) {
              double sum = 0;
              int cnt = 0;
              for (u = a; u < m; ++u) {
                for (v = b; v < m && grp[u] == a; ++v) {
                  if (grp[v] == b) {
                    sum += corr[(size_t)u * m + v];
                    ++cnt;
                  }
                }
              }
              if (sum > best * cnt) {
                best = sum / cnt;
                ga = a;
                gb = b;
              }
            }
          }
        }
        for (a = 0; a < m; ++a) {
          if (grp[a] == gb) grp[a] = ga;
        }
        --ng;
      }
      for (a = 0; a < m; ++a) {
        if (grp[a] == a) {
          for (b = a; b < m; ++b) {
            if (grp[b] == a) model->focus_group[b] = (unsigned char)next;
          }
          ++next;
        }
      }
      model->focus_ngroups = next;
    }
    else {
      result = EXIT_FAILURE;
    }
    LIBXS_PREDICT_FREE(grp, grp_pool);
    LIBXS_PREDICT_FREE(corr, corr_pool);
    LIBXS_PREDICT_FREE(x, x_pool);
  }
  return result;
}


/* The factors of a set of groups: one on the coordinates of an input it reads, a tie-break on the rest. */
LIBXS_API_INLINE void internal_libxs_predict_focus_fac(
  const libxs_predict_t* model, unsigned int mask, double* fac)
{
  int i, c = 0, t;
  for (i = 0; i < model->ninputs; ++i) {
    const int width = internal_libxs_predict_width(model, i);
    const double f = (0 == mask || 0 != (mask & (1u << model->focus_group[i])))
      ? 1.0 : LIBXS_PREDICT_FOCUSEPS;
    for (t = 0; t < width; ++t) fac[c + t] = f;
    c += width;
  }
}


/* Derives the factors from the masks: after a trial, a load, and where the coordinates were refitted. */
LIBXS_API_INLINE int internal_libxs_predict_focus_apply(libxs_predict_t* model)
{
  const int n = model->noutputs;
  int result = EXIT_SUCCESS, any = 0, j;
  if (NULL != model->focus_mask && NULL != model->focus_group) {
    for (j = 0; j < n; ++j) {
      if (0 != model->focus_mask[j]) any = 1;
    }
  }
  free(model->focus_fac);
  model->focus_fac = NULL;
  /* a tree belongs to the factors it was built for */
  internal_libxs_predict_ftree_free(model);
  if (0 != any) {
    model->focus_fac = (double*)malloc(
      (size_t)n * model->ncoord * sizeof(double));
    if (NULL == model->focus_fac) result = EXIT_FAILURE;
    for (j = 0; j < n && EXIT_SUCCESS == result; ++j) {
      internal_libxs_predict_focus_fac(model, model->focus_mask[j],
        model->focus_fac + (size_t)j * model->ncoord);
    }
  }
  return result;
}


/**
 * Sets the focus trial up where one is due: the groups, the state per output
 * and the tasks' partials. EXIT_SUCCESS where a first round is to run. A model
 * the focus does not apply to is left without one, whatever an earlier build
 * or a file gave it.
 */
LIBXS_API_INLINE int internal_libxs_predict_focus_prep(libxs_predict_t* model,
  int ntasks)
{
  const int n = model->noutputs;
  int result = EXIT_FAILURE, j;
  if (0 == internal_libxs_predict_focus_ok(model)) {
    if (NULL != model->focus_mask) memset(model->focus_mask, 0, (size_t)n);
    free(model->focus_fac);
    model->focus_fac = NULL;
    internal_libxs_predict_ftree_free(model);
  }
  else if (0 == model->focus_done) {
    int ndiscrete = 0;
    for (j = 0; j < n; ++j) {
      if (0 != model->discrete[j]) ++ndiscrete;
    }
    if (0 < ndiscrete
      && EXIT_SUCCESS == internal_libxs_predict_focus_groups(model)
      && 1 < model->focus_ngroups)
    {
      internal_libxs_predict_ftrial_t* const trial =
        (internal_libxs_predict_ftrial_t*)calloc(1,
          sizeof(internal_libxs_predict_ftrial_t)
          + (size_t)n * 3 * sizeof(double) + (size_t)n * 3);
      if (NULL == model->focus_mask) {
        model->focus_mask = (unsigned char*)calloc((size_t)n, 1);
      }
      model->sync_partial = (double*)LIBXS_PREDICT_MALLOC((size_t)ntasks * n
        * (LIBXS_PREDICT_FOCUSGROUPS + 1) * sizeof(double),
        model->sync_partial_pool);
      if (NULL != trial && NULL != model->focus_mask
        && NULL != model->sync_partial)
      {
        trial->prev = (double*)(trial + 1);
        trial->besterr = trial->prev + n;
        trial->base = trial->besterr + n;
        trial->cur = (unsigned char*)(trial->base + n);
        trial->best = trial->cur + n;
        trial->active = trial->best + n;
        for (j = 0; j < n; ++j) {
          trial->prev[j] = DBL_MAX;
          trial->besterr[j] = DBL_MAX;
          trial->base[j] = DBL_MAX;
          trial->active[j] = (unsigned char)((0 != model->discrete[j]) ? 1 : 0);
        }
        /**
         * A held-out entry is scanned against its own cluster, per group and
         * round, so a round costs the coordinates times the sum of the squared
         * sizes of the clusters scored. Where that exceeds the budget, every
         * stride-th member is held out. Measured on tables of 21 to 212
         * inputs, this cost was two orders of magnitude apart between crystal
         * (whose final model keeps a focus) and APSFailure (44000 entries, 156
         * coordinates, where the trial was most of the build and settled the
         * same at a tenth of its entries). The input count alone did not tell
         * the two apart: a budget on entries times coordinates thinned crystal
         * as well, and moved its result.
         */
        { double work = 0;
          int c, stride = LIBXS_MAX(model->nentries / LIBXS_PREDICT_FOCUSMAX, 1);
          for (c = 0; c < model->nclusters; ++c) {
            const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
            if (0 != internal_libxs_predict_loo_ok(cl) && NULL != cl->mode) {
              work += (double)cl->nentries * cl->nentries;
            }
          }
          work *= model->ncoord;
          if (LIBXS_PREDICT_FOCUSWORK < work) {
            stride = LIBXS_MAX(stride, (int)LIBXS_MIN(
              ceil(work / LIBXS_PREDICT_FOCUSWORK), (double)model->nentries));
          }
          trial->stride = stride;
        }
        model->sync_ftrial = trial;
        result = EXIT_SUCCESS;
      }
      else {
        LIBXS_PREDICT_FREE(model->sync_partial, model->sync_partial_pool);
        model->sync_partial = NULL;
        free(trial);
      }
    }
    /* nothing to try is an answer as well: every input is read */
    if (EXIT_SUCCESS != result) model->focus_done = 1;
  }
  return result;
}


/**
 * One task's share of a round of the focus trial: every stride-th member of the
 * clusters it takes is held out and answered, for each running output, through
 * its groups so far and one more, for every group it could add; in the first
 * round also through all inputs. miss counts the wrong answers per output and
 * added group, its last column being all inputs. The held-out members are
 * dealt to the tasks one by one across all clusters, as in the reach trial;
 * the counts are whole numbers, so the outcome is the same for any team.
 */
LIBXS_API_INLINE void internal_libxs_predict_focus_task(
  const libxs_predict_t* model, int tid, int ntasks, double* miss)
{
  const internal_libxs_predict_ftrial_t* const trial = model->sync_ftrial;
  const int n = model->noutputs, ng = model->focus_ngroups;
  const int width = LIBXS_PREDICT_FOCUSGROUPS + 1;
  int fac_pool = 0, q = 0, c, j;
  double* fac = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)model->ncoord * sizeof(double), fac_pool);
  for (j = 0; j < n * width; ++j) miss[j] = 0;
  if (NULL != trial && NULL != fac && NULL != model->clusters) {
    for (c = 0; c < model->nclusters; ++c) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      if (0 != internal_libxs_predict_loo_ok(cl) && NULL != cl->mode) {
        int e;
        for (e = 0; e < cl->nentries; e += trial->stride, ++q) {
          for (j = 0; j < n && tid == q % ntasks; ++j) {
            if (0 != trial->active[j]
              && LIBXS_PREDICT_MODE_DISCRETE == cl->mode[j])
            {
              const int actual = LIBXS_ROUNDX(int,
                cl->raw_outputs[(size_t)e * n + j]);
              const int central = internal_libxs_predict_central(model, j);
              internal_libxs_predict_scan_t scan;
              internal_libxs_predict_view_t view;
              int g;
              view.w = 0;
              view.s = 0;
              view.full = 0;
              view.fac = fac;
              for (g = 0; g < ng; ++g) {
                if (0 == (trial->cur[j] & (1u << g))) {
                  internal_libxs_predict_focus_fac(model,
                    trial->cur[j] | (1u << g), fac);
                  internal_libxs_predict_loo_scan(model, cl, e, j, 0,
                    model->reach_eff, &view, &scan);
                  if (actual != LIBXS_ROUNDX(int,
                    internal_libxs_predict_loo_vote(cl, j, n, central, &scan)))
                  {
                    miss[(size_t)j * width + g] += 1;
                  }
                }
              }
              if (0 == trial->round) {
                internal_libxs_predict_loo_scan(model, cl, e, j, 0,
                  model->reach_eff, NULL, &scan);
                if (actual != LIBXS_ROUNDX(int,
                  internal_libxs_predict_loo_vote(cl, j, n, central, &scan)))
                {
                  miss[(size_t)j * width + LIBXS_PREDICT_FOCUSGROUPS] += 1;
                }
              }
            }
          }
        }
      }
    }
  }
  LIBXS_PREDICT_FREE(fac, fac_pool);
}


/**
 * Sums a round and advances every running output by the group that missed
 * least. An output stops once a round does not improve on the one before, or
 * once a single group is left to add, which would be all inputs again. Non-zero
 * while a round is due.
 */
LIBXS_API_INLINE int internal_libxs_predict_focus_reduce(
  libxs_predict_t* model, const double* miss, int ntasks)
{
  internal_libxs_predict_ftrial_t* const trial = model->sync_ftrial;
  const int n = model->noutputs, ng = model->focus_ngroups;
  const int width = LIBXS_PREDICT_FOCUSGROUPS + 1;
  int result = 0, j, g, t;
  for (j = 0; j < n && NULL != trial; ++j) {
    if (0 != trial->active[j]) {
      double err = DBL_MAX;
      int pick = -1, count = 0;
      for (g = 0; g < width; ++g) {
        if (LIBXS_PREDICT_FOCUSGROUPS == g
          || (g < ng && 0 == (trial->cur[j] & (1u << g))))
        {
          double sum = 0;
          for (t = 0; t < ntasks; ++t) {
            sum += miss[((size_t)t * n + j) * width + g];
          }
          if (LIBXS_PREDICT_FOCUSGROUPS == g) {
            if (0 == trial->round) trial->base[j] = sum;
          }
          else if (sum < err) {
            err = sum;
            pick = g;
          }
        }
      }
      trial->active[j] = 0;
      if (0 <= pick) {
        trial->cur[j] = (unsigned char)(trial->cur[j] | (1u << pick));
        if (err < trial->besterr[j]) {
          trial->besterr[j] = err;
          trial->best[j] = trial->cur[j];
        }
        for (g = 0; g < ng; ++g) {
          if (0 != (trial->cur[j] & (1u << g))) ++count;
        }
        if (err < trial->prev[j] && count + 1 < ng) {
          trial->active[j] = 1;
          result = 1;
        }
        trial->prev[j] = err;
      }
    }
  }
  if (NULL != trial) ++trial->round;
  return result;
}


/**
 * Settles each output and ends the trial. The best set is taken where it missed
 * fewer held-out entries than all inputs by more than twice the standard error
 * of that difference, bounded by the root of the two counts as if no entry were
 * missed by both. Within that bound the two are not told apart, and an output
 * given a set there was given another on the next sample of the same table.
 */
LIBXS_API_INLINE void internal_libxs_predict_focus_finish(libxs_predict_t* model)
{
  internal_libxs_predict_ftrial_t* const trial = model->sync_ftrial;
  const int n = model->noutputs;
  int j;
  for (j = 0; j < n && NULL != trial && NULL != model->focus_mask; ++j) {
    const double base = trial->base[j], best = trial->besterr[j];
    model->focus_mask[j] = (unsigned char)((0 != trial->best[j] && best < base
      && 2.0 * sqrt(base + best) < base - best) ? trial->best[j] : 0);
  }
  if (EXIT_SUCCESS != internal_libxs_predict_focus_apply(model)
    && NULL != model->focus_mask)
  {
    memset(model->focus_mask, 0, (size_t)n);
  }
  model->focus_done = 1;
  LIBXS_PREDICT_FREE(model->sync_partial, model->sync_partial_pool);
  model->sync_partial = NULL;
  free(trial);
  model->sync_ftrial = NULL;
}


/**
 * Sum the tasks' shares and settle each output. The scored count is recovered
 * here rather than carried through the partials: it is the same for every output
 * and for every task, being the membership of the clusters the trial accepted,
 * so counting it costs one pass over the clusters and saves a second reduction.
 */
LIBXS_API_INLINE void internal_libxs_predict_central_reduce(
  libxs_predict_t* model, const double* err, int ntasks)
{
  const int n = model->noutputs;
  int nscored = 0, c, j, t;
  if (NULL != model->clusters) {
    for (c = 0; c < model->nclusters; ++c) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      if (0 != internal_libxs_predict_loo_ok(cl)) nscored += cl->nentries;
    }
  }
  for (j = 0; j < n; ++j) {
    double err_avg = 0, err_med = 0;
    for (t = 0; t < ntasks; ++t) {
      err_avg += err[(size_t)t * 2 * n + j];
      err_med += err[(size_t)t * 2 * n + n + j];
    }
    model->central_out[j] = (0 < nscored && err_med < err_avg) ? 1 : 0;
    if (0 > model->central) {
      fprintf(stderr, "LIBXS PREDICT: output %i uses the %s"
        " (mean %.4f, median %.4f over %i entries)\n", j,
        (0 != model->central_out[j]) ? "median" : "mean",
        (0 < nscored) ? (err_avg / nscored) : 0.0,
        (0 < nscored) ? (err_med / nscored) : 0.0, nscored);
    }
  }
}


/**
 * The quantile calibration: every entry predicted with itself excluded, so what
 * scales the interval is the error the vote makes on data it did not see. What
 * it leaves overwrites the polynomial fit residual that refit wrote for the
 * interpolating outputs, the interval being a statement about the vote.
 *
 * It runs here and not in the per-cluster assembly because it has to read what
 * the assembly cannot yet know. The neighbour count kapply settles and the
 * aggregation the trial picks are both later, and calibrating against a
 * predictor the model does not use is what this did before it moved: k_eff for
 * k_out, which differ for an interpolating output among classifying ones, and
 * the mean for whichever of the two the trial chose.
 */
LIBXS_API_INLINE void internal_libxs_predict_rms_task(
  libxs_predict_t* model, int tid, int ntasks)
{
  const int n = model->noutputs;
  int rep_pool = 0, sse_pool = 0, c;
  int* rep = (int*)LIBXS_PREDICT_MALLOC((size_t)n * sizeof(int), rep_pool);
  double* sse = (double*)LIBXS_PREDICT_MALLOC(
    (size_t)n * sizeof(double), sse_pool);
  if (NULL != model->clusters && NULL != rep && NULL != sse) {
    for (c = tid; c < model->nclusters; c += ntasks) {
      internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      if (NULL != cl->out_rms && 0 != internal_libxs_predict_loo_ok(cl)) {
        const int nc = cl->nentries;
        int e, g, j;
        internal_libxs_predict_loo_groups(model, cl, n, rep);
        for (j = 0; j < n; ++j) sse[j] = 0;
        for (e = 0; e < nc; ++e) {
          for (g = 0; g < n; ++g) {
            if (rep[g] == g) {
              internal_libxs_predict_scan_t scan;
              internal_libxs_predict_loo_gather(model, cl, e, g, 0, &scan);
              for (j = g; j < n; ++j) {
                if (rep[j] == g) {
                  const double actual = cl->raw_outputs[(size_t)e * n + j];
                  double res;
                  if (j != g) internal_libxs_predict_loo_reread(model, cl, j, n, &scan);
                  res = internal_libxs_predict_loo_vote(cl, j, n,
                    internal_libxs_predict_central(model, j), &scan) - actual;
                  sse[j] += res * res;
                }
              }
            }
          }
        }
        for (j = 0; j < n; ++j) cl->out_rms[j] = sqrt(sse[j] / nc);
      }
    }
  }
  LIBXS_PREDICT_FREE(sse, sse_pool);
  LIBXS_PREDICT_FREE(rep, rep_pool);
}


/**
 * Allocate the per-output choice, which the trial fills and a reload reads. Kept
 * apart from the trial so the collective form allocates it once on the builder
 * while every task scores into the partials.
 */
LIBXS_API_INLINE int internal_libxs_predict_central_prep(libxs_predict_t* model)
{
  const int n = model->noutputs;
  if (NULL == model->central_out) {
    model->central_out = (int*)malloc((size_t)n * sizeof(int));
    if (NULL != model->central_out) {
      int i;
      for (i = 0; i < n; ++i) model->central_out[i] = 0;
    }
  }
  return (NULL != model->central_out) ? EXIT_SUCCESS : EXIT_FAILURE;
}


/**
 * Decide per output whether the vote reports the mean or the median, by
 * scoring both against the entries the model was built from. Each entry is
 * predicted with itself excluded (skip_local), so the comparison is not the
 * fit but the error the aggregation would have made on data it did not see.
 * Absolute error is the criterion because that is what the median optimizes;
 * a tie keeps the mean, which is the historical behavior.
 *
 * This is the one-task form, which a reload takes: there the model arrives whole
 * and there is no team to spread the trial over.
 */
LIBXS_API_INLINE void internal_libxs_predict_central_all(libxs_predict_t* model)
{
  if (EXIT_SUCCESS == internal_libxs_predict_central_prep(model)
    && NULL != model->clusters)
  {
    int err_pool = 0;
    double* err = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)2 * model->noutputs * sizeof(double), err_pool);
    if (NULL != err) {
      internal_libxs_predict_central_task(model, 0, 1, err);
      internal_libxs_predict_central_reduce(model, err, 1);
      LIBXS_PREDICT_FREE(err, err_pool);
    }
  }
}


/**
 * Build the support cache for every output. Called at build and load so that
 * scoring only reads it: a lazily-built cache would be a write to shared state
 * on the first call of every stream.
 */
LIBXS_API_INLINE int internal_libxs_predict_support_all(libxs_predict_t* model)
{
  int result = EXIT_SUCCESS;
  int j;
  for (j = 0; j < model->noutputs && EXIT_SUCCESS == result; ++j) {
    result = internal_libxs_predict_support(model, j);
  }
  if (EXIT_SUCCESS == result && NULL == model->escape_w) {
    const size_t nw = (size_t)model->noutputs * LIBXS_PREDICT_NESCAPE;
    model->escape_w = (double*)malloc(nw * sizeof(double));
    if (NULL != model->escape_w) {
      size_t i;
      for (i = 0; i < nw; ++i) {
        model->escape_w[i] = 1.0 / LIBXS_PREDICT_NESCAPE;
      }
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_maxsup(const libxs_predict_t* model)
{
  int j, maxsup = 0;
  if (NULL != model->sup_n) {
    for (j = 0; j < model->noutputs; ++j) {
      if (model->sup_n[j] > maxsup) maxsup = model->sup_n[j];
    }
  }
  return maxsup;
}


/**
 * Zero means the model cannot be scored, and must be reachable for that to be a
 * usable signal: the support build allocates per output and can fail for some
 * outputs while leaving the array itself non-NULL, and the size formula is
 * positive even when every support is empty. Reporting a plausible size for
 * such a model would let a caller allocate, score, and receive PNONE for every
 * output - a build failure indistinguishable from a model that simply has no
 * discrete outputs. So every output is required to carry a usable support, and
 * the weights must exist.
 */
LIBXS_API_INLINE size_t internal_libxs_predict_ctx_bytes(
  const libxs_predict_t* model)
{
  size_t result = 0;
  if (NULL != model && 0 != model->built && NULL != model->sup_n
    && NULL != model->sup_vals && NULL != model->sup_freq
    && NULL != model->sup_tot && NULL != model->escape_w)
  {
    const int maxsup = internal_libxs_predict_maxsup(model);
    int j, usable = (0 < maxsup) ? 1 : 0;
    for (j = 0; j < model->noutputs && 0 != usable; ++j) {
      if (0 >= model->sup_n[j] || NULL == model->sup_vals[j]
        || NULL == model->sup_freq[j] || 0 >= model->sup_tot[j])
      {
        usable = 0;
      }
    }
    if (0 != usable) {
      result = internal_libxs_predict_ctx_size(model->noutputs, maxsup);
    }
  }
  return result;
}


/**
 * Validate a caller-supplied context against the model in front of it. A
 * context that was not produced by libxs_predict_prob_create for this model and
 * build is rejected rather than adapted: its buffers may be smaller than this
 * model needs, so re-initializing in place would overrun them.
 */
LIBXS_API_INLINE int internal_libxs_predict_ctx_valid(
  const libxs_predict_t* model, const void* context)
{
  const internal_libxs_predict_ctx_t* ctx =
    (const internal_libxs_predict_ctx_t*)context;
  return (NULL != ctx && LIBXS_PREDICT_CTX_MAGIC == ctx->magic
    && ctx->model == (const void*)model
    && ctx->nbuild == model->nbuild
    && ctx->noutputs == model->noutputs) ? 1 : 0;
}


/**
 * A context that was supplied but does not belong to this model and build must
 * make the call fail, not quietly fall back to frozen scoring: the caller asked
 * for an adapting stream, and silently giving them a different estimator is the
 * kind of substitution that produces a plausible wrong number with no symptom.
 * Passing NULL deliberately is the only way to select frozen mode.
 */
LIBXS_API_INLINE internal_libxs_predict_ctx_t* internal_libxs_predict_ctx(
  const libxs_predict_t* model, void* context)
{
  return (0 != internal_libxs_predict_ctx_valid(model, context))
    ? (internal_libxs_predict_ctx_t*)context : NULL;
}


LIBXS_API_INLINE double* internal_libxs_predict_ctx_weights(
  internal_libxs_predict_ctx_t* ctx, int j)
{
  return (double*)((unsigned char*)ctx
    + sizeof(internal_libxs_predict_ctx_t))
    + (size_t)j * LIBXS_PREDICT_NESCAPE;
}


LIBXS_API_INLINE double* internal_libxs_predict_ctx_scratch(
  internal_libxs_predict_ctx_t* ctx)
{
  return (double*)((unsigned char*)ctx
    + sizeof(internal_libxs_predict_ctx_t))
    + (size_t)ctx->noutputs * LIBXS_PREDICT_NESCAPE;
}


/** Start of the per-call dispatch buffers, past the reporting arrays. */
LIBXS_API_INLINE void* internal_libxs_predict_ctx_disp(
  internal_libxs_predict_ctx_t* ctx)
{
  const size_t stride = (size_t)ctx->maxsup + 2;
  double* base = internal_libxs_predict_ctx_scratch(ctx);
  return (void*)((unsigned char*)(base + 3 * stride + 4 * ctx->noutputs)
    + INTERNAL_LIBXS_PREDICT_NBINT(3 * ctx->noutputs));
}


/** The evaluation buffer, past the dispatch buffers. */
LIBXS_API_INLINE double* internal_libxs_predict_ctx_eval(
  internal_libxs_predict_ctx_t* ctx)
{
  const size_t n = (size_t)ctx->noutputs;
  return (double*)((unsigned char*)internal_libxs_predict_ctx_disp(ctx)
    + n * sizeof(void*) + n * sizeof(double)
    + INTERNAL_LIBXS_PREDICT_NBINT(3 * n));
}


/**
 * Adaptive scoring takes every buffer from the context, so the path is
 * allocation-free. Frozen scoring has no context and allocates once from the
 * library pool rather than repeatedly from the system allocator; the block is
 * released with LIBXS_PREDICT_FREE(b->src, b->pool). EXIT_FAILURE if it was not.
 */
LIBXS_API_INLINE int internal_libxs_predict_pbuf(internal_libxs_predict_pbuf_t* b,
  internal_libxs_predict_ctx_t* ctx, int n, int stride)
{
  unsigned char* d;
  memset(b, 0, sizeof(*b));
  if (NULL != ctx) {
    d = (unsigned char*)internal_libxs_predict_ctx_disp(ctx);
    b->evalbuf = internal_libxs_predict_ctx_eval(ctx);
  }
  else {
    const size_t na = (size_t)n * sizeof(void*)
      + (size_t)n * sizeof(double)
      + (size_t)3 * stride * sizeof(double)
      + INTERNAL_LIBXS_PREDICT_NBINT(3 * n);
    d = (unsigned char*)LIBXS_PREDICT_MALLOC(
      na + INTERNAL_LIBXS_PREDICT_EVALBYTES(n), b->pool);
    if (NULL != d) b->evalbuf = (double*)(d + na);
  }
  if (NULL != d) {
    b->src = (const internal_libxs_predict_cluster_t**)d;
    d += (size_t)n * sizeof(void*);
    b->vals = (double*)d; d += (size_t)n * sizeof(double);
    if (NULL == ctx) {
      b->local = (double*)d; d += (size_t)3 * stride * sizeof(double);
    }
    b->smode = (int*)d; d += (size_t)n * sizeof(int);
    b->sout = (int*)d; d += (size_t)n * sizeof(int);
    b->snout = (int*)d;
  }
  return (NULL != d) ? EXIT_SUCCESS : EXIT_FAILURE;
}


LIBXS_API void* libxs_predict_prob_create(const libxs_predict_t* model)
{
  void* result = NULL;
  const size_t size = internal_libxs_predict_ctx_bytes(model);
  if (0 < size) {
    result = libxs_malloc(internal_libxs_default_pool, size,
      LIBXS_MALLOC_AUTO);
    if (NULL != result) {
      internal_libxs_predict_ctx_t* ctx =
        (internal_libxs_predict_ctx_t*)result;
      const size_t nw = (size_t)model->noutputs * LIBXS_PREDICT_NESCAPE;
      double* w = (double*)((unsigned char*)ctx
        + sizeof(internal_libxs_predict_ctx_t));
      size_t i;
      memset(result, 0, size);
      ctx->magic = LIBXS_PREDICT_CTX_MAGIC;
      ctx->model = (const void*)model;
      ctx->nbuild = model->nbuild;
      ctx->noutputs = model->noutputs;
      ctx->maxsup = internal_libxs_predict_maxsup(model);
      /* seed from the model's weights so a loaded, converged model does not
       * re-pay the adaptation transient on every fresh stream */
      for (i = 0; i < nw; ++i) {
        w[i] = (NULL != model->escape_w)
          ? model->escape_w[i] : (1.0 / LIBXS_PREDICT_NESCAPE);
      }
    }
  }
  return result;
}


LIBXS_API void libxs_predict_prob_destroy(void* context)
{
  if (NULL != context) {
    internal_libxs_predict_ctx_t* ctx =
      (internal_libxs_predict_ctx_t*)context;
    if (LIBXS_PREDICT_CTX_MAGIC == ctx->magic) {
      ctx->magic = 0;
      libxs_free(context);
    }
  }
}


LIBXS_API int libxs_predict_prob_commit(libxs_predict_t* model,
  const void* context)
{
  int result = EXIT_FAILURE;
  if (NULL != model && NULL != model->escape_w
    && 0 != internal_libxs_predict_ctx_valid(model, context))
  {
    /* the context is only READ here, so it stays const: casting it away would
     * discard exactly the guarantee this entry point wants to make */
    const internal_libxs_predict_ctx_t* ctx =
      (const internal_libxs_predict_ctx_t*)context;
    const double* base = (const double*)((const unsigned char*)ctx
      + sizeof(internal_libxs_predict_ctx_t));
    int j;
    result = EXIT_SUCCESS;
    for (j = 0; j < model->noutputs; ++j) {
      const double* w = base + (size_t)j * LIBXS_PREDICT_NESCAPE;
      double* dst = model->escape_w + (size_t)j * LIBXS_PREDICT_NESCAPE;
      int e;
      for (e = 0; e < LIBXS_PREDICT_NESCAPE; ++e) dst[e] = w[e];
    }
  }
  return result;
}


LIBXS_API void libxs_predict_prob(libxs_lock_t* lock,
  const libxs_predict_t* model, void* context, const double inputs[],
  const double candidate[], double prob[],
  libxs_predict_prob_info_t* info, int vocabulary, int nblend)
{
  LIBXS_ASSERT(NULL != model && 0 != model->built && NULL != inputs
    && NULL != candidate);
  /* info aliases the context, so reporting requires one */
  LIBXS_ASSERT(NULL == info || NULL != context);
  if (NULL != model->sup_n && NULL != model->sup_vals
    && (NULL == context
      || 0 != internal_libxs_predict_ctx_valid(model, context)))
  {
    const int n = model->noutputs;
    internal_libxs_predict_ctx_t* ctx =
      internal_libxs_predict_ctx(model, context);
    const int maxsup = internal_libxs_predict_maxsup(model);
    const int stride = maxsup + 2;
    double dflt[LIBXS_PREDICT_NESCAPE];
    internal_libxs_predict_pbuf_t b;
    const int bres = internal_libxs_predict_pbuf(&b, ctx, n, stride);
    const internal_libxs_predict_cluster_t** const src = b.src;
    int *const smode = b.smode, *const sout = b.sout, *const snout = b.snout;
    double *const vals = b.vals, *const local = b.local;
    double* const evalbuf = b.evalbuf;
    int nq_pool = 0;
    double* const nq = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)model->ncoord * sizeof(double), nq_pool);
    if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
    if (EXIT_SUCCESS == bres && NULL != nq) {
      double* base = (NULL != ctx)
        ? internal_libxs_predict_ctx_scratch(ctx) : local;
      double* p = base;
      double* scratch = p + stride;
      double* pr = (NULL != ctx) ? (base + 3 * stride) : NULL;
      double* lp = (NULL != pr) ? (pr + n) : NULL;
      double* zs = (NULL != lp) ? (lp + n) : NULL;
      double* nv = (NULL != zs) ? (zs + n) : NULL;
      int* kind = (NULL != nv) ? (int*)(nv + n) : NULL;
      int* att = (NULL != kind) ? (kind + n) : NULL;
      int* sup = (NULL != att) ? (att + n) : NULL;
      double total = 0, ent = 0, entsum = 0;
      int j, nent = 0;
      if (NULL == ctx) {
        int e;
        for (e = 0; e < LIBXS_PREDICT_NESCAPE; ++e) {
          dflt[e] = 1.0 / LIBXS_PREDICT_NESCAPE;
        }
      }
      internal_libxs_predict_eval_ex(NULL, model, inputs, vals, NULL,
        nblend, src, smode, sout, snout, NULL, evalbuf, nq);
      for (j = 0; j < n; ++j) {
        const int ns = model->sup_n[j];
        /* frozen mode reads the model's weights and never writes them */
        double* w = (NULL != ctx)
          ? internal_libxs_predict_ctx_weights(ctx, j)
          : ((NULL != model->escape_w)
            ? (model->escape_w + (size_t)j * LIBXS_PREDICT_NESCAPE) : dflt);
        double cand = candidate[j];
        double pj = 0, lpj = -DBL_MAX, zj = 0, nvj = 0;
        int kj = LIBXS_PREDICT_PNONE, aj = 0;
        if (NULL != model->transforms) {
          cand = internal_libxs_predict_fwd(model->transforms[j], cand);
        }
        if (LIBXS_PREDICT_SRC_CLASSIFY == smode[j] && NULL != src[j]
          && 0 < ns && NULL == ctx)
        {
          /**
           * Frozen point query: no weight moves, so the local evidence the dense
           * path leaves in scratch is not needed afterwards and the mass can be
           * had in closed form. Same number, O(KNN log ns) instead of
           * O(NESCAPE * ns) - which is what this entry point already documents.
           * Entropy is a property of the distribution and is not reported here.
           */
          if (EXIT_SUCCESS == internal_libxs_predict_point(model, w, src[j],
            nq, j, sout[j], snout[j], 0, vocabulary, cand, &pj, &nvj, &aj,
            NULL))
          {
            kj = LIBXS_PREDICT_PMASS;
            lpj = (pj > 0) ? (log(pj) / log(2.0)) : -DBL_MAX;
          }
        }
        else if (LIBXS_PREDICT_SRC_CLASSIFY == smode[j] && NULL != src[j]
          && 0 < ns)
        {
          if (EXIT_SUCCESS == internal_libxs_predict_dist(model, w, src[j],
            nq, j, sout[j], snout[j], 0, vocabulary, p, scratch, stride,
            &ent))
          {
            const int si = internal_libxs_predict_support_index(
              model->sup_vals[j], ns, cand);
            const int outside = ((vocabulary > ns) ? vocabulary : ns) - ns;
            const double* ev = scratch + stride;
            entsum += ent;
            ++nent;
            kj = LIBXS_PREDICT_PMASS;
            nvj = p[ns];
            if (0 <= si) {
              pj = p[si];
              aj = (0 != ev[si]) ? 1 : 0;
            }
            else if (0 < outside) pj = p[ns] / outside;
            lpj = (pj > 0) ? (log(pj) / log(2.0)) : -DBL_MAX;
            if (NULL != ctx) {
              internal_libxs_predict_dist_learn_at(model, w, j,
                (0 <= si) ? ev[si] : 0.0, si, vocabulary);
            }
          }
        }
        else if (LIBXS_PREDICT_SRC_INTERP == smode[j] && NULL != src[j]) {
          /**
           * A continuous target has no mass at a point. The bandwidth is
           * floored by the stored fit residual so the density cannot claim
           * more precision than the fit actually has.
           */
          const internal_libxs_predict_cluster_t* cl = src[j];
          const double rms = (NULL != cl->out_rms && cl->out_rms[j] > 0)
            ? cl->out_rms[j] : 0;
          const double sd = (NULL != cl->out_var && cl->out_var[j] > 0)
            ? sqrt(cl->out_var[j]) : 0;
          const double h = (rms > 0) ? rms : ((sd > 0) ? sd : 1.0);
          const double d = (cand - vals[j]) / h;
          const double norm = h * sqrt(2.0 * M_PI);
          kj = LIBXS_PREDICT_PDENSITY;
          zj = d;
          pj = exp(-0.5 * d * d) / norm;
          lpj = (-0.5 * d * d - log(norm)) / log(2.0);
          aj = 1;
        }
        if (NULL != prob) prob[j] = pj;
        if (NULL != pr) {
          pr[j] = pj; lp[j] = lpj; zs[j] = zj; nv[j] = nvj;
          kind[j] = kj; att[j] = aj; sup[j] = ns;
        }
        if (-DBL_MAX != lpj) total += lpj;
      }
      if (NULL != info) {
        info->prob = pr;
        info->logprob = lp;
        info->zscore = zs;
        info->kind = kind;
        info->attested = att;
        info->support = sup;
        info->novel = nv;
        info->total_logprob = total;
        info->noutputs = n;
        info->cluster = -1;
        /* mean over the outputs that carry a bank: a single output's value
         * would depend on which one happened to be scored last */
        info->entropy = (0 < nent) ? (entsum / nent) : 0.0;
      }
    }
    if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
    if (NULL != nq) LIBXS_PREDICT_FREE(nq, nq_pool);
    if (NULL == ctx) LIBXS_PREDICT_FREE((void*)b.src, b.pool);
  }
}


/**
 * A forest's class distribution over the output's support: the values the model
 * holds when it holds them (a forest beside clusters), else the forest's own
 * labels from the smallest class to the largest. Returns the support size.
 */
LIBXS_API_INLINE int internal_libxs_predict_rf_prob(const libxs_predict_t* model,
  int output, const double inputs[], double values[], double probs[], int capacity)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  const int loff = rf->label_offset[output];
  const int held = (NULL != model->sup_n && NULL != model->sup_vals
    && NULL != model->sup_vals[output]) ? 1 : 0;
  const int ns = (0 != held) ? model->sup_n[output]
    : LIBXS_CLMP(rf->nclass[output], 1, 128);
  if (ns <= capacity && NULL != values && NULL != probs) {
    double dist[128], total;
    int wide_pool = 0, k;
    double* const wide = (0 < rf->ncat) ? (double*)LIBXS_PREDICT_MALLOC(
      (size_t)(rf->nraw + rf->ncat) * sizeof(double), wide_pool) : NULL;
    LIBXS_ASSERT(NULL != wide || 0 == rf->ncat);
    if (NULL != wide) internal_libxs_predict_cat_expand(rf, inputs, wide);
    internal_libxs_predict_rf_dist(rf, output, (NULL != wide) ? wide : inputs, dist);
    LIBXS_PREDICT_FREE(wide, wide_pool);
    for (k = 0; k < ns; ++k) {
      values[k] = (0 != held) ? model->sup_vals[output][k] : (double)(k - loff);
      probs[k] = dist[(LIBXS_ROUNDX(int, values[k]) + loff) & 127];
    }
    total = libxs_sum2(probs, ns);
    for (k = 0; k < ns; ++k) {
      probs[k] = (0 < total) ? (probs[k] / total) : (1.0 / ns);
    }
  }
  return ns;
}


/**
 * Report the distribution for one output and, optionally, observe an outcome -
 * in that order, inside one call. Splitting these across two entry points made
 * the ordering a caller obligation with no failure symptom: observing first
 * yields a distribution shaped by weights that already saw the target, which is
 * better than the truth and looks entirely plausible. Here the guarantee is
 * structural: the masses are copied out before any weight moves.
 */
LIBXS_API int libxs_predict_prob_observe(libxs_lock_t* lock,
  const libxs_predict_t* model, void* context, const double inputs[],
  int output, const double* candidate,
  double values[], double probs[], int capacity, double* novel,
  libxs_predict_prob_info_t* info, int vocabulary, int nblend)
{
  int result = 0;
  LIBXS_ASSERT(NULL != model && 0 != model->built && NULL != inputs);
  /* info aliases the context, and observing requires somewhere to learn into */
  LIBXS_ASSERT(NULL == info || NULL != context);
  if (0 <= output && output < model->noutputs && NULL != model->rf
    && NULL != model->rf->regress && 0 == model->rf->regress[output])
  {
    /* a forest's trees vote, and there are no escape weights to learn from */
    if (NULL == context) {
      if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
      result = internal_libxs_predict_rf_prob(model, output, inputs,
        values, probs, capacity);
      if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
      if (NULL != novel) *novel = 0;
    }
  }
  else if (NULL != model->sup_n && NULL != model->sup_vals
    && 0 <= output && output < model->noutputs
    && (NULL == context
      || 0 != internal_libxs_predict_ctx_valid(model, context)))
  {
    const int n = model->noutputs;
    internal_libxs_predict_ctx_t* ctx =
      internal_libxs_predict_ctx(model, context);
    const int stride = internal_libxs_predict_maxsup(model) + 2;
    double dflt[LIBXS_PREDICT_NESCAPE];
    /* the values slot is carved too, although nothing is reported through it */
    internal_libxs_predict_pbuf_t b;
    const int bres = internal_libxs_predict_pbuf(&b, ctx, n, stride);
    const internal_libxs_predict_cluster_t** const src = b.src;
    int *const smode = b.smode, *const sout = b.sout, *const snout = b.snout;
    double *const local = b.local, *const evalbuf = b.evalbuf;
    int nq_pool = 0;
    double* const nq = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)model->ncoord * sizeof(double), nq_pool);
    if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
    if (EXIT_SUCCESS == bres && NULL != nq) {
      double* p = (NULL != ctx)
        ? internal_libxs_predict_ctx_scratch(ctx) : local;
      double* scratch = p + stride;
      double* w = (NULL != ctx)
        ? internal_libxs_predict_ctx_weights(ctx, output)
        : ((NULL != model->escape_w)
          ? (model->escape_w + (size_t)output * LIBXS_PREDICT_NESCAPE)
          : dflt);
      double ent = 0;
      if (NULL == ctx) {
        int e;
        for (e = 0; e < LIBXS_PREDICT_NESCAPE; ++e) {
          dflt[e] = 1.0 / LIBXS_PREDICT_NESCAPE;
        }
      }
      internal_libxs_predict_eval_ex(NULL, model, inputs, NULL, NULL,
        nblend, src, smode, sout, snout, NULL, evalbuf, nq);
      /**
       * Nothing to report but the outcome to learn from: the caller asked for no
       * values, no probs, no novel and no info, so the distribution is never
       * read and only the bank update needs anything. That update reads the
       * local evidence at ONE index, so the sparse form computes the same
       * weights in O(k log n) instead of O(NESCAPE * n). This is the warm-up
       * shape - converge the bank over a training split - which at a large
       * support was the dominant cost of getting an order-independent figure.
       */
      if (LIBXS_PREDICT_SRC_CLASSIFY == smode[output] && NULL != src[output]
        && NULL != ctx && NULL != candidate && NULL == values && NULL == probs
        && NULL == novel && NULL == info)
      {
        const int ns = model->sup_n[output];
        const double cand = (NULL != model->transforms)
          ? internal_libxs_predict_fwd(model->transforms[output], *candidate)
          : *candidate;
        double local_truth = 0;
        if (EXIT_SUCCESS == internal_libxs_predict_point(model, w, src[output],
          nq, output, sout[output], snout[output], 0, vocabulary, cand,
          NULL, NULL, NULL, &local_truth))
        {
          const int si = internal_libxs_predict_support_index(
            model->sup_vals[output], ns, cand);
          result = ns;
          internal_libxs_predict_dist_learn_at(model, w, output, local_truth,
            si, vocabulary);
        }
      }
      else if (LIBXS_PREDICT_SRC_CLASSIFY == smode[output] && NULL != src[output]
        && EXIT_SUCCESS == internal_libxs_predict_dist(model, w, src[output],
          nq, output, sout[output], snout[output], 0, vocabulary, p,
          scratch, stride, &ent))
      {
        const int ns = model->sup_n[output];
        const int outside = ((vocabulary > ns) ? vocabulary : ns) - ns;
        const double* ev = scratch + stride;
        double cand = 0;
        int si = -1;
        result = ns;
        if (NULL != candidate) {
          cand = (NULL != model->transforms)
            ? internal_libxs_predict_fwd(model->transforms[output], *candidate)
            : *candidate;
          si = internal_libxs_predict_support_index(
            model->sup_vals[output], ns, cand);
        }
        /* everything reported is taken before the bank is touched */
        if (ns <= capacity && NULL != values && NULL != probs) {
          memcpy(values, model->sup_vals[output],
            (size_t)ns * sizeof(double));
          memcpy(probs, p, (size_t)ns * sizeof(double));
        }
        if (NULL != novel) *novel = p[ns];
        LIBXS_ASSERT(1.0 == libxs_sum2(p, ns + 1));
        if (NULL != info) {
          double* pr = internal_libxs_predict_ctx_scratch(ctx) + 3 * stride;
          double* lp = pr + n;
          double* zs = lp + n;
          double* nv = zs + n;
          int* kind = (int*)(nv + n);
          int* att = kind + n;
          int* sup = att + n;
          int j;
          for (j = 0; j < n; ++j) {
            pr[j] = 0; lp[j] = -DBL_MAX; zs[j] = 0; nv[j] = 0;
            kind[j] = LIBXS_PREDICT_PNONE; att[j] = 0;
            sup[j] = model->sup_n[j];
          }
          nv[output] = p[ns];
          kind[output] = LIBXS_PREDICT_PMASS;
          if (NULL != candidate) {
            if (0 <= si) {
              pr[output] = p[si];
              att[output] = (0 != ev[si]) ? 1 : 0;
            }
            else if (0 < outside) pr[output] = p[ns] / outside;
            lp[output] = (pr[output] > 0)
              ? (log(pr[output]) / log(2.0)) : -DBL_MAX;
          }
          info->prob = pr;
          info->logprob = lp;
          info->zscore = zs;
          info->kind = kind;
          info->attested = att;
          info->support = sup;
          info->novel = nv;
          info->total_logprob = lp[output];
          info->noutputs = n;
          info->cluster = -1;
          info->entropy = ent;
        }
        /* only now may the weights move */
        if (NULL != candidate && NULL != ctx) {
          internal_libxs_predict_dist_learn_at(model, w, output,
            (0 <= si) ? ev[si] : 0.0, si, vocabulary);
        }
      }
    }
    if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
    if (NULL != nq) LIBXS_PREDICT_FREE(nq, nq_pool);
    if (NULL == ctx) LIBXS_PREDICT_FREE((void*)b.src, b.pool);
  }
  return result;
}


LIBXS_API int libxs_predict_prob_support(const libxs_predict_t* model,
  int output, double values[], int capacity)
{
  int result = 0;
  if (NULL != model && 0 != model->built && 0 <= output
    && output < model->noutputs && NULL != model->sup_n
    && NULL != model->sup_vals && NULL != model->sup_vals[output])
  {
    result = model->sup_n[output];
    if (NULL != values && result <= capacity) {
      memcpy(values, model->sup_vals[output],
        (size_t)result * sizeof(double));
    }
  }
  return result;
}


LIBXS_API void libxs_predict_query(
  const libxs_predict_t* model, libxs_predict_query_t* info)
{
  LIBXS_ASSERT(NULL != model && 0 != model->built && NULL != info);
  info->ninputs = model->ninputs;
  info->noutputs = model->noutputs;
  info->version = model->version;
  info->neighbors = 0;
  if (NULL != model->k_sel) {
    int ks;
    info->neighbors = model->k_sel[0];
    for (ks = 1; ks < model->noutputs; ++ks) {
      if (model->k_sel[ks] < info->neighbors) info->neighbors = model->k_sel[ks];
    }
  }
  { const double raw = (double)model->nentries * (model->ninputs + model->noutputs);
    double compressed = 0;
    int c;
    for (c = 0; c < model->nclusters; ++c) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      compressed += model->ncoord;
      /**
       * Per-output polynomials exist only where the model kind has them: an
       * hkNN model predicts from neighbours, so its clusters carry no order
       * array at all (nor does its serialized form store one). Clusters left
       * empty by the builder are likewise not populated. Counting only the
       * centroid for those keeps the ratio meaningful instead of dereferencing
       * a NULL that a polynomial model would always have provided.
       */
      if (NULL != cl->order) {
        int j;
        for (j = 0; j < model->noutputs; ++j) {
          compressed += cl->order[j] + 1;
        }
      }
    }
    info->compression = (compressed > 0) ? (raw / compressed) : 0;
  }
  info->order = model->order;
  info->nclusters = model->nclusters;
  info->nentries = model->nentries;
  /* a count with nothing behind it is what a rebuild refuses, see the field */
  info->corpus = (0 >= model->nentries || NULL != model->entries) ? 1 : 0;
  info->iterations = model->iterations;
  info->diff_order = model->diff_order;
  info->window = (model->nseries > 0) ? model->window : 0;
  info->nbank = (0 < model->nbank) ? model->nbank : 1;
  info->series_level = (model->nseries > 0) ? model->ts_level_eff : 0;
  info->series_pyramid = (model->nseries > 0) ? model->ts_pyramid_eff : 0;
  info->decompose = model->decompose;
  info->coordinate = (NULL != model->input_score) ? LIBXS_PREDICT_SCORE
    : ((NULL != model->input_knot) ? LIBXS_PREDICT_RANK : 0);
  info->ncoord = model->ncoord;
  info->reach = model->reach_eff;
  info->nfocus = 0;
  if (NULL != model->focus_mask && NULL != model->focus_fac) {
    int fj;
    for (fj = 0; fj < model->noutputs; ++fj) {
      if (0 != model->focus_mask[fj]) ++info->nfocus;
    }
  }
  { double sqsum = 0;
    int c;
    info->nscan = 0;
    for (c = 0; c < model->nclusters; ++c) {
      const double n = (double)model->clusters[c].nentries;
      if (info->nscan < model->clusters[c].nentries) {
        info->nscan = model->clusters[c].nentries;
      }
      sqsum += n * n;
    }
    info->escan = (0 < model->nentries)
      ? (sqsum / (double)model->nentries) : 0.0;
  }
}


LIBXS_API void libxs_predict_get(const libxs_predict_t* model, int index,
  double inputs[], double outputs[])
{
  LIBXS_ASSERT(NULL != model && 0 <= index && index < model->nentries);
  if (NULL != model->entries) {
    if (NULL != inputs) {
      memcpy(inputs, model->entries[index].inputs, (size_t)model->ninputs * sizeof(double));
    }
    if (NULL != outputs) {
      memcpy(outputs, model->entries[index].outputs, (size_t)model->noutputs * sizeof(double));
    }
  }
  else {
    /**
     * The index is the position the entry was pushed at, and the partition
     * does not preserve that order: sorted_idx carries it, so the entry is
     * looked up through it rather than by counting cluster sizes. Counting
     * returned whichever entry sat at that position in cluster order, which is
     * a different entry on any model whose clusters reordered the corpus.
     * Where sorted_idx is absent the position cannot be recovered at all, and
     * cluster order is the only thing left to answer with.
     */
    int c, offset = 0, found = 0;
    for (c = 0; c < model->nclusters && 0 == found; ++c) {
      const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
      int local = -1;
      if (NULL != cl->sorted_idx) {
        int k;
        for (k = 0; k < cl->nentries; ++k) {
          if (cl->sorted_idx[k] == index) { local = k; break; }
        }
      }
      else if (index < offset + cl->nentries) {
        local = index - offset;
      }
      if (0 <= local) {
        found = 1;
        if (NULL != inputs) {
          const double* pt = cl->kd_pts + (size_t)local * model->ncoord;
          internal_libxs_predict_denormalize(model, pt, inputs);
          if (NULL != model->decompose_mat) {
            int tmp_pool = 0;
            double* tmp = (double*)LIBXS_PREDICT_MALLOC(
              (size_t)model->ninputs * sizeof(double), tmp_pool);
            if (NULL != tmp) {
              memcpy(tmp, inputs, (size_t)model->ninputs * sizeof(double));
              internal_libxs_predict_decompose_inverse(model, tmp, inputs);
              LIBXS_PREDICT_FREE(tmp, tmp_pool);
            }
          }
        }
        if (NULL != outputs) {
          memcpy(outputs, cl->raw_outputs + (size_t)local * model->noutputs,
            (size_t)model->noutputs * sizeof(double));
        }
      }
      offset += cl->nentries;
    }
  }
}


LIBXS_API double libxs_predict_get_weight(const libxs_predict_t* model,
  int index)
{
  double result = 0;
  if (NULL != model && 0 <= index && index < model->nentries) {
    result = 1.0;
    if (NULL != model->entries) result = model->entries[index].weight;
    else { /* a loaded model: the entry found as libxs_predict_get finds it */
      int c, offset = 0, found = 0;
      for (c = 0; c < model->nclusters && 0 == found; ++c) {
        const internal_libxs_predict_cluster_t* cl = &model->clusters[c];
        int local = -1, k;
        if (NULL != cl->sorted_idx) {
          for (k = 0; k < cl->nentries && 0 > local; ++k) {
            if (cl->sorted_idx[k] == index) local = k;
          }
        }
        else if (index < offset + cl->nentries) local = index - offset;
        if (0 <= local) {
          found = 1;
          if (NULL != cl->eweight) result = cl->eweight[local];
        }
        offset += cl->nentries;
      }
    }
  }
  return result;
}


LIBXS_API int libxs_predict_neighbors(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], int output,
  int indexes[], double weights[], int size)
{
  int result = 0;
  if (NULL != model && 0 != model->built && NULL != model->clusters
    && NULL != inputs && NULL != indexes && 0 < size
    && 0 <= output && output < model->noutputs)
  {
    internal_libxs_predict_pbuf_t b;
    const int bres = internal_libxs_predict_pbuf(&b, NULL, model->noutputs, 0);
    int nq_pool = 0;
    double* const nq = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)model->ncoord * sizeof(double), nq_pool);
    if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
    if (EXIT_SUCCESS == bres && NULL != nq) {
      const internal_libxs_predict_cluster_t* cl;
      /* the evaluation decides which cluster answers the output, and how */
      internal_libxs_predict_eval_ex(NULL, model, inputs, b.vals, NULL, -1,
        b.src, b.smode, b.sout, b.snout, NULL, b.evalbuf, nq);
      cl = b.src[output];
      if (NULL != cl && NULL != cl->raw_outputs && NULL != cl->kd_pts
        && (LIBXS_PREDICT_SRC_CLASSIFY == b.smode[output]
          || LIBXS_PREDICT_SRC_INTERP == b.smode[output]))
      {
        const int extrapolate = (0 != (model->eval_mode & LIBXS_PREDICT_TEMPORAL)) ? 1 : 0;
        double values[LIBXS_PREDICT_KNN], dists[LIBXS_PREDICT_KNN];
        double iw[LIBXS_PREDICT_KNN], w[LIBXS_PREDICT_KNN], best = 0;
        int idx[LIBXS_PREDICT_KNN], cls[LIBXS_PREDICT_KNN], pos[LIBXS_PREDICT_KNN];
        int nfound = 0, exact = 0, settled = 0, match = -1, c = -1, i;
        internal_libxs_predict_view_t focus;
        for (i = 0; i < model->nclusters && 0 > c; ++i) {
          if (cl == &model->clusters[i]) c = i;
        }
        internal_libxs_predict_gather(model, model->reach_eff, c, cl, model->ncoord,
          nq, b.sout[output], b.snout[output], extrapolate, -1, NULL, NULL, -1,
          values, dists, &nfound, &exact, &settled, &best,
          (0 <= c) ? internal_libxs_predict_oview(model, output, NULL, &focus) : NULL,
          model->has_missing, NULL, iw, idx, cls, &match, 0, NULL);
        if (0 != exact) { /* the entries at distance zero, or the one the scan settled on */
          int m = 0;
          for (i = 0; i < nfound; ++i) {
            if (dists[i] <= 0.0) {
              idx[m] = idx[i];
              cls[m] = cls[i];
              iw[m] = iw[i];
              dists[m] = 1.0;
              ++m;
            }
          }
          if (0 == m && 0 <= match) {
            idx[0] = match;
            cls[0] = -1;
            iw[0] = dists[0] = 1.0;
            m = 1;
          }
          nfound = m;
        }
        for (i = 0; i < nfound; ++i) {
          const int o = (0 <= cls[i]) ? cls[i] : c;
          const internal_libxs_predict_cluster_t* const from =
            (0 <= o) ? &model->clusters[o] : cl;
          const double wi = iw[i] * ((dists[i] > 0.0) ? (1.0 / dists[i]) : 1e30);
          int at = -1, k;
          if (NULL != from->sorted_idx) at = from->sorted_idx[idx[i]];
          else if (0 <= o) { /* clusters in the order of the entries */
            at = idx[i];
            for (k = 0; k < o; ++k) at += model->clusters[k].nentries;
          }
          if (0 <= at) {
            k = result++;
            while (0 < k && w[k - 1] < wi) {
              w[k] = w[k - 1];
              pos[k] = pos[k - 1];
              --k;
            }
            w[k] = wi;
            pos[k] = at;
          }
        }
        result = LIBXS_MIN(result, size);
        for (i = 0; i < result; ++i) {
          indexes[i] = pos[i];
          if (NULL != weights) weights[i] = w[i];
        }
      }
    }
    if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
    if (NULL != nq) LIBXS_PREDICT_FREE(nq, nq_pool);
    LIBXS_PREDICT_FREE((void*)b.src, b.pool);
  }
  return result;
}


#include "libxs_predict_serial.h"


#include "libxs_predict_csv.h"
