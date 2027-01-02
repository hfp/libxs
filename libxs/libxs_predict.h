/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXS_PREDICT_H
#define LIBXS_PREDICT_H

#include "libxs_math.h"
#include "libxs_sync.h"
#include "libxs_str.h"

/**
 * Sentinel: pass as window to libxs_predict_set_series to request
 * fingerprint-guided auto-detection at build time.
 */
#define LIBXS_PREDICT_AUTO_WINDOW 0
/** libxs_predict_set_reach: no cluster beyond the routed one (see there). */
#define LIBXS_PREDICT_REACH_NONE (-2147483647 - 1)
/** libxs_predict_set_focus: every output reads every input (see there). */
#define LIBXS_PREDICT_FOCUS_NONE (-1)


/** Prediction mode flags (ORable). */
typedef enum libxs_predict_mode_t {
  LIBXS_PREDICT_AUTO        = 0,
  LIBXS_PREDICT_INTERPOLATE = 1,
  LIBXS_PREDICT_CLASSIFY    = 2,
  LIBXS_PREDICT_TEMPORAL    = 4
} libxs_predict_mode_t;

/** Output transform applied during push/eval. */
typedef enum libxs_predict_transform_t {
  LIBXS_PREDICT_IDENTITY = 0,
  LIBXS_PREDICT_LOG      = 1,
  LIBXS_PREDICT_SQRT     = 2
} libxs_predict_transform_t;

/** Input decomposition / feature selection mode. */
typedef enum libxs_predict_decompose_t {
  /**
   * Sentinel: choose the mode at build by trial, see
   * libxs_predict_set_decompose.
   */
  LIBXS_PREDICT_AUTO_DECOMPOSE = -1,
  LIBXS_PREDICT_RAW     = 0,
  LIBXS_PREDICT_SPREAD  = 1,
  LIBXS_PREDICT_PCA     = 2,
  LIBXS_PREDICT_SETDIFF = 3,
  LIBXS_PREDICT_FISHER  = 4,
  LIBXS_PREDICT_RF      = 5,
  LIBXS_PREDICT_HKNN    = 6
} libxs_predict_decompose_t;

/**
 * Error by which the build's trials decide, see libxs_predict_set_loss. The
 * first two kinds score continuous outputs, the others class outputs.
 */
typedef enum libxs_predict_loss_t {
  LIBXS_PREDICT_LOSS_AUTO     = 0,
  LIBXS_PREDICT_LOSS_ABSOLUTE = 1,
  LIBXS_PREDICT_LOSS_SQUARED  = 2,
  LIBXS_PREDICT_LOSS_MISS     = 3,
  LIBXS_PREDICT_LOSS_BRIER    = 4,
  LIBXS_PREDICT_LOSS_LOGLOSS  = 5
} libxs_predict_loss_t;

/** Per-input coordinate the neighbour distance is taken in. */
typedef enum libxs_predict_coord_t {
  /** Sentinel: choose at build by trial, see libxs_predict_set_coordinate. */
  LIBXS_PREDICT_AUTO_COORD = 0,
  LIBXS_PREDICT_RANK       = 1,
  LIBXS_PREDICT_SCORE      = 2
} libxs_predict_coord_t;

/** Opaque prediction model type. */
LIBXS_EXTERN_C typedef struct libxs_predict_t libxs_predict_t;

/** Per-output confidence information returned by predict. */
LIBXS_EXTERN_C typedef struct libxs_predict_info_t {
  /** Predicted output values (noutputs elements). */
  const double* values;
  /** Per-output error bound from truncation (noutputs elements). */
  const double* error;
  /**
   * Per-output confidence (noutputs elements, 0..1).
   *
   * A RANKING rather than a probability. It orders the queries a model is surer
   * about ahead of those it is not, which is what taking the most confident
   * fraction of a workload needs, and its scale is its own. For a forest it is
   * the average Laplace-smoothed support of leaves voting for the final hybrid
   * class, with the hard vote share as a fallback for older models. Reading it
   * as "nine in ten of these are right" is what it does not support: a gate of
   * 0.9 keeps a share of the queries that has nothing to do with 0.9, and
   * returns a rate it never promised.
   *
   * A forest cross-fits a calibration curve at build from rows omitted by the
   * trees scoring them. No row is removed from forest training. The native
   * confidence remains here so a caller can rank without losing resolution;
   * libxs_predict_probability applies the curve and reports whether the result
   * is a probability. libxs_predict_recalibrate_prob can replace the automatic
   * curve with one fitted on deployment-representative rows. The mapping is
   * monotone, so neither form changes the ranking.
   */
  const double* confidence;
  /** Per-output variance among k nearest neighbors (noutputs elements). */
  const double* variance;
  /** Per-output lower prediction interval (noutputs elements, NULL if disabled). */
  const double* lower;
  /** Per-output upper prediction interval (noutputs elements, NULL if disabled). */
  const double* upper;
  /** Per-output mode used: non-zero if polynomial interpolation was applied. */
  const int* interpolated;
  /** Number of outputs. */
  int noutputs;
  /** Cluster index assigned to the query (-1 if blended). */
  int cluster;
  /** Distance to assigned cluster centroid relative to cluster radius (0..inf). */
  double distance;
} libxs_predict_info_t;

/** Model statistics returned by libxs_predict_query. */
LIBXS_EXTERN_C typedef struct libxs_predict_query_t {
  /** Compression ratio (raw size / model size). */
  double compression;
  /**
   * The model's shape, as it was created or loaded. A caller that evaluates into
   * its own buffer needs this to size it: a model carrying one output more than
   * the caller assumed writes past the end of an array sized from the
   * assumption, which is not a wrong number but a corrupted stack.
   */
  int ninputs;
  int noutputs;
  /**
   * Serialization version this model came from, or the current version for one
   * built in this process rather than loaded. It says which fields a saved model
   * could carry, not how many outputs it has - those are independent, and a
   * caller wanting the shape reads noutputs above.
   */
  int version;
  /**
   * The smallest resolved neighbour count over the outputs, or zero where none
   * was resolved. It bounds what a prediction interval can express: with k
   * neighbours carrying about 1/k of the weight each, a quantile tighter than
   * 1/k cannot move either edge, so the interval is the neighbour range whatever
   * was asked for. A caller reading coverage against a nominal level needs this
   * to know whether the level was representable.
   */
  int neighbors;
  /** Polynomial order used (after auto-optimization if order <= 0). */
  int order;
  /** Number of clusters. */
  int nclusters;
  /** Total number of pushed entries. */
  int nentries;
  /**
   * Whether the entries behind nentries are actually there to be rebuilt from.
   *
   * A loaded model carries the count from its file but recovers the entries
   * themselves from the stored partition, and a mode that dropped coordinates
   * cannot be recovered from: Fisher, setdiff and PCA zero the weight of an
   * input, the partition stores the weighted value, and the original is not in
   * the file. Reconstructing it as garbage would answer plausibly and wrongly,
   * so the model abstains and this reports zero.
   *
   * Zero therefore says that rebuilding under another method will be declined -
   * which is the question a caller holding a stored model has, and which it
   * could otherwise only answer by attempting the build and reading a failure.
   * A model that was just built has its corpus and reports one.
   */
  int corpus;
  /** Orders scored by the order search at build (0 unless build had order <= 0). */
  int iterations;
  /** Auto-detected differencing order (0 if DIFF not enabled or not needed). */
  int diff_order;
  /**
   * Effective sliding-window size used at build (0 if series mode off).
   * Equals the caller-provided window when set_series was called with a
   * positive value; equals the auto-selected window when the sentinel
   * LIBXS_PREDICT_AUTO_WINDOW (0) was passed. Read this to size the raw
   * window buffer supplied to libxs_predict_eval.
   */
  int window;
  /** Window views actually built (see set_series_bank; 1 when disabled). */
  int nbank;
  /**
   * Entries in the LARGEST cluster, which is the number of candidates a
   * neighbour query scans in the worst case: local evidence is gathered by
   * walking a cluster, so scoring cost grows with this and not with nentries.
   *
   * Read it to know what a query costs before paying for it. A model built with
   * one cluster puts every entry here, so scoring is linear in the corpus - easy
   * to miss until a run that was affordable at one scale is not at the next, and
   * the reason this is reported rather than left to be discovered.
   */
  int nscan;
  /**
   * Candidates an AVERAGE query scans: sum over clusters of n_c^2 divided by the
   * entry count, because a query falls in cluster c with probability n_c/N and
   * then walks n_c entries.
   *
   * Read together with nscan this separates two different problems that cost the
   * same at the worst case. Near nentries/nclusters, the partition is even and
   * only an index can reduce the scan. Near nscan, a few large clusters absorb
   * most queries and rebalancing the partition is the cheaper fix.
   */
  double escan;
  /**
   * Decomposition mode in force (see set_decompose). Equals the caller's
   * choice, or the mode selected by trial when the model asked for
   * LIBXS_PREDICT_AUTO_DECOMPOSE.
   */
  int decompose;
  /**
   * Coordinate in force (see set_coordinate): LIBXS_PREDICT_RANK or
   * LIBXS_PREDICT_SCORE, or zero where the inputs are only scaled to their
   * extent, which is the case for a series and for a named forest.
   */
  int coordinate;
  /**
   * Coordinates a stored point has, which is what one distance costs: ninputs
   * under a rank, and under a score as many as the inputs carry about the
   * classes, which may be more or fewer.
   */
  int ncoord;
  /**
   * Further clusters a flat vote gathers from (see set_reach): the reach in
   * effect, which a trial at build may have chosen; 0 for none.
   */
  int reach;
  /** Outputs voting through a focus (see set_focus); 0 where every input is read. */
  int nfocus;
  /** Values a series window's level is the mean of (see set_series_level); 0 for none. */
  int series_level;
  /** Non-zero where a series window is read as a pyramid (see set_series_pyramid). */
  int series_pyramid;
} libxs_predict_query_t;

/** Kind of quantity libxs_predict_prob reports for an output. */
typedef enum libxs_predict_pkind_t {
  /** No result (blended or RF output, or model not scoreable). */
  LIBXS_PREDICT_PNONE = 0,
  /** Discrete output: the value is a probability mass. */
  LIBXS_PREDICT_PMASS = 1,
  /** Continuous output: the value is a probability density. */
  LIBXS_PREDICT_PDENSITY = 2
} libxs_predict_pkind_t;

/** Per-output result of libxs_predict_prob. */
LIBXS_EXTERN_C typedef struct libxs_predict_prob_info_t {
  /** P(y|x) per output: mass or density according to kind. */
  const double* prob;
  /** Base-2 log of prob. Primary output: an improbable candidate underflows
   *  prob to zero while its log stays representable. */
  const double* logprob;
  /** Density mode: (y - yhat)/h. Mass mode: 0. */
  const double* zscore;
  /** libxs_predict_pkind_t per output. */
  const int* kind;
  /** Non-zero if the candidate was attested in the local neighborhood. */
  const int* attested;
  /** Distinct attested values in the local support (mass mode). */
  const int* support;
  /** Mass reserved for values outside the local support (mass mode). */
  const double* novel;
  /**
   * Sum of logprob over outputs. This assumes the outputs are conditionally
   * independent given x; it is not a calibrated joint likelihood.
   */
  double total_logprob;
  /** Number of outputs. */
  int noutputs;
  /** Cluster serving the query (-1 if blended). */
  int cluster;
  /** Escape-weight entropy in bits (0 == committed, log2(nexperts) == prior).
   *  Read this to tell whether the escape estimate is still settling. */
  double entropy;
} libxs_predict_prob_info_t;

/**
 * Options for libxs_predict_load_csv_opts. A zero-initialized struct requests
 * the same load as libxs_predict_load_csv with every argument NULL or zero.
 */
LIBXS_EXTERN_C typedef struct libxs_predict_csv_t {
  /** As libxs_predict_load_csv: delimiters, column specs, header capture. */
  const char* delims;
  const char* inputs;
  const char* outputs;
  char* header;
  int header_size;
  char* delim_out;
  /** Stop after this many entries were pushed (0: read to end of file). */
  int nrows;
  /**
   * Push every stride-th admissible row (0 or 1: every row). A prefix of a file
   * is not a sample of it, so a subset for a scaling study or a held-back split
   * is strided rather than truncated; with offset this splits one file into
   * disjoint parts each spanning the whole of it. Unparsable and comment rows
   * are not admissible and do not advance the count, so neither a header nor a
   * damaged row shifts which rows a given (stride, offset) selects.
   */
  int stride;
  /** Admissible rows to skip before the first one taken (0: none). */
  int offset;
  /**
   * Non-zero: a row whose inputs and outputs equal those of an earlier row is
   * not admissible. Values compare as numbers (-0 equals 0) and an absent input
   * equals an absent one; rows that share the inputs but not the outputs are all
   * kept. A repeat is judged against every earlier admissible row, not only the
   * ones taken, so the parts a (stride, offset) split loads share no row.
   * 1: a repeat is dropped. 2: a repeat adds one to the weight of the entry it
   * repeats (libxs_predict_push_weighted), so the part holding the first
   * occurrence holds every copy; a series model drops it as with 1.
   */
  int unique;
} libxs_predict_csv_t;


/**
 * Create a prediction model for the given input/output dimensionality.
 * ninputs:  number of input parameters (M) per entry.
 * noutputs: number of output parameters (N) per entry.
 * Returns NULL on failure (invalid arguments or allocation failure).
 */
LIBXS_API libxs_predict_t* libxs_predict_create(int ninputs, int noutputs);

/** Destroy prediction model (NULL is accepted). */
LIBXS_API void libxs_predict_destroy(libxs_predict_t* model);

/** Return pointer to the model's internal lock (for use as lock argument). */
LIBXS_API libxs_lock_t* libxs_predict_lock(libxs_predict_t* model);

/**
 * Set prediction mode (ORable flags from libxs_predict_mode_t).
 * LIBXS_PREDICT_AUTO (0): fingerprint decides per output (default).
 * LIBXS_PREDICT_INTERPOLATE: force polynomial for all outputs.
 * LIBXS_PREDICT_CLASSIFY: force kNN vote for all outputs.
 * LIBXS_PREDICT_TEMPORAL: timeseries mode - recency weighting,
 *   continuous output (no snap), and horizon smoothing. A query reads
 *   the nearest windows of the whole series, not of its cluster only
 *   (LIBXS_PREDICT_GLOBAL=0 restores the latter); the 5-day variance
 *   of a stock came out 13% lower in squared error.
 */
LIBXS_API void libxs_predict_set_mode(libxs_predict_t* model, int mode);

/**
 * Set per-dimension input weights for distance computation.
 * weights: ninputs values (NULL resets to uniform weighting).
 * Larger weight = dimension contributes more to distance.
 * Must be called before libxs_predict_build.
 */
LIBXS_API void libxs_predict_set_weights(libxs_predict_t* model,
  const double weights[]);

/**
 * Set per-output transform applied transparently during push/eval.
 * output: output index (0-based), or -1 to set all outputs.
 * transform: LIBXS_PREDICT_IDENTITY (default), _LOG, or _SQRT.
 * Push applies the forward transform, eval applies the inverse.
 */
LIBXS_API void libxs_predict_set_transform(libxs_predict_t* model,
  int output, int transform);

/**
 * Set the number of forward-inverse-forward refinement iterations.
 * 0 (default): off. <0: iterate only below the 0.9 confidence threshold.
 * >0: always perform this many per eval. Refinement finds the canonical
 * historical pattern matching the prediction and re-predicts from it.
 *
 * Off by default because it has not been measured to help and has been measured
 * to hurt: the inverse it goes through scans every entry, so eval cost grows
 * with the corpus rather than with the cluster, and with only classify-mode
 * outputs every entry matching the predicted label scores equally, so the
 * pattern recovered is the first in insertion order rather than the nearest.
 * A model that asked for libxs_predict_set_consistency still makes the trip.
 */
LIBXS_API void libxs_predict_set_refine(libxs_predict_t* model,
  int iterations);

/**
 * Set multi-cluster smoothing for evaluation.
 * amount=0 (default): no smoothing, only nearest cluster.
 * amount<0 (e.g., -1): auto-derive from fingerprint at build time.
 *   Outputs classified as smooth by the fingerprint get blended;
 *   categorical outputs remain unblended. The effective amount is
 *   proportional to the fraction of smooth outputs.
 * amount>0: manual blending radius (fraction of nearest-cluster
 *   distance). Only smooth-mode outputs are blended; categorical
 *   outputs are not affected.
 */
LIBXS_API void libxs_predict_set_smooth(libxs_predict_t* model,
  double amount);

/**
 * Set round-trip consistency penalty (0..1).
 * When >0 and the refinement round-trip distance exceeds the cluster
 * diameter, confidence is scaled toward the floor (libxs_predict_set_floor):
 *   conf = floor + (conf - floor) / (1 + amount * rt_dist/dmax)
 * 0 (default): inconsistency only skips refinement.
 * 1: full penalty (halves confidence at rt_dist == dmax).
 */
LIBXS_API void libxs_predict_set_consistency(libxs_predict_t* model,
  double amount);

/**
 * Set quantile level for prediction intervals (0..0.5, default 0).
 * When >0, info->lower and info->upper are filled with the q-th and
 * (1-q)-th weighted quantiles of the k nearest neighbors, scaled by
 * 1/confidence so sparse regions widen naturally.
 * 0 (default): intervals not computed.
 */
LIBXS_API void libxs_predict_set_quantile(libxs_predict_t* model,
  double quantile);

/**
 * Select the central tendency the kNN vote reports for a many-valued output:
 * the weighted mean, or the unweighted median of the same neighbors.
 * The median minimizes absolute error where the neighborhood is skewed, which
 * a heavy-tailed target (earthquake magnitude, discharge) generally is.
 *
 * mode == 1: median, whether or not the vote extrapolates.
 * mode == 2: mean, the historical behavior, never the median.
 * mode == 0 (default) or negative: automatic. Both aggregations are scored at
 *   build time on a held-back tail of the pushed entries and the better one is
 *   kept, per output, so a model whose outputs differ in skew does not have to
 *   settle for one choice. Negative additionally prints the decision.
 */
LIBXS_API void libxs_predict_set_central(libxs_predict_t* model, int mode);

/**
 * Select the error by which the build decides what it tries on held-back data:
 * the mean or median of the neighbors (libxs_predict_set_central), the reach,
 * the neighbor counts, the decomposition, the window and its shape, and the
 * blend with the last value (libxs_predict_set_series). A kind applies to the
 * outputs it can score, and a call sets that family alone; AUTO resets both.
 *
 * Continuous outputs:
 * LIBXS_PREDICT_LOSS_SQUARED: squared error, for a forecast scored by it: on
 *   ETTh1 the normalized MSE goes from 0.0853 to 0.0814 (and the MAE from
 *   0.2213 to 0.2177), while on the monthly sunspot series, scored by absolute
 *   error, it costs up to 0.6 at the near steps.
 * LIBXS_PREDICT_LOSS_ABSOLUTE or AUTO (default): absolute error.
 *
 * Class outputs, as the decomposition trial scores them; the neighbor-count
 * trial scores them by misses whatever is set:
 * LIBXS_PREDICT_LOSS_MISS: misses of the reported class.
 * LIBXS_PREDICT_LOSS_BRIER: Brier score of the class distribution.
 * LIBXS_PREDICT_LOSS_LOGLOSS: log-loss of the class distribution, a held-out
 *   class given less than half a fitted row's worth counted at that much.
 * AUTO (default): Brier with two classes, log-loss with more. A score that
 *   reads only the probability given to what happened is local; with more
 *   than two outcomes log-loss is the only proper one (Bernardo 1979), while
 *   with two every proper score is, and Brier's bounded tail is the steadier
 *   on the hundred-odd rows a small table holds back. A two-class output
 *   judged by the area under the ROC curve is best chosen by Brier as well:
 *   ranked on so few rows, the area picks candidates by chance.
 * LIBXS_PREDICT_LOSS overrides the setting at build. Must be called before
 * build; the setting is not saved, a loaded model forecasts as it was built.
 */
LIBXS_API void libxs_predict_set_loss(libxs_predict_t* model, int loss);

/**
 * Declare every output a quantity (quantity != 0): averaged and never voted,
 * scored by its error rather than by misses in the build's trials, answered by
 * a regression forest, and not weighted by classes (LIBXS_PREDICT_FISHER and
 * LIBXS_PREDICT_SETDIFF are not tried). By default (zero) an output whose
 * values are all integers, at most 64 of them, is read as a choice among them,
 * which is right for a tuned parameter and wrong for a score or a count: a
 * wine's quality (3 to 9) went from an RMSE of 0.675 to 0.612 declared, and a
 * delivery time in whole minutes from 9.64 to 7.91 with a forest. Must be
 * called before build; the setting is not saved, a loaded model answers as it
 * was built.
 */
LIBXS_API void libxs_predict_set_quantity(libxs_predict_t* model, int quantity);

/**
 * Declare timeseries structure: nseries co-observed series, each with
 * the given window size. noutputs is the forecast horizon. When window
 * is positive, ninputs must equal nseries * window + nderiv + naux (see
 * set_series_deriv and set_series_aux); with neither, ninputs == nseries
 * * window. When window is LIBXS_PREDICT_AUTO_WINDOW (0), the framework
 * selects the window at build time via a fingerprint-plateau search
 * bounded above by the ninputs provided at create; the effective window
 * is reported via query.window and must be used by the caller to size
 * the raw window at eval.
 *
 * A negative window selects the window by trial instead: candidates are built
 * as the caller's model and scored on held-back timesteps, minimizing mean
 * absolute error over the whole horizon rather than the next step alone. The
 * magnitude, when at least 4, is offered as one more candidate.
 *
 * Expect roughly an order of magnitude more build time (0.9 s to 6.3 s on the
 * monthly sunspot series), and read the selected window from query.window as
 * usual. Worth requesting where the window is a strong lever - a series whose
 * structure spans a good part of it, forecast a few steps ahead. Not worth it
 * on a large corpus with a long horizon: on ETTh1 at 96 steps the best window
 * beats the default one by 0.7% and costs minutes to find.
 * LIBXS_PREDICT_WINDOW_FOLDS overrides the number of held-back splits (3).
 * When set, push(lock, model, values, NULL) accumulates one timestep
 * (nseries + naux values: the series first, then the auxiliary features);
 * build constructs sliding windows internally. Must be called before push.
 * At eval time the caller supplies the raw window followed by the naux
 * auxiliary values (nseries * window + naux values); the framework applies
 * the target transform to the windowed lags, appends the derivatives, and
 * carries the auxiliary features through unchanged.
 *
 * A series forecast is drawn toward the last value as far as held-back data
 * says it should be: the build scores the forecast and its blends with the last
 * value (weights 0, 1/4, ..., 1) on the held-back splits of the window trial
 * and keeps the weight of least error over the horizon, so a model that cannot
 * beat the forecast of no change gives that one. A weight is taken only where
 * it lowers that error by at least 1%. The weight applies to eval's
 * outputs; info describes the model's own forecast. Not with a series
 * differenced more than once. libxs_predict_set_series_persist or
 * LIBXS_PREDICT_PERSIST=0 leaves forecasts as the model gives them.
 *
 * Lines share in the forecast the same way: a linear forecast from the window
 * (of every series), which carries on a trend or a cycle that no stored window
 * matches. The build fits it to what precedes each of these splits, and the
 * share (0, 1/4, ..., 1) of least error is taken where it lowers the error by
 * at least 1%, or by 5% beside an ensemble, which is better than the single
 * model that is scored. A model that is to answer with the mean
 * (libxs_predict_set_central) has both decided by the squared error. There are
 * no lines if a value is absent, if the window holds more than 1024 values, or
 * if the series is short. libxs_predict_set_series_lines or
 * LIBXS_PREDICT_LINES=0 turns them off.
 */
LIBXS_API void libxs_predict_set_series(libxs_predict_t* model,
  int nseries, int window);

/**
 * Whether the build may draw a series forecast toward the last value (see
 * libxs_predict_set_series): enable == 0 leaves forecasts as the model gives
 * them, any other value (default) lets the held-back data decide. Worth turning
 * off where the last value is no forecast of the target, as the last squared
 * return is none of a variance. LIBXS_PREDICT_PERSIST=0 turns it off as well.
 * Must be called before build.
 */
LIBXS_API void libxs_predict_set_series_persist(libxs_predict_t* model,
  int enable);

/**
 * Whether lines may share in a series forecast (see libxs_predict_set_series):
 * enable == 0 for none, any other value (default) lets the held-back data
 * decide. Must be called before build.
 */
LIBXS_API void libxs_predict_set_series_lines(libxs_predict_t* model,
  int enable);

/**
 * Append nderiv terminal first-differences of the (transformed) target
 * window as additional inputs. The k-th derivative is
 * lag[w-1-k] - lag[w-2-k] in transformed space, emphasizing recent
 * slope. Default 0. Must be called before push.
 */
LIBXS_API void libxs_predict_set_series_deriv(libxs_predict_t* model,
  int nderiv);

/**
 * Declare naux exogenous per-timestep features carried alongside the
 * series. They are not windowed and not transformed: each training
 * window uses the naux values of its first forecast step, the step right
 * after the window, and a query supplies them for the same step. push
 * accepts nseries + naux values per timestep. Useful for calendar or
 * other covariates known ahead (e.g. day-of-year). Default 0. Must be
 * called before push.
 */
LIBXS_API void libxs_predict_set_series_aux(libxs_predict_t* model,
  int naux);

/**
 * Read every window relative to its level, the mean of its last nlevel
 * values (1: the last value), and store the futures relative to the target's
 * level. A forecast gets the level of the query's window back, so neighbours
 * are matched by the shape of their window and not by where it sits: on a
 * series whose level drifts, the level of a neighbour's own period is the
 * wrong one to forecast with. Under an output transform the level is taken
 * through it, so a logarithm makes the futures ratios to the level.
 *
 * nlevel > 0 applies it, a negative value reads the values as they are, and 0
 * (default) lets the build decide by trial together with the pyramid (see
 * libxs_predict_set_series_pyramid): for a single series, each combination
 * sizes its window as the build would and is scored by the window sizer's
 * held-back error, the last value serving as the level; the least wins. It
 * costs up to four runs of the sizer. Several series keep the values as they
 * are unless told otherwise. Not applied to a differenced series (see
 * libxs_predict_set_diff). LIBXS_PREDICT_LEVEL overrides the setting at build.
 * Must be called before push; libxs_predict_query_t::series_level reports the
 * count in effect, which is saved with the model.
 */
LIBXS_API void libxs_predict_set_series_level(libxs_predict_t* model,
  int nlevel);

/**
 * Read a window as a pyramid: its four most recent values as they are, and
 * the older ones as means over blocks of 4, 8, 16, ... values going back, as
 * far as whole blocks fit. A window of 132 values then costs nine coordinates
 * instead of 132, so a long history can be matched without the distance being
 * taken over many near-equal lags.
 *
 * enable > 0 applies it, a negative value reads every value of the window, and
 * 0 (default) lets the build decide by trial (see
 * libxs_predict_set_series_level). A pyramid reads the window at several
 * lengths already, so a model that takes one builds no window views (see
 * libxs_predict_set_series_bank): a view of half its coordinates drops the
 * long blocks, and measured on a monthly series that gave the gain up. Not
 * applied where several series are rotated (LIBXS_PREDICT_SPREAD,
 * LIBXS_PREDICT_PCA). LIBXS_PREDICT_PYRAMID overrides the setting at build.
 * Must be called before push; libxs_predict_query_t::series_pyramid reports
 * whether it is in effect, which is saved with the model.
 */
LIBXS_API void libxs_predict_set_series_pyramid(libxs_predict_t* model,
  int enable);

/**
 * Average the forecast over nbank views of the window, each seeing a
 * different amount of history: the first view uses the whole window, and
 * each subsequent one halves the lags of the one before it, keeping the
 * most recent. Short and long views fail on different queries, so
 * averaging them removes error neither removes alone - measured on the
 * monthly sunspot series, two views lower the six-month-ahead error 21.8
 * to 20.2 and the one-month-ahead error 17.5 to 16.9.
 *
 * The views share one corpus, one partition and one neighbor index: they
 * differ only in which lags the distance reads, so a second view costs a
 * weight vector rather than a second model. That the partition can be
 * shared is measured, not assumed - independently partitioned views
 * scored within 0.5% of shared ones - because the gain comes from the
 * views seeing different amounts of history and not from their
 * disagreeing about which entries are neighbors.
 *
 * nbank: number of views (1 or less disables, default 1). A view whose
 *   window would fall below two lags is not created, so the effective
 *   count is reported by query.nbank.
 *
 * Requires series mode. Must be called before build. Note that a view
 * zeroes the weight of the lags it does not read, which makes the stored
 * entries unrecoverable on load exactly as feature selection does: such a
 * model still predicts, but libxs_predict_inverse abstains.
 */
LIBXS_API void libxs_predict_set_series_bank(libxs_predict_t* model,
  int nbank);

/**
 * Forecast with the median of several models instead of one, each built with
 * its own window and level. Which window and which level suit a series is
 * decided on a held-back part of it, and that choice is noisy enough to cost
 * more than the difference between good and bad settings; the median of a
 * spread of them does not depend on picking the right one.
 *
 * nwindow windows are taken (1 or less disables, default 1, at most 16): the window cap
 * (see libxs_predict_set_series), then halving down to an eighth of it. Where
 * the target repeats with a period, confirmed by its autocorrelation peaking
 * again at twice the lag, the windows are whole periods and every window is
 * built with a level of one value and with a level of one period; otherwise
 * with a level of one value and without a level. Several series, a
 * differenced one, or a level set explicitly keep the level as requested and
 * vary the window only.
 *
 * The model itself is the member with the longest window, so the window a
 * query holds (libxs_predict_query_t::window) covers every member, and each of
 * the others reads its most recent values. libxs_predict_eval returns the
 * median over the members; info and every other query describe the model
 * itself. Each member is a build of its own, without the window search, and
 * takes what the model's trials chose rather than trying it again: the
 * decomposition, the reach, the neighbour counts and the mean or median. A
 * member's forest grows 8 trees unless libxs_predict_set_forest asked for a
 * count, the median over the members standing in for the rest, so the members
 * cost a fraction of the model's own build. The model's decomposition is
 * chosen at the window a model without members would hold, rather than at its
 * own, the longest.
 *
 * Five windows lowered the forecast error of the four single series the samples
 * forecast by 2 to 11%, and raised it by 3% on two series forecast together. Off
 * by default, since every member adds to the build and to the model.
 *
 * Requires series mode. Must be called before build; LIBXS_PREDICT_ENSEMBLE
 * overrides it at build. The members are saved with the model.
 */
LIBXS_API void libxs_predict_set_series_ensemble(libxs_predict_t* model,
  int nwindow);

/**
 * Set which series index to predict (0-based, default: 0).
 * Only relevant when nseries > 1.
 */
LIBXS_API void libxs_predict_set_target(libxs_predict_t* model, int target);

/**
 * Set input decomposition / feature selection / prediction mode.
 * LIBXS_PREDICT_RAW (default): standard kNN, no input transform.
 * LIBXS_PREDICT_SPREAD: sum/diff modes (for anti-correlated pairs).
 * LIBXS_PREDICT_PCA: principal component rotation + dim. reduction.
 * LIBXS_PREDICT_SETDIFF: auto feature selection via setdiff scores.
 * LIBXS_PREDICT_FISHER: auto feature selection via Fisher criterion.
 * LIBXS_PREDICT_RF: Random Forest classification or regression (per-output),
 *   joined by boosted trees, lines, and a smoother unless libxs_predict_set_forest
 *   names its size.
 * LIBXS_PREDICT_HKNN: hierarchical kNN over a Fisher/Gini-guided
 *   kd-tree partition refined by Lloyd iterations.
 *
 * LIBXS_PREDICT_AUTO_DECOMPOSE selects among the applicable modes at build,
 * by building each on part of the corpus and scoring it on a part held back:
 * a discrete output by the Brier score of the mode's class distribution, so a
 * mode that ranks a rare class well wins even where every mode names the
 * common one, and a quantity by its error.
 * The right mode moves with the corpus - a forest wins by 39 to 51% on the
 * crystal corpus and loses to hierarchical kNN on earthquakes - so a fixed
 * default costs about 22% on average against the mode a caller should have
 * picked, and there is no signal short of building that says which it is.
 *
 * Scoring costs one build per candidate (per fold on a timeseries), so this is
 * requested rather than the default. Modes that cannot apply are skipped:
 * SPREAD needs at least two series, and PCA and HKNN cannot take absent inputs.
 * Where the lines (libxs_predict_set_series_lines) forecast a series alone, RAW is
 * taken, as the mode has no part in the answer.
 * A series forecast of more than 12 steps is judged by 12 of them, spread evenly,
 * as a forest grows its trees per step; the model built then forecasts every step.
 * A window requested as LIBXS_PREDICT_AUTO_WINDOW is resolved first, under the
 * default mode, and the trial then runs at that window; searching both jointly
 * costs the product of the two and was not worth it.
 *
 * Read the resolved mode from libxs_predict_query_t::decompose.
 *
 * Naming a mode also fixes it: the build then keeps only what that mode reads,
 * and a model saved from it cannot be evaluated by another mode. Under
 * LIBXS_PREDICT_AUTO_DECOMPOSE the build keeps everything and a saved model
 * remains open to any of them.
 *
 * Today this is visible on LIBXS_PREDICT_RF alone, which answers from its trees
 * and reads no partition: naming it drops the partition and the per-cluster
 * storage, which is roughly a quarter of the build and most of the resident
 * memory at a large corpus. Such a model reports no partition through
 * libxs_predict_query, has no support for libxs_predict_prob to score against,
 * and gives libxs_predict_set_floor and libxs_predict_set_quantile no nearest
 * cluster to read. libxs_predict_inverse still answers from such a model while
 * it is in memory, the corpus being there; a model saved and loaded again has
 * none, because a loaded corpus is reconstructed from the per-cluster storage
 * this model does not carry, and it abstains as any corpus-less model does.
 *
 * Whether named or chosen, a forest's answer is not shrunk toward the nearest
 * cluster's mean, which a high-variance neighbour answer is: the trees'
 * disagreement is not a cluster's spread, and applying the shrink to a forest
 * chosen by trial cost GFLOPS 26 to 76% of its error on GPU tuning tables.
 */
LIBXS_API void libxs_predict_set_decompose(libxs_predict_t* model,
  int decompose);

/**
 * Set the number of neighbours the vote reads (default 0: derive it).
 *
 * k > 0 pins the count, k = 0 keeps the derived one, and k < 0 selects it at
 * build by trial, per output, on entries held back from a probe build.
 *
 * The derived count is max(5, cluster/3) capped at 32, which is too large on
 * every corpus measured: k=1 takes the crystal corpus from 0.3596 to 0.2838 and
 * the tuned-parameter corpus from 0.3062 to 0.2826. The gain is not an artifact
 * of duplicate rows, which that first corpus has in abundance - a query with an
 * exact match is answered before the vote runs, and splitting the held-out rows
 * by distance to their nearest stored neighbour puts the whole gain on the half
 * that has no close match.
 *
 * There is no formula to switch to. The right count depends on the intrinsic
 * dimension and not on the cluster size: holding the cluster at 56 entries and
 * varying only the dimension of the subspace the data lies on, the best count
 * runs 18, 5, 1 at dimensions 1, 2, 3. It is not a function of dimension alone
 * either - it returns to 8 by dimension 10, where the label is noisy enough per
 * neighbour that averaging pays again - so the classical n^(4/(4+d)) scaling
 * predicts none of it. Hence the trial.
 *
 * The trial is cheap in the way the mode trial is not: k changes nothing about
 * the model, only how many neighbours vote, so one probe build serves every
 * candidate and the rest is evaluation. Choosing per output pays here (about
 * 60% of the available headroom on a 16-output corpus) where choosing the mode
 * per output does not, because the candidates form an ordered grid and a noisy
 * pick still lands near the optimum.
 *
 * For a discrete output the trial takes the largest count the entries do not
 * tell apart from the one with the least misses, judged by the entries the two
 * answer differently, and no longer the least misses themselves: counts that
 * hardly differ made that a pick of noise. The figures above predate the reach
 * and the focus (libxs_predict_set_reach, libxs_predict_set_focus); with both,
 * eight tuned-parameter tables were 60.3% exact on held-out shapes at the
 * derived count, 61.0% at 32 pinned, 60.2% at the least misses and 60.9% by
 * this rule, while crystal systems kept two neighbours (81.8%).
 *
 * The resolved counts are part of the saved model, so a loaded model votes the
 * way the built one did.
 */
LIBXS_API void libxs_predict_set_neighbors(libxs_predict_t* model, int k);

/**
 * Let the vote of a flat cluster also gather from further clusters. The k
 * nearest of all scanned entries vote, so a query near a cluster's edge reads
 * the neighbours beyond it instead of the cluster's farther members.
 *
 * Clusters are scanned by the least distance any of their members can have, and
 * the scan stops once no cluster left can hold an entry nearer than the k-th
 * kept, or after the given number of clusters. Uncapped, the vote reads the
 * corpus's k nearest; inputs that may be absent void the bound, and the scan
 * then runs to the cap.
 *
 * nclusters > 0 applies the reach. nclusters < 0 lets the build decide by trial
 * whether to apply |nclusters|: every stored entry is held out and answered with
 * and without it, and it is applied when the outputs the vote answers err less
 * on average with it. 0 (default) is that trial at a reach of 4, and
 * LIBXS_PREDICT_REACH_NONE gathers from the routed cluster alone.
 * LIBXS_PREDICT_REACH overrides the setting at build ("none" for the latter).
 *
 * Measured at a reach of 4 with the derived neighbour count: crystal 76.8 to
 * 79.0% accurate (one cluster for the whole corpus reaches 78.7%), scanning 3.8
 * further clusters per query; a GPU-tuning table's held-out shapes 63.0 to 63.4%
 * exact with gated precision 69.3 to 70.4% at the same coverage, scanning 2.8.
 * The trial chose the reach on both. On a checkerboard the confidence ranks
 * better at every coverage, while the error over a dense grid of queries falls
 * on the axis-aligned board and rises on the turned one; the trial, which reads
 * the stored cells, chose the reach there too. Uncapped, the scan reached the
 * same answers while visiting up to 20 times the clusters.
 *
 * An output voting through a focus (libxs_predict_set_focus) is not held to the
 * cap: with a reach in effect, its queries read the corpus's k nearest from a
 * search tree over the inputs of its focus. The clusters partition all inputs,
 * so their bound rules none of them out for a distance that reads a few, and
 * the capped scan missed the nearest: crystal 80.3% accurate at a reach of 4
 * against 81.8% with every cluster scanned, which the tree answers in less
 * time than the four clusters took. Neighbours at equal distance are kept by a
 * fixed order of the stored entries. The build's leave-one-out stages, and a
 * model whose inputs may be absent, keep the capped scan.
 *
 * The build's leave-one-out stages gather the same way, so the setting belongs
 * before the build. The reach in effect is saved and a loaded model gathers with
 * it; a model saved without one gathers from its routed cluster. A timeseries
 * model, compression, the probability readers and the forest read their own
 * cluster or trees as before, and hKNN, whose per-output clusters answer, runs
 * no trial.
 */
LIBXS_API void libxs_predict_set_reach(libxs_predict_t* model, int nclusters);

/**
 * Let a discrete output vote through the inputs it depends on (its focus)
 * rather than through all of them. An input outside the focus keeps a small
 * share of its distance, so it orders neighbours the focus cannot tell apart
 * and decides nothing else.
 *
 * A tuned block size may follow one dimension of a shape and no other. Its
 * nearest shapes by all dimensions then mostly differ in the one that matters,
 * and the vote is split among their values; read through that dimension alone
 * the neighbours are the shapes sharing it.
 *
 * 0 (default) lets the build decide per output by trial: members of the
 * clusters are held out and answered through sets of inputs grown one group at
 * a time, and a set is taken where it misses clearly fewer of them than all
 * inputs do; otherwise the output keeps all inputs. Up to eight inputs are a
 * group each; more are grouped by the correlation of their ranks, so that an
 * input and its near copies are read or left together. LIBXS_PREDICT_FOCUS_NONE
 * holds no trial. LIBXS_PREDICT_FOCUS overrides the setting at build ("none"
 * for the latter).
 *
 * It applies to the outputs a flat cluster votes on and the corpus shows to be
 * discrete: not to a series, a rotated input space (LIBXS_PREDICT_PCA,
 * LIBXS_PREDICT_SPREAD), a forest, or the per-output clusters of
 * LIBXS_PREDICT_HKNN with several outputs. The trial holds out a bounded number
 * of entries, so its cost does not grow with the corpus beyond that.
 *
 * Measured on held-out shapes of two GPU-tuning tables, the parameters a flat
 * model matches rose from 59.3 to 64.6% and from 42.4 to 47.3% on average: the
 * trial gave two of them a focus on every fold and left the others alone. A
 * seven-class label of 37 inputs went from 76.0 to 80.3% in rank coordinates
 * and from 79.1 to 81.2% in score coordinates, where the trial about tripled
 * the build.
 *
 * The focus in effect is saved and a loaded model votes through it. Setting it
 * on a built or loaded model drops the focus at once; a trial needs a build.
 * libxs_predict_query_t::nfocus counts the outputs that have one.
 */
LIBXS_API void libxs_predict_set_focus(libxs_predict_t* model, int focus);

/**
 * Set the coordinate each input contributes to the neighbour distance
 * (default LIBXS_PREDICT_AUTO_COORD).
 *
 * LIBXS_PREDICT_RANK places an input by its rank among the stored entries.
 * LIBXS_PREDICT_SCORE places it by what its value says about the output:
 * the rank is cut into equal-population bins, and a bin is placed by the
 * leading correspondence-analysis coordinates of its class shares, so inputs
 * that separate the classes span long axes and inputs that do not collapse.
 * A rank between two bin centres takes the line between their places.
 * An input spans up to three coordinates, the fewest that carry 90% of what
 * rises above chance, and none where nothing does; libxs_predict_query_t::ncoord
 * reports the total, which is what a distance costs.
 *
 * A score needs one discrete output and does not apply to a series; it is
 * used by LIBXS_PREDICT_RAW and LIBXS_PREDICT_HKNN and ignored by the other
 * modes. LIBXS_PREDICT_FISHER keeps the rank: its weights measure what a
 * score already carries, and weighing a score by them lost accuracy. Where a
 * score cannot apply the rank is used, whatever was requested.
 *
 * It pays with many inputs and costs with few. On 37 composition features
 * with seven classes plain kNN gained 3.6 and 3.1 points of accuracy at 8k and
 * 48k entries, at 72 and 82 coordinates; on 28 physics features
 * with two classes, one coordinate each, 5 points at 80k entries, where it
 * also raised the share of queries answered at confidence 0.9 from 1% to 10%.
 * Subsets of the same features showed the other side: 4 to 8 inputs lost up
 * to 5 points. The boundary moves with which inputs carry the label rather
 * than with their count alone, hence the trial: LIBXS_PREDICT_AUTO_COORD
 * scores both coordinates on entries held back from a probe build, alongside
 * the mode trial when the mode is chosen too, and only from 8 inputs on. The
 * trial roughly doubles the build; a query costs the same either way.
 *
 * The score is part of the saved model. Reconstructing the corpus of a loaded
 * model needs every coordinate to be invertible, which a score is not, so such
 * a model reports no corpus (see libxs_predict_query_t::corpus). Read the
 * coordinate in force from libxs_predict_query_t::coordinate.
 */
LIBXS_API void libxs_predict_set_coordinate(libxs_predict_t* model,
  int coordinate);

/**
 * Floor that every confidence rescaling at eval pulls toward (0..1, default 0
 * = no rescaling).
 *
 * Three rescalings read it: the cluster-coverage discount, the round-trip
 * consistency penalty (see libxs_predict_set_consistency) and the outlier
 * penalty on a prediction far from its cluster's output distribution. Each
 * replaces conf with floor + s * (conf - floor) for its own s in (0,1], so the
 * floor is the value a heavily discounted confidence approaches.
 *
 * This was previously the same number as the compression threshold passed to
 * libxs_predict_build, which meant asking for compression also moved a runtime
 * knob - and the runtime effect was the larger of the two. Confidence drives how
 * many clusters a query blends, so on a categorical output the old coupling was
 * worth 3.9 points of accuracy against 1.5 for the compression itself, with the
 * same entries dropped either way. They are separate because they are separate
 * decisions.
 *
 * Raising the floor keeps confidence high and so keeps queries out of the
 * blending path; leaving it at 0 disables the rescalings entirely.
 */
LIBXS_API void libxs_predict_set_floor(libxs_predict_t* model, double floor);

/**
 * Accept absent input values, written as NaN, instead of requiring every
 * coordinate to be present.
 *
 * enable != 0: libxs_predict_load_csv admits a row whose *input* field is empty
 *   or unparseable, storing it as absent, rather than skipping the row (an
 *   absent output still skips it, because there is nothing to learn from).
 * enable == 0 (default): such rows are skipped, exactly as before.
 *
 * The flag governs that admission only. Whether absences are *handled* is
 * decided by the values themselves: push has always copied what it was given,
 * so a NaN pushed directly is honoured whether or not this was called, and the
 * build detects it. Calling this on a model fed by push is therefore harmless
 * and redundant, and its absence is not a way to opt out of the handling below.
 *
 * Where a coordinate is absent on either side, the distance omits it and scales
 * the remainder by the number of coordinates it did read, so entries carrying
 * different absences stay comparable. Two entries sharing no present coordinate
 * are reported maximally distant rather than identical, which is what a plain
 * sum over the present terms would have made them.
 *
 * A consequence worth knowing before relying on it: an entry with an absent
 * coordinate is weaker evidence than a complete one, because that scaling makes
 * agreement on one of two coordinates count for less than agreement on two of
 * two. A complete query therefore need not be answered by an entry that agrees
 * exactly on every coordinate it does have - a fully comparable neighbour
 * agreeing slightly less well can outrank it. Absences cost accuracy where they
 * are common; they do not merely cost nothing.
 *
 * Interpolation abstains for a query with an absent coordinate, and an entry
 * with one does not enter a polynomial fit: a least-squares normal equation has
 * no way to omit a term, so admitting one would silently poison the fit for
 * every other entry in the cluster rather than only for that one.
 *
 * A forest (LIBXS_PREDICT_RF) learns at every split which side an absent input
 * takes: the absent rows are scored on both sides, and a split can also cut
 * them off from all present values. The direction is serialized with the node,
 * so a round trip answers the same; such a model needs a reader of format 3.
 * Absence then counts as evidence in itself, which a median would hide.
 *
 * libxs_predict_build FAILS on absences under LIBXS_PREDICT_HKNN rather than
 * guessing: its partition reads one coordinate per node and has no direction
 * to record. Use LIBXS_PREDICT_RAW or RF, or supply complete inputs.
 *
 * Must be called before push. The flag governs ingestion only: a loaded model
 * derives what it needs from the values themselves.
 */
LIBXS_API void libxs_predict_set_missing(libxs_predict_t* model, int enable);

/**
 * Whether an input is a category: its values are names (codes of a product, a
 * region, a person) and their order says nothing. Non-zero says it is, zero says
 * it is not, and negative (default) lets the build find out. A negative input
 * applies the request to every input.
 *
 * The forest (LIBXS_PREDICT_RF) reads a category's levels beside its values: one
 * input per level for up to a dozen of them, otherwise how many rows hold the
 * row's level. By signal, an input of whole numbers is taken for a category with
 * many levels where the rows per level jump from one level to the next, and with
 * few levels where a straight line over them does not explain the outputs. The
 * other modes read the values as they are, and inputs are passed as before.
 *
 * What the build settled on is saved with the model (format 3).
 */
LIBXS_API void libxs_predict_set_category(libxs_predict_t* model,
  int input, int enable);

/**
 * Size of the forest LIBXS_PREDICT_RF grows, and how deep its trees may go.
 *
 * ntrees > 0: that many trees per output, and no boosted trees, lines, or smoother.
 * ntrees == 0 (default): 64 trees per output, joined by boosted trees. Each of
 *   these is small and grown on what the trees before it leave wrong, until rows
 *   held back stop improving. The same rows weigh the boosted trees against the
 *   forest, which may leave the forest alone, and tell how deep these trees go and
 *   whether they are better off with sums and differences of two inputs. Last,
 *   they tell what share of the answer a linear model gets (logistic for a class),
 *   and then a smoother (kernel ridge regression), which keeps up to 4096 rows.
 *   A model takes longer to build and is larger with these; name the number of trees
 *   to bound either.
 * max_depth > 0: that depth for every output.
 * max_depth == 0 (default): twice the base-2 logarithm of the entry count, as
 *   before.
 * max_depth < 0: scored per output at build time. Candidate depths are tried on
 *   a held-back tail of the pushed entries and the one that misclassifies least
 *   is kept, per output.
 *
 * Scoring is opt-in rather than the default because it was measured not to pay.
 * On the shipped kernel-tuning corpus it moved exact match over the sixteen
 * outputs from 62.5% to 63.0% and made the absolute error of the three widest
 * outputs worse; on the 60k-entry crystal corpus it reproduced the derived depth
 * exactly while costing 2.6x the build time. Request it where you suspect the
 * derived depth is wrong for your data - it is a function of corpus size alone,
 * so it asks for depth 20 on 1339 entries whether they carry three features or
 * three hundred - and expect to verify rather than assume it helped.
 *
 * Must be called before build. Neither value is serialized - the stored nodes
 * already encode the depth they were grown to - so this changes what a build
 * produces and not what a file can carry.
 */
LIBXS_API void libxs_predict_set_forest(libxs_predict_t* model,
  int ntrees, int max_depth);

/**
 * Enable auto-differencing for non-stationary timeseries.
 * order > 0: explicit differencing order (1 removes linear trend,
 *            2 removes quadratic trend).
 * order = 0: auto-detect from fingerprint decay of the target series.
 *            The build step determines the lowest order that makes
 *            the series approximately stationary.
 * order < 0: disabled (default).
 *
 * At build time the pushed series is differentiated d times before
 * window construction. At eval time the caller provides raw values;
 * the framework differences the query, predicts in diff space, and
 * integrates the result back to absolute values.
 * Requires set_series (timeseries structure).
 * Composes with pointwise transforms (LOG/SQRT): the pipeline is
 * push -> accumulate -> diff -> windows -> fwd transform on outputs,
 * eval -> inv transform -> integrate -> absolute values.
 */
LIBXS_API void libxs_predict_set_diff(libxs_predict_t* model, int order);


/**
 * Push one training entry (incremental).
 * inputs:  M values (input parameters).
 * outputs: N values (output parameters), or NULL for timeseries mode
 *          (when set_series was called, inputs has nseries values
 *          representing one timestep; windows are built internally).
 * May be called any number of times before libxs_predict_build.
 * The lock is optional (NULL if single-threaded).
 * Returns EXIT_SUCCESS or EXIT_FAILURE.
 */
LIBXS_API int libxs_predict_push(libxs_lock_t* lock,
  libxs_predict_t* model,
  const double inputs[], const double outputs[]);

/**
 * Push one training entry with a weight on how much say it has.
 *
 * weight > 0 scales this entry's contribution to the kNN vote, on top of the
 * distance weighting it already receives. Two entries at the same distance with
 * weights 3 and 1 count three to one. weight == 1 is exactly libxs_predict_push.
 * A non-positive or NaN weight is rejected.
 *
 * Use it where the corpus is unbalanced and the metric is not: up-weighting a
 * rare class raises its recall and *lowers* overall accuracy, because the two
 * are different questions and the corpus was already optimal for the second.
 * Decide which one is being reported before reaching for this.
 *
 * Scope: the vote, and a forest, whose bootstraps draw by weight rounded to whole
 * units (weight 3 is drawn as three copies would be) and whose calibration counts
 * by weight. The polynomial fit, the cluster partition and the
 * probability API (libxs_predict_prob and friends) ignore the weights. The last
 * is deliberate rather than pending - reweighted evidence yields a different
 * quantity from P(y|x), and calling it that would misreport it.
 *
 * Not available in series mode with a weight other than 1: build turns pushed
 * timesteps into overlapping windows, so one timestep contributes to many
 * entries and no entry corresponds to one push. Such a call returns failure
 * rather than picking an interpretation.
 *
 * Weights are serialized (file version 2). A model saved with weights loads with
 * them; a file written before version 2 loads with every weight at 1, which is
 * what it meant.
 */
LIBXS_API int libxs_predict_push_weighted(libxs_lock_t* lock,
  libxs_predict_t* model, const double inputs[], const double outputs[],
  double weight);

/**
 * Build (finalize) the prediction model from pushed entries.
 * Performs clustering, distance-ordering, fingerprinting, and
 * polynomial fitting. Must be called before libxs_predict_eval.
 *
 * nclusters: number of clusters (0 = auto-determine).
 * order:     maximum polynomial order for interpolation.
 *            >0 = use at most this order.
 *             0 = auto-select by scanning orders 1..LIBXS_FPRINT_MAXORDER.
 *            <0 = auto-select by scanning orders 1..|order|.
 * quality:   enables model compression (0..1); 0.0 (default) keeps every entry.
 *            Any positive value drops the entries that a leave-one-out query
 *            recovers *exactly* from a *unanimous* neighbourhood. It does not
 *            select among them: for a classify output unanimity pins the vote
 *            fraction at 1.0, so every positive value yields the same drop set.
 *            Only an interpolating output reads the magnitude, where it scales a
 *            residual tolerance. An entry is dropped only if every output
 *            passes, and a many-valued output answered by the vote (continuous
 *            data at order 1, say) almost never finds its neighbours unanimous,
 *            so a model with one such output keeps every entry.
 *
 *            Requiring unanimity rather than a confident majority is deliberate.
 *            Letting the threshold decide was measured and is far worse: on a
 *            60k-entry corpus with near-duplicate inputs it drops 57 to 72% of
 *            the entries and takes held-out accuracy from 0.67 to 0.25, because
 *            many entries there are recovered exactly by a neighbourhood that
 *            disagrees.
 *
 *            Compression is not free even so. Dropping about 5% of that corpus
 *            costs 1.5 to 1.7 points of held-out accuracy: the entries are
 *            redundant for a query that coincides with one of them, which is
 *            what leave-one-out asks, and not for a novel query. Measure before
 *            trading accuracy for size.
 *
 *            This no longer affects confidence at eval; see
 *            libxs_predict_set_floor.
 *
 * Returns EXIT_SUCCESS or EXIT_FAILURE.
 * May be called again after pushing additional entries (rebuilds).
 */
LIBXS_API int libxs_predict_build(libxs_predict_t* model,
  int nclusters, int order, double quality);

/**
 * Per-thread form of libxs_predict_build. All threads must call this
 * collectively with the same model/nclusters/order/quality, and all of them must
 * be inside the call at the same time: the stages are separated by a rendezvous
 * that waits for every task, so a task that does not enter stops the build.
 *
 * The work is split stage by stage rather than done by one task while the rest
 * wait. Some stages are the builder's alone (tid 0) and some are divided across
 * the tasks; which is which is not part of the contract.
 *
 * The rendezvous belongs to the model and takes no argument. It used to take a
 * lock, which a collective call cannot honour: whichever task held it would hold
 * it while waiting for tasks that need it to enter. Nor would a lock buy
 * anything, a model not being evaluable part-built - a build is a phase the
 * caller keeps to itself rather than an operation that interleaves with others.
 *
 * A barrier of the caller's was the obvious replacement and is not needed either.
 * It would have to be initialized before the team enters, since a task arriving
 * early cannot wait on a barrier another task is still initializing - but the
 * model's own needs no initializing: the count is the only field a zeroed barrier
 * lacks, and every task writes the same count before its own first wait. So the
 * caller would pass what the model already has, which is how the lock came to be
 * dead in the first place.
 *
 * Two models may therefore be built by two teams at the same time, each on its
 * own rendezvous. The same model may not: a build is not concurrent with itself,
 * with or without a barrier to say so.
 */
LIBXS_API int libxs_predict_build_task(libxs_predict_t* model,
  int nclusters, int order, double quality, int tid, int ntasks);

/**
 * Predict output parameters for a given input.
 * inputs: M values (query input parameters).
 * outputs: N values written (may be NULL if only info is needed).
 * info: optional detailed result (may be NULL). If non-NULL,
 *       the info structure is valid until the next call to
 *       libxs_predict_eval on the same model with the same lock,
 *       or libxs_predict_destroy.
 * nblend: number of nearest clusters to blend.
 *         nblend >= 2: that many clusters, regardless of confidence.
 *         nblend == 0 or 1: automatic, i.e. the nearest cluster answers the
 *           query unless its confidence is low enough to call for more
 *           evidence, in which case the count grows as the agreement falls
 *           (see libxs_predict_set_floor, which keeps queries out of this
 *           path by keeping confidence high).
 *         nblend < 0: the nearest cluster alone, never blended.
 *         A discrete output (integral, few values) keeps the nearest cluster's
 *         vote at every count: a blend averages the clusters' answers, and the
 *         average of two labels is a third that no neighbour holds.
 * The lock is optional (NULL if single-threaded); concurrent eval
 * calls with distinct locks or NULL are safe on a built model as long as
 * info is NULL: info points into a buffer of the model, so concurrent calls
 * asking for it share one lock (libxs_predict_eval_flat needs none).
 */
LIBXS_API void libxs_predict_eval(libxs_lock_t* lock,
  const libxs_predict_t* model,
  const double inputs[], double outputs[],
  libxs_predict_info_t* info, int nblend);

/**
 * The model's shape, for a caller that sizes its own arrays. Either pointer may
 * be NULL. Returns EXIT_FAILURE for a NULL model, leaving the outputs untouched.
 * For a series, ninputs is what a query holds (the windows as given, then the
 * auxiliary values), which is also how rows of queries are laid out; the
 * coordinates stored per window may be fewer.
 */
LIBXS_API int libxs_predict_shape(const libxs_predict_t* model,
  int* ninputs, int* noutputs);

/**
 * libxs_predict_eval with the per-output fields copied into arrays the caller
 * owns, each noutputs long and each optional (NULL skips it). This is the form
 * for a foreign-function caller - ctypes, or Fortran through iso_c_binding -
 * which would otherwise mirror libxs_predict_info_t: a mirrored struct is not
 * checked against this header, so a field added here would shift every field
 * after it on the other side, and the caller would read wrong values without an
 * error. Arrays of doubles have no layout to drift.
 *
 * Where the model reports no interval (no quantile level set), lower and upper
 * both receive the prediction: a point, which covers nothing but is not garbage.
 * Concurrent calls on one built model are safe without a lock.
 */
LIBXS_API void libxs_predict_eval_flat(const libxs_predict_t* model,
  const double inputs[], double outputs[], double confidence[],
  double variance[], double lower[], double upper[]);

/**
 * Inverse prediction: find inputs that produce desired outputs.
 * target_outputs: N desired output values.
 * inputs: M values written (best-matching input parameters).
 * info: optional (may be NULL). Confidence reflects match quality.
 * Discrete (classify-mode) outputs are matched exactly as constraints;
 * continuous (interpolate-mode) outputs are matched by proximity.
 */
LIBXS_API void libxs_predict_inverse(libxs_lock_t* lock,
  const libxs_predict_t* model,
  const double target_outputs[], double inputs[],
  libxs_predict_info_t* info);

/**
 * Create a scoring context for one stream, or NULL if the model cannot be
 * scored (not built, or no output carries a usable discrete support). Treat
 * NULL as "cannot score" and abstain: it is a distinct situation from passing
 * NULL as the context to a scoring call, which selects frozen scoring on a
 * model that is fine.
 *
 * The context is bound to this model and this build. Rebuilding the model
 * invalidates it - the size depends on the largest support, which grows as
 * entries are pushed - and a scoring call given a stale context returns no
 * result rather than using a buffer that is too small. Create a new one after
 * any build.
 *
 * The natural stream is one run over the data: the escape weights need on the
 * order of hundreds of observations to settle, so a context per corpus entry
 * would never leave its uniform prior and would score worse than frozen mode.
 * A context per document is worth it only when documents are themselves long.
 *
 * The cost of a per-run context is that results depend on the order entries
 * are scored in. That is reproducible for a fixed corpus and fixed iteration,
 * but not comparable across shuffles, and should not be reported as if it
 * were. For a figure that is both converged and order-independent, score once
 * with a context over a warm-up split, libxs_predict_prob_commit the converged
 * weights to the model, then score the reported split with context == NULL -
 * frozen at converged weights, with no transient. The commit step is required:
 * adaptation writes only into the context, so without it the model still holds
 * its uniform prior and frozen scoring is frozen at that prior, not at what the
 * stream learned.
 */
LIBXS_API void* libxs_predict_prob_create(const libxs_predict_t* model);

/** Destroy a scoring context (NULL is accepted). */
LIBXS_API void libxs_predict_prob_destroy(void* context);

/**
 * Copy a context's converged escape weights into the model, so that frozen
 * scoring (context == NULL) and libxs_predict_save carry what the stream
 * learned instead of the uniform prior.
 *
 * This is a deliberate, caller-timed act rather than a side effect of scoring:
 * an adaptive call that wrote through to the model would make concurrent
 * streams interfere and would silently give up the read-only-while-scoring
 * guarantee the context exists to provide.
 *
 * The model is modified, so no scoring call on it may be in flight. Returns
 * EXIT_SUCCESS, or EXIT_FAILURE if the context does not belong to this model
 * and build (the same rejection scoring applies to a stale context) or the
 * model has no weights to write.
 *
 * Committing mid-stream is allowed and simply publishes the weights as they
 * stand; the context keeps adapting from where it was.
 */
LIBXS_API int libxs_predict_prob_commit(libxs_predict_t* model,
  const void* context);

/**
 * Probability of a supplied candidate output given the inputs.
 *
 * Unlike libxs_predict_eval, which reports what the model would pick, this
 * scores a value the caller supplies - including one the model would never
 * have picked. The same local evidence the kNN vote uses is read at the
 * candidate instead of at its argmax.
 *
 * candidate: N values to score (in user space, before any transform).
 * prob: N values written (may be NULL if only info is needed).
 * info: optional per-output detail (may be NULL). Valid until the next call
 *       on the same model with the same lock, or libxs_predict_destroy.
 * vocabulary: for discrete outputs, the total number of distinct values the
 *       caller considers possible. When > the attested support size, the
 *       escape mass is divided over the unattested remainder so the returned
 *       masses sum to one over the whole vocabulary. Pass 0 to normalize over
 *       the attested support plus a single aggregate novel atom (reported via
 *       info->novel).
 * nblend: as libxs_predict_eval. Blended outputs report LIBXS_PREDICT_PNONE
 *       rather than scoring against evidence the prediction did not use.
 * context: per-stream state from libxs_predict_prob_create, or NULL.
 *
 * The escape weight that mixes local evidence with the fallback prior is
 * learned per output from realized log loss, because no single value serves:
 * the best rate was measured to range 0.10..0.80 across models and to differ
 * by 4x between outputs of one model. That learning is stream state, not model
 * state, so it lives in the caller's context:
 *
 * context != NULL: adaptive. The weights adapt over the stream and the model
 *   is not modified, so one context per scoring thread scores independently
 *   and reproducibly. Contexts must not be shared between concurrent calls.
 *   The context also backs everything info points at, so info requires a
 *   context and its contents stay valid until the next call using the same
 *   context.
 *
 *   For scoring a stream, prefer libxs_predict_prob_observe: it reports the
 *   distribution and observes the outcome in one call, so the ordering that
 *   keeps the two honest cannot be got wrong. This entry point is for point
 *   queries - P(y|x) with no distribution - which it answers without
 *   enumerating the support.
 * context == NULL: frozen. The model's stored weights are used and not
 *   updated - for a model loaded with converged weights this skips the
 *   adaptation transient entirely. The model is strictly read-only, so
 *   concurrent calls are safe and the result does not depend on call order.
 *   info must be NULL in this mode; prob[] receives the values.
 *
 *   Frozen scoring of a discrete output costs O(k log n) in the neighbor count
 *   rather than O(n) in the support size: no weight moves, so the mass follows
 *   in closed form from the escape prior instead of being read out of an
 *   enumerated distribution. The result is identical to the distribution's,
 *   not an approximation of it, so this is the entry point to prefer when the
 *   support is large and only P(y|x) is wanted.
 *
 * For a discrete output the result is a mass and the masses over the support
 * sum to exactly 1.0. For a continuous output it is a density, which
 * integrates to one over the reals but must not be summed with masses -
 * check info->kind before combining outputs.
 */
LIBXS_API void libxs_predict_prob(libxs_lock_t* lock,
  const libxs_predict_t* model, void* context, const double inputs[],
  const double candidate[], double prob[],
  libxs_predict_prob_info_t* info, int vocabulary, int nblend);

/**
 * Distribution over one discrete output, plus optional observation of an
 * outcome. This is the entry point for scoring a stream.
 *
 * The returned distribution is the one in effect *before* the observation, and
 * the escape weights are advanced only afterwards. That ordering is what makes
 * a stream figure honest, and it is enforced here rather than asked of the
 * caller: reporting a distribution shaped by weights that had already seen the
 * target yields a code length better than the truth, with no symptom to notice.
 *
 * output: which output to score.
 * candidate: the observed value to score and learn from, or NULL to report the
 *       distribution without observing anything (no weight moves, so the model
 *       or context is left exactly as it was).
 * values/probs: receive up to capacity entries, sorted by value. The return
 *       value is the support size, which may exceed capacity, in which case
 *       nothing is written. Both may be NULL to query the size alone.
 * novel: receives the mass outside the support (may be NULL).
 * info: optional (may be NULL, requires a context). Fields for the scored
 *       output are filled; other outputs report LIBXS_PREDICT_PNONE.
 *       total_logprob is the scored output's logprob.
 * Returns the support size, or 0 if the output cannot be scored.
 *
 * Because normalization enumerates the whole support anyway, reporting the
 * distribution costs no more than scoring a single candidate. vocabulary and
 * context are as for libxs_predict_prob.
 *
 * An output a forest answers (LIBXS_PREDICT_RF) reports its trees' votes, each
 * weighted by its leaf's share, plus one pseudo-vote spread over the classes,
 * raised to a power fitted at build on rows the trees left out (one unless it
 * clearly lowers their log-loss). Boosted trees, lines, and stored rows equal to
 * the query join with the weights the build gave them (libxs_predict_set_forest).
 * Novel is zero. It has no escape weights to learn, so it is scored without a
 * context only (with one, the result is 0).
 */
LIBXS_API int libxs_predict_prob_observe(libxs_lock_t* lock,
  const libxs_predict_t* model, void* context, const double inputs[],
  int output, const double* candidate,
  double values[], double probs[], int capacity, double* novel,
  libxs_predict_prob_info_t* info, int vocabulary, int nblend);

/**
 * The attested support of a discrete output: the distinct values the model has
 * seen, sorted ascending. Returns the support size, or 0 if the output has none
 * (not built, or continuous).
 *
 * values: receives up to capacity entries (may be NULL to query the size alone).
 *       Nothing is written when the support exceeds capacity, so a caller can
 *       size a buffer from one call and fill it with a second.
 *
 * The support is fixed once the model is built, so this reads it directly rather
 * than through a scoring call. Obtaining it from libxs_predict_prob_observe
 * requires supplying inputs that are irrelevant to the answer and discarding a
 * distribution that was computed only to be thrown away.
 */
LIBXS_API int libxs_predict_prob_support(const libxs_predict_t* model,
  int output, double values[], int capacity);

/** Query model statistics after build. */
LIBXS_API void libxs_predict_query(const libxs_predict_t* model,
  libxs_predict_query_t* info);

/**
 * Retrieve the i-th pushed entry (0-based).
 * inputs: receives M values (may be NULL).
 * outputs: receives N values (may be NULL).
 */
LIBXS_API void libxs_predict_get(const libxs_predict_t* model, int index,
  double inputs[], double outputs[]);

/**
 * Weight of the i-th pushed entry (0-based): 1 unless libxs_predict_push_weighted
 * or a merging load (libxs_predict_csv_t.unique = 2) set another; 0 if there is
 * no such entry.
 */
LIBXS_API double libxs_predict_get_weight(const libxs_predict_t* model,
  int index);

/**
 * The stored entries a query's answer is read from, as the vote of one output
 * gathers them: indexes receives up to size positions as libxs_predict_get takes
 * them, heaviest first, and weights (may be NULL) what each has in the vote.
 * For a series, a position is the timestep at which the entry's window begins.
 * Inputs equal to stored ones give those entries alone. An output that
 * interpolates reads its cluster's fit, and a blended one several clusters:
 * the entries are then the nearest of the nearest cluster, and not all the
 * value came from. An ensemble's members are not asked, and neither are the
 * last value and the lines that share in a series forecast.
 * Returns the number of entries written: zero where no neighbours answer, as
 * with a forest. The lock is as for libxs_predict_eval.
 */
LIBXS_API int libxs_predict_neighbors(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], int output,
  int indexes[], double weights[], int size);

/**
 * Predict output parameters for a batch of inputs.
 * inputs_batch: count*M values (contiguous, row-major).
 * outputs_batch: count*N values written.
 * count: number of queries in the batch.
 * nblend: as libxs_predict_eval, per query.
 */
LIBXS_API void libxs_predict_eval_batch(
  const libxs_predict_t* model,
  const double inputs_batch[], double outputs_batch[],
  int count, int nblend);

/** Per-thread form of libxs_predict_eval_batch. */
LIBXS_API void libxs_predict_eval_batch_task(
  const libxs_predict_t* model,
  const double inputs_batch[], double outputs_batch[],
  int count, int nblend, int tid, int ntasks);

/**
 * Save built model to a binary buffer.
 * buffer: destination (may be NULL to query required size).
 * size: on input, available buffer size in bytes;
 *       on output, bytes written (or required if buffer is NULL).
 * Returns EXIT_SUCCESS or EXIT_FAILURE (model not built, buffer too small).
 */
LIBXS_API int libxs_predict_save(const libxs_predict_t* model,
  void* buffer, size_t* size);

/**
 * Replaces the automatically cross-fitted RF curve with one measured on rows
 * the model was NOT built from. `inputs` holds nentries*ninputs values and
 * `outputs` nentries*noutputs, laid out per entry as libxs_predict_push takes
 * them. This is useful when deployment differs from the training distribution;
 * it is not required for libxs_predict_probability after an RF build.
 * For example, a long-lived forest can be recalibrated from a labeled batch
 * collected after class priors or input selection changed, without rebuilding
 * its trees.
 *
 * A confidence is otherwise a RANKING on a scale of its own. The curve is what
 * makes a threshold mean the same thing across corpora, across tree
 * granularities and against another library.
 *
 * The build-time curve uses ordinary out-of-bag trees. Rows used to calibrate
 * the hybrid read-out still participate in RF tree construction, but do not fit
 * or select boosted corrections; each calibration prediction then reads only
 * trees whose bootstrap omitted that row. This separates fitting, correction
 * selection and calibration without reserving data from the primary forest.
 *
 * Only a forest carries such a curve; for any other model this reports failure
 * and changes nothing. Calling it again refits from scratch.
 * Returns EXIT_SUCCESS, or EXIT_FAILURE if there is nothing to calibrate.
 */
LIBXS_API int libxs_predict_recalibrate_prob(libxs_predict_t* model,
  const double* inputs, const double* outputs, int nentries);

/**
 * Fits the conformal correction for the prediction interval from rows the model
 * was NOT built from, laid out as libxs_predict_recalibrate_prob takes them.
 * Requires a model built with a quantile level, since there is otherwise no
 * interval to correct; it applies to any model kind, not only to a forest.
 *
 * There is no automatic equivalent. A forest calibrates its confidence from rows
 * its own trees omitted, which bagging supplies for free; a neighbour model has
 * no such rows, and an interval measured against entries the model holds covers
 * them whatever its width - the truth is its own nearest neighbour. Held-out rows
 * are therefore what makes the correction mean anything, and asking for them is
 * the honest interface rather than an inconvenience.
 *
 * Returns EXIT_SUCCESS, or EXIT_FAILURE if there is nothing to fit.
 */
LIBXS_API int libxs_predict_recalibrate_interval(libxs_predict_t* model,
  const double* inputs, const double* outputs, int nentries);

/**
 * Corrects an interval reported by libxs_predict_eval so that its coverage
 * matches the level that was asked for. `lower_out` and `upper_out` always
 * receive a value, the input interval unchanged where no correction was fitted.
 *
 * The RETURN VALUE says which of the two it is: EXIT_SUCCESS when a fitted
 * correction was applied, EXIT_FAILURE when the interval passed through. A width
 * whose calibration cannot be seen is what makes a stated coverage meaningless,
 * so this does not quietly return one for the other.
 *
 * UNLIKE libxs_predict_probability this is NOT monotone and does not preserve
 * anything: changing coverage is precisely what it does. A caller comparing two
 * models must say whether the intervals were corrected, because a raw interval
 * and a corrected one answer different questions.
 */
LIBXS_API int libxs_predict_interval(const libxs_predict_t* model, int output,
  double lower, double upper, double* lower_out, double* upper_out);

/**
 * Translates a confidence reported by libxs_predict_eval into the probability
 * that the reported RF class is correct. Uses the automatic out-of-bag curve,
 * a curve that libxs_predict_recalibrate_prob replaced it with, or one carried
 * in a loaded model. This is a top-class correctness probability, not the
 * complete class distribution P(y|x). `probability` always receives a value.
 *
 * The RETURN VALUE says which of the two it is, and a caller comparing against
 * anything else has to read it: EXIT_SUCCESS when a fitted curve was applied and
 * the value is a probability, EXIT_FAILURE when it is the confidence unchanged
 * and remains a ranking. A number whose scale cannot be seen is what makes a
 * gated precision incomparable, so this does not quietly return one for the
 * other.
 *
 * The mapping is monotone: it reorders no query, so a coverage is unchanged and
 * precision at matched coverage is identical. What it buys is comparability.
 */
LIBXS_API int libxs_predict_probability(const libxs_predict_t* model,
  int output, double confidence, double* probability);

/**
 * Load a model from a binary buffer (previously saved with libxs_predict_save).
 * Files written by any released version are accepted; fields introduced later
 * take their default (a v1.0.0 flat model has no global entry order, hence no
 * inverse and no recency weighting, exactly as under v1.0.0).
 * Returns a ready-to-eval model, or NULL on failure (corrupt data, version newer
 * than this library). The returned model does not reference the buffer after
 * this call returns.
 */
LIBXS_API libxs_predict_t* libxs_predict_load(
  const void* buffer, size_t size);

/**
 * Load delimited text (CSV) and push entries into a prediction model.
 * filename: path to the delimited text file.
 * delims:   string of delimiter characters (NULL = auto-detect: ;,\t space).
 *           Any character in the string acts as a field separator.
 * inputs:   comma-separated column names or numeric indices for input
 *           parameters, or NULL for sequential columns 0..ninputs-1.
 *           An empty or all-blank string is treated as NULL.
 * outputs:  comma-separated column names or numeric indices for output
 *           parameters, or NULL for sequential columns ninputs..ninputs+noutputs-1.
 *           An empty or all-blank string is treated as NULL.
 *
 * The number of tokens in each string must match the model's ninputs/noutputs
 * respectively (as set at creation time).
 *
 * Each token is matched case-insensitively against the header line.
 * If no header match is found, the token is parsed as a numeric
 * column index (0-based).
 *
 * Rows where any selected column fails numeric parsing are skipped
 * (handles header lines and non-numeric fields automatically).
 * header: if non-NULL, receives the CSV header line (up to header_size
 *         bytes). Use libxs_strtoken(header, sep, col, &len) to extract
 *         column names by index.
 * delim_out: if non-NULL, receives the detected (or given) delimiter
 *         character.
 * Returns the number of entries successfully pushed, or -1 on I/O error.
 */
LIBXS_API int libxs_predict_load_csv(libxs_predict_t* model,
  const char filename[], const char delims[],
  const char inputs[], const char outputs[],
  char header[], int header_size, char* delim_out);

/**
 * Load delimited text as libxs_predict_load_csv, taking its arguments as a
 * struct so a subset of a large file can be requested (see nrows/stride).
 * opts may be NULL, which requests every row and sequential columns.
 * Returns the number of entries pushed, or -1 on I/O error (or, with unique,
 * on allocation failure).
 */
LIBXS_API int libxs_predict_load_csv_opts(libxs_predict_t* model,
  const char filename[], const libxs_predict_csv_t* opts);

/* header-only: include implementation (deferred from libxs_macros.h) */
#if defined(LIBXS_SOURCE) && !defined(LIBXS_SOURCE_H)
# include "libxs_source.h"
#endif

#endif /*LIBXS_PREDICT_H*/
