# Parameter Prediction

<a href="../predict/" target="_blank">Start Presentation</a>

Header: `libxs_predict.h`

Predict output parameters from input parameters using
fingerprint-guided polynomial interpolation and kNN
classification. Supports incremental training, model
persistence, confidence-gated evaluation, output transforms,
and thread-safe operation.

## Mode Flags

```C
typedef enum libxs_predict_mode_t {
  LIBXS_PREDICT_AUTO        = 0,
  LIBXS_PREDICT_INTERPOLATE = 1,
  LIBXS_PREDICT_CLASSIFY    = 2,
  LIBXS_PREDICT_TEMPORAL    = 4
} libxs_predict_mode_t;
```

ORable flags controlling prediction behavior:

- AUTO (0): fingerprint decides per-output (default).
- INTERPOLATE: force polynomial for all outputs.
- CLASSIFY: force kNN vote for all outputs.
- TEMPORAL: timeseries mode — enables recency weighting
  (recent neighbors preferred), continuous output (no
  snap-to-nearest), and local coherence smoothing across
  horizon steps. A query reads the nearest windows of the
  whole series rather than of its cluster, with one recency
  age over the series (`LIBXS_PREDICT_GLOBAL=0`: its cluster). Only effective when set_series was called
  (nseries > 0). For timeseries models without this flag,
  temporal heuristics auto-enable only when the query falls
  outside the training bounding box.

Example: `LIBXS_PREDICT_CLASSIFY | LIBXS_PREDICT_TEMPORAL`
forces kNN-weighted projection forward with temporal heuristics.

## Input Decomposition and Feature Selection

```C
typedef enum libxs_predict_decompose_t {
  LIBXS_PREDICT_AUTO_DECOMPOSE = -1,
  LIBXS_PREDICT_RAW     = 0,
  LIBXS_PREDICT_SPREAD  = 1,
  LIBXS_PREDICT_PCA     = 2,
  LIBXS_PREDICT_SETDIFF = 3,
  LIBXS_PREDICT_FISHER  = 4,
  LIBXS_PREDICT_RF      = 5,
  LIBXS_PREDICT_HKNN    = 6
} libxs_predict_decompose_t;
```

Controls input processing and prediction strategy:

- AUTO_DECOMPOSE (-1): choose among the applicable modes at
  build by trial (each is built on part of the corpus and scored
  on a held-back part: a class output by the Brier score of its
  class distribution with two classes and by its log-loss with more,
  a quantity by its error; see `set_loss`). For a table, another
  mode than RF must beat RF by two standard errors of their
  difference. Where the lines forecast a series alone, RAW is taken,
  as the mode has no part in the answer (see `set_series_lines`). A
  series forecast of more than 12 steps is judged by 12 of them,
  spread evenly; the model then forecasts every step.
  Read the chosen mode from `libxs_predict_query_t::decompose`.
- RAW (0): no decomposition, standard kNN (default).
- SPREAD: sum/diff modes for anti-correlated pairs (2 series).
  Forward: sum = (A+B)/2, diff = (A-B)/2.
  Inverse: A = sum+diff, B = sum-diff.
  Only effective when nseries == 2.
- PCA: principal component rotation of the input space with
  dimensionality reduction.
- SETDIFF: supervised feature selection by class separability
  (libxs_setdiff).
- FISHER: supervised feature weighting by Fisher's
  discriminant ratio.
- RF: Random Forest per output, 64 trees by default (see
  `libxs_predict_set_forest`). An integral output spanning
  at most 128 levels is classified, any other output is
  regressed. Unless the caller names the number of trees,
  boosted trees (small trees grown one after another on what
  is still wrong) join the forest: rows held back at build
  (the latest of a series) choose the depth of these trees (4,
  6 or 8), end the rounds, weigh both, and tell how much stored
  rows equal to a query count. Inputs that are categories are
  read by their levels too (see
  `libxs_predict_set_category`). The boosted trees also try
  sums and differences of two inputs and read them where the
  held-back rows clearly gain by it. A linear model (logistic
  for classes) gets a share of the answer where these rows gain
  by that, mostly in small and noisy tables. So does a smoother
  (kernel ridge regression), whose answer weighs the stored rows
  by how close their inputs are to the query: it follows smooth
  rules made of several inputs at once, which trees approximate
  by steps. It reads at most 4096 rows (fewer beyond 256 inputs),
  and has no part in a series. Persisted in save/load.
- HKNN: hierarchical kNN. An output-aware partition replaces
  the clustering step; inference is kNN within each partition.

PCA/SPREAD decomposition is applied at build time to stored
entries and at eval time to user queries. Inverse prediction
returns inputs in raw (user) space. Feature selection modes
(SETDIFF, FISHER) only set weights at build time. RF replaces
the kNN eval path entirely. HKNN replaces only the clustering
step (kNN inference is unchanged).

## Output Transforms

```C
typedef enum libxs_predict_transform_t {
  LIBXS_PREDICT_IDENTITY = 0,
  LIBXS_PREDICT_LOG      = 1,
  LIBXS_PREDICT_SQRT     = 2
} libxs_predict_transform_t;
```

Per-output transforms applied transparently:

- IDENTITY (0): no transform (default).
- LOG: forward = log(x+1), inverse = exp(x)-1.
- SQRT: forward = sqrt(x), inverse = x*x.

The forward transform is applied during push, the inverse
during eval. The fingerprint and kNN operate in transformed
space where heavy-tailed data is smoother.

## Create and Destroy

```C
libxs_predict_t* libxs_predict_create(int ninputs, int noutputs);
void libxs_predict_destroy(libxs_predict_t* model);
libxs_lock_t* libxs_predict_lock(libxs_predict_t* model);
```

Create a model for the given input/output dimensionality.
Returns NULL on invalid arguments or allocation failure.
Destroy accepts NULL.
The lock accessor returns a pointer to the model's internal
lock for use with push/eval (NULL if model is NULL).

## Configuration

```C
void libxs_predict_set_mode(libxs_predict_t* model, int mode);
```

Set prediction mode (ORable flags from libxs_predict_mode_t).
Default is LIBXS_PREDICT_AUTO.

```C
void libxs_predict_set_weights(libxs_predict_t* model,
  const double weights[]);
```

Set per-dimension input weights for distance computation.
Larger weight means the dimension contributes more.
Pass NULL to reset to uniform weighting.
Must be called before libxs_predict_build.

```C
void libxs_predict_set_transform(libxs_predict_t* model,
  int output, int transform);
```

Set per-output transform. The output parameter is 0-based,
or -1 to set all outputs. Must be called before pushing
entries. Transforms are persisted in save/load.

```C
void libxs_predict_set_refine(libxs_predict_t* model,
  int iterations);
```

Set the number of forward-inverse-forward refinement
iterations applied during eval.

- iterations=0 (default): off, except for a single pass when
  set_consistency>0 and a per-output confidence is below 0.9.
- iterations<0: a single pass when a per-output confidence is
  below 0.9.
- iterations>0: always perform that many iterations
  regardless of confidence.

```C
void libxs_predict_set_smooth(libxs_predict_t* model,
  double amount);
```

Control multi-cluster blending at eval time.

- amount<0: auto-determine blending radius from model structure.
- amount=0 (default): no blending.
- amount>0: blend predictions from clusters within
  (1+amount)*nearest_distance radius. Only smooth-mode outputs
  are blended; categorical outputs remain unblended.

```C
void libxs_predict_set_consistency(libxs_predict_t* model,
  double amount);
```

Set round-trip consistency penalty (0..1). During the
refinement loop, the prediction is inverse-mapped back to
input space. If the reconstructed input differs from the
original query by more than the cluster diameter, the
prediction is geometrically inconsistent.

- amount=0 (default): inconsistency only skips refinement
  (no confidence change).
- amount>0: confidence is actively penalized proportional
  to the round-trip distance:
  `conf = floor + (conf - floor) / (1 + amount * rt_dist / dmax)`
  where floor is set by `libxs_predict_set_floor` (default 0).
- amount=1: halves confidence above the floor when
  the round-trip distance equals the cluster diameter.

This catches predictions where the model contradicts itself:
the output maps back to a different input region than the
query came from.

```C
void libxs_predict_set_quantile(libxs_predict_t* model,
  double quantile);
```

Set quantile level for prediction intervals (0..0.5).
When enabled, `info->lower` and `info->upper` are filled
with the q-th and (1-q)-th distance-weighted quantiles of
the k nearest neighbors.

- quantile=0 (default): intervals not computed,
  `info->lower` and `info->upper` are NULL.
- quantile>0 (e.g. 0.1): 10th/90th percentile bounds,
  scaled by `1/confidence` so sparse regions produce wider
  intervals and dense regions stay close to the raw
  neighbor spread.

```C
void libxs_predict_set_central(libxs_predict_t* model, int mode);
void libxs_predict_set_loss(libxs_predict_t* model, int loss);
void libxs_predict_set_quantity(libxs_predict_t* model, int quantity);
void libxs_predict_set_neighbors(libxs_predict_t* model, int k);
void libxs_predict_set_reach(libxs_predict_t* model, int nclusters);
void libxs_predict_set_focus(libxs_predict_t* model, int focus);
void libxs_predict_set_coordinate(libxs_predict_t* model,
  int coordinate);
void libxs_predict_set_floor(libxs_predict_t* model, double floor);
void libxs_predict_set_missing(libxs_predict_t* model, int enable);
void libxs_predict_set_category(libxs_predict_t* model,
  int input, int enable);
void libxs_predict_set_forest(libxs_predict_t* model,
  int ntrees, int max_depth);
```

| Setter        | Values                                                                 |
| ------------- | ---------------------------------------------------------------------- |
| `set_central` | Vote of a many-valued output: 1 median, 2 mean, 0 (default) chosen per output at build; negative also prints the choice. |
| `set_loss`    | Error the build's trials decide by (mean or median, reach, neighbor counts, decomposition, window and shape, the blend with the last value), as `libxs_predict_loss_t`. Continuous outputs: `SQUARED` for a forecast scored by squared error, else `ABSOLUTE`. Class outputs in the decomposition trial: `MISS`, `BRIER` or `LOGLOSS`; by default Brier with two classes and log-loss with more. A call sets the family of its kind; `AUTO` (0) resets both. Not saved. |
| `set_quantity` | Non-zero: every output is a quantity (averaged, scored by its error, a regression forest), even one of few integers; 0 (default) reads an output of at most 64 integers as a choice among them. Not saved. |
| `set_neighbors` | Neighbors the vote reads: k>0 pins it, 0 (default) derives it, k<0 selects it per output at build by trial (for a discrete output the largest count not told apart from the best). Persisted. |
| `set_reach`   | Further clusters a flat vote gathers from, scanned by the nearest any member can be and stopped once none can hold one of the k nearest: n>0 at most n, n<0 decided at build by trial (with or without at most \|n\|), 0 (default) that trial at 4, `LIBXS_PREDICT_REACH_NONE` none. With a reach in effect, an output voting through a focus reads the k nearest of all clusters whatever the cap. Set before build; persisted. |
| `set_focus`   | Inputs a discrete output votes through: 0 (default) decided per output at build by trial, `LIBXS_PREDICT_FOCUS_NONE` all inputs. An input outside the focus only breaks ties. Flat clusters only (no series, PCA/SPREAD, forest, or hKNN with several outputs). Persisted. |
| `set_coordinate` | Coordinate an input contributes to the distance (`libxs_predict_coord_t`, default `LIBXS_PREDICT_AUTO_COORD`). |
| `set_floor`   | Floor (0..1) the confidence rescalings pull toward; 0 (default) disables them. Persisted. |
| `set_missing` | Non-zero: `load_csv` admits rows with an empty or unparsable input field as absent (NaN) instead of skipping them (default 0). Call before push. |
| `set_category` | Whether an input (negative: every input) is a category, whose values are names without an order: non-zero yes, 0 no, negative (default) found at build. The forest reads its levels beside its values, one input per level for up to 12 levels, otherwise how many rows hold the row's level; other modes read the values as they are. Found among inputs of whole numbers: with many levels where the rows per level jump from level to level (fingerprint decay), with few where a straight line over the levels does not explain the outputs. No series. Call before build; what the build settled on is persisted. |
| `set_forest`  | `LIBXS_PREDICT_RF` trees per output (ntrees>0: that many, and neither boosted trees, lines, nor smoother; default 64 with all of them) and depth (max_depth>0 fixed, 0 (default) derived from the entry count, <0 selected per output at build). Call before build; not persisted. |

```C
typedef enum libxs_predict_coord_t {
  LIBXS_PREDICT_AUTO_COORD = 0,
  LIBXS_PREDICT_RANK       = 1,
  LIBXS_PREDICT_SCORE      = 2
} libxs_predict_coord_t;
```

- AUTO_COORD (0): RANK or SCORE chosen at build by trial, from 8 inputs on;
  with fewer inputs, RANK.
- RANK: an input is placed by its rank among the stored entries.
- SCORE: an input is placed by what its value says about the output. Needs one
  discrete output and no series, and applies to RAW and HKNN only. A loaded
  model built this way reports no corpus.

Absent inputs (NaN, pushed directly or admitted by `set_missing`) are omitted
from the distance. Interpolation abstains for a query with an absent input, and
build fails under PCA, SPREAD or HKNN when an absence is present. A forest (RF)
learns at every split which side an absent input takes, and saves it with the
model.

## Timeseries Configuration

```C
#define LIBXS_PREDICT_AUTO_WINDOW 0

void libxs_predict_set_series(libxs_predict_t* model,
  int nseries, int window);
void libxs_predict_set_series_deriv(libxs_predict_t* model,
  int nderiv);
void libxs_predict_set_series_aux(libxs_predict_t* model,
  int naux);
void libxs_predict_set_series_level(libxs_predict_t* model,
  int nlevel);
void libxs_predict_set_series_pyramid(libxs_predict_t* model,
  int enable);
void libxs_predict_set_series_bank(libxs_predict_t* model,
  int nbank);
void libxs_predict_set_series_ensemble(libxs_predict_t* model,
  int nwindow);
void libxs_predict_set_series_persist(libxs_predict_t* model,
  int enable);
void libxs_predict_set_series_lines(libxs_predict_t* model,
  int enable);
void libxs_predict_set_target(libxs_predict_t* model,
  int target);
void libxs_predict_set_decompose(libxs_predict_t* model,
  int decompose);
void libxs_predict_set_diff(libxs_predict_t* model,
  int order);
```

Declare timeseries structure for automatic sliding-window
construction. For a positive window, the model's ninputs must
equal nseries * window + nderiv + naux (see
`libxs_predict_set_series_deriv` and `libxs_predict_set_series_aux`);
noutputs is the forecast horizon. With window =
`LIBXS_PREDICT_AUTO_WINDOW` (0), the window is selected at build,
and a negative window selects it by trial; in both cases ninputs
is an upper bound and `libxs_predict_query_t::window` reports the
window in force. A negative window builds candidate windows and
keeps the one with the least held-back error over the horizon; its
magnitude, when at least 4, is one more candidate. This costs
several builds (see `LIBXS_PREDICT_WINDOW_FOLDS`).

- set_series_deriv: append nderiv terminal first-differences of
  the target window as inputs (default 0). Call before push.
- set_series_aux: naux exogenous per-timestep features (e.g.
  day-of-year), pushed after the series values and neither windowed
  nor transformed (default 0). A window and a query take them from
  the first forecast step, right after the window. Call before push.
- set_series_level: read every window relative to the mean of its
  last nlevel values and give a forecast the query's level back.
  nlevel>0 applies it, negative is off, 0 (default) is decided at
  build by trial for a single series. Not with a differenced series.
  Call before push.
- set_series_pyramid: read a window as its four most recent values
  followed by means over blocks of 4, 8, 16, ... older values.
  enable>0 applies it, negative is off, 0 (default) is decided at
  build by trial for a single series. A model that takes it builds
  no window views. Not with a rotation of several series. Call
  before push.
- set_series_bank: average the forecast over nbank views of the
  window, each halving the lags of the one before (default 1 =
  off). Call before build; `libxs_predict_query_t::nbank` reports
  the views built. `libxs_predict_inverse` abstains on a loaded
  model with views.
- set_series_ensemble: forecast the median of models built with
  nwindow windows (default 1 = off, at most 16), from the window
  cap down to an eighth of it. Where the target has a period, the
  windows are whole periods and each is built with a level of one
  value and of one period; otherwise with a level of one value and
  without a level. Several series, a differenced series, or a set
  level vary the window only. The model is the member with the
  longest window, which `libxs_predict_query_t::window` reports;
  eval returns the median and info describes the model itself.
  A member takes the decomposition, reach, neighbour counts and
  mean or median the model's trials chose, and its forest grows
  8 trees unless set_forest asked for a count, so the members
  cost a fraction of the model's build; the decomposition is
  chosen at the window a model without members would hold.
  Off by default, since every member adds to the build and to the
  model: five windows lowered the forecast error of the four single
  series the samples forecast by 2 to 11%, and raised it by 3% on
  two series forecast together. Call before build.

A series forecast is drawn toward the last value as far as held-back
data says it should be. The build scores the forecast and its blends
with the last value (weights 0, 1/4, ..., 1) on the held-back splits
of the window trial and keeps the weight of least error over the
horizon, so a model that cannot beat the forecast of no change gives
that one. A weight is taken only where it lowers that error by at
least 1%, a smaller gain being one the splits cannot tell from noise.
Where the decomposition is chosen by trial, its builds
measure the weights as well. The weight applies to eval's outputs;
info describes the model's own forecast. Not with a series
differenced more than once. set_series_persist with 0 (or
`LIBXS_PREDICT_PERSIST=0`) leaves forecasts as the model gives them,
for a target the last value does not forecast, such as a variance.

Lines share in the forecast the same way: a linear forecast from the
window (of every series), which carries on a trend or a cycle that no
stored window matches. The build fits it to what precedes each of
these splits, and the share (0, 1/4, ..., 1) of least error is taken
where it lowers the error by at least 1%, or by 5% beside an ensemble,
which is better than the single model that is scored. A model that is
to answer with the mean (`set_central`) has both decided by the squared
error. There are no lines if a value is absent, if the window holds
more than 1024 values, or if the series is short. set_series_lines with
0 (or `LIBXS_PREDICT_LINES=0`) turns them off.

When set_series has been called, push(lock, model, values, NULL)
accumulates one timestep (nseries + naux values per call: the
series first, then the auxiliary features). The build
step then constructs all valid sliding windows internally:
input = concatenated windows across all series, output = the
next horizon values of the target series.

set_target selects which series to predict (0-based, default 0).
set_decompose selects input processing mode (see above).

set_diff enables auto-differencing for non-stationary series:

- `set_diff(model, 0)`: auto-detect order from fingerprint decay.
- `set_diff(model, d)`: explicit order d (1 = linear detrend).
- Default is disabled (-1).

Single-series example (sunspots):

```C
model = libxs_predict_create(WINDOW, HORIZON);
libxs_predict_set_series(model, 1, WINDOW);
for (t = 0; t < n; ++t)
    libxs_predict_push(NULL, model, &series[t], NULL);
libxs_predict_build(model, 0, 2, 0);
```

Multi-series example (anti-correlated pair):

```C
model = libxs_predict_create(WINDOW * 2, HORIZON);
libxs_predict_set_series(model, 2, WINDOW);
libxs_predict_set_target(model, 0);
libxs_predict_set_decompose(model, LIBXS_PREDICT_SPREAD);
for (t = 0; t < n; ++t) {
    double vals[2] = {A[t], B[t]};
    libxs_predict_push(NULL, model, vals, NULL);
}
libxs_predict_build(model, 0, 2, 0);
```

Non-stationary example (trending stock prices):

```C
model = libxs_predict_create(WINDOW * 2, HORIZON);
libxs_predict_set_mode(model, LIBXS_PREDICT_TEMPORAL);
libxs_predict_set_series(model, 2, WINDOW);
libxs_predict_set_target(model, 0);
libxs_predict_set_decompose(model, LIBXS_PREDICT_SPREAD);
libxs_predict_set_diff(model, 0);
for (t = 0; t < n; ++t) {
    double vals[2] = {price_A[t], price_B[t]};
    libxs_predict_push(NULL, model, vals, NULL);
}
libxs_predict_build(model, 0, 2, 0);
```

## Training

```C
int libxs_predict_push(libxs_lock_t* lock,
  libxs_predict_t* model,
  const double inputs[], const double outputs[]);
```

Push one training entry. When set_series was called and
outputs is NULL, inputs holds nseries + naux values representing
one timestep; sliding windows are constructed at build time.
At eval, such a model takes the raw window followed by the naux
auxiliary values (nseries * window + naux values).
Returns EXIT_SUCCESS or EXIT_FAILURE.

```C
int libxs_predict_push_weighted(libxs_lock_t* lock,
  libxs_predict_t* model, const double inputs[], const double outputs[],
  double weight);
```

Push one entry whose kNN vote counts weight times (weight > 0;
1 is exactly push). A forest draws its bootstraps by weight
(rounded to whole units) and counts its calibration by weight.
The polynomial fit, the partition and the probability API do
not read it. In series mode only weight 1 is accepted. Weights
are persisted.

```C
int libxs_predict_build(libxs_predict_t* model,
  int nclusters, int order, double quality);
```

Build the model from pushed entries. nclusters=0 selects
sqrt(n) clusters automatically. order>0 uses at most that
order, order=0 auto-optimizes, order<0 scans up to |order|.
Entries with equal inputs stay together in every hold-out the
build draws (mode trial, forest bags, boosting, calibration).

The quality parameter (0..1) controls model compression:

- quality=0: no compression (default).
- quality>0: a leave-one-out pass removes the entries that
  every output recovers exactly from a unanimous
  neighborhood. For a classify output every positive value
  yields the same drop set; an interpolating output reads the
  magnitude as a residual tolerance. The quality is persisted
  in save/load.

Quality does not affect confidence. With
`libxs_predict_set_floor` > 0, confidence is discounted for
underpopulated clusters and for queries far from the cluster
center, approaching the floor but never going below it. The
floor is persisted in save/load.

```C
int libxs_predict_build_task(libxs_predict_t* model,
  int nclusters, int order, double quality, int tid, int ntasks);
```

Per-thread collective form. All tasks call with the same parameters, and every
task must enter: a task that does not enter stops the build. The model owns the
barrier, so no lock or barrier is passed. Two models may be built by two teams at
once; the same model may not be built concurrently.

## Evaluation

```C
void libxs_predict_eval(libxs_lock_t* lock,
  const libxs_predict_t* model,
  const double inputs[], double outputs[],
  libxs_predict_info_t* info, int nblend);
```

Predict outputs for given inputs. nblend controls
multi-cluster blending: nblend>=2 averages that many clusters,
0 and 1 are automatic (the nearest cluster answers unless its
confidence calls for more evidence), and nblend<0 pins the
answer to the nearest cluster. A discrete output (integral, few
values) keeps the nearest cluster's vote at every count.
The info pointer (optional) receives per-output confidence,
variance, error bounds, and mode flags.

```C
int libxs_predict_shape(const libxs_predict_t* model,
  int* ninputs, int* noutputs);
void libxs_predict_eval_flat(const libxs_predict_t* model,
  const double inputs[], double outputs[], double confidence[],
  double variance[], double lower[], double upper[]);
```

shape reports the model's ninputs and noutputs (either pointer
may be NULL; EXIT_FAILURE for a NULL model). eval_flat is eval
with the per-output fields copied into caller arrays of noutputs
each, every one optional (NULL skips it): the form for a
foreign-function caller (ctypes, Fortran) that should not mirror
`libxs_predict_info_t`. Without a quantile level, lower and upper
receive the prediction.

```C
void libxs_predict_inverse(libxs_lock_t* lock,
  const libxs_predict_t* model,
  const double target_outputs[], double inputs[],
  libxs_predict_info_t* info);
```

Inverse prediction: find inputs that produce desired outputs.

```C
void libxs_predict_eval_batch(
  const libxs_predict_t* model,
  const double inputs_batch[], double outputs_batch[],
  int count, int nblend);

void libxs_predict_eval_batch_task(
  const libxs_predict_t* model,
  const double inputs_batch[], double outputs_batch[],
  int count, int nblend, int tid, int ntasks);
```

Batch prediction. The task variant distributes queries
across threads by slice.

## Query and Access

```C
void libxs_predict_query(const libxs_predict_t* model,
  libxs_predict_query_t* info);

void libxs_predict_get(const libxs_predict_t* model,
  int index, double inputs[], double outputs[]);

double libxs_predict_get_weight(const libxs_predict_t* model,
  int index);

int libxs_predict_neighbors(libxs_lock_t* lock,
  const libxs_predict_t* model, const double inputs[], int output,
  int indexes[], double weights[], int size);
```

query fills a statistics struct (see `libxs_predict_query_t`
below).
get retrieves the i-th pushed entry (0-based), and get_weight
its weight (1 unless set; 0 if there is no such entry).

neighbors names the stored entries the answer of one output is
read from: up to `size` positions as get takes them, heaviest
first, with the weight of each in the vote (`weights` may be
NULL), and returns their number. For a series, a position is the
timestep at which the entry's window begins. Inputs equal to
stored ones give those entries alone. An output that interpolates
or blends clusters gets the nearest entries of the nearest
cluster, which is then not all its value came from. A forest
gives none, and the members of an ensemble are not asked; neither
are the last value and the lines that share in a series forecast.

`nscan` is the number of candidates a query scans in the worst
case (the largest cluster); a model built with a single cluster
scans every entry per query.

## Probability

```C
void* libxs_predict_prob_create(const libxs_predict_t* model);
void libxs_predict_prob_destroy(void* context);
int libxs_predict_prob_commit(libxs_predict_t* model,
  const void* context);

void libxs_predict_prob(libxs_lock_t* lock,
  const libxs_predict_t* model, void* context,
  const double inputs[], const double candidate[], double prob[],
  libxs_predict_prob_info_t* info, int vocabulary, int nblend);
int libxs_predict_prob_observe(libxs_lock_t* lock,
  const libxs_predict_t* model, void* context,
  const double inputs[], int output, const double* candidate,
  double values[], double probs[], int capacity, double* novel,
  libxs_predict_prob_info_t* info, int vocabulary, int nblend);
int libxs_predict_prob_support(const libxs_predict_t* model,
  int output, double values[], int capacity);
```

These score a value the caller supplies, including one the model
would never pick. `prob` is a point query for P(y|x);
`prob_observe` reports the distribution over one discrete output
and then optionally observes the outcome.

- `context != NULL` — adaptive; the context's weights adapt over
  the stream and the model is not modified.
- `context == NULL` — frozen; the model's stored weights are used
  and never written, so results do not depend on call order.

`prob_commit` copies a context's weights into the model. Call it
before frozen scoring; without it, frozen scoring uses a uniform
prior and scores poorly.

`prob_support` returns the attested support of a discrete output
(distinct values, sorted ascending), writing up to `capacity`
entries and nothing at all when the support is larger.

## Calibration

```C
int libxs_predict_recalibrate_prob(libxs_predict_t* model,
  const double* inputs, const double* outputs, int nentries);
int libxs_predict_recalibrate_interval(libxs_predict_t* model,
  const double* inputs, const double* outputs, int nentries);
int libxs_predict_interval(const libxs_predict_t* model, int output,
  double lower, double upper, double* lower_out, double* upper_out);
int libxs_predict_probability(const libxs_predict_t* model,
  int output, double confidence, double* probability);
```

A confidence ranks queries; it is not a probability. A forest
carries a calibration curve fitted at build.

- probability: translates a confidence from eval into the
  probability that the reported RF class is correct. Returns
  EXIT_SUCCESS when a curve was applied, EXIT_FAILURE when the
  confidence passed through unchanged (still a ranking).
- recalibrate_prob: replaces a forest's curve with one fitted on
  rows the model was not built from (inputs: nentries * ninputs,
  outputs: nentries * noutputs, laid out as push takes them), e.g.
  after the deployment distribution changed. Fails for a model
  without a forest.
- recalibrate_interval: fits a correction of the prediction
  interval on such held-out rows. Requires a model built with
  `set_quantile` > 0; applies to any model kind.
- interval: applies that correction to an interval from eval.
  lower_out/upper_out always receive a value; EXIT_SUCCESS when
  corrected, EXIT_FAILURE when passed through unchanged.

## Persistence

```C
int libxs_predict_save(const libxs_predict_t* model,
  void* buffer, size_t* size);
libxs_predict_t* libxs_predict_load(
  const void* buffer, size_t size);
```

Save: pass buffer=NULL to query required size, then allocate
and call again. Load: returns a ready-to-eval model or NULL.

Load accepts every released format version (1, 2, and 3) and
defaults fields an older file does not carry. A v1.0.0 flat model
stores no global entry order, so it abstains from
`libxs_predict_inverse` and from recency weighting, also after
saving it again. Version 2 adds a CRC32 trailer, so a truncated
or corrupted file is rejected. Version 3 carries the members of a
series ensemble, the weight of the last value and the lines in a series
forecast, and of a forest the boosted trees, the levels of its categories, and the
pairs of inputs it reads. It also stores the trees of a forest packed
(`libxs_vpack` at level 1, and thresholds and leaves as an index into
the distinct values where that is smaller), without loss.

## CSV Import

```C
int libxs_predict_load_csv(libxs_predict_t* model,
  const char filename[], const char delims[],
  const char inputs[], const char outputs[],
  char header[], int header_size, char* delim_out);
```

Load delimited text and push entries. delims=NULL auto-detects
separator. inputs and outputs are comma-separated column names
(matched case-insensitively against the header line) or 0-based
indices, as many as the model's ninputs and noutputs; NULL
selects sequential columns. header (optional) receives the
header line, delim_out (optional) the delimiter in use. Returns
number of entries pushed, or -1 on error.

```C
int libxs_predict_load_csv_opts(libxs_predict_t* model,
  const char filename[], const libxs_predict_csv_t* opts);

typedef struct libxs_predict_csv_t {
  const char* delims;
  const char* inputs;
  const char* outputs;
  char* header;
  int header_size;
  char* delim_out;
  int nrows;
  int stride;
  int offset;
  int unique;
} libxs_predict_csv_t;
```

load_csv with the arguments in a struct, for loading a subset of
a large file. A zero-initialized struct (or opts=NULL) loads like
load_csv with every argument NULL or zero.

- nrows: stop after that many entries were pushed (0: whole file).
- stride: push every stride-th admissible row (0 or 1: every row).
- offset: admissible rows to skip before the first one taken.
- unique: 1 drops a row whose inputs and outputs equal an earlier
  row's (−0 equals 0, an absent input equals an absent one); 2
  adds one to the weight of the entry it repeats instead (a series
  model drops it). Rows that share only the inputs are kept.

With stride and offset, one file splits into disjoint parts that
each span the whole file. Unparsable and comment rows are not
admissible and do not shift the selection, and neither is a
repeat under unique, so no two parts hold the same row (under 2,
the part holding the first occurrence holds every copy).

## Structures

```C
typedef struct libxs_predict_info_t {
  const double* values;
  const double* error;
  const double* confidence;
  const double* variance;
  const double* lower;
  const double* upper;
  const int* interpolated;
  int noutputs;
  int cluster;
  double distance;
} libxs_predict_info_t;
```

Populated by eval when info is non-NULL. confidence holds
per-output confidence (0..1), incorporating:

- variety: kNN vote agreement (classify) or 1.0 (interpolation),
- coverage: cluster population and query centrality (when
  the floor is >0, see libxs_predict_build),
- consistency: round-trip penalty (when set_consistency>0).
lower/upper hold per-output prediction intervals (NULL when
set_quantile is 0, i.e. disabled). When enabled, bounds are
the distance-weighted quantiles from k neighbors scaled by
1/confidence. variance holds per-output neighbor disagreement.
cluster gives the assigned cluster index (-1 if blended).
distance gives normalized distance to nearest centroid.
Confidence is a ranking; see Calibration for a probability.

```C
typedef enum libxs_predict_pkind_t {
  LIBXS_PREDICT_PNONE = 0,
  LIBXS_PREDICT_PMASS = 1,
  LIBXS_PREDICT_PDENSITY = 2
} libxs_predict_pkind_t;

typedef struct libxs_predict_prob_info_t {
  const double* prob;
  const double* logprob;
  const double* zscore;
  const int* kind;
  const int* attested;
  const int* support;
  const double* novel;
  double total_logprob;
  int noutputs;
  int cluster;
  double entropy;
} libxs_predict_prob_info_t;
```

Populated by `libxs_predict_prob` and `libxs_predict_prob_observe`,
per output where not noted otherwise:

- prob: P(y|x), a mass or a density according to kind
  (PMASS: discrete output, PDENSITY: continuous output, PNONE: no
  result, e.g. a blended or RF output).
- logprob: base-2 log of prob; read it rather than prob, which
  underflows to zero for an improbable candidate.
- zscore: (y - yhat)/h in density mode, 0 in mass mode.
- attested: non-zero if the candidate is in the local
  neighborhood. support: distinct values in the local support;
  novel: mass reserved for values outside it (mass mode).
- total_logprob: sum of logprob over outputs, assuming the outputs
  are conditionally independent (not a calibrated joint
  likelihood).
- cluster: cluster serving the query (-1 if blended).
- entropy: entropy in bits of the scoring weights, 0 once
  committed and log2(nexperts) at the uniform prior; tells whether
  the weights are still settling.

```C
typedef struct libxs_predict_query_t {
  double compression;
  int ninputs;
  int noutputs;
  int version;    /* serialization version (current if built here) */
  int neighbors;  /* smallest resolved neighbor count, 0 if none */
  int order;
  int nclusters;
  int nentries;
  int corpus;     /* 0 if the entries cannot be rebuilt from */
  int iterations;
  int diff_order;
  int window;     /* effective sliding window (0 if series mode off) */
  int nbank;      /* window views built (1 when disabled) */
  int nscan;      /* entries in the LARGEST cluster */
  double escan;   /* entries an average query scans */
  int decompose;  /* decomposition mode in force */
  int coordinate; /* RANK, SCORE, or 0 if only scaled */
  int ncoord;     /* coordinates per stored point */
  int reach;      /* further clusters a flat vote gathers from, 0 for none */
  int nfocus;     /* outputs voting through a focus, 0 if every input is read */
  int series_level;   /* values a window's level is the mean of, 0 for none */
  int series_pyramid; /* non-zero if a window is read as a pyramid */
} libxs_predict_query_t;
```

Populated by query. compression = raw/model size ratio.
ninputs/noutputs = the model's shape, which a caller evaluating
into its own buffer sizes it from. order = polynomial order used.
diff_order = differencing order (0 if disabled).
reach, nfocus, series_level, and series_pyramid report what the build
settled on for `libxs_predict_set_reach`, `libxs_predict_set_focus`,
`libxs_predict_set_series_level`, and `libxs_predict_set_series_pyramid`,
which a trial at build may have chosen.

## Environment Variables

All are read at build and default to the behavior without them.

| Variable                        | Effect                                                              |
| ------------------------------- | ------------------------------------------------------------------- |
| `LIBXS_PREDICT_WINDOW_FOLDS`    | Held-back splits scored per candidate window when `set_series` is given a negative window (default 3, at least 1). |
| `LIBXS_PREDICT_DECOMPOSE_FOLDS` | Folds scored per candidate when the decomposition or the coordinate is chosen by trial (default 3 for a series, 1 otherwise; 0 or less keeps the default). The lines of a series are fitted for three folds and take no share with another number. |
| `LIBXS_PREDICT_REFINE`          | Overrides `libxs_predict_set_refine` (same values). |
| `LIBXS_PREDICT_REACH`           | Overrides `libxs_predict_set_reach` at build (same values, `none` for `LIBXS_PREDICT_REACH_NONE`). |
| `LIBXS_PREDICT_FOCUS`           | Overrides `libxs_predict_set_focus` at build (same values, `none` for `LIBXS_PREDICT_FOCUS_NONE`). |
| `LIBXS_PREDICT_LEVEL`           | Overrides `libxs_predict_set_series_level` at build (same values). |
| `LIBXS_PREDICT_PYRAMID`         | Overrides `libxs_predict_set_series_pyramid` at build (same values). |
| `LIBXS_PREDICT_ENSEMBLE`        | Overrides `libxs_predict_set_series_ensemble` at build (same values). |
| `LIBXS_PREDICT_PERSIST`         | 0 leaves a series forecast as the model gives it instead of drawing it toward the last value as far as the build measured (as `libxs_predict_set_series_persist` with 0). |
| `LIBXS_PREDICT_GLOBAL`          | 0 lets a series query read the nearest windows of its cluster only, as before 2.1; by default it reads those of the whole series. |
| `LIBXS_PREDICT_LOSS`            | Overrides `libxs_predict_set_loss` at build (same values; 0 resets both families). |
| `LIBXS_PREDICT_CATEGORY`        | 0 leaves categories to `libxs_predict_set_category` alone: an input the caller said nothing about is none. |
| `LIBXS_PREDICT_PAIRS`           | 0 keeps the boosted trees from trying sums and differences of two inputs. By default up to 16 are chosen by what they tell about the outputs beyond either input, and an output reads them where its held-back loss falls by more than two standard errors. No series. |
| `LIBXS_PREDICT_LINES`           | 0 keeps the linear model out of the forest's answers. By default an output's held-back rows choose its share, half of which is taken if they gain by more than one standard error. Also turns off the lines of a series forecast (as `libxs_predict_set_series_lines`). |
| `LIBXS_PREDICT_SMOOTH`          | 0 keeps the smoother (kernel ridge regression over at most 4096 rows) out of the forest's answers. By default an output's held-back rows choose its share, if they gain by any. It costs build time and a larger model, as the model keeps the rows it reads. No series, and no output of more than 32 classes. |
| `LIBXS_PREDICT_RF_FRONTIER`     | N > 0 builds each forest tree in up to N (at most 64) frontier parts; the trees are the same. Off by default. |
| `LIBXS_PREDICT_RF_RANDOM`       | Split kind of a regression forest: 1 cuts at random points (extremely randomized trees), 0 at the best point; unset, it is scored per output at build. |
| `LIBXS_PREDICT_RF_SEED`         | Seed of the forest's bootstraps, split trials and held-back rows (default 1013). Other seeds draw other forests of the same kind, to measure how much a result owes to the draw. |
| `LIBXS_PREDICT_RF_RATE`         | Step of the boosted trees that join a forest (default 0.05, at most 1); 0 or less leaves the forest alone. A forest of a named size corrects its leaves with this step instead (default 0.1): a quantity by default, a class only if the variable is set. |
