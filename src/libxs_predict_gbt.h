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
 * Boosted trees beside the forest. A bagged forest averages trees that each
 * solve the whole task; boosted trees are small and each fits what the ones
 * before it left wrong, by the gradient of the loss (log-loss of a class,
 * squared error of a quantity). Which of the two serves an output better is
 * data's to say, so rows held back from the boosting weigh them per output. The
 * same rows tell how deep an output's trees go, and whether they are better off
 * with sums and differences of two inputs (libxs_predict_pair.h).
 */

/** Step of a tree, which the RF_RATE environment variable overrides. */
#if !defined(LIBXS_PREDICT_GBT_RATE)
#  define LIBXS_PREDICT_GBT_RATE 0.05
#endif

/** Rounds at most, and rounds the held-back rows may fail to improve. */
#if !defined(LIBXS_PREDICT_GBT_ROUNDS)
#  define LIBXS_PREDICT_GBT_ROUNDS 4000
#endif
#if !defined(LIBXS_PREDICT_GBT_PATIENCE)
#  define LIBXS_PREDICT_GBT_PATIENCE 25
#endif
/**
 * Splits between the root and a leaf at most. The held-back rows choose between
 * this depth and those a span less and more (span of zero: this depth), because
 * the depth that serves an output does not follow from the size of the table.
 */
#if !defined(LIBXS_PREDICT_GBT_DEPTH)
#  define LIBXS_PREDICT_GBT_DEPTH 6
#endif
#if !defined(LIBXS_PREDICT_GBT_SPAN)
#  define LIBXS_PREDICT_GBT_SPAN 2
#endif
/* Held-back rows from which a gain of deeper trees rules out shallower ones untried. */
#if !defined(LIBXS_PREDICT_GBT_NFIRM)
#  define LIBXS_PREDICT_GBT_NFIRM 4096
#endif
/** Shares of the rows a tree sees and of the inputs a node tries. */
#if !defined(LIBXS_PREDICT_GBT_ROWS)
#  define LIBXS_PREDICT_GBT_ROWS 0.8
#endif
#if !defined(LIBXS_PREDICT_GBT_INPUTS)
#  define LIBXS_PREDICT_GBT_INPUTS 0.5
#endif
/** Curvature added to a leaf's own, and the least a child must hold. */
#if !defined(LIBXS_PREDICT_GBT_LAMBDA)
#  define LIBXS_PREDICT_GBT_LAMBDA 1.0
#endif
#if !defined(LIBXS_PREDICT_GBT_MINHESS)
#  define LIBXS_PREDICT_GBT_MINHESS 1.0
#endif
/** Rows times tried inputs from which the tasks share one tree. */
#if !defined(LIBXS_PREDICT_GBT_GRAIN)
#  define LIBXS_PREDICT_GBT_GRAIN 32768
#endif
/** Rows of a node partitioned as one unit of work. */
#if !defined(LIBXS_PREDICT_GBT_CHUNK)
#  define LIBXS_PREDICT_GBT_CHUNK 32768
#endif
/** Held-back rows below which nothing is boosted. */
#if !defined(LIBXS_PREDICT_GBT_MINHOLD)
#  define LIBXS_PREDICT_GBT_MINHOLD 10
#endif
/** The bin of an absent value, past every other: at most this many bins. */
#define INTERNAL_LIBXS_PREDICT_GBT_ABSENT 255
#define INTERNAL_LIBXS_PREDICT_GBT_MAXDEPTH (LIBXS_PREDICT_GBT_DEPTH + LIBXS_PREDICT_GBT_SPAN)
#define INTERNAL_LIBXS_PREDICT_GBT_NODES (2 << INTERNAL_LIBXS_PREDICT_GBT_MAXDEPTH)
/** Steps of the weight between forest and boosted trees. */
#define INTERNAL_LIBXS_PREDICT_GBT_NWEIGHT 4
/** Steps of the share that lines or smoother take. */
#define INTERNAL_LIBXS_PREDICT_GBT_NSHARE 20
#define INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(MODEL, ROW) \
  ((0 != (MODEL)->has_eweight) ? (MODEL)->entries[ROW].weight : 1.0)

/** Gradient of the loss at a row, and its curvature. */
typedef struct internal_libxs_predict_gbt_pair_t {
  float g, h;
} internal_libxs_predict_gbt_pair_t;

/** The best split one input offers a node (feature negative: none), with the node's sums. */
typedef struct internal_libxs_predict_gbt_split_t {
  double gain, gs, hs, gl, hl;
  int feature, bin, miss_left;
} internal_libxs_predict_gbt_split_t;

/** Rows [begin, end) of a node: how many go left, and where both parts go. */
typedef struct internal_libxs_predict_gbt_unit_t {
  int node, begin, end, nleft, left, right;
} internal_libxs_predict_gbt_unit_t;

/** What boosting one output needs; one per output at a time, shared by the team on it. */
typedef struct internal_libxs_predict_gbt_work_t {
  libxs_barrier_t* team;
  double *f, *q, *loss; /* scores, class shares, and the held-back losses */
  double *best, *least; /* scores and held-back losses of the best round */
  double *fair; /* scores of the round that suits the other half of the held-back rows best */
  double half[2]; /* the least either half lost */
  double *best0, *least0, *fair0; /* those to beat, while a depth or the pairs are on trial */
  float* y; /* label, or the quantity in units of its spread */
  int* rows[2]; /* a level's rows by node, and the next level's */
  internal_libxs_predict_gbt_pair_t* gh[2];
  unsigned char* bag; /* rows the tree in progress was grown from */
  internal_libxs_predict_gbt_split_t* split;
  internal_libxs_predict_gbt_unit_t* unit;
  int* offset; /* rows each task found in the bag */
  /* of the rows that weigh the answers: the forest's leaves, their number, the answer */
  int *leaf, *cover;
  double *dist, *other; /* and that of the model that may join */
  internal_libxs_predict_line_fit_t* line;
  internal_libxs_predict_smooth_fit_t* smooth;
  internal_libxs_predict_rf_build_node_t node[INTERNAL_LIBXS_PREDICT_GBT_NODES];
  int cut[INTERNAL_LIBXS_PREDICT_GBT_NODES]; /* the bin a node splits at */
  int at[INTERNAL_LIBXS_PREDICT_GBT_NODES], count[INTERNAL_LIBXS_PREDICT_GBT_NODES];
  double mean, scale;
  size_t seed;
  int m, nfsel, depth; /* inputs the trees read, those a node tries, and the splits */
  int kn, regress, nnodes, nunit;
  volatile int next, failed;
} internal_libxs_predict_gbt_work_t;

/** What every output's boosting reads. */
typedef struct internal_libxs_predict_gbt_ctx_t {
  unsigned char* bins; /* a column of rows per input */
  double* cuts; /* per input: bin b holds the values up to cut b */
  int* ncuts;
  unsigned char* hold; /* per row: zero, or which half of the held-back rows (1, 2) */
  int *held, *sample; /* the held-back rows, and those that weigh the answers */
  int nheld, nsample, solo;
  double rate;
  internal_libxs_predict_cat_t pair[LIBXS_PREDICT_PAIR_MAX]; /* inputs past the model's */
  internal_libxs_predict_pair_ctx_t* pair_ctx;
  int npair;
  internal_libxs_predict_gbt_work_t work;
  internal_libxs_predict_line_ctx_t* line; /* NULL: no lines */
  internal_libxs_predict_smooth_ctx_t* smooth; /* NULL: no smoother */
  volatile int next, failed;
  volatile int paired, lined, bent; /* an output reads the pairs, lines, or smoother */
} internal_libxs_predict_gbt_ctx_t;


/**
 * The float nearest to a value, unless that is out of its range. Gradients are
 * floats, so a tree knows no value better, and a file stores a float in half the
 * room of a double. Rounding at build rather than in the file makes a loaded model
 * answer as the one that was saved.
 */
LIBXS_API_INLINE double internal_libxs_predict_gbt_round(double value)
{
  const double a = LIBXS_FABS(value);
  return (1E-30 < a && 1E30 > a) ? (double)(float)value : value;
}


/** A cut between two values of an input, as a float where that still parts them. */
LIBXS_API_INLINE double internal_libxs_predict_gbt_cut(double lo, double hi)
{
  const double mid = 0.5 * (lo + hi), cut = internal_libxs_predict_gbt_round(mid);
  return (lo <= cut && cut < hi) ? cut : mid;
}


/** Number of inputs a node tries out of m. */
LIBXS_API_INLINE int internal_libxs_predict_gbt_nfsel(int m)
{
  return LIBXS_CLMP((int)(m * LIBXS_PREDICT_GBT_INPUTS + 0.5), 1, m);
}


/**
 * Shrinkage of the boosted trees, or zero where the forest is to answer alone:
 * if the caller names the number of trees, which bounds the size of the model,
 * or if the corpus is too small to hold rows back.
 */
LIBXS_API_INLINE double internal_libxs_predict_gbt_rate(const libxs_predict_t* model)
{
  const char* const env = getenv("LIBXS_PREDICT_RF_RATE");
  double result = 0;
  if (0 >= model->rf_ntrees && 0 < model->ninputs && UINT16_MAX > model->ninputs
    && LIBXS_PREDICT_GBT_MINHOLD <= model->nentries / LIBXS_PREDICT_RF_HOLD)
  {
    result = (NULL != env && '\0' != *env) ? atof(env) : LIBXS_PREDICT_GBT_RATE;
  }
  return (0 < result && 1 >= result) ? result : 0;
}


/** Whether a tree draws a row: a hash of the pair, hence the same for any number of tasks. */
LIBXS_API_INLINE int internal_libxs_predict_gbt_draw(int row, int tree, size_t seed)
{
  uint64_t u = (uint64_t)row * 0x9E3779B97F4A7C15uLL
    + (uint64_t)(tree + 1) * 0xBF58476D1CE4E5B9uLL + (uint64_t)seed;
  u = (u ^ (u >> 30)) * 0xBF58476D1CE4E5B9uLL;
  u = (u ^ (u >> 27)) * 0x94D049BB133111EBuLL;
  u ^= u >> 31;
  return ((double)(u >> 11) * (1.0 / 9007199254740992.0) < LIBXS_PREDICT_GBT_ROWS) ? 1 : 0;
}


/** Class shares of kn scores (one score: q[0] is the share of the second class). */
LIBXS_API_INLINE void internal_libxs_predict_gbt_link(const double* f, int kn, double* q)
{
  if (1 == kn) q[0] = 1.0 / (1.0 + exp(-f[0]));
  else {
    double top = f[0], sum = 0;
    int k;
    for (k = 1; k < kn; ++k) top = LIBXS_MAX(top, f[k]);
    for (k = 0; k < kn; ++k) {
      q[k] = exp(f[k] - top);
      sum += q[k];
    }
    for (k = 0; k < kn; ++k) q[k] /= sum;
  }
}


/** The class distribution (nc entries) or the quantity that kn scores stand for. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_read(const double* f,
  int kn, int regress, double* dist)
{
  if (0 != regress) dist[0] = f[0];
  else if (1 == kn) {
    internal_libxs_predict_gbt_link(f, 1, dist + 1);
    dist[0] = 1.0 - dist[1];
  }
  else internal_libxs_predict_gbt_link(f, kn, dist);
}


/** Bins of the inputs [begin, end): one per value where they are few, else quantiles. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_bins(const libxs_predict_t* model,
  internal_libxs_predict_gbt_ctx_t* c, int begin, int end)
{
  const int p = model->nentries, m = model->ninputs, nbins = INTERNAL_LIBXS_PREDICT_GBT_ABSENT;
  const int ns = LIBXS_MIN(p, LIBXS_PREDICT_RF_SKETCH);
  int pool = 0, i, j, k;
  double* const v = (double*)LIBXS_PREDICT_MALLOC((size_t)ns * sizeof(double), pool);
  if (NULL != v) {
    for (j = begin; j < end; ++j) {
      double* const cut = c->cuts + (size_t)j * nbins;
      unsigned char* const bin = c->bins + (size_t)j * p;
      const internal_libxs_predict_cat_t* const pair = (m <= j) ? (c->pair + j - m) : NULL;
      int n = 0, distinct = 0, nc = 0;
      for (i = 0; i < ns; ++i) {
        const double* const inputs = model->entries[(size_t)i * p / ns].inputs;
        const double x = (NULL == pair) ? inputs[j]
          : internal_libxs_predict_pair_value(pair, inputs);
        if (0 != LIBXS_NOTNAN(x)) v[n++] = x;
      }
      if (1 < n) libxs_sort(v, n, sizeof(*v), libxs_cmp_f64, NULL);
      for (i = 0; i < n; ++i) distinct += (0 == i || v[i-1] < v[i]) ? 1 : 0;
      if (nbins >= distinct) {
        for (i = 1; i < n; ++i) {
          if (v[i-1] < v[i]) cut[nc++] = internal_libxs_predict_gbt_cut(v[i-1], v[i]);
        }
      }
      else for (k = 1; k < nbins; ++k) {
        int at = LIBXS_MAX((int)((size_t)k * n / nbins), 1);
        while (at < n && v[at-1] == v[at]) ++at; /* a cut lies between two values */
        if (at < n) {
          const double x = internal_libxs_predict_gbt_cut(v[at-1], v[at]);
          if (0 == nc || cut[nc-1] < x) cut[nc++] = x;
        }
      }
      c->ncuts[j] = nc;
      for (i = 0; i < p; ++i) {
        const double* const inputs = model->entries[i].inputs;
        const double x = (NULL == pair) ? inputs[j]
          : internal_libxs_predict_pair_value(pair, inputs);
        int lo = 0, hi = nc;
        if (0 == LIBXS_NOTNAN(x)) lo = INTERNAL_LIBXS_PREDICT_GBT_ABSENT;
        else while (lo < hi) {
          const int mid = (lo + hi) / 2;
          if (x <= cut[mid]) hi = mid;
          else lo = mid + 1;
        }
        bin[i] = (unsigned char)lo;
      }
    }
    LIBXS_PREDICT_FREE(v, pool);
  }
  else if (begin < end) LIBXS_ATOMIC_STORE(&c->failed, 1, LIBXS_ATOMIC_SEQ_CST);
}


/** Best split of n rows of a node by one input; absent values are tried on both sides. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_search(
  const internal_libxs_predict_gbt_ctx_t* c, int p, int feature, const int* rows,
  const internal_libxs_predict_gbt_pair_t* gh, int n,
  internal_libxs_predict_gbt_split_t* split)
{
  const int absent = INTERNAL_LIBXS_PREDICT_GBT_ABSENT, nc = c->ncuts[feature];
  const unsigned char* const bin = c->bins + (size_t)feature * p;
  const double lambda = LIBXS_PREDICT_GBT_LAMBDA, minhess = LIBXS_PREDICT_GBT_MINHESS;
  double hist[INTERNAL_LIBXS_PREDICT_GBT_ABSENT + 1][2], gm, hm;
  int i, b;
  memset(hist, 0, (size_t)(nc + 1) * sizeof(*hist));
  hist[absent][0] = hist[absent][1] = 0;
  for (i = 0; i < n; ++i) {
    double* const a = hist[bin[rows[i]]];
    a[0] += gh[i].g;
    a[1] += gh[i].h;
  }
  gm = hist[absent][0];
  hm = hist[absent][1];
  split->gs = gm;
  split->hs = hm;
  for (b = 0; b <= nc; ++b) {
    split->gs += hist[b][0];
    split->hs += hist[b][1];
  }
  split->feature = -1;
  split->gain = 1E-6;
  if (2 * minhess <= split->hs) {
    const double parent = split->gs * split->gs / (split->hs + lambda);
    const int nsides = (0 < hm) ? 2 : 1;
    double gl = 0, hl = 0;
    /* past the last cut all present values are left and the absent ones right */
    for (b = 0; b < nc || (b == nc && 0 < hm); ++b) {
      if (0 < hist[b][1]) {
        int side;
        gl += hist[b][0];
        hl += hist[b][1];
        for (side = 0; side < ((b < nc) ? nsides : 1); ++side) {
          const double g1 = gl + ((0 != side) ? gm : 0), h1 = hl + ((0 != side) ? hm : 0);
          const double g2 = split->gs - g1, h2 = split->hs - h1;
          if (minhess <= h1 && minhess <= h2) {
            const double gain = g1 * g1 / (h1 + lambda) + g2 * g2 / (h2 + lambda) - parent;
            if (split->gain < gain) {
              split->gain = gain;
              split->gl = g1;
              split->hl = h1;
              split->feature = feature;
              split->bin = b;
              split->miss_left = side;
            }
          }
        }
      }
    }
  }
}


/** The side of a node's split a row's bin takes. */
LIBXS_API_INLINE int internal_libxs_predict_gbt_left(
  const internal_libxs_predict_gbt_work_t* w, int node, int bin)
{
  return (INTERNAL_LIBXS_PREDICT_GBT_ABSENT == bin)
    ? w->node[node].miss_left : (bin <= w->cut[node]);
}


/**
 * Grows the tree of class k at a round, level by level, and adds it to the scores
 * of every row. Each stage is split across the team and sums in the order of the
 * rows, so the tree does not depend on the number of tasks.
 */
LIBXS_API_INLINE void internal_libxs_predict_gbt_tree(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  const unsigned char* hold, int tree, int k, int tid, int ntasks)
{
  const int p = model->nentries, m = w->m, nfsel = w->nfsel, kn = w->kn;
  const double lambda = LIBXS_PREDICT_GBT_LAMBDA;
  int begin, end, i, n = 0, depth, first = 0, last = 1;
  internal_libxs_predict_split(p, tid, ntasks, &begin, &end);
  for (i = begin; i < end; ++i) {
    w->bag[i] = (unsigned char)((NULL == hold || 0 == hold[i])
      ? internal_libxs_predict_gbt_draw(i, tree, w->seed) : 0);
    n += w->bag[i];
  }
  w->offset[tid] = n;
  libxs_barrier_wait(w->team);
  for (i = 0, n = 0; i < tid; ++i) n += w->offset[i];
  for (i = begin; i < end; ++i) {
    if (0 != w->bag[i]) {
      const double ew = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, i);
      internal_libxs_predict_gbt_pair_t* const gh = w->gh[0] + n;
      if (0 != w->regress) {
        gh->g = (float)(ew * (w->f[i] - w->y[i]));
        gh->h = (float)ew;
      }
      else {
        const double s = w->q[(size_t)i * kn + k];
        const int hit = ((1 == kn) ? 1 : k) == (int)w->y[i];
        gh->g = (float)(ew * (s - ((0 != hit) ? 1.0 : 0.0)));
        /* a softmax has one score more than it needs, and its step is halved */
        gh->h = (float)(ew * LIBXS_MAX(((1 == kn) ? 1 : 2) * s * (1 - s), 1E-16));
      }
      w->rows[0][n++] = i;
    }
  }
  libxs_barrier_wait(w->team);
  if (0 == tid) {
    w->nnodes = 1;
    w->next = 0;
    w->at[0] = 0;
    for (i = 0, n = 0; i < ntasks; ++i) n += w->offset[i];
    w->count[0] = n;
  }
  libxs_barrier_wait(w->team);
  for (depth = 0; first < last; ++depth) {
    const int nsearch = (w->depth > depth) ? ((last - first) * nfsel) : 0;
    const int grab = LIBXS_MAX(nsearch / (ntasks * 16), 1);
    int *const src = w->rows[depth & 1], *const dst = w->rows[1 - (depth & 1)];
    internal_libxs_predict_gbt_pair_t* const gsrc = w->gh[depth & 1];
    internal_libxs_predict_gbt_pair_t* const gdst = w->gh[1 - (depth & 1)];
    int u;
    while (0 < nsearch
      && nsearch > (i = LIBXS_ATOMIC_FETCH_ADD(&w->next, grab, LIBXS_ATOMIC_SEQ_CST)))
    {
      const int stop = LIBXS_MIN(i + grab, nsearch);
      for (; i < stop; ++i) {
        const int node = first + i / nfsel;
        const int feature = internal_libxs_predict_rf_feat(i % nfsel, m,
          w->seed + (size_t)(tree + 1) * 0x51ED27u + (size_t)node * 0x9E3779B9u);
        internal_libxs_predict_gbt_search(c, p, feature,
          src + w->at[node], gsrc + w->at[node], w->count[node], w->split + i);
      }
    }
    libxs_barrier_wait(w->team);
    if (0 == tid) { /* the level's splits, and the rows to move in units */
      int node;
      w->nunit = 0;
      for (node = first; node < last; ++node) {
        internal_libxs_predict_rf_build_node_t* const nd = w->node + node;
        const internal_libxs_predict_gbt_split_t* const cand =
          w->split + (size_t)(node - first) * nfsel;
        int top = 0;
        if (0 < nsearch) {
          for (i = 1; i < nfsel; ++i) {
            if (0 <= cand[i].feature
              && (0 > cand[top].feature || cand[top].gain < cand[i].gain))
            {
              top = i;
            }
          }
          if (0 == node) nd->value = -cand->gs / (cand->hs + lambda);
        }
        nd->feature = (0 < nsearch) ? cand[top].feature : -1;
        if (0 <= nd->feature) {
          const internal_libxs_predict_gbt_split_t* const s = cand + top;
          const int left = w->nnodes, right = w->nnodes + 1;
          w->cut[node] = s->bin;
          nd->miss_left = s->miss_left;
          nd->threshold = (s->bin < c->ncuts[s->feature]) ? c->cuts[
            (size_t)s->feature * INTERNAL_LIBXS_PREDICT_GBT_ABSENT + s->bin] : HUGE_VAL;
          nd->left = left;
          nd->right = right;
          w->node[left].value = -s->gl / (s->hl + lambda);
          w->node[right].value = -(s->gs - s->gl) / (s->hs - s->hl + lambda);
          w->nnodes += 2;
        }
        for (i = 0; i < w->count[node]; i += LIBXS_PREDICT_GBT_CHUNK) {
          internal_libxs_predict_gbt_unit_t* const un = w->unit + w->nunit++;
          un->node = node;
          un->begin = w->at[node] + i;
          un->end = w->at[node] + LIBXS_MIN(i + LIBXS_PREDICT_GBT_CHUNK, w->count[node]);
        }
      }
      w->next = 0;
    }
    libxs_barrier_wait(w->team);
    while (w->nunit > (u = LIBXS_ATOMIC_FETCH_ADD(&w->next, 1, LIBXS_ATOMIC_SEQ_CST))) {
      internal_libxs_predict_gbt_unit_t* const un = w->unit + u;
      const internal_libxs_predict_rf_build_node_t* const nd = w->node + un->node;
      if (0 <= nd->feature) {
        const unsigned char* const bin = c->bins + (size_t)nd->feature * p;
        for (i = un->begin, n = 0; i < un->end; ++i) {
          n += internal_libxs_predict_gbt_left(w, un->node, bin[src[i]]);
        }
        un->nleft = n;
      }
      else for (i = un->begin; i < un->end; ++i) {
        w->f[(size_t)src[i] * kn + k] += c->rate * nd->value;
      }
    }
    libxs_barrier_wait(w->team);
    if (0 == tid) { /* a node's rows stay together, the left child's first */
      for (u = 0; u < w->nunit; ) {
        const int node = w->unit[u].node;
        const internal_libxs_predict_rf_build_node_t* const nd = w->node + node;
        int nl = 0, v = u;
        if (0 <= nd->feature) {
          for (; v < w->nunit && node == w->unit[v].node; ++v) {
            w->unit[v].left = w->at[node] + nl;
            nl += w->unit[v].nleft;
          }
          for (i = u, n = 0; i < v; ++i) {
            w->unit[i].right = w->at[node] + nl + n;
            n += w->unit[i].end - w->unit[i].begin - w->unit[i].nleft;
          }
          w->at[nd->left] = w->at[node];
          w->count[nd->left] = nl;
          w->at[nd->right] = w->at[node] + nl;
          w->count[nd->right] = n;
        }
        else while (v < w->nunit && node == w->unit[v].node) ++v;
        u = v;
      }
      w->next = 0;
    }
    libxs_barrier_wait(w->team);
    while (w->nunit > (u = LIBXS_ATOMIC_FETCH_ADD(&w->next, 1, LIBXS_ATOMIC_SEQ_CST))) {
      const internal_libxs_predict_gbt_unit_t* const un = w->unit + u;
      const internal_libxs_predict_rf_build_node_t* const nd = w->node + un->node;
      if (0 <= nd->feature) {
        const unsigned char* const bin = c->bins + (size_t)nd->feature * p;
        int l = un->left, r = un->right;
        for (i = un->begin; i < un->end; ++i) {
          const int left = internal_libxs_predict_gbt_left(w, un->node, bin[src[i]]);
          const int j = (0 != left) ? l++ : r++;
          dst[j] = src[i];
          gdst[j] = gsrc[i];
        }
      }
    }
    first = last;
    libxs_barrier_wait(w->team);
    last = w->nnodes;
    if (0 == tid) w->next = 0;
    libxs_barrier_wait(w->team);
  }
  for (i = begin; i < end; ++i) { /* the rows the tree was not grown from */
    if (0 == w->bag[i]) {
      int node = 0;
      while (0 <= w->node[node].feature) {
        const int bin = c->bins[(size_t)w->node[node].feature * p + i];
        node = (0 != internal_libxs_predict_gbt_left(w, node, bin))
          ? w->node[node].left : w->node[node].right;
      }
      w->f[(size_t)i * kn + k] += c->rate * w->node[node].value;
    }
  }
  libxs_barrier_wait(w->team);
}


/**
 * Boosts one output from the prior of its rows. With hold, its rows fit nothing
 * and stop the rounds (at most `rounds`), and of the best round work->best keeps
 * the scores of the rows that weigh the answers and work->least the losses.
 * work->fair keeps the scores of either half of these rows in the round the other
 * half loses least in, of all calls until work->half is reset: to the rows that
 * chose it a round looks better than it is, which leaves less to any other model.
 * Without hold the trees of all rounds are kept. Returns the number of rounds, zero
 * if it failed.
 */
LIBXS_API_INLINE int internal_libxs_predict_gbt_fit(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  internal_libxs_predict_gbt_t* out, const unsigned char* hold, int rounds, int tid, int ntasks)
{
  const int p = model->nentries, kn = w->kn;
  double least = HUGE_VAL;
  int result = 0, stop = 0, begin, end, r, k, i;
  internal_libxs_predict_split(p, tid, ntasks, &begin, &end);
  if (0 == tid) {
    double sum[128] = { 0 }, sw = 0;
    for (i = 0; i < p; ++i) if (NULL == hold || 0 == hold[i]) {
      const double ew = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, i);
      if (0 != w->regress) sum[0] += ew * w->y[i];
      else sum[(int)w->y[i]] += ew;
      sw += ew;
    }
    for (k = 0; k < kn; ++k) {
      const int c1 = (0 == w->regress && 1 == kn) ? 1 : k;
      const double s = LIBXS_CLMP(sum[c1] / sw, 1E-6, 1 - 1E-6);
      out->bias[k] = (0 != w->regress) ? (sum[0] / sw)
        : ((1 == kn) ? log(s / (1 - s)) : log(s));
    }
  }
  libxs_barrier_wait(w->team);
  for (i = begin; i < end; ++i) {
    for (k = 0; k < kn; ++k) w->f[(size_t)i * kn + k] = out->bias[k];
  }
  for (r = 0; r < rounds && 0 == stop; ++r) {
    if (0 == w->regress) for (i = begin; i < end; ++i) {
      internal_libxs_predict_gbt_link(w->f + (size_t)i * kn, kn, w->q + (size_t)i * kn);
    }
    for (k = 0; k < kn; ++k) {
      const int tree = r * kn + k;
      internal_libxs_predict_gbt_tree(model, c, w, hold, tree, k, tid, ntasks);
      if (NULL == hold && 0 == tid) {
        for (i = 0; i < w->nnodes; ++i) {
          w->node[i].value = internal_libxs_predict_gbt_round(
            w->node[i].value * c->rate * w->scale);
        }
        out->trees[tree].nnodes = internal_libxs_predict_rf_pack_tree(
          w->node, w->nnodes, &out->trees[tree].nodes);
        if (0 >= out->trees[tree].nnodes) stop = 1;
      }
    }
    if (NULL != hold) {
      int hbegin, hend;
      internal_libxs_predict_split(c->nheld, tid, ntasks, &hbegin, &hend);
      for (i = hbegin; i < hend; ++i) {
        const int row = c->held[i];
        const double* const f = w->f + (size_t)row * kn;
        if (0 != w->regress) w->loss[i] = (f[0] - w->y[row]) * (f[0] - w->y[row]);
        else {
          double q[128];
          internal_libxs_predict_gbt_read(f, kn, 0, q);
          w->loss[i] = -log(LIBXS_MAX(q[(int)w->y[row]], 1E-300));
        }
        w->loss[i] *= INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, row);
      }
      libxs_barrier_wait(w->team);
      if (0 == tid) {
        double half[2] = { 0, 0 }, loss;
        for (i = 0; i < c->nheld; ++i) half[hold[c->held[i]] - 1] += w->loss[i];
        loss = half[0] + half[1];
        for (k = 0; k < 2; ++k) {
          if (0 >= half[k]) half[k] = loss; /* equal inputs left the half without a row */
          if (half[k] < w->half[k]) {
            w->half[k] = half[k];
            for (i = 0; i < c->nsample; ++i) if (k != hold[c->sample[i]] - 1) {
              memcpy(w->fair + (size_t)i * kn, w->f + (size_t)c->sample[i] * kn,
                (size_t)kn * sizeof(double));
            }
          }
        }
        if (loss < least) {
          least = loss;
          result = r + 1;
          memcpy(w->least, w->loss, (size_t)c->nheld * sizeof(double));
          for (i = 0; i < c->nsample; ++i) {
            memcpy(w->best + (size_t)i * kn, w->f + (size_t)c->sample[i] * kn,
              (size_t)kn * sizeof(double));
          }
        }
        else if (LIBXS_PREDICT_GBT_PATIENCE <= r + 1 - result) stop = 1;
      }
    }
    stop = libxs_barrier_bcast(w->team, tid, 0, stop);
  }
  if (NULL == hold && 0 == stop) result = rounds;
  if (0 == tid) {
    for (k = 0; k < kn; ++k) out->bias[k] = out->bias[k] * w->scale + w->mean;
  }
  return libxs_barrier_bcast(w->team, tid, 0, result);
}


/**
 * The forest's answer to the rows that weigh the answers, each from the trees
 * whose bootstrap left it out: nc entries per row (zeros where no tree did).
 */
LIBXS_API_INLINE void internal_libxs_predict_gbt_forest(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w, int oi,
  int tid, int ntasks)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  const int p = model->nentries, nc = rf->nclass[oi];
  const int nb = internal_libxs_predict_rf_nunits(rf, p);
  const internal_libxs_predict_rf_tree_t* const trees = rf->trees + (size_t)oi * rf->ntrees;
  const size_t boot_n = (size_t)nb * 2 + 1, coprime = libxs_coprime2(boot_n);
  const int* const rep = model->input_rep;
  int *const leaf = w->leaf, *const cover = w->cover;
  double* const dist = w->dist;
  int pool = 0, begin, end, t, i, k;
  unsigned char* const oob = (unsigned char*)LIBXS_PREDICT_MALLOC((size_t)p, pool);
  internal_libxs_predict_split(rf->ntrees, tid, ntasks, &begin, &end);
  if (NULL == oob) LIBXS_ATOMIC_STORE(&w->failed, 1, LIBXS_ATOMIC_SEQ_CST);
  else for (t = begin; t < end; ++t) {
    internal_libxs_predict_rf_oob(rf, oob, rep, oi * rf->ntrees + t, boot_n, coprime, nb, p);
    for (i = 0; i < c->nsample; ++i) {
      const int row = c->sample[i];
      leaf[(size_t)t * c->nsample + i] = (0 != oob[(NULL != rep) ? rep[row] : row])
        ? internal_libxs_predict_rf_leafof(&trees[t], model->entries[row].inputs) : -1;
    }
  }
  LIBXS_PREDICT_FREE(oob, pool);
  libxs_barrier_wait(w->team);
  if (0 == tid && 0 == w->failed) {
    const double power = (NULL != rf->power) ? rf->power[oi] : 1.0;
    memset(cover, 0, (size_t)c->nsample * sizeof(int));
    memset(dist, 0, (size_t)c->nsample * nc * sizeof(double));
    for (t = 0; t < rf->ntrees; ++t) {
      for (i = 0; i < c->nsample; ++i) {
        const int li = leaf[(size_t)t * c->nsample + i];
        if (0 <= li) {
          const internal_libxs_predict_rf_node_t* const nd = trees[t].nodes + li;
          if (0 != w->regress) dist[i] += nd->value;
          else if (nc > nd->label) {
            dist[(size_t)i * nc + nd->label] += (0 < nd->data.leafp) ? nd->data.leafp : 1.0;
          }
          ++cover[i];
        }
      }
    }
    for (i = 0; i < c->nsample; ++i) if (0 < cover[i]) {
      double* const d = dist + (size_t)i * nc;
      if (0 != w->regress) d[0] /= cover[i];
      else {
        double sum = 0;
        for (k = 0; k < nc; ++k) {
          d[k] = pow((d[k] + 1.0 / nc) / (cover[i] + 1.0), power);
          sum += d[k];
        }
        for (k = 0; k < nc; ++k) d[k] /= sum;
      }
    }
  }
}


/**
 * How many rows the model's answer counts for beside the stored rows that equal
 * a query, or negative where they get no vote. Fitted on the held-back rows that
 * share their inputs, each without its own output, and kept only for a gain of
 * LIBXS_PREDICT_RF_POWER_Z standard errors. A corpus with hardly any such rows
 * cannot tell: a stored row is then trusted as in the other modes, a quantity as
 * it is and a class as one row beside the model's distribution.
 */
LIBXS_API_INLINE double internal_libxs_predict_gbt_prior(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, const internal_libxs_predict_gbt_work_t* w, int nc)
{
  static const double prior[] = { 20, 10, 5, 2, 1, 0.5, 0.2, 0.1 };
  const int p = model->nentries, nprior = (int)(sizeof(prior) / sizeof(*prior));
  const int* const rep = model->input_rep;
  const double* const dist = w->dist;
  double s1[sizeof(prior) / sizeof(*prior)] = { 0 }, s2[sizeof(prior) / sizeof(*prior)] = { 0 };
  double result = (0 != w->regress) ? 0 : 1;
  int slot_pool = 0, sum_pool = 0, n = 0, i, j;
  if (NULL != rep) {
    int* const slot = (int*)LIBXS_PREDICT_MALLOC((size_t)p * sizeof(int), slot_pool);
    double* const sum = (double*)LIBXS_PREDICT_MALLOC(
      (size_t)c->nsample * (nc + 1) * sizeof(double), sum_pool);
    if (NULL != slot && NULL != sum) {
      memset(slot, 0, (size_t)p * sizeof(int));
      memset(sum, 0, (size_t)c->nsample * (nc + 1) * sizeof(double));
      for (i = 0; i < c->nsample; ++i) slot[rep[c->sample[i]]] = i + 1;
      for (i = 0; i < p; ++i) if (0 < slot[rep[i]]) {
        double* const s = sum + (size_t)(slot[rep[i]] - 1) * (nc + 1);
        const double ew = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, i);
        s[(0 != w->regress) ? 0 : (int)w->y[i]] += ew * ((0 != w->regress) ? w->y[i] : 1.0);
        s[nc] += ew;
      }
      for (i = 0; i < c->nsample; ++i) {
        const int row = c->sample[i], lab = (0 != w->regress) ? 0 : (int)w->y[row];
        const double* const s = sum + (size_t)(slot[rep[row]] - 1) * (nc + 1);
        const double ew = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, row), cnt = s[nc] - ew;
        if (1E-9 < cnt) {
          const double y = w->y[row], d = dist[(size_t)i * nc + lab];
          const double hit = s[lab] - ew * ((0 != w->regress) ? y : 1.0);
          for (j = 0; j < nprior; ++j) {
            const double v = (hit + prior[j] * d) / (cnt + prior[j]);
            const double gain = (0 != w->regress) ? ((d - y) * (d - y) - (v - y) * (v - y))
              : (log(LIBXS_MAX(v, 1E-15)) - log(LIBXS_MAX(d, 1E-15)));
            s1[j] += gain;
            s2[j] += gain * gain;
          }
          ++n;
        }
      }
    }
    LIBXS_PREDICT_FREE(sum, sum_pool);
    LIBXS_PREDICT_FREE(slot, slot_pool);
  }
  if (LIBXS_PREDICT_GBT_MINHOLD <= n) {
    int top = 0;
    for (j = 1; j < nprior; ++j) if (s1[top] < s1[j]) top = j;
    { const double mean = s1[top] / n, var = s2[top] / n - mean * mean;
      result = (0 < var && LIBXS_PREDICT_RF_POWER_Z < mean / sqrt(var / n)) ? prior[top] : -1;
    }
  }
  return result;
}


/**
 * Weighs the boosted trees against the forest (out->weight) on the held-back
 * rows, and leaves the weighed answers in work->dist, those of the boosted trees
 * from work->fair. Rows that no tree of the forest left out cannot judge it, and
 * have the boosted trees' answer.
 */
LIBXS_API_INLINE void internal_libxs_predict_gbt_weigh(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  internal_libxs_predict_gbt_t* out, int nc)
{
  const int nw = INTERNAL_LIBXS_PREDICT_GBT_NWEIGHT;
  double loss[INTERNAL_LIBXS_PREDICT_GBT_NWEIGHT + 1] = { 0 }, d[128];
  int top = 0, n = 0, i, j, k;
  for (i = 0; i < c->nsample; ++i) if (0 < w->cover[i]) {
    const double ew = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, c->sample[i]);
    const double y = w->y[c->sample[i]];
    const int lab = (0 != w->regress) ? 0 : (int)y;
    double* const v = w->dist + (size_t)i * nc;
    internal_libxs_predict_gbt_read(w->best + (size_t)i * w->kn, w->kn, w->regress, d);
    if (0 != w->regress) v[0] = (v[0] - w->mean) / w->scale;
    for (j = 0; j <= nw; ++j) {
      const double x = (j * d[lab] + (nw - j) * v[lab]) / nw;
      loss[j] += ew * ((0 != w->regress) ? ((x - y) * (x - y)) : -log(LIBXS_MAX(x, 1E-15)));
    }
    ++n;
  }
  for (j = 1; j <= nw; ++j) if (loss[j] < loss[top]) top = j;
  /* hardly a row was left out by a tree: the forest cannot be judged, the boosted trees were */
  if (LIBXS_PREDICT_GBT_MINHOLD > n) top = nw;
  for (i = 0; i < c->nsample; ++i) {
    double* const v = w->dist + (size_t)i * nc;
    j = (0 < w->cover[i]) ? top : nw;
    internal_libxs_predict_gbt_read(w->fair + (size_t)i * w->kn, w->kn, w->regress, d);
    for (k = 0; k < nc; ++k) v[k] = (j * d[k] + (nw - j) * v[k]) / nw;
  }
  out->weight = (double)top / nw;
}


/** Fits the output's lines (out->line) to the rows not in hold; the whole team takes part. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_line_fit(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  internal_libxs_predict_gbt_t* out, const unsigned char* hold, int tid, int ntasks)
{
  const internal_libxs_predict_line_ctx_t* const line = c->line;
  int i, k;
  for (k = 0; k < w->kn; ++k) {
    internal_libxs_predict_line_fit_t* const f = w->line;
    if (0 == tid) {
      f->beta = f->coef + (size_t)k * line->ncol;
      for (i = 0; i < line->n; ++i) {
        const int row = line->row[i];
        const double y = w->y[row];
        f->weight[i] = (NULL != hold && 0 != hold[row]) ? 0
          : INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, row);
        f->y[i] = (0 != w->regress) ? y : ((((1 == w->kn) ? 1 : k) == (int)y) ? 1 : 0);
      }
    }
    libxs_barrier_wait(w->team);
    internal_libxs_predict_line_solve(w->team, line, f, w->regress, tid, ntasks);
    if (0 == tid) { /* in the output's units once every row is fitted */
      internal_libxs_predict_line_store(line, f, (NULL == hold) ? w->scale : 1,
        (NULL == hold) ? w->mean : 0, out->line + (size_t)k * (2 * (size_t)line->m + 1));
    }
  }
}


/**
 * Finds the share of other answers (work->other) the held-back rows lose least with,
 * takes a part of it if that gains z standard errors, and mixes it into the answers
 * in work->dist. Returns the share, zero for none.
 */
LIBXS_API_INLINE double internal_libxs_predict_gbt_share(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  int nc, double take, double z)
{
  const int ns = INTERNAL_LIBXS_PREDICT_GBT_NSHARE, n = c->nsample;
  double loss[INTERNAL_LIBXS_PREDICT_GBT_NSHARE + 1] = { 0 }, result = 0;
  double s1[INTERNAL_LIBXS_PREDICT_GBT_NSHARE + 1] = { 0 };
  double s2[INTERNAL_LIBXS_PREDICT_GBT_NSHARE + 1] = { 0 };
  int top = 0, i, j, k;
  for (i = 0; i < n; ++i) {
    const int row = c->sample[i], lab = (0 != w->regress) ? 0 : (int)w->y[row];
    const double ew = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, row), y = w->y[row];
    const double v = w->dist[(size_t)i * nc + lab], d = w->other[(size_t)i * nc + lab];
    for (j = 0; j <= ns; ++j) { /* the loss with a share, the gain with the part taken */
      const double share = (double)j / ns, part = take * share;
      const double x = v + share * (d - v), q = v + part * (d - v);
      const double gain = ew * ((0 != w->regress)
        ? ((v - y) * (v - y) - (q - y) * (q - y))
        : (log(LIBXS_MAX(q, 1E-15)) - log(LIBXS_MAX(v, 1E-15))));
      loss[j] += ew * ((0 != w->regress) ? ((x - y) * (x - y)) : -log(LIBXS_MAX(x, 1E-15)));
      s1[j] += gain;
      s2[j] += gain * gain;
    }
  }
  for (j = 1; j <= ns; ++j) if (loss[j] < loss[top]) top = j;
  if (0 < top) {
    const double mean = s1[top] / n, var = s2[top] / n - mean * mean;
    if (mean <= z * sqrt(LIBXS_MAX(var, 0) / n)) top = 0;
  }
  result = take * top / ns;
  for (i = 0; i < n && 0 < top; ++i) {
    const double* const d = w->other + (size_t)i * nc;
    double* const v = w->dist + (size_t)i * nc;
    for (k = 0; k < nc; ++k) v[k] = result * d[k] + (1 - result) * v[k];
  }
  return result;
}


/**
 * Fits the lines without the held-back rows and finds their share (out->share) on
 * those. Returns whether it is any.
 */
LIBXS_API_INLINE int internal_libxs_predict_gbt_line_trial(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  internal_libxs_predict_gbt_t* out, int nc, int tid, int ntasks)
{
  const internal_libxs_predict_line_ctx_t* const line = c->line;
  int more = 0;
  if (0 == tid && NULL != line) {
    w->line = internal_libxs_predict_line_fit(line, w->kn);
    out->line = (float*)malloc(w->kn * (2 * (size_t)line->m + 1) * sizeof(float));
    if (NULL != w->line && NULL != out->line) more = 1;
  }
  if (0 != libxs_barrier_bcast(w->team, tid, 0, more)) {
    internal_libxs_predict_gbt_line_fit(model, c, w, out, c->hold, tid, ntasks);
    if (0 == tid) {
      int i;
      for (i = 0; i < c->nsample; ++i) {
        internal_libxs_predict_line_read(line->clip, out->line, line->m, w->kn, w->regress,
          model->entries[c->sample[i]].inputs, w->other + (size_t)i * nc);
      }
      out->share = internal_libxs_predict_gbt_share(
        model, c, w, nc, LIBXS_PREDICT_LINE_PART, LIBXS_PREDICT_LINE_Z);
      more = (0 < out->share) ? 1 : 0;
      if (0 == more) {
        free(out->line);
        out->line = NULL;
      }
    }
    more = libxs_barrier_bcast(w->team, tid, 0, more);
  }
  return more;
}


/**
 * Fits the smoother without the held-back rows, finds its share (out->bend) on
 * those, and if it is any fits every row.
 */
LIBXS_API_INLINE void internal_libxs_predict_gbt_smooth_trial(const libxs_predict_t* model,
  internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  internal_libxs_predict_gbt_t* out, int nc, int tid, int ntasks)
{
  const internal_libxs_predict_smooth_ctx_t* const s = c->smooth;
  int more = 0;
  if (0 == tid && NULL != s && LIBXS_PREDICT_SMOOTH_NCLASS >= w->kn
    && (0 != w->regress || 2 <= nc))
  {
    w->smooth = internal_libxs_predict_smooth_fit(s, w->kn);
    out->coef = (float*)malloc(w->kn * ((size_t)s->n + 1) * sizeof(float));
    if (NULL != w->smooth && NULL != out->coef) {
      internal_libxs_predict_smooth_target(model, s, w->smooth, w->y, w->kn, w->regress);
      more = 1;
    }
  }
  if (0 != libxs_barrier_bcast(w->team, tid, 0, more)) {
    internal_libxs_predict_smooth_fit_t* const f = w->smooth;
    int pool = 0, begin, end, i;
    double* const block = (double*)LIBXS_PREDICT_MALLOC(sizeof(double) * w->kn
      * (INTERNAL_LIBXS_PREDICT_SMOOTH_NFOLD + 1) * INTERNAL_LIBXS_PREDICT_SMOOTH_BLOCK, pool);
    if (NULL == block) LIBXS_ATOMIC_STORE(&f->failed, 1, LIBXS_ATOMIC_SEQ_CST);
    libxs_barrier_wait(w->team);
    if (0 == f->failed) {
      internal_libxs_predict_smooth_search(
        w->team, s, f, w->kn, w->regress, out->coef, block, tid, ntasks);
    }
    internal_libxs_predict_split(c->nsample, tid, ntasks, &begin, &end);
    for (i = begin; i < end && HUGE_VAL > f->loss; ++i) {
      internal_libxs_predict_smooth_answer(s->rows, out->coef, s->nfit, f->scale, f->slope,
        w->kn, w->regress, model->entries[c->sample[i]].inputs, w->other + (size_t)i * nc);
    }
    libxs_barrier_wait(w->team);
    if (0 == tid) {
      out->bend = (HUGE_VAL > f->loss)
        ? internal_libxs_predict_gbt_share(model, c, w, nc, 1, 0) : 0;
      out->scale = f->scale;
      out->slope = f->slope;
      more = (0 < out->bend) ? 1 : 0;
    }
    more = libxs_barrier_bcast(w->team, tid, 0, more);
    if (0 != more) {
      internal_libxs_predict_smooth_final(
        w->team, s, f, w->kn, w->scale, w->mean, out->coef, block, tid, ntasks);
      if (0 == tid) LIBXS_ATOMIC_STORE(&c->bent, 1, LIBXS_ATOMIC_SEQ_CST);
    }
    LIBXS_PREDICT_FREE(block, pool);
    libxs_barrier_wait(w->team);
  }
  if (0 == tid && 0 == more) {
    free(out->coef);
    out->coef = NULL;
  }
}


/** Refits the curve from a class output's confidence to a probability to the answers. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_curve(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, const internal_libxs_predict_gbt_work_t* w, int nc,
  double* curve)
{
  double hit[LIBXS_PREDICT_RF_CALIB] = { 0 }, cnt[LIBXS_PREDICT_RF_CALIB] = { 0 }, total = 0;
  int i, k;
  for (i = 0; i < c->nsample; ++i) {
    const double* const v = w->dist + (size_t)i * nc;
    const double ew = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, c->sample[i]);
    int lab = 0, b;
    for (k = 1; k < nc; ++k) if (v[lab] < v[k]) lab = k;
    b = internal_libxs_predict_rf_calib_bin(v[lab], LIBXS_PREDICT_RF_CALIB);
    if (lab == (int)w->y[c->sample[i]]) hit[b] += ew;
    cnt[b] += ew;
    total += ew;
  }
  if (5 * LIBXS_PREDICT_RF_CALIB <= total) {
    internal_libxs_predict_rf_isotonic(hit, cnt, LIBXS_PREDICT_RF_CALIB, curve);
  }
  else for (k = 0; k < LIBXS_PREDICT_RF_CALIB; ++k) curve[k] = -1.0;
}


/** Allocates what boosting output oi needs and reads its rows. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_begin(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  int oi, int ntasks)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  const size_t n = (size_t)model->nentries, ns = (size_t)c->nsample;
  const int nc = rf->nclass[oi];
  size_t i;
  memset(w, 0, sizeof(*w));
  w->m = model->ninputs;
  w->nfsel = internal_libxs_predict_gbt_nfsel(w->m);
  w->depth = LIBXS_PREDICT_GBT_DEPTH;
  w->regress = rf->regress[oi];
  w->kn = (0 != w->regress || 2 >= nc) ? 1 : nc;
  w->seed = rf->seed;
  w->scale = 1;
  w->half[0] = w->half[1] = HUGE_VAL;
  w->f = (double*)malloc(n * w->kn * sizeof(double));
  if (0 == w->regress) w->q = (double*)malloc(n * w->kn * sizeof(double));
  w->y = (float*)malloc(n * sizeof(float));
  w->bag = (unsigned char*)malloc(n);
  for (i = 0; i < 2; ++i) {
    w->rows[i] = (int*)malloc(n * sizeof(int));
    w->gh[i] = (internal_libxs_predict_gbt_pair_t*)malloc(
      n * sizeof(internal_libxs_predict_gbt_pair_t));
  }
  w->split = (internal_libxs_predict_gbt_split_t*)malloc(
    ((size_t)internal_libxs_predict_gbt_nfsel(w->m + c->npair)
      << INTERNAL_LIBXS_PREDICT_GBT_MAXDEPTH) * sizeof(internal_libxs_predict_gbt_split_t));
  w->unit = (internal_libxs_predict_gbt_unit_t*)malloc((n / LIBXS_PREDICT_GBT_CHUNK
    + INTERNAL_LIBXS_PREDICT_GBT_NODES) * sizeof(internal_libxs_predict_gbt_unit_t));
  w->offset = (int*)malloc((size_t)ntasks * sizeof(int));
  w->loss = (double*)malloc((size_t)c->nheld * sizeof(double));
  w->best = (double*)malloc(ns * w->kn * sizeof(double));
  w->least = (double*)malloc((size_t)c->nheld * sizeof(double));
  w->best0 = (double*)malloc(ns * w->kn * sizeof(double));
  w->least0 = (double*)malloc((size_t)c->nheld * sizeof(double));
  w->fair = (double*)malloc(ns * w->kn * sizeof(double));
  w->fair0 = (double*)malloc(ns * w->kn * sizeof(double));
  w->dist = (double*)malloc(ns * nc * sizeof(double));
  w->other = (double*)malloc(ns * LIBXS_MAX(nc, 2) * sizeof(double));
  w->cover = (int*)malloc(ns * sizeof(int));
  w->leaf = (int*)malloc(ns * rf->ntrees * sizeof(int));
  if (NULL == w->f || (NULL == w->q && 0 == w->regress) || NULL == w->y || NULL == w->bag
    || NULL == w->rows[0] || NULL == w->rows[1] || NULL == w->gh[0] || NULL == w->gh[1]
    || NULL == w->split || NULL == w->unit || NULL == w->offset || NULL == w->loss
    || NULL == w->best || NULL == w->least || NULL == w->best0 || NULL == w->least0
    || NULL == w->fair || NULL == w->fair0
    || NULL == w->dist || NULL == w->other || NULL == w->cover || NULL == w->leaf)
  {
    w->failed = 1;
  }
  else if (0 != w->regress) { /* in units of its spread: the least gain is absolute */
    double sw = 0, sum = 0, sqr = 0;
    for (i = 0; i < n; ++i) {
      const double ew = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, i);
      sum += ew * model->entries[i].outputs[oi];
      sw += ew;
    }
    w->mean = sum / sw;
    for (i = 0; i < n; ++i) {
      const double d = model->entries[i].outputs[oi] - w->mean;
      sqr += INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, i) * d * d;
    }
    w->scale = sqrt(sqr / sw);
    /* nothing to fit in a constant, and nothing to trust in what is not finite */
    if (0 < w->scale && HUGE_VAL > w->scale) {
      for (i = 0; i < n; ++i) {
        w->y[i] = (float)((model->entries[i].outputs[oi] - w->mean) / w->scale);
      }
    }
    else w->failed = 1;
  }
  else for (i = 0; i < n; ++i) {
    w->y[i] = (float)LIBXS_CLMP(LIBXS_ROUNDX(int, model->entries[i].outputs[oi])
      + rf->label_offset[oi], 0, nc - 1);
  }
}


LIBXS_API_INLINE void internal_libxs_predict_gbt_end(internal_libxs_predict_gbt_work_t* w)
{
  int i;
  for (i = 0; i < 2; ++i) {
    free(w->rows[i]);
    free(w->gh[i]);
  }
  free(w->f);
  free(w->q);
  free(w->y);
  free(w->bag);
  free(w->split);
  free(w->unit);
  free(w->offset);
  free(w->loss);
  free(w->best);
  free(w->least);
  free(w->best0);
  free(w->least0);
  free(w->fair);
  free(w->fair0);
  free(w->dist);
  free(w->other);
  free(w->cover);
  free(w->leaf);
  internal_libxs_predict_line_fit_free(w->line);
  internal_libxs_predict_smooth_fit_free(w->smooth);
}


/** Releases an output's boosted trees, and leaves the output to the forest. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_free(internal_libxs_predict_gbt_t* gbt)
{
  int t;
  for (t = 0; t < gbt->ntrees && NULL != gbt->trees; ++t) free(gbt->trees[t].nodes);
  free(gbt->trees);
  free(gbt->line);
  free(gbt->coef);
  gbt->trees = NULL;
  gbt->line = NULL;
  gbt->coef = NULL;
  gbt->ntrees = 0;
  gbt->weight = 0;
  gbt->share = 0;
  gbt->bend = 0;
  gbt->prior = -1;
}


/** Exchanges what the held-back rows said last and before. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_swap(internal_libxs_predict_gbt_work_t* w)
{
  double *const best = w->best, *const least = w->least;
  w->best = w->best0;
  w->best0 = best;
  w->least = w->least0;
  w->least0 = least;
}


/** Turns to reading m inputs, and exchanges what the held-back rows said about others. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_turn(
  internal_libxs_predict_gbt_work_t* w, int m)
{
  double* const fair = w->fair;
  w->fair = w->fair0;
  w->fair0 = fair;
  w->half[0] = w->half[1] = HUGE_VAL;
  w->m = m;
  w->nfsel = internal_libxs_predict_gbt_nfsel(m);
  internal_libxs_predict_gbt_swap(w);
}


/**
 * Boosts the output with every depth on trial and leaves the one the held-back
 * rows lose least with (work->depth), and what they said about it. Returns its
 * number of rounds, zero if all failed.
 *
 * With many rows held back the loss has one minimum over the depth: once deeper
 * trees win, the shallower ones are not tried, which take the most rounds. With
 * few rows noise makes a second minimum, and every depth is tried.
 */
LIBXS_API_INLINE int internal_libxs_predict_gbt_depth_trial(const libxs_predict_t* model,
  const internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  internal_libxs_predict_gbt_t* out, int tid, int ntasks)
{
  static const int step[] = { 0, 1, -1 };
  const int n = (0 != LIBXS_PREDICT_GBT_SPAN) ? (int)(sizeof(step) / sizeof(*step)) : 1;
  double least = HUGE_VAL;
  int result = 0, depth = LIBXS_PREDICT_GBT_DEPTH, settled = 0, i, j;
  for (i = 0; i < n && 0 == settled; ++i) {
    const int trial = LIBXS_PREDICT_GBT_DEPTH + step[i] * LIBXS_PREDICT_GBT_SPAN;
    int rounds, better = 0;
    if (0 == tid) {
      if (0 < result) internal_libxs_predict_gbt_swap(w);
      w->depth = trial;
    }
    libxs_barrier_wait(w->team);
    rounds = internal_libxs_predict_gbt_fit(
      model, c, w, out, c->hold, LIBXS_PREDICT_GBT_ROUNDS, tid, ntasks);
    if (0 == tid) {
      double loss = 0;
      for (j = 0; j < c->nheld && 0 < rounds; ++j) loss += w->least[j];
      if (0 < rounds && loss < least) {
        least = loss;
        depth = trial;
        better = 1;
      }
      else if (0 < result) internal_libxs_predict_gbt_swap(w);
      w->depth = depth;
    }
    if (0 != libxs_barrier_bcast(w->team, tid, 0, better)) {
      result = rounds;
      settled = (0 < step[i] && LIBXS_PREDICT_GBT_NFIRM <= c->nheld) ? 1 : 0;
    }
  }
  return result;
}


/**
 * Boosts the output once more, with the pairs among the inputs, and keeps them if
 * the held-back rows lose clearly less than in the given number of rounds without.
 * Returns the number of rounds for what the output is to read (work->m inputs).
 */
LIBXS_API_INLINE int internal_libxs_predict_gbt_pair_trial(const libxs_predict_t* model,
  internal_libxs_predict_gbt_ctx_t* c, internal_libxs_predict_gbt_work_t* w,
  internal_libxs_predict_gbt_t* out, int rounds, int tid, int ntasks)
{
  const int m = model->ninputs;
  int result = rounds, paired;
  if (0 == tid) internal_libxs_predict_gbt_turn(w, m + c->npair);
  libxs_barrier_wait(w->team);
  paired = internal_libxs_predict_gbt_fit(
    model, c, w, out, c->hold, LIBXS_PREDICT_GBT_ROUNDS, tid, ntasks);
  if (0 == tid) {
    double mean = 0, square = 0;
    int i;
    for (i = 0; i < c->nheld; ++i) {
      const double gain = w->least0[i] - w->least[i];
      mean += gain / c->nheld;
      square += gain * gain / c->nheld;
    }
    if (0 < paired && 0 < mean && LIBXS_PREDICT_PAIR_Z * LIBXS_PREDICT_PAIR_Z
      * (square - mean * mean) < mean * mean * c->nheld)
    {
      result = paired;
    }
    else internal_libxs_predict_gbt_turn(w, m);
  }
  return libxs_barrier_bcast(w->team, tid, 0, result);
}


/**
 * Boosts one output, alone or with a team: the held-back rows find the depth, the
 * rounds, the weights and the vote of stored rows, and then every row is fitted.
 */
LIBXS_API_INLINE void internal_libxs_predict_gbt_output(libxs_barrier_t* team,
  const libxs_predict_t* model, internal_libxs_predict_gbt_ctx_t* c,
  internal_libxs_predict_gbt_work_t* w, int oi, int tid, int ntasks)
{
  const internal_libxs_predict_rf_t* const rf = model->rf;
  internal_libxs_predict_gbt_t* const out = rf->gbt + oi;
  const int nc = rf->nclass[oi];
  int rounds = 0, lines = 0, more = 0;
  if (0 == tid) {
    internal_libxs_predict_gbt_begin(model, c, w, oi, ntasks);
    w->team = team;
    out->kn = w->kn;
  }
  if (0 == libxs_barrier_bcast(team, tid, 0, (0 == tid) ? w->failed : 0)) {
    rounds = internal_libxs_predict_gbt_depth_trial(model, c, w, out, tid, ntasks);
    if (0 < c->npair && 0 < rounds) {
      rounds = internal_libxs_predict_gbt_pair_trial(model, c, w, out, rounds, tid, ntasks);
    }
    internal_libxs_predict_gbt_forest(model, c, w, oi, tid, ntasks);
    if (0 == tid && 0 < rounds && 0 == w->failed) {
      internal_libxs_predict_gbt_weigh(model, c, w, out, nc);
      more = 1;
    }
    more = libxs_barrier_bcast(team, tid, 0, more);
    if (0 != more) {
      lines = internal_libxs_predict_gbt_line_trial(model, c, w, out, nc, tid, ntasks);
      internal_libxs_predict_gbt_smooth_trial(model, c, w, out, nc, tid, ntasks);
      if (0 == tid) {
        /* a series does not repeat a window, and a forest alone holds its rows in its leaves */
        out->prior = (0 < model->nts || 0 < model->nseries
          || (0 == out->weight && 0 == lines && 0 == out->bend && NULL == model->input_rep))
          ? -1 : internal_libxs_predict_gbt_prior(model, c, w, nc);
        more = 0;
        if (0 < out->weight) {
          out->trees = (internal_libxs_predict_rf_tree_t*)calloc(
            (size_t)rounds * out->kn, sizeof(internal_libxs_predict_rf_tree_t));
          if (NULL != out->trees) {
            out->ntrees = rounds * out->kn;
            more = 1;
          }
          else internal_libxs_predict_gbt_free(out);
        }
      }
      more = libxs_barrier_bcast(team, tid, 0, more);
    }
    if (0 != more) {
      const int fitted = internal_libxs_predict_gbt_fit(
        model, c, w, out, NULL, rounds, tid, ntasks);
      if (0 == tid) {
        if (0 >= fitted) internal_libxs_predict_gbt_free(out);
        else if (model->ninputs < w->m) {
          LIBXS_ATOMIC_STORE(&c->paired, 1, LIBXS_ATOMIC_SEQ_CST);
        }
      }
      libxs_barrier_wait(team);
    }
    if (0 != lines && 0 < out->share) {
      internal_libxs_predict_gbt_line_fit(model, c, w, out, NULL, tid, ntasks);
      if (0 == tid) LIBXS_ATOMIC_STORE(&c->lined, 1, LIBXS_ATOMIC_SEQ_CST);
    }
    if (0 == tid && 0 == w->regress && NULL != rf->calib
      && (0 < out->weight || 0 < out->share || 0 < out->bend))
    {
      internal_libxs_predict_gbt_curve(
        model, c, w, nc, rf->calib + (size_t)oi * LIBXS_PREDICT_RF_CALIB);
    }
  }
  libxs_barrier_wait(team);
  if (0 == tid) internal_libxs_predict_gbt_end(w);
}


LIBXS_API_INLINE void internal_libxs_predict_gbt_ctx_free(internal_libxs_predict_gbt_ctx_t* c)
{
  if (NULL != c) {
    free(c->bins);
    free(c->cuts);
    free(c->ncuts);
    free(c->hold);
    free(c->held);
    free(c->sample);
    internal_libxs_predict_line_free(c->line);
    internal_libxs_predict_smooth_ctx_free(c->smooth);
    free(c);
  }
}


/** The rows held back, equal inputs together, and room for the bins. NULL: nothing to boost. */
LIBXS_API_INLINE internal_libxs_predict_gbt_ctx_t* internal_libxs_predict_gbt_ctx(
  libxs_predict_t* model, int ntasks)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  const int p = model->nentries, m = model->ninputs, nhold = p / LIBXS_PREDICT_RF_HOLD;
  const double rate = internal_libxs_predict_gbt_rate(model);
  internal_libxs_predict_gbt_ctx_t* result = NULL;
  if (0 < rate) {
    result = (internal_libxs_predict_gbt_ctx_t*)calloc(
      1, sizeof(internal_libxs_predict_gbt_ctx_t));
  }
  if (NULL != result) {
    const int* const rep = model->input_rep;
    const int series = (0 < model->nts && 0 < model->nseries) ? 1 : 0;
    const size_t coprime = libxs_coprime2((size_t)p);
    const size_t width = (size_t)m + LIBXS_PREDICT_PAIR_MAX;
    int i;
    result->rate = rate;
    result->solo = (1 >= ntasks || LIBXS_PREDICT_GBT_GRAIN
      > (double)p * internal_libxs_predict_gbt_nfsel(m)) ? 1 : 0;
    result->bins = (unsigned char*)malloc((size_t)p * width);
    result->cuts = (double*)malloc(
      width * INTERNAL_LIBXS_PREDICT_GBT_ABSENT * sizeof(double));
    result->ncuts = (int*)malloc(width * sizeof(int));
    result->hold = (unsigned char*)calloc((size_t)p, 1);
    if (NULL != result->hold) {
      for (i = 0; i < nhold; ++i) { /* the latest of a series, as a forecast has none later */
        result->hold[(0 != series) ? (p - 1 - i)
          : (int)LIBXS_SHUFFLE_INDEX((size_t)i, (size_t)p, coprime, rf->seed)]
          = (unsigned char)(1 + ((0 != series) ? (2 * i / nhold) : (i & 1)));
      }
      for (i = 0; i < p; ++i) {
        if (NULL != rep) result->hold[i] = result->hold[rep[i]];
        if (0 != result->hold[i]) ++result->nheld;
      }
    }
    result->nsample = LIBXS_MIN(result->nheld, LIBXS_PREDICT_RF_CALIB_SAMPLE);
    if (LIBXS_PREDICT_GBT_MINHOLD <= LIBXS_MIN(result->nheld, p - result->nheld)) {
      result->held = (int*)malloc((size_t)result->nheld * sizeof(int));
      result->sample = (int*)malloc((size_t)result->nsample * sizeof(int));
      rf->gbt = (internal_libxs_predict_gbt_t*)calloc(
        (size_t)rf->noutputs, sizeof(internal_libxs_predict_gbt_t));
    }
    if (NULL != result->bins && NULL != result->cuts && NULL != result->ncuts
      && NULL != result->held && NULL != result->sample && NULL != rf->gbt)
    {
      int n = 0;
      for (i = 0; i < p; ++i) if (0 != result->hold[i]) result->held[n++] = i;
      for (i = 0; i < result->nsample; ++i) {
        result->sample[i] = result->held[(size_t)i * result->nheld / result->nsample];
      }
      for (i = 0; i < rf->noutputs; ++i) rf->gbt[i].prior = -1;
      if (NULL == rf->calib) { /* the forest's own rows may have been too few for a curve */
        const int ncalib = rf->noutputs * LIBXS_PREDICT_RF_CALIB;
        rf->calib = (double*)malloc((size_t)ncalib * sizeof(double));
        for (i = 0; i < ncalib && NULL != rf->calib; ++i) rf->calib[i] = -1.0;
      }
    }
    else {
      free(rf->gbt);
      rf->gbt = NULL;
      internal_libxs_predict_gbt_ctx_free(result);
      result = NULL;
    }
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_predict_gbt_cmp(const void* a, const void* b, void* ctx)
{
  const internal_libxs_predict_seen_row_t* const x =
    (const internal_libxs_predict_seen_row_t*)a;
  const internal_libxs_predict_seen_row_t* const y =
    (const internal_libxs_predict_seen_row_t*)b;
  LIBXS_UNUSED(ctx);
  return (x->hash != y->hash) ? ((x->hash > y->hash) ? 1 : -1)
    : ((x->row > y->row) - (x->row < y->row));
}


/** Keeps the rows' outputs and weights in the order of the hash of their inputs. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_seen_build(const libxs_predict_t* model)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  const int p = model->nentries, n = rf->noutputs;
  internal_libxs_predict_seen_row_t* const order = (internal_libxs_predict_seen_row_t*)malloc(
    (size_t)p * sizeof(internal_libxs_predict_seen_row_t));
  rf->seen = (uint64_t*)malloc((size_t)p * sizeof(uint64_t));
  rf->seen_out = (double*)malloc((size_t)p * (n + 1) * sizeof(double));
  if (NULL != order && NULL != rf->seen && NULL != rf->seen_out) {
    int i;
    for (i = 0; i < p; ++i) {
      order[i].hash = internal_libxs_predict_ihash(model->entries[i].inputs, rf->nraw);
      order[i].row = i;
    }
    libxs_sort(order, p, sizeof(*order), internal_libxs_predict_gbt_cmp, NULL);
    for (i = 0; i < p; ++i) {
      double* const out = rf->seen_out + (size_t)i * (n + 1);
      rf->seen[i] = order[i].hash;
      memcpy(out, model->entries[order[i].row].outputs, (size_t)n * sizeof(double));
      out[n] = INTERNAL_LIBXS_PREDICT_GBT_EWEIGHT(model, order[i].row);
    }
    rf->nseen = p;
  }
  else { /* the trees answer alone */
    free(rf->seen);
    free(rf->seen_out);
    rf->seen = NULL;
    rf->seen_out = NULL;
  }
  free(order);
}


/** The pairs an output reads join the inputs derived from categories. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_pair_join(
  libxs_predict_t* model, const internal_libxs_predict_gbt_ctx_t* c)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  internal_libxs_predict_cat_t* const cat = (internal_libxs_predict_cat_t*)realloc(
    rf->cat, (size_t)(rf->ncat + c->npair) * sizeof(internal_libxs_predict_cat_t));
  if (NULL != cat) {
    memcpy(cat + rf->ncat, c->pair, (size_t)c->npair * sizeof(*cat));
    rf->cat = cat;
    rf->ncat += c->npair;
  }
  else { /* the forest answers alone rather than trees that read what is missing */
    int oi;
    for (oi = 0; oi < rf->noutputs; ++oi) internal_libxs_predict_gbt_free(rf->gbt + oi);
  }
}


/** Boosted trees beside the grown forest; every task of the build takes part. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_build(libxs_barrier_t* team,
  libxs_predict_t* model, int tid, int ntasks)
{
  internal_libxs_predict_rf_t* const rf = model->rf;
  internal_libxs_predict_gbt_ctx_t* c;
  if (0 == tid) rf->gbt_ctx = internal_libxs_predict_gbt_ctx(model, ntasks);
  libxs_barrier_wait(team);
  c = rf->gbt_ctx;
  if (NULL != c) {
    int begin, end, oi;
    internal_libxs_predict_split(model->ninputs, tid, ntasks, &begin, &end);
    internal_libxs_predict_gbt_bins(model, c, begin, end);
    { const int npair = internal_libxs_predict_pair_pick(
        team, model, c->hold, &c->pair_ctx, c->pair, tid, ntasks);
      if (0 == tid) c->npair = npair;
      internal_libxs_predict_split(npair, tid, ntasks, &begin, &end);
      internal_libxs_predict_gbt_bins(model, c, model->ninputs + begin, model->ninputs + end);
    }
    if (0 == tid && 0 >= model->nts && 0 >= model->nseries) {
      c->line = internal_libxs_predict_line_begin(model);
      c->smooth = internal_libxs_predict_smooth_begin(model, c->hold);
    }
    libxs_barrier_wait(team);
    if (NULL != c->line) {
      internal_libxs_predict_line_prepare(team, model, c->line, tid, ntasks);
      if (0 == tid && 0 != c->line->failed) {
        internal_libxs_predict_line_free(c->line);
        c->line = NULL;
      }
      libxs_barrier_wait(team);
    }
    if (NULL != c->smooth) {
      internal_libxs_predict_smooth_prepare(team, model, c->smooth, tid, ntasks);
      if (0 == tid && 0 != c->smooth->failed) {
        internal_libxs_predict_smooth_ctx_free(c->smooth);
        c->smooth = NULL;
      }
      libxs_barrier_wait(team);
    }
    if (0 == c->failed) {
      if (0 != c->solo) { /* the outputs across the tasks, each boosted by one */
        while (rf->noutputs
          > (oi = LIBXS_ATOMIC_FETCH_ADD(&c->next, 1, LIBXS_ATOMIC_SEQ_CST)))
        {
          internal_libxs_predict_gbt_work_t work;
          internal_libxs_predict_gbt_output(NULL, model, c, &work, oi, 0, 1);
        }
      }
      else for (oi = 0; oi < rf->noutputs; ++oi) {
        internal_libxs_predict_gbt_output(team, model, c, &c->work, oi, tid, ntasks);
      }
    }
    libxs_barrier_wait(team);
    if (0 == tid) {
      int votes = 0;
      for (oi = 0; oi < rf->noutputs; ++oi) votes += (0 <= rf->gbt[oi].prior) ? 1 : 0;
      if (0 < votes) internal_libxs_predict_gbt_seen_build(model);
      if (0 != c->paired) internal_libxs_predict_gbt_pair_join(model, c);
      if (0 != c->lined) {
        rf->clip = c->line->clip;
        rf->nline = c->line->m;
        c->line->clip = NULL;
      }
      if (0 != c->bent) {
        rf->smooth = c->smooth->rows;
        c->smooth->rows = NULL;
      }
      internal_libxs_predict_gbt_ctx_free(c);
      rf->gbt_ctx = NULL;
    }
    libxs_barrier_wait(team);
  }
}


/** Whether more than the forest answers an output. */
LIBXS_API_INLINE int internal_libxs_predict_gbt_on(
  const internal_libxs_predict_rf_t* rf, int oi)
{
  return (NULL != rf->gbt && (0 < rf->gbt[oi].weight || 0 < rf->gbt[oi].share
    || 0 < rf->gbt[oi].bend || (0 <= rf->gbt[oi].prior && NULL != rf->seen))) ? 1 : 0;
}


/** Scores (kn per row) of nrows queries, m inputs apart; a tree stays in cache for all. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_scores(const internal_libxs_predict_gbt_t* gbt,
  const double* inputs, int m, int nrows, double* f)
{
  const int kn = gbt->kn;
  int t, i;
  for (i = 0; i < nrows; ++i) {
    memcpy(f + (size_t)i * kn, gbt->bias, (size_t)kn * sizeof(double));
  }
  for (t = 0; t < gbt->ntrees; ++t) {
    for (i = 0; i < nrows; ++i) {
      const double* const x = inputs + (size_t)i * m;
      const internal_libxs_predict_rf_node_t* nd = gbt->trees[t].nodes;
      while (UINT16_MAX != nd->feature) {
        nd += INTERNAL_LIBXS_PREDICT_RF_LEFT(nd, x) ? 1 : nd->data.right;
      }
      f[(size_t)i * kn + t % kn] += nd->value;
    }
  }
}


/**
 * Adds to the forest's answer in dist (a class distribution, or a quantity in
 * dist[0]; not read where the boosted trees weigh one) the boosted trees' scores
 * f by their weight, the lines and the smoother by their shares, and then the vote of
 * the stored rows that equal the query.
 */
LIBXS_API_INLINE void internal_libxs_predict_gbt_answer(const internal_libxs_predict_rf_t* rf,
  int oi, const double* inputs, const double* f, double* dist)
{
  const internal_libxs_predict_gbt_t* const gbt = rf->gbt + oi;
  const int regress = rf->regress[oi], nc = (0 != regress) ? 1 : rf->nclass[oi];
  int i, k;
  if (0 < gbt->weight) {
    double d[128];
    internal_libxs_predict_gbt_read(f, gbt->kn, regress, d);
    for (k = 0; k < nc; ++k) {
      dist[k] = (1 > gbt->weight) ? (gbt->weight * d[k] + (1 - gbt->weight) * dist[k]) : d[k];
    }
  }
  if (0 < gbt->share) {
    double d[128];
    internal_libxs_predict_line_read(
      rf->clip, gbt->line, rf->nline, (2 >= nc) ? 1 : nc, regress, inputs, d);
    for (k = 0; k < nc; ++k) dist[k] = gbt->share * d[k] + (1 - gbt->share) * dist[k];
  }
  if (0 < gbt->bend) {
    double d[128];
    internal_libxs_predict_smooth_answer(rf->smooth, gbt->coef, rf->smooth->n,
      gbt->scale, gbt->slope, (2 >= nc) ? 1 : nc, regress, inputs, d);
    for (k = 0; k < nc; ++k) dist[k] = gbt->bend * d[k] + (1 - gbt->bend) * dist[k];
  }
  if (0 <= gbt->prior && NULL != rf->seen) {
    const uint64_t hash = internal_libxs_predict_ihash(inputs, rf->nraw);
    const int n = rf->noutputs + 1;
    int lo = 0, hi = rf->nseen;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (rf->seen[mid] < hash) lo = mid + 1;
      else hi = mid;
    }
    for (hi = lo; hi < rf->nseen && hash == rf->seen[hi]; ++hi);
    if (lo < hi) {
      double cnt = gbt->prior;
      for (i = lo; i < hi; ++i) cnt += rf->seen_out[(size_t)i * n + n - 1];
      if (0 < cnt) {
        for (k = 0; k < nc; ++k) dist[k] *= gbt->prior / cnt;
        for (i = lo; i < hi; ++i) {
          const double* const out = rf->seen_out + (size_t)i * n;
          if (0 != regress) dist[0] += out[n - 1] * out[oi] / cnt;
          else {
            const int lab = LIBXS_ROUNDX(int, out[oi]) + rf->label_offset[oi];
            dist[LIBXS_CLMP(lab, 0, nc - 1)] += out[n - 1] / cnt;
          }
        }
      }
    }
  }
}


/** A folded output's distribution from everything that answers it; f as for gbt_answer. */
LIBXS_API_INLINE int internal_libxs_predict_gbt_dist(const internal_libxs_predict_rf_t* rf,
  int oi, const double* inputs, const double* f, double dist[128])
{
  int result = rf->ntrees;
  if (1 > rf->gbt[oi].weight) {
    result = internal_libxs_predict_rf_dist_impl(rf, oi, inputs, dist, -1,
      (NULL != rf->power) ? rf->power[oi] : 1.0);
  }
  else memset(dist, 0, 128 * sizeof(double));
  internal_libxs_predict_gbt_answer(rf, oi, inputs, f, dist);
  return result;
}


/** Class distribution of a folded output, indexed by label (dist has 128 slots). */
LIBXS_API_INLINE int internal_libxs_predict_rf_dist(
  const internal_libxs_predict_rf_t* rf, int output_idx, const double* inputs,
  double dist[128])
{
  int result;
  if (0 != internal_libxs_predict_gbt_on(rf, output_idx)) {
    double f[128];
    internal_libxs_predict_gbt_scores(rf->gbt + output_idx, inputs, 0, 1, f);
    result = internal_libxs_predict_gbt_dist(rf, output_idx, inputs, f, dist);
  }
  else {
    result = internal_libxs_predict_rf_dist_impl(rf, output_idx, inputs, dist, -1,
      (NULL != rf->power) ? rf->power[output_idx] : 1.0);
  }
  return result;
}


/**
 * One output's prediction from the scores f of its boosted trees. A class is the
 * most likely of the distribution and its share the confidence; the variance of
 * a quantity stays the spread of the forest's trees.
 */
LIBXS_API_INLINE double internal_libxs_predict_gbt_eval(const internal_libxs_predict_rf_t* rf,
  int oi, const double* inputs, const double* f, double* confidence, double* variance)
{
  double result = 0;
  if (0 != rf->regress[oi]) {
    if (1 > rf->gbt[oi].weight || NULL != confidence || NULL != variance) {
      result = internal_libxs_predict_rf_eval_output_impl(
        rf, oi, inputs, confidence, variance, -1, NULL);
    }
    internal_libxs_predict_gbt_answer(rf, oi, inputs, f, &result);
  }
  else {
    double dist[128];
    int k, best = 0;
    internal_libxs_predict_gbt_dist(rf, oi, inputs, f, dist);
    for (k = 1; k < rf->nclass[oi]; ++k) if (dist[best] < dist[k]) best = k;
    if (NULL != confidence) *confidence = dist[best];
    if (NULL != variance) *variance = 0;
    result = (double)(best - rf->label_offset[oi]);
  }
  return result;
}


LIBXS_API_INLINE double internal_libxs_predict_rf_eval_output(
  const internal_libxs_predict_rf_t* rf, int output_idx,
  const double* inputs, double* confidence, double* variance)
{
  double result;
  if (0 != internal_libxs_predict_gbt_on(rf, output_idx)) {
    double f[128];
    internal_libxs_predict_gbt_scores(rf->gbt + output_idx, inputs, 0, 1, f);
    result = internal_libxs_predict_gbt_eval(rf, output_idx, inputs, f, confidence, variance);
  }
  else {
    result = internal_libxs_predict_rf_eval_output_impl(rf, output_idx, inputs,
      confidence, variance, -1, NULL);
  }
  return result;
}


/** Predictions of the queries [begin, end) of a forest with boosted trees, block by block. */
LIBXS_API_INLINE void internal_libxs_predict_gbt_eval_batch(
  const internal_libxs_predict_rf_t* rf,
  const double inputs[], int m, double outputs[], int begin, int end)
{
  const int n = rf->noutputs;
  double local[LIBXS_PREDICT_RF_PACKET * 128];
  int pool = 0, nblock = LIBXS_PREDICT_RF_BLOCK, kn = 1, first, i, oi;
  double* f;
  for (oi = 0; oi < n; ++oi) kn = LIBXS_MAX(kn, rf->gbt[oi].kn);
  f = (double*)LIBXS_PREDICT_MALLOC((size_t)nblock * kn * sizeof(double), pool);
  if (NULL == f) { /* fewer rows at a time, as they fit */
    f = local;
    nblock = LIBXS_PREDICT_RF_PACKET;
  }
  for (first = begin; first < end; first += nblock) {
    const double* const x = inputs + (size_t)first * m;
    const int nrows = LIBXS_MIN(nblock, end - first);
    for (oi = 0; oi < n; ++oi) {
      const int on = internal_libxs_predict_gbt_on(rf, oi);
      if (0 != on) internal_libxs_predict_gbt_scores(rf->gbt + oi, x, m, nrows, f);
      for (i = 0; i < nrows; ++i) {
        const double* const xi = x + (size_t)i * m;
        outputs[(size_t)(first + i) * n + oi] = (0 != on)
          ? internal_libxs_predict_gbt_eval(rf, oi, xi,
              f + (size_t)i * rf->gbt[oi].kn, NULL, NULL)
          : internal_libxs_predict_rf_eval_output_impl(rf, oi, xi, NULL, NULL, -1, NULL);
      }
    }
  }
  if (local != f) LIBXS_PREDICT_FREE(f, pool);
}
